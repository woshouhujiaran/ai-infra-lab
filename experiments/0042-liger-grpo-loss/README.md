# 0042 — Liger-Kernel GRPO loss (`GrpoLossFunction` / `triton_grpo_loss`)

- **Upstream**: [linkedin/Liger-Kernel](https://github.com/linkedin/Liger-Kernel) (submodule `upstream/Liger-Kernel`, commit `1ab779f`), imported unmodified from `src/`.
- **Component**: `src/liger_kernel/ops/grpo_loss.py` (`GrpoLossFunction`, `_grpo_loss_fwd_kernel` / `_grpo_loss_bwd_kernel`, the sequence-level `_seq` kernels, `fused_selective_log_softmax`) + `transformers/grpo_loss.py` (`triton_grpo_loss`). The op takes policy logits `(B, L+1, V)` (TRL's `logits_to_keep + 1`). Each row is streamed once in the forward to get the temperature-scaled log-prob of the sampled token, then the per-token loss of the chosen variant is applied: the PPO-clipped surrogate for GRPO / BNPO / DR-GRPO / DAPO / LUSPO, or the CISPO / SAPO / VESPO forms, plus the k3 KL. The backward writes `dlogits`, by default (`inplace=True`) into the logits storage itself. `L`, temperature, beta, eps, delta and the loss type are all `tl.constexpr`.
- **Hardware**: RTX 4060 Laptop 8 GB (sm_89), torch 2.14.1+cu126, triton-windows 3.8.0, memory capped at 60% (4.8 GB) by `lab/gpu_guard.py`. Peak allocated 4.1 GB.
- **Run**: `.venv\Scripts\python.exe experiments\0042-liger-grpo-loss\run.py` (~2 min; uses a fresh Triton cache dir so compile costs are cold).

## Question

Does the fused op match an fp64 TRL-style reference for every loss variant, and how does that compare with a TRL-style bf16 eager loss? What does the default in-place `dlogits` break? Since the completion length `L` is a `tl.constexpr`, what does recompiling for every new batch length cost in an RL loop? How much memory and time does it save vs eager and `torch.compile` at Qwen3 / Llama-3 vocabularies? Which API edges are unsafe?

## Setup

- **Numerics**: B 8, L 200, V 32003 (odd), bf16 logits with std 2.5, tokens sampled from the policy at T 0.9, old logp = true logp + 0.15·noise (5% of tokens clipped at eps 0.2 / 0.28), ref logp = true + 0.3·noise, per-row completion lengths 40–200, group-normalized advantages, beta 0.04. The reference applies TRL's formulas in fp64 to the same bf16 logits. "TRL-style bf16" computes `logits / T` in bf16 with a per-row bf16 `log_softmax` (what TRL's `selective_log_softmax` does for half-precision logits); "fp32" upcasts the whole tensor. Floor = rounding the fp64 gradient to bf16.
- **In-place**: a bf16 LM head (H 256) produces non-leaf logits; GRPO alone, and with an aux z-loss (`logsumexp(logits)²`) built before or after the GRPO loss; `retain_graph`; reading the logits after backward.
- **Recompiles**: the upstream kernels vs a copy generated at run time from the upstream source with the 5 `L: tl.constexpr` turned into runtime ints (everything else unchanged; outputs bit-identical). Simulated run: 24 steps with max completion length uniform in [64, 512] (23 distinct values), B 4, V 151936, T 1.0, so both variants start without cached binaries.
- **Perf**: bf16 logits, DAPO, beta 0.04; fwd+bwd via `torch.autograd.grad` on the logits, median of 7; extra peak excludes the logits themselves but includes the returned `dlogits`.

## Findings

1. **When it is correct, Liger sits exactly on the bf16 floor, while TRL-style bf16 eager is 70–90× off.**
   - Grad error equals the floor (0.0015–0.0019) for GRPO, BNPO, DR-GRPO, DAPO, CISPO, SAPO, beta 0, on-policy (`old_logp=None`), delta 1.5, bias-corrected KL, vLLM IS ratio (`(B,)`, `(B,1)` and `(B,L)` agree), sequence-level GSPO, and GSPO + delta + bias KL. Loss errors are 5e-8 to 1e-5, clip ratios match to 1e-9, and KL to 1e-7. In-place and out-of-place gradients are bit-identical.
   - The TRL-style bf16 path has a grad error of 0.12–0.14 for every clipped-surrogate variant (70–90× the floor; 0.016–0.019 for CISPO / SAPO) and loss errors of 0.2–6%. A bf16 log-prob near −7 is quantized to 2⁻⁵ ≈ 0.03, so the ratio `exp(logp − old)` is off by ~3%. That changes its value and which tokens are clipped. When the ratio is exactly 1 (on-policy) or averaged over the sequence (GSPO), it is only 2× the floor (0.004). An fp32 upcast reaches the floor too, but costs memory (finding 4).
2. **LUSPO's backward is wrong: it reads past the end of a buffer.** The `luspo` branch builds `dloss = dloss_input * seq_lens / (B·L)` with shape `(B, 1)` and passes its strides `(1, 1)` to a kernel that indexes `(B, L)`. Every token after the first in each row therefore reads unrelated memory. The forward is exact, but the gradient error was 8.7 in one run and 3.5e36 in another, depending on what sat after the buffer. Workaround: `reduce=False` plus a manual LUSPO reduction is on the floor (0.0016).
3. **With `delta < 1 + eps_high`, the backward is not the gradient of the forward** (0.49 error at delta 1.1, eps_high 0.28; the forward is exact). For `A < 0` and `coef_1` in `(delta, 1+eps_high]`, the min picks the `coef_2` branch, which still has gradient. The kernel's `loss2 >= loss1` test zeroes it. With delta above `1 + eps_high` (the intended setting, e.g. 1.5) the gradient is on the floor.
4. **Default `inplace=True` overwrites the logits with `dlogits`.**
   - After backward, 100% of the logits are replaced by the gradient (max |value| 0.003). On a leaf, `logits.grad` shares storage with `logits`. An entropy computed from the logits after backward reads 10.2 instead of 7.3.
   - An aux z-loss on the same logits built *before* the GRPO loss gives NaN / Inf `dhidden` / `dW`, because its backward runs after GRPO's and reads the clobbered logits. Built *after*, it is exact.
   - A second `retain_graph` backward is NaN. `inplace=False` fixes all of these at the same speed for one extra logits-sized buffer.
5. **`L` (and every scalar hyper-parameter) being `tl.constexpr` costs one Triton compile per new completion length.**
   - Each new `L` costs 610–670 ms (fwd + bwd compile) vs a warm call of 1–17 ms. Temperature 0.9 → 0.9000001, beta 0.04 → 0.05 / 0, and eps_high 0.28 → 0.3 each force another 620–820 ms compile.
   - In the simulated 24-step run, upstream compiled a pair for each of the 23 distinct lengths: 19.7 s total vs 0.17 s once cached (19.5 s of compile).
   - The runtime-`L` copy compiled 2 specializations (L divisible by 16 or not): 1.8 s total. Warm speed is unchanged (1.09 vs 1.13 ms at V 32000 / L 256; 14.3 vs 16.8 ms at V 151936 / L 777) and the results are bit-identical.
6. **Memory and speed: the fused path holds nothing extra, and only the in-place variant fits the largest shape.**
   - Qwen3 vocab (V 151936), B 8 × L 256: Liger fwd+bwd takes 9.6 ms with 0.05 MiB extra. TRL-style bf16 eager takes 49.6 ms with 1190 MiB, `torch.compile` fp32 22.5 ms with 1784 MiB, and fp32 eager 84 ms with 3564 MiB.
   - At B 8 × L 512, every eager / compiled variant runs out of memory under the 4.8 GB cap (Liger: 15.5 ms). At B 16 × L 512 (2.4 GB of logits), only in-place Liger runs (25.6 ms); `inplace=False` needs a second 2.4 GB buffer and runs out of memory.
   - Llama-3 vocab B 8 × L 512: 10.9 ms vs 37.9 ms (compile) and 69.9 ms (TRL-style).
   - For the no-grad old / ref logp pass, `fused_selective_log_softmax` takes 2.0–9.9 ms with ~0 extra memory, vs TRL-style rows at 12–25 ms with 0.7–1.3 GB, and fp32 upcast at 32 ms / 2.4 GB or out of memory.
7. **API edges.**
   - `fused_selective_log_softmax` defaults to `temperature=0.9`, and `triton_grpo_loss` defaults to `eps_high=0.4`. Calling it without a temperature gives log-probs 3.4% off a T = 1 policy. Switching `loss_type="cispo"` without raising `eps_high` caps the ratio at 0.4 and clips 53% of tokens (0% at eps_high 5).
   - Logits without the +1 position, `(B, L, V)` with `(B, L)` ids and no mask, run silently: row 0 is correct, rows 1–7 read misaligned ids (log-prob error 0.86–1.0). With a mask, the Python reduction raises a shape error. Nothing checks `logits.shape[1] == ids.shape[1] + 1`.
   - Strided `completion_ids` / `completion_mask` (e.g. `full_ids[:, -L:]`) fail a bare `assert` with no message. `fused_selective_log_softmax` handles them and the prompt slice correctly.
   - Bool / float / long masks and `(B,)` / `(B,1)` advantages are bit-identical. An all-masked row gets zero gradient, and an all-masked batch gives loss 0 with zero gradient.
   - `temperature=0` is not rejected (60% of gradients non-finite).

Takeaway: in bf16, use the Liger op (or an fp32 upcast you can afford) rather than a bf16 `log_softmax`, because the ratio quantization alone is 70–90× the gradient floor. Avoid `loss_type="luspo"` with `reduce=True` until its backward is fixed; reduce manually instead. Keep `delta > 1 + eps_high`. Pass `inplace=False` if anything else reads the logits after the GRPO backward. Pad completion lengths to a few buckets, or make `L` a runtime argument, to avoid ~0.6 s of compile per new length.

Full numbers: [results.md](results.md) / [results.json](results.json).
