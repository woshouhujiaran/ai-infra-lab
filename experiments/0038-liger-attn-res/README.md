# 0038 — Liger-Kernel Attention Residuals (`LigerAttnResFunction`)

- **Upstream**: [linkedin/Liger-Kernel](https://github.com/linkedin/Liger-Kernel) (submodule `upstream/Liger-Kernel`), imported unmodified from `src/`.
- **Component**: `src/liger_kernel/ops/attn_res.py` (`LigerAttnResFunction` / `attn_res_forward` / `attn_res_backward`) and `transformers/functional.py` (`liger_attn_res`). Kimi/Moonshot AttnRes: stack N block outputs, key = RMSNorm(V)·w_norm, scores = ⟨w_query, K⟩, α = softmax over depth, h = Σ α·V. One Triton program per token; backward `atomic_add`s into fp32 `dW_query` / `dW_norm`. Distinct from [0022](../0022-liger-rmsnorm) / [0023](../0023-liger-fused-add-rmsnorm) (per-token RMSNorm) and [0032](../0032-liger-softmax) (vocab Softmax).
- **Hardware**: RTX 4060 Laptop 8 GB, torch 2.14.1+cu126, memory capped at 60% by `lab/gpu_guard.py`. Peak allocated during the run 589.5 MiB.
- **Run**: `.venv\Scripts\python.exe experiments\0038-liger-attn-res\run.py` (~190 s with a warm Triton cache).

## Question

On an Ada laptop GPU, does Liger's fused depth-attention residual match an fp64 / eager reference across block counts and widths, where do NaN / atomic `dW` / `MAX_BLOCKS` padding / layouts bite, and what does the fused kernel buy in peak memory and latency versus an eager stack+softmax path?

## Setup

- **Numerics**: (N,B,T,D) ∈ {(4,2,64,512), (8,1,128,1024), (3,2,37,123), (16,1,32,2048)}; fp32 / fp16 / bf16. Relative L2 of h / dV / dWq versus fp64 for Liger, the upstream test's fp32-eager reference, and `torch.compile(eager)`.
- **Edges**: N = 1; identical blocks (uniform α); one dominated block; a single NaN / ±Inf in one block; five repeats of bf16 backward for `atomic_add` bit-identity; N ∈ {1,3,5,9,17,33,40} against `_get_max_blocks` padding.
- **Limits / layouts**: non-power-of-two D (123…4097) and wide D = 8192 / 16384; stride-2 last dim through `@ensure_contiguous` vs raw forward; flat `[N,B·T,D]`; functional wrapper; `retain_graph` second backward.
- **Memory**: held-after-forward and peak for Liger / eager / compile at N4×64×4096, N8×64×4096, N16×32×2048 bf16.
- **Bandwidth**: forward and fwd+bwd latency versus those shapes against eager / compile and a 128 MiB bf16 copy.

## Findings

1. **Liger tracks the cast floor; half-precision dV is slightly tighter than eager, while `torch.compile` sits on the floor.**
   - fp32 h / dV are ~6e-8–1.4e-7 versus fp64 (cast floor ~2.5e-8). fp16 h ~2.1–2.6e-4 (floor ~2.08e-4); bf16 h ~1.7–2.2e-3 (floor ~1.66e-3).
   - Eager matches Liger on h but is ~1.4× worse on dV / dWq in fp16/bf16. `torch.compile` hits the cast floor on h (bf16 1.66e-3) and is the closest of the three on half-precision grads.

2. **N = 1 / uniform / one-hot depth attention behave; NaN / ±Inf match eager; `atomic_add` dW is bit-deterministic here; `MAX_BLOCKS` padding is correct through N = 40.**
   - N = 1: h equals V[0] exactly (α = 1). Identical blocks: h matches the block (rel 6e-8) and all dV rows are identical. A block aligned with `w_query` gets α ≈ 0.99997 and h ≈ that block.
   - One NaN / +Inf / −Inf in a block: Liger and eager both keep `h_finite = dV_finite = 0.875` (the poisoned token's contributions go non-finite the same way — no silent NaN→0).
   - Five bf16 backwards: `dW_query` and `dW_norm` are bit-identical across runs on this GPU (unlike GroupNorm's atomics in 0035). `_get_max_blocks(N) = max(4, next_pow2(N))` covers N = 3…40 with h/dV within ~1e-7 of eager.

3. **Layouts are safe; raw forward already contiguifies after reshape; second `retain_graph` backward is bit-equal.**
   - Non-pow2 D (123, 768, 3072, 4097) and D = 8192 / 16384 all run; h matches eager near 0–3e-5, dV within bf16 noise (~3e-3).
   - Stride-2 V through the Function matches contiguous bit-exactly. Raw `attn_res_forward` also matches because it `reshape → .contiguous()` before the kernel (unlike 0036/0037 raw forwards). Flat `[N,B·T,D]` and `liger_attn_res` match the 4D Function (rel 0). A second `retain_graph` backward is bit-equal on dV.

4. **Fused kernel holds ~30× less after forward than eager and is ~8–17× faster end-to-end.**
   - Held after forward at N4 / N8 × 64 × 4096 bf16: Liger 0.50 / 0.50 MiB (α+rstd tiles) versus eager 14.5 / 28.5 MiB and compile 8.5 / 16.5 MiB. Peak 4.6 / 8.6 versus eager 28.5 / 56.5 and compile 16.5 / 32.5.
   - Forward latency at N8×64×4096: Liger 0.017 ms versus eager 0.251 ms (~15×) and compile 0.109 ms (~6.5×). Fwd+bwd 0.077 ms versus eager 1.33 ms (~17×) and compile 0.55 ms (~7×). Similar ratios hold across the other shapes (N4×512 through N4×8192).

Takeaway: AttnRes is a safe, large win over the eager depth-softmax residual on this laptop — floor-accurate in fp32, within half-precision noise in bf16/fp16 (compile is a hair closer), bit-stable `dW` atomics, correct `MAX_BLOCKS` padding, and roughly an order of magnitude less peak memory and latency. Poisoned blocks propagate like eager; prefer the Function / functional API (raw already contiguifies, so the usual stride footgun is absent here).

Full numbers: [results.md](results.md) / [results.json](results.json).
