# 0044 — Liger-Kernel fused linear KL (`LigerFusedLinearKLDivFunction`)

- **Upstream**: [linkedin/Liger-Kernel](https://github.com/linkedin/Liger-Kernel) (submodule `upstream/Liger-Kernel`, commit `1ab779f`), imported unmodified from `src/`.
- **Component**: `src/liger_kernel/ops/fused_linear_kl_div.py` (`LigerFusedLinearKLDivFunction` / `fused_linear_kl_div_forward` / `fused_linear_kl_div_backward`) + `transformers/fused_linear_kl_div.py`. Offline-distillation KL fused with the student LM head: BT is walked in chunks sized by `_CHUNK_MEM_CONST = 16` (independent of sm_89 vs Blackwell — unlike fused linear JSD's C=1 on Ada), a native-precision GEMM builds logits, and the Triton `kl_loss_and_grad` primitive upcasts in registers, writes KL(target || P) and overwrites the logits buffer with dL/dlogits. The teacher arrives as an explicit soft-label `(BT, V)` probability tensor (no teacher projection is fused), so that target still lives in HBM. Compared against a separate LM head + `F.kl_div`, a separate LM head + `LigerKLDivLoss` ([0028](../0028-liger-kl-div)), and a cast-after-matmul / fp32-projection ablation. Related to fused linear JSD ([0041](../0041-liger-fused-linear-jsd)).
- **Hardware**: RTX 4060 Laptop 8 GB (sm_89), torch 2.14.1+cu126, triton-windows 3.8.0, memory capped at 60% (4.8 GB) by `lab/gpu_guard.py`. Peak allocated 4.39 GB.
- **Run**: `.venv\Scripts\python.exe experiments\0044-liger-fused-linear-kl-div\run.py` (~2.2 min).

## Question

How accurate is the fused path vs fp64 when the GEMM stays in bf16/fp16 (unlike fused linear JSD's `out_dtype=float32`), especially late in offline distillation when teacher ≈ student? What does the default `chunk_mem_const = 16` buy vs the fused-CE floor of C=1, and how does soft-label target memory dominate the budget? How does it compare with separate LM head + KL / `torch.compile`? Which API edges are unsafe?

## Setup

- **Numerics**: chunked fp64 reference (loss, dX, dW with Liger's `1/n_non_ignore` normalization); fp32 / fp16 / bf16; T ∈ {1, 2}; reductions batchmean / mean / sum; 25% ignored labels; independent teacher (V = 8192) and a near teacher (V = 32003, soft labels from student head + 5% noise). "Floor" = rounding the fp64 gradient to the dtype.
- **Projection ablation**: BT 512, H 1024, V 32000; teacher = student head + eps·noise with eps ∈ {0.3, 0.03, 0.003} plus an independent teacher. Variants: fused native GEMM, separate cast-after-matmul (`.float()` after bf16/fp16 matmul), and an fp32-projection-then-KL baseline matching what fused JSD's `out_dtype` claims.
- **Chunking**: `_CHUNK_MEM_CONST` patched at runtime. dW accumulation error at BT 4096, H 1024, V 32000 for 1–32 chunks with `accum_dtype=None` (bf16 `addmm`) vs fp32.
- **Perf / memory**: bf16 offline-distillation heads Qwen3-0.6B (H 1024, V 151936) and Llama-3.2-1B (H 2048, V 128256), BT ∈ {1024, 4096}; fwd+bwd median of 3, held-after-forward and peak extra memory (both include the cloned student weight leaf and the soft-label target).

## Findings

1. **Native-precision GEMM matches cast-after-matmul and blows up late in distillation — fused KL does not get fused JSD's fp32 projection.**
   - With an independent teacher, bf16 fused and separate paths sit at ~6× the bf16 floor (dX 0.010 vs floor 0.00166 at V = 8192). fp32 is within ~1e-6 of fp64. fp16 `mean` underflows (dX / dW → 0.7–1) while `batchmean` / `sum` stay near the floor.
   - Late distillation (near teacher, eps 0.05) jumps to dX 0.145 (87× floor) for fused and separate alike. The projection ablation makes the cause clear: at eps 0.03 / 0.003, native GEMM / cast-after give dX 0.21 / 2.0 while an fp32 projection sits on the floor (0.0017). Loss is off by 2.8× (relative) at eps 0.003. Unlike [0041](../0041-liger-fused-linear-jsd), this op never uses `out_dtype=float32` — HBM logits stay in the input dtype and only the Triton KL kernel upcasts in registers.
   - fp16 late distillation is milder (dX 0.33 at eps 0.003 vs floor 0.056) but still far from the fp32-proj floor.

2. **Default `chunk_mem_const = 16` is the right Ada default; C=1 is launch-bound for large-V / small-H students.**
   - On Qwen3-0.6B (V/H ≈ 149) C=1 forces 128 chunks (8-row at BT 1024). Fwd+bwd is 759 ms vs 118 ms at the default C=16 (6.4×). C=8 already recovers most of it (129 ms). At BT 4096 the kernel is compute-bound past C=4 (~350 ms for C=4/8/16).
   - On Llama-3.2-1B, C=1/2 share a 32-chunk plan; default C=16 is 2.2× faster at BT 1024 (174 vs 387 ms) and ties at BT 4096 (~500 ms).
   - Soft-label target alone is 297 / 1187 MiB (Qwen BT 1024 / 4096) and 251 / 1002 MiB (Llama). Held after forward is ~598–1036 MiB for every fused constant — dominated by target + weight, not the transient chunk logits. Peak extra grows modestly with C (Qwen BT 4096: 628 → 907 MiB from C=1 to C=16).

3. **dW accumulation error grows mildly with chunk count under bf16 `addmm`.** At BT 4096 / H 1024 / V 32000, dW rel is 0.0154 at 32 chunks vs 0.0143 at 1 chunk (~9.3× / 8.6× floor). `accum_dtype=fp32` holds 0.0143 for any chunk count. Default C=16 already means only 2 chunks at this shape, so the growth is much smaller than fused JSD's sm_89 C=1 worst case.

4. **Against separate head + KL, only the fused path fits at BT 4096.**
   - Separate fp32 eager and separate + Liger KL both OOM at BT 4096 under the 4.8 GB cap. At BT 1024 they run: 179 / 175 ms on Qwen (vs fused default 118 ms) and 224 / 220 ms on Llama (vs 174 ms), but hold 1487–1510 MiB and peak at 3016–3269 MiB vs fused's ~600–1140 MiB held / peak.
   - `torch.compile` of the separate fp32 path matches fused default speed at BT 1024 (113 / 173 ms) with less held memory (596 / 757 MiB) — it fuses away the full logits tile — but still cannot run BT 4096 in this harness (not measured under the OOM of the eager separate path's sibling shapes; compile was only attempted at BT 1024).

5. **API edges.**
   - Backward rescales saved `grad_input` / `grad_weight` in place (`element_mul_kernel`), same trap as fused JSD: a second `retain_graph` backward of `3·loss` returns 9× instead of 3×, and a backward of `2·loss` followed by `loss.backward()` returns 2× for the unit call. A single backward, scaled or not, is exact. Snapshotting the first grad tensor before a later backward shows the saved buffer itself is not mutated when `x.grad` is cleared — the rescale hits the Function's saved tensors.
   - All labels ignored → loss 0 and zero grads. `reduction='none'` raises. `temperature=0` asserts. 2-D labels raise. Non-contiguous target, zero-prob rows under `eps`, weight without grad, row-strided student input, and `labels=None` all match the reference.
   - No T² compensation (dX norm at T = 2 is 0.16× T = 1).

Takeaway: for offline soft-label distillation on an 8 GB Ada GPU, use the fused op with the default `chunk_mem_const=16` (do not inherit fused-CE's C=1). Prefer `accum_dtype=torch.float32`. Expect bf16 accuracy to collapse once teacher ≈ student unless you project logits in fp32 yourself — this fused KL path does not. Soft-label `(BT, V)` memory is the real budget; never reuse the graph with `retain_graph` and a scaled loss.

Full numbers: [results.md](results.md) / [results.json](results.json).
