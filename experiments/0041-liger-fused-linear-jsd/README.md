# 0041 — Liger-Kernel fused linear JSD (`LigerFusedLinearJSDFunction`)

- **Upstream**: [linkedin/Liger-Kernel](https://github.com/linkedin/Liger-Kernel) (submodule `upstream/Liger-Kernel`, commit `1ab779f`), imported unmodified from `src/`.
- **Component**: `src/liger_kernel/ops/fused_linear_jsd.py` (`LigerFusedLinearJSDFunction` / `fused_linear_jsd_forward` / `fused_linear_jsd_backward`) + `transformers/fused_linear_jsd.py`. Distillation JSD fused with the student LM head: BT is walked in chunks, both heads are projected straight into fp32 logits (`torch.mm(..., out_dtype=float32)` on torch ≥ 2.8), the Triton JSD kernel (0025) runs per chunk, and dX / dW are folded into `grad_input` / `grad_weight` during the forward. The chunk count is `ceil(V / (chunk_mem_const · H))`, with `chunk_mem_const = 1` below Blackwell (8 on sm_100, 16 on sm_103). Compared against the `chunked_loss` variant (`LigerFusedLinearJSDLoss`), against a separate LM head + eager JSD, and against a separate LM head + Liger JSD ([0025](../0025-liger-jsd)).
- **Hardware**: RTX 4060 Laptop 8 GB (sm_89), torch 2.14.1+cu126, triton-windows 3.8.0, memory capped at 60% (4.8 GB) by `lab/gpu_guard.py`. Peak allocated 4.86 GB.
- **Run**: `.venv\Scripts\python.exe experiments\0041-liger-fused-linear-jsd\run.py` (~2.5 min).

## Question

How accurate is the fused path vs fp64, and how much of that comes from the new `out_dtype=float32` projection vs the old cast-after-matmul path, especially late in distillation when teacher ≈ student? What does `chunk_mem_const = 1` (every non-Blackwell GPU) cost in speed on a laptop, and how does memory scale with the constant? How does the fused op compare with separate LM head + JSD and with `chunked_loss`? Which API edges are unsafe?

## Setup

- **Numerics**: chunked fp64 reference (loss, dX, dW with Liger's `1/n_non_ignore` normalization); fp32 / fp16 / bf16; beta ∈ {0, 0.1, 0.5, 1}, T ∈ {1, 2}; 25% ignored labels; independent teacher (V = 8192, H_s 256 / H_t 384) and a near teacher (V = 32003, teacher head = student head + 5% noise). "Floor" = rounding the fp64 gradient to the dtype.
- **out_dtype**: BT 512, H 1024, V 32000, beta 0.5; teacher = student head + eps·noise with eps ∈ {0.3, 0.03, 0.003} plus an independent teacher. The cast-after path is selected by setting the module flag `_MM_SUPPORTS_OUT_DTYPE = False` at runtime; autocast(bf16) with fp32 heads is also tested.
- **Chunking**: the constant is forced by patching `_max_capability` / `_CHUNK_MEM_CONST_B200`. dW accumulation error at BT 4096, H 1024, V 32000 for 1–32 chunks with `accum_dtype=None` (bf16 `addmm_`) vs fp32.
- **Perf / memory**: bf16 distillation heads Qwen3-0.6B ← 1.7B (H 1024 / 2048, V 151936) and Llama-3.2-1B ← 3B (H 2048 / 3072, V 128256), BT ∈ {1024, 4096}; fwd+bwd median of 3, held-after-forward and peak extra memory (both include the cloned student weight leaf).

## Findings

1. **The fp32-output projection is what makes the fused op accurate in bf16, and it matters most late in distillation.**
   - Fused Liger bf16 sits at 1.2–1.7× the bf16 floor for dX (0.0020–0.0028) and 2–4× for dW (0.0035–0.0069) for every beta / T / shape tested, and stays there as the teacher approaches the student (dX 0.0023–0.0024 at eps 0.3 → 0.003).
   - The old cast-after-matmul path, which is exactly what a hand-written `(x @ W.T).float()` does, is 8× the floor with an independent teacher (dX 0.013), 0.032 at eps 0.3, 0.31 at eps 0.03, and 2.0 at eps 0.003, where the loss is off by 3.2× (relative). With the near teacher in the numerics table, a separate fp32-eager JSD has dX error 0.16–0.21 vs Liger's 0.0024. An fp32-input eager run reaches ~5e-6, so the error is entirely the bf16 rounding of the logits.
   - Under `autocast(bf16)` with fp32 heads, Liger falls back to the cast-after path and gives the same errors (0.31 at eps 0.03).
   - fp16 gains little: the fp16 dX floor itself reaches 0.003–0.43 in most cases because the `1/n`-scaled gradients underflow in fp16. Out_dtype vs cast-after is 0.0757 vs 0.0756 for the independent teacher and 0.30 vs 0.48 at eps 0.003.
   - fp32: every variant's gradients are within 1e-6–7e-5. Liger is 1.3e-5 on the near teacher vs 4e-5 for eager.

2. **The `chunked_loss` variant (`LigerFusedLinearJSDLoss`) is much less accurate in half precision.** It keeps bf16 / fp16 logits and log-softmax. bf16 dX error is 0.013–0.16 with an independent teacher (vs Liger's 0.002–0.003) and 0.22–4.1 with the near teacher. Its loss is off by up to 2.5× (relative) on the near teacher, 4.2× at eps 0.03 and 23× at eps 0.003. Its loss definition matches the ops version (fp32 errors agree with eager).

3. **`chunk_mem_const = 1` on non-Blackwell GPUs makes the op launch-bound for large-vocab, small-H students.**
   - On Qwen3-0.6B (V/H ≈ 149) sm_89 always uses 128 chunks, i.e. 8-row chunks at BT 1024. Fwd+bwd takes 1098 ms vs 233 ms at constant 16 (4.7×) and 1281 vs 691 ms at BT 4096 (1.85×). Constant 4 recovers most of it at BT 4096 (703 ms) and constant 8 at BT 1024 (249 ms).
   - On Llama-3.2-1B, `next_power_of_2` rounding makes constants 1 and 2 the same plan (32 chunks). Constant 4 is 1.5× faster at BT 1024 and gives no gain at BT 4096.
   - Transient memory is about 9 fp32 `(chunk, V)` buffers. Peak extra memory grows from 776 MiB at constant 1 to 1277 / 1945 / 3280 MiB at constants 4 / 8 / 16 (Qwen, BT 4096). At Llama BT 4096, constants 8 and 16 run out of memory under the 4.8 GB cap. The Blackwell constants are therefore unsafe on an 8 GB card at long BT, and a chunk-logits byte budget would be the better knob than the GPU type.

4. **With the default `accum_dtype=None`, dW error grows with the chunk count.** dW is accumulated with a bf16 `addmm_` per chunk: 0.0067 at 32 chunks (4.0× floor), down to 0.0023 with a single chunk. With `accum_dtype=fp32` it stays at 0.0023 for any chunk count. sm_89's many small chunks are the worst case for this.

5. **Against the separate head + JSD baselines, only the fused paths fit.**
   - A separate fp32 eager head + JSD and its `torch.compile` version both run out of memory already at BT 1024 on both heads under the cap.
   - Separate head + Liger JSD runs at BT 1024 at about the speed of the best fused constant (227 vs 233 ms on Qwen, 301 vs 288 ms on Llama). It holds 1487 vs 597 MiB after the forward, peaks at 2675 vs 1265 MiB, and runs out of memory at BT 4096.
   - `chunked_loss` with its default `chunk_size=1024` runs out of memory at every shape. `num_chunks = BT // 1024` means it does not chunk at all below BT 2048. With `chunk_size=128` it runs: 248 / 714 ms on Qwen (≈ fused constant 8 / 4) and 366 / 902 ms on Llama, with a peak of 972–1570 MiB, but with the precision of finding 2.

6. **API edges.**
   - The backward rescales the saved `grad_input` / `grad_weight` in place (`element_mul_kernel`). A second `retain_graph` backward of `3·loss` returns 9× the gradient instead of 3× (rel error 2.0), and a backward of `2·loss` followed by `loss.backward()` returns 2× for the unit call. A single backward, scaled or not, is exact.
   - All labels ignored: loss 0 and zero gradients (an eager mean is NaN).
   - Teacher tensors that require grad silently get `None` gradients.
   - beta outside [0, 1] is not validated (loss NaN, 79% of dX non-finite). `temperature=0` through the Function gives an all-NaN result; only the Module asserts.
   - 2-D labels are rejected; row-strided student input, an fp32 teacher with a bf16 student, and `shift_labels=None` all match the reference.
   - There is no T² compensation (dX norm at T = 2 is 0.83× T = 1).

Takeaway: on an 8 GB non-Blackwell GPU, use the ops `LigerFusedLinearJSD` (not `chunked_loss`) in bf16 on torch ≥ 2.8 with bf16 heads, not fp32 heads under autocast, so the fp32-output projection is used. Pass `accum_dtype=torch.float32`. For large-V / small-H students, raise `chunk_mem_const` to 4–8 when memory allows (up to 4.7× faster). Never reuse the graph with `retain_graph` and a scaled loss.

Full numbers: [results.md](results.md) / [results.json](results.json).
