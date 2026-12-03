# 0036 — Liger-Kernel modulated RMSNorm (`LigerModulatedRMSNormFunction`)

- **Upstream**: [linkedin/Liger-Kernel](https://github.com/linkedin/Liger-Kernel) (submodule `upstream/Liger-Kernel`), imported unmodified from `src/`.
- **Component**: `src/liger_kernel/ops/modulated_rms_norm.py` (`LigerModulatedRMSNormFunction` / `modulated_rms_norm_forward` / `modulated_rms_norm_backward`) and `transformers/modulated_rms_norm.py` (`LigerModulatedRMSNorm`). AdaLN-style fusion `y = (1 + scale) * RMSNorm(x) + shift`. `scale` / `shift` broadcast by row count: per token (`rows_per_modulation == 1`, plain store), per batch, or one global row (`tl.atomic_add` into an fp32 buffer, then cast back). Distinct from [0022](../0022-liger-rmsnorm) (no modulation).
- **Hardware**: RTX 4060 Laptop 8 GB (24 SMs), torch 2.14.1+cu126, triton-windows 3.8.0, memory capped at 60% by `lab/gpu_guard.py`. Peak allocated 896 MiB.
- **Run**: `.venv\Scripts\python.exe experiments\0036-liger-modulated-rms-norm\run.py` (25 s with a warm Triton cache; the first process in this session took 112 s, almost all of it kernel compile).

## Question

On an Ada laptop GPU, where does fused modulated RMSNorm stop matching an fp64 reference, and what does the broadcast atomic and the in-place backward cost against a separate Liger RMSNorm plus an affine, eager PyTorch, and `torch.compile`?

## Setup

- **Numerics**: B = 2, T = 32, H = 128 (plus H = 100); fp32 / fp16 / bf16; casting `llama` / `gemma` / `none`; gemma offsets 0 and 1; scale broadcast per token, per batch, and global. Relative L2 of Y / dX / dScale versus fp64, against a dtype-native eager and an fp32-upcast eager (the cast floor).
- **Reduction**: x = w = dy = 1, scale = shift = 0, T = 3000, one batch row. Per-batch atomic sum versus fp64 and versus that sum rounded to the dtype; the per-token store of the same pattern.
- **Agreement**: identical scale values as `(B, H)` versus `(B, T, H)`, T = 512. Per-token dScale summed in fp32 versus the atomic row.
- **Determinism**: 6 backwards. One row per SM into a single global scale (24 programs), a realistic per-batch shape (2 × 1024 × 256), and a per-token store. fp32 and bf16.
- **in_place**: signature defaults; a contiguous `grad_output`; a second `retain_graph` backward; a stride-2 `grad_output`.
- **Layouts**: stride-2 x and scale through the autograd wrapper; `(B, 1, H)`, 2D, and 4D; the raw forward on a stride-2 x; a scale whose rows do not divide the token count; the module versus the function; `elementwise_affine=False`; fp32 scale with bf16 x.
- **Limits / edges**: H = 65536 and 65537; a backward launched with `BLOCK < H`; `scale = -1`; a single NaN or Inf; fp16 `none` at large |x|.
- **Fusion / speed**: fused versus Liger RMSNorm then `(1+scale)*y+shift`, including the plain RMSNorm block kernel (T = 32768, H = 128). Peaks at DiT-XL / SD3 / Flux. Bandwidth at B = 2, T = 2048, H = 256 … 4097 against a 128 MiB bf16 copy.

## Findings

1. **fp32 matches fp64. fp16 and bf16 land about 1.7× above the cast floor, and an fp32-upcast eager is the thing that sits on the floor.**
   - fp32 Y / dX are 6.3e-8–7.5e-8 versus fp64 for every casting mode, both gemma offsets, and all three broadcasts. The cast floor is ~2.5e-8.
   - fp16 Y is 3.3e-4–3.8e-4 (floor ~2.05e-4). bf16 Y is 2.68e-3–3.02e-3 (floor ~1.65e-3). The fp32-upcast eager equals that floor in every half-precision cell. Liger is another ~3.1e-3–3.5e-3 away from the upcast result: the kernel casts the normalized row back to the input dtype before the weight and the `(1+scale)` multiply, so it is not "compute in fp32, round once."
   - A dtype-native eager is worse (bf16 Y ~4.1e-3–4.7e-3). `none` makes bf16 dX worse still (4.3e-3 versus gemma's 2.8e-3). Dropping the shift, dropping the weight, or using H = 100 stays in the same band.
   - fp16 `none` breaks once activations get large. At max |x| = 29, Y is still 3.4e-4. At max |x| = 235, Y / dX relative error are 0.99 / 1.0, while `llama` (mean-square in fp32) stays at 3.7e-4. bf16 `none` is fine at the same magnitude (2.8e-3): fp16's 65504 is the limit, not bf16's.

2. **The broadcast gradient really does sum in fp32. A bf16 atomic would have stalled; this one returns 3008.**
   - x = w = dy = 1, scale = 0, T = 3000, one shared scale row. fp16 dScale is 3000 (rel 5e-7, and it matches the rounded reference exactly). fp32 dScale is 2999.9998 (rel 4e-7). The per-token store of the same inputs averages 1.0, not 3000, so the store path is not secretly reducing.
   - bf16 dScale averages 3008. The fp64 sum is 3000 × rsqrt(1+ε) ≈ 2999.9985, which rounds to 2992; relative error versus that rounded value is 0.0053. `llama` casts the normalized ones to bf16 before the multiply, rsqrt(1+ε) collapses to 1, each term is exactly 1, and the fp32 sum 3000 rounds to 3008 (the bf16 tie between 2992 and 3008). The reduction did not stall. A bf16 atomic adding 1.0 would have stopped near 256.
   - When the same scale is stored per token and summed in fp32, fp32 agrees with the atomic row to 4e-7. bf16 disagrees by 1.7e-3, because each per-token dScale was rounded to bf16 before the sum. Y and dX of the two broadcasts are bit-identical in fp32, fp16, and bf16.

3. **fp32 atomics move in the last bits. bf16 hides it. Y, dX, and dW never move.**
   - Across 6 repeats, Y / dX / dW are bitwise identical for every shape and dtype.
   - Per-token dScale and dShift (a store) are bitwise identical in fp32.
   - The atomic path is not. One program per SM into a single fp32 scale row: max-abs pairwise 3.9e-7 (2.0e-7 of the peak element). A per-batch 2 × 1024 × 256 fp32 row: max-abs 1.3e-5 on dScale and 7.6e-6 on dShift, which is 5e-7 of the peak element. The same shapes in bf16 are bitwise identical: the final cast is coarser than the atomic noise.

4. **Default `in_place=True` is what the module prints, and it aliases `grad_output`.**
   - `LigerModulatedRMSNormFunction` and `LigerModulatedRMSNorm` both default the flag to True. `extra_repr` shows `in_place=True`. The first backward matches an out-of-place backward exactly (rel 0) and `x.grad` is the same storage as the contiguous `dy`.
   - A second `retain_graph` backward that reuses that buffer is 2.06× off.
   - A stride-2 `dy` is copied by `@ensure_contiguous`, so the neighboring canary is untouched and dX matches (rel 0). `in_place=False` leaves `dy` unchanged.

5. **The autograd wrapper is layout-safe. The raw forward is not, and it does not raise.**
   - Stride-2 x, stride-2 scale, scale shaped `(B, 1, H)`, a flattened 2D input, and a 4D input all come back at the bf16 floor (Y rel 2.5e-3–2.9e-3). The module matches the function bit-exactly, including `elementwise_affine=False` against `W=None`. An fp32 scale on bf16 x runs: Y stays bf16 (rel 2.3e-3) and dScale stays fp32.
   - `modulated_rms_norm_forward` on a last-dimension stride of 2 does not raise. `view(-1, H)` keeps that stride, and the kernel only receives the row stride, so columns are read at +0, +1, +2, …. Relative error versus the contiguous call is 1.39 (max abs 9.7). A scale with 3 rows and 32 token rows raises `AssertionError: Scale rows must divide hidden state rows`.
   - H = 65536 runs (Y within 3.1e-3 of the fp32 upcast). H = 65537 raises from `calculate_settings` (`n = 65537 exceeds ... blocksize = 65536`), not from the backward's "64KB" check. That check is `n_cols > BLOCK_SIZE` with the message `feature dim >= 64KB`; calling the backward with BLOCK = 32 on H = 128 produces it. The public function never gets there for an oversized H.

6. **Fusing the affine is closer to fp64 than storing the RMSNorm and modulating after, and dW / dScale match the unfused path exactly.**
   - At 2 × 128 × 1536 bf16, fused versus separate Liger RMSNorm + `(1+scale)*y+shift`: Y rel 0.00327, dX rel 0.00285, dW rel 0, dScale rel 0. Fused Y is 0.00294 from fp64; the separate path is 0.00373. The extra rounding is the bf16 RMSNorm output that the separate path multiplies by `(1+scale)`.
   - Forcing the plain RMSNorm row kernel, or letting T = 32768, H = 128 take the block kernel, changes the fused-versus-separate Y gap only in the 8th digit (0.00327823 versus 0.00327822). The gap is the fusion, not which RMSNorm kernel ran.
   - `scale = -1`, `shift = 0.25` returns 0.25 exactly (max abs 0), so the kernel really computes `(1+scale)`, not `scale * rms`. A zero input matches fp64 on Y (rel 0). One NaN in x poisons its row (finite fraction 0.96875 = 1 − 64/2048). One +Inf poisons only that cell on Y (finite 0.99951) but the whole row of dX (0.96875): the row's rstd collapses and the Inf cell becomes NaN. One NaN in `scale[0, 0]` spoils that channel for every token in the batch on Y (finite 0.9922) and every row of that batch on dX (finite 0.5).

7. **Forward runs at the copy ceiling. In-place peak is one activation below `torch.compile`.**
   - A 128 MiB bf16 copy measures 226.8 GB/s. Per-batch forward at B = 2, T = 2048: 137 GB/s at H = 256, 207 at 1024, 215 at 1536 (0.117 ms), 223 at 2048, 228 at 3072 (0.221 ms), 226 at 4096. Eager stays at 15–16 GB/s (3.20 ms at H = 3072, 14× slower). H = 4097 pads to a block of 8192 and drops to 162 GB/s; Y is still within 3.4e-3 of the fp32 upcast, so the mask is right and the padding is the cost. Per-token scale at H = 1536 reads scale and shift at full length: 0.235 ms versus 0.117 ms for the per-batch broadcast.
   - Peaks, which did not move across repeats. DiT-XL `(2, 1024, 1152)`, SD3 `(2, 4096, 1536)`, Flux `(1, 4096, 3072)`, bf16, per-batch scale. In-place backward peak is 9.1 / 48.2 / 48.3 MiB. Out-of-place and `torch.compile` are 13.6 / 72.2 / 72.3 MiB (one extra activation). Separate RMSNorm-plus-affine is 40.5 / 138 / 138 MiB. Eager fp32-upcast is 81 / 354 / 354 MiB.
   - At the Flux element count (12.6M bf16), eager forward+backward was 10–12 ms across runs. The bandwidth bench's forward+backward at the same count is 0.60 ms. `torch.compile` sits between them and keeps the out-of-place peak. The first launch of H = 1536 in a fresh process was 0.26 s, then 0.22 ms (~1200×); with the Triton cache warm the same launch is a few milliseconds (the number recorded in `results.json`).

Takeaway: use it in bf16 or fp16 with the default `llama` cast. The output is a bit above the cast floor because `(1+scale)` happens after the row is cast back, and that is still closer to fp64 than an unfused RMSNorm plus a bf16 affine. Broadcast dScale/dShift are a real fp32 sum (a constant 3000 lands on 3008, not on a stalled bf16 partial) with last-bit noise that bf16 erases. Do not reuse a contiguous `grad_output`, and do not call the raw forward on a non-contiguous row: it returns a wrong tensor and does not raise. `none` in fp16 overflows once |x| reaches a few hundred.

Full numbers: [results.md](results.md) / [results.json](results.json).
