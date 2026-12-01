# 0034 — Liger-Kernel PolyNorm (`LigerPolyNormFunction`)

- **Upstream**: [linkedin/Liger-Kernel](https://github.com/linkedin/Liger-Kernel) (submodule `upstream/Liger-Kernel`), imported unmodified from `src/`.
- **Component**: `src/liger_kernel/ops/poly_norm.py` (`LigerPolyNormFunction` / `poly_norm_forward` / `poly_norm_backward`) and `transformers/poly_norm.py` (`LigerPolyNorm`). PolyNorm is `y = w0·rms(x³) + w1·rms(x²) + w2·rms(x) + b` with `rms(u) = u · rsqrt(mean(u²) + ε)` (PolyCom). The forward kernel keeps the powers in the input dtype and caches three fp32 rstds per row; the backward kernel casts `x` and `dY` to fp32 and applies the closed form. Distinct from [0022](../0022-liger-rmsnorm) (one RMS, per-channel weight).
- **Hardware**: RTX 4060 Laptop 8 GB, torch 2.14.1+cu126, triton-windows, memory capped at 60% by `lab/gpu_guard.py`. Peak allocated 1344 MiB.
- **Run**: `.venv\Scripts\python.exe experiments\0034-liger-poly-norm\run.py` (81 s).

## Question

On an Ada laptop GPU, where does PolyNorm's input-dtype power path and closed-form backward stop matching an fp64 reference, and what does the fused kernel cost against eager PyTorch and `torch.compile`?

## Setup

- **Numerics**: T = 256, H = 1024 (plus H = 768 / 2049); fp32 / fp16 / bf16; activation scales 0.5 and 2; weights at the PolyCom init `(1/3, 1/3, 1/3)` and random. Relative L2 of Y / dX / dW / dB vs fp64 autograd, against dtype-native eager and an fp32-upcast eager.
- **rstd cache**: forward rstd of `x³` / `x²` / `x` vs a dtype-native reduction and vs powers formed in fp32.
- **Scale sweep**: fp16 / bf16 / fp32, randn scales 0.5–128 (max `|x|` 1.9–477), plus one planted outlier.
- **Constant rows** (fp32, `dY = 1`): fills `1 … 4e6` with weights that isolate p = 1, 2, 3. Reports absolute dX, because the true gradient cancels toward 0 and relative L2 explodes. A reassociated fp32 product (`rstd * sum(dY · x^p)` before the extra `rstd`s) is the control.
- **in_place**: signature defaults vs the class docstring; caller `grad_output` alias; `retain_graph` second backward; two sequential backwards on one dy buffer; a non-contiguous dy.
- **Layouts**: row-strided / transposed / 3D / strided weight through the autograd wrapper; the raw `poly_norm_forward` on those layouts; a padded output canary on the kernel.
- **dB**: sum of ones at 1024×1023 and 512×512.
- **Limits / bandwidth**: H = 1 … 65537; bf16 bandwidth at T = 4096, H = 256 … 8192, against a copy ceiling.

## Findings

1. **fp32 matches fp64; bf16 sits just above the cast floor; fp16 breaks as soon as any `|x|` exceeds ~6.**
   - fp32 Y / dX are 4e-8–8e-8 / 7e-8–1e-7 vs fp64 (the cast floor is 2.5e-8) at scales 0.5 and 2, init and random weights.
   - bf16 Y is 1.86e-3 from max `|x|` 1.9 through 477, about 1.13× the 1.65e-3 cast floor. Dtype-native eager is worse (2.4e-3 at scale 0.5, 4.8e-3 for random weights at scale 2). An fp32 upcast of the same bf16 input lands on the floor.
   - fp16 is on its 2.1e-4 floor at max `|x|` 1.9–3.7. At max `|x|` 7.5 (scale 2) Y / dX relative error jump to 0.23 / 0.52, and at max `|x|` 30 they are 0.35 / 0.70. From max `|x|` 60, 1.4% of Y is non-finite, 20% at 119, 75% at 477. The fp32 upcast of those same fp16 inputs stays at 2.1e-4 the whole way. fp16's max is 65504, so `(x³)²` overflows once `|x| ≳ 65504^(1/6) ≈ 6.3`. At scale 8 the cached rstd of `x³` and `x²` is 0 — identical to the fp16 reduction, and relative error 1 against the fp32-power rstd — while the plain `x` rstd is still within 1.9e-4 of fp32.

2. **A constant row at `|x| = 1e5` leaves a 1.2e-5 dX where fp64 cancels to 0. Liger matches fp32 eager; the parenthesized `rstd³` is a subnormal.**
   - At `|x| = 1` the closed form is right: dX agrees with fp64 within 3–7% (absolute ~1e-6).
   - The p = 1 branch keeps cancelling through `|x| = 1e6` (residual ≤ 1e-12).
   - The p = 3 branch does not. At `|x| = 1e5`, `rstd(x³)³` is the fp32 subnormal `1.4e-45`. Liger and fp32 eager both return `|dX| = 1.204e-5` (0.40 of the uncancelled `3·x²·rstd` term) and fp64 returns 0. Forward Y is still exact. At `|x| = 3e5` and `1e6`, `rstd³` is 0 and `|dX|` is the entire first term (ratio 1.0): `1.0e-5` and `3.0e-6`.
   - Multiplying `rstd * sum(dY · x^p)` before the remaining `rstd`s, still in fp32, restores the cancellation: absolute dX error 0 at `1e5`, and `1.8e-12` / `4.5e-13` at `3e5` / `1e6`. This is an fp32 range limit of that product, shared with PyTorch eager, not a Triton-only mis-derivation. Relative L2 at the smaller fills is not meaningful — the reference dX is already ~1e-9 to 0, and absolute residuals there are ≤ 1e-8.

3. **Default `in_place=True` overwrites the caller's `grad_output`. The module docstring says the default is False.**
   - `LigerPolyNorm`, `LigerPolyNormFunction`, and `liger_poly_norm` all default the flag to True. A default backward mutates a contiguous `dy` and aliases `x.grad` to that storage; `in_place=False` leaves `dy` unchanged.
   - A second `retain_graph` backward that reuses the same `dy` is 7.21× off. The first backward, saved before the reuse, matches the out-of-place gradient exactly, and an out-of-place second backward matches the first.
   - Two sequential backwards that share one `dy` buffer also clobber the first `x.grad`, because that grad is the buffer. A non-contiguous `dy` is copied by `@ensure_contiguous`, so the view and the neighbouring canary stay intact and dX matches (rel 0).

4. **The autograd wrapper is layout-safe. The raw forward is not. H = 65536 runs; H = 65537 is rejected.**
   - Row-strided x, a transpose, a 3D view, and a stride-2 weight are bit-exact through `LigerPolyNormFunction`. `LigerPolyNorm` matches the function bit-exactly on Y / dX / dW / dB.
   - `poly_norm_forward` itself has no stride loop: a stride-2 weight is rel 0.52 off, and a transposed input is rel 0.90 off, with no exception. Launching the kernel into a Y buffer with 8 padding columns leaves the canary untouched and matches the wrapper bit-exactly.
   - `calculate_settings` accepts H = 65536 (BLOCK 65536, 32 warps). On this GPU that forward+backward matches an fp32 upcast within 2.2e-3 / 1.5e-3 (bf16, T = 2). H = 65537 raises `RuntimeError` before launch. Odd widths (H = 768, 2049) are on the bf16 floor. Grads are bit-identical across 6 repeats in fp32 and bf16. `backward(create_graph=True)` does not raise; a Hessian was not evaluated.
   - Summing a `dy` of ones: fp32 dB is the exact integer 1,047,552. bf16 rounds once at the end, to 1,048,576 (off by 1024, the same value eager stores). fp16 dB is Inf for both, because 1.05e6 exceeds 65504. A 512×512 sum (262144 = 2^18) is exact in bf16.

5. **Forward runs at the copy ceiling and is far ahead of eager on the backward too.**
   - A bf16 copy measures 228 GB/s. Liger forward is 130 GB/s at H = 256 and 216–227 GB/s for H ≥ 1024 (227 at H = 8192). In-place and out-of-place forward match; the flag only changes the backward. H = 2049 is 206 GB/s against 219 at H = 2048.
   - At T = 4096, H = 8192: forward 0.59 ms vs eager 10.4 ms (17×). `torch.compile(eager)` reaches 221 GB/s there (about 0.61 ms) but the forward+backward stays at 29.2 ms vs Liger 2.63 ms (11×) and vs eager 42.5 ms (16×). Compile catches the forward and still materializes the three power-RMS graphs; the Triton launch does both in one kernel.
   - First launch of a new H is a compile, not an autotune: 0.26–0.51 s, then 0.15–0.32 ms (800–2000×). At 8192×4096 bf16, eager's extra peak is 576 MiB and Liger's is 64–80 MiB.

Takeaway: use PolyNorm in bf16 or fp32. In bf16 it is slightly above the cast floor and, once the kernel is compiled, copies at memory bandwidth — about 16× an eager forward+backward. Do not use fp16 once activations can exceed ~6: the cubic and square branches overflow in the input dtype, and an fp32 upcast of the same values is fine. The closed form matches fp32 eager, including where both fail to cancel on a huge constant row (`|x| ~ 1e5` on the cubic branch); forming `rstd * sum(dY · x^p)` first fixes that in fp32. Treat the documented `in_place` default as True, and do not reuse `grad_output` after a backward.

Full numbers: [results.md](results.md) / [results.json](results.json).
