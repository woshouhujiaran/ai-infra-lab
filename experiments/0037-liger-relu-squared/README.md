# 0037 — Liger-Kernel ReLU² (`LigerReLUSquaredFunction`)

- **Upstream**: [linkedin/Liger-Kernel](https://github.com/linkedin/Liger-Kernel) (submodule `upstream/Liger-Kernel`), imported unmodified from `src/`.
- **Component**: `src/liger_kernel/ops/relu_squared.py` (`LigerReLUSquaredFunction` / `relu_squared_forward` / `relu_squared_backward`) and `transformers/relu_squared.py` (`LigerReLUSquared`). Elementwise `relu(x)²`, patched into Nemotron as `ACT2FN["relu2"]`. One Triton program per row; `BLOCK_SIZE = next_power_of_2(H)` via `calculate_settings` (raises above 65536). Backward writes into a fresh buffer (out-of-place, unlike SwiGLU/GeGLU). Distinct from [0021](../0021-liger-swiglu) / [0029](../0029-liger-geglu).
- **Hardware**: RTX 4060 Laptop 8 GB, torch 2.14.1+cu126, memory capped at 60% by `lab/gpu_guard.py`. Peak allocated during the run 2432 MiB (bandwidth sweep).
- **Run**: `.venv\Scripts\python.exe experiments\0037-liger-relu-squared\run.py` (~75 s with a warm Triton cache).

## Question

On an Ada laptop GPU, does Liger's Nemotron `relu2` kernel match an fp64 reference and dtype-native eager / `torch.compile`, where do NaN / fp16 overflow / strided inputs diverge, and what does it buy in peak memory and bandwidth at Nemotron-ish intermediate widths?

## Setup

- **Numerics**: T = 2048, H = 4096; fp32 / fp16 / bf16; input scales 0.5 / 1 / 4 / 16. Relative L2 of Y / dX versus fp64 for Liger, `F.relu(x).square()`, `relu*relu`, fp32-upcast eager, and `torch.compile`, against the cast floor.
- **Edges**: exact zeros (subgradient), all-negative rows, mixed-sign bf16, a single NaN / ±Inf, fp16 rows with max |x| up to 400 (past √65504 ≈ 256).
- **Limits / layouts**: H = 65536 / 65537; stride-2 last dim through the `@ensure_contiguous` Function versus the raw forward; Module / functional wrappers; 3D inputs; transposed inner dims.
- **Memory**: held-after-forward and peak for Liger / eager / `torch.compile` at (2048, 4096), (1024, 11008), (512, 16384) bf16.
- **Bandwidth**: forward and fwd+bwd GB/s versus H = 1024 … 65536 against eager / compile and a 128 MiB bf16 copy.

## Findings

1. **Liger sits on the cast floor and matches eager / compile for every dtype and scale tested.**
   - fp32 Y / dX are 2.5e-8 versus fp64 (the cast floor). fp16 is 2.06e-4 / 2.07e-4; bf16 is 1.64e-3 / 1.65e-3. `y_vs_floor` / `dx_vs_floor` are 0 for Liger, `F.relu.square`, the fp32-upcast path, and `torch.compile` in every cell.
   - A two-mul `relu(x)*relu(x)` is the same on Y; its fp16 dX drifts from the floor by at most ~3e-8 (rounding of the product), which Liger's `2 * relu(x)` form does not.

2. **`tl.maximum` turns a NaN into a silent 0; ±Inf match eager.**
   - One NaN in x: eager keeps it (`y_finite` = 0.9995 = 1 − 1/2048). Liger returns `poison_y = 0` and `y_finite = 1` — the whole tensor looks finite. dX at that cell is also 0 (`2 * relu(NaN→0)`), so the poison never reaches the weight gradient either.
   - `+inf` stays `+inf` on Y and dX for both (finite 0.9995). `-inf` becomes 0 on both (relu). Exact zeros give dX = 0, matching eager. All-negative inputs give Y = dX = 0. Mixed-sign bf16 keeps negatives at 0 on Y and dX.

3. **fp16 overflows the same way eager does once |x| ≳ 256; an fp32-upcast forward does not save you from Inf in the comparison against fp64 once squares have already saturated.**
   - Uniform-[0, max] fp16 rows: at max 100 / 200 / 256, Liger = eager = upcast ≈ 2e-4 versus fp64 and Inf fraction 0. At max 300 / 400, Liger and eager Y relative error are both Inf (squares hit 65504); the upcast path still overflows relative to fp64 on the same inputs because the *input* was already fp16 (values above ~256 are already Inf or max before the square in some cells — measured Inf fraction tracks eager).

4. **H = 65536 runs; 65537 raises. The autograd wrapper is layout-safe; the raw forward is not.**
   - H = 65536 bf16 Y is within 1.6e-3 of fp64. H = 65537 raises from `calculate_settings` (`n = 65537 exceeds ... 65536`).
   - A stride-2 view through `LigerReLUSquaredFunction` matches the contiguous call bit-exactly (`@ensure_contiguous`). Module and `liger_relu_squared` match the Function (rel 0). 3D inputs match eager (rel 0).
   - `relu_squared_forward` on the same stride-2 view does not raise and returns garbage (Y rel 1.13, max abs 16.7 versus the contiguous raw call): the kernel only receives the row stride. Backward is out-of-place (`dX` is a new buffer, not `dY`).

5. **Liger (and compile) hold half the eager forward activation; forward runs ~2× eager and ties compile, but compile's backward is 3–5× slower end-to-end.**
   - Held after forward at the three bf16 shapes: Liger / compile 16 / 22 / 16 MiB versus eager 32 / 44 / 32 MiB (eager materializes the relu). Peak 48 / 66 / 48 versus 96 / 132 / 96. One `[T, H]` of saved X plus Y, no extra relu buffer.
   - Forward bandwidth at H ≥ 2048: Liger 210–220 GB/s (0.16–1.22 ms at T = 4096), eager ~110 GB/s (~2× slower), compile within a few percent of Liger. Non-power-of-two H = 4097 pads to 8192 and only drops Liger to 204 GB/s. H = 65536 still 215 GB/s.
   - Fwd+bwd: Liger 170–178 GB/s. Eager ~63 GB/s (~2.8× slower). `torch.compile` collapses to 33–37 GB/s (3–5× slower than Liger) — the compiled backward does not keep the fused Triton schedule.

Takeaway: safe drop-in for Nemotron `relu2` in bf16/fp16 on contiguous activations — floor-accurate, half the eager activation footprint, ~2× the eager forward. Do not feed it NaNs (they become zeros), do not call the raw forward on a non-contiguous row, and prefer Liger over `torch.compile` when the backward matters.

Full numbers: [results.md](results.md) / [results.json](results.json).
