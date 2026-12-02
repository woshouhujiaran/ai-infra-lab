# 0035 — Liger-Kernel GroupNorm (`LigerGroupNormFunction`)

- **Upstream**: [linkedin/Liger-Kernel](https://github.com/linkedin/Liger-Kernel) (submodule `upstream/Liger-Kernel`), imported unmodified from `src/`.
- **Component**: `src/liger_kernel/ops/group_norm.py` (`LigerGroupNormFunction` / `group_norm_forward` / `group_norm_backward`) and `transformers/group_norm.py` (`LigerGroupNorm`). Per-group mean/rstd over `(N, C, *)` with a channel affine. The forward kernel uses the one-pass identity `var = E[X²] − E[X]²` and stores Mean/RSTD in the **input dtype**. Backward accumulates dW/dB with `tl.atomic_add`, casting the payload to fp32 for fp32 inputs and to **bf16 for every half-precision input (including fp16)**. Distinct from [0031](../0031-liger-layer-norm) (per-row LayerNorm) and [0022](../0022-liger-rmsnorm) (RMSNorm).
- **Hardware**: RTX 4060 Laptop 8 GB, torch 2.14.1+cu126, triton-windows, memory capped at 60% by `lab/gpu_guard.py`. Peak allocated 548 MiB.
- **Run**: `.venv\Scripts\python.exe experiments\0035-liger-group-norm\run.py` (460 s).

## Question

On an Ada laptop GPU, where does Liger's one-pass GroupNorm diverge from `F.group_norm` / an fp64 centered reference, and what do the half-precision stats buffer, `atomic_add` dW/dB path, and NCHW layout assumptions cost?

## Setup

- **Numerics**: 3D / 4D / instance-norm / single-group ("layerish") shapes; fp32 / fp16 / bf16; relative L2 of Y / dX / dW / dB vs fp64 centered GroupNorm and vs `F.group_norm`.
- **Mean shift**: additive shifts 0 … 1e5 on unit-scale activations — stresses `E[X²]−E[X]²` cancellation; also records stored Mean/RSTD vs fp64.
- **Stats dtype**: Mean/RSTD allocation dtype; fp16 backward atomic payload is bf16 (mirrors source).
- **Determinism**: 8 repeated fwd+bwd — bit-equality of Y / dX / dW / dB.
- **Layouts / module**: contiguous 3D/4D/5D, channels-last, strided last dim, channels-on-dim0, 2D input; `bias=False` Parameter, `extra_repr`, groups-not-dividing.
- **Limits**: flattened group width around `MAX_FUSED_SIZE` (65536).
- **Memory / bandwidth**: bf16 vs `F.group_norm` / `torch.compile`, copy ceiling 228 GB/s.

## Findings

1. **Unit-scale inputs sit near the dtype floor — except fp16 single-group over a 131k-wide reduction (Y rel 0.51).**
   - fp32 Y is 4–5e-8 vs fp64 across tiny / conv / wide / instance / layerish (matches torch).
   - fp16 / bf16 ordinary shapes are within ~1.1–1.3× of torch's cast floor (fp16 ~2.1–2.4e-4, bf16 ~1.7–2.1e-3).
   - `layerish` (N=2, C=32, G=1, 64×64 → group width 131072): fp16 Liger Y / dX / dW rel 0.51 / 0.70 / 0.75 while torch stays on the 2e-4 floor. bf16 and fp32 on the same shape are fine. The kernel still launches (BLOCK capped at 65536, looping the row); the failure is numeric, not a hard size reject.

2. **One-pass variance collapses under a moderate mean shift; torch's centered path does not.**
   - An fp32 one-pass `E[X²]−E[X]²` already disagrees with centered var by 6.5% at shift 1e3 and by 9.9× at 1e4 (var goes non-positive → NaN rstd).
   - Liger tracks that breakdown: fp32 Y rel 0.018 at shift 1e3 and NaN from 1e4, while torch is still 3e-5 / 3e-4.
   - fp16 breaks earlier (Y rel 0.61 at shift 10, NaN at 100); bf16 is 0.044 at shift 10 and NaN at 100. Mean is stored in the input dtype (fp16 mean rel ~8e-4, bf16 ~9e-3 vs an fp32 centered reduction at shift 0), and the fp16 backward atomic payload is bf16 into an fp16 dW/dB buffer.

3. **`atomic_add` makes dW / dB nondeterministic; Y and dX stay bit-identical.**
   - 8 repeats: Y / dX equal in all dtypes; dW / dB never equal. Pairwise max |Δ| is 3.8e-6 (fp32), 0.016 (fp16), 0.25 (bf16).

4. **Channels-last raises; contiguous NCHW 3D/4D/5D and a strided-then-copied last dim match torch. Module `extra_repr` crashes.**
   - `channels_last` 4D hits `RuntimeError` on `view(N, G, -1)` — `@ensure_contiguous` is not enough for this reshape.
   - 2D input asserts (`dim >= 3`); channels on dim 0 fails torch's own groups check. `bias=False` still allocates a zero `nn.Parameter` that requires grad; `bias=True` uses `randn` (not zeros); `extra_repr` raises `AttributeError: hidden_size`. Groups not dividing channels assert at init.
   - `MAX_FUSED_SIZE` only caps BLOCK: group width 65544 still runs and matches torch at ~1e-8 in fp32 (unlike Liger LayerNorm's hard 65536 reject).

5. **Small / mid shapes beat or tie torch; large spatial planes lose by 3–4× and sit far below the copy ceiling.**
   - At N2×C32×G8×64² bf16: Liger fwd+bwd 0.049 ms vs torch 0.099 ms (2.0×), peak ~1.5 MiB both; `torch.compile` is slower and holds ~33 MiB extra.
   - At N2×C64×G8×128²: Liger forward 0.52 ms vs torch 0.13 ms (0.24×). Bandwidth using 2·|x| bytes: 90 GB/s on the small case, 3–17 GB/s once C·H·W grows (copy ceiling 228 GB/s). Compile can win the mid cases (170–249 GB/s) but not the largest planes.

Takeaway: prefer torch GroupNorm when activations may carry a large DC offset, when you need deterministic dW/dB, channels-last tensors, or large HxW at G=1 in fp16. Liger is a win on small contiguous NCHW bf16/fp32 batches with well-centered features — and a silent NaN factory once `|mean| ≳ 10²–10³` in half precision or `≳ 10⁴` in fp32, because the fused kernel never recenters before squaring.

Full numbers: [results.md](results.md) / [results.json](results.json).
