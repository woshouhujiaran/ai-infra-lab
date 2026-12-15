# 0045 — Liger-Kernel fused CE + TVD (`LigerFusedCETVDFunction`)

- **Upstream**: [linkedin/Liger-Kernel](https://github.com/linkedin/Liger-Kernel) (submodule `upstream/Liger-Kernel`, commit `1ab779f`), imported unmodified from `src/`.
- **Component**: `src/liger_kernel/ops/fused_ce_tvd.py` (`LigerFusedCETVDFunction` / `_fused_ce_tvd_forward_kernel` / `_fused_ce_tvd_backward_kernel`) + `transformers/fused_ce_tvd.py` (`LigerFusedCETVDLoss`). Hard-label CE + soft TVD distilled in one vocab-streaming pass: tiles of `MAX_FUSED_SIZE = 16384`, both terms returned *unreduced* as `(BT,)` float32, and only `O(BT)` extras (student/teacher LSE + `sigma`) saved for backward. Compared against an eager fp32-softmax CE+TVD, `torch.compile` of that eager path, and separate `LigerCrossEntropyFunction(reduction=none)` + eager TVD. Related to standalone CE ([0009](../0009-liger-fused-ce)) and TVD ([0030](../0030-liger-tvd)).
- **Hardware**: RTX 4060 Laptop 8 GB (sm_89), torch 2.14.1+cu126, triton-windows 3.8.0, memory capped at 60% (4.8 GB) by `lab/gpu_guard.py`. Peak allocated 1.71 GB.
- **Run**: `.venv\Scripts\python.exe experiments\0045-liger-fused-ce-tvd\run.py` (~2 min).

## Question

How accurate is the fused CE+TVD streaming path vs an fp64 analytic reference and vs eager fp32 softmax, including past one tile at 32k–152k vocab? What held / peak memory and latency does it buy vs eager / `torch.compile` / separate Liger CE + TVD? Which API edges (ignore, self-distill, teacher grads, `retain_graph`, shapes) are safe?

## Setup

- **Numerics**: asymmetric CE/TVD upstream grads so the two terms cannot cancel; fp32 / fp16 / bf16 at V ∈ {4096, 32000, 30001}; floor = cast of the fp64 gradient to the dtype.
- **Streaming**: V = 32000 / 128256 / 151936 with `MAX_FUSED_SIZE = 16384` (2 / 8 / 10 tiles).
- **Perf / memory**: bf16 student+teacher logits; BT ∈ {64, 256, 1024} at 32k (skip BT>256 for 128k/152k); median of 3 fwd+bwd; held-after-forward and peak extra. Separate Liger CE runs TVD on the live leaf first and CE on a clone (Liger CE overwrites the logits buffer with dlogits in forward).
- **Edges**: partial / all `ignore_index`, self-distillation and constructed `p≈q` ties, teacher `requires_grad`, `-inf` / NaN rows, `retain_graph` + scaled second backward, Module vs Function, shape validation.

## Findings

1. **Fused path sits on the dtype floor; always returns fp32 CE/TVD.**
   - At V32k bf16, liger CE / TVD / grad rel = 2.9e-8 / 2.9e-7 / 0.001826 with grad floor 0.001826. fp32 grads are within ~10× of the 1e-8 floor. Eager matches. Separate Liger CE returns CE in the input dtype for half precision (fp16/bf16) while TVD stays fp32; after cloning around CE's in-place overwrite it matches eager TVD (naively running CE first silently corrupts the softmax and gives ~0.30 TVD rel).
   - Streaming past one tile stays accurate: Llama-3 128k (8 tiles) and Qwen3 152k (10 tiles) keep CE/TVD ~3e-8 / 2e-7 and bf16 grads ~1.2e-5.

2. **Fused holds ~input size and is 4–10× faster than eager; compile ties held but loses latency.**
   - At 32k / BT 256: liger 2.36 ms / held 32 MiB / peak 48 vs eager 9.2 ms / 128 / 256 (~3.9× / 4× / 5.3×). At BT 1024: 4.7 vs 37.9 ms and peak 188 vs 1007 MiB (~8× / 5.4×).
   - Llama BT 64: 1.31 vs 8.8 ms (~6.7×), held 31 vs 126 MiB. Qwen BT 64: 1.06 vs 11.0 ms (~10×), held 37 vs 150 MiB. Separate Liger CE + TVD is as slow as eager and holds more (CE clone): 144 MiB held at 32k/BT256 vs eager's 128.
   - `torch.compile` of eager matches liger's held memory (32 / 31 / 37 MiB) but is slower end-to-end (26 ms at 32k/BT256; 6.5–7.2 ms at 128k/152k BT 64 vs liger 1.1–1.3 ms).

3. **API edges are clean — including `retain_graph`.**
   - Partial / all ignore → zero CE/TVD/grad on ignored rows; self-distill TVD and grad are 0; constructed ties stay on the fp32 floor; teacher gets no gradient; Module wrapper bit-matches the Function.
   - A second `retain_graph` backward of `3·loss` returns 3× the first grad (rel 4.9e-8) — unlike fused linear JSD/KL's in-place rescale trap ([0041](../0041-liger-fused-linear-jsd) / [0044](../0044-liger-fused-linear-kl-div)). Shape mismatches raise. Nonfinite rows propagate NaNs into CE/TVD/grad as expected.

Takeaway: for hard-label CE + soft TVD distillation on an 8 GB Ada GPU, prefer the fused op — it streams any vocab past 16k columns, holds roughly the bf16 input footprint, and is several times faster than eager or separate Liger CE + TVD. Do not chain Liger CE before another op on the same logits buffer without cloning. `retain_graph` reuse is safe here.

Full numbers: [results.md](results.md) / [results.json](results.json).
