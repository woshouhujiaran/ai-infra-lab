# 0046 — Liger-Kernel vocab-parallel CE (`LigerVocabParallelCEFunction`)

- **Upstream**: [linkedin/Liger-Kernel](https://github.com/linkedin/Liger-Kernel) (submodule `upstream/Liger-Kernel`, commit `1ab779f`), imported unmodified from `src/`.
- **Component**: `src/liger_kernel/ops/vocab_parallel_cross_entropy.py` (`LigerVocabParallelCEFunction` / forward+backward Triton kernels) + `transformers/vocab_parallel_cross_entropy.py` (`LigerVocabParallelCrossEntropy`). Megatron-style two-kernel CE: kernel 1 writes an fp32 `(BT, V_local)` `exp(logits-max)` buffer; Python AllReduce(SUM)×2 (no-op at TP=1); loss = `log(sum_exp)-predicted` (+ optional label smoothing); kernel 2 overwrites that buffer in place with dlogits. Related to streaming Liger CE ([0009](../0009-liger-fused-ce)).
- **Hardware**: RTX 4060 Laptop 8 GB (sm_89), torch 2.14.1+cu126, triton-windows, memory capped at 60% (4.8 GB) by `lab/gpu_guard.py`. Peak allocated 0.69 GB.
- **Run**: `.venv\Scripts\python.exe experiments\0046-liger-vocab-parallel-ce\run.py` (~1 min).

## Question

At TP=1, how does vocab-parallel CE compare to `F.cross_entropy` and Liger CE on numerics (incl. pytorch vs megatron label smoothing), held fp32 exp-tile memory, and latency? Which API edges (in-place bwd / `retain_graph`, OOB targets, Module wrapper) are safe? Do the same Triton kernels stay exact under a single-process TP=2/4 shard simulation?

## Setup

- **Numerics (TP=1)**: fp32 / fp16 / bf16 at V ∈ {4096, 32000, 30001}; α ∈ {0, 0.1}; formulas pytorch / megatron; vs fp64 `F.cross_entropy` (megatron via rescaled α) and Liger CE `reduction=none` (pytorch only).
- **Perf / memory**: bf16 logits; BT ∈ {64, 256, 1024} at 32k (skip BT>256 for 128k/152k); median of 3 fwd+bwd; held-after-forward and peak vs F.ce / Liger CE / `torch.compile(F.ce)` on selected cells.
- **Edges**: partial / all `ignore_index`, OOB target (off-rank at TP=1), `retain_graph` + scaled second backward, Module vs Function, validation errors, forward logit mutation vs Liger CE.
- **TP sim**: single-process Python all-reduce over the upstream Triton kernels (multi-process gloo on one Windows GPU access-violates); TP ∈ {2, 4}; formula×mode×α; partition+smoothing skips forward parity by design.

## Findings

1. **Always-fp32 loss sits on the analytic floor; grads sit on the dtype floor.**
   - VP CE returns float32 loss for every input dtype (F.ce / Liger CE keep fp16/bf16). At V32k bf16, vp loss/grad rel = 2.3e-8 / 0.00193 with grad floor 0.00193. fp16 F.ce + smoothing reports `inf` loss_rel (half-precision loss overflows the relative metric) while vp stays ~5e-8. Megatron α matches `F.cross_entropy` after `α·K/(K-1)`.

2. **fp32 exp tile costs ~1.5–3× held memory vs Liger CE; latency is mixed.**
   - Expected tile = `BT·V·4` bytes. At 32k / BT 1024: vp held 188 MiB / peak 251 vs Liger CE 62.5 / 125 (Liger CE writes dlogits into the logits buffer in forward) vs F.ce 125 / 250. At Qwen3 152k / BT 256: vp 16 ms beats F.ce 48 ms and Liger CE 33 ms, but at 32k / BT 256 compiled F.ce is fastest (7.9 ms) and Liger CE holds least.
   - Forward does **not** mutate the caller's logits (unlike Liger CE).

3. **`retain_graph` second backward is silently wrong; other edges are clean.**
   - Second backward of `3·loss` after `retain_graph` gives g2≈2·g1 (rel 2.04) instead of 3·g1 (rel 0.040) — kernel 2 overwrites the saved fp32 exp buffer in place. Partial/all ignore, OOB targets (finite off-rank path), Module wrapper (bit-identical), and validation errors behave as documented.

4. **TP=2/4 kernel simulation is exact in `global` mode.**
   - Forward rel ≤ 4e-8 and max shard grad rel ≤ 3e-7 for pytorch/megatron × α∈{0,0.1} at TP 2/4. `partition` + smoothing skips forward by design (per-rank `H(u,p)`); shard grads then diverge from a global F.ce slice (bwd_rel_max 0.0015–0.29), matching Megatron's documented partition behavior.

Takeaway: for single-GPU CE prefer Liger CE / fused linear CE when you want minimum held memory; use vocab-parallel CE when you need the Megatron TP API, always-fp32 loss, or non-mutating logits — but do not reuse the graph after backward. For TP>1, stick to `label_smoothing_mode="global"` unless you intentionally want per-rank partition losses.

Full numbers: [results.md](results.md) / [results.json](results.json).
