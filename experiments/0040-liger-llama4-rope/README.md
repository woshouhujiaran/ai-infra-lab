# 0040 — Liger-Kernel Llama4 RoPE (`LigerLlama4RopeFunction`)

- **Upstream**: [linkedin/Liger-Kernel](https://github.com/linkedin/Liger-Kernel) (submodule `upstream/Liger-Kernel`, commit `1ab779f`), imported unmodified from `src/`.
- **Component**: `src/liger_kernel/ops/llama4_rope.py` (`LigerLlama4RopeFunction` / `llama4_rope_forward`) + `transformers/llama4_rope.py`. Triton in-place complex multiply on interleaved real/imag pairs with a complex `freqs_cis` table; backward reuses the forward kernel with `imag_sign=-1`. Head-parallel grid `(B·S, max(n_q, n_k))`. Distinct from [0024](../0024-liger-rope) (Llama rotate-half + cos/sin) and [0039](../0039-liger-qwen2vl-mrope) (three-plane M-RoPE).
- **Hardware**: RTX 4060 Laptop 8 GB, torch 2.14.1+cu126, triton-windows, memory capped at 60% by `lab/gpu_guard.py`. Peak allocated ~0.72 GB.
- **Run**: `.venv\Scripts\python.exe experiments\0040-liger-llama4-rope\run.py` (~30 s).

## Question

Does Liger’s fused Llama4 RoPE match HF `apply_rotary_emb` on complex `freqs_cis`? Do `imag_sign=-1`, `view_as_real` freqs, and the head-parallel GQA grid stay exact? What breaks under per-batch position ids, dtype-cast real freqs, short tables, and `retain_graph`? How do memory and bandwidth compare to eager HF and `torch.compile`?

## Setup

- **Numerics**: GQA shapes (incl. odd S / MQA); fp32 / fp16 / bf16; Liger vs fp64 / HF / `torch.compile`; complex vs `view_as_real` freqs.
- **API / layout**: contiguous BSHD in-place mutation; `imag_sign` vs `conj().resolve_conj()`; B>1 differing `position_ids`; real freqs after imag drop (fused vs vision fallback); short freqs; `retain_graph`; head-grid meta.
- **Memory / bandwidth**: bf16 Llama-4-ish / GQA 16/4 × D=128, S ∈ {256, 512, 1024, 2048, 4096}.

## Findings

1. **Bit-identical to HF when every batch row shares the same positions; sits on the dtype floor.**
   - fp32 vs fp64 ~3e-8; fp16 / bf16 match the cast floor (~2.1e-4 / ~1.6e-3). Liger vs eager HF rel = 0 on every shape tested, including GQA 16/4 and MQA `n_kv=1`.
   - Feeding an already-interleaved `view_as_real` table (shape `(S, D/2, 2)`) is bit-identical to passing complex `freqs_cis`.

2. **`imag_sign=-1` is an exact conjugate multiply; round-trip recovers the input.**
   - Forward with `imag_sign=-1` matches `conj(freqs).resolve_conj()` (rel 0). Unit-modulus cis: fwd then bwd-sign recovers q/k within ~6e-8. Note: unresolved `torch.conj` tensors make Liger’s `view_as_real` raise — callers must `resolve_conj()`.

3. **B>1 with per-batch different `position_ids` silently mis-rotates.**
   - Liger reshapes `(B,S,D/2)` → `(B·S, D/2)`, truncates to the first `S` rows, and indexes freqs by `seq_idx` only. With shifted per-batch positions, q/k rel vs HF ≈ 0.44–0.45. Identical positions across the batch stay exact (rel 0).

4. **Real (imag-dropped) freqs and short tables.**
   - Fused path on a real bf16 table (as after `model.to(bf16)` on a complex buffer) stays mostly finite (~0.999) but is wrong vs complex (rel NaN from a near-zero ref diff path); the vision wrapper detects non-complex and falls back to the HF-matching reference (rel 0).
   - Freqs with S=32 for q/k S=64: HF raises a broadcast size error; Liger still runs and returns finite output (out-of-range seq rows read past the truncated table with no check).

5. **In-place / `retain_graph` footguns (same family as 0024 / 0039).**
   - Contiguous BSHD inputs are mutated in place (`data_ptr` of outputs aliases the inputs).
   - Backward is in-place on contiguous `dq`/`dk`: fresh `retain_graph` grads are bit-identical; reusing the already-rotated buffers is ~0.91 wrong; the caller’s grad tensors are mutated.

6. **Faster and leaner than eager HF; `torch.compile` does not rescue the complex path.**
   - Held after forward: Liger 0 MiB (in-place) vs eager / compile ~2.5–10 MiB; peak ~0.45× eager (15 vs 33 MiB at 32×8×128×512; 30 vs 67 MiB at S=2048).
   - Fwd at S=256/1024/4096 (GQA 16/4 × 128): Liger 1.7–3.0× eager HF and ~1.9–2.8× compiled; fwd+bwd similar. Inductor warns that complex ops are not codegen’d, so compile stays near eager.

Takeaway: use Liger Llama4 RoPE with complex (or properly interleaved real/imag) freqs and identical positions across the batch; never pass dtype-cast real cis into the fused kernel (use the vision wrapper’s fallback); do not reuse `dQ`/`dK` across `retain_graph` backwards; and keep `freqs` length ≥ S.

Full numbers: [results.md](results.md) / [results.json](results.json).
