# 0039 — Liger-Kernel Qwen2-VL M-RoPE (`LigerQwen2VLMRopeFunction`)

- **Upstream**: [linkedin/Liger-Kernel](https://github.com/linkedin/Liger-Kernel) (submodule `upstream/Liger-Kernel`, commit `1ab779f`), imported unmodified from `src/`.
- **Component**: `src/liger_kernel/ops/qwen2vl_mrope.py` (`LigerQwen2VLMRopeFunction` / `qwen2vl_mrope_forward`). Triton in-place multimodal RoPE: three modality planes (temporal / height / width) in cos/sin of shape `(3, B, S, D)`, sectioned on the left half of each head, then applied with Llama-style rotate-half. Distinct from [0024](../0024-liger-rope) (single-plane RoPE).
- **Hardware**: RTX 4060 Laptop 8 GB, torch 2.14.1+cu126, triton-windows, memory capped at 60% by `lab/gpu_guard.py`. Peak allocated ~0.67 GB.
- **Run**: `.venv\Scripts\python.exe experiments\0039-liger-qwen2vl-mrope\run.py` (~30–100 s).

## Question

Does Liger’s fused M-RoPE match half-width section interleave (HF≥5) or the removed `apply_multimodal_rotary_pos_emb` (`mrope_section * 2` on a duplicated table)? What breaks under HF≥5’s already-recomposed `(B,S,D)` cos/sin, in-place layouts, `n_q=1` / `n_kv=1`, and `retain_graph`? How do memory and bandwidth compare to an eager half-interleave reference and `torch.compile`?

## Setup

- **Numerics**: GQA shapes with `mrope_section ∈ {[16,24,24], [8,12,12], [16,16,16]}`; fp32 / fp16 / bf16; Liger vs fp64 / eager half-interleave / old HF `*2` / `torch.compile`.
- **API / layout**: unused `unsqueeze_dim`; `section[2]` ignored (W = D/2 − T − H); short section sum; all-temporal section; HF≥5 recompose vs `(3,B,S,D)`; contiguous BHSD vs BSHD views; `retain_graph`; `n_q=1` / `n_kv=1` grad mutation.
- **Memory / bandwidth**: bf16 Qwen2-VL-ish GQA (12/2 and 28/4 × D=128), S ∈ {256, 512, 1024, 2048, 4096}.

## Findings

1. **Liger matches half-width interleave (HF≥5), not the removed `mrope_section * 2` helper.**
   - fp32 vs fp64 / eager: ~3e-8; bf16 sits near the cast floor (~1.7–2.0e-3) and tracks eager (~2e-3).
   - Old HF `apply_multimodal_rotary_pos_emb` (section doubled on already-duplicated cos) disagrees at rel ≈ 0.63–0.68 whenever the three modality planes differ. They only agree for degenerate sections such as all-temporal `[D/2, 0, 0]`.
   - HF≥5 `recomposition_frequencies` → `(B,S,D)` + Llama apply is bit-identical to the eager half-interleave reference; vs old `*2` still ~0.68.

2. **Feeding HF≥5’s recomposed `(B,S,D)` cos/sin into Liger silently mis-applies RoPE.**
   - The kernel still runs (no shape check); output rel vs eager ≈ 1.0 (wrong, but finite here).
   - Liger still expects the classic `(3, B, S, D)` layout. With transformers≥5 (this env: 5.22.1) you must keep the three-plane table or recompose yourself before a plain Llama RoPE — not pass the embedding’s already-fused cos/sin into `LigerQwen2VLMRopeFunction`.

3. **In-place footguns (same family as 0024), plus an MQA-shaped one.**
   - Contiguous BHSD inputs are copied first — caller Q/K unchanged.
   - A BHSD view of contiguous BSHD storage is mutated in place.
   - Backward is in-place on contiguous dq/dk tiles: fresh `retain_graph` grads match; reusing the same buffers is ~0.97 wrong.
   - When `n_q=1` or `n_kv=1`, `transpose(1,2)` of contiguous BHSD is itself contiguous, so backward mutates the caller’s `dQ` / `dK` with no copy (`n_kv=1` mutates only `dK`; `n_q=1` mutates both).

4. **Other API quirks.**
   - `unsqueeze_dim` is accepted and ignored (1 vs 2 bit-identical).
   - Only `mrope_section[0]` / `[1]` matter; changing `[2]` is a no-op (width = remainder of D/2).
   - Section sum &lt; D/2: eager / old `*2` raise on `split_with_sizes`; Liger still runs and treats the shortfall as width.

5. **Faster than eager; competitive with `torch.compile`, slightly lower peak than eager.**
   - Fwd at S=256/1024/4096 (GQA 16/4 × 128): Liger 3.1–7.1× eager and 1.3–2.3× compiled; fwd+bwd 2.3–3.4× eager.
   - Peak at Qwen2-VL-ish shapes: Liger 6.8–27 MiB vs eager 8.4–33.5 MiB vs compile 5.4–21.5 MiB.

Takeaway: treat Liger M-RoPE as the HF≥5 half-width interleave, keep cos/sin as `(3,B,S,D)`, never pass recomposed `(B,S,D)`, and do not reuse `dQ`/`dK` (especially under MQA / `n_*=1`) across `retain_graph` backward calls.

Full numbers: [results.md](results.md) / [results.json](results.json).
