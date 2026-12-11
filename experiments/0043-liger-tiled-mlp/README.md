# 0043 — Liger-Kernel tiled MLP (`LigerTiledMLPFunction` / `LigerTiledSwiGLUMLP`)

- **Upstream**: [linkedin/Liger-Kernel](https://github.com/linkedin/Liger-Kernel) (submodule `upstream/Liger-Kernel`), imported unmodified from `src/`.
- **Component**: `src/liger_kernel/ops/tiled_mlp.py` (`LigerTiledMLPFunction` / `apply_tiled_mlp`) and `transformers/tiled_mlp.py` (`LigerTiledSwiGLUMLP`). A port of DeepSpeed's TiledMLP: the forward runs `fn(module, shard)` per sequence chunk under `no_grad` and saves only `x`; the backward re-runs each chunk with grad enabled and backpropagates it immediately into a slice of a preallocated `dX` and into the parameter `.grad`s. Default shard count is `ceil(seqlen / hidden)`. Pure PyTorch orchestration around the Liger SwiGLU kernel from [0021](../0021-liger-swiglu).
- **Hardware**: RTX 4060 Laptop 8 GB, torch 2.14.1+cu126, triton 3.8.0, memory capped at 60% (4.8 GB) by `lab/gpu_guard.py`. Peak allocated during the run 4432 MiB (the S = 32k–64k untiled cases).
- **Run**: `.venv\Scripts\python.exe experiments\0043-liger-tiled-mlp\run.py` (~80 s, plus ~40 s Liger import).

## Question

At Llama-3.2-1B MLP shape (H 2048, I 8192) on an 8 GB laptop GPU, how much activation memory does sequence-tiling the MLP actually save versus the untiled Liger SwiGLU MLP and plain activation checkpointing, what does the recompute cost, how does the shard count trade the two, and where does the wrapper give wrong or missing gradients?

## Setup

- **Numerics**: B 1, S 4096, fp32 and bf16, against an fp64 eager reference. Eager HF-style MLP, untiled `LigerSwiGLUMLP`, `LigerTiledSwiGLUMLP` with 1–64 shards. Relative L2 of Y, dX, dW_gate/up/down; bit-equality with the untiled module.
- **Memory / latency**: bf16, B 1, S 4k–64k. Eager, `LigerSwiGLUMLP`, `torch.utils.checkpoint` (non-reentrant) around it, tiled with auto shards. "Extra" memory excludes weights, weight grads, x and dY (measured after a warm-up step). Median of 3 for no-grad forward and fwd+bwd. Shard sweep 1–256 at S 16384.
- **Batch vs auto shards**: 16384 tokens as (1, 16384), (4, 4096), (16, 1024) and 2D `[16384, H]`; auto vs fixed 8 shards.
- **Edges** (H 512, I 1536, fp32): input without grad, dropout inside `fn` vs checkpoint, `fn` with output width ≠ H, uneven / excess shard counts, 2D input, gradient accumulation over micro-batches, stride-0 dY.

## Findings

1. **Tiling cuts the MLP's extra peak memory 1.5–5×, and it's the only one of the four that fits 64k tokens.**
   - Extra peak at S 4k / 8k / 16k / 32k: tiled-auto 200 / 232 / 296 / 424 MiB versus untiled Liger 304 / 576 / 1120 / 2208 and eager 400 / 800 / 1600 / 3200. At S 65536 eager, untiled Liger and checkpoint all OOM under the 4.8 GB cap; tiled runs with 680 MiB extra peak.
   - Held after forward is just `x` (16 → 256 MiB) for both tiled and checkpoint, versus 208 → 1664 MiB for untiled Liger (gate, up and the SwiGLU product).
   - Checkpointing does *not* reduce peak memory here: its backward re-materializes the whole `[S, I]` intermediates, so its peak equals untiled Liger (304 → 2208 MiB). Only tiling bounds the backward working set.

2. **The recompute costs 1.34–1.4× fwd+bwd at sensible shard counts; very small shards get expensive fast.**
   - At auto shards: 60.6 vs 44.5 ms (S 4k), 241.6 vs 173.5 ms (16k), 483.5 vs 343.5 ms (32k), so 1.36–1.41× the untiled Liger time, a bit above the 4/3 FLOP ratio. Checkpoint costs 1.23×. The no-grad forward is unchanged (within 2%).
   - Shard sweep at S 16384: extra peak 1248 → 704 → 432 → 296 → 228 → 194 → 177 → 164 MiB for 1 → 256 shards. Most of the saving is in by 8–16 shards (1.39–1.45×). 64 shards (256 tokens each) is 1.81×. 256 shards (64 tokens) is 4.5×, and the no-grad forward alone is 2× slower.
   - One shard is strictly worse than untiled: 1248 vs 1120 MiB peak and 1.34× time.

3. **Auto shards `ceil(S / H)` ignore the batch, so the same token count gets very different peak memory.**
   - 16384 tokens: (1, 16384) → 8 shards, 296 MiB. (4, 4096) → 2 shards, 704 MiB. (16, 1024) → 1 shard, 1248 MiB, which is worse than not tiling. A 2D `[16384, H]` input (the MoE path) gets 8 shards.
   - The backward chunks the flattened `B*S` tokens into the same count, so per-shard work grows with B. Passing `num_shards` explicitly (fixed 8) gives 296 MiB for every layout.

4. **fp32 is exact to rounding; bf16 weight-gradient error grows with shard count because partial dW are summed into a bf16 `.grad`.**
   - fp32: every Y / dX / dW is 0.5–2e-6 versus fp64, the same as eager and untiled Liger. 1 shard is bit-identical to untiled; others differ only by GEMM blocking.
   - bf16: Y and dX stay at the 5.5–7e-3 bf16 floor for any shard count. dW rises from 5.2–5.4e-3 (untiled / 1 shard) to 6.6e-3 (8), 7.6e-3 (16), 9.2e-3 (32) and 1.1e-2 (64), with dW_down drifting 1e-2 from the untiled result. Use fp32 grad accumulation (or keep shards ≤ 8–16) when training in pure bf16.

5. **API pitfalls: missing grads, wrong grads with dropout, and a hidden-size assumption.**
   - **Input without grad**: the autograd `Function` has no other tensor inputs (`compute_params` is accepted but unused), so with `x.requires_grad=False` the output does not require grad even though the weights do. A direct `backward` raises `element 0 of tensors does not require grad`. If the output feeds a loss that has other trainable parameters, `backward` succeeds and the MLP weights silently get no gradient (`dW_down is None`). The untiled module trains them normally. This affects any first-layer use or a frozen-embedding / LoRA stack where activations do not require grad.
   - **Dropout inside `fn`**: the recompute draws a new mask (no RNG state is saved), so with the same seed the forward output matches the untiled run, but dX / dW are off by 45% relative L2. `torch.utils.checkpoint` preserves RNG and matches exactly.
   - **`fn` output width ≠ H**: the forward works (output `(2, 1000, 1536)`); the backward fails because `grads[0].view(-1, hidden_size)` assumes the output width equals the input width.
   - Uneven shards (3 or 7 on S 1000), 2D input, shards > tokens, gradient accumulation over two micro-batches, and a stride-0 dY from `y.sum()` are all correct (≤ 1e-6 vs untiled). Shards > tokens degrade to one token per chunk: 0.97–1.8 s versus 7 ms.

Takeaway: on an 8 GB card, `LigerTiledSwiGLUMLP` is the way to fit 64k-token MLP training, at ~1.35–1.4× the MLP time. Checkpointing alone does not lower the backward peak. Set `num_shards` explicitly when B > 1, make sure the MLP input requires grad, keep dropout out of `fn`, and accumulate weight grads in fp32 when using many shards in bf16.

Full numbers: [results.md](results.md) / [results.json](results.json).
