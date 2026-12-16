# 0046 — Liger vocab-parallel CE results

## Numerics (TP=1)

| shape    | dtype | alpha | formula  | variant  | loss_rel  | grad_rel  | grad_floor | loss_dtype | err |
| -------- | ----- | ----- | -------- | -------- | --------- | --------- | ---------- | ---------- | --- |
| V4k      | fp32  | 0     | pytorch  | vp       | 3.826e-08 | 5.969e-08 | 2.147e-08  | float32    | -   |
| V4k      | fp32  | 0     | pytorch  | fce      | 3.659e-08 | 3.408e-08 | 2.147e-08  | float32    | -   |
| V4k      | fp32  | 0     | pytorch  | liger_ce | 4.083e-08 | 5.969e-08 | 2.147e-08  | float32    | -   |
| V4k      | fp32  | 0.1   | pytorch  | vp       | 5.946e-08 | 6.428e-08 | 2.258e-08  | float32    | -   |
| V4k      | fp32  | 0.1   | pytorch  | fce      | 6.016e-08 | 8.140e-08 | 2.258e-08  | float32    | -   |
| V4k      | fp32  | 0.1   | pytorch  | liger_ce | 5.757e-08 | 6.383e-08 | 2.258e-08  | float32    | -   |
| V4k      | fp32  | 0.1   | megatron | vp       | 5.233e-08 | 6.922e-08 | 2.218e-08  | float32    | -   |
| V4k      | fp32  | 0.1   | megatron | fce      | 4.970e-08 | 7.565e-08 | 2.218e-08  | float32    | -   |
| V4k      | fp16  | 0     | pytorch  | vp       | 2.896e-08 | 1.688e-04 | 1.688e-04  | float32    | -   |
| V4k      | fp16  | 0     | pytorch  | fce      | 2.053e-04 | 2.537e-04 | 1.688e-04  | float16    | -   |
| V4k      | fp16  | 0     | pytorch  | liger_ce | 2.053e-04 | 2.626e-04 | 1.688e-04  | float16    | -   |
| V4k      | fp16  | 0.1   | pytorch  | vp       | 5.324e-08 | 2.285e-04 | 2.285e-04  | float32    | -   |
| V4k      | fp16  | 0.1   | pytorch  | fce      | inf       | 3.638e-04 | 2.285e-04  | float16    | -   |
| V4k      | fp16  | 0.1   | pytorch  | liger_ce | 1.595e-04 | 4.798e-04 | 2.285e-04  | float16    | -   |
| V4k      | fp16  | 0.1   | megatron | vp       | 5.233e-08 | 2.346e-04 | 2.346e-04  | float32    | -   |
| V4k      | fp16  | 0.1   | megatron | fce      | inf       | 5.004e-04 | 2.346e-04  | float16    | -   |
| V4k      | bf16  | 0     | pytorch  | vp       | 3.036e-08 | 0.001658  | 0.001658   | float32    | -   |
| V4k      | bf16  | 0     | pytorch  | fce      | 0.001618  | 0.001936  | 0.001658   | bfloat16   | -   |
| V4k      | bf16  | 0     | pytorch  | liger_ce | 0.001618  | 0.001899  | 0.001658   | bfloat16   | -   |
| V4k      | bf16  | 0.1   | pytorch  | vp       | 5.574e-08 | 0.001677  | 0.001677   | float32    | -   |
| V4k      | bf16  | 0.1   | pytorch  | fce      | 0.002731  | 0.002259  | 0.001677   | bfloat16   | -   |
| V4k      | bf16  | 0.1   | pytorch  | liger_ce | 0.001912  | 0.002714  | 0.001677   | bfloat16   | -   |
| V4k      | bf16  | 0.1   | megatron | vp       | 5.132e-08 | 0.001679  | 0.001679   | float32    | -   |
| V4k      | bf16  | 0.1   | megatron | fce      | 0.002712  | 0.002128  | 0.001679   | bfloat16   | -   |
| V32k     | fp32  | 0     | pytorch  | vp       | 4.261e-08 | 3.579e-08 | 1.462e-08  | float32    | -   |
| V32k     | fp32  | 0     | pytorch  | fce      | 3.593e-08 | 5.014e-08 | 1.462e-08  | float32    | -   |
| V32k     | fp32  | 0     | pytorch  | liger_ce | 3.661e-08 | 3.579e-08 | 1.462e-08  | float32    | -   |
| V32k     | fp32  | 0.1   | pytorch  | vp       | 4.706e-08 | 4.997e-08 | 2.630e-08  | float32    | -   |
| V32k     | fp32  | 0.1   | pytorch  | fce      | 5.372e-08 | 3.410e-07 | 2.630e-08  | float32    | -   |
| V32k     | fp32  | 0.1   | pytorch  | liger_ce | 4.622e-08 | 4.994e-08 | 2.630e-08  | float32    | -   |
| V32k     | fp32  | 0.1   | megatron | vp       | 5.396e-08 | 4.282e-08 | 2.096e-08  | float32    | -   |
| V32k     | fp32  | 0.1   | megatron | fce      | 5.835e-08 | 3.744e-07 | 2.096e-08  | float32    | -   |
| V32k     | fp16  | 0     | pytorch  | vp       | 3.080e-08 | 1.831e-04 | 1.831e-04  | float32    | -   |
| V32k     | fp16  | 0     | pytorch  | fce      | 2.164e-04 | 2.410e-04 | 1.831e-04  | float16    | -   |
| V32k     | fp16  | 0     | pytorch  | liger_ce | 2.164e-04 | 2.042e-04 | 1.831e-04  | float16    | -   |
| V32k     | fp16  | 0.1   | pytorch  | vp       | 5.726e-08 | 2.599e-04 | 2.599e-04  | float32    | -   |
| V32k     | fp16  | 0.1   | pytorch  | fce      | inf       | 4.601e-04 | 2.599e-04  | float16    | -   |
| V32k     | fp16  | 0.1   | pytorch  | liger_ce | 1.959e-04 | 3.771e-04 | 2.599e-04  | float16    | -   |
| V32k     | fp16  | 0.1   | megatron | vp       | 5.516e-08 | 2.596e-04 | 2.596e-04  | float32    | -   |
| V32k     | fp16  | 0.1   | megatron | fce      | inf       | 4.591e-04 | 2.596e-04  | float16    | -   |
| V32k     | bf16  | 0     | pytorch  | vp       | 2.334e-08 | 0.00193   | 0.00193    | float32    | -   |
| V32k     | bf16  | 0     | pytorch  | fce      | 0.001534  | 0.002174  | 0.00193    | bfloat16   | -   |
| V32k     | bf16  | 0     | pytorch  | liger_ce | 0.001534  | 0.00203   | 0.00193    | bfloat16   | -   |
| V32k     | bf16  | 0.1   | pytorch  | vp       | 5.870e-08 | 0.001847  | 0.001847   | float32    | -   |
| V32k     | bf16  | 0.1   | pytorch  | fce      | 0.002887  | 0.002654  | 0.001847   | bfloat16   | -   |
| V32k     | bf16  | 0.1   | pytorch  | liger_ce | 0.001764  | 0.00294   | 0.001847   | bfloat16   | -   |
| V32k     | bf16  | 0.1   | megatron | vp       | 4.733e-08 | 0.001847  | 0.001847   | float32    | -   |
| V32k     | bf16  | 0.1   | megatron | fce      | 0.002392  | 0.002503  | 0.001847   | bfloat16   | -   |
| V30k_odd | fp32  | 0     | pytorch  | vp       | 3.560e-08 | 3.153e-08 | 1.973e-08  | float32    | -   |
| V30k_odd | fp32  | 0     | pytorch  | fce      | 3.494e-08 | 4.010e-08 | 1.973e-08  | float32    | -   |
| V30k_odd | fp32  | 0     | pytorch  | liger_ce | 3.819e-08 | 3.153e-08 | 1.973e-08  | float32    | -   |
| V30k_odd | fp32  | 0.1   | pytorch  | vp       | 5.971e-08 | 4.692e-08 | 2.389e-08  | float32    | -   |
| V30k_odd | fp32  | 0.1   | pytorch  | fce      | 5.833e-08 | 1.705e-07 | 2.389e-08  | float32    | -   |
| V30k_odd | fp32  | 0.1   | pytorch  | liger_ce | 5.173e-08 | 4.724e-08 | 2.389e-08  | float32    | -   |
| V30k_odd | fp32  | 0.1   | megatron | vp       | 5.396e-08 | 5.373e-08 | 2.172e-08  | float32    | -   |
| V30k_odd | fp32  | 0.1   | megatron | fce      | 5.055e-08 | 1.805e-07 | 2.172e-08  | float32    | -   |
| V30k_odd | fp16  | 0     | pytorch  | vp       | 2.797e-08 | 1.743e-04 | 1.743e-04  | float32    | -   |
| V30k_odd | fp16  | 0     | pytorch  | fce      | 2.210e-04 | 1.916e-04 | 1.743e-04  | float16    | -   |
| V30k_odd | fp16  | 0     | pytorch  | liger_ce | 2.210e-04 | 1.825e-04 | 1.743e-04  | float16    | -   |
| V30k_odd | fp16  | 0.1   | pytorch  | vp       | 6.316e-08 | 2.677e-04 | 2.677e-04  | float32    | -   |
| V30k_odd | fp16  | 0.1   | pytorch  | fce      | inf       | 3.909e-04 | 2.677e-04  | float16    | -   |
| V30k_odd | fp16  | 0.1   | pytorch  | liger_ce | 2.465e-04 | 3.624e-04 | 2.677e-04  | float16    | -   |
| V30k_odd | fp16  | 0.1   | megatron | vp       | 6.836e-08 | 2.669e-04 | 2.669e-04  | float32    | -   |
| V30k_odd | fp16  | 0.1   | megatron | fce      | inf       | 3.901e-04 | 2.669e-04  | float16    | -   |
| V30k_odd | bf16  | 0     | pytorch  | vp       | 2.675e-08 | 0.001897  | 0.001897   | float32    | -   |
| V30k_odd | bf16  | 0     | pytorch  | fce      | 0.001802  | 0.002182  | 0.001897   | bfloat16   | -   |
| V30k_odd | bf16  | 0     | pytorch  | liger_ce | 0.001802  | 0.00192   | 0.001897   | bfloat16   | -   |
| V30k_odd | bf16  | 0.1   | pytorch  | vp       | 6.266e-08 | 0.001834  | 0.001834   | float32    | -   |
| V30k_odd | bf16  | 0.1   | pytorch  | fce      | 0.002881  | 0.002684  | 0.001834   | bfloat16   | -   |
| V30k_odd | bf16  | 0.1   | pytorch  | liger_ce | 0.001959  | 0.002965  | 0.001834   | bfloat16   | -   |
| V30k_odd | bf16  | 0.1   | megatron | vp       | 5.177e-08 | 0.001834  | 0.001834   | float32    | -   |
| V30k_odd | bf16  | 0.1   | megatron | fce      | 0.00288   | 0.002562  | 0.001834   | bfloat16   | -   |

## Perf / memory

| vocab        | BT   | variant      | ms    | held_MiB | peak_MiB | exp_tile_MiB | err |
| ------------ | ---- | ------------ | ----- | -------- | -------- | ------------ | --- |
| 32k          | 64   | vp           | 1.905 | 11.72    | 15.63    | 7.812        | -   |
| 32k          | 64   | fce          | 1.385 | 7.813    | 15.63    | 7.812        | -   |
| 32k          | 64   | liger_ce     | 1.611 | 3.907    | 7.814    | 7.812        | -   |
| 32k          | 256  | vp           | 24.36 | 48       | 64       | 31.25        | -   |
| 32k          | 256  | fce          | 17.64 | 32       | 64       | 31.25        | -   |
| 32k          | 256  | liger_ce     | 11.02 | 16       | 32       | 31.25        | -   |
| 32k          | 256  | compiled_fce | 7.931 | 16       | 32       | 31.25        | -   |
| 32k          | 1024 | vp           | 12.41 | 188.5    | 251      | 125          | -   |
| 32k          | 1024 | fce          | 12.35 | 125      | 250      | 125          | -   |
| 32k          | 1024 | liger_ce     | 12.71 | 62.5     | 125      | 125          | -   |
| Llama-3 128k | 64   | vp           | 4.456 | 48       | 64       | 31.31        | -   |
| Llama-3 128k | 64   | fce          | 8.434 | 32       | 64       | 31.31        | -   |
| Llama-3 128k | 64   | liger_ce     | 8.466 | 16       | 32       | 31.31        | -   |
| Llama-3 128k | 64   | compiled_fce | 7.846 | 16       | 32       | 31.31        | -   |
| Llama-3 128k | 256  | vp           | 13.24 | 188.6    | 251.3    | 125.2        | -   |
| Llama-3 128k | 256  | fce          | 12.62 | 125.3    | 250.5    | 125.2        | -   |
| Llama-3 128k | 256  | liger_ce     | 13.39 | 62.63    | 125.3    | 125.2        | -   |
| Qwen3 152k   | 64   | vp           | 15.05 | 56.55    | 75.1     | 37.09        | -   |
| Qwen3 152k   | 64   | fce          | 23.08 | 37.09    | 74.19    | 37.09        | -   |
| Qwen3 152k   | 64   | liger_ce     | 13.57 | 18.55    | 37.1     | 37.09        | -   |
| Qwen3 152k   | 64   | compiled_fce | 10.52 | 18.55    | 37.1     | 37.09        | -   |
| Qwen3 152k   | 256  | vp           | 16.03 | 222.6    | 296.8    | 148.4        | -   |
| Qwen3 152k   | 256  | fce          | 47.75 | 148.4    | 296.8    | 148.4        | -   |
| Qwen3 152k   | 256  | liger_ce     | 32.74 | 74.19    | 148.4    | 148.4        | -   |

## Edges

| edge                 | a         | b         | c    | d    | err                                                                                         |
| -------------------- | --------- | --------- | ---- | ---- | ------------------------------------------------------------------------------------------- |
| partial_ignore       | 3.446e-08 | 2.753e-04 | -    | -    | -                                                                                           |
| all_ignore           | 0         | 0         | True | True | -                                                                                           |
| oob_target           | 1.419     | True      | True | -    | -                                                                                           |
| retain_graph         | 0.03956   | 2.037     | True | -    | -                                                                                           |
| module_wrapper       | 0         | 0         | -    | -    | -                                                                                           |
| bad_reduction        | True      | -         | -    | -    | ValueError: Vocab-parallel CE returns per-token loss; reduction must be 'none', got 'mean'. |
| bad_formula          | True      | -         | -    | -    | ValueError: label_smoothing_formula must be one of ('pytorch', 'megatron'), got 'foo'.      |
| bad_mode             | True      | -         | -    | -    | ValueError: label_smoothing_mode must be one of ('global', 'partition'), got 'bar'.         |
| bad_alpha            | True      | -         | -    | -    | ValueError: label_smoothing must be in [0, 1), got 1.5.                                     |
| bad_rank2            | True      | -         | -    | -    | ValueError: vocab_parallel_logits must be 3-D ([seq, batch, vocab]); got shape (8, 4096).   |
| fwd_preserves_logits | True      | -         | -    | -    | -                                                                                           |
| liger_ce_fwd_mutates | True      | -         | -    | -    | -                                                                                           |

## TP=2/4 single-process kernel simulation

| shape    | TP | alpha | formula  | mode      | fwd_rel   | bwd_rel_max | ok   | skip_fwd | err |
| -------- | -- | ----- | -------- | --------- | --------- | ----------- | ---- | -------- | --- |
| S8B2V8k  | 2  | 0     | pytorch  | global    | 0         | 3.918e-08   | True | False    | -   |
| S8B2V8k  | 2  | 0.1   | pytorch  | global    | 0         | 4.585e-08   | True | False    | -   |
| S8B2V8k  | 2  | 0.1   | megatron | global    | 0         | 4.978e-08   | True | False    | -   |
| S8B2V8k  | 2  | 0.1   | pytorch  | partition | -         | 0.001522    | True | True     | -   |
| S8B2V8k  | 2  | 0.1   | megatron | partition | -         | 0.001522    | True | True     | -   |
| S8B2V8k  | 4  | 0     | pytorch  | global    | 0         | 2.817e-08   | True | False    | -   |
| S8B2V8k  | 4  | 0.1   | pytorch  | global    | 0         | 9.129e-08   | True | False    | -   |
| S8B2V8k  | 4  | 0.1   | megatron | global    | 0         | 9.091e-08   | True | False    | -   |
| S8B2V8k  | 4  | 0.1   | pytorch  | partition | -         | 0.0256      | True | True     | -   |
| S8B2V8k  | 4  | 0.1   | megatron | partition | -         | 0.02561     | True | True     | -   |
| S16B1V4k | 2  | 0     | pytorch  | global    | 0         | 3.704e-08   | True | False    | -   |
| S16B1V4k | 2  | 0.1   | pytorch  | global    | 2.806e-08 | 4.237e-08   | True | False    | -   |
| S16B1V4k | 2  | 0.1   | megatron | global    | 2.806e-08 | 7.495e-08   | True | False    | -   |
| S16B1V4k | 2  | 0.1   | pytorch  | partition | -         | 0.002443    | True | True     | -   |
| S16B1V4k | 2  | 0.1   | megatron | partition | -         | 0.002444    | True | True     | -   |
| S16B1V4k | 4  | 0     | pytorch  | global    | 3.931e-08 | 2.787e-07   | True | False    | -   |
| S16B1V4k | 4  | 0.1   | pytorch  | global    | 4.177e-08 | 3.246e-07   | True | False    | -   |
| S16B1V4k | 4  | 0.1   | megatron | global    | 3.938e-08 | 3.278e-07   | True | False    | -   |
| S16B1V4k | 4  | 0.1   | pytorch  | partition | -         | 0.2898      | True | True     | -   |
| S16B1V4k | 4  | 0.1   | megatron | partition | -         | 0.2901      | True | True     | -   |
