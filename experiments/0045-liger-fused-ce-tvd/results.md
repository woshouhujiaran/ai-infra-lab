# 0045 — Liger fused CE + TVD results

- date: 2026-12-15
- gpu: NVIDIA GeForce RTX 4060 Laptop GPU (torch 2.14.1+cu126, triton 3.8.0)
- upstream: `1ab779ff0990`
- MAX_FUSED_SIZE = 16384 (tile, not row limit)
- peak allocated: 1706.3 MiB

## Numerics

| shape    | dtype | variant      | ce_rel    | tvd_rel   | grad_rel  | grad_floor | ce_dtype | err |
| -------- | ----- | ------------ | --------- | --------- | --------- | ---------- | -------- | --- |
| V4k      | fp32  | liger        | 3.779e-08 | 2.030e-07 | 1.747e-07 | 1.593e-08  | float32  | -   |
| V4k      | fp32  | eager        | 3.935e-08 | 5.803e-08 | 5.807e-08 | 1.593e-08  | float32  | -   |
| V4k      | fp32  | sep_liger_ce | 3.779e-08 | 5.803e-08 | 5.704e-08 | 1.593e-08  | float32  | -   |
| V4k      | fp16  | liger        | 3.504e-08 | 2.864e-07 | 2.117e-04 | 2.117e-04  | float32  | -   |
| V4k      | fp16  | eager        | 2.907e-08 | 5.404e-08 | 2.117e-04 | 2.117e-04  | float32  | -   |
| V4k      | fp16  | sep_liger_ce | 1.931e-04 | 5.404e-08 | 2.616e-04 | 2.117e-04  | float16  | -   |
| V4k      | bf16  | liger        | 2.966e-08 | 2.772e-07 | 0.001727  | 0.001727   | float32  | -   |
| V4k      | bf16  | eager        | 2.691e-08 | 5.925e-08 | 0.001727  | 0.001727   | float32  | -   |
| V4k      | bf16  | sep_liger_ce | 0.001373  | 5.925e-08 | 0.002125  | 0.001727   | bfloat16 | -   |
| V32k     | fp32  | liger        | 3.989e-08 | 2.981e-07 | 1.574e-07 | 8.586e-09  | float32  | -   |
| V32k     | fp32  | eager        | 3.868e-08 | 5.520e-08 | 3.146e-08 | 8.586e-09  | float32  | -   |
| V32k     | fp32  | sep_liger_ce | 3.989e-08 | 5.520e-08 | 2.236e-08 | 8.586e-09  | float32  | -   |
| V32k     | fp16  | liger        | 2.882e-08 | 3.211e-07 | 2.325e-04 | 2.325e-04  | float32  | -   |
| V32k     | fp16  | eager        | 2.800e-08 | 4.553e-08 | 2.325e-04 | 2.325e-04  | float32  | -   |
| V32k     | fp16  | sep_liger_ce | 2.250e-04 | 4.553e-08 | 2.554e-04 | 2.325e-04  | float16  | -   |
| V32k     | bf16  | liger        | 2.920e-08 | 2.878e-07 | 0.001826  | 0.001826   | float32  | -   |
| V32k     | bf16  | eager        | 2.680e-08 | 5.056e-08 | 0.001826  | 0.001826   | float32  | -   |
| V32k     | bf16  | sep_liger_ce | 0.001794  | 5.056e-08 | 0.001937  | 0.001826   | bfloat16 | -   |
| V30k_odd | fp32  | liger        | 4.628e-08 | 3.223e-07 | 2.104e-07 | 1.554e-08  | float32  | -   |
| V30k_odd | fp32  | eager        | 3.624e-08 | 3.722e-08 | 3.388e-08 | 1.554e-08  | float32  | -   |
| V30k_odd | fp32  | sep_liger_ce | 4.497e-08 | 3.722e-08 | 3.508e-08 | 1.554e-08  | float32  | -   |
| V30k_odd | fp16  | liger        | 2.540e-08 | 3.195e-07 | 2.324e-04 | 2.324e-04  | float32  | -   |
| V30k_odd | fp16  | eager        | 2.547e-08 | 5.736e-08 | 2.324e-04 | 2.324e-04  | float32  | -   |
| V30k_odd | fp16  | sep_liger_ce | 2.159e-04 | 5.736e-08 | 2.444e-04 | 2.324e-04  | float16  | -   |
| V30k_odd | bf16  | liger        | 2.757e-08 | 2.846e-07 | 0.001822  | 0.001822   | float32  | -   |
| V30k_odd | bf16  | eager        | 2.623e-08 | 4.368e-08 | 0.001822  | 0.001822   | float32  | -   |
| V30k_odd | bf16  | sep_liger_ce | 0.002002  | 4.368e-08 | 0.001956  | 0.001822   | bfloat16 | -   |

## Streaming past one tile

| shape        | V      | BLOCK | tiles | ce_rel    | tvd_rel   | grad_rel  | err |
| ------------ | ------ | ----- | ----- | --------- | --------- | --------- | --- |
| 32k          | 32000  | 16384 | 2     | 3.619e-08 | 2.467e-07 | 1.130e-04 | -   |
| Llama-3 128k | 128256 | 16384 | 8     | 2.954e-08 | 2.341e-07 | 1.225e-05 | -   |
| Qwen3 152k   | 151936 | 16384 | 10    | 2.317e-08 | 2.264e-07 | 1.229e-05 | -   |

## Perf / memory (bf16)

| vocab        | BT   | variant      | ms    | held_MiB | peak_MiB | input_MiB | err |
| ------------ | ---- | ------------ | ----- | -------- | -------- | --------- | --- |
| 32k          | 64   | liger        | 1.208 | 7.8      | 11.7     | 7.812     | -   |
| 32k          | 64   | eager        | 2.72  | 31.3     | 62.5     | 7.812     | -   |
| 32k          | 64   | sep_liger_ce | 3.31  | 35.2     | 54.7     | 7.812     | -   |
| 32k          | 256  | liger        | 2.36  | 32       | 48       | 31.25     | -   |
| 32k          | 256  | eager        | 9.235 | 128      | 256      | 31.25     | -   |
| 32k          | 256  | sep_liger_ce | 9.577 | 143.6    | 224      | 31.25     | -   |
| 32k          | 256  | compile      | 25.94 | 32       | 80       | 31.25     | -   |
| 32k          | 1024 | liger        | 4.677 | 125      | 187.5    | 125       | -   |
| 32k          | 1024 | eager        | 37.88 | 503      | 1007     | 125       | -   |
| 32k          | 1024 | sep_liger_ce | 40.59 | 565.5    | 880      | 125       | -   |
| Llama-3 128k | 64   | liger        | 1.306 | 31.3     | 47       | 31.31     | -   |
| Llama-3 128k | 64   | eager        | 8.779 | 125.9    | 251.9    | 31.31     | -   |
| Llama-3 128k | 64   | sep_liger_ce | 11.06 | 140.9    | 219.9    | 31.31     | -   |
| Llama-3 128k | 64   | compile      | 7.206 | 31.3     | 78.3     | 31.31     | -   |
| Llama-3 128k | 256  | liger        | 6.612 | 125.3    | 187.9    | 125.2     | -   |
| Llama-3 128k | 256  | eager        | 35.81 | 503.3    | 1007     | 125.2     | -   |
| Llama-3 128k | 256  | sep_liger_ce | 37.9  | 565.9    | 881.3    | 125.2     | -   |
| Qwen3 152k   | 64   | liger        | 1.061 | 37.1     | 55.6     | 37.09     | -   |
| Qwen3 152k   | 64   | eager        | 10.96 | 150.2    | 299.5    | 37.09     | -   |
| Qwen3 152k   | 64   | sep_liger_ce | 15.51 | 166.9    | 261.5    | 37.09     | -   |
| Qwen3 152k   | 64   | compile      | 6.535 | 37.1     | 92.7     | 37.09     | -   |
| Qwen3 152k   | 256  | liger        | 7.908 | 148.4    | 222.6    | 148.4     | -   |
| Qwen3 152k   | 256  | eager        | 43.26 | 593.5    | 1187     | 148.4     | -   |
| Qwen3 152k   | 256  | sep_liger_ce | 43.29 | 667.7    | 1039     | 148.4     | -   |

## Edges

- ignore partial (13 rows): ignored ce/tvd/grad abs max = 0 / 0 / 0; kept grad abs max = 1
- ignore all: ce/tvd/grad abs max = 0 / 0 / 0
- self-distill: tvd abs max = 0, grad abs max = 0
- constructed ties (n=1016): tvd_rel=1.413e-07, grad_rel=3.230e-08
- teacher requires_grad=True → teacher.grad is None = True
- nonfinite rows: ce_nan=1, tvd_nan=2, grad_nan_rows=1
- retain_graph + 3x second backward: g3 vs 3·g1 rel = 4.867e-08
- LigerFusedCETVDLoss module vs Function: ce_rel=0, tvd_rel=0
- loss dtype: ce=float32, tvd=float32
- shape mismatch_V: ValueError: student_logits and teacher_logits must have the same shape. Got (4, 128) and (4, 256).
- shape not_2d: ValueError: student_logits must be 2D (BT, V). Got 3D.
- shape bad_target: ValueError: target must have shape (4,). Got (3,).

## Summary

- bf16 @ V32k: liger ce/tvd/grad rel = 2.920e-08 / 2.878e-07 / 0.001826 (grad floor 0.001826)
- stream Llama-3 128k: 8 tiles, ce/tvd/grad rel = 2.954e-08 / 2.341e-07 / 1.225e-05
- stream Qwen3 152k: 10 tiles, ce/tvd/grad rel = 2.317e-08 / 2.264e-07 / 1.229e-05
- perf 32k/BT256: liger 2.36 ms / held 32 MiB vs eager 9.235 ms / held 128 MiB
- perf Llama BT64: liger 1.306 ms / held 31.3 MiB vs eager 8.779 ms / held 125.9 MiB
- perf Qwen BT64: liger 1.061 ms / held 37.1 MiB vs eager 10.96 ms / held 150.2 MiB
- ignore partial (13 rows): ignored ce/tvd/grad abs max = 0 / 0 / 0; kept grad abs max = 1
- ignore all: ce/tvd/grad abs max = 0 / 0 / 0
- self-distill: tvd abs max = 0, grad abs max = 0
- constructed ties (n=1016): tvd_rel=1.413e-07, grad_rel=3.230e-08
- teacher requires_grad=True → teacher.grad is None = True
- nonfinite rows: ce_nan=1, tvd_nan=2, grad_nan_rows=1
- retain_graph + 3x second backward: g3 vs 3·g1 rel = 4.867e-08
- LigerFusedCETVDLoss module vs Function: ce_rel=0, tvd_rel=0
- loss dtype: ce=float32, tvd=float32
- shape mismatch_V: ValueError: student_logits and teacher_logits must have the same shape. Got (4, 128) and (4, 256).
- shape not_2d: ValueError: student_logits must be 2D (BT, V). Got 3D.
- shape bad_target: ValueError: target must have shape (4,). Got (3,).
