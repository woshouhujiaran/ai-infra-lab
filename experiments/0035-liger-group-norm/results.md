# 0035 Liger GroupNorm results

- seed: 0
- eps: 1e-06
- wall_s: 459.6
- peak_mib: 548.0
- gpu: `{'name': 'NVIDIA GeForce RTX 4060 Laptop GPU', 'memory_total_mib': 8188, 'memory_used_mib': 3, 'utilization_percent': 0, 'temperature_c': 46, 'memory_fraction_cap': 0.6, 'torch': '2.14.1+cu126', 'cuda': '12.6'}`

## 1. Numerics vs fp64 / F.group_norm

| label    | dtype | G  | width  | lig_y     | torch_y   | floor_y   | lig_dx    | torch_dx  | vs_y      | vs_dx     | vs_dw     |
| -------- | ----- | -- | ------ | --------- | --------- | --------- | --------- | --------- | --------- | --------- | --------- |
| tiny_3d  | fp32  | 2  | 64     | 5.003e-08 | 6.212e-08 | 2.589e-08 | 5.912e-08 | 8.525e-08 | 9.088e-08 | 1.188e-07 | 1.546e-07 |
| tiny_3d  | fp16  | 2  | 64     | 2.270e-04 | 1.945e-04 | 1.945e-04 | 4.909e-04 | 3.386e-04 | 2.118e-04 | 6.148e-04 | 0.001864  |
| tiny_3d  | bf16  | 2  | 64     | 0.002111  | 0.001729  | 0.001729  | 0.004064  | 0.002854  | 0.002105  | 0.005189  | 0.005719  |
| conv_4d  | fp32  | 8  | 1024   | 4.760e-08 | 4.524e-08 | 2.522e-08 | 5.667e-08 | 6.002e-08 | 5.888e-08 | 7.313e-08 | 1.319e-07 |
| conv_4d  | fp16  | 8  | 1024   | 2.276e-04 | 2.088e-04 | 2.088e-04 | 3.536e-04 | 2.697e-04 | 1.991e-04 | 4.650e-04 | 0.00221   |
| conv_4d  | bf16  | 8  | 1024   | 0.001971  | 0.001643  | 0.001643  | 0.003178  | 0.002179  | 0.002035  | 0.004051  | 0.008204  |
| wide_3d  | fp32  | 8  | 2048   | 4.551e-08 | 4.952e-08 | 2.530e-08 | 5.588e-08 | 6.655e-08 | 5.929e-08 | 7.446e-08 | 1.493e-07 |
| wide_3d  | fp16  | 8  | 2048   | 2.385e-04 | 2.072e-04 | 2.072e-04 | 4.004e-04 | 2.997e-04 | 2.361e-04 | 4.557e-04 | 0.001921  |
| wide_3d  | bf16  | 8  | 2048   | 0.001901  | 0.001659  | 0.001659  | 0.003142  | 0.00243   | 0.001823  | 0.003715  | 0.007571  |
| instance | fp32  | 16 | 1024   | 4.677e-08 | 5.005e-08 | 2.539e-08 | 5.267e-08 | 6.306e-08 | 6.156e-08 | 7.235e-08 | 1.282e-07 |
| instance | fp16  | 16 | 1024   | 2.437e-04 | 2.063e-04 | 2.063e-04 | 4.068e-04 | 2.879e-04 | 2.518e-04 | 4.636e-04 | 0.001363  |
| instance | bf16  | 16 | 1024   | 0.001883  | 0.001661  | 0.001661  | 0.003134  | 0.00254   | 0.001841  | 0.003598  | 0.00449   |
| layerish | fp32  | 1  | 131072 | 4.023e-08 | 4.452e-08 | 2.505e-08 | 4.739e-08 | 5.916e-08 | 4.697e-08 | 5.768e-08 | 1.236e-07 |
| layerish | fp16  | 1  | 131072 | 0.508     | 2.053e-04 | 2.053e-04 | 0.7044    | 4.001e-04 | 0.508     | 0.7046    | 0.7492    |
| layerish | bf16  | 1  | 131072 | 0.00178   | 0.001645  | 0.001645  | 0.002832  | 0.002418  | 0.001656  | 0.002661  | 0.006777  |

## 2. Mean-shift / one-pass variance

| dtype | shift     | op_var_rel | mean_store | rstd_store | lig_y     | torch_y   | lig_dx    | torch_dx  | vs_y      |
| ----- | --------- | ---------- | ---------- | ---------- | --------- | --------- | --------- | --------- | --------- |
| fp32  | 0         | 8.729e-08  | 9.825e-08  | 7.579e-08  | 4.627e-08 | 4.818e-08 | 6.224e-08 | 6.974e-08 | 5.023e-08 |
| fp32  | 1         | 1.653e-07  | 5.174e-08  | 7.865e-08  | 5.340e-08 | 5.537e-08 | 6.467e-08 | 7.214e-08 | 7.602e-08 |
| fp32  | 10        | 8.848e-06  | 4.770e-08  | 4.107e-06  | 2.443e-06 | 3.872e-07 | 3.961e-06 | 7.791e-08 | 2.461e-06 |
| fp32  | 100       | 7.986e-04  | 0          | 2.731e-04  | 1.838e-04 | 3.286e-06 | 3.048e-04 | 3.586e-07 | 1.838e-04 |
| fp32  | 1000      | 0.06487    | 3.738e-08  | 0.02969    | 0.01827   | 2.969e-05 | 0.02976   | 2.239e-06 | 0.01827   |
| fp32  | 1e+04     | 9.891      | 5.980e-08  | nan        | nan       | 2.821e-04 | nan       | 3.420e-05 | nan       |
| fp32  | 1.000e+05 | 890.6      | 2.762e-08  | nan        | nan       | 0.002549  | nan       | 1.971e-04 | nan       |
| fp16  | 0         | 4.734e-08  | 7.645e-04  | 3.568e-04  | 2.360e-04 | 2.040e-04 | 4.777e-04 | 3.705e-04 | 2.188e-04 |
| fp16  | 1         | 1.234e-07  | 3.277e-04  | 5.065e-04  | 3.243e-04 | 2.036e-04 | 5.379e-04 | 3.691e-04 | 3.449e-04 |
| fp16  | 10        | 7.007e-06  | 2.604e-04  | 1          | 0.6052    | 2.042e-04 | 1         | 3.810e-04 | 0.6052    |
| fp16  | 100       | 9.627e-04  | inf        | nan        | nan       | 2.041e-04 | nan       | 4.934e-04 | nan       |
| fp16  | 1000      | 0.08026    | inf        | nan        | nan       | 2.163e-04 | nan       | 4.776e-04 | nan       |
| fp16  | 1e+04     | 1          | inf        | nan        | nan       | 0.09859   | nan       | 0.009565  | nan       |
| fp16  | 1.000e+05 | nan        | nan        | nan        | nan       | nan       | nan       | nan       | nan       |
| bf16  | 0         | 6.351e-08  | 0.006632   | 0.002085   | 0.001665  | 0.001538  | 0.003157  | 0.002493  | 0.001251  |
| bf16  | 1         | 1.100e-07  | 0.00221    | 0.001975   | 0.00226   | 0.00155   | 0.003064  | 0.002503  | 0.002369  |
| bf16  | 10        | 5.053e-06  | 0.001871   | 0.09362    | 0.04408   | 0.001571  | 0.07047   | 0.002577  | 0.04411   |
| bf16  | 100       | 5.335e-04  | 1.959e-04  | nan        | nan       | 0.00158   | nan       | 0.00217   | nan       |
| bf16  | 1000      | 0.05886    | 8.200e-06  | nan        | nan       | 0.001438  | nan       | 0.002666  | nan       |
| bf16  | 1e+04     | 0          | 0          | nan        | nan       | 0.2142    | nan       | 0.005282  | nan       |
| bf16  | 1.000e+05 | 0          | 0          | 1          | 0         | 1.966     | 1         | 0.3181    | 1.063     |

## 3. Mean/RSTD dtype + backward atomic payload

| dtype | mean_dt  | mean_vs_c | rstd_vs_c | atomic | dw_vs_torch |
| ----- | -------- | --------- | --------- | ------ | ----------- |
| fp32  | float32  | 1.557e-07 | 3.942e-08 | fp32   | 1.751e-07   |
| fp16  | float16  | 8.206e-04 | 2.700e-04 | bf16   | 0.002687    |
| bf16  | bfloat16 | 0.00863   | 0.003015  | bf16   | 0.008924    |

Note: group_norm_forward allocates Mean/RSTD with dtype=X.dtype; group_norm_backward sets triton_dtype = fp32 if X is fp32 else bf16 (so fp16 inputs atomic_add dW/dB as bf16 into an fp16 buffer).

## 4. Determinism (`atomic_add` dW/dB)

| dtype | y    | dx   | dw    | db    | dw_pair   | db_pair   | err |
| ----- | ---- | ---- | ----- | ----- | --------- | --------- | --- |
| fp32  | True | True | False | False | 3.815e-06 | 3.815e-06 | -   |
| fp16  | True | True | False | False | 0.01562   | 0.01562   | -   |
| bf16  | True | True | False | False | 0.25      | 0.25      | -   |

## 5. Layouts

| case             | shape            | contig | vs_torch_y | vs_torch_dx | err                                                                                                                      |
| ---------------- | ---------------- | ------ | ---------- | ----------- | ------------------------------------------------------------------------------------------------------------------------ |
| 3d               | [4, 16, 64]      | True   | 5.500e-08  | 6.423e-08   | -                                                                                                                        |
| 4d               | [2, 16, 16, 16]  | True   | 7.065e-08  | 8.581e-08   | -                                                                                                                        |
| 5d               | [2, 16, 4, 8, 8] | True   | 7.065e-08  | 8.581e-08   | -                                                                                                                        |
| channels_last_4d | [2, 16, 16, 16]  | False  | -          | -           | RuntimeError: view size is not compatible with input tensor's size and stride (at least one dimension spans across two c |
| strided_last_dim | [2, 16, 16, 16]  | False  | 4.797e-08  | 5.267e-08   | -                                                                                                                        |
| channels_on_dim0 | [16, 2, 16, 16]  | True   | -          | -           | RuntimeError: Expected number of channels in input to be divisible by num_groups, but got input of shape [16, 2, 16, 16] |
| 2d_input         | [2, 16]          | True   | -          | -           | AssertionError: Input must have atleast 3 dimensions, got 2                                                              |

Module quirks: `{'bias_False_is_Parameter': True, 'bias_False_all_zero': True, 'weight_requires_grad': True, 'bias_requires_grad': True, 'extra_repr_error': "AttributeError: 'LigerGroupNorm' object has no attribute 'hidden_size'", 'bias_True_init_std': 0.84178996, 'bias_True_init_is_randn_not_zeros': True, 'groups_not_dividing': 'AssertionError: Number of channels 15 must be divisible by num_groups 4'}`

## 6. Group-width limit

| label            | width | BLOCK | y_vs_torch | dx_vs_torch | err |
| ---------------- | ----- | ----- | ---------- | ----------- | --- |
| ok_8k            | 8192  | 8192  | 5.102e-08  | 5.302e-08   | -   |
| ok_65k           | 65536 | 65536 | 1.752e-08  | 5.063e-08   | -   |
| over_65k         | 65544 | 65536 | 3.721e-08  | 4.417e-08   | -   |
| ok_groups_65k    | 32768 | 32768 | 5.916e-08  | 6.396e-08   | -   |
| over_groups      | 65536 | 65536 | 6.301e-08  | 6.580e-08   | -   |
| over_groups_plus | 65544 | 65536 | 9.362e-08  | 9.602e-08   | -   |

## 7. Edges

| case      | lig_y    | torch_y  | vs       | lig_fin | torch_fin | err |
| --------- | -------- | -------- | -------- | ------- | --------- | --- |
| normal    | 0.00184  | 0.001647 | 0.001605 | 1       | 1         | -   |
| all_zero  | 0        | 0        | 0        | 1       | 1         | -   |
| all_one   | 0        | 0        | 0        | 1       | 1         | -   |
| large_1e3 | 0.001821 | 0.001645 | 0.001766 | 1       | 1         | -   |
| large_1e5 | 0.00203  | 0.001649 | 0.002178 | 1       | 1         | -   |
| nan_cell  | nan      | nan      | nan      | 0.875   | 0.875     | -   |
| inf_cell  | nan      | nan      | nan      | 0.875   | 0.875     | -   |

## 8. Memory / latency (bf16)

| label             | lig_fwd | torch_fwd | cmp_fwd | lig_fb | torch_fb | lig_peak | torch_peak |
| ----------------- | ------- | --------- | ------- | ------ | -------- | -------- | ---------- |
| N2_C32_G8_64x64   | 0.0205  | 0.0278    | 0.0342  | 0.0493 | 0.0992   | 1.5      | 1.51       |
| N4_C64_G8_32x32   | 0.0463  | 0.0649    | 0.0337  | 0.1671 | 0.1809   | 1.5      | 1.51       |
| N8_C128_G16_32x32 | 0.047   | 0.0896    | 0.106   | 0.1632 | 0.2311   | 6        | 6.02       |
| N2_C64_G8_128x128 | 0.5233  | 0.1279    | 0.2282  | 0.6124 | 0.1855   | 12       | 12.01      |

## 9. Bandwidth (bf16, useful ~2·|x|)

| label        | lig_GB/s | torch_GB/s | cmp_GB/s | lig_ms | torch_ms | lig_fb | torch_fb |
| ------------ | -------- | ---------- | -------- | ------ | -------- | ------ | -------- |
| C32_G8_S64   | 89.7     | 57.7       | 97.8     | 0.0234 | 0.0364   | 0.0599 | 0.1015   |
| C64_G8_S64   | 3.4      | 10.2       | 169.5    | 1.246  | 0.4116   | 1.578  | 0.8602   |
| C128_G16_S64 | 12.4     | 19.9       | 249.1    | 0.6738 | 0.421    | 1.007  | 0.9085   |
| C32_G8_S128  | 14.1     | 62.8       | 28.6     | 0.2976 | 0.0668   | 0.3433 | 0.1546   |
| C64_G8_S128  | 16.8     | 68.4       | 30.3     | 0.498  | 0.1227   | 0.574  | 0.1764   |

Copy ceiling: `{'ms': 1.1762, 'gbs': 228.2, 'bytes': 134217728}`
