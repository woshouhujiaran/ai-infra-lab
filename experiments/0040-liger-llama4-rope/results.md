# 0040 Liger Llama4 RoPE results

- GPU: NVIDIA GeForce RTX 4060 Laptop GPU (torch 2.14.1+cu126, cuda 12.6)
- Upstream Liger-Kernel: 1ab779ff0990
- Seed: 0

## Numerics

| dtype | BS      | heads    | liger_q   | floor_q   | vs_eager_q | liger_dq  | real_freqs_q |
| ----- | ------- | -------- | --------- | --------- | ---------- | --------- | ------------ |
| fp32  | B1/S128 | 16/4x128 | 3.087e-08 | 2.525e-08 | 0          | 3.075e-08 | 0            |
| fp32  | B2/S64  | 8/2x64   | 3.074e-08 | 2.518e-08 | 0          | 3.068e-08 | 0            |
| fp32  | B1/S97  | 12/2x96  | 3.092e-08 | 2.531e-08 | 0          | 3.080e-08 | 0            |
| fp32  | B1/S32  | 4/1x128  | 2.994e-08 | 2.508e-08 | 0          | 3.053e-08 | 0            |
| fp16  | B1/S128 | 16/4x128 | 2.064e-04 | 2.064e-04 | 0          | 2.064e-04 | 0            |
| fp16  | B2/S64  | 8/2x64   | 2.068e-04 | 2.068e-04 | 0          | 2.057e-04 | 0            |
| fp16  | B1/S97  | 12/2x96  | 2.053e-04 | 2.053e-04 | 0          | 2.050e-04 | 0            |
| fp16  | B1/S32  | 4/1x128  | 2.057e-04 | 2.057e-04 | 0          | 2.021e-04 | 0            |
| bf16  | B1/S128 | 16/4x128 | 0.001644  | 0.001644  | 0          | 0.001635  | 0            |
| bf16  | B2/S64  | 8/2x64   | 0.001627  | 0.001627  | 0          | 0.001618  | 0            |
| bf16  | B1/S97  | 12/2x96  | 0.001643  | 0.001643  | 0          | 0.001628  | 0            |
| bf16  | B1/S32  | 4/1x128  | 0.001572  | 0.001572  | 0          | 0.001584  | 0            |

## Edges / API

| case                      | metric                       | a      | b         | c                                                                                                         |
| ------------------------- | ---------------------------- | ------ | --------- | --------------------------------------------------------------------------------------------------------- |
| inplace contiguous BSHD   | q/k mutated                  | True   | True      | same_ptr=True                                                                                             |
| imag_sign=-1 == conj      | bwd_vs_conj / roundtrip      | 0      | 5.822e-08 | True                                                                                                      |
| B>1 per-batch pos         | liger vs HF                  | 0.4465 | 0         | 0.5254                                                                                                    |
| real freqs (imag dropped) | fused finite / vision vs ref | 0.9989 | 0         | 1                                                                                                         |
| freqs S=32 for q S=64     | liger/eager                  | 1      | False     | RuntimeError: The size of tensor a (64) must match the size of tensor b (32) at non-singleton dimension 1 |
| retain_graph              | fresh/reused/mut             | 0      | 0.9144    | True                                                                                                      |
| head-parallel GQA 16/4    | q/k/dq vs HF                 | 0      | 0         | 0                                                                                                         |
| text wrapper == Function  | q/k rel                      | 0      | 0         | -                                                                                                         |

## Memory

| shape           | S    | n_q | variant       | held_fwd_MiB | peak_MiB | qk_or_err |
| --------------- | ---- | --- | ------------- | ------------ | -------- | --------- |
| Llama4-text-ish | 512  | 32  | liger         | 0            | 15       | 5         |
| Llama4-text-ish | 512  | 32  | eager_hf      | 5            | 33.25    | 5         |
| Llama4-text-ish | 512  | 32  | torch_compile | 5            | 32.25    | 5         |
| GQA-16/4        | 512  | 16  | liger         | 0            | 7.5      | 2.5       |
| GQA-16/4        | 512  | 16  | eager_hf      | 2.5          | 16.75    | 2.5       |
| GQA-16/4        | 512  | 16  | torch_compile | 2.5          | 16.25    | 2.5       |
| long_S          | 2048 | 16  | liger         | 0            | 30       | 10        |
| long_S          | 2048 | 16  | eager_hf      | 10           | 67       | 10        |
| long_S          | 2048 | 16  | torch_compile | 10           | 65       | 10        |

## Bandwidth

| label          | S    | n_q | fwd_ms  | fwd_GB/s | fb_ms   |
| -------------- | ---- | --- | ------- | -------- | ------- |
| copy_128MiB    | -    | -   | 13.22   | 10.15    | -       |
| S256/liger     | 256  | 16  | 0.026   | 105.8    | 0.06017 |
| S256/eager_hf  | 256  | 16  | 0.04668 | 58.96    | 0.1395  |
| S256/compile   | 256  | 16  | 0.04882 | 56.39    | 0.1691  |
| S1024/liger    | 1024 | 16  | 0.09316 | 118.2    | 0.185   |
| S1024/eager_hf | 1024 | 16  | 0.1557  | 70.72    | 0.2873  |
| S1024/compile  | 1024 | 16  | 0.1568  | 70.23    | 0.281   |
| S4096/liger    | 4096 | 16  | 0.3694  | 119.2    | 0.7785  |
| S4096/eager_hf | 4096 | 16  | 1.101   | 39.99    | 2.163   |
| S4096/compile  | 4096 | 16  | 1.021   | 43.16    | 1.888   |


Elapsed: 28.5s. Peak allocated observed: 718.0 MiB.
