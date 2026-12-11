# 0043 Liger tiled MLP results

- GPU: NVIDIA GeForce RTX 4060 Laptop GPU (torch 2.14.1+cu126, cuda 12.6, triton 3.8.0)
- Upstream Liger-Kernel: 1ab779ff0990
- Seed: 0

## Numerics vs fp64 (B 1, S 4096, H 2048, I 8192; rel L2)

| dtype    | variant         | Y         | dX        | dW_gate   | dW_up     | dW_down   | Y==untiled | dX==untiled | dW_down vs untiled |
| -------- | --------------- | --------- | --------- | --------- | --------- | --------- | ---------- | ----------- | ------------------ |
| float32  | eager           | 2.027e-06 | 2.019e-06 | 1.323e-06 | 1.350e-06 | 1.350e-06 | False      | False       | 1.707e-07          |
| float32  | liger untiled   | 2.028e-06 | 2.019e-06 | 1.323e-06 | 1.351e-06 | 1.351e-06 | True       | True        | 0                  |
| float32  | tiled shards=1  | 2.028e-06 | 2.019e-06 | 1.323e-06 | 1.351e-06 | 1.351e-06 | True       | True        | 0                  |
| float32  | tiled shards=2  | 2.028e-06 | 2.019e-06 | 1.260e-06 | 1.289e-06 | 1.289e-06 | True       | True        | 5.476e-07          |
| float32  | tiled shards=4  | 1.368e-06 | 1.354e-06 | 1.323e-06 | 1.351e-06 | 1.351e-06 | False      | False       | 0                  |
| float32  | tiled shards=8  | 1.368e-06 | 1.354e-06 | 1.260e-06 | 1.289e-06 | 1.289e-06 | False      | False       | 5.482e-07          |
| float32  | tiled shards=16 | 6.696e-07 | 7.688e-07 | 5.533e-07 | 5.431e-07 | 5.429e-07 | False      | False       | 1.424e-06          |
| float32  | tiled shards=32 | 6.696e-07 | 7.138e-07 | 5.199e-07 | 5.090e-07 | 5.089e-07 | False      | False       | 1.417e-06          |
| float32  | tiled shards=64 | 6.733e-07 | 6.799e-07 | 5.839e-07 | 5.721e-07 | 5.718e-07 | False      | False       | 1.416e-06          |
| bfloat16 | eager           | 0.005715  | 0.005756  | 0.005439  | 0.005447  | 0.005446  | True       | False       | 0                  |
| bfloat16 | liger untiled   | 0.005715  | 0.005498  | 0.005181  | 0.005159  | 0.005446  | True       | True        | 0                  |
| bfloat16 | tiled shards=1  | 0.005715  | 0.005498  | 0.005181  | 0.005159  | 0.005446  | True       | True        | 0                  |
| bfloat16 | tiled shards=2  | 0.005467  | 0.005498  | 0.005486  | 0.005467  | 0.005737  | False      | True        | 0.00286            |
| bfloat16 | tiled shards=4  | 0.005715  | 0.005984  | 0.005834  | 0.005813  | 0.00607   | True       | False       | 0.003529           |
| bfloat16 | tiled shards=8  | 0.005715  | 0.005984  | 0.006354  | 0.006337  | 0.006574  | True       | False       | 0.004357           |
| bfloat16 | tiled shards=16 | 0.006443  | 0.006464  | 0.007418  | 0.007408  | 0.007614  | False      | False       | 0.006579           |
| bfloat16 | tiled shards=32 | 0.006988  | 0.007     | 0.008991  | 0.008988  | 0.00916   | False      | False       | 0.008523           |
| bfloat16 | tiled shards=64 | 0.005467  | 0.005498  | 0.01092   | 0.01091   | 0.01106   | False      | True        | 0.009901           |

## Memory / latency vs sequence length (B 1, H 2048, I 8192, bf16)

Extra memory is over weights + weight grads + x + dY (allocated after a warm-up step).

| S     | method            | held MiB | extra peak MiB | fwd no_grad ms | fwd+bwd ms | error |
| ----- | ----------------- | -------- | -------------- | -------------- | ---------- | ----- |
| 4096  | eager             | 272      | 400            | 14.96          | 46.14      | -     |
| 4096  | liger untiled     | 208      | 304            | 14.53          | 44.5       | -     |
| 4096  | checkpoint(liger) | 16       | 304            | 14.72          | 54.6       | -     |
| 4096  | tiled auto (2)    | 16       | 200            | 14.94          | 60.59      | -     |
| 8192  | eager             | 544      | 800            | 29.86          | 90.92      | -     |
| 8192  | liger untiled     | 416      | 576            | 28.75          | 87.7       | -     |
| 8192  | checkpoint(liger) | 32       | 576            | 28.96          | 107.6      | -     |
| 8192  | tiled auto (4)    | 32       | 232            | 29.45          | 121        | -     |
| 16384 | eager             | 1088     | 1600           | 59.71          | 180        | -     |
| 16384 | liger untiled     | 832      | 1120           | 57.46          | 173.5      | -     |
| 16384 | checkpoint(liger) | 64       | 1120           | 57.64          | 212.9      | -     |
| 16384 | tiled auto (8)    | 64       | 296            | 58.79          | 241.6      | -     |
| 32768 | eager             | 2176     | 3200           | 119.2          | 356.9      | -     |
| 32768 | liger untiled     | 1664     | 2208           | 114.5          | 343.5      | -     |
| 32768 | checkpoint(liger) | 128      | 2208           | 115.1          | 422.9      | -     |
| 32768 | tiled auto (16)   | 128      | 424            | 117.3          | 483.5      | -     |
| 65536 | eager             | -        | -              | -              | -          | OOM   |
| 65536 | liger untiled     | -        | -              | -              | -          | OOM   |
| 65536 | checkpoint(liger) | -        | -              | -              | -          | OOM   |
| 65536 | tiled auto (32)   | 256      | 680            | 234.4          | 967.4      | -     |

### Shard count at S 16384

| shards | tokens/shard | held MiB | extra peak MiB | fwd no_grad ms | fwd+bwd ms | fwd+bwd / untiled |
| ------ | ------------ | -------- | -------------- | -------------- | ---------- | ----------------- |
| 1      | 16384        | 64       | 1248           | 58.13          | 232.6      | 1.34              |
| 2      | 8192         | 64       | 704            | 58.02          | 234        | 1.348             |
| 4      | 4096         | 64       | 432            | 58.14          | 236.5      | 1.362             |
| 8      | 2048         | 64       | 296            | 58.83          | 241.9      | 1.393             |
| 16     | 1024         | 64       | 228            | 59.3           | 251.8      | 1.451             |
| 32     | 512          | 64       | 194            | 58.58          | 270.5      | 1.558             |
| 64     | 256          | 64       | 177            | 60.87          | 313.6      | 1.806             |
| 256    | 64           | 64       | 164.2          | 119.5          | 780.6      | 4.497             |

## Auto shards `ceil(S / H)` vs batch at 16384 tokens (H 2048, I 8192, bf16)

| B  | S     | shards  | n | fwd tok/shard | bwd tok/shard | held MiB | extra peak MiB | fwd+bwd ms | error |
| -- | ----- | ------- | - | ------------- | ------------- | -------- | -------------- | ---------- | ----- |
| 1  | 16384 | auto    | 8 | 2048          | 2048          | 64       | 296            | 241.9      | -     |
| 1  | 16384 | fixed 8 | 8 | 2048          | 2048          | 64       | 296            | 241.9      | -     |
| 4  | 4096  | auto    | 2 | 8192          | 8192          | 64       | 704            | 235.1      | -     |
| 4  | 4096  | fixed 8 | 8 | 2048          | 2048          | 64       | 296            | 242.7      | -     |
| 16 | 1024  | auto    | 1 | 16384         | 16384         | 64       | 1248           | 232.6      | -     |
| 16 | 1024  | fixed 8 | 8 | 2048          | 2048          | 64       | 296            | 242.8      | -     |
| 2D | 16384 | auto    | 8 | 2048          | 2048          | 64       | 296            | 241.8      | -     |

## Edges / API (H 512, I 1536, fp32, B 2, S 1000, 4 shards unless noted)

| case                                     | result                                                                                                                                                           |
| ---------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| x.requires_grad=False, weights trainable | untiled_out_requires_grad=True; untiled_dW_down_is_none=False; tiled_out_requires_grad=False; tiled_backward=RuntimeError: element 0 of tensors does not require |
| x no grad, downstream param trainable    | loss_backward=ok; downstream_w_grad_set=True; mlp_dW_down_is_none=True                                                                                           |
| dropout p=0.1 inside fn (same seed)      | tiled_Y_eq_plain=True; tiled_dX_rel_vs_plain=0.4455; tiled_dW_down_rel_vs_plain=0.4467; checkpoint_Y_eq_plain=True; checkpoint_dX_rel_vs_plain=0                 |
| fn output width I != hidden H            | forward_shape=(2, 1000, 1536); backward=RuntimeError: Mismatch in shape: grad_output[0] has a shape of torch.Size([500, 512]) and output[0] has a shape of torch |
| shards=3 on S=1000                       | Y_rel=3.814e-07; dX_rel=4.796e-07; dW_down_rel=4.177e-07; fwd_bwd_ms_cold=6.769                                                                                  |
| shards=7 on S=1000                       | Y_rel=6.078e-07; dX_rel=6.100e-07; dW_down_rel=6.188e-07; fwd_bwd_ms_cold=19.4                                                                                   |
| shards=1500 > S=1000                     | Y_rel=5.364e-07; dX_rel=5.415e-07; dW_down_rel=7.962e-07; fwd_bwd_ms_cold=968.8                                                                                  |
| shards=5000 > B*S=2000                   | Y_rel=5.364e-07; dX_rel=5.646e-07; dW_down_rel=9.493e-07; fwd_bwd_ms_cold=1774                                                                                   |
| 2D [2000, H], shards=6                   | Y_rel=3.872e-07; dX_rel=3.894e-07; dW_down_rel=4.268e-07; fwd_bwd_ms_cold=14.58                                                                                  |
| grad accumulation, 2 micro-batches       | dW_gate_rel=5.917e-07; dW_down_rel=5.872e-07                                                                                                                     |
| stride-0 dY from y.sum()                 | dX_rel=5.741e-07                                                                                                                                                 |


Elapsed: 78.0s. Peak allocated observed: 4432.2 MiB.
