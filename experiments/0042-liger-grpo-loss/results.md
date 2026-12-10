# 0042 Liger GRPO loss results

- GPU: NVIDIA GeForce RTX 4060 Laptop GPU (torch 2.14.1+cu126, cuda 12.6, triton 3.8.0)
- Upstream Liger-Kernel: 1ab779ff0990
- Triton cache: fresh temp dir per run; runtime-L copy replaces 5 `L: tl.constexpr`
- Seed: 0

## Numerics vs fp64 (B 8, L 200, V 32003, bf16 logits, T 0.9, beta 0.04, eps 0.2/0.28; rel L2)

| config                          | clip frac | bf16 grad floor | Liger loss | Liger grad | TRL-bf16 loss | TRL-bf16 grad | fp32 loss | fp32 grad | Liger clip |d| | Liger KL rel | inplace bit-eq |
| ------------------------------- | --------- | --------------- | ---------- | ---------- | ------------- | ------------- | --------- | --------- | -------------- | ------------ | -------------- |
| grpo                            | 0.05203   | 0.001758        | 7.439e-07  | 0.001758   | 0.03494       | 0.1253        | 5.066e-08 | 0.001758  | 2.520e-10      | 6.519e-08    | True           |
| bnpo                            | 0.05203   | 0.001583        | 1.117e-07  | 0.001583   | 0.003562      | 0.1288        | 2.861e-08 | 0.001583  | 2.520e-10      | 6.519e-08    | True           |
| dr_grpo                         | 0.05203   | 0.001762        | 9.573e-08  | 0.001762   | 0.003562      | 0.1289        | 2.653e-08 | 0.001762  | 2.520e-10      | 6.519e-08    | True           |
| dapo                            | 0.05203   | 0.001583        | 1.117e-07  | 0.001583   | 0.003562      | 0.1288        | 2.861e-08 | 0.001583  | 2.520e-10      | 6.519e-08    | True           |
| luspo                           | 0.05203   | 0.001622        | 4.892e-08  | 3.489e+36  | 0.002416      | 0.1407        | 7.778e-08 | 0.001622  | 2.520e-10      | 6.519e-08    | True           |
| cispo (eps_high 1.1)            | 0.1415    | 0.001491        | 1.165e-07  | 0.001491   | 0.001739      | 0.01578       | 2.198e-08 | 0.001491  | 2.295e-09      | 6.519e-08    | True           |
| sapo                            | 0         | 0.001681        | 3.186e-06  | 0.001681   | 0.008086      | 0.01916       | 8.093e-07 | 0.001681  | 0              | 6.519e-08    | True           |
| dapo beta 0                     | 0.05203   | 0.0017          | 1.149e-07  | 0.0017     | 0.003487      | 0.1288        | 4.968e-08 | 0.0017    | 2.520e-10      | -            | True           |
| grpo on-policy (old None)       | 0         | 0.001877        | 9.925e-06  | 0.001877   | 0.007981      | 0.003954      | 9.925e-06 | 0.001877  | 0              | 6.519e-08    | True           |
| grpo delta 1.5 (> 1+eps_high)   | 0.05203   | 0.001759        | 3.225e-07  | 0.001759   | 0.03704       | 0.1256        | 4.858e-07 | 0.001759  | 2.520e-10      | 6.519e-08    | True           |
| grpo delta 1.1 (< 1+eps_high)   | 0.05203   | 0.001802        | 2.304e-06  | 0.4888     | 0.01915       | 0.2488        | 4.877e-07 | 0.001802  | 2.520e-10      | 6.519e-08    | True           |
| grpo bias-corrected KL          | 0.05203   | 0.001751        | 1.601e-06  | 0.001751   | 0.03478       | 0.1253        | 2.375e-06 | 0.001751  | 2.520e-10      | 8.452e-08    | True           |
| dapo vllm ratio (B,L)           | 0.05203   | 0.001635        | 1.243e-07  | 0.001635   | 0.003913      | 0.1344        | 4.135e-08 | 0.001635  | 2.520e-10      | 6.519e-08    | True           |
| grpo sequence (GSPO)            | 0         | 0.001793        | 5.216e-06  | 0.001793   | 0.05934       | 0.004088      | 1.903e-06 | 0.001793  | 0              | 6.519e-08    | True           |
| grpo sequence + delta + bias KL | 0         | 0.001846        | 1.260e-06  | 0.001846   | 0.0594        | 0.004101      | 9.508e-07 | 0.001846  | 0              | 3.275e-08    | True           |

### Temperature (grpo)

| T   | bf16 grad floor | Liger loss | Liger grad | TRL-bf16 loss | TRL-bf16 grad |
| --- | --------------- | ---------- | ---------- | ------------- | ------------- |
| 0.6 | 0.001615        | 4.605e-06  | 0.001615   | 0.01955       | 0.1433        |
| 1   | 0.001572        | 3.753e-06  | 0.001572   | 0.02931       | 0.03924       |
| 1.3 | 0.00159         | 3.705e-06  | 0.00159    | 0.0178        | 0.1347        |

## In-place dlogits

| case                                                     | result                                                                                                    |
| -------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| leaf logits after backward (default inplace=True)        | {"frac_changed": 0.99999994, "max_abs_logits_after": 0.00309753, "grad_shares_storage_with_logits": true} |
| LM head + GRPO, aux z-loss none: inplace=True vs False   | {"dhidden_rel": 0.0, "dW_rel": 0.0}                                                                       |
| LM head + GRPO, aux z-loss before: inplace=True vs False | {"dhidden_rel": NaN, "dW_rel": Infinity}                                                                  |
| LM head + GRPO, aux z-loss after: inplace=True vs False  | {"dhidden_rel": 0.0, "dW_rel": 0.0}                                                                       |
| entropy of logits read after backward (inplace=True)     | {"before": 7.29640341, "after": 10.20620155}                                                              |
| retain_graph second backward, inplace=False              | {"dhidden_rel_2nd_vs_1st": 0.0, "dW_rel_2nd_vs_1st": 0.0}                                                 |
| retain_graph second backward, inplace=True               | {"dhidden_rel_2nd_vs_1st": NaN, "dW_rel_2nd_vs_1st": NaN}                                                 |

## constexpr L: first-call cost per completion length (B 4, V 32000, fwd+bwd)

| kernels                | L   | first call ms | new fwd variants | new bwd variants |
| ---------------------- | --- | ------------- | ---------------- | ---------------- |
| upstream (L constexpr) | 128 | 672.2         | 1                | 1                |
| upstream (L constexpr) | 129 | 643.9         | 1                | 1                |
| upstream (L constexpr) | 200 | 616.3         | 1                | 1                |
| upstream (L constexpr) | 256 | 613.3         | 1                | 1                |
| upstream (L constexpr) | 333 | 625.1         | 1                | 1                |
| upstream (L constexpr) | 512 | 672.5         | 1                | 1                |
| upstream (L constexpr) | 777 | 669.9         | 1                | 1                |
| runtime L              | 128 | 643.6         | 1                | 1                |
| runtime L              | 129 | 652.5         | 1                | 1                |
| runtime L              | 200 | 15.85         | 0                | 0                |
| runtime L              | 256 | 21.11         | 0                | 0                |
| runtime L              | 333 | 28.13         | 0                | 0                |
| runtime L              | 512 | 43.31         | 0                | 0                |
| runtime L              | 777 | 64.48         | 0                | 0                |

### Warm fwd+bwd (B 4, median of 10)

| V      | L   | upstream warm ms | runtime L warm ms |
| ------ | --- | ---------------- | ----------------- |
| 32000  | 256 | 1.126            | 1.089             |
| 32000  | 333 | 1.627            | 1.505             |
| 32000  | 777 | 3.2              | 3.248             |
| 151936 | 256 | 4.397            | 4.373             |
| 151936 | 333 | 7.543            | 7.471             |
| 151936 | 777 | 16.83            | 14.29             |

### Other constexpr scalars

| upstream, L 256          | first call ms | new fwd variants | new bwd variants |
| ------------------------ | ------------- | ---------------- | ---------------- |
| baseline T 0.9 beta 0.04 | 1.321         | 0                | 0                |
| temperature 1.0          | 820.2         | 1                | 1                |
| temperature 0.9000001    | 627.7         | 1                | 1                |
| beta 0.05                | 623.5         | 1                | 1                |
| beta 0.0                 | 640.2         | 1                | 1                |
| eps_high 0.3             | 629.8         | 1                | 1                |

### Simulated run: 24 steps, max completion length uniform in [64, 512], B 4, V 151936

| kernels                | first pass s | cached pass s | compile overhead s | fwd variants | bwd variants |
| ---------------------- | ------------ | ------------- | ------------------ | ------------ | ------------ |
| upstream (L constexpr) | 19.67        | 0.1667        | 19.5               | 50           | 51           |
| runtime L              | 1.786        | 0.1384        | 1.647              | 6            | 6            |

Runtime-L results bit-identical to upstream: {'token': True, 'sequence': True}

## Edges / API

| case                                                         | result                                                                                                                           |
| ------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------- |
| fused_selective_log_softmax default temperature (0.9) vs T=1 | {"rel_err_masked": 0.03424666, "mean_logp_T1": -7.20488107, "mean_logp_default": -7.22623968}                                    |
| fused_selective_log_softmax T=1 vs fp64                      | {"rel_err_masked": 4e-08, "masked_positions_value": 0.0}                                                                         |
| fused_selective_log_softmax with prompt+completion ids/mask  | {"bit_equal": true}                                                                                                              |
| cispo with default eps_high 0.4: clipped-token fraction      | {"is_clipped_frac": 0.53173774}                                                                                                  |
| cispo eps_high 5.0: clipped-token fraction                   | {"is_clipped_frac": 0.0}                                                                                                         |
| logits (B, L, V) with ids/mask (B, L): no +1 position        | {"error": "RuntimeError: The size of tensor a (199) must match the size of tensor b (200) at non-singleton dimension 1"}         |
|   ... per-row logp error when ids keep L columns (rows 0..7) | {"rel": [5e-08, 0.89338809, 0.89859462, 0.86408591, 0.95398151, 0.92608457, 1.00034661, 0.89290427], "ref_loss_L-1": 0.00762926} |
| completion_ids = full_ids[:, -L:] (strided)                  | {"error": "AssertionError: "}                                                                                                    |
| completion_mask = full_mask[:, -L:] (strided)                | {"error": "AssertionError: "}                                                                                                    |
| bool mask                                                    | {"loss_rel_vs_long_mask": 0.0, "grad_bit_equal": true}                                                                           |
| float mask                                                   | {"loss_rel_vs_long_mask": 0.0, "grad_bit_equal": true}                                                                           |
| advantages (B,1)                                             | {"loss_rel_vs_long_mask": 0.0, "grad_bit_equal": true}                                                                           |
| vllm (B,)                                                    | {"loss_rel": 2e-08, "grad_rel": 0.00160738}                                                                                      |
| vllm (B,1)                                                   | {"loss_rel": 2e-08, "grad_rel": 0.00160738}                                                                                      |
| vllm (B,L) broadcast                                         | {"loss_rel": 2e-08, "grad_rel": 0.00160738}                                                                                      |
| one all-masked row (grpo)                                    | {"loss_rel": 2.3e-07, "grad_rel": 0.0016857, "row_grad_max": 0.0}                                                                |
| all tokens masked (dapo)                                     | {"loss": 0.0, "grad_max": 0.0}                                                                                                   |
| reduce=False + manual grpo reduction                         | {"loss_rel": 3.67e-06, "grad_rel": 0.00168314}                                                                                   |
| luspo reduce=True backward                                   | {"grad_rel": 8.72740419, "grad_finite_frac": 1.0, "two_runs_bit_equal": true}                                                    |
| luspo reduce=False + manual reduction                        | {"loss_rel": 1e-08, "grad_rel": 0.00161157}                                                                                      |
| temperature 0                                                | {"loss": 1e-08, "grad_finite_frac": 0.40236318}                                                                                  |

## Latency / memory (bf16 logits, dapo, beta 0.04, T 1; extra peak excludes the logits)

| shape                  | logits MiB | path         | variant                     | median ms | extra peak MiB |
| ---------------------- | ---------- | ------------ | --------------------------- | --------- | -------------- |
| Qwen3 V151936 B8 L256  | 595.8      | fwd+bwd      | liger inplace               | 9.581     | 0.04883        |
| Qwen3 V151936 B8 L256  | 595.8      | fwd+bwd      | liger inplace=False         | 9.606     | 596            |
| Qwen3 V151936 B8 L256  | 595.8      | fwd+bwd      | TRL-style bf16 eager        | 49.63     | 1190           |
| Qwen3 V151936 B8 L256  | 595.8      | fwd+bwd      | fp32 eager                  | 84.24     | 3564           |
| Qwen3 V151936 B8 L256  | 595.8      | fwd+bwd      | fp32 torch.compile          | 22.48     | 1784           |
| Qwen3 V151936 B8 L256  | 595.8      | no-grad logp | fused_selective_log_softmax | 2.006     | 0.007812       |
| Qwen3 V151936 B8 L256  | 595.8      | no-grad logp | TRL-style bf16 rows         | 12.31     | 668.2          |
| Qwen3 V151936 B8 L256  | 595.8      | no-grad logp | fp32 upcast                 | 32.44     | 2376           |
| Qwen3 V151936 B8 L512  | 1189       | fwd+bwd      | liger inplace               | 15.52     | 0.0957         |
| Qwen3 V151936 B8 L512  | 1189       | fwd+bwd      | liger inplace=False         | 15.32     | 1190           |
| Qwen3 V151936 B8 L512  | 1189       | fwd+bwd      | TRL-style bf16 eager        | OOM       | -              |
| Qwen3 V151936 B8 L512  | 1189       | fwd+bwd      | fp32 eager                  | OOM       | -              |
| Qwen3 V151936 B8 L512  | 1189       | fwd+bwd      | fp32 torch.compile          | OOM       | -              |
| Qwen3 V151936 B8 L512  | 1189       | no-grad logp | fused_selective_log_softmax | 3.857     | 0.01562        |
| Qwen3 V151936 B8 L512  | 1189       | no-grad logp | TRL-style bf16 rows         | 24.59     | 1336           |
| Qwen3 V151936 B8 L512  | 1189       | no-grad logp | fp32 upcast                 | OOM       | -              |
| Qwen3 V151936 B16 L512 | 2379       | fwd+bwd      | liger inplace               | 25.62     | 0.1895         |
| Qwen3 V151936 B16 L512 | 2379       | fwd+bwd      | liger inplace=False         | OOM       | -              |
| Qwen3 V151936 B16 L512 | 2379       | fwd+bwd      | TRL-style bf16 eager        | OOM       | -              |
| Qwen3 V151936 B16 L512 | 2379       | fwd+bwd      | fp32 eager                  | OOM       | -              |
| Qwen3 V151936 B16 L512 | 2379       | fwd+bwd      | fp32 torch.compile          | OOM       | -              |
| Qwen3 V151936 B16 L512 | 2379       | no-grad logp | fused_selective_log_softmax | 9.947     | 0.03125        |
| Qwen3 V151936 B16 L512 | 2379       | no-grad logp | TRL-style bf16 rows         | OOM       | -              |
| Qwen3 V151936 B16 L512 | 2379       | no-grad logp | fp32 upcast                 | OOM       | -              |
| Llama3 V128256 B8 L512 | 1004       | fwd+bwd      | liger inplace               | 10.87     | 0.0957         |
| Llama3 V128256 B8 L512 | 1004       | fwd+bwd      | liger inplace=False         | 10.75     | 1004           |
| Llama3 V128256 B8 L512 | 1004       | fwd+bwd      | TRL-style bf16 eager        | 69.93     | 2009           |
| Llama3 V128256 B8 L512 | 1004       | fwd+bwd      | fp32 eager                  | OOM       | -              |
| Llama3 V128256 B8 L512 | 1004       | fwd+bwd      | fp32 torch.compile          | 37.88     | 3008           |
| Llama3 V128256 B8 L512 | 1004       | no-grad logp | fused_selective_log_softmax | 2.968     | 0.01562        |
| Llama3 V128256 B8 L512 | 1004       | no-grad logp | TRL-style bf16 rows         | 20.72     | 1127           |
| Llama3 V128256 B8 L512 | 1004       | no-grad logp | fp32 upcast                 | OOM       | -              |


Elapsed: 100.8s. Peak allocated observed: 4176.3 MiB.
