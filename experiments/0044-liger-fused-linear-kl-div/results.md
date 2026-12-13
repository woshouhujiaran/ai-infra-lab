# 0044 Liger fused linear KL results

- GPU: NVIDIA GeForce RTX 4060 Laptop GPU (torch 2.14.1+cu126, cuda 12.6, triton 3.8.0)
- Upstream Liger-Kernel: 1ab779ff0990
- Device capability: sm_89, `_CHUNK_MEM_CONST` default = 16, `_ADDMM_SUPPORTS_OUT_DTYPE` = True
- Seed: 0

## Numerics vs fp64 (rel L2 errors)

| shape           | dtype | T | reduction | variant        | loss_rel  | dX_rel    | dX_floor  | dW_rel    | dW_floor  |
| --------------- | ----- | - | --------- | -------------- | --------- | --------- | --------- | --------- | --------- |
| rand_V8192      | fp32  | 1 | batchmean | liger          | 8.933e-08 | 6.579e-07 | 2.531e-08 | 6.685e-07 | 2.538e-08 |
| rand_V8192      | fp32  | 1 | batchmean | sep_fp32_eager | 7.770e-09 | 1.636e-06 | 2.531e-08 | 1.976e-06 | 2.538e-08 |
| rand_V8192      | fp32  | 1 | batchmean | sep_f_kl_div   | 7.770e-09 | 1.636e-06 | 2.531e-08 | 1.976e-06 | 2.538e-08 |
| rand_V8192      | fp32  | 1 | batchmean | sep_liger_kl   | 7.770e-09 | 1.636e-06 | 2.531e-08 | 1.976e-06 | 2.538e-08 |
| rand_V8192      | fp32  | 1 | mean      | liger          | 8.933e-08 | 6.579e-07 | 2.531e-08 | 6.685e-07 | 2.538e-08 |
| rand_V8192      | fp32  | 1 | mean      | sep_fp32_eager | 7.770e-09 | 1.636e-06 | 2.531e-08 | 1.976e-06 | 2.538e-08 |
| rand_V8192      | fp32  | 1 | mean      | sep_f_kl_div   | 7.770e-09 | 1.636e-06 | 2.531e-08 | 1.976e-06 | 2.538e-08 |
| rand_V8192      | fp32  | 1 | mean      | sep_liger_kl   | 7.770e-09 | 1.636e-06 | 2.531e-08 | 1.976e-06 | 2.538e-08 |
| rand_V8192      | fp32  | 1 | sum       | liger          | 4.014e-08 | 6.545e-07 | 2.544e-08 | 6.715e-07 | 2.540e-08 |
| rand_V8192      | fp32  | 1 | sum       | sep_fp32_eager | 4.014e-08 | 1.639e-06 | 2.544e-08 | 1.978e-06 | 2.540e-08 |
| rand_V8192      | fp32  | 1 | sum       | sep_f_kl_div   | 4.014e-08 | 1.639e-06 | 2.544e-08 | 1.978e-06 | 2.540e-08 |
| rand_V8192      | fp32  | 1 | sum       | sep_liger_kl   | 4.014e-08 | 1.639e-06 | 2.544e-08 | 1.978e-06 | 2.540e-08 |
| rand_V8192      | fp32  | 2 | batchmean | liger          | 1.311e-08 | 2.498e-07 | 2.536e-08 | 3.823e-07 | 2.536e-08 |
| rand_V8192      | fp32  | 2 | batchmean | sep_fp32_eager | 8.670e-08 | 4.259e-07 | 2.536e-08 | 1.007e-06 | 2.536e-08 |
| rand_V8192      | fp32  | 2 | batchmean | sep_f_kl_div   | 8.670e-08 | 4.259e-07 | 2.536e-08 | 1.007e-06 | 2.536e-08 |
| rand_V8192      | fp32  | 2 | batchmean | sep_liger_kl   | 8.670e-08 | 4.259e-07 | 2.536e-08 | 1.007e-06 | 2.536e-08 |
| rand_V8192      | fp32  | 2 | mean      | liger          | 1.311e-08 | 2.498e-07 | 2.536e-08 | 3.823e-07 | 2.536e-08 |
| rand_V8192      | fp32  | 2 | mean      | sep_fp32_eager | 8.670e-08 | 4.259e-07 | 2.536e-08 | 1.007e-06 | 2.536e-08 |
| rand_V8192      | fp32  | 2 | mean      | sep_f_kl_div   | 8.670e-08 | 4.259e-07 | 2.536e-08 | 1.007e-06 | 2.536e-08 |
| rand_V8192      | fp32  | 2 | mean      | sep_liger_kl   | 8.670e-08 | 4.259e-07 | 2.536e-08 | 1.007e-06 | 2.536e-08 |
| rand_V8192      | fp32  | 2 | sum       | liger          | 1.112e-07 | 2.481e-07 | 2.540e-08 | 3.814e-07 | 2.532e-08 |
| rand_V8192      | fp32  | 2 | sum       | sep_fp32_eager | 1.112e-07 | 4.262e-07 | 2.540e-08 | 1.005e-06 | 2.532e-08 |
| rand_V8192      | fp32  | 2 | sum       | sep_f_kl_div   | 1.112e-07 | 4.262e-07 | 2.540e-08 | 1.005e-06 | 2.532e-08 |
| rand_V8192      | fp32  | 2 | sum       | sep_liger_kl   | 1.112e-07 | 4.262e-07 | 2.540e-08 | 1.005e-06 | 2.532e-08 |
| rand_V8192      | fp16  | 1 | batchmean | liger          | 1.744e-06 | 0.001712  | 2.092e-04 | 0.002102  | 2.211e-04 |
| rand_V8192      | fp16  | 1 | batchmean | sep_fp32_eager | 1.744e-06 | 0.001712  | 2.092e-04 | 0.002094  | 2.211e-04 |
| rand_V8192      | fp16  | 1 | batchmean | sep_f_kl_div   | 1.744e-06 | 0.001712  | 2.092e-04 | 0.002094  | 2.211e-04 |
| rand_V8192      | fp16  | 1 | batchmean | sep_liger_kl   | 1.744e-06 | 0.001712  | 2.092e-04 | 0.002094  | 2.211e-04 |
| rand_V8192      | fp16  | 1 | mean      | liger          | 1.744e-06 | 0.7186    | 0.4817    | 0.4222    | 0.3282    |
| rand_V8192      | fp16  | 1 | mean      | sep_fp32_eager | 1.744e-06 | 0.7047    | 0.4817    | 0.4216    | 0.3282    |
| rand_V8192      | fp16  | 1 | mean      | sep_f_kl_div   | 1.744e-06 | 0.7047    | 0.4817    | 0.4216    | 0.3282    |
| rand_V8192      | fp16  | 1 | mean      | sep_liger_kl   | 1.744e-06 | 0.7047    | 0.4817    | 0.4216    | 0.3282    |
| rand_V8192      | fp16  | 1 | sum       | liger          | 1.712e-06 | 0.001415  | 2.077e-04 | 0.00173   | 2.062e-04 |
| rand_V8192      | fp16  | 1 | sum       | sep_fp32_eager | 1.712e-06 | 0.001417  | 2.077e-04 | 0.001726  | 2.062e-04 |
| rand_V8192      | fp16  | 1 | sum       | sep_f_kl_div   | 1.712e-06 | 0.001417  | 2.077e-04 | 0.001726  | 2.062e-04 |
| rand_V8192      | fp16  | 1 | sum       | sep_liger_kl   | 1.712e-06 | 0.001417  | 2.077e-04 | 0.001726  | 2.062e-04 |
| rand_V8192      | fp16  | 2 | batchmean | liger          | 2.308e-07 | 0.006049  | 3.601e-04 | 0.01589   | 0.001142  |
| rand_V8192      | fp16  | 2 | batchmean | sep_fp32_eager | 3.044e-07 | 0.006016  | 3.601e-04 | 0.01585   | 0.001142  |
| rand_V8192      | fp16  | 2 | batchmean | sep_f_kl_div   | 3.044e-07 | 0.006016  | 3.601e-04 | 0.01585   | 0.001142  |
| rand_V8192      | fp16  | 2 | batchmean | sep_liger_kl   | 3.044e-07 | 0.006016  | 3.601e-04 | 0.01585   | 0.001142  |
| rand_V8192      | fp16  | 2 | mean      | liger          | 2.308e-07 | 1         | 1         | 1         | 0.9975    |
| rand_V8192      | fp16  | 2 | mean      | sep_fp32_eager | 3.044e-07 | 1         | 1         | 1         | 0.9975    |
| rand_V8192      | fp16  | 2 | mean      | sep_f_kl_div   | 3.044e-07 | 1         | 1         | 1         | 0.9975    |
| rand_V8192      | fp16  | 2 | mean      | sep_liger_kl   | 3.044e-07 | 1         | 1         | 1         | 0.9975    |
| rand_V8192      | fp16  | 2 | sum       | liger          | 1.818e-07 | 4.056e-04 | 2.072e-04 | 9.105e-04 | 2.068e-04 |
| rand_V8192      | fp16  | 2 | sum       | sep_fp32_eager | 2.799e-07 | 4.162e-04 | 2.072e-04 | 8.999e-04 | 2.068e-04 |
| rand_V8192      | fp16  | 2 | sum       | sep_f_kl_div   | 2.799e-07 | 4.162e-04 | 2.072e-04 | 8.999e-04 | 2.068e-04 |
| rand_V8192      | fp16  | 2 | sum       | sep_liger_kl   | 2.799e-07 | 4.162e-04 | 2.072e-04 | 8.999e-04 | 2.068e-04 |
| rand_V8192      | bf16  | 1 | batchmean | liger          | 3.557e-05 | 0.01014   | 0.001662  | 0.01234   | 0.001659  |
| rand_V8192      | bf16  | 1 | batchmean | sep_fp32_eager | 3.547e-05 | 0.01015   | 0.001662  | 0.01228   | 0.001659  |
| rand_V8192      | bf16  | 1 | batchmean | sep_f_kl_div   | 3.547e-05 | 0.01015   | 0.001662  | 0.01228   | 0.001659  |
| rand_V8192      | bf16  | 1 | batchmean | sep_liger_kl   | 3.547e-05 | 0.01015   | 0.001662  | 0.01228   | 0.001659  |
| rand_V8192      | bf16  | 1 | mean      | liger          | 3.557e-05 | 0.01014   | 0.001662  | 0.01234   | 0.001659  |
| rand_V8192      | bf16  | 1 | mean      | sep_fp32_eager | 3.547e-05 | 0.01015   | 0.001662  | 0.01228   | 0.001659  |
| rand_V8192      | bf16  | 1 | mean      | sep_f_kl_div   | 3.547e-05 | 0.01015   | 0.001662  | 0.01228   | 0.001659  |
| rand_V8192      | bf16  | 1 | mean      | sep_liger_kl   | 3.547e-05 | 0.01015   | 0.001662  | 0.01228   | 0.001659  |
| rand_V8192      | bf16  | 1 | sum       | liger          | 3.544e-05 | 0.01039   | 0.001665  | 0.01265   | 0.001655  |
| rand_V8192      | bf16  | 1 | sum       | sep_fp32_eager | 3.544e-05 | 0.01038   | 0.001665  | 0.0126    | 0.001655  |
| rand_V8192      | bf16  | 1 | sum       | sep_f_kl_div   | 3.544e-05 | 0.01038   | 0.001665  | 0.0126    | 0.001655  |
| rand_V8192      | bf16  | 1 | sum       | sep_liger_kl   | 3.544e-05 | 0.01038   | 0.001665  | 0.0126    | 0.001655  |
| rand_V8192      | bf16  | 2 | batchmean | liger          | 7.068e-07 | 0.003126  | 0.001658  | 0.006936  | 0.001665  |
| rand_V8192      | bf16  | 2 | batchmean | sep_fp32_eager | 6.332e-07 | 0.003235  | 0.001658  | 0.006838  | 0.001665  |
| rand_V8192      | bf16  | 2 | batchmean | sep_f_kl_div   | 6.332e-07 | 0.003235  | 0.001658  | 0.006838  | 0.001665  |
| rand_V8192      | bf16  | 2 | batchmean | sep_liger_kl   | 6.332e-07 | 0.003235  | 0.001658  | 0.006838  | 0.001665  |
| rand_V8192      | bf16  | 2 | mean      | liger          | 7.068e-07 | 0.003126  | 0.001658  | 0.006936  | 0.001665  |
| rand_V8192      | bf16  | 2 | mean      | sep_fp32_eager | 6.332e-07 | 0.003235  | 0.001658  | 0.006838  | 0.001665  |
| rand_V8192      | bf16  | 2 | mean      | sep_f_kl_div   | 6.332e-07 | 0.003235  | 0.001658  | 0.006838  | 0.001665  |
| rand_V8192      | bf16  | 2 | mean      | sep_liger_kl   | 6.332e-07 | 0.003235  | 0.001658  | 0.006838  | 0.001665  |
| rand_V8192      | bf16  | 2 | sum       | liger          | 6.087e-07 | 0.00312   | 0.001658  | 0.006886  | 0.001656  |
| rand_V8192      | bf16  | 2 | sum       | sep_fp32_eager | 6.087e-07 | 0.003199  | 0.001658  | 0.006799  | 0.001656  |
| rand_V8192      | bf16  | 2 | sum       | sep_f_kl_div   | 6.087e-07 | 0.003199  | 0.001658  | 0.006799  | 0.001656  |
| rand_V8192      | bf16  | 2 | sum       | sep_liger_kl   | 6.087e-07 | 0.003199  | 0.001658  | 0.006799  | 0.001656  |
| near_V32003_odd | fp32  | 1 | batchmean | liger          | 1.641e-05 | 3.008e-05 | 2.526e-08 | 3.013e-05 | 2.534e-08 |
| near_V32003_odd | fp32  | 1 | batchmean | sep_fp32_eager | 6.800e-07 | 3.039e-05 | 2.526e-08 | 3.041e-05 | 2.534e-08 |
| near_V32003_odd | fp32  | 1 | batchmean | sep_f_kl_div   | 3.295e-07 | 3.039e-05 | 2.526e-08 | 3.041e-05 | 2.534e-08 |
| near_V32003_odd | fp32  | 1 | batchmean | sep_liger_kl   | 6.800e-07 | 3.039e-05 | 2.526e-08 | 3.041e-05 | 2.534e-08 |
| near_V32003_odd | fp32  | 1 | sum       | liger          | 1.635e-05 | 3.007e-05 | 2.523e-08 | 3.013e-05 | 2.518e-08 |
| near_V32003_odd | fp32  | 1 | sum       | sep_fp32_eager | 7.385e-07 | 3.028e-05 | 2.523e-08 | 3.031e-05 | 2.518e-08 |
| near_V32003_odd | fp32  | 1 | sum       | sep_f_kl_div   | 3.899e-07 | 3.028e-05 | 2.523e-08 | 3.031e-05 | 2.518e-08 |
| near_V32003_odd | fp32  | 1 | sum       | sep_liger_kl   | 7.385e-07 | 3.028e-05 | 2.523e-08 | 3.031e-05 | 2.518e-08 |
| near_V32003_odd | fp32  | 2 | batchmean | liger          | 1.950e-07 | 8.349e-07 | 2.525e-08 | 2.299e-07 | 2.532e-08 |
| near_V32003_odd | fp32  | 2 | batchmean | sep_fp32_eager | 3.367e-08 | 6.127e-07 | 2.525e-08 | 3.119e-07 | 2.532e-08 |
| near_V32003_odd | fp32  | 2 | batchmean | sep_f_kl_div   | 3.367e-08 | 6.127e-07 | 2.525e-08 | 3.119e-07 | 2.532e-08 |
| near_V32003_odd | fp32  | 2 | batchmean | sep_liger_kl   | 3.367e-08 | 6.127e-07 | 2.525e-08 | 3.119e-07 | 2.532e-08 |
| near_V32003_odd | fp32  | 2 | sum       | liger          | 1.316e-07 | 8.422e-07 | 2.548e-08 | 2.217e-07 | 2.524e-08 |
| near_V32003_odd | fp32  | 2 | sum       | sep_fp32_eager | 2.004e-08 | 5.994e-07 | 2.548e-08 | 3.080e-07 | 2.524e-08 |
| near_V32003_odd | fp32  | 2 | sum       | sep_f_kl_div   | 2.004e-08 | 5.994e-07 | 2.548e-08 | 3.080e-07 | 2.524e-08 |
| near_V32003_odd | fp32  | 2 | sum       | sep_liger_kl   | 2.004e-08 | 5.994e-07 | 2.548e-08 | 3.080e-07 | 2.524e-08 |
| near_V32003_odd | fp16  | 1 | batchmean | liger          | 2.691e-04 | 0.02101   | 0.001325  | 0.02051   | 0.002263  |
| near_V32003_odd | fp16  | 1 | batchmean | sep_fp32_eager | 8.737e-05 | 0.02366   | 0.001325  | 0.02256   | 0.002263  |
| near_V32003_odd | fp16  | 1 | batchmean | sep_f_kl_div   | 8.719e-05 | 0.02366   | 0.001325  | 0.02256   | 0.002263  |
| near_V32003_odd | fp16  | 1 | batchmean | sep_liger_kl   | 8.737e-05 | 0.02366   | 0.001325  | 0.02256   | 0.002263  |
| near_V32003_odd | fp16  | 1 | sum       | liger          | 2.690e-04 | 0.01707   | 2.071e-04 | 0.017     | 2.080e-04 |
| near_V32003_odd | fp16  | 1 | sum       | sep_fp32_eager | 8.738e-05 | 0.01977   | 2.071e-04 | 0.01977   | 2.080e-04 |
| near_V32003_odd | fp16  | 1 | sum       | sep_f_kl_div   | 8.714e-05 | 0.01977   | 2.071e-04 | 0.01977   | 2.080e-04 |
| near_V32003_odd | fp16  | 1 | sum       | sep_liger_kl   | 8.738e-05 | 0.01977   | 2.071e-04 | 0.01977   | 2.080e-04 |
| near_V32003_odd | fp16  | 2 | batchmean | liger          | 7.781e-06 | 0.01065   | 3.132e-04 | 0.006797  | 5.515e-04 |
| near_V32003_odd | fp16  | 2 | batchmean | sep_fp32_eager | 1.680e-05 | 0.0107    | 3.132e-04 | 0.006735  | 5.515e-04 |
| near_V32003_odd | fp16  | 2 | batchmean | sep_f_kl_div   | 1.691e-05 | 0.0107    | 3.132e-04 | 0.006735  | 5.515e-04 |
| near_V32003_odd | fp16  | 2 | batchmean | sep_liger_kl   | 1.680e-05 | 0.0107    | 3.132e-04 | 0.006735  | 5.515e-04 |
| near_V32003_odd | fp16  | 2 | sum       | liger          | 7.812e-06 | 3.611e-04 | 2.074e-04 | 3.895e-04 | 2.084e-04 |
| near_V32003_odd | fp16  | 2 | sum       | sep_fp32_eager | 1.683e-05 | 8.319e-04 | 2.074e-04 | 3.104e-04 | 2.084e-04 |
| near_V32003_odd | fp16  | 2 | sum       | sep_f_kl_div   | 1.691e-05 | 8.319e-04 | 2.074e-04 | 3.104e-04 | 2.084e-04 |
| near_V32003_odd | fp16  | 2 | sum       | sep_liger_kl   | 1.683e-05 | 8.319e-04 | 2.074e-04 | 3.104e-04 | 2.084e-04 |
| near_V32003_odd | bf16  | 1 | batchmean | liger          | 0.01418   | 0.1451    | 0.001657  | 0.1444    | 0.001655  |
| near_V32003_odd | bf16  | 1 | batchmean | sep_fp32_eager | 0.015     | 0.1627    | 0.001657  | 0.1619    | 0.001655  |
| near_V32003_odd | bf16  | 1 | batchmean | sep_f_kl_div   | 0.015     | 0.1627    | 0.001657  | 0.1619    | 0.001655  |
| near_V32003_odd | bf16  | 1 | batchmean | sep_liger_kl   | 0.015     | 0.1627    | 0.001657  | 0.1619    | 0.001655  |
| near_V32003_odd | bf16  | 1 | sum       | liger          | 0.01418   | 0.1451    | 0.001668  | 0.1443    | 0.001658  |
| near_V32003_odd | bf16  | 1 | sum       | sep_fp32_eager | 0.015     | 0.1626    | 0.001668  | 0.1618    | 0.001658  |
| near_V32003_odd | bf16  | 1 | sum       | sep_f_kl_div   | 0.015     | 0.1626    | 0.001668  | 0.1618    | 0.001658  |
| near_V32003_odd | bf16  | 1 | sum       | sep_liger_kl   | 0.015     | 0.1626    | 0.001668  | 0.1618    | 0.001658  |
| near_V32003_odd | bf16  | 2 | batchmean | liger          | 5.837e-05 | 0.002881  | 0.001648  | 0.002905  | 0.001669  |
| near_V32003_odd | bf16  | 2 | batchmean | sep_fp32_eager | 5.426e-05 | 0.00669   | 0.001648  | 0.002574  | 0.001669  |
| near_V32003_odd | bf16  | 2 | batchmean | sep_f_kl_div   | 5.426e-05 | 0.00669   | 0.001648  | 0.002574  | 0.001669  |
| near_V32003_odd | bf16  | 2 | batchmean | sep_liger_kl   | 5.426e-05 | 0.00669   | 0.001648  | 0.002574  | 0.001669  |
| near_V32003_odd | bf16  | 2 | sum       | liger          | 5.835e-05 | 0.002907  | 0.001673  | 0.002893  | 0.001664  |
| near_V32003_odd | bf16  | 2 | sum       | sep_fp32_eager | 5.418e-05 | 0.006731  | 0.001673  | 0.002521  | 0.001664  |
| near_V32003_odd | bf16  | 2 | sum       | sep_f_kl_div   | 5.418e-05 | 0.006731  | 0.001673  | 0.002521  | 0.001664  |
| near_V32003_odd | bf16  | 2 | sum       | sep_liger_kl   | 5.418e-05 | 0.006731  | 0.001673  | 0.002521  | 0.001664  |

## Native-precision GEMM vs fp32 projection (BT 512, H 1024, V 32000)

| dtype | regime | eps   | ref_loss  | variant               | loss_rel  | dX_rel    | dX_floor  | dW_rel    | dW_floor  |
| ----- | ------ | ----- | --------- | --------------------- | --------- | --------- | --------- | --------- | --------- |
| bf16  | random | 0     | 4.976     | liger_native_gemm     | 5.251e-05 | 0.01334   | 0.001659  | 0.01415   | 0.001662  |
| bf16  | random | 0     | 4.976     | sep_cast_after_matmul | 5.251e-05 | 0.01334   | 0.001659  | 0.01411   | 0.001662  |
| bf16  | random | 0     | 4.976     | fp32_proj_then_kl     | 5.164e-09 | 0.001659  | 0.001659  | 0.001662  | 0.001662  |
| bf16  | near   | 0.3   | 0.3812    | liger_native_gemm     | 2.257e-04 | 0.02163   | 0.001666  | 0.02115   | 0.001653  |
| bf16  | near   | 0.3   | 0.3812    | sep_cast_after_matmul | 2.258e-04 | 0.02163   | 0.001666  | 0.02113   | 0.001653  |
| bf16  | near   | 0.3   | 0.3812    | fp32_proj_then_kl     | 4.596e-08 | 0.001666  | 0.001666  | 0.001653  | 0.001653  |
| bf16  | near   | 0.03  | 0.003895  | liger_native_gemm     | 0.02729   | 0.2068    | 0.001662  | 0.2064    | 0.001657  |
| bf16  | near   | 0.03  | 0.003895  | sep_cast_after_matmul | 0.02728   | 0.2068    | 0.001662  | 0.2064    | 0.001657  |
| bf16  | near   | 0.03  | 0.003895  | fp32_proj_then_kl     | 2.029e-06 | 0.001662  | 0.001662  | 0.001657  | 0.001657  |
| bf16  | near   | 0.003 | 3.826e-05 | liger_native_gemm     | 2.826     | 2.008     | 0.001652  | 2.006     | 0.001657  |
| bf16  | near   | 0.003 | 3.826e-05 | sep_cast_after_matmul | 2.826     | 2.008     | 0.001652  | 2.006     | 0.001657  |
| bf16  | near   | 0.003 | 3.826e-05 | fp32_proj_then_kl     | 2.471e-04 | 0.001688  | 0.001652  | 0.001691  | 0.001657  |
| fp16  | random | 0     | 4.976     | liger_native_gemm     | 2.887e-06 | 0.006045  | 3.494e-04 | 0.006563  | 3.775e-04 |
| fp16  | random | 0     | 4.976     | sep_cast_after_matmul | 2.887e-06 | 0.006045  | 3.494e-04 | 0.006554  | 3.775e-04 |
| fp16  | random | 0     | 4.976     | fp32_proj_then_kl     | 1.217e-08 | 3.494e-04 | 3.494e-04 | 3.775e-04 | 3.775e-04 |
| fp16  | near   | 0.3   | 0.3812    | liger_native_gemm     | 4.304e-05 | 0.005726  | 5.837e-04 | 0.005058  | 5.274e-04 |
| fp16  | near   | 0.3   | 0.3812    | sep_cast_after_matmul | 4.312e-05 | 0.005726  | 5.837e-04 | 0.005032  | 5.274e-04 |
| fp16  | near   | 0.3   | 0.3812    | fp32_proj_then_kl     | 1.125e-07 | 5.837e-04 | 5.837e-04 | 5.274e-04 | 5.274e-04 |
| fp16  | near   | 0.03  | 0.003934  | liger_native_gemm     | 6.681e-04 | 0.04055   | 0.005667  | 0.03482   | 0.004849  |
| fp16  | near   | 0.03  | 0.003934  | sep_cast_after_matmul | 6.670e-04 | 0.04055   | 0.005667  | 0.0345    | 0.004849  |
| fp16  | near   | 0.03  | 0.003934  | fp32_proj_then_kl     | 4.085e-06 | 0.005668  | 0.005667  | 0.004849  | 0.004849  |
| fp16  | near   | 0.003 | 8.786e-05 | liger_native_gemm     | 0.02068   | 0.3332    | 0.05646   | 0.2768    | 0.04712   |
| fp16  | near   | 0.003 | 8.786e-05 | sep_cast_after_matmul | 0.02073   | 0.3332    | 0.05646   | 0.2761    | 0.04712   |
| fp16  | near   | 0.003 | 8.786e-05 | fp32_proj_then_kl     | 1.368e-04 | 0.05647   | 0.05646   | 0.04713   | 0.04712   |

## Chunk plan

| shape        | BT    | plane               | inc_factor | chunk_size | num_chunks | chunk_bf16_logits_MiB | target_bf16_MiB |
| ------------ | ----- | ------------------- | ---------- | ---------- | ---------- | --------------------- | --------------- |
| Qwen3-0.6B   | 1024  | c=1 (FLCE floor)    | 149        | 8          | 128        | 2.318                 | 296.8           |
| Qwen3-0.6B   | 1024  | c=8                 | 19         | 64         | 16         | 18.55                 | 296.8           |
| Qwen3-0.6B   | 1024  | c=16 (FLKL default) | 10         | 128        | 8          | 37.09                 | 296.8           |
| Qwen3-0.6B   | 4096  | c=1 (FLCE floor)    | 149        | 32         | 128        | 9.273                 | 1187            |
| Qwen3-0.6B   | 4096  | c=8                 | 19         | 256        | 16         | 74.19                 | 1187            |
| Qwen3-0.6B   | 4096  | c=16 (FLKL default) | 10         | 512        | 8          | 148.4                 | 1187            |
| Qwen3-0.6B   | 16384 | c=1 (FLCE floor)    | 149        | 128        | 128        | 37.09                 | 4748            |
| Qwen3-0.6B   | 16384 | c=8                 | 19         | 1024       | 16         | 296.8                 | 4748            |
| Qwen3-0.6B   | 16384 | c=16 (FLKL default) | 10         | 2048       | 8          | 593.5                 | 4748            |
| Llama3.2-1B  | 1024  | c=1 (FLCE floor)    | 63         | 32         | 32         | 7.828                 | 250.5           |
| Llama3.2-1B  | 1024  | c=8                 | 8          | 128        | 8          | 31.31                 | 250.5           |
| Llama3.2-1B  | 1024  | c=16 (FLKL default) | 4          | 256        | 4          | 62.62                 | 250.5           |
| Llama3.2-1B  | 4096  | c=1 (FLCE floor)    | 63         | 128        | 32         | 31.31                 | 1002            |
| Llama3.2-1B  | 4096  | c=8                 | 8          | 512        | 8          | 125.2                 | 1002            |
| Llama3.2-1B  | 4096  | c=16 (FLKL default) | 4          | 1024       | 4          | 250.5                 | 1002            |
| Llama3.2-1B  | 16384 | c=1 (FLCE floor)    | 63         | 512        | 32         | 125.2                 | 4008            |
| Llama3.2-1B  | 16384 | c=8                 | 8          | 2048       | 8          | 501                   | 4008            |
| Llama3.2-1B  | 16384 | c=16 (FLKL default) | 4          | 4096       | 4          | 1002                  | 4008            |
| V32000-H4096 | 1024  | c=1 (FLCE floor)    | 8          | 128        | 8          | 7.812                 | 62.5            |
| V32000-H4096 | 1024  | c=8                 | 1          | 1024       | 1          | 62.5                  | 62.5            |
| V32000-H4096 | 1024  | c=16 (FLKL default) | 1          | 1024       | 1          | 62.5                  | 62.5            |
| V32000-H4096 | 4096  | c=1 (FLCE floor)    | 8          | 512        | 8          | 31.25                 | 250             |
| V32000-H4096 | 4096  | c=8                 | 1          | 4096       | 1          | 250                   | 250             |
| V32000-H4096 | 4096  | c=16 (FLKL default) | 1          | 4096       | 1          | 250                   | 250             |
| V32000-H4096 | 16384 | c=1 (FLCE floor)    | 8          | 2048       | 8          | 125                   | 1000            |
| V32000-H4096 | 16384 | c=8                 | 1          | 16384      | 1          | 1000                  | 1000            |
| V32000-H4096 | 16384 | c=16 (FLKL default) | 1          | 16384      | 1          | 1000                  | 1000            |

## dW accumulation vs chunk count (bf16, BT 4096, H 1024, V 32000)

| const | chunks | accum_dtype | loss_rel  | dX_rel  | dW_rel  | dW_floor |
| ----- | ------ | ----------- | --------- | ------- | ------- | -------- |
| 1     | 32     | None(bf16)  | 2.474e-05 | 0.01294 | 0.01544 | 0.001658 |
| 1     | 32     | fp32        | 2.474e-05 | 0.01294 | 0.0143  | 0.001658 |
| 2     | 16     | None(bf16)  | 2.474e-05 | 0.01349 | 0.01493 | 0.001658 |
| 2     | 16     | fp32        | 2.474e-05 | 0.01349 | 0.0143  | 0.001658 |
| 4     | 8      | None(bf16)  | 2.474e-05 | 0.01349 | 0.01462 | 0.001658 |
| 4     | 8      | fp32        | 2.474e-05 | 0.01349 | 0.0143  | 0.001658 |
| 8     | 4      | None(bf16)  | 2.474e-05 | 0.01304 | 0.01444 | 0.001658 |
| 8     | 4      | fp32        | 2.474e-05 | 0.01304 | 0.0143  | 0.001658 |
| 16    | 2      | None(bf16)  | 2.474e-05 | 0.01304 | 0.01435 | 0.001658 |
| 16    | 2      | fp32        | 2.474e-05 | 0.01304 | 0.0143  | 0.001658 |
| 32    | 1      | None(bf16)  | 2.474e-05 | 0.01304 | 0.0143  | 0.001658 |
| 32    | 1      | fp32        | 2.474e-05 | 0.01304 | 0.0143  | 0.001658 |

## Edges / API

| case                                 | result                                                                                                                                                           |
| ------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| all_labels_ignored                   | liger_loss=0; liger_dx_absmax=0; liger_dw_absmax=0; sep_fp32_loss=0; sep_fp32_dx_absmax=0; sep_fp32_dw_absmax=0                                                  |
| grad_output_3                        | dx_rel_vs_3ref=6.829e-07; dw_rel_vs_3ref=7.132e-07                                                                                                               |
| retain_graph_twice_scale1.0          | first_vs_ref=6.825e-07; second_vs_ref=6.825e-07; second_over_first_norm=1                                                                                        |
| retain_graph_twice_scale3.0          | first_vs_ref=6.829e-07; second_vs_ref=2; second_over_first_norm=3                                                                                                |
| scaled2_then_unit_backward           | unit_grad_over_ref_norm=2                                                                                                                                        |
| first_grad_mutated_by_later_backward | first_grad_changed=False; first_grad_over_ref_norm_after=1                                                                                                       |
| reduction_none                       | error=ValueError: reduction must be one of ('batchmean', 'mean', 'sum'), got 'none'. reduction='none' is not supported by the fused kernel; use LigerKLDIVLoss f |
| temperature_0                        | error=AssertionError: temperature cannot be 0.                                                                                                                   |
| noncontiguous_target                 | loss=4.892; loss_rel=3.172e-08; dx_rel=6.825e-07; dw_rel=7.126e-07                                                                                               |
| zero_prob_targets                    | loss=5.244; loss_rel=1.419e-09; dx_rel=6.354e-07; dw_rel=6.638e-07                                                                                               |
| weight_no_grad                       | w_grad_is_none=True; x_grad_rel=6.825e-07; loss_rel=3.172e-08                                                                                                    |
| row_strided_student_input            | loss_rel=3.172e-08; dx_rel=6.825e-07; dw_rel=7.126e-07; x_stride=(512, 1)                                                                                        |
| no_labels                            | loss_rel=1.065e-07                                                                                                                                               |
| temperature_grad_scale               | dx_norm_T2_over_T1=0.1605; loss_T2_over_T1=0.3313                                                                                                                |
| labels_2d                            | error=AssertionError: the shape of shift_labels must be (BT,). Got: torch.Size([4, 32])                                                                          |

## Latency / memory (bf16, T=1, batchmean, 25% ignored labels)

| shape       | BT   | variant            | chunks | fwd+bwd_ms | held_MiB | peak_extra_MiB | loss_rel  |
| ----------- | ---- | ------------------ | ------ | ---------- | -------- | -------------- | --------- |
| Qwen3-0.6B  | 1024 | liger_c1           | 128    | 759.4      | 597.5    | 602.2          | 0         |
| Qwen3-0.6B  | 1024 | liger_c2           | 64     | 435.4      | 597.5    | 606.8          | 0         |
| Qwen3-0.6B  | 1024 | liger_c4           | 32     | 222.5      | 597.5    | 616.1          | 7.674e-07 |
| Qwen3-0.6B  | 1024 | liger_c8           | 16     | 128.7      | 597.5    | 634.7          | 7.674e-07 |
| Qwen3-0.6B  | 1024 | liger_c16(default) | 8      | 118        | 597.5    | 673.8          | 0         |
| Qwen3-0.6B  | 1024 | sep_fp32_eager     | -      | 178.6      | 1487     | 3269           | 9.592e-08 |
| Qwen3-0.6B  | 1024 | sep_liger_kl       | -      | 175.3      | 1487     | 3269           | 9.592e-08 |
| Qwen3-0.6B  | 1024 | sep_fp32_compile   | -      | 112.8      | 595.5    | 894.3          | 9.592e-08 |
| Qwen3-0.6B  | 4096 | liger_c1           | 128    | 729.3      | 609.5    | 628.1          | 0         |
| Qwen3-0.6B  | 4096 | liger_c2           | 64     | 413        | 609.5    | 646.7          | 0         |
| Qwen3-0.6B  | 4096 | liger_c4           | 32     | 356.3      | 609.5    | 685.8          | 7.653e-07 |
| Qwen3-0.6B  | 4096 | liger_c8           | 16     | 348.2      | 609.5    | 758.4          | 7.653e-07 |
| Qwen3-0.6B  | 4096 | liger_c16(default) | 8      | 349        | 609.5    | 907.3          | 7.653e-07 |
| Qwen3-0.6B  | 4096 | sep_fp32_eager     | -      | OOM        | -        | -              | -         |
| Qwen3-0.6B  | 4096 | sep_liger_kl       | -      | OOM        | -        | -              | -         |
| Llama3.2-1B | 1024 | liger_c1           | 32     | 386.6      | 1012     | 1028           | 0         |
| Llama3.2-1B | 1024 | liger_c2           | 32     | 380.1      | 1012     | 1028           | 0         |
| Llama3.2-1B | 1024 | liger_c4           | 16     | 244.5      | 1012     | 1044           | 0         |
| Llama3.2-1B | 1024 | liger_c8           | 8      | 181.4      | 1012     | 1077           | 0         |
| Llama3.2-1B | 1024 | liger_c16(default) | 4      | 173.9      | 1012     | 1138           | 0         |
| Llama3.2-1B | 1024 | sep_fp32_eager     | -      | 224.1      | 1510     | 3016           | 9.568e-08 |
| Llama3.2-1B | 1024 | sep_liger_kl       | -      | 220.4      | 1510     | 3016           | 9.568e-08 |
| Llama3.2-1B | 1024 | sep_fp32_compile   | -      | 172.6      | 756.5    | 1263           | 0         |
| Llama3.2-1B | 4096 | liger_c1           | 32     | 518.7      | 1036     | 1101           | 0         |
| Llama3.2-1B | 4096 | liger_c2           | 32     | 515.7      | 1036     | 1101           | 0         |
| Llama3.2-1B | 4096 | liger_c4           | 16     | 505.6      | 1036     | 1162           | 0         |
| Llama3.2-1B | 4096 | liger_c8           | 8      | 499.6      | 1036     | 1290           | 0         |
| Llama3.2-1B | 4096 | liger_c16(default) | 4      | 500.8      | 1036     | 1541           | 0         |
| Llama3.2-1B | 4096 | sep_fp32_eager     | -      | OOM        | -        | -              | -         |
| Llama3.2-1B | 4096 | sep_liger_kl       | -      | OOM        | -        | -              | -         |


Elapsed: 134.3s. Peak allocated observed: 4386.3 MiB.
