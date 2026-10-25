# Optimization grid — Qwen/Qwen2.5-3B-Instruct on NVIDIA L40S

Attention backend (pinned: TRITON_ATTN): used TRITON_ATTN

24 runs; settings: default. Ratios are paired against `none_fp16kv` in the same setting and repeat. Mean ± 95% CI.

**Quality (WikiText-2 perplexity):** fp16kv 9.6735, fp8kv 10.3562, awq_fp16kv 10.3796, awq_fp8kv 11.282

## Setting: default

| cell | phase | J/token | J/token vs baseline | tokens/s vs baseline | steady W | SM MHz | acceptance |
|---|---|---|---|---|---|---|---|
| none_fp16kv | prefill_2k | 0.0139 ± 0.0001 | 1.000 ± 0.000 | 1.000 ± 0.000 | 347.5 ± 1.0 | 1501 ± 16 | - |
| none_fp16kv | serve_b1 | 2.8582 ± 0.0410 | 1.000 ± 0.000 | 1.000 ± 0.000 | 302.6 ± 5.8 | 2520 ± 0 | - |
| none_fp16kv | serve_b16 | 0.2453 ± 0.0091 | 1.000 ± 0.000 | 1.000 ± 0.000 | 286.3 ± 9.9 | 2513 ± 5 | - |
| none_fp16kv | longctx_b16 | 0.4847 ± 0.0142 | 1.000 ± 0.000 | 1.000 ± 0.000 | 313.1 ± 6.3 | 2140 ± 35 | - |
| none_fp8kv | prefill_2k | 0.0135 ± 0.0001 | 0.967 ± 0.011 | 1.030 ± 0.004 | 344.9 ± 3.7 | 1600 ± 22 | - |
| none_fp8kv | serve_b1 | 2.8606 ± 0.0379 | 1.001 ± 0.002 | 0.999 ± 0.003 | 303.1 ± 3.8 | 2520 ± 0 | - |
| none_fp8kv | serve_b16 | 0.2480 ± 0.0082 | 1.011 ± 0.005 | 0.986 ± 0.005 | 286.5 ± 11.9 | 2513 ± 3 | - |
| none_fp8kv | longctx_b16 | 0.4499 ± 0.0121 | 0.928 ± 0.011 | 1.070 ± 0.006 | 311.6 ± 2.4 | 2200 ± 25 | - |
| ngram_fp16kv | prefill_2k | 0.0138 ± 0.0001 | 0.994 ± 0.001 | 1.009 ± 0.001 | 348.8 ± 7.3 | 1515 ± 19 | - |
| ngram_fp16kv | serve_b1 | 2.5710 ± 0.0434 | 0.900 ± 0.027 | 0.892 ± 0.082 | 243.0 ± 17.5 | 2520 ± 0 | 0.199 ± 0.000 |
| ngram_fp16kv | serve_b16 | 0.2826 ± 0.0044 | 1.153 ± 0.048 | 0.795 ± 0.065 | 261.6 ± 21.0 | 2512 ± 4 | 0.204 ± 0.007 |
| ngram_fp16kv | longctx_b16 | 0.4963 ± 0.0109 | 1.024 ± 0.014 | 0.916 ± 0.015 | 291.5 ± 6.6 | 2197 ± 14 | 0.190 ± 0.000 |
| ngram_fp8kv | prefill_2k | 0.0133 ± 0.0002 | 0.957 ± 0.008 | 1.045 ± 0.005 | 348.3 ± 1.5 | 1620 ± 17 | - |
| ngram_fp8kv | serve_b1 | 2.5156 ± 0.0943 | 0.880 ± 0.046 | 0.898 ± 0.117 | 239.6 ± 23.1 | 2520 ± 0 | 0.249 ± 0.000 |
| ngram_fp8kv | serve_b16 | 0.2944 ± 0.0214 | 1.200 ± 0.047 | 0.741 ± 0.083 | 254.2 ± 10.0 | 2510 ± 2 | 0.226 ± 0.009 |
| ngram_fp8kv | longctx_b16 | 0.4746 ± 0.0135 | 0.979 ± 0.003 | 0.941 ± 0.025 | 285.5 ± 3.3 | 2262 ± 7 | 0.187 ± 0.000 |
| draft_fp16kv | prefill_2k | 0.0163 ± 0.0003 | 1.170 ± 0.025 | 0.857 ± 0.016 | 349.2 ± 2.3 | 1547 ± 48 | - |
| draft_fp16kv | serve_b1 | 2.2801 ± 0.2623 | 0.798 ± 0.080 | 0.755 ± 0.114 | 182.3 ± 8.5 | 2520 ± 0 | 0.607 ± 0.000 |
| draft_fp16kv | serve_b16 | 0.2563 ± 0.0140 | 1.045 ± 0.080 | 0.660 ± 0.086 | 196.3 ± 18.8 | 2513 ± 2 | 0.604 ± 0.000 |
| draft_fp16kv | longctx_b16 | 0.5137 ± 0.0370 | 1.060 ± 0.046 | 0.843 ± 0.113 | 274.4 ± 21.3 | 2178 ± 45 | 0.548 ± 0.001 |
| draft_fp8kv | prefill_2k | 0.0157 ± 0.0002 | 1.125 ± 0.017 | 0.889 ± 0.013 | 348.3 ± 1.5 | 1666 ± 26 | - |
| draft_fp8kv | serve_b1 | 2.3583 ± 0.1906 | 0.825 ± 0.056 | 0.710 ± 0.106 | 175.9 ± 17.0 | 2520 ± 0 | 0.602 ± 0.000 |
| draft_fp8kv | serve_b16 | 0.2769 ± 0.0118 | 1.129 ± 0.081 | 0.602 ± 0.102 | 192.5 ± 28.2 | 2514 ± 6 | 0.589 ± 0.000 |
| draft_fp8kv | longctx_b16 | 0.5007 ± 0.0541 | 1.033 ± 0.106 | 0.821 ± 0.224 | 258.6 ± 50.4 | 2272 ± 60 | 0.540 ± 0.006 |
| awq_fp16kv | prefill_2k | 0.0132 ± 0.0001 | 0.951 ± 0.008 | 1.054 ± 0.007 | 348.5 ± 1.7 | 1751 ± 5 | - |
| awq_fp16kv | serve_b1 | 1.0756 ± 0.0091 | 0.376 ± 0.007 | 2.350 ± 0.004 | 268.4 ± 2.4 | 2520 ± 0 | - |
| awq_fp16kv | serve_b16 | 0.1127 ± 0.0029 | 0.460 ± 0.005 | 2.137 ± 0.038 | 284.5 ± 14.3 | 2504 ± 18 | - |
| awq_fp16kv | longctx_b16 | 0.3312 ± 0.0020 | 0.683 ± 0.020 | 1.506 ± 0.023 | 323.4 ± 4.1 | 2107 ± 18 | - |
| awq_fp8kv | prefill_2k | 0.0128 ± 0.0000 | 0.917 ± 0.007 | 1.089 ± 0.006 | 346.1 ± 4.0 | 1855 ± 6 | - |
| awq_fp8kv | serve_b1 | 1.0803 ± 0.0202 | 0.378 ± 0.005 | 2.340 ± 0.017 | 268.2 ± 3.5 | 2520 ± 0 | - |
| awq_fp8kv | serve_b16 | 0.1112 ± 0.0037 | 0.453 ± 0.002 | 2.176 ± 0.054 | 283.0 ± 10.0 | 2505 ± 10 | - |
| awq_fp8kv | longctx_b16 | 0.3112 ± 0.0046 | 0.642 ± 0.026 | 1.606 ± 0.040 | 323.4 ± 7.4 | 2181 ± 29 | - |

**Additivity test** (interaction = Δ_joint − (Δ_spec + Δ_KV); a CI that excludes 0 means the optimizations interact):

| speculation | phase | additive interaction | multiplicative interaction |
|---|---|---|---|
| ngram + fp8kv | prefill_2k | -0.004 ± 0.011 | -0.005 ± 0.012 |
| ngram + fp8kv | serve_b1 | -0.020 ± 0.018 **(interacts)** | -0.022 ± 0.020 |
| ngram + fp8kv | serve_b16 | 0.036 ± 0.089 | 0.030 ± 0.078 |
| ngram + fp8kv | longctx_b16 | 0.027 ± 0.026 **(interacts)** | 0.030 ± 0.027 |
| draft + fp8kv | prefill_2k | -0.013 ± 0.019 | -0.007 ± 0.017 |
| draft + fp8kv | serve_b1 | 0.027 ± 0.036 | 0.034 ± 0.049 |
| draft + fp8kv | serve_b16 | 0.073 ± 0.087 | 0.069 ± 0.086 |
| draft + fp8kv | longctx_b16 | 0.045 ± 0.113 | 0.051 ± 0.113 |

**Lossless check** (share of serve_b1 answers identical to the baseline cell): none_fp8kv 0.03 ± 0.00, ngram_fp16kv 0.81 ± 0.00, ngram_fp8kv 0.03 ± 0.00, draft_fp16kv 0.81 ± 0.00, draft_fp8kv 0.03 ± 0.00, awq_fp16kv 0.00 ± 0.00, awq_fp8kv 0.00 ± 0.00

**Prefill / serve_b1 steady-power ratio:** none_fp16kv 1.15, none_fp8kv 1.14, ngram_fp16kv 1.44, ngram_fp8kv 1.45, draft_fp16kv 1.92, draft_fp8kv 1.98, awq_fp16kv 1.30, awq_fp8kv 1.29

