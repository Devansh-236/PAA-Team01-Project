# Optimization grid — Qwen/Qwen2.5-3B-Instruct on NVIDIA RTX PRO 5000 Blackwell

Attention backend (pinned: TRITON_ATTN): used TRITON_ATTN

68 runs; settings: default, cap250, clk2317, clk1800, clk1545, clk1297. Ratios are paired against `none_fp16kv` in the same setting and repeat. Mean ± 95% CI.

**Quality (WikiText-2 perplexity):** fp16kv 9.6732, fp8kv 10.3511, awq_fp16kv 10.3795, awq_fp8kv 11.2518

## Setting: default

| cell | phase | J/token | J/token vs baseline | tokens/s vs baseline | steady W | SM MHz | acceptance |
|---|---|---|---|---|---|---|---|
| none_fp16kv | prefill_2k | 0.0078 ± 0.0003 | 1.000 ± 0.000 | 1.000 ± 0.000 | 299.8 ± 0.6 | 1918 ± 22 | - |
| none_fp16kv | serve_b1 | 1.2396 ± 0.0224 | 1.000 ± 0.000 | 1.000 ± 0.000 | 300.0 ± 0.6 | 2429 ± 89 | - |
| none_fp16kv | serve_b16 | 0.1211 ± 0.0110 | 1.000 ± 0.000 | 1.000 ± 0.000 | 297.8 ± 9.8 | 2541 ± 34 | - |
| none_fp16kv | longctx_b16 | 0.2503 ± 0.0121 | 1.000 ± 0.000 | 1.000 ± 0.000 | 298.0 ± 8.7 | 2270 ± 104 | - |
| none_fp8kv | prefill_2k | 0.0076 ± 0.0001 | 0.980 ± 0.029 | 1.019 ± 0.008 | 300.3 ± 0.0 | 1947 ± 19 | - |
| none_fp8kv | serve_b1 | 1.2610 ± 0.0428 | 1.017 ± 0.026 | 0.998 ± 0.004 | 300.0 ± 1.3 | 2408 ± 30 | - |
| none_fp8kv | serve_b16 | 0.1247 ± 0.0131 | 1.030 ± 0.019 | 0.978 ± 0.016 | 298.1 ± 9.2 | 2538 ± 38 | - |
| none_fp8kv | longctx_b16 | 0.2405 ± 0.0013 | 0.961 ± 0.052 | 1.065 ± 0.030 | 299.5 ± 0.9 | 2272 ± 48 | - |
| ngram_fp16kv | prefill_2k | 0.0078 ± 0.0002 | 1.004 ± 0.022 | 0.997 ± 0.007 | 299.8 ± 0.5 | 1923 ± 9 | - |
| ngram_fp16kv | serve_b1 | 1.1881 ± 0.0283 | 0.958 ± 0.038 | 0.904 ± 0.020 | 259.2 ± 5.6 | 2560 ± 5 | 0.202 ± 0.000 |
| ngram_fp16kv | serve_b16 | 0.1267 ± 0.0047 | 1.047 ± 0.065 | 0.851 ± 0.023 | 264.0 ± 18.9 | 2526 ± 17 | 0.207 ± 0.004 |
| ngram_fp16kv | longctx_b16 | 0.2563 ± 0.0066 | 1.024 ± 0.043 | 0.909 ± 0.032 | 273.3 ± 11.7 | 2313 ± 10 | 0.188 ± 0.000 |
| ngram_fp8kv | prefill_2k | 0.0077 ± 0.0001 | 0.986 ± 0.041 | 1.018 ± 0.008 | 299.9 ± 0.5 | 1951 ± 13 | - |
| ngram_fp8kv | serve_b1 | 1.1584 ± 0.0392 | 0.935 ± 0.048 | 0.925 ± 0.009 | 258.5 ± 6.8 | 2560 ± 3 | 0.237 ± 0.000 |
| ngram_fp8kv | serve_b16 | 0.1329 ± 0.0051 | 1.098 ± 0.067 | 0.808 ± 0.018 | 260.5 ± 12.2 | 2526 ± 18 | 0.227 ± 0.007 |
| ngram_fp8kv | longctx_b16 | 0.2477 ± 0.0056 | 0.990 ± 0.028 | 0.921 ± 0.020 | 268.2 ± 5.7 | 2335 ± 24 | 0.193 ± 0.000 |
| draft_fp16kv | prefill_2k | 0.0094 ± 0.0002 | 1.206 ± 0.035 | 0.834 ± 0.009 | 300.0 ± 1.0 | 1934 ± 6 | - |
| draft_fp16kv | serve_b1 | 0.8537 ± 0.0135 | 0.689 ± 0.023 | 1.183 ± 0.055 | 240.1 ± 16.4 | 2562 ± 6 | 0.602 ± 0.000 |
| draft_fp16kv | serve_b16 | 0.0926 ± 0.0049 | 0.765 ± 0.033 | 1.184 ± 0.027 | 262.7 ± 12.1 | 2535 ± 17 | 0.598 ± 0.000 |
| draft_fp16kv | longctx_b16 | 0.2649 ± 0.0029 | 1.059 ± 0.041 | 0.897 ± 0.025 | 282.3 ± 5.8 | 2260 ± 27 | 0.548 ± 0.001 |
| draft_fp8kv | prefill_2k | 0.0092 ± 0.0001 | 1.175 ± 0.056 | 0.855 ± 0.013 | 300.1 ± 0.2 | 1979 ± 18 | - |
| draft_fp8kv | serve_b1 | 0.8904 ± 0.0680 | 0.718 ± 0.064 | 1.067 ± 0.169 | 224.4 ± 30.0 | 2566 ± 8 | 0.579 ± 0.000 |
| draft_fp8kv | serve_b16 | 0.0975 ± 0.0037 | 0.806 ± 0.099 | 1.050 ± 0.213 | 248.5 ± 53.0 | 2542 ± 21 | 0.599 ± 0.005 |
| draft_fp8kv | longctx_b16 | 0.2492 ± 0.0072 | 0.996 ± 0.053 | 0.932 ± 0.027 | 272.6 ± 6.5 | 2296 ± 41 | 0.538 ± 0.000 |
| awq_fp16kv | prefill_2k | 0.0085 ± 0.0001 | 1.094 ± 0.052 | 0.911 ± 0.018 | 300.5 ± 1.9 | 2188 ± 16 | - |
| awq_fp16kv | serve_b1 | 0.5425 ± 0.0139 | 0.438 ± 0.015 | 2.089 ± 0.005 | 270.3 ± 7.3 | 2564 ± 5 | - |
| awq_fp16kv | serve_b16 | 0.0592 ± 0.0033 | 0.489 ± 0.020 | 1.945 ± 0.003 | 286.9 ± 18.7 | 2549 ± 14 | - |
| awq_fp16kv | longctx_b16 | 0.1949 ± 0.0020 | 0.779 ± 0.046 | 1.303 ± 0.050 | 298.9 ± 4.6 | 2319 ± 56 | - |
| awq_fp8kv | prefill_2k | 0.0084 ± 0.0001 | 1.075 ± 0.042 | 0.928 ± 0.009 | 299.5 ± 0.7 | 2222 ± 4 | - |
| awq_fp8kv | serve_b1 | 0.5484 ± 0.0052 | 0.442 ± 0.012 | 2.083 ± 0.006 | 271.6 ± 4.9 | 2563 ± 4 | - |
| awq_fp8kv | serve_b16 | 0.0571 ± 0.0020 | 0.472 ± 0.027 | 2.036 ± 0.035 | 285.6 ± 18.6 | 2545 ± 11 | - |
| awq_fp8kv | longctx_b16 | 0.1861 ± 0.0041 | 0.744 ± 0.022 | 1.366 ± 0.009 | 298.0 ± 4.6 | 2342 ± 21 | - |

**Additivity test** (interaction = Δ_joint − (Δ_spec + Δ_KV); a CI that excludes 0 means the optimizations interact):

| speculation | phase | additive interaction | multiplicative interaction |
|---|---|---|---|
| ngram + fp8kv | prefill_2k | 0.002 ± 0.020 | 0.002 ± 0.020 |
| ngram + fp8kv | serve_b1 | -0.041 ± 0.048 | -0.041 ± 0.047 |
| ngram + fp8kv | serve_b16 | 0.021 ± 0.019 **(interacts)** | 0.018 ± 0.017 |
| ngram + fp8kv | longctx_b16 | 0.004 ± 0.062 | 0.006 ± 0.063 |
| draft + fp8kv | prefill_2k | -0.010 ± 0.023 | -0.005 ± 0.021 |
| draft + fp8kv | serve_b1 | 0.012 ± 0.078 | 0.026 ± 0.100 |
| draft + fp8kv | serve_b16 | 0.011 ± 0.081 | 0.023 ± 0.096 |
| draft + fp8kv | longctx_b16 | -0.024 ± 0.055 | -0.021 ± 0.054 |

**Lossless check** (share of serve_b1 answers identical to the baseline cell): none_fp8kv 0.03 ± 0.00, ngram_fp16kv 0.81 ± 0.00, ngram_fp8kv 0.03 ± 0.00, draft_fp16kv 0.72 ± 0.00, draft_fp8kv 0.03 ± 0.00, awq_fp16kv 0.00 ± 0.00, awq_fp8kv 0.00 ± 0.00

**Prefill / serve_b1 steady-power ratio:** none_fp16kv 1.00, none_fp8kv 1.00, ngram_fp16kv 1.16, ngram_fp8kv 1.16, draft_fp16kv 1.25, draft_fp8kv 1.34, awq_fp16kv 1.11, awq_fp8kv 1.10

## Setting: cap250

| cell | phase | J/token | J/token vs baseline | tokens/s vs baseline | steady W | SM MHz | acceptance |
|---|---|---|---|---|---|---|---|
| none_fp16kv | prefill_2k | 0.0070 ± 0.0014 | 1.000 ± 0.000 | 1.000 ± 0.000 | 249.9 ± 0.9 | 1761 ± 22 | - |
| none_fp16kv | serve_b1 | 1.0891 ± 0.2385 | 1.000 ± 0.000 | 1.000 ± 0.000 | 250.0 ± 1.7 | 2032 ± 71 | - |
| none_fp16kv | serve_b16 | 0.1098 ± 0.0350 | 1.000 ± 0.000 | 1.000 ± 0.000 | 250.0 ± 1.5 | 2308 ± 340 | - |
| none_fp16kv | longctx_b16 | 0.2246 ± 0.0273 | 1.000 ± 0.000 | 1.000 ± 0.000 | 250.3 ± 0.1 | 2043 ± 15 | - |
| none_fp8kv | prefill_2k | 0.0070 ± 0.0015 | 0.992 ± 0.413 | 1.016 ± 0.008 | 250.0 ± 0.0 | 1783 ± 37 | - |
| none_fp8kv | serve_b1 | 1.1075 ± 0.1850 | 1.017 ± 0.393 | 0.999 ± 0.004 | 250.1 ± 0.3 | 2038 ± 57 | - |
| none_fp8kv | serve_b16 | 0.1147 ± 0.0368 | 1.046 ± 0.668 | 0.974 ± 0.036 | 250.0 ± 0.1 | 2312 ± 388 | - |
| none_fp8kv | longctx_b16 | 0.2123 ± 0.0236 | 0.945 ± 0.220 | 1.068 ± 0.090 | 250.2 ± 2.2 | 2061 ± 78 | - |
| ngram_fp16kv | prefill_2k | 0.0071 ± 0.0001 | 1.010 ± 0.204 | 0.999 ± 0.011 | 249.9 ± 2.9 | 1767 ± 15 | - |
| ngram_fp16kv | serve_b1 | 1.1650 ± 0.0091 | 1.070 ± 0.226 | 0.929 ± 0.004 | 250.2 ± 2.2 | 2507 ± 46 | 0.202 ± 0.000 |
| ngram_fp16kv | serve_b16 | 0.1220 ± 0.0124 | 1.112 ± 0.241 | 0.867 ± 0.052 | 250.0 ± 2.2 | 2474 ± 348 | 0.205 ± 0.025 |
| ngram_fp16kv | longctx_b16 | 0.2404 ± 0.0129 | 1.070 ± 0.073 | 0.925 ± 0.000 | 245.5 ± 3.9 | 2205 ± 62 | 0.188 ± 0.000 |
| ngram_fp8kv | prefill_2k | 0.0070 ± 0.0003 | 0.987 ± 0.153 | 1.014 ± 0.014 | 249.9 ± 0.7 | 1785 ± 56 | - |
| ngram_fp8kv | serve_b1 | 1.1259 ± 0.0380 | 1.034 ± 0.192 | 0.945 ± 0.023 | 250.1 ± 2.7 | 2512 ± 75 | 0.237 ± 0.000 |
| ngram_fp8kv | serve_b16 | 0.1276 ± 0.0309 | 1.162 ± 0.089 | 0.822 ± 0.038 | 248.9 ± 20.7 | 2482 ± 285 | 0.228 ± 0.025 |
| ngram_fp8kv | longctx_b16 | 0.2321 ± 0.0015 | 1.033 ± 0.132 | 0.933 ± 0.007 | 242.5 ± 2.3 | 2241 ± 26 | 0.194 ± 0.006 |
| draft_fp16kv | prefill_2k | 0.0085 ± 0.0024 | 1.207 ± 0.570 | 0.835 ± 0.017 | 249.9 ± 0.3 | 1775 ± 29 | - |
| draft_fp16kv | serve_b1 | 0.8525 ± 0.2127 | 0.783 ± 0.367 | 1.228 ± 0.112 | 240.1 ± 24.0 | 2548 ± 8 | 0.602 ± 0.000 |
| draft_fp16kv | serve_b16 | 0.0873 ± 0.0175 | 0.796 ± 0.413 | 1.226 ± 0.103 | 249.4 ± 15.5 | 2422 ± 379 | 0.601 ± 0.000 |
| draft_fp16kv | longctx_b16 | 0.2465 ± 0.0874 | 1.098 ± 0.523 | 0.899 ± 0.007 | 249.5 ± 11.2 | 2132 ± 37 | 0.548 ± 0.000 |
| draft_fp8kv | prefill_2k | 0.0083 ± 0.0006 | 1.183 ± 0.148 | 0.852 ± 0.038 | 250.0 ± 1.1 | 1807 ± 15 | - |
| draft_fp8kv | serve_b1 | 0.8751 ± 0.0556 | 0.804 ± 0.125 | 1.120 ± 0.192 | 228.1 ± 22.9 | 2551 ± 8 | 0.579 ± 0.000 |
| draft_fp8kv | serve_b16 | 0.0933 ± 0.0273 | 0.850 ± 0.022 | 1.101 ± 0.025 | 247.3 ± 13.4 | 2499 ± 96 | 0.596 ± 0.025 |
| draft_fp8kv | longctx_b16 | 0.2329 ± 0.0522 | 1.037 ± 0.359 | 0.947 ± 0.255 | 245.9 ± 3.3 | 2179 ± 51 | 0.538 ± 0.051 |

**Additivity test** (interaction = Δ_joint − (Δ_spec + Δ_KV); a CI that excludes 0 means the optimizations interact):

| speculation | phase | additive interaction | multiplicative interaction |
|---|---|---|---|
| ngram + fp8kv | prefill_2k | -0.015 ± 0.465 | -0.014 ± 0.458 |
| ngram + fp8kv | serve_b1 | -0.053 ± 0.427 | -0.049 ± 0.392 |
| ngram + fp8kv | serve_b16 | 0.004 ± 0.820 | 0.002 ± 0.780 |
| ngram + fp8kv | longctx_b16 | 0.018 ± 0.161 | 0.022 ± 0.177 |
| draft + fp8kv | prefill_2k | -0.016 ± 0.835 | -0.009 ± 0.756 |
| draft + fp8kv | serve_b1 | 0.003 ± 0.634 | 0.011 ± 0.706 |
| draft + fp8kv | serve_b16 | 0.008 ± 1.059 | 0.027 ± 1.160 |
| draft + fp8kv | longctx_b16 | -0.006 ± 0.384 | 0.000 ± 0.364 |

**Lossless check** (share of serve_b1 answers identical to the baseline cell): none_fp8kv 0.03 ± 0.00, ngram_fp16kv 0.81 ± 0.00, ngram_fp8kv 0.03 ± 0.00, draft_fp16kv 0.72 ± 0.00, draft_fp8kv 0.03 ± 0.00, awq_fp16kv -, awq_fp8kv -

**Prefill / serve_b1 steady-power ratio:** none_fp16kv 1.00, none_fp8kv 1.00, ngram_fp16kv 1.00, ngram_fp8kv 1.00, draft_fp16kv 1.04, draft_fp8kv 1.10

## Setting: clk2317

| cell | phase | J/token | J/token vs baseline | tokens/s vs baseline | steady W | SM MHz | acceptance |
|---|---|---|---|---|---|---|---|
| none_fp16kv | prefill_2k | 0.0079 ± 0.0003 | 1.000 ± 0.000 | 1.000 ± 0.000 | 300.1 ± 0.1 | 1918 ± 42 | - |
| none_fp16kv | serve_b1 | 1.1883 ± 0.0588 | 1.000 ± 0.000 | 1.000 ± 0.000 | 278.0 ± 2.6 | 2289 ± 6 | - |
| none_fp16kv | serve_b16 | 0.1120 ± 0.0030 | 1.000 ± 0.000 | 1.000 ± 0.000 | 249.9 ± 46.4 | 2298 ± 17 | - |
| none_fp16kv | longctx_b16 | 0.2432 ± 0.0260 | 1.000 ± 0.000 | 1.000 ± 0.000 | 274.7 ± 6.9 | 2142 ± 41 | - |
| none_fp8kv | prefill_2k | 0.0076 ± 0.0024 | 0.957 ± 0.263 | 1.021 ± 0.016 | 299.7 ± 5.9 | 1950 ± 39 | - |
| none_fp8kv | serve_b1 | 1.1806 ± 0.3306 | 0.994 ± 0.327 | 0.999 ± 0.004 | 277.5 ± 11.6 | 2289 ± 5 | - |
| none_fp8kv | serve_b16 | 0.1108 ± 0.0118 | 0.990 ± 0.132 | 0.978 ± 0.053 | 248.7 ± 42.8 | 2297 ± 4 | - |
| none_fp8kv | longctx_b16 | 0.2218 ± 0.0362 | 0.912 ± 0.051 | 1.067 ± 0.108 | 274.9 ± 18.0 | 2170 ± 25 | - |
| ngram_fp16kv | prefill_2k | 0.0080 ± 0.0000 | 1.006 ± 0.041 | 1.001 ± 0.013 | 299.8 ± 2.8 | 1924 ± 37 | - |
| ngram_fp16kv | serve_b1 | 1.0762 ± 0.0088 | 0.906 ± 0.052 | 0.898 ± 0.011 | 216.5 ± 2.4 | 2302 ± 1 | 0.202 ± 0.000 |
| ngram_fp16kv | serve_b16 | 0.1141 ± 0.0154 | 1.018 ± 0.110 | 0.854 ± 0.015 | 220.5 ± 31.1 | 2285 ± 1 | 0.206 ± 0.006 |
| ngram_fp16kv | longctx_b16 | 0.2422 ± 0.0065 | 0.996 ± 0.080 | 0.903 ± 0.036 | 245.2 ± 14.5 | 2173 ± 23 | 0.188 ± 0.000 |
| ngram_fp8kv | prefill_2k | 0.0076 ± 0.0016 | 0.959 ± 0.160 | 1.021 ± 0.011 | 300.2 ± 5.0 | 1954 ± 13 | - |
| ngram_fp8kv | serve_b1 | 1.0336 ± 0.1370 | 0.870 ± 0.158 | 0.916 ± 0.030 | 216.0 ± 2.0 | 2302 ± 1 | 0.237 ± 0.000 |
| ngram_fp8kv | serve_b16 | 0.1173 ± 0.0003 | 1.048 ± 0.025 | 0.808 ± 0.065 | 217.8 ± 48.7 | 2284 ± 15 | 0.230 ± 0.006 |
| ngram_fp8kv | longctx_b16 | 0.2305 ± 0.0416 | 0.948 ± 0.070 | 0.910 ± 0.025 | 238.0 ± 26.9 | 2186 ± 17 | 0.193 ± 0.000 |
| draft_fp16kv | prefill_2k | 0.0093 ± 0.0032 | 1.172 ± 0.452 | 0.838 ± 0.011 | 299.7 ± 0.6 | 1940 ± 3 | - |
| draft_fp16kv | serve_b1 | 0.7400 ± 0.1566 | 0.623 ± 0.101 | 1.216 ± 0.029 | 204.7 ± 6.4 | 2302 ± 5 | 0.602 ± 0.000 |
| draft_fp16kv | serve_b16 | 0.0824 ± 0.0479 | 0.736 ± 0.408 | 1.231 ± 0.026 | 226.9 ± 76.4 | 2291 ± 45 | 0.601 ± 0.006 |
| draft_fp16kv | longctx_b16 | 0.2494 ± 0.0829 | 1.026 ± 0.451 | 0.885 ± 0.031 | 259.3 ± 9.0 | 2152 ± 1 | 0.548 ± 0.000 |
| draft_fp8kv | prefill_2k | 0.0092 ± 0.0014 | 1.169 ± 0.123 | 0.856 ± 0.022 | 299.8 ± 4.6 | 1981 ± 9 | - |
| draft_fp8kv | serve_b1 | 0.7766 ± 0.1107 | 0.654 ± 0.126 | 1.131 ± 0.101 | 196.9 ± 11.5 | 2303 ± 6 | 0.579 ± 0.000 |
| draft_fp8kv | serve_b16 | 0.0844 ± 0.0013 | 0.754 ± 0.008 | 1.134 ± 0.024 | 221.4 ± 80.1 | 2287 ± 43 | 0.600 ± 0.006 |
| draft_fp8kv | longctx_b16 | 0.2395 ± 0.0486 | 0.985 ± 0.094 | 0.925 ± 0.046 | 247.1 ± 67.4 | 2167 ± 71 | 0.540 ± 0.025 |

**Additivity test** (interaction = Δ_joint − (Δ_spec + Δ_KV); a CI that excludes 0 means the optimizations interact):

| speculation | phase | additive interaction | multiplicative interaction |
|---|---|---|---|
| ngram + fp8kv | prefill_2k | -0.003 ± 0.062 | -0.003 ± 0.067 |
| ngram + fp8kv | serve_b1 | -0.029 ± 0.221 | -0.033 ± 0.198 |
| ngram + fp8kv | serve_b16 | 0.040 ± 0.003 **(interacts)** | 0.040 ± 0.001 |
| ngram + fp8kv | longctx_b16 | 0.040 ± 0.098 | 0.043 ± 0.102 |
| draft + fp8kv | prefill_2k | 0.039 ± 0.312 | 0.043 ± 0.225 |
| draft + fp8kv | serve_b1 | 0.037 ± 0.101 | 0.057 ± 0.026 |
| draft + fp8kv | serve_b16 | 0.028 ± 0.284 | 0.037 ± 0.448 |
| draft + fp8kv | longctx_b16 | 0.047 ± 0.494 | 0.054 ± 0.505 |

**Lossless check** (share of serve_b1 answers identical to the baseline cell): none_fp8kv 0.03 ± 0.00, ngram_fp16kv 0.81 ± 0.00, ngram_fp8kv 0.03 ± 0.00, draft_fp16kv 0.72 ± 0.00, draft_fp8kv 0.03 ± 0.00, awq_fp16kv -, awq_fp8kv -

**Prefill / serve_b1 steady-power ratio:** none_fp16kv 1.08, none_fp8kv 1.08, ngram_fp16kv 1.38, ngram_fp8kv 1.39, draft_fp16kv 1.46, draft_fp8kv 1.52

## Setting: clk1800

| cell | phase | J/token | J/token vs baseline | tokens/s vs baseline | steady W | SM MHz | acceptance |
|---|---|---|---|---|---|---|---|
| none_fp16kv | prefill_2k | 0.0071 ± 0.0012 | 1.000 ± 0.000 | 1.000 ± 0.000 | 251.5 ± 2.6 | 1792 ± 0 | - |
| none_fp16kv | serve_b1 | 1.0154 ± 0.0774 | 1.000 ± 0.000 | 1.000 ± 0.000 | 197.8 ± 0.9 | 1792 ± 0 | - |
| none_fp16kv | serve_b16 | 0.0910 ± 0.0174 | 1.000 ± 0.000 | 1.000 ± 0.000 | 178.0 ± 24.7 | 1792 ± 0 | - |
| none_fp16kv | longctx_b16 | 0.2098 ± 0.0468 | 1.000 ± 0.000 | 1.000 ± 0.000 | 208.0 ± 1.6 | 1792 ± 0 | - |
| draft_fp8kv | prefill_2k | 0.0081 ± 0.0024 | 1.135 ± 0.520 | 0.829 ± 0.002 | 237.7 ± 3.4 | 1792 ± 0 | - |
| draft_fp8kv | serve_b1 | 0.6592 ± 0.1028 | 0.649 ± 0.151 | 1.252 ± 0.118 | 152.3 ± 11.5 | 1792 ± 0 | 0.579 ± 0.000 |
| draft_fp8kv | serve_b16 | 0.0694 ± 0.0009 | 0.763 ± 0.136 | 1.218 ± 0.027 | 162.9 ± 27.8 | 1792 ± 2 | 0.599 ± 0.032 |
| draft_fp8kv | longctx_b16 | 0.2107 ± 0.0403 | 1.005 ± 0.416 | 0.882 ± 0.053 | 181.1 ± 3.0 | 1792 ± 0 | 0.538 ± 0.000 |

**Additivity test** (interaction = Δ_joint − (Δ_spec + Δ_KV); a CI that excludes 0 means the optimizations interact):

| speculation | phase | additive interaction | multiplicative interaction |
|---|---|---|---|

**Lossless check** (share of serve_b1 answers identical to the baseline cell): none_fp8kv -, ngram_fp16kv -, ngram_fp8kv -, draft_fp16kv -, draft_fp8kv 0.03 ± 0.00, awq_fp16kv -, awq_fp8kv -

**Prefill / serve_b1 steady-power ratio:** none_fp16kv 1.27, draft_fp8kv 1.56

## Setting: clk1545

| cell | phase | J/token | J/token vs baseline | tokens/s vs baseline | steady W | SM MHz | acceptance |
|---|---|---|---|---|---|---|---|
| none_fp16kv | prefill_2k | 0.0066 ± 0.0007 | 1.000 ± 0.000 | 1.000 ± 0.000 | 186.1 ± 17.8 | 1536 ± 4 | - |
| none_fp16kv | serve_b1 | 0.9999 ± 0.0595 | 1.000 ± 0.000 | 1.000 ± 0.000 | 162.8 ± 3.6 | 1530 ± 0 | - |
| none_fp16kv | serve_b16 | 0.0942 ± 0.0085 | 1.000 ± 0.000 | 1.000 ± 0.000 | 152.1 ± 43.1 | 1536 ± 3 | - |
| none_fp16kv | longctx_b16 | 0.2095 ± 0.0063 | 1.000 ± 0.000 | 1.000 ± 0.000 | 170.5 ± 32.7 | 1536 ± 1 | - |
| none_fp8kv | prefill_2k | 0.0063 ± 0.0003 | 0.966 ± 0.144 | 1.006 ± 0.001 | 181.1 ± 11.2 | 1536 ± 1 | - |
| none_fp8kv | serve_b1 | 1.0180 ± 0.0753 | 1.018 ± 0.015 | 1.000 ± 0.005 | 164.3 ± 5.5 | 1530 ± 1 | - |
| none_fp8kv | serve_b16 | 0.0956 ± 0.0034 | 1.015 ± 0.056 | 0.978 ± 0.008 | 151.4 ± 43.0 | 1536 ± 8 | - |
| none_fp8kv | longctx_b16 | 0.1993 ± 0.0244 | 0.951 ± 0.088 | 1.044 ± 0.031 | 168.6 ± 31.9 | 1535 ± 2 | - |
| ngram_fp16kv | prefill_2k | 0.0066 ± 0.0006 | 1.006 ± 0.205 | 0.998 ± 0.004 | 182.8 ± 8.5 | 1537 ± 2 | - |
| ngram_fp16kv | serve_b1 | 0.9402 ± 0.0318 | 0.940 ± 0.024 | 0.934 ± 0.005 | 137.5 ± 6.9 | 1537 ± 1 | 0.202 ± 0.000 |
| ngram_fp16kv | serve_b16 | 0.0995 ± 0.0247 | 1.057 ± 0.166 | 0.860 ± 0.013 | 137.2 ± 34.9 | 1529 ± 20 | 0.204 ± 0.006 |
| ngram_fp16kv | longctx_b16 | 0.2133 ± 0.0026 | 1.018 ± 0.018 | 0.886 ± 0.029 | 151.6 ± 2.9 | 1531 ± 8 | 0.188 ± 0.000 |
| ngram_fp8kv | prefill_2k | 0.0063 ± 0.0015 | 0.966 ± 0.328 | 1.006 ± 0.002 | 179.6 ± 18.5 | 1537 ± 0 | - |
| ngram_fp8kv | serve_b1 | 0.9211 ± 0.0037 | 0.921 ± 0.059 | 0.953 ± 0.005 | 137.7 ± 0.5 | 1537 ± 0 | 0.237 ± 0.000 |
| ngram_fp8kv | serve_b16 | 0.1026 ± 0.0229 | 1.090 ± 0.145 | 0.837 ± 0.121 | 138.1 ± 19.4 | 1528 ± 30 | 0.227 ± 0.006 |
| ngram_fp8kv | longctx_b16 | 0.2064 ± 0.0009 | 0.985 ± 0.025 | 0.892 ± 0.019 | 146.9 ± 21.0 | 1531 ± 6 | 0.193 ± 0.000 |
| draft_fp16kv | prefill_2k | 0.0080 ± 0.0019 | 1.221 ± 0.155 | 0.829 ± 0.015 | 181.3 ± 4.6 | 1533 ± 14 | - |
| draft_fp16kv | serve_b1 | 0.6593 ± 0.0061 | 0.659 ± 0.033 | 1.321 ± 0.000 | 135.0 ± 1.3 | 1530 ± 1 | 0.602 ± 0.000 |
| draft_fp16kv | serve_b16 | 0.0738 ± 0.0026 | 0.783 ± 0.099 | 1.218 ± 0.010 | 141.5 ± 21.1 | 1526 ± 33 | 0.599 ± 0.000 |
| draft_fp16kv | longctx_b16 | 0.2264 ± 0.0156 | 1.081 ± 0.042 | 0.856 ± 0.026 | 156.7 ± 33.0 | 1531 ± 14 | 0.548 ± 0.000 |
| draft_fp8kv | prefill_2k | 0.0077 ± 0.0010 | 1.172 ± 0.030 | 0.831 ± 0.012 | 183.5 ± 111.4 | 1533 ± 33 | - |
| draft_fp8kv | serve_b1 | 0.6537 ± 0.1343 | 0.654 ± 0.095 | 1.298 ± 0.034 | 131.6 ± 37.1 | 1530 ± 3 | 0.579 ± 0.000 |
| draft_fp8kv | serve_b16 | 0.0727 ± 0.0247 | 0.772 ± 0.193 | 1.201 ± 0.126 | 139.0 ± 32.7 | 1522 ± 5 | 0.597 ± 0.025 |
| draft_fp8kv | longctx_b16 | 0.2085 ± 0.0849 | 0.995 ± 0.435 | 0.878 ± 0.008 | 146.1 ± 53.3 | 1528 ± 18 | 0.537 ± 0.013 |

**Additivity test** (interaction = Δ_joint − (Δ_spec + Δ_KV); a CI that excludes 0 means the optimizations interact):

| speculation | phase | additive interaction | multiplicative interaction |
|---|---|---|---|
| ngram + fp8kv | prefill_2k | -0.005 ± 0.021 | -0.006 ± 0.013 |
| ngram + fp8kv | serve_b1 | -0.037 ± 0.049 | -0.038 ± 0.050 |
| ngram + fp8kv | serve_b16 | 0.018 ± 0.034 | 0.016 ± 0.031 |
| ngram + fp8kv | longctx_b16 | 0.015 ± 0.094 | 0.017 ± 0.101 |
| draft + fp8kv | prefill_2k | -0.015 ± 0.019 | -0.006 ± 0.047 |
| draft + fp8kv | serve_b1 | -0.024 ± 0.114 | -0.026 ± 0.177 |
| draft + fp8kv | serve_b16 | -0.027 ± 0.348 | -0.029 ± 0.418 |
| draft + fp8kv | longctx_b16 | -0.037 ± 0.565 | -0.031 ± 0.550 |

**Lossless check** (share of serve_b1 answers identical to the baseline cell): none_fp8kv 0.03 ± 0.00, ngram_fp16kv 0.81 ± 0.00, ngram_fp8kv 0.03 ± 0.00, draft_fp16kv 0.72 ± 0.00, draft_fp8kv 0.03 ± 0.00, awq_fp16kv -, awq_fp8kv -

**Prefill / serve_b1 steady-power ratio:** none_fp16kv 1.14, none_fp8kv 1.10, ngram_fp16kv 1.33, ngram_fp8kv 1.30, draft_fp16kv 1.34, draft_fp8kv 1.39

## Setting: clk1297

| cell | phase | J/token | J/token vs baseline | tokens/s vs baseline | steady W | SM MHz | acceptance |
|---|---|---|---|---|---|---|---|
| none_fp16kv | prefill_2k | 0.0068 ± 0.0001 | 1.000 ± 0.000 | 1.000 ± 0.000 | 153.1 ± 1.9 | 1286 ± 3 | - |
| none_fp16kv | serve_b1 | 1.1039 ± 0.1332 | 1.000 ± 0.000 | 1.000 ± 0.000 | 146.5 ± 3.5 | 1278 ± 6 | - |
| none_fp16kv | serve_b16 | 0.1001 ± 0.0040 | 1.000 ± 0.000 | 1.000 ± 0.000 | 135.3 ± 35.4 | 1284 ± 25 | - |
| none_fp16kv | longctx_b16 | 0.2222 ± 0.0101 | 1.000 ± 0.000 | 1.000 ± 0.000 | 151.1 ± 12.3 | 1288 ± 4 | - |
| draft_fp8kv | prefill_2k | 0.0080 ± 0.0003 | 1.179 ± 0.070 | 0.832 ± 0.003 | 148.5 ± 12.5 | 1283 ± 0 | - |
| draft_fp8kv | serve_b1 | 0.7458 ± 0.0091 | 0.676 ± 0.073 | 1.304 ± 0.006 | 122.5 ± 3.2 | 1282 ± 1 | 0.579 ± 0.000 |
| draft_fp8kv | serve_b16 | 0.0800 ± 0.0020 | 0.800 ± 0.052 | 1.174 ± 0.074 | 124.3 ± 0.1 | 1282 ± 1 | 0.596 ± 0.032 |
| draft_fp8kv | longctx_b16 | 0.2310 ± 0.0268 | 1.040 ± 0.168 | 0.875 ± 0.004 | 133.2 ± 0.6 | 1286 ± 1 | 0.538 ± 0.000 |

**Additivity test** (interaction = Δ_joint − (Δ_spec + Δ_KV); a CI that excludes 0 means the optimizations interact):

| speculation | phase | additive interaction | multiplicative interaction |
|---|---|---|---|

**Lossless check** (share of serve_b1 answers identical to the baseline cell): none_fp8kv -, ngram_fp16kv -, ngram_fp8kv -, draft_fp16kv -, draft_fp8kv 0.03 ± 0.00, awq_fp16kv -, awq_fp8kv -

**Prefill / serve_b1 steady-power ratio:** none_fp16kv 1.05, draft_fp8kv 1.21

## Energy-optimal GPU setting per cell (lowest mean J/token)

- none_fp16kv / serve_b1: **clk1545**
- none_fp16kv / serve_b16: **clk1800**
- none_fp16kv / longctx_b16: **clk1545**
- none_fp8kv / serve_b1: **clk1545**
- none_fp8kv / serve_b16: **clk1545**
- none_fp8kv / longctx_b16: **clk1545**
- ngram_fp16kv / serve_b1: **clk1545**
- ngram_fp16kv / serve_b16: **clk1545**
- ngram_fp16kv / longctx_b16: **clk1545**
- ngram_fp8kv / serve_b1: **clk1545**
- ngram_fp8kv / serve_b16: **clk1545**
- ngram_fp8kv / longctx_b16: **clk1545**
- draft_fp16kv / serve_b1: **clk1545**
- draft_fp16kv / serve_b16: **clk1545**
- draft_fp16kv / longctx_b16: **clk1545**
- draft_fp8kv / serve_b1: **clk1545**
- draft_fp8kv / serve_b16: **clk1800**
- draft_fp8kv / longctx_b16: **clk1545**
- awq_fp16kv / serve_b1: **default**
- awq_fp16kv / serve_b16: **default**
- awq_fp16kv / longctx_b16: **default**
- awq_fp8kv / serve_b1: **default**
- awq_fp8kv / serve_b16: **default**
- awq_fp8kv / longctx_b16: **default**
