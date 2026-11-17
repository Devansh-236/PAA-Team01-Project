# Eval 2 — Qwen2.5-Coder-3B on RTX PRO 6000 (Colab G4)

Software: {"vllm": "0.32.0", "torch": "2.13.0+cu132", "torch_cuda": "13.2", "pinned_stack": true, "flashinfer-python": "0.7.0.post1", "transformers": "5.19.0", "nvidia-ml-py": "13.615.71", "triton": "3.7.1", "datasets": "5.2.0"}

Preflight: draft spec `{"model": "Qwen/Qwen2.5-Coder-0.5B-Instruct", "num_speculative_tokens": 2}` · FlashInfer+speculation True · calculate_kv_scales False · ncu ok · nsys True · E2b backend FLASHINFER (draft/none J at 32k 0.7218583369537691)

## E1 — model-swap anchor (Coder-3B vs Qwen2.5-3B, same session)

| model | decode_b1 J/tok | decode_b16 J/tok | prefill W | decode_b1 W | prefill/decode_b1 W |
|---|---|---|---|---|---|
| coder | 1.448 ± 0.034 | 0.0983 ± 0.0036 | 598.5 ± 1.6 | 276.4 ± 3.4 | 2.165 ± 0.032 |
| qwen | 1.450 ± 0.043 | 0.0980 ± 0.0022 | 601.0 ± 1.9 | 276.7 ± 3.8 | 2.172 ± 0.023 |

Coder ÷ Qwen J/token (paired): decode_b1 0.999 ± 0.010, decode_b16 1.004 ± 0.023

## E3 — long-context speculation: Triton vs FlashInfer (code context)

| backend | spec | phase | J/tok vs none (same backend) | speed vs none | J/tok vs Triton none | W | GPU util % | accept |
|---|---|---|---|---|---|---|---|---|
| TRITON_ATTN | none | ctx_b4_32k | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 300.6 ± 5.1 | 99 ± 6 | - |
| TRITON_ATTN | none | ctx_b16_16k | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 326.4 ± 17.7 | 99 ± 3 | - |
| TRITON_ATTN | ngram4 | ctx_b4_32k | 2.224 ± 2.089 | 0.241 ± 0.220 | 2.224 ± 2.089 | 159.0 ± 2.7 | 99 ± 1 | 0.180 ± 0.314 |
| TRITON_ATTN | ngram4 | ctx_b16_16k | 1.189 ± 0.116 | 0.615 ± 0.172 | 1.189 ± 0.116 | 233.9 ± 49.7 | 97 ± 1 | 0.246 ± 0.040 |
| TRITON_ATTN | draft2 | ctx_b4_32k | 1.829 ± 0.824 | 0.276 ± 0.141 | 1.829 ± 0.824 | 151.1 ± 15.1 | 100 ± 0 | 0.784 ± 0.193 |
| TRITON_ATTN | draft2 | ctx_b16_16k | 1.149 ± 0.072 | 0.586 ± 0.018 | 1.149 ± 0.072 | 216.6 ± 4.8 | 99 ± 0 | 0.824 ± 0.033 |
| FLASHINFER | none | ctx_b4_32k | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.003 ± 0.179 | 304.3 ± 34.4 | 99 ± 3 | - |
| FLASHINFER | none | ctx_b16_16k | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.998 ± 0.012 | 322.9 ± 2.7 | 100 ± 4 | - |
| FLASHINFER | ngram4 | ctx_b4_32k | 0.898 ± 0.515 | 1.217 ± 0.929 | 0.901 ± 0.677 | 331.6 ± 32.9 | 92 ± 3 | 0.180 ± 0.313 |
| FLASHINFER | ngram4 | ctx_b16_16k | 0.828 ± 0.038 | 1.439 ± 0.210 | 0.826 ± 0.028 | 383.2 ± 39.8 | 92 ± 10 | 0.246 ± 0.043 |
| FLASHINFER | draft2 | ctx_b4_32k | 0.722 ± 0.245 | 1.211 ± 0.337 | 0.724 ± 0.374 | 265.7 ± 69.9 | 78 ± 6 | 0.782 ± 0.175 |
| FLASHINFER | draft2 | ctx_b16_16k | 0.755 ± 0.045 | 1.267 ± 0.096 | 0.753 ± 0.054 | 305.8 ± 20.5 | 87 ± 1 | 0.824 ± 0.029 |

## E3b — best long-context stack on FlashInfer (same windows as E3; n=2)

J/tok vs FlashInfer none/FP16 of the same repeat; 'stock' = Triton none/FP16 from E3 (the Eval 1 configuration). predicted = multiplicative stacking (speculation × FP8; × the Eval 1 long-context clock factor for 1545 MHz).

| cell | phase | J/tok vs FI none | predicted | J/tok vs stock | speed vs stock | W | accept | SM MHz |
|---|---|---|---|---|---|---|---|---|
| none_fp16kv | ctx_b4_32k | 1.000 ± 0.000 | - | 1.032 ± 0.142 | 1.013 ± 0.040 | 311.2 ± 49.2 | - | 2418 ± 53 |
| none_fp16kv | ctx_b16_16k | 1.000 ± 0.000 | - | 1.030 ± 0.032 | 0.993 ± 0.000 | 333.6 ± 11.7 | - | 2422 ± 3 |
| none_fp8kv | ctx_b4_32k | 0.788 ± 0.054 | - | 0.814 ± 0.056 | 1.238 ± 0.030 | 302.4 ± 9.7 | - | 2418 ± 51 |
| none_fp8kv | ctx_b16_16k | 0.722 ± 0.018 | - | 0.743 ± 0.005 | 1.351 ± 0.022 | 325.5 ± 10.5 | - | 2422 ± 4 |
| draft2_fp16kv | ctx_b4_32k | 0.704 ± 0.172 | - | 0.727 ± 0.277 | 1.227 ± 0.408 | 268.3 ± 9.8 | 0.782 ± 0.177 | 2408 ± 83 |
| draft2_fp16kv | ctx_b16_16k | 0.756 ± 0.030 | - | 0.779 ± 0.055 | 1.261 ± 0.050 | 316.4 ± 7.1 | 0.824 ± 0.029 | 2420 ± 12 |
| draft2_fp8kv | ctx_b4_32k | 0.610 ± 0.149 | 0.555 | 0.630 ± 0.241 | 1.325 ± 0.363 | 249.6 ± 35.5 | 0.801 ± 0.115 | 2354 ± 666 |
| draft2_fp8kv | ctx_b16_16k | 0.624 ± 0.161 | 0.546 | 0.643 ± 0.186 | 1.417 ± 0.495 | 295.1 ± 31.7 | 0.739 ± 0.145 | 2400 ± 27 |
| draft2_fp8kv_clk1545 | ctx_b4_32k | 0.482 ± 0.006 | 0.502 | 0.498 ± 0.062 | 1.204 ± 0.153 | 179.9 ± 0.4 | 0.806 ± 0.101 | 1537 ± 0 |
| draft2_fp8kv_clk1545 | ctx_b16_16k | 0.498 ± 0.110 | 0.514 | 0.513 ± 0.129 | 1.312 ± 0.444 | 219.0 ± 16.1 | 0.746 ± 0.118 | 1537 ± 0 |

## E2 — code edits (CanItEdit, 105 problems): ratios vs none/fp16kv, paired per repeat

| cell | phase | J/tok | J/edit | speed | power | accept | mean accepted len | lossless | pass rate | J per edit | model J/tok (e_step ÷ accepted len) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| draft2_fp16kv | edit_b1 | 0.603 ± 0.006 | 0.604 ± 0.006 | 1.287 ± 0.042 | 0.771 ± 0.018 | 0.970 ± 0.000 | 2.94 ± 0.00 | 0.97 ± 0.00 | 0.38 ± 0.00 | 328.3 ± 0.8 | 0.603 |
| draft2_fp16kv | edit_b16 | 0.660 ± 0.003 | 0.659 ± 0.009 | 1.294 ± 0.027 | 0.845 ± 0.021 | 0.970 ± 0.000 | 2.94 ± 0.00 | 0.97 ± 0.03 | 0.38 ± 0.01 | 67.3 ± 0.7 | - |
| draft4_fp16kv | edit_b1 | 0.590 ± 0.009 | 0.591 ± 0.009 | 1.083 ± 0.014 | 0.625 ± 0.011 | 0.950 ± 0.000 | 4.80 ± 0.00 | 0.97 ± 0.00 | 0.38 ± 0.00 | 321.4 ± 5.4 | 0.531 |
| draft4_fp16kv | edit_b16 | 0.644 ± 0.019 | 0.645 ± 0.019 | 1.142 ± 0.021 | 0.713 ± 0.008 | 0.949 ± 0.000 | 4.80 ± 0.00 | 0.97 ± 0.00 | 0.39 ± 0.00 | 65.9 ± 0.4 | - |
| ngram4_fp16kv | edit_b1 | 0.356 ± 0.006 | 0.357 ± 0.006 | 2.412 ± 0.019 | 0.857 ± 0.008 | 0.555 ± 0.000 | 3.22 ± 0.00 | 0.97 ± 0.00 | 0.38 ± 0.00 | 194.0 ± 4.6 | 0.332 |
| ngram4_fp16kv | edit_b16 | 0.449 ± 0.012 | 0.449 ± 0.011 | 2.140 ± 0.017 | 0.950 ± 0.024 | 0.553 ± 0.003 | 3.21 ± 0.01 | 0.96 ± 0.00 | 0.39 ± 0.00 | 45.9 ± 0.5 | - |
| ngram4_fp8kv | edit_b1 | 0.371 ± 0.002 | 0.371 ± 0.002 | 2.323 ± 0.003 | 0.863 ± 0.007 | 0.515 ± 0.000 | 3.06 ± 0.00 | 0.13 ± 0.00 | 0.31 ± 0.00 | 202.0 ± 0.9 | 0.349 |
| ngram4_fp8kv | edit_b16 | 0.469 ± 0.011 | 0.470 ± 0.010 | 2.030 ± 0.046 | 0.939 ± 0.011 | 0.520 ± 0.007 | 3.08 ± 0.03 | 0.15 ± 0.01 | 0.27 ± 0.01 | 48.0 ± 2.0 | - |
| ngram8_fp16kv | edit_b1 | 0.273 ± 0.007 | 0.273 ± 0.007 | 3.242 ± 0.034 | 0.884 ± 0.013 | 0.421 ± 0.000 | 4.36 ± 0.00 | 0.97 ± 0.00 | 0.38 ± 0.00 | 148.3 ± 5.2 | 0.245 |
| ngram8_fp16kv | edit_b16 | 0.376 ± 0.011 | 0.377 ± 0.011 | 2.799 ± 0.039 | 1.039 ± 0.018 | 0.418 ± 0.001 | 4.34 ± 0.01 | 0.97 ± 0.03 | 0.39 ± 0.00 | 38.5 ± 0.3 | - |
| none_fp16kv | edit_b1 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | - | - | 1.00 ± 0.00 | 0.38 ± 0.00 | 543.6 ± 4.4 | - |
| none_fp16kv | edit_b16 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | - | - | 1.00 ± 0.00 | 0.39 ± 0.00 | 102.2 ± 2.3 | - |
| none_fp8kv | edit_b1 | 0.996 ± 0.004 | 1.000 ± 0.004 | 1.002 ± 0.002 | 0.999 ± 0.004 | - | - | 0.13 ± 0.00 | 0.31 ± 0.00 | 543.8 ± 2.7 | - |
| none_fp8kv | edit_b16 | 1.006 ± 0.010 | 0.994 ± 0.017 | 0.990 ± 0.002 | 0.996 ± 0.007 | - | - | 0.14 ± 0.02 | 0.29 ± 0.01 | 101.6 ± 3.9 | - |

## E2b — edits with a shared 16k repository context (backend FLASHINFER, n=1, preliminary)

| spec | J/tok | J/tok vs none | J/edit | J/edit incl. context prefill | accept | pass rate | prefix-cache hit (must be high) |
|---|---|---|---|---|---|---|---|
| none | 0.942 | 1.000 | 382.230 | 389.231 | - | 0.452 | 0.978 |
| ngram4 | 0.341 | 0.362 | 138.289 | 144.714 | 0.592 | 0.452 | 0.978 |
| draft2 | 0.597 | 0.634 | 242.505 | 250.584 | 0.971 | 0.452 | 0.978 |

## E4 — speculation × locked clock (edit_b1; J/token vs none/fp16kv at 600 W from E2, same repeat index)

predicted = (speculation ratio at 600 W) × (none at this clock ÷ none at 600 W)

| spec | clock | measured J/tok vs 600 W none | predicted | speed vs 600 W none | measured SM MHz | units with clock applied |
|---|---|---|---|---|---|---|
| none | clk1800 | 0.861 ± 0.007 | 0.861 | 0.930 ± 0.001 | 1792 ± 0 | 3 |
| none | clk1545 | 0.867 ± 0.006 | 0.867 | 0.818 ± 0.001 | 1537 ± 0 | 3 |
| ngram4 | clk1800 | 0.302 ± 0.002 | 0.307 | 2.197 ± 0.004 | 1792 ± 0 | 3 |
| ngram4 | clk1545 | 0.304 ± 0.002 | 0.309 | 1.947 ± 0.002 | 1537 ± 0 | 3 |
| draft2 | clk1800 | 0.483 ± 0.004 | 0.519 | 1.252 ± 0.001 | 1792 ± 0 | 3 |
| draft2 | clk1545 | 0.474 ± 0.007 | 0.523 | 1.168 ± 0.014 | 1537 ± 0 | 3 |

FP8 with layers 0, 1, 34, 35 in FP16 recovers this share of FP8's perplexity excess (H0, no concentration: ~4/36 = 0.11): ppl_wikitext2 0.82, ppl_long_2048 0.68, ppl_long_8192 0.83, ppl_long_32000 0.97

## E5 — FP8 KV quality: default scales vs computed scales (perplexity, ×FP16)

| KV | ppl_wikitext2 | ppl_long_2048 | ppl_long_8192 | ppl_long_32000 |
|---|---|---|---|---|
| fp16kv | 11.514 (×1.000) | 2.537 (×1.000) | 2.207 (×1.000) | 2.182 (×1.000) |
| fp8kv | 11.915 (×1.035) | 2.623 (×1.034) | 2.335 (×1.058) | 2.705 (×1.240) |
| fp8skip | 11.585 (×1.006) | 2.564 (×1.011) | 2.229 (×1.010) | 2.198 (×1.007) |

## Profiling

Nsight Compute: time share, time-weighted DRAM and SM throughput (% of peak) per kernel class and NVTX range

| unit | range | class | time share | DRAM % | SM % | kernels |
|---|---|---|---|---|---|---|
| decode_b16_none | decode_b16 | gemm | 0.77 | 76 | 25 | 359 |
| decode_b16_none | decode_b16 | other | 0.15 | 25 | 5 | 480 |
| decode_b16_none | decode_b16 | attention | 0.04 | 5 | 5 | 180 |
| decode_b16_none | decode_b16 | norm | 0.04 | 12 | 4 | 181 |
| decode_b1_draft2 | decode_b1 | gemm | 0.63 | 78 | 4 | 323 |
| decode_b1_draft2 | decode_b1 | other | 0.25 | 33 | 8 | 502 |
| decode_b1_draft2 | decode_b1 | attention | 0.06 | 1 | 0 | 186 |
| decode_b1_draft2 | decode_b1 | norm | 0.06 | 1 | 0 | 189 |
| decode_b1_none | decode_b1 | gemm | 0.67 | 86 | 4 | 300 |
| decode_b1_none | decode_b1 | other | 0.24 | 36 | 10 | 545 |
| decode_b1_none | decode_b1 | attention | 0.05 | 1 | 0 | 176 |
| decode_b1_none | decode_b1 | norm | 0.04 | 1 | 0 | 179 |
| prefill_2k_none | prefill_2k | gemm | 0.75 | 15 | 87 | 145 |
| prefill_2k_none | prefill_2k | attention | 0.15 | 5 | 54 | 72 |
| prefill_2k_none | prefill_2k | other | 0.08 | 89 | 17 | 95 |
| prefill_2k_none | prefill_2k | norm | 0.02 | 90 | 17 | 73 |

Nsight Systems draft2_FLASHINFER: by class gemm 59.5%, attention 34.5%, other 3.8%, norm 1.9%

Nsight Systems draft2_TRITON_ATTN: by class attention 90.5%, gemm 8.0%, other 0.7%, norm 0.4%

Nsight Systems none_TRITON_ATTN: by class gemm 52.0%, attention 41.0%, other 4.5%, norm 2.1%

## Predictions (pre-registered) vs measured

| id | experiment | prediction | measured | verdict |
|---|---|---|---|---|
| E1-anchor-b1 | E1 | e1.coder_vs_qwen.decode_b1_J.mean within 1.0 ± 0.03 | 0.999 | held |
| E1-asym | E1 | e1.coder.ratio_prefill_decode_b1.mean within 2.096 ± 0.15 | 2.165 | held |
| E2-ngram-accept | E2 | e2.ngram4_fp16kv.edit_b1.accept_rate.mean >= 0.5 | 0.555 | held |
| E2-ngram-J | E2 | e2.ngram4_fp16kv.edit_b1.J_ratio.mean <= 0.6 | 0.356 | held |
| E2-draft2-J | E2 | e2.draft2_fp16kv.edit_b1.J_ratio.mean <= 0.831 | 0.603 | held |
| E2-draft4-J | E2 | e2.draft4_fp16kv.edit_b1.J_ratio.mean <= 0.932 | 0.590 | held |
| E2-fp8-edit_b1 | E2 | e2.none_fp8kv.edit_b1.J_ratio.mean within 0.998 ± 0.03 | 0.996 | held |
| E2-fp8-edit_b16 | E2 | e2.none_fp8kv.edit_b16.J_ratio.mean within 0.975 ± 0.03 | 1.006 | missed |
| E2-lossless | E2 | e2.ngram4_fp16kv.edit_b1.lossless.mean >= 0.8 | 0.971 | held |
| E3-triton-reproduces | E3 | e3.TRITON_ATTN.draft2.ctx_b4_32k.J_ratio.mean >= 1.5 | 1.829 | held |
| E3-flashinfer-fixes | E3 | e3.FLASHINFER.draft2.ctx_b4_32k.J_ratio.mean <= 1.0 | 0.722 | held |
| E4-draft2-clk1545 | E4 | e4.draft2.clk1545.J_ratio_vs_600.mean <= 0.724 | 0.474 | held |
| E4-draft2-clk1800 | E4 | e4.draft2.clk1800.J_ratio_vs_600.mean <= 0.732 | 0.483 | held |
| E4-ngram4-clk1545 | E4 | e4.ngram4.clk1545.J_ratio_vs_600.mean <= 0.513 | 0.304 | held |
| E4-ngram4-clk1800 | E4 | e4.ngram4.clk1800.J_ratio_vs_600.mean <= 0.518 | 0.302 | held |
| E5-fp8-default-32k | E5 | e5.fp8kv.ratio_vs_fp16.ppl_long_32000 >= 1.1 | 1.240 | held |
| E5-fp8calc-32k | E5 | e5.fp8calc.ratio_vs_fp16.ppl_long_32000 <= 1.03 | - | no data |
| E3b-fp8-ctx_b4_32k | E3b | e3b.none_fp8kv.ctx_b4_32k.J_ratio.mean within 0.783 ± 0.06 | 0.788 | held |
| E3b-stack-ctx_b4_32k | E3b | e3b.draft2_fp8kv.ctx_b4_32k.stack_error within 0.0 ± 0.1 | 0.099 | held |
| E3b-fp8-ctx_b16_16k | E3b | e3b.none_fp8kv.ctx_b16_16k.J_ratio.mean within 0.698 ± 0.06 | 0.722 | held |
| E3b-stack-ctx_b16_16k | E3b | e3b.draft2_fp8kv.ctx_b16_16k.stack_error within 0.0 ± 0.1 | 0.144 | missed |
| E3b-clock-ctx_b16_16k | E3b | e3b.draft2_fp8kv_clk1545.ctx_b16_16k.stack_error within 0.0 ± 0.1 | -0.030 | held |
| E5lite-skip-32k | E5-lite | e5.skip_recovered.ppl_long_32000 >= 0.5 | 0.969 | held |

