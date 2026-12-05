# Eval 3, second session: measured oracle, prefill power, eco mode, closed loop

Plan frozen before the session (`docs/eval3/gpu_plan2.json`); the model was not refitted on session-1 results. Ratios are against stock vLLM (no speculation, 16-bit KV, Triton, default clock); lower is better.

## Grid: stock at the start vs the end of the grid (drift check)

| type | batch | stock end / stock start (energy) |
|---|---|---|
| edit | 1 | 0.992 |
| edit | 16 | 0.990 |
| chat | 1 | 0.987 |
| chat | 16 | 0.992 |
| long | 16 | 0.993 |
| repo_qa | 1 | 1.011 |
| repo_qa | 16 | 0.997 |

## Measured oracle: every lossless lever combination, per request type and batch

Oracle = lowest measured energy among the 30 lossless combinations with latency within 1.2x stock. Rank correlation = Spearman correlation between the model's predicted and the measured energy across all measured combinations (1 = the model orders them perfectly).

| type | batch | measured | policy pick | its energy | measured oracle | its energy | policy regret | rank corr. |
|---|---|---|---|---|---|---|---|---|
| edit | 1 | 30 | ngram8/fp16/Triton/1800 | 0.224 | ngram8/fp16/Triton/1800 | 0.224 | +0.0% | 0.99 |
| edit | 16 | 30 | ngram8/fp16/Triton/1800 | 0.311 | ngram8/fp16/FI/1800 | 0.299 | +4.2% | 0.98 |
| chat | 1 | 30 | draft2/fp16/Triton/1545 | 0.530 | draft2/fp16/Triton/1545 | 0.530 | +0.0% | 0.71 |
| chat | 16 | 30 | draft2/fp16/Triton/1545 | 0.658 | draft2/fp16/Triton/1545 | 0.658 | +0.0% | 0.97 |
| long | 16 | 30 | draft2/fp16/FI/1545 | 0.632 | draft2/fp16/FI/1545 | 0.632 | +0.0% | 0.91 |
| repo_qa | 1 | 30 | ngram4/fp16/FI/1545 | 0.542 | ngram8/fp16/FI/1545 | 0.527 | +2.8% | 0.61 |
| repo_qa | 16 | 30 | ngram4/fp16/FI/1545 | 0.525 | none/fp16/FI/1545 | 0.479 | +9.7% | 0.68 |

Model error on the 172 grid cells (all out of sample): median |error| 6.1%, 90th percentile 36.2%.

## Mix level against the full space

Policy = its frozen session-1 choices with session-1 measurements. Best fixed = the single lever combination with the lowest measured mix energy among those within the latency target on every type. Oracle = per-type measured oracle.

| mix | batch | true best fixed | policy | measured oracle | policy vs best fixed | policy vs oracle |
|---|---|---|---|---|---|---|
| M1 edit-heavy | 1 | 0.380 (ngram8/fp16/FI/1800) | 0.327 | 0.326 | -13.8% | +0.5% |
| M1 edit-heavy | 16 | 0.822 (none/fp16/FI/1800) | 0.399 | 0.386 | -51.4% | +3.5% |
| M2 coding assistant | 1 | 0.484 (ngram4/fp16/FI/1800) | 0.399 | 0.397 | -17.5% | +0.6% |
| M2 coding assistant | 16 | 0.804 (none/fp16/FI/1800) | 0.460 | 0.446 | -42.8% | +3.0% |
| M3 even | 1 | 0.574 (ngram4/fp16/FI/1800) | 0.482 | 0.478 | -16.1% | +0.8% |
| M3 even | 16 | 0.770 (none/fp16/FI/1800) | 0.532 | 0.517 | -31.0% | +2.9% |
| M4 long-context-heavy | 1 | 0.629 (ngram4/fp16/FI/1800) | 0.533 | 0.529 | -15.3% | +0.7% |
| M4 long-context-heavy | 16 | 0.764 (none/fp16/FI/1800) | 0.561 | 0.548 | -26.6% | +2.5% |

## Prefill power sweep (fresh prompts, no cache hits; mean of 2 repeats)

Energy and time per prompt token relative to Triton at the default clock in the same repeat.

| batch | prompt | kernel | clock | mJ/token | energy vs Triton default | time vs Triton default | power W | SM MHz |
|---|---|---|---|---|---|---|---|---|
| 1 | 2048 | Triton | default | 12.14 | 1.000 | 1.000 | 571 | 2347 |
| 1 | 2048 | Triton | 1800 | 9.20 | 0.758 | 1.271 | 340 | 1785 |
| 1 | 2048 | Triton | 1545 | 8.39 | 0.691 | 1.455 | 271 | 1537 |
| 1 | 2048 | FI | default | 11.06 | 0.911 | 0.948 | 545 | 2345 |
| 1 | 2048 | FI | 1800 | 8.48 | 0.698 | 1.205 | 329 | 1785 |
| 1 | 2048 | FI | 1545 | 7.90 | 0.650 | 1.375 | 266 | 1537 |
| 1 | 8192 | Triton | default | 16.68 | 1.000 | 1.000 | 598 | 2341 |
| 1 | 8192 | Triton | 1800 | 12.56 | 0.753 | 1.268 | 356 | 1792 |
| 1 | 8192 | Triton | 1545 | 11.45 | 0.687 | 1.466 | 279 | 1537 |
| 1 | 8192 | FI | default | 12.70 | 0.761 | 0.774 | 595 | 2366 |
| 1 | 8192 | FI | 1800 | 9.46 | 0.567 | 0.990 | 345 | 1792 |
| 1 | 8192 | FI | 1545 | 8.70 | 0.522 | 1.136 | 274 | 1537 |
| 1 | 16000 | Triton | default | 22.24 | 1.000 | 1.000 | 601 | 2319 |
| 1 | 16000 | Triton | 1800 | 16.99 | 0.764 | 1.266 | 362 | 1792 |
| 1 | 16000 | Triton | 1545 | 15.77 | 0.709 | 1.466 | 287 | 1537 |
| 1 | 16000 | FI | default | 14.70 | 0.661 | 0.661 | 604 | 2346 |
| 1 | 16000 | FI | 1800 | 11.14 | 0.501 | 0.838 | 356 | 1792 |
| 1 | 16000 | FI | 1545 | 10.52 | 0.473 | 0.965 | 290 | 1537 |
| 1 | 32000 | Triton | default | 34.08 | 1.000 | 1.000 | 599 | 2311 |
| 1 | 32000 | Triton | 1800 | 26.09 | 0.765 | 1.273 | 361 | 1792 |
| 1 | 32000 | Triton | 1545 | 23.56 | 0.691 | 1.479 | 276 | 1537 |
| 1 | 32000 | FI | default | 19.06 | 0.559 | 0.558 | 598 | 2342 |
| 1 | 32000 | FI | 1800 | 14.31 | 0.420 | 0.713 | 351 | 1792 |
| 1 | 32000 | FI | 1545 | 13.28 | 0.390 | 0.821 | 282 | 1537 |
| 8 | 2048 | Triton | default | 11.85 | 1.000 | 1.000 | 600 | 2303 |
| 8 | 2048 | Triton | 1800 | 9.19 | 0.775 | 1.239 | 376 | 1792 |
| 8 | 2048 | Triton | 1545 | 8.38 | 0.707 | 1.422 | 300 | 1537 |
| 8 | 2048 | FI | default | 10.78 | 0.909 | 0.913 | 597 | 2312 |
| 8 | 2048 | FI | 1800 | 8.42 | 0.710 | 1.134 | 376 | 1792 |
| 8 | 2048 | FI | 1545 | 7.75 | 0.654 | 1.299 | 301 | 1537 |
| 8 | 8192 | Triton | default | 16.20 | 1.000 | 1.000 | 597 | 2305 |
| 8 | 8192 | Triton | 1800 | 12.62 | 0.779 | 1.254 | 371 | 1792 |
| 8 | 8192 | Triton | 1545 | 11.72 | 0.724 | 1.445 | 297 | 1537 |
| 8 | 8192 | FI | default | 12.36 | 0.763 | 0.760 | 598 | 2327 |
| 8 | 8192 | FI | 1800 | 9.58 | 0.592 | 0.951 | 372 | 1792 |
| 8 | 8192 | FI | 1545 | 8.91 | 0.550 | 1.098 | 299 | 1537 |

## Eco mode: FP8 KV where the bytes model says it pays (3 repeats, paired with stock)

| type | batch | levers | energy vs stock | latency vs stock | acceptance | predicted |
|---|---|---|---|---|---|---|
| long | 16 | draft2/fp16/FI/1545 | 0.623 ± 0.028 | 0.92 ± 0.04 | 0.79 ± 0.05 | 0.623 |
| long | 16 | draft2/fp8/FI/1545 | 0.522 ± 0.051 | 0.80 ± 0.07 | 0.72 ± 0.04 | 0.464 |
| repo_qa | 16 | ngram4/fp16/FI/1545 | 0.495 ± 0.011 | 0.96 ± 0.00 | 0.17 ± 0.01 | 0.768 |
| repo_qa | 16 | ngram4/fp8/FI/1545 | 0.489 ± 0.008 | 0.99 ± 0.01 | 0.14 ± 0.02 | 0.695 |
| long | 16 | none/fp16/Triton/default | 1.000 ± 0.000 | 1.00 ± 0.00 | - | 1.000 |
| repo_qa | 16 | none/fp16/Triton/default | 1.000 ± 0.000 | 1.00 ± 0.00 | - | 1.000 |

FP8 against its 16-bit twin (same speculation, kernel and clock):

| type | batch | levers | FP8 / FP16 energy | change |
|---|---|---|---|---|
| long | 16 | draft2/fp8/FI/1545 | 0.839 | -16.1% |
| repo_qa | 16 | ngram4/fp8/FI/1545 | 0.987 | -1.3% |

Mix level, eco policy vs lossless policy (FP8 cells from this session, the rest from session 1):

| mix | batch | lossless policy | eco policy | change |
|---|---|---|---|---|
| M1 edit-heavy | 1 | 0.327 | 0.316 | -3.3% |
| M1 edit-heavy | 16 | 0.399 | 0.385 | -3.7% |
| M2 coding assistant | 1 | 0.399 | 0.377 | -5.5% |
| M2 coding assistant | 16 | 0.460 | 0.432 | -6.0% |
| M3 even | 1 | 0.482 | 0.455 | -5.7% |
| M3 even | 16 | 0.532 | 0.495 | -6.9% |
| M4 long-context-heavy | 1 | 0.533 | 0.484 | -9.2% |
| M4 long-context-heavy | 16 | 0.561 | 0.503 | -10.4% |

Quality: perplexity with FlashInfer, 16-bit vs FP8 KV (chunked prefill, so later chunks read the FP8 cache):

| text | FP16 ppl | FP8 ppl | change | FP16 last-1024 ppl | FP8 last-1024 ppl |
|---|---|---|---|---|---|
| ppl_wikitext2 | 11.5135 | 11.8928 | +3.29% | - | - |
| ppl_long_8192 | 2.2070 | 2.3310 | +5.62% | 2.4118 | 2.6481 |
| ppl_long_16000 | 2.1806 | 2.5239 | +15.74% | 2.3809 | 3.6149 |

## Closed loop on the GPU: the acceptance tracker under drifting traffic

Windows of 16 requests labelled "edit". Windows 5-10 drift (answers no longer copy the prompt). One engine per window; the tracker reads vLLM's accepted/drafted counters after each window. "Static" = the policy's first choice serving the same drifted windows without correction.

| window | traffic | policy choice | measured acceptance | est. ngram8 acceptance | J/request (incl. probe) | static J/request | re-probe |
|---|---|---|---|---|---|---|---|
| 0 | edit | ngram8/fp16/Triton/1800 | 0.44 | 0.43 | 141.5 | - |  |
| 1 | edit | ngram8/fp16/Triton/1800 | 0.27 | 0.38 | 157.1 | - |  |
| 2 | edit | ngram8/fp16/Triton/1800 | 0.45 | 0.40 | 147.7 | - |  |
| 3 | edit | ngram8/fp16/Triton/1800 | 0.34 | 0.38 | 85.0 | - |  |
| 4 | edit | ngram8/fp16/Triton/1800 | 0.58 | 0.44 | 72.1 | - |  |
| 5 | drift | ngram8/fp16/Triton/1800 | 0.04 | 0.32 | 119.2 | 118.8 |  |
| 6 | drift | ngram8/fp16/Triton/1800 | 0.04 | 0.24 | 223.9 | 223.3 |  |
| 7 | drift | ngram8/fp16/Triton/1800 | 0.02 | 0.17 | 187.9 | 187.9 |  |
| 8 | drift | ngram8/fp16/Triton/1800 | 0.02 | 0.13 | 135.5 | 135.4 |  |
| 9 | drift | draft4/fp16/Triton/1545 | 0.52 | 0.09 | 186.9 | 146.1 | probe 0.01 |
| 10 | drift | draft2/fp16/Triton/1545 | 0.60 | 0.09 | 108.3 | 144.6 |  |
| 11 | edit | draft2/fp16/Triton/1545 | 0.98 | 0.09 | 335.2 | - |  |
| 12 | edit | draft2/fp16/Triton/1545 | 0.97 | 0.18 | 317.4 | - | probe 0.40 |
| 13 | edit | ngram8/fp16/Triton/1800 | 0.27 | 0.21 | 156.3 | - |  |

Left prompt lookup at window 9 (drift starts at window 5); back on prompt lookup at window 13. Drift windows: controller 15386 J vs static 15298 J (+0.6%), probes included, engine switches excluded.
