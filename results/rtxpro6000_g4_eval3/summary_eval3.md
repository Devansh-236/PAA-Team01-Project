# Eval 3: the lever-selection policy, measured on RTX PRO 6000 (Colab G4)

Software: {"vllm": "0.32.0", "torch": "2.13.0+cu132", "torch_cuda": "13.2", "pinned_stack": true, "flashinfer-python": "0.7.0.post1", "transformers": "5.19.0", "nvidia-ml-py": "13.615.71", "triton": "3.7.1", "datasets": "5.2.0"} · repeats: 3 · units ok: 30 of 30

Plan frozen 2026-12-04 01:56:25 IST. Clock switch (nvidia-smi -lgc): median 0.025 s, max 0.027 s

## Every measured cell (ratio vs stock, paired per repeat)

| type | batch | levers | GPU energy ratio | latency ratio | acceptance | predicted energy | error |
|---|---|---|---|---|---|---|---|
| chat | 1 | draft2/fp16/FI/1545 | 0.598 ± 0.007 | 1.35 ± 0.01 | 0.65 ± 0.00 | 0.632 | +5.7% |
| chat | 1 | draft2/fp16/FI/1800 | 0.612 ± 0.015 | 1.27 ± 0.03 | 0.65 ± 0.00 | 0.644 | +5.1% |
| chat | 1 | draft2/fp16/Triton/1545 | 0.530 ± 0.027 | 1.05 ± 0.16 | 0.64 ± 0.00 | 0.632 | +19.4% |
| chat | 1 | draft2/fp16/Triton/1800 | 0.549 ± 0.009 | 1.01 ± 0.00 | 0.64 ± 0.00 | 0.644 | +17.2% |
| chat | 1 | ngram4/fp16/FI/1800 | 0.700 ± 0.075 | 1.11 ± 0.20 | 0.05 ± 0.00 | 0.868 | +24.0% |
| chat | 1 | ngram8/fp16/FI/1800 | 0.737 ± 0.004 | 1.16 ± 0.00 | 0.03 ± 0.00 | 0.900 | +22.1% |
| chat | 1 | none/fp16/Triton/default | 1.000 ± 0.000 | 1.00 ± 0.00 | - | 1.000 | +0.0% |
| chat | 16 | draft2/fp16/FI/1800 | 0.764 ± 0.085 | 1.34 ± 0.04 | 0.62 ± 0.00 | 0.707 | -7.6% |
| chat | 16 | draft2/fp16/Triton/1545 | 0.658 ± 0.096 | 1.09 ± 0.17 | 0.62 ± 0.00 | 0.694 | +5.5% |
| chat | 16 | draft2/fp16/Triton/1800 | 0.684 ± 0.061 | 1.05 ± 0.02 | 0.62 ± 0.00 | 0.707 | +3.3% |
| chat | 16 | ngram4/fp16/FI/default | 1.311 ± 0.012 | 1.21 ± 0.01 | 0.04 ± 0.00 | 1.283 | -2.2% |
| chat | 16 | none/fp16/Triton/default | 1.000 ± 0.000 | 1.00 ± 0.00 | - | 1.000 | +0.0% |
| edit | 1 | draft2/fp16/FI/1545 | 0.495 ± 0.041 | 1.05 ± 0.01 | 0.97 ± 0.00 | 0.477 | -3.5% |
| edit | 1 | ngram4/fp16/FI/1800 | 0.288 ± 0.003 | 0.43 ± 0.06 | 0.56 ± 0.00 | 0.306 | +6.2% |
| edit | 1 | ngram8/fp16/FI/1800 | 0.230 ± 0.020 | 0.34 ± 0.00 | 0.42 ± 0.00 | 0.236 | +2.4% |
| edit | 1 | ngram8/fp16/Triton/1800 | 0.224 ± 0.019 | 0.34 ± 0.00 | 0.42 ± 0.00 | 0.236 | +5.2% |
| edit | 1 | none/fp16/Triton/default | 1.000 ± 0.000 | 1.00 ± 0.00 | - | 1.000 | +0.0% |
| edit | 16 | draft2/fp16/FI/1800 | 0.536 ± 0.070 | 0.95 ± 0.02 | 0.97 ± 0.00 | 0.544 | +1.3% |
| edit | 16 | ngram4/fp16/FI/default | 0.429 ± 0.036 | 0.40 ± 0.00 | 0.56 ± 0.00 | 0.470 | +9.6% |
| edit | 16 | ngram8/fp16/FI/1800 | 0.299 ± 0.037 | 0.35 ± 0.00 | 0.42 ± 0.00 | 0.336 | +12.6% |
| edit | 16 | ngram8/fp16/Triton/1800 | 0.311 ± 0.040 | 0.41 ± 0.00 | 0.42 ± 0.00 | 0.336 | +8.0% |
| edit | 16 | none/fp16/Triton/default | 1.000 ± 0.000 | 1.00 ± 0.00 | - | 1.000 | +0.0% |
| long | 16 | draft2/fp16/FI/1545 | 0.632 ± 0.023 | 0.93 ± 0.03 | 0.79 ± 0.06 | 0.623 | -1.4% |
| long | 16 | draft2/fp16/FI/1800 | 0.651 ± 0.026 | 0.83 ± 0.04 | 0.79 ± 0.05 | 0.647 | -0.7% |
| long | 16 | ngram4/fp16/FI/1800 | 0.767 ± 0.078 | 0.86 ± 0.09 | 0.21 ± 0.03 | 0.686 | -10.6% |
| long | 16 | ngram4/fp16/FI/default | 0.928 ± 0.076 | 0.81 ± 0.09 | 0.21 ± 0.03 | 0.828 | -10.8% |
| long | 16 | ngram8/fp16/FI/1800 | 0.898 ± 0.060 | 0.90 ± 0.11 | 0.13 ± 0.02 | 0.752 | -16.2% |
| long | 16 | none/fp16/Triton/default | 1.000 ± 0.000 | 1.00 ± 0.00 | - | 1.000 | +0.0% |
| repo_qa | 1 | draft2/fp16/FI/1545 | 0.587 ± 0.015 | 1.14 ± 0.03 | 0.78 ± 0.05 | 0.833 | +42.1% |
| repo_qa | 1 | ngram4/fp16/FI/1545 | 0.542 ± 0.022 | 1.03 ± 0.02 | 0.09 ± 0.01 | 0.718 | +32.4% |
| repo_qa | 1 | ngram4/fp16/FI/1800 | 0.542 ± 0.041 | 0.89 ± 0.08 | 0.09 ± 0.01 | 0.732 | +35.1% |
| repo_qa | 1 | ngram8/fp16/FI/1800 | 0.550 ± 0.023 | 0.91 ± 0.02 | 0.05 ± 0.00 | 0.732 | +33.2% |
| repo_qa | 1 | none/fp16/Triton/default | 1.000 ± 0.000 | 1.00 ± 0.00 | - | 1.000 | +0.0% |
| repo_qa | 16 | draft2/fp16/FI/1800 | 0.617 ± 0.023 | 1.01 ± 0.00 | 0.79 ± 0.02 | 0.915 | +48.4% |
| repo_qa | 16 | ngram4/fp16/FI/1545 | 0.525 ± 0.033 | 0.99 ± 0.00 | 0.17 ± 0.01 | 0.768 | +46.2% |
| repo_qa | 16 | ngram4/fp16/FI/1800 | 0.525 ± 0.024 | 0.85 ± 0.01 | 0.17 ± 0.01 | 0.782 | +49.1% |
| repo_qa | 16 | ngram4/fp16/FI/default | 0.675 ± 0.007 | 0.68 ± 0.00 | 0.17 ± 0.01 | 0.997 | +47.9% |
| repo_qa | 16 | none/fp16/Triton/default | 1.000 ± 0.000 | 1.00 ± 0.00 | - | 1.000 | +0.0% |

Pre-registered per-cell predictions: median |error| 10.6%, max 49.1% over 31 cells.

## Systems on every mix and load (measured, frozen choices)

Mix energy ratio vs stock (lower is better). Whole-system rows add a host at the stated power for the wall time each request holds the server.

| mix | load | host W | best fixed | policy | oracle | policy vs best fixed | policy worst latency | simulated policy |
|---|---|---|---|---|---|---|---|---|
| M1 edit-heavy | 1 | 0 | 0.380 ± 0.016 | 0.327 ± 0.016 | 0.338 ± 0.015 | -13.8% | 1.13 | 0.362 |
| M1 edit-heavy | 1 | 300 | 0.453 ± 0.014 | 0.427 ± 0.008 | 0.444 ± 0.009 | -5.7% | 1.01 | 0.443 |
| M1 edit-heavy | 16 | 0 | 0.579 ± 0.059 | 0.399 ± 0.037 | 0.401 ± 0.033 | -31.0% | 1.17 | 0.450 |
| M1 edit-heavy | 16 | 300 | 0.570 ± 0.016 | 0.486 ± 0.021 | 0.479 ± 0.023 | -14.7% | 1.06 | 0.519 |
| M2 coding assistant | 1 | 0 | 0.488 ± 0.017 | 0.399 ± 0.015 | 0.413 ± 0.012 | -18.1% | 1.13 | 0.444 |
| M2 coding assistant | 1 | 300 | 0.568 ± 0.020 | 0.525 ± 0.011 | 0.550 ± 0.012 | -7.5% | 1.01 | 0.540 |
| M2 coding assistant | 16 | 0 | 0.606 ± 0.052 | 0.460 ± 0.034 | 0.469 ± 0.031 | -24.1% | 1.17 | 0.521 |
| M2 coding assistant | 16 | 300 | 0.671 ± 0.019 | 0.570 ± 0.021 | 0.580 ± 0.025 | -15.0% | 1.06 | 0.608 |
| M3 even | 1 | 0 | 0.574 ± 0.047 | 0.482 ± 0.012 | 0.501 ± 0.008 | -16.1% | 1.13 | 0.551 |
| M3 even | 1 | 300 | 0.706 ± 0.022 | 0.642 ± 0.014 | 0.682 ± 0.014 | -9.1% | 1.01 | 0.671 |
| M3 even | 16 | 0 | 0.642 ± 0.045 | 0.532 ± 0.032 | 0.555 ± 0.029 | -17.2% | 1.17 | 0.620 |
| M3 even | 16 | 300 | 0.825 ± 0.042 | 0.672 ± 0.021 | 0.710 ± 0.029 | -18.6% | 1.06 | 0.737 |
| M4 long-context-heavy | 1 | 0 | 0.595 ± 0.015 | 0.533 ± 0.013 | 0.544 ± 0.010 | -10.4% | 1.13 | 0.589 |
| M4 long-context-heavy | 1 | 300 | 0.725 ± 0.049 | 0.698 ± 0.026 | 0.722 ± 0.026 | -3.7% | 1.01 | 0.696 |
| M4 long-context-heavy | 16 | 0 | 0.643 ± 0.036 | 0.561 ± 0.023 | 0.575 ± 0.022 | -12.7% | 1.17 | 0.635 |
| M4 long-context-heavy | 16 | 300 | 0.792 ± 0.035 | 0.711 ± 0.027 | 0.733 ± 0.032 | -10.3% | 1.06 | 0.744 |

Policy below best fixed in 16 of 16 mix × load × mode rows; within 5% of the per-type oracle in 16; worst latency within target (+0.05) in 16.

## Regret per request type (policy pick vs best measured option within the latency target)

| type | batch | policy pick | its ratio | best measured | its ratio | regret |
|---|---|---|---|---|---|---|
| edit | 1 | ngram8/fp16/Triton/1800 | 0.224 | ngram8/fp16/Triton/1800 | 0.224 | +0.0% |
| chat | 1 | draft2/fp16/Triton/1545 | 0.530 | draft2/fp16/Triton/1545 | 0.530 | +0.0% |
| long | 16 | draft2/fp16/FI/1545 | 0.632 | draft2/fp16/FI/1545 | 0.632 | +0.0% |
| repo_qa | 1 | ngram4/fp16/FI/1545 | 0.542 | ngram4/fp16/FI/1800 | 0.542 | +0.1% |
| edit | 16 | ngram8/fp16/Triton/1800 | 0.311 | ngram8/fp16/FI/1800 | 0.299 | +4.2% |
| chat | 16 | draft2/fp16/Triton/1545 | 0.658 | draft2/fp16/Triton/1545 | 0.658 | +0.0% |
| repo_qa | 16 | ngram4/fp16/FI/1545 | 0.525 | ngram4/fp16/FI/1800 | 0.525 | +0.1% |

## Edit pass rate (CanItEdit, runnable subset)

| unit | phase | pass |
|---|---|---|
| r1_draft2_fp16_FI_1545 | edit_b1 | 38/101 |
| r1_draft2_fp16_FI_1800 | edit_b16 | 38/101 |
| r1_ngram4_fp16_FI_1800 | edit_b1 | 38/101 |
| r1_ngram4_fp16_FI_default | edit_b16 | 38/101 |
| r1_ngram8_fp16_FI_1800 | edit_b1 | 38/101 |
| r1_ngram8_fp16_FI_1800 | edit_b16 | 38/101 |
| r1_ngram8_fp16_Triton_1800 | edit_b1 | 39/101 |
| r1_ngram8_fp16_Triton_1800 | edit_b16 | 39/101 |
| r1_none_fp16_Triton_default | edit_b1 | 38/101 |
| r1_none_fp16_Triton_default | edit_b16 | 39/101 |
| r2_draft2_fp16_FI_1545 | edit_b1 | 38/101 |
| r2_draft2_fp16_FI_1800 | edit_b16 | 38/101 |
| r2_ngram4_fp16_FI_1800 | edit_b1 | 38/101 |
| r2_ngram4_fp16_FI_default | edit_b16 | 38/101 |
| r2_ngram8_fp16_FI_1800 | edit_b1 | 38/101 |
| r2_ngram8_fp16_FI_1800 | edit_b16 | 38/101 |
| r2_ngram8_fp16_Triton_1800 | edit_b1 | 39/101 |
| r2_ngram8_fp16_Triton_1800 | edit_b16 | 39/101 |
| r2_none_fp16_Triton_default | edit_b1 | 38/101 |
| r2_none_fp16_Triton_default | edit_b16 | 39/101 |
| r3_draft2_fp16_FI_1545 | edit_b1 | 38/101 |
| r3_draft2_fp16_FI_1800 | edit_b16 | 38/101 |
| r3_ngram4_fp16_FI_1800 | edit_b1 | 38/101 |
| r3_ngram4_fp16_FI_default | edit_b16 | 38/101 |
| r3_ngram8_fp16_FI_1800 | edit_b1 | 38/101 |
| r3_ngram8_fp16_FI_1800 | edit_b16 | 38/101 |
| r3_ngram8_fp16_Triton_1800 | edit_b1 | 39/101 |
| r3_ngram8_fp16_Triton_1800 | edit_b16 | 39/101 |
| r3_none_fp16_Triton_default | edit_b1 | 38/101 |
| r3_none_fp16_Triton_default | edit_b16 | 39/101 |
