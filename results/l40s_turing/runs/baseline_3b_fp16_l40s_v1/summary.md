# Baseline — Qwen/Qwen2.5-3B-Instruct FP16 on NVIDIA L40S

vLLM 0.31.0 (default), power limit 350.0 W, repeats n = 5, power source: instant, true idle 33.11 W. Values: mean ± 95% CI.

| phase | steady W | peak W | J/token | tokens/s | TPOT ms | SM MHz | temp °C |
|---|---|---|---|---|---|---|---|
| idle_loaded | 87.8 ± 1.8 | 243.8 ± 105.3 | - | - | - | 2520 ± 0 | 45.3 ± 4.1 |
| prefill_2k | 346.4 ± 1.3 | 383.5 ± 8.7 | 0.0128 ± 0.0002 | 27111 ± 319 | - | 1535 ± 23 | 69.9 ± 2.6 |
| decode_b1 | 284.9 ± 6.3 | 292.7 ± 2.7 | 2.7470 ± 0.0640 | 103 ± 0 | 9.67 ± 0.01 | 2520 ± 0 | 62.6 ± 4.7 |
| decode_b4 | 256.0 ± 9.4 | 262.0 ± 7.8 | 0.6386 ± 0.0218 | 400 ± 1 | 10.00 ± 0.02 | 2520 ± 0 | 60.8 ± 6.8 |
| decode_b16 | 283.8 ± 6.2 | 291.8 ± 3.6 | 0.1781 ± 0.0031 | 1591 ± 6 | 10.05 ± 0.04 | 2520 ± 0 | 64.5 ± 2.8 |
| decode_b64 | 322.3 ± 5.7 | 348.2 ± 18.1 | 0.0598 ± 0.0011 | 5380 ± 14 | 11.90 ± 0.03 | 2517 ± 1 | 66.6 ± 3.5 |

Prefill / decode steady-power ratio (per-repeat ratios):

- prefill_2k/decode_b1: 1.216 ± 0.025
- prefill_2k/decode_b4: 1.354 ± 0.057
- prefill_2k/decode_b16: 1.221 ± 0.032
- prefill_2k/decode_b64: 1.075 ± 0.019
