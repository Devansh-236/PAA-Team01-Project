# Eval 2: pre-registered predictions

This file is written **before** the Eval 2 run. Every number comes from the Eval 1 RTX PRO 6000 results, through `analysis/derive_predictions.py`. The machine-readable copy is `predictions.json`, and `colab_g4/analyze_eval2.py` grades each prediction as **held**, **missed** or **no data**.

## The two models we use to explain the results

### 1. Bytes-moved model (FP8 KV, model swap)

Each decode step reads every weight once (6.17 GB) plus the KV cache (batch × context × 36.9 KB in FP16). Decode is memory-bound, so energy per token tracks bytes moved. FP8 halves only the KV term:

> **J ratio (FP8 ÷ FP16) ≈ (W + KV/2) ÷ (W + KV)**

### 2. Speculation energy model (new, calibrated on Eval 1)

Eval 1, batch 1, chat prompts, 0.5B draft with k = 2:

| Measured | Value |
|---|---|
| Acceptance | 0.607 |
| Per-token α | 0.71 |
| Tokens per step | 2.21 |
| Speed | **0.954×**, slower despite the acceptance |
| Power | 0.764× |

So one draft-and-verify step costs **2.32 plain decode steps** of time. A 0.5B draft step takes **0.66×** as long as a 3B step, not the 0.16× its bytes would suggest. At batch 1 the small model is limited by **kernel-launch latency**, not bandwidth. Draft steps draw 0.59× the power of a target step.

That gives the energy of one speculative step, in plain-decode-step units:

| Speculation | e_step |
|---|---|
| draft k = 2 | 1.77 |
| draft k = 4 | 2.55 |
| n-gram (proposer runs on the CPU) | 1.07 |

and the model:

> **J/token ratio = e_step ÷ (tokens accepted per step)**

The tokens accepted per step are measured directly by vLLM (`mean_accepted_len`). This one line says when speculation pays:
- it pays when the accepted run is longer than the step costs;
- draft k = 4 beats k = 2 only when α > 0.85.

## Predictions

| ID | Experiment | Prediction | Why |
|---|---|---|---|
| E1-anchor-b1 | E1 model swap | Coder ÷ Qwen decode_b1 J/token = 1.00 ± 0.03 | Identical shapes, so the same 6.17 GB per step |
| E1-asym | E1 | Coder prefill/decode_b1 power ratio = 2.10 ± 0.15 | The asymmetry is set by the 600 W cap and decode's ~285 W, not by the weight values |
| E2-ngram-accept | E2 code edits | n-gram k = 4 acceptance ≥ 0.5 (chat: 0.03) | An edited file copies most of its input, so prompt lookups hit |
| E2-ngram-J | E2 | n-gram k = 4 J/token ≤ 0.60× | 1.07 ÷ tokens per step, with ≥ 2 tokens per step at acceptance ≥ 0.5 |
| E2-draft2-J | E2 | draft k = 2 J/token ≤ 0.83× | Same per-step cost as on chat, and α on code at least the chat value |
| E2-draft4-J | E2 | draft k = 4 J/token ≤ 0.93×; it beats k = 2 only if α > 0.85 | e_step grows 1.77 → 2.55 |
| E2-fp8-edit_b1 | E2 | FP8 KV J/token = 1.00 ± 0.03 at batch 1 | KV/weights ≈ 0.003 at ~550-token context |
| E2-fp8-edit_b16 | E2 | FP8 KV J/token = 0.975 ± 0.03 at batch 16 | KV/weights ≈ 0.05 |
| E2-lossless | E2 | ≥ 80% of n-gram outputs identical to plain decoding | Greedy speculation with FP16 KV is lossless up to numerics (chat: 84%) |
| E3-triton-reproduces | E3 long context | Triton draft k = 2 at 32k × 4: J/token ≥ 1.5× | Eval 1 measured 2.04× on the same kernel |
| E3-flashinfer-fixes | E3 | FlashInfer draft k = 2 at 32k × 4: J/token ≤ 1.0× | **Hypothesis:** the slowdown is Triton's multi-query (verify) attention path |
| E4-draft2-clk1545 / 1800 | E4 stacking | ≤ 0.72× / ≤ 0.73× | Clock cuts power and speculation cuts steps, so J multiplies: 0.80 × 0.84 |
| E4-ngram4-clk1545 / 1800 | E4 | ≤ 0.51× / ≤ 0.52× | 0.55 × 0.84 |
| E5-fp8-default-32k | E5 FP8 quality | Default-scale FP8 PPL at 32k ≥ 1.10× FP16 | Eval 1: ×1.24 on books |
| E5-fp8calc-32k | E5 | Computed-scale FP8 PPL at 32k ≤ 1.03× FP16 | Per-tensor scales use FP8's range instead of clipping small and large values |

### Qualitative predictions (graded by reading the tables)

- **Speculation savings shrink at batch 16.** Batching already shares each weight read across 16 sequences, so the latency that speculation hides is smaller.
- **FP16-KV speculation leaves the test pass rate unchanged.** FP8 KV may move it by a few problems, because greedy outputs diverge.
- **E2b** (16k shared repo context): n-gram helps (J ≤ 1.0×) if E3 finds a backend without the slowdown, and hurts if it doesn't.
- **Profiling (P1):** decode GEMMs reach ≥ 70% of peak DRAM throughput and ≤ 25% of SM throughput, while prefill GEMMs show the reverse.
- **Profiling (P2):** at 32k, the attention-kernel share of GPU time is much larger with Triton than with FlashInfer.

## Addendum (2026-11-17 ~00:00 UTC): two experiments added during the run

These were added after E3 had produced **one** preliminary unit, which showed FlashInfer avoiding the long-context speculation slowdown. To keep them honest, these predictions use only the Eval 1 data and the two models above. None of them uses a number from the new E3 unit.

| ID | Experiment | Prediction | Why |
|---|---|---|---|
| E3b-fp8-ctx_b4_32k | E3b best long-context stack (FlashInfer) | FP8 KV J/token = 0.783 ± 0.06 at 32k × 4 | Bytes model: KV/weights = 0.76 |
| E3b-fp8-ctx_b16_16k | E3b | FP8 KV J/token = 0.698 ± 0.06 at 16k × 16 | Bytes model: KV/weights = 1.53 |
| E3b-stack-* | E3b | Draft + FP8 = (draft ratio) × (FP8 ratio), within ±10% | Speculation cuts steps and FP8 cuts bytes per step, so the effects multiply |
| E3b-clock-ctx_b16_16k | E3b | Draft + FP8 at 1545 MHz = (draft + FP8) × 0.823, within ±10% | The clock cuts power independently. 0.823 is Eval 1's long-context clock factor. |
| E5lite-skip-32k | E5-lite: FP8 with layers 0, 1, 34, 35 kept in FP16 | Recovers ≥ 50% of FP8's perplexity excess at 32k | **H1:** FP8's error is concentrated in the boundary layers. **H0:** it is spread evenly, so ~4/36 ≈ 0.11 is recovered. |

- **E5 itself is dropped.** vLLM 0.32 removed on-the-fly KV-scale calculation (`calculate_kv_scales`); FP8 scales now come only from a calibrated checkpoint. Offline calibration with LLM Compressor goes into the remaining plan.
