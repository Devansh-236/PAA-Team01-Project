# Team01: Eval 2 presentation plan and bridge to Eval 3

All numbers are checked against `results/rtxpro6000_g4_eval2/summary_eval2.md`, `summary_eval2.json`, `s5t/passrate.json` and `docs/eval2/*.json`. Ratios are against no speculation, FP16 KV, 600 W, same repeat. Every claim respects `docs/eval2/ERRATA.md`.

## 1. The research story

**Thesis.** Energy per token is a ratio, watts divided by tokens per second. Each decode lever is an arrow on the power–speed plane: knowing its direction (its primary effect and its side effects) tells you in advance when it pays and when it backfires.

**The unifying picture: the power–speed plane.** Plot every configuration as one point: x = speed ÷ baseline, y = power ÷ baseline. Because J/token = power ÷ speed, lines of equal energy are straight rays through the origin, and the baseline sits at (1, 1). Each lever is an arrow from that point:

| Lever | Arrow | Reason |
|---|---|---|
| Locked SM clock | down and slightly left | less power, slower steps |
| Speculation | right, and down | more tokens per step; draft steps draw less power |
| FP8 KV | right, at long context only | fewer bytes per step |
| Wrong attention kernel under speculation | hard left | each step gets several times slower |

Every table in the results has speed and power, so all results fit on this one figure. It replaces Eval 1's three framings (POLCA asymmetry, J/token, oversubscription).

**What a "lever" is (said once on slide 3).** A lever is a serving setting that changes energy per token without changing the model weights. One formula: J/token = power ÷ speed, where speed = tokens per step ÷ time per step. Each lever has a primary effect and side effects; whether two levers combine multiplicatively is a measured result, not an assumption.

| Lever | Primary effect | Side effects (measured) | Scope in vLLM |
|---|---|---|---|
| Speculation (n-gram, draft) | more tokens per step (2.9–4.4 on edits) | a draft step costs 2.3 plain steps of time; draft k=2 runs at 0.77× power | fixed per engine |
| KV precision (FP8) | fewer bytes per step, so shorter steps, only when KV bytes are a real share of weight bytes (batch × context) | quality: 7 of 38 passing edits lost; perplexity ×1.24 at 32k | fixed per engine |
| Locked SM clock | lower power (−20% at 1800 MHz) | longer steps (0.93× speed at 1800, 0.82× at 1545) | whole GPU |
| Power cap | none on decode: decode never reaches the cap | slows prefill | whole GPU |

**Not levers.**
- **The attention backend is a guard, not a lever.** Without speculation, Triton and FlashInfer cost the same (1.00). With speculation at long context, Triton turns a saving into a 1.15–1.83× cost.
- **Batch size is the operating point,** and the largest effect in the data. At batch 16, plain decoding costs 102 J per edit, already less than n-gram k=8 at batch 1 (148 J). Every lever comparison is made at a fixed batch.

**How the levers combine (measured):**
- n-gram × clock: multiplicative within 2%.
- draft × clock: 7–9% better than multiplicative.
- draft × FP8 at long context: roughly multiplicative (n = 2, one test missed).
- speculation × Triton backend at long context: harmful.

**Three findings that carry the talk.**

1. **On code edits, speculation cuts energy per edit to between 0.60× (draft model) and 0.27× (prompt lookup, k = 8), and no test outcome changes at batch 1.** A one-line model, J ratio = step cost ÷ tokens accepted per step, reproduces the draft k = 2 result (0.603) given the measured acceptance.
2. **The "speculation costs 2× energy at long context" result from Eval 1 was the attention kernel, not speculation.** Same model, same prompts, same 16k × 16 load: 1.15× with Triton, 0.75× with FlashInfer. The profile at 32k × 4 shows where the time went: attention is 90% of GPU time under Triton with a draft model, 8% under FlashInfer.
3. **FP8 KV is the only lever with a quality bill, and it only pays at long context.** It saves nothing on 550-token edits (0.996×) and costs 7 of 38 passing edits; at 32k and 16k context it saves 21% and 28%, as the bytes-moved model predicted (0.783 and 0.698 predicted, 0.788 and 0.722 measured). The model's small predicted saving at batch 16, short context (0.975) did not appear (1.006).

**How to make it read as research.** Use the same five-step pattern on every result slide, in the same place on the slide:

| Step | Content |
|---|---|
| Question | e.g. "Is the long-context penalty a property of speculation?" |
| Model | bytes moved per step; step cost ÷ accepted tokens |
| Prediction | the number written down before the run |
| Measurement | one chart, one highlighted number |
| Mechanism | the profiler or counter that explains it |

State once, on the methods slide, that the pre-registration is self-attested, that 14 of the 23 predictions were one-sided bounds, and that both misses are among the 9 two-sided ones (7 held, 2 missed). Present only the two-sided ones as tests, and say which were written mid-run (the long-context FP8 and boundary-layer predictions, derived from Eval 1 data only).

## 2. Eval 2 deck: 12 slides, 600 seconds

Rules: one chart per slide; at most three numbers said aloud; baseline grey, highlighted result in one accent colour; y-axis is "× baseline" unless stated. Rubric keys: **I** = Implementation and Progress, **R** = Initial Results and Analysis, **C** = Comparisons, Trade-offs, Ablations, **P** = Presentation and Clarity.

| # | Title and one-line claim | Figure (source) | Talking point | s | Rubric |
|---|---|---|---|---|---|
| 1 | **Joules per code edit: 544 → 148 (one request at a time).** Energy per token is watts ÷ speed; every lever is an arrow on that plane. | No chart. Two large numbers, with "batch 16: 102 → 38.5 J" in small type underneath, and the thesis sentence. | Say the thesis once. "Eval 1 measured the levers on chat. Today: code edits, with tests." | 30 | P |
| 2 | **What we built since Eval 1.** A code-edit energy benchmark with a correctness check. | Pipeline diagram: CanItEdit (105 edits) and CPython long context → vLLM 0.32 (unmodified) → NVML energy counter, 20 ms sampling → test runner → predictions graded by script. Under it: 8 experiment stages, 63 scored pass-rate units, Nsight captures, 6 test files (`colab_g4/eval2.py`, `passrate.py`, `analyze_eval2.py`). | "vLLM is unmodified. Our code is the harness, the workloads, the quality metric and the analysis." Model swap changed nothing: 0.999. | 45 | I |
| 3 | **One plane holds every result.** J/token = power ÷ speed; a lever is a setting that moves the point. | The power–speed plane, empty except the baseline dot, four iso-energy rays (1.0, 0.75, 0.5, 0.25) and arrows for speculation, FP8 at long context and clock, plus a red "Triton + speculation" arrow labelled as a guard, not a lever (definition table in section 1). Build from `summary_eval2.json`: x = speed ratio; y = power ratio (E2), J ratio × speed ratio (E4), or W ÷ same-repeat baseline W (E3, E3b). | Teach the audience to read it; it returns on slides 6, 10 and 12. | 50 | P |
| 4 | **We wrote the numbers down first.** Two models, 23 graded predictions. | Two boxed formulas: FP8 ratio = (W + KV/2) ÷ (W + KV); speculation ratio = step cost ÷ tokens accepted per step. One line: "23 predictions: 14 one-sided bounds (13 held, 1 untestable); 9 two-sided tests (7 held, 2 missed)" (`docs/eval2/predictions.md`, `ERRATA.md`). | Be first to say the weaknesses: self-attested timestamps, loose bounds, six predictions added mid-run. This buys trust for the rest. | 40 | P, R |
| 5 | **Finding 1: speculation cuts energy per edit by up to 3.7×.** | Horizontal bars, J per edit at batch 1: none 544, FP8 KV 544, draft k=2 328, draft k=4 321, n-gram k=4 194, n-gram k=8 148. Error bars = repeat CI. Small second panel, batch 16 in joules: none 102, draft k=2 67, draft k=4 66, n-gram k=4 46, n-gram k=8 38.5. Source: E2 table. | "Edits copy their input, so prompt lookup guesses long runs for free." Savings shrink at batch 16, as predicted, but batching and speculation still stack: 544 J (batch 1) → 102 J (batch 16) → 38.5 J (batch 16 + n-gram k=8). Have this ready for "why not just batch?". Say the caveat: whole-file rewrite is the best case for lookup. | 65 | R, C |
| 6 | **Why: step cost ÷ tokens accepted.** The model matches where it was calibrated and drifts where the verify pass widens. | Scatter: x = model ratio, y = measured ratio, diagonal line. Four points: draft2 (0.603, 0.603), draft4 (0.531, 0.590), ngram4 (0.332, 0.356), ngram8 (0.245, 0.273). Source: last column of the E2 table. | "Exact for draft k=2; 7–11% low for wider verification, because a wider verify step costs more than the constant we calibrated." The model takes acceptance as an input. Draft k=4 is slower than k=2 yet no worse on energy: lower power. | 60 | R, C |
| 7 | **Faster and cheaper, same answers. FP8 is the exception.** | Paired-flip chart at batch 1 against plain decoding, 101 runnable problems: one row per configuration, bar to the left = edits lost, to the right = edits gained. n-gram k=8: 0/0. Draft k=2: 0/0. Clock 1545 MHz: 0/0. FP8 KV: 9 lost, 2 gained. Source: `s5t/passrate.json`. | "38 of 101 pass, and it is the same 38 with speculation or a locked clock." FP8: 31 of 101; sign test p ≈ 0.07 at batch 1, 0.02 at batch 16. And FP8 saved no energy here. | 55 | R, C |
| 8 | **Finding 2: the long-context penalty was the kernel.** | Grouped bars at 16k × 16, draft k=2 and n-gram k=4, Triton vs FlashInfer: 1.15 and 1.19 vs 0.75 and 0.83, line at 1.0. Inset text: "32k × 4, draft: 1.83 vs 0.72 (n = 2, wide intervals)". Source: E3 table. | Question → hypothesis (verify sends k+1 queries; Triton's path for that case under-uses the GPU) → prediction (FlashInfer ≤ 1.0) → held. Use 16k × 16 as the headline because its intervals are tight. Say why Triton: we pinned it in Eval 1 (and kept it in Eval 2) because vLLM silently switched backends between FP16 and FP8 KV and FlashInfer then failed with FP8. So this is "the backend we pinned", not "stock vLLM"; vLLM's unpinned default on this card was never measured. | 65 | R, C |
| 9 | **Mechanism: where the GPU time went.** | Three stacked 100% bars of kernel time at 32k × 4: Triton no speculation (GEMM 52, attention 41), Triton + draft (attention 90.5, GEMM 8), FlashInfer + draft (GEMM 59.5, attention 8). Side panel, two rows from Nsight Compute: decode GEMMs 76–86% of peak DRAM bandwidth and 4–25% SM; prefill GEMMs 15% DRAM and 87% SM. Source: Profiling section. | "Busy 100% at half power" in Eval 1 now has a cause. The side panel is the direct measurement Eval 1 lacked: decode is memory-bound, prefill is compute-bound. | 55 | R |
| 10 | **Trade-offs: the levers stack, and the plane shows the price.** | The plane from slide 3, now filled. Edit workload: none, clock 1800, clock 1545, draft2, ngram4, ngram8, ngram4 + 1545 (0.304× at 1.95× speed), draft2 + 1545 (0.474×). Long context, hollow markers: FP8 (0.81× at 1.24× speed), draft + FP8 + 1545 MHz (0.50× at 1.2× speed, n = 2). Source: E2, E4, E3b tables. | Clock × n-gram is multiplicative within 2%. Clock × draft is 7–9% better than multiplicative: draft steps are launch-latency-bound and do not care about the clock. One missed stacking prediction, at n = 2. | 60 | C |
| 11 | **What remains to be established.** | Three-column table: *Established* (speculation saves energy on edits without changing tests; kernel explains the long-context penalty; FP8 follows bytes) / *Suggestive* (boundary layers carry FP8's error: perplexity at 32k only; shared-repo-context edits: n = 1) / *Open* (host CPU energy; a workload where edits are diffs, not rewrites; calibrated FP8; no FlashInfer baseline profile; one GPU; predicting acceptance). | Answer the rubric question in its own words. End on one line for Eval 3: "a policy that picks the lever combination per request type, plus a fix for the Triton verify path", compared against stock vLLM. No architecture on this slide. | 55 | P, I |
| 12 | **Takeaway.** | The filled plane, small, with three sentences (the three findings). | One breath. Stop. | 20 | P |

Total: 600 s. Rehearse to 9:30; slides 6 and 9 are the ones to cut short if late.

## 3. Appendix and backup slides

| ID | Slide | Content |
|---|---|---|
| A1 | Energy measurement | NVML total-energy counter, 20 ms power samples, 45 s warm-up, fresh engine per unit, shuffled order, paired ratios per repeat. GPU only: host CPU excluded. |
| A2 | Pre-registration and errata | The six errata in short form: checksummed before the run, committed after; six E3 units existed at the addendum; thresholds that moved (≥ 2× → ≥ 1.5×, measured 1.83×); 0.55 was a conservative choice; the model uses measured acceptance; "lossless 0.97" equals batch noise. |
| A3 | Scorecard | Full 23-row table with a "two-sided or bound" column. |
| A4 | Full E2 table | Both batches, with power, speed, acceptance, accepted length. |
| A5 | Energy model derivation | Eval 1 calibration: one draft-and-verify step = 2.32 plain steps of time; draft step 0.66× the time and 0.59× the power of a target step → step cost 1.77 (k=2), 2.55 (k=4), 1.07 (n-gram). Implied by Eval 2: 1.77, 2.83, 1.15, 1.19. |
| A6 | Bytes model | 291 pJ/byte, R² 0.990, n = 54 (`a5_bytes_model.json`, `figures/eval2/a5_bytes_model.png`); long-context FP8 predicted vs measured. |
| A7 | Cap vs clock, peak power | `a2_cap_vs_clock.png`, `a3_peak_power.png`, `a4_oversub.png`: caps do not touch decode; 1800 MHz gives 0.85× energy at 0.93× speed; 2.0–3.4× tokens per power budget, an upper bound for decode-only traffic. |
| A8 | Profiling detail | Full Nsight Compute table by kernel class; the three Nsight Systems splits. |
| A9 | FP8 quality | Coder-3B, perplexity on wikitext-2 and on CPython code windows (2k, 8k, 32k). This is not a replication of Eval 1's ×1.24, which used Qwen2.5-3B on book text; the match is a coincidence of two different setups. Perplexity ×1.035 to ×1.240; boundary layers in FP16: ×1.007 at 32k; share recovered 0.82, 0.68, 0.83, 0.97 across the four tests. Batch-16 flips: 11–12 lost, 2 gained; with n-gram 13–14 lost, 2 gained. |
| A10 | Shared repo context (E2b) | n = 1: n-gram 0.36×, draft 0.63×, cache hit 0.98, pass 14/31 in all three. |
| A11 | Threats to validity | Best-case workload; GPU-only energy; ± is repeat noise; cells with n = 1–2; one GPU; unmodified vLLM; uncalibrated FP8. Answers in section 4. |
| A12–A13 | Literature comparison | The table below. |

### Comparison with the literature

Every entry was located and read (abstract page or full text) on 2026-11-17. Author lists are shortened; venue is given only where the source states it.

| # | Our finding | Published work | Their claim | Verdict |
|---|---|---|---|---|
| 1 | Locked 1800 MHz: decode power −20%, speed −6.6% (`a2_cap_vs_clock.json`). | Patel, Choukse, Zhang, Goiri et al. "POLCA: Power Oversubscription in LLM Cloud Providers", arXiv:2308.12908; published as "Characterizing Power Management Opportunities for LLMs in the Cloud", ASPLOS 2024. https://arxiv.org/abs/2308.12908 | Frequency scaling: "significant power (up to 20%) can be reclaimed for minimal performance loss (maximum up to 7%)". | **Consistent**: our point lies inside their "up to 20% power, at most 7% loss" range, on a different GPU. |
| 2 | Power caps down to 300 W leave decode energy and speed unchanged (1.00–1.03); prefill slows to 0.67×. | Patel, Choukse, Zhang, Shah et al. "Splitwise: Efficient Generative LLM Inference Using Phase Splitting", ISCA 2024, arXiv:2311.18677. https://arxiv.org/abs/2311.18677 | The token phase "incurs almost no latency impact when power capping by over 50% (i.e., 700 to 350W)"; the prompt phase "is highly sensitive to the power cap". | **Consistent.** We add the energy view and the reason: decode never reaches the cap. |
| 3 | Decode is memory-bound (76–86% of DRAM bandwidth, ≤ 25% SM); prefill the reverse. | Fernandez, Na, Tiwari, Bisk, Luccioni, Strubell. "Energy Considerations of Large Language Model Inference and Efficiency Optimizations", arXiv:2504.17674, 2025 (venue UNVERIFIED). https://arxiv.org/abs/2504.17674 | Prefill "is typically compute-bound"; decoding "is typically memory-bound and leads to GPU under-utilization"; "Decoding is more energy intensive per token than prefill." | **Consistent.** They state it; we measure it per kernel with hardware counters. |
| 4 | Draft-model speculation saves 34–41% on edits; savings shrink at batch 16. | Same paper. | Speculative decoding reduces energy by up to 29.14% at small batch and needs "25.65% more energy" at batch 128. | **Consistent** in direction. Our saving is larger, likely because acceptance on code edits is high (0.97). Not directly comparable (Llama-3.1-8B, A6000/A100). |
| 5 | Speed-up and energy saving are different numbers: draft k=4 is slower than k=2 but uses no more energy; Triton speculation is slower *and* costlier. | Dutta, Koley, Poddar et al. "Benchmarking the Energy Savings with Speculative Decoding Strategies", Findings of EACL 2026, arXiv:2602.09113. https://arxiv.org/abs/2602.09113 | Energy saving "varies more or less linearly with walltime speedup" but with model-dependent slope; cases with speed-up 1.07× and energy saving 0.93×; largest savings on HumanEval (code), up to 2.5×. | **Consistent, extended**: we give the slope a cause (draft and verify steps draw different power) and add a correctness check. Their total includes CPU and RAM (CodeCarbon); ours is GPU only. |
| 6 | Prompt lookup gives 2.4–3.2× speed on edits, same test outcomes. | Yang, Ge, Wang et al. "Inference with Reference: Lossless Acceleration of Large Language Models", arXiv:2304.04487, 2023. https://arxiv.org/abs/2304.04487 | Copying spans from a reference gives "over 2x" speed-up with output identical to greedy decoding. | **Consistent.** We add energy: 0.27–0.36×. |
| 7 | CanItEdit whole-file rewrite is a best case for copying. | Wang, Zhang, Liu et al. "Reuse or Generate? Accelerating Code Editing via Edit-Oriented Speculative Decoding" (EfficientEdit), arXiv:2506.02780, 2025. https://arxiv.org/abs/2506.02780 | Up to 10.38× speed-up on CanItEdit by reusing original code as drafts. | **Consistent; shows headroom.** vLLM's stock n-gram proposer reaches 3.2×; an edit-aware proposer is a candidate for Eval 3. No energy reported there. Benchmark: Cassano et al., "Can It Edit?", arXiv:2312.12450. |
| 8 | Under speculation, Triton attention takes 90% of GPU time at 32k; FlashInfer 8%. | Ringlein, van Lunteren, Parnell et al. (IBM Research, AMD, Red Hat). "Enabling vLLM V1 on AMD GPUs With Triton", PyTorch blog, 2025 (engineering blog, not peer reviewed). https://pytorch.org/blog/enabling-vllm-v1-on-amd-gpus-with-triton/ | Names "query length ~ 3 tokens" as the speculative-decoding case; the context-split (3D) kernel is used when there is too little parallelism, chosen by "a simple heuristic". | **Consistent with our hypothesis**, not proof: we have not confirmed which path vLLM 0.32 took. Reading the installed `triton_unified_attention.py` is a short Eval 3 task. |
| 9 | FlashInfer handles the k+1-query verify pass without penalty. | Ye, Chen, Lai et al. "FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving", MLSys 2025, arXiv:2501.01005. https://arxiv.org/abs/2501.01005 | "28-30% latency reduction for long-context inference"; load-balanced scheduling "aims to minimize SM idle time". | **Extends / not comparable.** Their Triton baseline is SGLang with Triton 3.0, and they do not test verification. Without speculation our two backends use the same energy (1.00). |
| 10 | Default-scale FP8 KV: perplexity ×1.24 at 32k, 7 fewer passing edits. | Li, Xing, Li et al. "KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization…", arXiv:2502.04420, 2025 (venue UNVERIFIED). https://arxiv.org/abs/2502.04420 | 8-bit KV "can achieve lossless compression in most practical applications"; Qwen2.5-7B is "sensitive even to int4 key cache quantization". | **Differs, with a likely reason**: we use vLLM's default, uncalibrated FP8 scales on a 3B model at 32k. Supports testing calibrated scales before blaming FP8. |
| 11 | Keeping layers 0, 1, 34, 35 in FP16 recovers 97% of the perplexity excess at 32k. | Same paper. | Layer sensitivity is uneven and stable across prompts; for Llama-3.1-8B the sensitive group is "[8∼11, 14∼17, 20, 30]". | **Agrees** that sensitivity is concentrated in a few layers; **differs** on which (their mid-stack vs our boundary layers; different model and quantiser). Our layer choice was a hypothesis, not a search. |
| 12 | FP8 KV energy follows bytes moved: 0.72–0.79× at long context. | Liu, Yuan, Jin et al. "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache", ICML 2024, arXiv:2402.02750. https://arxiv.org/abs/2402.02750 | 2.6× less peak memory; 2.35–3.47× throughput through larger batches. | **Not comparable, complementary**: memory and throughput, not energy. Our bytes model says what lower bit-widths would save in joules. |
| 13 | A power cap does not reduce decode energy on our card. | Samsi, Zhao, McDonald et al. "From Words to Watts: Benchmarking the Energy Costs of Large Language Model Inference", arXiv:2310.03003, 2023 (venue UNVERIFIED). https://arxiv.org/abs/2310.03003 | A100, LLaMA-65B, batch 64: cap 250 → 175 W cuts energy 23.21% for 6.7% more time. | **Apparent contradiction, likely explained**: a cap only acts if it is below what decode draws. Ours (300 W against a 286 W decode) never binds; theirs evidently does at batch 64. |
| 14 | Eval 3 controller idea. | Liu et al., "TurboSpec: Closed-loop Speculation Control System for Optimizing LLM Serving Goodput", arXiv:2406.14066. Stojkovic, Zhang, Goiri, Torrellas, Choukse, "DynamoLLM", HPCA 2025, arXiv:2408.00741 (53% energy saving at service level). | TurboSpec tunes speculation length for goodput in vLLM; DynamoLLM tunes instances, parallelism and GPU frequency for energy. | **Prior art to position against**: neither chooses speculation method, KV precision and clock jointly for energy per request. |

**Second check (2026-11-17, full PDF text, not abstracts):** rows 1, 2 and 5 confirmed word for word.
- **POLCA:** "significant power (up to 20%) can be reclaimed for minimal performance loss (maximum up to 7%)", covering both power capping and frequency scaling.
- **Splitwise:** the token phase "incurs almost no latency impact when power capping"; "The prompt phase is highly sensitive to the power cap".
- **Dutta et al.:** "energy saving factor varies more or less linearly with walltime speedup factor, with the slope varying with the target model chosen"; "highest energy saving of 2.5× … on HumanEval with Vicuna-13B" (EAGLE); energy measured with CodeCarbon, which includes a RAM estimate. They also report Llama-70B *using more* energy with speculation in some setups, which is worth citing next to our Triton backfire.

UNVERIFIED, so not used: EAGLE and Medusa acceptance figures; per-token numbers from the ML.ENERGY Benchmark (arXiv:2505.06371) and from Wilkins et al. (arXiv:2407.04014), where only the abstracts were confirmed.

## 4. Q&A preparation

| # | Question | Answer |
|---|---|---|
| 1 | "20 of 23 held" — weren't your predictions too easy? | Yes for 14 of them: one-sided bounds. The timestamps are self-attested (errata 2). The 9 two-sided tests are the real ones: 7 held (model swap 0.999; FP8 at long context off by 0.005 and 0.024) and 2 missed (FP8 at batch 16 short context; one stacking cell). The long-context FP8 and boundary-layer predictions (0.97 vs null 0.11) were added mid-run, after six E3 units existed, using Eval 1 data only. |
| 2 | Your energy model uses the measured acceptance. What does it predict? | Given acceptance, the energy. It does not predict acceptance (errata 5). Its test is whether a step cost calibrated on chat in Eval 1 transfers to code: exact for draft k=2, 7–11% low for wider verification. Predicting acceptance from prompt–output overlap is Eval 3 work. |
| 3 | Isn't whole-file rewrite the best possible case for n-gram? | Yes, and we say so on the slide. On chat, acceptance was 3% and n-gram cost energy. The 16k shared-context run (n = 1) still gave 0.36×. A diff-style output format is the missing test. |
| 4 | The n-gram proposer runs on the CPU and NVML does not see it. | Correct, and we have not measured it. The GPU saves 396 J per edit and the lookup run is shorter, so by our estimate a CPU core at tens of watts cannot close the gap. RAPL measurement is on the Eval 3 list. |
| 5 | What are your ± values? | Repeat-to-repeat spread of one deterministic workload: measurement noise, not workload variability. Pass-rate replicas are identical, so we use a paired sign test over problems and never pool repeats. |
| 6 | You changed the Triton threshold from 2× to 1.5×. | Yes (errata 3). Measured 1.83 ± 0.82 at 32k × 4, n = 2: it misses the original threshold. That is why the slide leads with 16k × 16 (1.15 ± 0.07 vs 0.75 ± 0.05). |
| 7 | Without speculation Triton spends 41% of time in attention, yet FlashInfer's baseline uses the same energy. Explain. | We cannot yet: we did not profile FlashInfer without speculation. The claim we make is narrower: the *speculation penalty* is in the attention kernel. This is on the "open" list. |
| 8 | Did you write any kernel or change vLLM? | No. The contribution so far is measurement, models and a diagnosis. The Eval 3 proposed implementation is a serving policy built on these, plus a look at the Triton path selection. |
| 9 | Is FP8 KV simply broken, or uncalibrated? | Unknown. vLLM 0.32 removed on-the-fly scale calculation, so we tested default scales only. KVTuner reports 8-bit as near lossless in most cases, so calibration is the first thing to try. The boundary-layer result is perplexity only, strongest at 32k (0.68–0.83 elsewhere); pass rate untested. |
| 10 | One GPU, one model size. Does it generalise? | In Eval 1 the clock optimum reproduced on a second Blackwell card, and FP8's null result at short context on every GPU tested. Eval 2 results are one card, one 3B model. The models are stated in bytes and steps, so they make predictions for other sizes; we have not tested them. |

## 5. Bridge to Eval 3

### Headroom check first (done offline, from existing tables)

Before building a policy, we checked whether choosing levers per request type can beat the best single fixed setup. Three request types; J/token relative to stock (no speculation, FP16, default clock), FP16 KV only, so quality is preserved.

| Request type | Best measured per-type choice | n-gram k=4 + 1545 MHz, fixed for all | draft k=2 + 1545 MHz, fixed for all |
|---|---|---|---|
| Short code edit, batch 1 | 0.304 (n-gram + 1545, measured) | 0.304 | 0.474 (measured) |
| Chat, batch 1 | ≈ 0.67 (draft 0.80 × clock 0.84, estimated) | ≈ 0.80 (0.95 × 0.84) | ≈ 0.67 |
| Chat, batch 16 | ≈ 0.79 (draft 0.95 × 0.83) | **≈ 1.12** (n-gram costs 1.35× on chat at batch 16) | ≈ 0.79 |
| Long-context edit, FlashInfer | ≈ 0.64 (draft 0.78 × 0.82; 0.50 with plain FP8, quality untested) | ≈ 0.68 | ≈ 0.64 |

**Result.** The answer depends on the traffic mix (shares of tokens: edits / chat batch 1 / chat batch 16 / long context):

| Mix | Per-type oracle | Fixed n-gram + 1545 | Fixed draft + 1545 | Oracle gain over best fixed |
|---|---|---|---|---|
| Edit-heavy 70 / 10 / 10 / 10 | 0.42 | 0.47 | 0.54 | 11% |
| Coding assistant 50 / 15 / 15 / 20 | 0.50 | 0.58 | 0.58 | 13% |
| Even 25 / 25 / 25 / 25 | 0.60 | 0.73 | 0.64 | 7% |

The oracle beats the best fixed setup by 7–13%, and **which fixed setup is best flips with the mix**: n-gram wins when edits dominate, draft when chat does. A fixed choice is therefore a bet on the traffic. Choosing per request type also **avoids backfires**: n-gram on low-overlap chat at batch 16 (≈ 1.12×) and speculation on Triton at long context (1.15–1.83×). Most cells are estimated by multiplying measured ratios; only the edit and long-context FP8 rows are fully measured.

### Proposed implementation, Option A: a lever-selection policy ("joule governor")

**Baseline:** stock vLLM. **Proposed:** a thin layer in front of unmodified vLLM that picks a lever combination per request type to minimise predicted J/token, under a latency bound and a quality rule. **Claim to defend:** "never worse than stock, avoids every measured backfire, within X% of the oracle", at **equal total load**.

| Part | Design | Feasibility |
|---|---|---|
| Predictor | J ratio = step cost(method, clock) ÷ expected accepted length × bytes factor(KV bytes ÷ weight bytes = batch × context × 36.9 KB ÷ 6.17 GB). **Batch is an input**, because routing splits traffic and shrinks each engine's batch. Expected accepted length comes from prompt–output overlap, updated from vLLM's acceptance counters. | High. The constants exist in `spec_energy_model.json` and `a5_bytes_model.json`. |
| Actuator, v1 | **One active engine profile per time window.** Every constant was measured with the engine alone on the GPU, and decode already uses 76–86% of DRAM bandwidth, so concurrent engines would invalidate them. Profiles are restarted or swapped between windows; the clock is set per window. | High. Simple, and energy is attributed cleanly per window. |
| Actuator, stretch | Co-located profiles routed concurrently. Needs its own interference measurement first. | Medium–low. |
| Closed loop | If measured accepted length falls below break-even (≤ step cost), that request type falls back to plain decoding. | High; this is the model's inequality. |
| Rules | Never speculation on Triton at long context. FP8 only where KV bytes ÷ weight bytes is large (threshold derived from the bytes model, not a fixed token count). The FP16-boundary-layer FP8 variant is **not allowed** until its pass rate and energy are measured (only perplexity exists). | – |

**Not yet measured, and needed:** FlashInfer with n-gram on short edits (E2 and E4 ran on Triton); how long a clock change takes to apply; energy of profile switching.

Positioning: TurboSpec (arXiv:2406.14066) adapts speculation length; DynamoLLM (arXiv:2408.00741) adapts instances, parallelism and GPU frequency. To our knowledge neither chooses speculation method, KV precision and clock jointly per request type. Check both papers' scope before saying this on the poster.

### Proposed implementation, Option B: fix the Triton verify path (kernel work)

With speculation at 32k, Triton's attention kernel takes 90% of GPU time, against 8% for FlashInfer. A Triton attention variant, or the right path choice, for short multi-token verify queries is a real kernel contribution and fits a course on programming AI accelerators. **Baseline:** stock Triton backend. **Proposed:** our kernel or path selection. **Metric:** J/token and kernel time at 16k–32k with speculation, against both stock Triton and FlashInfer. **Risk:** higher, because it touches vLLM internals. **The obvious objection:** FlashInfer already gives 0.72×, so why not just switch backend? B is worth doing only if the 1-day read of the installed `triton_unified_attention.py` and upstream vLLM answers three questions favourably: (1) which backend vLLM picks by default on this GPU (if FlashInfer, the Triton problem matters only to people who pin Triton, as we did); (2) which code path the verify step takes in 0.32; (3) whether upstream main has already changed that path (if so, B collapses into "upgrade vLLM").

**Decision:** made after that 1-day read, not before. B is closer to the course topic and has a large measured gap, but it may already be solved upstream or matter only for a pinned backend. A is safer, and its gain over a fixed setup is 7–13% plus backfire avoidance.

### Experiments for completeness

| # | Experiment | Closes |
|---|---|---|
| 1 | Option B: patched Triton verify path vs stock Triton vs FlashInfer, 16k–32k with speculation, n ≥ 3. Option A: policy vs best fixed setup vs oracle on a mixed trace at equal total load, n ≥ 3 | "baseline vs proposed" |
| 2 | Host CPU energy (RAPL) for n-gram and draft | NVML-only limitation |
| 3 | Diff-style edits and chat on the same model, with a per-problem plot of prompt–output overlap vs acceptance | best-case workload; makes acceptance predictable |
| 4 | FP8 with boundary layers in FP16, and calibrated scales if obtainable: pass rate and energy at long context | quality bill of FP8 |
| 5 | Re-run thin cells to n ≥ 3 (E3 32k × 4, E3b, E2b), profile FlashInfer without speculation, one second model size | n = 1–2 cells, profiling hole, generality |

### Live demo (under 5 minutes)

A terminal dashboard on one GPU session: left pane, a live watts trace and a joule counter; right pane, the same 10 CanItEdit edits run twice, stock then policy. Each run ends with three numbers: joules per edit, seconds, tests passed. Finish by placing the two runs as dots on the power–speed plane. Pre-load both engines; total about 90 s of GPU time. Fallback if the session fails: a recorded run replayed from `traces/` through the same dashboard, stated as a replay.

### Poster sketch (landscape, three columns)

| Left | Centre | Right |
|---|---|---|
| Question and the ratio (watts ÷ speed). Two models in boxes. Setup in five lines. | **The power–speed plane, large**, all configurations, policy and oracle marked. Under it: J per edit bars and the paired-flip chart. | Mechanism (kernel-time bars, counters). Policy diagram and result. Limits and what we would do next. QR code to the repo. |

### Ownership and commit history for the viva

Three owners, by subsystem, each with code, an experiment and a figure they can explain line by line.

| Member | Owns | Must be able to explain |
|---|---|---|
| Member A | Measurement harness and policy actuator (`run.py`, `probe.py`, NVML sampling, clock control, engine routing) | how energy is integrated, why units are paired and shuffled, how a clock lock differs from a cap |
| Member B | Workloads, quality and the predictor (`workload_code.py`, `passrate.py`, acceptance features, RAPL) | CanItEdit scoring, the sign test, the step-cost model and its 7–11% error |
| Member C | Profiling and analysis (`analyze_eval2.py`, Nsight captures, bytes model, figures, attention-path investigation) | reading the Nsight tables, why decode is memory-bound, the Triton vs FlashInfer evidence |

Practice from now on: each member commits their own work from their own account, in small commits with the experiment ID in the message; one short `docs/CONTRIBUTIONS.md` maps files and figures to owners; each member re-derives one headline number from raw files as a rehearsal. Do not rewrite or backdate existing history; if earlier work was shared, say so in the contributions file.

## 6. Low-cost ideas that make it memorable

| Idea | What it is | Effort | Risk |
|---|---|---|---|
| Energy ledger | One waterfall for a single edit: 544 J → speculation → clock → what is left, each bar tagged with the term it changes | 1 h | Low. Use E4 numbers only (n = 3). |
| Kettle counterfactual | Boiling a litre of water takes about 0.1 kWh: that is about 660 baseline edits or about 2,400 with prompt lookup | 15 min | Low; say "GPU energy only". |
| Break-even card | One line the examiners can keep: "speculation pays when tokens accepted per step exceed the step cost: 1.07 for lookup, 1.77 for a k=2 draft" | 15 min | Low. Constants are for this GPU and model pair. |
| Calculator | A small script or sheet: enter context, batch, acceptance, clock → predicted J/token and the measured value if we have one | 3 h | Medium: invites questions outside the tested range; grey those cells out. |
| Live joule meter | The demo dashboard above | 1 day | Medium: session start-up; keep the replay fallback. |
| "Predicted, then measured" strip | The 9 two-sided predictions as pairs of ticks on one line, the two misses in red | 1 h | Low; showing misses helps credibility. |
| Prediction for the audience | Before slide 8, ask: "at 16k context, does a draft model save or cost energy?" Then show both backends | 0 | Low; costs 10 s. |
