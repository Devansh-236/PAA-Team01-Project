# Team01 — Evaluation 1 speaker notes

Deck: `Team01_Evaluation1.pdf` (10 slides). Target length is about 10–11 minutes, at roughly 1 minute per slide; spend a little longer on slides 4–8.

**Thread to carry through the whole talk:** we lower the **joules per output token** of LLM decode. In POLCA's terms, every watt that decode stops drawing is provisioned power that can be oversubscribed. Lower J/token at the same throughput means more tokens, or more servers, under the same power budget.

Each slide has three parts:
- **Script:** what to say.
- **Key numbers:** the figures to say out loud.
- **If asked:** backup answers for Q&A.

---

## Slide 1 — Cutting Joules per Token in LLM Decode

**Script.**
We're Team 01: Devansh, Aryan and Paarth. Our project is about one number, joules per generated token, for LLM inference running in vLLM on NVIDIA GPUs.

Why that number? LLM inference fleets are limited by power. Energy per token is what a datacenter pays for, and power is what limits how many servers fit in a building. Our benchmark is POLCA, from ASPLOS 2024. It showed that inference GPUs rarely draw their provisioned power, so operators can oversubscribe power and fit about 30% more servers.

Our angle: if we cut the energy and power of decode, we cut joules per token directly, and we also widen the headroom POLCA oversubscribes into.

So far we have characterized the energy levers on general chat prompts, across four GPUs. The next stage is code-editing workloads, which is what coding assistants actually run. The setup is Qwen2.5-3B-Instruct in FP16, on vLLM 0.31 and 0.32.

**If asked:**
- **Why a 3B model?** It fits all four GPUs, including the 15 GB T4. It also leaves a lot of KV-cache headroom on the 96 GB card: 2.2 million tokens in FP16 and 4.5 million in FP8. That headroom is what we need for the long-context experiments.

---

## Slide 2 — Prefill Is Compute-Bound, Decode Is Memory-Bound

**Script.**
Every request runs two phases with opposite bottlenecks.

**Prefill** processes the whole prompt in one pass. Our 16 prompts of 2,048 tokens share every weight read, so arithmetic intensity is huge, around 32,000 FLOPs per byte. Nsight Compute shows the GEMMs taking 91% of the time at 87% of peak SM throughput, while using only 12–17% of DRAM bandwidth. Prefill is compute-bound, and it sits at the 600 W power cap.

**Decode** produces one token per request per pass. Every step re-reads all 6.17 GB of weights plus the KV cache, which is about 1 FLOP per byte at batch 1. The GPU streams memory at 66–74% of peak while the compute units mostly wait. It draws only about 286 W of a 600 W budget.

Per token, decode costs **1.5 J against 0.012 J for prefill, about 127× more**. So decode is where the joules go, and decode is what we optimize.

Our metric is joules per output token. Its guardrails are time per token, quality (perplexity and output match), and speculation acceptance. What's new is measuring FP8 KV cache, speculative decoding and GPU clock/power control together, against the POLCA asymmetry, on four GPUs.

**Key numbers:** 6.17 GB of weights · 1.505 vs 0.0118 J/token · 286 of 600 W.

**If asked:**
- **Why ~1 FLOP/byte?** Each FP16 parameter is 2 bytes and costs 2 FLOPs (a multiply and an add) per token.
- **Is decode the dominant cost in practice?** Yes. A response is hundreds of decode steps against one prefill pass. Fernandez et al. (2025) report the same thing.

---

## Slide 3 — Our Benchmark: the POLCA Prefill/Decode Power Asymmetry

**Script.**
POLCA makes three points:
1. **Observation:** inference GPUs rarely draw their provisioned power, and prefill draws far more than decode.
2. **Policy:** use that headroom to oversubscribe, and put about 30% more servers under the same power budget.
3. **Safety net:** when peaks line up, throttle with power caps and frequency locking.

We turn this into one benchmark metric, **asymmetry = prefill power ÷ decode power**. Any optimization that changes decode power changes POLCA's headroom, and that's the link between our energy work and oversubscription.

Our reference system is plain vLLM with Qwen2.5-3B in FP16, no speculation, at the stock power cap. We measure prefill and decode as separate phases, as POLCA does.

The testbed has four GPUs, from a 70 W T4 up to the 600 W RTX PRO 6000. We pin the Triton attention backend so FP16 and FP8 run the same kernels. Power is sampled through NVML every 20 ms and cross-checked against the hardware energy counter. Every result has 5 repeats, paired ratios and 95% confidence intervals.

**If asked:**
- **Why pin Triton attention?** By default vLLM switches attention backends when you turn on FP8 KV. Without pinning, we'd be comparing different kernels, not different KV precisions. Our early L40S number of −5.5% for FP8 had exactly that confound.
- **Why trust the energy counter?** The sensor updates every ~0.1 s. Our 20 ms sampling and 30–60 s steady-state windows average over that. We also check that a locked cap reads back exactly, e.g. 399.9 W at a 400 W cap.

---

## Slide 4 — Baseline Reproduces the Asymmetry: 2.10× at 600 W

**Script.**
This chart is our baseline on all four GPUs.

On the **RTX PRO 6000 at 600 W**, prefill sits at the cap, about 600 W, while decode at batch 1 draws 286 W. The ratio is **2.10 ± 0.07**, which reproduces POLCA's asymmetry.

On the smaller GPUs the ratio collapses: 0.96 on the T4, 1.00 on the RTX PRO 5000 and 1.22 on the L40S. The reason shows on this slide: **prefill always sits at the cap, and decode always lands near 285–300 W**. On a 300 W card both phases hit the ceiling and the gap disappears. When we cap the 600 W card to 300 W, the ratio drops to 1.05. So the asymmetry is set by the cap, not by the chip.

On the right, the profiler confirms the mechanism. Prefill GEMMs saturate the SMs and barely touch memory. Decode at batch 1 runs at 66–74% of peak memory bandwidth on all three cards.

Two more details:
- **Static floor:** 87 W of decode's 286 W is the loaded-but-idle engine. Counting only dynamic power, the ratio is 2.58×.
- **Batching is the cheapest lever:** going from batch 1 to batch 16 leaves power flat but cuts J/token 15×.

For oversubscription, this is the headroom. Decode, which is most of the time, uses under half of the provisioned 600 W.

**Key numbers:** 2.10 ± 0.07 · 0.96 / 1.00 / 1.22 / 1.05 · 87 W floor → 2.58× dynamic · 1.505 → 0.101 J/token.

**If asked:**
- **Slide 5 says 2.14 at 600 W, this says 2.10. Why?** They come from different runs. 2.10 is the 5-repeat baseline with 60 s phases. 2.14 is the 600 W reference inside the cap/clock sweep, with 3 repeats and 30 s phases. The two agree within their confidence intervals.
- **Nsight Compute only covers prefill?** Yes, the counters were captured on prefill kernels. The decode attribution comes from measured bandwidth: bytes moved per token ÷ time per token.

---

## Slide 5 — The Cap Is the Gap: Power Capping Pushes the Ratio Toward 1

**Script.**
We tested the cap explanation directly on the RTX PRO 6000. We swept the power cap from 600 down to 300 W and locked the SM clock at four settings, with three repeats each.

The ratio follows a simple model: **ratio ≈ cap ÷ 286 W**. Prefill always runs at the cap, and decode only ever needs about 286 W. Lowering the cap closes the gap, from 2.14 down to 1.05. The dashed prediction and the measured line lie on top of each other.

For energy, this shows two things.
- **Caps only save prefill energy.** At 300 W, prefill uses 0.75× the joules per token but runs 33% slower. Decode never reaches the cap, so its energy and speed don't move: 1.00 to 1.03.
- **For oversubscription, this is good news.** POLCA's safety net is power capping, and capping costs decode-heavy traffic essentially nothing. Only prefill gets slower when the cap kicks in.

Locked clocks are different: they act on both phases. At 1545 MHz, decode energy drops to 0.84× at batch 1 and 0.82× at batch 16. The ratio only narrows to about 1.7, because prefill gets slower too.

**Key numbers:** 2.14 → 1.77 → 1.43 → 1.05 · prefill 0.75× J at 0.67× speed · decode unchanged under caps · 0.84× at 1545 MHz.

**If asked:**
- **Why doesn't a cap help decode?** Decode at full clock draws about 280 W. Any cap above that is never reached, and even at 300 W decode clocks drop only slightly.

---

## Slide 6 — Clock Locking: Energy per Token Is U-Shaped in SM Clock

**Script.**
Locked clocks are the lever that actually reduces decode energy, and the curve is U-shaped.

To see why, split J/token into two parts: static floor power and dynamic power, each multiplied by time per token.
- **Lowering the clock lowers voltage,** so dynamic energy falls, from 1.01 J at the default to 0.85 J at 1545 MHz. Below that it flattens.
- **Each decode step also gets slower.** About half of a decode step scales with SM clock, so time per token keeps rising: 5.2 ms at the default, 7.5 ms at 1297 MHz.
- **The static floor is paid for every extra millisecond.** Floor energy falls to 0.37 J at 1800 MHz and then climbs back up. Past 1545 MHz, the total turns back up.

So the **optimum is 1545–1800 MHz: 0.84× energy at 0.82× speed** on this card. We found the same optimum independently on the RTX PRO 5000, where it gave 0.77×.

For oversubscription this matters even more than the energy. At 1545 MHz, decode power falls **from 280 W to 193 W, about 31% less** per GPU. That's provisioned power freed for more servers, at an 18% latency cost. 1800 MHz is the gentler point: 0.85× energy for only a 7% slowdown.

**Key numbers:** 1.468 → 1.235 J/token · 280 → 193 W · 5.24 → 6.39 ms · same optimum on two Blackwell cards.

**If asked:**
- **Why not just use the lowest clock?** Below about 1545 MHz the slowdown costs more static energy than the dynamic savings, so J/token rises again: 1.264 at 1297 MHz.
- **How was the floor measured?** It's the power drawn with the engine loaded but idle, at the same clock setting. *(Teammate who built this chart: confirm how the floor was measured before the talk.)*
- **Why did slide 2 say 1.505 J and this says 1.468 J?** Same answer as slide 4: these are different runs, and the numbers agree within about 2.5%.

---

## Slide 7 — FP8 KV Cache: Saves Energy Only When the Context Is Long

**Script.**
The first software lever is an FP8 KV cache. Each decode step reads 6.17 GB of weights plus batch × context × 36 KB of KV cache. FP8 halves only the KV part. Energy tracks bytes moved, at about 290 pJ per byte with R² of 0.99. So the saving depends on how big the KV traffic is compared with the weights.

The chart shows exactly that:
- At **2k context and batch 1**, KV is 1% of the traffic and FP8 does nothing (1.00). That holds on every GPU we tested.
- As context and batch grow, the KV share rises to 6× the weights. At **32k × 32, FP8 reaches 0.63× J/token and 1.51× speed**.
- Our bytes-moved model predicts these ratios to within 0.06.

FP8 saves time, not power: power barely moves, from 395 to 374 W, and the step simply finishes sooner. That still means more tokens per joule. It also **doubles KV capacity** to 4.5 million tokens, so 96 requests of 32k tokens finish in fewer waves, at 0.87× energy per output token.

The cost is quality. Perplexity rises ×1.07 on short text and ×1.24 at 32k with vLLM's default, uncalibrated FP8 scales. Calibrating those scales is on our list.

**Key numbers:** 1.00 at 2k × 1 → 0.63 at 32k × 32 · capacity 2.0× · 0.87× J end to end · PPL ×1.07 / ×1.24.

**If asked:**
- **Why is this relevant to coding assistants?** Code editing sends long repository context, which is exactly the KV-dominated regime where FP8 pays off.
- **Where does 36 KB per token come from?** 36 layers × 2 KV heads × 128 head dim × K and V × 2 bytes ≈ 36.9 KB.

---

## Slide 8 — Speculative Decoding: We Predicted the Gap Would Close. It Widened.

**Script.**
The second lever is speculative decoding, and here our hypothesis was wrong.

We expected that verifying k draft tokens in one pass would make decode "prefill-like", raising decode power and partly collapsing the asymmetry. What we measured with a 0.5B draft model at batch 1:
- power **0.76×**, speed 0.95×, so **J/token 0.80×**;
- the GPU is busy only 68% of the time;
- the gap *widened*, from 2.11 to 2.80. The L40S showed the same, 1.15 to 1.92.

Why we were wrong: verification is still memory-bound. A verify pass processes k + 1 = 3 tokens, not 32,000, so it's still about 3 FLOPs per byte, and it still streams all the weights at decode-level power. The draft passes and the accept/reject bookkeeping also leave the GPU idle about a third of the time, which pulls average power down. Decode gets cheaper and lower-power, not prefill-like.

Speculation only pays at small batch. At batch 16 the draft model is neutral, and n-gram is 1.35× worse because its acceptance on chat prompts is only 3%. At long context, both are 4× slower: the GPU is 100% busy at half power. That points to an under-parallelized Triton verify-attention kernel, which we'll test against FlashInfer.

For oversubscription, a wider gap means decode leaves even more provisioned headroom. The saving agrees with prior work: 20–31% for us against up to 29% in Fernandez 2025. And as Dutta 2026 notes, a speed-up isn't the same thing as an energy saving.

**Key numbers:** 0.76× power · 0.80× J/token · 68% busy · 2.11 → 2.80 · 4× slower at 32k.

**If asked:**
- **Is speculation lossless?** With FP16 KV, 84–85% of greedy answers are identical to plain decoding. With FP8 KV only 8% are, because FP8 rounding plus a different verify path makes greedy outputs diverge.
- **Why is n-gram so poor?** It copies spans from the prompt, and chat answers rarely copy their prompt. Code editing does, which is why we expect n-gram to recover in the next stage.

---

## Slide 9 — Experimental Plan & Ablation Study

**Script.**
Here's the plan from now on.

- **Comparisons:** every configuration is judged on J/token against two references: plain vLLM FP16 at the stock cap, and POLCA's hardware lever alone (cap or clock). The full grid is speculation × KV precision × three caps and two clocks.
- **Ablations:** batch 1 to 64; context 2k to 32k; draft length 2, 4 and 8; Triton vs FlashInfer attention; and cap vs locked clock at matched power, to separate frequency from power.
- **The next stage is code editing:** a repository file plus an edit instruction. Two of our findings meet here. Edits copy large spans of the input, so n-gram acceptance should rise from 3% toward the 80%+ we saw on copy tasks. Long repository context puts decode in the KV-dominated regime where FP8 pays off.
- **Trade-offs:** J/token against latency, against quality (perplexity, edit and test pass rate), KV capacity against accuracy, and average against p99 power. That last one is what oversubscription actually needs.
- **Success rule:** a configuration wins only if its J/token confidence interval lies entirely below 1.0, with latency and quality inside preset bounds.

**If asked:**
- **Why p99 power?** Oversubscription fails when power peaks line up. Average energy sets the bill, but the tail decides how much headroom is safe to sell.

---

## Slide 10 — Milestones, Repo Status & Summary

**Script.**
To wrap up, here's where we are.

**Done:** the measurement harness; the POLCA baseline on four GPUs; power-cap and clock sweeps; the FP8 KV long-context sweep; and the speculation × KV grid with repeats.

**For Evaluation 2:** the code-editing workload and its quality metric; the draft-length and FlashInfer ablations; calibrated FP8 scales; and the best software stack under a locked clock. All of our harness and analysis code is in the repo; vLLM itself is unmodified and installed from pip.

**Best results so far, energy per token against the baseline:**
- 0.84× from locking the SM clock at 1545 MHz;
- 0.80× from draft speculation at batch 1;
- 0.63× from FP8 KV at 32k context;
- **0.59× with draft + FP8 + 1545 MHz together.** That one has two repeats, so treat it as preliminary.

The optimizations stack, because they attack different terms: clock locking cuts power, while speculation and FP8 cut time.

In POLCA's terms, that combined configuration serves batch-1 decode at about **159 W instead of 282 W per GPU, at 97% of the speed**. That's the kind of saving that turns directly into oversubscription headroom.

Thank you, and we're happy to take questions.

**If asked:**
- **How much more oversubscription could this buy?**
  - Back-of-envelope only, not on the slides. For batch-1 decode, per-GPU power falls about 44% (282 → 159 W) at 0.97× speed, so roughly 1.7× as many decode-serving GPUs could fit under the same power budget.
  - Tokens per joule rise about 1.7× (1 ÷ 0.585).
  - This ignores prefill peaks. Those are handled by POLCA's capping safety net, which slide 5 showed costs decode nothing.
- **What's the biggest risk?** Quality. FP8 KV costs ×1.07–1.24 perplexity until the scales are calibrated, and speculation with FP8 KV isn't output-identical.

---

## Checks before presenting

- **The repo is private.** Slides 1 and 10 link to https://github.com/Devansh-236/PAA-Team01-Project, which evaluators can't open yet. Add the instructors as collaborators, or make it public, before the talk. *(The excluded profiler file containing a credential is not in the repo, so either option is safe.)*
- **The two baseline numbers will be noticed:** 2.10 vs 2.14, and 1.505 vs 1.468 J/token. The answer is in the slide 4 and slide 6 notes.
- **Slide 6 static floor:** confirm with whoever built the chart how "engine-loaded idle power at the same setting" was measured.
