# Team01: Evaluation 2 speaker notes

Deck: `slides/eval2/Team01_Evaluation2.pdf` (20 talk slides, 22 appendix pages).
The same scripts appear on a notes page after each talk slide in `Team01_Evaluation2_notes.pdf`.

**Timing.** The scripts add up to about 11½ minutes. To land on 10, skip the three slides marked *(optional)*: 10, 13 and 16. Each one has a one-sentence version to say instead.

**Suggested hand-offs** (one per section, so each person owns a story):

| Section | Slides | Topic |
|---|---|---|
| Setup | 1–8 | purpose, levers, Eval 1, plan, model swap, models, pipeline |
| Results | 9–16 | edits, quality, long context, clock, scorecard |
| Next steps | 17–20 | what remains, Eval 3, summary |

**One thread to carry through:** energy per token = power ÷ speed. Every lever either makes each step cheaper or needs fewer steps, and every result slide says *why* in its box.

Each slide below has:
- **Script:** what to say, in plain words.
- **Key numbers:** the figures to say out loud.
- **If asked:** short answers, with the backup slide to jump to.

---

## 1 · Title (15 s)

**Script.** We're Team 01: Devansh, Aryan and Paarth. Our question is simple: how much GPU energy does a language model spend to edit code, and which serving settings cut that energy without breaking the code?

---

## 2 · Our project: cut the energy of every token an LLM generates (40 s)

**Script.**
- A language model answers in two phases.
  - **Prefill** reads the whole prompt in one pass. That's a lot of arithmetic, so it's limited by compute.
  - **Decode** then writes the answer one token at a time. Every single step re-reads all 6 GB of the model's weights from memory to produce one token, so decode is limited by memory.
- Decode is where the energy goes: about 1.5 joules per token, against 0.012 for prefill.
- Our metric is energy per generated token, which is just power divided by speed. For code edits we also report joules per edit.
- Why it matters: AI datacenters are limited by power. Fewer joules per token means more answers per watt.

**Key numbers:** 6.17 GB per step · 1.5 J vs 0.012 J · J/token = W ÷ tokens per second.

**If asked:**
- **Why decode and not prefill?** An answer is hundreds of decode steps against one prefill pass.
- **Why is decode memory-bound?** Each weight is read once per step and used for only about 2 operations. Backup A11 shows it measured per kernel.

---

## 3 · The levers (45 s)

**Script.** These are the settings we can change without retraining the model. Five of them:
1. **Power cap:** the most power the GPU may draw. It only does anything if the GPU actually reaches it.
2. **Locked SM clock:** fixes the GPU core frequency lower than its normal boost. Less power per step, but slower steps.
3. **FP8 KV cache:** the KV cache is the model's memory of every earlier token, read on every step. FP8 stores it in 8 bits instead of 16, so each step reads fewer bytes.
4. **Speculative decoding:** guess the next few tokens cheaply, then the big model checks all of them in one step and keeps those it agrees with. Two ways to guess:
   - a small **draft model**;
   - **prompt lookup**, which copies from the prompt.
   The output doesn't change, because the big model checks everything.
5. **Attention kernel:** which piece of GPU code computes attention, Triton or FlashInfer.

Batch (requests together) and context (tokens already seen) aren't levers. They're the operating point, and they decide how much a lever can save. "Acceptance" means the share of guesses the big model keeps.

**If asked:**
- **Is speculation really lossless?** With greedy decoding the big model only keeps tokens it would have chosen itself. Slide 11 shows the same tests pass.
- **What is k?** The number of tokens guessed per step.

---

## 4 · Eval 1: what each lever did on chat prompts (40 s)

**Script.** In Eval 1 we measured each lever on chat prompts with Qwen2.5-3B on the RTX PRO 6000.
- **Power cap:** did nothing for decode, because decode only draws about 286 of 600 watts and never reaches the cap.
- **Locked clock:** did work, 0.84×.
- **FP8:** saved only when the KV cache was large: nothing at 2k context, 0.63× at 32k.
- **Speculation:** helped one request at a time (0.80×). But prompt lookup was useless on chat, because chat answers don't copy the prompt.
- **Long context:** speculation doubled the energy, and we suspected the attention kernel.
- **Best combination:** 0.58×, but only on two repeats.

**Key numbers:** 286 of 600 W · clock 0.84× · FP8 1.00× → 0.63× · speculation 2.04× at long context.

**If asked:** the Eval 1 cap and clock curves are in backup A12.

---

## 5 · Eval 2: what we set out to test, and our goal (35 s)

**Script.** Eval 1 left open questions, and Eval 2 was built to answer them:
1. Move to code edits with tests, which is what coding assistants actually run.
2. Try prompt lookup where the output copies the input.
3. Vary how many tokens we guess.
4. Settle whether the long-context penalty is speculation or the kernel.
5. Test FP8 at long context, and its quality.
6. Combine levers with a locked clock.
7. Profile the kernels.

**Our goal:** the fewest joules per code edit without changing which edits pass their tests, and an explanation for every result.

**If asked:**
- **What happened to calibrated FP8 scales?** vLLM 0.32 removed on-the-fly scale calculation. We tested keeping a few layers in 16-bit instead (backup A10).

---

## 6 · We changed the model and the dataset; Eval 1 still holds (35 s)

**Script.**
- **What changed:**
  - **Model:** Qwen2.5-Coder-3B, a model trained for code, with a 0.5B Coder draft model.
  - **Dataset:** CanItEdit, 105 code edits, each with hidden tests. For long context we used real Python source code.
- **The risk:** Eval 1's results might no longer apply.
- **The check:** the two models have exactly the same architecture, so every step reads the same 6 GB and should cost the same. We ran both in the same session, alternating, three repeats.
  - Decode energy: 1.448 against 1.450 joules per token, a ratio of 0.999.
  - Power split between prefill and decode: identical.
- So Eval 1 carries over. Every new number is measured against plain decoding on the new workload.

**Key numbers:** 0.999 ± 0.010 (1 request) · 1.004 ± 0.023 (16 requests) · power ratio 2.17 for both.

**If asked:**
- **Does the coding model answer differently?** Yes, but energy per token depends on bytes read, not on which words come out.

---

## 7 · Two simple models to explain every result (40 s)

**Script.** Two models do all the explaining.
- **One: energy follows bytes moved.** Each decode step reads the weights plus the KV cache. Eval 1 measured about 291 picojoules per byte, with an almost perfect fit. FP8 halves only the KV part, so it can only help when the KV cache is a big share of the bytes: long context or many requests.
- **Two: speculation.** A speculative step costs more than an ordinary step but can produce several tokens. The energy ratio is simply step cost divided by tokens per step. We calibrated the step costs on Eval 1:
  - prompt lookup: 1.07, because its guessing runs on the CPU;
  - draft model: 1.77 with two guesses, 2.55 with four.

From these we wrote 23 numeric predictions before the run. The scorecard comes at the end.

**Key numbers:** 291 pJ/byte, R² 0.990 · step costs 1.07 / 1.77 / 2.55.

**If asked:**
- **Where do the step costs come from?** Backup A8 has the derivation.
- **Were the predictions really written first?** Yes: checksummed and timestamped before the run, but committed after it, so it's self-attested (backup A2).

---

## 8 · The pipeline: from a code edit to a graded result (40 s)

**Script.** Six steps:
1. Build the prompts: a file plus an instruction, asking for the whole edited file.
2. Start a fresh vLLM engine with one lever setting, so nothing carries over between settings.
3. Warm up, then time all 105 edits back to back.
4. Read the GPU's own energy counter at the start and end, and sample power every 20 milliseconds. That gives joules per token and per edit.
5. Run every generated file against its tests in an isolated process. 101 of the 105 tasks can tell a right edit from a wrong one.
6. Turn everything into ratios against plain decoding from the same repeat, grade the predictions, and profile the kernels.

For fairness, we shuffled the order and repeated everything. The whole pipeline was tested on a fake GPU, 55 automated tests, before we spent any GPU time. The real run took 5.4 GPU-hours.

**If asked:**
- **How accurate is the energy counter?** It's the GPU's own cumulative energy counter. We only use ratios against the same baseline, so offsets cancel (backup A2).
- **Why only 101 tasks?** In 4 tasks the tests fail even on the correct solution, or already pass on the unedited file.

---

## 9 · Result 1: prompt lookup cuts an edit's energy to a quarter (45 s)

**Script.**
- This is GPU energy per code edit. Plain decoding: 544 joules. Prompt lookup with 8 guesses: 148 joules, 3.7 times less.
- **Why:** an edited file is mostly the original file again. Prompt lookup guesses by copying from the prompt, so its guesses are usually right. One big-model step gives three to four tokens instead of one.
- The draft model also guesses well, but it has to run the small model every step, so it saves less: 0.60×.
- FP8 has nothing to shrink: for a short edit the KV cache is tiny next to the weights.
- With 16 requests at once, each token is already cheaper, so the savings shrink. But they still add up: 544, then 102 with batching, then 38.5 joules with lookup on top.

**Key numbers:** 544 → 148 J · 3.7× · 102 → 38.5 J at 16 requests.

**If asked:**
- **Isn't whole-file rewriting the best case for lookup?** Yes, and we say so (backup A19). A diff-style output would copy less.
- **Is the CPU's energy counted?** No, GPU only. The GPU saves 395 J per edit; a CPU core can't use that much in a shorter run.
- **The bounds we registered?** Backup A5.

---

## 10 · Why: a step must produce more tokens than it costs (30 s) *(optional)*

**Script.**
- The diamond is what one speculative step costs, counted in ordinary steps. The dot is how many tokens it actually produces. Energy is roughly cost divided by tokens.
- It's exact for the draft model with two guesses: predicted 0.60, measured 0.60.
- When more tokens are checked at once, the measured energy is 7 to 11 percent above the model, because checking 5 to 9 tokens costs a bit more than one ordinary step.
- Draft with four guesses is slower than with two, yet uses no more energy: it draws less power. Speed and energy are different things.

**If short on time, say only:** "Energy is step cost divided by tokens per step, and that predicts the draft model exactly."

**If asked:**
- **Does the model predict acceptance?** No. It takes the measured acceptance as an input (backup A8).

---

## 11 · Faster and cheaper with the same answers, except with FP8 (35 s)

**Script.**
- Each square is one task; black means its tests pass.
- Plain decoding, prompt lookup, the draft model and the locked clock give the identical pattern: the same 38 tasks pass.
  - That's expected: in speculation the big model checks every guess and keeps only what it would have written anyway.
  - The clock changes speed, not arithmetic.
- FP8 is different. It rounds the stored keys and values, small numeric changes flip some token choices, and the code comes out different: nine edits lost and two gained.

**Key numbers:** 38/101 for every lossless setting · FP8 31/101 · 9 lost / 2 gained (p ≈ 0.07); with 16 requests, 11 / 2 (p ≈ 0.02).

**If asked:**
- **Only 38 of 101?** It's a 3B model; what matters is that the same tasks pass.
- **Which tasks changed?** Backup A7.
- **Is FP8 broken, or just uncalibrated?** Backup A10.

---

## 12 · Long context 1: speculation needs the right attention kernel (45 s)

**Script.**
- *Ask the room first:* "At 16k context, does a draft model save energy or cost it?"
- **The task:** the model continues 16 to 32 thousand tokens of Python code. Each bar is against plain decoding on the same kernel.
- **On Triton,** speculation costs energy: 1.15 times at 16k.
- **On FlashInfer,** the same speculation saves: 0.75.
- **Why:** checking guesses sends several tokens per request to attention at once, and Triton handles that case slowly at long context. Without speculation both kernels cost exactly the same, so Eval 1's penalty was the kernel, not speculation.
- **Note that here the draft model beats prompt lookup, unlike Result 1.** In edits lookup wins because the answer copies the prompt. Here the model writes new code, so lookup keeps only about a quarter of its guesses.

**Key numbers:** Triton 1.15× vs FlashInfer 0.75× (16k × 16) · without speculation both 1.00 · lookup keeps 18–25% of guesses, draft 78–82%.

**If asked:**
- **Why did you use Triton in Eval 1?** We pinned it so FP16 and FP8 used the same kernel. vLLM's own default was not measured.
- **The 32k bars have huge error bars.** Only two repeats there, so the headline uses 16k.
- **Edits with long context?** Backup A15: with a 16k shared repository context, lookup wins again (0.36×), because the answer copies the prompt again.

---

## 13 · Long context 2: the profiler shows where the time goes (30 s) *(optional)*

**Script.**
- This is Nsight Systems at 32k context.
- On Triton without speculation, attention is 41 percent of GPU time. Add the draft model and it jumps to 90.5 percent. FlashInfer with the same draft model: 34.5 percent.
- **What this tells us:** the penalty sits in one kernel, not in speculation itself. The fix is choosing the kernel, which becomes a rule for Eval 3.
- At long context, reading the KV cache is a big share of the work even on FlashInfer. So shrinking the KV cache should pay off, which is the next slide.

**If short on time, say only:** "The profiler confirms it: with speculation, Triton's attention takes 90 percent of the GPU."

**If asked:**
- **Is "kernel_mha" really attention?** Yes: it's FlashInfer's XQA attention kernel, defined in its `csrc/xqa/mha.cu` (backup A11).

---

## 14 · Long context 3: FP8 pays, and levers stack to half the energy (35 s)

**Script.**
- At long context the KV cache is as large as the weights or larger: 4.7 GB and 9.4 GB, against 6.2 GB of weights.
- FP8 halves it and saves 21 to 28 percent, just as the bytes model predicted: 0.78 and 0.70 predicted, 0.79 and 0.72 measured.
- Each lever acts on something different: speculation on the number of steps, FP8 on bytes per step, the clock on power. So their effects multiply, down to half the energy of the Eval 1 setup.

**Key numbers:** predicted 0.783 / 0.698 vs measured 0.788 / 0.722 · all together 0.50×.

**If asked:**
- **Does FP8 hurt quality here?** Its effect on tests at long context was not measured. Perplexity rises ×1.24 at 32k, and keeping 4 layers in 16-bit removes almost all of that (backup A10).
- **Only 2 repeats?** Yes, and one stacking test missed (slide 16).

---

## 15 · Locking the clock, alone and with speculation (35 s)

**Script.**
- Each group has three bars: the default clock, 1800 megahertz, and 1545. Speed is printed under each bar.
- Locking the clock alone saves 14 percent for 7 percent less speed. A lower clock lowers voltage, so each step uses less power. But each step also takes longer, and the GPU's fixed power is paid for longer. That's why 1545 saves no more than 1800 and is slower.
- With speculation, the two simply multiply, because one cuts the number of steps and the other cuts power per step. Prompt lookup plus the clock: 0.30 times the energy at 2.2 times the speed.
- The draft model gains 7 percent more than the product. Our hypothesis is that its steps wait on kernel launches, which a lower clock doesn't slow.

**Key numbers:** clock alone 0.86× at 0.93× speed · lookup + clock 0.30× at 2.2× · within 2% of the product.

**If asked:**
- **Lookup with 8 guesses alone gets 0.27×. Why bother with the clock?** We tested the clock with 4 guesses only. 8 guesses plus the clock is estimated at about 0.24×, and it's an Eval 3 run. The clock is a trade: it spends spare speed for energy.
- **Why not use a power cap?** It never binds for decode (backup A12).

---

## 16 · Scorecard: the numbers we wrote down before the run (30 s) *(optional)*

**Script.**
- Every row is a number with a tolerance, written before the run from our two models. The box is the allowed range; the dot is what we measured.
- Six land clearly inside, two on the edge, one clearly outside.
- **The misses are explainable:**
  - At short context the model expected a tiny 2.5 percent saving from FP8, and the work of converting FP8 values back likely eats it.
  - The stacking test at 16k drifted because acceptance varied between the two text samples.
- The 14 looser one-sided bounds are in the appendix.

**If short on time, say only:** "We wrote 23 predictions before the run; of the nine sharp ones, seven held."

**If asked:**
- **Were the predictions too easy?** Only these nine are real tests. The others were loose bounds and we don't count them (backups A3, A4).
- **Some were added mid-run?** Yes, the daggered rows, using Eval 1 data only (backup A2).

---

## 17 · What is established, and what is not yet (25 s)

**Script.** This answers the rubric question directly.
- **Established**, meaning measured with a cause:
  - speculation cuts edit energy with the same tests passing;
  - the long-context penalty is the kernel;
  - FP8 follows bytes moved;
  - decode is memory-bound.
- **Suggestive**, meaning a real signal on thin evidence:
  - the FP8 boundary-layer fix (perplexity only);
  - edits with a shared repository context (one repeat);
  - the draft-times-FP8 stacking.
- **Open:**
  - diff-style edits;
  - FP8 quality at long context;
  - other models and GPUs;
  - predicting acceptance before running.

**If asked:** backup A19 covers threats to validity.

---

## 18 · Eval 3: why we will build a lever-selection policy (45 s)

**Script.**
- Eval 2 shows that the best lever depends on the request, and the wrong one backfires:
  - for code edits, prompt lookup plus the clock is best, at 0.30×;
  - for chat, the draft model is better;
  - with 16 chat requests, prompt lookup actually costs energy;
  - at long context, speculation on Triton costs up to twice the energy.
- So one fixed setting is a bet on the traffic.
- Choosing per request type beats the best fixed setting by 7 to 13 percent in our estimate. Which fixed setting is best even flips with the traffic mix.
- **Why this direction:**
  - It turns our two models into a working system, a proposed implementation against stock vLLM, which is what Eval 3 asks for.
  - Every number it needs is already measured.
  - Fixing Triton's kernel instead is less useful, since FlashInfer already avoids the problem.

**Key numbers:** 0.30× edits · lookup costs 1.10× on batched chat · 7–13% over the best fixed setting.

**If asked:**
- **Is 7–13% worth it?** The bigger value is avoiding the backfires. A fixed setting tuned for edits costs energy on chat.
- **Has this been done?** TurboSpec tunes speculation length; DynamoLLM tunes clocks and instances. To our knowledge neither picks method, KV precision and clock together (backup A20).

---

## 19 · Eval 3: what we will build and how we will test it (30 s)

**Script.** The policy runs in four steps:
1. **Predict** the energy of each lever combination for a request type, using our two models.
2. **Choose** the cheapest one that meets a latency target and the quality rules, such as never speculating on Triton at long context.
3. **Act:** run it, and set the clock to spend any spare speed.
4. **Correct:** if acceptance falls below break-even, fall back to plain decoding.

We'll test it on mixed traffic against stock vLLM, the best fixed setting and an oracle, at the same total load, reporting energy, latency and tests passed.

**If asked:**
- **How will you switch settings?** Version 1 runs one engine setup per time window, because our measurements assume one engine alone on the GPU (backup A20).

---

## 20 · Summary (20 s)

**Script.** Five points:
1. On code edits, speculation cuts energy per edit to between a quarter and 60 percent, with the same tests passing.
2. The long-context penalty was the attention kernel, not speculation.
3. FP8 is the only lever that changes answers, and it only saves energy at long context.
4. Levers multiply because they act on different costs.
5. Eval 3 builds a policy that picks the lever combination per request type.

Thank you; we're happy to take questions.

---

## Appendix: where to jump for each question

The appendix index (page 21) links to every backup slide, and each backup slide has a link back to the talk.

| Backup | Jump here when asked… | Say |
|---|---|---|
| A1 Limitations | "What are the limits of slide X?" | Every limitation, slide by slide, is listed here. |
| A2 Method | "How do you measure energy? Were predictions really first?" | GPU energy counter, paired ratios, shuffled order. Pre-registration is self-attested and listed in the errata. |
| A3 Two-sided tests | "Which predictions held?" | 7 of 9 held; positions shown. |
| A4 One-sided bounds | "Were the predictions too easy?" | 13 of 14 met, but they were loose, so we don't count them as tests. |
| A5 Bounds chart | "What did you predict for the edit savings?" | Every result sits well inside its bound. |
| A6 Every number | "What was the exact value for…?" | Full table, both batch sizes, pass rates. |
| A7 Problems changed | "Which edits did FP8 break?" | 9 lost, 2 gained; at 16 requests, 11 and 2. |
| A8 Energy model | "Where do 1.07 / 1.77 / 2.55 come from?" | Calibration from Eval 1; it needs acceptance as an input. |
| A9 Long-context numbers | "Exact long-context values?" | Both sizes, both kernels; the moved Triton threshold (≥ 2× → ≥ 1.5×). |
| A10 FP8 quality | "Is FP8 broken or uncalibrated?" | Keeping 4 of 36 layers in 16-bit removes 97% of the perplexity loss; calibration couldn't be tested. |
| A11 Kernel counters | "Is decode really memory-bound?" | 76–86% of peak bandwidth, ≤ 25% of compute; `kernel_mha` is attention. |
| A12 Caps vs clocks | "Why not a power cap?" | Decode never reaches the cap; a clock does act. |
| A13 Power trace | "What does the meter actually see?" | Energy = area under the power trace: 209 s vs 64 s. |
| A14 Power–speed maps | "Can you show everything at once?" | Log–log map: levers add as arrows. |
| A15 Shared context | "Long context but with edits?" | Lookup wins again (0.36×), because the answer copies the prompt. |
| A16–A18 Literature | "How does this compare with published work?" | POLCA, Splitwise and Dutta agree. Samsi et al. only seem to contradict: their cap binds, ours never does. |
| A19 Threats | "Best case? One GPU? Only GPU energy?" | Each threat and our answer. |
| A20 Eval 3 headroom | "Where does 7–13% come from?" | Estimate from measured ratios across three traffic mixes. |

---

## Checks before presenting

- **Rehearse once with a timer.** Drop slides 10, 13 and 16 if you're over 10 minutes.
- **Open the papers you'll cite.** Only POLCA, Splitwise and Dutta et al. were checked against their full text.
- **Present from the PDF.** The appendix links only work in a PDF viewer.
- **The repository link on slide 1** must be visible to the evaluators (public, or with them added as collaborators).
