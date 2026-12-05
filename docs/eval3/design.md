# Eval 3 design: an energy-aware lever-selection policy

Team01 · written 2026-12-04, revised the same day for a **12 GPU-hour budget** · status: **draft, awaiting team approval**

Builds on [docs/methodology.md](../methodology.md) (methodology and run records), [docs/eval2/design.md](../eval2/design.md) (how Eval 2 was designed) and `results/rtxpro6000_g4_eval2/summary_eval2.md` (every Eval 2 number). Calls marked *(our call)* were made while writing this and are open to the team.

---

## 0. Summary

**What we build.** A policy that looks at each incoming request and picks the setting of every lever that gives the fewest GPU joules per token, without breaking a latency target or changing test results. The levers are:
- the speculation method and how many tokens it guesses (k);
- KV-cache precision;
- the attention kernel;
- the SM clock.

**How it chooses.** It predicts the energy of each possible combination from the two models Eval 2 validated:
- the bytes-moved model;
- step cost ÷ tokens per step.

To these it adds three things:
- a prefill term;
- measured interaction terms between levers;
- an acceptance estimate that updates while the system runs.

It then picks the cheapest combination that passes the rules. The engines run unmodified vLLM 0.32 on the same RTX PRO 6000 (Colab G4) used in Eval 1 and Eval 2.

**What we claim and test.** On mixed coding-assistant traffic, against stock vLLM, the best single fixed setting and a per-type oracle:
1. never more energy than stock;
2. every measured backfire avoided;
3. lower energy than the best fixed setting;
4. within a pre-registered margin of the oracle;
5. the same tests passing.

**What it also answers:** all four points of the Eval 2 feedback (section 2).

**Budget: 12 GPU-hours in total.** The plan uses **about 10.4 hours across three Colab sessions**, plus a short live-demo session, and keeps **about 1.6 hours in reserve**. To fit, three things changed from the first draft:
- **Free work first:** everything that can be answered from data already on disk (Eval 1 and Eval 2), or from a simulator, is done without the GPU. That covers most of feedback F1 and F2 and a large part of F3.
- **GPU time only where nothing else works:** calibrating the request types Eval 2 never ran, the one missing lever-interaction cell set, one extra model size, and the baseline vs proposed run itself.
- **Everything else is either simulated (and labelled so) or listed as a limitation.**

Section 9 has the budget per stage, and section 10 lists what was cut and why.

---

## 1. Why this, and why now

Eval 2 showed that the best lever depends on the request, and that the wrong one costs energy instead of saving it:

| Request | Best measured | Backfire |
|---|---|---|
| Whole-file code edit | Prompt lookup + 1800 MHz: 0.30× | Draft model: 0.47–0.60× |
| Low-copy generation (Eval 1 chat) | Draft model | Prompt lookup at batch 16: 1.35× |
| Long context | FlashInfer + draft + FP8 + 1545 MHz: 0.50× | Any speculation on Triton: 1.15–2.2× |

A single fixed setting is therefore a bet on the traffic. The offline estimate (`docs/eval2/a8_headroom.json`) says choosing per type beats the best fixed setting by 7–13%, and which fixed setting wins flips with the mix. Eval 3 turns that estimate into a running system and measures it.

**How Eval 3 is graded, and what answers each part:**

| Criterion | What answers it |
|---|---|
| Baseline vs proposed implementation | Stock vLLM vs the policy on the same traffic (E10) |
| Completeness | A working policy, a simulator checked against measurement, pre-registered predictions, every feedback point addressed |
| Profiling and trade-offs | A profile of the policy's own switching; energy vs latency frontier (simulated, anchored by measured points); GPU-only vs whole-system energy |
| Individual contribution | One subsystem per member, committed from their own accounts (section 12) |

**Why a policy and not a Triton kernel fix:** FlashInfer already removes the Triton penalty. A kernel fix would make one lever slightly better, while the policy uses every lever and can be shown working end to end.

---

## 2. The Eval 2 feedback and how this plan answers each point

The "GPU cost" column shows how much of the 12 hours each answer uses.

| # | Feedback | What we do | GPU cost |
|---|---|---|---|
| F1 | "Decode is where the energy goes" may depend on the scenario | **It does, and our own data shows it.** In the Eval 1 capacity run (96 requests × 32k-token prompts, 256 output tokens each), prefill is about 95% of the energy. **A0** builds the prefill/decode energy-share map (prompt length × output length × batch) from Eval 1's prefill measurements at 2k/8k/32k and batch 1/16/32, plus its decode measurements. **E3** adds only the missing point: long prefill under a locked clock (15 min). The `repo_qa` request type tests the map end to end, and the policy uses it as its prefill term. | 0.25 h |
| F2 | Measure CPU energy (RAPL) before claiming the slower draft/clock settings save energy | Check RAPL on the VM in the preflight. Log the CPU time of every process in every run (free: instrumentation only). **A2** computes whole-system energy = GPU + host power × wall time for every Eval 2 cell and every Eval 3 run, and reports the host power at which each slower choice stops winning. The policy gets a whole-system mode. | 0 h |
| F3 | "Levers multiply" needs explaining | **A1** (free, on Eval 2 data): test whether the speculation × FP8 gap is caused by FP8 changing acceptance, using acceptance measured under FP8. **E2** fills the one missing set of cells: a full speculation × KV precision × clock factorial at 16k × 16, plus one pair of Nsight Systems timelines to test the launch-bound explanation for speculation × clock. Interaction terms with confidence intervals go into the predictor. | 1.0 h |
| F4 | Predict for a different GPU using the KV-to-weight ratio | We stay on the RTX PRO 6000: Eval 1 found no prefill/decode power asymmetry on the RTX PRO 5000 or L40S. **E4** uses a different KV-to-weight ratio on the same GPU: **Qwen2.5-Coder-7B**. Its FP8 and draft-model ratios are written down and pushed before it runs. The 1.5B model and other GPUs get predicted-only tables, labelled as untested. | 0.8 h |

---

## 3. Goals, non-goals, anti-goals

**Goals**
1. A policy that picks a lever combination per request type (and per time window) from a calibrated energy model, running on unmodified vLLM.
2. A baseline vs proposed result on mixed traffic, with 3 repeats and pre-registered predictions.
3. Every Eval 2 feedback point answered, by measurement where the budget allows and by analysis of existing data otherwise.
4. A simulator checked against the measured runs. It carries the ablations, the latency-target sweep, eco mode and the second load level, all labelled as simulated.
5. A poster, a live demo with a recorded fallback, and one subsystem per member for the viva.

**Non-goals**
- Modifying vLLM or writing kernels.
- Multi-GPU or cluster scheduling.
- Training draft models.
- Running on another GPU.
- Calibrated FP8 scales.
- Running several engines on the GPU at the same time.
- Batches above 16.

**Anti-goals** (a technically working result that would still count as a failure)
- The policy beats stock only because it was tuned on the evaluation traffic. Guard: calibration and evaluation use different tasks, and one mix is held out (§7).
- The policy saves energy by silently getting slower. Guard: the latency target is part of every choice, and p90 latency is reported next to every energy number.
- The policy saves energy by changing answers. Guard: the measured policy never uses FP8. Eco mode appears only in the simulator, labelled as such.
- A simulated number presented as measured. Guard: every simulated figure is labelled on the poster, and the simulator's error against E10 is reported.
- The comparison is unfair to stock. Guard: every system gets the same requests at the same times; stock uses vLLM's own defaults (§7.2).

---

## 4. Constraints

| Constraint | Consequence |
|---|---|
| **12 GPU-hours in total** (Colab G4, about 10 compute units per hour) | Three working sessions plus a demo session. About 1.6 h reserve. A cut order is fixed in advance (§9.3) |
| Each Colab session costs about 0.3 h of setup (pinned install, model downloads), and the disk is wiped when it stops | As few sessions as possible; rsync and checksum after every stage |
| One RTX PRO 6000, root access | Clock control works; engines take turns on the GPU (§5.6) |
| vLLM 0.32 pinned stack (same as Eval 2) | The constants carry over. A speculation setting is fixed when an engine starts, so each setting needs its own engine |
| GPU bring-up time is the largest risk to the budget | The policy's serving path is tested end to end on a fake `vllm serve` locally before session A. There is a ready fallback that reuses the Eval 2 harness (§5.7) |
| GPU energy from NVML; RAPL probably unavailable on the VM | Host energy is measured if RAPL exists, otherwise bounded (F2) |
| Three people, individual commits graded | Each subsystem has a clear owner and interface (§12) |

---

## 5. The policy

### 5.1 Approaches considered

| Approach | How it chooses | For | Against | Verdict |
|---|---|---|---|---|
| **A. Model-based prediction + rules + online acceptance correction** | Predicts J per request for every lever combination from the energy model, then takes the cheapest that meets the latency target and quality rules; acceptance is updated from vLLM's counters | Generalises to batch, context and model sizes it never measured, **which matters even more on 12 hours, because most combinations will never be measured**; every decision can be explained in the viva; extends the two Eval 2 models; its prediction error is itself a pre-registrable test | Model error, especially where levers interact | **Chosen** |
| B. Measured lookup table | Measure every combination for every request type, batch and context bin; pick the best | Exact wherever measured | 90 combinations per type, batch and context bin; impossible on 12 hours; no generalisation; it *is* the oracle | Used as the **oracle baseline**, filled from measured cells |
| C. Online learning (a multi-armed bandit per request type) | Tries combinations and keeps the one that measures cheapest | No model needed | Exploring costs energy; every switch of speculation method means loading a different engine (16–90 s); converges slowly over traces of a few minutes | Only its smallest piece is kept: a re-check of a disabled speculation setting (§5.6) |

### 5.2 Request types and what is known when a request arrives

Coding assistants know what they are asking: the editor plugin sends "edit this file", "write this function" or "answer about this repo". So the policy receives a **type tag** with each request *(our call)*. Misclassified tags are tested in the simulator only.

| Type | Workload | Calibrated on GPU? | Tests? | What it represents | Expected best lever |
|---|---|---|---|---|---|
| `edit_full` | CanItEdit whole-file rewrite (Eval 2's workload) | Mostly reused from Eval 2 (Triton); one FlashInfer link in E1 | Yes | Rewrite edits | Prompt lookup k = 8 + clock |
| `gen` | HumanEval, write a new function | Yes (E1) | Yes | New code; replaces Eval 1's chat as the low-copy type | Draft model |
| `long_edit` | CanItEdit tasks, each with its own 16k-token slice of CPython source in front | Yes (E1) | Yes | Edits inside a large repo; also gives FP8-free long-context test results | FlashInfer + speculation |
| `repo_qa` | 16k–32k tokens of CPython source + a short question; answer ≤ 64 tokens | Yes (E1) | No (energy only) | Prefill-dominated requests (F1) | No speculation; lower clock during prefill |
| `edit_diff` | CanItEdit, answer as SEARCH/REPLACE blocks | **No: deliberately left uncalibrated** | Yes | The "best case" criticism of whole-file edits, **and the test of online correction** | Unknown: the policy must find out |

**Why `edit_diff` is left uncalibrated:** it serves two purposes for the cost of none. The policy first treats it with `edit_full`'s acceptance prior. A diff copies less, so prompt lookup's acceptance should fall, and the correction step (§5.6) must detect that and re-choose within a few windows. That is the robustness test the first draft ran as a separate stage. It also answers the open Eval 2 question about diff-style output, measured inside E10 instead of in its own run.

**Why SEARCH/REPLACE rather than unified diff:** small models produce SEARCH/REPLACE blocks more reliably, and the blocks apply to the original file without line numbers. Formatting failures count as failed tests, and they are identical across lossless settings.

**Why `long_edit` gives each request its own context slice:** in Eval 2's E2b, all requests shared one 16k context, which the prefix cache served after the first. Unique slices make prefill visible, which F1 needs.

*(our call)* Chat is dropped as a type. Eval 3 serves a coding model, and `gen` covers low-copy output with tests, which chat never had.

**Features available at arrival time:**
- type tag;
- prompt length (L_in);
- length of the code block in the prompt (L_code);
- expected output length L̂_out (`edit_full` ≈ L_code; others from a per-type running mean).

### 5.3 The energy model (Predict)

For a request of type c served with lever combination θ, at expected batch B and context L:

```
E(c, θ) = E_prefill(L_in, B, kv, f) + L̂_out · e_decode(θ, B, L, τ̂_c(θ)) + P_host · T(c, θ)      [J per request]
```

The host term is zero in GPU-only mode (§5.8). **Decode energy per token:**

```
e_decode = e_plain(B, L, f) · C_step(spec, k, B) / τ(spec, k) · β(kv, B, L) · Π(interaction corrections)
```

| Term | Meaning | Source | Why this form |
|---|---|---|---|
| e_plain(B, L, f) | Plain-decoding J/token at batch B, context L, clock f | Bytes model: energy per step = intercept + 291 pJ × (W + B·L·κ), divided by B, times the clock factor φ(f) from Eval 2 E4 | R² = 0.990 on Eval 1. It already predicted FP8 at long context within 0.024 |
| C_step | Cost of one speculative step, in plain steps | Eval 2: 1.07 for prompt lookup, 1.77 for draft k = 2, 2.55 for draft k = 4. Refit with a batch term (Eval 2 has batch 1 and 16 for every setting) and a verification-width term | The measured costs were 7–11% above the model for wider verification, and speculation saved less at batch 16 |
| τ(spec, k) | Expected tokens per step | Draft model: (1 − α^(k+1)) / (1 − α), from per-token acceptance α (Leviathan et al. 2023). Prompt lookup: mean accepted length per type, from E1, corrected online | The standard result for drafts. Prompt lookup's acceptance depends on whether a match exists, which this formula does not model, so it is measured |
| β(kv, B, L) | Effect of FP8 on bytes per step | (W + KV/2) / (W + KV) | Predicted 0.783 / 0.698 and measured 0.788 / 0.722 in Eval 2 |
| Interaction corrections | Departures from multiplying the separate effects | A1 and E2 (§5.5) | Two of six measured combinations missed the multiplication prediction by 7–14% |

**Prefill energy:** E_prefill = L_in · e_pre(L_in, B, kv, f). e_pre is fitted from Eval 1's fill phases (2k, 8k, 32k; batch 1, 16, 32; 16-bit and FP8), which give 0.0118 J/token at 2k and 0.034 J/token at 32k, plus E3's clock points. Prefix-cache hits are subtracted: the router knows which prefixes each engine already holds.

**Why the prefill term matters to the choice:**
- On a `repo_qa` request (16k in, 64 out, batch 1), prefill is about 320 J and decode about 93 J. Even a perfect decode lever saves under a quarter.
- A lower clock pays more here: Eval 1 measured prefill at 0.78× energy at 1545 MHz.
- On `edit_full`, prefill is under 1% of the energy (376-token median prompt, 544 J per edit).

**Latency model:**
- Time per output token = t_step(θ, B, L, f) / τ.
- t_step = t_launch + t_device(B, L) · (f₀ / f)^η. t_launch does not depend on the clock; η < 1 because decode is memory-bound and `-lgc` does not lock the memory clock.
- End-to-end latency adds the prefill time and the time spent queuing in the router.

### 5.4 The acceptance estimate τ̂

Eval 2's model took acceptance as an input (ERRATA item 5). Eval 3 has to estimate it before the request runs:

1. **Prior per type** from E1, fitted on the **even-numbered tasks** only. The evaluation uses the odd-numbered tasks (§7.1).
2. **Online update** (§5.6): an exponentially weighted average of measured tokens per step, per type and engine, from vLLM's counters.
3. **Free analysis (A3):** for each CanItEdit task, plot per-task acceptance (from Eval 2's batch-1 outputs and timings) against the true overlap between the original and edited file. This is open item 4 in the handoff. The true overlap is not available when a request arrives, so the plot is an upper bound on what any arrival feature could explain. A per-request predictor is adopted only if a feature available at arrival gets leave-one-task-out R² ≥ 0.3; otherwise the policy uses the prior plus the online update, and we say so.

### 5.5 Interactions between levers (F3), and the rules

| Interaction | Mechanism we propose | Test | Cost |
|---|---|---|---|
| Speculation × FP8 | FP8 rounding changes the target model's next-token distribution, so draft guesses match less often (acceptance 0.824 → 0.739 at 16k × 16 in E3b) | **A1:** recompute the multiplication using tokens per step measured *under FP8*. If acceptance shift is the cause, most of the 14% gap closes. E2 repeats this with 3 repeats | Free, then confirmed in E2 |
| Speculation × clock | Draft-model steps wait on CPU kernel launches, which a lower SM clock barely slows. Power falls while time does not grow proportionally (Eval 2 E4: 7–9% better than the multiplication) | Nsight Systems timelines of draft k = 2 at the default clock and at 1545 MHz: the GPU-idle share between kernels should be larger for the draft model and nearly constant across clocks | 2 short profiles in E2 |
| FP8 × clock | FP8 saves bytes but adds conversion arithmetic on the SMs. A lower SM clock makes that arithmetic relatively dearer | E2 factorial cells at 16k × 16 | In E2 |
| Speculation × batch | Verification does k + 1 positions per request. At batch 16 decode is less memory-bound, so verification costs more | Already measured: Eval 2 has batch 1 and 16 for every speculation setting; E1 adds them for the new types | Free / in E1 |

The model fits log E = μ + a_spec + b_kv + c_clock + pairwise terms + ε on E2's 2 × 2 × 2 cells at 16k × 16. Eval 2's E4 provides the speculation × clock cells on short edits.

The headline for the poster: **levers multiply when each one changes only its own factor (power, bytes per step, steps per token). Where one lever also changes another lever's factor, we measured the gap and explain it.**

**Rules** (checked before the energy search):
1. **No speculation on Triton when L ≥ 8k.** Measured backfire, 1.15–2.2×. FlashInfer is used everywhere unless E1's link cells show Triton better for short edits.
2. **No FP8 in the measured policy.** It changed 9 test results on short edits, and its effect on tests at long context is still unmeasured. Eco mode (FP8 allowed where β ≤ 0.9) is simulated only.
3. **Speculation only when τ̂ > C_step × (1 + margin).** margin = 0.1 *(our call)*: the step-cost model's measured error was up to 11%.
4. **Every type has a safe default:** FlashInfer, no speculation, 16-bit KV, 1800 MHz. It never costs more than stock (Eval 2 E4: 0.861× at 0.93× speed) and changes no answers.

### 5.6 Choose, Act, Correct

The policy runs on two timescales, because the two kinds of lever switch at very different speeds:

| Timescale | What changes | Switch cost | Decided by |
|---|---|---|---|
| Slow: the engine pool, chosen when the run starts | Which engines are loaded (speculation method and k; all on FlashInfer with 16-bit KV) | 16–90 s to load; memory held while loaded | **Pool selection:** at most 3 engines *(our call)*. Choose the set that minimises predicted energy over the expected mix. Every type is served by its best loaded engine. Expected pool: {no speculation, prompt lookup k = 8, draft k = 2} |
| Fast: every window (default 10 s, tuned in the simulator) | Which loaded engine each type goes to; the SM clock | Milliseconds for the clock (measured in E0); no reload | **Dispatch** (below) |

**Dispatch, once per window:**

```
for each type c with queued requests:
    B_c  = expected batch = min(16, queued_c + arrival_rate_c · window)
    for each engine e in the pool, and each clock f in {default, 1800, 1545}:
        if the rules forbid (c, e, f): skip
        Ê = E(c, e, f, B_c, L_c, τ̂_c,e)          # §5.3
        T̂ = latency(c, e, f, B_c) + queue wait
    choice_c = argmin Ê subject to T̂_p90 ≤ target_c
order the types by oldest waiting request; serve each type on its chosen engine in turn;
set the clock to that type's choice while its requests run
log the prediction behind each decision        # explainability, for the demo and the viva
```

**Correct**, after every window:
- Update τ̂ for each type and engine from the counters (accepted tokens ÷ draft steps, averaged with weight 0.3 *(our call)*).
- If τ̂ falls below C_step × (1 + margin) for two windows in a row, that type is re-optimised with the new τ̂. This is the step the `edit_diff` type tests.
- A disabled speculation setting gets 5% of that type's requests every 60 s to re-measure, so a temporary drop does not lock it out.

**Exclusive engines only.** One engine runs at a time. This matches how every constant was measured. Running engines at the same time was dropped for budget: measuring its interference would cost about an hour, and the clock is global to the GPU anyway, so windows are what let the clock follow the request type.

### 5.7 Implementation shape (unmodified vLLM)

| Part | What | Why this way |
|---|---|---|
| Engines | One `vllm serve` process per pool engine, started one after another (vLLM measures free memory at startup), each with a share of GPU memory | Real serving path (continuous batching, streaming, so first-token and per-token times are measured), and Prometheus counters for the correction step |
| Router and dispatcher | One asyncio process: per-type queues, the window loop, HTTP to the engines, `nvidia-smi -lgc` for the clock | Single place for decisions, logging and energy attribution |
| Energy accounting | The existing `common.Sampler` (20 ms) in the router process, with the NVML energy counter read at window boundaries | Same measurement as Eval 1 and 2, so ratios stay comparable |
| Predictor, rules, selection | Pure functions over a constants file produced by a fitting script | Unit-testable without a GPU; the same code runs in the simulator and live |
| Simulator | Replays a trace against the predictor, with a queue model and switching costs | Carries everything cut from the GPU plan (§10); checked against E10 |
| Measurement stages | `eval3.py`, stages `6*`, reusing `common.run_probe`, markers, resume and the fake-vLLM test mode | Proven in Eval 2 |

**Fallback if the `vllm serve` pool will not run in session A** (decided now, so no GPU time is spent deciding later):
- Switch to **window replay with the Eval 2 harness**. Each window's requests of a type run as one batch on an offline engine with the chosen setting, using `probe.py` and `run_probe` as in Eval 2. Energy is measured exactly as in Eval 2. Latency is computed from arrival time, queue wait and measured service time instead of being observed live.
- The policy's decisions, the systems compared and the energy claims stay the same. Live latency and the live demo are weaker, and the poster says so.

**Offline-to-server check:** calibration uses the offline probe so it stays comparable with Eval 2, while the policy uses `vllm serve`. E0 runs one setting both ways, and the ratio must be 1.00 ± 0.03. If it is not, E1 runs in server mode instead. The same units cost the same time, so the budget does not change.

### 5.8 GPU-only vs whole-system energy (F2)

- **GPU-only mode** (headline, comparable to Eval 2): P_host = 0.
- **Whole-system mode:** P_host comes from RAPL if the VM exposes it, otherwise from logged CPU utilisation × an assumed per-core power. The result is shown as a sweep, P_host ∈ {0, 50, 100, 200, 300} W.
- **What we report (A2, mostly from Eval 2 data):** the host power at which each slower choice stops winning. Examples are 1545 vs 1800 MHz (equal GPU energy, 1545 is slower) and draft k = 4 vs k = 2 (equal GPU energy, k = 4 is slower). Also an estimate of the joules the prompt-lookup proposer spends on the CPU, against the 395 J the GPU saves per edit.

Expected effect: in whole-system mode the policy prefers 1800 MHz over 1545 MHz and k = 2 over k = 4, because their GPU energy is equal and they finish sooner.

---

## 6. A second model size (F4)

**Why model size instead of another GPU:** FP8's saving depends only on the KV share of the bytes each step reads, KV ÷ (W + KV). A different GPU changes how large that share can grow (memory size) and the joules per byte, but not the formula. A different model changes W and KV bytes per token directly, on the GPU whose constants we trust.

**Why 7B and not 1.5B** *(our call; one model fits the budget)*:
- It moves the KV share in the opposite direction from FP8's best case, so it is the harder test.
- It is the more realistic size for a coding assistant.
- It makes the sharper draft-model prediction: the 0.5B draft is relatively cheaper next to a bigger target.

| Model | Weight bytes W | KV bytes per token | Predicted FP8 ratio at 16k × 16 | at 32k × 4 | Measured? |
|---|---|---|---|---|---|
| Qwen2.5-Coder-1.5B | ≈ 3.09 GB | 28 × 2 × 2 × 128 × 2 = 28,672 | 0.65 | 0.73 | Predicted only |
| Qwen2.5-Coder-3B (Eval 2) | 6.17 GB | 36,864 | 0.698 (measured 0.722) | 0.783 (measured 0.788) | Yes |
| Qwen2.5-Coder-7B | ≈ 15.2 GB | 28 × 2 × 4 × 128 × 2 = 57,344 | 0.75 | 0.84 | **E4** |

These are the plain-formula values. The registered predictions will add the fitted intercept, and the architecture numbers will be checked against the 7B `config.json` in E0.

**Draft-model prediction for 7B:** the draft step cost relative to a 7B step is smaller, because the 0.5B draft takes the same absolute time and a 7B step reads about 2.5× more bytes. So C_step for draft k = 2 is about 1.3, against 1.77 on 3B, and the draft model should save more on 7B than on 3B at the same acceptance.

The poster also gets a **predicted-only** table for the 1.5B model and for other GPUs (for example H100 80 GB, L40S 48 GB), giving the largest KV share each can hold and the FP8 saving that implies, labelled as untested.

---

## 7. Evaluation design (baseline vs proposed)

### 7.1 Traffic

**Mixes** (shares of requests). They are chosen so the best *fixed* setting differs between M1 and M3, because that is the situation the policy is for. M2 is held out from all tuning.

| Mix | edit_full | edit_diff | gen | long_edit | repo_qa | Role | Expected best fixed setting |
|---|---|---|---|---|---|---|---|
| M1 edit-heavy | 50 | 10 | 15 | 15 | 10 | Measured | Prompt lookup k = 8 |
| M3 generation and long-context heavy | 10 | 10 | 35 | 25 | 20 | Measured | Draft model |
| M2 held out | 25 | 20 | 25 | 15 | 15 | Measured for stock and policy only; no tuning | Unclear: this is the point |

**One load level, measured** *(our call)*: **50% of stock's throughput at batch 16**, measured in session A.
- Why batch 16: calibration covers batches 1 and 16. At stock's saturation point the policy would operate where its model was never fitted.
- Why 50%: it keeps typical batches inside 1–16 for both stock and the policy.
- The low and high loads are simulated only, labelled as such, and anchored on this measured point.

**Same requests for every system:** in each repeat, every system gets the same requests at the same times. Seeds differ between repeats, so the ± includes workload variety, which Eval 2's did not.

**Calibration and evaluation tasks are kept apart** *(our call)*:
- Acceptance priors are fitted on the **even-numbered tasks** of each source; E10 traces draw only from the **odd-numbered tasks**.
- The hardware constants (step cost, bytes, clock) are fitted on all tasks: they describe the GPU, not the traffic.

**Repeats of a task within a trace:** a task may appear more than once. Each request carries a unique vLLM `cache_salt`, so a repeat is never served from the prefix cache. If `cache_salt` is missing in vLLM 0.32 (checked in E0), a unique comment line is prepended instead.

**Prefix caching on everywhere** (vLLM's default), with the cache salt above.

**Trace length:** 4 minutes of arrivals, plus drain *(our call; 6 minutes in the first draft)*. At 50% load that is still about 100–200 requests per trace, enough for p90 latency with a bootstrap interval.

### 7.2 Systems compared

| System | What it is | Why it is in |
|---|---|---|
| S0 Stock | vLLM defaults: no speculation, automatic KV dtype, vLLM's own kernel choice (recorded), default clocks, one engine. **The one exception: weights in fp16, as in every Eval 1 and Eval 2 measurement** *(our call)*. vLLM's default for Qwen2.5 would be bf16, which would make test results and energy ratios compare different arithmetic | The baseline the grading asks for |
| S1 Best fixed | The single setting with the lowest predicted energy for that mix (from E1 and Eval 2 cells) that also meets the latency target, chosen in hindsight | The strongest non-adaptive alternative. Beating it is the real claim |
| S2 Policy | §5 (no FP8) | The proposed system |
| S3 Per-type oracle | Each type gets its best *measured* setting, with hindsight, through the same pool and dispatcher | The ceiling for a static per-type choice |

On M2 (held out) only S0 and S2 run, because M2 exists to test generalisation, not to rank the alternatives.

Eco mode (FP8) is **simulated only** *(our call, forced by the budget)*. It goes in the poster's appendix column with E2's measured FP8 cells as its anchor.

### 7.3 What is reported

- **GPU energy per request and per output token.** Measured from the NVML counter over the whole trace, padded with measured idle power to a common end time, so a system is neither rewarded nor penalised for finishing at a different moment.
- **Latency:** time to first token and end-to-end, p50 and p90; share of requests meeting their target.
- **Tests passed** (`edit_full`, `edit_diff`, `gen`, `long_edit`), with a paired sign test per task against stock. Scored locally on CPU after rsync, so it costs no GPU time.
- **Whole-system energy sweep** (§5.8).
- **Every decision the policy made**, with its prediction and the measured outcome, giving the prediction error per window.
- **How quickly the correction reacted on `edit_diff`:** windows until it re-chose, and the energy that cost.

**Statistics:**
- Ratios against stock, paired within each repeat; 95% interval over 3 repeats.
- Latency percentiles with a bootstrap over requests.
- Gap to the oracle = (E_policy − E_oracle) ÷ E_oracle.

### 7.4 The claims, made testable

Written as pre-registered predictions in `docs/eval3/predictions.md`. Their numbers come from the simulator after calibration. They are **pushed to GitHub before session C**, so the GitHub timestamp is external; this fixes Eval 2's ERRATA item 2.

1. S2 ≤ S0 in energy for M1, M2 and M3 (one-sided, with interval).
2. S2 < S1 on M1 and M3. The predicted gain comes from the simulator, with a tolerance set from the calibration error.
3. S2 within X% of S3. X is set by the simulator before the run.
4. S2 passes the same tests as S0 (sign test, no significant loss).
5. S2's p90 latency ≤ S0's p90 × the latency target factor (§13).
6. The predictor's per-window energy error has a median within ±10%.
7. On `edit_diff`, the correction re-chooses within N windows. N is set by the simulator.
8. The 7B predictions (§6) and the F3 mechanism predictions (§5.5), as two-sided tests with tolerances. These are pushed before session B.

---

## 8. Work plan

### 8.1 Free analyses (no GPU, from data already on disk)

These run in week 1, while the policy is being built. They give the feedback answers their backbone before any GPU time is spent.

| ID | Analysis | Data | Answers |
|---|---|---|---|
| A0 | Prefill/decode energy-share map over prompt length × output length × batch; where prefill takes over | Eval 1 fill phases (2k/8k/32k × b1/16/32, 16-bit and FP8), decode b1/4/16/64, capacity run | F1 |
| A1 | Speculation × FP8 gap recomputed with tokens per step measured under FP8 | Eval 2 E3b (2 repeats) | F3, first pass |
| A2 | Whole-system energy for every Eval 2 cell over a host-power sweep; break-even host power for 1545 vs 1800 MHz and draft k = 4 vs k = 2 | Eval 2 wall times and energies | F2, first pass |
| A3 | Per-task acceptance vs true file overlap | Eval 2 batch-1 outputs and timings, CanItEdit `before`/`after` | Predicting acceptance (handoff open item 4) |
| A4 | Predictor fitted on Eval 2 alone; leave-one-cell-out error | Eval 2 E2, E3, E3b, E4 | How far the model gets without new data; sets which E1 cells matter most |
| A5 | Simulator built and checked against Eval 2's recorded runs; headroom re-estimated for M1–M3 | All of the above | Sets the predictions and the window length before any GPU time |

### 8.2 GPU stages

Stage names follow Eval 2's pattern (`eval3.py --stages 6p,...`).

| ID | Stage | Question | Design | Why this design | GPU-h |
|---|---|---|---|---|---|
| **E0** | `6p` preflight + bring-up | Does everything the plan assumes exist, and does the pool run? | Build workloads; check RAPL; check the `vllm serve` speculation counters and `cache_salt`; start the 3-engine pool; time 20 clock switches; one setting offline vs served (2 repeats); measure stock's batch-16 throughput per mix (sets the load); a 2-minute smoke trace through the policy; read the 7B `config.json` | Everything that could cost hours later is checked here, before sessions B and C | 1.6 |
| **E1** | `6a` calibration | Constants for the types Eval 2 never ran | `gen`, `long_edit`: {none, prompt lookup k = 8, draft k = 2}; `repo_qa`: {none, draft k = 2}; `edit_full` on FlashInfer: {none, prompt lookup k = 8, draft k = 2}, to link with Eval 2's Triton cells. FlashInfer, 16-bit KV, default clock; batch-1 and batch-16 phases; **even-numbered tasks only**; 2 repeats. k = 4 variants, clocks and FP8 come from the model, anchored on Eval 2 | 11 settings × 2 repeats instead of 12 settings × 5 types × 2. The model supplies the rest, and A4 shows where it is weakest | 1.5 |
| **E2** | `6b` factorial (F3) | Do levers multiply at long context, and where not, why? | {none, draft k = 2} × {16-bit, FP8} × {default, 1545} = 8 cells at 16k × 16 (Eval 2's windows), 2 new repeats; pooled with E3b's 2 repeats for the 5 cells E3b already has (ratios are paired within each session). Plus 2 short Nsight Systems timelines (draft k = 2 at default and 1545 MHz) | The only missing part of the factorial. Short edits already have speculation × clock (Eval 2 E4), and FP8 does nothing there. 16k × 16 had the tightest Eval 2 intervals | 1.0 |
| **E3** | `6c` prefill under a clock (F1) | Does a lower clock save prefill energy at long prompts too? | Prefill phases at L_in ∈ {2k, 16k, 32k} × batch {1, 16} at 1545 MHz; 2 repeats. The default-clock points come from Eval 1 | Eval 1 has long prefill only at the default clock, and clock vs prefill only at 2k. This decides the `repo_qa` rule | 0.25 |
| **E4** | `6d` 7B model (F4) | Do the pre-registered ratios hold at a lower KV share? | FP8 vs 16-bit at {16k × 16, 32k × 4} (one engine per KV setting, 2 phases); {none, draft k = 2} on 40 `edit_full` tasks at batch 1. 2 repeats | One new point on the KV-share axis, and the draft-model prediction, at the smallest size that tests both | 0.8 |
| **E5** | `6f` one Eval 2 gap | Prompt lookup k = 8 with a clock | k = 8 at 1800 MHz on `edit_full`, 2 repeats | The policy's most likely choice for edits was never measured with a clock (estimated 0.24×). Every other Eval 2 gap goes to §10 | 0.1 |
| **E6** | in every stage | Host energy (F2) | CPU time of every process (psutil, 100 ms), and RAPL if present, logged with every unit and trace | Instrumentation only | 0 |
| **E10** | `6h` policy evaluation | Baseline vs proposed | 4 systems × {M1, M3} × 3 repeats, 50% load; plus S0 and S2 on M2 × 3 repeats. A fresh engine pool per (system, repeat); M1 and M3 run in shuffled order inside it | The grading's main question, at the smallest size that still shows the best fixed setting flipping between mixes, plus a held-out check | 3.3 |
| **E11** | `6i` one online ablation | Does the online correction matter when acceptance is wrong? | S2 without correction, on M1, 3 repeats. The other ablations (no interaction terms, no prefill term, wrong type tags, window length, latency target) run in the simulator | Correction is the one part whose value depends on live acceptance, which the simulator cannot be trusted to reproduce | 0.35 |
| **E12** | `6k` profiling | What does the policy itself cost, and where does its time go? | Nsight Systems over one M1 trace (window switches, idle gaps, clock changes) | The "profiling" grading item, applied to the proposed system | 0.2 |
| **E13** | demo | Live demo on the day, and its recorded fallback | The fallback replay is recorded from E10's traces (free). The live demo needs one short session: 10 `edit_full` tasks, stock then policy | Handoff §7 | 0.5 (incl. setup) |

---

## 9. Budget and timeline

### 9.1 GPU time by session

Unit times come from Eval 2's raw logs: a unit takes 3–6 minutes, including a 16–33 s engine load (up to 90 s with FP8). Session setup is about 0.3 h each.

| Session | When | Contents | GPU-hours |
|---|---|---|---|
| **A** bring-up | End of week 1 | Setup 0.3 + E0 1.6 | **1.9** |
| **B** calibration and feedback | Week 2 | Setup 0.3 + E1 1.5 + E2 1.0 + E3 0.25 + E4 0.8 + E5 0.1 | **3.95** |
| **C** evaluation | Week 3 | Setup 0.3 + E10 3.3 + E11 0.35 + E12 0.2 | **4.15** |
| **D** live demo | Eval 3 day | Setup + 10-task demo | **0.5** |
| **Planned total** | | | **≈ 10.5** |
| **Reserve** | | | **≈ 1.5** |

### 9.2 How long each session runs

- **Session A** (about 2 hours) is attended throughout. It is the bring-up session, and the decision to switch to the fallback (§5.7) is taken here, at the latest 1 hour in.
- **Sessions B and C** (about 4 hours each) run unattended under the Eval 2 drivers, with markers, resume and a deadline guard. Rsync after every stage.
- **Session D** (about 30 minutes) is on the Eval 3 day.

In total, about 10.5 hours of GPU wall time over four sessions, spread across three weeks plus the demo day.

### 9.3 If the reserve is used up early

Cut in this order. Each step names what replaces the cut part.
1. E11: the ablation is then simulated only.
2. E4's draft-model cells: keep FP8, the F4 core.
3. E10's oracle (S3): the oracle is then simulated from the measured cells.
4. E3: the clock-prefill rule then rests on Eval 1's 2k point.

**Never cut:** E0, E1, E2, and E10's S0 / S1 / S2 on M1 and M3.

### 9.4 Calendar

The Eval 3 date is not fixed in this document. The calendar assumes about three and a half weeks from 2026-12-04.

| Week | Work without GPU | GPU |
|---|---|---|
| W1 (Dec 4–10) | A0–A5; workload builders (`gen`, `edit_diff`, `long_edit`, `repo_qa`); predictor, rules, simulator; fake `vllm serve` for tests; pass-rate extensions for HumanEval and SEARCH/REPLACE | Session A at the end of the week |
| W2 (Dec 11–17) | Write and **push** the F3, F4 and E1 predictions before session B; fit constants after it | Session B |
| W3 (Dec 18–24) | Freeze the policy (git tag, pushed); simulator predictions for E10 and E11, **pushed before session C**; analysis | Session C |
| W4 (Dec 25–31) | Analysis, simulated sweeps, poster, demo, viva preparation | Reserve only |

---

## 10. What the 12-hour budget cut, and how each is covered

| Cut from the first draft | Covered by | Stated on the poster as |
|---|---|---|
| Coder-1.5B model | Predicted-only row (§6) | Predicted, not measured |
| Calibrating `edit_diff` | It becomes the uncalibrated type that tests online correction | Measured inside E10 |
| Low and high loads | Simulated around the measured 50% point | Simulated |
| Eco mode (FP8) in the live evaluation | Simulated, anchored on E2's measured FP8 cells | Simulated |
| Running engines at the same time | Exclusive windows only | Limitation |
| Batch-64 extrapolation | – | Policy validated up to batch 16 |
| Separate robustness traces (drift, wrong tags) | Drift tested by `edit_diff` inside E10; wrong tags simulated | Measured / simulated |
| Boundary-layer FP8 tests and energy | – | Open, perplexity-only (as in Eval 2) |
| Nsight Systems of FlashInfer without speculation | – | Open (Eval 2 Q&A item 7) |
| Re-running E2b's shared-context cells to 3 repeats | – | Preliminary, n = 1 (as in Eval 2) |
| k = 4 draft and lookup variants for the new types | Model-predicted from Eval 2 constants | Predicted |
| MBPP as a second generation source | 4-minute traces need fewer requests; cache salt allows repeats | – |

---

## 11. Deliverables

- `colab_g4/policy/`: predictor, rules, selection, pool, dispatcher, simulator, with unit tests (fake vLLM and a fake `vllm serve`).
- `colab_g4/eval3.py`, `colab_g4/workload_eval3.py`, `colab_g4/analyze_eval3.py`; `analysis/a10_*.py` to `a15_*.py` for A0–A5.
- `docs/eval3/predictions.md` (+ `.json`), pushed before sessions B and C; `docs/eval3/ERRATA.md` for any change.
- `docs/eval3/policy_constants.json`: every fitted constant, with the units it came from.
- `results/rtxpro6000_g4_eval3/`, checksum-verified.
- **Poster figures:**
  - energy vs latency for S0–S3 on M1 and M3, with the simulated frontier;
  - J per request and tests passed, as bar charts;
  - the prefill/decode share map;
  - interaction terms with intervals;
  - predicted vs measured for 7B;
  - the policy diagram;
  - the correction reacting on `edit_diff`;
  - the policy's own profile.

  Measured and simulated values are visibly different (solid vs hatched).
- **Demo:** a terminal dashboard with the live watts trace, a joule counter and the policy's decision log ("edit_full → lookup k = 8 at 1800 MHz, predicted 0.27×"); a recorded replay from E10 as fallback.

---

## 12. Who owns what (viva and commits)

| Member | Owns | Stages | Viva concepts |
|---|---|---|---|
| Devansh Varshney | **Actuator and system energy**: clock control in the dispatcher, the sampler and per-window attribution, host energy and RAPL (F2), the policy profile | A2, E0, E6, E12, E13 | Prefill/decode power asymmetry, DVFS (dynamic voltage and frequency scaling) and static power, why caps don't bind decode, whole-system energy |
| Paarth Jindal | **Bytes and kernels**: bytes model, prefill term and share map (F1), 7B predictions (F4), FP8 rules, interaction profiles | A0, E2 (FP8 and timelines), E3, E4 | Memory-bound decode, KV share, FP8's quality cost, attention kernels |
| Aryan Chaudhary | **Predictor and choice**: speculation model, acceptance and correction, interaction fit (F3), selection, simulator | A1, A3, A4, A5, E1, E2 (fit), E11 | Draft model vs prompt lookup, acceptance and step cost, losslessness, why the workload decides |
| Shared | Pool and router, E10, poster, demo | E10 | – |

All three build in parallel from week 1. Interfaces are fixed first, so nobody waits on anybody: the constants file format, the predictor's function signature, and the dispatcher's clock and energy hooks. Each member commits their own parts from their own GitHub account, in small commits that name the experiment.

---

## 13. Decisions for the team before building

1. **Latency target.** Recommended: **1.2× stock's p90 per type**. Exclusive windows make some requests wait for their type's turn, and with concurrent engines cut there is nothing to absorb that wait. At 1.0× the policy may be forced back toward stock settings, which would hide the energy result behind a scheduling cost. The simulator will show the full frontier either way.
2. **The Eval 3 date**, to fix the calendar in §9.4.

## 14. Left to the builder

- Exact memory fractions per pool engine.
- Wording of the `repo_qa` questions and the HumanEval prompt template.
- Plot styling: reuse `analysis/_style.py`.
- How the simulator models queueing, as long as it is checked against E10.
- Which 40 tasks E4 uses: the first 40 odd-numbered tasks, unless a better reason appears.

## 15. Risks

| Risk | Likelihood | Effect | Mitigation |
|---|---|---|---|
| The `vllm serve` pool will not run, or bring-up overruns session A | Medium | Biggest threat to the budget | End-to-end tests on a fake server before A; switch to the window-replay fallback (§5.7) at most 1 hour into A |
| Server-mode energy differs from offline | Low–medium | Constants off | E0 checks it; E1 then runs in server mode at the same cost |
| RAPL unavailable on the VM | High | F2 only bounded | Utilisation-based estimate plus the host-power sweep; say so plainly |
| 2 repeats in E1 too noisy for the fit | Low | Wider predictor error | Eval 2's edit intervals were within ±0.02 at 3 repeats; reserve can add a third repeat to the worst cells |
| SEARCH/REPLACE or HumanEval formatting fails often | Medium | Low pass rates | Fair across settings; report the format-failure rate |
| Exclusive windows make latency worse than the target | Medium | Claim 5 fails | Window length tuned in the simulator; the 1.2× target (§13); report the frontier |
| The policy beats S1 by less than the noise | Medium | Weak headline | Then the result is "matches the best fixed setting without knowing the mix in advance", which M2 tests. Report honestly |
| A Colab session is interrupted | Medium | Lost hours | Markers, resume, rsync after every stage; the deadline guard skips units that would overrun |
