# Eval 2 experiment design

The design written before the Eval 2 GPU run (2026-11-17): why each experiment was chosen, the decisions taken, the planned run order and budget, and the risks. It is kept as written. What actually happened is in [PROJECT_HANDOFF.md](../../PROJECT_HANDOFF.md), and every change from this plan (moved thresholds, mid-run additions, the dropped E5) is listed in [ERRATA.md](ERRATA.md). In particular, the predictions were checksummed before the run but first committed after it.

Team01 · written 2026-11-17 · status: **draft, awaiting team approval**

## 1. Why this run exists

Evaluation 2 is in the Nov 9–21 window: a 10-minute talk plus 5 minutes of questions. It is marked on four criteria:

| Criterion | Marks | What we must show |
|---|---|---|
| Implementation & Progress | 8 | What we built, and what is **new since Eval 1** |
| Initial Results & Analysis | 8 | Results against the baseline, and what we learned from profiling |
| Comparisons / Trade-offs / Ablations | 8 | The ablations promised on Eval 1 slide 9 |
| Presentation & Technical Clarity | 6 | One clear story, consistent numbers, and an explanation behind every result |

There have been no new runs since Eval 1 (Oct 26). Eval 1 promised the following on slides 9–10:

- a code-editing workload with a quality metric;
- a draft-length ablation;
- a Triton vs FlashInfer comparison;
- cap vs clock at matched power;
- average vs p99 power;
- the best combined stack under a locked clock.

Eval 1 lost marks on communication: too many numbers per slide, three competing framings, and baseline values that disagree across slides.

**Thesis for Eval 2, in one sentence:** *Decode is where LLM energy goes; on code-editing workloads we measured which lever cuts joules per token, explained each result from first principles (bytes moved, acceptance rate, clock/voltage), and showed where each lever stops working.*

## 2. Decisions

| # | Decision | Reason |
|---|---|---|
| D1 | **Target model: `Qwen/Qwen2.5-Coder-3B-Instruct`. Draft: `Qwen/Qwen2.5-Coder-0.5B-Instruct`.** | The project focus is coding assistants. The configs are identical to Qwen2.5-3B/0.5B (36 layers, hidden 2048, 16 Q / 2 KV heads, vocab 151936; checked on HF 2026-11-17), so bytes per decode step and all Eval 1 mechanisms carry over. E1 shows this empirically. |
| D2 | **Code-edit workload: CanItEdit** (`nuprl/CanItEdit`, 105 Python edit problems; fields `before`, `after`, `instruction_descriptive`, `tests`). | It is a real edit task with hidden tests, so quality is a **test pass rate**, not perplexity. The model must rewrite the whole file, so the output copies most of the input, which is the case n-gram speculation is built for. |
| D3 | **Long code context: CPython standard-library source**, taken from the venv's own uv-managed Python. | The source is millions of tokens of real repository code, with no download, no gating and no licence issue. It replaces the Gutenberg books for long-context runs. |
| D4 | **One Colab G4 session** (RTX PRO 6000, about 8.9 CU/h): about 8 h and about **70 CU** of the 136.23 left. That leaves about 65 CU (about 7 h) in reserve for one retry. Stages run in priority order, so a partial run is still useful. | This is Option 1, chosen by the team. The team has 12–15 h of G4 compute before the presentation, so E2 keeps 3 repeats, E4 grows, and E5 is added. |
| D7 | **Pin the Eval 1 software stack:** vLLM 0.32.0, torch 2.13.0+cu132, flashinfer 0.7.0.post1, transformers 5.19.0, from `results/rtxpro6000_g4/env/pip_freeze.txt`. If the pin fails to install, fall back to the latest version and record it. *(My call.)* | E1 and the E3 reproduction then test the model and the backend, not a version change. |
| D8 | **In-session control:** E1 also runs Qwen2.5-3B-Instruct. A miss outside the ±3% band is **reported, never blocking**. *(My call.)* | This separates "the model differs" from "the VM differs". The ±3% band is close to the noise already seen between runs (1.505 vs 1.468 J). |
| D5 | **Every experiment is pre-registered.** `docs/eval2/predictions.md` is written and committed **before** the run, with a numeric prediction and its derivation from existing data. | Each slide then reads "we predicted X because of mechanism M, we measured Y". This answers the clarity criterion and the team's goal that every result has an explanation. |
| D6 | **The harness is extended, not rewritten.** New stages (`5*`) go in `colab_g4/run.py`, a new `edit` phase kind goes in `probe.py`, and the new workloads go in `workload.py`. Resumable units, NVML sampling and markers stay as they are. | The harness is proven: 452 files, checksum-verified. |

## 3. GPU experiments (the new Colab session)

All GPU experiments share these settings unless a card says otherwise:

- FP16 weights;
- the TRITON_ATTN backend, pinned;
- prefix caching on;
- `max_model_len` 32768, `gpu_mem` 0.92;
- 45 s thermal warm-up;
- NVML sampling every 20 ms;
- energy-counter J/token;
- a fresh engine per unit, with the order of units shuffled within each repeat.

Ratios are paired against `none/fp16kv` from the same repeat.

### E1: Model-swap anchor (stage `5a`, about 25 min, both models)

- **Question:** Does switching to Coder-3B change the energy physics?
- **Mechanism:** The two models have the same shapes, so each decode step reads the same 6.17 GB of weights.
- **Prediction:** decode_b1 J/token within ±3% of Qwen2.5-3B (1.47 J, stage 1b cap 600); prefill/decode_b1 power ratio 2.1 ± 0.1.
- **Design:** prefill_2k, decode_b1 and decode_b16, 30 s each, 3 repeats, FP16 KV, default power. It runs for **both** Coder-3B and Qwen2.5-3B, in paired, shuffled order (6 units).
- **Figure:** none. It is one sentence on the methods slide: "same physics, verified".

### E3: The long-context speculation slowdown, Triton vs FlashInfer (stage `5b`, about 60 min)

- **Question:** At 32k context, speculation was 2–4× *worse* in Eval 1 (ctx_b4_32k: ngram 2.28×, draft 2.04× J/token), with the GPU 100% busy at half power. Is that a property of speculation, or of the Triton attention kernel?
- **Mechanism (hypothesis):** Verify sends k+1 query tokens per sequence. The Triton kernel may switch from its decode path (one query, split across the KV) to a prefill-style path that parallelises over query tokens. With only 2 KV heads at batch 4, that path would launch very few thread blocks and leave most SMs idle. "Busy 100% at half power" is the signature of a GPU kept busy by a few small blocks.
- **Prediction:**
  - On FLASHINFER, speculation at 32k is no worse than baseline: J/token ≤ 1.0×.
  - On TRITON, the slowdown is ≥ 2× again.
  - The nsys kernel table attributes most of the extra time to the attention kernel.
- **Design:**
  - Cells: {none, ngram k=4, draft k=2} × {TRITON_ATTN, FLASHINFER}, all FP16 KV, 2 repeats (12 units).
  - Phases: ctx_b4_32k and ctx_b16_16k on stdlib code context, 15 s decode each.
- **Figures:**
  - grouped bars of J/token vs none, for each backend;
  - a kernel-time breakdown from the profiling units P2.
- **Feeds:** the backend choice for E2b. A rule in code picks the backend with the lowest draft J/token at ctx_b4_32k.

### P: Profiling (stage `5c`, about 25 min): the "what profiling taught us" slide

- **P1, Nsight Compute on decode.** Covers decode_b1 at 2k context, plus one draft-verify step, with `enforce_eager`. The capture is NVTX-filtered to the decode range, so prefill kernels don't exhaust the kernel limit as they did in the Eval 1 capture.
  - **Metrics:** `dram__throughput` %, `sm__throughput` %, DRAM bytes, kernel time.
  - **Prediction:** the weight GEMMs reach ≥ 70% of peak DRAM throughput and ≤ 25% of SM throughput. That gives a *measured* memory-bound result, replacing the inferred one from Eval 1.
  - **Figure:** a roofline with prefill, decode b1, decode b16 and the verify step placed on it.
- **P2, Nsight Systems kernel summary.** Covers one ctx_b4_32k draft-speculation window on each backend.
  - **Prediction:** the attention-kernel share of GPU time is much larger on Triton than on FlashInfer.
- **Fallback:** if ncu is denied (`ERR_NVGPUCTRPERM`), keep nsys only and state it. Week-1 showed ncu works on Colab.

### E2: Code-editing grid, the headline new result (stage `5d`, about 2 h 50 min)

- **Question:** On the workload a coding assistant actually runs, which lever cuts J/token, and at what cost in quality?
- **Mechanisms:**
  - (a) An edited file copies most of its input, so n-gram lookups hit often. **Eval 1 predicted:** acceptance rises from 3% on chat toward the ~80% we saw on copy tasks.
  - (b) Tokens per verify step = (1 − α^(k+1)) / (1 − α), where α is the per-token acceptance probability, and each step costs about one decode step plus k draft steps. This gives a predicted J/token for each k.
  - (c) At about 1–2k-token files, the KV cache is ≤ 5% of the bytes per step, so FP8 KV should do nothing (Eval 1: 1.00× at 2k).
- **Predictions:**
  - n-gram k=4 acceptance ≥ 0.5, J/token ≤ 0.6× at b1.
  - draft k=2 J/token about 0.8× (as on chat). draft k=4 is better than k=2 only if α ≥ about 0.7.
  - FP8 J/token is 1.00 ± 0.03×.
  - At b16 the speculation savings shrink, because batching already amortises the weight reads.
  - Test pass rate is identical for FP16-KV speculation, which is lossless under greedy decoding, and may move for FP8.
- **Design:**
  - Cells (7): none, ngram k=4, ngram k=8, draft k=2, draft k=4 (all FP16 KV), plus none/FP8 and ngram k=4/FP8. 3 repeats, 21 units.
  - Phases per unit:
    - `edit_b1`: 105 problems, batch 1, greedy, max 2048 tokens, outputs kept;
    - `edit_b16`: the same 105, batch 16.
  - Prompt: the chat template with the instruction and the full `before` file, asking for the complete revised file in one code block.
- **Quality:**
  - **Pass rate:** after the GPU stages, each cell's greedy outputs are run against `tests` in a subprocess with a timeout on the VM's CPU, using system Python.
  - **Lossless share:** the fraction of outputs identical to `none/fp16kv`.
- **Metrics:** J/token, **J per edit** (energy per solved request, the user-facing unit), tok/s, acceptance, mean accepted length, pass rate.
- **Figures:**
  - a J/token bar chart with the predicted value marked;
  - predicted vs measured J/token over k;
  - a J/edit vs latency trade-off scatter.

### E2b: Long-context code editing (stage `5e`, about 25 min, conditional)

- **Question:** Does the edit result survive realistic repository context?
- **Design:**
  - 16k tokens of stdlib code as "repository context", then the target file and the instruction.
  - **All problems share the same 16k context**, as in an IDE session on one repo. It is prefilled once, in a separate `_fill` phase, and then served from the prefix cache. *(My call.)*
  - J/token is reported for decode only. J per edit is reported twice: with and without the one-time context prefill amortised over the 32 edits.
  - 32 problems, batch 4, cells {none, ngram k=4, draft k=2} on the backend chosen by E3, 1 repeat.
- **Prediction:** n-gram still helps if E3 found a fast backend, and hurts if it didn't.
- **Status:** labelled preliminary (n=1) on the slide.

### E4: Speculation under a locked clock (stage `5f`, about 90 min)

- **Question:** Do speculation and clock locking stack on code edits, as they did on chat (0.585×, n=2)?
- **Mechanism:** Clock locking cuts *power*, from lower voltage. Speculation cuts *time*, with fewer full decode steps. They act on different factors of J = P × t, so they should multiply.
- **Prediction:** best spec cell at 1545 MHz ≈ (spec ratio) × 0.84.
- **Design:** cells {none, ngram k=4, draft k=2} FP16 KV × {1800, 1545 MHz}, `edit_b1` only, 3 repeats (18 units). The 600 W references come from E2.
- **Figure:** a stacking bar showing hardware lever × software lever = combined, predicted vs measured.

### E5: Fixing FP8's quality cost (stage `5g`, about 30 min, conditional on preflight)

- **Question:** In Eval 1, FP8 KV cost perplexity ×1.07 on short text and ×1.24 at 32k. Is that from vLLM's default scale of 1.0, rather than from FP8 itself?
- **Mechanism:**
  - With no calibration, K and V are cast to FP8 with a unit scale.
  - Values outside FP8's range clip, and small values lose precision.
  - `calculate_kv_scales=True` computes per-tensor scales from the data.
- **Prediction:** with computed scales, PPL is ×1.03 or better at both 2k and 32k, and CanItEdit pass rate returns to within 1 problem of FP16. J/token is unchanged, since only the scales change.
- **Design:**
  - Cells: {FP8 default, FP8 + `calculate_kv_scales`}.
  - Phases: WikiText-2 PPL, long PPL at 2k/8k/32k on stdlib code, and `edit_b1`.
  - 1 repeat for quality (deterministic) plus energy from `edit_b1`.
- **Preflight:** an engine start with the flag. If vLLM 0.32 rejects or ignores it, E5 is dropped and moves to the remaining-plan slide.

### Run order and budget

| Order | Stage | Approx. min | Cumulative CU |
|---|---|---|---|
| 0 | Setup, then the preflight. Setup: pinned install and downloading 4 models. Preflight: workload build, FlashInfer+spec check, ncu permission check, `calculate_kv_scales` check, Coder smoke test. | 35 | 5 |
| 1 | E1 anchor, both models (`5a`) | 25 | 9 |
| 2 | E3 backend diagnostic (`5b`) | 60 | 18 |
| 3 | Profiling P1, P2 (`5c`) | 25 | 22 |
| 4 | E2 code-edit grid (`5d`) | 170 | 47 |
| 5 | E2b long-context edit (`5e`) | 25 | 51 |
| 6 | E4 clock stacking (`5f`) | 90 | 64 |
| 7 | E5 FP8 scales (`5g`) | 30 | 69 |
| 8 | Pass-rate tests (CPU), rsync, checksum, `colab stop` | 15 | 71 |

- **Revised after the code review:** profiling (`5c`) runs **last**, after the pass-rate scoring. An Nsight clock lock or hang then cannot touch any measurement stage. If `5c` fails, it is fixed and re-run on its own in the still-open session.
- A `PAA_DEADLINE` guard skips units that would overrun.
- The run order puts the most important new results first: E3 (profiling story) and E2 (headline).
- If the run is cut short, E5, E4 and E2b are dropped, in that order.
- Partial results are rsynced to the Mac after each stage, so analysis and figures can start while the run continues.
- **The fake-vLLM dry-run mode has to be rebuilt.** It isn't in the repo, so it is part of the harness work. A `fake_vllm` stub package on `PYTHONPATH` returns plausible outputs and metrics. Every new stage then runs end to end locally with `PAA_TIME_SCALE=0.02` before the session starts.

## 4. Free analyses (no GPU, from data already on disk)

| ID | Analysis | Answers |
|---|---|---|
| A1 | One 20 ms power trace, prefill spike next to decode plateau (stage 1 trace) | The POLCA asymmetry in one picture |
| A2 | Cap vs clock at matched power. Prefill: cap 300 W (300 W, 0.750× J, 0.669× speed) vs clk 1545 (328 W, 0.777×, 0.704×). Decode: **cannot be capped**, because the minimum cap (300 W) is above decode's draw (about 285 W). | The Eval 1 promise; explains why caps never touch decode |
| A3 | Peak and p99 power vs steady power for every phase, from the traces (prefill peaks at about 649 W under a 600 W cap) | The Eval 1 "average vs p99 power" promise; the oversubscription-relevant number |
| A4 | Oversubscription calculator: GPUs per fixed power budget, from each config's measured p99 power and throughput | Turns J/token into POLCA's currency |
| A5 | Bytes-moved model: J/token ≈ static + e_byte × (weights + KV bytes), fitted on stage 2. The script is committed. | Reproduces the deck's 290 pJ/byte; predicts FP8 savings |
| A6 | Scripts for every Eval 1 deck number that currently has none (ncu table, floor/dynamic split, GPU-busy %) | "Show me" questions |
| A7 | One canonical baseline table per GPU, stating the backend, vLLM version, model and n | Removes the 2.10/2.14 and 1.505/1.468 confusion |

## 5. Deliverables

- `docs/eval2/predictions.md`: pre-registered predictions, committed before the run.
- Harness changes in `colab_g4/`, dry-run locally with the fake-vLLM mode before the session.
- `results/rtxpro6000_g4_eval2/`: raw data, checksum-verified.
- `analysis/`: one script per figure, regenerating every number on the slides.
- **Experiment cards** (`docs/eval2/cards.md`): Question → Mechanism → Prediction → Result → Verdict → Figure, one per experiment. This is the deck outline.
- The Eval 2 deck, about 10 slides. Proposed flow:
  1. thesis;
  2. promised → delivered;
  3. what we built;
  4. baseline and physics;
  5. code-edit result;
  6. the k model;
  7. profiling / backend story;
  8. stacking and trade-off;
  9. remaining plan;
  10. summary.

## 6. Non-goals (moved to the final evaluation)

- offline-calibrated FP8 KV scales (LLM Compressor); the on-the-fly version is E5;
- n=5 confirmation of the combined stack;
- the A100 check;
- AWQ;
- anything on turing (it stays idle).


## 7. Risks

| Risk | Mitigation |
|---|---|
| FlashInfer + speculation fails to start on vLLM 0.32 | The preflight detects it. E3 becomes Triton-only plus nsys, and that result is reported. |
| ncu denied on the Colab VM | nsys only. The bandwidth-derived memory-bound argument stays, labelled as derived. |
| CanItEdit tests need libraries missing from the VM's system Python | Report pass rate on the runnable subset and state its size. |
| Edits shorter or longer than estimated, which changes stage time | The deadline guard plus priority order. E2 repeats can be cut to 2. |
| The Coder model breaks the anchor (E1 off by > 3%) | That is a finding in itself. Investigate before the E2 ratios are compared with Eval 1. |

