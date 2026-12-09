# Joules per Code Edit

**Energy-aware LLM serving: measuring, explaining and choosing the settings that cut the GPU energy of each request.**

Team01 · Programming AI Accelerators · Devansh Varshney, Aryan Chaudhary, Paarth Jindal

How much GPU energy does a language model spend per request, and which serving settings ("levers") cut it without changing the model or its answers? We study five levers in stock, unmodified **vLLM**:

- **speculative decoding**: prompt lookup (n-gram) or a small draft model;
- **FP8 KV cache**;
- **attention kernel**: Triton or FlashInfer;
- **locked SM clock**;
- **power cap**.

The work ran in three stages:

| Stage | Question | Main result |
|---|---|---|
| **Eval 1** | What does each lever do, on chat prompts, across four GPUs? | Decode never reaches the power limit, so power caps do nothing; locked clocks, FP8 (at long context) and speculation (at batch 1) do |
| **Eval 2** | Why, on real code edits checked by tests? | Prompt lookup cuts a code edit to about a quarter of the energy with the same tests passing; two simple models explain the numbers; the long-context penalty is the Triton kernel |
| **Eval 3** | Can a policy pick the levers per request type? | **44–67% less energy than stock vLLM**, within 0.5–3.5% of a measured oracle, no loss in tests passed |

Everything was measured with the GPU's own energy counter (NVML) on an **NVIDIA RTX PRO 6000 Blackwell (600 W, 96 GB)** on Google Colab, plus L40S, RTX PRO 5000 and T4 runs in Eval 1. Model: Qwen2.5-Coder-3B-Instruct (Qwen2.5-3B-Instruct in Eval 1), with Qwen2.5-Coder-0.5B-Instruct as the draft model. Code edits come from [CanItEdit](https://huggingface.co/datasets/nuprl/CanItEdit), scored with its tests.

**Project page:** [`docs/index.html`](docs/index.html), the short illustrated write-up of the whole project (served with GitHub Pages from `docs/`).

**Start here:** the Eval 3 talk ([`slides/eval3/Team01_Evaluation3.pdf`](slides/eval3/Team01_Evaluation3.pdf)) and its full write-up ([`docs/eval3/eval3_explainer.pdf`](docs/eval3/eval3_explainer.pdf)). How the measurements work and every decision taken: [`docs/methodology.md`](docs/methodology.md).

---
## Eval 3: a lever-selection policy

The best lever depends on the request:
- prompt lookup wins on code edits (the answer copies the input) but wastes work on chat;
- speculation on Triton backfires at long context.

So the policy chooses a setting **per request type**, written `speculation/KV/kernel/clock`, in three steps:

1. **Predict** each combination's energy relative to stock with a small physics model fitted on Eval 1/2 data:
   J/J<sub>stock</sub> = C<sub>step</sub>·m<sub>kernel</sub> / (1 + k·a) × β<sub>FP8</sub> × φ<sub>clock</sub>, plus prefill. Here C<sub>step</sub> is the cost of one speculative step, 1 + k·a the tokens it produces (k guesses, acceptance a), β<sub>FP8</sub> the bytes moved and φ<sub>clock</sub> the clock's power factor.
2. **Choose** the cheapest prediction that passes four rules:
   - no speculation on Triton at ≥ 8k tokens of context;
   - no FP8 unless eco mode is on;
   - tokens per step must beat the step cost by 10%;
   - latency ≤ 1.2× stock.
3. **Correct** while serving: track measured acceptance (moving average) and re-choose when it falls; re-probe dropped settings.

The code is in [`colab_g4/policy/`](colab_g4/policy/):
- [`model.py`](colab_g4/policy/model.py) is the predictor;
- [`select.py`](colab_g4/policy/select.py) holds the rules and the choice;
- [`sim.py`](colab_g4/policy/sim.py) is the offline evaluation;
- [`plan.py`](colab_g4/policy/plan.py) and [`plan2.py`](colab_g4/policy/plan2.py) freeze each GPU session's choices and predictions before it runs.

The model was never refitted on Eval 3 data.

It was measured in **two GPU sessions** (7.6 h, 107 engine runs, none failed), with every ratio paired with stock vLLM in the same repeat:

| Finding | Result | Evidence |
|---|---|---|
| Policy vs stock vLLM, 4 traffic mixes × batch 1 and 16 | **0.33–0.56× GPU energy per request** (44–67% less); worst latency 1.17× | `results/rtxpro6000_g4_eval3/summary_eval3.md` |
| vs the best single setting, used for every request | **10–19% less**, even though that setting is not held to the 1.2× latency limit; under the same limit, **27–51% less** at batch 16 | `results/rtxpro6000_g4_eval3b/summary_eval3b.md` |
| vs a measured oracle (all 30 lossless combinations measured) | within **0.5–3.5%** on every mix; the exact best of 30 in 4 of 7 request cells | `summary_eval3b.md` |
| Prediction error on 172 combinations the model never saw | median **6.1%** (90th percentile 36%); worst on `repo_qa` (16.8%), which is mostly prefill | `summary_eval3b.md` |
| Quality | 38–39 of 101 CanItEdit tasks pass for every setting, including stock | `s5t/passrate.json` |
| Long prompts run the GPU at its 600 W limit | FlashInfer + 1545 MHz at 32k tokens: **61% less prefill energy, 18% faster** than stock | `summary_eval3b.md` (prefill sweep) |
| FP8 KV "eco mode" | 16% less energy on long requests, but perplexity +3.3% on short text and **+52%** over the last 1k tokens of a 16k file, so lossless stays the default | `summary_eval3b.md` (eco mode) |
| Live self-correction on drifting traffic | switches correctly, but too late to save energy (+0.6% over the drift) | `results/rtxpro6000_g4_eval3b/s6c/` |

What these results do not show (one repeat per grid cell, drift between sessions, one engine setup per time window) is listed in the explainer, section "What remains open".

## Eval 2: code edits (RTX PRO 6000, Qwen2.5-Coder-3B)

| Finding | Number | Evidence |
|---|---|---|
| Prompt lookup cuts the GPU energy of a code edit to about a quarter | 544 J → **148 J** per edit (k = 8), 3.2× faster | `results/rtxpro6000_g4_eval2/s5d/` |
| Speculation does not change answers; FP8 KV does | 38/101 edits pass with every lossless setting; FP8: 31/101 (9 lost, 2 gained) | `s5t/passrate.json` |
| Energy follows step cost ÷ tokens per step | Model 0.60 vs measured 0.60 (draft k = 2); 7–11% above the model for wider verification | `summary_eval2.md` (E2) |
| Eval 1's long-context speculation penalty was the attention kernel | Draft model at 16k × 16: Triton 1.15×, FlashInfer 0.75×; both kernels equal without speculation | `s5b/` |
| The profiler locates it | Attention = 90.5% of GPU time with a draft model on Triton; 34.5% on FlashInfer | `s5c/profiles/` |
| FP8 KV follows bytes moved: no saving on short edits, 21–28% at long context | Predicted 0.783 / 0.698, measured 0.788 / 0.722 | `s5h/` |
| Levers combine | Prompt lookup + 1800 MHz clock: 0.30× at 2.2× speed (code edits). Draft + FP8 + 1545 MHz: 0.50× (long context) | `s5f/`, `s5h/` |
| FP8's quality loss sits in a few layers | Perplexity ×1.24 at 32k; keeping 4 of 36 layers in 16-bit: ×1.007 | `s5i/` |

Ratios are against plain decoding (no speculation, 16-bit KV, default clock) on the same workload and in the same repeat. The 23 predictions written before the run, and their caveats, are in [`docs/eval2/`](docs/eval2/) (`predictions.md`, `ERRATA.md`).

## Eval 1: chat prompts, four GPUs

| Finding | Number |
|---|---|
| POLCA asymmetry (prefill power ÷ decode power) is set by the power cap | T4 0.96, RTX PRO 5000 1.00, L40S 1.22, RTX PRO 6000 at 300 W 1.05, at 600 W **2.10** |
| Power caps never reach decode; a locked clock does | Decode draws about 286 of 600 W; 1545–1800 MHz gives 0.84× (RTX PRO 6000) and 0.77× (RTX PRO 5000) |
| FP8 KV pays only when the KV cache is large | 1.00× at 2k × 1, 0.63× at 32k × 32; perplexity ×1.07–1.24 |
| Draft speculation is the best software lever at batch 1 | 0.69–0.80×; neutral or worse at batch 16 and at long context |

Full tables: `results/rtxpro6000_g4/summary.md`, and the L40S and RTX PRO 5000 folders. Every run is recorded in [`docs/eval1/run_records.md`](docs/eval1/run_records.md).

---

## Repository map

| Path | What it is |
|---|---|
| `slides/eval1/`, `slides/eval2/`, `slides/eval3/` | The three talks (Beamer source, PDF and speaker notes; Eval 2 also as PowerPoint with presenter notes) |
| `docs/index.html`, `docs/static/` | The project page (blog); its figures come from `analysis/project_page_figs.py` |
| `docs/methodology.md` | How the measurement works, platform gotchas, timeline, run records, decisions, limitations, rerun recipes |
| `docs/eval3/` | Eval 3 design (`design.md`), the full write-up (`eval3_explainer.tex/.pdf`), frozen GPU plans and predictions (`gpu_plan*.json`), model constants, simulated evaluation (`sim_results.*`), answers to the Eval 2 feedback (`feedback.*`) |
| `docs/eval2/`, `docs/eval1/` | Eval 2 design, pre-registered predictions, errata, literature and Q&A, baselines; Eval 1 run records |
| `docs/proposal/` | Project proposal (`T-10_Project_Proposal.pdf`, LaTeX source) |
| `colab_g4/` | Measurement harness for the RTX PRO 6000 (Colab G4). Shared: `common.py`, `probe.py`, `setup*.sh`. Eval 1: `run.py`, `workload.py`, `analyze.py`. Eval 2: `eval2.py`, `workload_code.py`, `passrate.py`, `analyze_eval2.py`. Eval 3: `eval3.py`, `analyze_eval3.py`, `analyze_eval3b.py`, `policy/` |
| `colab_g4/tests/`, `colab_g4/fake_vllm/` | 85 unit tests that run the whole pipeline against a fake vLLM, NVML, `nvidia-smi`, `ncu` and `nsys` (no GPU needed) |
| `colab_g4/ops/` | Drivers and watchers used to launch and monitor runs on the Colab VM |
| `analysis/` | Eval 1 re-analyses (`a1`–`a7`), Eval 3 feedback analysis (`a9`), the Eval 2 prediction generator, the figure scripts for every talk (`beamer_figs.py`, `e_figs.py`, `deck_figs.py`, `eval3_beamer_figs.py`) and for the project page (`project_page_figs.py`) |
| `figures/` | Generated figures (`eval2/`, `eval3/beamer/`) |
| `notebooks/eval1/` | Eval 1 notebooks and Slurm job scripts (Colab T4 feasibility, L40S baseline and optimisation grid) |
| `results/` | All raw data (below) |

### Data

| Folder | Contents |
|---|---|
| `results/rtxpro6000_g4_eval3/` | **Eval 3 session 1**: preflight and clock-switch timing (`s6p/`), the policy, stock and fixed settings with 3 repeats (`s6h/`), pass rate (`s5t/`) |
| `results/rtxpro6000_g4_eval3b/` | **Eval 3 session 2**: prefill power sweep (`s6s/`), live self-correction (`s6c/`), FP8 eco mode and perplexity (`s6e/`), all 30 lossless combinations (`s6g/`), pass rate (`s5t/`) |
| `results/rtxpro6000_g4_eval2/` | **Eval 2**: preflight (`s5p/`), model swap (`s5a/`), long context Triton vs FlashInfer (`s5b/`), profiling (`s5c/`), code-edit grid (`s5d/`), edits with a shared 16k context (`s5e/`), speculation × clock (`s5f/`), long-context combinations (`s5h/`), FP8 with 16-bit boundary layers (`s5i/`), pass rate (`s5t/`) |
| `results/rtxpro6000_g4/` | Eval 1 main study on the RTX PRO 6000 |
| `results/l40s_turing/`, `results/rtxpro5000/` | Eval 1 runs on the L40S and RTX PRO 5000 |

Each stage folder holds:
- `raw/`: one JSON file per engine run;
- `traces/`: 20 ms power traces;
- `logs/`: engine logs;
- `cfg/`: the exact configuration.

Each session folder also has:
- `summary_*.md` and `.json`: every table;
- `run.log`: the timeline;
- `env/`: the software versions.

Nsight Compute `.ncu-rep` files from Eval 2 and Nsight Systems `.sqlite` exports are not in git because of their size.

---

## Reproduce

All analysis runs on a laptop from the data in `results/`; no GPU is needed. It needs Python 3 and `matplotlib` (nothing else outside the standard library).

```bash
# unit tests (about 8 minutes). One test skips itself on machines with a real Nsight Compute installed.
cd colab_g4 && python3 -W ignore -m unittest discover tests && cd ..

# Eval 3: summaries from the raw data, the offline policy evaluation, and the Eval 2 feedback analysis
python3 colab_g4/analyze_eval3.py results/rtxpro6000_g4_eval3 docs/eval3/gpu_plan.json
python3 colab_g4/analyze_eval3b.py results/rtxpro6000_g4_eval3b results/rtxpro6000_g4_eval3
(cd colab_g4 && python3 -m policy.sim)
python3 analysis/a9_eval3_feedback.py

# Eval 3 figures, talk (XeLaTeX) and write-up
python3 analysis/eval3_beamer_figs.py
(cd slides/eval3 && latexmk -xelatex Team01_Evaluation3.tex && latexmk -xelatex Team01_Evaluation3_notes.tex)
(cd docs/eval3 && latexmk -pdf eval3_explainer.tex)

# Eval 2: tables and prediction verdicts, figures, talk (tectonic) and PowerPoint version
python3 colab_g4/analyze_eval2.py results/rtxpro6000_g4_eval2 docs/eval2/predictions.json
python3 analysis/beamer_figs.py && python3 analysis/e_figs.py && DECK=1 python3 analysis/e_figs.py && python3 analysis/deck_figs.py
(cd slides/eval2 && tectonic Team01_Evaluation2.tex && tectonic Team01_Evaluation2_notes.tex)
uv run --with python-pptx --with pypdf python slides/eval2/make_pptx.py
```

The Eval 3 analysis commands regenerate the committed summaries byte for byte. Running new GPU experiments on Colab is described in [`docs/methodology.md`](docs/methodology.md#7-rerun-recipes).

## Software

vLLM 0.32.0 (unmodified), PyTorch 2.13.0 + CUDA 13.2, FlashInfer 0.7.0.post1, Transformers 5.19.0, NVML via `nvidia-ml-py`, Nsight Compute and Nsight Systems for profiling. Exact versions per session are in `results/*/env/`.
