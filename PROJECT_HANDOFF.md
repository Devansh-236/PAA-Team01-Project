# Project handoff: Team01, Programming AI Accelerators

Last updated 2026-12-03. Start with [README.md](README.md) for the project summary and repository map. Deeper records: [docs/eval1/run_records.md](docs/eval1/run_records.md) (every Eval 1 run), [docs/eval2/design.md](docs/eval2/design.md) (why each Eval 2 experiment was chosen) and [docs/eval2/literature_and_qa.md](docs/eval2/literature_and_qa.md) (full literature comparison and examiner Q&A). This file covers what a new team member needs:
- the current state;
- how the measurements work and where they break;
- the decisions made and why;
- how to rerun anything;
- the Eval 3 plan.

## 1. Status at a glance

| Milestone | Status | Where |
|---|---|---|
| Eval 1 (chat prompts, 4 GPUs, POLCA baseline) | Presented | `Team01_Evaluation1.pdf`, `results/rtxpro6000_g4/`, `results/l40s_turing/`, `results/rtxpro5000/` |
| Eval 2 GPU run (code edits, long context, profiling) | Done; every output file checksum-verified against the VM (`vm_sha256_final.txt`) | `results/rtxpro6000_g4_eval2/` |
| Eval 2 analysis and predictions | Done: 20 of 23 predictions held, 2 missed, 1 untestable | `summary_eval2.md`, `docs/eval2/` |
| Eval 2 talk | Done: Beamer deck, speaker notes, PowerPoint/Google Slides version | `slides/eval2/` |
| Eval 3 (poster, demo, individual viva) | Planned: a lever-selection policy (section 7) | this file |

Tests: `cd colab_g4 && python3 -W ignore -m unittest discover tests` gives 55 tests, all passing.

## 2. Timeline

| When (2026) | GPU | What | Data |
|---|---|---|---|
| Oct 9 | Tesla T4 (Colab) | Feasibility: sensors, power control, vLLM, profilers. FP8 KV unsupported (needs SM 8.9+) | `week1_feasibility.ipynb` |
| Oct 16 | L40S (turing cluster, node13) | Eval 1 baseline and optimisation grid. No sudo, so no cap or clock experiments | `results/l40s_turing/` |
| Oct 16 | RTX PRO 5000 Blackwell, 300 W (lab server) | Eval 1 baseline, cap/clock sweep, grid, AWQ | `results/rtxpro5000/` |
| Oct 23 | A100 (Colab) | FP8-KV backend check: failed on a missing `ninja`, never re-run, dropped | – |
| Oct 25 | RTX PRO 6000 Blackwell, 600 W (Colab G4) | Eval 1 main study: stages 0, 1, 1b, 2, 3, 4 (about 64 compute units) | `results/rtxpro6000_g4/` |
| Nov 16–17 | RTX PRO 6000 (Colab G4) | Eval 2 run: 5.4 GPU-hours, about 52 compute units | `results/rtxpro6000_g4_eval2/` |

## 3. How the measurement works

- **Energy:**
  - The GPU's NVML total-energy counter is read at the start and end of a timed window, after a warm-up.
  - Power is sampled every 20 ms for the traces (`common.py`, class `Sampler`).
  - We report J per generated token and, for code edits, J per edit. GPU energy only: the CPU and DRAM are not counted.
- **Fair comparisons:**
  - Every setting runs on a fresh vLLM engine, so nothing carries over.
  - Settings run in shuffled order, with 2–3 repeats.
  - Every number is a ratio against plain decoding from the same repeat.
  - ± is the repeat-to-repeat 95% interval: measurement noise, not workload variety.
- **Quality:**
  - `passrate.py` runs each generated file against the CanItEdit tests in an isolated process with a time limit.
  - Only 101 of the 105 tasks count, because in four the tests can't tell a right edit from a wrong one.
  - Differences use a paired sign test per task.
- **Resumable runs:** `common.run_probe` skips any unit whose `raw/<unit>.json` already has `ok = true`. Each stage writes `markers/<stage>.{RUNNING,DONE,FAILED}`.
- **Dry run first:** `colab_g4/fake_vllm/` and `colab_g4/tests/fake_bin/` imitate vLLM, NVML, `nvidia-smi`, `ncu` and `nsys`. Run the tests before spending GPU time.

### Platform notes and gotchas

| Platform | Notes |
|---|---|
| **Colab G4 (RTX PRO 6000)** | Root access, so `nvidia-smi -pl` (300–600 W) and `-lgc` work. Up to 2430 MHz, 96 GB. Costs about 10 compute units per hour. Only **one** `colab ssh` connection may be open at a time (a second gets HTTP 429). Use `colab ls` for polling. Disk is wiped when the session stops: rsync, checksum, then `colab stop`. |
| **RTX PRO 5000** (lab server) | sudo is password protected (pass it through `PAA_SUDO_PW`). The NVML average-power field updates only every ~0.5 s, so use the instantaneous field. The venv needs uv-managed CPython (`uv venv --python 3.12 --python-preference only-managed`). |
| **L40S** (turing cluster) | Slurm partition `u22`, reservation `cs3406`. No permission for `-pl`/`-lgc`. Build environments inside jobs (login-node process limit). Keep the cluster idle unless a run is agreed. |
| **vLLM 0.32** | `calculate_kv_scales` was removed, so FP8 KV uses default (uncalibrated) scales unless a calibrated checkpoint is used. `kv_cache_dtype_skip_layers` exists and works. |
| **Attention backend** | vLLM switches backend silently when FP8 KV is turned on. We **pin** it (Triton in Eval 1; Triton or FlashInfer explicitly in Eval 2). vLLM's own default on this GPU was never measured. |
| **Profilers** | Run `ncu` with `--clock-control none` and the in-process engine (`VLLM_ENABLE_V1_MULTIPROCESSING=0`), or kernels aren't captured. FlashInfer's main decode-attention kernel is named `kernel_mha` (TensorRT-LLM XQA, `csrc/xqa/mha.cu`). Classify it as attention. |

## 4. Eval 2 run record

- **Software (pinned):**
  - vLLM 0.32.0, torch 2.13.0+cu132, flashinfer-python 0.7.0.post1, transformers 5.19.0.
  - Recorded in `results/rtxpro6000_g4_eval2/env/`.
- **Models:**
  - Qwen2.5-Coder-3B-Instruct, with Qwen2.5-Coder-0.5B-Instruct as the draft model.
  - Qwen2.5-3B-Instruct only for the model-swap check.
- **Workloads:**
  - CanItEdit (`nuprl/CanItEdit`, 105 tasks; the prompt asks for the whole edited file).
  - Windows of 16k–32k tokens of CPython standard-library source. In this long-context test the model *continues* the code; it is not an edit.
- **Stages:**
  - `5p` preflight;
  - `5a` E1;
  - `5b` E3;
  - `5d` E2;
  - `5e` E2b;
  - `5f` E4;
  - `5g` E5 (skipped, see below);
  - `5t` pass rate;
  - `5c` profiling;
  - `5h` E3b;
  - `5i` E5-lite.

  All units finished with `ok = true`. The stage-to-folder map is in the README.
- **Predictions:** 23 predictions were derived from Eval 1 data by `analysis/derive_predictions.py`, checksummed and timestamped in `docs/eval2/PREREGISTERED.txt` before the run, but committed after it. Six were added mid-run. All the caveats are in `docs/eval2/ERRATA.md`.

## 5. Decisions and why

| Decision | Why | Cost if wrong |
|---|---|---|
| Switch to Qwen2.5-Coder-3B and CanItEdit for Eval 2 | The project targets coding assistants; edits have tests, which gives a quality metric | Checked: same architecture, decode energy ratio 0.999, same power split, so Eval 1 carries over |
| Report everything as paired ratios against plain decoding | Removes drift between sessions and runs | Absolute joules differ from session to session; compare ratios |
| Prefix caching off for E2 | Otherwise repeated prompts would be served from cache and look free | E2b turns it on deliberately, and checks the hit rate is 0.98 |
| E5 (computed FP8 scales) replaced by E5-lite (16-bit boundary layers) | vLLM 0.32 removed on-the-fly scale calculation | Calibrated FP8 remains untested |
| Clock shown at 1800 MHz in the talk | Eval 1's optimum is flat across 1545–1800 MHz, and 1800 is faster | The E3b long-context combination still uses 1545 MHz |
| `kernel_mha` classified as attention | It is FlashInfer's XQA attention kernel; before the fix, FlashInfer's attention read 8% instead of 34.5% | Fixed with a test (`test_xqa_kernel_mha_counts_as_attention`) |
| **Eval 3 builds the lever-selection policy, not a Triton kernel fix** | The best lever depends on the request; FlashInfer already avoids the Triton problem, which may also be fixed upstream | The Triton finding becomes a policy rule instead |

## 6. Known limitations (state these yourself)

- **CanItEdit is the best case for prompt lookup:** it asks for whole-file rewrites, which copy the input. A diff-style output would copy less.
- **GPU energy only.** Prompt lookup's guessing runs on the CPU and isn't counted. The GPU saves 395 J per edit, which a CPU core cannot plausibly use up.
- **Thin cells:** the long-context cells (E3, E3b) have 2 repeats, and E2b has 1. Lean on 16k × 16, where the intervals are tight.
- **FP8's quality cost at long context was measured as perplexity only, not on tests.**
- **One GPU and one model size in Eval 2.** vLLM was not modified.
- **14 of the 23 predictions are loose one-sided bounds.** Only the 9 two-sided ones count as tests (7 held, 2 missed).
- **The energy model takes the measured acceptance as an input;** it doesn't predict acceptance.

## 7. Eval 3 plan

Eval 3 is a poster or demo plus an individual viva. It is graded on baseline vs proposed implementation, completeness, profiling and trade-offs, and individual contribution (including commit history).

### What we build: an energy-aware lever-selection policy

**Why:** Eval 2 shows that the best lever depends on the request, and that the wrong one backfires:

| Request type | Best setting | What backfires |
|---|---|---|
| Short code edit | Prompt lookup + clock: 0.30× (measured) | Draft model + clock only 0.47× |
| Chat, 1 request | Draft model + clock: about 0.67× | Prompt lookup: about 0.80× |
| Chat, 16 requests | Draft model + clock: about 0.78× | Prompt lookup: about 1.10× (costs energy) |
| Long context | FlashInfer + draft (+ FP8) + clock: 0.50–0.64× | Any speculation on Triton: 1.15–2.2× |

The "about" values multiply measured ratios (chat numbers come from Eval 1). Across three traffic mixes, choosing per request type beats the best single fixed setting by **7–13%**, and which fixed setting is best flips with the mix (`docs/eval2/a8_headroom.json`).

**Design**, a thin layer over unmodified vLLM:
1. **Predict:** energy ratio = step cost ÷ expected tokens per step × a bytes factor. Batch and context are inputs, because routing splits traffic and shrinks each engine's batch. The constants are in `docs/eval2/spec_energy_model.json` and `a5_bytes_model.json`. Expected acceptance comes from how much the output copies the prompt, updated from vLLM's acceptance counters.
2. **Choose** the cheapest combination that meets a latency target and the rules:
   - never speculate on Triton at long context;
   - use FP8 only where the KV cache is a large share of the bytes read;
   - don't use the boundary-layer FP8 variant until its tests and energy are measured.
3. **Act:** version 1 runs one engine setup per time window, because the constants were measured with one engine alone on the GPU. The clock is set per window to spend spare speed. Running engines concurrently is a stretch goal that needs its own interference measurement.
4. **Correct:** if accepted tokens per step fall below the step cost, that request type falls back to plain decoding.

**Evaluation:**
- Mixed traffic: code edits, chat and long-context edits.
- Compare stock vLLM, the best single fixed setting, the policy, and a per-type oracle, at the same total load, with 3+ repeats.
- Report energy per request, latency and tests passed.
- The claim to defend: never worse than stock, avoids every measured backfire, within X% of the oracle.

**Positioning:**
- TurboSpec (arXiv:2406.14066) tunes speculation length for goodput.
- DynamoLLM (arXiv:2408.00741) tunes instances and GPU frequency at cluster scale.
- To our knowledge neither chooses speculation method, KV precision and clock jointly per request type. Re-check both papers before putting this claim on the poster.

### Measurements still needed
1. The policy evaluation above (the "baseline vs proposed" result).
2. Prompt lookup with k = 8 plus a clock (estimated about 0.24×; only k = 4 was tested with the clock).
3. FlashInfer with prompt lookup on short edits (E2 and E4 ran on Triton), clock-switch time, and the energy cost of switching engine setups.
4. Diff-style edits, plus a per-task plot of prompt–output overlap against acceptance.
5. FP8 with 16-bit boundary layers: pass rate and energy at long context; calibrated scales if obtainable.
6. Re-run the thin cells to 3+ repeats; profile FlashInfer without speculation; one second model size.
7. Optional: CPU energy (RAPL) for prompt lookup.

### Demo and poster ideas
- **Demo (under 5 minutes):**
  - A terminal dashboard with a live watts trace and a joule counter.
  - The same 10 CanItEdit edits run twice, stock then policy, each ending with J per edit, seconds and tests passed.
  - Pre-load both engines; it needs about 90 s of GPU time.
  - Keep a recorded replay as a fallback.
- **Poster (three columns):**
  - Left: the question, the two models and the setup.
  - Centre: the energy-vs-speed picture with policy and oracle marked, plus the J-per-edit and same-tests charts.
  - Right: the mechanism (kernel profile), the policy diagram, limits, and a QR code to the repo.

### Individual contribution (for the viva)

| Member | Area | Concepts to own | Eval 3 part |
|---|---|---|---|
| Devansh Varshney | Power, POLCA and hardware levers | Prefill/decode power asymmetry; power caps vs locked clocks (DVFS, static power); energy measurement; oversubscription | Clock and power control (actuator) |
| Paarth Jindal | Quantization, memory and kernels | Memory-bound decode and the bytes-moved model; FP8 KV cache and its quality cost; mixed precision; attention kernels and profiling | Memory and kernel rules |
| Aryan Chaudhary | Speculative decoding and workloads | Draft model vs prompt lookup; acceptance and step cost; lossless verification; why the workload decides the winner | Predictor and per-request choice |

From now on, each member commits their own Eval 3 work from their own GitHub account, in small commits that name the experiment. So far, almost all commits are under one account; say so honestly if asked.

## 8. Rerun recipes

**Colab G4, Eval 2 chain** (ask before starting: it bills about 10 compute units per hour):
1. `colab new -s <name> --gpu G4`.
2. Copy `colab_g4/*.py` and `colab_g4/*.sh` to `/content/paa/` on the VM, for example as a tarball with `colab upload`, then extract.
3. Launch in the background: `colab exec -s <name> --timeout 36000 -f colab_g4/ops/driver_eval2.py`. This runs `setup_eval2.sh` (pinned stack), then `eval2.py --stages 5p,5a,5b,5d,5e,5f,5g,5t,5c` with a 9-hour deadline.
4. Extra stages: on the VM, `cd /content/paa && /content/env/bin/python eval2.py --stages 5h,5i`.
5. Monitor with `colab ls -s <name> /content/out/markers` (it doesn't take the single ssh slot) or `colab_g4/ops/watch_eval2.sh`.
6. Sync with `rsync -a --partial -e "ssh -F <sshcfg>" colab-runtime:/content/out/ results/<folder>/`. The ssh config template is `colab_g4/ops/colab_session.sshcfg.template`.
7. Before stopping:
   - compare `sha256sum` on the VM against `shasum -a 256` locally;
   - reset the GPU with `nvidia-smi -rgc` and `nvidia-smi -pl 600`;
   - run `colab stop -s <name>`;
   - confirm with `colab sessions` and `colab usage`.

**Colab G4, Eval 1 chain:** `colab_g4/ops/driver0.py` (setup and stage 0), then `driver_all.py` (`run.py --stages 0,1,1b,2,3,4`). Takes about 7 hours and 64 compute units.

**Analysis only (no GPU):** see the README's Reproduce section.

## 9. Open items checklist

- [ ] Every presenter opens the papers they cite (only POLCA, Splitwise and Dutta et al. were checked against their full text).
- [ ] The repo is visible to the evaluators (public, or with them added as collaborators); slide 1 links to it.
- [ ] Eval 3: the policy implementation, its evaluation, and the measurements listed in section 7.
- [ ] Eval 3: poster and demo.
