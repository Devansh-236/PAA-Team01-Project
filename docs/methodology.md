# Methodology, run records and decisions

How the measurements work, what was run when, the decisions taken and why, the known limitations, and how to rerun anything. The project summary and repository map are in the [README](../README.md). Deeper records: [eval1/run_records.md](eval1/run_records.md) (every Eval 1 run), [eval2/design.md](eval2/design.md) (why each Eval 2 experiment was chosen), [eval2/literature_and_qa.md](eval2/literature_and_qa.md) (literature comparison), [eval3/design.md](eval3/design.md) and [eval3/eval3_explainer.pdf](eval3/eval3_explainer.pdf) (the Eval 3 policy and both GPU sessions).

## 1. Timeline

| When (2026) | GPU | What | Data |
|---|---|---|---|
| Oct 9 | Tesla T4 (Colab) | Feasibility: sensors, power control, vLLM, profilers. FP8 KV unsupported (needs SM 8.9+) | `notebooks/eval1/week1_feasibility.ipynb` |
| Oct 16 | L40S (turing cluster, node13) | Eval 1 baseline and optimisation grid. No sudo, so no cap or clock experiments | `results/l40s_turing/` |
| Oct 16 | RTX PRO 5000 Blackwell, 300 W (lab server) | Eval 1 baseline, cap/clock sweep, grid, AWQ | `results/rtxpro5000/` |
| Oct 23 | A100 (Colab) | FP8-KV backend check: failed on a missing `ninja`, never re-run, dropped | – |
| Oct 25 | RTX PRO 6000 Blackwell, 600 W (Colab G4) | Eval 1 main study: stages 0, 1, 1b, 2, 3, 4 (about 64 compute units) | `results/rtxpro6000_g4/` |
| Nov 16–17 | RTX PRO 6000 (Colab G4) | Eval 2 run: 5.4 GPU-hours, about 52 compute units | `results/rtxpro6000_g4_eval2/` |

| Dec 3–4 | RTX PRO 6000 (Colab G4) | Eval 3 session 1: the policy against stock and the best fixed setting, 10 lever combinations × 3 repeats (2.6 h) | `results/rtxpro6000_g4_eval3/` |
| Dec 4 | RTX PRO 6000 (Colab G4) | Eval 3 session 2: all 30 lossless combinations (measured oracle), prefill power sweep, FP8 eco mode, live self-correction (77 runs, 5.0 h of measuring, about 61 compute units) | `results/rtxpro6000_g4_eval3b/` |

## 2. How the measurement works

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


## 3. Eval 2 run record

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


## 4. Eval 3 run record

- **Software:** the same pinned stack as Eval 2 (vLLM 0.32.0, torch 2.13.0+cu132, flashinfer-python 0.7.0.post1), recorded in each session's `env/`.
- **Request types:** `edit` (CanItEdit), `chat` (Eval 1's chat prompts), `long` (16k-token cached repository context, long answer) and `repo_qa` (16k-token context, 64-token answer). Four traffic mixes (M1–M4), each at batch 1 and 16.
- **Pre-registration:** before each session, `python3 -m policy.plan` / `policy.plan2` (run from `colab_g4/`) froze every system's choices and every prediction in `docs/eval3/gpu_plan.json` / `gpu_plan2.json`. The model was never refitted on Eval 3 data.
- **Session 1** (`eval3.py --stages 6p,6h,6t`): preflight with clock-switch timing (25 ms median), then the policy, stock and fixed settings with 3 repeats (30 units), then the pass rate. All units `ok = true`.
- **Session 2** (`eval3.py --stages 6p,6s,6c,6e,6g,6t`): preflight, prefill sweep (`6s`), closed-loop correction (`6c`), eco mode (`6e`), the full lossless grid (`6g`, one repeat per cell, stock twice) and the pass rate. All 77 units `ok = true`.
- In both sessions the only failed check is the preflight probe of `calculate_kv_scales`, an option vLLM 0.32 removed; it is expected and changes nothing.
- **Analysis:** `analyze_eval3.py` and `analyze_eval3b.py` write `summary_eval3*.md/.json` in each results folder. Every number in the Eval 3 slides and explainer comes from these.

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

| Eval 3 runs one engine setup per time window ("window mode") | Speculation method and attention kernel are fixed when a stock vLLM engine starts | Per-request switching is future work; clock switches alone take 25 ms |
| Eval 3's headline compares against the best single setting **without** a latency limit as well as with one | Session 1's simulated "best fixed" baseline quietly broke the 1.2× latency target on chat | Both numbers are reported: 10–19% (no limit) and 27–51% at batch 16 (same limit) |

## 6. Known limitations

- **CanItEdit is the best case for prompt lookup:** it asks for whole-file rewrites, which copy the input. A diff-style output would copy less.
- **GPU energy only.** Prompt lookup's guessing runs on the CPU and isn't counted. The GPU saves 395 J per edit, which a CPU core cannot plausibly use up.
- **Thin cells:** the long-context cells (E3, E3b) have 2 repeats, and E2b has 1. Lean on 16k × 16, where the intervals are tight.
- **FP8's quality cost at long context was measured as perplexity only, not on tests.**
- **One GPU and one model size in Eval 2.** vLLM was not modified.
- **14 of the 23 predictions are loose one-sided bounds.** Only the 9 two-sided ones count as tests (7 held, 2 missed).
- **The energy model takes the measured acceptance as an input;** it doesn't predict acceptance.

- **Eval 3:** the limits of the policy evaluation (one repeat per grid cell, cross-session drift, random-token prefill prompts, window mode) are listed in the explainer, section "What remains open".

## 7. Rerun recipes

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

**Colab G4, Eval 3:** upload `colab_g4/*.py`, `*.sh`, `policy/`, `policy_c.pkl`, `eval3_plan*.json` and `serve_prompts.json` to `/content/paa`, then run `colab_g4/ops/driver_eval3.py` (session 1) or `driver_eval3b.py` (session 2) in the background with `colab exec -s <name> --timeout 30600 -f ...`. Both drivers are resumable and stop at a budget deadline. `colab_g4/ops/watch_eval3.sh` monitors progress.

**Analysis only (no GPU):** see the README's Reproduce section.

