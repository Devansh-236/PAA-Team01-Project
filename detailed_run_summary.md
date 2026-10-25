# PAA Team01: detailed run summary and handoff

Written 2026-10-26 (UTC late on 10-25). It is a handoff for a fresh Claude Code session.
All local paths are relative to the project root `/Users/devanshvarshney/Downloads/PAA_Project/Prog__AI_Acc/`, unless they are absolute.

> **State at handoff:** nothing is running anywhere.
>
> | Place | State |
> |---|---|
> | Colab | No sessions (`colab sessions` empty, usage 0.00/hr, balance 136.23 CU) |
> | turing | Idle from our side; no jobs |
> | RTX PRO 5000 | Not logged in; GPU left at defaults |
>
> Every result is synced locally under `results/`.

---

## 0. Project in one paragraph

- **Course and team:** Programming AI Accelerators, Team01.
  - Devansh Varshney 2023102042 (devansh.varshney@students.iiit.ac.in)
  - Aryan Chaudhary 2023114015
  - Paarth Jindal 2023101050
- **Topic:** GPU power and energy of decode-side LLM inference optimizations, measured with vLLM:
  - speculative decoding (n-gram and a draft model);
  - KV-cache quantization (FP8);
  - weight quantization (AWQ), on the earlier GPUs only;
  - a power-cap / DVFS (locked SM clock) overlay;
  - the POLCA-style prefill vs decode power asymmetry as the baseline.
- **Models:**
  - Target: `Qwen/Qwen2.5-3B-Instruct` (FP16 weights).
  - Draft: `Qwen/Qwen2.5-0.5B-Instruct`.
  - AWQ: `Qwen/Qwen2.5-3B-Instruct-AWQ`.

### Hardware timeline

| # | When (2026) | GPU | Where | What | Local results |
|---|---|---|---|---|---|
| W1 | Oct 9 | Tesla T4 | Colab | 7-check feasibility | `week1_feasibility.ipynb` (outputs inside) |
| 1a | Oct 16 | L40S | turing node13 (slurm) | Baseline, 5 repeats + look-aheads | `results/l40s_turing/runs/baseline_3b_fp16_l40s_v1/` |
| 1b | Oct 16 | L40S | turing node13 | 6-cell optimization grid + AWQ | `results/l40s_turing/runs/opt_grid_v1_turing/` |
| 2a | Oct 16 | RTX PRO 5000 Blackwell (300 W) | team01@10.4.25.63 | Baseline + cap/clock sweep + perplexity | `results/rtxpro5000/runs/baseline_3b_fp16_rtxpro5000_v2/` |
| 2b | Oct 16 | RTX PRO 5000 | same | Grid + sudo cap/clock overlay + AWQ | `results/rtxpro5000/runs/opt_grid_v1_rtx/` |
| 3 | Oct 23 | A100 40GB | Colab (and a turing node10 script) | FP8-KV backend check: **FAILED (setup bug), never re-run** | none |
| 4 | Oct 25 | RTX PRO 6000 Blackwell Server (600 W, 96 GB) | Colab G4 | Full fresh study, stages 0/1/1b/2/3/4 | `results/rtxpro6000_g4/` |

---

## 1. Constraints a new session MUST respect

1. **turing: keep it idle.** The user said: *"don't occupy or use turing for now, make sure its idle from our end"*.
   - Only read-only checks are allowed (`squeue`, `sinfo`, `scontrol show node`).
   - Never submit jobs unless the user asks.
2. **Don't hog GPUs.** Ask for 1 GPU and a light allocation (8 CPUs, about 64 GB), never a whole node.
3. **Folder rules.** Remote files stay under `/data/cs3406/team01` on the RTX server and `~/team01_PAA` on turing.
4. **RTX PRO 5000 rules:**
   - Access depends on the booking. Logins work only during team01's slot, and every process dies on logout or at the end of the slot.
   - Runs die if the Mac's SSH or VPN connection drops.
   - Read the slot end from the login banner and set `PAA_SLOT_END`. Keep a 3-minute buffer and sync before the slot ends.
   - At the end of each slot, reset the GPU: `sudo nvidia-smi -i 0 -pl 300 && sudo nvidia-smi -i 0 -rgc`. Check its state at the start of each slot.
5. **Colab (colab-operator skill, `~/.claude/skills/colab-operator/SKILL.md`):**
   - Always pass `-s <name>`, and always pass `--timeout` to `exec`.
   - Run long jobs with `colab exec` in the background. Monitor with `colab ls`/`download` or ssh, never with a second `exec`.
   - Before `colab stop`, download the results and verify them by checksum. Then confirm with `colab sessions` and `colab usage`.
   - G4 costs about 8.9 CU/hr. Get the user's approval for the GPU type and rate before provisioning.
   - Reset `-pl`/`-rgc` before stopping.
6. **Credentials.** Passwords for turing, the RTX server and RTX sudo were shared in chat earlier. They are **not recorded here**.
   - Pass them only through `SSH_ASKPASS` or stdin, and never write them to files.
   - The user was advised to rotate them and switch to SSH keys.
7. **Results first.** Focus on results rather than fitting runs into slots, and always keep a local copy.
8. **Dropped from scope by the user:**
   - AWQ in the G4 study (judged off-topic).
   - The KV-heavy "additivity test" in the earlier grids. Note that the G4 analysis still prints an additivity table.
9. **turing context.** A job 45380 "interactive" seen on 2026-10-16 was **not** started by Claude.

---

## 2. Local files and what they are

| Path | Purpose |
|---|---|
| `main.tex`, `refs.bib`, `main.bbl` | 3-page proposal. **Outdated**: it still describes the T4 + 0.5B + INT8/INT4 plan. |
| `T-10_Project_Proposal.pdf`, `old_proposal.tex/.pdf` | Original proposal versions. |
| `week1_feasibility.ipynb` | Colab T4 feasibility notebook (7 checks). It was later patched (ninja on PATH, temperature/throttle logging) but **not re-run**. |
| `baseline_rtxpro5000.ipynb` | RTX baseline v1. **Never run**, superseded by v2. |
| `baseline_rtxpro5000_v2.ipynb` | RTX baseline: 5 repeats, sudo-aware cap/clock sweep, perplexity. Env knobs: `PAA_SLOT_END`, `PAA_SUDO_PW`, `PAA_SWEEP_CLOCK_FRACTIONS`, `PAA_STOP_AFTER_STEP`. |
| `optimizations_grid.ipynb` | One grid notebook for turing and RTX (`PAA_SERVER=turing\|rtx`). Covers the 6 cells, the sudo overlay (`PAA_OVERLAY_CLOCK_FRACTIONS`, `PAA_OVERLAY_CELLS`) and AWQ. An identical copy is in `team01_PAA/`. |
| `sync_results.sh` | `bash sync_results.sh [turing\|rtx]`. Rsyncs runs/logs/checks/notebooks into `results/l40s_turing/` or `results/rtxpro5000/` and excludes `*.sqlite`. |
| `team01_PAA/baseline_l40s.ipynb` | L40S baseline notebook. Resumable; reads the slurm end time automatically. |
| `team01_PAA/run_steps1to4.sbatch` | Baseline steps 1–4 only (2 h, `PAA_STOP_AFTER_STEP=4`). |
| `team01_PAA/run_baseline.sbatch` | Full baseline (8 h). |
| `team01_PAA/run_optimizations.sbatch` | Grid (12 h, `PAA_SERVER=turing`). All three sbatch files use node13, the `cs3406` reservation, 1 GPU, 8 CPUs and 8000M per CPU, and build the env inside the job. |
| `team01_PAA/run_interactive.sh` | `srun` with 1 L40S for 6 h (`CPUS=16` to share the node). |
| `team01_PAA/checks/gpu_control_check.sh` | Tests `-pl`/`-lgc`/`-ac` and sudo. Result on turing: **no permission**. |
| `a100_backend_check_cell.py` | Self-contained Colab cell for the A100 FP8-KV + FLASHINFER check (section 6). |
| `a100_fp8_check.sbatch` (+ copy in `team01_PAA/`) | Same check as a slurm job for turing node10. Never run. |
| `colab_g4/` | G4 harness (section 7): `setup.sh common.py probe.py workload.py load.py run.py analyze.py`. |
| `colab_g4/ops/` | G4 operational scripts copied from the scratchpad: `driver0.py`, `driver_all.py`, `driver_s3fix.py`, `watch.sh`, `check_patch.sh`, `colab_session.sshcfg.template`, and `vm_sha256_final.txt` (VM checksums of all 452 result files). |
| `results/` | All synced outputs (sections 4–7). |

### Deliverables outside the repo

- **Slide deck artifact:** https://claude.ai/artifact/YGderoSzf6H6Hjrdqi2UuN (7 slides with speaker notes).
  - Slide 6 has the Week-1 T4 results; slide 7 asks for one dedicated H100.
  - **Outdated**: it has none of the L40S, RTX or G4 results.
- **Project memory:** `~/.claude/projects/-Users-devanshvarshney-Downloads-PAA-Project-Prog--AI-Acc/memory/colab-rtxpro6000.md`.

---

## 3. Week-1 feasibility (Colab T4, 2026-10-09)

- **Notebook:** `week1_feasibility.ipynb`.
- **Software and models:** vLLM 0.31.0, torch 2.13.0+cu132, Qwen2.5-0.5B (speculation used 1.5B with a 0.5B draft).
- **GPU:** T4, driver 580.82.07, 70 W limit (60–70 W range).
- **Results:**
  - **Sensor:** power and energy counters both update every ~102 ms. Idle 37.3 W, load 68.5 W.
  - **Power control:** `-pl 60` was enforced, and so was `-lgc`.
  - **vLLM baseline:**
    - prefill 64.4 W;
    - decode b1 66.9 W at 166 tok/s (0.402 J/tok);
    - decode b16 66.3 W at 2056 tok/s;
    - **prefill/decode power ratio 0.96**: no POLCA gap on a 70 W card.
  - **Speculation:**
    - n-gram on a copy task: 1.68× speedup, J/tok ratio 0.584, acceptance 0.82.
    - Draft model: 1.19× speedup, acceptance 0.89.
  - **FP8 KV: FAIL.** The T4 is SM75; FP8 KV needs SM89 or newer.
  - **Profilers:** nsys and ncu both pass.
- **Outcome:** asked for a bigger GPU.

---

## 4. turing / L40S runs

### Environment

- **Login:** `cs3.406-a@turing.iiit.ac.in`, home `/home/cs3.406-a`, team folder `~/team01_PAA`.
- **Slurm:**
  - partition `u22`, reservation `cs3406` (node13, 4× L40S, valid until 2026-12-15), account `cs3406`;
  - QoS medium; interactive `srun` limited to 6 h or less.
- **node13:** L40S SM 8.9, 46 GB, 350 W (range 100–350 W), driver 610.57.04.
- **No sudo:** `-pl` and `-lgc` are denied (job 45276; log in `results/l40s_turing/checks/gpu_control_20261016_011038.log`), so **no power or clock experiments are possible on the L40S**.
- **Login-node limits:** RHEL with `RLIMIT_NPROC 100`. Build envs inside jobs on node13 and limit the `OMP/OPENBLAS/MKL` thread counts.
- **Downloads are slow (~3.5 MB/s):** the vLLM install took 25 min and the model download 14 min.
- **Software:** vLLM 0.31.0, torch 2.13.0+cu132.

### 4a. Baseline: `baseline_3b_fp16_l40s_v1` (2026-10-16, IST)

- **Jobs:**
  - 45286 (`run_steps1to4.sbatch`): install, download, sensor and engine checks; ~45 min. KV capacity 888,976 tokens.
  - 45291 (`run_baseline.sbatch`): 5 repeats, analysis, nsys, ncu and look-aheads; 1 h 29 min.
  - 45329: re-ran the look-aheads after the clock-lock bug below.
- **Config:**
  - 5 repeats, each a fresh vLLM process with shuffled phases.
  - Phases of 60 s, idle 30 s, gaps 15 s.
  - Decode b1/4/16/64 with 256 forced tokens (`ignore_eos`); prefill 16×2048.
  - NVML sampled every 20 ms, 2 s steady-state skip.
  - FLASH_ATTN chosen automatically; `max_model_len` 4096; prefix caching off.
- **Results (mean ± 95% CI):**
  - Power: true idle 33.1 W; loaded idle 87.8 W.
  - **prefill_2k:** 346.4 ± 1.3 W, 0.0128 J/tok, 27.1k tok/s.
  - **decode_b1:** 284.9 ± 6.3 W, **2.747 ± 0.064 J/tok**, 103 tok/s.
  - decode_b4: 0.639 J/tok.
  - decode_b16: 0.178 J/tok, 1591 tok/s.
  - decode_b64: 322 W, 0.0598 J/tok, 5380 tok/s.
  - **Prefill/decode power ratio:**

    | Decode batch | Ratio |
    |---|---|
    | b1 | **1.216 ± 0.025** |
    | b4 | 1.354 |
    | b16 | 1.221 |
    | b64 | 1.075 |

- **Look-aheads** (20 s each, job 45329):
  - **FP8 KV, decode b16:** −5.5% J/tok. This is confounded: vLLM switched FLASH_ATTN to FLASHINFER for FP8, which led to pinning TRITON_ATTN later.
  - **Draft model, k=4:** 0.68 acceptance but 35% slower.
  - **n-gram:** 0.866 acceptance. This is inflated by the forced-length outputs; real prompts give about 0.20.
- **Bug found and fixed:** ncu's default `--clock-control` left node13 locked at 1065 MHz.
  - Fixed with `ncu --clock-control reset`; the notebooks now use `--clock-control none`.
  - The 3 invalid look-aheads are kept in `invalid_clock_locked/` with a README.
- **Files:**
  - Local: `results/l40s_turing/runs/baseline_3b_fp16_l40s_v1/`. It contains:
    - `summary.md`, `summary.json`, `STATUS.md`, `phase_table.csv`
    - `figures/`, `traces/`, `units/`, `raw/`, `env/`
    - `profiles/` (nsys and ncu reps, CSVs)
  - Executed notebooks: `results/l40s_turing/baseline_l40s_steps1to4_executed.ipynb` and `baseline_l40s_executed.ipynb`.
  - Slurm logs: `results/l40s_turing/logs/slurm-{45286,45291,45329}.out`.
  - Remote: `/home/cs3.406-a/team01_PAA/runs/baseline_3b_fp16_l40s_v1/`.
  - The folder is 1.2 GB, and `nsys_baseline.sqlite` (~0.4 GB) can be regenerated.

### 4b. Optimization grid: `opt_grid_v1_turing` (2026-10-16 05:24 → ~07:30 IST)

- **Jobs:**
  - 45330 was cancelled: a backend-check regex missed vLLM's `Using AttentionBackendEnum.TRITON_ATTN backend.` line. Fixed.
  - 45331 (`run_optimizations.sbatch`) ran everything. All ok: workload + quality 3/3, grid 18/18, AWQ 8/8.
- **Config:**
  - Cells: {none, ngram, draft} × {fp16kv, fp8kv}, 3 paired repeats with shuffled order.
  - **TRITON_ATTN pinned** for every cell.
  - ngram: `{"method":"ngram","num_speculative_tokens":4,"prompt_lookup_max":4,"prompt_lookup_min":2}`.
  - draft: `{"model":"Qwen/Qwen2.5-0.5B-Instruct","num_speculative_tokens":2}`.
  - Phases:
    - prefill_2k: 16×2048 for 20 s.
    - serve_b1: 32 Dolly-15k prompts, greedy, 256 tokens max.
    - serve_b16: 128 prompts.
    - longctx_b16: 64 prompts of ~3072 tokens each, 256 tokens max.
  - Warm-up 45 s.
  - Perplexity on WikiText-2 (65,472 tokens, 1024-token chunks).
  - AWQ × {fp16kv, fp8kv}.
  - No overlay (no sudo).
- **Results.** Ratios are vs `none_fp16kv`; baseline serve_b1 is 2.858 J/tok.

  | Cell | serve_b1 J/tok | serve_b1 speed | serve_b16 J/tok | longctx_b16 J/tok |
  |---|---|---|---|---|
  | fp8kv | 1.001 | 0.999 | 1.011 | **0.928** |
  | ngram | 0.900 | 0.892 | **1.153** | 1.024 |
  | draft | **0.798** | 0.755 | 1.045 | 1.060 |
  | ngram+fp8 | 0.880 | | 1.200 | 0.979 |
  | draft+fp8 | 0.825 | | 1.129 | 1.033 |
  | AWQ | **0.376** | 2.35 | 0.460 | 0.683 |
  | AWQ+fp8 | 0.378 | | 0.453 | 0.642 |

  - **Perplexity:** FP16 9.6735, FP8 10.356, AWQ 10.380, AWQ+FP8 11.282.
  - **Acceptance:** ngram ~0.20, draft ~0.60.
  - **Prefill/serve_b1 power ratio:** none 1.15, ngram 1.44, draft 1.92, draft+fp8 1.98, AWQ 1.30.
  - **Lossless share** (serve_b1 answers identical to the baseline): ngram and draft 0.81; any FP8 cell 0.03; AWQ 0.00.
  - **Additivity:** ngram+fp8 interacts at the borderline on serve_b1 (−0.020 ± 0.018). The draft+fp8 confidence intervals all include 0.
- **Files:**
  - Local: `results/l40s_turing/runs/opt_grid_v1_turing/`. It contains:
    - `opt_summary.md/.json`, `opt_table.csv`, `STATUS.md`
    - `figures/opt_additivity.png`, `figures/opt_energy_by_cell.png`
    - `workload/`, `raw/`, `traces/`, `units/`
  - Executed notebook: `results/l40s_turing/optimizations_grid_executed.ipynb`.
  - Slurm logs: `results/l40s_turing/logs/slurm-{45330,45331}.out`.
  - Remote: `~/team01_PAA/runs/opt_grid_v1_turing/`.

---

## 5. RTX PRO 5000 runs (team01@10.4.25.63)

### Environment

- **Folders:**
  - Project: `/data/cs3406/team01/paa-project/` (runs/, logs/).
  - Envs: `/data/cs3406/team01/envs/{vllm,jupyter}`.
  - Caches: `cache/`.
- **GPU:** RTX PRO 5000 Blackwell, SM 12.0, 48 GB, driver 595.84, CUDA 13.2.
  - **Power 250–300 W** (default 300 W); SM clocks 180–3090 MHz.
  - Full sudo, password protected (pass it through stdin or `PAA_SUDO_PW`).
- **Software:** vLLM 0.31.0, torch 2.13.0+cu132, transformers 5.17.0.
  - The venv must use **uv-managed CPython** (`uv venv --python 3.12 --python-preference only-managed`), because the system Python lacks `Python.h` and torch inductor fails without it.
- **Sensor:** NVML average power updates every ~499 ms, so use the *instantaneous* field. The energy counter updates every ~96 ms.
- **Launch method:** from the Mac over ssh with `jupyter nbconvert --to notebook --execute <nb> --output <nb>_executed --ExecutePreprocessor.timeout=-1`.
  - Env vars: `PAA_SUDO_PW`, `PAA_SLOT_END`, `PAA_SERVER=rtx`.
  - Logs: `paa-project/logs/*.log`.

### 5a. Baseline v2 + sweep: `baseline_3b_fp16_rtxpro5000_v2` (2026-10-16 02:32–05:08 IST, extension 12:53–13:16)

- **Config:** same as 4a (5 repeats, 60 s phases, b1/4/16/64, prefill 16×2048, FLASH_ATTN automatic), plus FP16 perplexity and a cap/clock sweep.
- **Results:**
  - Power: true idle 7.2 W; loaded idle 40.5 W.
  - **prefill_2k:** 300.0 W, 0.0072 J/tok, 28.7k tok/s.
  - **decode_b1:** 299.8 W, **1.2989 ± 0.0102 J/tok**, 161 tok/s.
  - decode_b16: 0.0894 J/tok.
  - decode_b64: 0.0261 J/tok, 8184 tok/s.
  - **Prefill/decode_b1 ratio 1.001 ± 0.002.** Every phase sits at the 300 W cap; the asymmetry shows up only in SM clock (prefill 1910 MHz vs decode 2458 MHz).
  - **FP16 perplexity:** 9.6732.
- **Sweep:** 27 runs, 3 repeats each, 30 s phases. Values are J/token relative to the 300 W default.

  | Setting | prefill | decode_b1 | decode_b16 | decode_b1 speed |
  |---|---|---|---|---|
  | cap 255 W | 0.930 | 0.893 | 0.898 | 0.981 |
  | cap 250 W | 0.915 | 0.871 | 0.893 | 0.977 |
  | clk 2317 | 0.988 | 0.900 | 0.877 | 0.983 |
  | clk 2055 | 0.966 | 0.811 | 0.798 | 0.953 |
  | clk 1800 | 0.914 | 0.789 | **0.737** | 0.866 |
  | clk 1545 | **0.851** | **0.765** | 0.761 | 0.750 |
  | clk 1297 | 0.906 | 0.873 | 0.832 | 0.637 |

  - Energy is **U-shaped in clock**, with the optimum at 1545–1800 MHz.
  - Once the clock is locked, a POLCA gap appears: 1.15× at 2317 MHz.
- **Look-aheads:**
  - Draft k=4: 0.893 J/tok, acceptance 0.675.
  - n-gram: 1.238 J/tok.
  - **FP8 KV failed** ("FlashInfer backend is not available"), which is why TRITON_ATTN is pinned in every grid.
- **Notes:**
  - A temperature confound was seen: the same phase drew 246 W at 56 °C and 275 W at 77 °C. Hence the 45 s warm-up later.
  - The GPU defaults were restored at the end.
- **Files:**
  - Local: `results/rtxpro5000/runs/baseline_3b_fp16_rtxpro5000_v2/`. It contains:
    - `summary.md/.json`, `sweep_summary.json`, `STATUS.md`, `phase_table.csv`
    - `figures/sweep_power_cap.png`, `figures/sweep_sm_clock.png`
    - `units/`, `traces/`, `profiles/` (nsys and ncu: 129 kernels, **not analysed**)
  - Executed notebooks: `results/rtxpro5000/baseline_rtxpro5000_v2_executed.ipynb` and `baseline_rtxpro5000_v2_sweepext_executed.ipynb`.
  - Logs: `results/rtxpro5000/logs/nbconvert_*.log`, `sweepext_*.log`.

### 5b. Grid + overlay + AWQ: `opt_grid_v1_rtx` (2026-10-16, 05:20 → 13:47 IST over several slots)

- **Config:** same as 4b, with TRITON_ATTN pinned, plus:
  - **Sudo overlay:** all 6 cells at cap 250 W, 2317 MHz and 1545 MHz, 2 repeats each.
  - **Overlay extension (ovext):** 1800 and 1297 MHz for the `none_fp16kv` and `draft_fp8kv` cells.
  - AWQ.
  - 68 runs in total.
- **Interruptions:**
  - The backend regex bug.
  - The slot was taken by team21 around 06:00.
  - A VPN drop around 09:11.
  - The run was resumed each time, finishing at 11:57–13:47.
  - The end-of-slot reset was confirmed: 300 W, clocks unlocked.
- **Results at default** (ratios vs `none_fp16kv`; baseline serve_b1 1.2396 J/tok):

  | Cell | serve_b1 J/tok | serve_b1 speed | serve_b16 J/tok | longctx_b16 J/tok |
  |---|---|---|---|---|
  | fp8kv | 1.017 | 0.998 | 1.030 | 0.961 |
  | ngram | 0.958 | 0.904 | 1.047 | 1.024 |
  | **draft** | **0.689** | 1.183 | **0.765** | 1.059 |
  | draft+fp8 | 0.718 | 1.067 | 0.806 | 0.996 |
  | **AWQ** | **0.438** | 2.089 | 0.489 | 0.779 |
  | AWQ+fp8 | 0.442 | 2.083 | 0.472 | 0.744 |

  - **Perplexity:** FP16 9.6732, FP8 10.3511, AWQ 10.3795, AWQ+FP8 11.2518.
  - **Lossless share:** ngram 0.81, draft 0.72, FP8 cells 0.03.
  - **Prefill/serve_b1 power ratio:** none 1.00, ngram 1.16, draft 1.25, draft+fp8 1.34.
- **Overlay** (J/tok relative to plain FP16 at default, n=2):

  | Workload | Cell | default | 250 W | 2317 | 1800 | 1545 | 1297 |
  |---|---|---|---|---|---|---|---|
  | serve_b1 | plain | 1.00 | 0.88 | 0.96 | 0.82 | **0.81** | 0.89 |
  | serve_b1 | draft+fp8 | 0.72 | 0.71 | 0.63 | **0.53** | **0.53** | 0.60 |
  | serve_b16 | plain | 1.00 | 0.91 | 0.93 | **0.75** | 0.78 | 0.83 |
  | serve_b16 | draft+fp8 | 0.81 | 0.77 | 0.70 | **0.57** | 0.60 | 0.66 |

  - The energy-optimal clock (1545–1800 MHz) **does not shift** when the optimizations are on.
- **Files:**
  - Local: `results/rtxpro5000/runs/opt_grid_v1_rtx/`. It contains:
    - `opt_summary.md/.json`, `opt_table.csv`, `STATUS.md`
    - `figures/opt_overlay.png`, `workload/`, `raw/`, `units/`
  - Executed notebooks: `results/rtxpro5000/optimizations_grid_executed.ipynb` and `optimizations_grid_ovext_executed.ipynb`.
  - Logs: `results/rtxpro5000/logs/optgrid_*.log`, `ovext_*.log`.
  - Note: STATUS.md says "overlay 20/20", which counts only the last session's subset.

---

## 6. A100 FP8-KV check (2026-10-23): not completed

- **Goal:** check that FP8 KV works on an A100 (SM 8.0) with FP16 and FP8 engines both on `FLASHINFER`.
- **`a100_backend_check_cell.py`** (Colab cell):
  - It installs uv, vLLM and flashinfer into `/content/vllm-env` and runs two engines.
  - It checks the backend, the FP8/FP16 KV-token ratio (should exceed 1.8), output similarity and decode b16 tok/s, then prints PASS/FAIL.
- **Colab A100-40GB run** (vLLM 0.32.0): both engines failed with `FileNotFoundError: 'ninja'`, because FlashInfer's JIT compile needs ninja.
  - **Fix applied, not re-run:** install ninja into the env, put the env's `bin` and `/usr/local/cuda/bin` on PATH, set `CUDA_HOME`, and print the nvcc version.
- **`a100_fp8_check.sbatch`** (turing node10, `--constraint=a100`, 1 GPU, 8 CPUs, 64 GB, 2 h):
  - It builds in `~/a100_fp8_check`, retries with `fp8_e5m2`, and writes `RESULT.txt`/`result.json`.
  - Its EXIT trap deletes the env and model (`KEEP_ENV=1` keeps them).
  - It has **never been run**.
- **Status:** deprioritized and optional. Run it only if the user asks, and remember that turing must stay idle unless they do.

---

## 7. Colab G4 (RTX PRO 6000 Blackwell Server Edition): full fresh study (2026-10-25)

### Setup

- **Colab session:**
  - Account devanshvarshney.ai@gmail.com, colab CLI 0.7.5.
  - Session `paa-g4` (G4, 8.9 CU/hr) ran 14:44 → 21:57 UTC and is now **stopped**.
  - Cost about 64 CU (balance 199.95 → 136.23). The user had capped it at 100 CU.
- **GPU:** 96 GB; power 600 W default (300–600 W range); max SM clock 2430 MHz; 301 supported clocks.
  - Root access, so `-pl` and `-lgc` work without sudo.
- **Software:** vLLM **0.32.0**, torch 2.13.0+cu132 (CUDA 13.2), flashinfer 0.7.0.post1, transformers 5.19.0, triton 3.7.1. Recorded in `results/rtxpro6000_g4/env/versions.json` and `pip_freeze.txt`.
- **User's choices:**
  - 3B model, chosen for KV headroom.
  - FP8 KV only; no AWQ.
  - Latest stable vLLM.
  - A brand-new run, independent of the earlier ones.
  - The POLCA baseline kept as stages 1 and 1b, as the user insisted.

### Harness (`colab_g4/`, uploaded to `/content/paa/` on the VM)

- **`setup.sh`:**
  - Builds a uv venv `/content/env` (Python 3.12, uv-managed).
  - Installs `vllm --torch-backend=auto`, plus ninja, nvidia-ml-py, datasets and flashinfer-python.
  - Downloads both models to `/content/cache/huggingface`.
- **`common.py`:**
  - Logging to `/content/out/run.log` (UTC).
  - NVML `Sampler` at 20 ms; `phase_stats` gives steady/peak W, energy-counter J/token, clocks and throttle fractions.
  - `apply_setting`/`restore_defaults` for caps and clocks.
  - **`run_probe`** runs one engine per process. It is **resumable**: a unit whose `raw/<unit>.json` has `ok=true` is skipped.
- **`probe.py`:** the phase kinds are idle, prefill, decode, ctx (a long-context `_fill` prefill, then decode that reuses the prefix cache), capacity, ppl, ppl_long and serve.
  - It records the vLLM metrics delta (spec-decode, prefix-cache and preemption counters).
  - **Fixed during the run:** each prefill call now gets a unique first token, so that prefix caching cannot serve prefill from cache (see "Bug" below).
- **`workload.py`:**
  - 128 Dolly-15k prompts.
  - WikiText-2 test text.
  - `long_ids.json`: 1,700,151 tokens from Gutenberg books 2600, 2701, 1342, 98 and 1400.
- **`run.py --stages ...`:** stage definitions (below). Markers go in `/content/out/markers/<stage>.{RUNNING,DONE,FAILED}`.
- **`analyze.py`:** stdlib only. Run `python3 colab_g4/analyze.py results/rtxpro6000_g4` to write `summary.md` and `summary.json` (mean ± 95% CI, paired ratios).
- **`colab_g4/ops/`:**
  - `driver0.py` runs setup and stage 0.
  - `driver_all.py` runs `run.py --stages 0,1,1b,2,3,4` with `PAA_DEADLINE`.
  - `driver_s3fix.py` moves cached-prefill stage-3 raw files aside and re-runs them.
  - `watch.sh <stage>` polls the markers.
  - SSH config template for rsync: `ProxyCommand colab ssh --proxy-mode -s <SESSION> -i ~/.ssh/colab_ed25519`.
- **Launch and monitoring:**
  - Launch: `colab exec -s paa-g4 --timeout 86400 -f driver_all.py` in the background.
  - Monitoring and sync: `rsync -a --partial -e "ssh -F <sshcfg>" colab-runtime:/content/out/ results/rtxpro6000_g4/`.

### Stages, configs and results

All attention runs on **TRITON_ATTN** (pinned). Stage-0 logs show FLASH_ATTN failed with FP8 ("Engine core initialization failed"); FLASHINFER worked but was not faster.

**Stage 0: preflight.**
- **Timing:** 12.9 min, then a 2.3 min second pass. Each pass had 1 expected failure, the FLASH_ATTN-FP8 probe.
- **Sensor:** instantaneous power updates every 0.095 s; idle 45 W; matmul load 600 W at 2129 MHz; `-pl 400` → 399.9 W; `-lgc 1500` → 1492 MHz.
- **Backend benchmark** (tok/s, FP16 / FP8):

  | Backend | b16 at 8k | b1 at 2k |
  |---|---|---|
  | TRITON_ATTN | 1750 / 2120 | 183 / 184 |
  | FLASHINFER | 1753 / 2144 | 168 / 171 |

- **KV capacity:** FP16 2.24M tokens, FP8 4.49M.
- **Speculation:** draft k=2 and ngram both work on TRITON_ATTN.
- **Files:** `s0/`.

**Stage 1: POLCA baseline.**
- **Setup:** 5 repeats, 43 min, `max_model_len` 4096, prefix caching off.
- **Phases:** warm-up 45 s, idle 30 s; shuffled prefill_2k (16×2048) and decode b1/4/16/64 (256 tokens); 60 s phases, 15 s gaps.
- **Results** (power ratio = prefill W ÷ this phase's W):

  | Phase | Steady W | J/tok | tok/s | Prefill/decode power ratio |
  |---|---|---|---|---|
  | idle (loaded) | 87.8 | | | |
  | prefill_2k | **599.9** (SwPowerCap 100%) | 0.0118 | 50,663 | |
  | decode_b1 | 286 | 1.505 | 190 | **2.10 ± 0.07** |
  | decode_b16 | 293 | 0.1013 | 2,887 | 2.05 |
  | decode_b64 | 367 | 0.0365 | 10,065 | 1.63 |

- **WikiText-2 perplexity:** FP16 **9.6736**, FP8 **10.342**. These match the RTX 5000 run.
- **Files:** `s1/`.

**Stage 1b: cap and clock sensitivity.**
- **Setup:** 24 runs, 74 min; caps 600/500/400/300 W and clocks 2100/1800/1545/1297 MHz; 3 repeats; prefill_2k, decode_b1 and decode_b16 at 30 s each.
- **Results** (all values relative to 600 W):

  | Setting | Prefill/decode_b1 power ratio | Prefill J/tok | Prefill speed | Decode b1 J/tok | Decode b1 speed |
  |---|---|---|---|---|---|
  | cap 600 | **2.14 ± 0.03** | 1.00 | 1.00 | 1.00 | 1.00 |
  | cap 500 | 1.77 | 0.90 | 0.93 | 1.01 | 1.00 |
  | cap 400 | 1.43 | 0.81 | 0.82 | 1.00 | 1.00 |
  | cap 300 | **1.05 ± 0.02** | 0.75 | 0.67 | 1.03 | 0.99 |
  | clk 2100 | 1.92 | 0.88 | 0.93 | 0.94 | 0.98 |
  | clk 1800 | 1.72 | 0.79 | 0.81 | **0.85** | 0.93 |
  | clk 1545 | 1.70 | 0.78 | 0.70 | **0.84** | 0.82 |
  | clk 1297 | 1.61 | 0.76 | 0.60 | 0.86 | 0.70 |

- **Conclusion:** the RTX 5000's ratio of 1.00 is caused by its 300 W cap. Caps only make prefill cheaper; locked clocks are what make decode cheaper.
- **Best setting per phase:** prefill → cap 300; decode → 1545 MHz.
- **Files:** `s1b/`.

**Stage 2: long-context KV sweep, FP16 vs FP8 KV.**
- **Setup:** 14 runs, 71 min; `max_model_len` 32768, `gpu_mem` 0.92, prefix caching on.
- **Grid:** ctx {2k, 8k, 32k} × batch {1, 16, 32}, decode 256 tokens in 12 s windows (the decode reuses the prefix cache, so it is pure decode); 3 repeats.
- **Results.** "KV/weights" is the ratio of KV-cache bytes to weight bytes read per decode step (the theoretical value analyze.py prints for FP16).

  | ctx × batch | KV/weights | FP8 J/tok vs FP16 | FP8 speed |
  |---|---|---|---|
  | 2k × 1 | 0.01 | 1.00 | 1.01 |
  | 2k × 32 | 0.42 | 0.88 | 1.13 |
  | 8k × 32 | 1.59 | 0.75 | 1.27 |
  | 32k × 1 | 0.19 | 0.91 | 1.09 |
  | 32k × 16 | 3.07 | **0.65** | **1.49** |
  | 32k × 32 | 6.14 | **0.63** | **1.51** |

- **Long prefill:** 32k prefill is ~11% cheaper per token with FP8.
- **Capacity point** (96 × 32k submitted at once, end to end):
  - FP8 is 1.16× faster and uses 0.87× the J per output token (4.02 vs 4.63).
  - No preemptions (vLLM queues instead).
- **Long-window perplexity** (book text, 8 windows):

  | Window | FP16 PPL | FP8 PPL | FP8/FP16 |
  |---|---|---|---|
  | 2k | 13.77 | 15.29 | 1.11 |
  | 8k | 13.54 | 16.31 | 1.20 |
  | 32k | 12.90 | 16.02 | **1.24** |

  - Likely cause: uncalibrated FP8 scales (unverified).
- **Files:** `s2/`.

**Stage 3: speculation × KV precision grid.**
- **Setup:** 18 runs, 3 repeats. Cells: {none, ngram, draft} × {fp16kv, fp8kv}.
  - ngram: `{"method":"ngram","num_speculative_tokens":4,"prompt_lookup_max":4,"prompt_lookup_min":2}`.
  - draft: `{"model":"Qwen/Qwen2.5-0.5B-Instruct","num_speculative_tokens":2}`.
- **Phases:** prefill_2k, serve_b1 (32 prompts), serve_b16 (128), ctx_b4_32k, ctx_b16_16k.
- **Results** (J/token vs `none/fp16kv`):

  | Phase | fp8 | ngram | draft | draft+fp8 |
  |---|---|---|---|---|
  | prefill_2k | 0.98 | 1.01 | 1.19 | 1.16 |
  | serve_b1 | 1.01 | 0.95 (accept 0.03) | **0.80** (accept 0.61) | **0.80** |
  | serve_b16 | 1.03 | 1.35 | 0.95 | 0.96 |
  | ctx_b4_32k | **0.80** | 2.28 | 2.04 | 1.82 |
  | ctx_b16_16k | **0.71** | 1.26 | 1.23 | 1.00 |

  - **Speculation at long context:** about **4× slower**, drawing about 150 W even with 72% acceptance. My hypothesis, unverified: TRITON_ATTN uses a poorly parallel kernel when the query length is above 1 (spec verify), with Qwen-3B's 2 KV heads at 32k. It may well be a backend artifact.
  - **Additivity** (actual ÷ predicted): about 1.0, except ~1.12–1.14 at long context.
  - **Prefill/serve_b1 power ratio:** none 2.11, ngram 2.25, draft 2.80.
  - **Lossless share** (identical greedy answers): fp16kv speculation 0.84–0.85; fp8kv speculation **0.08**.
- **Bug:**
  - Before the probe.py fix (patched about 18:58 UTC), prefill_2k re-sent 4 fixed prompt sets while prefix caching was on, so ~98% of prefill tokens were cache hits.
  - 10 runs were affected (all of r1, plus r2 none_fp16, none_fp8, ngram_fp16 and draft_fp16).
  - They were moved to `s3/raw_cachedprefill/` (kept, not used) and re-run 21:09–21:57 UTC (`driver_s3fix.py`).
  - The current `s3/raw/` holds all 18 runs, clean (0 prefix-cache hits in prefill).
  - Stage 1 and 1b had prefix caching off, so they are unaffected. Stage 4 ran entirely after the fix.
- **Files:** `s3/`.

**Stage 4: cells under caps and clocks.**
- **Setup:** 30 runs, 93 min. Cells none/fp16, none/fp8 and draft/fp8 × {cap 600, 400, 300; clk 1800, 1545}, 2 repeats.
- **Phases:** prefill_2k, serve_b1, ctx_b16_16k.
- **Best setting per cell** (J/token vs none/fp16 at 600 W):

  | Phase | none/fp16 | none/fp8 | draft/fp8 |
  |---|---|---|---|
  | prefill_2k | 0.74 (cap 300) | **0.71** (cap 300) | 0.87 (cap 300) |
  | serve_b1 | 0.84 (1545) | 0.84 (1545) | **0.585** (1545; 1800 gives 0.62), speed 0.97 |
  | ctx_b16_16k | 0.81 (1545) | **0.59** (1545), speed 1.11 | 0.80 (1545) |

  - Caps never touch decode, because decode stays below the cap. Clock locks stack multiplicatively with the software optimizations.
- **Files:** `s4/`.

### G4 file layout (`results/rtxpro6000_g4/`, 93 MB, checksum-verified against the VM: 452/452 files)

| Path | Contents |
|---|---|
| `summary.md`, `summary.json` | All tables, from `analyze.py` |
| `run.log` | Full UTC timeline of every unit |
| `s<stage>/raw/*.json` | Per-unit results: phases, metrics deltas, `ok` flag |
| `s<stage>/traces/*.csv` | 20 ms NVML traces |
| `s<stage>/logs/*.log` | vLLM engine logs |
| `s<stage>/cfg/*.json` | Exact config per unit |
| `s3/raw_cachedprefill/` | The 10 invalid pre-fix stage-3 units, kept for the record |
| `env/` | versions.json, pip_freeze.txt |
| `workload/` | Prompts, WikiText-2, long_ids.json, workload_info.json |
| `logs/` | setup.log, batch_0.out, batch_all.out, batch_s3fix.out, pip errors |
| `markers/` | Stage markers |

Some stray local leftovers (`*.json.probe` temp files, old `*.RUNNING` markers, `.DS_Store`) exist only locally and are harmless.

---

## 8. Cross-GPU headline findings

1. **The POLCA asymmetry (prefill power ÷ decode b1 power) depends on the GPU and its cap:**

   | GPU | Ratio |
   |---|---|
   | T4, 70 W | 0.96 |
   | RTX 5000, 300 W | 1.00 |
   | L40S, 350 W | 1.22 |
   | RTX 6000 at 300 W | 1.05 |
   | RTX 6000 at 600 W | **2.14** |

   Low caps flatten the ratio because they throttle only prefill.
2. **Power caps** only make prefill cheaper. **Locked SM clocks** are the lever for decode: 1545–1800 MHz is optimal on both Blackwell cards (RTX 5000: 0.77×; RTX 6000: 0.84×).
3. **FP8 KV** saves nothing at short context (≈1.0× on all GPUs). Savings grow with the KV/weights byte ratio, up to 0.63× at 32k × 32 on the G4. It costs quality: WikiText PPL ×1.07, long-context PPL up to ×1.24, and greedy outputs diverge.
4. **Draft speculation** is the best software lever at batch 1: 0.69× (RTX 5000), 0.80× (L40S, G4). It is neutral to harmful at batch 16 and at long context. n-gram helps little on real chat prompts (acceptance 0.03–0.24).
5. **Combined best results:**
   - RTX 5000: draft+fp8 at 1545–1800 MHz gives 0.53×.
   - G4: draft+fp8 at 1545 MHz gives 0.585× for serve_b1, and FP8 at 1545 MHz gives 0.59× for 16k context.
6. **AWQ** (earlier GPUs only): 0.38–0.44× J/tok at batch 1, 2.1–2.35× faster, PPL 10.38.

---

## 9. Open items and suggested next steps

- **Write-up:**
  - The slide deck (artifact above) and `main.tex` are outdated. Update them with sections 4–8.
  - Figures for the G4 run don't exist yet. `summary.json` has everything needed to plot.
- **Nsight Compute counters** (L40S 123 kernels, RTX 129 kernels in `profiles/`) were never analysed. This was the proposal's "compute vs memory attribution" criterion.
- **Unverified hypotheses to check if time allows:**
  - The TRITON_ATTN spec-verify slowdown at long context could be tested with FLASHINFER on a G4.
  - FP8 KV perplexity with calibrated scales (`calculate_kv_scales=True` or similar).
- **A100 FP8 check:** optional and unrun. See section 6, and remember the turing idle rule.
- **Statistics:** the RTX overlay and G4 stage 4 have n=2, so their confidence intervals are wide.
- **Baselines are not directly comparable:**
  - The baseline notebooks (FLASH_ATTN, forced-length decode) differ from the grids (TRITON_ATTN, Dolly prompts).
  - Within a grid, compare against that grid's `none_fp16kv` cell.
- **G4 rerun recipe**, if one is needed:
  1. `colab new -s <name> --gpu G4` (after user approval).
  2. Upload `colab_g4/*` to `/content/paa/`.
  3. Run `colab_g4/ops/driver0.py`, then `driver_all.py`.
  4. Monitor with `ops/watch.sh <stage>` (edit `S=` inside it).
  5. Rsync, checksum, `colab stop`.

  The whole chain takes about 7 h and about 64 CU.
