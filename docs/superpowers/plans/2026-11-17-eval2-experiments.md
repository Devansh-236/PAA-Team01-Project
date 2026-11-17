# Eval 2 Experiments Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend the G4 harness with the Eval 2 stages (preflight, then E1, E3, P, E2, E2b, E4, E5, pass rate), dry-run them locally, run them in one Colab G4 session, and turn the results into analysed tables and figures that carry a prediction for every experiment.

**Architecture:**
- New stages live in `colab_g4/eval2.py`, a runner that mirrors `run.py`'s marker loop. It reuses `common.run_probe`, which gains a `wrapper` argument for ncu and nsys.
- `probe.py` gains an `edit` phase kind and NVTX ranges.
- Code workloads are built by `workload_code.py`. CanItEdit pass rate is scored by `passrate.py` on the VM.
- A local `fake_vllm` stub makes the whole chain dry-runnable on the Mac. The output is analysed by `analyze_eval2.py`, which uses only the standard library.

**Tech Stack:**
- VM: Python 3.12 (uv venv), vLLM 0.32.0 pinned, NVML (`nvidia-ml-py`), Nsight Compute and Systems, HF `datasets`.
- Mac: Python 3.9 standard library for the harness dry run and analysis, matplotlib 3.9 for figures, `unittest`, since pytest is not installed.

**Spec:** `docs/superpowers/specs/2026-11-17-eval2-experiments-design.md`

## Global Constraints

- **Models:**
  - target `Qwen/Qwen2.5-Coder-3B-Instruct`, draft `Qwen/Qwen2.5-Coder-0.5B-Instruct`;
  - control `Qwen/Qwen2.5-3B-Instruct` (E1 only);
  - `dtype` float16, as in Eval 1.
- **Software pin:** vLLM 0.32.0, torch 2.13.0+cu132, flashinfer-python 0.7.0.post1. If the pin fails, fall back to the latest version and record it in `env/versions.json`.
- **Shared engine settings:** TRITON_ATTN pinned unless a card says otherwise; prefix caching on; `max_model_len` 32768; `gpu_mem` 0.92; 45 s warm-up; NVML every 20 ms. E1 uses 4096, prefix off, `gpu_mem` 0.85, as stage 1b did.
- **Speculation configs:**
  - ngram k=4: `{"method":"ngram","num_speculative_tokens":4,"prompt_lookup_max":4,"prompt_lookup_min":2}`
  - ngram k=8: same, with `num_speculative_tokens` 8.
  - draft k=2/4: `{"model": DRAFT, "num_speculative_tokens": k}`, with the fallback form `{"method":"draft_model",...}` taken from `run.DRAFT_LADDER`.
- **Python version:** the harness code must run on Python 3.9 on the Mac. No `match`, no `X | Y` type unions.
- **Output paths:** everything goes under `$PAA_OUT/s5*/` (`/content/out` on the VM). Local results go to `results/rtxpro6000_g4_eval2/`.
- **Colab:** follow the colab-operator skill. That means `-s paa-e2` and `--timeout` on every command, launching with a background `exec`, checksum-verifying before `colab stop`, and confirming with `colab sessions` and `colab usage` afterwards.
- **Approval before Colab:** the user approves the session before `colab new`.
- **Never** touch turing. **Never** add AI-assistant attribution to commits or files (team rule). Commit only when the user asks.

## Review Focus

1. **A unit that crashes mid-phase** (OOM at 32k with a draft model, or FlashInfer+spec failing): it must record `ok=false` with error lines, and the stage must continue. *Test: dry run with `FAKE_VLLM_FAIL=draft` in Task 6.*
2. **An edit output with no code block, or a truncated one:** `passrate.extract_code` must return the raw text and the test must count it as a fail, never crash. *Test: Task 3.*
3. **CanItEdit tests that import a missing library:** they must be classified `env_error` and excluded from the denominator, and the runnable subset must come from reference `after` solutions. *Test: Task 3.*
4. **A locked clock left on after a crash:** `run_probe` already restores it in `finally`. The new `wrapper` path must keep that. *Test: Task 2 dry run asserts that the `restored` key exists for E4 units.*
5. **The ncu/nsys binary missing or denied:** the profiling stage logs it and continues, and analysis reports "not captured". *Test: dry run on the Mac, where no ncu exists, in Task 6.*

---

### Task 1: fake vLLM stub and the probe `edit` phase

**Files:**
- Create: `colab_g4/fake_vllm/vllm/__init__.py`, `colab_g4/fake_vllm/vllm/inputs.py`
- Modify: `colab_g4/probe.py` (new `edit` kind; NVTX range around each phase when `cfg["nvtx"]`)
- Test: `colab_g4/tests/test_probe_edit.py`

**Interfaces:**
- **Produces, `edit` phase config:** `{"name", "kind": "edit", "prompts_path", "n", "batch", "max_tokens", "fill_first": bool, "keep_outputs": bool}`.
  - `prompts_path` is JSON `[{"id": int, "prompt": str}]`.
  - When `fill_first` is set, `prompts[0]` is generated with `max_tokens=1` before the timed window. It is recorded as a phase named `<name>_fill`, kind `prefill_long`, using the same pattern as `ctx`.
- **The `edit` phase record adds:** `requests`, `output_tokens`, `input_tokens`, latency stats, and `outputs: {id: text}` when `keep_outputs` is set.
- **The fake `vllm` package exposes:** `__version__ = "0.0-fake"`, `LLM(**kw)`, `SamplingParams(**kw)`, `inputs.TokensPrompt` (a dict subclass).
  - `LLM.generate(prompts, sp, use_tqdm=False)` returns objects with `.prompt_token_ids`, `.outputs[0].token_ids` and `.outputs[0].text`, and `.prompt_logprobs` when `sp.prompt_logprobs` is not None.
  - `LLM.get_metrics()` returns objects with `.name`/`.value` for `vllm:spec_decode_num_accepted_tokens`, `vllm:spec_decode_num_draft_tokens`, `vllm:spec_decode_num_drafts`, `vllm:prefix_cache_queries` and `vllm:prefix_cache_hits`.
  - `LLM.get_tokenizer()` returns an object with `.encode(text, add_special_tokens=False)`.
  - It prints `Using TRITON_ATTN backend` and `GPU KV cache size: 2,244,176 tokens` to stdout on init.
  - With env `FAKE_VLLM_FAIL=<substring>`, init raises `RuntimeError` when that substring appears in `json.dumps(kw)`.
  - With env `FAKE_VLLM_CALC_SCALES_REJECT=1`, init raises `TypeError` on `calculate_kv_scales`.
  - Fake output text for an edit prompt is the code between the first ```` ```python ```` and ```` ``` ```` in the prompt, re-wrapped in a code block.
  - Each generate call sleeps `0.001 × tokens`.

- [ ] **Step 1:** Write `test_probe_edit.py`. It writes `cfg.json` with model `x`, `phases=[{"name":"edit_b1","kind":"edit","prompts_path":P,"n":3,"batch":1,"max_tokens":64,"keep_outputs":True}]`, with P holding 3 prompts. It runs `probe.py cfg out.json` with `PYTHONPATH=fake_vllm` and `PAA_TIME_SCALE=0.01`, then asserts:
  - `out["ok"] is True`;
  - the phase `edit_b1` has `requests == 3`;
  - `set(outputs) == {"0","1","2"}`;
  - `output_tokens > 0`.

  It then adds a second case, `fill_first=True` with batch 2. That case asserts a phase `edit_b1_fill` exists before `edit_b1`.
- [ ] **Step 2:** Run `cd colab_g4 && python3 -m unittest tests.test_probe_edit -v`. Expected: FAIL, unknown kind or missing package.
- [ ] **Step 3:** Implement the fake package and the `edit` kind in `probe.py`, reusing `_lat_stats`.
  - NVTX: when `cfg.get("nvtx")`, wrap each phase in `torch.cuda.nvtx.range_push(name)`/`range_pop()`, inside `try/except ImportError`. The fake has no torch, so this is skipped.
- [ ] **Step 4:** Run the test again. Expected: PASS, 2 tests.

### Task 2: `run_probe` wrapper and the `eval2.py` stage runner

**Files:**
- Modify: `colab_g4/common.py` (`run_probe(..., wrapper=None)`)
- Create: `colab_g4/eval2.py`
- Test: `colab_g4/tests/test_eval2_dry.py`

**Interfaces:**
- **Consumes:** `run.shuffled`, `run.warm`, `run.prefill`, `run.ctx_phase`, `run.settings`, `run.NGRAM`, `run.KV` (importing `run` is safe because its main is guarded); `common.run_probe`, `stage_dirs`, `time_ok`, `log`, `load_json`, `save_json`.
- **Produces:**
  - `run_probe(sd, name, cfg, timeout_s, setting=None, env_extra=None, wrapper=None)`. `wrapper` is a list of argv strings prepended to `[VPY, probe.py, cfg, out]`.
  - `eval2.py --stages 5p,5a,5b,5c,5d,5e,5f,5g,5t`, with markers `$OUT/markers/<stage>.{RUNNING,DONE,FAILED}`, as in `run.py`.
  - `eval2.CHOICE5 = f"{OUT}/s5p/choice.json"` with keys `flashinfer_spec_ok`, `kv_scales_ok`, `ncu`, `nsys` (path or None), `ncu_ok`, `draft_spec`, `e2b_backend`.
  - `eval2.spec_engine(spec: str, kv: str) -> dict`. `spec` is in `{"none","ngram4","ngram8","draft2","draft4"}` and `kv` in `{"fp16kv","fp8kv","fp8calc"}`; `fp8calc` maps to `{"kv_cache_dtype":"fp8","calculate_kv_scales":True}`.
  - `eval2.cfg5(model, backend, max_len, gpu_mem, prefix, engine, phases, long_ids, **extra) -> dict`, in the same shape as `run.base_cfg`.
- **Stage contents** (unit names are fixed, because analysis keys on them):
  - **`5p` preflight:**
    - workload build: run `workload_code.py`, from Task 4;
    - `pre_triton_draft2`, `pre_flashinfer_draft2`: ctx_b4_8k, 6 s;
    - `pre_kvscales`: fp8calc, ctx_b1_2k;
    - ncu probe: `ncu --metrics gpu__time_duration.sum -c 1 <VPY> -c "import torch;(torch.ones(8,device='cuda')+1).sum().item()"`, `ncu_ok = rc==0 and "ERR_NVGPUCTRPERM" not in out`;
    - nsys located with `find_tool` logic copied from the Eval 1 notebook.
  - **`5a`:** `r{r}_{coder|qwen}`, r = 1..3, shuffled. Phases: `warm(45)`, `idle_loaded` 10 s, then shuffled `prefill(30)`, `decode_b1` and `decode_b16` at 30 s.
  - **`5b`:** `r{r}_{spec}_{backend}` for spec in {none, ngram4, draft2}, backend in {TRITON_ATTN, FLASHINFER}, r = 1..2. Phases: `warm(45)`, idle, then shuffled `ctx_phase(4,32000,·,15)` and `ctx_phase(16,16000,·,15)` with `long_ids=code_long_ids.json`. FLASHINFER spec cells are skipped when `flashinfer_spec_ok` is False.
  - **`5c`:**
    - `ncu_none` and `ncu_draft2`. These use `enforce_eager=True` and env `VLLM_ENABLE_V1_MULTIPROCESSING=0`. The wrapper is `[ncu, "--nvtx", "--nvtx-include", "decode_b1/", "--nvtx-include", "decode_b16/", "--nvtx-include", "prefill_2k/", "--metrics", M, "--launch-count", "1500", "--target-processes", "all", "-o", rep, "-f"]`, where `M = gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed`. Phases: `prefill_2k` (max_calls 1), `decode_b1` and `decode_b16` (decode_len 2, max_calls 1). Afterwards: `ncu --import rep.ncu-rep --csv --page raw > rep_raw.csv`.
    - `nsys_{none,draft2}_TRITON_ATTN` and `nsys_draft2_FLASHINFER`. Wrapper: `[nsys, "profile", "-o", rep, "--force-overwrite=true", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none", "--cuda-graph-trace=node"]`. Phase: `ctx_phase(4,32000,·,8)`. Afterwards: `nsys stats --report cuda_gpu_kern_sum --format csv --output rep rep.nsys-rep`.
    - Both are skipped, with a log line, when the tool is missing or `ncu_ok` is False.
  - **`5d`:** `r{r}_{spec}_{kv}` for (spec, kv) in `[(none,fp16kv),(ngram4,fp16kv),(ngram8,fp16kv),(draft2,fp16kv),(draft4,fp16kv),(none,fp8kv),(ngram4,fp8kv)]`, r = 1..3. Phases: `warm(45)`, idle 10 s, then shuffled `edit_b1` (n 105, batch 1, max_tokens 2048, keep_outputs) and `edit_b16` (n 105, batch 16, max_tokens 2048).
  - **`5e`:** backend = `e2b_backend` = the backend with the lower mean (draft2 J/tok ÷ none J/tok) at ctx_b4_32k in the `s5b` raws, default TRITON_ATTN. It is written to CHOICE5. Units: `r1_{none,ngram4,draft2}`. Phase: `edit_long_b4` (prompts `edit_long_prompts.json`, n 32, batch 4, max_tokens 2048, fill_first, keep_outputs).
  - **`5f`:** `r{r}_{spec}_clk{MHz}` for spec in {none, ngram4, draft2} × `settings([], [1800,1545])`, r = 1..3. Phases: `warm(20)`, idle 10 s, `edit_b1` (keep_outputs), with `setting=("clk",MHz)`.
  - **`5g`:** only if `kv_scales_ok`.
    - `ppl_{fp16kv,fp8kv,fp8calc}`: prefix off, `max_num_batched_tokens` 4096. Phases: `ppl` on wikitext2 (from the existing workload, rebuilt by `workload_code.py`), and `ppl_long` W in {2048, 8192, 32000} on `code_long_ids` with 8 anchors.
    - `edit_fp8calc`: `edit_b1` (keep_outputs).
  - **`5t`:** `passrate.score_all(OUT)` (Task 3), writes `s5t/passrate.json`.
- **Time estimates for `time_ok`:**

  | Stage | Minutes per unit |
  |---|---|
  | 5a | 5 |
  | 5b | 6 |
  | 5c | 12 |
  | 5d | 9 |
  | 5e | 10 |
  | 5f | 6 |
  | 5g | 15 |

- [ ] **Step 1:** Write `test_eval2_dry.py`. It runs `eval2.py --stages 5p,5a,5b,5c,5d,5e,5f,5g,5t` with env `PAA_OUT=<tmp>`, `PAA_VPY=python3`, `PYTHONPATH=fake_vllm` and `PAA_TIME_SCALE=0.002`, with workload files pre-seeded by a fixture (`tests/fixtures/`). It asserts:
  - every marker is `.DONE`;
  - unit counts: s5a 6, s5b 12, s5d 21, s5e 3, s5f 18, s5g 4;
  - all of those units are `ok`;
  - s5c units are skipped (no ncu on the Mac), with `choice.json["ncu"] is None`;
  - every s5f raw has a `restored` key.
- [ ] **Step 2:** Run it. Expected: FAIL (no `eval2.py`).
- [ ] **Step 3:** Implement the `wrapper` in `run_probe` (`cmd = (wrapper or []) + [VPY, ...]`), then `eval2.py`. `5p` skips the workload build when `PAA_SKIP_WORKLOAD=1`, which the test sets.
- [ ] **Step 4:** Run it. Expected: PASS. Add a second test that runs with `FAKE_VLLM_FAIL=Coder-0.5B`. It asserts that draft units have `ok=false` with `error_lines`, that the other units are ok, and that the markers are `.DONE`.

### Task 3: CanItEdit pass-rate scorer

**Files:**
- Create: `colab_g4/passrate.py`
- Test: `colab_g4/tests/test_passrate.py` (synthetic fixtures only: no dataset code runs on the Mac)

**Interfaces:**
- **Produces:**
  - `extract_code(text: str) -> str`: the last ```` ```python ```` block, else the last ```` ``` ```` block, else the raw text.
  - `run_one(code: str, tests: str, timeout_s: int = 30, python: str = "python3") -> str`. It writes `code + "\n\n" + tests` to a temp dir and runs it. It returns `"pass"`, `"fail"`, `"timeout"` or `"env_error"`. `env_error` means `ModuleNotFoundError` or `ImportError` appears in stderr.
  - `score_all(out_dir: str, problems_path: str = f"{out}/workload/edit_problems.json") -> dict`. It scores every raw JSON under `s5d`, `s5e`, `s5f` and `s5g` whose phases carry `outputs`. Runnable subset = the ids whose reference `after` returns `"pass"`. It returns `{"runnable_ids": [...], "reference": {id: status}, "units": {"s5d/r1_none_fp16kv/edit_b1": {"pass": n, "n": m, "per_id": {...}}}}` and writes it to `s5t/passrate.json`.
- [ ] **Step 1:** Write the tests:
  - `extract_code("blah\n```python\nx=1\n```\n")=="x=1\n"`;
  - no fence → raw text;
  - `run_one("def f():\n return 2", "assert f()==2")=="pass"`;
  - `"assert f()==3"` → `"fail"`;
  - `"import not_a_module_xyz"` → `"env_error"`;
  - `"while True: pass"` with `timeout_s=1` → `"timeout"`;
  - `score_all` on a fixture tree with 2 problems and one unit. Its expected dict: one runnable id, and `pass/n` = 1/1.
- [ ] **Step 2:** Run `python3 -m unittest tests.test_passrate -v`. Expected: FAIL.
- [ ] **Step 3:** Implement it with stdlib `subprocess`, `tempfile` and `re`.
- [ ] **Step 4:** Run the tests. Expected: PASS, 7 tests.

### Task 4: code workloads, pinned setup, and the driver

**Files:**
- Create: `colab_g4/workload_code.py`, `colab_g4/setup_eval2.sh`, `colab_g4/ops/driver_eval2.py`, `colab_g4/ops/watch_eval2.sh`
- Test: `colab_g4/tests/test_workload_code.py` (pure functions only)

**Interfaces:**
- **`workload_code.py <out_dir> <coder_model>` writes under `<out_dir>`:**
  - `edit_problems.json`: `[{"id","before","after","tests","instruction"}]`, all 105 problems, using `instruction_descriptive`.
  - `edit_prompts.json`: `[{"id","prompt"}]`. The prompt is the chat template applied to `EDIT_TEMPLATE.format(instruction=..., before=...)`.
  - `edit_long_prompts.json`: 32 items, ids from `random.Random(0)`. Each user message starts with `REPO_HEADER` plus the same 16,000-token stdlib text, then the edit template.
  - `code_long_ids.json`: at least 1.2M token ids from `*.py` files under `sysconfig.get_paths()["stdlib"]`, sorted by path, joined with `# ===== file: <relpath> =====` headers.
  - `wikitext2.txt`: as in `workload.py`.
  - `workload_code_info.json`.
- **Pure helpers (tested):**
  - `build_edit_prompt(instruction: str, before: str) -> str`, with `EDIT_TEMPLATE = "Edit the following Python file according to the instruction. Reply with the complete updated file in a single ```python code block and nothing else.\n\nInstruction: {instruction}\n\n```python\n{before}\n```"`;
  - `REPO_HEADER = "Repository context (other files in this project):\n\n"`;
  - `long_context_text(ids: list, decode: callable, n_tokens: int) -> str`, which returns the decode of the first `n_tokens` ids.
- **`setup_eval2.sh`:**
  - It is `setup.sh` with `vllm==0.32.0` and `flashinfer-python==0.7.0.post1` pinned, falling back to unpinned with a log line.
  - It downloads the 4 models and writes `env/versions.json` plus `pip_freeze.txt`.
- **`driver_eval2.py`:** runs `setup_eval2.sh`, then `eval2.py --stages 5p,5a,5b,5c,5d,5e,5f,5g,5t` with `PAA_DEADLINE` = launch + 9 h. Output goes to `/content/out/logs/batch_eval2.out`.
- [ ] **Step 1:** Tests: `build_edit_prompt("Add x","a=1\n")` contains `"Instruction: Add x"` and ```` "```python\na=1\n```" ````; `long_context_text(list(range(10)), lambda ids: ",".join(map(str, ids)), 3) == "0,1,2"`.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement. The heavy imports (`transformers`, `datasets`) go inside `main()`, so the tests import cleanly on the Mac.
- [ ] **Step 4:** Run them. Expected: PASS. Then `bash -n setup_eval2.sh` and `python3 -m py_compile ops/driver_eval2.py`.

### Task 5: `analyze_eval2.py` (stdlib)

**Files:**
- Create: `colab_g4/analyze_eval2.py`
- Test: `colab_g4/tests/test_analyze_eval2.py` (run on the Task 2 dry-run tree)

**Interfaces:**
- **Consumes:** `analyze.mci`, `fmt`, `acc`, `ph` (import `analyze` after setting `sys.argv`, or refactor them into `colab_g4/stats.py` and import that from both). The raw layout is the one Task 2 produces.
- **Produces:** `python3 analyze_eval2.py <dir>` writes `<dir>/summary_eval2.md` and `<dir>/summary_eval2.json`, with these top-level keys:
  - **`e1`:** for each model, mean ± CI of decode_b1 J/tok, decode_b16 J/tok and prefill/decode_b1 power ratio, plus `coder_vs_qwen` paired ratios.
  - **`e3`:** for each (backend, spec, phase), J/tok and tok/s ratio vs `none` of the same backend and repeat, plus acceptance.
  - **`e2`:** for each cell and phase:
    - J/tok, J/edit (= phase energy_J / requests), tok/s and their ratios vs none_fp16kv;
    - accept_rate and mean_accepted_len;
    - `lossless` (the share of ids whose output equals none_fp16kv's from the same repeat);
    - `pass_rate` from s5t.
  - **`e2b`**, **`e4`:** e4 includes `predicted = ratio(spec @600) × ratio(none @clk)` next to the measured value.
  - **`e5`:** PPL table plus ratios vs fp16kv.
  - **`prof`:** from ncu raw CSV, the top kernels by time, with `dram%` and `sm%`, grouped by NVTX range. From nsys, the top 8 kernels by GPU-time share for each unit.
  - **`predictions`:** each row of `docs/eval2/predictions.json` (Task 7) with its measured value and verdict, `held` or `missed`.
- [ ] **Step 1:** Test on the dry-run tree. It asserts that the JSON has keys `e1`, `e2`, `e3`, `e4`, `e5` and that `e2["ngram4_fp16kv"]["edit_b1"]["J_ratio"]["n"] == 3`.
- [ ] **Step 2:** Run it. Expected: FAIL.
- [ ] **Step 3:** Implement it, following the `analyze.py` style of paired ratios within a repeat.
- [ ] **Step 4:** Run it. Expected: PASS.

### Task 6: full local dry run (gate before Colab)

- [ ] **Step 1:** Run the whole chain locally: `PAA_OUT=$SCRATCH/dry PAA_VPY=python3 PYTHONPATH=colab_g4/fake_vllm PAA_TIME_SCALE=0.002 PAA_SKIP_WORKLOAD=1 python3 colab_g4/eval2.py --stages 5p,5a,5b,5c,5d,5e,5f,5g,5t`, then `python3 colab_g4/analyze_eval2.py $SCRATCH/dry`. Expected: all markers DONE, and `summary_eval2.md` renders every section, with the 5c section reading "not captured".
- [ ] **Step 2:** Repeat with `FAKE_VLLM_FAIL=FLASHINFER`. Expected: 5b FLASHINFER units are `ok=false`, `e2b_backend == "TRITON_ATTN"`, and the chain completes.
- [ ] **Step 3:** Repeat with `FAKE_VLLM_CALC_SCALES_REJECT=1`. Expected: `kv_scales_ok` is False, 5g is skipped with a log line, and 5t still runs.
- [ ] **Step 4:** Run all unit tests: `cd colab_g4 && python3 -m unittest discover tests -v`. Expected: all pass.

### Task 7: pre-registered predictions

**Files:**
- Create: `docs/eval2/predictions.md` (for humans: mechanism and derivation) and `docs/eval2/predictions.json` (machine-readable: `[{"id","experiment","metric","unit_selector","op":"<=|>=|within","value","tol"}]`)
- Create: `analysis/derive_predictions.py`. It computes the numbers from the existing `results/rtxpro6000_g4/summary.json`:
  - the E1 anchor: 1.4685 J, ±3%;
  - the k-model curve. α comes from the stage-3 draft acceptance: per-token α solves accept_rate = Σ_{i=1..k} α^i / k at k=2, then E[tokens/step] = (1−α^(k+1))/(1−α). Cost per step ≈ (1 + k·c_draft) × the baseline step, with c_draft = draft-step time / target-step time, estimated as 0.5B/3B bytes ≈ 0.16.
  - the E4 stacking: spec ratio × 0.84 (1545 MHz) or × 0.85 (1800 MHz);
  - the FP8 short-context value: 1.00 ± 0.03.
- [ ] **Step 1:** Run `python3 analysis/derive_predictions.py`. Expected: it prints each prediction and writes `predictions.json`.
- [ ] **Step 2:** Write `predictions.md`, one section per experiment: question, mechanism, prediction, and derivation. The numbers come from the script output.
- [ ] **Step 3:** Ask the user to commit the predictions **before** the run starts, so the timestamp proves pre-registration.

### Task 8: Colab session (needs explicit user OK at Step 1)

- [ ] **Step 1:** Show the user the estimate, about 8 h and about 71 CU, and get their OK. Then `colab new -s paa-e2 --gpu G4` (follow the colab-operator skill).
- [ ] **Step 2:** Upload `colab_g4/*` to `/content/paa/`, including `fake_vllm` (harmless) and `ops/`. Verify with sha256 of the uploaded files.
- [ ] **Step 3:** In the background, run `colab exec -s paa-e2 --timeout 36000 -f colab_g4/ops/driver_eval2.py`.
- [ ] **Step 4:** Monitor with `ops/watch_eval2.sh <stage>`. After each stage `.DONE`, rsync `/content/out/` to `results/rtxpro6000_g4_eval2/` and run `analyze_eval2.py` locally. Report to the user after 5p, that is, which preflight checks passed.
- [ ] **Step 5:** After `5t.DONE`, or after the deadline:
  1. a final rsync;
  2. compare the VM `sha256sum` list with a local `shasum -a 256`;
  3. `nvidia-smi -rgc` and `-pl 600` through `colab exec`;
  4. `colab stop -s paa-e2`;
  5. confirm with `colab sessions` and `colab usage`, and report the CU spent.

### Task 9: free analyses and figures (A1–A7 + Eval 2 figures)

**Files:**
- Create the following under `analysis/`. Each is a standalone matplotlib script that writes a PNG to `figures/eval2/`.

| Script | What it does |
|---|---|
| `a1_power_trace.py` | Stage-1 rep01 trace, prefill vs decode_b1 window |
| `a2_cap_vs_clock.py` | From the stage-1b summary |
| `a3_peak_power.py` | Per-phase peak and p99 vs steady W from all G4 traces |
| `a4_oversub.py` | Configs × (p99 W, tok/s) → GPUs per 100 kW budget at equal token throughput |
| `a5_bytes_model.py` | Fit J/tok vs bytes/step on stage-2 rows; prints e_byte in pJ/B and R² |
| `a6_deck_numbers.py` | Recomputes the Eval 1 numbers that have no script: the ncu prefill table from both `ncu_baseline_raw.csv`, the floor/dynamic split, GPU-busy % |
| `a7_canonical_baselines.py` | Writes `docs/eval2/baselines.md` |
| `e_figs.py` | Eval 2 figures from `summary_eval2.json`: E3 bars, E2 bars with predicted markers, k-model curve, J/edit vs latency scatter, E4 stacking bars, roofline from ncu, E5 PPL table |

- **Before writing any chart code, load the dataviz skill.**
- [ ] **Step 1:** Run A1–A7 on existing data. Expected: the PNGs are written, and `a5` prints e_byte and R². Compare them with the deck's 290 pJ/B and R² 0.99, and record any mismatch as a correction for the slides.
- [ ] **Step 2:** After the run, execute `e_figs.py`. Expected: one PNG per Eval 2 figure.

### Task 10: experiment cards and deck outline

- [ ] **Step 1:** Write `docs/eval2/cards.md`, one card per experiment: Question → Mechanism → Prediction → Result (number ± CI) → Verdict → Figure path → one-sentence takeaway.
- [ ] **Step 2:** Draft the 10-slide outline with speaker notes from the cards. Building the deck is a separate request, which the user confirms once the results are in.
