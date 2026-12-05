# Eval 2 stages on the G4 (RTX PRO 6000): code-editing workloads on Qwen2.5-Coder-3B.
#   python eval2.py --stages 5p,5a,5b,5c,5d,5e,5f,5g,5t
# Every experiment is pre-registered in docs/eval2/predictions.md; the experiment list and design are summarised in docs/methodology.md.
#   5p  preflight: code workloads, FlashInfer+speculation, calculate_kv_scales, ncu/nsys availability
#   5a  E1  model-swap anchor (Coder-3B vs Qwen2.5-3B, same session)
#   5b  E3  long-context speculation slowdown: Triton vs FlashInfer
#   5c  P   profiling: Nsight Compute on decode / verify, Nsight Systems kernel summary at 32k
#   5d  E2  code-edit grid: speculation x draft length x KV precision
#   5e  E2b code edits with a shared 16k repository context
#   5f  E4  speculation under locked SM clocks
#   5g  E5  FP8 KV with computed scales (quality)
#   5t  CanItEdit pass rate (CPU)
#   5h  E3b best long-context stack on FlashInfer: {none, draft k=2} x {FP16, FP8 KV} (+ draft+FP8 at 1545 MHz), E3's windows
#   5i  E5-lite FP8 KV with the boundary layers kept in FP16 (kv_cache_dtype_skip_layers): long-window perplexity
# Run order 5p,5a,5b,5d,5e,5f,5g,5t,5c: profiling goes last, so an Nsight clock lock or hang cannot touch a measurement stage.
# Results: $PAA_OUT/s5*/{raw,traces,logs,cfg[,profiles]}; markers in $PAA_OUT/markers/<stage>.{RUNNING,DONE,FAILED}.
import argparse, glob, itertools, json, os, re, shutil, statistics, subprocess, time, traceback
from common import (OUT, CODE, VPY, log, sh, save_json, load_json, stage_dirs, time_ok, restore_defaults, run_probe, nearest_clock,
                    Sampler)
import run as R

CODER, CODER_DRAFT, QWEN = "Qwen/Qwen2.5-Coder-3B-Instruct", "Qwen/Qwen2.5-Coder-0.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct"
TRITON, FLASHINFER = "TRITON_ATTN", "FLASHINFER"
WL = f"{OUT}/workload"
EDIT, EDIT_LONG, CODE_LONG = f"{WL}/edit_prompts.json", f"{WL}/edit_long_prompts.json", f"{WL}/code_long_ids.json"
PROBS, W2 = f"{WL}/edit_problems.json", f"{WL}/wikitext2.txt"
CHOICE5 = f"{OUT}/s5p/choice.json"

SKIP_LAYERS = ["0", "1", "34", "35"]   # first and last two of Qwen2.5-Coder-3B's 36 layers keep an FP16 KV cache
KV5 = {"fp16kv": {}, "fp8kv": {"kv_cache_dtype": "fp8"}, "fp8calc": {"kv_cache_dtype": "fp8", "calculate_kv_scales": True},
       "fp8skip": {"kv_cache_dtype": "fp8", "kv_cache_dtype_skip_layers": SKIP_LAYERS}}
DRAFT_LADDER5 = [{"model": CODER_DRAFT, "num_speculative_tokens": 2},
                 {"method": "draft_model", "model": CODER_DRAFT, "num_speculative_tokens": 2}]
CELLS_5D = [("none", "fp16kv"), ("ngram4", "fp16kv"), ("ngram8", "fp16kv"), ("draft2", "fp16kv"), ("draft4", "fp16kv"),
            ("none", "fp8kv"), ("ngram4", "fp8kv")]
NCU_METRICS = ("gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,"
               "dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed")


def choice5():
    return load_json(CHOICE5) or {}


def ngram(k):
    return {"method": "ngram", "num_speculative_tokens": k, "prompt_lookup_max": 4, "prompt_lookup_min": 2}


def spec_engine(spec, kv, ch=None):
    """spec in none|ngram4|ngram8|draft2|draft4; kv in fp16kv|fp8kv|fp8calc."""
    eng = dict(KV5[kv])
    if spec.startswith("ngram"):
        eng["speculative_config"] = ngram(int(spec[5:]))
    elif spec.startswith("draft"):
        base = (ch if ch is not None else choice5()).get("draft_spec") or DRAFT_LADDER5[0]
        eng["speculative_config"] = dict(base, num_speculative_tokens=int(spec[5:]))
    elif spec != "none":
        raise ValueError(spec)
    return eng


def cfg5(model, backend, max_len, gpu_mem, prefix, engine, phases, long_ids=CODE_LONG, **extra):
    c = dict(model=model, attention_backend=backend, max_model_len=max_len, gpu_mem=gpu_mem, prefix_caching=prefix,
             long_ids_path=long_ids, warmup=True, engine=dict(engine or {}), phases=phases)
    c.update(extra)
    return c


def edit_phase(name, batch, prompts=EDIT, n=105, **kw):
    return dict({"name": name, "kind": "edit", "prompts_path": prompts, "n": n, "batch": batch, "max_tokens": 2048,
                 "keep_outputs": True}, **kw)


def idle(secs=10):
    return {"name": "idle_loaded", "kind": "idle", "secs": secs}


def probe_cell(dead, cell, sd, name, cfg, timeout_s, **kw):
    """run_probe, but a cell that timed out once is not retried in later repeats (one hang must not burn an hour per repeat)."""
    if cell in dead:
        log(f"SKIP {name}: {cell} timed out in an earlier repeat")
        return None
    r = run_probe(sd, name, cfg, timeout_s, **kw)
    if r.get("rc") == -9:
        dead.add(cell)
        log(f"TIMEOUT {name}: later repeats of {cell} will be skipped")
    return r


def find_tool(name):
    p = shutil.which(name)
    if p:
        return p
    for pat in (f"/usr/local/cuda*/bin/{name}", f"/usr/local/cuda*/nsight-compute*/{name}", f"/usr/local/cuda*/nsight-systems*/bin/{name}",
                f"/opt/nvidia/**/{name}", f"/usr/lib/nsight*/**/{name}"):
        hits = sorted(h for h in glob.glob(pat, recursive=True) if os.path.isfile(h) and os.access(h, os.X_OK))
        if hits:
            return hits[-1]
    return None


# ================================ 5p: preflight ================================
def stage5p():
    sd = stage_dirs("5p")
    ch = choice5()
    need = (EDIT, EDIT_LONG, CODE_LONG, PROBS, W2)
    if not os.environ.get("PAA_SKIP_WORKLOAD") and not all(os.path.exists(p) for p in need):
        os.makedirs(WL, exist_ok=True)
        r = sh(f"{VPY} {CODE}/workload_code.py {WL} {CODER}", 3600)
        with open(f"{sd}/logs/workload_code.log", "w") as f:
            f.write(r["out"])
        if not all(os.path.exists(p) for p in need):
            raise RuntimeError("code workload build failed: " + r["out"][-800:])
    log("workload:", json.dumps(load_json(f"{WL}/workload_code_info.json", {})))

    log("versions:", json.dumps(load_json(f"{OUT}/env/versions.json", {})))
    ch["ncu"], ch["nsys"], ch["ncu_ok"], ch["nsys_ok"] = find_tool("ncu"), find_tool("nsys"), False, False
    if ch["ncu"]:
        # --clock-control none: ncu's default locks the SM clock (Eval 1 left an L40S stuck at 1065 MHz)
        r = sh(f"{ch['ncu']} --clock-control none --metrics gpu__time_duration.sum -c 1 {VPY} -c "
               "\"import torch;(torch.ones(8,device='cuda')+1).sum().item()\"", 600)
        ch["ncu_ok"] = (r["rc"] == 0 and "ERR_NVGPUCTRPERM" not in r["out"] and "==PROF== Profiling" in r["out"]
                        and "No kernels were profiled" not in r["out"])
        ch["ncu_check"] = r["out"][-600:]
        ch["ncu_version"] = sh(f"{ch['ncu']} --version", 60)["out"][-200:]
    if ch["nsys"]:
        # smoke test: Eval 1's nsys captures came back with no kernels; spend no 5c time unless kernels really appear
        rep = f"{sd}/nsys_smoke"
        sh(f"{ch['nsys']} profile -o {rep} --force-overwrite=true --trace=cuda --sample=none --cpuctxsw=none {VPY} -c "
           "\"import torch;a=torch.ones(256,256,device='cuda');(a@a).sum().item()\"", 600)
        st = sh(f"{ch['nsys']} stats --report cuda_gpu_kern_sum --format csv --output {rep} {rep}.nsys-rep", 600)
        csvs = glob.glob(f"{rep}*cuda_gpu_kern_sum*.csv")
        ch["nsys_ok"] = bool(csvs) and len(open(csvs[0]).read().strip().splitlines()) > 1
        ch["nsys_check"] = st["out"][-600:]
        ch["nsys_version"] = sh(f"{ch['nsys']} --version", 60)["out"][-200:]
    log("tools: ncu", ch["ncu"], "ok" if ch["ncu_ok"] else "NOT usable", "| nsys", ch["nsys"], "ok" if ch["nsys_ok"] else "NOT usable")

    probe_ph = [R.ctx_phase(4, 8192, 51, 6, D=128)]
    ch["draft_spec"] = None
    for i, ds in enumerate(DRAFT_LADDER5):
        r = run_probe(sd, f"pre_triton_draft2_v{i}", cfg5(CODER, TRITON, 32768, 0.92, True, {"speculative_config": ds}, probe_ph, gap_s=2), 900)
        if r.get("ok"):
            ch["draft_spec"] = ds
            break
    r = run_probe(sd, "pre_flashinfer_draft2", cfg5(CODER, FLASHINFER, 32768, 0.92, True,
                                                    {"speculative_config": ch["draft_spec"] or DRAFT_LADDER5[0]}, probe_ph, gap_s=2), 900)
    ch["flashinfer_spec_ok"] = bool(r.get("ok")) and r.get("attention_backend") in (FLASHINFER, None)
    r = run_probe(sd, "pre_kvscales", cfg5(CODER, TRITON, 32768, 0.92, True, KV5["fp8calc"], [R.ctx_phase(1, 2048, 52, 6, D=64)], gap_s=2,
                                            calib_first=4096), 900)
    txt = open(f"{sd}/logs/pre_kvscales.log", errors="replace").read() if os.path.exists(f"{sd}/logs/pre_kvscales.log") else ""
    ignored = re.search(r"calculate_kv_scales.*(deprecat|ignor|not supported|no effect)", txt, re.I)
    ch["kv_scales_ok"] = bool(r.get("ok")) and not ignored
    ch["kv_scales_note"] = ignored.group(0)[:200] if ignored else None
    ch.setdefault("e2b_backend", TRITON)
    save_json(CHOICE5, ch)
    log("preflight: draft", json.dumps(ch["draft_spec"]), "| flashinfer+spec", ch["flashinfer_spec_ok"],
        "| calculate_kv_scales", ch["kv_scales_ok"], "| ncu", ch["ncu_ok"], "| nsys", bool(ch["nsys"]))


# ================================ 5a: E1 model-swap anchor ================================
def stage5a():
    sd = stage_dirs("5a")
    for r in range(1, 4):
        for tag, model in R.shuffled([("coder", CODER), ("qwen", QWEN)], 8000 + r):
            if not time_ok(f"s5a r{r} {tag}", 5):
                return
            work = [R.prefill(30)] + [{"name": f"decode_b{b}", "kind": "decode", "batch": b, "decode_len": 256, "secs": 30} for b in (1, 16)]
            phases = [R.warm(45), idle()] + R.shuffled(work, 8100 + r)
            run_probe(sd, f"r{r}_{tag}", cfg5(model, TRITON, 4096, 0.85, False, {}, phases, gap_s=8, seed=r), 900)


# ================================ 5b: E3 long-context speculation, Triton vs FlashInfer ================================
def stage5b():
    sd = stage_dirs("5b")
    ch, dead = choice5(), set()
    for r in range(1, 3):
        for spec, be in R.shuffled(itertools.product(["none", "ngram4", "draft2"], [TRITON, FLASHINFER]), 8200 + r):
            if be == FLASHINFER and spec != "none" and not ch.get("flashinfer_spec_ok"):
                log(f"SKIP s5b r{r} {spec} {be}: FlashInfer + speculation failed in preflight")
                continue
            if not time_ok(f"s5b r{r} {spec} {be}", 6):
                return
            work = [R.ctx_phase(4, 32000, 8300 + r, 15), R.ctx_phase(16, 16000, 8400 + r, 15)]
            phases = [R.warm(45), idle()] + R.shuffled(work, 8500 + r)
            probe_cell(dead, (spec, be), sd, f"r{r}_{spec}_{be}", cfg5(CODER, be, 32768, 0.92, True, spec_engine(spec, "fp16kv", ch), phases,
                                                                        gap_s=8, seed=r), 1200)


# ================================ 5c: profiling ================================
# Lessons from Eval 1: ncu spent its whole budget on prefill kernels (decode never captured) and nsys captured no kernels with
# vLLM's multi-process engine. So: one NVTX range per ncu unit, decode first, tiny KV allocation (fast kernel replay), in-process
# engine for both tools, the nsys summary filtered to the timed decode range, and a clock check after every ncu unit.
NCU_UNITS = [("decode_b1", "none", 1), ("decode_b16", "none", 16), ("decode_b1", "draft2", 1), ("prefill_2k", "none", 4)]


def clock_check():
    """After an ncu unit: restore defaults, then confirm the SM clock still boosts under a short matmul load."""
    restore_defaults()
    with Sampler() as s:
        p = subprocess.Popen([VPY, f"{CODE}/load.py", "6"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            p.wait(timeout=90)
        except subprocess.TimeoutExpired:
            p.kill()
    mhz = [row[4] for row in s.rows if row[4]]
    top = max(mhz) if mhz else None
    ok = top is None or top >= 1900
    if not ok:
        log(f"WARNING: SM clock looks locked after ncu (max {top} MHz under load); later measurements would be invalid")
    return {"max_sm_MHz_under_load": top, "ok": ok}


def stage5c():
    ch = choice5()
    if not ch.get("ncu_ok") and not ch.get("nsys_ok"):
        log("SKIP s5c: neither ncu nor nsys passed the preflight capture test")
        return
    sd = stage_dirs("5c")
    os.makedirs(f"{sd}/profiles", exist_ok=True)
    inproc = {"VLLM_ENABLE_V1_MULTIPROCESSING": "0"}   # kernels launch in the process that pushes the NVTX ranges
    if ch.get("ncu_ok"):
        for rng, spec, B in NCU_UNITS:
            name = f"ncu_{rng}_{spec}"
            if not time_ok(f"s5c {name}", 20):
                return
            rep = f"{sd}/profiles/{name}"
            if rng.startswith("decode"):
                phase = {"name": rng, "kind": "decode", "batch": B, "decode_len": 3, "secs": 0, "max_calls": 1}
            else:
                phase = {"name": rng, "kind": "prefill", "batch": B, "prompt_len": 2048, "secs": 0, "max_calls": 1}
            wrapper = [ch["ncu"], "--clock-control", "none", "--nvtx", "--nvtx-include", f"{rng}/", "--metrics", NCU_METRICS,
                       "--launch-count", "1200" if rng.startswith("decode") else "400", "--target-processes", "all", "-o", rep, "-f"]
            eng = dict(spec_engine(spec, "fp16kv", ch), enforce_eager=True)
            r = run_probe(sd, name, cfg5(CODER, TRITON, 4096, 0.15, False, eng, [phase], nvtx=True, gap_s=1), 1200,
                          env_extra=inproc, wrapper=wrapper)
            if os.path.exists(rep + ".ncu-rep"):
                sh(f"{ch['ncu']} --import {rep}.ncu-rep --csv --page raw > {rep}_raw.csv", 1200)
            r["kernels_captured"] = os.path.exists(f"{rep}_raw.csv") and len(open(f"{rep}_raw.csv", errors="replace").read().strip().splitlines()) > 2
            r["clock_after_ncu"] = clock_check()
            save_json(f"{sd}/raw/{name}.json", r)
            log(f"  {name}: kernels captured {r['kernels_captured']} | clock after {r['clock_after_ncu']}")
    if ch.get("nsys_ok"):
        cells = [("none", TRITON), ("draft2", TRITON)] + ([("draft2", FLASHINFER)] if ch.get("flashinfer_spec_ok") else [])
        for spec, be in cells:
            name = f"nsys_{spec}_{be}"
            if not time_ok(f"s5c {name}", 10):
                return
            rep = f"{sd}/profiles/{name}"
            wrapper = [ch["nsys"], "profile", "-o", rep, "--force-overwrite=true", "--trace=cuda,nvtx", "--sample=none",
                       "--cpuctxsw=none", "--cuda-graph-trace=node"]
            ph = R.ctx_phase(4, 32000, 8600, 8)
            r = run_probe(sd, name, cfg5(CODER, be, 32768, 0.92, True, spec_engine(spec, "fp16kv", ch), [ph], nvtx=True, gap_s=2), 1500,
                          env_extra=inproc, wrapper=wrapper)
            r["kernels_captured"], r["nsys_filter"] = False, None
            if os.path.exists(rep + ".nsys-rep"):
                for flt in (f"--filter-nvtx {ph['name']}", ""):   # decode window only; whole process as a labelled fallback
                    for old in glob.glob(f"{rep}*cuda_gpu_kern_sum*.csv"):
                        os.remove(old)
                    st = sh(f"{ch['nsys']} stats --report cuda_gpu_kern_sum --format csv {flt} --output {rep} {rep}.nsys-rep", 1800)
                    csvs = glob.glob(f"{rep}*cuda_gpu_kern_sum*.csv")
                    r["nsys_stats_out"] = st["out"][-800:]
                    if csvs and len(open(csvs[0], errors="replace").read().strip().splitlines()) > 1:
                        r["kernels_captured"], r["nsys_filter"] = True, flt or "none (whole process)"
                        break
            save_json(f"{sd}/raw/{name}.json", r)
            log(f"  {name}: kernels captured {r['kernels_captured']} (filter {r['nsys_filter']})")


# ================================ 5d: E2 code-edit grid ================================
def stage5d():
    sd = stage_dirs("5d")
    ch, dead = choice5(), set()
    for r in range(1, 4):
        for spec, kv in R.shuffled(CELLS_5D, 8700 + r):
            if not time_ok(f"s5d r{r} {spec} {kv}", 9):
                return
            phases = [R.warm(45), idle()] + R.shuffled([edit_phase("edit_b1", 1), edit_phase("edit_b16", 16)], 8800 + r)
            # prefix caching off: both phases send the same prompts, and the second would otherwise skip its prefill
            probe_cell(dead, (spec, kv), sd, f"r{r}_{spec}_{kv}", cfg5(CODER, TRITON, 32768, 0.92, False, spec_engine(spec, kv, ch), phases,
                                                                        gap_s=8, seed=r), 1800)


# ================================ 5e: E2b long-context edits ================================
def e2b_backend():
    """Backend with the lower draft/none J-per-token ratio at ctx_b4_32k in stage 5b (Triton if unknown)."""
    best, best_ratio = TRITON, None
    for be in (TRITON, FLASHINFER):
        ratios = []
        for r in range(1, 3):
            a = load_json(f"{OUT}/s5b/raw/r{r}_draft2_{be}.json") or {}
            b = load_json(f"{OUT}/s5b/raw/r{r}_none_{be}.json") or {}
            if a.get("ok") and b.get("ok"):
                ja, jb = R.phase_of(a, "ctx_b4_32k").get("J_per_token"), R.phase_of(b, "ctx_b4_32k").get("J_per_token")
                if ja and jb:
                    ratios.append(ja / jb)
        if ratios and (best_ratio is None or statistics.mean(ratios) < best_ratio):
            best, best_ratio = be, statistics.mean(ratios)
    return best, best_ratio


def stage5e():
    sd = stage_dirs("5e")
    ch = choice5()
    be, ratio = e2b_backend()
    ch["e2b_backend"], ch["e2b_backend_ratio"] = be, ratio
    save_json(CHOICE5, ch)
    log("s5e backend:", be, "| draft/none J ratio at ctx_b4_32k:", ratio)
    for spec in R.shuffled(["none", "ngram4", "draft2"], 8900):
        if not time_ok(f"s5e {spec}", 10):
            return
        phases = [R.warm(45), idle(), edit_phase("edit_long_b4", 4, prompts=EDIT_LONG, n=32, fill_first=True)]
        run_probe(sd, f"r1_{spec}", cfg5(CODER, be, 32768, 0.92, True, spec_engine(spec, "fp16kv", ch), phases, gap_s=8, seed=1), 1500)


# ================================ 5f: E4 speculation under locked clocks ================================
def stage5f():
    sd = stage_dirs("5f")
    ch, dead = choice5(), set()
    sets = list(dict.fromkeys(('clk', nearest_clock(c)) for c in (1800, 1545)))
    save_json(f"{sd}/settings.json", sets)
    for r in range(1, 4):
        for spec, st in R.shuffled(itertools.product(["none", "ngram4", "draft2"], sets), 9000 + r):
            if not time_ok(f"s5f r{r} {spec} {st}", 6):
                return
            phases = [R.warm(20), idle(), edit_phase("edit_b1", 1)]
            probe_cell(dead, (spec, st), sd, f"r{r}_{spec}_{st[0]}{st[1]}", cfg5(CODER, TRITON, 32768, 0.92, False, spec_engine(spec, "fp16kv", ch),
                                                                                  phases, gap_s=8, seed=r), 1200, setting=st)


# ================================ 5g: E5 FP8 KV with computed scales ================================
def code_anchors(top=32000, k=8):
    n = len(load_json(CODE_LONG, []))
    step = (n - top) // k
    return [top + i * step for i in range(1, k + 1)]


def stage5g():
    ch = choice5()
    if not ch.get("kv_scales_ok"):
        log("SKIP s5g: calculate_kv_scales did not start in preflight (moved to the remaining-plan slide)")
        return
    sd = stage_dirs("5g")
    anchors = code_anchors()
    for kv in ("fp16kv", "fp8kv", "fp8calc"):
        if not time_ok(f"s5g ppl {kv}", 15):
            return
        phases = [{"name": "ppl_wikitext2", "kind": "ppl", "text_path": W2, "chunk": 1024, "max_tokens": 65536, "batch": 8, "secs": 0}]
        phases += [{"name": f"ppl_long_{W}", "kind": "ppl_long", "window": W, "anchors": anchors, "tail": 1024, "secs": 0} for W in (2048, 8192, 32000)]
        run_probe(sd, f"ppl_{kv}", cfg5(CODER, TRITON, 32768, 0.85, False, dict(KV5[kv], max_num_batched_tokens=4096), phases, warmup=False,
                                       calib_first=4096), 2400)
    if time_ok("s5g edit fp8calc", 6):
        run_probe(sd, "edit_fp8calc", cfg5(CODER, TRITON, 32768, 0.92, False, KV5["fp8calc"], [R.warm(20), idle(), edit_phase("edit_b1", 1)],
                                           gap_s=8, seed=1, calib_first=4096), 1200)


# ================================ 5h: E3b best long-context stack ================================
CELLS_5H = [("none", "fp16kv", None), ("none", "fp8kv", None), ("draft2", "fp16kv", None), ("draft2", "fp8kv", None),
            ("draft2", "fp8kv", ("clk", 1545))]


def stage5h():
    sd = stage_dirs("5h")
    ch, dead = choice5(), set()
    for r in range(1, 3):
        for spec, kv, st in R.shuffled(CELLS_5H, 9100 + r):
            if spec != "none" and not ch.get("flashinfer_spec_ok"):
                log(f"SKIP s5h r{r} {spec} {kv}: FlashInfer + speculation failed in preflight")
                continue
            st = ("clk", nearest_clock(st[1])) if st else None
            name = f"r{r}_{spec}_{kv}" + (f"_{st[0]}{st[1]}" if st else "")
            if not time_ok(f"s5h {name}", 6):
                return
            work = [R.ctx_phase(4, 32000, 8300 + r, 15), R.ctx_phase(16, 16000, 8400 + r, 15)]   # same windows as E3 (5b)
            phases = [R.warm(45), idle()] + R.shuffled(work, 8500 + r)
            probe_cell(dead, (spec, kv, st), sd, name, cfg5(CODER, FLASHINFER, 32768, 0.92, True, spec_engine(spec, kv, ch), phases,
                                                            gap_s=8, seed=r), 1200, setting=st)


# ================================ 5i: E5-lite FP8 with FP16 boundary layers ================================
def stage5i():
    sd = stage_dirs("5i")
    anchors = code_anchors()
    for kv in ("fp16kv", "fp8kv", "fp8skip"):
        if not time_ok(f"s5i ppl {kv}", 15):
            return
        phases = [{"name": "ppl_wikitext2", "kind": "ppl", "text_path": W2, "chunk": 1024, "max_tokens": 65536, "batch": 8, "secs": 0}]
        phases += [{"name": f"ppl_long_{W}", "kind": "ppl_long", "window": W, "anchors": anchors, "tail": 1024, "secs": 0} for W in (2048, 8192, 32000)]
        run_probe(sd, f"ppl_{kv}", cfg5(CODER, TRITON, 32768, 0.85, False, dict(KV5[kv], max_num_batched_tokens=4096), phases, warmup=False), 2400)


# ================================ 5t: pass rate ================================
def stage5t():
    import passrate
    r = passrate.score_all(OUT)
    log("pass rate: runnable", len(r["runnable_ids"]), "of", len(r["reference"]), "|",
        ", ".join(f"{k}: {v['pass']}/{v['n']}" for k, v in sorted(r["units"].items())[:8]))


STAGES5 = {"5p": stage5p, "5a": stage5a, "5b": stage5b, "5c": stage5c, "5d": stage5d, "5e": stage5e, "5f": stage5f, "5g": stage5g, "5t": stage5t,
           "5h": stage5h, "5i": stage5i}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="5p,5a,5b,5d,5e,5f,5g,5t,5c")
    args = ap.parse_args()
    restore_defaults()
    for st in args.stages.split(","):
        mk = f"{OUT}/markers/{st}"
        for suf in (".DONE", ".FAILED"):
            if os.path.exists(mk + suf):
                os.remove(mk + suf)
        open(mk + ".RUNNING", "w").write(time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
        log(f"===== stage {st} start =====")
        t0 = time.time()
        try:
            STAGES5[st]()
            os.replace(mk + ".RUNNING", mk + ".DONE")
            raws = [load_json(f) or {} for f in glob.glob(f"{OUT}/s{st}/raw/*.json")]
            log(f"===== stage {st} DONE in {(time.time() - t0) / 60:.1f} min: {sum(1 for r in raws if r.get('ok'))} units ok, "
                f"{sum(1 for r in raws if not r.get('ok'))} failed =====")
        except Exception:
            tb = traceback.format_exc()
            open(mk + ".FAILED", "w").write(tb)
            if os.path.exists(mk + ".RUNNING"):
                os.remove(mk + ".RUNNING")
            log(f"===== stage {st} FAILED after {(time.time() - t0) / 60:.1f} min =====\n{tb}")
            if st == "5p":
                break
        finally:
            restore_defaults()
    open(f"{OUT}/markers/BATCH_eval2_{args.stages.replace(',', '_')}.END", "w").write(time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
