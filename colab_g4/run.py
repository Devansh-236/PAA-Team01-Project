# G4 (RTX PRO 6000 Blackwell, 96 GB) run: POLCA baseline, power-cap sensitivity, KV sweep, optimization grid, overlay.
#   python run.py --stages 0            setup checks, workload, sensor test, backend choice, speculation checks
#   python run.py --stages 1,1b,2,3,4   measurement stages (each resumable: finished units are skipped on re-run)
# Results: /content/out/s<stage>/{raw,traces,logs,cfg}; markers in /content/out/markers/<stage>.{RUNNING,DONE,FAILED}.
import argparse, itertools, json, math, os, random, subprocess, sys, threading, time, traceback
from common import (OUT, CODE, VPY, log, sh, save_json, load_json, stage_dirs, time_ok, nvsmi, gpu_info, restore_defaults,
                    nearest_clock, Sampler, load_trace, phase_stats, power_series, gpu_processes, run_probe, phase_of)

MODEL = "Qwen/Qwen2.5-3B-Instruct"
DRAFT = "Qwen/Qwen2.5-0.5B-Instruct"
WL = f"{OUT}/workload"
SERVE, W2, LONG = f"{WL}/serve_prompts.json", f"{WL}/wikitext2.txt", f"{WL}/long_ids.json"
CHOICE = f"{OUT}/s0/engine_choice.json"

KV = {"fp16kv": {}, "fp8kv": {"kv_cache_dtype": "fp8"}}
NGRAM = {"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 4, "prompt_lookup_min": 2}
DRAFT_LADDER = [{"model": DRAFT, "num_speculative_tokens": 2},
                {"method": "draft_model", "model": DRAFT, "num_speculative_tokens": 2}]
BACKENDS = ["TRITON_ATTN", "FLASHINFER", "FLASH_ATTN"]

# ---- stage 1: POLCA baseline (same phase design as the earlier baselines) ----
S1_REPEATS, S1_PHASE_S, S1_IDLE_S, S1_GAP_S = 5, 60, 30, 15
DECODE_BATCHES, DECODE_LEN, PREFILL_BATCH, PREFILL_LEN = [1, 4, 16, 64], 256, 16, 2048
# ---- stage 1b: power caps / locked clocks on the baseline phases ----
S1B_CAPS, S1B_CLOCKS, S1B_REPEATS, S1B_PHASE_S, S1B_GAP_S = [600, 500, 400, 300], [2100, 1800, 1545, 1297], 3, 30, 8
# ---- stage 2: KV sweep ----
S2_CTX, S2_BATCH, S2_D, S2_SECS, S2_REPEATS = [2048, 8192, 32000], [1, 16, 32], 256, 12, 3
S2_CAPACITY = (96, 32000)          # 96 x 32k tokens: more than an FP16 KV-cache holds at once, fits in FP8
PPL_LONG_WINDOWS, PPL_LONG_ANCHORS = [2048, 8192, 32000], 8
# ---- stage 3: optimization grid ----
S3_REPEATS = 3
# ---- stage 4: optimized cells under power caps / locked clocks ----
S4_CELLS = [("none", "fp16kv"), ("none", "fp8kv"), ("draft", "fp8kv")]
S4_CAPS, S4_CLOCKS, S4_REPEATS = [600, 400, 300], [1800, 1545], 2


def choice():
    return load_json(CHOICE) or {}


def base_cfg(max_len, gpu_mem, prefix, engine=None, **extra):
    c = dict(model=MODEL, attention_backend=choice().get("backend"), max_model_len=max_len, gpu_mem=gpu_mem,
             prefix_caching=prefix, long_ids_path=LONG, warmup=True, engine=dict(engine or {}))
    c.update(extra)
    return c


def cell_engine(spec, kv):
    eng = dict(KV[kv])
    if spec == "ngram":
        eng["speculative_config"] = NGRAM
    elif spec == "draft":
        eng["speculative_config"] = choice().get("draft_spec") or DRAFT_LADDER[0]
    return eng


def shuffled(xs, seed):
    xs = list(xs)
    random.Random(seed).shuffle(xs)
    return xs


def ctx_phase(B, L, seed, secs, D=S2_D):
    tag = f"{L // 1000}k" if L >= 1000 else str(L)
    return {"name": f"ctx_b{B}_{tag}", "kind": "ctx", "batch": B, "ctx": L, "decode_len": D, "secs": secs, "seed": seed}


def warm(secs):
    return {"name": "thermal_warmup", "kind": "decode", "batch": 16, "decode_len": 256, "secs": secs}


def prefill(secs):
    return {"name": f"prefill_{PREFILL_LEN // 1024}k", "kind": "prefill", "batch": PREFILL_BATCH, "prompt_len": PREFILL_LEN, "secs": secs}


# ================================ stage 0 ================================
def stage0():
    sd = stage_dirs("0")
    g = gpu_info(refresh=True)
    pre = {"time_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "gpu": g, "pm": nvsmi("-pm", 1)["out"][-120:],
           "restore": restore_defaults(), "gpu_processes": gpu_processes(),
           "cpus": os.cpu_count(), "mem": sh("free -g | head -2")["out"], "disk": sh("df -h /content | tail -1")["out"],
           "nvidia_smi": sh("nvidia-smi")["out"][:1500], "versions": load_json(f"{OUT}/env/versions.json")}
    save_json(f"{sd}/preflight.json", pre)
    with open(f"{sd}/nvidia_smi_q.txt", "w") as f:
        f.write(nvsmi("-q")["out"])
    log("GPU:", g.get("name"), "| power default/min/max:", g.get("power.default_limit"), g.get("power.min_limit"), g.get("power.max_limit"),
        "| max SM clock:", g.get("clocks.max.sm"), "| supported SM clocks:", len(g.get("supported_sm_clocks", [])))
    if pre["gpu_processes"]:
        log("WARNING other processes on the GPU:", pre["gpu_processes"])

    # ---- workload (fixed inputs for every stage) ----
    os.makedirs(WL, exist_ok=True)
    if not (os.path.exists(SERVE) and os.path.exists(W2) and os.path.exists(LONG)):
        r = sh(f"{VPY} {CODE}/workload.py {WL} {MODEL}", 3600)
        with open(f"{sd}/logs/workload.log", "w") as f:
            f.write(r["out"])
        if not os.path.exists(LONG):
            raise RuntimeError("workload build failed: " + r["out"][-800:])
    log("workload:", json.dumps(load_json(f"{WL}/workload_info.json", {}).get("long_text", {}).get("tokens")), "long-text tokens")

    # ---- power-sensor test: idle, matmul load at default, then capped at 400 W, then locked at 1500 MHz ----
    if not os.path.exists(f"{sd}/sensor.json"):
        marks = {}
        with Sampler() as s:
            marks["idle0"] = time.time(); time.sleep(20); marks["idle1"] = time.time()
            p = subprocess.Popen([VPY, f"{CODE}/load.py", "45"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            time.sleep(20); marks["cap_on"] = time.time(); r_cap = nvsmi("-pl", 400)
            time.sleep(12); nvsmi("-pl", f"{g['power_default_limit_num']:.0f}"); marks["lgc_on"] = time.time(); r_lgc = nvsmi("-lgc", "1500,1500")
            out = p.communicate(timeout=300)[0]
            restore_defaults(); time.sleep(10)
        s.save_csv(f"{sd}/traces/sensor.csv")
        tr = load_trace(f"{sd}/traces/sensor.csv")
        st = [l.split() for l in out.splitlines() if l.startswith(("START", "END"))]
        ld0, ld1 = (float(st[0][1]), float(st[1][1])) if len(st) == 2 else (marks["idle1"], time.time())
        P, src = power_series(tr)
        ch = [tr["t"][i] for i in range(1, len(P)) if P[i] is not None and P[i - 1] is not None and P[i] != P[i - 1]]
        sens = {"power_source": src, "inst_available": sum(v is not None for v in tr["power_inst_W"]) > 0.9 * len(tr["t"]),
                "samples": len(tr["t"]), "median_update_s": round(sorted(b - a for a, b in zip(ch, ch[1:]))[len(ch) // 2], 4) if len(ch) > 3 else None,
                "idle": phase_stats(tr, marks["idle0"], marks["idle1"]),
                "load_default": phase_stats(tr, ld0 + 2, marks["cap_on"]),
                "load_cap400": phase_stats(tr, marks["cap_on"] + 2, marks["lgc_on"]), "cap_rc": r_cap["rc"],
                "load_lgc1500": phase_stats(tr, marks["lgc_on"] + 2, ld1), "lgc_rc": r_lgc["rc"]}
        save_json(f"{sd}/sensor.json", sens)
    sens = load_json(f"{sd}/sensor.json")
    log("sensor:", sens["power_source"], "update", sens["median_update_s"], "s | idle", sens["idle"].get("steady_W"),
        "W | load", sens["load_default"].get("steady_W"), "W @", sens["load_default"].get("sm_MHz"),
        "MHz | cap400", sens["load_cap400"].get("steady_W"), "W | lgc1500", sens["load_lgc1500"].get("sm_MHz"), "MHz")

    # ---- attention backend: must serve FP16 and FP8 KV in the same kernel; fastest such backend is pinned for every cell ----
    results = {}
    for b in BACKENDS:
        for kv in KV:
            cfg = base_cfg(32768, 0.90, True, engine=KV[kv], attention_backend=b, gap_s=3,
                           phases=[ctx_phase(16, 8192, 11, 8, D=128), ctx_phase(1, 2048, 12, 6, D=128)])
            results[(b, kv)] = run_probe(sd, f"backend_{b}_{kv}", cfg, 1200)
    table, ok = [], []
    for b in BACKENDS:
        r16, r8 = results[(b, "fp16kv")], results[(b, "fp8kv")]
        row = {"backend": b, "fp16_ok": r16.get("ok"), "fp8_ok": r8.get("ok"), "fp16_used": r16.get("attention_backend"),
               "fp8_used": r8.get("attention_backend"), "kv_tokens_fp16": r16.get("kv_cache_tokens"), "kv_tokens_fp8": r8.get("kv_cache_tokens"),
               "fp16_tok_s_b16_8k": phase_of(r16, "ctx_b16_8k").get("tok_per_s"), "fp8_tok_s_b16_8k": phase_of(r8, "ctx_b16_8k").get("tok_per_s"),
               "fp16_tok_s_b1_2k": phase_of(r16, "ctx_b1_2k").get("tok_per_s"), "fp8_tok_s_b1_2k": phase_of(r8, "ctx_b1_2k").get("tok_per_s"),
               "pin_method": r16.get("backend_pin_method"), "errors": (r16.get("error") or "")[:200] + (r8.get("error") or "")[:200]}
        same = all(row[k] in (b, None) for k in ("fp16_used", "fp8_used"))
        speeds = [row[k] for k in ("fp16_tok_s_b16_8k", "fp8_tok_s_b16_8k", "fp16_tok_s_b1_2k", "fp8_tok_s_b1_2k")]
        if row["fp16_ok"] and row["fp8_ok"] and same and all(speeds):
            row["score"] = round(math.prod(speeds) ** 0.25, 1)   # geometric mean: batch 1 and batch 16, both KV precisions
            ok.append(row)
        table.append(row)
        log("backend", json.dumps(row))
    if not ok:
        save_json(f"{sd}/backend_table.json", table)
        raise RuntimeError("no attention backend serves both FP16 and FP8 KV on this GPU")
    best = max(ok, key=lambda r: r["score"])
    ch = {"backend": best["backend"], "backend_table": table, "kv_tokens_fp16": best["kv_tokens_fp16"], "kv_tokens_fp8": best["kv_tokens_fp8"],
          "versions": load_json(f"{OUT}/env/versions.json"), "gpu": {k: g.get(k) for k in ("name", "power.default_limit", "power.min_limit",
                                                                                           "power.max_limit", "clocks.max.sm", "memory.total")}}
    save_json(CHOICE, ch)
    log("pinned attention backend:", best["backend"], "| KV capacity fp16/fp8:", best["kv_tokens_fp16"], best["kv_tokens_fp8"])

    # ---- speculation checks on the pinned backend (draft model + FP8 KV, n-gram + FP16 KV) ----
    phases = [{"name": "serve_b1", "kind": "serve", "prompts_path": SERVE, "n": 12, "batch": 1, "max_tokens": 128},
              ctx_phase(4, 8192, 13, 6, D=128)]
    for i, ds in enumerate(DRAFT_LADDER):
        r = run_probe(sd, f"spec_draft_v{i}_{best['backend']}", base_cfg(32768, 0.90, True, engine=dict(KV["fp8kv"], speculative_config=ds), gap_s=3, phases=phases), 1500)
        if r.get("ok"):
            ch["draft_spec"] = ds
            ch["draft_check"] = {p["name"]: {"tok_per_s": p.get("tok_per_s"), "metrics": p.get("metrics_delta")} for p in r["phases"]}
            break
    r = run_probe(sd, f"spec_ngram_{best['backend']}", base_cfg(32768, 0.90, True, engine=dict(KV["fp16kv"], speculative_config=NGRAM), gap_s=3, phases=phases), 1500)
    ch["ngram_ok"] = bool(r.get("ok"))
    ch["ngram_check"] = {p["name"]: {"tok_per_s": p.get("tok_per_s"), "metrics": p.get("metrics_delta")} for p in r.get("phases", [])}
    save_json(CHOICE, ch)
    log("speculation: draft", "OK " + json.dumps(ch.get("draft_spec")) if ch.get("draft_spec") else "FAILED", "| ngram", ch["ngram_ok"])
    if not ch.get("draft_spec") or not ch["ngram_ok"]:
        raise RuntimeError("a speculative-decoding variant failed to start; see s0/logs")


# ================================ stage 1: POLCA baseline ================================
def stage1():
    sd = stage_dirs("1")
    for r in range(1, S1_REPEATS + 1):
        if not time_ok(f"s1 rep{r}", 11):
            return
        work = [prefill(S1_PHASE_S)] + [{"name": f"decode_b{b}", "kind": "decode", "batch": b, "decode_len": DECODE_LEN, "secs": S1_PHASE_S}
                                         for b in DECODE_BATCHES]
        phases = [warm(45), {"name": "idle_loaded", "kind": "idle", "secs": S1_IDLE_S}] + shuffled(work, 1000 + r)
        run_probe(sd, f"rep{r:02d}", base_cfg(4096, 0.85, False, engine=KV["fp16kv"], gap_s=S1_GAP_S, seed=r, phases=phases), 2400)
    for kv in KV:   # short-window perplexity reference (WikiText-2, 64 x 1024 tokens)
        run_probe(sd, f"ppl_w2_{kv}", base_cfg(4096, 0.85, False, engine=KV[kv], warmup=False, phases=[
            {"name": "ppl_wikitext2", "kind": "ppl", "text_path": W2, "chunk": 1024, "max_tokens": 65536, "batch": 8, "secs": 0}]), 1800)


# ================================ stage 1b: POLCA power-cap sensitivity ================================
def settings(caps, clocks):
    g = gpu_info()
    lo, hi = g.get("power_min_limit_num") or min(caps), g.get("power_max_limit_num") or max(caps)
    out = [("cap", int(max(lo, min(hi, c)))) for c in caps]
    out += [("clk", nearest_clock(c)) for c in clocks]
    return list(dict.fromkeys(out))


def stage1b():
    sd = stage_dirs("1b")
    sets = settings(S1B_CAPS, S1B_CLOCKS)
    save_json(f"{sd}/settings.json", sets)
    for r in range(1, S1B_REPEATS + 1):
        for st in shuffled(sets, 3000 + r):
            if not time_ok(f"s1b r{r} {st}", 5):
                return
            work = [prefill(S1B_PHASE_S)] + [{"name": f"decode_b{b}", "kind": "decode", "batch": b, "decode_len": DECODE_LEN, "secs": S1B_PHASE_S}
                                             for b in (1, 16)]
            phases = [warm(20), {"name": "idle_loaded", "kind": "idle", "secs": 10}] + shuffled(work, 3100 + r)
            run_probe(sd, f"r{r}_{st[0]}{st[1]}", base_cfg(4096, 0.85, False, engine=KV["fp16kv"], gap_s=S1B_GAP_S, seed=r, phases=phases),
                      1500, setting=st)


# ================================ stage 2: KV sweep ================================
def ppl_anchors():
    n = len(load_json(LONG, []))
    top = max(PPL_LONG_WINDOWS)
    step = (n - top) // PPL_LONG_ANCHORS
    return [top + i * step for i in range(1, PPL_LONG_ANCHORS + 1)]


def stage2():
    sd = stage_dirs("2")
    for r in range(1, S2_REPEATS + 1):
        for kv in shuffled(KV, 6000 + r):
            if not time_ok(f"s2 r{r} {kv} sweep", 12):
                return
            ctx = [ctx_phase(B, L, 100 * r + 10 * i + j, S2_SECS) for i, L in enumerate(S2_CTX) for j, B in enumerate(S2_BATCH)]
            phases = [warm(30), {"name": "idle_loaded", "kind": "idle", "secs": 10}] + shuffled(ctx, 6100 + r)
            run_probe(sd, f"r{r}_{kv}_sweep", base_cfg(32768, 0.92, True, engine=KV[kv], gap_s=8, seed=r, phases=phases), 3600)
        for kv in shuffled(KV, 6200 + r):
            if not time_ok(f"s2 r{r} {kv} capacity", 8):
                return
            B, L = S2_CAPACITY
            phases = [warm(20), {"name": "idle_loaded", "kind": "idle", "secs": 10},
                      {"name": f"capacity_b{B}_{L // 1000}k", "kind": "capacity", "batch": B, "ctx": L, "decode_len": S2_D, "seed": 900 + r}]
            run_probe(sd, f"r{r}_{kv}_capacity", base_cfg(32768, 0.92, True, engine=KV[kv], gap_s=5, seed=r, phases=phases), 3600)
    anchors = ppl_anchors()
    for kv in KV:   # long-window quality: same 8 anchors for every window length; chunked prefill keeps logits memory bounded
        if not time_ok(f"s2 ppl_long {kv}", 15):
            return
        phases = [{"name": f"ppl_long_{W}", "kind": "ppl_long", "window": W, "anchors": anchors, "tail": 1024, "secs": 0} for W in PPL_LONG_WINDOWS]
        run_probe(sd, f"ppl_long_{kv}", base_cfg(32768, 0.85, False, engine=dict(KV[kv], max_num_batched_tokens=4096), warmup=False,
                                                 phases=phases), 3600)


# ================================ stage 3: optimization grid ================================
def grid_work(r, secs_ctx=15):
    return [prefill(20),
            {"name": "serve_b1", "kind": "serve", "prompts_path": SERVE, "n": 32, "batch": 1, "max_tokens": 256, "keep_outputs": 32},
            {"name": "serve_b16", "kind": "serve", "prompts_path": SERVE, "n": 128, "batch": 16, "max_tokens": 256},
            ctx_phase(4, 32000, 300 + r, secs_ctx), ctx_phase(16, 16000, 400 + r, secs_ctx)]


def stage3():
    sd = stage_dirs("3")
    cells = [(s, k) for s in ("none", "ngram", "draft") for k in KV]
    for r in range(1, S3_REPEATS + 1):
        for spec, kv in shuffled(cells, 4000 + r):
            if not time_ok(f"s3 r{r} {spec} {kv}", 8):
                return
            phases = [warm(45), {"name": "idle_loaded", "kind": "idle", "secs": 10}] + shuffled(grid_work(r), 5000 + r)
            run_probe(sd, f"r{r}_{spec}_{kv}", base_cfg(32768, 0.92, True, engine=cell_engine(spec, kv), gap_s=10, seed=r, phases=phases), 3600)


# ================================ stage 4: optimized cells under caps / clocks ================================
def stage4():
    sd = stage_dirs("4")
    sets = settings(S4_CAPS, S4_CLOCKS)
    save_json(f"{sd}/settings.json", sets)
    for r in range(1, S4_REPEATS + 1):
        for (spec, kv), st in shuffled(itertools.product(S4_CELLS, sets), 7000 + r):
            if not time_ok(f"s4 r{r} {spec} {kv} {st}", 6):
                return
            work = [prefill(20), {"name": "serve_b1", "kind": "serve", "prompts_path": SERVE, "n": 32, "batch": 1, "max_tokens": 256},
                    ctx_phase(16, 16000, 400 + r, 15)]
            phases = [warm(20), {"name": "idle_loaded", "kind": "idle", "secs": 10}] + shuffled(work, 7100 + r)
            run_probe(sd, f"r{r}_{spec}_{kv}_{st[0]}{st[1]}", base_cfg(32768, 0.92, True, engine=cell_engine(spec, kv), gap_s=8, seed=r,
                                                                      phases=phases), 2400, setting=st)


STAGES = {"0": stage0, "1": stage1, "1b": stage1b, "2": stage2, "3": stage3, "4": stage4}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="0")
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
            STAGES[st]()
            os.replace(mk + ".RUNNING", mk + ".DONE")
            raws = [load_json(os.path.join(f"{OUT}/s{st}/raw", f)) or {} for f in os.listdir(f"{OUT}/s{st}/raw") if f.endswith(".json")]
            log(f"===== stage {st} DONE in {(time.time() - t0) / 60:.1f} min: {sum(1 for r in raws if r.get('ok'))} units ok, "
                f"{sum(1 for r in raws if not r.get('ok'))} failed =====")
        except Exception:
            tb = traceback.format_exc()
            open(mk + ".FAILED", "w").write(tb)
            if os.path.exists(mk + ".RUNNING"):
                os.remove(mk + ".RUNNING")
            log(f"===== stage {st} FAILED after {(time.time() - t0) / 60:.1f} min =====\n{tb}")
            if st == "0":
                break
        finally:
            restore_defaults()
    open(f"{OUT}/markers/BATCH_{args.stages.replace(',', '_')}.END", "w").write(time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
