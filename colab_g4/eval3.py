# Eval 3 stages on the G4 (RTX PRO 6000): measure the lever-selection policy against stock, best fixed and oracle.
#   python eval3.py --stages 6p,6h
#   6p  preflight: Eval 2's preflight (code workloads, draft spec, FlashInfer + speculation), chat prompts, clock-switch timing
#   6h  every (lever combination, request type, batch) cell in eval3_plan.json, frozen before the run by `python3 -m policy.plan`:
#       one fresh engine per lever combination, a phase per request type it serves, the clock locked for the whole unit
#       (window mode: one engine setup at a time). 3 repeats, combinations in shuffled order, every ratio paired with stock
#       (no speculation, 16-bit KV, Triton, default clock) in the same repeat.
# Second session (frozen in eval3_plan2.json by `python3 -m policy.plan2`, after the first session's results):
#   6s  prefill power sweep: Triton vs FlashInfer x default/1800/1545 MHz at 2k-32k prompts (when does prefill hit 600 W?)
#   6c  closed loop: the policy's acceptance tracker live on the GPU, one engine per window, edit traffic that drifts and returns
#   6e  eco mode: FP8 KV choices with their FP16 twins and stock (3 repeats), plus long-window perplexity on FlashInfer
#   6g  grid: every lossless lever combination on every cell the first session did not measure (measured oracle; 1 repeat)
# Design: docs/eval3/design.md. Results: $PAA_OUT/s6*/{raw,traces,logs,cfg}; markers in $PAA_OUT/markers.
import argparse, glob, itertools, json, os, pickle, shutil, sys, time, traceback
from common import OUT, CODE, log, nvsmi, save_json, load_json, stage_dirs, time_ok, restore_defaults, nearest_clock, run_probe
import run as R
import eval2 as E

PLAN = os.environ.get("PAA_EVAL3_PLAN", f"{CODE}/eval3_plan.json")
PLAN2 = os.environ.get("PAA_EVAL3_PLAN2", f"{CODE}/eval3_plan2.json")
SERVE = f"{E.WL}/serve_prompts.json"
REPEATS = int(os.environ.get("PAA_EVAL3_REPEATS", "3"))
STOCK = "none/fp16/Triton/default"
KVMAP = {"fp16": "fp16kv", "fp8": "fp8kv"}


def unit_name(cs):
    return cs.replace("/", "_")


def parse(cs):
    spec, kv, b, clk = cs.split("/")
    return spec, KVMAP[kv], (E.FLASHINFER if b == "FI" else E.TRITON), (None if clk == "default" else int(clk))


def phase_for(t, B, r):
    """The timed phases for one request type and batch. Seeds depend only on the repeat, so every unit of a repeat sees the
    same long-context windows (paired with stock). Edit and chat phases start from an empty prefix cache: one engine runs
    several phases on the same prompts, and stock must not get a different share of cache hits."""
    if t == "edit":
        return [E.edit_phase(f"edit_b{B}", B, reset_prefix=True)]
    if t == "chat":
        return [{"name": f"chat_b{B}", "kind": "serve", "prompts_path": SERVE, "n": 32 if B == 1 else 128, "batch": B,
                 "max_tokens": 256, "keep_outputs": 32 if B == 1 else 0, "reset_prefix": True}]
    if t == "long":     # 16k-token code context x 16, prefix-cached after its fill: decode energy at long context (as E3/E3b)
        return [{"name": f"long_b{B}", "kind": "ctx", "batch": B, "ctx": 16000, "decode_len": 256, "secs": 15, "seed": 9600 + r}]
    if t == "repo_qa":
        # a 16k-token question with a 64-token answer: prefill is most of the request. One 16k fill is ~0.3 s, too short to
        # read from the energy counter, so prefill is its own repeated window (fresh prompts, no cache hits) and decode its own.
        return [{"name": f"repo_qa_b{B}_prefill", "kind": "prefill", "batch": B, "prompt_len": 16000, "secs": 10},
                {"name": f"repo_qa_b{B}", "kind": "ctx", "batch": B, "ctx": 16000, "decode_len": 64, "secs": 8,
                 "seed": (9700 if B == 1 else 9800) + r}]
    raise ValueError(t)


def stage6p():
    sd = stage_dirs("6p")
    E.stage5p()
    src = f"{CODE}/serve_prompts.json"   # Eval 1's chat prompts, uploaded with the code
    if not os.path.exists(SERVE):
        if not os.path.exists(src):
            raise RuntimeError("serve_prompts.json missing: upload results/rtxpro6000_g4/workload/serve_prompts.json with the code")
        shutil.copy(src, SERVE)
    # how long does a clock switch take, and does it read back? (the window-mode actuator; design §5.6)
    sw = []
    for i in range(10):
        for target in (1800, 1545):
            c = nearest_clock(target)
            t0 = time.time()
            r = nvsmi("-lgc", f"{c},{c}")
            t1 = time.time()
            back = nvsmi("--query-gpu=clocks.sm --format=csv,noheader")
            sw.append({"target": c, "rc": r["rc"], "set_s": round(t1 - t0, 4), "readback": back["out"].strip()[:40]})
        t0 = time.time()
        nvsmi("-rgc")
        sw.append({"target": "reset", "set_s": round(time.time() - t0, 4)})
    restore_defaults()
    save_json(f"{sd}/clock_switch.json", sw)
    ts = sorted(x["set_s"] for x in sw)
    log(f"clock switch: median {ts[len(ts) // 2]:.3f} s, max {ts[-1]:.3f} s over {len(sw)} switches")
    plan = load_json(PLAN)
    if not plan:
        raise RuntimeError(f"plan missing: {PLAN}")
    save_json(f"{sd}/plan_used.json", plan)
    log(f"plan: {len(plan['units'])} engine units, written {plan.get('written')}")


def stage6h():
    sd = stage_dirs("6h")
    plan = load_json(PLAN)
    ch, dead = E.choice5(), set()
    units = sorted(plan["units"].items())
    for r in range(1, REPEATS + 1):
        for cs, tb in R.shuffled(units, 9500 + r):
            spec, kv, be, clk = parse(cs)
            if be == E.FLASHINFER and spec != "none" and not ch.get("flashinfer_spec_ok"):
                log(f"SKIP s6h r{r} {cs}: FlashInfer + speculation failed in preflight")
                continue
            if not time_ok(f"s6h r{r} {cs}", 9):
                return
            run_unit(sd, dead, ch, f"r{r}_{unit_name(cs)}", cs, tb, r)


def run_unit(sd, dead, ch, name, cs, tb, r):
    """One fresh engine for lever combination cs, a timed phase group per (type, batch) in tb, the clock locked throughout."""
    spec, kv, be, clk = parse(cs)
    work = R.shuffled([phase_for(t, B, r) for t, B in tb], 9600 + r)
    phases = [R.warm(30), E.idle(5)] + [ph for grp in work for ph in grp]
    # prefix caching on (vLLM's default, and the long-context phases need it); every engine is fresh, and stock runs the
    # same way, so the paired ratios are like for like
    cfg = E.cfg5(E.CODER, be, 20480, 0.90, True, E.spec_engine(spec, kv, ch), phases, gap_s=5, seed=r)
    setting = ("clk", nearest_clock(clk)) if clk else None
    return E.probe_cell(dead, cs, sd, name, cfg, 2400, setting=setting)


def fi_spec_blocked(ch, cs):
    spec, _, be, _ = parse(cs)
    return be == E.FLASHINFER and spec != "none" and not ch.get("flashinfer_spec_ok")


# ================================ 6s: prefill power sweep ================================
PREFILL_SWEEP = [(1, 2048), (1, 8192), (1, 16000), (1, 32000), (8, 2048), (8, 8192)]


def stage6s():
    sd = stage_dirs("6s")
    for r in range(1, 3):
        for be, clk in R.shuffled(list(itertools.product([E.TRITON, E.FLASHINFER], [None, 1800, 1545])), 9900 + r):
            name = f"r{r}_{'FI' if be == E.FLASHINFER else 'Triton'}_{clk or 'default'}"
            if not time_ok(f"s6s {name}", 4):
                return
            work = [{"name": f"prefill_b{B}_{L // 1000}k", "kind": "prefill", "batch": B, "prompt_len": L, "secs": 8}
                    for B, L in PREFILL_SWEEP]
            phases = [R.warm(20), E.idle(5)] + R.shuffled(work, 9950 + r)
            cfg = E.cfg5(E.CODER, be, 32768, 0.90, True, {}, phases, gap_s=3, seed=r)
            run_probe(sd, name, cfg, 1200, setting=("clk", nearest_clock(clk)) if clk else None)


# ================================ 6c: closed loop on the GPU ================================
# Edit traffic (requests whose answers copy the prompt) for 5 windows, then 6 windows of traffic that still arrives as "edit"
# but does not copy (chat prompts), then edits again. Each window: the policy chooses with its current acceptance estimate,
# one engine serves the window's 16 requests, and vLLM's accepted/drafted counters update the tracker. While prompt lookup is
# off, it is re-measured every 3 windows on 4 requests (that probe's energy is counted in the window).
WINDOWS = [("edit", o) for o in (0, 16, 32, 48, 64)] + [("drift", o) for o in (0, 16, 32, 48, 64, 80)] + \
          [("edit", o) for o in (80, 0, 16)]
WIN_N, WIN_S, REPROBE_S = 16, 60.0, 180.0


def load_policy():
    if CODE not in sys.path:
        sys.path.insert(0, CODE)
    from policy import select as S, measured as M
    with open(f"{CODE}/policy_c.pkl", "rb") as f:
        return pickle.load(f), S, M


def window_phase(kind, start, n, name):
    if kind == "edit":
        return E.edit_phase(name, 1, n=n, start=start, reset_prefix=True)
    return {"name": name, "kind": "serve", "prompts_path": SERVE, "start": start, "n": n, "batch": 1, "max_tokens": 512,
            "reset_prefix": True}


def counters(ph):
    m = (ph or {}).get("metrics_delta") or {}
    get = lambda suf: next((v for k, v in m.items() if k.endswith(suf) and isinstance(v, (int, float))), 0) or 0
    return get("num_accepted_tokens"), get("num_draft_tokens")


def stage6c():
    sd = stage_dirs("6c")
    c, S, M = load_policy()
    ch, dead = E.choice5(), set()
    tr = S.AcceptanceTracker(c, reprobe_s=REPROBE_S)
    log_rows = []
    for w, (kind, start) in enumerate(WINDOWS):
        if not time_ok(f"s6c window {w}", 4):
            break
        d = S.choose(c, "edit", 1, tracker=tr)
        cs = d["cfg_str"]
        if fi_spec_blocked(ch, cs):
            log(f"s6c window {w}: {cs} needs FlashInfer + speculation, which failed preflight; using stock")
            cs = STOCK
        spec, kv, be, clk = parse(cs)
        cfg = E.cfg5(E.CODER, be, 20480, 0.90, True, E.spec_engine(spec, kv, ch), [R.warm(10), window_phase(kind, start, WIN_N, "window")],
                     gap_s=2, seed=w)
        res = E.probe_cell(dead, cs, sd, f"w{w:02d}_{unit_name(cs)}", cfg, 1200,
                           setting=("clk", nearest_clock(clk)) if clk else None) or {}
        ph = R.phase_of(res, "window")
        acc, drafted = counters(ph)
        if spec != "none" and drafted:
            tr.update("edit", spec, acc, drafted)
        row = {"window": w, "traffic": kind, "start": start, "choice": cs, "pred_ratio": d["pred_ratio_vs_stock"],
               "ok": bool(res.get("ok")), "energy_J": ph.get("energy_J"), "requests": ph.get("requests"), "dur": ph.get("dur"),
               "accept": acc / drafted if drafted else None, "load_s": res.get("load_s"), "wall_s": res.get("wall_s")}
        fam = M.spec_k(spec)[0] if spec != "none" else "none"
        if fam != "ngram" and tr.due_for_probe("edit", "ngram8", now=w * WIN_S):
            pcs = "ngram8/fp16/Triton/1800"
            pcfg = E.cfg5(E.CODER, E.TRITON, 20480, 0.90, True, E.spec_engine("ngram8", "fp16kv", ch),
                          [window_phase(kind, start, 4, "probe")], gap_s=2, seed=w)
            pres = E.probe_cell(dead, pcs, sd, f"w{w:02d}_probe_{unit_name(pcs)}", pcfg, 900, setting=("clk", nearest_clock(1800))) or {}
            pph = R.phase_of(pres, "probe")
            pa, pd = counters(pph)
            if pd:
                tr.update("edit", "ngram8", pa, pd)
            row.update(probe=pcs, probe_energy_J=pph.get("energy_J"), probe_requests=pph.get("requests"),
                       probe_accept=pa / pd if pd else None)
        row["est_accept"] = {s2: round(tr.get("edit", s2), 4) for s2 in M.SPECS if s2 != "none"}
        log_rows.append(row)
        save_json(f"{sd}/controller_log.json", log_rows)
        log(f"s6c window {w} {kind}: {cs} accept {row['accept']} est ngram8 {row['est_accept']['ngram8']:.3f}")
    # baseline without correction: the policy's first (static) choice serving the same drifted windows, one engine, no switches
    static = "ngram8/fp16/Triton/1800"
    if time_ok("s6c static baseline", 5):
        spec, kv, be, clk = parse(static)
        phases = [R.warm(10)] + [window_phase(k, o, WIN_N, f"window_{w:02d}") for w, (k, o) in enumerate(WINDOWS) if k == "drift"]
        cfg = E.cfg5(E.CODER, be, 20480, 0.90, True, E.spec_engine(spec, kv, ch), phases, gap_s=2, seed=99)
        E.probe_cell(dead, "static", sd, f"static_{unit_name(static)}", cfg, 1500, setting=("clk", nearest_clock(clk)))


# ================================ 6e: eco mode (FP8 KV) ================================
def stage6e():
    sd = stage_dirs("6e")
    plan = load_json(PLAN2)
    ch, dead = E.choice5(), set()
    for r in range(1, REPEATS + 1):
        for cs, tb in R.shuffled(sorted(plan["eco"].items()), 9970 + r):
            if fi_spec_blocked(ch, cs):
                log(f"SKIP s6e r{r} {cs}: FlashInfer + speculation failed in preflight")
                continue
            if not time_ok(f"s6e r{r} {cs}", 5):
                return
            run_unit(sd, dead, ch, f"r{r}_{unit_name(cs)}", cs, tb, r)
    # quality: perplexity over long code windows with FlashInfer, FP16 vs FP8 KV (chunked prefill, so later chunks read the cache)
    anchors = E.code_anchors()
    for kv in ("fp16kv", "fp8kv"):
        if not time_ok(f"s6e ppl {kv}", 15):
            return
        phases = [{"name": "ppl_wikitext2", "kind": "ppl", "text_path": E.W2, "chunk": 1024, "max_tokens": 65536, "batch": 8, "secs": 0}]
        phases += [{"name": f"ppl_long_{W}", "kind": "ppl_long", "window": W, "anchors": anchors, "tail": 1024, "secs": 0}
                   for W in (8192, 16000)]
        run_probe(sd, f"ppl_FI_{kv}", E.cfg5(E.CODER, E.FLASHINFER, 32768, 0.85, False, dict(E.KV5[kv], max_num_batched_tokens=4096),
                                             phases, warmup=False), 2400)


# ================================ 6g: the lossless grid ================================
def stage6g():
    sd = stage_dirs("6g")
    plan = load_json(PLAN2)
    ch, dead = E.choice5(), set()
    units = R.shuffled(sorted(plan["grid"].items()), 9990)
    units.append((STOCK, plan["grid"][STOCK]))   # stock again at the end: drift check, and its mean pairs every ratio
    seen = set()
    for cs, tb in units:
        name = f"g_{unit_name(cs)}" + ("_2" if cs in seen else "")
        seen.add(cs)
        if fi_spec_blocked(ch, cs):
            log(f"SKIP s6g {cs}: FlashInfer + speculation failed in preflight")
            continue
        if not time_ok(f"s6g {name}", 9):
            return
        run_unit(sd, dead, ch, name, cs, tb, 1)


def stage6t():
    import passrate
    passrate.STAGES_WITH_EDITS = tuple(dict.fromkeys(tuple(passrate.STAGES_WITH_EDITS) + ("s6h", "s6g")))
    r = passrate.score_all(OUT)
    log("pass rate: runnable", len(r["runnable_ids"]), "|", ", ".join(f"{k}: {v['pass']}/{v['n']}" for k, v in sorted(r["units"].items())
                                                                      if k.startswith(("s6h", "s6g")))[:600])


STAGES6 = {"6p": stage6p, "6h": stage6h, "6s": stage6s, "6c": stage6c, "6e": stage6e, "6g": stage6g, "6t": stage6t}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="6p,6h")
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
            STAGES6[st]()
            os.replace(mk + ".RUNNING", mk + ".DONE")
            raws = [load_json(f) or {} for f in glob.glob(f"{OUT}/s{st}/raw/*.json")]
            log(f"===== stage {st} DONE in {(time.time() - t0) / 60:.1f} min: {sum(1 for x in raws if x.get('ok'))} units ok, "
                f"{sum(1 for x in raws if not x.get('ok'))} failed =====")
        except Exception:
            tb = traceback.format_exc()
            open(mk + ".FAILED", "w").write(tb)
            if os.path.exists(mk + ".RUNNING"):
                os.remove(mk + ".RUNNING")
            log(f"===== stage {st} FAILED after {(time.time() - t0) / 60:.1f} min =====\n{tb}")
            if st == "6p":
                break
        finally:
            restore_defaults()
    open(f"{OUT}/markers/BATCH_eval3_{args.stages.replace(',', '_')}.END", "w").write(time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
