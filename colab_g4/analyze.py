# Summaries for the G4 (RTX PRO 6000) run, from the synced raw results (stdlib only; runs on the Mac).
#   python3 analyze.py <results dir, e.g. ../results/rtxpro6000_g4>
# Writes <dir>/summary.md and <dir>/summary.json. Every number is mean ± 95% CI across repeats; ratios are paired
# within a repeat (same engine launch order / thermal history) before averaging.
import glob, json, math, os, re, statistics, sys
from collections import defaultdict

D = sys.argv[1] if len(sys.argv) > 1 else "../results/rtxpro6000_g4"
T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}
QWEN3B_WEIGHT_BYTES = 6.17e9          # FP16 weights read once per decode step
KV_BYTES_PER_TOKEN = {"fp16kv": 36 * 2 * 2 * 128 * 2, "fp8kv": 36 * 2 * 2 * 128 * 1}   # layers x K,V x kv-heads x head-dim x bytes


class P(dict):
    """A phase record; a missing metric reads as NaN so paired ratios with a gap drop out instead of crashing."""
    def __missing__(self, k):
        return float("nan")


def mci(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not xs:
        return None
    m = statistics.mean(xs)
    ci = T95.get(len(xs), 2.0) * statistics.stdev(xs) / len(xs) ** 0.5 if len(xs) > 1 else None
    return {"mean": m, "ci95": ci, "n": len(xs)}


def fmt(c, d=2):
    if not c:
        return "-"
    return f"{c['mean']:.{d}f}" + (f" ± {c['ci95']:.{d}f}" if c["ci95"] is not None else "")


def raws(stage):
    out = {}
    for p in sorted(glob.glob(f"{D}/s{stage}/raw/*.json")):
        with open(p) as f:
            r = json.load(f)
        out[os.path.basename(p)[:-5]] = r
    return out


def ph(r, name):
    p = next((p for p in (r or {}).get("phases", []) if p.get("name") == name), None)
    return P(p) if p is not None else None


def acc(p):
    """Speculative-decoding acceptance from the phase's metric deltas."""
    m = (p or {}).get("metrics_delta") or {}
    a = next((v for k, v in m.items() if k.endswith("num_accepted_tokens") and isinstance(v, (int, float))), None)
    d = next((v for k, v in m.items() if k.endswith("num_draft_tokens") and isinstance(v, (int, float))), None)
    n = next((v for k, v in m.items() if k.endswith("num_drafts") and isinstance(v, (int, float))), None)
    return {"accept_rate": a / d if a is not None and d else None, "mean_accepted_len": 1 + a / n if a is not None and n else None}


def prefix_hit(p):
    m = (p or {}).get("metrics_delta") or {}
    q = next((v for k, v in m.items() if "prefix_cache_queries" in k and isinstance(v, (int, float))), None)
    h = next((v for k, v in m.items() if "prefix_cache_hits" in k and isinstance(v, (int, float))), None)
    return h / q if q and h is not None else None


L, S = [], {}


def table(header, rows):
    L.append("| " + " | ".join(header) + " |")
    L.append("|" + "---|" * len(header))
    for r in rows:
        L.append("| " + " | ".join(str(x) for x in r) + " |")
    L.append("")


# ---------------- stage 0 ----------------
ch = json.load(open(f"{D}/s0/engine_choice.json")) if os.path.exists(f"{D}/s0/engine_choice.json") else {}
sens = json.load(open(f"{D}/s0/sensor.json")) if os.path.exists(f"{D}/s0/sensor.json") else {}
if ch:
    L += ["# RTX PRO 6000 Blackwell (Colab G4) — Qwen2.5-3B-Instruct, vLLM " + str((ch.get("versions") or {}).get("vllm")), "",
          f"GPU: {ch['gpu'].get('name')} | power default {ch['gpu'].get('power.default_limit')} (min {ch['gpu'].get('power.min_limit')}, "
          f"max {ch['gpu'].get('power.max_limit')}) | max SM clock {ch['gpu'].get('clocks.max.sm')} | {ch['gpu'].get('memory.total')}",
          f"Versions: {json.dumps(ch.get('versions'))}", "",
          f"Pinned attention backend: **{ch.get('backend')}** (fastest backend that serves FP16 and FP8 KV in the same kernel). "
          f"KV capacity: FP16 {ch.get('kv_tokens_fp16'):,} tokens, FP8 {ch.get('kv_tokens_fp8'):,} tokens "
          f"({ch['kv_tokens_fp8'] / ch['kv_tokens_fp16']:.2f}x).", ""]
    table(["backend", "fp16 ok", "fp8 ok", "used (fp16/fp8)", "b16@8k tok/s fp16", "fp8", "b1@2k tok/s fp16", "fp8"],
          [[b["backend"], b["fp16_ok"], b["fp8_ok"], f"{b['fp16_used']}/{b['fp8_used']}", b["fp16_tok_s_b16_8k"], b["fp8_tok_s_b16_8k"],
            b["fp16_tok_s_b1_2k"], b["fp8_tok_s_b1_2k"]] for b in ch.get("backend_table", [])])
    L += [f"Draft speculation config: `{json.dumps(ch.get('draft_spec'))}`", ""]
if sens:
    L += [f"Power sensor: {sens['power_source']} power, median update {sens['median_update_s']} s. Idle {sens['idle'].get('steady_W')} W; "
          f"matmul load {sens['load_default'].get('steady_W')} W at {sens['load_default'].get('sm_MHz')} MHz; "
          f"capped to 400 W -> {sens['load_cap400'].get('steady_W')} W; locked 1500 MHz -> {sens['load_lgc1500'].get('sm_MHz')} MHz.", ""]

# ---------------- stage 1: POLCA baseline ----------------
R1 = {k: v for k, v in raws("1").items() if k.startswith("rep") and v.get("ok")}
if R1:
    names = ["idle_loaded", "prefill_2k", "decode_b1", "decode_b4", "decode_b16", "decode_b64"]
    L += ["## Stage 1 — POLCA baseline (FP16, default power limit)", "", f"{len(R1)} repeats, fresh engine each, phases in shuffled order.", ""]
    rows, s1 = [], {}
    for n in names:
        ps = [ph(r, n) for r in R1.values() if ph(r, n)]
        c = {k: mci([p.get(k) for p in ps]) for k in ("steady_W", "peak_W", "J_per_token", "tok_per_s", "tpot_ms", "sm_MHz", "temp_C")}
        thr = mci([(p.get("throttle") or {}).get("SwPowerCap", 0.0) for p in ps])
        s1[n] = {**c, "SwPowerCap_frac": thr}
        rows.append([n, fmt(c["steady_W"], 1), fmt(c["peak_W"], 1), fmt(c["J_per_token"], 4), fmt(c["tok_per_s"], 0), fmt(c["tpot_ms"], 2),
                     fmt(c["sm_MHz"], 0), fmt(c["temp_C"], 0), fmt(thr, 2)])
    table(["phase", "steady W", "peak W", "J/token", "tok/s", "TPOT ms", "SM MHz", "temp C", "power-capped frac"], rows)
    ratios = {}
    for b in (1, 4, 16, 64):
        ratios[f"prefill/decode_b{b}"] = mci([ph(r, "prefill_2k")["steady_W"] / ph(r, f"decode_b{b}")["steady_W"] for r in R1.values()
                                                if ph(r, "prefill_2k") and ph(r, f"decode_b{b}") and ph(r, f"decode_b{b}").get("steady_W")])
    L += ["**Prefill/decode steady-power ratio (POLCA asymmetry):** " + ", ".join(f"{k} {fmt(v, 3)}" for k, v in ratios.items()), ""]
    ppl = {kv: (ph(raws("1").get(f"ppl_w2_{kv}", {}), "ppl_wikitext2") or {}).get("ppl") for kv in ("fp16kv", "fp8kv")}
    L += [f"WikiText-2 perplexity (64 x 1024 tokens): FP16 KV {ppl['fp16kv']}, FP8 KV {ppl['fp8kv']}", ""]
    S["stage1"] = {"phases": s1, "ratios": ratios, "ppl_w2": ppl}

# ---------------- stage 1b / 4: settings sweeps ----------------
def setting_of(name):
    m = re.search(r"_(cap|clk)(\d+)$", name)
    return (m.group(1), int(m.group(2))) if m else None


R1b = {k: v for k, v in raws("1b").items() if v.get("ok")}
if R1b:
    L += ["## Stage 1b — POLCA power-cap / locked-clock sensitivity (FP16 baseline phases)", "",
          "Ratios are paired against the 600 W (default) cap in the same repeat.", ""]
    by = defaultdict(dict)   # (rep) -> setting -> raw
    for k, r in R1b.items():
        by[k.split("_")[0]][setting_of(k)] = r
    sets = sorted({s for d in by.values() for s in d}, key=lambda s: (s[0] != "cap", -s[1]))
    ref = ("cap", max(s[1] for s in sets if s[0] == "cap"))
    rows, s1b = [], {}
    for st in sets:
        for n in ("prefill_2k", "decode_b1", "decode_b16"):
            ps = [d[st] for d in by.values() if st in d]
            pp = [ph(r, n) for r in ps if ph(r, n)]
            jr = mci([ph(d[st], n)["J_per_token"] / ph(d[ref], n)["J_per_token"] for d in by.values() if st in d and ref in d
                      and ph(d[st], n) and ph(d[ref], n) and ph(d[st], n).get("J_per_token") and ph(d[ref], n).get("J_per_token")])
            tr = mci([ph(d[st], n)["tok_per_s"] / ph(d[ref], n)["tok_per_s"] for d in by.values() if st in d and ref in d
                      and ph(d[st], n) and ph(d[ref], n) and ph(d[ref], n).get("tok_per_s")])
            c = {k: mci([p.get(k) for p in pp]) for k in ("steady_W", "J_per_token", "tok_per_s", "sm_MHz")}
            s1b[f"{st[0]}{st[1]}|{n}"] = {**c, "J_ratio": jr, "tps_ratio": tr}
            rows.append([f"{st[0]} {st[1]}", n, fmt(c["steady_W"], 1), fmt(c["sm_MHz"], 0), fmt(c["J_per_token"], 4), fmt(jr, 3),
                         fmt(c["tok_per_s"], 0), fmt(tr, 3)])
    table(["setting", "phase", "steady W", "SM MHz", "J/token", "J vs 600 W", "tok/s", "speed vs 600 W"], rows)
    rr = []
    for st in sets:
        for b in (1, 16):
            v = mci([ph(d[st], "prefill_2k")["steady_W"] / ph(d[st], f"decode_b{b}")["steady_W"] for d in by.values()
                     if st in d and ph(d[st], "prefill_2k") and ph(d[st], f"decode_b{b}")])
            rr.append([f"{st[0]} {st[1]}", f"decode_b{b}", fmt(v, 3)])
            s1b[f"{st[0]}{st[1]}|ratio_b{b}"] = v
    L += ["Prefill/decode power ratio per setting:", ""]
    table(["setting", "vs", "prefill/decode W"], rr)
    for n in ("prefill_2k", "decode_b1", "decode_b16"):
        best = min(((st, s1b[f"{st[0]}{st[1]}|{n}"]["J_per_token"]) for st in sets if s1b[f"{st[0]}{st[1]}|{n}"]["J_per_token"]),
                   key=lambda x: x[1]["mean"], default=None)
        if best:
            L.append(f"- energy-optimal setting for {n}: **{best[0][0]} {best[0][1]}** ({best[1]['mean']:.4f} J/token)")
    L.append("")
    S["stage1b"] = s1b

# ---------------- stage 2: KV sweep ----------------
R2 = raws("2")
sw = {k: v for k, v in R2.items() if k.endswith("_sweep") and v.get("ok")}
if sw:
    L += ["## Stage 2 — KV sweep: decode with long contexts, FP16 vs FP8 KV-cache", "",
          "Decode windows re-use the prompt's cached KV (prefix caching), so they measure decode only; `_fill` = the long prefill.",
          "KV/weights = KV bytes read per decode step / FP16 weight bytes (theory).", ""]
    reps = defaultdict(dict)
    for k, r in sw.items():
        rp, kv = k.split("_")[0], k.split("_")[1]
        reps[rp][kv] = r
    names = sorted({p["name"] for r in sw.values() for p in r["phases"] if p["name"].startswith("ctx_") and not p["name"].endswith("_fill")},
                   key=lambda n: (int(re.search(r"_(\d+)k", n).group(1)), int(re.search(r"_b(\d+)", n).group(1))))
    rows, s2 = [], {}
    for n in names:
        B, Lk = int(re.search(r"_b(\d+)", n).group(1)), int(re.search(r"_(\d+)k", n).group(1))
        ctx = {2: 2048, 8: 8192, 32: 32000}.get(Lk, Lk * 1000)
        for kv in ("fp16kv", "fp8kv"):
            pp = [ph(d[kv], n) for d in reps.values() if kv in d and ph(d[kv], n)]
            c = {k: mci([p.get(k) for p in pp]) for k in ("J_per_token", "tok_per_s", "tpot_ms", "steady_W", "sm_MHz")}
            ratio = (B * (ctx + 128) * KV_BYTES_PER_TOKEN[kv]) / QWEN3B_WEIGHT_BYTES
            jr = tr = None
            if kv == "fp8kv":
                jr = mci([ph(d["fp8kv"], n)["J_per_token"] / ph(d["fp16kv"], n)["J_per_token"] for d in reps.values()
                          if "fp8kv" in d and "fp16kv" in d and ph(d["fp8kv"], n) and ph(d["fp16kv"], n) and ph(d["fp16kv"], n).get("J_per_token")])
                tr = mci([ph(d["fp8kv"], n)["tok_per_s"] / ph(d["fp16kv"], n)["tok_per_s"] for d in reps.values()
                          if "fp8kv" in d and "fp16kv" in d and ph(d["fp8kv"], n) and ph(d["fp16kv"], n)])
            hit = mci([prefix_hit(p) for p in pp])
            s2[f"{n}|{kv}"] = {**c, "kv_over_weights": ratio, "J_ratio_fp8": jr, "tps_ratio_fp8": tr, "prefix_hit": hit}
            rows.append([n, kv, f"{ratio:.2f}", fmt(c["steady_W"], 0), fmt(c["sm_MHz"], 0), fmt(c["tok_per_s"], 0), fmt(c["tpot_ms"], 2),
                         fmt(c["J_per_token"], 4), fmt(jr, 3) if jr else "", fmt(tr, 3) if tr else "", fmt(hit, 2)])
    table(["phase", "KV", "KV/weights", "steady W", "SM MHz", "tok/s", "TPOT ms", "J/token", "J fp8/fp16", "speed fp8/fp16", "prefix hit"], rows)
    fills = sorted({p["name"] for r in sw.values() for p in r["phases"] if p["name"].endswith("_fill")})
    rows = []
    for n in fills:
        for kv in ("fp16kv", "fp8kv"):
            pp = [ph(d[kv], n) for d in reps.values() if kv in d and ph(d[kv], n)]
            c = {k: mci([p.get(k) for p in pp]) for k in ("steady_W", "tok_per_s", "J_per_token", "sm_MHz")}
            s2[f"{n}|{kv}"] = c
            rows.append([n, kv, fmt(c["steady_W"], 0), fmt(c["sm_MHz"], 0), fmt(c["tok_per_s"], 0), fmt(c["J_per_token"], 5)])
    L += ["Long-context prefill (the `_fill` passes):", ""]
    table(["phase", "KV", "steady W", "SM MHz", "prompt tok/s", "J/prompt token"], rows)
    cap = {k: v for k, v in R2.items() if k.endswith("_capacity") and v.get("ok")}
    if cap:
        rows = []
        for kv in ("fp16kv", "fp8kv"):
            pp = [next(p for p in r["phases"] if p["kind"] == "capacity") for k, r in cap.items() if f"_{kv}_" in k]
            pre = mci([next((v for kk, v in (p.get("metrics_delta") or {}).items() if "preempt" in kk and isinstance(v, (int, float))), None) for p in pp])
            c = {k: mci([p.get(k) for p in pp]) for k in ("dur", "J_per_token", "steady_W", "tok_per_s")}
            s2[f"capacity|{kv}"] = {**c, "preemptions": pre}
            rows.append([kv, fmt(c["dur"], 1), fmt(c["tok_per_s"], 0), fmt(c["J_per_token"], 4), fmt(c["steady_W"], 0), fmt(pre, 0)])
        L += ["Capacity point: 96 requests x 32k tokens submitted at once, 256 output tokens each (end-to-end, prefill included):", ""]
        table(["KV", "wall s", "output tok/s", "J/output token", "steady W", "preemptions"], rows)
    pl = {kv: R2.get(f"ppl_long_{kv}") for kv in ("fp16kv", "fp8kv")}
    if all(v and v.get("ok") for v in pl.values()):
        rows = []
        for W in (2048, 8192, 32000):
            a, b = ph(pl["fp16kv"], f"ppl_long_{W}"), ph(pl["fp8kv"], f"ppl_long_{W}")
            rows.append([W, a["ppl"], b["ppl"], f"{b['ppl'] / a['ppl']:.4f}", a["ppl_tail"], b["ppl_tail"], f"{b['ppl_tail'] / a['ppl_tail']:.4f}"])
            s2[f"ppl_long_{W}"] = {"fp16": a, "fp8": b}
        L += ["Long-window perplexity on book text (8 windows ending at the same positions; 'last 1k' = the last 1024 tokens of each window):", ""]
        table(["window", "PPL FP16", "PPL FP8", "FP8/FP16", "last-1k FP16", "last-1k FP8", "FP8/FP16"], rows)
    S["stage2"] = s2

# ---------------- stage 3: grid ----------------
R3 = {k: v for k, v in raws("3").items() if v.get("ok")}
if R3:
    L += ["## Stage 3 — Optimization grid: speculation x KV precision", "",
          "Ratios are paired against plain decoding with FP16 KV (`none/fp16kv`) in the same repeat.", ""]
    reps = defaultdict(dict)
    for k, r in R3.items():
        rp, spec, kv = k.split("_")
        reps[rp][(spec, kv)] = r
    cells = [(s, k) for s in ("none", "ngram", "draft") for k in ("fp16kv", "fp8kv")]
    phases = ["prefill_2k", "serve_b1", "serve_b16", "ctx_b4_32k", "ctx_b16_16k"]
    s3, rows = {}, []
    ref = ("none", "fp16kv")
    for n in phases:
        for c in cells:
            pp = [ph(d[c], n) for d in reps.values() if c in d and ph(d[c], n)]
            m = {k: mci([p.get(k) for p in pp]) for k in ("J_per_token", "tok_per_s", "steady_W")}
            jr = mci([ph(d[c], n)["J_per_token"] / ph(d[ref], n)["J_per_token"] for d in reps.values() if c in d and ref in d
                      and ph(d[c], n) and ph(d[ref], n) and ph(d[ref], n).get("J_per_token") and ph(d[c], n).get("J_per_token")])
            tr = mci([ph(d[c], n)["tok_per_s"] / ph(d[ref], n)["tok_per_s"] for d in reps.values() if c in d and ref in d
                      and ph(d[c], n) and ph(d[ref], n) and ph(d[ref], n).get("tok_per_s")])
            a = mci([acc(p)["accept_rate"] for p in pp])
            s3[f"{c[0]}/{c[1]}|{n}"] = {**m, "J_ratio": jr, "tps_ratio": tr, "accept_rate": a}
            rows.append([n, f"{c[0]}/{c[1]}", fmt(m["steady_W"], 0), fmt(m["tok_per_s"], 0), fmt(m["J_per_token"], 4), fmt(jr, 3), fmt(tr, 3),
                         fmt(a, 2) if c[0] != "none" else ""])
    table(["phase", "cell", "steady W", "tok/s", "J/token", "J vs none/fp16", "speed vs none/fp16", "acceptance"], rows)
    L += ["**Additivity** (energy): predicted joint = (spec alone) x (FP8 alone); interaction = actual / predicted (1 = additive, < 1 = better than additive).", ""]
    rows = []
    for n in phases:
        for spec in ("ngram", "draft"):
            vals = []
            for d in reps.values():
                try:
                    J = lambda c: ph(d[c], n)["J_per_token"]
                    vals.append((J((spec, "fp8kv")) / J(ref)) / ((J((spec, "fp16kv")) / J(ref)) * (J(("none", "fp8kv")) / J(ref))))
                except Exception:
                    pass
            v = mci(vals)
            s3[f"interaction|{spec}|{n}"] = v
            rows.append([n, f"{spec} + fp8", fmt(v, 3)])
    table(["phase", "combination", "actual / predicted"], rows)
    rows = []
    for c in cells:
        r = mci([ph(d[c], "prefill_2k")["steady_W"] / ph(d[c], "serve_b1")["steady_W"] for d in reps.values() if c in d and ph(d[c], "prefill_2k") and ph(d[c], "serve_b1")])
        s3[f"{c[0]}/{c[1]}|prefill_over_serve_b1_W"] = r
        rows.append([f"{c[0]}/{c[1]}", fmt(r, 3)])
    L += ["Prefill / serve_b1 power ratio per cell (does speculation change the POLCA asymmetry?):", ""]
    table(["cell", "prefill_2k W / serve_b1 W"], rows)
    rows = []
    for spec in ("ngram", "draft"):
        for kv in ("fp16kv", "fp8kv"):
            same = []
            for d in reps.values():
                a, b = ph(d.get((spec, kv), {}), "serve_b1"), ph(d.get(("none", kv), {}), "serve_b1")
                if a and b and a.get("outputs") and b.get("outputs"):
                    same += [x == y for x, y in zip(a["outputs"], b["outputs"])]
            frac = sum(same) / len(same) if same else None
            s3[f"lossless|{spec}|{kv}"] = frac
            rows.append([f"{spec}/{kv}", f"{frac:.2f}" if frac is not None else "-", len(same)])
    L += ["Lossless check: serve_b1 answers identical to plain decoding with the same KV precision (greedy):", ""]
    table(["cell", "identical fraction", "answers"], rows)
    S["stage3"] = s3

# ---------------- stage 4: optimized cells under caps / clocks ----------------
R4 = {k: v for k, v in raws("4").items() if v.get("ok")}
if R4:
    L += ["## Stage 4 — Optimized cells under power caps / locked clocks", "",
          "J ratio is paired against `none/fp16kv` at the 600 W default in the same repeat.", ""]
    reps = defaultdict(dict)
    for k, r in R4.items():
        rp, spec, kv, st = k.split("_")
        reps[rp][(spec, kv, setting_of("_" + st))] = r
    sets = sorted({key[2] for d in reps.values() for key in d}, key=lambda s: (s[0] != "cap", -s[1]))
    capmax = max(s[1] for s in sets if s[0] == "cap")
    ref_of = lambda d: d.get(("none", "fp16kv", ("cap", capmax)))
    s4, rows = {}, []
    for n in ("prefill_2k", "serve_b1", "ctx_b16_16k"):
        for spec, kv in (("none", "fp16kv"), ("none", "fp8kv"), ("draft", "fp8kv")):
            for st in sets:
                pp = [ph(d[(spec, kv, st)], n) for d in reps.values() if (spec, kv, st) in d and ph(d[(spec, kv, st)], n)]
                m = {k: mci([p.get(k) for p in pp]) for k in ("J_per_token", "tok_per_s", "steady_W", "sm_MHz")}
                jr = mci([ph(d[(spec, kv, st)], n)["J_per_token"] / ph(ref_of(d), n)["J_per_token"] for d in reps.values()
                          if (spec, kv, st) in d and ref_of(d) and ph(d[(spec, kv, st)], n) and ph(ref_of(d), n)
                          and ph(ref_of(d), n).get("J_per_token") and ph(d[(spec, kv, st)], n).get("J_per_token")])
                tr = mci([ph(d[(spec, kv, st)], n)["tok_per_s"] / ph(ref_of(d), n)["tok_per_s"] for d in reps.values()
                          if (spec, kv, st) in d and ref_of(d) and ph(d[(spec, kv, st)], n) and ph(ref_of(d), n) and ph(ref_of(d), n).get("tok_per_s")])
                s4[f"{spec}/{kv}|{st[0]}{st[1]}|{n}"] = {**m, "J_ratio": jr, "tps_ratio": tr}
                rows.append([n, f"{spec}/{kv}", f"{st[0]} {st[1]}", fmt(m["steady_W"], 0), fmt(m["sm_MHz"], 0), fmt(m["J_per_token"], 4), fmt(jr, 3), fmt(tr, 3)])
    table(["phase", "cell", "setting", "steady W", "SM MHz", "J/token", "J vs none/fp16 @600 W", "speed vs same"], rows)
    for n in ("prefill_2k", "serve_b1", "ctx_b16_16k"):
        for spec, kv in (("none", "fp16kv"), ("none", "fp8kv"), ("draft", "fp8kv")):
            cand = [(st, s4[f"{spec}/{kv}|{st[0]}{st[1]}|{n}"]["J_ratio"]) for st in sets if s4[f"{spec}/{kv}|{st[0]}{st[1]}|{n}"]["J_ratio"]]
            if cand:
                st, v = min(cand, key=lambda x: x[1]["mean"])
                L.append(f"- {n}, {spec}/{kv}: energy-optimal **{st[0]} {st[1]}** -> {fmt(v, 3)} of plain FP16 at 600 W")
    L.append("")
    S["stage4"] = s4

with open(f"{D}/summary.md", "w") as f:
    f.write("\n".join(L) + "\n")
with open(f"{D}/summary.json", "w") as f:
    json.dump(S, f, indent=1, default=str)
print("\n".join(L))
