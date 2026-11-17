# Eval 2 summaries from the synced raw results (stdlib only; runs on the Mac).
#   python3 analyze_eval2.py <results dir> [predictions.json]   -> <dir>/summary_eval2.md, <dir>/summary_eval2.json
# Every number is mean ± 95% CI across repeats; ratios are paired within a repeat before averaging. With a predictions
# file, every pre-registered prediction gets its measured value and a verdict (held / missed / no data).
import csv, glob, json, math, os, re, statistics, sys

D = sys.argv[1] if len(sys.argv) > 1 else "../results/rtxpro6000_g4_eval2"
PRED = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "eval2", "predictions.json")
T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}
SPECS, BACKENDS = ("none", "ngram4", "ngram8", "draft2", "draft4"), ("TRITON_ATTN", "FLASHINFER")
# pre-registered speculation energy model: J ratio = e_step / tokens-per-step (docs/eval2/spec_energy_model.json, copied next to the results)
_MODEL = next((p for p in (os.path.join(D, "spec_energy_model.json"), os.path.join(os.path.dirname(PRED), "spec_energy_model.json")) if os.path.exists(p)), None)
MODEL = json.load(open(_MODEL)) if _MODEL else {}
E_STEP = MODEL.get("e_step", {})


def mci(xs):
    xs = [x for x in xs if isinstance(x, (int, float)) and not math.isnan(x)]
    if not xs:
        return None
    m = statistics.mean(xs)
    ci = T95.get(len(xs), 2.0) * statistics.stdev(xs) / len(xs) ** 0.5 if len(xs) > 1 else None
    return {"mean": m, "ci95": ci, "n": len(xs)}


def fmt(c, d=3):
    if not c:
        return "-"
    return f"{c['mean']:.{d}f}" + (f" ± {c['ci95']:.{d}f}" if c.get("ci95") is not None else "")


def raws(stage):
    out = {}
    for p in sorted(glob.glob(f"{D}/s{stage}/raw/*.json")):
        with open(p) as f:
            r = json.load(f)
        if r.get("ok"):
            out[os.path.basename(p)[:-5]] = r
    return out


def ph(r, name):
    return next((p for p in (r or {}).get("phases", []) if p.get("name") == name), None) or {}


def num(x):
    return x if isinstance(x, (int, float)) else None


def div(a, b):
    return a / b if num(a) is not None and num(b) else None


def acc(p):
    m = (p or {}).get("metrics_delta") or {}
    get = lambda suf: next((v for k, v in m.items() if k.endswith(suf) and isinstance(v, (int, float))), None)
    a, d, n = get("num_accepted_tokens"), get("num_draft_tokens"), get("num_drafts")
    return {"accept_rate": div(a, d), "mean_accepted_len": 1 + a / n if a is not None and n else None}


def prefix_hit(p):
    m = (p or {}).get("metrics_delta") or {}
    q = next((v for k, v in m.items() if "prefix_cache_queries" in k and isinstance(v, (int, float))), None)
    h = next((v for k, v in m.items() if "prefix_cache_hits" in k and isinstance(v, (int, float))), None)
    return div(h, q)


def j_edit(p):
    return div(p.get("energy_J"), p.get("requests"))


L, S = [], {}


def table(header, rows):
    L.append("| " + " | ".join(header) + " |")
    L.append("|" + "---|" * len(header))
    L.extend("| " + " | ".join(str(x) for x in r) + " |" for r in rows)
    L.append("")


PASS = (json.load(open(f"{D}/s5t/passrate.json")) if os.path.exists(f"{D}/s5t/passrate.json") else {}).get("units", {})


def pass_rate(stage, unit, phase):
    u = PASS.get(f"{stage}/{unit}/{phase}")
    return div(u["pass"], u["n"]) if u else None


ch = json.load(open(f"{D}/s5p/choice.json")) if os.path.exists(f"{D}/s5p/choice.json") else {}
ver = json.load(open(f"{D}/env/versions.json")) if os.path.exists(f"{D}/env/versions.json") else {}
L += ["# Eval 2 — Qwen2.5-Coder-3B on RTX PRO 6000 (Colab G4)", "",
      f"Software: {json.dumps(ver)}", "",
      f"Preflight: draft spec `{json.dumps(ch.get('draft_spec'))}` · FlashInfer+speculation {ch.get('flashinfer_spec_ok')} · "
      f"calculate_kv_scales {ch.get('kv_scales_ok')} · ncu {'ok' if ch.get('ncu_ok') else 'not usable'} · nsys {bool(ch.get('nsys'))} · "
      f"E2b backend {ch.get('e2b_backend')} (draft/none J at 32k {ch.get('e2b_backend_ratio')})", ""]
S["preflight"] = ch

# ---------------- E1: model-swap anchor ----------------
R5a = raws("5a")
e1 = {}
for tag in ("coder", "qwen"):
    rs = [R5a.get(f"r{r}_{tag}") for r in range(1, 4)]
    rs = [r for r in rs if r]
    e1[tag] = {"decode_b1_J": mci([ph(r, "decode_b1").get("J_per_token") for r in rs]),
               "decode_b16_J": mci([ph(r, "decode_b16").get("J_per_token") for r in rs]),
               "prefill_W": mci([ph(r, "prefill_2k").get("steady_W") for r in rs]),
               "decode_b1_W": mci([ph(r, "decode_b1").get("steady_W") for r in rs]),
               "ratio_prefill_decode_b1": mci([div(ph(r, "prefill_2k").get("steady_W"), ph(r, "decode_b1").get("steady_W")) for r in rs])}
pairs = [(R5a.get(f"r{r}_coder"), R5a.get(f"r{r}_qwen")) for r in range(1, 4)]
pairs = [(a, b) for a, b in pairs if a and b]
e1["coder_vs_qwen"] = {f"{k}_J": mci([div(ph(a, k).get("J_per_token"), ph(b, k).get("J_per_token")) for a, b in pairs])
                       for k in ("decode_b1", "decode_b16")}
S["e1"] = e1
L += ["## E1 — model-swap anchor (Coder-3B vs Qwen2.5-3B, same session)", ""]
table(["model", "decode_b1 J/tok", "decode_b16 J/tok", "prefill W", "decode_b1 W", "prefill/decode_b1 W"],
      [[t, fmt(e1[t]["decode_b1_J"]), fmt(e1[t]["decode_b16_J"], 4), fmt(e1[t]["prefill_W"], 1), fmt(e1[t]["decode_b1_W"], 1),
        fmt(e1[t]["ratio_prefill_decode_b1"])] for t in ("coder", "qwen")])
L += [f"Coder ÷ Qwen J/token (paired): decode_b1 {fmt(e1['coder_vs_qwen']['decode_b1_J'])}, decode_b16 {fmt(e1['coder_vs_qwen']['decode_b16_J'])}", ""]

# ---------------- E3: long-context speculation, Triton vs FlashInfer ----------------
R5b = raws("5b")
e3 = {}
rows = []
for be in BACKENDS:
    for spec in ("none", "ngram4", "draft2"):
        for phase in ("ctx_b4_32k", "ctx_b16_16k"):
            cur, ref, tri, mismatch = [], [], [], 0
            for r in range(1, 3):
                a, b, t = R5b.get(f"r{r}_{spec}_{be}"), R5b.get(f"r{r}_none_{be}"), R5b.get(f"r{r}_none_TRITON_ATTN")
                if a and a.get("attention_backend") not in (be, None):   # vLLM silently fell back to another backend
                    mismatch += 1
                    continue
                if a and b:
                    cur.append(a), ref.append(b), tri.append(t)
            if not cur:
                continue
            row = {"J_per_token": mci([ph(a, phase).get("J_per_token") for a in cur]),
                   "J_ratio": mci([div(ph(a, phase).get("J_per_token"), ph(b, phase).get("J_per_token")) for a, b in zip(cur, ref)]),
                   "speed_ratio": mci([div(ph(a, phase).get("tok_per_s"), ph(b, phase).get("tok_per_s")) for a, b in zip(cur, ref)]),
                   "J_vs_triton_none": mci([div(ph(a, phase).get("J_per_token"), ph(t, phase).get("J_per_token")) for a, t in zip(cur, tri) if t]),
                   "steady_W": mci([ph(a, phase).get("steady_W") for a in cur]),
                   "util_gpu": mci([ph(a, phase).get("util_gpu") for a in cur]),
                   "accept_rate": mci([acc(ph(a, phase))["accept_rate"] for a in cur]),
                   "backend_mismatch_units": mismatch}
            e3.setdefault(be, {}).setdefault(spec, {})[phase] = row
            rows.append([be, spec, phase, fmt(row["J_ratio"]), fmt(row["speed_ratio"]), fmt(row["J_vs_triton_none"]), fmt(row["steady_W"], 1),
                         fmt(row["util_gpu"], 0), fmt(row["accept_rate"])])
S["e3"] = e3
L += ["## E3 — long-context speculation: Triton vs FlashInfer (code context)", ""]
table(["backend", "spec", "phase", "J/tok vs none (same backend)", "speed vs none", "J/tok vs Triton none", "W", "GPU util %", "accept"], rows)

# ---------------- E3b: best long-context stack on FlashInfer ----------------
R5h = raws("5h")
e3b = {}
rows = []
CLK = MODEL.get("long_ctx_clock_factor_1545")
cells_h = ["none_fp16kv", "none_fp8kv", "draft2_fp16kv", "draft2_fp8kv", "draft2_fp8kv_clk1545"]
for cell in cells_h:
    for phase in ("ctx_b4_32k", "ctx_b16_16k"):
        cur, ref, stock = [], [], []
        for r in range(1, 3):
            a, b, t = R5h.get(f"r{r}_{cell}"), R5h.get(f"r{r}_none_fp16kv"), R5b.get(f"r{r}_none_TRITON_ATTN")
            if a and a.get("attention_backend") not in ("FLASHINFER", None):
                continue
            if cell.endswith("clk1545") and a and abs((ph(a, phase).get("sm_MHz") or 0) - 1545) > 30:
                continue   # clock not applied
            if a and b:
                cur.append(a), ref.append(b), stock.append(t)
        if not cur:
            continue
        row = {"J_per_token": mci([ph(a, phase).get("J_per_token") for a in cur]),
               "tok_per_s": mci([ph(a, phase).get("tok_per_s") for a in cur]),
               "J_ratio": mci([div(ph(a, phase).get("J_per_token"), ph(b, phase).get("J_per_token")) for a, b in zip(cur, ref)]),
               "J_vs_stock": mci([div(ph(a, phase).get("J_per_token"), ph(t, phase).get("J_per_token")) for a, t in zip(cur, stock) if t]),
               "speed_vs_stock": mci([div(ph(a, phase).get("tok_per_s"), ph(t, phase).get("tok_per_s")) for a, t in zip(cur, stock) if t]),
               "steady_W": mci([ph(a, phase).get("steady_W") for a in cur]),
               "sm_MHz": mci([ph(a, phase).get("sm_MHz") for a in cur]),
               "accept_rate": mci([acc(ph(a, phase))["accept_rate"] for a in cur])}
        e3b.setdefault(cell, {})[phase] = row
for phase in ("ctx_b4_32k", "ctx_b16_16k"):   # multiplicative stacking: speculation x FP8, then x locked clock
    g = lambda c: ((e3b.get(c, {}).get(phase) or {}).get("J_ratio") or {}).get("mean")
    pairs = (("draft2_fp8kv", (g("draft2_fp16kv") or 0) * (g("none_fp8kv") or 0) or None),
             ("draft2_fp8kv_clk1545", (g("draft2_fp8kv") or 0) * CLK if CLK and g("draft2_fp8kv") else None))
    for cell, pred in pairs:
        row = e3b.get(cell, {}).get(phase)
        if row is not None:
            row["predicted"] = pred
            row["stack_error"] = g(cell) / pred - 1 if pred and g(cell) else None
for cell in cells_h:
    for phase, row in e3b.get(cell, {}).items():
        rows.append([cell, phase, fmt(row["J_ratio"]), f"{row['predicted']:.3f}" if row.get("predicted") else "-", fmt(row["J_vs_stock"]),
                     fmt(row["speed_vs_stock"]), fmt(row["steady_W"], 1), fmt(row["accept_rate"]), fmt(row["sm_MHz"], 0)])
S["e3b"] = e3b
L += ["## E3b — best long-context stack on FlashInfer (same windows as E3; n=2)", "",
      "J/tok vs FlashInfer none/FP16 of the same repeat; 'stock' = Triton none/FP16 from E3 (the Eval 1 configuration). "
      "predicted = multiplicative stacking (speculation × FP8; × the Eval 1 long-context clock factor for 1545 MHz).", ""]
table(["cell", "phase", "J/tok vs FI none", "predicted", "J/tok vs stock", "speed vs stock", "W", "accept", "SM MHz"], rows)

# ---------------- E2: code-edit grid ----------------
R5d = raws("5d")
cells = sorted({k.split("_", 1)[1] for k in R5d})
e2 = {}
rows = []
for cell in cells:
    for phase in ("edit_b1", "edit_b16"):
        cur, ref = [], []
        for r in range(1, 4):
            a, b = R5d.get(f"r{r}_{cell}"), R5d.get(f"r{r}_none_fp16kv")
            if a and b:
                cur.append((r, a)), ref.append(b)
        if not cur:
            continue
        lossless = []
        for (r, a), b in zip(cur, ref):
            oa, ob = ph(a, phase).get("outputs") or {}, ph(b, phase).get("outputs") or {}
            common = [k for k in oa if k in ob]
            lossless.append(div(sum(oa[k] == ob[k] for k in common), len(common)))
        row = {"J_per_token": mci([ph(a, phase).get("J_per_token") for _, a in cur]),
               "J_per_edit": mci([j_edit(ph(a, phase)) for _, a in cur]),
               "tok_per_s": mci([ph(a, phase).get("tok_per_s") for _, a in cur]),
               "steady_W": mci([ph(a, phase).get("steady_W") for _, a in cur]),
               "sm_MHz": mci([ph(a, phase).get("sm_MHz") for _, a in cur]),
               "J_ratio": mci([div(ph(a, phase).get("J_per_token"), ph(b, phase).get("J_per_token")) for (_, a), b in zip(cur, ref)]),
               "J_edit_ratio": mci([div(j_edit(ph(a, phase)), j_edit(ph(b, phase))) for (_, a), b in zip(cur, ref)]),
               "speed_ratio": mci([div(ph(a, phase).get("tok_per_s"), ph(b, phase).get("tok_per_s")) for (_, a), b in zip(cur, ref)]),
               "latency_ratio": mci([div(ph(a, phase).get("dur"), ph(b, phase).get("dur")) for (_, a), b in zip(cur, ref)]),
               "power_ratio": mci([div(ph(a, phase).get("steady_W"), ph(b, phase).get("steady_W")) for (_, a), b in zip(cur, ref)]),
               "accept_rate": mci([acc(ph(a, phase))["accept_rate"] for _, a in cur]),
               "mean_accepted_len": mci([acc(ph(a, phase))["mean_accepted_len"] for _, a in cur]),
               "output_tokens": mci([ph(a, phase).get("output_tokens") for _, a in cur]),
               "lossless": mci(lossless),
               "pass_rate": mci([pass_rate("s5d", f"r{r}_{cell}", phase) for r, _ in cur])}
        spec = cell.split("_")[0]
        if spec in E_STEP and row["mean_accepted_len"] and phase == "edit_b1":   # e_step was calibrated at batch 1
            row["model_J"] = E_STEP[spec] / row["mean_accepted_len"]["mean"]
        e2.setdefault(cell, {})[phase] = row
        rows.append([cell, phase, fmt(row["J_ratio"]), fmt(row["J_edit_ratio"]), fmt(row["speed_ratio"]), fmt(row["power_ratio"]),
                     fmt(row["accept_rate"]), fmt(row["mean_accepted_len"], 2), fmt(row["lossless"], 2), fmt(row["pass_rate"], 2),
                     fmt(row["J_per_edit"], 1), f"{row['model_J']:.3f}" if row.get("model_J") else "-"])
S["e2"] = e2
L += ["## E2 — code edits (CanItEdit, 105 problems): ratios vs none/fp16kv, paired per repeat", ""]
table(["cell", "phase", "J/tok", "J/edit", "speed", "power", "accept", "mean accepted len", "lossless", "pass rate", "J per edit",
       "model J/tok (e_step ÷ accepted len)"], rows)

# ---------------- E2b: long-context edits ----------------
R5e = raws("5e")
e2b = {}
rows = []
base = R5e.get("r1_none")
for spec in ("none", "ngram4", "draft2"):
    a = R5e.get(f"r1_{spec}")
    if not a:
        continue
    p, f = ph(a, "edit_long_b4"), ph(a, "edit_long_b4_fill")
    je = j_edit(p)
    je_fill = div((p.get("energy_J") or 0) + (f.get("energy_J") or 0), p.get("requests"))
    row = {"J_per_token": p.get("J_per_token"), "J_per_edit": je, "J_per_edit_incl_context": je_fill, "tok_per_s": p.get("tok_per_s"),
           "accept_rate": acc(p)["accept_rate"], "J_ratio": div(p.get("J_per_token"), ph(base, "edit_long_b4").get("J_per_token")) if base else None,
           "pass_rate": pass_rate("s5e", f"r1_{spec}", "edit_long_b4"), "prefix_hit": prefix_hit(p)}
    e2b[spec] = row
    rows.append([spec, *(f"{row[k]:.3f}" if num(row[k]) is not None else "-" for k in ("J_per_token", "J_ratio", "J_per_edit", "J_per_edit_incl_context", "accept_rate", "pass_rate", "prefix_hit"))])
S["e2b"] = {"backend": ch.get("e2b_backend"), "cells": e2b}
L += [f"## E2b — edits with a shared 16k repository context (backend {ch.get('e2b_backend')}, n=1, preliminary)", ""]
table(["spec", "J/tok", "J/tok vs none", "J/edit", "J/edit incl. context prefill", "accept", "pass rate", "prefix-cache hit (must be high)"], rows)

# ---------------- E4: speculation under locked clocks ----------------
R5f = raws("5f")
e4 = {}
rows = []
clocks = sorted({k.rsplit("_", 1)[1] for k in R5f}, reverse=True)
for spec in ("none", "ngram4", "draft2"):
    for clk in clocks:
        meas, spd, none_clk, mhz = [], [], [], []
        target = float(clk[3:])
        clk_ok = lambda u: u and (u.get("applied") or {}).get("rc") == 0 and abs((ph(u, "edit_b1").get("sm_MHz") or 0) - target) <= 30
        for r in range(1, 4):
            a, b0 = R5f.get(f"r{r}_{spec}_{clk}"), R5d.get(f"r{r}_none_fp16kv")
            a = a if clk_ok(a) else None
            if a:
                mhz.append(ph(a, "edit_b1").get("sm_MHz"))
            if a and b0:
                meas.append(div(ph(a, "edit_b1").get("J_per_token"), ph(b0, "edit_b1").get("J_per_token")))
                spd.append(div(ph(a, "edit_b1").get("tok_per_s"), ph(b0, "edit_b1").get("tok_per_s")))
            n0 = R5f.get(f"r{r}_none_{clk}")
            if clk_ok(n0) and b0:
                none_clk.append(div(ph(n0, "edit_b1").get("J_per_token"), ph(b0, "edit_b1").get("J_per_token")))
        sw = (e2.get(f"{spec}_fp16kv", {}).get("edit_b1", {}).get("J_ratio") or {}).get("mean")
        nc = (mci(none_clk) or {}).get("mean")
        row = {"J_ratio_vs_600": mci(meas), "speed_vs_600": mci(spd), "predicted": sw * nc if num(sw) is not None and num(nc) is not None else None,
               "units_clock_ok": len(mhz), "sm_MHz": mci(mhz)}
        e4.setdefault(spec, {})[clk] = row
        rows.append([spec, clk, fmt(row["J_ratio_vs_600"]), f"{row['predicted']:.3f}" if row["predicted"] else "-", fmt(row["speed_vs_600"]),
                     fmt(row["sm_MHz"], 0), row["units_clock_ok"]])
S["e4"] = e4
L += ["## E4 — speculation × locked clock (edit_b1; J/token vs none/fp16kv at 600 W from E2, same repeat index)", "",
      "predicted = (speculation ratio at 600 W) × (none at this clock ÷ none at 600 W)", ""]
table(["spec", "clock", "measured J/tok vs 600 W none", "predicted", "speed vs 600 W none", "measured SM MHz", "units with clock applied"], rows)

# ---------------- E5: FP8 KV with computed scales ----------------
R5g = raws("5g")
R5g.update(raws("5i"))   # E5-lite (FP8 with FP16 boundary layers) uses the same perplexity units
e5 = {}
rows = []
phases5 = ["ppl_wikitext2", "ppl_long_2048", "ppl_long_8192", "ppl_long_32000"]
for kv in ("fp16kv", "fp8kv", "fp8calc", "fp8skip"):
    a = R5g.get(f"ppl_{kv}")
    if not a:
        continue
    e5[kv] = {p: ph(a, p).get("ppl") for p in phases5}
ref = e5.get("fp16kv", {})
if "fp8calc" in e5 and "fp8kv" in e5:
    same = all(e5["fp8calc"][p] == e5["fp8kv"][p] for p in phases5)
    e5["fp8calc_identical_to_fp8kv"] = same
    if same:   # the flag was accepted but did nothing: no evidence either way about calibrated scales
        L += ["**E5 not informative:** FP8 with calculate_kv_scales gave perplexities identical to default FP8 (flag ignored).", ""]
for kv, v in [(k, v) for k, v in e5.items() if k in ("fp16kv", "fp8kv", "fp8calc", "fp8skip")]:
    if kv == "fp8calc" and e5.get("fp8calc_identical_to_fp8kv"):
        v["ratio_vs_fp16"] = {p: None for p in phases5}
        continue
    v["ratio_vs_fp16"] = {p: div(v[p], ref.get(p)) for p in phases5}
    rows.append([kv] + [f"{v[p]:.3f} (×{v['ratio_vs_fp16'][p]:.3f})" if num(v[p]) and num(v["ratio_vs_fp16"][p]) else "-" for p in phases5])
if "fp8skip" in e5 and "fp8kv" in e5 and "fp16kv" in e5:   # share of FP8's perplexity excess removed by keeping 4 boundary layers in FP16
    e5["skip_recovered"] = {p: div((e5["fp8kv"][p] or 0) - (e5["fp8skip"][p] or 0), (e5["fp8kv"][p] or 0) - (e5["fp16kv"][p] or 0))
                            if num(e5["fp8kv"][p]) and num(e5["fp16kv"][p]) and e5["fp8kv"][p] != e5["fp16kv"][p] else None for p in phases5}
    L += ["FP8 with layers 0, 1, 34, 35 in FP16 recovers this share of FP8's perplexity excess (H0, no concentration: ~4/36 = 0.11): "
          + ", ".join(f"{p} {v:.2f}" if v is not None else f"{p} -" for p, v in e5["skip_recovered"].items()), ""]
ef = R5g.get("edit_fp8calc")
if ef:
    e5["edit_fp8calc"] = {"J_per_token": ph(ef, "edit_b1").get("J_per_token"), "pass_rate": pass_rate("s5g", "edit_fp8calc", "edit_b1")}
S["e5"] = e5
L += ["## E5 — FP8 KV quality: default scales vs computed scales (perplexity, ×FP16)", ""]
table(["KV", *phases5], rows)
if ef:
    L += [f"FP8 + computed scales on edit_b1: J/token {e5['edit_fp8calc']['J_per_token']}, pass rate {e5['edit_fp8calc']['pass_rate']}", ""]


# ---------------- profiling ----------------
def kclass(name):
    n = name.lower()
    if any(s in n for s in ("attn", "attention", "flash", "paged", "unified", "kernel_mha")):   # kernel_mha: TRT-LLM XQA attention in FlashInfer
        return "attention"
    if any(s in n for s in ("gemm", "cutlass", "nvjet", "xmma", "matmul", "sm90", "sm100", "sm120")):
        return "gemm"
    if "norm" in n:
        return "norm"
    return "other"


def ncu_summary(path):
    rows = list(csv.reader(open(path, errors="replace")))
    if len(rows) < 3:
        return {}
    hdr = rows[0]
    col = lambda k: next((i for i, h in enumerate(hdr) if h == k), None)
    ik, it, idr, ism = col("Kernel Name"), col("gpu__time_duration.sum"), col("dram__throughput.avg.pct_of_peak_sustained_elapsed"), col("sm__throughput.avg.pct_of_peak_sustained_elapsed")
    inv = next((i for i, h in enumerate(hdr) if "Push/Pop_Range" in h), None)
    f = lambda s: float(s.replace(",", "")) if s and re.match(r"^[\d.,]+$", s) else None
    out = {}
    for r in rows[2:]:
        rng = re.search(r":([A-Za-z0-9_]+):", r[inv]).group(1) if inv is not None and re.search(r":([A-Za-z0-9_]+):", r[inv] or "") else "?"
        t = f(r[it]) if it is not None and it < len(r) else None
        if t is None:
            continue
        g = out.setdefault(rng, {}).setdefault(kclass(r[ik] if ik is not None and ik < len(r) else ""), {"time": 0.0, "dram_w": 0.0, "sm_w": 0.0, "kernels": 0})
        g["time"] += t
        g["kernels"] += 1
        g["dram_w"] += t * ((f(r[idr]) if idr is not None and idr < len(r) else None) or 0)
        g["sm_w"] += t * ((f(r[ism]) if ism is not None and ism < len(r) else None) or 0)
    for rng, gs in out.items():
        tot = sum(g["time"] for g in gs.values()) or 1
        for g in gs.values():
            g["time_share"] = g["time"] / tot
            g["dram_pct"] = g["dram_w"] / g["time"] if g["time"] else None
            g["sm_pct"] = g["sm_w"] / g["time"] if g["time"] else None
    return out


def nsys_summary(path):
    rows = list(csv.DictReader(open(path, errors="replace")))
    top = sorted(rows, key=lambda r: -float(r.get("Time (%)") or 0))[:8]
    by = {}
    for r in rows:
        by[kclass(r.get("Name", ""))] = by.get(kclass(r.get("Name", "")), 0) + float(r.get("Time (%)") or 0)
    return {"top": [{"name": r.get("Name", "")[:120], "time_pct": float(r.get("Time (%)") or 0)} for r in top], "by_class_pct": by}


prof = {"ncu": {}, "nsys": {}}
for p in sorted(glob.glob(f"{D}/s5c/profiles/ncu_*_raw.csv")):
    prof["ncu"][os.path.basename(p)[4:-8]] = ncu_summary(p)
for p in sorted(glob.glob(f"{D}/s5c/profiles/nsys_*_cuda_gpu_kern_sum*.csv")):   # nsys appends "_nvtx=<range>" when filtered
    prof["nsys"][os.path.basename(p)[5:].split("_cuda_gpu_kern_sum")[0]] = nsys_summary(p)
S["prof"] = prof
L += ["## Profiling", ""]
if not prof["ncu"] and not prof["nsys"]:
    L += ["Not captured (no usable ncu / nsys in this run).", ""]
rows = [[u, rng, k, f"{g['time_share']:.2f}", f"{g['dram_pct']:.0f}" if g["dram_pct"] is not None else "-",
         f"{g['sm_pct']:.0f}" if g["sm_pct"] is not None else "-", g["kernels"]]
        for u, rs in prof["ncu"].items() for rng, gs in rs.items() for k, g in sorted(gs.items(), key=lambda x: -x[1]["time"])]
if rows:
    L += ["Nsight Compute: time share, time-weighted DRAM and SM throughput (% of peak) per kernel class and NVTX range", ""]
    table(["unit", "range", "class", "time share", "DRAM %", "SM %", "kernels"], rows)
for u, s in prof["nsys"].items():
    L += [f"Nsight Systems {u}: by class " + ", ".join(f"{k} {v:.1f}%" for k, v in sorted(s["by_class_pct"].items(), key=lambda x: -x[1])), ""]


# ---------------- predictions ----------------
def lookup(path):
    cur = S
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur if num(cur) is not None else None


preds = json.load(open(PRED)) if PRED and os.path.exists(PRED) else []
S["predictions"] = []
for p in preds:
    m = lookup(p["metric"])
    if m is None:
        verdict = "no data"
    elif p["op"] == "<=":
        verdict = "held" if m <= p["value"] else "missed"
    elif p["op"] == ">=":
        verdict = "held" if m >= p["value"] else "missed"
    else:
        verdict = "held" if abs(m - p["value"]) <= p.get("tol", 0) else "missed"
    S["predictions"].append(dict(p, measured=m, verdict=verdict))
L += ["## Predictions (pre-registered) vs measured", ""]
table(["id", "experiment", "prediction", "measured", "verdict"],
      [[p["id"], p["experiment"], f"{p['metric']} {p['op']} {p['value']}" + (f" ± {p['tol']}" if p.get("tol") else ""),
        f"{p['measured']:.3f}" if p["measured"] is not None else "-", p["verdict"]] for p in S["predictions"]])

with open(f"{D}/summary_eval2.md", "w") as f:
    f.write("\n".join(L) + "\n")
with open(f"{D}/summary_eval2.json", "w") as f:
    json.dump(S, f, indent=1)
print(f"wrote {D}/summary_eval2.md and summary_eval2.json")
