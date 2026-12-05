# Eval 3 second session: measured oracle over the full lossless grid, prefill power sweep, eco mode, closed-loop correction.
#   python3 analyze_eval3b.py <session-2 dir> <session-1 dir>   -> <session-2 dir>/summary_eval3b.md, summary_eval3b.json
# Session-1 cells (3 repeats, paired per repeat) are taken from <session-1 dir>/summary_eval3.json (run analyze_eval3.py first).
# Grid cells (1 repeat) are paired with the mean of the two stock units of session 2. Lower ratios are better.
import glob, json, math, os, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from policy import sim as Sim, select as S   # noqa: E402
from analyze_eval3 import mci, fmt, ph, div, outcome   # noqa: E402

D2 = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results", "rtxpro6000_g4_eval3b")
D1 = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "results", "rtxpro6000_g4_eval3")
DOCS = os.path.join(HERE, "..", "docs", "eval3")
PLAN1, PLAN2 = (json.load(open(os.path.join(DOCS, f))) for f in ("gpu_plan.json", "gpu_plan2.json"))
CELLS = [("edit", 1), ("edit", 16), ("chat", 1), ("chat", 16), ("long", 16), ("repo_qa", 1), ("repo_qa", 16)]
STOCK = "none/fp16/Triton/default"
CFGS = [S.fmt(c) for c in Sim.lossless_cfgs()]
TARGET = 1.2
un = lambda cs: cs.replace("/", "_")
L, OUT = [], {}


def raws(stage):
    out = {}
    for p in sorted(glob.glob(f"{D2}/s{stage}/raw/*.json")):
        r = json.load(open(p))
        if r.get("ok"):
            out[os.path.basename(p)[:-5]] = r
    return out


def table(header, rows):
    L.append("| " + " | ".join(header) + " |")
    L.append("|" + "---|" * len(header))
    L.extend("| " + " | ".join(str(x) for x in r) + " |" for r in rows)
    L.append("")


def f3(x, d=3):
    return "-" if x is None else f"{x:.{d}f}"


def spearman(xs, ys):
    def rank(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for k, i in enumerate(o):
            r[i] = k
        return r
    if len(xs) < 3:
        return None
    rx, ry = rank(xs), rank(ys)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else None


S1 = json.load(open(f"{D1}/summary_eval3.json"))["cells"]
L += ["# Eval 3, second session: measured oracle, prefill power, eco mode, closed loop", "",
      "Plan frozen before the session (`docs/eval3/gpu_plan2.json`); the model was not refitted on session-1 results. "
      "Ratios are against stock vLLM (no speculation, 16-bit KV, Triton, default clock); lower is better.", ""]

# ======================= grid: the full lossless space =======================
G = raws("6g")
stocks = [G.get("g_" + un(STOCK)), G.get("g_" + un(STOCK) + "_2")]
stocks = [s for s in stocks if s]
full, drift_rows = {}, []
for t, B in CELLS:
    so = [outcome(s, t, B) for s in stocks]
    so = [o for o in so if o.get("J")]
    if not so:
        continue
    J0, s0 = statistics.mean(o["J"] for o in so), statistics.mean(o["s"] for o in so)
    lats = [o["lat"] for o in so if o.get("lat")]
    lat0 = statistics.mean(lats) if lats else None
    if len(so) == 2:
        drift_rows.append([t, B, f3(so[1]["J"] / so[0]["J"])])
    for cs in CFGS:
        if cs == STOCK:
            full[(t, B, cs)] = {"J": 1.0, "lat": 1.0, "src": "stock"}
            continue
        s1 = S1.get(f"{t}|{B}|{cs}")
        if s1 and s1.get("J_ratio"):
            full[(t, B, cs)] = {"J": s1["J_ratio"]["mean"], "lat": (s1.get("latency_ratio") or {}).get("mean"), "src": "session 1 (3 rep.)",
                                "accept": (s1.get("accept") or {}).get("mean")}
            continue
        g = G.get("g_" + un(cs))
        o = outcome(g, t, B) if g else {}
        if o.get("J"):
            full[(t, B, cs)] = {"J": o["J"] / J0, "lat": div(o.get("lat"), lat0), "src": "grid (1 rep.)", "accept": o.get("accept")}
OUT["grid"] = {f"{t}|{B}|{cs}": v for (t, B, cs), v in full.items()}
if drift_rows:
    L += ["## Grid: stock at the start vs the end of the grid (drift check)", ""]
    table(["type", "batch", "stock end / stock start (energy)"], drift_rows)

pol = {}   # (t, B) -> the policy's lossless GPU-mode pick (session 1)
for e in PLAN1["systems"]:
    if e["P_host"] == 0.0:
        for t, cs in e["choices"]["policy"].items():
            pol[(t, Sim.batch_of(t, e["B"]))] = cs
preds = dict(PLAN1["predictions"], **PLAN2["predictions"])

L += ["## Measured oracle: every lossless lever combination, per request type and batch", "",
      f"Oracle = lowest measured energy among the 30 lossless combinations with latency within {TARGET}x stock. "
      "Rank correlation = Spearman correlation between the model's predicted and the measured energy across all measured combinations "
      "(1 = the model orders them perfectly).", ""]
rows, regrets, oracle = [], {}, {}
for t, B in CELLS:
    cands = [(v["J"], cs) for (tt, BB, cs), v in full.items() if (tt, BB) == (t, B) and (v["lat"] is None or v["lat"] <= TARGET)]
    if not cands:
        continue
    oj, ocs = min(cands)
    oracle[(t, B)] = (oj, ocs)
    pcs = pol.get((t, B))
    pj = full.get((t, B, pcs), {}).get("J")
    reg = pj / oj - 1 if pj else None
    regrets[(t, B)] = reg
    xs, ys = [], []
    for (tt, BB, cs), v in full.items():
        p = preds.get(f"{t}|{B}|{cs}")
        if (tt, BB) == (t, B) and p:
            xs.append(p["J_ratio"])
            ys.append(v["J"])
    rho = spearman(xs, ys)
    n_meas = sum(1 for k in full if k[:2] == (t, B))
    rows.append([t, B, n_meas, pcs, f3(pj), ocs, f3(oj), "-" if reg is None else f"{100 * reg:+.1f}%", f3(rho, 2)])
table(["type", "batch", "measured", "policy pick", "its energy", "measured oracle", "its energy", "policy regret", "rank corr."], rows)
OUT["oracle"] = {f"{t}|{B}": {"cfg": c, "J": j, "policy_regret": regrets.get((t, B))} for (t, B), (j, c) in oracle.items()}

# out-of-sample prediction error on the grid cells (never measured before the plan was frozen)
errs = []
for (t, B, cs), v in full.items():
    p = preds.get(f"{t}|{B}|{cs}")
    if v["src"].startswith("grid") and p:
        errs.append(abs(p["J_ratio"] / v["J"] - 1))
if errs:
    e = sorted(errs)
    OUT["grid_prediction_error"] = {"median_abs": e[len(e) // 2], "p90_abs": e[int(0.9 * (len(e) - 1))], "n": len(e)}
    L += [f"Model error on the {len(e)} grid cells (all out of sample): median |error| {100 * e[len(e) // 2]:.1f}%, "
          f"90th percentile {100 * e[int(0.9 * (len(e) - 1))]:.1f}%.", ""]

# mix level: policy vs measured oracle vs the true best single setting (all 30 candidates, every type within target)
L += ["## Mix level against the full space", "",
      "Policy = its frozen session-1 choices with session-1 measurements. Best fixed = the single lever combination with the lowest "
      "measured mix energy among those within the latency target on every type. Oracle = per-type measured oracle.", ""]
rows = []
for mname, mix in Sim.MIXES.items():
    for B in (1, 16):
        cell = lambda t: (t, Sim.batch_of(t, B))
        try:
            p = sum(w * full[cell(t) + (pol[cell(t)],)]["J"] for t, w in mix.items())
            o = sum(w * oracle[cell(t)][0] for t, w in mix.items())
        except KeyError:
            continue
        best = None
        for cs in CFGS:
            vals = [full.get(cell(t) + (cs,)) for t in mix]
            if all(v and (v["lat"] is None or v["lat"] <= TARGET) for v in vals):
                r = sum(w * v["J"] for (t, w), v in zip(mix.items(), vals))
                if best is None or r < best[0]:
                    best = (r, cs)
        rows.append([mname, B, f3(best[0]) + f" ({best[1]})" if best else "-", f3(p), f3(o),
                     f"{100 * (p / best[0] - 1):+.1f}%" if best else "-", f"{100 * (p / o - 1):+.1f}%"])
        OUT.setdefault("mix", []).append({"mix": mname, "B": B, "policy": p, "oracle": o, "best_fixed": best})
table(["mix", "batch", "true best fixed", "policy", "measured oracle", "policy vs best fixed", "policy vs oracle"], rows)

# ======================= prefill power sweep =======================
P = raws("6s")
if P:
    L += ["## Prefill power sweep (fresh prompts, no cache hits; mean of 2 repeats)", "",
          "Energy and time per prompt token relative to Triton at the default clock in the same repeat.", ""]
    rows = []
    for B, Ln in [(1, 2048), (1, 8192), (1, 16000), (1, 32000), (8, 2048), (8, 8192)]:
        pn = f"prefill_b{B}_{Ln // 1000}k"
        for be in ("Triton", "FI"):
            for clk in ("default", "1800", "1545"):
                Jr, Tr, W, MHz, Jabs = [], [], [], [], []
                for r in (1, 2):
                    a, base = ph(P.get(f"r{r}_{be}_{clk}"), pn), ph(P.get(f"r{r}_Triton_default"), pn)
                    ja, jb = div(a.get("energy_J"), a.get("prompt_tokens")), div(base.get("energy_J"), base.get("prompt_tokens"))
                    ta, tb = div(a.get("dur"), a.get("prompt_tokens")), div(base.get("dur"), base.get("prompt_tokens"))
                    if ja and jb:
                        Jr.append(ja / jb)
                        Tr.append(ta / tb)
                        Jabs.append(1000 * ja)
                        W.append(a.get("steady_W"))
                        MHz.append(a.get("sm_MHz"))
                if Jr:
                    m = lambda xs: statistics.mean(x for x in xs if x is not None) if any(x is not None for x in xs) else None
                    rows.append([B, Ln, be, clk, f3(m(Jabs), 2), f3(m(Jr)), f3(m(Tr)), f3(m(W), 0), f3(m(MHz), 0)])
                    OUT.setdefault("prefill", []).append({"B": B, "L": Ln, "backend": be, "clock": clk, "mJ_per_token": m(Jabs),
                                                          "J_ratio": m(Jr), "time_ratio": m(Tr), "W": m(W), "MHz": m(MHz)})
    table(["batch", "prompt", "kernel", "clock", "mJ/token", "energy vs Triton default", "time vs Triton default", "power W", "SM MHz"], rows)

# ======================= eco mode =======================
Eo = raws("6e")
if Eo:
    L += ["## Eco mode: FP8 KV where the bytes model says it pays (3 repeats, paired with stock)", ""]
    rows, eco_cell = [], {}
    for cs, tb in sorted(PLAN2["eco"].items()):
        for t, B in tb:
            per = []
            for r in (1, 2, 3):
                o, s = outcome(Eo.get(f"r{r}_{un(cs)}"), t, B), outcome(Eo.get(f"r{r}_{un(STOCK)}"), t, B)
                if o.get("J") and s.get("J"):
                    per.append((o["J"] / s["J"], div(o.get("lat"), s.get("lat")), o.get("accept")))
            if per:
                jr = mci([x[0] for x in per])
                eco_cell[(t, B, cs)] = jr["mean"]
                twin = cs.replace("/fp8/", "/fp16/")
                rows.append([t, B, cs, fmt(jr), fmt(mci([x[1] for x in per]), 2), fmt(mci([x[2] for x in per]), 2),
                             f"{preds.get(f'{t}|{B}|{cs}', {}).get('J_ratio', float('nan')):.3f}"])
    table(["type", "batch", "levers", "energy vs stock", "latency vs stock", "acceptance", "predicted"], rows)
    rows = []
    for (t, B, cs), j in sorted(eco_cell.items()):
        if "/fp8/" in cs and (t, B, cs.replace("/fp8/", "/fp16/")) in eco_cell:
            tw = eco_cell[(t, B, cs.replace("/fp8/", "/fp16/"))]
            rows.append([t, B, cs, f3(j / tw), f"{100 * (j / tw - 1):+.1f}%"])
    if rows:
        L += ["FP8 against its 16-bit twin (same speculation, kernel and clock):", ""]
        table(["type", "batch", "levers", "FP8 / FP16 energy", "change"], rows)
    rows = []
    for e in PLAN2["eco_systems"]:
        mix, B, ch = Sim.MIXES[e["mix"]], e["B"], e["choices"]["policy_eco"]
        tot, lossless = 0.0, 0.0
        ok = True
        for t, w in mix.items():
            c = (t, Sim.batch_of(t, B))
            v = eco_cell.get(c + (ch[t],)) if "/fp8/" in ch[t] else full.get(c + (ch[t],), {}).get("J")
            lv = full.get(c + (pol.get(c),), {}).get("J")
            if v is None or lv is None:
                ok = False
                break
            tot += w * v
            lossless += w * lv
        if ok:
            rows.append([e["mix"], B, f3(lossless), f3(tot), f"{100 * (tot / lossless - 1):+.1f}%"])
    if rows:
        L += ["Mix level, eco policy vs lossless policy (FP8 cells from this session, the rest from session 1):", ""]
        table(["mix", "batch", "lossless policy", "eco policy", "change"], rows)
    q = {kv: Eo.get(f"ppl_FI_{kv}") for kv in ("fp16kv", "fp8kv")}
    if all(q.values()):
        rows = []
        for name in ("ppl_wikitext2", "ppl_long_8192", "ppl_long_16000"):
            a, b = ph(q["fp16kv"], name), ph(q["fp8kv"], name)
            rows.append([name, f3(a.get("ppl"), 4), f3(b.get("ppl"), 4), "-" if div(b.get("ppl"), a.get("ppl")) is None else f"{100 * (b['ppl'] / a['ppl'] - 1):+.2f}%",
                         f3(a.get("ppl_tail"), 4), f3(b.get("ppl_tail"), 4)])
        L += ["Quality: perplexity with FlashInfer, 16-bit vs FP8 KV (chunked prefill, so later chunks read the FP8 cache):", ""]
        table(["text", "FP16 ppl", "FP8 ppl", "change", "FP16 last-1024 ppl", "FP8 last-1024 ppl"], rows)

# ======================= closed loop =======================
logp = f"{D2}/s6c/controller_log.json"
if os.path.exists(logp):
    CL = json.load(open(logp))
    C6 = raws("6c")
    st = next((r for k, r in C6.items() if k.startswith("static_")), None)
    L += ["## Closed loop on the GPU: the acceptance tracker under drifting traffic", "",
          "Windows of 16 requests labelled \"edit\". Windows 5-10 drift (answers no longer copy the prompt). One engine per window; "
          "the tracker reads vLLM's accepted/drafted counters after each window. \"Static\" = the policy's first choice serving "
          "the same drifted windows without correction.", ""]
    rows, ctl_drift, st_drift = [], 0.0, 0.0
    for row in CL:
        w = row["window"]
        r = next((v for k, v in C6.items() if k.startswith(f"w{w:02d}_") and "_probe_" not in k), None)
        p = ph(r, "window")
        J = (row.get("energy_J") or 0) + (row.get("probe_energy_J") or 0)
        n = (row.get("requests") or 0)
        sp = ph(st, f"window_{w:02d}") if st else {}
        sj = div(sp.get("energy_J"), sp.get("requests"))
        if row["traffic"] == "drift" and sj:
            ctl_drift += J
            st_drift += sp["energy_J"]
        rows.append([w, row["traffic"], row["choice"], f3(row.get("accept"), 2), f3(row["est_accept"].get("ngram8"), 2),
                     f3(div(J, n), 1), f3(sj, 1), (row.get("probe") or "") and f"probe {f3(row.get('probe_accept'), 2)}"])
    table(["window", "traffic", "policy choice", "measured acceptance", "est. ngram8 acceptance", "J/request (incl. probe)",
           "static J/request", "re-probe"], rows)
    first_off = next((r["window"] for r in CL if r["traffic"] == "drift" and not r["choice"].startswith("ngram")), None)
    back = next((r["window"] for r in CL if r["window"] > 10 and r["choice"].startswith("ngram")), None)
    OUT["closed_loop"] = {"left_prompt_lookup_at_window": first_off, "returned_at_window": back,
                          "drift_energy_controller_J": ctl_drift, "drift_energy_static_J": st_drift}
    L += [f"Left prompt lookup at window {first_off} (drift starts at window 5); back on prompt lookup at window {back}. "
          + (f"Drift windows: controller {ctl_drift:.0f} J vs static {st_drift:.0f} J ({100 * (ctl_drift / st_drift - 1):+.1f}%), "
             "probes included, engine switches excluded." if st_drift else ""), ""]

open(f"{D2}/summary_eval3b.md", "w").write("\n".join(L))
json.dump(OUT, open(f"{D2}/summary_eval3b.json", "w"), indent=1, default=str)
print("\n".join(L))
