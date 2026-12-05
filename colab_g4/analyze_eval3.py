# Eval 3 summary from the synced raw results: measured outcome of every system (stock, best fixed, policy, oracle) on every
# mix and load, using the choices frozen in the plan before the run, and a grade for every pre-registered prediction.
#   python3 analyze_eval3.py <results dir> [plan.json]   -> <dir>/summary_eval3.md, <dir>/summary_eval3.json
# Every ratio is paired with stock (no speculation, 16-bit KV, Triton, default clock) in the same repeat, then averaged
# (mean ± 95% CI across repeats). Mix ratio = sum over request types of (share of stock energy) x (that type's ratio).
import glob, json, math, os, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from policy import sim as Sim   # noqa: E402  (mix weights and type batches; stdlib only)

D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results", "rtxpro6000_g4_eval3")
PLAN = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "docs", "eval3", "gpu_plan.json")
STOCK = "none/fp16/Triton/default"
T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571}
L_OUT_LONG, QA_DECODE = 512, 64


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


def ph(r, name):
    return next((p for p in (r or {}).get("phases", []) if p.get("name") == name), None) or {}


def div(a, b):
    return a / b if isinstance(a, (int, float)) and isinstance(b, (int, float)) and b else None


def acc(p):
    m = (p or {}).get("metrics_delta") or {}
    get = lambda suf: next((v for k, v in m.items() if k.endswith(suf) and isinstance(v, (int, float))), None)
    return div(get("num_accepted_tokens"), get("num_draft_tokens"))


def outcome(r, t, B):
    """One request of type t at batch B in one unit: GPU joules, wall seconds (for host energy) and user latency."""
    if t in ("edit", "chat"):
        p = ph(r, f"{t}_b{B}")
        n = p.get("requests")
        return {"J": div(p.get("energy_J"), n), "s": div(p.get("dur"), n), "lat": p.get("call_s_mean"), "accept": acc(p)}
    if t == "long":
        p = ph(r, f"long_b{B}")
        jt, st = div(p.get("energy_J"), p.get("output_tokens")), div(p.get("dur"), p.get("output_tokens"))
        return {"J": jt and jt * L_OUT_LONG, "s": st and st * L_OUT_LONG, "lat": p.get("tpot_ms"), "accept": acc(p)}
    if t == "repo_qa":
        f, d = ph(r, f"repo_qa_b{B}_prefill"), ph(r, f"repo_qa_b{B}")
        nq = div(f.get("prompt_tokens"), 16000)
        jf, sf = div(f.get("energy_J"), nq), div(f.get("dur"), nq)
        jd, sd = div(d.get("energy_J"), d.get("output_tokens")), div(d.get("dur"), d.get("output_tokens"))
        if None in (jf, sf, jd, sd):
            return {}
        lat = (f.get("call_s_mean") or 0) + (d.get("call_s_mean") or 0) * QA_DECODE / max(1, d.get("decode_len") or QA_DECODE)
        return {"J": jf + QA_DECODE * jd, "s": sf + QA_DECODE * sd, "lat": lat, "accept": acc(d), "prefill_share": jf / (jf + QA_DECODE * jd)}
    raise ValueError(t)


def main():
    plan = json.load(open(PLAN))
    raws = {}
    for p in sorted(glob.glob(f"{D}/s6h/raw/*.json")):
        r = json.load(open(p))
        if r.get("ok"):
            raws[os.path.basename(p)[:-5]] = r
    reps = sorted({k.split("_", 1)[0] for k in raws})
    uname = lambda cs: cs.replace("/", "_")
    # per (type, B, cfg) per repeat: ratio vs stock in the same repeat
    cell = {}
    for cs, tb in plan["units"].items():
        for t, B in tb:
            per = []
            for rp in reps:
                o, s = outcome(raws.get(f"{rp}_{uname(cs)}"), t, B), outcome(raws.get(f"{rp}_{uname(STOCK)}"), t, B)
                if o.get("J") and s.get("J"):
                    per.append({"rep": rp, "J": o["J"] / s["J"], "s": o["s"] / s["s"], "lat": div(o.get("lat"), s.get("lat")),
                                "accept": o.get("accept"), "J_abs": o["J"], "s_abs": o["s"], "J0": s["J"], "s0": s["s"]})
            cell[(t, B, cs)] = per
    L, S = [], {"cells": {}, "systems": [], "predictions": []}
    ver = json.load(open(f"{D}/env/versions.json")) if os.path.exists(f"{D}/env/versions.json") else {}
    sw = json.load(open(f"{D}/s6p/clock_switch.json")) if os.path.exists(f"{D}/s6p/clock_switch.json") else []
    swt = sorted(x["set_s"] for x in sw if isinstance(x.get("set_s"), (int, float)))
    L += ["# Eval 3: the lever-selection policy, measured on RTX PRO 6000 (Colab G4)", "",
          f"Software: {json.dumps(ver)} · repeats: {len(reps)} · units ok: {len(raws)} of {len(plan['units']) * 3}", "",
          f"Plan frozen {plan.get('written')}. Clock switch (nvidia-smi -lgc): median {swt[len(swt) // 2]:.3f} s, max {swt[-1]:.3f} s"
          if swt else "Clock switch: not measured", ""]

    # ---- cells ----
    L += ["## Every measured cell (ratio vs stock, paired per repeat)", "",
          "| type | batch | levers | GPU energy ratio | latency ratio | acceptance | predicted energy | error |", "|---|---|---|---|---|---|---|---|"]
    errs = []
    for (t, B, cs), per in sorted(cell.items()):
        jr, lr = mci([x["J"] for x in per]), mci([x["lat"] for x in per])
        ac = mci([x["accept"] for x in per])
        pr = plan.get("predictions", {}).get(f"{t}|{B}|{cs}", {})
        err = div(pr.get("J_ratio"), jr["mean"]) - 1 if jr and pr.get("J_ratio") else None
        if err is not None and cs != STOCK:
            errs.append(abs(err))
            S["predictions"].append({"type": t, "B": B, "cfg": cs, "pred": pr["J_ratio"], "meas": jr, "err": err})
        S["cells"][f"{t}|{B}|{cs}"] = {"J_ratio": jr, "latency_ratio": lr, "accept": ac, "pred": pr}
        L.append(f"| {t} | {B} | {cs} | {fmt(jr)} | {fmt(lr, 2)} | {fmt(ac, 2)} | {pr.get('J_ratio', float('nan')):.3f} | "
                 f"{'-' if err is None else f'{100 * err:+.1f}%'} |")
    if errs:
        e = sorted(errs)
        S["prediction_error"] = {"median_abs": e[len(e) // 2], "max_abs": e[-1], "n": len(e)}
        L += ["", f"Pre-registered per-cell predictions: median |error| {100 * e[len(e) // 2]:.1f}%, max {100 * e[-1]:.1f}% over {len(e)} cells.", ""]

    # ---- systems ----
    L += ["## Systems on every mix and load (measured, frozen choices)", "",
          "Mix energy ratio vs stock (lower is better). Whole-system rows add a host at the stated power for the wall time "
          "each request holds the server.", "",
          "| mix | load | host W | best fixed | policy | oracle | policy vs best fixed | policy worst latency | simulated policy |",
          "|---|---|---|---|---|---|---|---|---|"]
    claims = {"policy_beats_best_fixed": 0, "policy_within_5pct_of_oracle": 0, "latency_ok": 0, "n": 0}
    for e in plan["systems"]:
        mix, B, P = Sim.MIXES[e["mix"]], e["B"], e["P_host"]
        res = {}
        for sysname, ch in e["choices"].items():
            per_rep, worst = [], []
            for rp in reps:
                tot, ok = 0.0, True
                for t, w in mix.items():
                    x = next((y for y in cell.get((t, Sim.batch_of(t, B), ch[t]), []) if y["rep"] == rp), None)
                    if x is None:
                        ok = False
                        break
                    if P:
                        tot += w * (x["J_abs"] + P * x["s_abs"]) / (x["J0"] + P * x["s0"])
                    else:
                        tot += w * x["J"]
                    if x["lat"] is not None:
                        worst.append(x["lat"])
                if ok:
                    per_rep.append(tot)
            res[sysname] = {"ratio": mci(per_rep), "worst_latency": max(worst) if worst else None, "choices": ch}
        p, b, o = (res[k]["ratio"] for k in ("policy", "best_fixed", "oracle"))
        gain = div(p["mean"], b["mean"]) - 1 if p and b else None
        S["systems"].append({"mix": e["mix"], "B": B, "P_host": P, "systems": res, "sim": e["sim_ratio"], "policy_vs_best_fixed": gain})
        if p and b and o:
            claims["n"] += 1
            claims["policy_beats_best_fixed"] += p["mean"] < b["mean"]
            claims["policy_within_5pct_of_oracle"] += p["mean"] <= 1.05 * o["mean"]
            claims["latency_ok"] += (res["policy"]["worst_latency"] or 0) <= e["target"] + 0.05
        L.append(f"| {e['mix']} | {B} | {P:.0f} | {fmt(b)} | {fmt(p)} | {fmt(o)} | "
                 f"{'-' if gain is None else f'{100 * gain:+.1f}%'} | {res['policy']['worst_latency'] or float('nan'):.2f} | "
                 f"{e['sim_ratio']['policy']:.3f} |")
    S["claims"] = claims
    L += ["", f"Policy below best fixed in {claims['policy_beats_best_fixed']} of {claims['n']} mix × load × mode rows; within 5% of "
              f"the per-type oracle in {claims['policy_within_5pct_of_oracle']}; worst latency within target (+0.05) in {claims['latency_ok']}.", ""]

    # ---- regret: was the policy's pick the measured best among what was measured? ----
    L += ["## Regret per request type (policy pick vs best measured option within the latency target)", "",
          "| type | batch | policy pick | its ratio | best measured | its ratio | regret |", "|---|---|---|---|---|---|---|"]
    seen = set()
    for e in plan["systems"]:
        if e["P_host"]:
            continue
        for t, cs in e["choices"]["policy"].items():
            Bt = Sim.batch_of(t, e["B"])
            if (t, Bt) in seen:
                continue
            seen.add((t, Bt))
            opts = []
            for (tt, BB, c2), per in cell.items():
                if (tt, BB) == (t, Bt) and per:
                    j, l = mci([x["J"] for x in per]), mci([x["lat"] for x in per])
                    if l is None or l["mean"] <= e["target"]:
                        opts.append((j["mean"], c2))
            mine = mci([x["J"] for x in cell.get((t, Bt, cs), [])])
            if opts and mine:
                best = min(opts)
                L.append(f"| {t} | {Bt} | {cs} | {mine['mean']:.3f} | {best[1]} | {best[0]:.3f} | {100 * (mine['mean'] / best[0] - 1):+.1f}% |")
    L.append("")

    # ---- quality ----
    pr_path = f"{D}/s5t/passrate.json"
    if os.path.exists(pr_path):
        units = {k: v for k, v in json.load(open(pr_path)).get("units", {}).items() if k.startswith("s6h/")}
        L += ["## Edit pass rate (CanItEdit, runnable subset)", "", "| unit | phase | pass |", "|---|---|---|"]
        for k, v in sorted(units.items()):
            _, u, phn = k.split("/")
            L.append(f"| {u} | {phn} | {v['pass']}/{v['n']} |")
        L.append("")
        S["passrate"] = units

    open(f"{D}/summary_eval3.md", "w").write("\n".join(L))
    json.dump(S, open(f"{D}/summary_eval3.json", "w"), indent=1, default=str)
    print("\n".join(L[:12]))
    print("wrote", f"{D}/summary_eval3.md")


if __name__ == "__main__":
    main()
