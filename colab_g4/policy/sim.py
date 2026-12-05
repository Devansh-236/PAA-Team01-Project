# Stock vs best fixed vs policy vs per-type oracle on traffic mixes (design §7), from measured data.
#
# Honesty rules:
#   * The policy chooses from the MODEL (priors only). Every system's outcome is SCORED on measured cells.
#   * A combination never measured for that type and batch is scored "anchored": the nearest measured cell (fewest levers
#     changed) times the model's ratio for the levers that differ. Only that part is modelled, and the share of energy scored
#     this way is reported for every system.
#   * Mix weights are shares of stock energy per request type (as in docs/eval2/a8_headroom.json).
#
#   python3 -m policy.sim [--out ../docs/eval3]
import argparse, json, os
from . import measured as M
from . import model as Mo
from . import select as S

MIXES = {
    "M1 edit-heavy": {"edit": 0.70, "chat": 0.10, "long": 0.10, "repo_qa": 0.10},
    "M2 coding assistant": {"edit": 0.50, "chat": 0.15, "long": 0.20, "repo_qa": 0.15},
    "M3 even": {"edit": 0.25, "chat": 0.25, "long": 0.25, "repo_qa": 0.25},
    "M4 long-context-heavy": {"edit": 0.15, "chat": 0.15, "long": 0.45, "repo_qa": 0.25},
}
LOADS = {"low (batch 1)": 1, "high (batch 16)": 16}


def batch_of(rtype, B):
    return Mo.TYPES[rtype].get("batch", B)


def _anchor(cells, rtype, B, cfg):
    """Nearest measured cell: same speculation first, then fewest other levers changed."""
    byB = cells.get(rtype, {}).get(B, {})
    if not byB:
        return None, None
    spec, kv, backend, clock = cfg
    best = None
    for k, cell in byB.items():
        s2, kv2, b2, clk2 = M.parse_key(k)
        if cell.get("J_ratio") is None or cell.get("speed_ratio") is None:
            continue
        d = (0 if s2 == spec else 10) + (kv2 != kv) * 2 + (b2 != backend) * 2 + (clk2 != clock) * 1
        if M.spec_k(s2)[0] == M.spec_k(spec)[0] and s2 != spec:
            d -= 5   # same family, other k: closer than another family
        if best is None or d < best[0]:
            best = (d, (s2, kv2, b2, clk2), cell)
    return best[1], best[2]


def realized(c, data, rtype, B, cfg, P_host=0.0):
    """Scored outcome of serving this type with cfg: per-request J (GPU [+ host]) and seconds, and how it was scored."""
    cells = data["cells"]
    Bt = batch_of(rtype, B)
    acc = Mo.accept_prior(c, rtype, cfg[0]) if cfg[0] != "none" else None
    p = Mo.request(c, rtype, cfg, Bt, accept=acc, P_host=0.0)
    meas = M.lookup(cells, rtype, Bt, M.key(*cfg))
    if meas and meas.get("J_ratio") is not None and meas.get("speed_ratio") is not None:
        rJ, rS, how = meas["J_ratio"], meas["speed_ratio"], "measured"
    else:
        acfg, acell = _anchor(cells, rtype, Bt, cfg)
        if acell is None:
            rJ, rS, how = p["J_ratio_decode"], p["speed_ratio_decode"], "modelled"
        else:
            aacc = acell.get("accept") if acfg[0] != "none" else None
            if acfg[0] != "none" and aacc is None:
                aacc = Mo.accept_prior(c, rtype, acfg[0])
            ja, sa, _ = Mo.decode_ratio(c, acfg, Bt, Mo.TYPES[rtype]["ctx"], aacc)
            jc, sc, _ = Mo.decode_ratio(c, cfg, Bt, Mo.TYPES[rtype]["ctx"], acc if acfg[0] != cfg[0] else aacc)
            rJ, rS, how = acell["J_ratio"] * jc / ja, acell["speed_ratio"] * sc / sa, "anchored on " + S.fmt(acfg)
    # rebuild the per-request numbers with the scored decode ratios
    dec_J = p["decode_J"] / p["J_ratio_decode"] * rJ
    dec_s = (p["s"] - _pre_s(c, rtype, cfg)) * p["speed_ratio_decode"] / rS
    pre_J, pre_s = Mo.prefill(c, Mo.TYPES[rtype]["L_in"], cfg[1], cfg[3], cfg[0])
    host = P_host * (dec_s / Bt + pre_s)
    return {"J": dec_J + pre_J + host, "J_gpu": dec_J + pre_J, "s": dec_s + pre_s, "decode_J_ratio": rJ, "decode_speed": rS,
            "how": how, "prefill_share": pre_J / (dec_J + pre_J) if dec_J + pre_J else 0.0}


def _pre_s(c, rtype, cfg):
    return Mo.prefill(c, Mo.TYPES[rtype]["L_in"], cfg[1], cfg[3], cfg[0])[1]


def lossless_cfgs():
    return [cfg for cfg in S.space() if cfg[1] == "fp16"]


def evaluate(c, data, mix, B, mode="lossless", target=1.2, P_host=0.0):
    types = list(mix)
    stock = {t: realized(c, data, t, B, S.stock_cfg(), P_host) for t in types}
    pool = lossless_cfgs() if mode == "lossless" else S.space()

    def score(choice):   # choice {type: cfg} -> mix energy ratio vs stock, worst latency ratio, measured share
        r, lat, meas = 0.0, 0.0, 0.0
        per = {}
        for t in types:
            o = realized(c, data, t, B, choice[t], P_host)
            rr = o["J"] / stock[t]["J"]
            r += mix[t] * rr
            lat = max(lat, o["s"] / stock[t]["s"])
            meas += mix[t] * rr * (o["how"] == "measured")
            per[t] = {"cfg": S.fmt(choice[t]), "ratio": rr, "latency": o["s"] / stock[t]["s"], "how": o["how"],
                      "prefill_share": o["prefill_share"]}
        return r, lat, (meas / r if r else 0.0), per

    # best single fixed setting, chosen in hindsight on the scored outcomes, meeting the latency target for every type
    best_fixed = None
    for cfg in pool:
        choice = {t: cfg for t in types}
        r, lat, ms, per = score(choice)
        if lat <= target + 1e-9 and (best_fixed is None or r < best_fixed[0]):
            best_fixed = (r, lat, ms, per, cfg)
    # per-type oracle: best scored outcome per type (hindsight), meeting the latency target
    ochoice = {}
    for t in types:
        opts = []
        for cfg in pool:
            why = S.rules(c, t, cfg, batch_of(t, B), 0.99, mode)
            if why and why.startswith("rule 2"):   # the oracle obeys the quality rule (lossless / FP8 only where it pays), nothing else
                continue
            o = realized(c, data, t, B, cfg, P_host)
            if o["s"] / stock[t]["s"] <= target + 1e-9:
                opts.append((o["J"], cfg))
        ochoice[t] = min(opts)[1]
    # the policy: model-only choice per type
    pchoice, decisions = {}, {}
    for t in types:
        d = S.choose(c, t, batch_of(t, B), mode=mode, target=target, P_host=P_host, explain=True)
        pchoice[t] = d["cfg"]
        decisions[t] = d
    out = {"stock": {"ratio": 1.0, "latency": 1.0}}
    for name, choice in (("oracle", ochoice), ("policy", pchoice)):
        r, lat, ms, per = score(choice)
        out[name] = {"ratio": r, "latency": lat, "measured_share": ms, "per_type": per}
    out["best_fixed"] = {"ratio": best_fixed[0], "latency": best_fixed[1], "measured_share": best_fixed[2], "per_type": best_fixed[3],
                         "cfg": S.fmt(best_fixed[4])}
    for t in types:   # prediction error of the policy's own forecast against the scored outcome
        out["policy"]["per_type"][t]["predicted"] = decisions[t]["pred_ratio_vs_stock"]
        out["policy"]["per_type"][t]["runners_up"] = decisions[t]["runners_up"]
    out["gain_vs_best_fixed"] = 1 - out["policy"]["ratio"] / out["best_fixed"]["ratio"]
    out["gap_to_oracle"] = out["policy"]["ratio"] / out["oracle"]["ratio"] - 1
    return out


def validate(c, data):
    """Model vs every measured cell. 'out of sample' = cells whose numbers were not used to fit any constant:
    chat (step costs come from edits; only chat's acceptance is used), and long-context FP8 combinations."""
    rows = []
    for t, byB in data["cells"].items():
        for B, cs in byB.items():
            for k, cell in cs.items():
                cfg = M.parse_key(k)
                if cfg[0] == "none" and cfg[1] == "fp16" and cfg[3] is None:
                    continue
                if cell.get("J_ratio") is None:
                    continue
                acc = cell.get("accept")
                if cfg[1] == "fp8" and acc is not None:
                    acc = acc / c["fp8_accept_factor"]   # decode_ratio applies the factor itself; feed the 16-bit acceptance
                if cfg[0] != "none" and acc is None:
                    acc = Mo.accept_prior(c, t, cfg[0])
                J, Sp, _ = Mo.decode_ratio(c, cfg, B, Mo.TYPES[t]["ctx"], acc)
                base = 1.0
                if t == "long" and cfg[2] == M.FLASHINFER:
                    base = (cs.get(M.key("none", "fp16", M.FLASHINFER)) or {"J_ratio": 1.0})["J_ratio"]
                oos = t == "chat" or (t == "long" and cfg[1] == "fp8" and cfg[0] != "none")
                rows.append({"type": t, "batch": B, "cfg": S.fmt(cfg), "measured": cell["J_ratio"], "predicted": J * base,
                             "err": J * base / cell["J_ratio"] - 1, "out_of_sample": oos, "source": cell["source"]})
    summ = {}
    for oos in (False, True):
        e = [abs(r["err"]) for r in rows if r["out_of_sample"] == oos]
        summ["out_of_sample" if oos else "in_sample"] = {"n": len(e), "median_abs_err": sorted(e)[len(e) // 2] if e else None,
                                                          "max_abs_err": max(e) if e else None}
    return rows, summ


def drift_demo(c, windows=12, true_accept_k8=0.10, B=1):
    """Synthetic: a request type that looks like an edit (prompt-lookup prior 0.42 at k = 8) but copies far less (diff-style
    output; true k = 8 acceptance 0.10, the same per-token acceptance at other k). The draft model's acceptance is unchanged.
    Shows how many windows the online correction needs to leave prompt lookup."""
    tr = S.AcceptanceTracker(c)
    log = []
    for w in range(windows):
        d = S.choose(c, "edit", B, tracker=tr)
        spec = d["cfg"][0]
        fam, k = M.spec_k(spec)
        if fam == "ngram":
            drafted = 1000 * k
            tr.update("edit", spec, Mo.accept_at(8, true_accept_k8, k) * drafted, drafted)
        elif tr.due_for_probe("edit", "ngram8", now=w * 10.0):   # a disabled method is re-measured with a few requests
            tr.update("edit", "ngram8", true_accept_k8 * 400, 400)
        log.append({"window": w, "choice": d["cfg_str"], "est_accept_ngram8": round(tr.get("edit", "ngram8"), 3),
                    "pred_ratio": round(d["pred_ratio_vs_stock"], 3)})
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(M.ROOT, "docs", "eval3"))
    a = ap.parse_args()
    data = M.load()
    c = Mo.fit(data)
    os.makedirs(a.out, exist_ok=True)
    json.dump(c, open(os.path.join(a.out, "policy_constants.json"), "w"), indent=1, default=str)
    res = {"grid": [], "validation": None, "drift": None}
    for mname, mix in MIXES.items():
        for lname, B in LOADS.items():
            for mode in ("lossless", "eco"):
                for target in (1.0, 1.2):
                    for P_host in (0.0, 100.0, 300.0):
                        if (mode == "eco" or target == 1.0) and P_host != 0.0:
                            continue
                        r = evaluate(c, data, mix, B, mode, target, P_host)
                        res["grid"].append({"mix": mname, "load": lname, "mode": mode, "target": target, "P_host": P_host, **r})
    rows, summ = validate(c, data)
    res["validation"] = {"rows": rows, "summary": summ}
    res["drift"] = drift_demo(c)
    json.dump(res, open(os.path.join(a.out, "sim_results.json"), "w"), indent=1, default=str)
    open(os.path.join(a.out, "sim_results.md"), "w").write(report(res))
    print(report(res))


def report(res):
    L = ["# Eval 3 policy: simulated evaluation on measured Eval 1 / Eval 2 data", "",
         "Generated by `python3 -m policy.sim` (run from `colab_g4/`). The policy chooses from the model; every outcome is scored "
         "on measured cells, or anchored on the nearest measured cell where a combination was never measured "
         "(\"measured share\" = share of the system's energy scored on measured cells alone). Ratios are GPU energy per request "
         "against stock vLLM (no speculation, 16-bit KV, default clock), weighted by each type's share of stock energy.", "",
         "## Headline: lossless mode, latency target 1.2x stock, GPU energy", "",
         "| mix | load | stock | best fixed (setting) | policy | oracle | policy vs best fixed | gap to oracle | policy worst latency vs stock | policy measured share |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for g in res["grid"]:
        if g["mode"] == "lossless" and g["target"] == 1.2 and g["P_host"] == 0.0:
            L.append(f"| {g['mix']} | {g['load']} | 1.00 | {g['best_fixed']['ratio']:.3f} ({g['best_fixed']['cfg']}) | "
                     f"**{g['policy']['ratio']:.3f}** | {g['oracle']['ratio']:.3f} | {-g['gain_vs_best_fixed']:+.1%} | "
                     f"{g['gap_to_oracle']:+.1%} | {g['policy']['latency']:.2f}{' (over target)' if g['policy']['latency'] > g['target'] + 1e-9 else ''} | "
                     f"{g['policy']['measured_share']:.0%} |")
    L += ["", "## What the policy chose per request type (lossless, target 1.2x, M2, both loads)", "",
          "| load | type | choice | predicted ratio | scored ratio | scored how | latency vs stock | prefill share of energy |",
          "|---|---|---|---|---|---|---|---|"]
    for g in res["grid"]:
        if g["mix"].startswith("M2") and g["mode"] == "lossless" and g["target"] == 1.2 and g["P_host"] == 0.0:
            for t, p in g["policy"]["per_type"].items():
                L.append(f"| {g['load']} | {t} | {p['cfg']} | {p['predicted']:.3f} | {p['ratio']:.3f} | {p['how']} | "
                         f"{p['latency']:.2f} | {p['prefill_share']:.0%} |")
    L += ["", "## Sensitivity: eco mode (FP8 allowed by rule 2), stricter latency target, whole-system energy", "",
          "| mix | load | variant | best fixed | policy | oracle | policy vs best fixed | policy choices |", "|---|---|---|---|---|---|---|---|"]
    for g in res["grid"]:
        if g["mode"] == "lossless" and g["target"] == 1.2 and g["P_host"] == 0.0:
            continue
        v = f"{g['mode']}, target {g['target']}x" + (f", host {g['P_host']:.0f} W" if g["P_host"] else "")
        ch = "; ".join(f"{t}: {p['cfg']}" for t, p in g["policy"]["per_type"].items())
        L.append(f"| {g['mix']} | {g['load']} | {v} | {g['best_fixed']['ratio']:.3f} | {g['policy']['ratio']:.3f} | "
                 f"{g['oracle']['ratio']:.3f} | {-g['gain_vs_best_fixed']:+.1%} | {ch} |")
    v = res["validation"]
    L += ["", "## Is the model right? Predicted vs measured J/token ratio for every measured cell", "",
          f"In-sample (cells used to fit a constant): n = {v['summary']['in_sample']['n']}, median |error| "
          f"{v['summary']['in_sample']['median_abs_err']:.1%}, max {v['summary']['in_sample']['max_abs_err']:.1%}. "
          f"Out-of-sample (chat; long-context speculation + FP8): n = {v['summary']['out_of_sample']['n']}, median |error| "
          f"{v['summary']['out_of_sample']['median_abs_err']:.1%}, max {v['summary']['out_of_sample']['max_abs_err']:.1%}.", "",
          "| type | batch | setting | measured | predicted | error | out of sample |", "|---|---|---|---|---|---|---|"]
    for r in sorted(v["rows"], key=lambda r: (r["type"], r["batch"], r["cfg"])):
        L.append(f"| {r['type']} | {r['batch']} | {r['cfg']} | {r['measured']:.3f} | {r['predicted']:.3f} | {r['err']:+.1%} | "
                 f"{'yes' if r['out_of_sample'] else ''} |")
    L += ["", "## Online correction (synthetic drift): an 'edit' that copies far less than the prior says", "",
          "True prompt-lookup acceptance 0.10 instead of the edit prior; one window = one counter update.", "",
          "| window | choice | estimated k = 8 acceptance | predicted ratio |", "|---|---|---|---|"]
    for d in res["drift"]:
        L.append(f"| {d['window']} | {d['choice']} | {d['est_accept_ngram8']} | {d['pred_ratio']} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
