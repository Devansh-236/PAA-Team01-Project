# Freeze the GPU plan before the run (pre-registration): which lever combination every system uses for every request type
# and load, what the policy predicts, and the engine units that measure all of them.
#   python3 -m policy.plan   -> docs/eval3/gpu_plan.json (+ copied next to eval3.py on the VM)
import json, os, time
from . import measured as M
from . import model as Mo
from . import select as S
from . import sim as Sim

VARIANTS = [("lossless", 1.2, 0.0), ("lossless", 1.2, 300.0)]   # headline + whole-system mode (feedback F2)


def build():
    data = M.load()
    c = Mo.fit(data)
    need = {}            # (type, B) -> set of cfg
    systems = []         # every system x mix x load: {type: cfg}
    for mname, mix in Sim.MIXES.items():
        for lname, B in Sim.LOADS.items():
            for mode, target, P in VARIANTS:
                r = Sim.evaluate(c, data, mix, B, mode, target, P)
                entry = {"mix": mname, "load": lname, "B": B, "mode": mode, "target": target, "P_host": P, "choices": {},
                         "sim_ratio": {k: r[k]["ratio"] for k in ("policy", "best_fixed", "oracle")}}
                for sysname in ("policy", "oracle"):
                    entry["choices"][sysname] = {t: p["cfg"] for t, p in r[sysname]["per_type"].items()}
                entry["choices"]["best_fixed"] = {t: r["best_fixed"]["cfg"] for t in mix}
                entry["choices"]["stock"] = {t: S.fmt(S.stock_cfg()) for t in mix}
                entry["policy_predicted"] = {t: p["predicted"] for t, p in r["policy"]["per_type"].items()}
                systems.append(entry)
                for sysname, ch in entry["choices"].items():
                    for t, cs in ch.items():
                        need.setdefault((t, Sim.batch_of(t, B)), set()).add(cs)
    # one engine unit per lever combination, with a phase for every (type, batch) that uses it
    units = {}
    for (t, B), cfgs in need.items():
        for cs in cfgs:
            units.setdefault(cs, []).append([t, B])
    for cs in units:
        units[cs].sort()
    # the policy's per-cell predictions (J/request ratio vs stock), for grading after the run
    preds = {}
    for (t, B), cfgs in need.items():
        st = Mo.request(c, t, S.stock_cfg(), B)
        for cs in cfgs:
            cfg = _parse(cs)
            p = Mo.request(c, t, cfg, B)
            preds[f"{t}|{B}|{cs}"] = {"J_ratio": p["J"] / st["J"], "latency_ratio": p["s"] / st["s"]}
    return {"written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "units": units, "systems": systems, "predictions": preds,
            "note": "Frozen before the Eval 3 GPU run. units: lever combination -> [type, batch] phases it serves. Predictions are "
                    "the model's J/request and latency ratios vs stock for each measured cell."}


def _parse(cs):
    spec, kv, b, clk = cs.split("/")
    return (spec, kv, M.FLASHINFER if b == "FI" else M.TRITON, None if clk == "default" else int(clk))


def main():
    plan = build()
    out = os.path.join(M.ROOT, "docs", "eval3", "gpu_plan.json")
    json.dump(plan, open(out, "w"), indent=1)
    json.dump(plan, open(os.path.join(M.ROOT, "colab_g4", "eval3_plan.json"), "w"), indent=1)
    print(f"{len(plan['units'])} engine units:")
    for cs, ph in sorted(plan["units"].items()):
        print(f"  {cs:28s} {ph}")
    print("wrote", out)


if __name__ == "__main__":
    main()
