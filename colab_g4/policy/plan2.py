# Freeze the second Eval 3 GPU session (written after the first session's results, before this one runs):
#   grid  every lossless lever combination (5 speculation x 2 kernels x 3 clocks = 30) on every (request type, batch) cell
#         that the first session did not measure: a measured oracle and full-space regret. Stock runs all cells, twice.
#   eco   the policy's eco-mode choices (FP8 KV allowed where the bytes model says it pays), each with its FP16 twin and stock,
#         so the eco saving and its cost are measured in the same repeat.
#   pred  the model's predictions for every grid and eco cell (the model is NOT refitted on the first session's results).
#   c     the fitted model constants, pickled for the VM (it has no Eval 1/2 summaries to fit from): policy_c.pkl
#   python3 -m policy.plan2   -> docs/eval3/gpu_plan2.json, colab_g4/eval3_plan2.json, colab_g4/policy_c.pkl
import json, os, pickle, time
from . import measured as M
from . import model as Mo
from . import select as S
from . import sim as Sim
from .plan import _parse

CELLS = [("edit", 1), ("edit", 16), ("chat", 1), ("chat", 16), ("long", 16), ("repo_qa", 1), ("repo_qa", 16)]
STOCK = S.fmt(S.stock_cfg())


def build():
    data = M.load()
    c = Mo.fit(data)
    first = json.load(open(os.path.join(M.ROOT, "docs", "eval3", "gpu_plan.json")))
    done = {(t, B, cs) for cs, tb in first["units"].items() for t, B in tb}
    grid = {}
    for cfg in Sim.lossless_cfgs():
        cs = S.fmt(cfg)
        cells = [[t, B] for t, B in CELLS if cs == STOCK or (t, B, cs) not in done]
        if cells:
            grid[cs] = cells
    # eco: the policy's choices in eco mode, latency target 1.2x, GPU energy, every mix and load
    eco_sys, eco = [], {}
    for mname, mix in Sim.MIXES.items():
        for lname, B in Sim.LOADS.items():
            ch = {t: S.choose(c, t, Sim.batch_of(t, B), mode="eco", target=1.2)["cfg_str"] for t in mix}
            eco_sys.append({"mix": mname, "B": B, "mode": "eco", "target": 1.2, "P_host": 0.0, "choices": {"policy_eco": ch}})
            for t, cs in ch.items():
                if "/fp8/" in cs:
                    cell = [t, Sim.batch_of(t, B)]
                    for u in (cs, cs.replace("/fp8/", "/fp16/"), STOCK):
                        eco.setdefault(u, [])
                        if cell not in eco[u]:
                            eco[u].append(cell)
    for u in eco:
        eco[u].sort()
    preds = {}
    for units in (grid, eco):
        for cs, tb in units.items():
            for t, B in tb:
                st, p = Mo.request(c, t, S.stock_cfg(), B), Mo.request(c, t, _parse(cs), B)
                preds[f"{t}|{B}|{cs}"] = {"J_ratio": p["J"] / st["J"], "latency_ratio": p["s"] / st["s"]}
    return c, {"written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "grid": grid, "eco": eco, "eco_systems": eco_sys,
               "predictions": preds,
               "note": "Second Eval 3 session, frozen before it runs. grid: lever combination -> cells not measured in the first "
                       "session (stock: all). eco: eco-mode choices with FP16 twins and stock. Model not refitted."}


def main():
    c, plan = build()
    json.dump(plan, open(os.path.join(M.ROOT, "docs", "eval3", "gpu_plan2.json"), "w"), indent=1)
    json.dump(plan, open(os.path.join(M.ROOT, "colab_g4", "eval3_plan2.json"), "w"), indent=1)
    pickle.dump(c, open(os.path.join(M.ROOT, "colab_g4", "policy_c.pkl"), "wb"))
    n = sum(len(v) for v in plan["grid"].values())
    print(f"grid: {len(plan['grid'])} units, {n} cells")
    print("eco units:", json.dumps(plan["eco"]))
    print("eco choices:", json.dumps([s["choices"]["policy_eco"] for s in plan["eco_systems"]][:2]))


if __name__ == "__main__":
    main()
