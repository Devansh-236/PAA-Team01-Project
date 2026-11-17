# A6: scripts behind Eval 1 deck numbers that had none: (1) Nsight Compute prefill kernel table (L40S, RTX PRO 5000),
# (2) static-floor vs dynamic split of decode_b1 J/token under locked clocks (G4 stage 1b), (3) GPU-busy % under speculation (G4 stage 3).
import glob, json, os, statistics, sys
from _style import G4, ROOT

sys.argv = ["x", "/nonexistent"]
src = open(f"{ROOT}/colab_g4/analyze_eval2.py").read()
g = {"csv": __import__("csv"), "re": __import__("re")}
exec(src.split("# ---------------- profiling ----------------")[1].split('prof = {"ncu"')[0], g)
out = {"ncu_prefill": {}, "floor_split": {}, "gpu_busy": {}}
for gpu, p in (("L40S", "l40s_turing/runs/baseline_3b_fp16_l40s_v1"), ("RTX PRO 5000", "rtxpro5000/runs/baseline_3b_fp16_rtxpro5000_v2")):
    s = g["ncu_summary"](f"{ROOT}/results/{p}/profiles/ncu_baseline_raw.csv")
    out["ncu_prefill"][gpu] = {rng: {k: {m: round(v[m], 3) if isinstance(v[m], float) else v[m] for m in ("time_share", "dram_pct", "sm_pct", "kernels")}
                                     for k, v in gs.items()} for rng, gs in s.items()}
for st in ("cap600", "clk2100", "clk1800", "clk1545", "clk1297"):
    rows = []
    for f in sorted(glob.glob(f"{G4}/s1b/raw/r*_{st}.json")):
        r = json.load(open(f))
        ph = {p["name"]: p for p in r["phases"]}
        d, idle = ph["decode_b1"], ph["idle_loaded"]
        t_tok = 1 / d["tok_per_s"]
        rows.append({"W": d["steady_W"], "ms": 1000 * t_tok, "J": d["J_per_token"], "floor": idle["steady_W"] * t_tok, "idle_W": idle["steady_W"]})
    m = {k: round(statistics.mean(r[k] for r in rows), 3) for k in rows[0]}
    m["dynamic"] = round(m["J"] - m["floor"], 3)
    out["floor_split"][st] = m
for f in sorted(glob.glob(f"{G4}/s3/raw/r*_*.json")):
    r = json.load(open(f))
    for p in r.get("phases", []):
        if p["name"] in ("serve_b1", "serve_b16", "ctx_b4_32k") and p.get("util_gpu") is not None:
            out["gpu_busy"].setdefault(f"{os.path.basename(f)[3:-5]}|{p['name']}", []).append(p["util_gpu"])
out["gpu_busy"] = {k: round(statistics.mean(v), 1) for k, v in sorted(out["gpu_busy"].items())}
json.dump(out, open(f"{ROOT}/docs/eval2/a6_deck_numbers.json", "w"), indent=1)
for gpu, rs in out["ncu_prefill"].items():
    for rng, ks in rs.items():
        print(gpu, rng, {k: (v["time_share"], round(v["dram_pct"]), round(v["sm_pct"])) for k, v in ks.items()})
for st, m in out["floor_split"].items():
    print(f"{st:<8} {m['W']:6.1f} W  {m['ms']:.2f} ms/tok  J {m['J']:.3f} = floor {m['floor']:.3f} (idle {m['idle_W']:.0f} W) + dynamic {m['dynamic']:.3f}")
print({k: v for k, v in out["gpu_busy"].items() if "fp16kv" in k})
