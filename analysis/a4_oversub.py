# A4: POLCA's currency. How many decode-serving GPUs fit under a fixed power budget, and how many tokens/s that budget buys,
# when each GPU is provisioned at its measured p99 power instead of the 600 W nameplate (G4 stage 4, serve_b1, 2 repeats).
# Prefill bursts above this are POLCA's job: its power-capping safety net (stage 1b: caps cost decode nothing).
import csv, glob, json, statistics
from _style import plt, save, G4, SERIES, INK2, ROOT

BUDGET_W = 100_000
CONFIGS = [("none_fp16kv_cap600", "Stock FP16 (600 W)"), ("none_fp16kv_clk1545", "Clock 1545 MHz"),
           ("draft_fp8kv_cap600", "Draft + FP8"), ("draft_fp8kv_clk1545", "Draft + FP8 + 1545 MHz")]

def pct(xs, q):
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * len(s)))]

rows = []
for key, label in CONFIGS:
    p99, tps, steady = [], [], []
    for f in sorted(glob.glob(f"{G4}/s4/raw/r*_{key}.json")):
        r = json.load(open(f))
        ph = next(p for p in r["phases"] if p["name"] == "serve_b1")
        tr = [float(x["power_inst_W"] or x["power_W"]) for x in csv.DictReader(open(f.replace("/raw/", "/traces/").replace(".json", ".csv")))
              if ph["t_start"] + 2 <= float(x["t"]) <= ph["t_end"]]
        p99.append(pct(tr, 0.99)), tps.append(ph["tok_per_s"]), steady.append(ph["steady_W"])
    P, T = statistics.mean(p99), statistics.mean(tps)
    rows.append({"config": label, "p99_W": P, "steady_W": statistics.mean(steady), "tok_s_per_gpu": T,
                 "gpus_per_100kW": BUDGET_W / P, "tok_s_per_100kW": BUDGET_W / P * T, "n": len(p99)})
base = {"gpus": BUDGET_W / 600, "tok": BUDGET_W / 600 * rows[0]["tok_s_per_gpu"]}
for r in rows:
    r["gpus_vs_nameplate"] = r["gpus_per_100kW"] / base["gpus"]
    r["tok_vs_nameplate"] = r["tok_s_per_100kW"] / base["tok"]
json.dump({"budget_W": BUDGET_W, "nameplate": base, "rows": rows}, open(f"{ROOT}/docs/eval2/a4_oversub.json", "w"), indent=1)
print(f"nameplate provisioning: {base['gpus']:.0f} GPUs, {base['tok']:.0f} tok/s per 100 kW")
for r in rows:
    print(f"{r['config']:<26} p99 {r['p99_W']:5.0f} W  {r['tok_s_per_gpu']:5.0f} tok/s/GPU  {r['gpus_per_100kW']:4.0f} GPUs ({r['gpus_vs_nameplate']:.2f}x)"
          f"  {r['tok_s_per_100kW']:6.0f} tok/s ({r['tok_vs_nameplate']:.2f}x)  n={r['n']}")
fig, ax = plt.subplots(figsize=(9.5, 4.2))
labels = ["Nameplate 600 W\n(no oversubscription)"] + [r["config"].replace(" + ", " +\n", 1) if len(r["config"]) > 16 else r["config"] for r in rows]
vals = [1.0] + [r["tok_vs_nameplate"] for r in rows]
ax.bar(range(len(vals)), vals, width=0.6, color=[ "#c3c2b7"] + [SERIES[0]] * len(rows))
for i, v in enumerate(vals):
    ax.text(i, v + 0.04, f"{v:.2f}×", ha="center", color=INK2, fontsize=11)
ax.set_xticks(range(len(vals)))
ax.set_xticklabels(labels, fontsize=9.5)
ax.set_ylabel("batch-1 decode tokens/s per 100 kW\n(vs nameplate provisioning)")
ax.set_ylim(0, max(vals) * 1.18)
ax.set_title("A decode-only GPU pool provisioned at measured p99 power serves 2–3.4× the tokens per power budget")
fig.text(0.01, -0.04, "Assumes prefill runs on separate GPUs (Splitwise-style) and batch-1 decode; p99 of 20 ms samples, stage 4, n = 2 repeats. "
         "Upper bound: real fleets add headroom for load spikes.", fontsize=8.5, color=INK2)
save(fig, "a4_oversub")
