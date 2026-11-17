# A3: steady vs p99 vs peak power per phase (G4 stage 1, 5 repeats): oversubscription is limited by the tail, not the mean.
import csv, glob, json, statistics
from _style import plt, save, G4, SERIES, INK2, ROOT

def pct(xs, q):
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * len(s)))]

res = {}
for raw in sorted(glob.glob(f"{G4}/s1/raw/rep0*.json")):
    r = json.load(open(raw))
    tr = [(float(x["t"]), float(x["power_inst_W"] or x["power_W"])) for x in csv.DictReader(open(raw.replace("/raw/", "/traces/").replace(".json", ".csv")))]
    for p in r["phases"]:
        if p["name"] == "thermal_warmup":
            continue
        w = [v for t, v in tr if p["t_start"] + 2 <= t <= p["t_end"]]
        if w:
            res.setdefault(p["name"], []).append({"steady": statistics.mean(w), "p99": pct(w, 0.99), "peak": max(w)})
order = ["idle_loaded", "decode_b1", "decode_b4", "decode_b16", "decode_b64", "prefill_2k"]
summ = {k: {m: statistics.mean(x[m] for x in res[k]) for m in ("steady", "p99", "peak")} for k in order if k in res}
json.dump(summ, open(f"{ROOT}/docs/eval2/a3_peak_power.json", "w"), indent=1)
fig, ax = plt.subplots(figsize=(10, 4.4))
names = list(summ)
bw = 0.26
for i, m in enumerate(("steady", "p99", "peak")):
    xs = [j + (i - 1) * (bw + 0.02) for j in range(len(names))]
    ax.bar(xs, [summ[n][m] for n in names], width=bw, color=SERIES[i], label={"steady": "steady mean", "p99": "p99 (20 ms samples)", "peak": "peak"}[m])
for j, n in enumerate(names):
    ax.text(j + bw + 0.02, summ[n]["peak"] + 8, f"{summ[n]['peak']:.0f}", ha="center", fontsize=9, color=INK2)
ax.axhline(600, color="#8a8984", linewidth=1, linestyle=(0, (4, 3)))
ax.set_xticks(range(len(names)))
ax.set_xticklabels([n.replace("_", " ") for n in names])
ax.set_ylabel("GPU power (W)")
ax.legend(loc="upper left", ncol=3)
ax.set_title("Prefill overshoots the 600 W cap in 20 ms bursts; decode peaks stay far below")
save(fig, "a3_peak_power")
for n in names:
    print(f"{n:<12} steady {summ[n]['steady']:6.1f}  p99 {summ[n]['p99']:6.1f}  peak {summ[n]['peak']:6.1f}")
