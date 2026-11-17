# A1: the POLCA asymmetry in one picture: 20 ms NVML trace of decode batch 1 followed by prefill, RTX PRO 6000 at 600 W.
import csv, json
from _style import plt, save, G4, SERIES, INK2, MUTED

r = json.load(open(f"{G4}/s1/raw/rep01.json"))
ph = {p["name"]: p for p in r["phases"]}
d, p = ph["decode_b1"], ph["prefill_2k"]
t0, t1 = d["t_start"] - 8, p["t_end"] + 8
rows = [x for x in csv.DictReader(open(f"{G4}/s1/traces/rep01.csv")) if t0 <= float(x["t"]) <= t1]
t = [float(x["t"]) - d["t_start"] for x in rows]
w = [float(x["power_inst_W"] or x["power_W"]) for x in rows]
fig, ax = plt.subplots(figsize=(10, 4.2))
ax.plot(t, w, color=SERIES[0], linewidth=1.2)
ax.axhline(600, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
ax.text(t[0], 612, "600 W power cap", ha="left", va="bottom", color=INK2, fontsize=10)
mid = lambda a: (a["t_start"] + a["t_end"]) / 2 - d["t_start"]
ax.text(mid(d), d["steady_W"] + 45, f"Decode, batch 1\n{d['steady_W']:.0f} W · {d['J_per_token']:.2f} J/token", ha="center", color=INK2)
ax.text(mid(p), 300, f"Prefill 16×2k\n{p['steady_W']:.0f} W · {p['J_per_token']:.3f} J/token", ha="center", color=INK2)
ax.set_ylim(0, 700)
ax.set_xlabel("time (s)")
ax.set_ylabel("GPU power (W)")
ax.set_title(f"Decode leaves half the power budget unused: prefill ÷ decode = {p['steady_W'] / d['steady_W']:.2f}×")
save(fig, "a1_power_trace")
