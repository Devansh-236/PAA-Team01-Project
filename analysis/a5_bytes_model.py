# A5: decode energy tracks bytes moved. Fit energy per decode step vs bytes read per step on G4 stage 2
# (ctx 2k/8k/32k x batch 1/16/32, FP16 and FP8 KV, pure decode after a prefix-cached fill).
#   bytes/step = 6.17 GB weights + batch x context x KV bytes/token (36,864 B FP16; 18,432 B FP8)
import glob, json, statistics
from _style import plt, save, G4, SERIES, INK2, ROOT

W, KVB = 6.17e9, {"fp16kv": 36 * 2 * 2 * 128 * 2, "fp8kv": 36 * 2 * 2 * 128}
pts = []
for f in sorted(glob.glob(f"{G4}/s2/raw/r*_sweep.json")):
    kv = "fp8kv" if "fp8kv" in f else "fp16kv"
    for p in json.load(open(f))["phases"]:
        if p.get("kind") == "ctx" and p.get("J_per_token"):
            B, L = p["batch"], p["ctx"]
            pts.append({"kv": kv, "B": B, "L": L, "bytes": W + B * L * KVB[kv], "E_step": p["J_per_token"] * B, "J_tok": p["J_per_token"]})
x, y = [p["bytes"] / 1e9 for p in pts], [p["E_step"] for p in pts]
mx, my = statistics.mean(x), statistics.mean(y)
slope = sum((a - mx) * (b - my) for a, b in zip(x, y)) / sum((a - mx) ** 2 for a in x)
icpt = my - slope * mx
r2 = 1 - sum((b - (icpt + slope * a)) ** 2 for a, b in zip(x, y)) / sum((b - my) ** 2 for b in y)
res = {"pJ_per_byte": slope * 1e3, "intercept_J_per_step": icpt, "r2": r2, "n": len(pts)}
json.dump(res, open(f"{ROOT}/docs/eval2/a5_bytes_model.json", "w"), indent=1)
print(f"energy per decode step = {icpt:.3f} J + {slope * 1e3:.0f} pJ/byte x bytes   (R^2 = {r2:.3f}, n = {len(pts)})")
fig, ax = plt.subplots(figsize=(8.5, 4.6))
for i, kv in enumerate(("fp16kv", "fp8kv")):
    q = [p for p in pts if p["kv"] == kv]
    ax.scatter([p["bytes"] / 1e9 for p in q], [p["E_step"] for p in q], s=36, color=SERIES[i], label={"fp16kv": "FP16 KV", "fp8kv": "FP8 KV"}[kv],
               edgecolors="#fcfcfb", linewidths=1.5, zorder=3)
xs = [min(x), max(x)]
ax.plot(xs, [icpt + slope * a for a in xs], color="#8a8984", linewidth=1.5, linestyle=(0, (4, 3)))
ax.text(30, icpt + slope * 30 - 0.6, f"{slope * 1e3:.0f} pJ per byte · R² = {r2:.3f}", ha="left", va="top", color=INK2)
ax.set_xlabel("bytes read per decode step (GB) = weights + batch × context × KV bytes")
ax.set_ylabel("energy per decode step (J)")
ax.legend(loc="upper left")
ax.set_title("Decode energy is a straight line in bytes moved")
save(fig, "a5_bytes_model")
