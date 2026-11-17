# A2: power cap vs locked clock (G4 stage 1b, ratios vs 600 W default, 3 repeats). The Eval 1 promise "cap vs clock at matched power":
# for prefill the two levers meet at ~300-330 W and give nearly the same J/speed trade; for decode no cap can bind, because the
# minimum settable cap (300 W) is above what decode draws (~285 W). Locked clocks are the only hardware lever for decode.
import json
from _style import plt, save, G4, SERIES, INK2, ROOT

S = json.load(open(f"{G4}/summary.json"))["stage1b"]
m = lambda k, f: S[k][f]["mean"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
out = {}
for ax, phase, title in zip(axes, ("prefill_2k", "decode_b1"), ("Prefill (16 × 2k)", "Decode, batch 1")):
    for i, (lever, sets) in enumerate((("power cap", ("cap600", "cap500", "cap400", "cap300")), ("locked SM clock", ("clk2100", "clk1800", "clk1545", "clk1297")))):
        xs = [m(f"{s}|{phase}", "tps_ratio") for s in sets]
        ys = [m(f"{s}|{phase}", "J_ratio") for s in sets]
        ax.plot(xs, ys, marker="o" if i == 0 else "s", color=SERIES[i], label=lever)
        for s, x_, y_ in zip(sets, xs, ys):
            w = m(f"{s}|{phase}", "steady_W")
            out[f"{s}|{phase}"] = {"speed": x_, "J": y_, "W": w}
            if phase == "decode_b1" and s.startswith("cap"):
                continue
            ax.annotate(f"{s[3:]} {'W' if s.startswith('cap') else 'MHz'}", (x_, y_), textcoords="offset points",
                        xytext=(0, -20) if s == "cap300" else (-8, 9) if i == 0 else (6, -16),
                        ha="center" if s == "cap300" else "right" if i == 0 else "left", fontsize=9, color=INK2)
    if phase == "decode_b1":
        ax.annotate("every cap, 600 → 300 W:\nno change (decode draws ~285 W,\nbelow the 300 W minimum cap)", (0.995, 1.0),
                    textcoords="axes fraction", xytext=(0.04, 0.97), ha="left", va="top", fontsize=9, color=INK2,
                    arrowprops=dict(arrowstyle="-", color="#8a8984", lw=1))
    ax.set_title(title)
    ax.set_ylim(0.70, 1.05)
    ax.set_xlabel("speed vs 600 W default")
axes[0].set_ylabel("J/token vs 600 W default")
axes[0].legend(loc="upper left")
fig.suptitle("Caps only cut prefill energy; for decode, only a locked clock can save energy", x=0.01, ha="left", fontweight="bold")
json.dump(out, open(f"{ROOT}/docs/eval2/a2_cap_vs_clock.json", "w"), indent=1)
fig.subplots_adjust(top=0.84, wspace=0.08)
save(fig, "a2_cap_vs_clock")
