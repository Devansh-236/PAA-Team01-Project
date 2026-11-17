# Eval 2 figures, built only from results/rtxpro6000_g4_eval2 (summary_eval2.json, s5t/passrate.json).
#   python3 analysis/e_figs.py        -> figures/eval2/e*.png
# Colour follows the lever (fixed order); marker shape follows the workload; text stays in ink colours.
import json
from matplotlib.lines import Line2D
from _style import plt, ROOT, OUTDIR, SERIES, INK, INK2, MUTED, GRID
import os
DECK = os.environ.get("DECK") == "1"          # DECK=1: slide copies with ~1.35x text and no figure title
F = 1.35 if DECK else 1.0
fs = lambda n: n * F
if DECK:
    plt.rcParams.update({"font.size": 11 * F, "axes.labelsize": 11 * F, "xtick.labelsize": 10.5 * F, "ytick.labelsize": 10.5 * F,
                         "axes.titlesize": 12 * F, "legend.fontsize": 9 * F})

R = f"{ROOT}/results/rtxpro6000_g4_eval2"
S = json.load(open(f"{R}/summary_eval2.json"))
PR = json.load(open(f"{R}/s5t/passrate.json"))["units"]
m = lambda d: d["mean"] if isinstance(d, dict) else d
ci = lambda d: d.get("ci95", 0) if isinstance(d, dict) else 0
C = {"base": MUTED, "ngram": SERIES[0], "draft": SERIES[1], "clock": SERIES[2], "fp8": SERIES[3]}


def save(fig, name):
    """Normal run: titled figure for docs and poster. DECK=1 run: '_deck' copy, larger text, no figure title (the slide title carries it)."""
    os.makedirs(OUTDIR, exist_ok=True)
    if DECK:
        if fig._suptitle is not None:
            fig._suptitle.set_text("")
        if len(fig.axes) == 1:
            fig.axes[0].set_title("")
        name += "_deck"
    fig.savefig(f"{OUTDIR}/{name}.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote", f"figures/eval2/{name}.png")


def e2(cell, ph, k):
    return S["e2"][cell][ph][k]


# ---------------- power-speed plane: points ----------------
def plane_points():
    P = []   # (label, x speed, y power, lever colour, marker, label offset)
    P.append(("no speculation", 1.0, 1.0, C["base"], "o", (-10, 8), "right"))
    for cell, lab, lev, off, ha in (("draft2_fp16kv", "draft k=2", "draft", (8, 2), "left"), ("draft4_fp16kv", "draft k=4", "draft", (8, -6), "left"),
                                    ("ngram4_fp16kv", "n-gram k=4", "ngram", (0, -22), "center"), ("ngram8_fp16kv", "n-gram k=8", "ngram", (-10, 8), "right")):
        P.append((lab, m(e2(cell, "edit_b1", "speed_ratio")), m(e2(cell, "edit_b1", "power_ratio")), C[lev], "o", off, ha))
    for spec, lev in (("none", "clock"), ("ngram4", "ngram"), ("draft2", "draft")):
        g = S["e4"][spec]["clk1545"]
        x, j = m(g["speed_vs_600"]), m(g["J_ratio_vs_600"])
        lab = {"none": "1545 MHz", "ngram4": "n-gram k=4 + 1545 MHz", "draft2": "draft k=2 + 1545 MHz"}[spec]
        off = {"none": (-6, 8), "ngram4": (8, -12), "draft2": (0, -22)}[spec]
        P.append((lab, x, j * x, C[lev], "o", off, {"none": "right", "ngram4": "left", "draft2": "center"}[spec]))
    return P


def plane_longctx():
    L = []
    t = S["e3"]["TRITON_ATTN"]["draft2"]["ctx_b16_16k"]
    L.append(("draft k=2\non Triton (16k×16)", m(t["speed_ratio"]), m(t["J_ratio"]) * m(t["speed_ratio"]), C["draft"], "s", (0, -34), "center"))
    for cell, lab, lev, off in (("none_fp8kv", "FP8 KV (16k×16)", "fp8", (8, 6)),
                                ("draft2_fp8kv_clk1545", "draft + FP8 + 1545 MHz (16k×16)", "clock", (8, 4))):
        g = S["e3b"][cell]["ctx_b16_16k"]
        x, j = m(g["speed_vs_stock"]), m(g["J_vs_stock"])
        L.append((lab, x, j * x, C[lev], "s", off, "left"))
    return L


def plane(filled):
    fig, ax = plt.subplots(figsize=(9.6, 5.6))
    xmax, ymax = 3.6, 1.25
    for J in (1.0, 0.75, 0.5, 0.25):          # iso-energy rays: power = J x speed
        xe = min(xmax, ymax / J)
        ax.plot([0, xe], [0, J * xe], color=GRID if J != 1.0 else MUTED, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
        lx = xe + 0.04 if J >= 0.5 else 3.0
        ax.text(lx, ymax - 0.015 if J >= 0.5 else J * 3.0 - 0.03, f"{J:g}×", color=MUTED, fontsize=fs(9), ha="left", va="top")
    ax.text(xmax - 0.05, 0.03, "dashed rays: equal energy per token", color=MUTED, fontsize=fs(9), ha="right", va="bottom")
    ax.set_xlim(0, xmax); ax.set_ylim(0, ymax)
    ax.set_xlabel("speed  (× no speculation, FP16 KV, default clock)")
    ax.set_ylabel("GPU power  (× same baseline)")
    if not filled:
        ax.scatter([1], [1], s=80, color=MUTED, zorder=4, edgecolors="#fcfcfb", linewidths=2)
        ax.annotate("baseline", (1, 1), xytext=(-8, 6), textcoords="offset points", color=INK, ha="right")
        arrows = [("lock the clock", (0.82, 0.71), C["clock"]), ("speculate (copy-heavy edits)", (3.24, 0.88), C["ngram"]),
                  ("FP8 KV (long context only)", (1.35, 1.00), C["fp8"]), ("speculation on the wrong kernel", (0.59, 0.67), C["draft"])]
        for lab, (x, y), col in arrows:
            ax.annotate("", xy=(x, y), xytext=(1, 1), arrowprops=dict(arrowstyle="-|>", color=col, linewidth=2.2, shrinkA=6, shrinkB=0))
        for lab, (x, y), col, (dx, dy), ha in (("lock the clock", (0.82, 0.71), C["clock"], (8, -6), "left"),
                                               ("speculate (copy-heavy edits)", (3.24, 0.88), C["ngram"], (0, -20), "right"),
                                               ("FP8 KV (long context only)", (1.35, 1.00), C["fp8"], (4, 8), "left"),
                                               ("speculation on the\nwrong attention kernel", (0.59, 0.67), C["draft"], (6, -36), "left")):
            ax.annotate(lab, (x, y), xytext=(dx, dy), textcoords="offset points", color=INK, ha=ha, fontsize=fs(10))
        ax.set_title("Energy per token = power ÷ speed: every lever is an arrow")
        return save(fig, "e1_plane_levers")
    pts = plane_points() + plane_longctx()
    for lab, x, y, col, mk, off, ha in pts:
        hollow = mk == "s"
        ax.scatter([x], [y], s=70, marker=mk, facecolor="#fcfcfb" if hollow else col, edgecolor=col, linewidths=2 if hollow else 1.5, zorder=4)
        ax.annotate(lab, (x, y), xytext=off, textcoords="offset points", color=INK2, fontsize=fs(9), ha=ha)
    leg = [Line2D([], [], marker="o", linestyle="", color=C[k], markersize=8, label=n) for k, n in
           (("base", "baseline"), ("ngram", "n-gram speculation"), ("draft", "draft-model speculation"), ("clock", "locked clock"), ("fp8", "FP8 KV"))]
    leg += [Line2D([], [], marker="o", linestyle="", color=MUTED, markersize=8, label="code edits, batch 1"),
            Line2D([], [], marker="s", linestyle="", markerfacecolor="#fcfcfb", markeredgecolor=MUTED, markeredgewidth=2, markersize=8,
                   label="long context (vs Eval 1 stock setup)")]
    ax.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=fs(9), ncol=3)
    ax.set_title("Every configuration on one plane (lower-right = less energy per token)")
    return save(fig, "e2_plane_all")


# ---------------- J per edit ----------------
def j_per_edit():
    cells = [("none_fp16kv", "no speculation", "base"), ("none_fp8kv", "FP8 KV", "fp8"), ("draft2_fp16kv", "draft k=2", "draft"),
             ("draft4_fp16kv", "draft k=4", "draft"), ("ngram4_fp16kv", "n-gram k=4", "ngram"), ("ngram8_fp16kv", "n-gram k=8", "ngram")]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={"width_ratios": [1.6, 1]}, sharey=True)
    for ax, ph, title in ((axes[0], "edit_b1", "one request at a time (batch 1)"), (axes[1], "edit_b16", "batch 16")):
        ys = list(range(len(cells)))[::-1]
        for y, (cell, lab, lev) in zip(ys, cells):
            d = e2(cell, ph, "J_per_edit")
            ax.barh(y, m(d), height=0.62, color=C[lev], xerr=ci(d), error_kw=dict(ecolor=INK2, lw=1, capsize=2))
            ax.text(m(d) + max(ci(d), 0) + (8 if ph == "edit_b1" else 1.5), y, f"{m(d):.0f} J" if m(d) >= 100 else f"{m(d):.1f} J",
                    va="center", color=INK, fontsize=fs(10))
        ax.set_yticks(ys); ax.set_yticklabels([c[1] for c in cells])
        ax.set_title(title, fontsize=fs(11))
        ax.set_xlim(0, 650 if ph == "edit_b1" else 125)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("GPU energy per code edit (J)")
    fig.suptitle("Speculation cuts the energy of a code edit up to 3.7× (CanItEdit, 105 edits, n = 3)", x=0.01, ha="left",
                 fontweight="bold", fontsize=fs(13))
    fig.tight_layout()
    return save(fig, "e3_j_per_edit")


# ---------------- model vs measured ----------------
def model_vs_measured():
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    ax.plot([0.2, 0.7], [0.2, 0.7], color=MUTED, linestyle=(0, (4, 3)), linewidth=1.2)
    ax.text(0.655, 0.665, "model = measured", color=MUTED, fontsize=fs(9), ha="center", va="bottom", rotation=45)
    for cell, lab, lev, off in (("draft2_fp16kv", "draft k=2", "draft", (-6, 10)), ("draft4_fp16kv", "draft k=4", "draft", (-8, -18)),
                                ("ngram4_fp16kv", "n-gram k=4", "ngram", (10, -4)), ("ngram8_fp16kv", "n-gram k=8", "ngram", (10, -4))):
        d = e2(cell, "edit_b1", "J_ratio")
        x = e2(cell, "edit_b1", "model_J")
        ax.errorbar([x], [m(d)], yerr=[ci(d)], fmt="o", color=C[lev], markersize=9, mec="#fcfcfb", mew=1.5, ecolor=C[lev], capsize=2, zorder=3)
        err = round((m(d) / x - 1) * 100)
        ax.annotate(f"{lab}  ({'exact' if err == 0 else f'{err:+d}%'})", (x, m(d)), xytext=off, textcoords="offset points", color=INK2,
                    fontsize=fs(10), ha="right" if lev == "draft" else "left", va="center" if lev == "ngram" else "baseline")
    ax.set_xlim(0.2, 0.7); ax.set_ylim(0.2, 0.7); ax.set_aspect("equal")
    ax.set_xlabel("model: step cost ÷ tokens accepted per step")
    ax.set_ylabel("measured J/token (× no speculation)")
    ax.set_title("A one-line model explains the savings", fontsize=fs(12))
    return save(fig, "e4_model_vs_measured")


# ---------------- paired flips ----------------
def passed(key):
    return {i for i, v in PR[key]["per_id"].items() if v == "pass"}


def flips():
    base = passed("s5d/r1_none_fp16kv/edit_b1")
    rows = [("n-gram k=8", "s5d/r1_ngram8_fp16kv/edit_b1", "ngram"), ("n-gram k=4", "s5d/r1_ngram4_fp16kv/edit_b1", "ngram"),
            ("draft k=2", "s5d/r1_draft2_fp16kv/edit_b1", "draft"), ("draft k=4", "s5d/r1_draft4_fp16kv/edit_b1", "draft"),
            ("1545 MHz clock", "s5f/r1_none_clk1545/edit_b1", "clock"), ("FP8 KV", "s5d/r1_none_fp8kv/edit_b1", "fp8"),
            ("FP8 KV + n-gram k=4", "s5d/r1_ngram4_fp8kv/edit_b1", "fp8")]
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    ys = list(range(len(rows)))[::-1]
    for y, (lab, key, lev) in zip(ys, rows):
        p = passed(key)
        lost, gained = len(base - p), len(p - base)
        ax.barh(y, -lost, height=0.6, color=C[lev]); ax.barh(y, gained, height=0.6, color=C[lev], alpha=0.45)
        ax.text(0.25 if lost == gained == 0 else (-lost - 0.3), y, "same tests pass" if lost == gained == 0 else f"−{lost}",
                va="center", ha="left" if lost == gained == 0 else "right", color=INK, fontsize=fs(10))
        if gained:
            ax.text(gained + 0.3, y, f"+{gained}", va="center", ha="left", color=INK, fontsize=fs(10))
        ax.text(14.6, y, f"{len(p)}/101", va="center", ha="right", color=INK2, fontsize=fs(10))
    ax.axvline(0, color=INK2, linewidth=1)
    ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(-12, 15); ax.set_xticks([-10, -5, 0, 5, 10]); ax.set_xticklabels(["10", "5", "0", "5", "10"])
    ax.set_xlabel("← edits that stopped passing        edits that started passing →")
    ax.text(14.6, len(rows) - 0.45, "passing", ha="right", color=MUTED, fontsize=fs(9))
    ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.grid(axis="y", visible=False)
    ax.set_title("Same answers, except FP8 (paired per problem vs plain decoding: 38/101 pass)", fontsize=fs(12))
    return save(fig, "e5_paired_flips")


# ---------------- Triton vs FlashInfer ----------------
def backends():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, ph, title in ((axes[0], "ctx_b16_16k", "16k context × batch 16 (n = 2)"), (axes[1], "ctx_b4_32k", "32k × batch 4 (n = 2, wide intervals)")):
        for i, (spec, lab) in enumerate((("draft2", "draft k=2"), ("ngram4", "n-gram k=4"))):
            for j, (be, bl, hatch) in enumerate((("TRITON_ATTN", "Triton", ""), ("FLASHINFER", "FlashInfer", "//"))):
                d = S["e3"][be][spec][ph]["J_ratio"]
                x = i * 2.6 + j
                col = C["draft"] if spec == "draft2" else C["ngram"]
                ax.bar(x, m(d), width=0.85, color=col if be == "TRITON_ATTN" else "#fcfcfb", edgecolor=col, linewidth=2, hatch=hatch,
                       yerr=ci(d), error_kw=dict(ecolor=INK2, lw=1, capsize=2))
                ax.text(x + 0.08, m(d) + 0.04, f"{m(d) + 1e-9:.2f}", ha="left", va="bottom", color=INK, fontsize=fs(10))
                ax.text(x, -0.13, bl, ha="center", va="top", color=INK2, fontsize=fs(9))
            ax.text(i * 2.6 + 0.5, -0.33, lab, ha="center", va="top", color=INK, fontsize=fs(10))
        ax.axhline(1, color=INK2, linewidth=1.2)
        ax.set_xticks([]); ax.set_ylim(0, 2.8); ax.set_xlim(-0.7, 4.3)
        ax.set_title(title, fontsize=fs(11))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("J/token (× no speculation,\nsame backend; line = 1)")
    fig.suptitle("The long-context penalty depends on the attention kernel, not on speculation", x=0.01, ha="left", fontweight="bold", fontsize=fs(13))
    fig.tight_layout()
    return save(fig, "e6_triton_vs_flashinfer")


# ---------------- kernel time ----------------
def kernel_time():
    rows = [("Triton, no speculation", "none_TRITON_ATTN"), ("Triton, draft k=2", "draft2_TRITON_ATTN"), ("FlashInfer, draft k=2", "draft2_FLASHINFER")]
    cls = [("attention", SERIES[1]), ("gemm", SERIES[0]), ("other", "#c9c8c3"), ("norm", "#dedcd6")]
    fig, ax = plt.subplots(figsize=(9, 2.9))
    ys = [2, 1, 0]
    for y, (lab, key) in zip(ys, rows):
        bc = S["prof"]["nsys"][key]["by_class_pct"]
        left = 0
        for k, col in cls:
            v = bc.get(k, 0)
            ax.barh(y, v, left=left, height=0.62, color=col, edgecolor="#fcfcfb", linewidth=2)
            if v >= 5:
                name = ("GEMM" if k == "gemm" else k) + " " if v >= 14 else ""
                ax.text(left + v / 2, y, f"{name}{v:.0f}%", ha="center", va="center",
                        color="#fcfcfb" if k in ("attention", "gemm") else INK, fontsize=fs(10))
            left += v
    ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, 100); ax.set_xlabel("share of GPU kernel time, 32k context × batch 4 (Nsight Systems)")
    ax.grid(axis="y", visible=False)
    ax.set_title("With speculation, Triton's attention kernel takes 90% of the GPU", fontsize=fs(12))
    return save(fig, "e7_kernel_time")


# ---------------- memory-bound vs compute-bound ----------------
def ncu_bound():
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    for unit, rng, lab, col, off in (("decode_b1_none", "decode_b1", "decode, batch 1", SERIES[0], (8, -4)),
                                     ("decode_b16_none", "decode_b16", "decode, batch 16", SERIES[0], (8, -4)),
                                     ("prefill_2k_none", "prefill_2k", "prefill, 2k tokens", SERIES[1], (-14, 10))):
        g = S["prof"]["ncu"][unit][rng]["gemm"]
        ax.scatter([g["sm_pct"]], [g["dram_pct"]], s=90, color=col, edgecolors="#fcfcfb", linewidths=1.5, zorder=3)
        ax.annotate(lab, (g["sm_pct"], g["dram_pct"]), xytext=off, textcoords="offset points", color=INK2, fontsize=fs(10),
                    ha="right" if unit.startswith("prefill") else "left")
    ax.plot([0, 100], [0, 100], color=GRID, linestyle=(0, (4, 3)))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_aspect("equal")
    ax.set_xlabel("compute throughput (% of peak)"); ax.set_ylabel("memory throughput (% of peak)")
    ax.text(4, 94, "memory-bound", color=MUTED, fontsize=fs(9)); ax.text(96, 4, "compute-bound", color=MUTED, fontsize=fs(9), ha="right")
    ax.set_title("GEMM kernels: decode waits on memory", fontsize=fs(12))
    return save(fig, "e8_ncu_bound")


# ---------------- FP8 quality ----------------
def fp8_quality():
    E = S["e5"]
    wins = [("ppl_wikitext2", "wikitext-2"), ("ppl_long_2048", "code, 2k"), ("ppl_long_8192", "code, 8k"), ("ppl_long_32000", "code, 32k")]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for j, (kv, lab, col, fill) in enumerate((("fp8kv", "FP8 KV", C["fp8"], True), ("fp8skip", "FP8, layers 0, 1, 34, 35 in FP16", C["fp8"], False))):
        for i, (k, wl) in enumerate(wins):
            v = E[kv]["ratio_vs_fp16"][k]
            x = i * 2.6 + j
            ax.bar(x, (v - 1) * 100, width=0.85, color=col if fill else "#fcfcfb", edgecolor=col, linewidth=2, hatch="" if fill else "//")
            ax.text(x, (v - 1) * 100 + 0.5, f"+{(v - 1) * 100:.1f}%", ha="center", color=INK, fontsize=fs(9))
    ax.set_xticks([i * 2.6 + 0.5 for i in range(len(wins))]); ax.set_xticklabels([w[1] for w in wins])
    ax.set_ylabel("perplexity increase (%)"); ax.set_ylim(0, 28)
    ax.grid(axis="x", visible=False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C["fp8"], label="FP8 KV"),
                       plt.Rectangle((0, 0), 1, 1, facecolor="#fcfcfb", edgecolor=C["fp8"], hatch="//", linewidth=2,
                                     label="FP8, layers 0, 1, 34, 35 kept in FP16")], loc="upper left", fontsize=fs(9))
    ax.set_title("FP8's error sits in 4 of 36 layers (Coder-3B perplexity)", fontsize=fs(12))
    return save(fig, "e9_fp8_quality")


if __name__ == "__main__":
    plane(False); plane(True); j_per_edit(); model_vs_measured(); flips(); backends(); kernel_time(); ncu_bound(); fp8_quality()
