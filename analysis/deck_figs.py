# Figures for the redesigned Eval 2 talk ("one map, one arrow at a time"; spec: docs/eval2/deck_redesign.md).
#   python3 analysis/deck_figs.py   -> figures/eval2/deck/*.png, each rendered at its slide-slot size (inches) at 200 dpi
# Rules: Arial everywhere; direct labels, no legends, no figure titles; outlined = written before the run, filled = measured;
# lever colours only for marks (lookup blue, draft orange, clock green, FP8 amber), red = missed / costs more.
import csv, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = f"{ROOT}/results/rtxpro6000_g4_eval2"
OUT = f"{ROOT}/figures/eval2/deck"
S = json.load(open(f"{R}/summary_eval2.json"))
PR = json.load(open(f"{R}/s5t/passrate.json"))["units"]
MODEL = json.load(open(f"{ROOT}/docs/eval2/spec_energy_model.json"))
m = lambda d: d["mean"] if isinstance(d, dict) else d
ci = lambda d: d.get("ci95", 0) if isinstance(d, dict) else 0

LIGHT = dict(bg="#FCFCFB", ink="#0B0B0B", ink2="#52514E", muted="#8A8984", grid="#E6E5E1", quiet="#C8C7C2",
             lookup="#2A78D6", draft="#EB6834", clock="#1BAF7A", fp8="#EDA100", red="#E34948")
DARK = dict(bg="#18212B", ink="#F4F5F6", ink2="#C8CDD3", muted="#A9B0B8", grid="#2E3A47", quiet="#5B6672",
            lookup="#5AA2F0", draft="#EB6834", clock="#1BAF7A", fp8="#EDA100", red="#E34948")
BASE = 12


def theme(T):
    plt.rcParams.update({
        "font.family": "Arial", "font.size": BASE, "axes.labelsize": BASE, "xtick.labelsize": BASE, "ytick.labelsize": BASE,
        "figure.facecolor": T["bg"], "axes.facecolor": T["bg"], "savefig.facecolor": T["bg"], "text.color": T["ink"],
        "axes.edgecolor": T["grid"], "axes.labelcolor": T["ink2"], "xtick.color": T["ink2"], "ytick.color": T["ink2"],
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "lines.linewidth": 2,
        "xtick.major.size": 0, "ytick.major.size": 0, "axes.titlesize": BASE,
    })


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/{name}.png", dpi=200)       # no bbox_inches: the figure is exactly its slide slot
    plt.close(fig)
    print("wrote", f"figures/eval2/deck/{name}.png")


# ---------------------------------------------------------------- hook: energy is the area under the watts
def trace(cell):
    d = json.load(open(f"{R}/s5d/raw/r1_{cell}.json"))
    ph = next(p for p in d["phases"] if p["name"] == "edit_b1")
    t, w = [], []
    for r in csv.DictReader(open(f"{R}/s5d/traces/r1_{cell}.csv")):
        tt = float(r["t"])
        if ph["t_start"] <= tt <= ph["t_end"]:
            t.append(tt - ph["t_start"]); w.append(float(r["power_W"]))
    return t, w, ph


def hook():
    T = DARK; theme(T)
    fig, axes = plt.subplots(2, 1, figsize=(12, 4.2), sharex=True)
    fig.subplots_adjust(left=0.06, right=0.80, top=0.92, bottom=0.17, hspace=0.42)
    rows = (("none_fp16kv", "plain decoding", T["muted"], S["e2"]["none_fp16kv"]["edit_b1"]["J_per_edit"]),
            ("ngram8_fp16kv", "prompt lookup (k = 8)", T["lookup"], S["e2"]["ngram8_fp16kv"]["edit_b1"]["J_per_edit"]))
    for ax, (cell, lab, col, jpe) in zip(axes, rows):
        t, w, ph = trace(cell)
        ax.fill_between(t, w, color=col, alpha=0.85, linewidth=0)
        ax.set_ylim(0, 300); ax.set_yticks([0, 150, 300]); ax.set_yticklabels(["0", "150", "300 W"])
        ax.spines["left"].set_visible(False)
        ax.text(0.0, 1.06, lab, transform=ax.transAxes, ha="left", va="bottom", color=T["ink"], fontsize=13, fontweight="bold")
        ax.text(1.03, 0.55, f"{m(jpe):.0f} J", transform=ax.transAxes, ha="left", va="center", color=T["ink"], fontsize=34, fontweight="bold")
        ax.text(1.03, 0.12, "per edit", transform=ax.transAxes, ha="left", va="center", color=T["muted"], fontsize=14)
        ax.text(t[-1] + 2, 280, f"{t[-1]:.0f} s", color=T["ink2"], fontsize=12, va="top")
    axes[1].set_xlim(0, 215)
    axes[1].set_xlabel("105 code edits, back to back (seconds)")
    save(fig, "h1_trace_area")


# ---------------------------------------------------------------- the map (log-log power vs speed)
def pt(speed, J):
    return (speed, J * speed)            # power = J ratio x speed ratio, so every point is consistent with its energy


E2 = lambda c: pt(m(S["e2"][c]["edit_b1"]["speed_ratio"]), m(S["e2"][c]["edit_b1"]["J_ratio"]))
E4 = lambda sp, clk: pt(m(S["e4"][sp][clk]["speed_vs_600"]), m(S["e4"][sp][clk]["J_ratio_vs_600"]))
E3 = lambda be, sp: pt(m(S["e3"][be][sp]["ctx_b16_16k"]["speed_ratio"]), m(S["e3"][be][sp]["ctx_b16_16k"]["J_ratio"]))


def map_axes(ax, T, xlim=(0.5, 3.6), ylim=(0.5, 1.15), iso_labels=True):
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    xt = [x for x in (0.5, 0.75, 1, 1.5, 2, 3) if xlim[0] <= x <= xlim[1]]
    ax.set_xticks(xt); ax.set_xticklabels([f"{x:g}×" for x in xt]); ax.minorticks_off()
    yt = [y for y in (0.5, 0.6, 0.75, 1.0) if ylim[0] < y <= ylim[1]]
    ax.set_yticks(yt); ax.set_yticklabels([f"{y:g}×" for y in yt]); ax.minorticks_off()
    ax.set_xlabel("speed (× plain decoding)"); ax.set_ylabel("power (× plain decoding)")
    xs = [xlim[0], xlim[1]]
    ax.fill_between(xs, [xlim[0], xlim[1]], [ylim[1]] * 2, color=T["red"], alpha=0.10, linewidth=0, zorder=0)
    for J, lab in ((1.0, "same energy"), (0.75, "¾"), (0.5, "½"), (0.25, "¼")):
        ax.plot(xs, [J * x for x in xs], color=T["quiet"], linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        if iso_labels:
            xl = ylim[0] * 1.06 / J
            if xlim[0] < xl < xlim[1] * 0.8:
                ax.text(xl * 1.03, ylim[0] * 1.06, lab, color=T["muted"], fontsize=11, ha="left", va="center", zorder=2)
    if iso_labels:
        ax.text(0.03, 0.96, "costs more", transform=ax.transAxes, color=T["red"], fontsize=11, va="top")
        ax.text(0.97, 0.04, "cheaper", transform=ax.transAxes, color=T["muted"], fontsize=11, ha="right")


def arrow(ax, a, b, col, lw=2.6, dashed=False, z=5):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16, color=col, linewidth=lw,
                                 linestyle=(0, (4, 3)) if dashed else "-", shrinkA=4, shrinkB=1, zorder=z))


def base(ax, T, lab="plain decoding"):
    ax.scatter([1], [1], s=60, color=T["ink"], zorder=6)
    if lab:
        ax.annotate(lab, (1, 1), xytext=(-8, 8), textcoords="offset points", ha="right", color=T["ink"], fontsize=12)


def plane_teach():
    T = DARK; theme(T)
    fig, ax = plt.subplots(figsize=(11.9, 3.95)); fig.subplots_adjust(left=0.08, right=0.98, top=0.97, bottom=0.15)
    map_axes(ax, T); base(ax, T)
    c = E4("none", "clk1800")
    arrow(ax, (1, 1), c, T["clock"])
    ax.annotate(f"lock the clock at 1800 MHz: {c[1] / c[0]:.2f}× energy", c, xytext=(12, -6), textcoords="offset points", ha="left",
                color=T["ink"], fontsize=13, fontweight="bold")
    save(fig, "map_teach")


def plane_longctx(ax=None, T=DARK, compact=False):
    own = ax is None
    if own:
        theme(T); fig, ax = plt.subplots(figsize=(11.9, 3.95)); fig.subplots_adjust(left=0.08, right=0.98, top=0.97, bottom=0.15)
    map_axes(ax, T, xlim=(0.5, 2.0), ylim=(0.5, 1.3), iso_labels=not compact)
    if not compact:
        ax.text(0.03, 0.86, "16k context × batch 16", transform=ax.transAxes, ha="left", va="top", color=T["ink"], fontsize=12, fontweight="bold")
    base(ax, T, None if compact else "plain decoding, same backend")
    for be, sp, lab, col, lw, off in (("TRITON_ATTN", "draft2", "Triton attention", T["draft"], 3.2, (8, -18)),
                                      ("FLASHINFER", "draft2", "FlashInfer", T["draft"], 3.2, (10, -6)),
                                      ("TRITON_ATTN", "ngram4", "lookup, Triton", T["lookup"], 1.4, (-10, 8)),
                                      ("FLASHINFER", "ngram4", "lookup, FlashInfer", T["lookup"], 1.4, (10, 0))):
        p = E3(be, sp)
        arrow(ax, (1, 1), p, col, lw=lw)
        J = p[1] / p[0]
        bold = sp == "draft2"
        txt = f"{lab}: {J:.2f}× energy" if bold else f"{J:.2f}×"
        if compact:
            if not bold:
                continue                      # small panel: label only the draft-model pair
            txt = f"{J:.2f}×"
        ax.annotate(txt, p, xytext=off if not compact else ((-6, 8) if (sp == "ngram4" and p[0] < 1) else (6, -14) if p[0] < 1 else (6, -4)), textcoords="offset points",
                    ha="right" if (off[0] < 0 and not compact) or (compact and sp == "ngram4" and p[0] < 1) else "left",
                    color=T["ink"] if bold else T["ink2"], fontsize=13 if bold else 11, fontweight="bold" if bold else "normal")
    if own:
        save(fig, "map_longctx")


def plane_stack(ax=None, T=DARK, compact=False):
    own = ax is None
    if own:
        theme(T); fig, ax = plt.subplots(figsize=(11.9, 3.95)); fig.subplots_adjust(left=0.08, right=0.98, top=0.97, bottom=0.15)
    map_axes(ax, T, xlim=(0.6, 3.0), ylim=(0.45, 1.15), iso_labels=not compact)
    base(ax, T, None if compact else "plain decoding")
    L, D, K = E2("ngram4_fp16kv"), E2("draft2_fp16kv"), E4("none", "clk1800")
    LK, DK = E4("ngram4", "clk1800"), E4("draft2", "clk1800")
    arrow(ax, (1, 1), L, T["lookup"]); arrow(ax, (1, 1), D, T["draft"]); arrow(ax, (1, 1), K, T["clock"])
    for tip in (L, D):                                    # clock arrow copied onto each tip: multiplication = addition in log space
        arrow(ax, tip, (tip[0] * K[0], tip[1] * K[1]), T["clock"], lw=1.6, dashed=True, z=4)
    ax.scatter([LK[0], DK[0]], [LK[1], DK[1]], s=70, color=T["ink"], zorder=7)
    if not compact:
        ax.annotate("lookup k=4", L, xytext=(8, 4), textcoords="offset points", color=T["ink2"], fontsize=11)
        ax.annotate("draft k=2", D, xytext=(8, 2), textcoords="offset points", ha="left", color=T["ink2"], fontsize=11)
        ax.annotate("clock 1800 MHz", K, xytext=(-8, -4), textcoords="offset points", ha="right", color=T["ink2"], fontsize=11)
        ax.annotate(f"lands on it:\n{LK[1] / LK[0]:.2f}× energy, {LK[0]:.2f}× speed", LK, xytext=(-12, -30), textcoords="offset points", ha="right",
                    color=T["ink"], fontsize=13, fontweight="bold")
        pred = m(S["e4"]["draft2"]["clk1800"]["predicted"])
        gain = 1 - (DK[1] / DK[0]) / pred
        ax.annotate(f"{gain:.0%} less energy than\nthe arrows add up to", DK, xytext=(-12, -28), textcoords="offset points", ha="right",
                    color=T["ink"], fontsize=13, fontweight="bold")
    if own:
        save(fig, "map_stack")


def plane_final():
    T = DARK; theme(T)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 4.45)); fig.subplots_adjust(left=0.10, right=0.97, top=0.90, bottom=0.14, wspace=0.28)
    plane_stack(axes[0], T, compact=True); plane_longctx(axes[1], T, compact=True)
    for ax, t in zip(axes, ("short edit", "long context (16k × 16)")):
        ax.set_title(t, color=T["ink"], fontsize=12, fontweight="bold", loc="left")
        ax.set_ylabel(""); ax.set_xlabel("speed", fontsize=11)
        for lab in ax.texts:
            if lab.get_text() in ("costs more", "cheaper"):
                lab.set_fontsize(9)
    axes[0].set_ylabel("power")
    save(fig, "map_final")


# ---------------------------------------------------------------- nine two-sided tests
def prediction_strip():
    T = LIGHT; theme(T)
    P = [p for p in S["predictions"] if p["op"] == "within"]
    names = {"E1-anchor-b1": "model swap, decode energy", "E1-asym": "prefill ÷ decode power",
             "E2-fp8-edit_b1": "FP8, short edits, batch 1", "E2-fp8-edit_b16": "FP8, short edits, batch 16",
             "E3b-fp8-ctx_b4_32k": "FP8, 32k × 4 †", "E3b-fp8-ctx_b16_16k": "FP8, 16k × 16 †",
             "E3b-stack-ctx_b4_32k": "draft × FP8 stacking, 32k × 4 †", "E3b-stack-ctx_b16_16k": "draft × FP8 stacking, 16k × 16 †",
             "E3b-clock-ctx_b16_16k": "+ 1545 MHz clock, 16k × 16 †"}
    order = ["E1-anchor-b1", "E1-asym", "E2-fp8-edit_b1", "E2-fp8-edit_b16", "E3b-fp8-ctx_b4_32k", "E3b-fp8-ctx_b16_16k",
             "E3b-stack-ctx_b4_32k", "E3b-stack-ctx_b16_16k", "E3b-clock-ctx_b16_16k"]
    P = sorted(P, key=lambda p: order.index(p["id"]))
    fig, ax = plt.subplots(figsize=(11.9, 3.6)); fig.subplots_adjust(left=0.30, right=0.96, top=0.90, bottom=0.13)
    n = len(P)
    for i, p in enumerate(P):
        y = n - 1 - i
        z = (p["measured"] - p["value"]) / p["tol"]
        ax.add_patch(Rectangle((-1, y - 0.28), 2, 0.56, fill=False, edgecolor=T["ink2"], linewidth=1.2))
        ok = abs(z) <= 1
        ax.scatter([z], [y], s=70, color=T["ink"] if ok else T["red"], zorder=3)
        ax.text(-2.15, y, names[p["id"]], ha="right", va="center", color=T["ink"], fontsize=12)
    ax.axvline(0, color=T["grid"], linewidth=1, zorder=0)
    ax.set_xlim(-2, 2); ax.set_ylim(-0.6, n - 0.4); ax.set_yticks([])
    ax.set_xticks([-2, -1, 0, 1, 2]); ax.set_xticklabels(["−2", "−1", "0", "+1", "+2"])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("(measured − predicted) ÷ tolerance")
    ax.text(0, n - 0.15, "outlined: the tolerance, written before the run", ha="center", va="bottom", color=T["muted"], fontsize=11)
    save(fig, "p1_prediction_strip")


# ---------------------------------------------------------------- joules per edit with registered bounds
def j_per_edit():
    T = LIGHT; theme(T)
    cells = [("none_fp16kv", "plain decoding", T["quiet"], None), ("none_fp8kv", "FP8 KV cache", T["quiet"], None),
             ("draft2_fp16kv", "draft model, k = 2", T["quiet"], "E2-draft2-J"), ("draft4_fp16kv", "draft model, k = 4", T["quiet"], "E2-draft4-J"),
             ("ngram4_fp16kv", "prompt lookup, k = 4", "#9CC0EC", "E2-ngram-J"), ("ngram8_fp16kv", "prompt lookup, k = 8", T["lookup"], None)]
    bound = {p["id"]: p["value"] for p in S["predictions"]}
    base_j = m(S["e2"]["none_fp16kv"]["edit_b1"]["J_per_edit"])
    fig, ax = plt.subplots(figsize=(11.9, 3.6)); fig.subplots_adjust(left=0.17, right=0.97, top=0.92, bottom=0.05)
    n = len(cells)
    for i, (c, lab, col, pid) in enumerate(cells):
        y = n - 1 - i
        d = S["e2"][c]["edit_b1"]["J_per_edit"]
        ax.barh(y, m(d), height=0.58, color=col)
        big = c in ("none_fp16kv", "ngram8_fp16kv")
        ax.text(m(d) + 8, y, f"{m(d):.0f} J", va="center", ha="left", color=T["ink"], fontsize=20 if big else 13, fontweight="bold" if big else "normal")
        ax.text(-8, y, lab, va="center", ha="right", color=T["ink"], fontsize=13)
        if pid:
            bx = bound[pid] * base_j
            ax.plot([bx, bx], [y - 0.36, y + 0.36], color=T["ink2"], linewidth=1.6)
            ax.plot([bx, bx - 9], [y + 0.36, y + 0.36], color=T["ink2"], linewidth=1.6)
            ax.plot([bx, bx - 9], [y - 0.36, y - 0.36], color=T["ink2"], linewidth=1.6)
            ax.text(bx + 6, y + 0.33, f"≤ {bound[pid]:.2f}×", va="center", ha="left", color=T["ink2"], fontsize=11)
    ax.set_xlim(0, 640); ax.set_ylim(-0.6, n - 0.3)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ("left", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.text(640, n - 0.2, "outlined bracket: written before the run (a bound, not a test)", ha="right", va="bottom", color=T["muted"], fontsize=11)
    save(fig, "e3_j_per_edit_single")


# ---------------------------------------------------------------- break-even
def breakeven():
    T = LIGHT; theme(T)
    es = MODEL["e_step"]
    rows = [("prompt lookup, k = 8", "ngram8_fp16kv", es["ngram8"], T["lookup"]), ("prompt lookup, k = 4", "ngram4_fp16kv", es["ngram4"], T["lookup"]),
            ("draft model, k = 2", "draft2_fp16kv", es["draft2"], T["draft"]), ("draft model, k = 4", "draft4_fp16kv", es["draft4"], T["draft"])]
    fig, ax = plt.subplots(figsize=(7.6, 4.2)); fig.subplots_adjust(left=0.30, right=0.97, top=0.88, bottom=0.14)
    ax.set_xscale("log"); ax.set_xlim(1, 5.6); ax.minorticks_off()
    ax.set_xticks([1, 2, 3, 4, 5]); ax.set_xticklabels(["1", "2", "3", "4", "5"])
    n = len(rows)
    for i, (lab, c, cost, col) in enumerate(rows):
        y = n - 1 - i
        acc = m(S["e2"][c]["edit_b1"]["mean_accepted_len"])
        meas, mod = m(S["e2"][c]["edit_b1"]["J_ratio"]), S["e2"][c]["edit_b1"]["model_J"]
        ax.plot([cost, acc], [y, y], color=col, linewidth=6, alpha=0.35, solid_capstyle="butt", zorder=1)
        ax.scatter([cost], [y], marker="D", s=70, facecolor=T["bg"], edgecolor=T["ink"], linewidth=1.6, zorder=3)
        ax.scatter([acc], [y], s=80, color=col, zorder=3)
        ax.text(0.97, y, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", color=T["ink"], fontsize=12) if False else None
        ax.text(0.93, y + 0.03, lab, ha="right", va="center", color=T["ink"], fontsize=12)
        ax.text(0.93, y - 0.3, f"model {mod:.2f} · measured {meas:.2f}", ha="right", va="center", color=T["ink2"], fontsize=10.5)
    ax.set_ylim(-0.6, n - 0.4); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlabel("plain decode steps (log scale)")
    ax.scatter([1.04], [n - 0.05], marker="D", s=40, facecolor=T["bg"], edgecolor=T["ink"], linewidth=1.3, clip_on=False)
    ax.text(1.09, n - 0.05, "step cost (calibrated on Eval 1)", ha="left", va="center", color=T["muted"], fontsize=10.5)
    ax.scatter([2.45], [n - 0.05], s=40, color=T["ink2"], clip_on=False)
    ax.text(2.55, n - 0.05, "accepted per step (measured)", ha="left", va="center", color=T["muted"], fontsize=10.5)
    save(fig, "e4b_breakeven")


# ---------------------------------------------------------------- same tests: 101 cells per row
def same_tests():
    T = LIGHT; theme(T)
    per = lambda k: PR[k]["per_id"]
    b = per("s5d/r1_none_fp16kv/edit_b1")
    ids = sorted(b, key=lambda i: (b[i] != "pass", int(i)))
    rows = [("plain decoding", "s5d/r1_none_fp16kv/edit_b1"), ("prompt lookup, k = 8", "s5d/r1_ngram8_fp16kv/edit_b1"),
            ("draft model, k = 2", "s5d/r1_draft2_fp16kv/edit_b1"), ("clock locked at 1800 MHz", "s5f/r1_none_clk1800/edit_b1"),
            ("FP8 KV cache", "s5d/r1_none_fp8kv/edit_b1")]
    fig, ax = plt.subplots(figsize=(11.9, 2.9)); fig.subplots_adjust(left=0.20, right=0.91, top=0.86, bottom=0.04)
    n = len(rows)
    for r, (lab, key) in enumerate(rows):
        y = n - 1 - r
        v = per(key); npass = 0
        for j, i in enumerate(ids):
            ok, was = v.get(i) == "pass", b[i] == "pass"
            npass += ok
            col = T["ink"] if ok else (T["red"] if was else T["grid"])
            ax.add_patch(Rectangle((j + 0.08, y - 0.36), 0.84, 0.72, color=col, linewidth=0))
        ax.text(-1.5, y, lab, ha="right", va="center", color=T["ink"], fontsize=12)
        ax.text(len(ids) + 1.5, y, f"{npass} / {len(ids)}", ha="left", va="center", color=T["ink"], fontsize=12,
                fontweight="bold" if key.endswith("none_fp8kv/edit_b1") else "normal")
    nb = sum(1 for i in ids if b[i] == "pass")
    ax.text(nb / 2, n - 0.35, f"the {nb} edits that pass with plain decoding", ha="center", va="bottom", color=T["muted"], fontsize=11)
    ax.text(nb + (len(ids) - nb) / 2, n - 0.35, "the rest", ha="center", va="bottom", color=T["muted"], fontsize=11)
    ax.set_xlim(0, len(ids)); ax.set_ylim(-0.6, n - 0.1); ax.axis("off")
    save(fig, "e5b_same_tests")


# ---------------------------------------------------------------- kernel time
def kernel_time():
    T = LIGHT; theme(T)
    rows = [("Triton, no speculation", "none_TRITON_ATTN"), ("Triton, draft model", "draft2_TRITON_ATTN"), ("FlashInfer, draft model", "draft2_FLASHINFER")]
    fig, ax = plt.subplots(figsize=(11.9, 2.9)); fig.subplots_adjust(left=0.20, right=0.97, top=0.88, bottom=0.05)
    for r, (lab, key) in enumerate(rows):
        y = len(rows) - 1 - r
        bc = S["prof"]["nsys"][key]["by_class_pct"]
        left = 0
        for k, col in (("attention", T["ink"]), ("gemm", "#B9B8B3"), ("other", "#D6D5D0"), ("norm", "#E6E5E1")):
            v = bc.get(k, 0)
            ax.barh(y, v, left=left, height=0.62, color=col, edgecolor=T["bg"], linewidth=1.5)
            if k == "attention":
                ax.text(left + v + 1 if v < 15 else left + v / 2, y, f"{v:.1f}%", ha="left" if v < 15 else "center", va="center",
                        color=T["ink"] if v < 15 else T["bg"], fontsize=15, fontweight="bold")
            left += v
        ax.text(-1.5, y, lab, ha="right", va="center", color=T["ink"], fontsize=13)
    ax.text(0, len(rows) - 0.45, "attention kernel time, as a share of all GPU kernel time (32k context × batch 4)", ha="left", va="bottom",
            color=T["muted"], fontsize=11)
    ax.set_xlim(0, 100); ax.set_ylim(-0.5, len(rows) - 0.2); ax.axis("off")
    save(fig, "e7_kernel_time_single")


# ---------------------------------------------------------------- backup A9: caps vs clocks (Eval 1 data), slide-sized
def cap_vs_clock():
    T = LIGHT; theme(T)
    E1 = json.load(open(f"{ROOT}/results/rtxpro6000_g4/summary.json"))["stage1b"]
    g = lambda k, f: m(E1[k][f])
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.2), sharey=True)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.90, bottom=0.15, wspace=0.08)
    for ax, phase, title in zip(axes, ("prefill_2k", "decode_b1"), ("prefill (16 × 2k)", "decode, batch 1")):
        for lever, sets, col, mk in (("cap", ("cap600", "cap500", "cap400", "cap300"), T["ink2"], "o"),
                                     ("clock", ("clk2100", "clk1800", "clk1545", "clk1297"), T["clock"], "s")):
            xs = [g(f"{k}|{phase}", "tps_ratio") for k in sets]
            ys = [g(f"{k}|{phase}", "J_ratio") for k in sets]
            ax.plot(xs, ys, marker=mk, color=col, markersize=7)
            if phase == "decode_b1" and lever == "cap":
                continue
            for k, x_, y_ in zip(sets, xs, ys):
                if k in ("cap600", "clk2100"):
                    continue
                lab = f"{k[3:]} W" if lever == "cap" else f"{k[3:]}"
                ax.annotate(lab, (x_, y_), xytext=(4, -16) if k == "cap300" else (-6, 8) if lever == "cap" else (5, -15),
                            textcoords="offset points", ha="left" if (k == "cap300" or lever == "clock") else "right", fontsize=11, color=col)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=T["ink"])
        ax.set_ylim(0.70, 1.06); ax.set_xlabel("speed (× 600 W default)", fontsize=11)
    axes[0].set_ylabel("J/token (× 600 W default)", fontsize=11)
    axes[0].text(0.03, 0.97, "power cap", transform=axes[0].transAxes, color=T["ink2"], fontsize=12, fontweight="bold", va="top")
    axes[0].text(0.03, 0.89, "locked clock (MHz)", transform=axes[0].transAxes, color=T["clock"], fontsize=12, fontweight="bold", va="top")
    axes[1].text(0.04, 0.97, "every cap, 600 → 300 W:\nno change (decode draws\n~285 W, below any cap)", transform=axes[1].transAxes,
                 color=T["ink2"], fontsize=11, va="top")
    save(fig, "a9_cap_vs_clock")


if __name__ == "__main__":
    hook(); plane_teach(); plane_longctx(); plane_stack(); plane_final()
    prediction_strip(); j_per_edit(); breakeven(); same_tests(); kernel_time(); cap_vs_clock()
