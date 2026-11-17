# Figures for the Beamer version of the Eval 2 talk (slides/eval2/Team01_Evaluation2.tex).
#   python3 analysis/beamer_figs.py   -> figures/eval2/beamer/*.pdf (vector, rendered at the size they appear on a 16:9 Beamer slide)
# Rules: plain-language axis labels with units, every bar or point labelled with its value, no legends where a direct label works,
# a labelled reference line wherever a ratio is shown, colour = lever (lookup blue, draft orange, clock green, FP8 amber), red = costs more.
import csv, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R2 = f"{ROOT}/results/rtxpro6000_g4_eval2"
OUT = f"{ROOT}/figures/eval2/beamer"
S = json.load(open(f"{R2}/summary_eval2.json"))
E1 = json.load(open(f"{ROOT}/results/rtxpro6000_g4/summary.json"))
PR = json.load(open(f"{R2}/s5t/passrate.json"))["units"]
MODEL = json.load(open(f"{ROOT}/docs/eval2/spec_energy_model.json"))
m = lambda d: d["mean"] if isinstance(d, dict) else d
ci = lambda d: d.get("ci95", 0) if isinstance(d, dict) else 0

INK, INK2, MUTED, GRID, QUIET, BG = "#0B0B0B", "#52514E", "#8A8984", "#E6E5E1", "#C8C7C2", "#FFFFFF"
LOOKUP, DRAFT, CLOCK, FP8, RED = "#2A78D6", "#EB6834", "#1BAF7A", "#EDA100", "#E34948"
BASE = 8

plt.rcParams.update({
    "font.family": "Arial", "font.size": BASE, "axes.labelsize": BASE, "xtick.labelsize": BASE - 0.5, "ytick.labelsize": BASE - 0.5,
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": INK, "axes.edgecolor": QUIET,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "lines.linewidth": 1.5, "xtick.major.size": 2.5, "ytick.major.size": 0, "pdf.fonttype": 42,
})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/{name}.pdf")
    plt.close(fig)
    print("wrote", f"figures/eval2/beamer/{name}.pdf")


def refline(ax, x, label, vertical=True, y=None):
    if vertical:
        ax.axvline(x, color=INK2, linewidth=0.9, linestyle=(0, (3, 2)), zorder=1)
        ax.text(x, y if y is not None else ax.get_ylim()[1], label, ha="center", va="bottom", fontsize=BASE - 1, color=INK2)
    else:
        ax.axhline(x, color=INK2, linewidth=0.9, linestyle=(0, (3, 2)), zorder=1)


def hbars(ax, rows, xmax, fmt, ref=1.0, ref_label="plain decoding = 1.0"):
    """rows: (label, value, ci, colour). Horizontal bars, top to bottom, value printed at the bar end."""
    n = len(rows)
    for i, (lab, v, e, col) in enumerate(rows):
        y = n - 1 - i
        ax.barh(y, v, height=0.62, color=col, xerr=e if e else None, error_kw=dict(ecolor=INK2, lw=0.8, capsize=0))
        ax.text(v + (e or 0) + xmax * 0.012, y, fmt(v), va="center", ha="left", fontsize=BASE, color=INK)
    ax.set_yticks(range(n)); ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_xlim(0, xmax); ax.set_ylim(-0.6, n - 0.4)
    if ref is not None:
        refline(ax, ref, ref_label, y=n - 0.35)


# ------------------------------------------------------------------ Eval 1 recap
def eval1_recap():
    s1b, s2, s3, s4 = E1["stage1b"], E1["stage2"], E1["stage3"], E1["stage4"]
    rows = [
        ("Power cap at 300 W (decode)", m(s1b["cap300|decode_b1"]["J_ratio"]), 0, QUIET),
        ("Lock SM clock at 1545 MHz (decode)", m(s1b["clk1545|decode_b1"]["J_ratio"]), 0, CLOCK),
        ("FP8 KV cache, short context (2k × 1)", m(s2["ctx_b1_2k|fp8kv"]["J_ratio_fp8"]), 0, FP8),
        ("FP8 KV cache, long context (32k × 32)", m(s2["ctx_b32_32k|fp8kv"]["J_ratio_fp8"]), 0, FP8),
        ("Draft model, chat, batch 1", m(s3["draft/fp16kv|serve_b1"]["J_ratio"]), 0, DRAFT),
        ("Prompt lookup, chat, batch 16", m(s3["ngram/fp16kv|serve_b16"]["J_ratio"]), 0, RED),
        ("Draft model, long context (32k × 4)", m(s3["draft/fp16kv|ctx_b4_32k"]["J_ratio"]), 0, RED),
        ("Draft + FP8 + 1545 MHz, batch 1", m(s4["draft/fp8kv|clk1545|serve_b1"]["J_ratio"]), 0, INK2),
    ]
    fig, ax = plt.subplots(figsize=(3.3, 2.45)); fig.subplots_adjust(left=0.55, right=0.96, top=0.91, bottom=0.19)
    hbars(ax, rows, 2.5, lambda v: f"{v:.2f}×")
    ax.set_xlabel("energy per token (× plain decoding)\nlower is better")
    save(fig, "eval1_recap")


# ------------------------------------------------------------------ model swap
def model_swap():
    c, q = S["e1"]["coder"], S["e1"]["qwen"]
    panels = [("decode J/token,\n1 request", "decode_b1_J", "J per token", "{:.3f} J"), ("decode J/token,\n16 requests", "decode_b16_J", "J per token", "{:.3f} J"),
              ("prefill power ÷\ndecode power", "ratio_prefill_decode_b1", "ratio", "{:.2f}")]
    fig, axes = plt.subplots(1, 3, figsize=(3.45, 1.75)); fig.subplots_adjust(left=0.02, right=0.99, top=0.82, bottom=0.25, wspace=0.25)
    for ax, (t, k, yl, f) in zip(axes, panels):
        vals = [("Qwen2.5-3B\n(Eval 1)", q[k], QUIET), ("Coder-3B\n(Eval 2)", c[k], LOOKUP)]
        for i, (lab, d, col) in enumerate(vals):
            ax.bar(i, m(d), width=0.6, color=col, yerr=ci(d), error_kw=dict(ecolor=INK2, lw=0.8, capsize=0))
            ax.text(i, m(d) + ci(d) + max(m(q[k]), m(c[k])) * 0.03, f.format(m(d)), ha="center", va="bottom", fontsize=BASE - 1)
        ax.set_xticks([0, 1]); ax.set_xticklabels([v[0] for v in vals], fontsize=BASE - 2)
        ax.set_ylim(0, max(m(q[k]), m(c[k])) * 1.3); ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_title(t, fontsize=BASE - 1, color=INK, loc="left", fontweight="bold")
    save(fig, "model_swap")


# ------------------------------------------------------------------ energy per edit
EDIT = [("none_fp16kv", "Plain decoding (baseline)", QUIET), ("none_fp8kv", "FP8 KV cache", FP8), ("draft2_fp16kv", "Draft model, k = 2", DRAFT),
        ("draft4_fp16kv", "Draft model, k = 4", DRAFT), ("ngram4_fp16kv", "Prompt lookup, k = 4", LOOKUP), ("ngram8_fp16kv", "Prompt lookup, k = 8", LOOKUP)]


def energy_per_edit(bounds=False):
    if bounds:
        fig, ax0 = plt.subplots(figsize=(5.9, 2.25)); axes = [ax0, None]
        fig.subplots_adjust(left=0.215, right=0.985, top=0.86, bottom=0.17)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(5.87, 1.7), gridspec_kw={"width_ratios": [1.25, 1]})
        fig.subplots_adjust(left=0.205, right=0.985, top=0.86, bottom=0.22, wspace=0.06)
    bound = {p["id"]: p["value"] for p in S["predictions"]}
    pid = {"draft2_fp16kv": "E2-draft2-J", "draft4_fp16kv": "E2-draft4-J", "ngram4_fp16kv": "E2-ngram-J"}
    panels = [(axes[0], "edit_b1", "one request at a time", 900 if bounds else 700)] + ([] if bounds else [(axes[1], "edit_b16", "16 requests at a time", 165)])
    for ax, ph, title, xmax in panels:
        base = m(S["e2"]["none_fp16kv"][ph]["J_per_edit"])
        n = len(EDIT)
        for i, (c, lab, col) in enumerate(EDIT):
            y = n - 1 - i
            d = S["e2"][c][ph]["J_per_edit"]
            ax.barh(y, m(d), height=0.62, color=col, xerr=ci(d), error_kw=dict(ecolor=INK2, lw=0.8, capsize=0))
            txt = f"{m(d):.0f} J" if m(d) >= 100 else f"{m(d):.1f} J"
            if c != "none_fp16kv" and not bounds:
                txt += f"  ({m(d) / base:.2f}×)"
            ax.text(m(d) + ci(d) + xmax * 0.015, y, txt, va="center", ha="left", fontsize=BASE - 0.5)
            if bounds and ph == "edit_b1" and c in pid:
                bx = bound[pid[c]] * base
                ax.plot([bx, bx], [y - 0.42, y + 0.42], color=INK, lw=1.2)
                ax.text(600, y, f"bound ≤ {bound[pid[c]]:.2f}×, measured {m(d) / base:.2f}×", fontsize=BASE - 1.5, color=INK, va="center")
        ax.set_yticks(range(n)); ax.set_yticklabels([e[1] for e in EDIT][::-1] if ph == "edit_b1" else [])
        ax.set_xlim(0, xmax); ax.set_ylim(-0.6, n - 0.4)
        ax.set_title(title, fontsize=BASE, loc="left", fontweight="bold", color=INK)
        ax.set_xlabel("GPU energy per code edit (J)")
    save(fig, "bounds_energy_per_edit" if bounds else "energy_per_edit")


# ------------------------------------------------------------------ break-even
def breakeven():
    es = MODEL["e_step"]
    rows = [("Prompt lookup, k = 8", "ngram8_fp16kv", es["ngram8"], LOOKUP), ("Prompt lookup, k = 4", "ngram4_fp16kv", es["ngram4"], LOOKUP),
            ("Draft model, k = 2", "draft2_fp16kv", es["draft2"], DRAFT), ("Draft model, k = 4", "draft4_fp16kv", es["draft4"], DRAFT)]
    fig, ax = plt.subplots(figsize=(3.5, 2.6)); fig.subplots_adjust(left=0.31, right=0.97, top=0.82, bottom=0.16)
    n = len(rows)
    for i, (lab, c, cost, col) in enumerate(rows):
        y = n - 1 - i
        acc = m(S["e2"][c]["edit_b1"]["mean_accepted_len"])
        ax.plot([cost, acc], [y, y], color=col, linewidth=5, alpha=0.3, solid_capstyle="butt")
        ax.scatter([cost], [y], marker="D", s=26, facecolor=BG, edgecolor=INK, linewidth=1.1, zorder=3)
        ax.scatter([acc], [y], s=34, color=col, zorder=3)
        ax.text(acc + 0.12, y, f"{acc:.1f}", va="center", fontsize=BASE - 0.5, color=INK)
        ax.text(cost, y + 0.28, f"{cost:.2f}", va="bottom", ha="center", fontsize=BASE - 1.5, color=INK2)
    ax.set_yticks(range(n)); ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_xlim(0.5, 5.6); ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel("ordinary decoding steps")
    ax.scatter([0.62], [n - 0.05], marker="D", s=18, facecolor=BG, edgecolor=INK, linewidth=1, clip_on=False)
    ax.text(0.78, n - 0.05, "cost of one speculative step", va="center", fontsize=BASE - 1, color=INK2)
    ax.scatter([0.62], [n + 0.35], s=18, color=INK2, clip_on=False)
    ax.text(0.78, n + 0.35, "tokens that step produces (measured)", va="center", fontsize=BASE - 1, color=INK2)
    save(fig, "breakeven")


# ------------------------------------------------------------------ same tests
def same_tests():
    per = lambda k: PR[k]["per_id"]
    b = per("s5d/r1_none_fp16kv/edit_b1")
    ids = sorted(b, key=lambda i: (b[i] != "pass", int(i)))
    rows = [("Plain decoding", "s5d/r1_none_fp16kv/edit_b1"), ("Prompt lookup, k = 8", "s5d/r1_ngram8_fp16kv/edit_b1"),
            ("Draft model, k = 2", "s5d/r1_draft2_fp16kv/edit_b1"), ("Clock locked, 1800 MHz", "s5f/r1_none_clk1800/edit_b1"),
            ("FP8 KV cache", "s5d/r1_none_fp8kv/edit_b1")]
    fig, ax = plt.subplots(figsize=(5.87, 1.6)); fig.subplots_adjust(left=0.22, right=0.89, top=0.80, bottom=0.03)
    n = len(rows)
    for r, (lab, key) in enumerate(rows):
        y = n - 1 - r; v = per(key); npass = 0
        for j, i in enumerate(ids):
            ok, was = v.get(i) == "pass", b[i] == "pass"
            npass += ok
            ax.add_patch(Rectangle((j + 0.1, y - 0.36), 0.8, 0.72, color=INK if ok else (RED if was else GRID), linewidth=0))
        ax.text(-1.5, y, lab, ha="right", va="center", fontsize=BASE)
        ax.text(len(ids) + 1.5, y, f"{npass} / {len(ids)}", ha="left", va="center", fontsize=BASE, fontweight="bold" if npass != 38 else "normal")
    nb = sum(1 for i in ids if b[i] == "pass")
    ax.text(len(ids) + 1.5, n - 0.25, "tests\npassed", ha="left", va="bottom", fontsize=BASE - 1.5, color=MUTED)
    for x, col, t in ((0, INK, "passes its tests"), (24, RED, "passed with plain decoding, fails here"), (72, GRID, "fails")):
        ax.add_patch(Rectangle((x, n + 0.05), 1.6, 0.5, color=col, linewidth=0, clip_on=False))
        ax.text(x + 2.3, n + 0.3, t, va="center", fontsize=BASE - 1, color=INK2)
    ax.plot([nb, nb], [-0.5, n - 0.5], color=MUTED, lw=0.6, linestyle=(0, (2, 2)))
    ax.set_xlim(0, len(ids)); ax.set_ylim(-0.6, n + 0.6); ax.axis("off")
    save(fig, "same_tests")


# ------------------------------------------------------------------ long context: FP8 and stacks
def longctx_stack():
    rows = [("FP8 KV cache", "none_fp8kv", FP8), ("Draft model, k = 2", "draft2_fp16kv", DRAFT),
            ("Draft + FP8", "draft2_fp8kv", INK2), ("Draft + FP8 + clock 1545 MHz", "draft2_fp8kv_clk1545", CLOCK)]
    fig, axes = plt.subplots(1, 2, figsize=(5.87, 1.55), sharey=True); fig.subplots_adjust(left=0.27, right=0.98, top=0.78, bottom=0.26, wspace=0.08)
    for ax, ph, t in ((axes[0], "ctx_b4_32k", "32k-token context, 4 requests"), (axes[1], "ctx_b16_16k", "16k-token context, 16 requests")):
        rr = [(lab, m(S["e3b"][c][ph]["J_vs_stock"]), ci(S["e3b"][c][ph]["J_vs_stock"]), col) for lab, c, col in rows]
        hbars(ax, rr, 1.35, lambda v: f"{v:.2f}×", ref_label="Eval 1 setup = 1.0")
        ax.set_title(t, fontsize=BASE, loc="left", fontweight="bold", color=INK, pad=11)
        ax.set_xlabel("energy per token (× Eval 1 setup)")
    axes[1].tick_params(labelleft=False)
    save(fig, "longctx_stack")


# ------------------------------------------------------------------ long context: kernel
def longctx_kernel():
    fig, axes = plt.subplots(1, 2, figsize=(5.87, 1.35), sharey=True); fig.subplots_adjust(left=0.10, right=0.99, top=0.84, bottom=0.22, wspace=0.06)
    for ax, ph, t in ((axes[0], "ctx_b16_16k", "16k-token context, 16 requests"), (axes[1], "ctx_b4_32k", "32k-token context, 4 requests (wide spread)")):
        ax.axhspan(1, 3.0, color=RED, alpha=0.06, zorder=0)
        for i, (sp, lab, col) in enumerate((("draft2", "draft model", DRAFT), ("ngram4", "prompt lookup", LOOKUP))):
            for j, (be, bl) in enumerate((("TRITON_ATTN", "Triton"), ("FLASHINFER", "FlashInfer"))):
                d = S["e3"][be][sp][ph]["J_ratio"]; x = i * 2.4 + j
                ax.bar(x, m(d), width=0.82, color=col, alpha=1.0 if j == 0 else 0.45, yerr=ci(d), error_kw=dict(ecolor=INK2, lw=0.8, capsize=0))
                ax.text(x, min(m(d) + ci(d), 2.55) + 0.06, f"{m(d) + 1e-9:.2f}×", ha="center", fontsize=BASE - 0.5,
                        bbox=dict(facecolor=BG, edgecolor="none", pad=0.4, alpha=0.85))
                ax.text(x, -0.1, bl, ha="center", va="top", fontsize=BASE - 1, color=INK2)
            ax.text(i * 2.4 + 0.5, -0.38, lab, ha="center", va="top", fontsize=BASE, color=INK)
        ax.axhline(1, color=INK2, lw=0.9, linestyle=(0, (3, 2)))
        ax.set_xticks([]); ax.set_xlim(-0.6, 4.3); ax.set_ylim(0, 3.0)
        ax.set_title(t, fontsize=BASE, loc="left", fontweight="bold", color=INK)
    axes[0].set_ylabel("energy per token (× plain\ndecoding, same kernel)")
    axes[0].text(4.25, 2.82, "dashed line: plain decoding (1.0); shaded: costs more energy", ha="right", va="top", fontsize=BASE - 1.5, color=RED)
    save(fig, "longctx_kernel")


# ------------------------------------------------------------------ kernel time
def kernel_time():
    rows = [("Triton, no speculation", "none_TRITON_ATTN"), ("Triton, draft model", "draft2_TRITON_ATTN"), ("FlashInfer, draft model", "draft2_FLASHINFER")]
    cls = [("attention", "attention", DRAFT, BG), ("gemm", "matrix multiplications", LOOKUP, BG), ("other", "other", QUIET, INK), ("norm", "", GRID, INK)]
    fig, ax = plt.subplots(figsize=(5.87, 1.3)); fig.subplots_adjust(left=0.23, right=0.98, top=0.76, bottom=0.28)
    for r, (lab, key) in enumerate(rows):
        y = len(rows) - 1 - r; left = 0
        bc = S["prof"]["nsys"][key]["by_class_pct"]
        for k, name, col, tc in cls:
            v = bc.get(k, 0)
            ax.barh(y, v, left=left, height=0.62, color=col, edgecolor=BG, linewidth=1)
            if v >= 6:
                ax.text(left + v / 2, y, f"{v:.1f}%", ha="center", va="center", fontsize=BASE - 0.5, color=tc, fontweight="bold")
            left += v
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_xlim(0, 100); ax.set_xlabel("share of GPU kernel time (%), 32k-token context × 4 requests")
    for x, (k, name, col, tc) in zip((0, 20, 52), cls[:3]):
        ax.add_patch(Rectangle((x, 3.0), 3, 0.32, color=col, clip_on=False))
        ax.text(x + 4, 3.16, name, va="center", fontsize=BASE - 0.5, color=INK2)
    ax.set_ylim(-0.5, 3.4)
    save(fig, "kernel_time")


# ------------------------------------------------------------------ combining levers: energy vs speed
def combine():
    e2 = lambda c: (m(S["e2"][c]["edit_b1"]["speed_ratio"]), m(S["e2"][c]["edit_b1"]["J_ratio"]))
    e4 = lambda sp, clk: (m(S["e4"][sp][clk]["speed_vs_600"]), m(S["e4"][sp][clk]["J_ratio_vs_600"]))
    pts = {"Plain decoding": ((1, 1), QUIET), "Clock 1800 MHz": (e4("none", "clk1800"), CLOCK), "Clock 1545 MHz": (e4("none", "clk1545"), CLOCK),
           "Draft k = 2": (e2("draft2_fp16kv"), DRAFT), "Draft k = 2 + clock 1800": (e4("draft2", "clk1800"), DRAFT),
           "Lookup k = 4": (e2("ngram4_fp16kv"), LOOKUP), "Lookup k = 4 + clock 1800": (e4("ngram4", "clk1800"), LOOKUP),
           "Lookup k = 8": (e2("ngram8_fp16kv"), LOOKUP)}
    fig, ax = plt.subplots(figsize=(3.45, 2.75)); fig.subplots_adjust(left=0.17, right=0.98, top=0.97, bottom=0.15)
    for a, b in (("Plain decoding", "Clock 1800 MHz"), ("Draft k = 2", "Draft k = 2 + clock 1800"), ("Lookup k = 4", "Lookup k = 4 + clock 1800")):
        ax.add_patch(FancyArrowPatch(pts[a][0], pts[b][0], arrowstyle="-|>", mutation_scale=8, color=CLOCK, lw=1.2, shrinkA=4, shrinkB=4))
    off = {"Plain decoding": (6, 3, "left"), "Clock 1800 MHz": (5, -10, "left"), "Clock 1545 MHz": (0, 7, "center"),
           "Draft k = 2": (6, 3, "left"), "Draft k = 2 + clock 1800": (6, -8, "left"), "Lookup k = 4": (6, 3, "left"),
           "Lookup k = 4 + clock 1800": (-6, -9, "right"), "Lookup k = 8": (-4, 6, "right")}
    for lab, ((x, y), col) in pts.items():
        hollow = "clock" in lab and not lab.startswith("Clock")
        ax.scatter([x], [y], s=26, color=BG if hollow else col, edgecolor=col, linewidth=1.3, zorder=4)
        dx, dy, ha = off[lab]
        ax.annotate(f"{lab}: {y:.2f}×", (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=BASE - 1.5, color=INK)
    ax.set_xlim(0.5, 3.5); ax.set_ylim(0.15, 1.12)
    ax.set_xlabel("speed (× plain decoding)"); ax.set_ylabel("energy per token (× plain decoding)")
    ax.text(3.45, 0.18, "better: lower and to the right", ha="right", fontsize=BASE - 1.5, color=MUTED)
    ax.axhline(1, color=GRID, lw=0.8); ax.axvline(1, color=GRID, lw=0.8)
    save(fig, "combine")


# ------------------------------------------------------------------ clock as bars (energy per token, speed printed on each bar)
def combine_bars():
    e2 = lambda c: (m(S["e2"][c]["edit_b1"]["J_ratio"]), m(S["e2"][c]["edit_b1"]["speed_ratio"]))
    e4 = lambda sp, clk: (m(S["e4"][sp][clk]["J_ratio_vs_600"]), m(S["e4"][sp][clk]["speed_vs_600"]))
    groups = [("Plain decoding", QUIET, [(1.0, 1.0), e4("none", "clk1800"), e4("none", "clk1545")]),
              ("Prompt lookup, k = 4", LOOKUP, [e2("ngram4_fp16kv"), e4("ngram4", "clk1800"), e4("ngram4", "clk1545")]),
              ("Draft model, k = 2", DRAFT, [e2("draft2_fp16kv"), e4("draft2", "clk1800"), e4("draft2", "clk1545")])]
    clocks = ["default\nclock", "1800\nMHz", "1545\nMHz"]
    alphas = [1.0, 0.62, 0.35]
    fig, ax = plt.subplots(figsize=(3.45, 2.75)); fig.subplots_adjust(left=0.17, right=0.99, top=0.95, bottom=0.30)
    for g, (gname, col, vals) in enumerate(groups):
        for j, (J, spd) in enumerate(vals):
            x = g * 3.6 + j
            ax.bar(x, J, width=0.86, color=col, alpha=alphas[j], edgecolor=col, linewidth=0.6)
            ax.text(x, J + 0.02, f"{J:.2f}×", ha="center", va="bottom", fontsize=BASE - 1, color=INK, fontweight="bold")
            ax.text(x, -0.03, clocks[j], ha="center", va="top", fontsize=BASE - 2.5, color=INK2)
            ax.text(x, -0.19, f"{spd:.1f}×", ha="center", va="top", fontsize=BASE - 2, color=INK)
        ax.text(g * 3.6 + 1, -0.30, gname, ha="center", va="top", fontsize=BASE - 1, color=INK, fontweight="bold")
    ax.text(-0.65, -0.19, "speed", ha="right", va="top", fontsize=BASE - 2.5, color=INK2)
    ax.axhline(1, color=INK2, lw=0.8, linestyle=(0, (3, 2)))
    ax.set_xticks([]); ax.set_xlim(-0.6, 9.8); ax.set_ylim(0, 1.15)
    ax.set_ylabel("energy per token (× plain decoding)")
    save(fig, "combine_bars")


# ------------------------------------------------------------------ prediction scorecard
def prediction_strip():
    names = {"E1-anchor-b1": "Model swap: decode energy", "E1-asym": "Model swap: prefill ÷ decode power",
             "E2-fp8-edit_b1": "FP8, short edits, 1 request", "E2-fp8-edit_b16": "FP8, short edits, 16 requests",
             "E3b-fp8-ctx_b4_32k": "FP8, 32k × 4 †", "E3b-fp8-ctx_b16_16k": "FP8, 16k × 16 †",
             "E3b-stack-ctx_b4_32k": "Draft × FP8 multiply, 32k × 4 †", "E3b-stack-ctx_b16_16k": "Draft × FP8 multiply, 16k × 16 †",
             "E3b-clock-ctx_b16_16k": "… × clock multiply, 16k × 16 †"}
    P = sorted([p for p in S["predictions"] if p["op"] == "within"], key=lambda p: list(names).index(p["id"]))
    fig, ax = plt.subplots(figsize=(5.87, 1.65)); fig.subplots_adjust(left=0.33, right=0.74, top=0.88, bottom=0.22)
    n = len(P)
    for i, p in enumerate(P):
        y = n - 1 - i; z = (p["measured"] - p["value"]) / p["tol"]; ok = abs(z) <= 1
        ax.add_patch(Rectangle((-1, y - 0.32), 2, 0.64, facecolor="#F3F2EE", edgecolor=INK2, linewidth=0.6))
        ax.scatter([z], [y], s=22, color=INK if ok else RED, zorder=3)
        ax.text(-2.1, y, names[p["id"]], ha="right", va="center", fontsize=BASE - 1)
        ax.text(2.1, y, f"{p['value']:g} ± {p['tol']:g} → {p['measured']:.3f}".replace("-", "−"), ha="left", va="center",
                fontsize=BASE - 1, color=INK if ok else RED)
    ax.axvline(0, color=GRID, lw=0.8, zorder=0)
    ax.set_xlim(-2, 2); ax.set_ylim(-0.6, n - 0.3); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xticks([-2, -1, 0, 1, 2]); ax.set_xticklabels(["−2", "−1", "0", "+1", "+2"])
    ax.set_xlabel("how far off: (measured − predicted) ÷ tolerance")
    ax.text(0, n - 0.2, "box = allowed range, written before the run", ha="center", va="bottom", fontsize=BASE - 1.5, color=MUTED)
    ax.text(2.1, n - 0.2, "predicted ± tolerance → measured", ha="left", va="bottom", fontsize=BASE - 1.5, color=MUTED)
    save(fig, "prediction_strip")


# ------------------------------------------------------------------ power trace (appendix)
def trace():
    fig, axes = plt.subplots(2, 1, figsize=(5.9, 2.3), sharex=True); fig.subplots_adjust(left=0.09, right=0.84, top=0.9, bottom=0.17, hspace=0.45)
    for ax, (cell, lab, col) in zip(axes, (("none_fp16kv", "plain decoding", QUIET), ("ngram8_fp16kv", "prompt lookup, k = 8", LOOKUP))):
        d = json.load(open(f"{R2}/s5d/raw/r1_{cell}.json")); ph = next(p for p in d["phases"] if p["name"] == "edit_b1")
        t, w = [], []
        for r in csv.DictReader(open(f"{R2}/s5d/traces/r1_{cell}.csv")):
            tt = float(r["t"])
            if ph["t_start"] <= tt <= ph["t_end"]:
                t.append(tt - ph["t_start"]); w.append(float(r["power_W"]))
        ax.fill_between(t, w, color=col, linewidth=0)
        ax.set_ylim(0, 300); ax.set_yticks([0, 300]); ax.set_yticklabels(["0", "300 W"])
        ax.text(0, 1.08, lab, transform=ax.transAxes, fontsize=BASE, fontweight="bold", va="bottom")
        jpe = m(S["e2"][cell]["edit_b1"]["J_per_edit"])
        ax.text(1.02, 0.5, f"{jpe:.0f} J\nper edit", transform=ax.transAxes, fontsize=BASE + 2, fontweight="bold", va="center")
        ax.text(t[-1] + 2, 250, f"{t[-1]:.0f} s", fontsize=BASE - 1, color=INK2, va="top")
    axes[1].set_xlim(0, 215); axes[1].set_xlabel("time while running all 105 edits (s)")
    save(fig, "trace")


if __name__ == "__main__":
    eval1_recap(); model_swap(); energy_per_edit(); energy_per_edit(bounds=True); breakeven(); same_tests()
    longctx_stack(); longctx_kernel(); kernel_time(); combine(); combine_bars(); prediction_strip(); trace()
