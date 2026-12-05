# Figures for the Eval 3 Beamer talk (slides/eval3/Team01_Evaluation3.tex).
#   python3 analysis/eval3_beamer_figs.py   -> figures/eval3/beamer/*.pdf
# Every value is read from the result files (no hand-typed numbers):
#   results/rtxpro6000_g4_eval3b/summary_eval3b.json  (grid, mix, prefill)  and  .../s6c (closed loop)
# Same rules as the Eval 2 figures: direct labels, a labelled reference line for ratios, colour = meaning.
import glob, json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{ROOT}/colab_g4")
from policy import sim as Sim          # noqa: E402
from analyze_eval3 import ph           # noqa: E402

D2 = f"{ROOT}/results/rtxpro6000_g4_eval3b"
OUT = f"{ROOT}/figures/eval3/beamer"
S2 = json.load(open(f"{D2}/summary_eval3b.json"))

INK, INK2, MUTED, QUIET, BG = "#0B0B0B", "#52514E", "#8A8984", "#C8C7C2", "#FFFFFF"
POLICY, FIXED, ORACLE, RED, CLOCK, FI = "#2A78D6", "#B9B8B3", "#18212B", "#E34948", "#1BAF7A", "#EB6834"
BASE = 8
plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": BASE, "axes.labelsize": BASE, "xtick.labelsize": BASE - 0.5,
    "ytick.labelsize": BASE - 0.5, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": INK,
    "axes.edgecolor": QUIET, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.6, "xtick.major.size": 2.5, "ytick.major.size": 0, "pdf.fonttype": 42,
})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", f"figures/eval3/beamer/{name}.pdf")


# ---------------------------------------------------------------- 1. headline: policy vs best single setting vs oracle
def headline():
    G = S2["grid"]
    cfgs = sorted({k.split("|")[2] for k in G})
    fig, ax = plt.subplots(figsize=(4.1, 2.25))
    w, labels = 0.26, []
    for i, m in enumerate(S2["mix"]):
        mix, B = Sim.MIXES[m["mix"]], m["B"]
        # best single setting from all 30 measured, allowed to break the latency target (the fairest baseline)
        best = min(sum(wt * G[f"{t}|{Sim.batch_of(t, B)}|{cs}"]["J"] for t, wt in mix.items()) for cs in cfgs)
        x = i + (0.35 if B == 16 else 0) + (i // 2) * 0.35
        for dx, v, col in ((-w, best, FIXED), (0, m["policy"], POLICY), (w, m["oracle"], ORACLE)):
            ax.bar(x + dx, v, width=w * 0.92, color=col, zorder=2)
        ax.text(x, m["policy"] + 0.02, f"{m['policy']:.2f}", ha="center", va="bottom", fontsize=BASE - 1, color=POLICY,
                fontweight="bold")
        ax.text(x - w, best + 0.02, f"{best:.2f}", ha="center", va="bottom", fontsize=BASE - 2, color=INK2)
        labels.append((x, f"{'1' if B == 1 else '16'}"))
        if B == 1:
            ax.text(x + 0.5 + 0.17, -0.2, m["mix"].split(" ", 1)[1], ha="center", va="top", fontsize=BASE - 0.5, color=INK)
    ax.set_xticks([l[0] for l in labels]); ax.set_xticklabels([l[1] for l in labels], fontsize=BASE - 1.5)
    ax.axhline(1.0, color=INK2, lw=0.9, ls=(0, (3, 2)), zorder=1)
    ax.text(labels[-1][0] + 0.45, 1.0, "stock vLLM = 1.0", ha="right", va="bottom", fontsize=BASE - 1, color=INK2)
    ax.set_ylim(0, 1.12); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("GPU energy per request\n(relative to stock)")
    ax.text(-0.75, -0.105, "batch", ha="left", va="center", fontsize=BASE - 1.5, color=MUTED)
    for lab, col, xx in (("best single setting", FIXED, 0.0), ("our policy", POLICY, 0.37), ("measured oracle", ORACLE, 0.62)):
        ax.add_patch(plt.Rectangle((xx, 1.07), 0.025, 0.035, transform=ax.transAxes, color=col, clip_on=False))
        ax.text(xx + 0.035, 1.087, lab, transform=ax.transAxes, va="center", fontsize=BASE - 1, color=INK)
    save(fig, "headline")


# ---------------------------------------------------------------- 2. prefill: energy per token vs prompt length (batch 1)
def prefill():
    P = [r for r in S2["prefill"] if r["B"] == 1]
    series = [("Triton", "default", "stock (Triton, default clock)", INK2, "-"),
              ("Triton", "1545", "clock locked at 1545 MHz", CLOCK, "-"),
              ("FI", "default", "FlashInfer kernel", FI, "-"),
              ("FI", "1545", "FlashInfer + 1545 MHz", POLICY, "-")]
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    Ls = sorted({r["L"] for r in P})
    for be, clk, lab, col, ls in series:
        ys = [next(r["J_ratio"] for r in P if r["L"] == L and r["backend"] == be and r["clock"] == clk) for L in Ls]
        ax.plot(range(len(Ls)), ys, color=col, ls=ls, marker="o", ms=3.2, zorder=3)
        ax.text(len(Ls) - 1 + 0.12, ys[-1], f"{lab}  {ys[-1]:.2f}", va="center", fontsize=BASE - 1, color=col)
    ax.set_xticks(range(len(Ls))); ax.set_xticklabels([f"{L // 1000}k" if L > 2048 else "2k" for L in Ls])
    ax.set_xlim(-0.2, len(Ls) - 0.8 + 0.6)
    ax.set_ylim(0.3, 1.1); ax.set_xlabel("prompt length (tokens), one request")
    ax.set_ylabel("prefill energy per token\n(stock = 1.0; lower is better)")
    save(fig, "prefill")


# ---------------------------------------------------------------- 3. live correction: J per request per window
def closed_loop():
    CL = json.load(open(f"{D2}/s6c/controller_log.json"))
    C6 = {}
    for p in glob.glob(f"{D2}/s6c/raw/*.json"):
        r = json.load(open(p))
        if r.get("ok"):
            C6[os.path.basename(p)[:-5]] = r
    st = next(r for k, r in C6.items() if k.startswith("static_"))
    fig, ax = plt.subplots(figsize=(4.5, 2.2))
    ax.axvspan(4.5, 10.5, color="#F5F4F0", zorder=0)
    ax.text(7.5, 372, "traffic drifts:\nanswers stop copying the prompt", ha="center", va="top", fontsize=BASE - 1.5, color=INK2)
    for row in CL:
        w = row["window"]
        J = ((row.get("energy_J") or 0) + (row.get("probe_energy_J") or 0)) / row["requests"]
        col = POLICY if row["choice"].startswith("ngram") else FI
        ax.bar(w, J, width=0.7, color=col, zorder=2)
        sp = ph(st, f"window_{w:02d}")
        if row["traffic"] == "drift" and sp.get("energy_J"):
            ax.plot([w - 0.38, w + 0.38], [sp["energy_J"] / sp["requests"]] * 2, color=INK, lw=1.4, zorder=3)
    # where the policy switched (read from the log, not typed in)
    ch = [row["choice"].split("/")[0] for row in CL]
    for w in range(1, len(CL)):
        if ch[w][:5] != ch[w - 1][:5]:
            J = ((CL[w].get("energy_J") or 0) + (CL[w].get("probe_energy_J") or 0)) / CL[w]["requests"]
            lab = "switches to\ndraft model" if ch[w].startswith("draft") else "back to\nprompt lookup"
            ax.annotate(lab, (w, J + 4), xytext=(w, J + 58), ha="center", va="bottom", fontsize=BASE - 1.5, color=INK,
                        arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8, shrinkA=0, shrinkB=0, mutation_scale=7))
    ax.set_xticks(range(len(CL))); ax.set_xlim(-0.6, len(CL) - 0.4); ax.set_ylim(0, 380)
    ax.set_xlabel("window (16 requests each)"); ax.set_ylabel("GPU energy per request (J)")
    for lab, col, xx in (("prompt lookup", POLICY, 0.0), ("draft model", FI, 0.22)):
        ax.add_patch(plt.Rectangle((xx, 1.04), 0.022, 0.05, transform=ax.transAxes, color=col, clip_on=False))
        ax.text(xx + 0.03, 1.065, lab, transform=ax.transAxes, va="center", fontsize=BASE - 1, color=INK)
    ax.plot([0.42, 0.47], [1.065] * 2, transform=ax.transAxes, color=INK, lw=1.4, clip_on=False)
    ax.text(0.48, 1.065, "no correction (same requests)", transform=ax.transAxes, va="center", fontsize=BASE - 1, color=INK)
    save(fig, "closed_loop")


# ---------------------------------------------------------------- 4. eco mode: FP8 perplexity cost grows with context
def eco_quality():
    q = {kv: json.load(open(f"{D2}/s6e/raw/ppl_FI_{kv}.json")) for kv in ("fp16kv", "fp8kv")}
    rows = []
    for name, key, lab in (("ppl_wikitext2", "ppl", "short text (WikiText)"), ("ppl_long_8192", "ppl", "8k-token code file"),
                           ("ppl_long_16000", "ppl", "16k-token code file"),
                           ("ppl_long_16000", "ppl_tail", "16k file, last 1k tokens")):
        a, b = ph(q["fp16kv"], name)[key], ph(q["fp8kv"], name)[key]
        rows.append((lab, 100 * (b / a - 1)))
    fig, ax = plt.subplots(figsize=(3.3, 1.55))
    ys = list(range(len(rows)))[::-1]
    for y, (lab, v) in zip(ys, rows):
        ax.barh(y, v, height=0.62, color="#C98900" if v < 30 else RED, zorder=2)
        ax.text(v + 1.2, y, f"+{v:.1f}%", va="center", fontsize=BASE - 0.5, color=INK, fontweight="bold")
    ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, 62); ax.set_xticks([]); ax.spines["bottom"].set_visible(False); ax.spines["left"].set_color(QUIET)
    ax.set_xlabel("perplexity increase with FP8 (higher = worse)", fontsize=BASE - 1, color=INK2)
    save(fig, "eco_quality")


if __name__ == "__main__":
    headline(); prefill(); closed_loop(); eco_quality()
