# Figures for the project page (docs/index.html), as SVG in docs/static/figures/.
#   python3 analysis/project_page_figs.py
# Reuses the chart code of the talks unchanged (a1/a2 for Eval 1, e_figs for Eval 2, eval3_beamer_figs for Eval 3), so every
# value still comes from results/. Only the look changes for the web page:
#   * figure titles are dropped (the page's captions carry the message);
#   * a white surface, cool neutral greys, and a categorical palette without orange, checked with the dataviz validator
#     (blue, magenta, green, violet: all adjacent pairs pass for normal and colour-blind vision, all >= 3:1 on white).
import os, re, runpy, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{ROOT}/docs/static/figures"
sys.path.insert(0, f"{ROOT}/analysis")

# old colour -> page colour (lower-case hex, as matplotlib writes it into the SVG)
SWAP = {
    "#2a78d6": "#257de0",   # slot 1 blue: prompt lookup / the policy / power cap
    "#eb6834": "#e24d8b",   # slot 2 (was orange) -> magenta: draft model / locked clock (Eval 1) / FlashInfer (Eval 3)
    "#1baf7a": "#008a17",   # slot 3 green: locked clock
    "#eda100": "#6a4ce2",   # slot 4 (was yellow) -> violet: FP8 KV
    "#c98900": "#ee7fac",   # eco chart, smaller perplexity increases (larger ones stay red)
    "#e34948": "#dc3c3d",   # red: worse than stock / large quality loss
    "#fcfcfb": "#ffffff",   # surface
    "#f5f4f0": "#eef2f7",   # shaded span in the closed-loop chart
}


def cool_grey(h):
    """Warm, near-neutral greys -> a cool neutral of the same lightness. Leaves black and white alone."""
    r, g, b = (int(h[i:i + 2], 16) for i in (1, 3, 5))
    if max(r, g, b) - min(r, g, b) > 16 or min(r, g, b) < 16 or max(r, g, b) > 250:
        return h
    L = round(0.299 * r + 0.587 * g + 0.114 * b)
    c = lambda v: max(0, min(255, v))
    return "#%02x%02x%02x" % (c(L - 5), c(L - 1), c(L + 7))


def recolour(svg):
    svg = re.sub(r"#[0-9a-fA-F]{6}\b", lambda m: SWAP.get(m.group(0).lower(), m.group(0).lower()), svg)
    return re.sub(r"#[0-9a-f]{6}\b", lambda m: m.group(0) if m.group(0) in SWAP.values() else cool_grey(m.group(0)), svg)


def save(fig, name):
    if fig._suptitle is not None:
        fig._suptitle.set_text("")
    if len(fig.axes) == 1:
        fig.axes[0].set_title("")
    os.makedirs(OUT, exist_ok=True)
    p = f"{OUT}/{name}.svg"
    fig.savefig(p, format="svg", bbox_inches="tight", pad_inches=0.04, metadata={"Date": None})
    plt.close(fig)
    svg = recolour(open(p).read())
    open(p, "w").write(svg)
    print("wrote", os.path.relpath(p, ROOT))


plt.rcParams["svg.hashsalt"] = "team01"      # stable ids, so re-running gives the same files

# Eval 1 and 2 (shared _style)
import _style                                 # noqa: E402
_style.save = save
runpy.run_path(f"{ROOT}/analysis/a1_power_trace.py")
runpy.run_path(f"{ROOT}/analysis/a2_cap_vs_clock.py")
import e_figs                                 # noqa: E402
e_figs.save = save
e_figs.j_per_edit()
e_figs.backends()

# Eval 3 (its own style)
import eval3_beamer_figs as e3                # noqa: E402
e3.save = save
e3.headline(); e3.prefill(); e3.closed_loop(); e3.eco_quality()
