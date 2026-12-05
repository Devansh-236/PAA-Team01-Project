# Eval 3: the four Eval 2 feedback points, answered from data already on disk (no GPU).
#   F1  Is decode really where the energy goes?  -> prefill/decode energy share over prompt length x output length x batch
#   F2  Do slower settings still win once the host (CPU, DRAM, rest of the server) is counted?  -> break-even host power
#   F3  Do levers multiply?  -> every measured combination: product of single-lever ratios vs measured, and the mechanism
#   F4  Predict for a different GPU / KV-to-weight ratio  -> FP8 ratio as a function of KV bytes / weight bytes alone,
#       checked on 11 measured points, then predicted for other model sizes and GPUs (labelled as predictions)
#   python3 analysis/a9_eval3_feedback.py   -> docs/eval3/feedback.json, docs/eval3/feedback.md
import json, math, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "colab_g4"))
from policy import measured as M, model as Mo

data = M.load()
C = Mo.fit(data)
E1, E2 = data["eval1"], data["eval2"]
m = M._m
OUT = os.path.join(ROOT, "docs", "eval3")
res = {}


def ci_of(d):
    return (d or {}).get("ci95") if isinstance(d, dict) else None


# ------------------------------------------------------------------ F1: prefill vs decode -----------------------------------------
def e_dec(B, L):
    g = [r for r in C["decode_grid"]]
    Bs = sorted({r[0] for r in g})
    Bn = min(Bs, key=lambda x: abs(math.log2(x) - math.log2(B)))
    return Mo._interp_L([(r[1], r[2]) for r in g if r[0] == Bn], max(L, 2048))


def decode_share(L_in, L_out, B):
    pre = L_in * Mo._interp_L(C["prefill_J"], max(L_in, 2048))
    dec = L_out * e_dec(B, L_in + L_out / 2)
    return dec / (pre + dec), pre, dec


grid = []
for B in (1, 16, 32):
    for L_in in (512, 2048, 4096, 8192, 16384, 32000):
        for L_out in (16, 64, 256, 1024, 4096):
            s, pre, dec = decode_share(L_in, L_out, B)
            grid.append({"B": B, "L_in": L_in, "L_out": L_out, "decode_share": s})
cross = []
for B in (1, 16, 32):
    for L_in in (2048, 8192, 16384, 32000):
        pre = L_in * Mo._interp_L(C["prefill_J"], L_in)
        cross.append({"B": B, "L_in": L_in, "L_out_where_equal": pre / e_dec(B, L_in)})
cap = E1["stage2"]["capacity|fp16kv"]
cap_pre = 32000 * m(E1["stage2"]["ctx_b32_32k_fill|fp16kv"], "J_per_token")
cap_tot = m(cap, "J_per_token") * 256
edit_pre = 376 * Mo._interp_L(C["prefill_J"], 2048)
e2b = E2.get("e2b", {})
anchors = [
    {"what": "Eval 1 capacity run: 96 requests x 32k prompt, 256 output tokens each (end to end, measured)",
     "decode_share": 1 - cap_pre / cap_tot, "prefill_J_per_request": cap_pre, "total_J_per_request": cap_tot},
    {"what": "Eval 2 code edit, batch 1 (376-token median prompt, 544 J per edit measured)",
     "decode_share": 1 - edit_pre / 543.6, "prefill_J_per_request": edit_pre, "total_J_per_request": 543.6},
]
res["F1"] = {"grid": grid, "crossover": cross, "anchors": anchors,
             "note": "prefill J/token from Eval 1 fill phases (0.011 at 2k, 0.033 at 32k); decode J/token from Eval 1 stage 2 "
                     "(batch 1/16/32 x 2k/8k/32k). Shares are of GPU energy; decode levers act only on the decode share."}

# Amdahl: the best decode lever applied to a request whose decode share is s saves s x (1 - r)
res["F1"]["amdahl"] = [{"decode_share": s, "best_decode_lever_ratio": 0.30, "request_ratio": (1 - s) + s * 0.30} for s in (1.0, 0.9, 0.5, 0.2, 0.05)]

# ------------------------------------------------------------------ F2: host energy ---------------------------------------------
cells = data["cells"]["edit"][1]
base = data["base"]["edit_b1"]
J0, tok, tps0 = 543.6, base["out_tokens_per_request"], base["tok_per_s"]
rows = []
for k, c in cells.items():
    spec, kv, backend, clk = M.parse_key(k)
    if kv != "fp16":
        continue
    gpu = J0 * c["J_ratio"]
    sec = tok / (tps0 * c["speed_ratio"])
    rows.append({"cfg": f"{spec} @ {clk or 'default'}", "gpu_J_per_edit": gpu, "seconds_per_edit": sec,
                 "total_J_at": {str(P): gpu + P * sec for P in (0, 50, 100, 200, 300)}})
by = {r["cfg"]: r for r in rows}


def breakeven(slow, fast):
    a, b = by[slow], by[fast]
    dE = b["gpu_J_per_edit"] - a["gpu_J_per_edit"]      # GPU joules the slower setting saves
    dt = a["seconds_per_edit"] - b["seconds_per_edit"]   # seconds it adds
    return {"slower": slow, "faster": fast, "gpu_J_saved_by_slower": dE, "seconds_added": dt,
            "host_W_where_equal": dE / dt if dt > 0 else None}


pairs = [("none @ 1545", "none @ 1800"), ("ngram4 @ 1545", "ngram4 @ 1800"), ("draft2 @ 1545", "draft2 @ 1800"),
         ("draft4 @ default", "draft2 @ default"), ("none @ 1800", "none @ default"), ("draft2 @ 1800", "draft2 @ default")]
be = [breakeven(s, f) for s, f in pairs if s in by and f in by]
# the n-gram proposer runs on the CPU: how much CPU power would erase prompt lookup's GPU saving?
ng = by["ngram8 @ default"]
res["F2"] = {"rows": rows, "breakeven": be,
             "ngram_cpu": {"gpu_J_saved_per_edit": J0 - ng["gpu_J_per_edit"], "seconds_per_edit": ng["seconds_per_edit"],
                           "extra_cpu_W_to_erase_saving": (J0 - ng["gpu_J_per_edit"]) / ng["seconds_per_edit"]},
             "note": "Edits at batch 1 (Eval 2 E2/E4). Total = GPU energy + host power x wall time. RAPL was not available; host "
                     "power is swept. A slower setting wins only while host power is below its break-even."}

# ------------------------------------------------------------------ F3: do levers multiply? ---------------------------------------
L3 = []


def add(where, name, parts, measured, mci=None, corrected=None, why=""):
    prod = 1.0
    for p in parts:
        prod *= p[1]
    rel = None
    if mci is not None:
        rel = math.sqrt(sum(((p[2] or 0) / p[1]) ** 2 for p in parts) + (mci / measured) ** 2)
    L3.append({"where": where, "combination": name, "singles": {p[0]: p[1] for p in parts}, "product": prod, "measured": measured,
               "gap": measured / prod - 1, "gap_ci95": rel, "corrected": corrected,
               "gap_after_correction": (measured / corrected - 1) if corrected else None, "mechanism": why})


ed = data["cells"]["edit"][1]
K = M.key
for spec in ("ngram4", "draft2"):
    for clk in (1800, 1545):
        s, c0, sc = ed[K(spec)], ed[K("none", clock=clk)], ed[K(spec, clock=clk)]
        fam = M.spec_k(spec)[0]
        add("edit, batch 1 (Eval 2 E4)", f"{spec} x {clk} MHz", [(spec, s["J_ratio"], s["J_ci95"]), (f"{clk} MHz", c0["J_ratio"], c0["J_ci95"])],
            sc["J_ratio"], sc["J_ci95"], None,
            "draft-model steps stretch least under a lower clock (speed 0.97x at 1800 MHz vs 0.93x plain): consistent with "
            "kernel-launch-bound draft steps; to be confirmed by a timeline" if fam == "draft" else
            "prompt lookup's verify step behaves like a plain step: product holds")
s, f, sf = ed[K("ngram4")], ed[K("none", "fp8")], ed[K("ngram4", "fp8")]
add("edit, batch 1 (Eval 2 E2)", "ngram4 x FP8", [("ngram4", s["J_ratio"], s["J_ci95"]), ("FP8", f["J_ratio"], f["J_ci95"])], sf["J_ratio"], sf["J_ci95"],
    s["J_ratio"] * f["J_ratio"] * Mo.tau(4, s["accept"]) / Mo.tau(4, sf["accept"]),
    f"FP8 changes the model's outputs, so lookup acceptance falls ({s['accept']:.3f} -> {sf['accept']:.3f}); correcting for "
    "tokens per step closes the gap")
for ph, lab in (("ctx_b16_16k", "16k x 16"), ("ctx_b4_32k", "32k x 4")):
    d, f, df = E2["e3b"]["draft2_fp16kv"][ph], E2["e3b"]["none_fp8kv"][ph], E2["e3b"]["draft2_fp8kv"][ph]
    ad, adf = m(d, "accept_rate"), m(df, "accept_rate")
    add(f"long context {lab}, FlashInfer (Eval 2 E3b)", "draft2 x FP8",
        [("draft2", m(d, "J_ratio"), ci_of(d["J_ratio"])), ("FP8", m(f, "J_ratio"), ci_of(f["J_ratio"]))], m(df, "J_ratio"), ci_of(df["J_ratio"]),
        m(d, "J_ratio") * m(f, "J_ratio") * Mo.tau(2, ad) / Mo.tau(2, adf),
        f"FP8 shifts draft acceptance ({ad:.3f} -> {adf:.3f}); correcting for tokens per step")
    c1 = E2["e3b"]["draft2_fp8kv_clk1545"][ph]
    add(f"long context {lab}, FlashInfer (Eval 2 E3b)", "(draft2 x FP8) x 1545 MHz",
        [("draft2 x FP8", m(df, "J_ratio"), ci_of(df["J_ratio"])), ("1545 MHz (Eval 1, long context)", C["clock"]["long"]["none"]["1545"][0], None)],
        m(c1, "J_ratio"), ci_of(c1["J_ratio"]), None, "clock acts on power only: product holds")
s4, s3 = E1["stage4"], E1["stage3"]
d, f, df = s3["draft/fp16kv|serve_b1"], s3["none/fp8kv|serve_b1"], s3["draft/fp8kv|serve_b1"]
add("chat, batch 1 (Eval 1)", "draft2 x FP8", [("draft2", m(d, "J_ratio"), ci_of(d["J_ratio"])), ("FP8", m(f, "J_ratio"), ci_of(f["J_ratio"]))],
    m(df, "J_ratio"), ci_of(df["J_ratio"]), None, "short context: FP8 does nothing, product holds")
c1, c0 = s4["draft/fp8kv|clk1545|serve_b1"], s4["none/fp16kv|clk1545|serve_b1"]
add("chat, batch 1 (Eval 1)", "(draft2 x FP8) x 1545 MHz", [("draft2 x FP8", m(df, "J_ratio"), ci_of(df["J_ratio"])),
                                                          ("1545 MHz", m(c0, "J_ratio"), ci_of(c0["J_ratio"]))],
    m(c1, "J_ratio"), ci_of(c1["J_ratio"]), m(df, "J_ratio") * C["clock"]["short"]["draft"]["1545"][0],
    "same draft x clock interaction as on edits; using the draft-specific clock factor measured on edits (out of sample)")
f, c0, fc = s4["none/fp8kv|cap600|ctx_b16_16k"], s4["none/fp16kv|clk1545|ctx_b16_16k"], s4["none/fp8kv|clk1545|ctx_b16_16k"]
add("long context 16k x 16, Triton (Eval 1)", "FP8 x 1545 MHz", [("FP8", m(f, "J_ratio"), ci_of(f["J_ratio"])), ("1545 MHz", m(c0, "J_ratio"), ci_of(c0["J_ratio"]))],
    m(fc, "J_ratio"), ci_of(fc["J_ratio"]), None, "FP8 saves bytes but adds conversion work on the SMs, which a lower clock makes "
                                                    "relatively dearer: predicted sign (+), small")
res["F3"] = {"rows": L3, "note": "gap = measured / product - 1; ci95 combines the repeat-to-repeat intervals of the three cells "
                                  "(relative, in quadrature). 'corrected' replaces the product with a mechanism-based prediction."}

# ------------------------------------------------------------------ F4: KV-to-weight ratio -----------------------------------------
pts = []
for k, v in E1["stage2"].items():
    if k.endswith("|fp8kv") and k.startswith("ctx_b") and "fill" not in k and v.get("J_ratio_fp8"):
        n = k.split("|")[0]
        B = int(n.split("_")[1][1:])
        L = {"2k": 2048, "8k": 8192, "32k": 32000}[n.split("_")[2]]
        r = B * (L + 128) * Mo.KV_PER_TOKEN / Mo.W_BYTES
        pts.append({"source": f"Eval 1 stage 2 {n} (Triton, Qwen2.5-3B)", "kv_over_w": r, "measured": m(v, "J_ratio_fp8"),
                    "ci95": ci_of(v["J_ratio_fp8"])})
for ph, B, L in (("ctx_b16_16k", 16, 16000), ("ctx_b4_32k", 4, 32000)):
    v = E2["e3b"]["none_fp8kv"][ph]
    pts.append({"source": f"Eval 2 E3b {ph} (FlashInfer, Coder-3B)", "kv_over_w": B * L * Mo.KV_PER_TOKEN / Mo.W_BYTES,
                "measured": m(v, "J_ratio"), "ci95": ci_of(v["J_ratio"])})
for p in pts:
    r = p["kv_over_w"]
    p["bytes_model"] = (1 + r / 2) / (1 + r)
    p["with_overhead"] = p["bytes_model"] + C["fp8_delta"]
err = [abs(p["measured"] / p["with_overhead"] - 1) for p in pts]
MODELS = {"Qwen2.5-Coder-1.5B": (3.09e9, 28 * 2 * 2 * 128 * 2), "Qwen2.5-Coder-3B": (6.17e9, 36 * 2 * 2 * 128 * 2),
          "Qwen2.5-Coder-7B": (15.23e9, 28 * 2 * 4 * 128 * 2)}
pred = []
for mod, (W, kvt) in MODELS.items():
    for B, L in ((1, 2048), (16, 16000), (4, 32000), (32, 32000)):
        r = B * L * kvt / W
        pred.append({"model": mod, "batch": B, "context": L, "kv_over_w": r, "fp8_ratio_predicted": (1 + r / 2) / (1 + r) + C["fp8_delta"]})
GPUS = {"RTX PRO 6000 (96 GB, this GPU)": 96, "H100 / A100 80 GB": 80, "L40S (48 GB)": 48, "L4 (24 GB)": 24}
gp = []
for g, mem in GPUS.items():
    for mod, (W, kvt) in MODELS.items():
        kv_max = max(0.0, 0.9 * mem * 1e9 - W - 2e9)   # vLLM's 0.9 memory share, minus weights and ~2 GB activations
        r = kv_max / W
        gp.append({"gpu": g, "model": mod, "max_kv_over_w": r, "best_fp8_ratio_predicted": (1 + r / 2) / (1 + r) + C["fp8_delta"]})
res["F4"] = {"points": pts, "median_abs_err": sorted(err)[len(err) // 2], "max_abs_err": max(err), "fp8_delta": C["fp8_delta"],
             "model_size_predictions": pred, "gpu_predictions": gp,
             "note": "FP8 J/token ratio = (1 + r/2) / (1 + r) + delta, r = KV bytes / weight bytes (16-bit KV). The GPU enters only "
                     "through how large r can get (memory) and through delta; joules per byte cancel in the ratio. Model sizes and "
                     "other GPUs are PREDICTIONS, not measurements."}

os.makedirs(OUT, exist_ok=True)
json.dump(res, open(os.path.join(OUT, "feedback.json"), "w"), indent=1)

# ------------------------------------------------------------------ markdown ------------------------------------------------------
Lm = ["# Eval 3: the Eval 2 feedback, answered from existing data", "", "Generated by `python3 analysis/a9_eval3_feedback.py`.", "",
      "## F1. Is decode where the energy goes? It depends on the request", ""]
for a in anchors:
    Lm.append(f"- {a['what']}: decode = **{a['decode_share']:.0%}** of GPU energy "
              f"(prefill {a['prefill_J_per_request']:.0f} J of {a['total_J_per_request']:.0f} J per request).")
Lm += ["", "Output length at which decode energy equals prefill energy (below it, prefill dominates):", "",
       "| batch | prompt 2k | 8k | 16k | 32k |", "|---|---|---|---|---|"]
for B in (1, 16, 32):
    Lm.append(f"| {B} | " + " | ".join(f"{x['L_out_where_equal']:.0f}" for x in cross if x["B"] == B) + " |")
Lm += ["", "Decode share of GPU energy (rows: prompt tokens; columns: output tokens), batch 1 and batch 16:", ""]
for B in (1, 16):
    Lm += [f"**Batch {B}**", "", "| prompt \\ output | 16 | 64 | 256 | 1024 | 4096 |", "|---|---|---|---|---|---|"]
    for L_in in (512, 2048, 8192, 16384, 32000):
        Lm.append(f"| {L_in} | " + " | ".join(f"{g['decode_share']:.0%}" for g in grid if g["B"] == B and g["L_in"] == L_in) + " |")
    Lm.append("")
Lm += ["So the claim holds for chat and code edits at small batch (decode 90-99%) and fails for long prompts with short "
       "answers, and more so at large batch (batching shares the weight reads across requests, but each prompt must still be "
       "prefilled). The policy therefore carries a prefill term: on a prefill-heavy request, decode levers can save at most the "
       "decode share, and the clock (which also cuts prefill energy, 0.78x at 1545 MHz) becomes the useful lever.", "",
       "## F2. Do slower settings still win with the host counted?", "",
       "| slower setting | faster setting | GPU J saved per edit by the slower one | seconds added per edit | host power where they tie |",
       "|---|---|---|---|---|"]
for b in be:
    if b["gpu_J_saved_by_slower"] <= 0:
        hw = "never: the faster one also uses less GPU energy"
    else:
        hw = f"{b['host_W_where_equal']:.0f} W" if b["host_W_where_equal"] is not None else "slower one is not slower"
    Lm.append(f"| {b['slower']} | {b['faster']} | {b['gpu_J_saved_by_slower']:.1f} | {b['seconds_added']:.2f} | {hw} |")
ngc = res["F2"]["ngram_cpu"]
Lm += ["", f"A slower setting wins only while the server's host power is below the tie point. A typical GPU server's host (CPUs, "
       f"DRAM, fans) draws 100-300 W. So: locking the clock at 1800 MHz still wins against the default clock up to ~500 W of host "
       f"power, but 1545 MHz (vs 1800) and draft k = 4 (vs k = 2) stop winning above 24-40 W: with the host counted, prefer 1800 MHz "
       f"and k = 2. Prompt lookup's proposer runs on the CPU: to erase "
       f"its GPU saving ({ngc['gpu_J_saved_per_edit']:.0f} J per edit over {ngc['seconds_per_edit']:.2f} s) the CPU would need "
       f"**{ngc['extra_cpu_W_to_erase_saving']:.0f} W extra**, which one proposer thread cannot draw. The policy has a whole-system "
       "mode (host power as an input); with 100-300 W it moves from 1545 to 1800 MHz (docs/eval3/sim_results.md).", "",
       "## F3. Do levers multiply?", "",
       "| where | combination | product of single ratios | measured | gap | gap 95% interval | mechanism-corrected | gap after | mechanism |",
       "|---|---|---|---|---|---|---|---|---|"]
for r in L3:
    ci = f"± {r['gap_ci95']:.1%}" if r["gap_ci95"] is not None else "-"
    co = f"{r['corrected']:.3f}" if r["corrected"] else "-"
    ga = f"{r['gap_after_correction']:+.1%}" if r["gap_after_correction"] is not None else "-"
    Lm.append(f"| {r['where']} | {r['combination']} | {r['product']:.3f} | {r['measured']:.3f} | {r['gap']:+.1%} | {ci} | {co} | {ga} | {r['mechanism']} |")
Lm += ["", "Reading: levers multiply when each changes only its own factor of J/token = power x time per step / tokens per step. "
       "They do not when one lever also moves another's factor: FP8 changes acceptance (tokens per step), and a lower clock "
       "stretches draft-model steps less than plain ones. Both gaps shrink once that second effect is put in.", "",
       "## F4. Predicting for other GPUs and model sizes from the KV-to-weight ratio", "",
       f"FP8 J/token ratio = (1 + r/2)/(1 + r) + {C['fp8_delta']:.3f}, r = KV bytes / weight bytes. Against {len(pts)} measured points "
       f"(two kernels, two models, r from 0.01 to 6): median error {res['F4']['median_abs_err']:.1%}, max {res['F4']['max_abs_err']:.1%}.", "",
       "| measured point | r = KV / weights | measured | bytes model + overhead |", "|---|---|---|---|"]
for p in sorted(pts, key=lambda p: p["kv_over_w"]):
    Lm.append(f"| {p['source']} | {p['kv_over_w']:.2f} | {p['measured']:.3f} | {p['with_overhead']:.3f} |")
Lm += ["", "**Predictions (not measured):** model sizes on this GPU", "", "| model | batch x context | r | predicted FP8 ratio |", "|---|---|---|---|"]
for p in pred:
    Lm.append(f"| {p['model']} | {p['batch']} x {p['context']} | {p['kv_over_w']:.2f} | {p['fp8_ratio_predicted']:.3f} |")
Lm += ["", "**Predictions (not measured):** the most FP8 can save on other GPUs (KV cache filling the memory left after the weights)", "",
       "| GPU | model | largest r | best predicted FP8 ratio |", "|---|---|---|---|"]
for p in gp:
    Lm.append(f"| {p['gpu']} | {p['model']} | {p['max_kv_over_w']:.1f} | {p['best_fp8_ratio_predicted']:.3f} |")
open(os.path.join(OUT, "feedback.md"), "w").write("\n".join(Lm) + "\n")
print("\n".join(Lm))
