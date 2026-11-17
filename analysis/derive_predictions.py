# Derive the pre-registered Eval 2 predictions from the Eval 1 G4 results (results/rtxpro6000_g4/summary.json).
#   python3 analysis/derive_predictions.py        -> docs/eval2/predictions.json (+ printed derivations)
# Written and committed BEFORE the Eval 2 run, so every Eval 2 slide can say "we predicted X because of Y; we measured Z".
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = json.load(open(f"{ROOT}/results/rtxpro6000_g4/summary.json"))
mean = lambda d: d["mean"] if isinstance(d, dict) else d
s3 = lambda cell, ph, k: mean(S["stage3"][f"{cell}|{ph}"][k])


def tau(alpha, k):
    """Expected tokens per speculative step when each drafted token is accepted independently with probability alpha."""
    return sum(alpha ** i for i in range(k + 1))


def alpha_from_accept_rate(rate, k):
    """vLLM's acceptance rate = accepted / drafted = sum_{i=1..k} alpha^i / k; solve for alpha by bisection."""
    lo, hi = 0.0, 0.999
    for _ in range(60):
        a = (lo + hi) / 2
        lo, hi = (a, hi) if sum(a ** i for i in range(1, k + 1)) / k < rate else (lo, a)
    return (lo + hi) / 2


out, P = [], lambda **kw: out.append(kw)
print("== Calibration from Eval 1 (Qwen2.5-3B + 0.5B draft, chat prompts, batch 1, RTX PRO 6000) ==")

# ---- draft model: cost of one speculative step, in units of one plain decode step ----
acc_d, spd_d, J_d = s3("draft/fp16kv", "serve_b1", "accept_rate"), s3("draft/fp16kv", "serve_b1", "tps_ratio"), s3("draft/fp16kv", "serve_b1", "J_ratio")
a_d = alpha_from_accept_rate(acc_d, 2)
t_d = tau(a_d, 2)
step_time = t_d / spd_d                    # time of one draft+verify step / time of one plain decode step
c = (step_time - 1) / 2                     # one draft step relative to one target step (k = 2)
pwr = J_d * spd_d                           # power ratio (J = P x t)
p_d = (pwr * step_time - 1) / (2 * c)       # draft-step power relative to target-step power
e_step = lambda k: 1 + k * c * p_d          # energy of one draft+verify step, in plain-decode-step units
print(f"draft k=2: accept {acc_d:.3f} -> alpha {a_d:.3f}, tokens/step {t_d:.2f}; speed {spd_d:.3f} -> step costs {step_time:.2f} decode steps")
print(f"  => one 0.5B draft step = {c:.2f} x a 3B step in TIME (latency-bound, not 0.16x as bytes would say); power ratio {pwr:.3f};"
      f" draft-step power {p_d:.2f} x target; energy per spec step e(k) = 1 + k*{c * p_d:.3f}")

# ---- n-gram: proposer runs on the CPU; the step costs about one decode step ----
acc_n, spd_n, J_n = s3("ngram/fp16kv", "serve_b1", "accept_rate"), s3("ngram/fp16kv", "serve_b1", "tps_ratio"), s3("ngram/fp16kv", "serve_b1", "J_ratio")
t_n = tau(alpha_from_accept_rate(acc_n, 4), 4)
e_ng = J_n * t_n
print(f"ngram k=4: accept {acc_n:.3f} -> tokens/step {t_n:.2f}; J {J_n:.3f} -> energy per n-gram step {e_ng:.2f} decode-step units")

MODEL = {"draft_c": c, "draft_p": p_d, "e_step": {"draft2": e_step(2), "draft4": e_step(4), "ngram4": e_ng, "ngram8": e_ng}}
print("Energy model: J/token ratio = e_step / (mean accepted tokens per step, measured by vLLM). e_step =",
      {k: round(v, 3) for k, v in MODEL["e_step"].items()})

# ---- E1: model swap ----
P(id="E1-anchor-b1", experiment="E1", metric="e1.coder_vs_qwen.decode_b1_J.mean", op="within", value=1.0, tol=0.03,
  why="Coder-3B and Qwen2.5-3B have identical shapes, so each decode step moves the same 6.17 GB")
P(id="E1-asym", experiment="E1", metric="e1.coder.ratio_prefill_decode_b1.mean", op="within",
  value=round(mean(S["stage1"]["ratios"]["prefill/decode_b1"]), 3), tol=0.15, why="POLCA asymmetry is set by the cap and decode power, not the weights' values")

# ---- E2: code edits ----
P(id="E2-ngram-accept", experiment="E2", metric="e2.ngram4_fp16kv.edit_b1.accept_rate.mean", op=">=", value=0.5,
  why="an edited file copies most of its input, so prompt-lookup drafts hit (chat: 0.03)")
for k_name, spec in (("ngram4", "ngram4_fp16kv"),):
    P(id="E2-ngram-J", experiment="E2", metric=f"e2.{spec}.edit_b1.J_ratio.mean", op="<=", value=0.6,
      why=f"J = e_step/tokens-per-step = {e_ng:.2f}/tau; acceptance >= 0.5 at k=4 means >= 3 tokens/step -> model ~{e_ng / 3:.2f}; "
          "0.6 leaves room for a costlier 5-token verify and bursty (all-or-nothing) acceptance")
for k in (2, 4):
    # Coder-0.5B on edits should accept at least as often as on chat (alpha >= chat alpha)
    j = e_step(k) / tau(a_d, k)
    P(id=f"E2-draft{k}-J", experiment="E2", metric=f"e2.draft{k}_fp16kv.edit_b1.J_ratio.mean", op="<=", value=round(j + 0.03, 3),
      why=f"same per-step cost as on chat, alpha >= chat alpha {a_d:.2f} -> J <= {j:.3f} (+0.03 noise)")
k4_better_alpha = next(a / 100 for a in range(1, 100) if e_step(4) / tau(a / 100, 4) < e_step(2) / tau(a / 100, 2))
print(f"draft k=4 beats k=2 only when alpha > {k4_better_alpha:.2f}")
ctx_tokens = 550        # CanItEdit: ~400-token prompt + ~300-token answer -> ~550 tokens of context on average while decoding
W, kv_tok = 6.17e9, 36 * 2 * 2 * 128 * 2
for B, ph_ in ((1, "edit_b1"), (16, "edit_b16")):
    kvw = B * ctx_tokens * kv_tok / W
    pred = (1 + kvw / 2) / (1 + kvw)
    P(id=f"E2-fp8-{ph_}", experiment="E2", metric=f"e2.none_fp8kv.{ph_}.J_ratio.mean", op="within", value=round(pred, 3), tol=0.03,
      why=f"bytes model: KV/weights = {kvw:.3f} at batch {B}; FP8 halves only the KV bytes -> {pred:.3f}")
P(id="E2-lossless", experiment="E2", metric="e2.ngram4_fp16kv.edit_b1.lossless.mean", op=">=", value=0.8,
  why="greedy speculation with FP16 KV is lossless up to numerics (chat: 0.84)")

# ---- E3: long-context slowdown ----
P(id="E3-triton-reproduces", experiment="E3", metric="e3.TRITON_ATTN.draft2.ctx_b4_32k.J_ratio.mean", op=">=", value=1.5,
  why="Eval 1: 2.04x on Triton at 32k x 4; the kernel is the same, only the text changes")
P(id="E3-flashinfer-fixes", experiment="E3", metric="e3.FLASHINFER.draft2.ctx_b4_32k.J_ratio.mean", op="<=", value=1.0,
  why="hypothesis: the slowdown is Triton's multi-query (verify) attention path, which FlashInfer does not share")

# ---- E4: stacking ----
for spec, j600 in (("draft2", e_step(2) / tau(a_d, 2)), ("ngram4", 0.55)):   # ngram4: midpoint of model ~0.36 and bound 0.6, rounded up
    for clk, cr in (("clk1545", mean(S["stage1b"]["clk1545|decode_b1"]["J_ratio"])), ("clk1800", mean(S["stage1b"]["clk1800|decode_b1"]["J_ratio"]))):
        P(id=f"E4-{spec}-{clk}", experiment="E4", metric=f"e4.{spec}.{clk}.J_ratio_vs_600.mean", op="<=", value=round(j600 * cr + 0.05, 3),
          why=f"clock cuts power, speculation cuts steps: J multiplies -> {j600:.2f} x {cr:.3f} = {j600 * cr:.3f} (+0.05)")

# ---- E5: FP8 scales ----
P(id="E5-fp8-default-32k", experiment="E5", metric="e5.fp8kv.ratio_vs_fp16.ppl_long_32000", op=">=", value=1.10,
  why="Eval 1 measured x1.24 at 32k on books with default (unit) scales")
P(id="E5-fp8calc-32k", experiment="E5", metric="e5.fp8calc.ratio_vs_fp16.ppl_long_32000", op="<=", value=1.03,
  why="computed per-tensor scales use FP8's range instead of clipping/flushing -> near-FP16 quality")

# ---- E3b: best long-context stack on FlashInfer (added 2026-11-17 after E3 started; see predictions.md note) ----
s4 = lambda k: mean(S["stage4"][k]["J_ratio"])
clk_lc = s4("none/fp8kv|clk1545|ctx_b16_16k") / s4("none/fp8kv|cap600|ctx_b16_16k")
MODEL["long_ctx_clock_factor_1545"] = clk_lc
print(f"long-context clock factor at 1545 MHz (Eval 1 stage 4, none/fp8, ctx_b16_16k): {clk_lc:.3f}")
for phase, B, L_ in (("ctx_b4_32k", 4, 32000), ("ctx_b16_16k", 16, 16000)):
    kvw = B * L_ * kv_tok / W
    pred = (1 + kvw / 2) / (1 + kvw)
    P(id=f"E3b-fp8-{phase}", experiment="E3b", metric=f"e3b.none_fp8kv.{phase}.J_ratio.mean", op="within", value=round(pred, 3), tol=0.06,
      why=f"bytes model on FlashInfer: KV/weights = {kvw:.2f}; FP8 halves only the KV bytes -> {pred:.3f} (Eval 1 Triton: 0.80 / 0.715)")
    P(id=f"E3b-stack-{phase}", experiment="E3b", metric=f"e3b.draft2_fp8kv.{phase}.stack_error", op="within", value=0.0, tol=0.10,
      why="speculation cuts steps, FP8 cuts bytes per step: J ratios multiply (draft x FP8) to within 10%")
P(id="E3b-clock-ctx_b16_16k", experiment="E3b", metric="e3b.draft2_fp8kv_clk1545.ctx_b16_16k.stack_error", op="within", value=0.0, tol=0.10,
  why=f"a locked clock cuts power independently: x{clk_lc:.3f} (Eval 1 long-context factor) to within 10%")

# ---- E5-lite: FP8 KV with layers 0, 1, 34, 35 in FP16 ----
P(id="E5lite-skip-32k", experiment="E5-lite", metric="e5.skip_recovered.ppl_long_32000", op=">=", value=0.5,
  why="H1: FP8's long-context error is concentrated in the boundary layers -> keeping 4/36 in FP16 removes >= half the excess "
      "(H0, error spread evenly: ~4/36 = 0.11)")

os.makedirs(f"{ROOT}/docs/eval2", exist_ok=True)
json.dump(out, open(f"{ROOT}/docs/eval2/predictions.json", "w"), indent=1)
json.dump(MODEL, open(f"{ROOT}/docs/eval2/spec_energy_model.json", "w"), indent=1)
print(f"\n{len(out)} predictions -> docs/eval2/predictions.json")
for p in out:
    print(f"  {p['id']:<22} {p['metric']} {p['op']} {p['value']}" + (f" ± {p['tol']}" if p.get("tol") else "") + f"   [{p['why']}]")
