# A7: one canonical baseline per GPU, with everything that differs between them stated once (docs/eval2/baselines.md).
# Rule for slides: compare optimisations only against the baseline of the SAME grid (same GPU, backend, vLLM, workload).
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = f"{ROOT}/results"
m = lambda x: x.get("mean") if isinstance(x, dict) else x
rows = []
for gpu, path in (("L40S (350 W)", "l40s_turing/runs/baseline_3b_fp16_l40s_v1"), ("RTX PRO 5000 (300 W)", "rtxpro5000/runs/baseline_3b_fp16_rtxpro5000_v2")):
    S = json.load(open(f"{R}/{path}/summary.json"))
    eng = S.get("engine_setup") if isinstance(S.get("engine_setup"), dict) else {"backend": S.get("engine_setup")}
    pr, d1 = S["phases"]["prefill_2k"], S["phases"]["decode_b1"]
    rows.append([gpu, "Qwen2.5-3B-Instruct FP16", f"vLLM {S.get('vllm_version')}", "FLASH_ATTN (vLLM default)",
                 str(len(S.get("repeats_used") or [])), f"{m(pr['steady_W']):.0f}", f"{m(d1['steady_W']):.0f}", f"{m(d1['J_per_token']):.3f}",
                 f"{m(pr['steady_W']) / m(d1['steady_W']):.2f}", f"results/{path}/summary.json"])
G = json.load(open(f"{R}/rtxpro6000_g4/summary.json"))["stage1"]
rows.append(["RTX PRO 6000 (600 W)", "Qwen2.5-3B-Instruct FP16", "vLLM 0.32.0", "TRITON_ATTN (pinned)", "5",
             f"{m(G['phases']['prefill_2k']['steady_W']):.0f}", f"{m(G['phases']['decode_b1']['steady_W']):.0f}",
             f"{m(G['phases']['decode_b1']['J_per_token']):.3f}", f"{m(G['ratios']['prefill/decode_b1']):.2f}", "results/rtxpro6000_g4/summary.json (stage 1)"])
hdr = ["GPU", "model", "vLLM", "attention", "n", "prefill W", "decode_b1 W", "decode_b1 J/tok", "prefill ÷ decode", "source"]
L = ["# Canonical baselines (one per GPU)", "",
     "Same phase design on every GPU: prefill 16 × 2048 tokens, decode batch 1 with 256 forced tokens, 60 s phases, NVML every 20 ms.", "",
     "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)] + ["| " + " | ".join(r) + " |" for r in rows] + ["",
     "## Why Eval 1 slides showed two values for the same GPU", "",
     "- **2.10 vs 2.14** (prefill ÷ decode, RTX PRO 6000): 2.10 is this canonical 5-repeat, 60 s baseline. 2.14 is the 600 W reference "
     "inside the cap/clock sweep (3 repeats, 30 s phases). They agree within their CIs. **Use 2.10.**",
     "- **1.505 vs 1.468 J/token** (decode b1): same split, canonical vs sweep reference. **Use 1.505** for the baseline; quote sweep ratios "
     "against the sweep's own 600 W reference (1.468).",
     "- The T4 value (0.96) used **Qwen2.5-0.5B**, not 3B; label it, or drop it from the cross-GPU chart.",
     "- L40S and RTX PRO 5000 baselines used vLLM 0.31 with the default FLASH_ATTN backend; the optimisation grids on every GPU pinned "
     "TRITON_ATTN. Compare optimisations only against **their own grid's** `none/fp16kv` cell.", "",
     "## Corrections found while re-deriving Eval 1 numbers (analysis/a6_deck_numbers.py)", "",
     "- Nsight Compute prefill table: GEMM kernels are **85–87 %** of prefill GPU time (deck said 91 %), at 89 % SM and 12–17 % DRAM throughput.",
     "- Static-floor split, 290 pJ/byte fit (R² 0.990) and the 68 % GPU-busy figure all reproduce."]
os.makedirs(f"{ROOT}/docs/eval2", exist_ok=True)
open(f"{ROOT}/docs/eval2/baselines.md", "w").write("\n".join(L) + "\n")
print("\n".join(L[:9]))
