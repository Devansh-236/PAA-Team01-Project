# Every measured cell the policy can learn from or be scored on, from the Eval 1 and Eval 2 summaries.
#
# A cell is (request type, batch, lever combination) -> J/token and speed as ratios against plain decoding (no speculation,
# 16-bit KV, default clock) of the same type and batch, measured in the same repeat. Ratios, not joules, because absolute
# energy drifts between sessions (docs/methodology.md, "Decisions and why").
#
# Request types with measured data:
#   edit  CanItEdit whole-file rewrite, Qwen2.5-Coder-3B (Eval 2 E2 / E4), Triton, batch 1 and 16
#   chat  chat prompts, Qwen2.5-3B (Eval 1 stage 3 / 4), Triton, batch 1 and 16; E1 showed the two models cost the same
#   long  16k-token code context x 16 requests (Eval 2 E3 / E3b), both kernels
import json, os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EVAL1 = os.path.join(ROOT, "results", "rtxpro6000_g4", "summary.json")
EVAL2 = os.path.join(ROOT, "results", "rtxpro6000_g4_eval2", "summary_eval2.json")
TRITON, FLASHINFER = "TRITON_ATTN", "FLASHINFER"
SPECS = ("none", "ngram4", "ngram8", "draft2", "draft4")
CLOCKS = (None, 1800, 1545)


def spec_k(spec):
    """'draft2' -> ('draft', 2); 'none' -> ('none', 0)."""
    if spec == "none":
        return "none", 0
    fam = spec.rstrip("0123456789")
    return fam, int(spec[len(fam):])


def key(spec, kv="fp16", backend=TRITON, clock=None):
    return f"{spec}|{kv}|{backend}|{clock or 'default'}"


def parse_key(k):
    spec, kv, backend, clock = k.split("|")
    return spec, kv, backend, (None if clock == "default" else int(clock))


def _m(d, name):
    v = (d or {}).get(name)
    if isinstance(v, dict):
        return v.get("mean")
    return v


def _cell(J, S, accept=None, n=None, source="", ci=None):
    return {"J_ratio": J, "speed_ratio": S, "accept": accept, "n": n, "source": source, "J_ci95": ci}


def load(eval1=EVAL1, eval2=EVAL2):
    """Return {'cells': {type: {batch: {key: cell}}}, 'base': {...absolute baselines...}, 'eval1': raw, 'eval2': raw}."""
    e1 = json.load(open(eval1))
    e2 = json.load(open(eval2))
    cells = {"edit": {1: {}, 16: {}}, "chat": {1: {}, 16: {}}, "long": {16: {}}}
    base = {}

    # ---- edit: E2 grid (Triton, default clock) ----
    for name, d in e2["e2"].items():
        spec, kv = name.split("_")
        kv = "fp8" if kv == "fp8kv" else "fp16"
        for ph, B in (("edit_b1", 1), ("edit_b16", 16)):
            r = d.get(ph)
            if not r:
                continue
            ci = (r.get("J_ratio") or {}).get("ci95")
            cells["edit"][B][key(spec, kv)] = _cell(_m(r, "J_ratio"), _m(r, "speed_ratio"), _m(r, "accept_rate"),
                                                     (r.get("J_ratio") or {}).get("n"), f"Eval 2 E2 {name} {ph}", ci)
            if spec == "none" and kv == "fp16":
                base[f"edit_b{B}"] = {"J_per_token": _m(r, "J_per_token"), "tok_per_s": _m(r, "tok_per_s"),
                                      "out_tokens_per_request": _m(r, "J_per_edit") / _m(r, "J_per_token")}
    # E4: speculation x clock, edit batch 1, ratios vs plain at 600 W from E2
    for spec, by in e2["e4"].items():
        for clk, r in by.items():
            c = int(clk.replace("clk", ""))
            acc = (cells["edit"][1].get(key(spec)) or {}).get("accept")
            cells["edit"][1][key(spec, clock=c)] = _cell(_m(r, "J_ratio_vs_600"), _m(r, "speed_vs_600"), acc,
                                                          (r.get("J_ratio_vs_600") or {}).get("n"), f"Eval 2 E4 {spec} {clk}",
                                                          (r.get("J_ratio_vs_600") or {}).get("ci95"))

    # ---- chat: Eval 1 stage 3 (Triton) and stage 4 (clocks) ----
    s3 = e1["stage3"]
    sname = {"none": "none", "ngram": "ngram4", "draft": "draft2"}   # Eval 1: n-gram k = 4, draft k = 2 (run.py)
    for k, r in s3.items():
        if "|" not in k or k.startswith(("interaction", "lossless")):
            continue
        cellname, ph = k.split("|")
        if ph not in ("serve_b1", "serve_b16"):
            continue
        spec, kv = cellname.split("/")
        B = 1 if ph == "serve_b1" else 16
        cells["chat"][B][key(sname[spec], "fp8" if kv == "fp8kv" else "fp16")] = _cell(
            _m(r, "J_ratio"), _m(r, "tps_ratio"), _m(r, "accept_rate"), (r.get("J_ratio") or {}).get("n"), f"Eval 1 stage 3 {k}",
            (r.get("J_ratio") or {}).get("ci95"))
        if spec == "none" and kv == "fp16kv":
            base[f"chat_b{B}"] = {"J_per_token": _m(r, "J_per_token"), "tok_per_s": _m(r, "tok_per_s"), "out_tokens_per_request": 256}
    s4 = e1["stage4"]
    # stage 4: locked clocks; ratios are already against plain decoding (none/fp16kv) at 600 W in the same repeat (analyze.py)
    for k, r in s4.items():
        cellname, setting, ph = k.split("|")
        if not setting.startswith("clk") or ph != "serve_b1":
            continue
        spec, kv = cellname.split("/")
        kvs = "fp8" if kv == "fp8kv" else "fp16"
        acc = (cells["chat"][1].get(key(sname[spec], kvs)) or {}).get("accept")
        cells["chat"][1][key(sname[spec], kvs, clock=int(setting[3:]))] = _cell(
            _m(r, "J_ratio"), _m(r, "tps_ratio"), acc, (r.get("J_ratio") or {}).get("n"), f"Eval 1 stage 4 {k}",
            (r.get("J_ratio") or {}).get("ci95"))

    # ---- long: Eval 2 E3 (both kernels, 16-bit KV) and E3b (FlashInfer, FP8, clock) at 16k x 16 ----
    for backend, by in e2["e3"].items():
        for spec, phs in by.items():
            r = phs.get("ctx_b16_16k")
            if not r:
                continue
            # E3 ratios are against plain decoding on the same kernel; both kernels' plain decoding cost the same (1.00)
            cells["long"][16][key(spec, "fp16", backend)] = _cell(_m(r, "J_vs_triton_none") or _m(r, "J_ratio"), _m(r, "speed_ratio"),
                                                               _m(r, "accept_rate"), (r.get("J_ratio") or {}).get("n"),
                                                               f"Eval 2 E3 {backend} {spec}", (r.get("J_ratio") or {}).get("ci95"))
            if spec == "none" and backend == TRITON:
                base["long_b16"] = {"J_per_token": _m(r, "J_per_token"), "tok_per_s": None, "out_tokens_per_request": None}
    for name, phs in e2["e3b"].items():
        r = phs.get("ctx_b16_16k")
        if not r or name == "none_fp16kv":
            continue
        parts = name.split("_")
        spec, kv = parts[0], ("fp8" if parts[1] == "fp8kv" else "fp16")
        c = int(parts[2].replace("clk", "")) if len(parts) > 2 else None
        # E3b: J_vs_stock is against Triton plain (the Eval 1 configuration); speed_vs_stock likewise
        cells["long"][16][key(spec, kv, FLASHINFER, c)] = _cell(_m(r, "J_vs_stock"), _m(r, "speed_vs_stock"), _m(r, "accept_rate"),
                                                              (r.get("J_ratio") or {}).get("n"), f"Eval 2 E3b {name}",
                                                              (r.get("J_ratio") or {}).get("ci95"))
    # Eval 1 stage 4: plain decoding at 16k x 16 under locked clocks (Triton, book text; plain decoding does not depend on the
    # text, speculation does, so only the no-speculation cells are borrowed). Ratios are against none/fp16kv at 600 W.
    for kv in ("fp16kv", "fp8kv"):
        for c in (1800, 1545):
            r = s4.get(f"none/{kv}|clk{c}|ctx_b16_16k")
            if r:
                cells["long"][16][key("none", "fp8" if kv == "fp8kv" else "fp16", TRITON, c)] = _cell(
                    _m(r, "J_ratio"), _m(r, "tps_ratio"), None, (r.get("J_ratio") or {}).get("n"),
                    f"Eval 1 stage 4 none/{kv} clk{c} 16k x 16 (book text)", (r.get("J_ratio") or {}).get("ci95"))
        r = s4.get(f"none/{kv}|cap600|ctx_b16_16k")
        if r and kv == "fp8kv":
            cells["long"][16][key("none", "fp8", TRITON)] = _cell(_m(r, "J_ratio"), _m(r, "tps_ratio"), None,
                                                                (r.get("J_ratio") or {}).get("n"), "Eval 1 stage 4 none/fp8kv 600 W 16k x 16")

    # a plain cell for every type/batch, so ratios are well defined
    for t, byB in cells.items():
        for B, cs in byB.items():
            cs.setdefault(key("none"), _cell(1.0, 1.0, None, None, "definition"))
    return {"cells": cells, "base": base, "eval1": e1, "eval2": e2}


def lookup(cells, rtype, B, k):
    """Measured cell, treating the attention kernel as irrelevant without speculation at short context (both kernels
    measured equal there: E3 1.00, and Eval 2 never ran FlashInfer on short edits)."""
    byB = cells.get(rtype, {}).get(B, {})
    if k in byB:
        return byB[k]
    spec, kv, backend, clock = parse_key(k)
    if rtype != "long" and spec == "none":
        alt = key(spec, kv, TRITON if backend == FLASHINFER else FLASHINFER, clock)
        return byB.get(alt)
    return None
