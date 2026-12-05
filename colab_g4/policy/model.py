# The energy and latency predictor (design §5.3).
#
#   J/token ratio  = C_step(spec, B) * m_E(kernel, L) / tau  *  beta(kv, B, L)  *  phi_E(clock, spec family, regime)
#   speed ratio    = tau / (T_step(spec, B) * m_T(kernel, L))  /  beta_bytes      *  phi_S(clock, spec family, regime)
#
#   tau     expected tokens per speculative step = 1 + k * a, a = accepted / drafted tokens (vLLM's acceptance rate;
#           checked: E2 draft k=2 a=0.970 -> 2.94, ngram k=4 a=0.555 -> 3.22, both equal to vLLM's mean accepted length)
#   C_step  energy of one speculative step in plain-step units; T_step its time. Both from Eval 2's edit cells:
#           C = J_ratio * tau, T = tau / speed. Interpolated in log2(batch) between batch 1 and 16.
#   m_E/m_T long-context multiplier for the kernel: 1 + s * L / 16384, s fitted at 16k x 16 per (kernel, spec family) (E3).
#   beta    FP8: bytes per step (W + KV/2) / (W + KV) plus a fitted conversion overhead delta (Eval 2: 0.975 predicted vs
#           1.006 measured at batch 16 short; +0.024 at 16k x 16). KV = B * L * 36,864 bytes.
#   phi     clock factors per spec family, measured (E4 short edits; Eval 1 stage 4 and E3b at long context). They carry
#           the speculation x clock interaction: draft 0.80 vs plain 0.86 at 1800 MHz (design §5.5).
#
# Joules per request add prefill (Eval 1 fill phases: 0.011 J/token at 2k, 0.033 at 32k), which the decode levers cannot
# touch, and optionally host power x wall time (whole-system mode, feedback F2).
import math
from . import measured as M

W_BYTES = 6.17e9            # Qwen2.5-Coder-3B weights, bf16/fp16
KV_PER_TOKEN = 36864        # 36 layers x 2 (K,V) x 2 KV heads x 128 x 2 bytes
LONG_L = 16384
FAMILIES = ("none", "ngram", "draft")


def tau(k, a):
    return 1.0 + k * a if k else 1.0


def alpha_from(k, a):
    """Per-token acceptance alpha that gives acceptance rate a at draft length k, under the geometric model
    tau = (1 - alpha^(k+1)) / (1 - alpha) (Leviathan et al. 2023). Used only to move an acceptance to an unmeasured k."""
    t = tau(k, a)
    lo, hi = 0.0, 0.999999
    for _ in range(60):
        mid = (lo + hi) / 2
        if (1 - mid ** (k + 1)) / (1 - mid) < t:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def accept_at(k_from, a, k_to):
    if k_from == k_to:
        return a
    al = alpha_from(k_from, a)
    t = (1 - al ** (k_to + 1)) / (1 - al)
    return (t - 1) / k_to


def beta_bytes(B, L, kv):
    if kv != "fp8":
        return 1.0
    KV = B * L * KV_PER_TOKEN
    return (W_BYTES + KV / 2) / (W_BYTES + KV)


def _interp_B(table, B):
    """table {1: x, 16: y} -> value at batch B, linear in log2(B), clamped."""
    if B in table:
        return table[B]
    b = sorted(table)
    if B <= b[0]:
        return table[b[0]]
    if B >= b[-1]:
        return table[b[-1]]
    t = math.log2(B / b[0]) / math.log2(b[-1] / b[0])
    return table[b[0]] + t * (table[b[-1]] - table[b[0]])


def _interp_L(points, L):
    """points [(L, y)] -> y at L, linear in log(L), clamped."""
    pts = sorted(points)
    if L <= pts[0][0]:
        return pts[0][1]
    if L >= pts[-1][0]:
        return pts[-1][1]
    for (l0, y0), (l1, y1) in zip(pts, pts[1:]):
        if l0 <= L <= l1:
            t = math.log(L / l0) / math.log(l1 / l0)
            return y0 + t * (y1 - y0)


# ------------------------------------------------------------------ request types ------------------------------------------------
# L_in = prompt tokens that must be prefilled (not served from the prefix cache); L_out = output tokens; ctx = decode context.
TYPES = {
    "edit": {"desc": "CanItEdit whole-file edit", "L_in": 376, "L_out": 374, "ctx": 560, "measured": True},
    "chat": {"desc": "chat prompt, 256 output tokens", "L_in": 40, "L_out": 256, "ctx": 170, "measured": True},
    "long": {"desc": "16k-token repository context (prefix-cached), long answer", "L_in": 0, "L_out": 512, "ctx": 16000,
             "measured": True, "batch": 16},
    "repo_qa": {"desc": "16k-token repository context + short question (prefill-dominated)", "L_in": 16000, "L_out": 64,
                "ctx": 16000, "measured": False, "accept_like": "long"},
}


def fit(data=None):
    """Fit every constant of the model from the measured table. Returns a JSON-able dict."""
    data = data or M.load()
    cells, e1 = data["cells"], data["eval1"]
    K = M.key
    c = {"W_bytes": W_BYTES, "kv_per_token": KV_PER_TOKEN, "provenance": {}}

    # step costs (short context, Triton) from the edit grid
    C, T = {}, {}
    for spec in M.SPECS[1:]:
        fam, k = M.spec_k(spec)
        for B in (1, 16):
            cell = cells["edit"][B].get(K(spec))
            t = tau(k, cell["accept"])
            C.setdefault(spec, {})[B] = cell["J_ratio"] * t
            T.setdefault(spec, {})[B] = t / cell["speed_ratio"]
    c["C_step"], c["T_step"] = C, T
    c["provenance"]["C_step"] = "Eval 2 E2 edits: J_ratio x (1 + k x acceptance), batch 1 and 16 (Triton)"

    # long-context kernel multipliers at 16k x 16
    mE, mT = {}, {}
    for backend in (M.TRITON, M.FLASHINFER):
        for spec in ("ngram4", "draft2"):
            fam, k = M.spec_k(spec)
            cell = cells["long"][16].get(K(spec, "fp16", backend))
            if not cell:
                continue
            base = (cells["long"][16].get(K("none", "fp16", backend)) or {"J_ratio": 1.0})["J_ratio"]
            t = tau(k, cell["accept"])
            Cl, Tl = cell["J_ratio"] / base * t, t / cell["speed_ratio"]
            mE[f"{backend}|{fam}"] = (Cl / C[spec][16] - 1.0) * LONG_L / 16000
            mT[f"{backend}|{fam}"] = (Tl / T[spec][16] - 1.0) * LONG_L / 16000
    c["kernel_slope_E"], c["kernel_slope_T"] = mE, mT
    c["provenance"]["kernel_slope"] = "Eval 2 E3 at 16k x 16: (long-context step cost / short step cost at batch 16 - 1), per 16k tokens"

    # FP8 conversion overhead: mean residual of measured FP8 (no speculation, default clock) vs the bytes model
    res = []
    for rtype, B in (("edit", 1), ("edit", 16), ("chat", 1), ("chat", 16), ("long", 16)):
        for backend in (M.TRITON, M.FLASHINFER):
            cell = cells[rtype][B].get(K("none", "fp8", backend))
            if cell:
                res.append(cell["J_ratio"] - beta_bytes(B, TYPES[rtype]["ctx"], "fp8"))
    c["fp8_delta"] = sum(res) / len(res)
    c["fp8_residuals"] = res
    # acceptance under FP8 / under 16-bit, where acceptance is large enough to measure (>= 0.1)
    rho = []
    for rtype, byB in cells.items():
        for B, cs in byB.items():
            for k_, cell in cs.items():
                spec, kv, backend, clock = M.parse_key(k_)
                if kv == "fp8" and clock is None and cell.get("accept"):
                    ref = cs.get(K(spec, "fp16", backend))
                    if ref and ref.get("accept") and ref["accept"] >= 0.1:
                        rho.append(cell["accept"] / ref["accept"])
    c["fp8_accept_factor"] = sum(rho) / len(rho)
    c["provenance"]["fp8"] = "bytes model + mean residual (fp8_delta); acceptance factor = mean measured accept(FP8)/accept(16-bit)"

    # clock factors: (energy, speed) per (regime, family, clock), relative to the same lever setting at the default clock
    phi = {"short": {}, "long": {}}
    for spec, fam in (("none", "none"), ("ngram4", "ngram"), ("draft2", "draft")):
        ref = cells["edit"][1].get(K(spec))
        for clk in (1800, 1545):
            cell = cells["edit"][1].get(K(spec, clock=clk))
            if cell and ref:
                phi["short"].setdefault(fam, {})[str(clk)] = [cell["J_ratio"] / ref["J_ratio"], cell["speed_ratio"] / ref["speed_ratio"]]
    for clk in (1800, 1545):
        cell = cells["long"][16].get(K("none", "fp16", M.TRITON, clk))
        if cell:
            phi["long"].setdefault("none", {})[str(clk)] = [cell["J_ratio"], cell["speed_ratio"]]
    d0, d1 = cells["long"][16].get(K("draft2", "fp8", M.FLASHINFER)), cells["long"][16].get(K("draft2", "fp8", M.FLASHINFER, 1545))
    if d0 and d1:
        phi["long"].setdefault("draft", {})["1545"] = [d1["J_ratio"] / d0["J_ratio"], d1["speed_ratio"] / d0["speed_ratio"]]
    c["clock"] = phi
    c["provenance"]["clock"] = "short: Eval 2 E4 (edits, batch 1); long: Eval 1 stage 4 plain at 16k x 16, Eval 2 E3b draft+FP8 at 1545"

    # prefill: J per prompt token vs prompt length (Eval 1 stage 2 fill phases, batch 16), FP8 factor, clock and speculation factors
    s2, s3, s4 = e1["stage2"], e1["stage3"], e1["stage4"]
    mm = M._m
    c["prefill_J"] = [[L, mm(s2[f"ctx_b16_{t}_fill|fp16kv"], "J_per_token")] for L, t in ((2048, "2k"), (8192, "8k"), (32000, "32k"))]
    c["prefill_tps"] = [[L, mm(s2[f"ctx_b16_{t}_fill|fp16kv"], "tok_per_s")] for L, t in ((2048, "2k"), (8192, "8k"), (32000, "32k"))]
    c["prefill_fp8"] = [[L, mm(s2[f"ctx_b16_{t}_fill|fp8kv"], "J_per_token") / mm(s2[f"ctx_b16_{t}_fill|fp16kv"], "J_per_token")]
                        for L, t in ((2048, "2k"), (8192, "8k"), (32000, "32k"))]
    c["prefill_clock"] = {str(clk): [mm(s4[f"none/fp16kv|clk{clk}|prefill_2k"], "J_ratio"), mm(s4[f"none/fp16kv|clk{clk}|prefill_2k"], "tps_ratio")]
                          for clk in (1800, 1545)}
    c["prefill_spec"] = {"ngram": mm(s3["ngram/fp16kv|prefill_2k"], "J_ratio"), "draft": mm(s3["draft/fp16kv|prefill_2k"], "J_ratio"),
                         "none": 1.0}
    c["provenance"]["prefill"] = "Eval 1 stage 2 fill phases (2k/8k/32k, batch 16); clock and speculation factors at 2k (stage 3/4)"

    # plain decoding baselines (absolute), per type and batch; generic grid for other (B, L)
    base = dict(data["base"])
    grid = []
    for k_, r in s2.items():
        if k_.endswith("|fp16kv") and k_.startswith("ctx_b") and "fill" not in k_:
            name = k_.split("|")[0]
            B, L = name.split("_")[1:3]
            grid.append([int(B[1:]), {"2k": 2048, "8k": 8192, "32k": 32000}[L], mm(r, "J_per_token"), mm(r, "tok_per_s")])
    c["decode_grid"] = sorted(grid)
    c["base"] = base
    c["idle_W"] = mm(e1["stage1"]["phases"]["idle_loaded"], "steady_W")

    # acceptance priors (16-bit, default clock), per type and speculation setting
    pri = {}
    for rtype, byB in cells.items():
        for B, cs in byB.items():
            for k_, cell in cs.items():
                spec, kv, backend, clock = M.parse_key(k_)
                if spec != "none" and kv == "fp16" and clock is None and cell.get("accept") is not None:
                    pri.setdefault(rtype, {}).setdefault(spec, []).append(cell["accept"])
    c["accept_prior"] = {t: {s: sum(v) / len(v) for s, v in d.items()} for t, d in pri.items()}
    return c


# ------------------------------------------------------------------ prediction ----------------------------------------------------
def accept_prior(c, rtype, spec):
    """Prior acceptance for (type, spec): measured if present, else moved from the same family's measured k."""
    t = TYPES.get(rtype, {}).get("accept_like", rtype)
    pri = c["accept_prior"].get(t, {})
    if spec in pri:
        return pri[spec]
    fam, k = M.spec_k(spec)
    for s, a in pri.items():
        f2, k2 = M.spec_k(s)
        if f2 == fam:
            return accept_at(k2, a, k)
    return 0.0


def _kernel_mult(c, slopes, backend, fam, L):
    s = slopes.get(f"{backend}|{fam}")
    if s is None:
        return 1.0
    return 1.0 + s * min(L, 32000) / LONG_L


def _clock(c, regime, fam, clock):
    if clock is None:
        return 1.0, 1.0
    tab = c["clock"].get(regime, {})
    for f in (fam, "none"):
        v = tab.get(f, {}).get(str(clock))
        if v:
            return v[0], v[1]
    v = c["clock"]["short"].get(fam, c["clock"]["short"]["none"]).get(str(clock))
    return v[0], v[1]


def decode_ratio(c, cfg, B, L, accept=None, regime=None):
    """(J/token ratio, speed ratio, parts) vs plain decoding (no speculation, 16-bit, default clock) at the same B and L.
    cfg = (spec, kv, backend, clock)."""
    spec, kv, backend, clock = cfg
    fam, k = M.spec_k(spec)
    regime = regime or ("long" if L >= 8192 else "short")
    if spec == "none":
        Cs = Ts = t = 1.0
        mE = mT = 1.0
    else:
        a = accept if accept is not None else 0.0
        if kv == "fp8":
            a *= c["fp8_accept_factor"]
        t = tau(k, a)
        Cs = _interp_B({int(b): v for b, v in c["C_step"][spec].items()}, B)
        Ts = _interp_B({int(b): v for b, v in c["T_step"][spec].items()}, B)
        mE = _kernel_mult(c, c["kernel_slope_E"], backend, fam, L) if L >= 2048 else 1.0
        mT = _kernel_mult(c, c["kernel_slope_T"], backend, fam, L) if L >= 2048 else 1.0
    bb = beta_bytes(B, L, kv)
    beta = bb + (c["fp8_delta"] if kv == "fp8" else 0.0)
    pE, pS = _clock(c, regime, fam, clock)
    J = Cs * mE / t * beta * pE
    S = t / (Ts * mT) / bb * pS
    return J, S, {"tau": t, "C_step": Cs * mE, "T_step": Ts * mT, "beta": beta, "beta_bytes": bb, "clock_E": pE, "clock_S": pS}


def plain_decode(c, rtype, B, L):
    """Absolute (J/token, total tokens/s) of plain decoding for this type at batch B."""
    b = c["base"].get(f"{rtype}_b{B}")
    if b and b.get("J_per_token") and b.get("tok_per_s"):
        return b["J_per_token"], b["tok_per_s"]
    g = c["decode_grid"]
    # nearest batch row, then interpolate in L
    Bs = sorted({r[0] for r in g})
    Bn = min(Bs, key=lambda x: abs(math.log2(x) - math.log2(B)))
    rows = [r for r in g if r[0] == Bn]
    J = _interp_L([(r[1], r[2]) for r in rows], L)
    tps = _interp_L([(r[1], r[3]) for r in rows], L)
    if b and b.get("J_per_token"):
        J = b["J_per_token"]
    return J, tps


def prefill(c, L_in, kv, clock, spec):
    """(J, seconds) to prefill L_in uncached prompt tokens."""
    if L_in <= 0:
        return 0.0, 0.0
    e = _interp_L(c["prefill_J"], L_in)
    tps = _interp_L(c["prefill_tps"], L_in)
    if kv == "fp8":
        e *= _interp_L(c["prefill_fp8"], L_in)
    if clock:
        e *= c["prefill_clock"][str(clock)][0]
        tps *= c["prefill_clock"][str(clock)][1]
    e *= c["prefill_spec"][M.spec_k(spec)[0]]
    return L_in * e, L_in / tps


def request(c, rtype, cfg, B, accept=None, P_host=0.0):
    """Predicted joules and seconds for one request of this type, and the parts (for the decision log)."""
    ty = TYPES[rtype]
    L = ty["ctx"]
    if accept is None and cfg[0] != "none":
        accept = accept_prior(c, rtype, cfg[0])
    J, S, parts = decode_ratio(c, cfg, B, L, accept)
    e0, tps0 = plain_decode(c, rtype, B, L)
    dec_J = ty["L_out"] * e0 * J
    dec_s = ty["L_out"] * B / (tps0 * S) if tps0 else 0.0
    pre_J, pre_s = prefill(c, ty["L_in"], cfg[1], cfg[3], cfg[0])
    host_J = P_host * (dec_s / B + pre_s)          # the host is shared by the B requests decoding together
    return {"J": dec_J + pre_J + host_J, "J_gpu": dec_J + pre_J, "s": dec_s + pre_s, "decode_J": dec_J, "prefill_J": pre_J,
            "host_J": host_J, "J_ratio_decode": J, "speed_ratio_decode": S, **parts}
