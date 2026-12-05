# Choose and Correct (design §5.5, §5.6): rules first, then the cheapest predicted lever combination that meets the latency
# target, then an online correction of acceptance from vLLM's counters.
import itertools, time
from . import measured as M
from . import model as Mo

KVS = ("fp16", "fp8")
BACKENDS = (M.TRITON, M.FLASHINFER)
LONG_CTX = 8192          # rule 1 threshold: Triton + speculation measured at 1.15-2.2x from 16k (Eval 2 E3)
FP8_MAX_BETA = 0.9       # rule 2 (eco mode only): FP8 only where it removes >= 10% of the bytes per step
MARGIN = 0.10            # rule 3: speculation only if tokens per step beat step cost by 10% (model error was up to 11%)
SAFE_DEFAULT_CLOCK = 1800


def space():
    return [(s, kv, b, clk) for s, kv, b, clk in itertools.product(M.SPECS, KVS, BACKENDS, M.CLOCKS)]


def stock_cfg(rtype=None):
    return ("none", "fp16", M.TRITON, None)


def fmt(cfg):
    s, kv, b, clk = cfg
    return f"{s}/{kv}/{'FI' if b == M.FLASHINFER else 'Triton'}/{clk or 'default'}"


def rules(c, rtype, cfg, B, accept, mode="lossless"):
    """None if allowed, else the reason it is forbidden."""
    spec, kv, backend, clock = cfg
    L = Mo.TYPES[rtype]["ctx"]
    if spec != "none" and backend == M.TRITON and L >= LONG_CTX:
        return "rule 1: no speculation on Triton at long context (measured 1.15-2.2x)"
    if L < LONG_CTX and backend == M.FLASHINFER:
        # Eval 2 measured speculation at short context on Triton only; the kernels are equal without it. Use the measured one.
        return "short context: use the kernel speculation was measured on (Triton)"
    if kv == "fp8":
        if mode == "lossless":
            return "rule 2: FP8 changes answers (9 edits lost); lossless mode"
        if Mo.beta_bytes(B, L, "fp8") > FP8_MAX_BETA:
            return f"rule 2: FP8 saves < {1 - FP8_MAX_BETA:.0%} of bytes here (KV is a small share)"
    if spec != "none":
        J, S, parts = Mo.decode_ratio(c, cfg, B, L, accept)
        if parts["tau"] <= parts["C_step"] * (1 + MARGIN):
            return f"rule 3: break-even, {parts['tau']:.2f} tokens/step <= step cost {parts['C_step']:.2f} x {1 + MARGIN:.1f}"
    return None


class AcceptanceTracker:
    """Online acceptance estimate per (type, spec): exponentially weighted average of measured acceptance
    (accepted / drafted tokens, from vLLM's counters), started from the prior. Disabled speculation settings are re-measured
    with a small share of requests every `reprobe_s` seconds."""

    def __init__(self, c, weight=0.3, reprobe_s=60.0, probe_share=0.05):
        self.c, self.w, self.reprobe_s, self.probe_share = c, weight, reprobe_s, probe_share
        self.est, self.n, self.last_probe = {}, {}, {}

    def get(self, rtype, spec):
        if spec == "none":
            return None
        return self.est.get((rtype, spec), Mo.accept_prior(self.c, rtype, spec))

    def update(self, rtype, spec, accepted, drafted):
        """Fold one counter reading into the estimate. A reading at one draft length also moves the other lengths of the same
        method, through the per-token acceptance it implies (model.alpha_from), so k = 4 and k = 8 cannot disagree."""
        if spec == "none" or drafted <= 0:
            return self.get(rtype, spec)
        fam, k = M.spec_k(spec)
        a = accepted / drafted
        for s2 in M.SPECS:
            f2, k2 = M.spec_k(s2)
            if f2 != fam:
                continue
            obs = a if k2 == k else Mo.accept_at(k, a, k2)
            prev = self.get(rtype, s2)
            self.est[(rtype, s2)] = (1 - self.w) * prev + self.w * obs
            self.n[(rtype, s2)] = self.n.get((rtype, s2), 0) + 1
        return self.est[(rtype, spec)]

    def due_for_probe(self, rtype, spec, now=None):
        now = time.time() if now is None else now
        k = (rtype, spec)
        if now - self.last_probe.get(k, -1e18) >= self.reprobe_s:
            self.last_probe[k] = now
            return True
        return False


def choose(c, rtype, B, mode="lossless", target=1.2, P_host=0.0, tracker=None, cfgs=None, explain=False):
    """The cheapest allowed lever combination for one request type at expected batch B.
    target = largest allowed latency, as a multiple of stock's predicted latency for this type."""
    stock = Mo.request(c, rtype, stock_cfg(rtype), B, P_host=P_host)
    cand, rejected = [], {}
    for cfg in (cfgs or space()):
        a = tracker.get(rtype, cfg[0]) if tracker else (Mo.accept_prior(c, rtype, cfg[0]) if cfg[0] != "none" else None)
        why = rules(c, rtype, cfg, B, a or 0.0, mode)
        if why:
            rejected[cfg] = why
            continue
        p = Mo.request(c, rtype, cfg, B, accept=a, P_host=P_host)
        lat = p["s"] / stock["s"] if stock["s"] else 1.0
        if lat > target:
            rejected[cfg] = f"latency {lat:.2f}x stock > target {target:.2f}x"
            continue
        cand.append((p["J"], cfg, p, lat))
    if not cand:   # safe default: no speculation, 16-bit, measured kernel, 1800 MHz (0.86x, 0.93x speed, same answers)
        L = Mo.TYPES[rtype]["ctx"]
        cfg = ("none", "fp16", M.FLASHINFER if L >= LONG_CTX else M.TRITON, SAFE_DEFAULT_CLOCK)
        p = Mo.request(c, rtype, cfg, B, P_host=P_host)
        cand = [(p["J"], cfg, p, p["s"] / stock["s"])]
    cand.sort(key=lambda x: (round(x[0], 9), x[3]))
    J, cfg, p, lat = cand[0]
    d = {"type": rtype, "batch": B, "cfg": cfg, "cfg_str": fmt(cfg), "pred_J": J, "pred_ratio_vs_stock": J / stock["J"],
         "pred_latency_vs_stock": lat, "parts": p, "mode": mode, "target": target, "P_host": P_host}
    if explain:
        d["runners_up"] = [(fmt(x[1]), round(x[0] / stock["J"], 3), round(x[3], 2)) for x in cand[1:4]]
        counts = {}
        for why in rejected.values():
            r = why.split(":")[0]
            counts[r] = counts.get(r, 0) + 1
        d["rejected"] = counts
    return d
