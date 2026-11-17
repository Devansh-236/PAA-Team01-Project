# Shared helpers for the G4 (RTX PRO 6000) run: paths, logging, GPU control (root, no sudo on Colab),
# NVML power sampler, phase statistics and the engine-per-process probe runner.
import os, sys, json, time, re, csv, signal, statistics, subprocess, threading, traceback, platform

OUT = os.environ.get("PAA_OUT", "/content/out")
CODE = os.path.dirname(os.path.abspath(__file__))
VENV = os.environ.get("PAA_VENV", "/content/env")
VPY = os.environ.get("PAA_VPY", f"{VENV}/bin/python")
CACHE = os.environ.get("PAA_CACHE", "/content/cache")
ENV_VARS = {
    "HF_HOME": f"{CACHE}/huggingface", "UV_CACHE_DIR": f"{CACHE}/uv", "UV_PYTHON_INSTALL_DIR": f"{CACHE}/uv-python",
    "XDG_CACHE_HOME": f"{CACHE}/xdg", "VLLM_CACHE_ROOT": f"{CACHE}/vllm", "TRITON_CACHE_DIR": f"{CACHE}/triton",
    "TORCHINDUCTOR_CACHE_DIR": f"{CACHE}/inductor", "FLASHINFER_WORKSPACE_BASE": f"{CACHE}/flashinfer",
    "CUDA_CACHE_PATH": f"{CACHE}/nv-compute", "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "TOKENIZERS_PARALLELISM": "false",
    "PYTHONUNBUFFERED": "1", "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1",
}
os.environ.update(ENV_VARS)
GPU_INDEX = 0
SAMPLE_INTERVAL_S = 0.02
STEADY_SKIP_S = 2.0
DEADLINE = float(os.environ.get("PAA_DEADLINE", "0")) or None
TIMEOUT_SCALE = float(os.environ.get("PAA_TIMEOUT_SCALE", "1"))   # < 1 only in local dry-run tests   # epoch seconds; units that would overrun it are skipped
for _d in (OUT, f"{OUT}/env", f"{OUT}/logs", f"{OUT}/markers", CACHE):
    os.makedirs(_d, exist_ok=True)


def log(*a):
    msg = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()) + "Z " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(f"{OUT}/run.log", "a") as f:
        f.write(msg + "\n")


def sh(cmd, timeout=600, env=None):
    """Run a shell command and never raise; returns {'rc', 'out'}."""
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return {"rc": p.returncode, "out": ((p.stdout or "") + (p.stderr or "")).strip()}
    except subprocess.TimeoutExpired:
        return {"rc": -9, "out": f"TIMEOUT after {timeout}s"}
    except Exception as e:
        return {"rc": -1, "out": repr(e)}


def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)


def load_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


def error_lines(text, k=8):
    pat = re.compile(r"(Error|error:|not supported|NotImplemented|nsupported|CUDA capability|out of memory|Traceback)")
    return [l.strip()[:300] for l in (text or "").splitlines() if pat.search(l)][-k:]


def stage_dirs(stage):
    sd = f"{OUT}/s{stage}"
    for k in ("raw", "traces", "logs", "cfg"):
        os.makedirs(f"{sd}/{k}", exist_ok=True)
    return sd


def time_ok(unit, est_min):
    if DEADLINE and time.time() + est_min * 60 > DEADLINE:
        log(f"SKIP {unit}: needs ~{est_min:.0f} min, only {max(0, (DEADLINE - time.time()) / 60):.0f} min left before the budget deadline")
        return False
    return True


# ---------------- GPU control (Colab runs as root) ----------------
def nvsmi(*args, timeout=60):
    return sh("nvidia-smi -i %d %s" % (GPU_INDEX, " ".join(map(str, args))), timeout)


def _num(x):
    m = re.search(r"[-\d.]+", str(x or ""))
    return float(m.group(0)) if m else None


_GPU = {}


def gpu_info(refresh=False):
    if _GPU and not refresh:
        return _GPU
    keys = ["name", "driver_version", "compute_cap", "memory.total", "power.limit", "power.default_limit", "power.min_limit",
            "power.max_limit", "persistence_mode", "clocks.max.sm", "clocks.max.mem", "temperature.gpu", "pstate", "pci.bus_id"]
    q = nvsmi(f"--query-gpu={','.join(keys)} --format=csv,noheader")
    vals = [v.strip() for v in q["out"].split(",")] if q["rc"] == 0 else []
    g = dict(zip(keys, vals)) if len(vals) == len(keys) else {"raw": q["out"][:300]}
    sc = nvsmi("--query-supported-clocks=graphics --format=csv,noheader,nounits")
    g["supported_sm_clocks"] = sorted({int(x) for x in re.findall(r"\d+", sc["out"])}) if sc["rc"] == 0 else []
    for k in ("power.limit", "power.default_limit", "power.min_limit", "power.max_limit", "clocks.max.sm"):
        g[k.replace(".", "_") + "_num"] = _num(g.get(k))
    _GPU.clear()
    _GPU.update(g)
    return g


def restore_defaults():
    g = gpu_info()
    r = {"rgc": nvsmi("-rgc")["rc"]}
    if g.get("power_default_limit_num"):
        r["pl"] = nvsmi("-pl", f"{g['power_default_limit_num']:.0f}")["rc"]
    return r


def nearest_clock(target):
    clocks = gpu_info().get("supported_sm_clocks") or []
    below = [c for c in clocks if c <= target]
    return max(below) if below else (min(clocks) if clocks else int(target))


def apply_setting(setting):
    """setting = None | ('cap', watts) | ('clk', MHz). Returns what was applied, with the read-back limit."""
    if not setting:
        return {"setting": None}
    kind, val = setting
    if kind == "cap":
        r = nvsmi("-pl", int(val))
    elif kind == "clk":
        r = nvsmi("-lgc", f"{int(val)},{int(val)}")
    else:
        raise ValueError(setting)
    back = nvsmi("--query-gpu=enforced.power.limit,clocks.sm --format=csv,noheader")
    return {"setting": [kind, val], "rc": r["rc"], "out": r["out"][-200:], "readback": back["out"]}


# ---------------- NVML sampler ----------------
try:
    import pynvml
    pynvml.nvmlInit()
    H = pynvml.nvmlDeviceGetHandleByIndex(GPU_INDEX)
    NVML_OK = True
except Exception as _e:
    pynvml, H, NVML_OK = None, None, False

THROTTLE_BITS = {0x4: "SwPowerCap", 0x8: "HwSlowdown", 0x20: "SwThermal", 0x40: "HwThermal", 0x80: "HwPowerBrake"}
TRACE_FIELDS = ["t", "power_W", "power_inst_W", "energy_J", "sm_MHz", "mem_MHz", "temp_C", "util_gpu", "util_mem",
                "mem_used_MB", "throttle", "power_limit_W"]


def _nv(name, *a):
    fn = getattr(pynvml, name, None) if pynvml else None
    if fn is None:
        return None
    try:
        return fn(H, *a)
    except Exception:
        return None


def _field_value(fv):
    u = fv.value
    return {0: u.dVal, 1: u.uiVal, 2: u.ulVal, 3: u.ullVal, 4: u.sllVal}.get(fv.valueType)


def gpu_processes():
    out = []
    for fn in ("nvmlDeviceGetComputeRunningProcesses_v3", "nvmlDeviceGetComputeRunningProcesses"):
        procs = _nv(fn)
        if procs is not None:
            out = [{"pid": p.pid, "used_MB": round((p.usedGpuMemory or 0) / 2**20)} for p in procs]
            break
    return out


class Sampler:
    """Background NVML poller. Rows follow TRACE_FIELDS."""

    def __init__(self, interval=SAMPLE_INTERVAL_S):
        self.interval, self.rows, self._stop, self._t = interval, [], threading.Event(), None
        self.fid = getattr(pynvml, "NVML_FI_DEV_POWER_INSTANT", None) if pynvml else None
        self.inst_ok = None
        self.pids = set()
        self._last_limit = None

    def _instant(self):
        if self.fid is None or self.inst_ok is False:
            return None
        try:
            fv = pynvml.nvmlDeviceGetFieldValues(H, [self.fid])[0]
            if fv.nvmlReturn == 0:
                self.inst_ok = True
                return _field_value(fv) / 1000
        except Exception:
            pass
        self.inst_ok = False
        return None

    def _limit(self):
        if len(self.rows) % 25 == 0:
            v = _nv("nvmlDeviceGetEnforcedPowerLimit")
            self._last_limit = v / 1000 if v is not None else None
        return self._last_limit

    def _run(self):
        clk_sm, clk_mem = getattr(pynvml, "NVML_CLOCK_SM", 1), getattr(pynvml, "NVML_CLOCK_MEM", 2)
        while not self._stop.is_set():
            t = time.time()
            p = _nv("nvmlDeviceGetPowerUsage")
            e = _nv("nvmlDeviceGetTotalEnergyConsumption")
            u = _nv("nvmlDeviceGetUtilizationRates")
            m = _nv("nvmlDeviceGetMemoryInfo")
            thr = _nv("nvmlDeviceGetCurrentClocksEventReasons")
            if thr is None:
                thr = _nv("nvmlDeviceGetCurrentClocksThrottleReasons")
            self.rows.append((t, p / 1000 if p is not None else None, self._instant(), e / 1000 if e is not None else None,
                              _nv("nvmlDeviceGetClockInfo", clk_sm), _nv("nvmlDeviceGetClockInfo", clk_mem),
                              _nv("nvmlDeviceGetTemperature", getattr(pynvml, "NVML_TEMPERATURE_GPU", 0)),
                              getattr(u, "gpu", None), getattr(u, "memory", None),
                              round(m.used / 2**20) if m is not None else None, thr, self._limit()))
            if len(self.rows) % 50 == 1:
                self.pids.update(p["pid"] for p in gpu_processes())
            time.sleep(self.interval)

    def __enter__(self):
        self.rows = []
        self._stop.clear()
        if NVML_OK:
            self._t = threading.Thread(target=self._run, daemon=True)
            self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._t:
            self._t.join(timeout=5)

    def save_csv(self, path):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(TRACE_FIELDS)
            w.writerows(self.rows)


def load_trace(path):
    cols = {k: [] for k in TRACE_FIELDS}
    try:
        with open(path) as f:
            for r in csv.DictReader(f):
                for k in TRACE_FIELDS:
                    v = r.get(k)
                    cols[k].append(float(v) if v not in (None, "", "None") else None)
    except FileNotFoundError:
        pass
    return cols


def power_series(tr):
    """Instantaneous power when the driver exposes it for most samples, else nvmlDeviceGetPowerUsage."""
    inst = tr["power_inst_W"]
    if inst and sum(v is not None for v in inst) > 0.9 * len(inst):
        return inst, "instant"
    return tr["power_W"], "power_usage"


def _nearest_energy(tr, t):
    best, bd = None, 1e9
    for ti, e in zip(tr["t"], tr["energy_J"]):
        if e is not None and abs(ti - t) < bd:
            best, bd = e, abs(ti - t)
    return best


def phase_stats(tr, t0, t1, tokens=None, skip=STEADY_SKIP_S):
    P, src = power_series(tr)
    full = [i for i, t in enumerate(tr["t"]) if t0 <= t <= t1 and P[i] is not None]
    steady = [i for i in full if tr["t"][i] >= t0 + skip] or full
    if not full:
        return {}
    st = {"steady_W": round(statistics.mean(P[i] for i in steady), 2), "peak_W": round(max(P[i] for i in full), 2),
          "power_source": src, "n_samples": len(full)}
    e0, e1 = _nearest_energy(tr, t0), _nearest_energy(tr, t1)
    if e0 is not None and e1 is not None and e1 > e0:
        st["energy_J"] = round(e1 - e0, 3)
        st["avg_W_energy"] = round((e1 - e0) / (t1 - t0), 2)
        if tokens:
            st["J_per_token"] = round((e1 - e0) / tokens, 6)
    for k in ("sm_MHz", "mem_MHz", "temp_C", "util_gpu", "mem_used_MB"):
        vals = [tr[k][i] for i in steady if tr[k][i] is not None]
        if vals:
            st[k] = round(statistics.mean(vals), 1)
    lims = [tr["power_limit_W"][i] for i in steady if tr["power_limit_W"][i] is not None]
    if lims:
        st["enforced_limit_W"] = round(statistics.mean(lims), 1)
    thr = [int(tr["throttle"][i]) for i in steady if tr["throttle"][i] is not None]
    if thr:
        st["throttle"] = {n: round(sum(1 for m in thr if m & b) / len(thr), 2) for b, n in THROTTLE_BITS.items() if any(m & b for m in thr)}
    return st


def _pgid(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            return int(f.read().rsplit(")", 1)[1].split()[2])
    except Exception:
        return None


def wait_gpu_released(before, timeout=90):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if {p["pid"] for p in gpu_processes()} <= before:
            return True
        time.sleep(2)
    return False


def run_probe(sd, name, cfg, timeout_s, setting=None, env_extra=None, wrapper=None):
    """One fresh vLLM engine (probe.py) in its own process group while NVML samples power.
    Resumable: a unit whose raw result exists with ok=True is not re-run. The GPU setting (power cap / locked clock)
    is applied before the engine starts and the defaults are restored afterwards, even on failure.
    wrapper: optional argv prefix (e.g. an ncu / nsys command line) that launches the probe process."""
    out = f"{sd}/raw/{name}.json"
    prev = load_json(out)
    if prev and prev.get("ok"):
        return prev
    cfg_path, log_path, trace = f"{sd}/cfg/{name}.json", f"{sd}/logs/{name}.log", f"{sd}/traces/{name}.csv"
    save_json(cfg_path, cfg)
    tmp_out = out + ".probe"
    for p in (tmp_out, tmp_out + ".tmp"):
        if os.path.exists(p):
            os.remove(p)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(GPU_INDEX), HF_HUB_OFFLINE="1")
    env["PATH"] = f"{VENV}/bin" + os.pathsep + "/usr/local/cuda/bin" + os.pathsep + env.get("PATH", "")
    env.update(env_extra or {})
    before = {p["pid"] for p in gpu_processes()}
    t0 = time.time()
    applied, restored, s, p, rc = None, None, Sampler(), None, None
    try:
        applied = apply_setting(setting)
        with Sampler() as s, open(log_path, "w") as lf:
            p = subprocess.Popen(list(wrapper or []) + [VPY, f"{CODE}/probe.py", cfg_path, tmp_out], stdout=lf, stderr=subprocess.STDOUT,
                                 env=env, start_new_session=True)
            try:
                rc = p.wait(timeout=timeout_s * TIMEOUT_SCALE)
            except subprocess.TimeoutExpired:
                rc = -9
            finally:
                try:
                    os.killpg(p.pid, signal.SIGKILL)   # also removes vLLM's engine-core child
                except Exception:
                    pass
            wait_gpu_released(before, 90)
        s.save_csv(trace)
    finally:
        restored = restore_defaults() if setting else None
    foreign = sorted(pid for pid in s.pids - before if p is None or _pgid(pid) not in (None, p.pid))
    res = load_json(tmp_out) or {"ok": False, "error": "no result file (crashed or timed out)"}
    res.update(rc=rc, wall_s=round(time.time() - t0), name=name, cfg_model=cfg.get("model"), applied=applied, restored=restored,
               other_gpu_pids=sorted(before) + foreign)
    with open(log_path, errors="replace") as f:
        logtxt = f.read()
    if not res.get("ok"):
        res["error_lines"] = error_lines(logtxt)
    b = re.findall(r"Using (?:AttentionBackendEnum\.)?([A-Z0-9_]+)(?: attention)? backend", logtxt)
    if b:
        res["attention_backend"] = b[-1]
    m = re.findall(r"GPU KV cache size:\s*([\d,]+)\s*tokens", logtxt)
    if m:
        res["kv_cache_tokens"] = int(m[-1].replace(",", ""))
    tr = load_trace(trace)
    for ph in res.get("phases", []):
        toks = ph.get("output_tokens") or ph.get("prompt_tokens")
        ph.update(phase_stats(tr, ph["t_start"], ph["t_end"], toks))
        if toks and ph.get("dur"):
            ph["tok_per_s"] = round(toks / ph["dur"], 1)
    save_json(out, res)
    if os.path.exists(tmp_out):
        os.remove(tmp_out)
    log(f"  {name}: ok={res.get('ok')} in {res['wall_s']} s backend={res.get('attention_backend')} "
        f"kv={res.get('kv_cache_tokens')} {res.get('error', '')[:200]}")
    return res


def phase_of(res, name):
    return next((p for p in (res or {}).get("phases", []) if p.get("name") == name), {})
