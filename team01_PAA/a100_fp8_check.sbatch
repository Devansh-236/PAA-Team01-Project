#!/bin/bash
# =====================================================================================================
#  A100 FP8 KV-cache check for vLLM (self-contained)
#
#  WHAT IT DOES: on one A100 it starts two vLLM engines (Qwen2.5-3B, FP16 weights), both pinned to the
#  FLASHINFER attention backend: one with an FP16 KV-cache and one with an FP8 KV-cache. It confirms both
#  start on FlashInfer and that the FP8 cache really holds ~2x the tokens (i.e. it is stored in 8 bits).
#  If "fp8" fails it automatically retries with "fp8_e5m2".
#
#  HOW TO RUN (on turing; runs on node10's A100):
#      sbatch a100_fp8_check.sbatch
#      squeue -u $USER                          # wait until it finishes (~45-60 min: install ~25, model ~12, check ~10-15)
#      cat ~/a100_fp8_check/RESULT.txt          # <-- send this file back
#
#  Everything is built inside ~/a100_fp8_check (~20 GB while running). CLEANUP IS AUTOMATIC: when the job ends
#  (success, failure or scancel) the environment, model and caches are deleted; only RESULT.txt, result.json and
#  logs/ (a few KB) are kept. To keep the environment for a re-run, submit with:  sbatch --export=ALL,KEEP_ENV=1 a100_fp8_check.sbatch
#  Nothing is installed system-wide and no sudo is needed. Uses 1 GPU, 8 CPU cores, 64 GB RAM, time limit 2 h.
# =====================================================================================================
#SBATCH --job-name=a100-fp8-check
#SBATCH --partition=u22
#SBATCH --nodelist=node10
#SBATCH --constraint=a100
##SBATCH --account=YOUR_ACCOUNT             # optional: if your Slurm account must be named (remove one '#')
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out

set -uo pipefail
W="$HOME/a100_fp8_check"
mkdir -p "$W"/{bin,cache,tmp,logs}

# ---------- cleanup: runs when the job ends, however it ends ----------
cleanup() {
    if [ "${KEEP_ENV:-0}" = "1" ]; then
        echo "== cleanup skipped (KEEP_ENV=1); environment kept in $W"
        return
    fi
    pkill -u "$(id -u)" -f "$W/probe.py" 2>/dev/null       # any engine still running from this check
    rm -rf "$W/venv" "$W/bootstrap" "$W/bin" "$W/cache" "$W/tmp" "$W/probe.py" "$W/check.py"
    echo "== cleanup done: removed environment, model and caches; kept $(du -sh "$W" 2>/dev/null | cut -f1) in $W:"
    ls -1 "$W" | sed 's/^/     /'
}
trap cleanup EXIT
export UV_CACHE_DIR="$W/cache/uv" UV_PYTHON_INSTALL_DIR="$W/cache/uv-python" HF_HOME="$W/cache/huggingface" \
       XDG_CACHE_HOME="$W/cache/xdg" VLLM_CACHE_ROOT="$W/cache/vllm" TRITON_CACHE_DIR="$W/cache/triton" \
       TORCHINDUCTOR_CACHE_DIR="$W/cache/inductor" FLASHINFER_WORKSPACE_BASE="$W/cache/flashinfer" TMPDIR="$W/tmp" \
       TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=8
[ -d /usr/local/cuda ] && export CUDA_HOME=/usr/local/cuda PATH="/usr/local/cuda/bin:$PATH"

echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date) | CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader

# ---------- 1. environment (built on the compute node; skipped if it already works) ----------
VPY="$W/venv/bin/python"
if ! "$VPY" -c "import vllm, flashinfer" >/dev/null 2>&1; then
    echo "== building environment in $W (~20-25 min on turing)"
    if [ ! -x "$W/bin/uv" ]; then
        curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$W/bin" UV_NO_MODIFY_PATH=1 sh >/dev/null 2>&1 \
            || { python3 -m venv "$W/bootstrap" && "$W/bootstrap/bin/pip" install -q uv && ln -sf "$W/bootstrap/bin/uv" "$W/bin/uv"; }
    fi
    UV="$W/bin/uv"
    rm -rf "$W/venv"
    # uv's self-contained CPython ships Python.h, which Triton needs to compile its CUDA helper at run time
    "$UV" venv "$W/venv" --python 3.12 --python-preference only-managed --seed -q || { echo "FATAL: venv creation failed"; exit 1; }
    "$UV" pip install -q --python "$VPY" vllm --torch-backend=auto 2>"$W/logs/pip_vllm.err" \
        || "$UV" pip install -q --python "$VPY" vllm 2>>"$W/logs/pip_vllm.err" \
        || { echo "FATAL: vLLM install failed"; tail -20 "$W/logs/pip_vllm.err"; exit 1; }
    "$VPY" -c "import flashinfer" >/dev/null 2>&1 || "$UV" pip install -q --python "$VPY" flashinfer-python 2>"$W/logs/pip_flashinfer.err" \
        || echo "WARNING: flashinfer-python install failed (see $W/logs/pip_flashinfer.err)"
fi
# FlashInfer JIT-compiles its kernels on first use and shells out to `ninja`
[ -x "$W/venv/bin/ninja" ] || "$W/bin/uv" pip install -q --python "$VPY" ninja 2>>"$W/logs/pip_ninja.err" || echo "WARNING: ninja install failed"
export PATH="$W/venv/bin:$PATH"          # engines must find the env's ninja (and python) on PATH
echo "ninja: $(command -v ninja || echo MISSING) | nvcc: $(nvcc --version 2>/dev/null | grep -o 'release [0-9.]*' || echo MISSING)"
"$VPY" -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__, '| cuda', torch.version.cuda)"
"$VPY" -c "import flashinfer; print('flashinfer', flashinfer.__version__)" 2>&1 | tail -1

# ---------- 2. model download ----------
"$VPY" -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-3B-Instruct')" >/dev/null 2>&1 \
    && echo "model ready" || echo "WARNING: model download failed (the check will report it)"

# ---------- 3. the check ----------
cat > "$W/check.py" <<'PYEOF'
import os, sys, json, re, subprocess, time, difflib, datetime

W = os.path.expanduser("~/a100_fp8_check")
VPY = sys.executable
MODEL = "Qwen/Qwen2.5-3B-Instruct"
BACKEND = "FLASHINFER"

PROBE = r'''
import json, sys, time, traceback
cfg = json.loads(sys.argv[1]); res = {"ok": False}
try:
    import vllm
    from vllm import LLM, SamplingParams
    llm = LLM(model=cfg["model"], dtype="float16", max_model_len=4096, gpu_memory_utilization=0.85,
              enable_prefix_caching=False, seed=0, attention_backend=cfg["backend"], **cfg["kv"])
    try:
        res["kv_dtype_effective"] = str(llm.llm_engine.vllm_config.cache_config.cache_dtype)
    except Exception:
        pass
    prompts = ["The capital of France is", "Explain what a GPU is in one sentence.", "Write a haiku about the monsoon."]
    res["texts"] = [o.outputs[0].text for o in llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=48), use_tqdm=False)]
    sp = SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True)
    t = time.time(); outs = llm.generate(["Tell me a long story about a robot."] * 16, sp, use_tqdm=False); dt = time.time() - t
    res["decode_b16_tok_per_s"] = round(sum(len(o.outputs[0].token_ids) for o in outs) / dt, 1)
    res["ok"] = True
except Exception as e:
    res["error"] = f"{type(e).__name__}: {e}"[:600]
print("PROBE_RESULT " + json.dumps(res), flush=True)
'''
open(f"{W}/probe.py", "w").write(PROBE)


def run_engine(name, kv):
    t0 = time.time()
    try:
        p = subprocess.run([VPY, f"{W}/probe.py", json.dumps({"model": MODEL, "backend": BACKEND, "kv": kv})],
                           capture_output=True, text=True, timeout=1500)
        log = p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:
        dec = lambda x: x.decode(errors="ignore") if isinstance(x, bytes) else (x or "")
        log = dec(e.stdout) + dec(e.stderr) + "\nTIMEOUT after 1500 s"
    open(f"{W}/logs/{name}.log", "w").write(log)
    m = re.search(r"PROBE_RESULT (.*)", log)
    r = json.loads(m.group(1)) if m else {"ok": False, "error": "engine process died or timed out (see log)"}
    used = re.findall(r"Using (?:AttentionBackendEnum\.)?([A-Z0-9_]+)(?: attention)? backend", log)
    kvt = re.findall(r"GPU KV cache size:\s*([\d,]+)\s*tokens", log)
    r.update(name=name, kv=kv.get("kv_cache_dtype", "auto(fp16)"), backend_used=used[-1] if used else None,
             kv_cache_tokens=int(kvt[-1].replace(",", "")) if kvt else None, seconds=round(time.time() - t0))
    if not r["ok"]:
        r["error_lines"] = [l.strip()[:220] for l in log.splitlines()
                            if re.search(r"Error|not supported|requires|NotImplemented|Unsupported", l) and not l.startswith("PROBE_RESULT")][-5:]
    return r


gpu = subprocess.run("nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader",
                     shell=True, capture_output=True, text=True).stdout.strip()
import vllm
try:
    import flashinfer; fi = flashinfer.__version__
except Exception as e:
    fi = f"NOT importable ({type(e).__name__})"

runs = [run_engine("fp16kv", {})]
fp8 = run_engine("fp8kv", {"kv_cache_dtype": "fp8"})
runs.append(fp8)
if not fp8["ok"]:                                    # automatic second try with the other FP8 format
    fp8 = run_engine("fp8_e5m2kv", {"kv_cache_dtype": "fp8_e5m2"})
    runs.append(fp8)
f16 = runs[0]

checks = {
    "FP16 engine started": bool(f16.get("ok")),
    "FP8 engine started": bool(fp8.get("ok")),
    f"both used {BACKEND}": f16.get("backend_used") == fp8.get("backend_used") == BACKEND,
    "FP8 cache holds ~2x the tokens": bool(f16.get("kv_cache_tokens") and fp8.get("kv_cache_tokens")
                                           and fp8["kv_cache_tokens"] / f16["kv_cache_tokens"] > 1.8),
}
verdict = "PASS" if all(checks.values()) else "FAIL"

L = [f"A100 FP8 KV-cache check  |  {datetime.datetime.now():%Y-%m-%d %H:%M}  |  host {os.uname().nodename}  |  job {os.environ.get('SLURM_JOB_ID', '-')}",
     f"GPU: {gpu}", f"vllm {vllm.__version__} | flashinfer {fi} | pinned backend {BACKEND}", ""]
for r in runs:
    L.append(f"[{r['name']}] kv={r['kv']} ok={r['ok']} backend={r['backend_used']} kv_cache_tokens={r['kv_cache_tokens']} "
             f"kv_dtype={r.get('kv_dtype_effective')} decode_b16={r.get('decode_b16_tok_per_s')} tok/s ({r['seconds']} s)")
    if not r["ok"]:
        L.append(f"    error: {r.get('error')}")
        L += [f"    | {l}" for l in r.get("error_lines", [])]
if f16.get("kv_cache_tokens") and fp8.get("kv_cache_tokens"):
    L.append(f"KV capacity ratio {fp8['kv']}/fp16: {fp8['kv_cache_tokens'] / f16['kv_cache_tokens']:.2f}x")
if f16.get("texts") and fp8.get("texts"):
    sim = [round(difflib.SequenceMatcher(None, a, b).ratio(), 2) for a, b in zip(f16["texts"], fp8["texts"])]
    L.append(f"FP8 vs FP16 output similarity (1.0 = identical): {sim}")
    L.append(f"  fp16: {f16['texts'][0][:80]!r}")
    L.append(f"  fp8 : {fp8['texts'][0][:80]!r}")
L += ["", "Checks:"] + [f"  [{'x' if v else ' '}] {k}" for k, v in checks.items()] + ["", f"VERDICT: {verdict}"]
L.append(f"  -> FP8 KV-cache (kv_cache_dtype={fp8['kv']!r}) is usable on this A100 with FLASHINFER." if verdict == "PASS" else
         "  -> FP8 KV-cache NOT usable as configured; the error lines above say why.")
text = "\n".join(L)
open(f"{W}/RESULT.txt", "w").write(text + "\n")
json.dump(runs, open(f"{W}/result.json", "w"), indent=1)
print(text)
PYEOF

echo "== running the check (two engine starts, ~5 min)"
"$VPY" "$W/check.py"
echo
echo "Done at $(date). Please send back:  $W/RESULT.txt   (engine logs are in $W/logs/ if needed)"
nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l | sed 's/^/GPU processes left from this job: /'
# cleanup() runs automatically now (trap on EXIT)
