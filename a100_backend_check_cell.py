# ============ Colab A100: can vLLM run an FP8 KV-cache on this GPU? (one self-contained cell) ============
# Runtime -> Change runtime type -> A100 GPU, then run this cell. First run: ~8-12 min (install + model download).
# vLLM + FlashInfer go into a separate env (/content/vllm-env) so Colab's own PyTorch is left untouched;
# re-running the cell skips the install.
# Starts two vLLM engines in separate processes, both pinned to the same attention backend:
#   (1) FP16 KV-cache   (2) FP8 KV-cache
# A100 (SM 8.0) has no FP8 tensor cores, but an FP8 KV-cache is a *storage* format: K/V are kept in 8 bits and
# converted back to FP16 inside the attention kernel. That still halves KV memory and KV traffic, which is what the
# project's KV-quantization arm needs. The check passes only if BOTH engines start on the pinned backend AND the
# FP8 cache really holds ~2x the tokens of the FP16 cache.
import os, sys, json, re, subprocess, tempfile, time, difflib

# ---------------- one-time setup: vLLM + FlashInfer in an isolated env ----------------
VENV = "/content/vllm-env"
VLLM_PYTHON = f"{VENV}/bin/python"

def _run(cmd, timeout=3600):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout + p.stderr).strip()

def _env_ready():
    return os.path.exists(VLLM_PYTHON) and subprocess.run([VLLM_PYTHON, "-c", "import vllm, flashinfer"], capture_output=True).returncode == 0

if not _env_ready():
    t0 = time.time()
    print("installing uv, vLLM and FlashInfer into", VENV, "(one time, ~5-8 min) ...")
    _run(f"{sys.executable} -m pip install -q -U uv")
    rc, out = _run(f"{sys.executable} -m uv venv {VENV} --python 3.12 --python-preference only-managed --seed")
    if rc != 0:
        raise SystemExit("venv creation failed:\n" + out[-1500:])
    rc, out = _run(f"{sys.executable} -m uv pip install --python {VLLM_PYTHON} vllm --torch-backend=auto")
    if rc != 0 and "torch-backend" in out:
        rc, out = _run(f"{sys.executable} -m uv pip install --python {VLLM_PYTHON} vllm")
    if rc != 0:
        raise SystemExit("vLLM install failed:\n" + out[-1500:])
    if subprocess.run([VLLM_PYTHON, "-c", "import flashinfer"], capture_output=True).returncode != 0:
        rc, out = _run(f"{sys.executable} -m uv pip install --python {VLLM_PYTHON} flashinfer-python")
        print("flashinfer install:", "ok" if rc == 0 else "FAILED\n" + out[-800:])
    print(f"setup done in {(time.time() - t0) / 60:.1f} min")
else:
    print("vLLM env already set up:", VENV)
# FlashInfer JIT-compiles its kernels on first use and shells out to `ninja`
if not os.path.exists(f"{VENV}/bin/ninja"):
    rc, out = _run(f"{sys.executable} -m uv pip install --python {VLLM_PYTHON} ninja")
    print("ninja install:", "ok" if rc == 0 else "FAILED\n" + out[-800:])

# ---------------- the check ----------------
MODEL = "Qwen/Qwen2.5-3B-Instruct"
ATTENTION_BACKEND = "FLASHINFER"
KV_VARIANTS = {"fp16kv": {}, "fp8kv": {"kv_cache_dtype": "fp8"}}   # add "fp8_e5m2kv": {"kv_cache_dtype": "fp8_e5m2"} if fp8 fails
GPU_INDEX = 0
WORK = tempfile.mkdtemp(prefix="backend_check_", dir="/content" if os.path.isdir("/content") else None)

PROBE = r'''
import json, sys, time, traceback
cfg = json.loads(sys.argv[1]); res = {"ok": False}
try:
    import vllm
    from vllm import LLM, SamplingParams
    res["vllm"] = vllm.__version__
    llm = LLM(model=cfg["model"], dtype="float16", max_model_len=4096, gpu_memory_utilization=0.85,
              enable_prefix_caching=False, seed=0, attention_backend=cfg["backend"], **cfg["kv"])
    try:
        res["kv_dtype_effective"] = str(llm.llm_engine.vllm_config.cache_config.cache_dtype)
    except Exception:
        pass
    prompts = ["The capital of France is", "Explain what a GPU is in one sentence.", "Write a haiku about the monsoon."]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=48), use_tqdm=False)
    res["texts"] = [o.outputs[0].text for o in outs]
    sp = SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True)
    t = time.time(); outs = llm.generate(["Tell me a long story about a robot."] * 16, sp, use_tqdm=False); dt = time.time() - t
    res["decode_b16_tok_per_s"] = round(sum(len(o.outputs[0].token_ids) for o in outs) / dt, 1)
    res["ok"] = True
except Exception as e:
    res["error"] = f"{type(e).__name__}: {e}"[:800]; res["traceback"] = traceback.format_exc()[-1500:]
print("PROBE_RESULT " + json.dumps(res), flush=True)
'''
probe_path = os.path.join(WORK, "probe.py")
open(probe_path, "w").write(PROBE)

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (p.stdout + p.stderr).strip()

print("GPU:", sh(f"nvidia-smi -i {GPU_INDEX} --query-gpu=name,compute_cap,driver_version,memory.total --format=csv,noheader"))
print("versions:", sh(f'{VLLM_PYTHON} -c "import vllm, torch; print(\'vllm\', vllm.__version__, \'| torch\', torch.__version__, torch.version.cuda)"').splitlines()[-1])
fi = sh(f'{VLLM_PYTHON} -c "import flashinfer; print(flashinfer.__version__)"').splitlines()[-1]
print("flashinfer:", fi if "Error" not in fi else "NOT importable -> FLASHINFER backend cannot be used (see install output above)")
if "A100" not in sh(f"nvidia-smi -i {GPU_INDEX} --query-gpu=name --format=csv,noheader"):
    print("WARNING: this runtime is not an A100 -> Runtime > Change runtime type > A100 GPU")

results = {}
# engines must find the env's ninja on PATH; FlashInfer's JIT also needs nvcc (CUDA_HOME)
env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(GPU_INDEX), TOKENIZERS_PARALLELISM="false",
           PATH=f"{VENV}/bin:/usr/local/cuda/bin:" + os.environ.get("PATH", ""))
if os.path.isdir("/usr/local/cuda"):
    env.setdefault("CUDA_HOME", "/usr/local/cuda")
print("ninja:", sh(f"PATH={env['PATH']} command -v ninja") or "MISSING",
      "| nvcc:", (re.findall(r"release [\d.]+", sh(f"PATH={env['PATH']} nvcc --version")) or ["MISSING"])[0])
for name, kv in KV_VARIANTS.items():
    t0 = time.time()
    p = subprocess.run([VLLM_PYTHON, probe_path, json.dumps({"model": MODEL, "backend": ATTENTION_BACKEND, "kv": kv})],
                       capture_output=True, text=True, env=env, timeout=1800)
    log = p.stdout + p.stderr
    open(os.path.join(WORK, f"{name}.log"), "w").write(log)
    m = re.search(r"PROBE_RESULT (.*)", log)
    r = json.loads(m.group(1)) if m else {"ok": False, "error": "engine process died (see log)"}
    used = re.findall(r"Using (?:AttentionBackendEnum\.)?([A-Z0-9_]+)(?: attention)? backend", log)   # pinned or auto wording
    kvt = re.findall(r"GPU KV cache size:\s*([\d,]+)\s*tokens", log)
    r.update(backend_used=used[-1] if used else None, kv_cache_tokens=int(kvt[-1].replace(",", "")) if kvt else None,
             seconds=round(time.time() - t0))
    if not r["ok"]:
        r["error_lines"] = [l.strip()[:250] for l in log.splitlines() if re.search(r"Error|not supported|requires|NotImplemented", l)][-6:]
    results[name] = r
    print(f"\n[{name}] ok={r['ok']} | backend={r['backend_used']} | KV cache {r['kv_cache_tokens']} tokens | "
          f"kv dtype {r.get('kv_dtype_effective')} | decode b16 {r.get('decode_b16_tok_per_s')} tok/s | {r['seconds']} s")
    if not r["ok"]:
        print("  error:", r.get("error")); [print("   ", l) for l in r.get("error_lines", [])]

# ---------------- verdict ----------------
f16, f8 = results.get("fp16kv", {}), results.get("fp8kv", {})
checks = {
    "both engines started": bool(f16.get("ok") and f8.get("ok")),
    f"both on {ATTENTION_BACKEND}": f16.get("backend_used") == f8.get("backend_used") == ATTENTION_BACKEND,
    "FP8 cache holds ~2x tokens": bool(f16.get("kv_cache_tokens") and f8.get("kv_cache_tokens")
                                       and f8["kv_cache_tokens"] / f16["kv_cache_tokens"] > 1.8),
}
if f16.get("texts") and f8.get("texts"):
    sim = [round(difflib.SequenceMatcher(None, a, b).ratio(), 2) for a, b in zip(f16["texts"], f8["texts"])]
    print("\nFP8 vs FP16 output similarity (1.0 = identical):", sim)
    for a, b in zip(f16["texts"][:1], f8["texts"][:1]):
        print("  fp16:", repr(a[:90])); print("  fp8 :", repr(b[:90]))
if f16.get("kv_cache_tokens") and f8.get("kv_cache_tokens"):
    print(f"KV capacity ratio FP8/FP16: {f8['kv_cache_tokens'] / f16['kv_cache_tokens']:.2f}x")
print("\nChecks:", json.dumps(checks, indent=1))
if all(checks.values()):
    print(f"VERDICT: PASS - FP8 KV-cache works on this GPU; use ATTENTION_BACKEND = {ATTENTION_BACKEND!r} for every grid cell.")
else:
    print("VERDICT: FAIL - see errors above. Next: try KV 'fp8_e5m2'; TRITON_ATTN needs SM 8.9+, so it will not help on an A100.")
print("logs:", WORK)
json.dump(results, open(os.path.join(WORK, "backend_check.json"), "w"), indent=1)
