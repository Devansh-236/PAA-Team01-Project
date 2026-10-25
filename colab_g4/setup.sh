#!/bin/bash
# Fresh environment for the G4 (RTX PRO 6000) run. Everything lives under /content; nothing is reused from earlier runs.
#   /content/env    vLLM env (uv-managed CPython 3.12, latest stable vLLM, torch picked for the driver)
#   /content/cache  Hugging Face / uv / compile caches
set -u
CACHE=/content/cache; VENV=/content/env; OUT=/content/out
mkdir -p $CACHE $OUT/env $OUT/logs
export UV_CACHE_DIR=$CACHE/uv UV_PYTHON_INSTALL_DIR=$CACHE/uv-python HF_HOME=$CACHE/huggingface
t0=$(date +%s)
echo "setup start $(date -u)"
command -v uv >/dev/null || pip install -q -U uv || exit 1
if ! $VENV/bin/python -c "import vllm" 2>/dev/null; then
    rm -rf $VENV
    # uv's self-contained CPython ships Python.h, which Triton needs to compile its CUDA helper at run time
    uv venv $VENV --python 3.12 --python-preference only-managed --seed -q || exit 1
    uv pip install -q --python $VENV/bin/python vllm --torch-backend=auto 2>$OUT/logs/pip_vllm.err \
        || uv pip install -q --python $VENV/bin/python vllm 2>>$OUT/logs/pip_vllm.err \
        || { echo "FATAL: vLLM install failed"; tail -20 $OUT/logs/pip_vllm.err; exit 1; }
fi
# ninja: FlashInfer JIT-compiles kernels on first use; nvidia-ml-py: power sampling; datasets: workloads
uv pip install -q --python $VENV/bin/python ninja nvidia-ml-py datasets flashinfer-python 2>$OUT/logs/pip_extra.err \
    || uv pip install -q --python $VENV/bin/python ninja nvidia-ml-py datasets 2>>$OUT/logs/pip_extra.err
$VENV/bin/python - <<'PY'
import vllm, torch, json, importlib.metadata as md
v = {"vllm": vllm.__version__, "torch": torch.__version__, "torch_cuda": torch.version.cuda}
for p in ("flashinfer-python", "transformers", "nvidia-ml-py", "triton", "datasets"):
    try: v[p] = md.version(p)
    except Exception: v[p] = None
json.dump(v, open("/content/out/env/versions.json", "w"), indent=1); print("versions:", v)
PY
$VENV/bin/pip freeze > $OUT/env/pip_freeze.txt 2>/dev/null || uv pip freeze --python $VENV/bin/python > $OUT/env/pip_freeze.txt
HF_HUB_ENABLE_HF_TRANSFER=0 $VENV/bin/python -c "
from huggingface_hub import snapshot_download
for m in ('Qwen/Qwen2.5-3B-Instruct', 'Qwen/Qwen2.5-0.5B-Instruct'):
    print(m, snapshot_download(m, allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model', 'tokenizer*']))
" || exit 1
echo "setup done in $(( ($(date +%s) - t0) / 60 )) min"
