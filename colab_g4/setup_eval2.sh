#!/bin/bash
# Eval 2 environment on a fresh Colab G4 VM: the Eval 1 software stack, pinned, so differences are model/backend, not version.
#   /content/env    vLLM env (uv-managed CPython 3.12)      /content/cache  HF / uv / compile caches
set -u
CACHE=/content/cache; VENV=/content/env; OUT=/content/out
mkdir -p $CACHE $OUT/env $OUT/logs
export UV_CACHE_DIR=$CACHE/uv UV_PYTHON_INSTALL_DIR=$CACHE/uv-python HF_HOME=$CACHE/huggingface
t0=$(date +%s)
echo "setup start $(date -u)"
command -v uv >/dev/null || pip install -q -U uv || exit 1
PIN_OK=1
[ -f $OUT/env/PIN_FALLBACK ] && PIN_OK=0   # a re-run after a fallback must not claim the pinned stack
if ! $VENV/bin/python -c "import vllm" 2>/dev/null; then
    rm -rf $VENV
    # uv's self-contained CPython ships Python.h, which Triton needs to compile its CUDA helper at run time
    uv venv $VENV --python 3.12 --python-preference only-managed --seed -q || exit 1
    if ! uv pip install -q --python $VENV/bin/python "vllm==0.32.0" --torch-backend=auto 2>$OUT/logs/pip_vllm.err; then
        echo "WARNING: pinned vllm==0.32.0 failed; falling back to latest (recorded in env/versions.json)"
        PIN_OK=0; touch $OUT/env/PIN_FALLBACK
        uv pip install -q --python $VENV/bin/python vllm --torch-backend=auto 2>>$OUT/logs/pip_vllm.err \
            || { echo "FATAL: vLLM install failed"; tail -20 $OUT/logs/pip_vllm.err; exit 1; }
    fi
fi
uv pip install -q --python $VENV/bin/python ninja nvidia-ml-py datasets "flashinfer-python==0.7.0.post1" "transformers==5.19.0" 2>$OUT/logs/pip_extra.err \
    || uv pip install -q --python $VENV/bin/python ninja nvidia-ml-py datasets flashinfer-python 2>>$OUT/logs/pip_extra.err \
    || uv pip install -q --python $VENV/bin/python ninja nvidia-ml-py datasets 2>>$OUT/logs/pip_extra.err
PIN_OK=$PIN_OK $VENV/bin/python - <<'PY'
import vllm, torch, json, os, importlib.metadata as md
v = {"vllm": vllm.__version__, "torch": torch.__version__, "torch_cuda": torch.version.cuda, "pinned_stack": os.environ["PIN_OK"] == "1"}
for p in ("flashinfer-python", "transformers", "nvidia-ml-py", "triton", "datasets"):
    try: v[p] = md.version(p)
    except Exception: v[p] = None
json.dump(v, open("/content/out/env/versions.json", "w"), indent=1); print("versions:", v)
PY
$VENV/bin/pip freeze > $OUT/env/pip_freeze.txt 2>/dev/null || uv pip freeze --python $VENV/bin/python > $OUT/env/pip_freeze.txt
HF_HUB_ENABLE_HF_TRANSFER=0 $VENV/bin/python -c "
from huggingface_hub import snapshot_download
for m in ('Qwen/Qwen2.5-Coder-3B-Instruct', 'Qwen/Qwen2.5-Coder-0.5B-Instruct', 'Qwen/Qwen2.5-3B-Instruct'):
    print(m, snapshot_download(m, allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model', 'tokenizer*']))
" || exit 1
have_tool() { command -v $1 >/dev/null || ls /usr/local/cuda*/bin/$1 /opt/nvidia/nsight-*/*/$1 /opt/nvidia/nsight-*/*/bin/$1 >/dev/null 2>&1; }
if ! have_tool ncu || ! have_tool nsys; then   # same apt fallback as the Week-1 notebook; newest packages (Blackwell support)
    echo "installing Nsight Compute / Systems from the CUDA apt repo"
    apt-get update -qq >/dev/null 2>&1
    . /etc/os-release; dist=ubuntu${VERSION_ID//./}
    apt-cache search --names-only nsight | grep -q . || (cd /tmp && wget -q https://developer.download.nvidia.com/compute/cuda/repos/$dist/x86_64/cuda-keyring_1.1-1_all.deb \
        && dpkg -i cuda-keyring_1.1-1_all.deb && apt-get update -qq) >/dev/null 2>&1
    pk=$(apt-cache search --names-only '^nsight-(systems|compute)-[0-9]' | awk '{print $1}' | sort -V)
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends $(echo "$pk" | grep nsight-systems | tail -1) \
        $(echo "$pk" | grep nsight-compute | tail -1) > $OUT/logs/apt_nsight.log 2>&1 || echo "WARNING: Nsight install failed (5c will be skipped)"
fi
for t in ncu nsys; do echo "$t: $(command -v $t || ls /usr/local/cuda*/bin/$t /opt/nvidia/nsight-*/*/$t /opt/nvidia/nsight-*/*/bin/$t 2>/dev/null | tail -1)"; done
echo "setup done in $(( ($(date +%s) - t0) / 60 )) min"
