#!/bin/bash
# Tries power-limit (-pl), locked-clock (-lgc) and application-clock (-ac) control on the allocated GPU,
# restores the defaults, and logs everything to checks/gpu_control_<timestamp>.log.
# Run inside a 1-GPU job, e.g.:
#   srun --partition=u22 --reservation=cs3406 --account=cs3406 --nodelist=node13 --gres=gpu:1 -c 2 --mem=8G --time=0:05:00 bash ~/team01_PAA/checks/gpu_control_check.sh
T=/home/cs3.406-a/team01_PAA
LOG=$T/checks/gpu_control_$(date +%Y%m%d_%H%M%S).log
exec > >(tee "$LOG") 2>&1
echo "host $(hostname) | job ${SLURM_JOB_ID:-none} | CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-} | user $(id -un)"
nvidia-smi -L
q() { nvidia-smi -i 0 --query-gpu=power.limit,power.default_limit,power.min_limit,power.max_limit,clocks.sm,clocks.max.sm,clocks.applications.graphics --format=csv,noheader; }
try() { echo; echo "\$ $*"; "$@"; echo "rc=$?"; }
echo "state before (limit, default, min, max, sm clock, max sm, app clock): $(q)"
try nvidia-smi -i 0 -pl 250
echo "after -pl : $(q)"
try nvidia-smi -i 0 -lgc 210,1500
echo "after -lgc: $(q)"
try nvidia-smi -i 0 -ac 9001,1500
echo "after -ac : $(q)"
echo; echo "--- restoring defaults (harmless if nothing changed)"
nvidia-smi -i 0 -pl "$(nvidia-smi -i 0 --query-gpu=power.default_limit --format=csv,noheader,nounits)" 2>&1 | tail -1
nvidia-smi -i 0 -rgc 2>&1 | tail -1
nvidia-smi -i 0 -rac 2>&1 | tail -1
echo "state after restore: $(q)"
echo; echo "--- sudo"; sudo -n -l 2>&1 | tail -2
echo; echo "--- internet from $(hostname)"
curl -sI -m 8 https://pypi.org | head -1 || true; echo "pypi rc=$?"
curl -sI -m 8 https://huggingface.co | head -1 || true; echo "huggingface rc=$?"
echo; echo "--- resources visible to this job: $(nproc) cores"; free -g | head -2
echo; echo "log: $LOG"
