#!/bin/bash
# Steps 1-4 only (preflight, vLLM install + model download, power-sensor test, engine check) on ONE L40S,
# with a light allocation. The job ends as soon as Step 4 finishes.   Submit:  cd ~/team01_PAA && sbatch run_steps1to4.sbatch
#SBATCH --job-name=paa-steps1-4
#SBATCH --partition=u22
#SBATCH --reservation=cs3406
#SBATCH --account=cs3406
#SBATCH --nodelist=node13
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8000M
#SBATCH --time=2:00:00
#SBATCH --output=/home/cs3.406-a/team01_PAA/logs/slurm-%j.out
set -uo pipefail
T=/home/cs3.406-a/team01_PAA
export PAA_STOP_AFTER_STEP=4
# keep math libraries to the job's cores (turing limits per-user processes/threads)
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
echo "job ${SLURM_JOB_ID} on $(hostname) | CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-} | $(date)"
echo "limits: max user processes $(ulimit -u) | open files $(ulimit -n) | cores $(nproc)"
nvidia-smi -L
# Jupyter kernel env must be built on node13 (Ubuntu 22.04, Python 3.10), not on the login node
if ! "$T/envs/jupyter/bin/python" -c "import nbconvert, ipykernel, pynvml, matplotlib" 2>/dev/null; then
  echo "building $T/envs/jupyter on $(hostname) ..."
  rm -rf "$T/envs/jupyter"
  python3 -m venv "$T/envs/jupyter"
  PIP_CACHE_DIR="$T/cache/pip" "$T/envs/jupyter/bin/pip" install -q --upgrade pip
  PIP_CACHE_DIR="$T/cache/pip" "$T/envs/jupyter/bin/pip" install -q jupyterlab nbconvert ipykernel nvidia-ml-py matplotlib
fi
"$T/envs/jupyter/bin/python" -c "import nbconvert, sys; print('jupyter env ok:', sys.version.split()[0], 'nbconvert', nbconvert.__version__)"
"$T/envs/jupyter/bin/jupyter" nbconvert --to notebook --execute "$T/baseline_l40s.ipynb" \
    --output-dir "$T" --output baseline_l40s_steps1to4_executed --ExecutePreprocessor.timeout=-1
echo "finished $(date)"
cat "$T/runs/baseline_3b_fp16_l40s_v1/STATUS.md" 2>/dev/null
