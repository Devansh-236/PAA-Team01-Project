#!/bin/bash
# Optimization grid (Steps 2, 3, 5) on ONE L40S, light allocation; keeps running after logout. Resumes on resubmit.
#   Submit:  cd ~/team01_PAA && sbatch run_optimizations.sbatch
#SBATCH --job-name=paa-optgrid
#SBATCH --partition=u22
#SBATCH --reservation=cs3406
#SBATCH --account=cs3406
#SBATCH --nodelist=node13
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8000M
#SBATCH --time=12:00:00
#SBATCH --output=/home/cs3.406-a/team01_PAA/logs/slurm-%j.out
set -uo pipefail
T=/home/cs3.406-a/team01_PAA
export PAA_SERVER=turing OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
echo "job ${SLURM_JOB_ID} on $(hostname) | CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-} | $(date)"
nvidia-smi -L
"$T/envs/jupyter/bin/jupyter" nbconvert --to notebook --execute "$T/optimizations_grid.ipynb" \
    --output-dir "$T" --output optimizations_grid_executed --ExecutePreprocessor.timeout=-1
echo "finished $(date)"
cat "$T/runs/opt_grid_v1_turing/STATUS.md" 2>/dev/null
