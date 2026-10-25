#!/bin/bash
# Interactive shell on node13 with exactly ONE L40S and the maximum CPU/RAM the limits allow:
# 64 cores x 8000 MB (partition MaxMemPerCPU) = ~500 GB. Interactive jobs on turing are capped at 6 h.
# This takes all of node13's cores, so nobody else can use its other 3 GPUs meanwhile.
# To share, override, e.g.:  CPUS=16 bash run_interactive.sh
CPUS=${CPUS:-64}
exec srun --pty --partition=u22 --reservation=cs3406 --account=cs3406 --nodelist=node13 \
     --gres=gpu:1 --ntasks=1 --cpus-per-task="$CPUS" --mem-per-cpu=8000M --time=6:00:00 bash
