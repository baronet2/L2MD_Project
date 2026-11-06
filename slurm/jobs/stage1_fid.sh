#!/bin/bash
# Task 1: FID@5k of the 100k and 200k stage-1 EMA snapshots, then the loss/FID report.
#   sbatch [flags] slurm/run.sh bash slurm/jobs/stage1_fid.sh
set -euo pipefail
RUN=results/celeba/flow/uncond
for step in 0100000 0200000; do
    python -u -m celebaflow.fid --ckpt $RUN/ema_step$step.pt --n 5000
done
python -u -m celebaflow.fid --report $RUN --out figures/celeba/step3/stage1
