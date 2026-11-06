#!/bin/bash
# Task 1: FID@10k of every stage-1 EMA snapshot, then the loss/FID report.
#   sbatch [flags] slurm/run.sh bash slurm/jobs/stage1_fid.sh
set -euo pipefail
RUN=results/celeba/flow/uncond
for ck in $RUN/ema_step*.pt; do
    python -u -m celebaflow.fid --ckpt $ck
done
python -u -m celebaflow.fid --report $RUN --out figures/celeba/step3/stage1
