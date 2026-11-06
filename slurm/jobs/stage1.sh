#!/bin/bash
# Stage 1: unconditional flow model on CelebA 64x64, 200k steps (resumes from <out>/ckpt.pt), EMA snapshots for FID.
#   sbatch [flags] slurm/run.sh bash slurm/jobs/stage1.sh
set -euo pipefail
OUT=results/celeba/flow/uncond
mkdir -p $OUT
slurm/capture_env.sh $OUT/env.txt
python -u -m celebaflow.train_flow --out $OUT --compile --snapshot_every 25000
