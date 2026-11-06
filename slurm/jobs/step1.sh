#!/bin/bash
# Step 1: label-table joint vs product.  sbatch [flags] slurm/run.sh bash slurm/jobs/step1.sh
set -euo pipefail
mkdir -p results/celeba/independence
slurm/capture_env.sh results/celeba/independence/env_step1.txt
python -u -m celebaflow.independence labels --split train
