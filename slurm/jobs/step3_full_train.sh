#!/bin/bash
# Step 3 on all 12 groups of groups.csv: a balanced-design model whose evaluated subsets are all 12.
# 30k steps keeps per-condition exposure near the 3-group pilot's (10k steps): about 290k examples per subset
# (pilot 384k) and 160k per single attribute (pilot 144k).
#   sbatch [flags] slurm/run.sh bash slurm/jobs/step3_full_train.sh
set -euo pipefail
OUT=results/celeba/step3_full/balanced
mkdir -p $OUT
slurm/capture_env.sh $OUT/env.txt
python -u -m celebaflow.train_flow --design balanced --groups figures/celeba/step3/groups.csv --steps 30000 \
    --init results/celeba/flow/uncond/ckpt.pt --out $OUT --compile
