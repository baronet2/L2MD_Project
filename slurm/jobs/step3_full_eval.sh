#!/bin/bash
# Step 3 on all 12 groups: product vs joint evaluation, then the guidance-field measurement, for one design.
#   sbatch [flags] slurm/run.sh bash slurm/jobs/step3_full_eval.sh natural  results/celeba/step3
#   sbatch [flags] slurm/run.sh bash slurm/jobs/step3_full_eval.sh balanced results/celeba/step3_full
# The second argument holds <design>/ckpt.pt: the pilot's natural model (it does not depend on the groups),
# or the balanced model trained on all 12 groups. Noise seed 1: the pilot's choices (w, groups) were made on seed 0.
set -euo pipefail
DESIGN=$1; MODELS=$2
OUT=results/celeba/step3_full
mkdir -p $OUT/eval/$DESIGN $OUT/velocity
slurm/capture_env.sh $OUT/eval/$DESIGN/env.txt
python -m pytest -q tests/test_step3_eval.py tests/test_step3_sample.py
python -u -m celebaflow.step3_eval --design $DESIGN --groups figures/celeba/step3/groups.csv --step3_dir $MODELS \
    --out $OUT/eval --n 1000 --noise_seed 1 --ws 1,2,4,8,12,20 --grid_ws 1,4,8 --compile
python -m pytest -q tests/test_step3_velocity.py
python -u -m celebaflow.step3_velocity --model $MODELS/$DESIGN/ckpt.pt --design $DESIGN \
    --groups figures/celeba/step3/groups.csv --noise_seed 1 --out $OUT/velocity/$DESIGN.csv
