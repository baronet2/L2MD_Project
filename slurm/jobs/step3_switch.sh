#!/bin/bash
# Step 3: joint-early vs joint-late guidance on the balanced-design model.
#   sbatch [flags] slurm/run.sh bash slurm/jobs/step3_switch.sh
set -euo pipefail
OUT=results/celeba/step3/switch
mkdir -p $OUT
slurm/capture_env.sh $OUT/env.txt
python -m pytest -q tests/test_step3_switch.py
python -u -m celebaflow.step3_switch --out $OUT
