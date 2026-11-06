#!/bin/bash
# Step 2: joint vs product under a classifier run.
#   sbatch [flags] slurm/run.sh bash slurm/jobs/step2.sh <name> [extra args, e.g. --heads sample200 --ts 1.0]
set -euo pipefail
NAME=$1; shift
mkdir -p results/celeba/independence/$NAME
~/.claude/skills/setting-up-analysis-environments/scripts/capture_env.sh results/celeba/independence/$NAME/env.txt
python -u -m celebaflow.independence classifiers --name "$NAME" "$@"
