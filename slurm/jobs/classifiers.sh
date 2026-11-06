#!/bin/bash
# Six per-t classifiers on one GPU, then their validation accuracies and the t=1 probability cache.
#   sbatch [flags] slurm/run.sh bash slurm/jobs/classifiers.sh <name> [extra classifier args, e.g. --labels x.npy]
set -euo pipefail
NAME=$1; shift
mkdir -p results/celeba/classifiers/$NAME
~/.claude/skills/setting-up-analysis-environments/scripts/capture_env.sh results/celeba/classifiers/$NAME/env.txt
python -u -m celebaflow.classifier --name "$NAME" --heads sample1000 --steps 20000 "$@"
python -u -m celebaflow.classifier --name "$NAME" --accuracy
