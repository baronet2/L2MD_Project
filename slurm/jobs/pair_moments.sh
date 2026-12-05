#!/bin/bash
# Moments of the J and P guidance fields for every trained model of one condition (a pair, or <pair>_m100).
#   sbatch --account=torch_pr_352_courant --gres=gpu:1 --mem=24G --cpus-per-task=8 --time=01:00:00 slurm/run.sh bash slurm/jobs/pair_moments.sh black_smile
set -euo pipefail
CONDITION=${1:?usage: pair_moments.sh <condition>}
PAIR=${CONDITION%_m[0-9]*}
python -u -m celebaflow.bias_variance --models_root results/celeba/mix_pairs/models \
    --out results/celeba/mix_pairs/moments --only "$CONDITION" --sets results/celeba/mix_pairs/sets/$PAIR --val_key moments
