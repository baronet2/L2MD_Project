#!/bin/bash
# Moments of the J and P guidance fields for every trained model of one pair.
#   sbatch --account=torch_pr_352_courant --gres=gpu:1 --mem=24G --cpus-per-task=8 --time=01:00:00 slurm/run.sh bash slurm/jobs/pair_moments.sh black_smile
set -euo pipefail
PAIR=${1:?usage: pair_moments.sh <pair>}
python -u -m celebaflow.bias_variance --models_root results/celeba/mix_pairs/models \
    --out results/celeba/mix_pairs/moments --only "$PAIR" --sets results/celeba/mix_pairs/sets/$PAIR --val_key moments
