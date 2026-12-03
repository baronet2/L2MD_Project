#!/bin/bash
# Moments of the J and P guidance fields for every trained condition (Task 9): tests, then the CLI.
#   sbatch --account=torch_pr_352_courant --gres=gpu:1 --constraint="b200|h200|h100|l40s|rtx6000" --mem=24G --cpus-per-task=8 --time=02:00:00 slurm/run.sh bash slurm/jobs/mix_moments.sh
set -euo pipefail
python -m pytest -q tests/test_bias_variance.py
python -u -m celebaflow.bias_variance --models_root results/celeba/mix/models --out results/celeba/mix/moments
