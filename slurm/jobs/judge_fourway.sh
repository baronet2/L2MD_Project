#!/bin/bash
# Class-balanced 4-way Blond x Male classifier (celebaflow/judge.py) -> results/celeba/judges/fourway.
#   sbatch --account=torch_pr_352_courant --gres=gpu:1 --constraint="b200|h200|h100|l40s|rtx6000" --mem=46G --cpus-per-task=8 --time=06:00:00 slurm/run.sh bash slurm/jobs/judge_fourway.sh
set -euo pipefail
python -m pytest -q tests/test_judge.py
python -u -m celebaflow.judge fourway
