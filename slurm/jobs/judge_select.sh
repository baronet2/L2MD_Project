#!/bin/bash
# Stage-0 judge selection: fit prior_rule, score all candidates on val/test, write selection.json, selected.txt, grids.
#   sbatch --account=torch_pr_352_courant --gres=gpu:1 --constraint="b200|h200|h100|l40s|rtx6000" --mem=24G --cpus-per-task=8 --time=01:00:00 slurm/run.sh bash slurm/jobs/judge_select.sh
set -euo pipefail
export PYTHONPATH=/scratch/sl11412/pylibs/open_clip:${PYTHONPATH:-}
python -m pytest -q tests/test_judge.py
python -u -m celebaflow.judge select
