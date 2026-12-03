#!/bin/bash
# Evaluate one model per array task (Task 10): line $SLURM_ARRAY_TASK_ID of results/celeba/mix/sets/tasks.txt.
# The time limit is a placeholder until the Task 12 timing is known.
#   sbatch --array=1-42 --account=torch_pr_352_courant --gres=gpu:1 --constraint="b200|h200|h100|l40s|rtx6000" --mem=24G --cpus-per-task=8 --time=03:00:00 slurm/run.sh bash slurm/jobs/mix_sample.sh
set -euo pipefail
export PYTHONPATH=/scratch/sl11412/pylibs/open_clip   # the CLIP judge needs open_clip
model=$(sed -n "${SLURM_ARRAY_TASK_ID}p" results/celeba/mix/sets/tasks.txt)
python -u -m celebaflow.pair_mix_eval --model "$model"
