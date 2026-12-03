#!/bin/bash
# Evaluate and sample one model per array task: line $SLURM_ARRAY_TASK_ID of results/celeba/mix/sets/tasks.txt. Lines 22-23 are the reference models, which are not sampled.
#   sbatch --array=1-21 --account=torch_pr_352_courant --gres=gpu:1 --mem=24G --cpus-per-task=8 --time=03:00:00 slurm/run.sh bash slurm/jobs/mix_sample.sh
set -euo pipefail
export PYTHONPATH=/scratch/sl11412/pylibs/open_clip   # the CLIP judge needs open_clip
model=$(sed -n "${SLURM_ARRAY_TASK_ID}p" results/celeba/mix/sets/tasks.txt)
python -u -m celebaflow.pair_mix_eval --model "$model" --save_samples 8 --compile
