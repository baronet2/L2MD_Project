#!/bin/bash
# Evaluate and sample one (model, w) per array task: line $SLURM_ARRAY_TASK_ID of results/celeba/mix_pairs/sample_tasks.txt (<pair> <model> <w>).
#   sbatch --array=1-N --account=torch_pr_352_courant --gres=gpu:1 --mem=24G --cpus-per-task=8 --time=03:00:00 slurm/run.sh bash slurm/jobs/pair_sample.sh
set -euo pipefail
export PYTHONPATH=/scratch/sl11412/pylibs/open_clip   # the CLIP judge needs open_clip
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID:?run as an array task}p" results/celeba/mix_pairs/sample_tasks.txt)
read -r PAIR MODEL W <<< "$LINE"
[[ -n "${W:-}" ]] || { echo "no task line $SLURM_ARRAY_TASK_ID in results/celeba/mix_pairs/sample_tasks.txt" >&2; exit 1; }
python -u -m celebaflow.pair_mix_eval --pair "$PAIR" --model "$MODEL" --ws "$W" --save_samples 8 --compile
