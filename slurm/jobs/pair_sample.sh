#!/bin/bash
# Evaluate and sample one model at every w per array task: line $SLURM_ARRAY_TASK_ID of
# results/celeba/mix_pairs/sample_tasks.txt (<pair> <model>). Each w writes to its own eval/<model>/w<w>/, and cells
# already done are skipped, so a resubmit after a timeout only does what is left.
#   sbatch --array=<lines> --account=torch_pr_352_courant --gres=gpu:1 --mem=24G --cpus-per-task=8 --time=08:00:00 slurm/run.sh bash slurm/jobs/pair_sample.sh
set -euo pipefail
export PYTHONPATH=/scratch/sl11412/pylibs/open_clip   # the CLIP judge needs open_clip
read -r PAIR MODEL <<< "$(sed -n "${SLURM_ARRAY_TASK_ID:?run as an array task}p" results/celeba/mix_pairs/sample_tasks.txt)"
[[ -n "${MODEL:-}" ]] || { echo "no task line $SLURM_ARRAY_TASK_ID in results/celeba/mix_pairs/sample_tasks.txt" >&2; exit 1; }
for W in 1 2 4 8; do
  python -u -m celebaflow.pair_mix_eval --pair "$PAIR" --model "$MODEL" --ws "$W" --n_tune 0 --save_samples 8 --compile
done
