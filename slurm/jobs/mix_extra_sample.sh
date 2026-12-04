#!/bin/bash
# Extra constant lambdas (1.25, 1.75, 2, 3, 4) on the first study's models; array task i samples line i of
# results/celeba/mix_extra/tasks.txt (<model> <w>) into results/celeba/mix_extra/eval/<model>/w<w>.
#   sbatch --array=1-84 --account=torch_pr_352_courant --gres=gpu:1 --mem=24G --cpus-per-task=8 --time=03:00:00 slurm/run.sh bash slurm/jobs/mix_extra_sample.sh
set -euo pipefail
export PYTHONPATH=/scratch/sl11412/pylibs/open_clip   # the CLIP judge needs open_clip
read -r MODEL W <<< "$(sed -n "${SLURM_ARRAY_TASK_ID:?run as an array task}p" results/celeba/mix_extra/tasks.txt)"
[[ -n "${W:-}" ]] || { echo "no task line $SLURM_ARRAY_TASK_ID" >&2; exit 1; }
python -u -m celebaflow.pair_mix_eval --model "$MODEL" --ws "$W" --lams 1.25,1.75,2,3,4 \
    --out results/celeba/mix_extra/eval/$MODEL/w$W --save_samples 8 --compile
