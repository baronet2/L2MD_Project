#!/bin/bash
# Fine-tune the 4-state model on one composed pool.
# Array task i trains on line i of results/celeba/mix_pairs/sets/tasks.txt (<pair> <model>), with training seed i.
#   sbatch --account=torch_pr_352_courant --array=1-N --gres=gpu:1 \
#       --mem=24G --cpus-per-task=8 --time=04:00:00 slurm/run.sh bash slurm/jobs/pair_train.sh
set -euo pipefail
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID:?run as an array task}p" results/celeba/mix_pairs/sets/tasks.txt)
read -r PAIR MODEL <<< "$LINE"
[[ -n "${MODEL:-}" ]] || { echo "no task line $SLURM_ARRAY_TASK_ID in results/celeba/mix_pairs/sets/tasks.txt" >&2; exit 1; }
SETS=results/celeba/mix_pairs/sets/$PAIR
OUT=results/celeba/mix_pairs/models/$MODEL
mkdir -p $OUT
slurm/capture_env.sh $OUT/env.txt
python -u -m celebaflow.train_flow --pool $SETS/$MODEL.npz --val_sets $SETS/val.npz --out $OUT \
    --init results/celeba/flow/uncond/ckpt.pt --steps 20000 --lr 1e-4 --warmup 2000 --ema 0.99 --val_every 1000 \
    --seed $SLURM_ARRAY_TASK_ID --compile
