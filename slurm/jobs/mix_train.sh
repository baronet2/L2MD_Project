#!/bin/bash
# Stage 2 of the guidance-mixing experiment: fine-tune the 4-state model on one composed pool.
# Array task i trains on the pool named on line i of results/celeba/mix/sets/tasks.txt, with training seed i.
#   sbatch --account=torch_pr_352_courant --array=1-23 --gres=gpu:1 \
#       --mem=24G --cpus-per-task=8 --time=03:00:00 slurm/run.sh bash slurm/jobs/mix_train.sh
set -euo pipefail
NAME=$(sed -n "${SLURM_ARRAY_TASK_ID}p" results/celeba/mix/sets/tasks.txt)
OUT=results/celeba/mix/models/$NAME
mkdir -p $OUT
slurm/capture_env.sh $OUT/env.txt
python -u -m celebaflow.train_flow --pool results/celeba/mix/sets/$NAME.npz --out $OUT \
    --init results/celeba/flow/uncond/ckpt.pt --steps 20000 --lr 1e-4 --warmup 2000 --ema 0.99 --val_every 1000 \
    --seed $SLURM_ARRAY_TASK_ID --compile
