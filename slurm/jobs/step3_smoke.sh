#!/bin/bash
# Step 3 smoke: 200 steps of each exposure design from the current stage-1 checkpoint, to time them.
#   sbatch [flags] slurm/run.sh bash slurm/jobs/step3_smoke.sh
set -euo pipefail
OUT=results/celeba/step3/smoke
INIT=results/celeba/flow/uncond/ckpt.pt
mkdir -p $OUT
cp $INIT $OUT/init.pt   # stage 1 is still training and rewrites its checkpoint every 5k steps
slurm/capture_env.sh $OUT/env.txt
COMMON="--init $OUT/init.pt --compile --steps 200 --log_every 50 --sample_every 200 --ckpt_every 200"
python -u -m celebaflow.train_flow --design natural --out $OUT/natural $COMMON
python -u -m celebaflow.train_flow --design balanced --out $OUT/balanced $COMMON
python -u -m celebaflow.train_flow --design separate --attrs 17,28 --out $OUT/separate $COMMON
