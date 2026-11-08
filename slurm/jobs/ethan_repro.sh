#!/bin/bash
# Rerun Ethan's balanced stage-2 composition experiments (origin/celeba, slurm/stage2.sbatch) on this branch's
# stage-1 checkpoint, with his recorded training arguments (train_args in figures/celeba/<run>/results.json):
# group fractions 0.15,0.3,0.3,0.25 and --resample_obs. 12 array tasks: 4 runs x training seeds 0, 1, 2.
# Seeds change the training (init, batches, label draws); the sampling noise is fixed (composition.py).
# The first rerun (results/celeba/ethan_repro, equal fractions, fixed observed labels) is kept for reference.
#   sbatch [flags] --array=1-12 slurm/run.sh bash slurm/jobs/ethan_repro.sh
set -euo pipefail
RUNS=(blond_male:0.1 blond_male:0.3 glasses_female:0.1 glasses_female:0.3)
I=$((SLURM_ARRAY_TASK_ID - 1))
RUN=${RUNS[$((I % 4))]}; SEED=$((I / 4))
PAIR=${RUN%:*}; PJ=${RUN#*:}
NAME=${PAIR}_bal_pj${PJ}_s$SEED
OUT=results/celeba/ethan_cfg/$NAME
mkdir -p $OUT
slurm/capture_env.sh $OUT/env.txt
python -u -m celebaflow.train_flow --pair $PAIR --clean --init results/celeba/flow/uncond/ckpt.pt --out $OUT \
    --steps 20000 --lr 1e-4 --ema 0.999 --sample_every 5000 --compile --p_joint $PJ \
    --group_frac 0.15,0.3,0.3,0.25 --resample_obs --seed $SEED
python -u -m celebaflow.composition --ckpt $OUT/ckpt.pt --out figures/celeba/ethan_cfg/$NAME --n 4000
