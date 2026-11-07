#!/bin/bash
# Rerun Ethan's balanced stage-2 composition experiments (origin/celeba, slurm/stage2.sbatch) on this branch's
# stage-1 checkpoint. His balanced batch fractions are not recorded; equal fractions are used.
#   sbatch [flags] --array=1-4 slurm/run.sh bash slurm/jobs/ethan_repro.sh
set -euo pipefail
RUNS=(blond_male:0.1 blond_male:0.3 glasses_female:0.1 glasses_female:0.3)
RUN=${RUNS[$((SLURM_ARRAY_TASK_ID - 1))]}
PAIR=${RUN%:*}; PJ=${RUN#*:}
NAME=${PAIR}_bal_pj${PJ}
OUT=results/celeba/ethan_repro/$NAME
mkdir -p $OUT
slurm/capture_env.sh $OUT/env.txt
python -u -m celebaflow.train_flow --pair $PAIR --clean --init results/celeba/flow/uncond/ckpt.pt --out $OUT \
    --steps 20000 --lr 1e-4 --ema 0.999 --sample_every 5000 --compile --p_joint $PJ --group_frac 0.25,0.25,0.25,0.25
python -u -m celebaflow.composition --ckpt $OUT/ckpt.pt --out figures/celeba/ethan_repro/$NAME --n 4000
