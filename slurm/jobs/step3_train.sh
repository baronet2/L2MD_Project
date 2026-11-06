#!/bin/bash
# Step 3: train one exposure-design model from the final stage-1 checkpoint.
#   sbatch [flags] slurm/run.sh bash slurm/jobs/step3_train.sh natural|balanced
#   sbatch [flags] --array=1-34 slurm/run.sh bash slurm/jobs/step3_train.sh separate
# For separate, array task i trains on the attributes in line i of figures/celeba/step3/separate_models.txt.
set -euo pipefail
DESIGN=$1
INIT=results/celeba/flow/uncond/ckpt.pt
if [ "$DESIGN" = separate ]; then
    ATTRS=$(sed -n "${SLURM_ARRAY_TASK_ID}p" figures/celeba/step3/separate_models.txt)
    OUT=results/celeba/step3/separate/${ATTRS//,/-}
    EXTRA="--attrs $ATTRS --steps 10000"
else
    OUT=results/celeba/step3/$DESIGN
    EXTRA="--steps 30000"
fi
mkdir -p $OUT
slurm/capture_env.sh $OUT/env.txt
python -u -m celebaflow.train_flow --design $DESIGN --init $INIT --out $OUT --compile $EXTRA
