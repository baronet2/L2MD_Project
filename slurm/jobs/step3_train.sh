#!/bin/bash
# Step 3: train one exposure-design model from the final stage-1 checkpoint.
#   sbatch [flags] slurm/run.sh bash slurm/jobs/step3_train.sh natural|balanced <groups.csv> <steps>
#   sbatch [flags] --array=1-N slurm/run.sh bash slurm/jobs/step3_train.sh separate <groups.csv> <steps> <models.txt>
# For separate, array task i trains on the attributes in line i of <models.txt>.
set -euo pipefail
DESIGN=$1; GROUP_CSV=$2; STEPS=$3
INIT=results/celeba/flow/uncond/ckpt.pt
if [ "$DESIGN" = separate ]; then
    ATTRS=$(sed -n "${SLURM_ARRAY_TASK_ID}p" $4)
    OUT=results/celeba/step3/separate/${ATTRS//,/-}
    EXTRA="--attrs $ATTRS"
else
    OUT=results/celeba/step3/$DESIGN
    EXTRA=""
fi
mkdir -p $OUT
slurm/capture_env.sh $OUT/env.txt
python -u -m celebaflow.train_flow --design $DESIGN --groups $GROUP_CSV --steps $STEPS --init $INIT --out $OUT \
    --compile $EXTRA
