#!/bin/bash
# Augmented classifiers on the control labels (sampled by control.sh), then step 2 on them.
#   sbatch [flags] slurm/run.sh bash slurm/jobs/aug_control.sh
set -euo pipefail
D=results/celeba/classifiers
mkdir -p $D/ci_aug
~/.claude/skills/setting-up-analysis-environments/scripts/capture_env.sh $D/ci_aug/env.txt
python -u -m celebaflow.classifier --name ci_aug --heads sample1000 --steps 20000 --augment \
    --labels $D/ci_labels_train.npy --val_labels $D/ci_labels_val.npy
bash slurm/jobs/step2.sh ci_aug --labels_test $D/ci_labels_test.npy
