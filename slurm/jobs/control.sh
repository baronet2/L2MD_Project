#!/bin/bash
# Synthetic-label control: labels drawn independently per attribute from the t=1 "celeba" classifier,
# so they are conditionally independent given the clean image; then six classifiers and step 2 on them.
#   sbatch [flags] slurm/run.sh bash slurm/jobs/control.sh
set -euo pipefail
D=results/celeba/classifiers
mkdir -p $D/ci
~/.claude/skills/setting-up-analysis-environments/scripts/capture_env.sh $D/ci/env.txt
for split_seed in train:0 val:1 test:2; do
    split=${split_seed%:*}; seed=${split_seed#*:}
    python -u -m celebaflow.classifier --name celeba --heads sample1000 \
        --sample_ci_labels $D/ci_labels_$split.npy --split $split --seed $seed
done
python -u -m celebaflow.classifier --name ci --heads sample1000 --steps 20000 \
    --labels $D/ci_labels_train.npy --val_labels $D/ci_labels_val.npy
python -u -m celebaflow.independence classifiers --name ci --labels_test $D/ci_labels_test.npy
