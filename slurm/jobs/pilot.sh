#!/bin/bash
# Do joint outputs hurt the single outputs? Four t=1 classifiers with different joint heads, same batches.
#   sbatch [flags] slurm/run.sh bash slurm/jobs/pilot.sh
set -euo pipefail
mkdir -p results/celeba/classifiers/pilot
~/.claude/skills/setting-up-analysis-environments/scripts/capture_env.sh results/celeba/classifiers/pilot/env.txt
python -u -m celebaflow.classifier --name pilot --ts 1.0,1.0,1.0,1.0 --heads none,pairs,sample200,full \
    --steps 2000 --val_every 500 --log_every 100
