#!/bin/bash
# After the "celeba" classifiers: step 2 on them, and the t=1 probability cache used by --clean.
#   sbatch [flags] slurm/run.sh bash slurm/jobs/after_classifiers.sh
set -euo pipefail
bash slurm/jobs/step2.sh celeba
python -u -m celebaflow.classifier --name celeba --heads sample1000 --cache
