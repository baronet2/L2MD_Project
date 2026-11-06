#!/bin/bash
# Augmented classifiers on the CelebA labels, then step 2 on them.
#   sbatch [flags] slurm/run.sh bash slurm/jobs/aug_real.sh
set -euo pipefail
bash slurm/jobs/classifiers.sh celeba_aug --augment
bash slurm/jobs/step2.sh celeba_aug
