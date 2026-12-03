#!/bin/bash
# Install open_clip into /scratch/sl11412/pylibs/open_clip (the overlay is read-only here); CPU only, needs internet.
#   sbatch --account=torch_pr_352_courant --cpus-per-task=4 --mem=8G --time=00:30:00 slurm/run.sh bash slurm/jobs/install_open_clip.sh
set -euo pipefail
LIB=/scratch/sl11412/pylibs/open_clip
pip install --target $LIB --no-deps open_clip_torch==2.24.0
# the deps open_clip imports that the overlay lacks; torch, torchvision and numpy stay as they are
pip install --target $LIB --no-deps ftfy regex wcwidth
PYTHONPATH=$LIB python -c "import open_clip; print(open_clip.list_models()[:2])"
mkdir -p results/celeba/judges
pip freeze --path $LIB > results/celeba/judges/env_after_clip.txt
