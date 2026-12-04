#!/bin/bash
# Fit the per-pair CLIP probe judges and apply the judge gate.
#   sbatch --account=torch_pr_352_courant --gres=gpu:1 --mem=24G --cpus-per-task=8 --time=01:00:00 slurm/run.sh bash slurm/jobs/pair_judges.sh black_smile,bangs_smile,bangs_blond,bangs_male,male_wavy,blond_male
set -euo pipefail
PAIRS=${1:?usage: pair_judges.sh <comma-separated pairs>}
export PYTHONPATH=/scratch/sl11412/pylibs/open_clip   # the CLIP judge needs open_clip
python -u -m celebaflow.judge pair_probe --pairs "$PAIRS"
