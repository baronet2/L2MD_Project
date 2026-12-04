#!/bin/bash
# Build the composed pools and val sets for the given pairs; writes results/celeba/mix_pairs/sets/tasks.txt.
#   sbatch --account=torch_pr_352_courant --mem=24G --cpus-per-task=8 --time=01:00:00 slurm/run.sh bash slurm/jobs/pair_sets.sh black_smile,bangs_smile,bangs_blond,bangs_male,male_wavy,blond_male
set -euo pipefail
PAIRS=${1:?usage: pair_sets.sh <comma-separated pairs>}
python -u -m celebaflow.pair_sets --pairs "$PAIRS"
