#!/bin/bash
# CPU job: composed training pools (7 conditions x 3 replicates + 2 references) and the validation set.
#   sbatch --account=torch_pr_352_courant --cpus-per-task=4 --mem=8G --time=00:30:00 slurm/run.sh bash slurm/jobs/mix_sets.sh
set -euo pipefail
python -m pytest -q tests/test_count_sets.py
python -u -m celebaflow.count_sets
