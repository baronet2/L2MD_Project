#!/bin/bash
# CPU job: exact-count training sets for the guidance-mixing runs.
#   sbatch --account=torch_pr_352_courant --cpus-per-task=4 --mem=8G --time=00:30:00 slurm/run.sh bash slurm/jobs/mix_sets.sh
set -euo pipefail
python -m pytest -q tests/test_count_sets.py
python -u -m celebaflow.count_sets
