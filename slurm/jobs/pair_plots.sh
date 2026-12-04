#!/bin/bash
# Tables and figures for the pair study.
#   sbatch --account=torch_pr_352_courant --mem=16G --cpus-per-task=4 --time=00:30:00 slurm/run.sh bash slurm/jobs/pair_plots.sh
set -euo pipefail
python -u -m celebaflow.pair_plots
