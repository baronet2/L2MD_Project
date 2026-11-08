#!/bin/bash
# 12-group summary tables, figures and Ethan-config seed comparison (celebaflow/step3_full_plots.py). CPU only.
#   sbatch [flags] slurm/run.sh bash slurm/jobs/step3_full_plots.sh
set -euo pipefail
python -m pytest -q tests/test_step3_full_plots.py tests/test_step3_plots.py
python -u -m celebaflow.step3_full_plots
