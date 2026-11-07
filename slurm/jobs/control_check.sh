#!/bin/bash
# Teacher sharpness on train vs held-out images, for the step-2 control (celebaflow/control_check.py).
#   sbatch [flags] slurm/run.sh bash slurm/jobs/control_check.sh
set -euo pipefail
python -m pytest -q tests/test_control_check.py
python -u -m celebaflow.control_check
