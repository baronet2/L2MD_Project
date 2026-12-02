#!/bin/bash
#SBATCH --account=torch_pr_421_courant
#SBATCH --partition=b200_courant,b200_courant_short,h200_courant,h200_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --array=0-19
#SBATCH --job-name=weight_sweep
#SBATCH --output=slurm/%x_%A_%a.out
# Weighted naive composition sweep: one task per (stage-2 run, total weight); each task samples all 5 shares.
#   sbatch slurm/weight_sweep.sbatch                    # everything
#   sbatch --array=4,9,14,19 slurm/weight_sweep.sbatch  # only total=8 (index = 5 * run + total)
# Time: measured 24-25 min per task on B200, 33-34 min on H200 (job 25353541), so 1 h leaves headroom.
set -e
RUNS=(blond_male_bal_pj0.1 blond_male_bal_pj0.3 blond_male_pj0.1 blond_male_pj0.3)
TOTALS=(0.5 1 2 4 8)
RUN=${RUNS[$((SLURM_ARRAY_TASK_ID / 5))]}
TOTAL=${TOTALS[$((SLURM_ARRAY_TASK_ID % 5))]}
cd /scratch/eb4727/L2MD_Project
source .venv/bin/activate
echo "$(hostname) $(git rev-parse --short HEAD) run=$RUN total=$TOTAL"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader -l 300 &
python -u -m celebaflow.weight_sweep run --ckpt "runs/celeba/$RUN/ckpt.pt" --out "figures/celeba/$RUN/weight_sweep" --total "$TOTAL"
