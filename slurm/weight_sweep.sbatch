#!/bin/bash
#SBATCH --account=torch_pr_421_courant
#SBATCH --partition=b200_courant,b200_courant_short,h200_courant,h200_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --array=0-15
#SBATCH --job-name=weight_sweep
#SBATCH --output=slurm/%x_%A_%a.out
# Weighted naive composition sweep: one task per (stage-2 run, total weight); each task samples all 5 shares.
#   sbatch slurm/weight_sweep.sbatch
# Time: the earlier stage-2 experiment phase (~17 single-model sampling passes of 4000 images) took ~30 min on B200;
# one task here is 5 shares x 3 passes = 15.
set -e
RUNS=(blond_male_bal_pj0.1 blond_male_bal_pj0.3 blond_male_pj0.1 blond_male_pj0.3)
TOTALS=(0.5 1 2 4)
RUN=${RUNS[$((SLURM_ARRAY_TASK_ID / 4))]}
TOTAL=${TOTALS[$((SLURM_ARRAY_TASK_ID % 4))]}
cd /scratch/eb4727/L2MD_Project
source .venv/bin/activate
echo "$(hostname) $(git rev-parse --short HEAD) run=$RUN total=$TOTAL"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader -l 300 &
python -u -m celebaflow.weight_sweep run --ckpt "runs/celeba/$RUN/ckpt.pt" --out "figures/celeba/$RUN/weight_sweep" --total "$TOTAL"
