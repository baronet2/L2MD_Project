#!/bin/bash
# CLIP ViT-B-16 linear probe and zero-shot judges (celebaflow/judge.py) -> results/celeba/judges/clip_probe, clip_zeroshot.
#   sbatch --account=torch_pr_352_courant --gres=gpu:1 --constraint="b200|h200|h100|l40s|rtx6000" --mem=24G --cpus-per-task=8 --time=02:00:00 slurm/run.sh bash slurm/jobs/judge_clip.sh
set -euo pipefail
export PYTHONPATH=/scratch/sl11412/pylibs/open_clip:${PYTHONPATH:-}
python -m pytest -q tests/test_judge.py
python -u -m celebaflow.judge clip
