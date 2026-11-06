#!/bin/bash
# Task 4 GPU smoke test: B200 kernels, 1 vs 6 packed classifiers (speed, memory), flow training still runs.
#   sbatch [flags] slurm/run.sh bash slurm/jobs/smoke.sh
set -euo pipefail
mkdir -p results/celeba/classifiers
~/.claude/skills/setting-up-analysis-environments/scripts/capture_env.sh results/celeba/classifiers/env_smoke.txt
python -c "import torch; x = torch.randn(4096, 4096, device='cuda'); print(torch.cuda.get_device_name(), (x @ x).sum().item())"
python -u -m celebaflow.classifier --name smoke1 --ts 1.0 --steps 300 --val_every 300 --log_every 50
python -u -m celebaflow.classifier --name smoke6 --steps 300 --val_every 300 --log_every 50
python -u -m celebaflow.train_flow --out results/celeba/smoke_flow --steps 100 --sample_every 100 --ckpt_every 100 --log_every 50
