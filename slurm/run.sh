#!/bin/bash
# Run a command inside this project's container:  slurm/run.sh <cmd> [args...]
# Use under srun, or as the sbatch script:  sbatch [flags] slurm/run.sh python -m ...
set -euo pipefail
IMAGE=/share/apps/images/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif
OVERLAY=/scratch/sl11412/torch_overlays/overlay-25GB-500K-l2md.ext3

# sbatch runs a copy of this script from a spool directory, so the repo path is absolute.
cd /home/sl11412/git_repos/L2MD_Project
export CUDA_CACHE_PATH=/scratch/sl11412/.cache/cuda
export TRITON_CACHE_DIR=/scratch/sl11412/.cache/triton
export TORCH_HOME=/scratch/sl11412/.cache/torch
export XDG_CACHE_HOME=/scratch/sl11412/.cache   # tectonic's TeX bundle, pip; keeps home's file count down
# torch/numpy otherwise start one thread per core of the whole node, far more than the job was given
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

# GPU utilisation trace: explains a "CANCELLED by 0" and shows whether the GPU was kept busy.
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 60 \
        > "results/gpu-${SLURM_JOB_ID:-interactive}.csv" &
fi

singularity exec --nv --overlay "$OVERLAY:ro" "$IMAGE" bash -c "source /ext3/env.sh && $(printf '%q ' "$@")"
