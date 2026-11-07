#!/bin/bash
# Add JupyterLab to the existing overlay without changing any installed package, then refresh the lock file.
# CPU job, and only while no other job has the overlay mounted:  sbatch [flags] slurm/add_jupyterlab.sh
set -euo pipefail
REPO=/home/sl11412/git_repos/L2MD_Project
IMAGE=/share/apps/images/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif
OVERLAY=/scratch/sl11412/torch_overlays/overlay-25GB-500K-l2md.ext3
export PIP_NO_CACHE_DIR=1
export CONDA_PKGS_DIRS=/scratch/sl11412/.cache/conda_pkgs
cd "$REPO"
singularity exec --overlay "$OVERLAY:rw" "$IMAGE" bash -euo pipefail -c "
source /ext3/env.sh
conda install -y -n base -c conda-forge --freeze-installed jupyterlab
conda clean -a -y
conda env export -n base > environment.lock.yml
python -c 'import torch, numpy, jupyterlab; print(torch.__version__, numpy.__version__, jupyterlab.__version__)'
"
