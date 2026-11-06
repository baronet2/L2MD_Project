#!/bin/bash
# Build this project's Singularity overlay: a stock ext3 overlay + Miniforge + environment.yml.
# Run once, as a CPU job:  sbatch [flags] slurm/make_overlay.sh
set -euo pipefail
REPO=/home/sl11412/git_repos/L2MD_Project
IMAGE=/share/apps/images/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif
OVERLAY=/scratch/sl11412/torch_overlays/overlay-25GB-500K-l2md.ext3
INSTALLER=/scratch/sl11412/torch_overlays/installers/Miniforge3-Linux-x86_64.sh

if [ -e "$OVERLAY" ]; then
    echo "$OVERLAY already exists; not overwriting it" >&2
    exit 1
fi
cp /share/apps/overlay-fs-ext3/overlay-25GB-500K.ext3.gz "$OVERLAY.gz"
gunzip "$OVERLAY.gz"

# Stock overlays have root-owned upper/work dirs, which unprivileged apptainer cannot mount :rw.
for path in /upper /upper/ext3 /work; do
    debugfs -w -R "set_inode_field $path uid $(id -u)" "$OVERLAY"
    debugfs -w -R "set_inode_field $path gid $(id -g)" "$OVERLAY"
done

# Keep pip's cache off the home directory (file-count quota). conda's package cache goes to scratch:
# writing its index cache inside the overlay failed with "Errno 75 Value too large" (job 22032801).
export PIP_NO_CACHE_DIR=1
export CONDA_PKGS_DIRS=/scratch/sl11412/.cache/conda_pkgs
cd "$REPO"
singularity exec --overlay "$OVERLAY:rw" "$IMAGE" bash -euo pipefail -c "
bash $INSTALLER -b -p /ext3/miniforge3
cat > /ext3/env.sh <<'ENV'
#!/bin/bash
source /ext3/miniforge3/etc/profile.d/conda.sh
conda activate base
ENV
source /ext3/env.sh
conda env update -n base -f environment.yml
conda clean -a -y
conda env export -n base > environment.lock.yml
python -c 'import torch; print(torch.__version__, torch.cuda.get_arch_list())'
"
