#!/bin/bash
# JupyterLab server on a compute node, rooted at ~/git_repos. Node, port and token are printed to the log.
#   sbatch [flags] slurm/run.sh bash slurm/jobs/notebook.sh
# Then from your laptop:  ssh -L <port>:<node>:<port> <login host>  and open http://localhost:<port>/lab?token=...
set -euo pipefail
PORT=$(shuf -i 8800-9800 -n 1)
export JUPYTER_RUNTIME_DIR=/scratch/sl11412/.cache/jupyter_runtime
mkdir -p "$JUPYTER_RUNTIME_DIR"
echo "node: $(hostname)  port: $PORT"
jupyter lab --no-browser --ip=0.0.0.0 --port="$PORT" --ServerApp.root_dir="$HOME/git_repos"
