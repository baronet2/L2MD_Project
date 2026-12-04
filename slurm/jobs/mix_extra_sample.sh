#!/bin/bash
# Extra constant lambdas (1.25, 1.75, 2, 3, 4) on the first study's models: one job per condition, one python
# process per replicate model (all four weights), into results/celeba/mix_extra/eval/<model>/.
# Cells already in a cells.csv are skipped, so a resubmit after a timeout only does what is left.
#   sbatch --account=torch_pr_352_courant --gres=gpu:1 --mem=24G --cpus-per-task=8 --time=06:00:00 slurm/run.sh bash slurm/jobs/mix_extra_sample.sh <condition>
set -euo pipefail
export PYTHONPATH=/scratch/sl11412/pylibs/open_clip   # the CLIP judge needs open_clip
CONDITION=${1:?usage: mix_extra_sample.sh <condition>}
for MODEL in $(grep "^${CONDITION}_r" results/celeba/mix/sets/tasks.txt); do
  python -u -m celebaflow.pair_mix_eval --model "$MODEL" --ws 1,2,4,8 --lams 1.25,1.75,2,3,4 --n_tune 0 \
      --out results/celeba/mix_extra/eval/$MODEL --save_samples 8 --compile
done
