#!/bin/bash
# Task 12: dry run of moments (Task 9), evaluation (Task 10), analysis (Task 11) and one short training
# run (Task 7) on the old Ethan-config models, before any stage-2 training. Everything goes under
# results/celeba/mix/dryrun/. Each log line starts with a Unix timestamp, so timings are read from the logs.
#   sbatch --account=torch_pr_352_courant --gres=gpu:1 --constraint="b200|h200|h100|l40s|rtx6000" --mem=24G \
#       --cpus-per-task=8 --time=03:00:00 slurm/run.sh bash slurm/jobs/mix_dryrun.sh
# After a failure, rerun from one stage on:  FROM=eval sbatch --export=ALL,FROM=eval ... (stages: moments eval plots train)
set -euo pipefail
export PYTHONPATH=/scratch/sl11412/pylibs/open_clip   # the CLIP judge needs open_clip

DRY=results/celeba/mix/dryrun
ETHAN=$PWD/results/celeba/ethan_cfg
FROM=${FROM:-moments}
mkdir -p $DRY/logs
nvidia-smi --query-gpu=name,memory.total --format=csv | tee $DRY/logs/gpu.txt

stamp() { while IFS= read -r line; do printf '%s %s\n' "$(date +%s.%N)" "$line"; done; }

# The two fake conditions use the real names "center" (p_joint 0.1) and "m_high" (p_joint 0.3), so the
# analysis, which only knows the nine real conditions, picks them up. best.pt is the old ckpt.pt (same "ema" key).
for k in 1 2 3; do
    for pair in "center pj0.1" "m_high pj0.3"; do
        set -- $pair
        mkdir -p $DRY/models/${1}_r$k
        ln -sfn $ETHAN/blond_male_bal_${2}_s$((k - 1))/ckpt.pt $DRY/models/${1}_r$k/best.pt
    done
done

stages="moments eval plots train"
runs() { # stage is selected if it is FROM or later
    local seen=0 s
    for s in $stages; do
        [ "$s" = "$FROM" ] && seen=1
        [ "$s" = "$1" ] && return $((1 - seen))
    done
}
timed() { # timed <stage> <cmd...>: log to $DRY/logs/<stage>.log, record elapsed seconds
    local name=$1 start=$(date +%s)
    shift
    "$@" 2>&1 | stamp > $DRY/logs/$name.log
    echo "$name,$(($(date +%s) - start))" >> $DRY/stage_times.csv
}

if runs moments; then
    timed moments python -u -m celebaflow.bias_variance --models_root $DRY/models --out $DRY/moments
fi

if runs eval; then
    eval_one() {
        python -u -m celebaflow.pair_mix_eval --model $1 --ckpt $2 --condition $3 --rep 1 --ws 1,2,4 \
            --n_tune 200 --n_test 200 --out $DRY/eval/$1 --moments $DRY/moments --judge clip_probe
    }
    timed eval_dryA_r1 eval_one dryA_r1 $DRY/models/center_r1/best.pt center
    timed eval_dryB_r1 eval_one dryB_r1 $DRY/models/m_high_r1/best.pt m_high
fi

if runs plots; then
    timed plots python -u -m celebaflow.mix_plots --eval_root $DRY/eval --moments $DRY/moments \
        --fig_dir $DRY/figures --ref_feats $DRY/ref_feats_tune.npy
fi

if runs train; then
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 1 > $DRY/logs/train_mem.csv &
    mem_pid=$!
    timed train python -u -m celebaflow.train_flow --pool results/celeba/mix/sets/center_r1.npz --out $DRY/train_smoke \
        --init results/celeba/flow/uncond/ckpt.pt --steps 300 --lr 1e-4 --warmup 1000 --ema 0.999 \
        --seed 1 --compile --val_every 100 --log_every 100
    kill $mem_pid
    python -c "
from celebaflow.unet import load_ema
model, ck = load_ema('$DRY/train_smoke/last.pt')
print('last.pt loads, n_states =', model.n_states, 'step', ck['step'])
" 2>&1 | stamp > $DRY/logs/train_load.log
fi
