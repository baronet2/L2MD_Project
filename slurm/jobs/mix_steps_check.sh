#!/bin/bash
# Spec section 10 check: 50 vs 100 Euler steps on the dry-run model dryA_r1 (center_r1 Ethan-config checkpoint).
# Same tune noise (seed 2, n = 500) for both runs. Pass if in every cell |dKID| <= 2 * kid_se of the 100-step cell
# and |dhit| <= 2 * sqrt(p (1 - p) / 500 * 2), with p the mean of the two hit rates.
#   sbatch --account=torch_pr_352_courant --gres=gpu:1 --constraint="b200|h200|h100|l40s|rtx6000" --mem=24G \
#       --cpus-per-task=8 --time=01:00:00 slurm/run.sh bash slurm/jobs/mix_steps_check.sh
set -euo pipefail
export PYTHONPATH=/scratch/sl11412/pylibs/open_clip   # the CLIP judge needs open_clip
DRY=results/celeba/mix/dryrun
OUT=$DRY/steps_check
mkdir -p $OUT
for steps in 50 100; do
    # the test noise set is not part of the check, so it is kept small
    python -u -m celebaflow.pair_mix_eval --model dryA_r1 --ckpt $DRY/models/center_r1/best.pt --condition center --rep 1 \
        --methods product,joint,mix0.5 --ws 1,4,8 --n_tune 500 --n_test 100 --n_steps $steps \
        --out $OUT/steps$steps --moments $DRY/moments --judge clip_probe 2>&1 | tee $OUT/steps$steps.log
done
python - <<PY
import numpy as np, pandas as pd
d = "$OUT"
cols = ["method", "w", "kid", "kid_se", "hit"]
a, b = (pd.read_csv(f"{d}/steps{s}/cells.csv").query("noise == 'tune'")[cols].set_index(["method", "w"]) for s in (50, 100))
t = pd.DataFrame({"kid50": a.kid, "kid100": b.kid, "se100": b.kid_se, "hit50": a.hit, "hit100": b.hit})
p = (t.hit50 + t.hit100) / 2
t["kid_ok"] = (t.kid50 - t.kid100).abs() <= 2 * t.se100
t["hit_ok"] = (t.hit50 - t.hit100).abs() <= 2 * np.sqrt(p * (1 - p) / 500 * 2)
t["pass"] = t.kid_ok & t.hit_ok
t.to_csv(f"{d}/table.csv")
print(t.to_string())
print("VERDICT:", "PASS" if t["pass"].all() else "FAIL", f"({t['pass'].sum()} of {len(t)} cells)")
PY
