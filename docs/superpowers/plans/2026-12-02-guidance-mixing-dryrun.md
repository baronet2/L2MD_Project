# Guidance mixing: dry run on Ethan-config models

Job 25493754 (`slurm/jobs/mix_dryrun.sh`), COMPLETED in 1:20:59 on one NVIDIA RTX PRO 6000 Blackwell (97 GB), `results/celeba/mix/dryrun/logs/gpu.txt`.
All paths below are under `results/celeba/mix/dryrun/` and are not committed.

## What was run

- Fake conditions: `center_r{1,2,3}` = `ethan_cfg/blond_male_bal_pj0.1_s{0,1,2}/ckpt.pt`, `m_high_r{1,2,3}` = `…pj0.3_s{0,1,2}/ckpt.pt`, linked as `best.pt`. The real condition names are used because `mix_plots` only reads the nine names in `CONDITIONS`; with `pjA`/`pjB` it would have analysed nothing. `load_ema` loads these old 2-label checkpoints as is.
- Task 9 on both conditions, no reference models. Task 10 on `dryA_r1` (center) and `dryB_r1` (m_high), 8 methods, w in {1, 2, 4}, n_tune = n_test = 200, judge `clip_probe`. Task 11 on the result. Training smoke: `train_flow --sets center_r1.npz`, 300 steps, `--val_every 100 --compile`, same flags as `mix_train.sh`.

## Edge cases

| Case | What happened | Source | Rule handled it as intended? |
|---|---|---|---|
| No reference models | `lambda_field` null for both conditions; message logged | `logs/moments.log`, `moments/summary.csv` | Yes. `primary_field` has n = 0 and `n_excluded.primary_field` = 9 |
| Too few conditions for Spearman | Primary test has n = 2, so rho and p are null; the secondary tests have n = 1 or 2, also null | `figures/tests.json` | Yes. `spearman_perm` returns NaN for n < 3, and the 7 missing conditions are counted in `n_excluded.primary` = 7 |
| Convex KID in lambda, minimum below 0 | center: tune KID at lambda 0..1.5 rises monotonically (0.00728 to 0.01653); the quadratic vertex is negative and is clipped to best lambda 0.0 | `figures/best_lambda_by_model.csv` | Yes, clip to [0, 1.5] |
| Interior best lambda | m_high best lambda 0.125 (KID 0.00766, 0.00696, 0.00734, 0.00810, 0.00854, 0.00974) | same | Yes |
| Concave fit | not triggered | | not exercised |
| Moments flags (`zero_denominator`, `b2_clipped`) | none for either condition | `moments/summary.csv` | not exercised |
| Theory methods skipped | none: lambda_star_loo and lambda_star_t finite, all 8 methods ran for both models | `logs/eval_*.log`, `figures/tests.json` (`models_without_theory_cells` empty) | Yes |
| nn_ratio | NaN for every cell (no sets file for `dryA_r1`) | `logs/eval_dryA_r1.log` | Expected |
| Matched-hit at product KID | w = 4: one of two models never reaches the product KID on its rising branch and is excluded (`n_excluded` = 1 for theory_const and theory_sched). w = 8: n = 0 because only w in {1, 2, 4} was run | `figures/tests.json`, `practical` | Yes, rule returns NaN and counts the exclusion |
| Equivalence test | 2 conditions evaluated, p = 0.99 (center) and 0.67 (m_high), pass count 0, overall p null | `figures/equivalence_by_condition.csv` | Yes, conditions without data have no p_c |
| Rising branch, KID curve with no minimum inside the w grid | KID in w has a minimum at w = 2 for most methods, so a rising branch exists; the "no rising branch" case did not occur | `logs/eval_dryA_r1.log` | not exercised |

No analysis rule needed changing. Moment values themselves are not interpretable here: the replicates are different p_joint settings, not draws of one condition (b2_raw about 1.6e4 vs var_J about 3.3e3).

## Timing

All on the RTX PRO 6000 Blackwell above.

| Quantity | Value | Source |
|---|---|---|
| Moments, per model per (image, t) point | center, 3 models: 30.8 s / (3 x 20 t x 182 images) = 2.82 ms (4 network passes, batch 32) | `logs/moments.log` timestamps; 182 = len(val joint), `/scratch/sl11412/tmp/t12/out.txt` |
| Moments, whole stage | 111 s (center 3 models, m_high 3 models plus 3 paired center models) | `stage_times.csv` |
| Sampling, per sample per network pass (100 Euler steps) | 0.63 ms (n = 200, 12.65 s per pass-cell from joint 25.6 s / product 38.3 s / mix 50.9 s) | `logs/eval_dryA_r1.log` timestamp deltas |
| Sampling, standalone | 0.631 ms (n = 200), 0.653 and 0.654 ms (n = 500) | `/scratch/sl11412/tmp/t12/out.txt` (batch size does not matter) |
| Eval, whole model, n = 200, 3 w | 2255 s and 2241 s for 3.48M sample-passes = 0.648 ms each, all-in | `stage_times.csv` |
| Training, steady state | 100 steps in about 29.0 s = 3.45 steps/s after warm-up (log time 147.9 to 180.1 s, minus one val of 3.2 s) | `train_smoke/log.jsonl`, `logs/train.log` |
| Training, compile warm-up | first 100 steps 115.3 s, so about 86 s over steady state | same |
| Training, val | about 3.5 s per validation | `logs/train.log` |
| Peak GPU memory, training | 32,303 MiB (`nvidia-smi` memory.used, 1 s polling) | `logs/train_mem.csv` |
| best.pt | written at step 100, loads with `load_ema` as n_states = 4 | `logs/train_load.log` |
| Plots stage | 27 s (2 conditions, n_boot 200) | `stage_times.csv` |

## GPU-hour extrapolation (RTX PRO 6000 numbers)

- Training: 10,000 / 3.45 = 2,899 s, plus 86 s compile, plus 10 x 3.5 s val = 3,020 s = 0.84 h per model. 42 x 0.84 = **35.3 GPU-h**.
- Moments: 3,640 points x 2.82 ms = 10.3 s per model per pass set. Each non-center condition runs its 4 models plus the 4 paired center models; center runs 8 models; refs run 2 models once. Models: center 8 + 8 x 8 + 2 = 74 model-runs x 10.3 s = 760 s = **0.21 GPU-h**.
- Evaluation: passes per sample per step = product 3 + joint 2 + four mixes x 4 + two theory methods x 4 = 29. 29 x 6 w x (500 + 1500) samples x 100 steps = 34.8M sample-passes per model. At the measured all-in 0.648 ms: 22,550 s = 6.26 h per model. 42 x 6.26 = **263 GPU-h**. Inception and KID add 0.3 s per cell, negligible.
- Task 11: 27 s for 2 conditions; scaling by 9/2 plus reference features is under 0.1 h = **0.1 GPU-h**.
- **Total: about 299 GPU-h**, three times the 100 GPU-h budget in `constraints.md`. Evaluation is 88% of it. This needs a decision by the controller before training; it is not a rule change. With w in {1, 2, 4} only, evaluation would be 29 x 3 x 2000 x 100 = 17.4M sample-passes = 3.13 h per model = 131 GPU-h and the total about 167 GPU-h; the budget needs a further cut (fewer samples or Euler steps) as well.
- Other GPU types were not measured. The `--constraint` allows b200, h200, h100, l40s and rtx6000; times on l40s or an older rtx6000 may be longer, and a 24 GB rtx6000 would not fit the 32 GB peak training memory.

## Recommended `--time` (measured x 1.5, rounded up to a whole hour)

- `mix_train.sh`: 0.84 h x 1.5 = 1.26, so **02:00:00** (currently 04:00:00).
- `mix_moments.sh`: 0.21 h x 1.5 = 0.32, so **01:00:00** (currently 02:00:00).
- `mix_sample.sh` with the current 6 w and n = 500/1500: 6.26 h x 1.5 = 9.4, so **10:00:00** (currently 03:00:00; it would time out). Resume works through `cells.csv`.

## Code bugs

- `pair_mix_eval` read theory lambdas from a hardcoded `results/celeba/mix/moments`, so a dry run could not use its own moments. Fixed with `--moments` (default unchanged) and `test_theory_lambdas_reads_the_given_moments_dir` (7 of 7 pass in `tests/test_pair_mix_eval.py`).
- `mix_plots` writes its reference-feature cache to the production `results/celeba/mix/ref_feats_tune.npy` by default. Not a bug; the dry-run job passes `--ref_feats` under `dryrun/`.
