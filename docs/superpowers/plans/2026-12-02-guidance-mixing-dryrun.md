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
| Matched-hit at product KID (test noise) | w = 4: theory_const and theory_sched on dryA_r1 are excluded. The product test KID at w = 4 (0.00734) is above the range of their rising branches (theory_const 0.00536 to 0.00703, theory_sched 0.00547 to 0.00707), so the target is never crossed and `matched_hit` returns NaN. tuned_constant has no exclusion: dryA's best tuned lambda is 0, so it is the product curve itself, and dryB picks mix0.25. dryB's theory_const and theory_sched have values. w = 8: every value is excluded because only w in {1, 2, 4} was run | `figures/practical_by_model.csv`, `figures/tests.json` (`n_excluded` 1, 1, 0 for theory_const, theory_sched, tuned_constant) | Yes, NaN and counted as an exclusion, as the rule states |
| Equivalence test | 2 conditions evaluated, p = 0.99 (center) and 0.67 (m_high), pass count 0, overall p null | `figures/equivalence_by_condition.csv` | Yes, conditions without data have no p_c |
| KID curve with no rising branch | dryA_r1 mix1.5, tune noise: KID 0.01653 / 0.01128 / 0.00996 at w = 1 / 2 / 4, so the minimum is at the last grid point and the rising branch is that one point. `matched_hit` needs at least two points on the branch and returns NaN (pinned by `test_matched_hit_is_nan_when_kid_minimum_is_the_last_w`). It did not enter the practical table: mix1.5 is not theory_const, theory_sched or dryA's tuned constant, and the practical table uses test-noise curves, where mix1.5's minimum is at w = 2 (0.01170 / 0.00890 / 0.01026). The other methods on both models have their tune minimum at w = 2 | `logs/eval_dryA_r1.log`, `eval/dryA_r1/cells.csv` | Yes, NaN and excluded. With w up to 8 in production, curves that keep falling to w = 8 will be excluded the same way; the exclusion counts must be reported |

No analysis rule needed changing. Moment values themselves are not interpretable here: the replicates are different p_joint settings, not draws of one condition (b2_raw about 1.6e4 vs var_J about 3.3e3).

## Timing

All on the RTX PRO 6000 Blackwell above.

| Quantity | Value | Source |
|---|---|---|
| Moments, per model per (image, t) point | center, 3 models: 30.8 s / (3 x 20 t x 182 images) = 2.82 ms (4 network passes, batch 32) | `logs/moments.log` timestamps; 182 = len(val joint), `/scratch/sl11412/tmp/t12/out.txt` |
| Moments, whole stage | 111 s (center 3 models, m_high 3 models plus 3 paired center models) | `stage_times.csv` |
| Sampling, per sample per network pass per Euler step | 0.63 ms (n = 200, 100 steps, 12.65 s per pass-cell from joint 25.6 s / product 38.3 s / mix 50.9 s) | `logs/eval_dryA_r1.log` timestamp deltas |
| Sampling, standalone | 0.631 ms (n = 200), 0.653 and 0.654 ms (n = 500) | `/scratch/sl11412/tmp/t12/out.txt` (batch size does not matter) |
| Eval, whole model, n = 200, 3 w | 2255 s and 2241 s for 3.48M sample-pass-steps = 0.648 ms each per sample-pass-step, all-in | `stage_times.csv` |
| Training, steady state | 100 steps in about 29.0 s = 3.45 steps/s after warm-up (log time 147.9 to 180.1 s, minus one val of 3.2 s) | `train_smoke/log.jsonl`, `logs/train.log` |
| Training, compile warm-up | first 100 steps 115.3 s, so about 86 s over steady state | same |
| Training, val | about 3.5 s per validation | `logs/train.log` |
| Peak GPU memory, training | 32,303 MiB (`nvidia-smi` memory.used, 1 s polling) | `logs/train_mem.csv` |
| best.pt | written at steps 100, 200 and 300 (val mean falls each time), final step 300, loads with `load_ema` as n_states = 4 | `logs/train_load.log` |
| Plots stage | 27 s (2 conditions, n_boot 200) | `stage_times.csv` |


## Why sampling is 4.4x slower than the spec's first basis

The spec's first estimate used 29 s per 1,000 samples at 2 passes x 100 steps, about 0.145 ms per sample-pass-step (`figures/celeba/step3_full/cells.csv`, column `seconds`). Measured here: 0.63 to 0.65 ms, about 4.4x slower.

Known:
- The step-3 run's `env.txt` records host gb010, and `scontrol show node gb010` lists `gpu:b200`. Its eval job used `--compile` (`slurm/jobs/step3_full_eval.sh`). This dry run was on an RTX PRO 6000 Blackwell (`gr105`, feature `rtx6000`), and `pair_mix_eval` samples without `torch.compile`.
- Batch size is not the cause: 0.631 ms at n = 200, 0.653 and 0.654 ms at n = 500 on the same GPU.
- Both sets of models use the default U-Net width (`--ch` 128; `step3_full_train.sh` passes no `--ch`). Parameter counts were not compared.

Unmeasured: how much of the gap is the GPU type and how much is compile. No sampling timing was run on a b200, h200 or h100, and none with compile on this GPU. A timing of one `mix_velocity` cell on a b200 with and without compile would separate the two.

## Check of 50 against 100 Euler steps (spec section 10)

Job 25532734 (`slurm/jobs/mix_steps_check.sh`, 11:16 on one GPU, about 0.19 GPU-h), model dryA_r1, tune noise seed 2, n = 500, the same x0 for both runs. Pass if |dKID| <= 2 x `kid_se` of the 100-step cell and |dhit| <= 2 x sqrt(p(1-p)/500 x 2), p the mean of the two hit rates. Source: `results/celeba/mix/dryrun/steps_check/table.csv`.

| method | w | KID 50 | KID 100 | SE (100) | hit 50 | hit 100 | KID ok | hit ok | pass |
|---|---|---|---|---|---|---|---|---|---|
| product | 1 | 0.01112 | 0.00721 | 0.00144 | 0.804 | 0.810 | no | yes | no |
| product | 4 | 0.01282 | 0.00963 | 0.00128 | 0.940 | 0.948 | no | yes | no |
| product | 8 | 0.02634 | 0.02303 | 0.00188 | 0.946 | 0.936 | yes | yes | yes |
| joint | 1 | 0.01584 | 0.01191 | 0.00207 | 0.768 | 0.772 | yes | yes | yes |
| joint | 4 | 0.01146 | 0.00806 | 0.00112 | 0.974 | 0.972 | no | yes | no |
| joint | 8 | 0.02445 | 0.01854 | 0.00162 | 0.994 | 0.996 | no | yes | no |
| mix0.5 | 1 | 0.01260 | 0.00827 | 0.00165 | 0.782 | 0.792 | no | yes | no |
| mix0.5 | 4 | 0.01187 | 0.00841 | 0.00119 | 0.984 | 0.982 | no | yes | no |
| mix0.5 | 8 | 0.02678 | 0.02158 | 0.00177 | 0.992 | 0.990 | no | yes | no |

**Verdict: FAIL.** The KID criterion fails in 7 of 9 cells (2 of 9 cells pass); the hit-rate criterion passes in all 9. In every cell KID is higher at 50 steps, by 0.0033 to 0.0059, while the hit rate changes by at most 0.010. The pre-specified rule was not changed. The `--n_steps` default was reverted to 100 with a compiled sampler; see the Compile timing section.

## GPU-hour extrapolation, first basis (6 w, 2,000 samples, 100 eager steps; RTX PRO 6000 numbers)

Only the 40 replicate models are sampled; the 2 reference models are trained and enter the moments but are not evaluated.

- Training: 10,000 / 3.45 = 2,899 s, plus 86 s compile, plus 10 x 3.5 s val = 3,020 s = 0.84 h per model. 42 x 0.84 = **35.3 GPU-h**.
- Moments: 3,640 points x 2.82 ms = 10.3 s per model per pass set. Each non-center condition runs its 4 models plus the 4 paired center models; center runs 8 models; refs run 2 models once. Models: center 8 + 8 x 8 + 2 = 74 model-runs x 10.3 s = 760 s = **0.21 GPU-h**.
- Evaluation: passes per sample per step = product 3 + joint 2 + four mixes x 4 + two theory methods x 4 = 29. 29 x 6 w x (500 + 1500) samples x 100 steps = 34.8M sample-pass-steps per model x 0.648 ms = 22,550 s = 6.26 h per model. 40 x 6.26 = **250.6 GPU-h**. The 0.3 s per cell for Inception and KID at n = 200 is the intercept of the cell-time fit (25.6 s at 2 passes against 12.65 s per pass); KID at n = 1,500 with bootstraps was not measured.
- Task 11: 27 s for 2 conditions, scaled by 9/2, about **0.1 GPU-h** (the full-size KID bootstraps in eval are not measured).
- **Total: about 286 GPU-h.** With w in {1, 2, 4} only: 29 x 3 x 2000 x 100 = 17.4M sample-pass-steps = 3.13 h per model, 40 x 3.13 = 125.2 GPU-h, total about 161 GPU-h.
- The RTX PRO 6000 was timed for everything above; the B200 was timed for sampling only (the compile jobs). H200, H100 and L40S are untimed. Training peaked at 32,303 MiB of `nvidia-smi` memory.used, which includes allocator cache and is not the required minimum.

## Compile timing

Rates in ms per sample per network pass per Euler step, from timing jobs with three repeats each; logs in `results/celeba/mix/dryrun/compile_timing/`:

| GPU | eager | `torch.compile` | Job, log |
|---|---|---|---|
| RTX PRO 6000 Blackwell | 0.653 | 0.242 | 25536926, `rtx6000-25536926.log` |
| B200 | 0.239 | 0.091 | 25536927, `b200-25536927.log` |

Compile speeds sampling up by about 2.7x on both GPUs, and the B200 is about 2.7x faster than the RTX PRO 6000 in both modes. So the GPU type and compile together account for the gap in the previous section: the step-3 run (B200, compiled) measured 0.145 ms, against 0.091 ms for the same GPU and mode here. The remaining 1.6x between those two numbers is unexplained and was not measured (the step-3 timing is a per-cell wall time that includes its own overheads).

## Revision 8 (w in {1, 2, 4, 8}, n_tune 500, n_test 1,000, compiled 100-step sampler)

The 50-step setting failed its pre-specified check above, so the `--n_steps` default was reverted to 100 and `pair_mix_eval` gained `--compile` (off by default; `mix_sample.sh` passes it). Rates are the RTX PRO 6000 compiled rate, the slowest GPU allowed (l40s is untimed and excluded from the training and sampling jobs).

- Sampling: 29 passes x 4 w x (500 + 1,000) samples x 100 steps = 17.4M sample-pass-steps per model x 0.242 ms = 4,211 s = 1.17 h. 40 x 1.17 = **46.8 GPU-h**.
- Training 35.3, moments 0.21, KID bootstraps and plots 2 (the spec's figure, unmeasured at full size): remaining work = 35.3 + 0.21 + 46.8 + 2 = **84.3 GPU-h**.
- Already spent about 5 (judge about 3 from the spec, dry run 1.35, timing and steps checks about 0.5, compile timing jobs). Total about **89 GPU-h**.
- The sampling, training and Task 11 timings were measured eager or with compile as stated; the compiled sampling rate was measured on a single cell, not on a full `pair_mix_eval` run, so the first compiled production job should be checked against 1.17 h.

## Recommended `--time` (measured x 1.5, rounded up to a whole hour)

- `mix_train.sh`: 0.84 h x 1.5 = 1.26, so **02:00:00** (was 04:00:00); constraint `b200|h200|h100|rtx6000`.
- `mix_moments.sh`: 0.21 h x 1.5 = 0.32, so **01:00:00** (was 02:00:00).
- `mix_sample.sh`: 1.17 h x 1.5 = 1.76, so **02:00:00**; array 1-40; `--compile`; constraint `b200|h200|h100|rtx6000`. Resume works through `cells.csv`.

## Code bugs

- `pair_mix_eval` read theory lambdas from a hardcoded `results/celeba/mix/moments`, so a dry run could not use its own moments. Fixed with `--moments` (default unchanged) and `test_theory_lambdas_reads_the_given_moments_dir`.
- `mix_sample.sh` array covered the 2 reference models (`--array=1-42`); changed to `1-40`.
- `mix_plots` writes its reference-feature cache to the production `results/celeba/mix/ref_feats_tune.npy` by default. Not a bug; the dry-run job passes `--ref_feats` under `dryrun/`.
