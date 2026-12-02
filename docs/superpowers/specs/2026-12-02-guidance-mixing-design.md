# Mixing joint and product guidance: a bias–variance test

Date: 2026-12-02. Branch: `celeba-simon`. Builds on step 3 (README, "Step 3 on all 12 groups") and on the rerun of Ethan's composition experiment.

## Intent

The end goal is better guided generation, meaning higher sample quality at the guidance weights people actually use (w > 1). We want a theoretical reason for choosing a guidance rule, not just a grid search.

The working theory, from the user, treats guidance as an estimation problem:
- Both the joint term J = M(S) − M(∅) and the product term P = Σᵢ [M(aᵢ) − M(∅)] estimate ((1 − t)/t)·∇log p_t(S | x).
- J is close to unbiased, but it is learned only from the examples that show the whole set S.
- P is biased when the attributes are dependent given x_t, but each of its terms is learned from far more data, so its variance is lower.
- A mix M(∅) + w·[λJ + (1 − λ)P] trades bias against variance. Equivalently it is M(∅) + w·[P + λD], with D = J − P.

For two estimators with variances σ_J² and σ_P², covariance c, and bias b = E[P] − E[J], the mean squared error is smallest at

    λ* = (σ_P² + b² − c) / (σ_J² + σ_P² + b² − 2c).

Reading guidance at weight w as sampling from p(x)·p(S | x)^w, w multiplies the whole error by w², but λ* stays the same. The theory therefore makes four predictions:

1. λ* rises as the joint gets more data (σ_J falls).
2. λ* rises as the dependence grows (b grows).
3. The best λ is the same at every w.
4. λ* computed from measured variances and bias matches the λ that gives the best samples.

## Goals

- **B (12 groups, observational):** measure σ_J, σ_P, c and b for each group and noise level. Compute the predicted λ*. Test it against the λ that gives the best samples on held-out noise. Test whether one λ works at every w.
- **C (Ethan's pairs, manipulation):** vary how much joint data the model sees (pj) and test whether the best λ rises with it.
- **Practical:** report whether a mix, either a constant λ or the theory schedule λ*(t), beats both pure joint and pure product at matched sample quality.

## Non-goals

- New attribute groups. The pre-specified test of the co-occurrence pattern is a separate follow-up.
- MS COCO.
- The natural design (it almost never trains the joint) and design (c).
- Changes to the network architecture or to training hyperparameters other than those named here.

## Anti-goals

These would make the result useless even if every job ran:
- Choosing λ on the same samples that score it.
- Variance estimates that leave out data variance. Seeds that differ only in training randomness share the same training images, so they miss exactly the "fewer datapoints" variance the theory is about.
- Comparing methods at equal w only. A method that pushes harder wins on hit rate and loses on KID, so comparisons must be quality-matched.
- Any computation on the login node. Everything runs through `sbatch` or `srun` (CLAUDE.md).

## Data and labels

- **Dataset:** CelebA at 64 px (`data/celeba/celeba64.npz`), official train/val/test split.
  - Models train on train images.
  - Real reference images come from val+test.
  - The judge is trained on train, with its checkpoint selected on val[:5000]. This leaks slightly into the reference set and was noted earlier; it doesn't affect the gaps between methods.
- **B labels:** the 12 groups in `figures/celeba/step3/groups.csv`, 6 dependent and 6 independent, k = 2–4.
  - Each group is one cell: specific values of k attributes.
  - Cell sizes run from 1,862 to 35,549 train images.
  - Log-lift runs from −1.06 to +1.83.
- **C labels:** the pairs in `celebaflow/data.PAIRS`, Blond+Male and Glasses+Female, using only "present" labels.
  - Train AB images: 587 for Blond+Male and 1,978 for Glasses+Female.
  - Single-attribute images: 20,659 / 66,363 and 9,870 / 92,893.

## Models

All models fine-tune the stage-1 unconditional checkpoint `results/celeba/flow/uncond/ckpt.pt`, which has the same U-Net (`ch` 128) in every case.

### B

| Model | Training data | Status |
|---|---|---|
| `bal_s0` | full train set, `--design balanced --groups groups.csv --steps 30000` | exists: `results/celeba/step3_full/balanced/ckpt.pt` |
| `bal_boot1`, `bal_boot2` | same settings, each on its own bootstrap resample of train images (seeds 1, 2) | new, about 3 h each |

- The two bootstrap models supply the variance and bias estimates.
- The λ grid is sampled from `bal_s0` and from both bootstrap models.
- *(My call.)* The pre-specified tests score the bootstrap models, because λ̂* describes them. Hit rate and KID are averaged over `boot1` and `boot2` for each cell before the best λ is chosen. `bal_s0` is a secondary check of whether the prediction carries over to the full-data model; it isn't tested.
- Exposure in the balanced design: half of each batch reveals one of the 12 subsets, chosen uniformly, and half reveals one attribute from their union. So J for a group is trained on that group's cell images only, and the number of joint examples scales with cell size.

### C

| Model | Settings | Runs |
|---|---|---|
| `pair_pj{pj}_boot{s}` | Ethan's recorded arguments (`--clean --steps 20000 --lr 1e-4 --ema 0.999 --group_frac 0.15,0.3,0.3,0.25 --resample_obs`), `--p_joint pj`, bootstrap resample seed s | 2 pairs × pj ∈ {0.03, 0.1, 0.3, 0.6} × s ∈ {0, 1, 2} = 24 runs, about 1 h 05 min each |

- The existing seed-only runs at pj 0.1 and 0.3 (`results/celeba/ethan_cfg/`) are kept. Comparing them with the bootstrap runs at the same pj shows how much data variance adds beyond seed variance.
- *(My call.)* Bootstrap replicates:
  - Seed s sets both the bootstrap resample and `--seed`, so a replicate differs the way a real retrain on new data would. s = 0 is a real resample, not the original data.
  - In C, resampling happens after the `--clean` filter. In both B and C it is not stratified, so the number of AB or cell images varies between replicates (for example 587 ± about 24). That variation is part of the data variance the theory is about.
- **Confound:** raising pj also means AB images reveal a single label less often, with probability (1 − pj)/2 each. A-only and B-only images, which supply most of the single-term data, are unaffected. This will be noted in the write-up, not designed away.

### Judge

The `celeba_aug` classifier at t = 1, the same judge as in step 3, for both B and C.
- *(My call.)* In C, Ethan's `celeba` judge is recorded as a secondary measure only. It scores real AB images at 1.0, because it is the classifier that selected them, so the w = 1 fidelity gap means nothing under it.

## Guidance methods (all with base M(∅) of the same model)

| Method | Velocity | Role |
|---|---|---|
| product | v0 + w·P | baseline (λ = 0); this is "naive" composition |
| joint | v0 + w·J | baseline (λ = 1) |
| mix λ | v0 + w·[λJ + (1 − λ)P], λ ∈ {0.25, 0.5, 0.75, 1.25, 1.5} | constant mixes; values above 1 test going past the joint |
| theory constant | mix at that group's λ̂*, the plug-in constant below | tests prediction 4 |
| theory schedule | v0 + w·[λ̂*(t)J + (1 − λ̂*(t))P] | uses the predicted time profile |
| switch | joint for t < 0.5, product after | the existing step-3 schedule, as a time-varying baseline |

- Each step costs k + 2 network evaluations for a mix and k + 1 for the product.
- Sampling uses Euler with 100 steps, as in step 3.

## Measuring variance and bias (B and C)

**Where.** Fields are evaluated on noised real images of the group, x_t = (1 − t)·x0 + t·x1:
- x1 comes from the group's val+test images (B) or held-out AB images (C), n = 256 per group, with fixed x0;
- t takes 20 values from 0.025 to 0.975.

Real noised images are where p_t(S | x) matters, and they don't depend on which method is sampling.

**Per model replicate r**, at each (x, t): J_r, P_r and D_r = J_r − P_r.

**Estimates**, as averages over x:

| Quantity | B, from 2 replicates | C, from 3 replicates |
|---|---|---|
| σ_J² | ½·E‖J₁ − J₂‖² | sample variance across replicates |
| σ_P² | ½·E‖P₁ − P₂‖² | sample variance across replicates |
| c | ½·E⟨J₁ − J₂, P₁ − P₂⟩ | sample covariance across replicates |
| b² | E‖D̄‖² − ½·Var(D), where D̄ is the replicate mean and Var(D) = ½·E‖D₁ − D₂‖² | same idea with 3 replicates |

The b² formula removes the noise that averaging two noisy differences adds.

**Plug-ins.**
- λ̂*(t) is λ* computed at each t.
- λ̂* (constant) = Σ_t numerator / Σ_t denominator, summed with equal weight over the t grid. This is the constant λ with the lowest squared velocity error along the path.
- Both get confidence intervals from a bootstrap over the 256 images.
- The theory schedule interpolates λ̂*(t) linearly in t.
- *(My call.)* B gives one λ̂* per group, from 2 replicates. C gives one λ̂* per (pair, pj), from its 3 replicates. The theory methods for each C model use the λ̂* of its pj. So C's theory-method sampling at a pj waits until all 3 replicates there are trained and their fields measured.

## Evaluation

**Samples.** n = 1,000 per cell (B) and n = 4,000 per cell (C, matching `composition.py`). Every method and λ starts from the same x0.
- **Noise seed 2** is the tuning set: the best λ is chosen there.
- **Noise seed 3** is the test set: everything reported is scored there.
- Seeds 0 and 1 were used by the pilot and the 12-group run.

**Weights.** w ∈ {1, 2, 4, 8, 12} for B and w ∈ {1, 2, 4, 8} for C.

**Metrics per cell:**
- **Hit rate:** the judge gives p > 0.5 on every literal.
- **KID** against the group's val+test real images (B) or val+test AB images (C).
- **Fidelity gap at w = 1:** |hit − hit_real|. At w = 1 the mix is a plain estimate of p(x | S), so this is where the estimation theory applies most cleanly. The target is to match the real images, not to beat them.

**Best λ at matched quality.** "Best λ" is defined at fixed KID targets, not at fixed w:
- For each group, take the product's KID at w = 2, 4 and 8 on seed 2 as three targets: low, medium and high guidance strength.
- For each λ, interpolate hit rate against log KID along w.
- The best λ at a target is the one with the highest hit rate there.
- At w = 1, the best λ is the one with the smallest fidelity gap, with KID as the tiebreak.
- *(My call.)* Rules for curves that don't behave:
  - Each seed's targets come from that seed's own product curve, using the same rule on seed 2 and seed 3.
  - A curve is walked in w order from w = 2. Where it crosses a target more than once, the first crossing counts.
  - A λ whose curve never reaches a target is left out at that target, with no extrapolation, and the number of λ left out is reported.
  - If the product's own KID is not increasing from w = 2 to 8 for some group, its targets are the three KID values at those w, taken in increasing order.

## Pre-specified tests

These are fixed before any new sampling. All tests are on the noise-seed-3 test set, with λ chosen on seed 2.

1. **Prediction 4 (B).** Spearman correlation across the 12 groups between λ̂* and the best λ at the medium target. One-sided permutation p, 10⁴ permutations. Also reported at the low target, the high target and w = 1.
2. **Prediction 3 (B, C).** For each group or pair, the spread (maximum minus minimum) of the best λ across the three targets. It is compared with the spread expected from tuning noise, estimated by repeating the selection on bootstrap resamples of the seed-2 samples. The prediction holds if the observed spread is within the 95% range in at least 9 of 12 groups. *(My call.)* In C the unit is (pair, pj), with hit rate and KID averaged over the 3 seeds, giving 8 units; it holds if at least 6 of 8 are in range.
3. **Prediction 1 (C).** For each pair, Spearman correlation between pj and the best λ at the medium target, over 12 models (4 pj × 3 seeds), one-sided. Also, described but not tested: λ̂* against pj, which is only 4 points per pair.
4. **Practical.** At the medium target, the test-set hit rate of:
   - the theory constant and the theory schedule, and
   - the constant λ chosen on seed 2,

   each minus the better of pure joint and pure product for that group. The better of the two is also chosen on seed 2. The result is the mean across groups, with a sign count and a paired permutation p.

Exploratory only, with no tests: λ̂* against cell size and against |log-lift| (predictions 1 and 2 across groups in B); λ̂*(t) profiles; and the comparison of seed-only and bootstrap variance in C.

## Compute (from measured times)

- **B training:** 2 runs of about 3 h on one GPU (the 30k-step balanced run).
- **B sampling:** about 25–30 s per cell at n = 1,000 (12-group eval). The cells are:
  - 12 groups × 5 w × 10 methods × 2 noise seeds = 1,200 cells per model, about 9–10 h per model;
  - over 3 models, about 29 h of GPU time, split into array tasks by group;
  - the two theory methods run after the field job.
- **B fields:** 3 models × 12 groups × 20 t × 256 images × (k + 2) evaluations. That is under 1 h.
- **C training:** 24 runs of about 1 h 05 min each, about 26 h of GPU time as a 24-task array.
- **C sampling:** 24 models × 10 methods × 4 w × 2 seeds × n = 4,000. composition.py's timing gives about 1 h per model, so about 27 h of GPU time as an array.
- **Total:** about 85 GPU-hours. Memory follows the measured jobs (24 GB, 8 CPUs).

## Code (left to the builder unless stated)

New, kept simple and next to the existing step-3 code:

| File | What it does |
|---|---|
| `celebaflow/guidance_mix.py` | the mixed velocity given λ, constant or as a function of t; reuses `guidance_terms` and `velocity` from `step3_sample.py` |
| `celebaflow/bias_variance.py` | field estimates on noised real images, the plug-ins, and bootstrap confidence intervals |
| `celebaflow/mix_eval.py` | evaluation cells for B, reusing `step3_eval.evaluate_cell` |
| `celebaflow/pair_mix_eval.py` | evaluation cells for C, reusing `composition.py`'s KID references and data loading, with `celeba_aug` as the main judge |
| `celebaflow/mix_plots.py` | the summaries, the pre-specified tests, and figures |

`train_flow.py` gets `--bootstrap_seed`: resample the training image indices with replacement once, before training. The default is off. Tests follow the existing pattern in `tests/`.

## Risks

- Two replicates give noisy variance estimates for B. The bootstrap confidence intervals on λ̂* show how noisy. If they cover most of [0, 1], test 1 has little power, and that will be said.
- KID is noisy for small groups (as few as 388 reference images), which makes the matched-quality interpolation noisy. The tuning/test split guards against selection bias, not against this noise.
- Bootstrap replicates have about 63% unique images, so each has less effective data than `bal_s0`. Variances measured between replicates are for that smaller dataset. They are an upper bound on `bal_s0`'s variance, which pushes λ̂* toward the product. This will be reported as a known direction of bias.
