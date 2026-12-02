# Mixing joint and product guidance: a bias–variance test

Date: 2026-12-02 (revised the same day). Branch: `celeba-simon`. Builds on step 3 (README, "Step 3 on all 12 groups") and on the rerun of Ethan's composition experiment.

## 1. Intent

The end goal is better guided generation: higher sample quality at the guidance weights used in practice (w > 1). We want a theoretical reason for choosing a guidance rule, not just a grid search.

**Setup.** A conditional flow model M(x, t | y) is trained with classifier-free dropout, so M(x, t | ∅) is its unconditional output. For a group of attribute values S = {a₁ = v₁, …, a_k = v_k}:
- **Joint term:** J(x, t) = M(x, t | S) − M(x, t | ∅).
- **Product term** (also called naive composition): P(x, t) = Σᵢ [M(x, t | aᵢ = vᵢ) − M(x, t | ∅)].
- **Difference:** D = J − P.

With x_t = (1 − t)·x0 + t·x1 (t = 0 is noise, t = 1 is data), the exact fields satisfy v(x | c) − v(x) = ((1 − t)/t)·∇log p_t(c | x). So both J and P estimate the same target:

    g(x, t) = ((1 − t)/t) · ∇_x log p_t(S | x).

J estimates it directly. P estimates it under the assumption that the attributes are independent given x_t.

**The user's theory: an estimator trade-off.**
- J is learned only from training images in the cell S. Fewer datapoints give J higher variance, but it has no independence assumption.
- Each term of P is learned from all images with that one attribute value. That is far more data, so P has lower variance, but it is biased when the attributes are dependent given x_t.
- The mixed guidance v = M(∅) + w·[λJ + (1 − λ)P] trades the two off. Equivalently it is M(∅) + w·[P + λD]. Here λ = 0 gives the product, λ = 1 gives the joint, and λ > 1 goes past the joint.

Section 5 gives the λ with the lowest error. Reading guidance at weight w as sampling from p(x)·p(S | x)^w, w scales the whole error by w² but leaves the best λ unchanged. This gives four predictions:

1. The best λ rises as the joint gets more data.
2. The best λ rises as the dependence grows.
3. The best λ is the same at every w.
4. A λ̂* computed from measured variances and bias matches the λ that gives the best samples.

## 2. Goals, non-goals, anti-goals

**Goals.**
- **B (12 groups, observational):** estimate the moments in section 5 for each group, compute λ̂*, and test predictions 3 and 4.
- **C (two label pairs, manipulation):** change how much joint training data the flow model gets, and test prediction 1.
- **Practical:** report whether a mix beats both pure joint and pure product at matched sample quality.

**Non-goals.** New attribute groups; MS COCO; the natural design; design (c); changes to the architecture or other training settings.

**Anti-goals.** Any of these would make the result useless:
- choosing λ on the samples that score it;
- variance estimates that leave out data variance;
- comparing methods at equal w only;
- real reference images that any model saw during training or model selection;
- computing on the login node (everything goes through `sbatch` or `srun`).

## 3. Data, splits and labels

**Dataset.** CelebA at 64 × 64 (`data/celeba/celeba64.npz`), with the official split: train 162,770, val 19,867, test 19,962 images. Labels are the 40 CelebA binary attributes.

| Split | Used for |
|---|---|
| train | training every flow model, and training the judge classifier |
| val | only to select the judge's checkpoint (val[:5000]); never used as a reference here |
| test | every real-image reference: KID references, the judge's hit rate on real images, and the noised images where fields are measured |

### B: the 12 attribute groups

From `figures/celeba/step3/groups.csv`, chosen before step 3 ran:
- A group is one cell: specific values of k attributes.
- Log-lift = log P(S) − Σᵢ log P(aᵢ = vᵢ), from train-split label counts. Positive means the values co-occur more often than chance, negative means less often.
- The selection rule is in `celebaflow/step3_groups.py`. Every candidate has at least 1,000 train images and at least 300 val+test images, and covers at most 25% of train images.
- **Dependent:** |log-lift| ≥ log 2, and the step-2 joint-classifier gap at t = 1 is more than twice the control's.
- **Independent:** |log-lift| < 0.1, and the step-2 gap is no larger than the control's.
- Within each k and kind, groups were drawn at random with a fixed seed.

| # | Group (attribute = value) | k | Kind | Log-lift | Train images in cell | Val+test images in cell |
|---|---|---|---|---|---|---|
| 1 | Gray_Hair=1, Receding_Hairline=1 | 2 | dependent | +1.64 | 2,848 | 631 |
| 2 | Bags_Under_Eyes=1, Male=0 | 2 | dependent | −0.71 | 9,546 | 2,496 |
| 3 | Pointy_Nose=1, Smiling=1 | 2 | independent | +0.06 | 22,847 | 6,188 |
| 4 | Blond_Hair=1, Mustache=0 | 2 | independent | +0.04 | 24,254 | 5,714 |
| 5 | Black_Hair=0, Mouth_Slightly_Open=1, Smiling=0 | 3 | dependent | −0.72 | 15,167 | 3,526 |
| 6 | Arched_Eyebrows=0, Bags_Under_Eyes=1, Chubby=1 | 3 | dependent | +1.00 | 3,838 | 970 |
| 7 | Mouth_Slightly_Open=1, Wearing_Hat=1, Wearing_Necktie=0 | 3 | independent | +0.07 | 3,845 | 835 |
| 8 | Black_Hair=1, Mustache=0, Sideburns=0 | 3 | independent | −0.01 | 34,735 | 8,370 |
| 9 | Black_Hair=0, Bushy_Eyebrows=1, Male=0, Smiling=0 | 4 | dependent | −1.06 | 1,862 | 388 |
| 10 | Attractive=0, Big_Lips=0, Wearing_Necktie=1, Young=0 | 4 | dependent | +1.83 | 6,049 | 1,530 |
| 11 | Bags_Under_Eyes=0, Big_Lips=0, Mouth_Slightly_Open=1, Straight_Hair=0 | 4 | independent | −0.05 | 35,549 | 8,992 |
| 12 | Big_Lips=0, No_Beard=0, Oval_Face=0, Straight_Hair=1 | 4 | independent | +0.05 | 3,227 | 858 |

The test-only count is about half the val+test count. The first job writes the exact test counts into this table. The smallest group, #9, will have about 190 test images.

### C: the two label pairs (`celebaflow/data.PAIRS`)

| Pair | Label A | Label B | Train images after `--clean` | Train images with A | with B | with both (AB) |
|---|---|---|---|---|---|---|
| Blond+Male | Blond_Hair = 1 | Male = 1 | 154,476 | 20,659 | 66,363 | 587 |
| Glasses+Female | Eyeglasses = 1 | Male = 0 | 159,827 | 9,870 | 92,893 | 1,978 |

- `--clean` drops training images where the CelebA label and the `celeba` classifier disagree on either label of the pair. The pair model's label vector is y = (y_A, y_B), where 1 means "label shown, present" and 0 means "not shown". A pair model can only be conditioned on presence: y = (1, 0) is "A, B unspecified".
- Test AB images are the C reference. About 180 for Blond+Male and about 280 for Glasses+Female; exact counts come from the first job.

## 4. Models

All flow models fine-tune the stage-1 unconditional checkpoint `results/celeba/flow/uncond/ckpt.pt` (U-Net, `ch` 128, EMA). Each is trained on the CelebA train split only.

### B: balanced-design models on the 12 groups

**Training labels.** For each training image, a label vector of 2 × 40 entries is built with `reveal_balanced`:
- with probability ½, the true values of one of the 12 subsets (chosen uniformly) are shown;
- otherwise the true value of one attribute from the union of the 12 subsets is shown;
- every other attribute is "unknown";
- the whole vector is then dropped with probability 0.1 (classifier-free dropout).

The joint condition for group S is therefore trained only on train images in cell S, with an expected share of ½ · 1/12 · P(S) of examples. Each single condition aᵢ = vᵢ is trained on all images with that value.

| Model | Training images | Status |
|---|---|---|
| `bal_s0` | the full train split, seed 0 | exists: `results/celeba/step3_full/balanced/ckpt.pt` |
| `bal_boot1` … `bal_boot4` | a bootstrap resample of the train split (162,770 indices drawn with replacement), with resample seed = training seed = 1, 2, 3 or 4 | new |

All use `--steps 30000 --batch 256` with the other step-3 defaults. The resample is drawn once before training and is not stratified, so cell sizes vary between replicates. That variation is part of the data variance being measured.

### C: pair models with a manipulated amount of joint data

**What pj is.** In Ethan's pair training (`data.observed_labels`), each training image that has both labels A and B shows y = (1, 1) with probability pj. Otherwise it shows only one of the two labels, chosen at random: y = (1, 0) or (0, 1). Images with only A, only B, or neither show their true single label or nothing. CFG dropout then zeroes each shown label with probability 0.3, and the whole vector with probability 0.1.

So **pj sets how much of the flow model's training data reaches the joint condition y = (1, 1).** It applies only to the flow model's training labels. The judge classifier and the data are unchanged.

**Batches.** Batches are drawn with group fractions 0.15 / 0.3 / 0.3 / 0.25 for AB / A-only / B-only / neither images (Ethan's recorded `--group_frac`). The expected share of examples trained on y = (1, 1) is 0.15 · pj · 0.7² · 0.9 = 0.066·pj.

**Fixed reveal (chosen by the user).**
- The reveal is drawn once per training image before training, not redrawn each time the image is used. That is the code path without `--resample_obs`.
- A fixed fraction pj of the AB images are the only images ever shown with y = (1, 1). Every other AB image always shows the same single label.
- So pj sets the number of distinct images the joint condition learns from: for Blond+Male about 18, 59, 176 and 352 of 587 at pj = 0.03, 0.1, 0.3 and 0.6; for Glasses+Female about 59, 198, 593 and 1,187 of 1,978.
- Exposures of the joint condition scale with pj too, because the batch share of AB images is fixed.
- This differs from Ethan's resampled reveal (`--resample_obs`). There, every AB image is eventually shown with both labels, so pj changes only the number of exposures, not the number of distinct images.

**Runs.** 2 pairs × pj ∈ {0.03, 0.1, 0.3, 0.6} × bootstrap replicate s ∈ {0, 1, 2}, 24 runs in all:
- settings: `--clean --steps 20000 --lr 1e-4 --ema 0.999 --group_frac 0.15,0.3,0.3,0.25 --p_joint pj`, without `--resample_obs`;
- each on a bootstrap resample of the cleaned train images, with resample seed = training seed = s. The seed also sets which AB images get the joint reveal.

The earlier runs in `results/celeba/ethan_cfg/` used the resampled reveal, so they are not replicates here and are not reused.

**Known side effect.** As pj rises, AB images show a single label less often. A-only and B-only images supply most of the single-label data and are unaffected.

### Judge

The `celeba_aug` classifier, trained on the train split with augmentation: one sigmoid output per attribute, applied to clean images (t = 1). It is used for B and C. Ethan's `celeba` judge is recorded for C as a secondary measure only. It scores real AB images at 1.0 because it is the classifier that selected them.

## 5. Variance, covariance and bias: what is measured and how

**Of what.** The moments describe the learned guidance-field vectors J and P at a fixed input (x, t). Each is a vector in ℝ^(3·64·64). The randomness comes from training: the training set is a bootstrap resample and the training seed varies. One trained model is one draw.

These are not moments of a classifier's prediction accuracy. They describe how much the network's guidance direction would change if it had been trained on a different sample of the data.

**Definitions** at a fixed (x, t), with E taken over retraining:

| Quantity | Definition |
|---|---|
| σ_J²(x, t) | E‖J − E[J]‖², the total variance of the joint field (trace of its covariance) |
| σ_P²(x, t) | E‖P − E[P]‖² |
| c(x, t) | E⟨J − E[J], P − E[P]⟩ |
| b(x, t) | E[P] − E[J], a vector; b² = ‖b‖² |

**Error of the mix.** We assume J is unbiased for g, that is E[J] = g. Network approximation error is ignored: it applies to both J and P and the plug-in can't separate it. Then

    MSE(λ; x, t) = E‖λJ + (1 − λ)P − g‖² = λ²σ_J² + (1 − λ)²(σ_P² + b²) + 2λ(1 − λ)c.

Averaging over the evaluation points (x, t) below gives MSE(λ). Its minimizer is

    λ* = Σ(σ_P² + b² − c) / Σ(σ_J² + σ_P² + b² − 2c),

where the sums run over the evaluation points. This is the constant λ with the lowest mean squared error of the guidance field along the path. The same formula at a single t gives λ*(t).

**Evaluation points (x, t).**
- t takes 20 values: 0.025, 0.075, …, 0.975.
- x = (1 − t)·x0 + t·x1, with x1 the group's test images (all of them, at most 256, a fixed random subset if there are more) and x0 a fixed standard normal draw per image (noise seed 4).
- The same points are used for every model.
- Noised real images are where the conditional score matters, and using them keeps the moments independent of which guidance method is sampling.

**Estimators** from R replicate models (R = 4 for B: `bal_boot1` … `bal_boot4`; R = 3 for C, per pair and pj). At each (x, t), with J̄ and P̄ the means over replicates and D_r = J_r − P_r:

| Estimate | Formula |
|---|---|
| σ̂_J² | 1/(R − 1) · Σ_r ‖J_r − J̄‖² |
| σ̂_P² | 1/(R − 1) · Σ_r ‖P_r − P̄‖² |
| ĉ | 1/(R − 1) · Σ_r ⟨J_r − J̄, P_r − P̄⟩ |
| b̂² | 1/(R(R − 1)) · Σ_{r ≠ s} ⟨D_r, D_s⟩ |

- b̂² uses only products of different replicates. Their noise is independent, so the estimate is unbiased for ‖b‖². It equals ‖D̄‖² − (σ̂_J² + σ̂_P² − 2ĉ)/R.
- It is still noisy: J's high variance passes into D. It can come out negative when b is small.
- b̂² is reported unclipped and clipped at 0 inside λ̂*.
- A replicate's error comes from one trained network, so it is correlated across all evaluation points. Averaging over (x, t) does not reduce it much; the effective sample size is about R.

**Plug-ins.**
- λ̂* (constant) puts these estimates into λ*.
- λ̂*(t) is the same formula restricted to one t, interpolated linearly between grid points for the theory schedule.
- B gives one λ̂* per group. C gives one per (pair, pj).
- **Uncertainty: jackknife over replicates.** Leave out one model at a time, recompute λ̂*, and take the jackknife standard error from the R values. This measures the replicate noise that dominates.
- A bootstrap over the x images is reported as a secondary, smaller part of the uncertainty.

`bal_s0` is not a replicate (full data, not a resample), so it doesn't enter the moments.

## 6. Guidance methods (all with base M(∅) of the same model, Euler with 100 steps)

| Method | Velocity v(x, t) | Role |
|---|---|---|
| product | M(∅) + w·P | baseline, λ = 0 ("naive") |
| joint | M(∅) + w·J | baseline, λ = 1 |
| mix λ | M(∅) + w·[λJ + (1 − λ)P], λ ∈ {0.25, 0.5, 0.75, 1.25, 1.5} | constant mixes |
| theory constant | mix at λ̂* | tests prediction 4 |
| theory schedule | M(∅) + w·[λ̂*(t)J + (1 − λ̂*(t))P] | the predicted time profile |
| switch | joint for t < 0.5, product after | existing time-varying baseline |

That is 10 methods. A mix costs k + 2 network evaluations per step and the product costs k + 1.

## 7. Evaluation

**Guidance weights.** w ∈ {1, 2, 4, 8}, for B and C. Every metric is computed at every w.

**Samples.**
- n = 1,000 per cell for B; n = 4,000 per cell for C, matching `composition.py`.
- A cell is (model, group or pair, method, w, noise seed). All cells with the same noise seed start from the same x0.
- **Noise seed 2** is the tuning set: the best λ is chosen there.
- **Noise seed 3** is the test set: every reported number is scored there.
- Seeds 0 and 1 were used before.

**Metrics per cell.**
- **Hit rate:** the share of generated samples on which the judge gets every attribute of the group right. That means p > 0.5 for each attribute required to be 1 and p < 0.5 for each required to be 0. For C, A and B must both be present.
- **Real hit rate (hit_real):** the same quantity on the group's test images. It is a ceiling for a faithful sampler.
- **KID (conditional):** kernel inception distance between the generated samples and that group's test images only. B uses the cell's test images; C uses test AB images. Inception-v3 pool features, the polynomial kernel, the code in `celebaflow/fid.py`. Lower means closer to real images that carry the same labels.
- **Fidelity gap:** |hit − hit_real|. It is reported at every w and used to choose λ at w = 1. There the mix is a plain estimate of p(x | S), so the target is to match real images, not to beat them.

**Best λ at matched quality** (used for w > 1).
- For each group and noise seed, the targets are the product's KID at w = 2, 4 and 8: low, medium and high guidance strength.
- For each λ, hit rate is interpolated linearly against log KID, walking the curve in w order from w = 1. Where a curve crosses a target more than once, the first crossing counts.
- A λ whose curve never reaches a target is left out there, with no extrapolation, and the count is reported.
- If the product's KID is not increasing over w = 2, 4, 8, its three values are sorted to form the targets.
- The best λ at a target is the one with the highest interpolated hit rate. At w = 1 it is the smallest fidelity gap, with KID as the tiebreak.

**Which models are scored.**
- B: hit rate and KID are averaged over `bal_boot1` … `bal_boot4` per cell, because λ̂* describes them. `bal_s0` is scored as a secondary check.
- C: each model separately, and averaged over its 3 replicates per (pair, pj).

## 8. Pre-specified tests

These are fixed before any new sampling. λ is chosen on seed 2 and scored on seed 3.

1. **Prediction 4 (B).** Spearman correlation across the 12 groups between λ̂* and the best λ at the medium target. One-sided permutation p, 10⁴ permutations. Also reported at the low and high targets and at w = 1.
2. **Prediction 3 (B, C).** For each unit, the spread (maximum minus minimum) of the best λ over the low, medium and high targets and w = 1. The 95% range expected from tuning noise comes from repeating the selection on 200 bootstrap resamples of the seed-2 samples.
   - B: a unit is a group; the prediction holds if at least 9 of 12 are within range.
   - C: a unit is a (pair, pj), averaged over its 3 replicates; the prediction holds if at least 6 of 8 are within range.
3. **Prediction 1 (C).** For each pair, Spearman correlation between pj and the best λ at the medium target, over 12 models (4 pj × 3 replicates). One-sided permutation p. λ̂* against pj (4 points per pair) is described, not tested.
4. **Practical (B).** At the medium target, the test-set hit rate of the theory constant, the theory schedule, and the constant λ chosen on seed 2, each minus the better of pure joint and pure product (also chosen on seed 2). The result is the mean across groups, with a sign count and a paired permutation p.

Exploratory, with no tests: λ̂* against cell size and against |log-lift| across groups (predictions 1 and 2 in B), and the λ̂*(t) profiles.

Not planned unless asked: an independent bias estimate from the step-2 classifiers' joint and single heads, crossed with the flow models' D.

## 9. Compute (from measured job times)

| Stage | Size | GPU time |
|---|---|---|
| B training | 4 runs × about 3 h | 12 h |
| B fields | 4 models × 12 groups × 20 t × at most 256 images | < 1 h |
| B sampling | 12 groups × 4 w × 10 methods × 2 seeds = 960 cells per model, about 25–30 s each, × 5 models (4 replicates + `bal_s0`) | about 37 h |
| C training | 24 runs × about 1 h 05 min | 26 h |
| C fields | 24 models × 20 t × at most 256 images | < 1 h |
| C sampling | 24 models × 10 methods × 4 w × 2 seeds × n = 4,000, about 1 h per model | about 26 h |
| **Total** | | **about 103 GPU-hours** |

- Jobs run as arrays, with 24 GB memory and 8 CPUs, matching the measured jobs.
- The theory methods run after the field jobs. In C, they wait until all 3 replicates at that pj exist.

## 10. Code (left to the builder unless stated)

| File | Purpose |
|---|---|
| `celebaflow/guidance_mix.py` | the mixed velocity for a constant λ or λ(t); reuses `guidance_terms` and `velocity` from `step3_sample.py` |
| `celebaflow/bias_variance.py` | J and P on the evaluation points, the estimators in section 5, plug-ins and confidence intervals |
| `celebaflow/mix_eval.py` | B cells, reusing `step3_eval.evaluate_cell` with a test-only reference |
| `celebaflow/pair_mix_eval.py` | C cells, using test AB images and `celeba_aug` |
| `celebaflow/mix_plots.py` | summaries, the pre-specified tests, figures |

Training changes:
- `train_flow.py` gets `--bootstrap_seed`, which resamples the training indices with replacement once before training; the default is off.
- C uses the existing fixed-reveal path (no `--resample_obs`). With `--bootstrap_seed`, the reveal is drawn on the resampled images, so a duplicated image gets one reveal per copy.

Tests follow the existing pattern in `tests/`.

## 11. Risks

- **Few replicates.** With R = 4 (B) and R = 3 (C), the moments, and above all b̂², are noisy. The jackknife intervals on λ̂* show how noisy. If they cover most of [0, 1], test 1 has little power, and that will be said.
- **Few joint images at low pj.** At pj = 0.03, Blond+Male has about 18 jointly revealed images. J may then be poorly trained, which is the regime the theory predicts favours the product.
- **Noisy KID.** Test-only references have about half as many images as before (about 190 for group #9), so KID and the matched-quality interpolation are noisier. The tuning/test split guards against selection bias, not against this noise.
- **Bootstrap replicates hold less data.** Each replicate keeps about 63% unique images, so its variance is that of a smaller dataset than `bal_s0`'s. This biases λ̂* toward the product, in a known direction.
- **The unbiased-J assumption.** If J carries network approximation error that P does not, the measured b̂² mixes dependence with that error.
