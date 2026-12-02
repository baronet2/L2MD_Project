# Mixing joint and product guidance: a bias–variance proof of concept on Blond + Male

Date: 2026-12-02 (third revision). Branch: `celeba-simon`. Scope: one label pair, so the design can be iterated quickly. Other attribute groups come later.

## 1. Intent

The end goal is better guided generation: higher sample quality at the guidance weights used in practice (w > 1). We want a theoretical reason for choosing a guidance rule.

**Guidance used.** Classifier-free guidance (CFG) only. No classifier enters sampling. One conditional flow model M(x, t | y) gives every term, with y = (y_A, y_B) ∈ {0, 1}², where 1 means "label shown". For A = Blond_Hair and B = Male:
- **Joint term:** J(x, t) = M(x, t | (1, 1)) − M(x, t | (0, 0)).
- **Product term** (naive composition): P(x, t) = [M(x, t | (1, 0)) − M(x, t | (0, 0))] + [M(x, t | (0, 1)) − M(x, t | (0, 0))].
- **Difference:** D = J − P.
- **Mixed guidance:** v = M(x, t | (0, 0)) + w·[λJ + (1 − λ)P]. λ = 0 is the product, λ = 1 the joint, λ > 1 goes past the joint.

A classifier appears in only two places, and neither guides sampling:
1. **Interpretation.** With x_t = (1 − t)·x0 + t·x1 (t = 1 is data), the exact CFG difference equals ((1 − t)/t)·∇log p_t(c | x). So J and P are implicit estimates of ((1 − t)/t)·∇log p_t(A, B | x).
2. **Evaluation.** A separately trained judge classifier scores the samples (section 7).

**The user's theory.** J and P estimate the same target g = ((1 − t)/t)·∇log p_t(A, B | x).
- J is learned only from the images shown with both labels. Few datapoints mean high variance, but J is unbiased (assumed).
- P is learned from many more single-label images, so its variance is low. It is biased when A and B are dependent given x_t.
- The mix trades bias against variance. The λ with the lowest error is λ* = Σ(σ_P² + b² − c) / Σ(σ_J² + σ_P² + b² − 2c) (section 5).
- Reading guidance at weight w as sampling from p(x)·p(A, B | x)^w, w scales the error by w² but leaves λ* unchanged.

**Predictions this proof of concept can test:**
1. The best λ rises with the number of joint training images m and falls with the number of single-label images n.
2. The best λ is the same at every w.
3. λ̂* computed from measured moments matches the λ that gives the best samples.

The prediction that the best λ rises with the strength of dependence needs several attribute pairs, so it is deferred.

## 2. Goals, non-goals, anti-goals

**Goals.**
- Train flow models in which the number of training images behind each condition is set exactly.
- Measure the moments in section 5 and test predictions 1–3.
- Report whether a mix beats both pure guidance rules at matched quality.

**Non-goals.** Other attribute pairs and groups; MS COCO; retraining the stage-1 model or the judge; architecture changes.

**Anti-goals.**
- Choosing anything on test data.
- Choosing λ on the samples that score it.
- Comparing methods at equal w only.
- Moment estimates that leave out data variance.
- More than 50 GPU-hours, or a parallel wall time over 24 h.
- Any computation on the login node (everything goes through `sbatch` or `srun`).

## 3. Data and splits

**Dataset.** CelebA at 64 × 64 (`data/celeba/celeba64.npz`), official split, CelebA labels as given. **No `--clean`.**

`--clean` was Ethan's filter. It drops every image where the CelebA label and the `celeba` classifier disagree on Blond or Male, and it removes 58% of the train blond-male images (1,387 down to 587). It makes the training labels agree with the judge, which makes the judge circular. It also removes atypical images and shrinks the scarcest pool.

**Counts per split** (from `list_attr_celeba.txt` and `list_eval_partition.txt`):

| Cell | Train | Val | Test |
|---|---|---|---|
| AB: blond, male | 1,387 | 182 | 180 |
| A¬B: blond, not male | 22,880 | 2,874 | 2,480 |
| ¬AB: not blond, male | 66,874 | 8,276 | 7,535 |
| ¬A¬B | 71,629 | 8,535 | 9,767 |

Natural rates in train: P(Male | Blond) = 0.0572, P(Blond | Male) = 0.0203, P(Blond, Male) = 0.0085.

**How each split is used.**

| Split | Used for |
|---|---|
| train | drawing every flow model's training set (section 4); the judge was trained on it |
| val | choosing everything: checkpoint selection for each flow model (validation loss), the evaluation points for the moments and λ̂*, the KID reference and real hit rate on the tuning noise, and therefore the choice of best λ |
| test | final scoring only: the KID reference, the real hit rate and all reported numbers on the test noise |

**Judge.** The existing `celeba_aug` classifier (trained on train; its checkpoint was picked by validation loss on val[:5000]). The code caps the validation set at 5,000; the reason isn't recorded. That selection uses val, so val-side real hit rates are slightly optimistic. Test-side numbers are unaffected.

## 4. Models

### Stage 1, reused

`results/celeba/flow/uncond/ckpt.pt`. An unconditional flow-matching U-Net trained on this branch:
- same architecture code as Ethan's `celebaflow/model.py` (identical except for a loader function);
- his recipe: 200k steps, batch 256, lr 2e-4 with 2k warmup, EMA 0.9999, `ch` 128, dropout 0.1;
- train split only;
- FID 6.48 on 5,000 samples at 200k steps.

It is a separate training run, not Ethan's checkpoint.

### Stage 2: pair models with exact counts

Each training set is built from the train split with these absolute numbers of images, and every image keeps one fixed label for all of training:

| Role | Label shown y | Images | Composition |
|---|---|---|---|
| joint | (1, 1) | m | AB images |
| A only | (1, 0) | n | round(0.0572·n) AB + the rest A¬B (natural composition of blond images) |
| B only | (0, 1) | n | round(0.0203·n) AB + the rest ¬AB (natural composition of male images) |
| unconditional | (0, 0) | 16,000 | drawn from all four cells at their natural train proportions |

- Within one training set, every image appears in exactly one role, so the AB images in different roles are distinct. The joint images are exactly m distinct images.
- Batches are drawn uniformly from the training set. There is no group reweighting and no random label dropout: the unconditional role is the CFG "drop" data, with a fixed count. So the number of training examples behind each condition is set exactly by m, n and 16,000.
- The A-only and B-only roles keep the natural share of AB images, so single-term data follow the true marginals p(x | A) and p(x | B).

**Grid.** m ∈ {25, 100, 400} × n ∈ {2,000, 8,000} gives 6 conditions.
- Largest AB use, at m = 400 and n = 8,000: 400 + 458 + 162 + about 136 = 1,156 of 1,387. ✓

**Replicates.** R = 4 per condition (s = 1–4), so 24 models.
- Replicate s draws its whole training set afresh from the train pools, with seed s, which also seeds training.
- The non-AB pools are far larger than any role, so replicates are close to independent samples of the population.
- AB images are drawn without replacement within a replicate. Across replicates they overlap more as m grows: at m = 400, about 29% expected.

**Training.**
- Fine-tune from stage 1: 10,000 steps, batch 256, lr 1e-4 with 1k warmup, EMA 0.999.
- Every 1,000 steps, compute validation loss with the EMA weights. The validation set uses the same four roles, built from val images with the same composition rules and with all 182 val AB images in the joint role. The loss uses fixed (x0, t) draws per image.
- The checkpoint with the lowest mean of the four roles' losses is kept.

## 5. Moments: what they are and how they are measured

**Of what.** The learned guidance vectors J(x, t) and P(x, t) ∈ ℝ^(3·64·64), at a fixed input. The randomness is over training sets: replicate draws of the data plus the training seed. One model is one draw. These are moments of the guidance fields, not of any prediction accuracy.

**Definitions** at fixed (x, t), with E over training sets:

| Quantity | Definition |
|---|---|
| σ_J² | E‖J − E J‖² |
| σ_P² | E‖P − E P‖² |
| c | E⟨J − E J, P − E P⟩ |
| b | E P − E J (a vector); b² = ‖b‖² |

**Error of the mix.** Assume E J = g (J unbiased). Then

    MSE(λ) = E‖λJ + (1 − λ)P − g‖² = λ²σ_J² + (1 − λ)²(σ_P² + b²) + 2λ(1 − λ)c.

Averaged over the evaluation points, it is minimized at

    λ* = Σ(σ_P² + b² − c) / Σ(σ_J² + σ_P² + b² − 2c).

At a single t, the same formula gives λ*(t).

**Evaluation points.**
- t ∈ {0.025, 0.075, …, 0.975} (20 values).
- x = (1 − t)·x0 + t·x1, with x1 the 182 val AB images and x0 a fixed normal draw per image (noise seed 4).
- The same points are used for every model.

**Estimators**, per condition from its R = 4 replicates, at each (x, t). J̄ and P̄ are replicate means and D_r = J_r − P_r:

| Estimate | Formula |
|---|---|
| σ̂_J² | 1/(R − 1) · Σ_r ‖J_r − J̄‖² |
| σ̂_P² | 1/(R − 1) · Σ_r ‖P_r − P̄‖² |
| ĉ | 1/(R − 1) · Σ_r ⟨J_r − J̄, P_r − P̄⟩ |
| b̂² | 1/(R(R − 1)) · Σ_{r ≠ s} ⟨D_r, D_s⟩ |

- b̂² uses only products of different replicates, so it is unbiased. But J's high variance passes into it, and it can come out negative. It is reported raw and clipped at 0 inside λ̂*.
- A replicate's error is shared across all (x, t), so the effective sample size is about R, not the number of points.

**Plug-ins.**
- λ̂* (constant) and λ̂*(t) come from the estimates. The theory schedule interpolates λ̂*(t) linearly.
- For scoring model r, its λ̂* is computed from the other 3 replicates of its condition (leave-one-out). The prediction therefore never uses the model it is tested on.
- Uncertainty is a jackknife over replicates.

## 6. Guidance methods (base M(∅), Euler, 100 steps)

| Method | v(x, t) |
|---|---|
| product | M(∅) + w·P |
| joint | M(∅) + w·J |
| mix λ, for λ ∈ {0.25, 0.5, 0.75, 1.25, 1.5} | M(∅) + w·[λJ + (1 − λ)P] |
| theory constant | mix at the model's leave-one-out λ̂* |
| theory schedule | M(∅) + w·[λ̂*(t)J + (1 − λ̂*(t))P] |
| switch | joint for t < 0.5, product after |

10 methods.

## 7. Evaluation

**Weights.** w ∈ {1, 2, 4, 8}. Every metric is computed at every w.

**Samples.** n = 2,000 per cell. A cell is (model, method, w, noise set). All cells in a noise set start from the same x0.

| Noise set | Role | Reference images |
|---|---|---|
| tuning (seed 2) | choose λ | 182 val AB images |
| test (seed 3) | report | 180 test AB images |

**Metrics per cell.**
- **Hit rate:** the share of samples for which the judge gives p > 0.5 for both Blond_Hair and Male.
- **Real hit rate:** the same on the reference AB images. It is the ceiling for a faithful sampler.
- **KID (conditional):** between the samples and the reference AB images only, using Inception-v3 pool features and the polynomial kernel (`celebaflow/fid.py`).
- **Fidelity gap:** |hit − hit_real|.

**Best λ at matched quality.** Computed on the tuning set, per model.
- Targets are the product's KID at w = 2, 4 and 8: low, medium and high strength.
- Hit rate is interpolated linearly against log KID, walking each λ's curve in w order from w = 1. The first crossing counts.
- A λ whose curve never reaches a target is left out there, with no extrapolation, and the count is reported.
- If the product's KID is not increasing, its three values are sorted to form the targets.
- At w = 1, the best λ is the smallest fidelity gap, with KID as the tiebreak.

## 8. Pre-specified tests

These are fixed before training. λ is chosen on the tuning set. Every reported number comes from the test set.

1. **Prediction 1.** Spearman correlation between log(m / n) and the best λ at the medium target, over the 24 models. One-sided permutation p, 10⁴ permutations. The same correlation is reported for λ̂* (6 condition values).
2. **Prediction 3.** Spearman correlation between the leave-one-out λ̂* and the best λ at the medium target, over the 24 models. One-sided permutation p.
3. **Prediction 2.** Per condition, the spread of the best λ over the three targets and w = 1, using hit rate and KID averaged over its 4 replicates. It is compared with the 95% range from 200 bootstrap resamples of the tuning samples. The prediction holds if at least 5 of 6 conditions are within range.
4. **Practical.** At the medium target, on the test set, the hit rate of each of these, minus the better of pure joint and pure product (chosen on the tuning set):
   - the theory constant,
   - the theory schedule,
   - the constant λ chosen on the tuning set.

   The result is the mean over the 24 models, with a sign count and a paired permutation p.

## 9. Compute

Measured basis: a 20k-step pair fine-tune took about 1 h 05 min. A 1,000-sample evaluation cell took about 25 s.

| Stage | Jobs | GPU time |
|---|---|---|
| Count and build training sets | 1 CPU job | – |
| Training: 24 models × 10k steps, about 35 min + validation | array of 24 | about 16 h |
| Moments: 24 models × 20 t × 182 images, then plug-ins | 1 job | about 1 h |
| Sampling: 24 models × 10 methods × 4 w × 2 noise sets × 2,000 | array of 24 | about 24 h |
| **Total** | | **about 41 GPU-hours** |

**Wall time.**
1. The 24 training jobs run at once, about 45 min.
2. The moments job runs once every replicate exists, about 1 h.
3. The 24 sampling jobs run at once, about 1 h each.

With free GPUs that is about 3 h, so queueing is the main uncertainty. It fits well inside 24 h. Each stage is submitted by hand after the previous one finishes.

## 10. Code (left to the builder unless stated)

| File | Purpose |
|---|---|
| `celebaflow/count_sets.py` | builds the role index lists for every (condition, replicate) and for val; writes them with their counts |
| `train_flow.py` | new `--sets` option: read a role index file and train on it with uniform batches and fixed labels, no random dropout; validation loss every 1k steps, keeping the best EMA checkpoint |
| `celebaflow/guidance_mix.py` | the mixed velocity for a constant λ or λ(t) |
| `celebaflow/bias_variance.py` | J and P on the evaluation points, estimators, leave-one-out plug-ins, jackknife |
| `celebaflow/pair_mix_eval.py` | evaluation cells on the tuning and test noise, using `celeba_aug` |
| `celebaflow/mix_plots.py` | best-λ selection, the pre-specified tests, figures |

Tests follow `tests/`.

## 11. Risks

- **Few replicates.** R = 4 makes b̂² and λ̂* noisy. The jackknife shows how noisy. If λ̂* spans most of [0, 1], tests 1 and 2 have little power, and that will be said.
- **Small references.** 182 val and 180 test AB images make KID noisy, and the matched-quality interpolation with it.
- **Memorization at small m.** At m = 25, each joint image is seen thousands of times. Validation-loss selection guards against this only partly, since it uses one criterion for all four roles.
- **Overlap across replicates.** AB overlap at large m lowers the measured variance there, which pushes λ̂* toward the joint at m = 400.
- **The unbiased-J assumption.** Approximation error in J that P lacks would show up as bias.
