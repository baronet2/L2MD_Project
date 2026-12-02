# Mixing joint and product guidance: a bias–variance proof of concept on Blond + Male

Date: 2026-12-02 (fifth revision). Branch: `celeba-simon`. Scope: one label pair, so the design can be iterated quickly. Other attribute groups come later.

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
1. The best λ rises with the number of joint training images m and falls with the number of single-label images: n_A shown Blond, n_B shown Male.
2. The best λ falls as P's bias shrinks. Here the bias is changed directly through κ, the share of true blond-male images inside the single-label sets (section 4).
3. The best λ is the same at every w.
4. λ̂* computed from measured moments matches the λ that gives the best samples.

## 2. Goals, non-goals, anti-goals

**Goals.**
- Train flow models in which the number of training images behind each condition is set exactly.
- Measure the moments in section 5 and test predictions 1–4.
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

**Extra blond-male reference images (chosen by the user).** 182 val and 180 test AB images are too few for KID. So 200 train AB images are held out once, with a fixed seed, and never enter any flow model's training set:
- 100 are added to the tuning reference, giving 282;
- 100 are added to the test reference, giving 280;
- the AB pool left for training sets is 1,187.

The judge was trained on the whole train split, including these 200 images. So the real hit rate is computed only on the original 182 val and 180 test images. KID uses Inception features, not the judge, so it uses all 282 and 280.

**How each split is used.**

| Split | Used for |
|---|---|
| train | drawing every flow model's training set (section 4), except the 200 held-out AB images; the judge was trained on all of it |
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

### Architectures

**Flow model** (`celebaflow/unet.py`, `UNet`):
- A DDPM-style U-Net for 64 × 64 × 3 images with base width 128 and channel multipliers (1, 2, 2, 2), so resolutions 64 → 32 → 16 → 8.
- 2 residual blocks per resolution, GroupNorm(32), SiLU, dropout 0.1.
- 4-head self-attention at 16 × 16 and in the middle block.
- t enters through a sinusoidal embedding and an MLP, giving a 512-wide embedding added inside every residual block.
- The label vector y ∈ {0, 1}² enters through a bias-free linear map into the same embedding, initialised to zero. So y = (0, 0) is exactly the unconditional model, and the stage-1 weights start as the unconditional model for every y.
- The output is the velocity v(x_t, t, y), trained with the flow-matching loss ‖v − (x1 − x0)‖².

**Judge** (`celebaflow/classifier.py`, `celeba_aug`):
- A torchvision ResNet-50 adapted to 64 × 64: a 3 × 3 stride-1 first convolution and no max-pool.
- 40 sigmoid outputs, one per CelebA attribute, applied to clean images (t = 1).
- Trained on the train split with random flips and shifts of up to 4 px, AdamW with weight decay 0.05, a one-cycle schedule and 20k steps.

### Stage 2: pair models with exact counts

Each training set is built from the train split with these absolute numbers of images, and every image keeps one fixed label for all of training:

| Role | Label shown y | Images | Composition |
|---|---|---|---|
| joint | (1, 1) | m | AB images |
| A only | (1, 0) | n_A | round(q_A·n_A) AB + the rest A¬B |
| B only | (0, 1) | n_B | round(q_B·n_B) AB + the rest ¬AB |
| unconditional | (0, 0) | 16,000 | drawn from all four cells at their natural train proportions |

**Five knobs:**
- m, n_A and n_B set the imbalance between the joint and each single-label condition, and between A and B.
- q_A and q_B set what fraction of the A-only and B-only images are, in truth, blond men.

**What q does.** The A-only condition learns p_train(x | A) = (1 − q_A)·p(x | A¬B) + q_A·p(x | AB), and likewise for B.
- At q = 0, the A-only set holds only blond women and the B-only set only non-blond men.
  - The Blond term then learns "what blond women look like" and the Male term "what non-blond men look like". Their sum has never seen how blondness appears on a man.
  - The Blond term also carries features that come with being a woman in that set, which pull against the Male term.
  - P's bias relative to J should be largest here.
  - Even at the natural rate, 94% of the blond set are women, so the bias is already there; q = 0 removes the last 5.7%.
- As q grows, the single-label data contain more of the joint population, and P's bias should shrink.
- So q changes the bias b directly, while the variance knobs stay fixed.
- The natural values are q_A = 0.0572 and q_B = 0.0203 (from the train counts). In this proof of concept both move together through one scale κ: q_A = κ·0.0572 and q_B = κ·0.0203.

- Within one training set, every image appears in exactly one role, so the AB images in different roles are distinct. The joint images are exactly m distinct images.
- Batches are drawn uniformly from the training set. There is no group reweighting and no random label dropout: the unconditional role is the CFG "drop" data, with a fixed count. So the number of training examples behind each condition is set exactly by m, n_A, n_B and 16,000.
**Conditions.** A center point, with each knob moved alone (one factor at a time), gives 9 conditions:

| Condition | m | n_A | n_B | κ | Varies |
|---|---|---|---|---|---|
| center | 100 | 4,000 | 4,000 | 1 (natural) | – |
| m_low | 25 | 4,000 | 4,000 | 1 | m |
| m_high | 400 | 4,000 | 4,000 | 1 | m |
| n_low | 100 | 1,000 | 1,000 | 1 | single-label size, balanced |
| n_high | 100 | 12,000 | 12,000 | 1 | single-label size, balanced |
| A_scarce | 100 | 1,000 | 12,000 | 1 | A/B imbalance |
| B_scarce | 100 | 12,000 | 1,000 | 1 | A/B imbalance |
| q_zero | 100 | 4,000 | 4,000 | 0 | bias of P |
| q_high | 100 | 4,000 | 4,000 | 2.5 | bias of P |

- **Why this layout.** A full grid would need hundreds of conditions. One-at-a-time moves show each knob's effect, and the center is shared by every axis.
- **Blond-male images used**, for the joint plus the AB shares of the A-only, B-only and unconditional roles:
  - largest at n_high: 100 + 686 + 244 + 136 = 1,166 of the 1,187 left after the holdout ✓ (tight);
  - at q_high: 100 + 572 + 203 + 136 = 1,011 ✓;
  - at m_high: 400 + 229 + 81 + 136 = 846 ✓.

**Replicates.** R = 4 per condition (s = 1–4), so 36 models.
- A replicate is **not** a bootstrap. Bootstrapping would draw a same-size set with replacement from one fixed training set.
- Instead, replicate s draws each role afresh **without replacement** from the train-split pools, with seed s, which also seeds training.
- Each role is much smaller than its pool. For example, A-only at n_A = 4,000 is drawn from 22,880 blond women, and B-only from 66,874 non-blond men. So replicates are close to independent samples from the population. That is the variance the theory refers to, and it is closer to it than a bootstrap would be.
- The exception is the AB pool (1,187 after the holdout). Within a replicate its images are distinct across roles. Across replicates they overlap: at m = 400, about 34% of the joint images are expected to be shared between two replicates (400/1,187).

**Training.**
- Fine-tune from stage 1: 10,000 steps, batch 256, lr 1e-4 with 1k warmup, EMA 0.999.
- Every 1,000 steps, compute validation loss with the EMA weights. The validation set uses the same four roles, built from val images with the same composition rules and with the 282 tuning-reference AB images in the joint role. The loss uses fixed (x0, t) draws per image.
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
- x = (1 − t)·x0 + t·x1, with x1 the 282 tuning-reference AB images (182 val + 100 held out from train) and x0 a fixed normal draw per image (noise seed 4).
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
| mix λ, for λ ∈ {0.25, 0.5, 0.75, 1.5} | M(∅) + w·[λJ + (1 − λ)P] |
| theory constant | mix at the model's leave-one-out λ̂* |
| theory schedule | M(∅) + w·[λ̂*(t)J + (1 − λ̂*(t))P] |

8 methods. λ = 1.25 and the joint-then-product switch were dropped to keep 36 models within budget. λ = 1.5 stays as the one value past the joint.

## 7. Evaluation

**Weights.** w ∈ {1, 2, 4, 8}. Every metric is computed at every w.

**Samples.** 500 per cell on the tuning set and 1,500 on the test set. A cell is (model, method, w, noise set). All cells in a noise set start from the same x0.

| Noise set | Role | Reference images |
|---|---|---|
| tuning (seed 2) | choose λ | KID: 282 AB images (182 val + 100 held out from train); real hit rate: the 182 val images |
| test (seed 3) | report | KID: 280 AB images (180 test + 100 held out from train); real hit rate: the 180 test images |

**Metrics per cell.**
- **Hit rate:** the share of samples for which the judge gives p > 0.5 for both Blond_Hair and Male.
- **Real hit rate:** the same on the reference AB images. It is the ceiling for a faithful sampler.
- **KID (conditional):** between the samples and the reference AB images only, using Inception-v3 pool features and the polynomial kernel (`celebaflow/fid.py`). Every KID is reported with a standard error from 200 bootstrap resamples of the reference images.
- **Fidelity gap:** |hit − hit_real|.

**Best λ at matched quality.** Computed on the tuning set, per model.
- Targets are the product's KID at w = 2, 4 and 8: low, medium and high strength.
- Hit rate is interpolated linearly against log KID, walking each λ's curve in w order from w = 1. The first crossing counts.
- A λ whose curve never reaches a target is left out there, with no extrapolation, and the count is reported.
- If the product's KID is not increasing, its three values are sorted to form the targets.
- At w = 1, the best λ is the smallest fidelity gap, with KID as the tiebreak.

## 8. Pre-specified tests

These are fixed before training. λ is chosen on the tuning set. Every reported number comes from the test set.

1. **Prediction 1**, two tests, each with a one-sided permutation p (10⁴ permutations), using the best λ at the medium target:
   - **m axis:** Spearman between m and the best λ over the 12 models of m_low, center and m_high. Predicted positive.
   - **single-label axis:** Spearman between n (= n_A = n_B) and the best λ over the 12 models of n_low, center and n_high. Predicted negative.

   The same correlations are reported for λ̂*.
2. **Prediction 2.** Spearman between κ and the best λ over the 12 models of q_zero, center and q_high. Predicted negative. The same is reported for b̂² and λ̂*; b̂² is predicted to fall with κ.
3. **Prediction 3.** Per condition, the spread of the best λ over the three targets and w = 1, using hit rate and KID averaged over its 4 replicates. It is compared with the 95% range from 200 bootstrap resamples of the tuning samples. The prediction holds if at least 8 of 9 conditions are within range.
4. **Prediction 4.** Spearman between the leave-one-out λ̂* and the best λ at the medium target, over all 36 models. One-sided permutation p.
5. **Practical.** At the medium target, on the test set, the hit rate of each of these, minus the better of pure joint and pure product (chosen on the tuning set):
   - the theory constant,
   - the theory schedule,
   - the constant λ chosen on the tuning set.

   The result is the mean over the 36 models, with a sign count and a paired permutation p.

Exploratory, with no tests: the A/B imbalance conditions. If P's variance is set by its scarcer term, A_scarce and B_scarce should both sit close to n_low in best λ and λ̂*, not halfway to n_high. Whether scarce blond data or scarce male data matters more shows in σ̂_P² and in the per-term variances, reported separately.

## 9. Compute

Measured basis: a 20k-step pair fine-tune took about 1 h 05 min. A 1,000-sample evaluation cell took about 25 s.

| Stage | Jobs | GPU time |
|---|---|---|
| Count and build training sets | 1 CPU job | – |
| Training: 36 models × 10k steps, about 35 min + validation | array of 36 | about 24 h |
| Moments: 36 models × 20 t × 282 images, then plug-ins | 1 job | about 1.5 h |
| Sampling: 36 models × 8 methods × 4 w × (500 tuning + 1,500 test) | array of 36 | about 22 h |
| **Total** | | **about 47 GPU-hours** |

The number of samples per cell was cut from 1,000 + 2,000 to 500 + 1,500 to pay for the two q conditions. That raises KID noise; see section 11.

**Wall time.**
1. The 36 training jobs run at once, about 45 min.
2. The moments job runs once every replicate exists, about 1 h.
3. The 36 sampling jobs run at once, about 40 min each.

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

- **Few replicates.** R = 4 makes b̂² and λ̂* noisy. The jackknife shows how noisy. If λ̂* spans most of [0, 1], the λ̂* tests (the λ̂* parts of tests 1–2, and test 4) have little power, and that will be said.
- **q changes the meaning of the single conditions.** At κ ≠ 1, "Blond" in the model means a blond population with an unnatural share of men. That is intended, since it is how the bias is manipulated, but samples guided by single terms are not natural-marginal samples there.
- **Small references.** Even with the holdout, 282 and 280 AB images make KID noisy, and the matched-quality interpolation with it. The bootstrap standard errors show how noisy.
- **Held-out images come from train.** The 200 held-out images share the train split's collection with the training images. They are never trained on, but they are not an independent split like val and test.
- **One factor at a time.** It shows each knob's effect at the center only. Interactions between knobs, for example whether m matters more when the single-label data is scarce, are not measured.
- **Memorization at small m.** At m = 25, each joint image is seen thousands of times. Validation-loss selection guards against this only partly, since it uses one criterion for all four roles.
- **Overlap across replicates.** AB overlap at large m lowers the measured variance there, which pushes λ̂* toward the joint at m = 400.
- **The unbiased-J assumption.** Approximation error in J that P lacks would show up as bias.
