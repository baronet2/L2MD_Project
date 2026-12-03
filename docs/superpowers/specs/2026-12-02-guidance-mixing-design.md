# Mixing joint and product guidance: a bias–variance proof of concept on Blond + Male

Date: 2026-12-02 (sixth revision, after an independent design review; revision 8 on 2026-12-03 cut sampling to fit the budget and compiled the sampler, see section 10; revision 9 shortened training, see section 5). Branch: `celeba-simon`. Scope: one label pair, so the design can be iterated quickly. Budget: at most 100 GPU-hours, with parallel wall time under 24 h.

## 1. Intent

The end goal is better guided generation: higher sample quality at the guidance weights used in practice (w > 1). We want a theoretical reason for choosing a guidance rule.

**Guidance used.** Classifier-free guidance (CFG) only; no classifier enters sampling. One conditional flow model M(x, t | y) gives every term. y is one of four label states: ∅ (no label), A (Blond_Hair), B (Male), AB (both).
- **Joint term:** J = M(x, t | AB) − M(x, t | ∅).
- **Product term** (naive composition): P = [M(x, t | A) − M(x, t | ∅)] + [M(x, t | B) − M(x, t | ∅)].
- **Difference:** D = J − P.
- **Mixed guidance:** v = M(x, t | ∅) + w·[λJ + (1 − λ)P]. λ = 0 is the product, λ = 1 the joint, λ > 1 goes past the joint.

A classifier appears only in the interpretation and in evaluation:
- **Interpretation.** With x_t = (1 − t)·x0 + t·x1 (t = 1 is data), the exact CFG difference is ((1 − t)/t)·∇log p_t(c | x).
- **Evaluation.** A judge classifier scores the samples (section 4).

**The user's theory.** J and P estimate the same target g = ((1 − t)/t)·∇log p_t(A, B | x).
- J is learned from the images shown with both labels. It is assumed unbiased, but it has high variance when there are few such images.
- P is learned from many more single-label images, so it has low variance. It is biased when A and B are dependent given x_t.
- The mix trades the two off. The λ with the lowest error is λ* = Σ(σ_P² + b² − c) / Σ(σ_J² + σ_P² + b² − 2c) (section 6).
- At w = 1, the ideal velocity M(∅) + g samples p(x | A, B) exactly. So the theory's error maps directly onto how close w = 1 samples are to real blond men.

**Predictions:**
1. λ* rises with the number of joint images m and falls with the number of single-label images n_A and n_B.
2. λ* falls as P's bias shrinks. The bias is changed through κ, the true blond-male share inside the single-label sets.
3. The best λ is the same at every w.
4. λ̂*, computed from measured moments, matches the best λ. "Best" is judged in field space against a reference J, and by sample quality at w = 1.

## 2. Goals, non-goals, anti-goals

**Goals.**
- A judge that reliably detects Blond and Male, including on blond men (section 4).
- Flow models in which the number of images behind each condition, and the share of training batches each condition gets, are set exactly.
- Tests of predictions 1–4, and a report of whether a mix beats both pure guidance rules.

**Non-goals.** Other attribute pairs; MS COCO; retraining stage 1.

**Anti-goals.**
- Choosing anything on test data, or choosing λ on the samples that score it.
- Comparing methods at equal w only.
- Moment estimates that leave out data variance, or replicates that share data in a way that biases the estimates.
- Using the judge before it passes the criteria in section 4.
- Analysis edge cases decided after seeing results: the analysis code is committed and dry-run before stage-2 sampling (section 11).
- More than 100 GPU-hours or 24 h of parallel wall time.
- Computation on the login node; everything goes through `sbatch` or `srun`.

## 3. Data and splits

CelebA at 64 × 64 (`data/celeba/celeba64.npz`). Official split, which is disjoint by identity. CelebA labels as given, with **no `--clean`**.

`--clean` was Ethan's filter. It drops images where the CelebA label and the `celeba` classifier disagree on either label, and it removes 58% of the train blond-male images (1,387 down to 587). It also makes his judge circular.

| Cell | Train | Val | Test |
|---|---|---|---|
| AB: blond, male | 1,387 | 182 | 180 |
| A¬B: blond, not male | 22,880 | 2,874 | 2,480 |
| ¬AB: not blond, male | 66,874 | 8,276 | 7,535 |
| ¬A¬B | 71,629 | 8,535 | 9,767 |

Counts are from `list_attr_celeba.txt` and `list_eval_partition.txt`. Natural rates in train: P(Male | Blond) = 0.0572, P(Blond | Male) = 0.0203, P(Blond, Male) = 0.0085.

| Split | Used for |
|---|---|
| train | training every flow model and the judge |
| val | every choice: judge selection and thresholds, flow-model checkpoint selection, the moment evaluation points, tuning-noise KID and real hit rate, the choice of best λ |
| test | final numbers only |

No images are held out from train as references, because a random holdout would share identities with the training images.

## 4. Stage 0: the judge

**Problem.** On real val images, the existing judge (`celeba_aug`) calls only 29% of blond men blond (p > 0.5), against 88% of blond women. On test it also misses 21% of blond men as male. Among men, the val threshold that best separates blond from non-blond is 0.02, with balanced accuracy 0.93. So its separate per-attribute outputs push the rare combination below 0.5. (Source: a throwaway diagnostic on `celeba_aug` and `celeba`, val and test, 2026-12-02.)

**Candidates**, all trained or fitted on train and chosen on the full val split:

| # | Judge | Notes |
|---|---|---|
| 1 | `celeba_aug` with decision rules tuned on val | no training; the 4-way decision is the cell with the highest product of the two probabilities, reweighted by class priors chosen on val |
| 2 | a new 4-way Blond × Male classifier | same adapted ResNet-50 as `celeba_aug`; one softmax over the four cells; class-balanced sampling; flips and shifts; checkpoint by val balanced accuracy over the 4 cells. About 1 GPU-hour |
| 3 | an off-the-shelf image encoder with a linear probe | a pretrained CLIP image encoder (weights downloaded once, on the login node, as network I/O) on images upsampled to its input size. A logistic-regression probe over the 4 cells on train features, class-balanced, regularisation chosen on val. About 1 GPU-hour for features. A zero-shot CLIP version is also scored, at no extra cost |

**Selection.** The judge with the highest val balanced accuracy over the four cells is chosen, provided it reaches:
- recall of at least 0.80 on val blond men;
- for each of the other three cells (blond women, dark-haired men, neither), at most 10% of its val images called "blond man".

Precision on the natural mix is not used. Blond men are 0.9% of val, so 0.80 precision would need a false-"blond man" rate near 0.2%, below CelebA's own label noise. The judge scores samples generated for "blond man", where the per-cell false rates are what matter. (Revision 7: the first run had every candidate at precision 0.04–0.26.)

If none passes, we stop and report back before any flow-model training.

**Label-noise check.** A grid of val blond men the chosen judge rejects, and of val images it calls blond man against their label. If many CelebA labels look wrong, that ceiling is reported, and it is accepted rather than tuned away.

**Reported, test only:** per-cell recall and precision. Also the judge's "blond man" rate on train blond-male images next to val and test, to show how much it memorized training images.

**Hit rate** from here on: the share of samples the chosen judge assigns to the AB cell.

## 5. Flow models

### Stage 1, reused

`results/celeba/flow/uncond/ckpt.pt`, an unconditional flow-matching U-Net trained on this branch:
- same architecture code as Ethan's (his `model.py` on `origin/celeba` matches `celebaflow/unet.py` except for a loader);
- his recipe: 200k steps, batch 256, lr 2e-4 with 2k warmup, EMA 0.9999, width 128, dropout 0.1;
- train split only;
- FID 6.48 on 5,000 samples.

It is a separate run, not Ethan's checkpoint.

### Architecture

A DDPM-style U-Net (`celebaflow/unet.py`):
- base width 128, channel multipliers (1, 2, 2, 2), resolutions 64 → 32 → 16 → 8;
- 2 residual blocks per resolution, GroupNorm, SiLU, dropout 0.1;
- 4-head self-attention at 16 × 16 and in the middle block;
- sinusoidal time embedding through an MLP, 512 wide, added inside every residual block;
- output is the velocity, trained with ‖v − (x1 − x0)‖².

**Label conditioning: changed to the standard class-embedding table** (chosen by the user).
- A learned table of 4 vectors, one per label state (∅, A, B, AB), all initialized to zero. The looked-up vector is added to the time embedding.
- So at the start of fine-tuning every state equals the stage-1 model, and stage-1 weights load unchanged.
- The current code instead uses a bias-free linear map of the 2-bit label. That forces emb(AB) = emb(A) + emb(B), so the joint condition has no parameters of its own.
- Every earlier joint-vs-product result in this project used that additive embedding.

### Training sets with exact counts

Each training set is drawn from the train split. Every image keeps one fixed label state for all of training.

| Role | Label state | Images | Composition |
|---|---|---|---|
| joint | AB | m | AB images |
| A only | A | n_A | round(q_A·n_A) AB + the rest A¬B |
| B only | B | n_B | round(q_B·n_B) AB + the rest ¬AB |
| unconditional | ∅ | 16,000 | all four cells at natural train proportions |

- **Knobs.** m, n_A, n_B, and the true blond-male shares q_A and q_B.
  - The natural shares are q_A = 0.0572 and q_B = 0.0203.
  - In this proof of concept they move together: q_A = κ·0.0572 and q_B = κ·0.0203.
- **What q does.** At κ = 0 the A-only set is all blond women and the B-only set all non-blond men. The single terms then never see a blond man, and the Blond term also carries features of women that pull against the Male term. P's bias should be largest there and shrink as κ grows.
- **Fixed batch slots** (review fix). Every batch of 256 holds 64 images from each role, drawn uniformly within the role. So every condition gets the same number of training examples per role, and only the number of distinct images changes. Without this, raising n would cut the joint's share of training by up to 55%.
- Within a training set, every image is in exactly one role.

**Conditions.** One factor at a time around a center point:

| Condition | m | n_A | n_B | κ | Varies |
|---|---|---|---|---|---|
| center | 100 | 4,000 | 4,000 | 1 | – |
| m_low | 25 | 4,000 | 4,000 | 1 | m |
| m_high | 300 | 4,000 | 4,000 | 1 | m |
| n_low | 100 | 1,000 | 1,000 | 1 | single-label size |
| n_high | 100 | 12,000 | 12,000 | 1 | single-label size |
| A_scarce | 100 | 1,000 | 12,000 | 1 | A/B imbalance |
| B_scarce | 100 | 12,000 | 1,000 | 1 | A/B imbalance |
| q_zero | 100 | 4,000 | 4,000 | 0 | bias of P |
| q_high | 100 | 4,000 | 4,000 | 2.5 | bias of P |

**Replicates.** R = 4 per condition, and R = 8 at the center, which every axis shares. That makes 40 models.
- Each replicate draws every role afresh, without replacement, from the train pools, with its own seed (which also seeds training). This is a fresh draw from the population, not a bootstrap.
- **Disjoint joint sets** (review fix). The joint sets of a condition's replicates come from disjoint blond-male subsets. That lets b̂² and σ̂_J² be estimated without bias. This is why m_high is 300: 4 × 300 = 1,200 ≤ 1,387. At the center, 8 × 100 = 800 ≤ 1,387.
- The single-role and unconditional blond-male images come from outside that replicate's own joint set.
- Feasibility: the largest single-role AB need is at n_high, 686 + 244 + 136 = 1,066, and 1,387 − 100 = 1,287 remain ✓. At q_high: 572 + 203 + 136 = 911 ✓.

**Reference models** for the field check in section 6.
- 2 models at the center's single-label settings, with the largest joint set: m = 900 blond-male images, the most that fits beside the single-role needs.
- The two joint sets overlap, so the reference is the mean J of two models trained on 900 joint images each.

**Training.**
- Fine-tune from stage 1: 2,000 steps, lr 1e-4 with 200 warmup steps, EMA 0.99, fixed batch slots. (Revision 9: the first run used 10,000 steps, 1k warmup and EMA 0.999, validated every 1,000 steps. All 10 models trained before it was cancelled picked step 1000, the first validation point. After that the joint-state val loss only rose (center 0.12 to 0.21; m_low 0.13 to 0.25) while the other three states stayed flat. EMA 0.999 starts from the stage-1 copy with a zero class embedding, so the step-1000 EMA was still 37% stage-1 weights. Those models are kept in `results/celeba/mix/models_10k_cancelled/`.)
- Every 100 steps, compute the validation loss with EMA weights in eval mode.
- **The validation set is the same for every condition:**
  - joint: the 182 val AB images;
  - A only: 1,000 val blond images, at natural composition;
  - B only: 1,000 val male images, at natural composition;
  - unconditional: 2,000 val images, at natural composition.

  Val images may repeat across roles, since this set is only evaluated. Each image has a fixed (x0, t) draw.
- The checkpoint with the lowest mean of the four role losses is kept.
- **Exposure.** Each joint image is seen 64 × 10,000 / m times: 25,600 at m = 25, 6,400 at the center, 2,133 at m = 300. Memorization at small m is part of the high-variance regime the theory describes, and it is measured (section 8).

## 6. Moments and the field check

**Of what.** The guidance vectors J(x, t) and P(x, t) ∈ ℝ^(3·64·64), at a fixed input. The randomness is over training sets (replicate draws plus the training seed). These are moments of the guidance fields, not of prediction accuracy.

| Quantity | Definition, E over training sets |
|---|---|
| σ_J² | E‖J − E J‖² |
| σ_P² | E‖P − E P‖² |
| c | E⟨J − E J, P − E P⟩ |
| b | E P − E J; b² = ‖b‖² |

**Error of the mix.** If E J = g, then MSE(λ) = λ²σ_J² + (1 − λ)²(σ_P² + b²) + 2λ(1 − λ)c. Averaged over the evaluation points, it is minimized at

    λ* = Σ(σ_P² + b² − c) / Σ(σ_J² + σ_P² + b² − 2c).

At a single t, the same formula gives λ*(t).

**Evaluation points.**
- t ∈ {0.025, 0.075, …, 0.975}.
- x = (1 − t)·x0 + t·x1, with x1 the 182 val AB images and x0 fixed per image (noise seed 4).
- Every model uses EMA weights in eval mode.
- Computed one condition at a time, keeping only running sums (storing every field would take about 20 GB).

**Estimators**, per condition from its R replicates, at each (x, t). J̄ and P̄ are replicate means and D_r = J_r − P_r:
- σ̂_J² = 1/(R − 1) · Σ‖J_r − J̄‖²;
- σ̂_P² is the same for P;
- ĉ = 1/(R − 1) · Σ⟨J_r − J̄, P_r − P̄⟩;
- b̂² = 1/(R(R − 1)) · Σ_{r≠s} ⟨D_r, D_s⟩. This is unbiased because the joint sets are disjoint, but it is noisy, since J's variance passes into it.

**Plug-in λ̂*.**
- Each term is summed over all (x, t) first. b̂² is clipped at 0 only after summing.
- λ̂* is reported raw. It is clipped to [0, 1.5] only where a sampler needs it.
- λ̂*(t) uses the same sums within one t. The theory schedule interpolates it linearly.
- For each t, its share of the denominator is reported, so it is visible which noise levels drive the constant λ̂*.
- For model r, λ̂* comes from the other replicates of its condition (leave-one-out).
- Uncertainty is a jackknife over replicates.

**Field check** (review fix). Per condition, the field-space error of each mix against the reference models' mean joint field J_ref:

    MSE_field(λ) = mean over replicates and (x, t) of ‖λJ_r + (1 − λ)P_r − J_ref‖².

- λ_field is its minimizer. Because MSE_field is quadratic in λ, λ_field has a closed form.
- This tests the decomposition directly, with no sampling noise and no judge.
- Caveat: J_ref is itself an estimate. Its own error adds a constant to MSE_field but moves λ_field only through its correlation with the replicates.

**Diagnostic for the "J unbiased" assumption.**
- J's data are the same across the n, κ and A/B conditions, since m is fixed at 100. So J̄ should not differ between them beyond noise: ‖J̄_a − J̄_b‖² − (σ̂²_J,a/R_a + σ̂²_J,b/R_b) ≈ 0.
- Across the m conditions, the same statistic shows whether J's mean moves with m. A systematic move toward P at small m would mean J is biased there.

## 7. Guidance methods (base M(∅), Euler, 100 steps)

| Method | v(x, t) |
|---|---|
| product | M(∅) + w·P |
| joint | M(∅) + w·J |
| mix λ, λ ∈ {0.25, 0.5, 0.75, 1.5} | M(∅) + w·[λJ + (1 − λ)P] |
| theory constant | mix at the model's leave-one-out λ̂*, clipped to [0, 1.5] |
| theory schedule | M(∅) + w·[λ̂*(t)J + (1 − λ̂*(t))P] |

That is 8 methods. The candidate set for "best λ" is {0, 0.25, 0.5, 0.75, 1, 1.5}; the theory methods are scored separately.

## 8. Evaluation

**Weights.** w ∈ {1, 2, 4, 8}.

**Samples.** 500 per cell on the tuning noise (seed 2) and 1,000 on the test noise (seed 3). All cells in a noise set share the same x0.

| Noise set | Role | KID reference and real hit rate |
|---|---|---|
| tuning | choose λ | 182 val AB images |
| test | report | 180 test AB images |

**Metrics per cell.**
- **KID (conditional)** between the samples and the reference AB images:
  - Inception-v3 pool features, polynomial kernel;
  - the unbiased MMD² over all samples and all reference images, with no subsets (review fix: the current `fid.py` subsets to min(1000, n_gen, n_ref));
  - standard error from 200 bootstrap resamples of the reference images.
- **Hit rate:** the share the chosen judge assigns to the AB cell.
- **Real hit rate:** the same on the reference images.
- **Fidelity gap:** |hit − hit_real|.
- **Memorization:** for each sample, the Inception-feature distance to its nearest joint training image of the same model, relative to the same distance for val AB images. Reported against m.

**Best λ, primary (w = 1).** The candidate λ with the lowest KID on the tuning noise. To limit noise, a quadratic in λ is fitted to KID over the six candidates, and its minimizer is taken, clipped to [0, 1.5].

**Best λ at each w** (for prediction 3). The same rule, KID-minimizing λ from a quadratic fit, applied at w = 2 and w = 4.

**Matched-quality comparison** (secondary, for the practical question).
- Hit rate against log KID per λ, using only the rising branch: from the w with the lowest KID upward (review fix, because KID curves are U-shaped in w).
- Targets: the product's KID at w = 4 and w = 8 on its rising branch.
- A λ that never reaches a target is left out there, and the count is reported.

## 9. Pre-specified tests

These are fixed before stage-2 training. λ is chosen on the tuning noise and val references. Reported numbers come from the test noise and test references.

**Primary test (prediction 4).** Over the 9 conditions, Spearman correlation between λ̂* (from all replicates) and the primary best λ (from KID at w = 1, averaged over replicates).
- One-sided exact permutation p.
- Reported alongside: calibration, as the mean of (λ̂* − best λ), and the share of models whose best λ falls inside the jackknife interval of their λ̂*.
- The same analysis is run with λ_field in place of the best λ.

**Secondary tests**, with Holm correction across the four:
1. **Prediction 1, m axis.** Spearman between m and the primary best λ over the models of m_low, center and m_high. Predicted positive.
2. **Prediction 1, n axis.** The same over n_low, center and n_high. Predicted negative.
3. **Prediction 2.** The same over q_zero, center and q_high, against κ. Predicted negative.
4. **Prediction 3.** An equivalence test: the condition-mean best λ at w = 1, 2 and 4 has a spread (maximum minus minimum) of at most 0.25. It is tested per condition with a bootstrap over tuning samples and reference images, and passes if at least 7 of 9 conditions show the spread's upper 95% bound ≤ 0.25.

**Practical (reported, not tested).** Test-noise KID at w = 1, and matched-quality hit rate at w > 1, for:
- the theory constant,
- the theory schedule,
- the tuned constant λ,

each against the better of joint and product (chosen on tuning). Reported as means with paired bootstrap intervals.

**Exploratory.** The A/B imbalance conditions; the λ̂*(t) profiles; per-term variances of P; the "J unbiased" diagnostic; memorization against m.

## 10. Compute

Measured basis (dry run, job 25493754; `docs/superpowers/plans/2026-12-02-guidance-mixing-dryrun.md`; compile timing jobs 25536926 and 25536927, `results/celeba/mix/dryrun/compile_timing/`). Rates are ms per sample per network pass per Euler step:

| GPU | eager | `torch.compile` |
|---|---|---|
| RTX PRO 6000 Blackwell | 0.653 | 0.242 |
| B200 | 0.239 | 0.091 |

Training runs at 3.45 steps/s plus about 90 s compile on the RTX PRO 6000, so about 0.2 h per 2k-step model with 20 validations. Sampling is compiled. Jobs request any GPU type (all fit the model); the budget uses the RTX PRO 6000 rates, and untimed types such as L40S may run slower.

| Stage | Size | GPU-hours |
|---|---|---|
| Already spent | judge stage, dry run, step and compile checks | about 5 |
| Flow training | 40 replicate models + 2 reference models, 2k steps each (rev 9); the cancelled 10k run used about 4 | about 12 |
| Moments and field check | 74 model-runs × 20 t × 182 images | about 0.2 |
| Sampling | 40 models × 29 passes per step (all 8 methods) × 4 w × 1,500 samples × 100 steps × 0.242 ms | about 47 |
| KID bootstraps, memorization, plots | | about 2 |
| **Total** | | **about 66** |

**Revision 8.**
- The first estimate, with 6 w, 2,000 samples, 100 eager steps and the 40 sampled models, was about 286 GPU-h.
- The user cut w to {1, 2, 4, 8} and test samples to 1,000. All 8 methods and the 6-point λ grid stay.
- The steps were first cut to 50 as well. That failed its pre-specified check against 100 steps: on dryA_r1 at tune n = 500, KID rose by 0.003–0.006 in every cell, and 7 of 9 product/joint/mix-0.5 cells at w ∈ {1, 4, 8} fell outside 2 bootstrap SE. Hit rates were within 0.01.
- Compiling the sampler made 100 steps affordable, so the steps stay at 100.

**Wall time.**
1. 42 training jobs at once, about 1 h each.
2. Moments, under 1 h.
3. 40 sampling jobs at once, about 1.2 h each on the RTX PRO 6000, less on B200, H200 or H100.

With free GPUs that is about 4 h, so queueing is the main uncertainty. Each stage is submitted by hand after the previous one finishes.

## 11. Code (left to the builder unless stated)

| File | Purpose |
|---|---|
| `celebaflow/judge.py` | candidate judges, selection on val, the label-noise grid, test report |
| `celebaflow/count_sets.py` | role index lists for every (condition, replicate), with disjoint joint sets, plus the reference models and the validation set |
| `celebaflow/unet.py` | add the 4-state embedding table (the bias-free linear map stays available for old checkpoints) |
| `celebaflow/train_flow.py` | `--sets`: fixed labels, fixed batch slots, validation every 1k steps, keep the best EMA checkpoint |
| `celebaflow/guidance_mix.py` | the mixed velocity for a constant λ or λ(t) |
| `celebaflow/bias_variance.py` | streamed moments, leave-one-out λ̂*, jackknife, field check, the J diagnostic |
| `celebaflow/pair_mix_eval.py` | evaluation cells: full-sample KID with bootstrap SE, judge hit, memorization |
| `celebaflow/mix_plots.py` | best-λ rules, the tests, figures |

**Dry run.** `mix_plots.py` and `pair_mix_eval.py` are committed and run on two existing Ethan-config models before any stage-2 training. Those models use the old embedding and labels; they are used only to exercise the code and settle edge cases. Tests follow `tests/`.

**Seeds.** Set selection: seed = replicate id. Tuning noise 2, test noise 3, moment points 4.

## 12. Risks

- **Few replicates.** R = 4 (8 at the center) makes b̂² and λ̂* noisy. The jackknife shows how noisy. The primary test has 9 points, so its smallest possible one-sided p is about 1/9!.
- **Small references.** 182 val and 180 test images keep KID noisy. That is why the best λ comes from a quadratic fit, and why the field check, which needs no references, is reported next to it.
- **Reference J is an estimate.** J_ref comes from 2 models with 900 joint images each, not the true g.
- **J may be biased at small m.** The class table gives J its own parameters, but with 25 images J may still lean on what the network shares with the single terms. The section 6 diagnostic shows whether it does.
- **κ changes the meaning of the single conditions.** At κ ≠ 1, "Blond" in the model means a population with an unnatural share of men. That is intended.
- **One factor at a time.** Interactions between knobs are not measured.
- **The judge's ceiling.** If CelebA's blond labels on men are often wrong, no judge reaches high recall against them. Hit rate is secondary to KID for this reason.
