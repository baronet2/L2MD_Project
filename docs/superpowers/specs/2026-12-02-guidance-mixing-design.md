# Mixing joint and product guidance: a bias–variance proof of concept on Blond + Male

Date: 2026-12-02 (sixth revision, after an independent design review; revision 8 on 2026-12-03 cut sampling to fit the budget and compiled the sampler, see section 10; revision 9 shortened training; revision 10 on 2026-12-03 replaced fixed role sets with per-draw labels on composed pools, see section 5). Branch: `celeba-simon`. Scope: one label pair, so the design can be iterated quickly. Budget: at most 100 GPU-hours, with parallel wall time under 24 h.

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
2. (Dropped in revision 10 with the κ axis. P's bias now moves with the pool composition m/(m + n_A), so it is folded into prediction 1.)
3. The best λ is the same at every w.
4. λ̂*, computed from measured moments, matches the best λ. "Best" is judged in field space against a reference J, and by sample quality at w = 1.

## 2. Goals, non-goals, anti-goals

**Goals.**
- A judge that reliably detects Blond and Male, including on blond men (section 4).
- Flow models whose training pool composition (blond men, blond women, dark-haired men, neither) is set exactly, with labels revealed per draw.
- Per condition: KID, hit rate and sample grids over w × λ (the main results); tests of predictions 1, 3 and 4; a report of whether a mix beats both pure guidance rules.

**Non-goals.** Other attribute pairs; MS COCO; retraining stage 1.

**Anti-goals.**
- Choosing anything on test data, or choosing λ on the samples that score it.
- Comparing methods at equal w only.
- Moment estimates that leave out data variance, or that ignore the overlap between replicates' training data.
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

### Training pools and per-draw labels (revision 10)

Revision 10 replaces the fixed role sets. In the first runs, a fixed joint set of 100 images that filled a quarter of every batch was memorized within a few hundred steps, and choosing checkpoints by validation loss then kept an almost untrained joint embedding (the record is in section 10 and `results/celeba/mix/models_10k_cancelled/`). Labels now belong to each draw, as in Ethan's recipe, and the knob is the composition of the training pool.

**Pool.** Each model trains on a pool drawn from the train split. The pool holds m blond men (AB), n_A blond women (A¬B), n_B dark-haired men (¬AB) and 60,000 neither images (¬A¬B). Each replicate draws its four subsets without replacement within the replicate, with its own seed. Subsets of different replicates may overlap.

**Draw weights.** Images are drawn with replacement, with a per-image weight set by cell:

| Cell | Weight |
|---|---|
| AB (blond man) | 3 |
| A¬B (blond woman) | 1 |
| ¬AB (dark-haired man) | 1 |
| ¬A¬B (neither) | 0.1 |

**Labels per draw.** Each draw shows one of the four label states, drawn afresh every time:

| Cell | ∅ | A | B | AB |
|---|---|---|---|---|
| AB | 0.1 | 0.3 | 0.3 | 0.3 (p_joint) |
| A¬B | 0.1 | 0.9 | – | – |
| ¬AB | 0.1 | – | 0.9 | – |
| ¬A¬B | 1 | – | – | – |

For AB, A and B each get ½(1 − 0.1 − p_joint), with p_joint = 0.3 fixed throughout.

**What each state learns.** A state learns the distribution of images among the draws that show it:
- A and B learn the pool's p(x | blond) and p(x | male) exactly, because 3 × 0.3 = 1 × 0.9.
- AB learns the pool's p(x | blond, male).
- ∅ learns the pool's composition, except that blond men are over-represented 3× (the cost of the oversampling).
- The neither weight of 0.1 keeps ∅ from being mostly neither images. Without it, ∅ would be about 90% neither, because neither images always show ∅ while the other cells show it 10% of the time.

P's bias is set by the pool's own dependence between the labels: the male share among blond draws is m/(m + n_A). It therefore moves with m and n_A. This coupling is accepted, and the κ axis of earlier revisions is dropped.

**Conditions.** One factor at a time around the center:

| Condition | m | n_A | n_B | Varies |
|---|---|---|---|---|
| center | 500 | 10,000 | 10,000 | – |
| m_low | 250 | 10,000 | 10,000 | joint data |
| m_high | 1,000 | 10,000 | 10,000 | joint data |
| n_low | 500 | 5,000 | 5,000 | single-label data (and P's bias) |
| n_high | 500 | 20,000 | 20,000 | single-label data (and P's bias) |
| A_scarce | 500 | 5,000 | 20,000 | A/B imbalance |
| B_scarce | 500 | 20,000 | 5,000 | A/B imbalance |

Expected draws per 256-image batch, and exposure over 20k steps:

| Condition | ∅ | A | B | AB per batch | Male share among A | Views per AB / single-label / neither image |
|---|---|---|---|---|---|---|
| center | 29.6% | 34.4% | 34.4% | 4.2 | 4.8% | 559 / 186 / 19 |
| m_low | 30.2% | 34.5% | 34.5% | 2.2 | 2.4% | 574 / 191 / 19 |
| m_high | 28.6% | 34.1% | 34.1% | 7.9 | 9.1% | 530 / 177 / 18 |
| n_low | 40.9% | 28.3% | 28.3% | 6.6 | 9.1% | 878 / 293 / 29 |
| n_high | 21.4% | 38.8% | 38.8% | 2.4 | 2.4% | 323 / 108 / 11 |
| A_scarce | 26.6% | 15.2% | 56.8% | 3.5 | 9.1% | 473 / 158 / 16 |
| B_scarce | 26.6% | 56.8% | 15.2% | 3.5 | 2.4% | 473 / 158 / 16 |

Natural train rates: the male share among blonds is 5.7%. n_low has the highest exposure per blond man, so it is checked first for memorization.

**Replicates.** R = 3 per condition, so 21 replicate models. Subsets overlap across replicates. The expected overlap of two blond-man subsets is m²/1,387, which is m/N = 0.18, 0.36 and 0.72 of a subset at m = 250, 500 and 1,000. Section 6 explains why the raw moments are primary (they describe pools drawn from this train set) and reports an approximate correction as sensitivity.

**Reference models** for the field check: 2 models on the center's single-label and neither sizes, with all 1,387 blond men, and different seeds.

**Training** (Ethan's recipe, with EMA 0.99):
- Fine-tune from stage 1 for 20,000 steps at batch 256, lr 1e-4 with 2,000 warmup steps (Ethan's default), EMA 0.99.
- Take the last checkpoint.
- Validation loss per state is logged every 1,000 steps as a description of memorization only; it chooses nothing.
- The validation set is the same for every condition:
  - joint: the 182 val AB images;
  - A: 1,000 val blond images, at natural composition;
  - B: 1,000 val male images, at natural composition;
  - ∅: 2,000 val images, at natural composition.

  Each validation image has a fixed (x0, t) draw.

**Earlier training protocols (revisions 6–9, superseded).**
- Fixed role sets with 64 batch slots per role.
- Best checkpoint by mean validation loss: 10k steps with EMA 0.999 (best was always step 1000), then 2k steps with EMA 0.99 (best was always step 100).
- After that point the joint-state validation loss only rose (center 0.12 → 0.21 in 10k steps; m_low 0.13 → 0.25) while the other states stayed flat.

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
- b̂²_raw = 1/(R(R − 1)) · Σ_{r≠s} ⟨D_r, D_s⟩. This is unbiased only if replicates share no training images.

**Which variance, and overlap** (revision 10, ruling after the Task 16 review). Each replicate draws its subsets independently from the same train set. So the replicates are i.i.d. draws of the procedure "train on a random pool of this composition from this train set". For that procedure the raw estimators above are unbiased, overlap included: σ̂², ĉ and b̂²_raw are the primary estimates, and λ̂* is built from them.

Overlap matters only for a different target: variation over fresh datasets from the population of all faces. Against that target, the raw estimates understate variance and overstate b² for each cell by a share of about f = (cell count)/(train cell size). The overlap is large in several cells:

| Cell | Overlap f |
|---|---|
| neither, which feeds v_∅ and so both J and P | 0.84 |
| blond women | 0.22–0.87 |
| blond men | 0.18–0.72 |

Seed noise needs no correction. Three replicates cannot split the variance by cell, so no single correction is valid.

- A sensitivity version is reported next to the primary values, using the blond-man f in the formulas σ²/(1 − f) and b² − f·σ̂_D²/(1 − f). It is labelled approximate and is never used for a test.
- The m_high condition (f = 0.72 for blond men) is flagged in the outputs.
- This choice is also why the reference models, which share images with every replicate, are acceptable for the field check: everything is measured relative to this train set.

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
- J's data are drawn the same way across the n and A/B conditions, since m is fixed at 500. So J̄ should not differ between them beyond noise: ‖J̄_a − J̄_b‖² − (σ̂²_J,a/R_a + σ̂²_J,b/R_b) ≈ 0, using the raw σ̂² (unbiased for the finite-population target; the corrected σ̂² would bias it negatively).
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

**Main results** (revision 10, the user's priority). Per condition, a grid over w ∈ {1, 2, 4, 8} × λ ∈ {0 (product), 0.25, 0.5, 0.75, 1 (joint), 1.5}:
- test-noise KID with its bootstrap SE, and hit rate, as tables averaged over replicates (the replicate spread is shown as well);
- per-condition plots of KID and hit rate against λ, one line per w;
- sample grids for each condition and replicate: rows λ, columns w, the same 8 test-noise starting points in every cell (`pair_mix_eval --save_samples`).

**Metrics per cell.**
- **KID (conditional)** between the samples and the reference AB images:
  - Inception-v3 pool features, polynomial kernel;
  - the unbiased MMD² over all samples and all reference images, with no subsets (review fix: the current `fid.py` subsets to min(1000, n_gen, n_ref));
  - standard error from 200 bootstrap resamples of the reference images.
- **Hit rate:** the share the chosen judge assigns to the AB cell.
- **Real hit rate:** the same on the reference images.
- **Fidelity gap:** |hit − hit_real|.
- **Memorization:** for each sample, the Inception-feature distance to its nearest training blond man of the same model, relative to the same distance for val AB images. Reported against m and against exposure per blond man.

**Best λ, primary (w = 1).** The candidate λ with the lowest KID on the tuning noise. To limit noise, a quadratic in λ is fitted to KID over the six candidates, and its minimizer is taken, clipped to [0, 1.5].

**Best λ at each w** (for prediction 3). The same rule, KID-minimizing λ from a quadratic fit, applied at w = 2 and w = 4.

**Matched-quality comparison** (secondary, for the practical question).
- Hit rate against log KID per λ, using only the rising branch: from the w with the lowest KID upward (review fix, because KID curves are U-shaped in w).
- Targets: the product's KID at w = 4 and w = 8 on its rising branch.
- A λ that never reaches a target is left out there, and the count is reported.

## 9. Pre-specified tests

These are fixed before stage-2 training. λ is chosen on the tuning noise and val references. Reported numbers come from the test noise and test references.

**Primary test (prediction 4).** Over the 7 conditions, Spearman correlation between λ̂* (raw, finite-population, from all replicates) and the primary best λ (from KID at w = 1, averaged over replicates).
- One-sided exact permutation p. With 7 points the smallest possible p is 1/5,040.
- Reported alongside:
  - calibration, as the mean of (λ̂* − best λ);
  - the share of models whose best λ falls inside the jackknife interval of their λ̂*;
  - the same with the approximate overlap-corrected λ̂* (sensitivity only).
- The same analysis is run with λ_field in place of the best λ.

**Secondary tests**, with Holm correction across the three:
1. **Prediction 1, m axis.** Spearman between m and the primary best λ, over the models of m_low, center and m_high. Predicted positive.
2. **Prediction 1, n axis.** The same over n_low, center and n_high. Predicted negative.
3. **Prediction 3.** An equivalence test: the condition-mean best λ at w = 1, 2 and 4 has a spread (maximum minus minimum) of at most 0.25.
   - It is tested per condition with a bootstrap over tuning samples and reference images.
   - It passes if at least 6 of 7 conditions show the spread's upper 95% bound ≤ 0.25. Revision 10 keeps the earlier 7-of-9 share, rounded up.
   - The combined p is min(1, 2 · p_(6)), the 6th smallest per-condition p times the number of conditions allowed to fail plus one. This is the same construction as the earlier min(1, 3 · p_(7)) for 7 of 9.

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

Training runs at 3.45 steps/s plus about 90 s compile on the RTX PRO 6000, so about 1.7 h per 20k-step model (about 0.6 h on a B200). Sampling is compiled. Jobs request any GPU type (all fit the model); the budget uses the RTX PRO 6000 rates, and untimed types such as L40S may run slower.

| Stage | Size | GPU-hours |
|---|---|---|
| Already spent | judge stage, dry run, step and compile checks, the two cancelled training runs (rev 6–9) | about 10 |
| Flow training | 21 replicate models + 2 reference models, 20k steps each (rev 10) | 14–38, by GPU type |
| Moments and field check | about 40 model-runs × 20 t × 182 images | about 0.1 |
| Sampling | 21 models × 29 passes per step (all 8 methods) × 4 w × 1,500 samples × 100 steps × 0.242 ms | about 25 |
| KID bootstraps, memorization, plots | | about 2 |
| **Total** | | **about 51–75** |

**Revision 8.**
- The first estimate, with 6 w, 2,000 samples, 100 eager steps and the 40 sampled models, was about 286 GPU-h.
- The user cut w to {1, 2, 4, 8} and test samples to 1,000. All 8 methods and the 6-point λ grid stay.
- The steps were first cut to 50 as well. That failed its pre-specified check against 100 steps: on dryA_r1 at tune n = 500, KID rose by 0.003–0.006 in every cell, and 7 of 9 product/joint/mix-0.5 cells at w ∈ {1, 4, 8} fell outside 2 bootstrap SE. Hit rates were within 0.01.
- Compiling the sampler made 100 steps affordable, so the steps stay at 100.

**Wall time.**
1. 23 training jobs at once, about 0.6–1.7 h each.
2. Moments, under 1 h.
3. 21 sampling jobs at once, about 1.2 h each on the RTX PRO 6000, less on B200, H200 or H100.

With free GPUs that is about 4 h, so queueing is the main uncertainty. Each stage is submitted by hand after the previous one finishes.

## 11. Code (left to the builder unless stated)

| File | Purpose |
|---|---|
| `celebaflow/judge.py` | candidate judges, selection on val, the label-noise grid, test report |
| `celebaflow/count_sets.py` | pool index lists per cell for every (condition, replicate), drawn without replacement within a replicate; the reference pools; the validation set |
| `celebaflow/unet.py` | add the 4-state embedding table (the bias-free linear map stays available for old checkpoints) |
| `celebaflow/train_flow.py` | `--pool`: weighted draws by cell, per-draw label states, 20k steps, last checkpoint, validation loss logged only |
| `celebaflow/guidance_mix.py` | the mixed velocity for a constant λ or λ(t) |
| `celebaflow/bias_variance.py` | streamed moments, overlap correction, leave-one-out λ̂*, jackknife, field check, the J diagnostic |
| `celebaflow/pair_mix_eval.py` | evaluation cells: full-sample KID with bootstrap SE, judge hit, memorization |
| `celebaflow/mix_plots.py` | best-λ rules, the tests, the w × λ KID and hit tables and plots, the sample grids |

**Dry run.** `mix_plots.py` and `pair_mix_eval.py` are committed and run on two existing Ethan-config models before any stage-2 training. Those models use the old embedding and labels; they are used only to exercise the code and settle edge cases. Tests follow `tests/`.

**Seeds.** Set selection: seed = replicate id. Tuning noise 2, test noise 3, moment points 4.

## 12. Risks

- **Few replicates.** R = 3 makes b̂² and λ̂* noisy, and the leave-one-out λ̂* rests on 2 models. The jackknife shows how noisy. The primary test has 7 points, so its smallest possible one-sided p is 1/7! = 1/5,040.
- **Small references.** 182 val and 180 test images keep KID noisy. That is why the best λ comes from a quadratic fit, and why the field check, which needs no references, is reported next to it.
- **Reference J is an estimate.** J_ref comes from 2 models trained on all 1,387 blond men, not the true g. They share images with every replicate, which makes λ_field somewhat optimistic.
- **Finite-population target.** Variances and λ̂* describe training on random pools of this train set, not on fresh datasets from all faces. Against the larger target they understate variance, most where a cell is mostly used (neither f = 0.84; m_high blond men f = 0.72). An approximate correction is reported as sensitivity only.
- **Base bias.** ∅ sees blond men at 3× their pool share, so v_∅ is slightly biased toward blond men in every condition alike.
- **J may be biased at small m.** The class table gives J its own parameters, but at m = 250 J may still lean on what the network shares with the single terms. The section 6 diagnostic shows whether it does.
- **One factor at a time.** Interactions between knobs are not measured.
- **The judge's ceiling.** If CelebA's blond labels on men are often wrong, no judge reaches high recall against them. Hit rate is secondary to KID for this reason.
