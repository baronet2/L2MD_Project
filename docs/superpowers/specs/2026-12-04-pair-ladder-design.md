# Guidance mixing across attribute pairs: design

Date: 2026-12-04. Follows `2026-12-02-guidance-mixing-design.md` (revision 10), whose training recipe, pools, estimators and sampler this reuses unchanged unless stated.

## Why

In the Blond × Male study, λ̂* came out at 0.968–0.983 in all 7 conditions. The product's squared bias (summed b² about 23k–44k) swamped every variance term (about 1k). Varying the pool sizes (m, n) moved the variance but not the bias, so the predicted λ never moved. Every preregistered test was null for that reason, not because of a measured miss.

The bias comes from how far the two attributes are from independent. For Blond × Male, log p(A,B) − log p(A) − log p(B) = −1.99 on the training labels. To test whether λ̂* tracks the best λ, we need conditions whose λ* is spread over [0, 1]. The direct way to get that is to vary the attribute pair, from near-independent (small bias, so λ* is low and the product should win) to strongly dependent (λ* ≈ 1).

The user also wants a finer λ grid at inference, because the first study's best λ fell between grid points at w = 1 and at the grid edge (1.5) at w = 8.

## Goals

- Six attribute pairs whose label log-lifts span 0 to 2 in magnitude. For each, λ̂* comes from the same estimator, and the best λ from a finer grid.
- The main deliverables, as before, per pair: KID and hit rate over a (w, λ) grid, and sample grids.
- A test of whether λ̂* orders the pairs the way their best λ does.

## Non-goals

- No new pool-size axes (m, n) within a pair. The first study showed they don't move λ*.
- No change to the training recipe, the per-draw label scheme, or the estimators.
- No reference models (all-AB pools) for the new pairs. They served the J diagnostic, which is secondary and costs 2 models per pair.

## Anti-goals

- Pairs the judge can't score reliably. A pair whose judge misses the gate below is reported as excluded, not analysed with a bad judge.
- Confounding the pair with pool size. Every pair uses the same pool sizes, so differences between pairs come from the attributes alone.
- **Touching the first study's outputs (the user's instruction, 2026-12-04).**
  - Nothing may write to, move or delete anything under `results/celeba/mix/` or `figures/celeba/mix/`. That includes the retrained Blond × Male models, which go under `results/celeba/mix_pairs/blond_male/`.
  - Every new script defaults to the `mix_pairs` trees. Where a shared module has a default pointing at `mix/`, the new jobs pass the `mix_pairs` path explicitly.
  - A test asserts that the pair pipeline's default paths contain `mix_pairs`.
  - Which figures to draw from the first study's results is for the user to say later.

## The pairs

All counts are from the training split (`results/celeba/independence/label_table.csv.gz`, k = 2). A and B are ordered as listed.

| pair (A × B) | log-lift of AB | AB | A¬B | ¬AB |
|---|---|---|---|---|
| Black_Hair × Smiling | −0.001 | 18,643 | 20,263 | 59,437 |
| Bangs × Smiling | +0.123 | 13,386 | 11,299 | 64,694 |
| Bangs × Blond_Hair | +0.435 | 5,684 | 19,001 | 18,583 |
| Bangs × Male | −0.581 | 5,788 | 18,897 | 62,473 |
| Male × Wavy_Hair | −0.803 | 9,762 | 58,499 | 42,220 |
| Blond_Hair × Male | −1.993 | 1,387 | 22,880 | 66,874 |

How they were chosen: from pairs where every cell can fill the center pool (AB ≥ 1,500, A¬B and ¬AB ≥ 10,000), keep attributes visible at 64 px. That drops Big_Nose, Oval_Face, Attractive, Arched_Eyebrows and the like. Then pick one pair per lift band.

Smiling × Wearing_Hat (−0.35) and Eyeglasses × Male (+0.64) were the first candidates. They are dropped because one single-label cell is below 10,000 (5,325 and 2,155).

The label lift is a proxy. The bias that matters is in the velocity field, and pixels can couple attributes the labels don't (bangs and blond hair share the hair region). λ̂* is measured, not assumed from the lift.

Blond_Hair × Male is retrained alongside the other pairs, not reused, because the "neither" size changes (next section).

## Training (6 pairs × 5 replicates = 30 models)

**Pool size, the user's decision (2026-12-04).** "Neither" is 50,000 for every pair. Male × Wavy_Hair's neither cell holds only 52,289 training images, and pools must be identical across pairs. Blond × Male is therefore retrained at 50k rather than reusing the first study's 60k models.

**Replicates, the user's decision.** 5 per pair, up from 3, to tighten the best-λ estimates.

Every other setting is identical to revision 10:
- center pool sizes: m = 500 AB, n_A = n_B = 10,000, 50,000 neither;
- draw weights AB 3, single-label 1, neither 0.1;
- per-draw states AB (0.1, 0.3, 0.3, 0.3), A¬B (0.1, 0.9, 0, 0), ¬AB (0.1, 0, 0.9, 0), neither (1, 0, 0, 0);
- 20k steps, batch 256, lr 1e-4, warmup 2000, EMA 0.99, `last.pt`, 4-state zero-init class table, fine-tuned from the stage-1 unconditional checkpoint.

Pools are drawn without replacement within a replicate. Seeds are 1000·(pair position) + rep, with positions after the 7 existing conditions.

## Judge, per pair

A 4-way CLIP ViT-B-16 linear probe, trained on the cached CLIP features with the same code and selection as `clip_probe`. Gate: AB recall ≥ 0.80 and balanced accuracy ≥ 0.80 on val. Lowered from 0.85 by the user's decision (2026-12-04) after black_smile (0.814 / 0.822) and male_wavy (0.804 / 0.838) missed 0.85 and no spare passed; 0.80 matches the first study's AB-recall rule. The judge enters only the hit rate, not the KID-based tests. Blond × Male's probe scores 0.95 and 0.92. A pair that fails is excluded, and the exclusion is reported. The judge's AB rate on the training AB images is also reported (it was missing in the first study).

## Moments

`bias_variance` runs per pair on its 5 models: raw finite-population λ̂* as primary, leave-one-out per model, jackknife SE and λ̂*(t). λ_field needs the reference models, which this study does not train (non-goals), so it is null here. The moments are evaluated on the pair's validation AB images, capped at 1,000 (a seeded draw) so that every pair costs the same; λ̂* is a ratio of sums, so the image count cancels. Moments run as soon as a pair's 5 models finish, before sampling, so λ̂* is known before any sampling GPU-hours are spent.

## Sampling

- w ∈ {1, 2, 4, 8}; 100 Euler steps; compiled; n_tune 500, n_test 1,000; `--save_samples 8`.
- **λ grid (finer):** {0, 0.125, 0.25, …, 1.5} (13 values) ∪ {1.75, 2.0}, giving 15 constant λ plus theory_const and theory_sched, 17 methods in all. The first study had 8. The grid reaches 2.0 because the best λ at w = 8 was at the old edge.
- One array task per (model, w): 30 models × 4 = 120 tasks. Each costs about half of a whole model's sampling in the first study, so it stays under the 3 h limit on the slowest GPU (about 2.5 h for a whole model there before).

## Analysis

- **Best λ per (pair, w):** minimise the replicate-mean tuning-noise KID. Fit a quadratic through the grid minimum and its two neighbours on each side. If the minimum is at a grid edge, report it as "≤ 0" or "≥ 2" and don't fit.
- **Primary test:** Spearman ρ between λ̂* and the best λ at w = 1 across the 6 pairs, one-sided exact p (6! = 720 orderings, smallest p = 1/720).
  - w = 1 is primary because it involves the least extrapolation and is where the first study put its primary.
  - Calibration (mean λ̂* − best λ) is reported alongside.
- **Secondary:** the same ρ at w = 2, 4 and 8, with Holm over the three. The first study found the best λ rising with w (about 0.75, 1 and ≥ 1.5 at w = 1, 2, 8), so w-specific results are expected to differ.
- **Comparisons within each model:** best constant λ vs joint, and vs product, counted over each pair's 5 models, as the analysis review recommended.
- **Figures:**
  - KID vs λ and hit vs λ per pair (curves for each w);
  - sample grids per model, with rows a subset of λ (0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2) so the grid stays legible;
  - best λ vs λ̂* across pairs, one panel per w;
  - λ̂*(t) profiles per pair.

## Compute

Estimates are scaled from measured rates in the first study: training 52.4 GPU-h / 23 models = 2.3 per model, sampling 29.0 / 21 = 1.4 per model at 8 methods.

| stage | GPU-h |
|---|---|
| training, 30 models | ≈ 69 |
| sampling, 30 models at 17/8 × 1.4 | ≈ 89 |
| judges, moments, plots | ≈ 3 |
| **total** | **≈ 161** |

The user raised the total compute limit to 300 GPU-h (2026-12-04). Adding the first study's 81.6 GPU-h brings the running total to about 243 GPU-h.

## Wall time: results within one day (the user's requirement)

These figures are measured in the first study, from submission to the last task finishing.

| array | tasks | wall time |
|---|---|---|
| training | 23 × 20k steps | 6.3 h |
| sampling | 21 models | 3.5 h |

Planned budget for this study:

| step | estimate |
|---|---|
| code changes and tests | ≈ 3 h |
| judges | ≈ 1 h |
| training, 30 tasks | ≈ 7–8 h |
| moments | ≈ 0.5 h |
| sampling, 120 tasks | ≈ 6 h |
| analysis | ≈ 1 h |
| **total** | **≈ 19 h** |

How the plan keeps to that budget:
- Training jobs request 4 h instead of 3 h. An L40S needs about 3.2 h for 20k steps, and a timeout plus resume costs about 2 h of wall time.
- Sampling for each pair starts as soon as that pair's moments exist, without waiting for the other pairs.
- The one-task timing dry run is submitted alongside the training array, not before it.
- If the queue is slow enough to break the day, the cut is the replicate count for sampling (5 → 3 per pair). The λ grid is never the cut.

## Code changes

- Make the attribute pair a parameter (pair name → two attribute columns) in `count_sets`, `judge` (clip probe only), `bias_variance`, `pair_mix_eval` and `mix_plots`.
- Today these hard-code Blond × Male: `judge.py:21-22`, `count_sets.py:30,46`, `bias_variance.py:156`, `mix_plots.py:514`.
- Outputs go under `results/celeba/mix_pairs/<pair>/` and `figures/celeba/mix_pairs/`. The existing `results/celeba/mix/` tree is left as is.
- The λ grid becomes a list in one place, shared by `pair_mix_eval` and `mix_plots`.
- The first study's review fixes (bootstrap-KID duplicate bias, `rising_branch`) are already committed (8b02a9c).

## Order of work

1. Code changes and tests.
2. Judges for the 5 new pairs. Drop any pair that fails the gate.
3. Pools, then training (15 tasks).
4. Moments per pair as each completes. Check that the λ̂* values are spread out before spending sampling GPU-hours.
5. Sampling (72 tasks), then the analysis.

**Stop point after step 4:** if λ̂* is still ≥ 0.9 for every pair, report back before sampling. In that case the label lift isn't reaching the velocity-field bias, and sampling would buy only descriptive grids.

## Calls made after the builder check

These are my calls. The user can override any of them.

- **Judges come first, spares included.** Probes are trained for the 5 new pairs and for one spare per lift band before any pool is drawn. A pair that fails the gate is replaced by its band's spare. If no spare passes, the study goes ahead with fewer pairs and says so (with 5 pairs the smallest p is 1/120).
- **Budget and resources.** Covered by the 300 GPU-h limit. Account torch_pr_352_courant, any GPU type, no partition or constraint. The full 17-method grid is used.
- **Step-4 stop rule.** Stop and report only if every pair has λ̂* ≥ 0.9. Otherwise sample all pairs: the KID, hit-rate and sample grids are deliverables in their own right, whatever the test shows.
- **Overlap differs by pair.** m = 500 is 36% of the Blond × Male AB cell but 3–9% of the new pairs' AB cells, so replicate overlap differs. The raw λ̂* stays primary, as in revision 10. The overlap-corrected `_sens` λ̂* is reported for every pair, with f = m / N_AB(pair) (the per-pair AB count replaces `N_BLOND_MEN` at `bias_variance.py:156`). If the two orderings across pairs disagree, the write-up says so.
- **Edge (censored) best λ.** A best λ at a grid edge enters the rank test at the edge value (0 or 2), tied with any other edge values. The exact permutation p handles the ties.
- **Decision rule.** The primary test is one-sided (ρ > 0) at α = 0.05. The secondary tests use Holm at the same α.
- **Timing.** The first study's 1.4 GPU-h per model covered all 4 w values with 8 methods. One (model, w) task at 17 methods is therefore about 17 / (8 · 4) ≈ 0.53 of that. A one-task dry run measures it before the array is submitted.
- **Fixes and the Blond × Male baseline.** The review fixes (bootstrap KID, `rising_branch`) are committed before this work starts. Blond × Male is re-analysed from scratch on the new grid with the fixed code. Its numbers from the first study are not mixed into the new tables.

## Left to the builder

- File layout inside the new results tree.
- How the per-(model, w) eval outputs are merged.
- Test details.
