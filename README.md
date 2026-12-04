# flowtoy: naive multi-label CFG composition in 2D

Data: three Gaussian blobs (σ=0.1). `A only` at (1,1), `B only` at (1,-1), `A & B` at (-1,0),
so p(x|A) = 0.8·(1,1) + 0.2·(-1,0) and p(x|B) = 0.8·(1,-1) + 0.2·(-1,0). Multi-label points
reveal both labels with prob 0.1, otherwise one at random. CFG masking drops each label with prob
0.3 and all labels with prob 0.1. That leaves 37% of training points fully unconditional, and 4.4%
of A&B points (0.5% of all data) trained with y={A,B}. Noise is N(0, I). Time convention: t=0
noise, t=1 data.

```
python -m flowtoy.train --device cpu      # ~4 min, 30k steps (cpu beat mps for this MLP) -> runs/model.pt
python -m flowtoy.experiments             # figures/fig1-4 + figures/results.json
python -m flowtoy.fig_overview            # figures/fig5_overview.png
```

`runs/model.pt` (the trained checkpoint used for all figures) and `runs/train.log` are committed,
so the figures can be regenerated without retraining.

Files in `flowtoy/`: `data.py` (mixture, label observation), `analytic.py` (exact GMM
velocities/densities), `model.py` (MLP v(x,t,y), y multi-hot, 0 = unknown), `train.py`,
`sample.py` (Euler, composition), `experiments.py` (figs 1–4), `fig_overview.py` (fig 5).

## Results (p_ab = 0.2, 4000 samples, 200 Euler steps)

| method | on A&B | off-support |
|---|---|---|
| oracle naive A+B, w=1 / 2 / 4 | 47% / 62% / 80% | 53% / 38% / 20% |
| network naive A+B, w=1 / 2 / 4 | 25% / 24% / 26% | 75% / 76% / 74% |
| oracle true p(x\|A,B) | 100% | 0% |
| network direct y={A,B} | 100% | 0% |

- The composed **target** is correct here (A ⊥ B | x): at t=1 the composed log-density is +1.7 at
  (-1,0) vs -66 at (1,±1). The failure is in **transport**. The summed fields at intermediate t
  define a different path (fig2 row 1 vs row 4), with a spurious basin at (1,0).
- Off-support samples collapse onto a **phantom mode at (1,0)**. Near y=0 the unconditional field
  cancels the pull toward the nearest blob, leaving the opposite class's pull to squeeze particles
  onto y=0. (1,0) is a true local max of the composed density, ~e⁻⁴⁹ below the correct mode. Which
  basin a particle ends in is decided by its starting x₀ (fig3, fig5).
- Larger w and a larger shared mass reduce, but do not remove, the failure (fig4).
- Network CFG A gives 89/11 rather than 80/20. Training on "observed A, B unknown" learns
  p(x | A observed alone), which under-weights multi-label points. This is a label-missingness
  bias separate from composition.
- Direct joint conditioning works perfectly even though only 0.5% of training points are shown
  y={A,B}, so in this toy, composition is only needed when the A∧B combination is never jointly
  labeled.

## Figures

- `fig1_samples.png`: final samples for every method, oracle vs network
- `fig2_marginals_over_time.png`: composed density vs naive-sampler particles vs true t-marginal
- `fig3_trajectories.png`: trajectories and composed velocity field
- `fig4_sweep_p_ab.png`: fraction on A&B vs shared-blob mass, for w = 1, 2, 4
- `fig5_overview.png`: setup (noise, data, labels shown to the model) + marginals over time

# celebaflow: product vs joint guidance on CelebA

Question: for guided flow matching, how does the product p(x)·Πₐ p(a|x) (naive CFG composition) compare with
the joint p(x)·p(S|x) (conditioning on the whole attribute group S), with data, model and training held fixed?
`docs/naive_composition_proof.pdf` shows naive composition can miss even a correct target: what decides it is
whether the labels are independent given the *noisy* image x_t at every t. Steps 1–2 measure that on CelebA.

Data: raw CelebA in `/scratch/sl11412/datasets/CelebA/`; `data/` and `results/` are symlinks to
`/scratch/sl11412/projects/L2MD_Project/`. Environment: `environment.yml` in a Singularity overlay
(`slurm/make_overlay.sh`); every command runs as a Slurm job through `slurm/run.sh`.

Files in `celebaflow/`:

| module | what |
|---|---|
| `preprocess.py` | raw zip -> `data/celeba/celeba64.npz` (64×64, attributes, splits) |
| `data.py` | loader, stage-2 label pairs, label observation, `cell_index` |
| `independence.py` | step 1 (label table) and step 2 (per-t classifiers): joint vs product |
| `classifier.py` | one ResNet-50 per noise level t, single + joint outputs; t=1 is the attribute judge |
| `independence_plots.py` | figures for steps 1–2 |
| `unet.py`, `train_flow.py`, `sample.py` | flow-matching UNet, training (stage 1 unconditional, stage 2 labels), sampling |
| `fid.py` | FID, KID, stage-1 report |
| `composition.py` | naive vs direct composition experiments on a stage-2 model |

Commands (`J="--account=torch_pr_352_courant --output=results/slurm-%x-%j.log"`, GPU jobs add
`--gres=gpu:1 --constraint="b200|h200|h100|l40s|rtx6000"` in place of `<gpu>`):

```
sbatch $J --cpus-per-task=2 --mem=16G --time=02:00:00 slurm/run.sh python -u -m celebaflow.preprocess
sbatch $J --cpus-per-task=2 --mem=16G --time=01:00:00 slurm/run.sh bash slurm/jobs/step1.sh
sbatch $J <gpu> --cpus-per-task=8 --mem=46G --time=03:00:00 slurm/run.sh bash slurm/jobs/classifiers.sh celeba
sbatch $J <gpu> --cpus-per-task=8 --mem=46G --time=02:00:00 slurm/run.sh bash slurm/jobs/after_classifiers.sh
sbatch $J <gpu> --cpus-per-task=8 --mem=46G --time=04:00:00 slurm/run.sh bash slurm/jobs/control.sh
sbatch $J --cpus-per-task=2 --mem=16G --time=01:00:00 slurm/run.sh python -u -m celebaflow.independence_plots
```

Tests: `srun --account=torch_pr_352_courant --cpus-per-task=2 --mem=8G --time=00:20:00 slurm/run.sh python -m pytest -q tests/`

## Results: steps 1–2

Numbers below are copied from `figures/celeba/independence/step1_summary.json` and `step2_<run>.json`.

**Step 1: labels are dependent across faces (train split, 162,770 images, groups with ≥ 100 images).**
Lift = log P(S) − Σₐ log P(a) from label counts.

| group size k | groups | median \|lift\| | 90th pct \|lift\| | \|lift\| > 2 SE | \|lift\| > log 2 |
|---|---|---|---|---|---|
| 2 | 3,067 | 0.07 | 0.65 | 89% | 9% |
| 3 | 72,819 | 0.21 | 1.14 | 94% | 20% |
| 4 | 1,184,659 | 0.35 | 1.41 | 95% | 29% |

**Step 2: does the joint classifier output predict the true label cell better than the product of single
outputs?** Per attribute subset, Δ = mean over test images of log p(S|x_t) − Σₐ log p(a|x_t), at the true cell;
"joint better" = bootstrap 95% CI of Δ above 0 (no multiple-testing correction). `celeba_aug` is trained on the
real labels; `ci_aug` (control) on labels resampled independently per attribute from the t = 1 classifier, so
they are independent given the clean image by construction. t = 0 is noise, t = 1 the clean image.

| k | t | subsets | joint better, real | joint better, control | product better, real | product better, control | median Δ, real | median Δ, control |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.2 | 780 | 80% | 77% | 0.1% | 0.3% | 0.0021 | 0.0018 |
| 2 | 1.0 | 780 | 13% | 2% | 71% | 80% | −0.0014 | −0.0012 |
| 3 | 0.2 | 1000 | 97% | 96% | 0% | 0% | 0.0092 | 0.0079 |
| 3 | 1.0 | 1000 | 19% | 0.6% | 53% | 79% | −0.0013 | −0.0019 |
| 4 | 0.2 | 1000 | 99.8% | 99.8% | 0% | 0% | 0.021 | 0.017 |
| 4 | 1.0 | 1000 | 27% | 0.4% | 35% | 85% | −0.0004 | −0.0030 |

Reading: at high noise (t = 0.2) the joint output wins on almost every subset, and the control wins as often,
so most of this dependence is the kind noise creates: labels independent given the clean face are still dependent
given x_t. The measures that are not saturated are 15–25% higher with real labels (median Δ above), so not all of
it. On clean images the joint wins on 13–27% of subsets with real labels against 0.4–2% for the control. This
does not yet show dependence given the clean face. A joint head can win where the single heads' errors are
correlated, which is dependence given the network's features rather than given x. One concern was checked and
does not hold up (`figures/celeba/independence/control_check.json`, 19,867 images per split). The control's
labels came from the non-augmented t = 1 classifier, which could have fit train better than test. But its
accuracy against CelebA labels is 0.922 on train vs 0.905 and 0.902 on val and test, and its mean entropy is
0.176 vs 0.178 and 0.179. The sampled labels keep 97% of the real labels' mean |correlation| on train and 96–97%
on val and test. So the control's train and test labels match closely. "Product better" at t = 1
mostly measures the joint head's extra estimation error (2^k − 1 outputs per subset), not independence. All
comparisons are one classifier seed per run; the bootstrap CIs cover test-image sampling only. The average gains
are small (median Δ ≤ 0.02); `aug/fig18` relates the per-group gap to the count lift and `aug/fig15`–`fig17`
show per-image log-probs and guidance gradients.

**Step 3 pilot** (`figures/celeba/step3/`, 500 samples per cell, one seed, 3 groups; hit-rate SE ≈ 0.02):
balanced design, compared at matching KID (from `results/celeba/step3/eval/balanced/cells.csv`):
- Gray_Hair+Receding_Hairline: joint 0.78 vs product 0.69 at w = 8, where both have KID 0.019.
- The 4-attribute group: joint w = 12 (hit 0.83, KID 0.029) beats product w = 20 (hit 0.79, KID 0.037).
  At equal w = 20 the joint has the higher hit rate (0.86 vs 0.79) and the higher KID (0.041 vs 0.037).
- The independent pair Pointy_Nose+Smiling: joint − product is between −0.006 and +0.014 across the six w,
  and 0.672 vs 0.672 in the switch run (1,000 samples).

The w values above were picked after seeing the results, so the 12-group run uses new noise and a summary fixed
in advance (below). The natural design shows gaps ≤ 0.03, but it almost never trains the joint condition
(`results/celeba/step3/natural/labels_summary.json`: the exact Gray_Hair+Receding_Hairline reveal is 0.02% of
examples, the 4-attribute one 0%). So its gaps test whether the label encoding composes, not whether dependence
matters. The separate design is undertrained (hit rate ≤ 0.12 on the dependent groups) and favours the joint
even on the independent pair, so it does not isolate dependence.

Design (c) is dropped from further runs. Its product sums k + 1 separately trained networks while its joint uses
2, so the unconditional fields don't match (`fig7_uncond_mismatch.png`). That mismatch can favour one method
whatever the labels' dependence: in the pilot it favoured the joint even on the independent pair. Its pilot
results stay in `figures/celeba/step3/` as the record.

**Step 3 on all 12 groups** (`figures/celeba/step3/groups.csv`: 6 dependent, 6 independent, k = 2–4).
The natural model from the pilot, and a balanced model trained on all 12 subsets (30k steps), each evaluated with
1,000 samples per cell from noise seed 1 (the pilot used seed 0), w ∈ {1, 2, 4, 8, 12, 20}. Judge outputs are
saved per sample (`eval/<design>/probs/`), along with the judge's hit rate on the real reference images. The
summary is fixed before the results:
- per group: joint − product hit rate at matched KID, averaged over the KID range both methods reach with
  w ≥ 2 (`step3_full_plots.matched_kid_gap`);
- across groups, per design: mean of that gap for dependent minus independent groups, with an exact
  permutation p-value over the 924 ways to split 12 groups 6/6 (`kind_contrast`).
Equal-w gaps are reported as secondary. Groups share attributes, so they are not independent units.

Results (`figures/celeba/step3_full/`, tables printed by `python -m celebaflow.step3_full_plots`):
- Pre-specified test, null in both designs: dependent − independent mean matched-KID gap −0.030 (balanced,
  p = 0.52) and +0.005 (natural, p = 0.79) (`matched_kid_gap.csv`). The summary was committed before the eval ran.
  It has a flaw: the uniform KID grid is dominated by the w = 12 → 20 segment where hit rate collapses, so
  Arched_Eyebrows=0+Bags_Under_Eyes=1+Chubby=1 gets −0.005 although the joint is ahead at every w from 2 to 12.
- Exploratory, found after seeing the results (`equal_w_gap.csv`: mean joint − product hit rate over
  w = 2, 4, 8, 12). In the balanced design the sign follows the sign of the label log-lift in all 6 dependent
  groups and at all 4 w (24/24): +0.055 to +0.085 for log-lift +1.0 to +1.8, −0.029 to −0.111 for log-lift
  −0.7 to −1.1. Independent groups: −0.031 to +0.017. The natural design points the same way but weaker
  (+0.010 to +0.031 and −0.042 to +0.002); two of its dependent groups stay at hit rate ≤ 0.11. With 3 positive
  and 3 negative groups, a perfect sign match has chance 1/20. A new, pre-specified test is needed.
- Guidance fields (`velocity_summary.csv`, joint, w = 1): for t < 0.5, ‖J − P‖ / ‖J‖ is 0.59 for dependent vs
  0.35 for independent groups (balanced; natural 0.85 vs 0.56). The excess comes from the three negative-lift
  groups (0.56–0.87), whose single terms point partly against each other (mean single-term cosine −0.57 to −0.09).
  The positive-lift groups (0.31–0.54) sit in the independent range. For t ≥ 0.5 the ratio is near 1 for every
  kind (means 0.92–1.22, groups 0.42–2.12). Network error per condition could explain that floor; a second
  training seed would measure it.
- Caveats: one trained model per design; dependent groups are rarer (median ~4.9k vs ~23.5k train images) and
  the judge detects them less often on real images (mean hit_real 0.46 vs 0.68); hit rates at w ≥ 8 exceed
  hit_real, so "hit" measures what the judge detects, not the true conditional.

**Rerun of Ethan's composition experiment.** The first rerun (`figures/celeba/ethan_repro/`) used equal batch
fractions and fixed observed labels. That was a mistake: Ethan's arguments are recorded in his `results.json`
(`group_frac 0.15,0.3,0.3,0.25`, `--resample_obs`). With fixed observed labels only 73 of 587 Blond+Male training
images ever showed both labels. The rerun with his arguments and training seeds 0–2 is in
`figures/celeba/ethan_cfg/`. Besides his measures (KID against all clean A&B images, training images
included; judged by the classifier that filtered them), it records KID against val+test A&B images and the
`celeba_aug` judge. His runs also record `keep_joint: 1.0`, an option neither branch's code has.

Results over the three seeds (`figures/celeba/ethan_cfg/seeds.csv`; joint − product hit rate, mean of seeds, at
w = 1 / 2 / 4, Ethan's judge). Every sign holds on all three seeds except Glasses+Female pj 0.1 at w = 4:
- Blond+Male pj 0.1: +0.046 / +0.118 / +0.124; pj 0.3: +0.106 / +0.161 / +0.155.
- Glasses+Female pj 0.1: −0.096 / −0.054 / +0.004 (the wrong-config rerun had +0.007 at w = 1); pj 0.3:
  +0.049 / +0.028 / +0.015.
- KID: differences are small, and for Blond+Male their sign depends on the reference (joint lower on 3/3 seeds
  at w = 2 by Ethan's KID, on 0/3 at w = 1–2 by held-out KID). The exception is Glasses+Female pj 0.3 at w ≥ 2:
  joint KID higher by 0.015–0.023 per seed (Ethan's KID) and 0.020–0.026 (held-out).
- Ethan's judge scores real A&B images at 1.0 (it chose them), so his hit rate is partly circular. The second
  judge calls 0.26 of held-out real blond men "Blond & Male"; joint samples reach 0.53–0.89.

# Mixing joint and product guidance (Blond + Male)

Question: for the same trained model, is guidance M(∅) + w·[λJ + (1 − λ)P] with some 0 < λ < 1 better than the
joint J (λ = 1) or the product P (λ = 0), and can λ be predicted from the variance and bias of J and P across
training sets? J is the guidance from the joint label (blond and male), P the sum of the two single-label
guidances. The design, with the predictions fixed before training, is
`docs/superpowers/specs/2026-12-02-guidance-mixing-design.md` (revision 10). All files named below are in
`figures/celeba/mix/` unless a path is given.

**Result in one paragraph.** The preregistered tests do not support the prediction that λ̂\* tracks the best λ:
all are null. The descriptive grid shows these patterns (3 replicate models per condition; all numbers in this
paragraph are condition-level counts from `kid_hit_grid.csv` or per-model counts from
`results/celeba/mix/eval/<model>/cells.csv`):
- The product has the highest KID in 26 of 28 condition × w cells. The exceptions are n_low at w = 1 (mix 1.5,
  3.23 × 10⁻³, is worse than the product, 3.01 × 10⁻³) and B_scarce at w = 4 (the product, 13.96 × 10⁻³,
  beats the joint, 15.46, and mixes 0.5, 0.75 and 1.5; only mix 0.25, 12.82, is lower). In B_scarce at w = 4 the
  product beats the joint in all 3 replicates.
- The best λ rises with w. The lowest-KID λ per condition is 0.75 at w = 1 (6 of 7 conditions; m_low: the
  joint), 1 at w = 2 (the joint in 4 of 7 conditions) and 1.5 at w = 8 (6 of 7; A_scarce: the joint). Per model
  on test noise the minimum is at 0.75 for 15 of 21 models at w = 1, at the joint for 10 of 21 at w = 2, and
  at 1.5 for 13 of 21 at w = 8. This is the clearest descriptive finding. The theory (spec §6) has no w
  dependence, so it cannot produce it.
- Only w = 1 shows an interior mix. At w = 8, λ = 1.5 is an extrapolation past the joint, and it is the edge of
  the candidate grid, so the optimum there is at 1.5 or higher and is not bracketed; it is not evidence for a
  mix of J and P.
- At w = 1, mix 0.75 has lower test KID than the joint in 17 of 21 models (mean difference −0.12 × 10⁻³, SD of
  the differences 0.16 × 10⁻³; about 5% of KID), and in 17 of 21 on tuning noise (a different noise seed and
  different references; mean −0.20 × 10⁻³). The pre-specified tuned-constant comparison below has an interval
  excluding 0. Caveats: λ = 0.75 was named after viewing the grid, and all 21 models share the same 180 test
  references. The gain is small and consistent, not large.
- At w = 8, mix 1.5 has lower test KID than the joint in 15 of 21 models (14 of 21 on tune; mean difference
  −2.2 × 10⁻³, SD 3.8 × 10⁻³), so it is less uniform than the condition counts suggest.

## Setup

- 7 conditions, 3 replicate models each (21 models). Each model trains 20,000 steps from the stage-1 model; the
  last checkpoint is used, EMA 0.99. A pool of m blond men, n_A blond women, n_B dark-haired men and 60,000
  neither images is drawn from the train split per replicate, and each draw shows a freshly sampled label state
  (spec §5; the pool files are in `results/celeba/mix/sets/`; `sets_summary.csv` is from the superseded
  fixed-role design and does not describe them). Conditions: center (m = 500, n_A = n_B = 10,000), m_low (250), m_high (1,000),
  n_low (5,000 each), n_high (20,000 each), A_scarce (n_A = 5,000, n_B = 20,000), B_scarce (the reverse).
- Methods: product, joint, mix at λ ∈ {0.25, 0.5, 0.75, 1.5}, and two theory methods that use each model's
  leave-one-out λ̂\* (constant, and a schedule in t). w ∈ {1, 2, 4, 8}. λ is chosen on tuning noise (500 samples
  per cell, 182 val blond-male references); everything reported below is from test noise (1,000 samples per
  cell, 180 test blond-male references).
- KID is the unbiased MMD² with Inception features against the reference images, with no subsetting. Hit rate
  is the share of samples the judge calls blond male. Lower KID is better. Each cell's KID has a bootstrap SE
  from resampling the 180 test references (`kid_se_mean` in `kid_hit_grid.csv`): 1.09 × 10⁻³ for the center
  product and 0.90 × 10⁻³ for the center joint at w = 1, median 0.95 × 10⁻³ over test w = 1 cells. Every model
  and λ shares the same references, so most of this SE cancels in comparisons between λ of the same model; it
  limits absolute KID statements. These SEs in `cells.csv` were computed before the bootstrap fix described in
  the Limits section and were not recomputed (that needs a GPU re-evaluation of all 21 models).
- Compute (`gpu_hours.csv`): 81.6 GPU-hours (24 training jobs 52.4 h, 21 sampling and evaluation jobs 29.0 h,
  moments and plots 0.1 h), including one training job that hit its time limit and was resumed. Earlier
  training attempts that were cancelled (`results/celeba/mix/models_10k_cancelled/`, `models_2k_cancelled/`;
  fixed role sets and best-validation-loss checkpoints, spec §5) are not in this number.

## Judge

The old judge (`celeba_aug`) called only 29% of val blond men blond, so a new judge was selected on val from
four candidates (`results/celeba/judges/selection.json`). The rule: highest 4-cell balanced accuracy, subject to
recall ≥ 0.80 on blond men and ≤ 10% of each other cell called blond man.

| candidate | val balanced acc | val blond-man recall | val false blond-man rate, max over other cells | passes |
|---|---|---|---|---|
| CLIP image encoder + linear probe (**selected**) | 0.923 | 0.951 | 0.073 | yes |
| `celeba_aug` with val-tuned prior rule | 0.919 | 0.907 | 0.061 | yes |
| 4-way ResNet-50 | 0.878 | 0.791 | 0.046 | no (recall) |
| CLIP zero-shot | 0.738 | 0.808 | 0.434 | no (false rate) |

On the test split the selected judge has balanced accuracy 0.895 and blond-man recall 0.833; its false
blond-man rates are 0.0025 (neither), 0.0093 (blond women) and 0.080 (dark-haired men). The test recall is the
real-image hit rate used as the reference below (0.833; 0.951 on val). The two best candidates differ by 0.005
balanced accuracy on val. Figures of the val blond men it rejects and of the val images it calls blond man
against their label: `judge_rejected_val_ab.png`, `judge_false_ab_val.png`. I did not review these for label
noise here. The judge's blond-man rate on train blond men (spec §4) was not computed. Precision on the natural
mix is low (test 0.188) because blond men are rare; the spec does not use it. Hit rates at w ≥ 4 below exceed 0.833 (up to 0.999), so hit rate measures what the judge detects, not
fidelity to real blond men.

## Main result: KID and hit rate by λ and w

`kid_hit_grid.csv` has all 7 conditions (mean over 3 models, with the replicate SD, `kid_sd`, and
`hit_sd`). Center, KID × 10⁻³ ± replicate SD, then hit rate:

| method (λ) | w = 1 | w = 2 | w = 4 | w = 8 |
|---|---|---|---|---|
| product (0) | 4.17 ± 0.59, 0.762 | 7.48 ± 1.44, 0.925 | 19.79 ± 2.78, 0.885 | 38.85 ± 1.06, 0.760 |
| mix 0.25 | 2.87 ± 0.40, 0.747 | 4.87 ± 1.16, 0.942 | 12.47 ± 2.32, 0.959 | 28.65 ± 3.19, 0.924 |
| mix 0.5 | 2.31 ± 0.37, 0.748 | 4.15 ± 0.83, 0.933 | **11.45** ± 1.73, 0.982 | 26.94 ± 4.44, 0.983 |
| mix 0.75 | **2.05** ± 0.38, 0.748 | 3.97 ± 0.41, 0.937 | 12.27 ± 1.54, 0.978 | 26.34 ± 4.33, 0.994 |
| joint (1) | 2.18 ± 0.43, 0.753 | **3.67** ± 0.17, 0.944 | 11.99 ± 0.97, 0.979 | 24.44 ± 3.57, 0.996 |
| mix 1.5 | 3.11 ± 0.67, 0.773 | 4.10 ± 0.55, 0.958 | 11.84 ± 1.35, 0.991 | **20.94** ± 0.66, 0.999 |
| theory constant (0.968) | 2.16 ± 0.43, 0.751 | 3.70 ± 0.24, 0.943 | 12.01 ± 1.04, 0.979 | 24.67 ± 3.47, 0.996 |
| theory schedule | 2.17 ± 0.43, 0.750 | 3.63 ± 0.18, 0.945 | 11.76 ± 1.00, 0.979 | 24.19 ± 3.33, 0.996 |

(Bold marks the lowest KID among the six fixed-λ rows in each column. At w = 4 the schedule row, 11.76, is
lower than all but mix 0.5.)

Across all seven conditions (lowest-KID λ among the six fixed values, from `kid_hit_grid.csv`):
- The product has the highest KID in 26 of 28 condition × w cells (and is never the lowest); the two
  exceptions are named at the top. Per model, it is the highest of the six fixed λ in 72 of 84 model × w cells
  on test (68 of 84 on tune).
- At w = 1, λ = 0.75 is lowest in 6 of 7 conditions (m_low: the joint). In the center the gap between 0.75
  and the joint is 0.13 × 10⁻³, smaller than the between-model SDs of KID level (0.38 and 0.43 × 10⁻³,
  `kid_sd`), but those SDs are the wrong yardstick for it: models differ in level, and the comparison within a
  model (17 of 21, above) removes that.
- At w = 8, λ = 1.5 is lowest in 6 of 7 conditions (A_scarce: the joint; on tune the exception is B_scarce,
  λ = 0.5). At w = 4 the lowest λ is spread over 0.25–1.5 with no consistent winner. At w = 2 the lowest is
  the joint in 4 of 7 conditions on test (5 of 7 on tune) and in 10 of 21 models (13 of 21 on tune); mix 0.75 is
  worse than the joint in 16 of 21 models on test (19 of 21 on tune).
- The theory constant and the theory schedule are within about 0.3 × 10⁻³ of the joint in the center at every
  w. The theory-constant row is labelled by the mean of the three center models' own leave-one-out λ̂\*
  (0.985, 0.961, 0.958); in the center it is nearly the joint.
- In the center, hit rate for every λ > 0 is ≥ 0.959 at w = 4 and ≥ 0.924 at w = 8; the product's falls at
  w = 8 (0.760, SD 0.086).

Figures: `kid_vs_lambda_<condition>.png` and `hit_vs_lambda_<condition>.png` (condition ∈ center, m_low,
m_high, n_low, n_high, A_scarce, B_scarce, one line per w), `kid_vs_lambda_w1.png`, and sample grids
`samples_<condition>_r<replicate>.png` (rows λ, columns w, the same 8 starting noises in every cell).

## Predicted versus best λ (primary test)

λ̂\* is the plug-in minimizer of the mean squared error of the mix, from the replicate variances of J and P,
their covariance, and the squared bias of P relative to J (spec §6). Raw finite-population moments are
primary; an approximate overlap-corrected version is reported as sensitivity only (`_sens` columns in
`moments_summary.csv`) and is not used in any test. m_high carries the `high_overlap` flag (blond-man overlap
0.72). Best λ is the minimizer of a quadratic fitted to tuning-noise KID at w = 1 (`best_lambda_by_condition.csv`).

| condition | λ̂\* (jackknife SE) | λ̂\*, overlap-corrected | λ_field | best λ, w = 1 |
|---|---|---|---|---|
| center | 0.968 (0.017) | 0.950 | 0.918 | 0.780 |
| m_low | 0.974 (0.006) | 0.968 | 1.016 | 0.889 |
| m_high | 0.982 (0.001) | 0.935 | 0.957 | 0.776 |
| n_low | 0.976 (0.006) | 0.962 | 1.031 | 0.613 |
| n_high | 0.974 (0.006) | 0.959 | 0.902 | 0.893 |
| A_scarce | 0.983 (0.008) | 0.974 | 1.012 | 0.896 |
| B_scarce | 0.983 (0.009) | 0.973 | 0.933 | 0.684 |

λ̂\* is 0.968–0.983 in every condition. The summed squared bias of P (`b2_sum`, 23,011–44,339) is larger than
the variance sums of J and P (`var_J_sum`, `var_P_sum`, 6,732–16,336), and bias is what λ̂\* mostly reflects
here. With so little variation in the predictor, a rank correlation has nothing to work with.

- **Primary test** (7 conditions, one-sided exact permutation, `tests.json`): Spearman ρ = 0.00, p = 0.518.
  Calibration, the mean of (λ̂\* − best λ), is 0.187. None of the 21 models has its best λ inside the
  jackknife interval of its λ̂\* (`jackknife_share` 0.0).
- **Field check** (λ_field in place of the best λ; no sampling noise or judge): ρ = 0.214, p = 0.331;
  mean (λ̂\* − λ_field) = 0.010. So the decomposition is closer to the field-space optimum on average, but the
  ranking is again uninformative; λ_field itself ranges 0.90–1.03 and is estimated against two reference models.
- **Models**: the best λ per model ranges 0.546 (n_low_r2) to 1.077 (A_scarce_r2) (`best_lambda_by_model.csv`),
  so the spread across replicates in one condition is as large as across conditions.

## Secondary tests (Holm-adjusted)

| test | statistic | p | p_holm |
|---|---|---|---|
| m axis: Spearman(m, best λ) over 9 models, predicted positive | ρ = −0.42 | 0.891 | 1.0 |
| n axis: Spearman(n, best λ) over 9 models, predicted negative | ρ = +0.84 | 0.998 | 1.0 |
| equivalence of best λ across w ∈ {1, 2, 4} (spread ≤ 0.25) | 0 of 7 conditions pass, 6 needed | 1.0 | 1.0 |

Both correlations have the sign opposite to the prediction. In the equivalence test the per-condition p ranges
from 0.075 (A_scarce) to 0.995 (B_scarce) (`equivalence_by_condition.csv`); the best λ is not shown to be
stable across w; the grid above shows the best λ drifting upward with w. Each p belongs to the best λ of the
pooled features of that condition's 3 models, not the mean of per-model KIDs used in the best-λ table. The
prediction that λ
rises with m and falls with n is not supported. Evidence is insufficient to say whether it is wrong or whether
this design cannot detect it: with m changing the pool's own label dependence (the male share among blond
draws is m/(m + n_A)), P's bias moves with m and n_A as well (spec §5).

## Practical gains

Each method against the better of joint and product (chosen on tuning), 21 models, paired bootstrap 95%
interval of the mean difference (`practical_by_model.csv`, `tests.json`). A negative KID difference is better.

| method | KID at w = 1, difference | hit rate at the product's w = 4 KID, difference (n models) |
|---|---|---|
| theory constant | −0.24 × 10⁻⁴ [−0.31, −0.17 × 10⁻⁴] | −0.0004 [−0.0008, −0.00003] (16) |
| theory schedule | −0.11 × 10⁻⁴ [−0.26 × 10⁻⁴, +0.04 × 10⁻⁴] | +0.0004 [−0.00004, +0.0009] (16) |
| tuned constant λ | −1.30 × 10⁻⁴ [−1.80, −0.79 × 10⁻⁴] | −0.0043 [−0.0079, −0.0013] (16) |

The tuned constant gives a KID gain of 0.00013 at w = 1, about 6% of the center's KID of 0.0022; the theory
constant's gain is about 1%. Hit rates here are all near 1, so the hit-rate differences are negligible. At the
product's w = 8 KID target, only 1 model (theory methods) or 0 (tuned) reach it, so no interval is meaningful.
These are descriptive. The tuned-constant interval excludes 0; its λ is chosen on tuning noise and evaluated on
test noise, but 3 replicates per condition and one training seed each leave the model-to-model spread
unexplained.

## J diagnostic

If J's training data are drawn the same way, ‖J̄_a − J̄_b‖² minus the replicate-noise term should be near 0
across the n and A/B conditions, and its movement across m shows whether J is biased at small m (spec §6).
`jdiag_vs_center` in `moments_summary.csv`: m_low 895, m_high 966, n_low 4,171, n_high 3,043, A_scarce 3,276,
B_scarce 5,133, against `var_J_sum` of 6,732–12,923 per condition. The n and A/B values are not near 0.
Those are the conditions where J's joint data are drawn the same way, so the mean of J appears to differ between
them, but the models also differ in the single-label and unconditional data. I did not test this, and the table
has no uncertainty interval from 3 replicates. The "J is unbiased" assumption is neither supported nor refuted.

## Memorization

Per cell, the median over samples of the nearest-neighbour Inception-feature distance to the model's training blond
men, divided by the median of the same distance for val blond-male images (`nn_ratio` in
`results/celeba/mix/eval/<model>/cells.csv`; test noise only; one ratio per cell; there is no committed summary
table or script, so I averaged the column by condition; the 96 cells of a condition share starting noises across
methods and w, so they are not independent). A ratio near 1 means
samples are no closer to the training blond men than held-out blond men are. Condition means over 96
model × method × w cells each: 0.954 (n_low), 0.960 (center), 0.965 (m_high), 0.971 (B_scarce), 0.972
(m_low), 0.982 (A_scarce), 0.988 (n_high); individual cells range 0.874–1.067. The ratio is lowest for n_low,
which has the highest exposure per blond man (878 views, spec §5), and highest for n_high (323), in the
direction memorization would give, but the means all sit within 0.05 of 1 and I did not test the trend. The
logged joint-state validation loss stayed flat at 0.121 through training (controller's progress note,
`.superpowers/sdd/2026-12-02-guidance-mixing/progress.md`). Nothing here suggests copying of training images;
the check is a feature-space distance and would miss copies that Inception features do not separate.

## Exclusions

- Tests (`n_excluded` in `tests.json`): primary 0, primary_field 0, secondary m 0, secondary n 0.
- Missing data (`missing` in `tests.json`): no condition without complete models or moments, no model
  without all candidate λ, no model without theory cells, no skipped equivalence conditions.
- Practical comparisons: models that never reach the product's matched-KID target are left out of the hit-rate
  rows: 5 of 21 at w = 4 for each method, and 20 of 21 (theory) or 21 of 21 (tuned) at w = 8. The missing
  piece is the baseline (joint or product): in those 5 models (A_scarce_r2, A_scarce_r3, m_low_r2, n_high_r1,
  n_high_r3) the baseline never gets as bad as the product's w = 4 KID, so its matched hit rate is NaN and the row
  is dropped for all three methods. These are the models where guidance away from the product works best, so
  the hit-rate rows are not a random subset (`practical_by_model.csv`). The KID rows
  at w = 1 use all 21.
- One of the 24 training jobs timed out and was resumed from its last checkpoint to 20,000 steps
  (`gpu_hours.csv`); the model is included.

## Limits

- 3 replicates per condition, one training seed each; the jackknife SEs of λ̂\* come from 3 models.
- λ̂\* is dominated by one term, so these tests could not separate the variance-based prediction from a
  constant near 1. The data neither support nor rule out the bias-variance account.
- The conditions change several things together (pool composition changes the label dependence P is biased by).
- The practical intervals resample the 21 models only. All models share the 180 test references and the starting
  noises; pairing within a model removes most of that, but the intervals (the theory constant's especially,
  since its λ is nearly 1) are somewhat too narrow, and test features were not stored to check.
- The equivalence bootstrap originally counted duplicated resampled rows as distinct pairs, which biased each
  resampled KID upward. After the fix (commit 8b02a9c) the per-condition p moved for center (0.64 to 0.645) and
  m_high (0.98 to 0.985); no pass/fail and no other reported number changed.
- The n-axis correlation (ρ = +0.84) is strongly opposite to the prediction, not flat; whether the design can
  test the prediction is separate (see above).
- The tuned λ and the best λ use tuning noise; all reported values use test noise, but the same 21 models
  throughout.
- Environment: numpy 2.5.4, scipy 1.18.1, pandas 3.1.1, torch 2.15.0+cu132; permutation seed 0 (10,000
  permutations), bootstrap seed 0 (200 resamples; 2,000 for the practical intervals); tuning noise seed 2,
  test noise seed 3; analysis code commit 3c9c406 plus the bootstrap fix, which is commit 8b02a9c (`tests.json` records 3c9c406).
