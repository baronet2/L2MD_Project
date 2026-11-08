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
