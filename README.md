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
