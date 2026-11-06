# Step 3: Product vs Joint Guidance in Flow Matching (CelebA) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** For a fixed set of CelebA attribute groups, generate images with the product (naive CFG composition of single-attribute guidance) and with the joint (conditioning on the whole group), under three training designs that differ in how often the joint condition is seen, and report hit rate and KID over guidance weights w = 1…20.

**Architecture:** One unconditional stage-1 flow model (the shared starting point). Conditional models fine-tuned from it under three exposure designs (a) natural, (b) balanced, (c) separate models. A sampler builds product and joint velocity fields for any group, and an evaluation script scores every (design, method, group, w) cell on a fixed noise set with the t = 1 attribute classifier (hit rate) and KID against real images of the group. Figures show full hit-rate-vs-KID curves, w-vs-KID and w-vs-hit-rate, with no single best w.

**Tech Stack:** Python 3.12, PyTorch, the existing `celebaflow` package (UNet, Euler sampler, KID, classifiers); Slurm via `slurm/run.sh`.

**Spec:** Decisions from conversation, 2026-11-05/06, recorded in the Design section below. Steps 1–2 (`docs/superpowers/plans/2026-11-05-celeba-label-independence.md`) supply the group choice and the classifier judge.

## Design

**Question (user's):** with data, model and training held fixed, how does guided flow matching with the product p(x)·Πₐ p(a|x) compare with the joint p(x)·p(S|x)?

**Labels.** A condition is a set of literals, an attribute with a value (e.g. `Smiling=1, Wearing_Necktie=0`). Each attribute gets two inputs, (known, value): present → (1, 1), absent → (1, 0), unknown → (0, 0). The label vector y has 80 entries; all zeros is unconditional. This extends Ethan's multi-hot y (present only) so groups can include absent attributes. The UNet's label embedding stays a zero-initialised linear map added to the time embedding, so the stage-1 checkpoint loads unchanged.

**Methods for a group S = {a₁…a_k} at weight w.**
- product: v = v_u + Σᵢ w·(v(aᵢ) − v_u), each v(aᵢ) conditioned on one literal (others unknown).
- joint: v = v_u + w·(v(S) − v_u), conditioned on all k literals.
- single: v_u + w·(v(aᵢ) − v_u), each literal alone (for the sample grids).

At w = 1 the product targets p(x)·Πᵢ p(aᵢ|x) and the joint targets p(x|S); for w > 1 both are tilted.

**Three exposure designs (user: try all three).**
- **(a) natural:** one conditional model. Each training example reveals a random set of m literals of its own labels, m uniform on {1, 2, 3, 4}, attributes chosen uniformly. The joint condition of a given size-k group is therefore seen far less often than each of its single literals. This is part of what "joint" costs in practice.
- **(b) balanced:** one conditional model, same images, but the revealed set is drawn so that each evaluated group's full attribute subset is revealed as often as each of its single attributes. Half the examples reveal one of the evaluated subsets (uniformly), half reveal one single attribute from their union (uniformly). The image distribution is unchanged; only which labels are shown changes. This differs from Ethan's `_bal`, which reweighted images and so changed the target.
- **(c) separate models:** for each evaluated attribute subset T, a joint model J_T conditioned only on T's literals (or unknown). For each attribute a in their union, a single model P_a conditioned only on a (or unknown). Every model gets the same number of fine-tuning steps from the stage-1 checkpoint, so each condition gets equal training. Product: v_u + Σᵢ w·(P_aᵢ(aᵢ) − P_aᵢ(∅)); joint: v_u + w·(J_T(S) − J_T(∅)), each difference taken within one model. v_u is the stage-1 model in (c), and the conditional model's own unconditional output in (a) and (b).
- In every design exactly 10% of examples are fully unconditional (CFG dropout), so the unconditional field gets the same training in (a), (b) and each (c) model. That is why (a) draws m from {1,…,4}, not {0,…,4}.
- (c) is still classifier-free guidance: each model learns a conditional and an unconditional field (from the dropout), and guidance uses their difference within one model.
- In (c) the product combines k + 1 separately trained networks (the k single-attribute models and the base v_u), while the joint combines 2. Their unconditional fields won't agree exactly, and that mismatch is a cost specific to (c). Two additions measure it (user, 2026-11-06):
  - **diagnostic:** along the w = 1 trajectories, ‖P_a(∅) − v_u‖ for each single model and ‖J_T(∅) − v_u‖, relative to the size of the guidance terms ‖P_a(a) − P_a(∅)‖ and ‖J_T(S) − J_T(∅)‖;
  - **symmetric-base variant (c-sym):** v_u = mean of the unconditional outputs of the models used by that method (P_aᵢ(∅) for the product, J_T(∅) for the joint), instead of the stage-1 model. It is evaluated on the full w grid like the other designs.

**Groups.** About 12 groups, at least 3 of each size 2/3/4, picked after steps 1–2 by a fixed rule (Task 2): ≥1,000 train images and ≥300 val+test images per group; half strongly dependent (top step-1 |log lift| and step-2 gap above the control), half near-independent (|log lift| < 0.1, gap within the control). The rule and the list are committed before any generation.

**Evaluation.** For each design × method × group × w ∈ {1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20}: 2,000 samples from one fixed noise set (the same x₀ for every cell), 100 Euler steps.
- **hit rate:** fraction of samples on which the t = 1 classifier puts p > 0.5 on every literal of S (`celeba` run, or `celeba_aug` if its calibration is better; decided before Task 6, recorded in the ledger).
- **KID** of the samples against all real val+test images of the group, using `fid.kid` (unbiased at small sample sizes), plus **FID** for groups with ≥2,000 real images.
- **velocity-field difference:** along the product's trajectories at w = 1, ‖v_product − v_joint‖ / ‖v_joint − v_u‖ at each Euler t, compared with step 2's classifier-based estimate.

**Reporting (user's rule): no single best w.**
- hit rate vs KID as a full curve per method (points labelled by w), one panel per group and design;
- w vs KID and w vs hit rate per method;
- sample grids per group, same noise in each column, with rows: real images of the group, each single attribute alone, product, joint, at w ∈ {1, 3, 8}.

**Non-goals:** COCO; other architectures; changing the step-2 classifiers.

**Calls made by Claude (check these):** reveal-set size m ≤ 4 in (a); the 50/50 mix in (b); 12 groups; 2,000 samples per cell; w grid as listed; 30k fine-tuning steps for (a)/(b) and 10k for each (c) model (equalised per condition, see Task 4); hit-rate threshold 0.5 on every literal.

**Reduced-scale run (user, 2026-11-06: "something that takes 4 GPU hours max").** The full grid measured at about 310 L40S GPU-hours (generation runs at about 770 image-forward-passes/s on an L40S; batching a model's terms into one pass gave no speed-up). The 4 GPU-hour budget covers all remaining step-3 compute (training and evaluation), on B200/H200:
- **Groups:** 3 rows of `groups.csv` → `groups_small.csv`: `Gray_Hair=1|Receding_Hairline=1` (dependent, k = 2), `Pointy_Nose=1|Smiling=1` (independent, k = 2, the control), `Attractive=0|Big_Lips=0|Wearing_Necktie=1|Young=0` (dependent, k = 4). They were picked by hand from the rule's list, choosing the largest val+test reference sets.
- **Training:** (a) and (b) 10k steps each; 11 design-(c) models (3 joint, 8 single) at 2k steps each.
- **Exposure per condition, in examples** (batch 256, 90% conditional):
  - (b): about 384k per evaluated subset and 144k per single attribute;
  - (c): about 461k per model condition;
  - (a): almost no exact reveals of a subset.
  - Correction to Task 4: the full plan's claim that (c) and (b) single-attribute exposure are about equal was wrong. (b) gave about 680 steps' worth per single attribute, against 9k for (c).
- **Evaluation:** measured throughput is about 4,000 image-forward-passes/s on a B200 eager (job `speed_eager`) and about 6,300/s compiled on an H200 after compiling (`speed_compiled`). With about 2 h of training, evaluation uses 500 samples per cell, w ∈ {1, 2, 4, 8, 12, 20}, 100 Euler steps, `--compile`, and grids at w ∈ {1, 4, 8}. That is about 2.5e7 passes, 1.1–1.75 GPU-hours, run as 4 jobs (natural, balanced, separate, separate_sym). The values used are recorded in each `args_*.json`.
- **Stage-1 FID:** 5k samples at 100k and 200k steps only.

## Open questions for the user (block Task 1)

1. **Stage-1 checkpoint:** ask Ethan for his 200k-step unconditional `runs/celeba/uncond/ckpt.pt`, or retrain? Retraining measured at 0.18 s/step without `--compile` (smoke job 22036821), about 10 h on one GPU.
2. **Judge:** `celeba` or `celeba_aug` t = 1 classifier. Proposed: pick after both finish, by validation balanced accuracy and calibration.

## Global Constraints

- Same as the steps 1–2 plan: every computation is a Slurm job via `slurm/run.sh`; plan jobs are covered by the user's blanket permission; any GPU type except A100 when GPU memory > 40 GB is needed; MaxRSS × 1.25 from a measured run.
- One fixed noise set per evaluation (seed 0), shared by every design, method, group and w.
- Every result directory gets `env.txt` from `slurm/capture_env.sh`; every JSON records seed and args.
- Results under `results/celeba/step3/`, small summaries and figures under `figures/celeba/step3/`.

## Review Focus

1. **Literal encoding.** absent (1, 0) vs unknown (0, 0) must be distinct everywhere: training masks, `make_y`, the sampler. Test round-trips for all three states.
2. **Product built within one model per difference.** In design (c) each v(aᵢ) − v_u must use the same P_aᵢ for both terms. Test with stub models.
3. **Exposure counts.** The logged per-condition counts in (b) must show equal joint and single exposure for the evaluated groups. Test the sampler's frequencies.
4. **Same noise across all cells.** Test that two calls with the same seed give identical x₀.
5. **Real-image reference set for KID** uses only val+test images of the group, never training images.

---

### Task 1: Stage-1 unconditional model

- [ ] Obtain Ethan's checkpoint (if the user chooses that), copy to `results/celeba/flow/uncond/ckpt.pt`, and check FID@10k with `celebaflow.fid` (a GPU job). Otherwise train: `train_flow --out results/celeba/flow/uncond --compile --snapshot_every 25000` (200k steps, ~10 h, resumable), then FID on every snapshot and `fid --report`.
- [ ] Commit `figures/celeba/step3/stage1/loss_fid.png` and the FID numbers.

### Task 2: Group selection (`celebaflow/step3_groups.py`)

**Interfaces:** `select_groups(label_table, by_group_real, by_group_ci, counts_valtest, n_per_k=4, seed=0) -> pd.DataFrame` (columns `name, k, subset, cell, kind` with kind ∈ {dependent, independent}); CLI writes `figures/celeba/step3/groups.csv`.

- [ ] Tests: on a synthetic table, the rule returns n_per_k per size, half of each kind, all meeting the count thresholds; deterministic for a fixed seed.
- [ ] Implement, run (CPU job), commit `groups.csv`.

### Task 3: Literal labels and exposure samplers (`celebaflow/conditions.py`)

**Interfaces:**
- `make_y(literals: dict[int, bool], n_attr=40) -> Tensor (80,)`, using the (known, value) encoding.
- `reveal_natural(attrs (B,40) bool, max_m=4, gen) -> Tensor (B,80)`, design (a), m uniform on {1..max_m}.
- `reveal_balanced(attrs, subsets: list[tuple], gen) -> Tensor (B,80)`, design (b): half one evaluated subset, half one single attribute from their union.
- `reveal_fixed(attrs, attr_ids: tuple, gen) -> Tensor (B,80)`, design (c): always these attributes (with CFG dropout applied by the caller).

- [ ] Tests: encoding round trip for present/absent/unknown; `reveal_natural` reveals 1–4 literals with true values; after CFG dropout every design is unconditional on 10% ± 0.5% of 100k draws; `reveal_balanced` frequencies within 2% of the target over 100k draws; `reveal_fixed` reveals exactly its attributes.
- [ ] Implement; commit.

### Task 4: Conditional training for the three designs (`celebaflow/train_flow.py`)

**Interfaces:** `train_flow --design {natural,balanced,separate} --groups figures/celeba/step3/groups.csv [--attrs i,j,...] --init results/celeba/flow/uncond/ckpt.pt --out ...`; label dim 80; existing EMA, warmup, checkpointing and resume unchanged. `--design separate --attrs` trains one J_T or P_a model.

**Training budget:** (a) and (b) 30k steps each. (c) 10k steps per model. A (c) model sees its one condition on 90% of examples, about 9k steps' worth; a single literal in (b) gets about the same exposure. Tell the user the per-condition exposure numbers from the logs.

- [ ] Tests: a 2-step CPU run of each design on a tiny fake dataset writes a checkpoint with `args.design`; the label dim is 80; init from an n_labels=0 checkpoint works.
- [ ] Smoke (GPU): 200 steps per design, recording s/step, memory, and utilisation. (c) packs several models per GPU in one process as in `classifier.py` if a single model leaves the GPU underused.
- [ ] Full runs (GPU): (a), (b), and all (c) models. Then commit code and the labels-summary JSONs.

### Task 5: Sampler for product / joint / single (`celebaflow/step3_sample.py`)

**Interfaces:** `velocity(design, models, group, method, w, base="stage1") -> vfn` covering designs (a), (b), (c) and methods product/joint/single; for (c), `base="stage1"` or `base="own"` (c-sym: mean of the unconditional outputs of the models that method uses); `fixed_noise(n, seed=0) -> Tensor`.

- [ ] Tests (stub models returning known constant fields): product = v_u + Σ w(v_i − v_u) with each difference inside one model in (c); joint and single likewise; w = 0 gives v_u; identical noise for identical seeds. For c-sym: the base equals the mean of the stub models' unconditional fields.
- [ ] Implement; commit.

### Task 6: Evaluation (`celebaflow/step3_eval.py`)

**Interfaces:** `evaluate_cell(...) -> dict(hit_rate, kid, fid|None, n_samples)`; CLI loops over designs × methods × groups × w and writes `results/celeba/step3/cells.csv` plus 64-image grids per (design, group, w ∈ {1,3,8}); `velocity_gap(...)` for the w=1 trajectory comparison → `velocity_gap.csv`. `uncond_mismatch(...)` for (c) → `uncond_mismatch.csv`: per group, t and model, ‖P_a(∅) − v_u‖ and ‖J_T(∅) − v_u‖ relative to the guidance-term norms along the w = 1 trajectories. c-sym is evaluated as a fourth design on the full grid.

- [ ] Tests: hit rate on stub classifier probabilities; real-image reference set = val+test images having S; the CSV has one row per cell.
- [ ] Smoke: one group × one design × w ∈ {1, 20}, 200 samples, to time generation and size the full job.
- [ ] Full evaluation (GPU; designs and groups split across jobs or packed per GPU).

### Task 7: Figures (`celebaflow/step3_plots.py`) and write-up

| File | Shows |
|---|---|
| `fig1_hit_vs_kid.png` | per group and design: hit rate vs KID, product and joint curves, points labelled by w |
| `fig2_w_vs_kid.png` | w vs KID, product and joint, per group and design |
| `fig3_w_vs_hit.png` | w vs hit rate, product and joint, per group and design |
| `fig4_grids/<design>_<group>.png` | sample grids: real / each single attribute / product / joint at w ∈ {1, 3, 8}, same noise per column |
| `fig5_velocity_gap.png` | ‖v_product − v_joint‖ / ‖v_joint − v_u‖ vs t at w = 1, with step 2's classifier estimate overlaid |
| `fig7_uncond_mismatch.png` | design (c): unconditional-field mismatch between models vs t, relative to the guidance terms; and c vs c-sym hit-rate-vs-KID curves |
| `fig6_design_summary.png` | per group, how the product-joint difference changes from (a) to (b) to (c) at matched w |

- [ ] Load the `dataviz` skill; tests that each function writes a PNG from a small synthetic table; generate; print every plotted number; README section; `reviewing-work`.
