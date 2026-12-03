# Guidance Mixing (Blond + Male) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Test whether mixing joint and product classifier-free guidance, v = M(∅) + w·[λJ + (1 − λ)P], follows a bias–variance rule, using flow models trained on exactly controlled Blond/Male training sets.

**Architecture:**
1. **Stage 0** selects a reliable Blond × Male judge.
2. **Stage 1** builds exact-count training sets and fine-tunes 42 flow models with a 4-state class-embedding table.
3. **Stage 2** estimates the guidance-field moments and λ̂*, samples every guidance method, and runs the pre-specified tests.

All computation runs as Slurm jobs through `slurm/run.sh`.

**Tech Stack:** Python, PyTorch, torchvision ResNet-50, open_clip (installed in Task 3), numpy, pandas, matplotlib, pytest, Slurm with the Singularity overlay.

**Spec:** `docs/superpowers/specs/2026-12-02-guidance-mixing-design.md` (revision 6, commit 2c20641). Read it before any task.

## Global Constraints

- **Login node:** nothing that runs python, pytest, singularity or `slurm/run.sh` runs on the login node. Use `sbatch` or `srun` with `slurm/run.sh`. If the hook blocks a command, submit it as a job; never reword it.
- **Running jobs:** never edit a script a running job uses. Write a new file, or `mv` a replacement in.
- **Slurm settings:**
  - account `torch_pr_352_courant`;
  - GPU constraint `"b200|h200|h100|l40s|rtx6000"`;
  - flow training, eval and sampling jobs: 24G memory, 8 CPUs;
  - classifier training: 46G memory;
  - CPU jobs carry no GPU lines;
  - no `--dependency` chains.
- **Budget:** at most 100 GPU-hours in total, with parallel wall time under 24 h. Keep a running tally in `results/celeba/mix/gpu_hours.csv`, one row per job: job id, stage, elapsed time × GPUs.
- **Data:** `data/celeba/celeba64.npz`, official split, no `--clean`. A = `Blond_Hair` (attribute index 9), B = `Male` (index 20).
- **Cell and state numbering, everywhere:** `cell = 1·A + 2·B`, so 0 = ∅ / neither, 1 = A only, 2 = B only, 3 = AB. This is the same convention as `data.cell_index`.
- **No choices on test:** val chooses everything; test is only for final numbers.
- **Seeds:** set draws use seed = replicate id (1–8). Tuning noise is seed 2, test noise seed 3, moment points seed 4.
- **Pre-specification:** the analysis code (Task 11) is committed and dry-run (Task 12) before any stage-2 training job is submitted.
- **Code:** simple and readable; comments only for non-obvious reasons. Every claim in a write-up traces to a printed number.

## Review Focus

1. **Old checkpoints.** Additive 2-bit pair models and the 80-label step-3 models must still load and sample through the new helpers. The Task 12 dry run depends on this. Test in Task 5.
2. **A condition that doesn't fit the blond-male pool** must raise with the shortfall in the message, not silently shrink a role. Test in Task 6.
3. **A degenerate λ̂*.** Identical replicates, or a zero or negative denominator, must give NaN with a flag, not inf and not a crash. NaN units are counted and left out of the tests explicitly. Tests in Tasks 9 and 11.
4. **A KID curve with no rising branch, or one that never reaches a target,** must give NaN and an exclusion count, not an interpolation off the end. Test in Task 11.
5. **Preempted training jobs** must resume with the best validation loss so far and `best.pt` intact, so a requeue can't overwrite a better checkpoint. Test in Task 7.

---

## Stage 0: Judge

### Task 1: Judge metrics, decision rule on the existing judge, and selection

**Files:**
- Create: `celebaflow/judge.py`
- Test: `tests/test_judge.py`

**Interfaces:**
- Consumes: `classifier.load_classifier(name, t)` and `classifier.predict(net, layout, imgs_uint8)`, which returns (N, 40) probabilities.
- Produces:
  - `cells_of(attrs: np.ndarray) -> np.ndarray`: (N,) int cells from the (N, 40) bool attributes, using columns 9 and 20.
  - `cell_metrics(pred_cell: np.ndarray, true_cell: np.ndarray) -> dict` with keys `balanced_acc`, `recall` and `precision` (each a list of 4), plus `ab_recall` and `ab_precision`.
  - `product_rule(p_blond, p_male, prior: np.ndarray[4]) -> np.ndarray`: argmax over cells of prior[c]·P(cell c), with P(cell) built from the two probabilities as if independent.
  - `fit_prior(p_blond, p_male, true_cell) -> np.ndarray[4]`: searches log-priors on a grid of {−4, −3.5, …, 4}³, with prior[0] fixed at 1, to maximize balanced accuracy.
  - `select_judge(val_metrics: dict[str, dict]) -> str | None`: the name with the highest `balanced_acc` among candidates with `ab_recall ≥ 0.80` and `ab_precision ≥ 0.80`; None if none passes.
  - `Judge`: a callable that takes (N, 3, 64, 64) uint8 images and returns (N, 4) cell probabilities, loaded with `load_judge(name: str) -> Judge` from `results/celeba/judges/<name>/`.

- [ ] **Step 1: Write failing tests**

```python
def test_cells_of_uses_blond_and_male_columns():
    a = np.zeros((4, 40), bool); a[1, 9] = a[2, 20] = True; a[3, [9, 20]] = True
    assert cells_of(a).tolist() == [0, 1, 2, 3]

def test_cell_metrics_perfect_and_ab_miss():
    t = np.array([0, 1, 2, 3, 3])
    assert cell_metrics(t, t)["balanced_acc"] == 1.0
    m = cell_metrics(np.array([0, 1, 2, 3, 2]), t)
    assert m["ab_recall"] == 0.5 and m["ab_precision"] == 1.0

def test_product_rule_prior_recovers_rare_cell():
    # p_blond 0.3 on a man: the flat prior says "male only", an AB prior of e^2 says AB
    pb, pm = np.array([0.3]), np.array([0.95])
    assert product_rule(pb, pm, np.ones(4))[0] == 2
    assert product_rule(pb, pm, np.array([1, 1, 1, np.e ** 2]))[0] == 3

def test_select_judge_requires_both_thresholds():
    ok = {"balanced_acc": 0.80, "ab_recall": 0.85, "ab_precision": 0.82}
    better_but_fails = {"balanced_acc": 0.95, "ab_recall": 0.79, "ab_precision": 0.99}
    assert select_judge({"a": ok, "b": better_but_fails}) == "a"
    assert select_judge({"b": better_but_fails}) is None
```

- [ ] **Step 2: Run** `sbatch … slurm/run.sh python -m pytest -q tests/test_judge.py` and check that it FAILS on the import.
- [ ] **Step 3: Implement** the functions above in `celebaflow/judge.py`. `load_judge` dispatches on `results/celeba/judges/<name>/kind.txt`, which holds one of `prior_rule`, `fourway`, `clip_probe` or `clip_zeroshot`. Each kind's files are defined in Tasks 1–3. For `prior_rule`, the directory holds `prior.npy` and uses `celeba_aug`.
- [ ] **Step 4: Run the tests** as a job; expect PASS.
- [ ] **Step 5: Commit** with the message `judge: cell metrics, prior-tuned product rule, selection rule`.

### Task 2: A 4-way Blond × Male classifier

**Files:**
- Modify: `celebaflow/judge.py`, adding `train_fourway`.
- Create: `slurm/jobs/judge_fourway.sh`
- Test: `tests/test_judge.py`

**Interfaces:**
- Consumes: `classifier.make_classifier(n_logits)` and `classifier.augment(x)`.
- Produces:
  - `train_fourway(images_train, cells_train, images_val, cells_val, out: Path, steps=20000, batch=256, lr=1e-3, val_every=1000, seed=0) -> dict`, the best val metrics;
  - the artefacts `results/celeba/judges/fourway/{kind.txt, net.pt, val_metrics.json}`.

**Training:**
- class-balanced batches: each batch draws 64 images per cell, uniformly within the cell;
- softmax cross-entropy;
- AdamW with weight decay 0.05 and a one-cycle schedule, as in `classifier.py`;
- `augment` on every batch;
- keep the checkpoint with the best val `balanced_acc` over the full val split.

- [ ] **Step 1: Failing test.** `test_train_fourway_learns_separable_toy`: 4 cells of 8×8-upsampled constant-colour images (one colour per cell), 200 steps on CPU, with `make_classifier` monkeypatched to a tiny conv net. Assert val `balanced_acc` > 0.9 and that `net.pt` and `val_metrics.json` exist.
- [ ] **Step 2: Run the test** as a job; expect FAIL.
- [ ] **Step 3: Implement** `train_fourway`, plus a CLI `python -m celebaflow.judge fourway`.
- [ ] **Step 4: Run the test** as a job; expect PASS.
- [ ] **Step 5: Write `slurm/jobs/judge_fourway.sh`.** It runs pytest on `tests/test_judge.py`, then `python -u -m celebaflow.judge fourway`. Commit with the message `judge: class-balanced 4-way Blond x Male classifier`.

### Task 3: A CLIP linear probe, and zero-shot CLIP

**Files:**
- Modify: `celebaflow/judge.py`, adding `clip_features`, `fit_probe` and `zero_shot`.
- Create: `slurm/jobs/install_open_clip.sh` and `slurm/jobs/judge_clip.sh`
- Test: `tests/test_judge.py`

**Interfaces:**
- Produces:
  - `clip_features(images_uint8, model, preprocess, batch=500) -> np.ndarray`, (N, D) L2-normalized features;
  - `fit_probe(f_train, cells_train, f_val, cells_val) -> (W, b, C)`: multinomial logistic regression in torch, with class-balanced loss weights and L2 strength C chosen from {1e-4, 1e-3, 1e-2, 1e-1, 1} by val `balanced_acc`;
  - `zero_shot(f, text_feats) -> np.ndarray`, cell probabilities;
  - the artefacts `results/celeba/judges/clip_probe/{kind.txt, probe.pt, val_metrics.json}` and `results/celeba/judges/clip_zeroshot/val_metrics.json`.

**Fixed choices:**
- open_clip `ViT-B-16` with the `laion2b_s34b_b88k` weights.
- Images are upsampled 64 → 224 with bicubic interpolation inside `preprocess`.
- Zero-shot prompts, one per cell in order 0–3:
  - `"a photo of a woman who does not have blond hair"`
  - `"a photo of a woman with blond hair"`
  - `"a photo of a man who does not have blond hair"`
  - `"a photo of a man with blond hair"`

**Steps:**
- [ ] **Step 1: Download the weights on the login node** (network I/O only): `curl -L -o /scratch/sl11412/.cache/clip/vitb16_laion2b.bin https://huggingface.co/laion/CLIP-ViT-B-16-laion2B-s34B-b88K/resolve/main/open_clip_pytorch_model.bin`. Check that the file is over 500 MB.
- [ ] **Step 2: Install open_clip in the overlay.** Write `slurm/jobs/install_open_clip.sh`, which mounts the overlay read-write and runs `pip install open_clip_torch==2.24.0` (no other package changes), then records `pip freeze` to `results/celeba/judges/env_after_clip.txt`.
  - Submit it only when `squeue` shows no job using the overlay.
  - If the install fails, stop and report to the user. The fallback is a torchvision ImageNet ViT-B/16 probe, which changes the spec's candidate 3 and needs their approval.
- [ ] **Step 3: Failing tests.**
  - `test_fit_probe_separable`: random 16-d features with 4 Gaussian clusters; assert val `balanced_acc` > 0.95.
  - `test_zero_shot_argmax`: text features equal to the cluster means; assert each cluster maps to its own cell.
- [ ] **Step 4: Implement** the three functions and a CLI `python -m celebaflow.judge clip`. The CLI extracts features once for the train, val and test images, caches them as fp16 `.npy` files in `results/celeba/judges/clip_feats/`, fits the probe and scores zero-shot.
- [ ] **Step 5: Run the tests** as a job; expect PASS.
- [ ] **Step 6: Write `judge_clip.sh`** and commit with the message `judge: CLIP ViT-B-16 linear probe and zero-shot`.

### Task 4: Run stage 0 and select the judge

**Files:**
- Modify: `celebaflow/judge.py`, adding a `select` CLI and `label_noise_grid`.
- Create: `slurm/jobs/judge_select.sh`
- Output: `results/celeba/judges/selection.json` and `figures/celeba/mix/judge_*.png`

**Interfaces:**
- Produces:
  - `results/celeba/judges/selected.txt`, which holds one judge name. Every later task calls `load_judge(open(...).read().strip())`.
  - `label_noise_grid(images, out_png, title)`.

**Steps:**
- [ ] **Step 1: Submit the two training jobs.** `judge_fourway.sh` (GPU, 46G) and `judge_clip.sh` (GPU, 24G). Fit the `prior_rule` candidate inside `judge_select.sh`, on val.
- [ ] **Step 2: Write `judge_select.sh`.** It computes `cell_metrics` on val for `prior_rule`, `fourway`, `clip_probe` and `clip_zeroshot`, calls `select_judge`, and writes `selection.json`, which holds each candidate's val and test metrics and the selected name.
  - It also reports the selected judge's AB rate on all 1,387 train AB images.
  - It draws the label-noise grids: val AB images the judge rejects, and val non-AB images it calls AB.
- [ ] **Step 3: Run it.** If `selected` is None, stop and report to the user with the val table.
- [ ] **Step 4: Report to the user.**
  - the val and test table;
  - the selected judge;
  - the train vs val vs test AB rate;
  - the two grids, with a note on how many rejected images look truly blond. Read this from the grid; it is labelled as a visual judgement, not a measurement.
- [ ] **Step 5: Commit** `selection.json`, the figures and the scripts, with the message `judge: stage-0 selection`.

## Stage 1: Training sets and flow models

### Task 5: 4-state class embedding in the U-Net, and a velocity helper for every checkpoint kind

**Files:**
- Modify: `celebaflow/unet.py` (`UNet.__init__`, `forward`, `load_ema`)
- Create: `celebaflow/guidance_mix.py`, with `state_velocity` only; the rest comes in Task 8.
- Test: `tests/test_unet.py` and `tests/test_guidance_mix.py`

**Interfaces:**
- Produces:
  - `UNet(n_labels=0, n_states=0, …)`. When `n_states > 0`, `self.yemb = nn.Embedding(n_states, emb_dim)` is zero-initialized, and `forward(x, t, y)` takes y as an (N,) long tensor of states.
  - `load_ema(path)` builds `UNet(n_states=4)` when `ck["args"].get("sets")`, and is otherwise unchanged.
  - `state_velocity(model, state: int) -> Callable[[x, t], Tensor]` in `guidance_mix.py`. For a 4-state model it feeds the long tensor `state`. For a 2-label additive model it feeds `[[0,0],[1,0],[0,1],[1,1]][state]`.

- [ ] **Step 1: Failing tests.**
  - `test_state_embedding_starts_unconditional`: `UNet(n_states=4, ch=32)` loads a `UNet(0, ch=32)` state dict with only `yemb.weight` missing, and the outputs for states 0–3 are equal at initialization.
  - `test_state_embedding_has_own_vector_for_ab`: after setting `yemb.weight` randomly, emb(3) ≠ emb(1) + emb(2).
  - `test_state_velocity_old_pair_model` (Review Focus 1): a `UNet(2, ch=32)` gives `state_velocity(m, 3)(x, t)` equal to `model_velocity(m, torch.tensor([1., 1.]))(x, t)`.
  - `test_load_ema_old_and_new`: checkpoints saved with args `{"pair": "blond_male"}` and `{"sets": "x.npz"}` load as `UNet(2)` and `UNet(n_states=4)`.
- [ ] **Step 2: Run the tests** as a job; expect FAIL.
- [ ] **Step 3: Implement.** In `train_flow.py`, the stage-1 init assertion already allows missing `yemb*` keys, so it needs no change.
- [ ] **Step 4: Run** `tests/test_unet.py tests/test_guidance_mix.py tests/test_step3_sample.py tests/test_train_flow.py` as a job; expect PASS, which confirms the old paths are intact.
- [ ] **Step 5: Commit** with the message `unet: 4-state class-embedding table; state_velocity helper`.

### Task 6: Exact-count training sets

**Files:**
- Create: `celebaflow/count_sets.py` and `slurm/jobs/mix_sets.sh` (a CPU job)
- Test: `tests/test_count_sets.py`
- Output: `results/celeba/mix/sets/<condition>_r<rep>.npz`, `results/celeba/mix/sets/ref_r<1|2>.npz`, `results/celeba/mix/sets/val.npz` and `results/celeba/mix/sets/summary.csv`

**Interfaces:**
- Produces:
  - `CONDITIONS: dict[str, dict]`: exactly the spec's §5 table, with keys `m, n_A, n_B, kappa`. Each entry also gets `reps`: 8 for `center` and 4 otherwise.
  - `REF = {"m": 900, "n_A": 4000, "n_B": 4000, "kappa": 1, "reps": 2}`.
  - `Q_A, Q_B = 0.0572, 0.0203`, and `N_UNCOND = 16000`.
  - `build_set(cells: np.ndarray, train_idx: np.ndarray, cond: dict, joint: np.ndarray, rng) -> dict[str, np.ndarray]`. It returns the keys `joint`, `a_only`, `b_only` and `uncond` (global dataset indices), where `joint` is passed in.
  - `joint_sets(ab_idx, m, reps, seed) -> list[np.ndarray]`: disjoint slices of one permutation. It raises `ValueError` naming the shortfall if m·reps > len(ab_idx).
  - `build_val(cells, val_idx, rng) -> dict`: joint = all val AB images; a_only = 1,000 val blond images; b_only = 1,000 val male images; uncond = 2,000 val images. The last three are drawn at natural composition, without replacement within a role.

**Rules from the spec:**
- **A-only role:** round(κ·Q_A·n_A) AB images, plus the rest from A¬B.
- **B-only role:** round(κ·Q_B·n_B) AB images, plus the rest from ¬AB.
- **Unconditional role:** drawn from all train images at natural proportions.
- The AB images in the single-label and unconditional roles come from AB images outside that replicate's own joint set, and every image is in at most one role.
- The per-condition joint permutation uses seed `1000 + condition position in CONDITIONS`. The role draws use `np.random.default_rng(rep)`.

- [ ] **Step 1: Failing tests,** on a synthetic `cells` array with the real train counts (1,387 / 22,880 / 66,874 / 71,629):
  - `test_role_sizes_and_composition`: for `center`, the role sizes are 100 / 4,000 / 4,000 / 16,000, the A-only role holds round(0.0572·4000) = 229 AB, and the B-only role holds 81 AB.
  - `test_roles_disjoint_within_set`: no index appears in two roles.
  - `test_joint_sets_disjoint_across_reps`: for `m_high`, 4 sets of 300 with an empty pairwise intersection, and no AB image of a replicate's other roles inside its own joint set.
  - `test_kappa_zero_and_high`: `q_zero` puts 0 AB in the single-label roles; `q_high` puts 572 and 203.
  - `test_pool_shortfall_raises` (Review Focus 2): `joint_sets(np.arange(1387), 400, 4, 0)` raises a `ValueError` whose message contains `1600` and `1387`.
- [ ] **Step 2: Run the tests** as a job; expect FAIL.
- [ ] **Step 3: Implement**, plus a CLI that writes all the npz files and `summary.csv`. Each row of the summary holds condition, rep, the count per role, and the number of AB images per role.
- [ ] **Step 4: Run the tests and the CLI** in `mix_sets.sh` (a CPU job, 8G).
  - Check `summary.csv` by printing it.
  - Check that the counts match the spec for every condition: 36 replicate sets + 4 extra center sets + 2 reference sets = 42, plus `val`.
- [ ] **Step 5: Commit** the code, the tests and `summary.csv` (not the npz files, which live under `results/`), with the message `count_sets: exact-count role sets with disjoint joint sets`.

### Task 7: Train on a role set with fixed batch slots and validation-based checkpointing

**Files:**
- Modify: `celebaflow/train_flow.py`, adding a `--sets` path and the functions `set_batch` and `val_loss`.
- Create: `slurm/jobs/mix_train.sh`, an array job. Task i reads line i of `results/celeba/mix/sets/tasks.txt`, written by Task 6's CLI, with lines like `center_r1`.
- Test: `tests/test_train_flow.py`

**Interfaces:**
- Consumes: Task 6's npz files, and Task 5's `UNet(n_states=4)`.
- Produces:
  - `set_batch(roles: dict[str, Tensor], per_role=64, gen) -> (idx: Tensor[256], state: Tensor[256])`. The roles are mapped to states as joint 3, a_only 1, b_only 2, uncond 0.
  - `val_loss(model, val_images, val_states, x0, t) -> dict[int, float]`, the mean flow-matching loss per state.
  - Output in `results/celeba/mix/models/<name>/`:
    - `ckpt.pt`, which also stores `best_val` and `best_step`;
    - `best.pt`, which holds the EMA weights and args;
    - `val.jsonl`.

**Settings from the spec:**
- `--steps 10000 --lr 1e-4 --warmup 1000 --ema 0.999 --init results/celeba/flow/uncond/ckpt.pt`;
- validation every 1,000 steps on `val.npz`, using EMA weights in eval mode, with a fixed x0 and t per val image from seed 5;
- the criterion is the mean of the 4 state losses;
- no random label dropout. The horizontal flip stays, as in the existing loop.

- [ ] **Step 1: Failing tests,** on the existing `fake_data` fixture:
  - `test_set_batch_fixed_slots`: exactly 64 of each state per batch, with indices from the matching role.
  - `test_sets_training_writes_best`: 30 steps, validation every 10 steps; `best.pt` exists and `val.jsonl` has 3 rows.
  - `test_resume_keeps_best` (Review Focus 5):
    - run 20 steps, then run again with `--steps 30`;
    - the resumed run reads `best_val` from `ckpt.pt`;
    - it rewrites `best.pt` only when a later validation beats it, checked by monkeypatching `val_loss` to return increasing losses after the resume.
- [ ] **Step 2: Run the tests** as a job; expect FAIL.
- [ ] **Step 3: Implement.** Keep the existing `--pair` and `--design` paths unchanged.
- [ ] **Step 4: Run** `tests/test_train_flow.py` as a job; expect PASS.
- [ ] **Step 5: Commit** with the message `train_flow: --sets with fixed role slots and best-val EMA checkpoint`.

### Task 8: Mixed guidance velocities

**Files:**
- Modify: `celebaflow/guidance_mix.py`
- Test: `tests/test_guidance_mix.py`

**Interfaces:**
- Produces:
  - `terms(model, x, t) -> (v0, J, P)`, using `state_velocity` for states 0–3;
  - `mix_velocity(model, w: float, lam: float | Callable[[float], float]) -> Callable[[x, t], Tensor]`, which returns v0 + w·(λ(t)·J + (1 − λ(t))·P);
  - `METHODS: dict[str, float | None] = {"product": 0.0, "joint": 1.0, "mix0.25": 0.25, "mix0.5": 0.5, "mix0.75": 0.75, "mix1.5": 1.5, "theory_const": None, "theory_sched": None}`;
  - `schedule_from_grid(ts: np.ndarray, lams: np.ndarray) -> Callable[[float], float]`, linear interpolation that holds the end values outside the grid.

- [ ] **Step 1: Failing tests.** Use a stub model whose velocity for state s is a constant vector c_s:
  - λ = 0 equals c0 + w·((c1 − c0) + (c2 − c0));
  - λ = 1 equals c0 + w·(c3 − c0);
  - λ = 0.5 is the average of the two;
  - a schedule λ(t) = t reproduces λ = 0 at t = 0 and λ = 1 at t = 1;
  - `schedule_from_grid([0.25, 0.75], [0.2, 0.6])(0.0) == 0.2` and `(0.5) == 0.4`.
- [ ] **Step 2: Run the tests** as a job; expect FAIL.
- [ ] **Step 3: Implement.** Each step costs 4 network passes.
- [ ] **Step 4: Run the tests** as a job; expect PASS.
- [ ] **Step 5: Commit** with the message `guidance_mix: mixed velocity and time schedule`.

## Stage 2: Moments, sampling, analysis

### Task 9: Streamed moments, leave-one-out λ̂*, jackknife, the field check and the J diagnostic

**Files:**
- Create: `celebaflow/bias_variance.py` and `slurm/jobs/mix_moments.sh` (one GPU job)
- Test: `tests/test_bias_variance.py`
- Output: `results/celeba/mix/moments/<condition>.json`, `results/celeba/mix/moments/jbar_<condition>.npy` (fp16) and `results/celeba/mix/moments/summary.csv`

**Interfaces:**
- Consumes: `terms` from Task 8, `load_ema` from Task 5, `best.pt` from Task 7, `val.npz` from Task 6.
- Produces:
  - `MomentSums`: an accumulator of per-t sums of σ_J², σ_P², c and b² for every leave-one-out subset (subset −1 means all replicates). Methods: `add(J: Tensor[R, N, ...], P: Tensor[R, N, ...], t_index: int)` and `lambda_star(subset=-1, per_t=False) -> float | np.ndarray`.
  - `estimates(J, P) -> dict` with keys `var_J`, `var_P`, `cov`, `b2`: the spec's §6 estimators, each a sum over the batch dimension.
  - `field_lambda(J, P, J_ref) -> (num, den)`: the accumulators for λ_field = num / den. num = −Σ⟨J − P, P − J_ref⟩ and den = Σ‖J − P‖².
  - `jackknife_se(values: np.ndarray) -> float`.
  - Each condition's JSON holds `lambda_star`, `lambda_star_loo` (a list of R), `lambda_star_t` (20 values), `t_share` (20 values), `se_jack`, the raw and clipped b², `lambda_field` and `flags`.

**Rules from the spec:**
- t takes 20 values, 0.025 + 0.05·i.
- x1 is the 182 val AB images; x0 comes from seed 4.
- b² is clipped at 0 after summing over all points.
- λ̂* is reported raw.
- The J diagnostic: each condition's J̄ against `center`'s, ‖J̄_a − J̄_b‖² − (σ̂²_J,a/R_a + σ̂²_J,b/R_b), summed over the points.

- [ ] **Step 1: Failing tests.**
  - `test_estimators_unbiased_on_synthetic`: draw R = 4 replicate (J, P) pairs as g + noise and g + b + noise, with known variances and bias, over 2,000 Monte Carlo repeats. Each estimator's mean is within 3 standard errors of the truth, and `lambda_star` matches the closed form within 0.02.
  - `test_loo_excludes_own_model`: changing replicate 0's fields leaves `lambda_star(subset=0)` unchanged.
  - `test_degenerate_gives_nan` (Review Focus 3): identical replicates with b = 0 give a NaN `lambda_star` and `flags` containing `"zero_denominator"`.
  - `test_field_lambda_closed_form`: if J_ref = J, λ_field = 1; if J_ref = P, λ_field = 0.
- [ ] **Step 2: Run the tests** as a job; expect FAIL.
- [ ] **Step 3: Implement**, plus a CLI that goes through the conditions one at a time. It loads one condition's R models and the 2 reference models, works on batches of 32 images × 1 t at a time, and keeps only running sums and J̄.
- [ ] **Step 4: Run the tests** as a job; expect PASS.
- [ ] **Step 5: Commit** with the message `bias_variance: streamed moments, LOO lambda-hat, jackknife, field check`.

### Task 10: Evaluation cells: full-sample KID, judge hit rate and memorization

**Files:**
- Create: `celebaflow/pair_mix_eval.py` and `slurm/jobs/mix_sample.sh`, an array job with one task per model.
- Modify: `celebaflow/fid.py`, adding `kid_full` and `kid_bootstrap_se` and leaving `kid` as it is.
- Test: `tests/test_pair_mix_eval.py`
- Output: `results/celeba/mix/eval/<model>/cells.csv`, `results/celeba/mix/eval/<model>/feats_tune/<method>_w<w>.npy` (fp16) and `results/celeba/mix/eval/<model>/probs_*/…npy`

**Interfaces:**
- Consumes: `mix_velocity` and `METHODS` from Task 8; `load_judge` from Task 1; `lambda_star_loo` and `lambda_star_t` from Task 9 for the theory methods.
- Produces:
  - `kid_full(f_gen, f_ref) -> float`: the unbiased MMD² with the polynomial kernel (a·b/d + 1)³, all samples and all references, for unequal sizes;
  - `kid_bootstrap_se(f_gen, f_ref, n_boot=200, seed=0) -> float`, resampling the reference rows;
  - `nn_ratio(f_samples, f_train_joint, f_val_ab) -> float`: the median over samples of the minimum L2 distance to the joint training features, divided by the same median for the val AB images;
  - `cells.csv` columns: `model, condition, rep, method, lam, w, noise, n, kid, kid_se, hit, hit_real, nn_ratio`.

**Cells:**
- 8 methods × w ∈ {1, 2, 4, 8} × noise ∈ {tune (seed 2, n = 500), test (seed 3, n = 1,000)}, Euler 100 steps, sampler under `torch.compile` (spec revision 8).
- References: 182 val AB images for tune, 180 test AB images for test.
- `theory_const` uses the model's leave-one-out λ̂* clipped to [0, 1.5]. If that is NaN, the cell is skipped and logged.

**Steps:**
- [ ] **Step 1: Failing tests.**
  - `test_kid_full_matches_subset_kid_when_equal_size`: with 300 rows each, `kid_full` equals `kid(…, n_sub=1, sub=300)` up to float tolerance.
  - `test_kid_full_zero_for_same_distribution`: two 2,000-row draws of N(0, I) in 8 dimensions give |kid_full| < 3 × `kid_bootstrap_se`.
  - `test_nn_ratio_memorized`: samples equal to the training features give a ratio near 0.
- [ ] **Step 2: Run the tests** as a job; expect FAIL.
- [ ] **Step 3: Implement**, plus a CLI that takes `--model <name>`.
- [ ] **Step 4: Run the tests** as a job; expect PASS.
- [ ] **Step 5: Commit** with the message `pair_mix_eval: full-sample KID with bootstrap SE, judge hit, memorization`.

### Task 11: Best-λ rules and the pre-specified tests

**Files:**
- Create: `celebaflow/mix_plots.py`
- Test: `tests/test_mix_plots.py`
- Output: `figures/celeba/mix/tests.json`, `figures/celeba/mix/*.csv` and `figures/celeba/mix/*.png`

**Interfaces:**
- Consumes: every `cells.csv` from Task 10; every moments JSON from Task 9.
- Produces:
  - `best_lambda_kid(lams: np.ndarray, kids: np.ndarray) -> float`: the minimizer of a quadratic least-squares fit, clipped to [0, 1.5]. If the fit is concave (no minimum), it falls back to the argmin of the candidates.
  - `rising_branch(ws, kids) -> np.ndarray[bool]`: True from the KID-minimizing w onward.
  - `matched_hit(ws, kids, hits, target) -> float`: linear interpolation of hit against log KID on the rising branch. NaN if no point crosses the target.
  - `spearman_perm(x, y, alternative, n_perm=None, seed=0) -> (rho, p)`: exact over all permutations when len ≤ 9, otherwise 10⁴ permutations. NaN pairs are dropped and counted.
  - `holm(ps: dict[str, float]) -> dict[str, float]`.
  - `boot_best_lambda(feats_by_lam: dict[float, np.ndarray], f_ref: np.ndarray, n_boot=200, seed=0) -> np.ndarray[n_boot]`. Each replicate resamples the sample rows of every λ, using the same indices for all λ, and resamples the reference rows. It then recomputes `kid_full` per λ and applies `best_lambda_kid`. It reads the `feats_tune` files from Task 10, averaging the replicates of a condition by pooling their features.
  - `equivalence_spread(boot_best: np.ndarray[n_boot, 3], margin=0.25) -> bool`: True if the 95th percentile of the spread (maximum minus minimum across the 3 w values) is ≤ margin.
  - `paired_boot_ci(a: np.ndarray, b: np.ndarray, n_boot=2000, seed=0) -> (mean, lo, hi)`, for the practical comparisons over models.
  - `tests.json` holds:
    - `primary`: rho, p, calibration mean of (λ̂* − best λ), share within the jackknife interval, and the same using λ_field;
    - `secondary`: four entries with rho or pass, raw p and Holm-adjusted p;
    - `practical`;
    - `n_excluded`.

- [ ] **Step 1: Failing tests.**
  - `test_best_lambda_quadratic`: KID = (λ − 0.6)² + 0.01 on the six candidates gives 0.6 ± 1e-6. A concave input gives the argmin. A minimum at 2.0 is clipped to 1.5.
  - `test_rising_branch_u_shape` (Review Focus 4): with ws [1, 2, 3, 4], KIDs [5, 3, 4, 8] and a target of 3.5, the result is only the crossing between w = 2 and 3. A target of 2.0 gives NaN.
  - `test_spearman_exact_small_n`: a perfectly increasing 5-point series gives p = 1/120 with `alternative="greater"`.
  - `test_holm`: {a: 0.01, b: 0.04, c: 0.03} becomes {a: 0.03, b: 0.06, c: 0.06}.
  - `test_nan_units_counted` (Review Focus 3): one NaN λ̂* among 9 conditions gives n = 8 in the primary test and `n_excluded["primary"] == 1`.
- [ ] **Step 2: Run the tests** as a job; expect FAIL.
- [ ] **Step 3: Implement**, plus a CLI that writes `tests.json`, tables and figures. The figures, each with a takeaway in its caption and no generic titles:
  - best λ against λ̂* per condition, with jackknife bars;
  - λ̂*(t) profiles;
  - KID against λ at w = 1 per condition.
- [ ] **Step 4: Run the tests** as a job; expect PASS.
- [ ] **Step 5: Commit** with the message `mix_plots: best-lambda rules and pre-specified tests`.

### Task 12: Dry run on existing models (before any stage-2 training)

**Files:**
- Create: `slurm/jobs/mix_dryrun.sh`
- Output: `results/celeba/mix/dryrun/` (not committed), and a short note `docs/superpowers/plans/2026-12-02-guidance-mixing-dryrun.md`

**Steps:**
- [ ] **Step 1: Write the job.** It treats `results/celeba/ethan_cfg/blond_male_bal_pj0.1_s{0,1,2}/ckpt.pt` as one fake condition with R = 3, and `…pj0.3_s{0,1,2}` as a second. It runs:
  - Task 9 with no reference models, so λ_field is skipped and the skip is logged;
  - Task 10 on two models with w ∈ {1, 2, 4} and n = 200;
  - Task 11 on the result.
- [ ] **Step 2: Run it** (GPU, 24G, at most 2 h).
- [ ] **Step 3: Write the note.** It lists every edge case that occurred: excluded λ values, NaN flags, a concave fit, KID curves with no rising branch. For each, it says whether the pre-specified rule handled it as the spec intends. If a rule needed changing, stop and report to the user before going on. Changing a rule after this point needs their approval.
- [ ] **Step 4: Commit** the job script and the note, with the message `mix: dry run on Ethan-config models`.

### Task 13: Run stage 1 and stage 2

**Files:**
- Use: `mix_sets.sh`, `mix_train.sh`, `mix_moments.sh` and `mix_sample.sh`

**Steps:**
- [ ] **Step 1: Build the sets** (CPU job), if Task 6 hasn't already. Check `summary.csv`.
- [ ] **Step 2: Train.** Submit `mix_train.sh` as `--array=1-42` (GPU, 24G, 8 CPUs, 1 h each). Start one background watcher that reports when every task ends or any log shows `Traceback`, `out of memory`, `CUDA error` or `nan`. Record the GPU-hours.
- [ ] **Step 3: Handle failures.**
  - On TIMEOUT, NODE_FAIL or PREEMPTED, resubmit the same task; training resumes from `ckpt.pt`.
  - On a code error, OOM or "CANCELLED by 0", stop and report.
- [ ] **Step 4: Compute the moments.** Submit `mix_moments.sh` (GPU, 24G, 3 h) and print `moments/summary.csv`.
- [ ] **Step 5: Sample.** Submit `mix_sample.sh` as `--array=1-40` (GPU, 24G, 3 h each), and watch it in the same way.
- [ ] **Step 6: Run the analysis.** Run `python -m celebaflow.mix_plots` as a CPU job and print `tests.json`.
- [ ] **Step 7: Commit** `figures/celeba/mix/`, the summaries and the GPU-hour tally, with the message `mix: results`.

### Task 14: Write-up and review

**Files:**
- Modify: `README.md`, adding a section "Mixing joint and product guidance (Blond + Male)".

**Steps:**
- [ ] **Step 1: Write the README section.** It covers:
  - the judge selection;
  - the primary test, then the secondary tests with Holm-adjusted p;
  - calibration;
  - the field check;
  - practical gains;
  - the J diagnostic;
  - memorization;
  - every exclusion.

  Every number is copied from `tests.json` or a printed table. Use log p(...) wording, never "nats".
- [ ] **Step 2: Review.** Dispatch the `analysis-reviewer` on the results and the `code-reviewer` on the branch diff since 2c20641. Triage their findings, then fix or record each one.
- [ ] **Step 3: Commit,** then offer the user the reviewing-work skill.

---

## Revision 10 tasks (2026-12-03): composed pools and per-draw labels

Spec section 5 (revision 10) replaces the fixed role sets. Tasks 15–18 replace the parts of Tasks 6, 7, 9, 11 and 13 that depend on them. Everything else (judge, guidance_mix, KID, compiled 100-step sampler, w ∈ {1, 2, 4, 8}, n_tune 500, n_test 1,000) stands. The old sets in `results/celeba/mix/sets/` are moved to `results/celeba/mix/sets_rev9/` before Task 15 writes new ones.

### Task 15: pools and per-draw training

**Files:** `celebaflow/count_sets.py`, `celebaflow/train_flow.py`, `slurm/jobs/mix_sets.sh`, `slurm/jobs/mix_train.sh`, tests in `tests/test_count_sets.py` and `tests/test_train_flow.py`.

**Interfaces produced:**
- `count_sets.CONDITIONS`: dict, condition → (m, n_A, n_B), the 7 rows of spec section 5. `N_NEITHER = 60000`.
- Pool npz `results/celeba/mix/sets/<condition>_r<rep>.npz`. Keys:
  - `ab`, `a_only`, `b_only`, `neither`: train-split image indices;
  - `condition`, `rep`, `m`, `n_A`, `n_B`, `n_neither`.
  Each cell is drawn without replacement within the replicate, with `np.random.default_rng(1000 * position + rep)`. Different replicates may overlap.
- Reference pools: `ref_r1`, `ref_r2`. Each has all 1,387 blond men, center n_A and n_B, and 60,000 neither images. Seeds 2001 and 2002.
- `results/celeba/mix/sets/tasks.txt`: 23 lines, the 21 replicates in CONDITIONS order then ref_r1 and ref_r2. `summary.csv`: one row per pool, with counts and the expected per-batch state shares and views per image from the formulas below.
- `train_flow.CELL_WEIGHT = {ab: 3, a_only: 1, b_only: 1, neither: 0.1}`.
- `train_flow.STATE_PROBS`: per cell, the probabilities of states (∅, A, B, AB):
  - ab (0.1, 0.3, 0.3, 0.3);
  - a_only (0.1, 0.9, 0, 0);
  - b_only (0.1, 0, 0.9, 0);
  - neither (1, 0, 0, 0).
- `train_flow --pool <npz>`: each step draws 256 indices with replacement, weighted by CELL_WEIGHT, then draws one state per draw from STATE_PROBS. At the end it saves the EMA weights plus args to `<out>/last.pt`. Per-state validation loss (the existing validation set and code) is logged every `--val_every` steps and chooses nothing.

**Tests:**
- Pool counts and cells are correct, and there are no duplicates within a pool.
- Two replicates of one condition differ.
- The expected shares in summary.csv match the spec section 5 table within 0.1 percentage points and 1 view: center AB 4.2 per batch, 559 views per blond man; n_low 878.
- Over 200k sampler draws from a center pool, the empirical cell shares and P(state | cell) match the targets within 3 standard errors.
- A 30-step `--pool` run writes `last.pt`, and it loads with `load_ema` as a 4-state model.

**Job script:** `mix_train.sh` runs `--pool results/celeba/mix/sets/$NAME.npz --steps 20000 --lr 1e-4 --warmup 2000 --ema 0.99 --val_every 1000 --compile --seed $SLURM_ARRAY_TASK_ID`, with array 1-23 and `--time=03:00:00`.

### Task 16: moments with the overlap correction

**Files:** `celebaflow/bias_variance.py`, `slurm/jobs/mix_moments.sh`, `tests/test_bias_variance.py`.

- Models are read from `models/<name>/last.pt`. There are 7 conditions with R = 3.
- Overlap correction from spec section 6, with f = m / 1387 read from the pool npz:
  - σ² /(1 − f) for σ_J², σ_P² and c;
  - b² = b̂²_raw − f·σ̂_D²/(1 − f).
- `summary.csv` reports raw and corrected terms, `lambda_star` and `lambda_star_raw`, the leave-one-out values of both, and the jackknife SE.
- The theory methods in `pair_mix_eval` use the corrected leave-one-out λ̂*.

**Test:** a synthetic "mean of per-image noise" model with overlapping subsets (N = 100, m = 50, R = 3, many repetitions). The corrected b² averages to the true b² within 3 SE, while the raw b̂² is biased upward.

### Task 17: evaluation and main-result figures

**Files:** `celebaflow/pair_mix_eval.py`, `celebaflow/mix_plots.py`, `slurm/jobs/mix_sample.sh`, tests.

`pair_mix_eval`:
- The default checkpoint is `last.pt`.
- Memorization uses the pool's `ab` images.
- `mix_sample.sh` passes `--save_samples 8 --compile` and uses array 1-21.

`mix_plots`:
- `CONDITIONS` is the 7 names.
- The secondary tests are the m axis, the n axis and prediction 3. Prediction 3 passes if k = 6 of 7 conditions pass, with p = min(1, 2·p_(6)).
- Main-result outputs (spec section 8):
  - `kid_hit_grid.csv`: condition × w × λ, with mean and replicate SD of test KID, mean bootstrap SE, mean and replicate SD of hit rate;
  - `kid_vs_lambda_<condition>.png` and `hit_vs_lambda_<condition>.png`: one line per w, error bars = replicate SD;
  - `samples_<model>.png`: rows λ ∈ {0, 0.25, 0.5, 0.75, 1, 1.5}, columns w ∈ {1, 2, 4, 8}, each cell a 2 × 4 tile of the same 8 test starting points.

  Figures are publication quality, with no title slop.

### Task 18: run (replaces Task 13)

1. Move the old sets aside and build the pools (CPU job). Print summary.csv.
2. Train with array 1-23. Watch for Traceback, out of memory, CUDA error or nan. Resubmit only on TIMEOUT, NODE_FAIL or PREEMPTED.
3. Run the moments and print summary.csv.
4. Sample with array 1-21.
5. Run mix_plots and print `kid_hit_grid.csv` and `tests.json`.
6. Commit `figures/celeba/mix/` and the summaries with the message `mix: results`. Record GPU-hours in `gpu_hours.csv`.
