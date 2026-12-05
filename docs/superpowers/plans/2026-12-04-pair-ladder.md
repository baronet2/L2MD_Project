# Guidance mixing across attribute pairs: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train 6 attribute pairs × 5 replicates with the revision-10 recipe, estimate λ̂* per pair, sample each model on a fine λ grid, and test whether λ̂* orders the pairs by their best λ.

**Architecture:** One new config module (`pair_sets.py`) names the pairs and builds pools under `results/celeba/mix_pairs/`. The existing judge, moments and eval modules gain a pair parameter, and their defaults stay pointed at the first study. A new analysis module (`pair_plots.py`) reuses the first study's statistics helpers. Slurm job scripts are new files; the first study's scripts are not edited.

**Tech Stack:** Python 3, PyTorch, numpy/pandas/scipy, open_clip (CLIP ViT-B-16), pytest. Slurm on Torch: account torch_pr_352_courant, any GPU, no partition or constraint.

**Spec:** `docs/superpowers/specs/2026-12-04-pair-ladder-design.md`. It builds on `docs/superpowers/specs/2026-12-02-guidance-mixing-design.md` (revision 10).

## Global Constraints

- **Cluster rule.** Anything that runs python, pytest, jupyter, apptainer or singularity goes through `sbatch` or `srun`, including one-line checks. The login node is for file edits, git and Slurm commands only. Don't put `python` on the sbatch command line (the hook matches it). Write a bash script and submit it: `sbatch --account=torch_pr_352_courant --gres=gpu:1 --mem=24G --cpus-per-task=8 --time=... -o <log> slurm/run.sh bash <script>`. CPU-only jobs drop `--gres`. Every subagent brief repeats this rule.
- **No recursive `find`/`grep`/`du` over `results/`.** It is a large scratch tree. List specific directories instead.
- **The first study's outputs are read-only.** Nothing writes to, moves or deletes anything under `results/celeba/mix/` or `figures/celeba/mix/`. New outputs go under `results/celeba/mix_pairs/` and `figures/celeba/mix_pairs/`. `results/celeba/judges/clip_feats/` is read-only too.
- **Don't edit a job script while a job uses it.** Check `squeue -u $USER` first.
- **Pairs, A × B in this order:**

  | name | A | B |
  |---|---|---|
  | `black_smile` | Black_Hair | Smiling |
  | `bangs_smile` | Bangs | Smiling |
  | `bangs_blond` | Bangs | Blond_Hair |
  | `bangs_male` | Bangs | Male |
  | `male_wavy` | Male | Wavy_Hair |
  | `blond_male` | Blond_Hair | Male |

  Spares, one per band, used only if a judge fails:

  | spare | A × B | replaces |
  |---|---|---|
  | `smile_straight` | Smiling × Straight_Hair | `black_smile` |
  | `bangs_straight` | Bangs × Straight_Hair | `bangs_smile` |
  | `blond_wavy` | Blond_Hair × Wavy_Hair | `bangs_blond` |
  | `brown_male` | Brown_Hair × Male | `bangs_male` |

- **Pools:** m = 500 AB, n_A = n_B = 10,000, **50,000 neither**, 5 replicates. Each cell is drawn without replacement within a replicate. Pool seed = 1000·(10 + index of the pair in the main list, or 20 + index in the spares list) + rep.
- **Training (revision 10, unchanged):**
  - draw weights AB 3, single-label 1, neither 0.1;
  - per-draw states AB (0.1, 0.3, 0.3, 0.3), A¬B (0.1, 0.9, 0, 0), ¬AB (0.1, 0, 0.9, 0), neither (1, 0, 0, 0);
  - `--steps 20000 --lr 1e-4 --warmup 2000 --ema 0.99 --val_every 1000 --compile`, init `results/celeba/flow/uncond/ckpt.pt`, `last.pt`;
  - training seed = array task id;
  - job time 04:00:00.
- **Judge gate:** AB recall ≥ 0.80 and balanced accuracy ≥ 0.80 on val.
- **Fine λ grid:** constant λ ∈ {0, 0.125, 0.25, …, 1.5} ∪ {1.75, 2.0}, which is 15 values. Method names are `lam<λ:g>`, e.g. `lam0`, `lam0.125`, `lam2`. Add `theory_const` and `theory_sched`, both clipped to [0, 2.0], for 17 methods.
- **Sampling:** w ∈ {1, 2, 4, 8}; 100 Euler steps; `--compile`; n_tune 0; n_test 1,000; `--save_samples 8`. One task per (model, w), job time 03:00:00.
- **Moments:** raw finite-population λ̂* is primary. `_sens` uses f = m / N_AB(pair) from the train split. λ_field is null. Images are val AB, capped at 1,000 (seeded).
- **Tests:** none on the grid. Nothing selects or ranks λ from the grid's metrics (user decision, 2026-12-04); the analysis reports the full grid, the moments and the judges.
- **Stop point:** none. The user wants the whole grid sampled for every pair (2026-12-04).
- **Commits** end with:
  ```
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_016sJTxKQRSaqTDequTTxh5q
  ```

## Review Focus

1. **A pair whose "neither" or single-label cell is too small** (a spare most likely). `pair_sets` must fail loudly before any pool file is written, not partway through. Test: `test_infeasible_pair_writes_nothing`.
2. **Four (model, w) sampling tasks of one model running at once.** They must not append to the same `cells.csv`. Each writes to `eval/<model>/w<w>/`. Test: `test_pair_eval_paths_per_w`.
3. **Pair-mode defaults leaking into the first study's tree.** Every pair-mode path must contain `mix_pairs`, and the non-pair defaults must be unchanged. Tests: `test_pair_paths_contain_mix_pairs`, `test_default_paths_unchanged`.
4. **Attribute column order.** Cell = 1·A + 2·B, with A and B as listed above. Getting this backwards swaps the A and B states silently. Test: `test_cells_follow_pair_order`, checked against hand-built attributes.
5. **Edge best λ.** A KID curve still falling at λ = 2 (likely at w = 8) must report 2.0 flagged as censored, not an extrapolated quadratic minimum. Test: `test_best_lambda_fine_edge`.

---

### Task 1: Pair config and pools

**Files:**
- Create: `celebaflow/pair_sets.py`, `tests/test_pair_sets.py`
- Modify: `celebaflow/judge.py:21-22` (`cells_of`) and `:285-289` (`load_split`); `celebaflow/count_sets.py:34-42` (`build_pool`)

**Interfaces:**
- Produces:
  - `judge.cells_of(attrs, cols=(BLOND, MALE)) -> np.ndarray`;
  - `judge.load_split(split, path=..., cols=(BLOND, MALE))`;
  - `count_sets.build_pool(cells, train_idx, m, n_A, n_B, rng, n_neither=N_NEITHER)`, with old behaviour as the default;
  - in `pair_sets`:
    - `ROOT = Path("results/celeba/mix_pairs")`, `PAIRS: dict[str, tuple[str, str]]`, `SPARES: dict[str, tuple[str, str]]`, `SPARE_FOR: dict[str, str]`;
    - constants `M, N_A, N_B, N_NEITHER, REPS = 500, 10000, 10000, 50000, 5`;
    - `pair_cols(attr_names, pair) -> tuple[int, int]` (looks in PAIRS, then SPARES);
    - `sets_dir(pair) -> Path` (= `ROOT/"sets"/pair`);
    - `build_pair(pair, data, out_dir) -> list[str]` (model names `<pair>_r1..5`).
  - Pool npz keys: the revision-10 keys plus `n_ab_total` (train AB count) and `pair`.
  - Per-pair `val.npz`: `build_val`'s keys plus `moments`, ≤ 1,000 indices drawn without replacement from `joint` with seed 0.
  - `ROOT/"sets"/"tasks.txt"`: one line `<pair> <model>` per model, for the pairs passed to `main`.
  - CLI: `python -m celebaflow.pair_sets --pairs black_smile,...`.

- [ ] **Step 1: Write the failing tests** in `tests/test_pair_sets.py`. They use tiny synthetic `data` dicts: `attrs`, `attr_names`, `split`, with 40 attribute columns.
  - `test_cells_follow_pair_order`: with attrs where only column "Bangs" = 1, `cells_of(attrs, pair_cols(names, "bangs_male"))` is 1, and with only "Male" = 1 it is 2.
  - `test_pool_sizes_and_disjoint_cells`: monkeypatch M/N_A/N_B/N_NEITHER/REPS to small values. Each pool has the requested sizes, no index repeats within a pool, every index's cell matches its key, `n_ab_total` equals the train AB count, and `val.npz["moments"]` is a subset of `["joint"]` of size min(1000, len).
  - `test_infeasible_pair_writes_nothing`: make the neither cell too small. `build_pair` raises `ValueError` and `out_dir` contains no files.
  - `test_pair_paths_contain_mix_pairs`: `"mix_pairs" in str(sets_dir("black_smile"))` and in `str(ROOT)`.
  - `test_default_paths_unchanged`: `count_sets.SETS == Path("results/celeba/mix/sets")` and `count_sets.N_NEITHER == 60000`.
  - `test_seeds_distinct`: the pool seeds for all pairs and spares × reps are unique.
- [ ] **Step 2: Run them in a job to see them fail.** Script: `python -m pytest -q tests/test_pair_sets.py`. Expected: ImportError / failures.
- [ ] **Step 3: Implement.**
  - `build_pair` checks every cell's size for all reps before writing anything.
  - `main` loads `data/celeba/celeba64.npz` and calls `build_pair` per pair. It writes `ROOT/"sets"/"tasks.txt"` (appending pairs not already listed, so spares can be added later) and `ROOT/"sets"/"summary.csv"`, reusing `count_sets.summary_row` with `n_neither`.
- [ ] **Step 4: Run the tests in a job**, together with `tests/test_count_sets.py tests/test_judge.py`. Expected: all pass.
- [ ] **Step 5: Commit**: "pairs: config and pools".

### Task 2: Judges per pair

**Files:**
- Modify: `celebaflow/judge.py`: add `run_pair_probe`, `passes_gate`, a `pair_probe` command, and let `load_judge` accept a folder path.
- Test: `tests/test_judge.py`

**Interfaces:**
- Consumes: `pair_sets.pair_cols`, `ROOT`, `judge.fit_probe`, `cell_metrics`, and the cached `results/celeba/judges/clip_feats/{train,val,test}.npy`.
- Produces:
  - `passes_gate(metrics) -> bool` (ab_recall ≥ 0.80 and balanced_acc ≥ 0.80);
  - `run_pair_probe(pair) -> dict`, writing to `ROOT/"judges"/pair/`:
    - `probe.pt`;
    - `kind.txt` = `clip_probe`;
    - `val_metrics.json`, with `cell_metrics`, plus `C`, `train_ab_rate` (share of train AB images the judge calls AB) and `passes_gate`;
  - `load_judge(name_or_folder)`: a path that is an existing directory is used as is; otherwise `JUDGES / name`, as before;
  - CLI: `python -m celebaflow.judge pair_probe --pairs a,b,...`.

- [ ] **Step 1: Failing tests.**
  - `test_passes_gate` covers both thresholds, including the boundary values passing.
  - `test_load_judge_accepts_folder` writes a fake `clip_probe` folder in tmp_path, monkeypatches `load_clip_judge` to identity, and checks `load_judge(str(folder))` uses that folder.
- [ ] **Step 2: Run them in a job**, expecting them to fail.
- [ ] **Step 3: Implement.** Use the cached CLIP features, so no image passes through CLIP. Labels come from `cells_of(attrs[rows], pair_cols(...))`.
- [ ] **Step 4: Run `tests/test_judge.py` in a job**, expecting it to pass.
- [ ] **Step 5: Commit**: "pairs: per-pair CLIP probe judges".

### Task 3: Moments for pairs

**Files:**
- Modify: `celebaflow/bias_variance.py` `overlap_fraction` (:154-156) and `main` (:272-302)
- Test: `tests/test_bias_variance.py`

**Interfaces:**
- Produces:
  - `overlap_fraction(condition, sets_dir)` returns m / `n_ab_total` when the pool has `n_ab_total`, otherwise m / 1387, as before;
  - `main` gains `--val_key` (default `joint`; pairs pass `moments`).
- Pair invocation: `--models_root results/celeba/mix_pairs/models --out results/celeba/mix_pairs/moments --only <pair> --sets results/celeba/mix_pairs/sets/<pair> --val_key moments`.

- [ ] **Step 1: Failing tests.**
  - `test_overlap_fraction_uses_pair_total`: a pool with m = 500 and n_ab_total = 5000 gives 0.1.
  - A pool without the key still gives 500 / 1387.
- [ ] **Step 2: Run them in a job** to see them fail. **Step 3: Implement.** **Step 4: Run `tests/test_bias_variance.py`** to see it pass.
- [ ] **Step 5: Commit**: "pairs: moments read the pair's AB total and moment images".

### Task 4: Fine-grid evaluation per (model, w)

**Files:**
- Modify: `celebaflow/guidance_mix.py` (add `FINE_LAMS`, `FINE_METHODS`); `celebaflow/pair_mix_eval.py` (`theory_lambdas`, `parse_args`, `main`)
- Test: `tests/test_pair_mix_eval.py`, `tests/test_guidance_mix.py`

**Interfaces:**
- Produces:
  - `guidance_mix.FINE_LAMS` (the 15 values) and `FINE_METHODS = {f"lam{l:g}": l for l in FINE_LAMS} | {"theory_const": None, "theory_sched": None}`. `METHODS` is unchanged.
  - `theory_lambdas(condition, rep, moments_dir, lam_max=LAMBDA_MAX)`.
  - `pair_mix_eval --pair <pair>` sets:
    - root `ROOT`;
    - models `ROOT/"models"/<model>/last.pt`;
    - sets `sets_dir(pair)` (val AB for tune references, `<model>.npz` for nn_ratio);
    - moments `ROOT/"moments"`;
    - judge `ROOT/"judges"/<pair>`;
    - test references are test images with cell 3 under `pair_cols`;
    - methods `FINE_METHODS`; `lam_max` 2.0;
    - default out `ROOT/"eval"/<model>/w<w:g>` when exactly one w is given (an error if `--pair` is given with several w and no `--out`).
  - Without `--pair`, behaviour and defaults are unchanged.
  - A `pair_paths(pair, model, w) -> dict` helper returns these paths, for the tests.

- [ ] **Step 1: Failing tests.**
  - `test_fine_methods`: 17 names; `lam0` → 0.0 and `lam2` → 2.0; the step is 0.125 up to 1.5.
  - `test_pair_eval_paths_per_w`: `pair_paths("bangs_male", "bangs_male_r2", 4.0)["out"] == ROOT/"eval"/"bangs_male_r2"/"w4"`, and the w = 1 and w = 4 outputs differ.
  - `test_pair_paths_contain_mix_pairs`: every value contains `mix_pairs`.
  - `test_theory_clip_two`: a moments JSON with LOO λ = 1.8 gives 1.8 with `lam_max=2.0` and 1.5 with the default.
- [ ] **Step 2: Run them in a job** to see them fail. **Step 3: Implement.** **Step 4: Run both test files** to see them pass.
- [ ] **Step 5: Commit**: "pairs: fine lambda grid and per-(model, w) evaluation".

### Task 5: Job scripts

**Files:**
- Create: `slurm/jobs/pair_sets.sh`, `pair_judges.sh`, `pair_train.sh`, `pair_moments.sh`, `pair_sample.sh`, `pair_plots.sh`

**Interfaces:**
- `pair_train.sh`: array task i reads line i of `results/celeba/mix_pairs/sets/tasks.txt` (`<pair> <model>`). It trains with `--pool results/celeba/mix_pairs/sets/<pair>/<model>.npz --val_sets results/celeba/mix_pairs/sets/<pair>/val.npz --out results/celeba/mix_pairs/models/<model>` and the Global Constraints training flags. Seed is `$SLURM_ARRAY_TASK_ID`. It runs `slurm/capture_env.sh` first.
- `pair_moments.sh <pair>`: runs the Task 3 pair invocation.
- `pair_sample.sh`: array task i reads line i of `results/celeba/mix_pairs/sample_tasks.txt` (`<pair> <model> <w>`). It runs `pair_mix_eval --pair <pair> --model <model> --ws <w> --save_samples 8 --compile`. It exports `PYTHONPATH=/scratch/sl11412/pylibs/open_clip`, as `mix_sample.sh` does.
- `pair_judges.sh`, `pair_sets.sh` and `pair_plots.sh` wrap their module CLIs.
- Each header comment shows its `sbatch` line, with `--time` 04:00:00 for training and 03:00:00 for sampling.

- [ ] **Step 1: Write the scripts.** `bash -n` each on the login node (a syntax check only, no python).
- [ ] **Step 2: Commit**: "pairs: job scripts".

### Task 6: Analysis and figures

**Files:**
- Create: `celebaflow/pair_plots.py`, `tests/test_pair_plots.py`

**Interfaces:**
- Consumes:
  - `mix_plots.save_with_caption`, `spread_labels`, `sample_mosaic`;
  - `ROOT/"eval"/*/w*/cells.csv` (test-noise cells only);
  - `ROOT/"moments"/<pair>.json`;
  - `ROOT/"judges"/*/val_metrics.json`.
- Produces, in `figures/celeba/mix_pairs/`:
  - `kid_hit_grid.csv`: pair, method, lam, w, kid_mean, kid_sd, kid_se_mean, hit_mean, hit_sd, n_replicates, for every method (15 constant λ, theory_const, theory_sched) and w;
  - `moments.csv`: pair, log_lift, lambda_star, se_jack, lambda_star_sens, ab_recall, balanced_acc, train_ab_rate, passes_gate (moment and judge numbers only);
  - `summary.json`: pairs analysed, spares used, exclusions, models per pair, git commit;
  - figures:
    - `kid_vs_lambda_<pair>.png` and `hit_vs_lambda_<pair>.png` (x = λ, one line per w, replicate SD bars);
    - `samples_<model>.png` (rows: all 15 constant λ plus theory_const and theory_sched; columns w);
    - `lambda_star_t.png`.
- Nothing selects or ranks λ from the grid's metrics (user decision, 2026-12-04).
- `main(argv=None)` with `--eval_root`, `--moments`, `--judges` and `--fig_dir`, defaulting to `ROOT` subpaths and `figures/celeba/mix_pairs`.
- `log_lift` comes from a small constant dict in `pair_sets`, filled from the spec table: `LOG_LIFT = {"black_smile": -0.001, "bangs_smile": 0.123, "bangs_blond": 0.435, "bangs_male": -0.581, "male_wavy": -0.803, "blond_male": -1.993}`. The spares' values come from `results/celeba/independence/label_table.csv.gz`.

- [ ] **Step 1: Failing tests.**
  - `test_outputs_written`: run `main` on a synthetic tree in tmp_path, with 2 pairs × 3 models × 2 w, test-noise cells only, and fake sample npys. It writes `kid_hit_grid.csv`, `moments.csv`, `summary.json` and the figures.
  - `test_default_paths`: the defaults contain `mix_pairs`.
  - The spare and judge-gate tests.
- [ ] **Step 2: Run them in a job** to see them fail. **Step 3: Implement.** **Step 4: Run `tests/test_pair_plots.py tests/test_mix_plots.py`** to see them pass.
- [ ] **Step 5: Commit**: "pairs: analysis reports the full grid; no selection on grid metrics (user decision)".

### Task 7: Run

Controller task. Each job is a plan job, under the blanket permission. Log every job id in the ledger.

- [ ] **Step 1: Judges.** Submit `pair_judges.sh` for the 6 pairs and 4 spares (GPU, 1 h).
  - Print each pair's `val_metrics.json` (ab_recall, balanced_acc, train_ab_rate, passes_gate).
  - Where a main pair fails and its spare passes, substitute the spare. Record a ruling in the ledger.
- [ ] **Step 2: Pools.** Submit `pair_sets.sh --pairs <final six>` (CPU, 30 min). Print `summary.csv`.
- [ ] **Step 3: Training.** Submit `pair_train.sh` as `--array=1-30 --time=04:00:00`.
  - Start a watcher.
  - As each pair's 5 models finish, submit `pair_moments.sh <pair>` (GPU, 1 h).
  - Resubmit TIMEOUT, NODE_FAIL and PREEMPTED tasks; they resume from `ckpt.pt`.
- [ ] **Step 4: Timing.** Alongside training, once the first pair's moments exist, run one `pair_sample.sh` task as the dry run. Record its elapsed time.
  - If the time extrapolates past 2.5 h on that GPU type, split methods into two halves per task with `--methods`, and record a ruling.
- [ ] **Step 5: Stop check.** Print `moments/summary.csv`. If every pair has λ̂* ≥ 0.9, stop and report to the user.
- [ ] **Step 6: Sampling.** Append each pair's 20 lines (5 models × 4 w) to `sample_tasks.txt` once its moments exist, and submit those array indices.
  - If wall time is at risk of passing the one-day mark (the user's requirement), sample reps 1–3 first and add reps 4–5 if time allows.
- [ ] **Step 7: Analysis.** Submit `pair_plots.sh`. Print `best_lambda.csv`, `within_model.csv` and `tests.json`. Look at every figure, and fix layout problems before committing.
- [ ] **Step 8: Commit.** Commit `figures/celeba/mix_pairs/`, with a copy of `moments/summary.csv` and `gpu_hours.csv` (sacct elapsed per job), as "pairs: results". Report the GPU-hours against the 300 limit.

### Task 8: Write-up and review

- [ ] **Step 1: README.** Add a section "Mixing guidance across attribute pairs" after the Blond + Male section. Every number comes from a named file. Use log p(...) wording.
  - It covers: the pairs and judges (gate results, exclusions, spares used), λ̂* per pair (raw and `_sens`), the primary and secondary tests, best λ by w, the within-model counts, and the KID and hit-rate grids with links to the figures.
- [ ] **Step 2: Reviews.** Dispatch `analysis-reviewer` on the results and README, and `code-reviewer` on `git diff f5be494..HEAD -- celebaflow slurm tests`. Triage the findings, then fix or record each one.
- [ ] **Step 3: Final whole-branch review.** Run it for both studies (deferred from the first study), on the most capable model. Then finish the branch.

---

## Revision 2 (2026-12-05): m = 100 joint pools

Spec: "Revision 2" in `docs/superpowers/specs/2026-12-04-pair-ladder-design.md`. Every Global Constraint above still holds, with these changes: m = 100 for the new conditions, the condition is named `<pair>_m100`, and the pool seed is 1000·(30 + index in PAIRS) + rep.

### Task 9: m = 100 variants end to end

**Files:**
- Modify: `celebaflow/pair_sets.py`, `slurm/jobs/pair_moments.sh`, `celebaflow/pair_plots.py`
- Test: `tests/test_pair_sets.py`, `tests/test_pair_plots.py`

**Interfaces:**
- `pair_sets`:
  - `M_VARIANTS = {"m100": 100}`;
  - `condition_name(pair, variant=None) -> str` (`"black_smile"` or `"black_smile_m100"`);
  - `base_pair(condition) -> str` (strips a known `_m<k>` variant suffix);
  - `build_pair(pair, data, out_dir, variant=None)`.
- Variant pools:
  - written to `sets_dir(pair)/<pair>_m100_r<k>.npz`;
  - npz keys `condition="<pair>_m100"`, `m=100`, plus `n_ab_total` and `pair` as before;
  - seed 1000·(30 + PAIRS index) + rep;
  - val.npz is not rewritten;
  - CLI `--variant m100` appends `<pair> <pair>_m100_r<k>` lines to `ROOT/"sets"/"tasks.txt"` and adds rows to summary.csv.
- `pair_moments.sh <condition>`:
  - `--only <condition>`;
  - `--sets results/celeba/mix_pairs/sets/<base pair>`;
  - `--val_key moments`.
- `pair_plots`:
  - Analyse every condition present, main and `_m100`.
  - The judge, the gate and LOG_LIFT come from `base_pair(condition)`. A variant's judge-gate exclusion follows its base pair.
  - `kid_hit_grid.csv` and `moments.csv` gain `pair`, `condition` and `m` columns.
  - `moments.csv` adds `b2_sum`, `var_J_minus_cov` and `var_P_minus_cov`.
  - Figures are per condition, file names using the condition.
  - New figure `lambda_star_by_m.png`: λ̂* at m = 500 against m = 100 per pair (moment-derived only, with ±1.96 jackknife SE).
  - Nothing is computed from grid metrics to select or rank λ.
- `pair_mix_eval` and `bias_variance` need no change: condition comes from the model name, and paths come from the pair. Confirm with a test: `pair_paths("black_smile", "black_smile_m100_r2", 4)` points to `sets_dir("black_smile")/"black_smile_m100_r2.npz"`, and `parse_model_name("black_smile_m100_r2") == ("black_smile_m100", 2)`.

- [ ] Write failing tests:
  - variant pool sizes, keys and seeds, with seeds distinct from the main pools;
  - `base_pair`/`condition_name` round trip;
  - pair_plots on a synthetic tree with one main and one `_m100` condition writes both and `lambda_star_by_m.png`;
  - the `pair_paths`/`parse_model_name` check above.
- [ ] Implement.
- [ ] Run tests/test_pair_sets.py, tests/test_pair_plots.py and tests/test_pair_mix_eval.py in a job.
- [ ] Commit: "pairs: m=100 variants".

### Task 10: Run m = 100

Controller task.
1. Build the pools with `pair_sets.sh` (CPU), using the `--variant m100` path.
2. Submit training as one array over the 30 new tasks.txt lines, with --time 04:00:00.
3. A driver submits each condition's moments job, then its 5 per-model sampling jobs (8 h).
4. Run pair_plots and commit "pairs: m=100 results".
