# CelebA Label Independence (Steps 1–2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Tidy `celebaflow/` into a flat, readable package, then measure for every CelebA attribute group of size 2–4 (attributes present or absent) whether the joint label probability equals the product of single-label probabilities — in the label table, and under classifiers at several noise levels t.

**Architecture:** One flat package. `independence.py` holds both measurements (label table; classifiers). `classifier.py` trains one ResNet-50 per noise level t, all six in a single process on one GPU sharing each data batch; every model has 40 single-attribute outputs (product) and joint softmax outputs per attribute subset (joint). The t = 1 model is also the clean attribute judge used by the flow-matching experiments. A synthetic-label control measures the classifiers' error floor.

**Tech Stack:** Python 3.12, PyTorch + torchvision (ResNet-50), numpy, pandas, pytest; Slurm on Torch via a Singularity container.

**Branch:** `celeba-simon` (off `celeba`). Ethan's `celeba` branch is not modified.

**Spec:** No separate spec file (user prefers one file). The design agreed in conversation on 2026-11-05 is the "Design" section below.

## Design

**Question (user's):** for guided flow matching, how does the product p(x)·Πₐ p(a|x) (naive CFG composition) compare with the joint p(x)·p(S|x) (direct conditioning on the whole group S), with data, model, training and evaluation held fixed. This plan covers the two measurements that come first; flow matching (step 3) gets its own plan once these results are in.

- **Literal:** one attribute with one value, e.g. `Male=1` or `Male=0` (40 attributes → 80 literals).
- **Group S:** 2–4 literals on distinct attributes, e.g. `{Male=1, Eyeglasses=1, Gray_Hair=1, Bald=0}`. Its **attribute subset** T is the attributes alone; the 2^|T| groups on one T are its **cells**.
- **Step 1 (label table):** on the train split, for every group with ≥ 100 images, compare P(S) with Πₐ P(a). Report log lift = log P(S) − Σ log P(a), ranked by effect size, not p-values.
- **Step 2 (classifiers):** at noise level t (x_t = (1−t)·x₀ + t·x₁, x₀ ~ N(0, I); t = 1 is the clean image), compare the joint output p_t(S | x_t) with Πₐ p_t(a | x_t) on held-out test images. The per-image gap log p_t(S|x_t) − Σ log p_t(a|x_t) is exactly the term naive composition drops at w = 1; its x-gradient is naive guidance's score error.
- **Why t < 1:** independence at t = 1 does not carry to t < 1 (Gaussian counterexample, Task 2), and guidance acts at every t.
- **One classifier per t** (user's call): t ∈ {0.2, 0.4, 0.6, 0.8, 0.9, 1.0}. Each is a plain ResNet-50 trained on images noised to its own t — no t input.
- **Control:** retrain the six classifiers on labels sampled independently from the t = 1 classifier's single outputs. Those labels are conditionally independent given the clean image by construction, so the t = 1 gap they show is estimator error.
- **Non-goals now:** flow-matching experiments (step 3), MS COCO.

**Calls made by Claude (check these):**
- min support 100 training images for a group;
- step 1 on train; classifiers trained on train, checkpoint chosen on val, reported on test;
- joint outputs for all 780 pairs and all 9,880 triples, but only 2,000 of the 91,390 quadruple subsets (1,000 with the largest step-1 |log lift|, 1,000 uniformly random among the rest with a frequent cell) — all quadruples would need ~1.5M outputs;
- ResNet-50 with a 3×3 stride-1 first conv and no max-pool (64×64 input); outputs are one linear layer on the 2048-d features (~114k outputs, ~234M parameters);
- no horizontal-flip augmentation (keeps the control exact);
- the old ResNet-18 judge is replaced by the t = 1 ResNet-50, so rerunning Ethan's composition experiments will give somewhat different numbers.

## Target layout

```
flowtoy/                 2D toy (unchanged)
celebaflow/
  preprocess.py          raw CelebA zip -> data/celeba/celeba64.npz
  data.py                CelebA64 loader, label pairs, label observation
  unet.py                flow UNet + load_ema
  train_flow.py          flow training, stage 1 and 2 (stage-2 settings in code)
  sample.py              Euler sampling: generate(vfn, x0, ...)
  fid.py                 FID + stage-1 report figure
  composition.py         naive vs direct experiments (stage 2)
  classifier.py          per-t ResNet-50 classifiers: heads, training, caching, label sampling
  independence.py        steps 1 and 2: joint vs product (label table; classifiers)
slurm/run.sh             runs any command inside the container; used by every job
tests/                   test_<module>.py
```

Removed: `celebaflow/model.py`, `train.py`, `experiments.py`, `report_stage1.py` (renamed/merged); `slurm/*.sbatch` (replaced by `run.sh` + commands in the README).

## Global Constraints

- **Every CPU and GPU step runs as a Slurm job** (`srun` or `sbatch` with `slurm/run.sh`) — environment creation, preprocessing, pytest, training, evaluation. Login node: file edits, git, symlinks, Slurm commands only.
- Slurm: account `torch_pr_352_courant` (or `torch_pr_352_general`, whichever schedules sooner); never `--partition`; memory = measured MaxRSS × 1.25; ask the user which GPU types are acceptable before every GPU job (B200 is the proposal; the cu128 torch build covers Blackwell GPUs).
- GPU efficiency: several models per GPU in one process where they share data; GPU jobs log an nvidia-smi trace; mean utilisation < 80 % is reported to the user before the full run.
- Data: raw CelebA is read-only in `/scratch/sl11412/datasets/CelebA/`. `data/` → `/scratch/sl11412/projects/L2MD_Project/data`; `data/celeba/` holds symlinks to the three raw files plus derived files.
- Large outputs: `results/` → `/scratch/sl11412/projects/L2MD_Project/results`, gitignored. Only small JSON summaries are committed, under `figures/celeba/independence/`.
- Every result JSON and checkpoint records seed and command-line args; the environment and git commit are recorded by `capture_env.sh` as `env.txt` in the same output directory.
- Seed 0 unless a task says otherwise.
- Code style (user's): the straightforward version; comments only for non-obvious why; no edit-history comments.

## Review Focus

1. **Cell bit order disagreeing between step 1 and step 2** — one shared `cell_index` (Task 3); Task 5's zero-gap test goes through it.
2. **Rare cells on the test split** — summaries use only groups with `n_test ≥ 30` (Task 5 test).
3. **Leakage between splits** — classifiers train only on split 0; control labels for train and test are sampled separately (Task 4 test on `train_indices`).
4. **Noise endpoints** — `noisy(x1, t, x0)` must give pure noise at t = 0 and the clean image at t = 1 (Task 4 test).
5. **Step-1 output size** — up to ~1.5M candidate groups; filter by min support per k before building a DataFrame (Task 3 test with a count of exactly 100).

---

### Task 0: Project overlay, data links, run wrapper

A dedicated Singularity overlay with Miniforge, per the `cluster-environment` notes and the `setting-up-analysis-environments` skill (conda, committed `environment.yml`, `capture_env.sh` per run).

**Files:** Create `environment.yml`, `environment.lock.yml`, `slurm/make_overlay.sh`, `slurm/run.sh`; modify `.gitignore` (add `/data`, `/results`); create symlinks.

**Fixed values:**
- Image: `/share/apps/images/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif`
- Overlay: `/scratch/sl11412/torch_overlays/overlay-25GB-500K-l2md.ext3` (from `/share/apps/overlay-fs-ext3/overlay-25GB-500K.ext3.gz`)
- Miniforge at `/ext3/miniforge3`, activated by `/ext3/env.sh`; packages go in the `base` env.

**Interfaces:**
- `environment.yml` — channel `conda-forge`; `python=3.12, numpy, pandas, scipy, matplotlib, pillow, pytest, pip`; pip section: `--extra-index-url https://download.pytorch.org/whl/cu128`, `torch`, `torchvision`, `pytorch-fid` (CUDA 12.8 wheels include B200 kernels).
- `slurm/make_overlay.sh` — run as a CPU job: copy + gunzip the stock overlay; make `/upper` and `/work` writable for the user with `debugfs -w -R "set_inode_field <path> uid $(id -u)"` (and `gid`) on `/upper`, `/upper/ext3`, `/work`; inside `singularity exec --overlay <overlay>:rw <image>`: install Miniforge from the installer downloaded in Step 1, write `/ext3/env.sh` (sources `/ext3/miniforge3/etc/profile.d/conda.sh`, `conda activate base`), `conda env update -n base -f environment.yml`, `conda env export > environment.lock.yml`. Refuses to run if the overlay file already exists.
- `slurm/run.sh <cmd> [args...]` — `cd /home/sl11412/git_repos/L2MD_Project`; run `<cmd>` inside the image with the overlay mounted `:ro` after `source /ext3/env.sh`; export `CUDA_CACHE_PATH`, `TRITON_CACHE_DIR`, `TORCH_HOME` under `/scratch/sl11412/.cache`; if `CUDA_VISIBLE_DEVICES` is set, background `nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 60 > results/gpu-$SLURM_JOB_ID.csv`; arguments passed through with `printf '%q '`.
- Every run that writes results also writes `<out dir>/env.txt` with `~/.claude/skills/setting-up-analysis-environments/scripts/capture_env.sh` (inside the container). Python code therefore records only seed and args, not versions.

- [ ] **Step 1: Links and installer (login node: file operations and network I/O only)**

```bash
mkdir -p /scratch/sl11412/projects/L2MD_Project/{data/celeba,results} /scratch/sl11412/torch_overlays/installers
cd /home/sl11412/git_repos/L2MD_Project
ln -s /scratch/sl11412/projects/L2MD_Project/data data
ln -s /scratch/sl11412/projects/L2MD_Project/results results
for f in img_align_celeba.zip list_attr_celeba.txt list_eval_partition.txt; do
  ln -s /scratch/sl11412/datasets/CelebA/$f data/celeba/$f
done
wget -O /scratch/sl11412/torch_overlays/installers/Miniforge3-Linux-x86_64.sh \
  https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
```

- [ ] **Step 2: Write `environment.yml`, `slurm/make_overlay.sh`, `slurm/run.sh`** (as in Interfaces).

- [ ] **Step 3: Build the overlay (CPU job; ask the user first)**

```bash
sbatch --account=torch_pr_352_courant --cpus-per-task=4 --mem=24G --time=02:00:00 \
  --job-name=make_overlay --output=results/slurm-%x-%j.log slurm/make_overlay.sh
```
Expected: overlay file exists; `environment.lock.yml` lists torch with `+cu128`, torchvision, pandas, pytest, pytorch-fid. Record MaxRSS/Elapsed.

- [ ] **Step 4: Check the wrapper (CPU job)**: `srun --account=torch_pr_352_courant --cpus-per-task=1 --mem=2G --time=00:05:00 slurm/run.sh python -c "import torch, torchvision, pandas, pytorch_fid; print(torch.__version__, torch.cuda.get_arch_list())"` → version and an arch list containing `sm_100`.

- [ ] **Step 5: Commit** `environment.yml environment.lock.yml slurm/make_overlay.sh slurm/run.sh .gitignore` → `"Add project overlay environment and container run wrapper"`.

---

### Task 1: Reorganize `celebaflow/`

Behaviour-preserving except where listed. Each move is `git mv` so history follows the file.

**Files:**
- `git mv celebaflow/model.py celebaflow/unet.py`; move `load_ema` here from `fid.py`.
- Create `celebaflow/preprocess.py` from `data.py`'s `preprocess` + `main`; `data.py` keeps loading code.
- `data.py`: replace `PAIRS` + `LABEL_NAMES` with one `PAIRS = {"blond_male": [("Blond", "Blond_Hair", True), ("Male", "Male", True)], "glasses_female": [("Glasses", "Eyeglasses", True), ("Female", "Male", False)]}` (display name, attribute, value); `pair_agrees` raises `FileNotFoundError("data/celeba/clf_probs.npy missing: run python -m celebaflow.classifier --cache")` when the cache is absent.
- `git mv celebaflow/train.py celebaflow/train_flow.py`; stage-2 values move from `slurm/stage2.sbatch` into `STAGE2_DEFAULTS = {"steps": 20000, "lr": 1e-4, "ema": 0.999, "sample_every": 5000}`, applied when `--pair` is set and the flag was not given (argparse defaults `None`); `--clean` and `--compile` stay flags. Remove unused `--keep_joint`. Fix `build_labels` docstring (returns 5 values).
- `sample.py`: `generate(vfn, x0, n_steps=100, batch=500) -> Tensor` — no model argument, no dual mode; callers put models in eval mode.
- `git mv celebaflow/experiments.py celebaflow/composition.py`; filenames via one `re.sub(r"[^\w+]+", "_", name)`; keeps importing the judge from `classifier.py` (old ResNet-18 until Task 4).
- Merge `report_stage1.py` into `fid.py` as `report(run: Path, out: Path)` behind `--report`; its plot style is set locally (no import from `composition.py`). `git rm celebaflow/report_stage1.py`.
- `git rm slurm/*.sbatch`.
- Test: `tests/test_data.py`, `tests/test_unet.py`, `tests/test_sample.py`, `tests/test_preprocess.py`.

**Interfaces:**
- Produces (used by later tasks and step 3): `celebaflow.unet.UNet`, `celebaflow.unet.load_ema(path, dev) -> (model, ckpt)`, `celebaflow.data.CelebA64`, `PAIRS`, `to_float`, `to_uint8`, `celebaflow.sample.generate(vfn, x0, n_steps, batch)`, `celebaflow.sample.model_velocity(model, y)`.

- [ ] **Step 1: Write tests**

```python
def test_observed_labels_rules():
    full = torch.tensor([[1,1],[1,0],[0,1],[0,0]], dtype=torch.bool)
    assert (observed_labels(full, p_joint=1.0) == full.float()).all()
    y = observed_labels(full, p_joint=0.0)
    assert y[0].sum() == 1 and (y[1:] == full[1:].float()).all()

def test_unet_shape_and_label_init():
    m = UNet(n_labels=2, ch=32).eval()
    x, t = torch.randn(2,3,64,64), torch.rand(2)
    out0 = m(x, t, torch.zeros(2,2)); out1 = m(x, t, torch.ones(2,2))
    assert out0.shape == x.shape and torch.equal(out0, out1)   # label embedding starts at zero

def test_generate_zero_field():
    x0 = torch.randn(3,3,8,8)
    assert torch.equal(generate(lambda x, t: torch.zeros_like(x), x0, n_steps=10), x0)

def make_tiny_celeba(d):   # test helper
    with zipfile.ZipFile(d / "img_align_celeba.zip", "w") as z:
        for f in ["000001.jpg", "000002.jpg"]:
            buf = io.BytesIO(); Image.new("RGB", (178, 218), (200, 100, 50)).save(buf, "JPEG")
            z.writestr("img_align_celeba/" + f, buf.getvalue())
    (d / "list_attr_celeba.txt").write_text("2\nBlond_Hair Male\n000001.jpg 1 1\n000002.jpg -1 1\n")
    (d / "list_eval_partition.txt").write_text("000001.jpg 0\n000002.jpg 2\n")

def test_preprocess_tiny(tmp_path):
    make_tiny_celeba(tmp_path)
    preprocess(tmp_path, tmp_path / "c.npz")
    d = np.load(tmp_path / "c.npz")
    assert d["images"].shape == (2,64,64,3) and d["attrs"].tolist() == [[True, True], [False, True]]
    assert d["split"].tolist() == [0, 2]

def test_pair_agrees_missing_cache(tmp_path):
    make_tiny_celeba(tmp_path); preprocess(tmp_path, tmp_path / "c.npz")
    ds = CelebA64(tmp_path / "c.npz", "all")
    with pytest.raises(FileNotFoundError, match="--cache"):
        ds.pair_agrees("blond_male")
```

- [ ] **Step 2: Run, expect FAIL** (new names not present): `srun --account=torch_pr_352_courant --cpus-per-task=2 --mem=4G --time=00:15:00 slurm/run.sh pytest -q tests/`
- [ ] **Step 3: Do the moves and edits listed under Files.**
- [ ] **Step 4: Run, expect PASS** (same command). Also `slurm/run.sh python -c "import celebaflow.composition, celebaflow.train_flow, celebaflow.fid"` in the same job.
- [ ] **Step 5: Preprocess CelebA (CPU job; measuring run, ask the user first)**

```bash
sbatch --account=torch_pr_352_courant --cpus-per-task=2 --mem=24G --time=02:00:00 \
  --job-name=celeba_prep --output=results/slurm-%x-%j.log slurm/run.sh python -u -m celebaflow.preprocess
```
Expected: `data/celeba/celeba64.npz`, images `(202599, 64, 64, 3)`. Record `sacct ... MaxRSS,Elapsed`.

- [ ] **Step 6: Commit** `"Reorganize celebaflow into a flat package; split preprocessing; stage-2 defaults in code"`.

---

### Task 2: Numerical check of the Gaussian counterexample

**Files:** Create `flowtoy/gaussian_composition.py`; test `tests/test_gaussian_composition.py`.

**Interfaces:**
- Consumes: `flowtoy.analytic.gmm_velocity`, `flowtoy.sample.euler`, `flowtoy.sample.compose`.
- Produces: `naive_final_variance(sigma2: float, w: float, n: int = 200_000, n_steps: int = 2000, seed: int = 0) -> float`; `single_final_variance(sigma2, n, n_steps, seed) -> float`. Prior N(0, I₂); A, B observe x₁ with N(0, σ² I₂) noise at α = β = 0, so p(x|A) = p(x|B) = N(0, s² I₂), s² = σ²/(1+σ²). Each field is `gmm_velocity` with one component; returned variance is the mean over both coordinates.

- [ ] **Step 1: Tests**

```python
def test_single_condition_transports_correctly():
    assert abs(single_final_variance(1.0) - 0.5) < 0.005           # s^2

def test_naive_w1_matches_proof_not_target():
    v = naive_final_variance(1.0, 1.0)
    assert abs(v - 0.25) < 0.005 and abs(v - 1/3) > 0.05           # (s^2)^(2w) vs correct 1/3

def test_naive_w2():
    assert abs(naive_final_variance(1.0, 2.0) - 0.0625) < 0.003
```

- [ ] **Step 2–4: FAIL → implement → PASS** (`srun --account=torch_pr_352_courant --cpus-per-task=2 --mem=4G --time=00:10:00 slurm/run.sh pytest -q tests/test_gaussian_composition.py`).
- [ ] **Step 5: Commit** `"Numerically check naive composition variance in the Gaussian counterexample"`.

---

### Task 3: Step 1 — label table (`independence.py`, part 1)

**Files:** Create `celebaflow/independence.py`; test `tests/test_independence.py`.

**Interfaces:**
- Produces:
  - `cell_index(values: np.ndarray | torch.Tensor) -> same type, int64` — `(..., k)` bool → Σᵢ valueᵢ·2^i. The only definition of cell order.
  - `group_name(attr_names, subset: tuple[int, ...], cell: int) -> str` — e.g. `"Bald=0|Eyeglasses=1"` (bit i ↔ subset[i]).
  - `group_counts(attrs: np.ndarray (N,40) bool, k: int) -> tuple[np.ndarray (S,k), np.ndarray (S, 2**k)]` — all `itertools.combinations(range(n_attr), k)`, counts by `np.bincount(cell_index(...), minlength=2**k)`.
  - `label_table(attrs, attr_names, max_k: int = 4, min_count: int = 100) -> pd.DataFrame` — columns `k, subset, cell, name, n, p_joint, p_prod, log_lift, log_lift_se` with `log_lift_se = sqrt((1 - p_joint) / n)`; filters each k before building rows.
  - CLI `python -m celebaflow.independence labels --split train` → `results/celeba/independence/label_table.csv.gz` and `figures/celeba/independence/step1_summary.json` (per k: number of groups; |log_lift| quantiles 50/90/99; fraction with |log_lift| > 1.96·se; fraction with |log_lift| > log 2; top 20 by |log_lift| with n). Reads only the `attrs`, `attr_names`, `split` keys of the npz.

- [ ] **Step 1: Tests**

```python
ATTRS = np.array([[1,1,0],[1,0,0],[0,1,1],[0,0,1]], bool)

def test_cell_index_bit_order():
    assert cell_index(np.array([[1,0],[0,1],[1,1]], bool)).tolist() == [1, 2, 3]

def test_group_counts_pairs():
    subsets, counts = group_counts(ATTRS, 2)
    assert subsets.tolist() == [[0,1],[0,2],[1,2]] and counts[0].tolist() == [1,1,1,1]

def test_label_table_lift_exact():
    t = label_table(ATTRS, ["A","B","C"], max_k=2, min_count=1)
    assert t[t.name == "A=1|C=1"].empty
    row = t[t.name == "A=0|C=1"].iloc[0]
    assert row.n == 2 and np.isclose(row.log_lift, np.log(2))

def test_min_count_boundary_kept():
    attrs = np.zeros((200, 2), bool); attrs[:100] = True
    assert set(label_table(attrs, ["A","B"], max_k=2, min_count=100).name) == {"A=1|B=1", "A=0|B=0"}

def test_group_name():
    assert group_name(["A","B","C"], (0, 2), 2) == "A=0|C=1"
```

- [ ] **Step 2–4: FAIL → implement → PASS** (`srun ... slurm/run.sh pytest -q tests/test_independence.py`).
- [ ] **Step 5: Run step 1 (CPU job; measuring run, ask first)**: `sbatch --account=torch_pr_352_courant --cpus-per-task=2 --mem=16G --time=01:00:00 --job-name=step1 --output=results/slurm-%x-%j.log slurm/run.sh python -u -m celebaflow.independence labels --split train`. Read the printed summary numbers; record MaxRSS.
- [ ] **Step 6: Commit** code + `step1_summary.json` → `"Step 1: label-table joint vs product for groups of size 2-4"`.

---

### Task 4: Per-t ResNet-50 classifiers (`classifier.py`)

Replaces Ethan's ResNet-18 `classifier.py`.

**Files:** Rewrite `celebaflow/classifier.py`; modify `celebaflow/composition.py` (judge import); test `tests/test_classifier.py`.

**Interfaces:**
- Consumes: `cell_index`, `label_table` output (Task 3); `CelebA64`, `to_float` (Task 1).
- Produces:
  - `select_subsets(table, n_quad_top=1000, n_quad_random=1000, seed=0) -> dict[int, np.ndarray]` — k=2 all, k=3 all, k=4 top by max |log_lift| over the subset's frequent cells + uniform random among the remaining subsets with ≥1 frequent cell.
  - `class HeadLayout(subsets: dict[int, np.ndarray])`: `.n_logits` (= 40 + Σₖ Sₖ·2^k), `.split(logits) -> (Tensor (B,40), dict[k, Tensor (B,S_k,2**k)])`, `.to_json() / HeadLayout.from_json(s)`.
  - `make_classifier(n_logits: int) -> nn.Module` — `torchvision.models.resnet50(num_classes=n_logits)`, `conv1 = Conv2d(3, 64, 3, 1, 1, bias=False)`, `maxpool = Identity()`.
  - `noisy(x1, t: float, x0) -> Tensor` — (1−t)·x0 + t·x1.
  - `loss_fn(logits, attrs (B,40) bool, layout) -> Tensor` — BCE over singles + Σₖ mean-over-subsets cross-entropy on `cell_index(attrs[:, subsets_k])`.
  - `log_probs(logits, layout) -> (Tensor (B,40,2), dict[k, Tensor (B,S_k,2**k)])`.
  - `train_indices(split: np.ndarray) -> np.ndarray` (indices where split == 0).
  - `train(ts: list[float], labels: np.ndarray | None, name: str, steps: int, batch: int, lr: float, seed: int)` — one process, one model + AdamW + OneCycle per t; each step draws one batch of train indices and one x₀, then every model takes its own step on `noisy(x1, t, x0)` (bf16 autocast). Val loss (5,000 val images, fixed x₀ from seed 1) every 2,000 steps; keeps the best per t. Checkpoints `results/celeba/classifiers/<name>/t{t:.1f}.pt` with `state_dict, layout, t, step, val_loss, args, seed`; also `last.pt` per t for resuming after a timeout.
  - `load_classifier(name: str, t: float, dev="cuda") -> (net, layout, attr_names)`; `predict(net, layout, imgs_uint8, t=1.0, x0=None) -> Tensor (N,40)` single probabilities.
  - CLI: `python -m celebaflow.classifier --name celeba --ts 0.2,0.4,0.6,0.8,0.9,1.0 --steps 20000 --batch 256 --lr 1e-3`; `--labels path.npy` (replaces train-split attributes); `--cache` (writes `data/celeba/clf_probs.npy` from the t = 1 model, all splits); `--sample_ci_labels out.npy --split {train,test} --seed {0,1}`.
  - `sample_ci_labels(probs: np.ndarray (n,40), seed: int) -> np.ndarray bool` — independent Bernoulli per entry.
  - `composition.py` uses `load_classifier("celeba", 1.0)` + `predict` as the judge.

- [ ] **Step 1: Tests**

```python
def test_noisy_endpoints():
    x1, x0 = torch.rand(2,3,8,8)*2-1, torch.randn(2,3,8,8)
    assert torch.equal(noisy(x1, 0.0, x0), x0) and torch.equal(noisy(x1, 1.0, x0), x1)

def test_layout_split_and_json():
    lay = HeadLayout({2: np.array([[0,1],[0,2]]), 3: np.array([[0,1,2]])})
    s, j = lay.split(torch.zeros(5, lay.n_logits))
    assert lay.n_logits == 40 + 8 + 8 and s.shape == (5,40) and j[2].shape == (5,2,4) and j[3].shape == (5,1,8)
    assert HeadLayout.from_json(lay.to_json()).n_logits == lay.n_logits

def test_loss_uses_cell_index():
    lay = HeadLayout({2: np.array([[0,1]])})
    attrs = torch.zeros(1,40, dtype=torch.bool); attrs[0,0] = True            # cell 1
    logits = torch.full((1, lay.n_logits), -20.); logits[0, :40] = torch.where(attrs[0], 20., -20.)
    logits[0, 40 + 1] = 20.
    assert loss_fn(logits, attrs, lay) < 1e-3

def test_train_indices_only_train_split():
    assert train_indices(np.array([0,1,2,0,2,0], np.int8)).tolist() == [0,3,5]

def test_ci_labels_independent():
    y = sample_ci_labels(np.full((20000, 40), 0.3), seed=0)
    assert np.abs(y.mean(0) - 0.3).max() < 0.015
    t = label_table(y, [f"a{i}" for i in range(40)], max_k=2, min_count=100)
    assert t.log_lift.abs().max() < 0.15
```

- [ ] **Step 2–4: FAIL → implement → PASS** (`srun ... slurm/run.sh pytest -q tests/test_classifier.py`).

- [ ] **Step 5: GPU smoke job (ask the user for GPU types; propose B200)** — one job, run in order:
  1. `python -c "import torch; x=torch.randn(4096,4096,device='cuda'); print(torch.cuda.get_device_name(), (x@x).sum().item())"` — B200 kernel check. If it fails, stop and report the error.
  2. `python -m celebaflow.classifier --name smoke1 --ts 1.0 --steps 300`
  3. `python -m celebaflow.classifier --name smoke6 --ts 0.2,0.4,0.6,0.8,0.9,1.0 --steps 300`
  4. `python -m celebaflow.train_flow --out results/celeba/smoke_flow --steps 100 --sample_every 100 --ckpt_every 100` (checks Task 1 didn't break flow training).

```bash
sbatch --account=torch_pr_352_courant --gres=gpu:1 --constraint="<user-approved>" --cpus-per-task=8 --mem=64G \
  --time=01:00:00 --job-name=smoke --output=results/slurm-%x-%j.log slurm/run.sh bash -c "<1> && <2> && <3> && <4>"
```
  Record: s/step for 1 vs 6 models, peak GPU memory (`torch.cuda.max_memory_allocated` printed by `train`), mean GPU utilisation from the trace, MaxRSS. Report to the user: whether packing 6 models gives a speedup, and the derived full-run `--mem` (MaxRSS × 1.25) and `--time` (20,000 × s/step + 30 %).

- [ ] **Step 6: Full run** — `--name celeba` with all six t in one job on one GPU, resources from Step 5; watcher per the `managing-slurm-jobs` skill. Then a short GPU job: `--cache`.
- [ ] **Step 7: Commit** code → `"Per-t ResNet-50 classifiers with single and joint outputs"`.

---

### Task 5: Step 2 — classifiers (`independence.py`, part 2)

**Files:** Modify `celebaflow/independence.py`; test `tests/test_independence.py`.

**Interfaces:**
- Consumes: Task 4 (`load_classifier`, `log_probs`, `noisy`, `HeadLayout`), Task 3 table.
- Produces:
  - `group_log_probs(single_lp, joint_lp, k: int, subset_row: int, subset: tuple, cell: int) -> (Tensor (B,), Tensor (B,))` — (log p_joint(S), Σ log p(a)).
  - `evaluate(name: str, table, ts, split="test", seed=0) -> (by_group: DataFrame, by_subset: DataFrame)` — the same x₀ per image for every t (paired). `by_group`: `name, k, t, n_test, mean_gap_pos` (images having S), `mean_gap_all, abs_gap_pos`. `by_subset`: `k, subset, t, nll_joint, nll_prod, nll_diff` (prod − joint, mean −log p(true cell)), `nll_diff_lo, nll_diff_hi` (95 % paired bootstrap over images, 200 resamples, seed 0).
  - `score_error(name, groups: list[str], t: float, n=500, seed=0) -> DataFrame` — per group: mean ‖∇ₓ gap‖ / mean ‖∇ₓ log p_joint(S|x_t)‖ over n test images having S.
  - `summarize(by_group, by_subset, min_n_test=30) -> dict` — per k and t: `n_groups`, `abs_gap_median`, `abs_gap_p90`, fraction of subsets with `nll_diff_lo > 0`, median `nll_diff`.
  - CLI `python -m celebaflow.independence classifiers --name celeba [--labels_test path.npy]` → `results/celeba/independence/<name>/{by_group,by_subset}.csv.gz`, `score_error.csv` (top 50 groups by `abs_gap_pos` at t = 0.6) and `figures/celeba/independence/step2_<name>.json`. All six models are loaded at once and run on the same noised batch.

- [ ] **Step 1: Tests**

```python
def test_gap_zero_when_joint_equals_product():
    lay = HeadLayout({2: np.array([[0,1]])})
    single = torch.randn(3, 40)
    lp1 = torch.stack([F.logsigmoid(-single), F.logsigmoid(single)], -1)
    cells = [(0,0),(1,0),(0,1),(1,1)]                       # cell_index order
    joint = torch.stack([lp1[:,0,a] + lp1[:,1,b] for a, b in cells], -1)
    s, j = log_probs(torch.cat([single, joint], 1), lay)
    a, b = group_log_probs(s, j, 2, 0, (0,1), cell=3)
    assert torch.allclose(a, b, atol=1e-5)

def test_summary_min_test_count():
    by_group = pd.DataFrame({"name": ["a","b"], "k": [2,2], "t": [1.0,1.0], "n_test": [29,30],
                             "mean_gap_pos": [5.0,0.1], "mean_gap_all": [0.,0.], "abs_gap_pos": [5.0,0.1]})
    by_subset = pd.DataFrame({"k": [2], "subset": [(0,1)], "t": [1.0], "nll_joint": [0.], "nll_prod": [0.],
                              "nll_diff": [0.], "nll_diff_lo": [0.], "nll_diff_hi": [0.]})
    s = summarize(by_group, by_subset, min_n_test=30)
    assert s["k2"]["t1.0"]["n_groups"] == 1 and s["k2"]["t1.0"]["abs_gap_median"] == 0.1
```

- [ ] **Step 2–4: FAIL → implement → PASS.**
- [ ] **Step 5: Run (GPU; ask types; memory from Task 4).** Read the printed summary numbers.
- [ ] **Step 6: Commit** code + `step2_celeba.json` → `"Step 2: joint vs product under per-t classifiers"`.

---

### Task 6: Synthetic-label control

- [ ] **Step 1:** GPU job: `--sample_ci_labels` for train (seed 0) and test (seed 1) from the t = 1 `celeba` classifier.
- [ ] **Step 2:** Train `--name ci --labels results/celeba/classifiers/ci_labels_train.npy` (all six t, Task 4 resources).
- [ ] **Step 3:** Evaluate `classifiers --name ci --labels_test results/celeba/classifiers/ci_labels_test.npy`.
- [ ] **Step 4:** Commit `step2_ci.json` → `"Synthetic conditionally-independent label control"`.

Reading: at t = 1 the `ci` gaps and `nll_diff` measure estimator error; `celeba` gaps beyond them are evidence of dependence given the image. At t < 1 both may show gaps — the effect the Gaussian proof predicts.

---

### Task 6b: Figures

Load the `dataviz` skill before writing plotting code. All figures read the committed JSON summaries and the `results/` tables; nothing is recomputed. Every figure is paired with the printed numbers it shows (the numbers are the evidence; the figure is for reading).

**Files:** Create `celebaflow/independence_plots.py`; test `tests/test_independence_plots.py`; outputs in `figures/celeba/independence/`.

| File | Shows | Source |
|---|---|---|
| `fig0_gaussian_variance.png` | Final variance vs w (1–20) in the Gaussian model: simulated naive, theory (s²)^{2w}, single condition s², target σ²/(σ²+2w) | Task 2 functions |
| `fig1_label_lift.png` | Distribution of step-1 log lift per group size k = 2, 3, 4, with ±log 2 marked and the fraction beyond it | `label_table.csv.gz` |
| `fig2_gap_vs_t.png` | Median and 90th-percentile \|gap\| vs t per k, real labels vs control on the same axes | `by_group.csv.gz` (celeba, ci) |
| `fig3_joint_wins_vs_t.png` | Fraction of attribute subsets where the joint output beats the product beyond the bootstrap interval, vs t, real vs control | `by_subset.csv.gz` |
| `fig4_lift_vs_gap.png` | Step-1 log lift vs t = 1 gap per group, one panel per k | label table + `by_group` |
| `fig5_score_error_vs_t.png` | Relative guidance-direction error vs t for the top groups | `score_error.csv` (run at every t, not only 0.6) |
| `fig6_noise_levels.png` | 8 test images at each t, so readers see what each classifier sees | data + `noisy` |

**Interfaces:** one function per figure, `plot_<name>(tables..., out: Path) -> None`; CLI `python -m celebaflow.independence_plots` writes all of them.

- [ ] **Step 1:** Test: each `plot_*` called on a 5-row synthetic table writes a non-empty PNG (`tmp_path`).
- [ ] **Step 2–4:** FAIL → implement → PASS.
- [ ] **Step 5:** Generate (CPU job), print the numbers each figure shows, commit figures + code → `"Figures for label-independence results"`.

Task 5's `score_error` runs at every t in the grid (not only t = 0.6) so fig5 has data.

---

### Task 7: README and review

- [ ] **Step 1:** README: replace nothing in the flowtoy section; add "CelebA" with the package layout (one line per module), every command used (flow stage 1/2, FID, classifiers, independence) as `sbatch ... slurm/run.sh ...`, and a results table copied from the committed JSON summaries.
- [ ] **Step 2:** Run the `reviewing-work` skill (code readability; analysis: split leakage, `n_test` denominators, multiple comparisons across ~100k groups, bootstrap correctness).
- [ ] **Step 3:** Commit `"Document CelebA layout, commands and label-independence results"`.

---

**Next plan (not in scope):** step 3 — flow matching with product vs joint guidance on groups singled out by steps 1–2. Open question for the user: how to equalise how often the joint condition and each single label are seen in training.

Already decided for step 3 (user, 2026-11-05):
- **Guidance-weight sweep:** w from 1 to 20 for both the product (naive) and the joint sampler, e.g. {1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20}; the best w per method and group is chosen on one set of samples and reported on a separate one.
- **Generation quality:** classifier hit rate (t = 1 ResNet-50 judge) and FID/KID against real images of the group; KID where the group has few real images.
- **Velocity-field comparison:** v_naive − v_joint from the trained flow models, along sampling trajectories, alongside the classifier-based estimate from Task 5.
- **Figures:**
  - sample grids per group, same noise per column, rows: each individual attribute alone, product at its best w, joint at its best w, and real images of the group;
  - hit rate and KID/FID vs w per method;
  - hit rate vs KID (quality trade-off) per method;
  - velocity-field difference vs t.
- Still to agree: the rule for "best w" (e.g. best KID subject to a minimum hit rate, or report the whole trade-off curve).
