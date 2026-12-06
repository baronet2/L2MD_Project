# CelebA flow matching

Compare various guided velocity fields for generating CelebA images at 64x64 with desired attributes.

## Setup

Run the commands from this directory (`cd celeba`) in a shell on a GPU node.

```bash
# LFS is necessary to get saved model checkpoints and results!
git lfs install
git lfs pull
# Unpack LFS saved results
python unpack.py
python -m pip install -r requirements.txt
```

## Generate figures from saved results

Run [figures.ipynb](figures.ipynb) top to bottom, or execute it from the command line.

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 figures.ipynb
```

## Reproduce everything from scratch

### 1. Prepare data and judges

Download the aligned and cropped images, attribute annotations, and official
train, validation, and test partitions. Place `img_align_celeba.zip`,
`list_attr_celeba.txt`, and `list_eval_partition.txt` in
`work/data/celeba/`. [Official CelebA downloads and terms](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html)

Download the `open_clip_pytorch_model.bin` file for the
`ViT-B-16` encoder with `laion2b_s34b_b88k` weights, then set
`CLIP_WEIGHTS` to the absolute path of that file. KID uses the pretrained
Inception weights loaded by `pytorch-fid`. [CLIP weights](https://huggingface.co/laion/CLIP-ViT-B-16-laion2B-s34B-b88K) · [Inception weights](https://github.com/mseitzer/pytorch-fid/releases/tag/fid_weights)

```bash
OUT=work/results/celeba
PAIRS=black_smile,bangs_smile,bangs_blond,bangs_male,male_wavy,blond_male
export CLIP_WEIGHTS=/absolute/path/to/open_clip_pytorch_model.bin

python data.py preprocess
python data.py pools-blond-male
python data.py pools-pairs --pairs "$PAIRS"
python data.py pools-pairs --pairs "$PAIRS" --variant m100
python judge.py clip
python judge.py pair_probe --pairs "$PAIRS"
```

### 2. Train the models

After preparing the training pools, train the unconditional stage-1 model.
Then fine-tune it on each pool. Preserve the order of the tasks files. Within
each study the line number is the fine-tuning seed.

```bash
python train_flow.py --out "$OUT/flow/uncond" --compile --snapshot_every 25000

for study in mix mix_pairs; do
  seed=0
  while read -r first second; do
    seed=$((seed + 1))
    sets="$OUT/$study/sets"
    model="$first"
    if [ "$study" = mix_pairs ]; then
      sets="$sets/$first"
      model="$second"
    fi
    python train_flow.py --pool "$sets/$model.npz" --val_sets "$sets/val.npz" \
      --out "$OUT/$study/models/$model" --init "$OUT/flow/uncond/ema_step0200000.pt" \
      --steps 20000 --lr 1e-4 --warmup 2000 --ema 0.99 --val_every 1000 --seed "$seed" --compile
  done < "$OUT/$study/sets/tasks.txt"
done
```

### 3. Compute guidance moments

```bash
python sample_flow.py moments
for pair in ${PAIRS//,/ }; do
  python sample_flow.py moments \
    --models_root "$OUT/mix_pairs/models" --out "$OUT/mix_pairs/moments" \
    --only "$pair,${pair}_m100" --sets "$OUT/mix_pairs/sets/$pair" --val_key moments
done
```

### 4. Evaluate models and generate the sample grids

```bash
while read -r model; do
  case "$model" in ref_*) continue ;; esac
  python sample_flow.py eval --model "$model" --save_samples 8 --compile
  python sample_flow.py eval --model "$model" --ws 1,2,4,8 \
    --lams 1.25,1.75,2,3,4 --n_tune 0 --save_samples 8 --compile \
    --out "$OUT/mix_extra/eval/$model"
done < "$OUT/mix/sets/tasks.txt"

while read -r pair model; do
  for w in 1 2 4 8; do
    python sample_flow.py eval --pair "$pair" --model "$model" --ws "$w" \
      --n_tune 0 --save_samples 8 --compile
  done
done < "$OUT/mix_pairs/sets/tasks.txt"

python sample_flow.py grid-samples --study blond_male
python sample_flow.py grid-samples --study pairs
python metrics.py kid-baseline
```

The sampler uses 100 Euler steps and fixed noise seeds. The grids show the
first five test draws from replicate 1. Run the notebook after these commands to export the figures.

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 figures.ipynb
```
