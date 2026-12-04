# Naive Composition vs Joint Guidance in Flow Matching

- `toy_example/`: 2D Gaussian-mixture toy, produces `figures/poster_stacked.pdf`.
- `celebA/`: CelebA 64x64 Blond and Male experiment, produces `figures/poster_curve.pdf`.

```
pip install -r requirements.txt
```

Run every command from the repository root. Trained checkpoints are tracked in git; `celebA/checkpoints/flow.pt`
uses Git LFS (`git lfs pull`).

## Toy Example

From the tracked checkpoint:

```
python -m toy_example.plot                # figures/poster_stacked.{pdf,png}
```

From scratch, first retrain (about 5 min on CPU; overwrites `toy_example/model.pt`):

```
python -m toy_example.train
```

## CelebA

Download CelebA (`img_align_celeba.zip`, `list_attr_celeba.txt`, `list_eval_partition.txt`) into `data/celeba/`,
then preprocess and score every image with the attribute classifier:

```
python -m celebA.data                     # data/celeba/celeba64.npz
python -m celebA.classifier score         # data/celeba/clf_probs.npy
```

From the tracked checkpoints (requires a GPU):

```
python -m celebA.sample                   # runs/celeba/samples/
python -m celebA.evaluate                 # celebA/results.json
python -m celebA.plot                     # figures/poster_curve.{pdf,png}
```

`celebA/results.json` is tracked, so `python -m celebA.plot` alone redraws the figure.

From scratch:

```
python -m celebA.classifier train         # overwrites celebA/checkpoints/classifier.pt
python -m celebA.classifier score
python -m celebA.train --out runs/celeba/uncond --compile
python -m celebA.train --init runs/celeba/uncond/ckpt.pt --out runs/celeba/blond_male \
    --steps 20000 --lr 1e-4 --ema 0.999 --compile
python -m celebA.sample --ckpt runs/celeba/blond_male/ckpt.pt
python -m celebA.evaluate
python -m celebA.plot
```

Stage 1 trains an unconditional model. Stage 2 fine-tunes it with partially observed Blond and Male labels:
an image with both labels shows both with probability 0.3, otherwise only one.
