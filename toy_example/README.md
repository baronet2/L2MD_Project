# Gaussian blob experiment

This experiment compares naive composition with joint guidance on a three-blob Gaussian mixture. The figure shows the data, samples from exact and learned velocity fields, and trajectories under the composed exact fields. The plots use a fixed random seed and the saved model in `model.pt`.

## Setup

Run these commands from this directory (`cd toy_example`) on a compute node. Install the dependencies listed in `requirements.txt` if needed.

```bash
pip install -r requirements.txt
```

## Generate figures from saved model

```bash
python plot.py
```

This writes [poster_stacked.pdf](figures/poster_stacked.pdf) and [poster_stacked.png](figures/poster_stacked.png).

## Train and generate figures from a new model

```bash
python train.py --out model_retrained.pt
python plot.py --ckpt model_retrained.pt --out figures/poster_stacked_retrained
```

Default training run uses 30,000 steps, batch size 2,048, and seed 0.
