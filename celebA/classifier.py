import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision

from celebA.data import ATTRS, CelebA64, to_float


def make_net(n_out=40):
    net = torchvision.models.resnet18(num_classes=n_out)
    net.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    net.maxpool = nn.Identity()
    return net


def load_classifier(path, dev="cuda"):
    ck = torch.load(path, map_location=dev)
    net = make_net(len(ck["attr_names"])).to(dev)
    net.load_state_dict(ck["state_dict"])
    return net.eval(), ck["attr_names"]


@torch.no_grad()
def predict(net, imgs, batch=1000):
    """Sigmoid probabilities (N, 40) for uint8 images (N, 3, 64, 64)."""
    out = []
    for i in range(0, len(imgs), batch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(torch.sigmoid(net(to_float(imgs[i:i + batch].cuda())).float()))
    return torch.cat(out)


def train(args):
    torch.manual_seed(0)
    ds = CelebA64(args.data, "train")
    x, y = ds.images.cuda(), ds.attrs.float().cuda()
    net = make_net(y.shape[1]).cuda()
    steps = args.epochs * (len(x) // args.batch)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps)
    net.train()
    for s in range(steps):
        bi = torch.randint(0, len(x), (args.batch,), device="cuda")
        xb = to_float(x[bi])
        flip = torch.rand(args.batch, device="cuda") < 0.5
        xb = torch.where(flip[:, None, None, None], xb.flip(3), xb)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = nn.functional.binary_cross_entropy_with_logits(net(xb).float(), y[bi])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if s % 1000 == 0:
            print(f"step {s}/{steps}  loss {loss.item():.4f}", flush=True)
    torch.save({"state_dict": net.eval().state_dict(), "attr_names": ds.attr_names}, args.ckpt)


def score(args):
    """Cache classifier probabilities for every image and report validation F1 for Blond and Male."""
    net, names = load_classifier(args.ckpt)
    p = predict(net, CelebA64(args.data, "all").images).cpu().numpy().astype(np.float16)
    np.save(Path(args.data).with_name("clf_probs.npy"), p)

    val = CelebA64(args.data, "val")
    pred = val.clf_probs > 0.5
    for a in ATTRS:
        pa, ya = pred[:, names.index(a)], val.attrs[:, val.attr_names.index(a)]
        tp, fp, fn = (pa & ya).sum().item(), (pa & ~ya).sum().item(), (~pa & ya).sum().item()
        print(f"{a}: F1 {2 * tp / (2 * tp + fp + fn):.3f}  accuracy {(pa == ya).float().mean():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "score"])
    ap.add_argument("--data", default="data/celeba/celeba64.npz")
    ap.add_argument("--ckpt", default="celebA/checkpoints/classifier.pt")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    train(args) if args.cmd == "train" else score(args)


if __name__ == "__main__":
    main()
