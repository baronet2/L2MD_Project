import math

import torch
import torch.nn as nn


class TimeEmbedding(nn.Module):
    def __init__(self, dim=32):
        super().__init__()
        self.register_buffer("freqs", torch.exp(torch.linspace(0, math.log(100.0), dim // 2)))

    def forward(self, t):
        a = t[:, None] * self.freqs[None] * 2 * math.pi
        return torch.cat([a.sin(), a.cos()], dim=-1)


class VelocityMLP(nn.Module):
    """v(x, t, y) with y multi-hot over labels (0 = unknown)."""

    def __init__(self, n_classes=2, hidden=256, depth=4, t_dim=32):
        super().__init__()
        self.temb = TimeEmbedding(t_dim)
        layers, d = [], 2 + t_dim + n_classes
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        layers.append(nn.Linear(d, 2))
        self.net = nn.Sequential(*layers)

    def forward(self, x, t, y):
        t = t.expand(x.shape[0]) if t.dim() == 0 else t
        y = y.expand(x.shape[0], -1) if y.dim() == 1 else y
        return self.net(torch.cat([x, self.temb(t), y], dim=-1))


def load_model(path):
    ck = torch.load(path, map_location="cpu")
    model = VelocityMLP()
    model.load_state_dict(ck["state_dict"])
    return model.eval(), ck["args"]
