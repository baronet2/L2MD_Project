import torch

CLASSES = ["A", "B"]


class Mixture:
    """Three Gaussian blobs: A only at (1, 1), B only at (1, -1), A and B at (-1, 0)."""

    def __init__(self, p_ab=0.2, sigma=0.1):
        self.sigma = sigma
        self.means = torch.tensor([[1.0, 1.0], [1.0, -1.0], [-1.0, 0.0]])
        w = torch.tensor([1 - p_ab, 1 - p_ab, p_ab])
        self.weights = w / w.sum()
        self.labels = torch.tensor([[True, False], [False, True], [True, True]])

    def conditional_weights(self, cond):
        mask = torch.ones(len(self.means), dtype=torch.bool)
        for k in cond:
            mask &= self.labels[:, CLASSES.index(k)]
        w = self.weights * mask
        return w / w.sum()

    def sample(self, n, generator=None):
        idx = torch.multinomial(self.weights, n, replacement=True, generator=generator)
        x = self.means[idx] + self.sigma * torch.randn(n, 2, generator=generator)
        return x, idx

    def observed_labels(self, idx, p_joint):
        """A point with both labels shows both with prob p_joint, otherwise one at random."""
        full = self.labels[idx].float()
        reduce = (full.sum(1) > 1) & (torch.rand(len(idx)) >= p_joint)
        pick = (torch.rand(full.shape) * full).argmax(1, keepdim=True)
        one = torch.zeros_like(full).scatter_(1, pick, 1.0)
        return torch.where(reduce[:, None], one, full)


def labels_to_y(cond):
    return torch.tensor([float(k in cond) for k in CLASSES])
