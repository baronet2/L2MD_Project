import torch


def oracle_velocity(mix, cond):
    """Exact marginal velocity of p(x | cond) under x_t = (1 - t) x0 + t x1."""
    means, w, s = mix.means, mix.conditional_weights(cond), mix.sigma

    def v(x, t):
        var = (1 - t) ** 2 + t ** 2 * s ** 2
        diff = x[:, None, :] - t * means[None]
        r = torch.softmax(torch.log(w.clamp_min(1e-30))[None] - 0.5 * (diff ** 2).sum(-1) / var, dim=1)
        vk = means[None] + (t * s ** 2 - (1 - t)) / var * diff
        return (r[..., None] * vk).sum(1)

    return v
