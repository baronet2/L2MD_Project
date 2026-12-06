import torch


def euler(v, x0, n_steps=200, return_traj=False):
    x, dt, traj = x0.clone(), 1.0 / n_steps, [x0.clone()]
    with torch.no_grad():
        for i in range(n_steps):
            x = x + dt * v(x, i * dt)
            if return_traj:
                traj.append(x.clone())
    return (x, torch.stack(traj)) if return_traj else x


def model_velocity(model, y):
    def v(x, t):
        with torch.no_grad():
            return model(x, torch.tensor(float(t)), y)
    return v


def compose(v_uncond, v_conds, weights):
    """Naive composition: v_u + sum_i w_i (v_i - v_u)."""
    def v(x, t):
        vu = v_uncond(x, t)
        return vu + sum(w * (vc(x, t) - vu) for vc, w in zip(v_conds, weights))
    return v


def assign(x, mix, n_sigma=4.0):
    """Index of the blob each point lands in, or -1 if off-support."""
    dmin, idx = torch.cdist(x, mix.means).min(1)
    return torch.where(dmin <= n_sigma * mix.sigma, idx, -1)
