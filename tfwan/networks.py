"""Generator u_theta and discriminator test function omega*Phi_psi."""
from __future__ import annotations

import torch
import torch.nn as nn

_ACTS = {"tanh": torch.tanh, "softplus": nn.functional.softplus, "sin": torch.sin}


class MLP(nn.Module):
    """Fully connected network with ``depth`` hidden layers of width ``width``; scalar output."""

    def __init__(self, in_dim, width, depth, act="tanh", dtype=torch.float64):
        super().__init__()
        self.act = _ACTS[act]
        dims = [in_dim] + [width] * depth + [1]
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])
        for l in self.layers:
            nn.init.xavier_normal_(l.weight)
            nn.init.zeros_(l.bias)
        self.to(dtype)

    def forward(self, z):
        for l in self.layers[:-1]:
            z = self.act(l(z))
        return self.layers[-1](z).squeeze(-1)


class SpaceTimeNet(nn.Module):
    """N(t, x) with inputs affinely scaled to [-1, 1]^(1+d)."""

    def __init__(self, box, T, width, depth, act="tanh", dtype=torch.float64):
        super().__init__()
        d = box.d
        self.mlp = MLP(1 + d, width, depth, act, dtype)
        self.register_buffer("lo", torch.tensor(box.lo, dtype=dtype))
        self.register_buffer("hi", torch.tensor(box.hi, dtype=dtype))
        self.T = float(T)

    def raw(self, t, X):
        z = torch.cat([(2.0 * t / self.T - 1.0)[:, None], 2.0 * (X - self.lo) / (self.hi - self.lo) - 1.0], 1)
        return self.mlp(z)

    def omega(self, X):
        """prod_i (x_i - lo_i)(hi_i - x_i): positive inside, zero on the boundary."""
        return torch.prod((X - self.lo) * (self.hi - X), dim=1)


class Generator(SpaceTimeNet):
    """u_theta(t,x) = u0(x) + t^beta * omega(x) * N_theta(t,x)   ."""

    def __init__(self, prob, width=40, depth=6, act="tanh", dtype=torch.float64):
        super().__init__(prob.box, prob.T, width, depth, act, dtype)
        self.u0, self.beta = prob.u0, prob.beta

    def forward(self, t, X):
        return self.u0(X) + t ** self.beta * self.omega(X) * self.raw(t, X)

    def g_and_gt(self, t, X):
        """g = omega N and d_t g at (t, X); needed by the Caputo derivative (create_graph for training)."""
        t = t.detach().clone().requires_grad_(True)
        N = self.raw(t, X)
        Nt = torch.autograd.grad(N.sum(), t, create_graph=True)[0]
        om = self.omega(X)
        return om * N, om * Nt


class Discriminator(SpaceTimeNet):
    """v_psi(t,x) = omega(x) Phi_psi(t,x); the normalised test function of the discriminator is
    varphi = v / sqrt(||grad v||^2 + kappa0^2)  (the normalisation is done in the loss)."""

    def forward(self, t, X):
        return self.omega(X) * self.raw(t, X)
