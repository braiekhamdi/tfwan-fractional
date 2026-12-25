"""Checks of the 2D protocol that need no training (protocol section 3)."""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy import integrate

from .geometry import gauss_rule
from .residual import ResidualOperator
from .quadrature import time_rule


class ExactAsGenerator(torch.nn.Module):
    """u* in the form expected by ResidualOperator: u = u0 + t^beta g,  g = (u* - u0)/t^beta."""

    def __init__(self, prob):
        super().__init__()
        self.prob = prob
        self.beta = prob.beta
        self.register_buffer("_dummy", torch.zeros(1, dtype=torch.float64))

    def forward(self, t, X):
        return self.prob.exact(t, X)

    def g_and_gt(self, t, X):
        t = t.detach().clone().requires_grad_(True)
        u = self.prob.exact(t, X)
        u0 = self.prob.u0(X)
        g = (u - u0) / t ** self.beta
        gt = torch.autograd.grad(g.sum(), t, create_graph=True)[0]
        return g, gt


def check_caputo(prob, n_pts=200, seed=0):
    """Gauss-Jacobi Caputo derivative of u* against the closed form Gamma(2+beta) t phi1 phi2."""
    g = np.random.default_rng(seed)
    t = torch.as_tensor(0.05 + 0.95 * g.random(n_pts))
    X = torch.as_tensor(g.random((n_pts, 2)))
    op = ResidualOperator(prob, ExactAsGenerator(prob), 16, 16)
    num = op.caputo(t, X)
    ref = prob.source.F0(t, X)                      # = Gamma(2+beta) t phi1 phi2
    return float((num - ref).abs().max() / ref.abs().max())


def check_rl(prob, n_pts=12, seed=1):
    """Closed-form RL integrals of the profile derivatives (used in the source F1) against adaptive scipy
    quadrature with a break point at the interface, both directions.  Relative error."""
    g = np.random.default_rng(seed)
    X = g.random((n_pts, 2)) * 0.9 + 0.05
    al, p, q, ms = prob.alpha, prob.p, prob.q, prob.source
    fun = [lambda s_: float(ms.phi1p(torch.as_tensor([s_], dtype=torch.float64))),
           lambda s_: float(ms.phi2p(torch.as_tensor([s_], dtype=torch.float64)))]
    cf = [lambda x: ms.phi1p.RL(torch.as_tensor(x, dtype=torch.float64), al, p[0], q[0]).numpy(),
          lambda x: ms.phi2p.RL(torch.as_tensor(x, dtype=torch.float64), al, p[1], q[1]).numpy()]
    err = 0.0
    scale = 0.0
    for i in range(2):
        for k in range(n_pts):
            xi = float(X[k, i])
            kw = dict(limit=400, epsabs=1e-13, epsrel=1e-13)
            br_l = [0.5] if (i == 0 and xi > 0.5) else None
            br_r = [0.5] if (i == 0 and xi < 0.5) else None
            plus = integrate.quad(lambda s_: (xi - s_) ** (al - 1) * fun[i](s_), 0.0, xi, points=br_l, **kw)[0] / math.gamma(al)
            minus = integrate.quad(lambda s_: (s_ - xi) ** (al - 1) * fun[i](s_), xi, 1.0, points=br_r, **kw)[0] / math.gamma(al)
            ref = p[i] * plus + q[i] * minus
            err = max(err, abs(float(cf[i](np.array([xi]))[0]) - ref))
            scale = max(scale, abs(ref))
    return err / scale


def check_gj_quadrature_kink(prob, n_pts=200, seed=2):
    """Relative error of the 16-node Gauss-Jacobi RL rule applied to u* (informative: for layered D the integrand
    phi1' has a kink at x1 = 1/2, which the rule does not resolve; smooth generators are not affected)."""
    return check_exact_rl(prob, n_pts, seed)


def check_exact_rl(prob, n_pts=200, seed=2):
    """Closed-form RL of the manufactured profile (used in F1) against the Gauss-Jacobi RL of u* (same thing, other route)."""
    g = np.random.default_rng(seed)
    X = torch.as_tensor(g.random((n_pts, 2)) * 0.98 + 0.01)
    t = torch.full((n_pts,), 0.4, dtype=torch.float64)
    op = ResidualOperator(prob, ExactAsGenerator(prob), 16, 16)
    num = op.dispersion(t, X)
    ms = prob.source
    T = ms._T(t)
    ref = torch.stack([T * ms.phi2(X[:, 1]) * ms.phi1p.RL(X[:, 0], prob.alpha, prob.p[0], prob.q[0]),
                       T * ms.phi1(X[:, 0]) * ms.phi2p.RL(X[:, 1], prob.alpha, prob.p[1], prob.q[1])], dim=1)
    return float((num - ref).abs().max() / ref.abs().max())


def check_residual_of_exact(prob, n_t=6, n_x=10, n_test=5, seed=3):
    """<r(u*), phi> for random smooth test functions v = omega * poly: it must be at quadrature-error level."""
    torch.manual_seed(seed)
    op = ResidualOperator(prob, ExactAsGenerator(prob), 16, 16)
    rule = gauss_rule(prob.partition, n_x)
    tr = time_rule(prob.T, n_t, "gauss", 2.0)
    mu = torch.as_tensor(prob.mu, dtype=torch.float64)
    vals, refs = [], []
    ws = [torch.randn(3, 2, dtype=torch.float64) for _ in range(n_test)]
    for tk in tr.t:
        t = torch.full((rule.n,), float(tk), dtype=torch.float64)
        A, B, _ = op.density(t, rule.X, rule.cell, mu)
        for k, w in enumerate(ws):
            X = rule.X.clone().requires_grad_(True)
            om = X[:, 0] * (1 - X[:, 0]) * X[:, 1] * (1 - X[:, 1])
            v = om * (1 + w[0, 0] * X[:, 0] + w[0, 1] * X[:, 1] + w[1, 0] * X[:, 0] * X[:, 1] + w[2, 0] * torch.sin(3 * X[:, 0]) * X[:, 1])
            gv = torch.autograd.grad(v.sum(), X)[0]
            integrand = (A.detach() * v.detach() + (B.detach() * gv).sum(1)) * rule.W
            vals.append(float(integrand.sum()))
            F0, F1 = prob.source.F0(t, rule.X), prob.source.F1(t, rule.X)
            refs.append(float((torch.abs(F0 * v.detach()) + (F1 * gv).abs().sum(1)).mul(rule.W).sum()))
    return float(np.max(np.abs(vals)) / np.max(refs))


def check_normalisation(prob, kappa0=1e-2, n_x=10, seed=4):
    """||grad phi_psi||_{L^2} = ||grad v|| / sqrt(||grad v||^2 + kappa0^2) < 1 for the untrained discriminator."""
    from .networks import Discriminator
    torch.manual_seed(seed)
    dis = Discriminator(prob.box, prob.T, 50, 8, "tanh", torch.float64)
    rule = gauss_rule(prob.partition, n_x)
    worst = 0.0
    for tk in (0.1, 0.5, 1.0):
        t = torch.full((rule.n,), tk, dtype=torch.float64)
        X = rule.X.clone().requires_grad_(True)
        gv = torch.autograd.grad(dis(t, X).sum(), X)[0]
        n2 = float((rule.W * (gv ** 2).sum(1)).sum())
        worst = max(worst, math.sqrt(n2 / (n2 + kappa0 ** 2)))
    return worst
