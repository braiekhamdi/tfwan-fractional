"""Error metrics and the independent computation of the dual-norm residual R (Prop. 3.1)."""
from __future__ import annotations

import math

import numpy as np
import torch

from .quadrature import gauss_legendre, time_rule


def make_eval_set(prob, n=20000, seed=12345):
    """Fixed space-time points drawn once before training (never used for training)."""
    if prob.d == 2:
        return make_grid_eval_set(prob)
    g = np.random.default_rng(seed)
    t = torch.as_tensor(prob.T * g.random(n), dtype=torch.float64)
    lo, hi = np.array(prob.box.lo), np.array(prob.box.hi)
    X = torch.as_tensor(lo + g.random((n, prob.d)) * (hi - lo), dtype=torch.float64)
    return t.clamp_min(1e-9), X


def make_grid_eval_set(prob, n_grid=101, n_times=10):
    """2D protocol test set, fixed before training: n_grid x n_grid spatial grid at t = 0.1, 0.2, ..., 1.0
    (ordering: time-major, then x1, then x2)."""
    lo, hi = prob.box.lo, prob.box.hi
    xs = [np.linspace(lo[i], hi[i], n_grid) for i in range(2)]
    G = np.stack(np.meshgrid(xs[0], xs[1], indexing="ij"), axis=-1).reshape(-1, 2)
    ts = prob.T * np.arange(1, n_times + 1) / n_times
    t = np.repeat(ts, len(G))
    X = np.tile(G, (n_times, 1))
    return torch.as_tensor(t, dtype=torch.float64), torch.as_tensor(X, dtype=torch.float64)


@torch.no_grad()
def _u(gen, t, X, chunk=20000):
    return torch.cat([gen(t[i:i + chunk], X[i:i + chunk]) for i in range(0, len(t), chunk)])


def relative_errors(gen, prob, eval_set):
    """Relative L2 error ||u_theta - u*||/||u*|| (and relative H1-seminorm error) on the fixed set."""
    t, X = eval_set
    with torch.no_grad():
        ut = _u(gen, t, X)
        ue = prob.exact(t, X)
    e_l2 = (torch.sum((ut - ue) ** 2) / torch.sum(ue ** 2)).sqrt().item()
    e_linf = (ut - ue).abs().max().item()
    out = {"rel_l2": e_l2, "linf": e_linf}
    if prob.exact_grad is not None:
        out["rel_h1"] = _rel_h1(gen, prob, t, X)
    return out


def _rel_h1(gen, prob, t, X, chunk=20000):
    num = den = 0.0
    for i in range(0, len(t), chunk):
        Xg = X[i:i + chunk].clone().requires_grad_(True)
        u = gen(t[i:i + chunk], Xg)
        g = torch.autograd.grad(u.sum(), Xg)[0].detach()
        ge = prob.exact_grad(t[i:i + chunk], X[i:i + chunk])
        num += ((g - ge) ** 2).sum().item()
        den += (ge ** 2).sum().item()
    return math.sqrt(num / den)


def h1_space_time_error(gen, prob, n_t=24, n_x=24, grading=2.0):
    """||u_theta - u*||_{L^2(0,T;H^1_0)} = (int_0^T ||grad(u_theta - u*)||^2 dt)^(1/2), by
    Gauss-Legendre in time (graded towards 0) and in space (per cell)."""
    from .geometry import gauss_rule
    tr = time_rule(prob.T, n_t, "gauss", grading)
    rule = gauss_rule(prob.partition, n_x)
    tot = 0.0
    for tk, wk in zip(tr.t, tr.w):
        t = torch.full((rule.n,), float(tk), dtype=torch.float64)
        Xg = rule.X.clone().requires_grad_(True)
        u = gen(t, Xg)
        g = torch.autograd.grad(u.sum(), Xg)[0].detach()
        ge = prob.exact_grad(t, rule.X)
        tot += float(wk) * float(((g - ge) ** 2).sum(1).mul(rule.W).sum())
    return math.sqrt(tot)


def l2_space_time_error(gen, prob, n_t=24, n_x=24, grading=2.0):
    from .geometry import gauss_rule
    tr = time_rule(prob.T, n_t, "gauss", grading)
    rule = gauss_rule(prob.partition, n_x)
    tot = 0.0
    with torch.no_grad():
        for tk, wk in zip(tr.t, tr.w):
            t = torch.full((rule.n,), float(tk), dtype=torch.float64)
            tot += float(wk) * float(((gen(t, rule.X) - prob.exact(t, rule.X)) ** 2 * rule.W).sum())
    return math.sqrt(tot)


def riesz_functional(prob, density_fn, n_t=24, n_fe=128, n_q=4, grading=2.0, chunk=1500):
    """(int_0^T || F(t) ||_{H^-1}^2 dt)^(1/2) for a space-time functional
    <F(t), phi> = int A phi + B phi' dx given by ``density_fn(t, X, cell) -> (A [n], B [n,1])``.

    For every t the functional is assembled against the P1 hat functions of a fine mesh aligned
    with the cells of D, the Riesz problem  -chi'' = F  is solved (Cholesky), and
    ||F(t)||_{H^-1}^2 = F^T K^-1 F.  The time integral uses a graded Gauss-Legendre rule.
    (Galerkin approximation: it converges from below as n_fe grows.)
    """
    if prob.d == 2:
        return _riesz_functional_2d(prob, density_fn, n_t=n_t, n_fe=n_fe, n_q=n_q, grading=grading, chunk=chunk)
    assert prob.d == 1
    m = prob.n_cells
    n_fe = m * int(math.ceil(n_fe / m))
    lo, hi = prob.box.lo[0], prob.box.hi[0]
    h = (hi - lo) / n_fe
    xr, wr = gauss_legendre(n_q, 0.0, 1.0)
    xe = lo + h * (np.arange(n_fe)[:, None] + xr[None, :])
    X = torch.as_tensor(xe.reshape(-1, 1))
    cell = prob.partition.cell_index(X)
    phiL, phiR = torch.as_tensor(1.0 - xr), torch.as_tensor(xr)
    wq = torch.as_tensor(h * wr)
    n_int = n_fe - 1
    dt = X.dtype
    K = (torch.diag(2.0 * torch.ones(n_int, dtype=dt)) - torch.diag(torch.ones(n_int - 1, dtype=dt), 1)
         - torch.diag(torch.ones(n_int - 1, dtype=dt), -1)) / h
    Kc = torch.linalg.cholesky(K)
    tr = time_rule(prob.T, n_t, "gauss", grading)
    total = 0.0
    for tk, wk in zip(tr.t, tr.w):
        As, Bs = [], []
        for i in range(0, X.shape[0], chunk):
            Xi = X[i:i + chunk]
            t = torch.full((Xi.shape[0],), float(tk), dtype=dt)
            A, B = density_fn(t, Xi, cell[i:i + chunk])
            As.append(A.detach())
            Bs.append(B.detach()[:, 0])
        A = torch.cat(As).view(n_fe, n_q)
        B = torch.cat(Bs).view(n_fe, n_q)
        lL = ((A * phiL + B * (-1.0 / h)) * wq).sum(1)
        lR = ((A * phiR + B * (1.0 / h)) * wq).sum(1)
        r = torch.zeros(n_fe + 1, dtype=dt)
        r[:-1] += lL
        r[1:] += lR
        r = r[1:-1]
        chi = torch.cholesky_solve(r[:, None], Kc)[:, 0]
        total += float(wk) * float(r @ chi)
    return math.sqrt(max(total, 0.0))


def riesz_R(op, prob, mu, **kw):
    """R(w, mu) = ||r(w, mu)||_{L^2(0,T;H^-1)} for the trial function held by ``op`` (Prop. 3.1),
    computed independently of the discriminator."""
    mu_t = torch.as_tensor(np.asarray(mu, float)) if not torch.is_tensor(mu) else mu.detach()

    def dens(t, X, cell):
        A, B, _ = op.density(t, X, cell, mu_t)
        return A, B

    return riesz_functional(prob, dens, **kw)


def source_norm(prob, **kw):
    """||f||_{L^2(0,T;H^-1)} for the source of the problem."""
    return riesz_functional(prob, lambda t, X, cell: (prob.source.F0(t, X), prob.source.F1(t, X)), **kw)


def _fe1d(N, h):
    """1D P1 mass and stiffness matrices on interior nodes of a uniform mesh with N elements."""
    n = N - 1
    M = (h / 6.0) * (4.0 * np.eye(n) + np.eye(n, k=1) + np.eye(n, k=-1))
    K = (2.0 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)) / h
    return M, K


def _riesz_functional_2d(prob, density_fn, n_t=10, n_fe=32, n_q=3, grading=2.0, chunk=3000):
    """2D version of ``riesz_functional`` on the unit-box with a Q1 mesh of n_fe x n_fe elements (aligned with the
    layers of D; n_fe even), 3x3 Gauss points per element.  ``density_fn(t, X, cell) -> (A [n], B [n, 2])``.
    R_h^2 = int_0^T b(t)^T K^-1 b(t) dt,  K = stiffness matrix of -Laplace,  b_i = <r(t), hat_i>.
    (Galerkin approximation: converges from below.)"""
    assert prob.d == 2 and n_fe % 2 == 0
    lo, hi = np.array(prob.box.lo), np.array(prob.box.hi)
    assert np.allclose(hi - lo, 1.0), "unit square expected"
    N, h, q = n_fe, 1.0 / n_fe, n_q
    xr, wr = gauss_legendre(q, 0.0, 1.0)
    ex = np.arange(N)
    # element-major points: e = i*N + j, local point k = a*q + b
    px = (ex[:, None] + xr[None, :]) * h                                   # [N, q]
    PX = np.broadcast_to(px[:, None, :, None], (N, N, q, q))
    PY = np.broadcast_to(px[None, :, None, :], (N, N, q, q))
    X = torch.as_tensor(np.stack([PX.reshape(-1), PY.reshape(-1)], 1))
    cell = prob.partition.cell_index(X)
    W2 = torch.as_tensor(np.outer(wr, wr).reshape(-1) * h * h)             # [q*q]
    a0, a1 = 1.0 - xr, xr
    basis = {0: a0, 1: a1}
    dt = X.dtype
    Mx, Kx = _fe1d(N, h)
    K = torch.as_tensor(np.kron(Kx, Mx) + np.kron(Mx, Kx))
    Kc = torch.linalg.cholesky(K)
    tr = time_rule(prob.T, n_t, "gauss", grading)
    total = 0.0
    n_el = N * N
    for tk, wk in zip(tr.t, tr.w):
        As, Bs = [], []
        for i in range(0, X.shape[0], chunk):
            Xi = X[i:i + chunk]
            t = torch.full((Xi.shape[0],), float(tk), dtype=dt)
            A, B = density_fn(t, Xi, cell[i:i + chunk])
            As.append(A.detach())
            Bs.append(B.detach())
        A = torch.cat(As).view(n_el, q, q)
        B = torch.cat(Bs).view(n_el, q, q, 2)
        r = torch.zeros(N + 1, N + 1, dtype=dt)
        Wq = W2.view(q, q)
        for a in (0, 1):
            for b in (0, 1):
                fx, fy = torch.as_tensor(basis[a]), torch.as_tensor(basis[b])
                phi = fx[:, None] * fy[None, :]
                dphx = (-1.0 if a == 0 else 1.0) / h * fy[None, :] * torch.ones(q, 1, dtype=dt)
                dphy = (-1.0 if b == 0 else 1.0) / h * fx[:, None] * torch.ones(1, q, dtype=dt)
                contrib = ((A * phi[None] + B[..., 0] * dphx[None] + B[..., 1] * dphy[None]) * Wq[None]).sum((1, 2))
                contrib = contrib.view(N, N)
                r[a:a + N, b:b + N] += contrib
        rv = r[1:-1, 1:-1].reshape(-1, 1)
        chi = torch.cholesky_solve(rv, Kc)
        total += float(wk) * float((rv * chi).sum())
    return math.sqrt(max(total, 0.0))
