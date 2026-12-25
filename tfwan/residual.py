"""Weak-residual density of the time-fractional diffusion-dispersion equation.

For a trial function w the weak residual is the functional

    <r(t), phi> = int_Omega  A(t,x) phi + B(t,x) . grad phi  dx ,

with
    A = D_t^beta w  -  F0,
    B = D_mu grad w + lam * ( (p_i I_{i,+} + q_i I_{i,-}) d_i w )_i  -  F1 ,

(the dispersion term is  sum_i ( (p_i I_+ + q_i I_-) d_i w , d_i phi )  by definition of A_alpha).
``ResidualOperator.density`` evaluates (A, B) at space-time points with
  * D_t^beta w by Gauss-Jacobi on the trial-function formula,
  * the RL integrals by the substitution s = x_l + tau z and Gauss-Jacobi in z.
"""
from __future__ import annotations

import math

import torch

from .quadrature import CaputoRule, RLRule


class ResidualOperator:
    def __init__(self, prob, gen, n_caputo=16, n_rl=16, caputo_mode="gj", rl_mode="gj"):
        self.prob, self.gen = prob, gen
        p0 = next(iter(gen.parameters())) if hasattr(gen, "parameters") and list(gen.parameters()) else None
        self.dtype = p0.dtype if p0 is not None else torch.float64
        self.device = p0.device if p0 is not None else "cpu"
        self.cap = CaputoRule(prob.beta, n_caputo, mode=caputo_mode, dtype=self.dtype, device=self.device)
        self.rl = RLRule(prob.alpha, n_rl, mode=rl_mode, dtype=self.dtype, device=self.device)
        self.lo = torch.tensor(prob.box.lo, dtype=self.dtype, device=self.device)
        self.hi = torch.tensor(prob.box.hi, dtype=self.dtype, device=self.device)

    # -- resample Monte-Carlo variants of the rules (no-op for Gauss-Jacobi) ----
    def resample(self):
        self.cap.resample()
        self.rl.resample()

    # -- u and its spatial gradient ---------------------------------------------
    def u_and_grad(self, t, X, create_graph=True):
        Xg = X.detach().clone().requires_grad_(True)
        u = self.gen(t, Xg)
        g = torch.autograd.grad(u.sum(), Xg, create_graph=create_graph)[0]
        return u, g

    # -- Caputo derivative
    def caputo(self, t, X):
        """D_t^beta u_theta(t, X) = sum_j w_j h_t(z_j),  h_t(z) = beta g(tz) + t z g_t(tz)."""
        n, d = X.shape
        z, w = self.cap.z, self.cap.w
        J = z.shape[0]
        tt = (t[:, None] * z[None, :]).reshape(-1)
        Xr = X[:, None, :].expand(n, J, d).reshape(-1, d)
        g, gt = self.gen.g_and_gt(tt, Xr)
        h = self.prob.beta * g + tt * gt
        return (w[None, :] * h.view(n, J)).sum(1) * t ** (self.cap.gamma - self.prob.beta)

    # -- dispersion  (p I_+ + q I_-)(d_i u) --------------------------------------
    def dispersion(self, t, X):
        n, d = X.shape
        z, w = self.rl.z, self.rl.w
        J = z.shape[0]
        alpha = self.prob.alpha
        out = []
        for i in range(d):
            li, hi = self.lo[i], self.hi[i]

            def dui(xs):
                Xr = X[:, None, :].expand(n, J, d).clone()
                Xr[:, :, i] = xs
                tr = t[:, None].expand(n, J).reshape(-1)
                _, g = self.u_and_grad(tr, Xr.reshape(-1, d))
                return g[:, i].view(n, J)

            acc = torch.zeros_like(t)
            if self.prob.p[i] != 0.0:
                tau = X[:, i] - li
                acc = acc + self.prob.p[i] * tau ** alpha * (w[None, :] * dui(li + tau[:, None] * z[None, :])).sum(1)
            if self.prob.q[i] != 0.0:
                tau = hi - X[:, i]
                acc = acc + self.prob.q[i] * tau ** alpha * (w[None, :] * dui(hi - tau[:, None] * z[None, :])).sum(1)
            out.append(acc)
        return torch.stack(out, dim=1)

    # -- residual density -------------------------------------------------------
    def density(self, t, X, cell, mu):
        """Returns (A [n], B [n,d], u [n]).  ``mu`` is a tensor of cell values (may require grad)."""
        u, gu = self.u_and_grad(t, X)
        A = self.caputo(t, X) - self.prob.source.F0(t, X)
        B = mu[cell][:, None] * gu + self.prob.lam * self.dispersion(t, X) - self.prob.source.F1(t, X)
        return A, B, u
