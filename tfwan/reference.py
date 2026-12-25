"""Independent 1D reference solver: P1 finite elements in space (exact RL matrices) + L1 scheme in time.

It shares *no code* with the TF-WAN residual operator, so it is used (i) to cross-check the
manufactured solutions, (ii) to generate noise-free sensor data for the inverse problem without an
inverse crime, and (iii) for the output-least-squares / Levenberg-Marquardt baseline and for the
finite-difference sensitivities that define the identifiability index.

Space.  Uniform mesh, N elements, interior nodes 1..N-1, hat functions phi_i.
  a_D(u, v) = int D u' v' + lam * sum ( (p I_+ + q I_-) u', v' ).
  u' is piecewise constant, so with  G[e,j] = int_{x in e} int_{s in j, s<x} (x-s)^(alpha-1)/Gamma(alpha) ds dx
  (closed form through F(r) = r_+^(alpha+1)/(alpha(alpha+1)))  the dispersion matrix is
  K_RL = D1^T (p G + q G^T) D1  -- exact, no quadrature error.
Time.  L1 scheme on the uniform grid t_n = n tau:
  D_t^beta u^n ~ tau^-beta / Gamma(2-beta) * sum_{k=0}^{n-1} b_k (u^{n-k} - u^{n-k-1}),  b_k = (k+1)^(1-beta) - k^(1-beta).
Load.  <f(t_n), phi_i> = int F0 phi_i + F1 phi_i' with 4-point Gauss rules per element.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy.linalg import lu_factor, lu_solve

from .quadrature import gauss_legendre


class FEMReference1D:
    def __init__(self, prob, N=400, Nt=1000, n_q=4):
        assert prob.d == 1
        self.prob, self.N, self.Nt = prob, N, Nt
        lo, hi = prob.box.lo[0], prob.box.hi[0]
        self.lo, self.hi, self.h = lo, hi, (hi - lo) / N
        self.x = lo + self.h * np.arange(N + 1)
        self.tau = prob.T / Nt
        self.t = self.tau * np.arange(Nt + 1)
        a, b, h = prob.alpha, prob.beta, self.h
        m = prob.n_cells
        assert N % m == 0, "mesh must be aligned with the cells of D"
        self.cell_of_elem = np.repeat(np.arange(m), N // m)

        # mass matrix on interior nodes
        n = N - 1
        self.M = (h / 6.0) * (4.0 * np.eye(n) + np.eye(n, k=1) + np.eye(n, k=-1))
        # gradient: element e -> (u_{e+1} - u_e)/h with u_0 = u_N = 0
        Dfull = np.zeros((N, N + 1))
        idx = np.arange(N)
        Dfull[idx, idx] = -1.0 / h
        Dfull[idx, idx + 1] = 1.0 / h
        self.D1 = Dfull[:, 1:N]
        # RL element matrix G[e, j]
        F = lambda r: np.maximum(r, 0.0) ** (a + 1.0) / (a * (a + 1.0))
        x1 = (self.x[:-1])[:, None]
        x2 = (self.x[1:])[:, None]
        s1 = (self.x[:-1])[None, :]
        s2 = (self.x[1:])[None, :]
        G = (F(x2 - s1) - F(x2 - s2) - F(x1 - s1) + F(x1 - s2)) / math.gamma(a)
        self.G = G
        pp, qq = prob.p[0], prob.q[0]
        self.K_RL = self.D1.T @ (pp * G + qq * G.T) @ self.D1
        # L1 weights
        k = np.arange(Nt + 1, dtype=float)
        self.b = (k + 1) ** (1 - b) - k ** (1 - b)
        self.c = self.tau ** (-b) / math.gamma(2.0 - b)
        self._load = None
        self._cache = {}

    # ------------------------------------------------------------------
    def stiffness(self, mu):
        mu = np.asarray(mu, float)
        De = mu[self.cell_of_elem]
        K_D = self.D1.T @ (self.h * De[:, None] * self.D1)
        return K_D + self.prob.lam * self.K_RL

    def load_vectors(self):
        """F[n] for n = 0..Nt (n=0 unused), shape [Nt+1, N-1]; cached."""
        if self._load is not None:
            return self._load
        N, h = self.N, self.h
        xr, wr = gauss_legendre(4, 0.0, 1.0)
        xe = (self.x[:-1])[:, None] + h * xr[None, :]                    # [N, nq]
        X = torch.as_tensor(xe.reshape(-1, 1))
        phiL, phiR = 1.0 - xr, xr
        out = np.zeros((self.Nt + 1, N - 1))
        for n in range(1, self.Nt + 1):
            t = torch.full((X.shape[0],), float(self.t[n]), dtype=X.dtype)
            A = self.prob.source.F0(t, X).numpy().reshape(N, -1)
            B = self.prob.source.F1(t, X).numpy().reshape(N, -1)
            wq = h * wr[None, :]
            lL = ((A * phiL[None, :] + B * (-1.0 / h)) * wq).sum(1)
            lR = ((A * phiR[None, :] + B * (1.0 / h)) * wq).sum(1)
            r = np.zeros(N + 1)
            r[:-1] += lL
            r[1:] += lR
            out[n] = r[1:-1]
        self._load = out
        return out

    def u0_nodal(self):
        X = torch.as_tensor(self.x[1:-1, None])
        return self.prob.u0(X).numpy()

    # ------------------------------------------------------------------
    def solve(self, mu):
        """Nodal solution U[n, i] at times t_n, interior nodes x_1..x_{N-1}."""
        A = self.stiffness(mu)
        c = self.c
        lu = lu_factor(c * self.M + A)
        F = self.load_vectors()
        n_int = self.N - 1
        U = np.zeros((self.Nt + 1, n_int))
        dU = np.zeros((self.Nt, n_int))
        U[0] = self.u0_nodal()
        for n in range(1, self.Nt + 1):
            hist = self.b[1:n] @ dU[n - 2::-1][: n - 1] if n >= 2 else 0.0
            rhs = F[n] + c * (self.M @ (U[n - 1] - hist))
            U[n] = lu_solve(lu, rhs)
            dU[n - 1] = U[n] - U[n - 1]
        return U

    # ------------------------------------------------------------------
    def evaluate(self, U, t, x):
        """Piecewise-linear (space) / linear (time) interpolation of the nodal solution."""
        t = np.atleast_1d(t)
        x = np.atleast_1d(x)
        Uf = np.zeros((U.shape[0], self.N + 1))
        Uf[:, 1:-1] = U
        it = np.clip((t / self.tau).astype(int), 0, self.Nt - 1)
        w = (t - self.t[it]) / self.tau
        rows = (1 - w)[:, None] * Uf[it] + w[:, None] * Uf[it + 1]
        return np.stack([np.interp(x, self.x, r) for r in rows])

    def evaluate_pts(self, U, t, x):
        """Pointwise interpolation u_h(t_k, x_k) for arrays t, x of equal length."""
        t, x = np.asarray(t, float), np.asarray(x, float)
        Uf = np.zeros((U.shape[0], self.N + 1))
        Uf[:, 1:-1] = U
        it = np.clip((t / self.tau).astype(int), 0, self.Nt - 1)
        w = (t - self.t[it]) / self.tau
        ix = np.clip(((x - self.lo) / self.h).astype(int), 0, self.N - 1)
        s = (x - self.x[ix]) / self.h
        val = lambda n: (1 - s) * Uf[n, ix] + s * Uf[n, ix + 1]
        return (1 - w) * val(it) + w * val(it + 1)

    def sensor_matrix(self, centres, rho, n_q=400):
        """[S, N-1] matrix with (C u)_s = (1/|B_s|) int_{B_s} u dx for u = sum_i U_i phi_i."""
        xr, wr = gauss_legendre(n_q, 0.0, 1.0)
        S = len(centres)
        Cm = np.zeros((S, self.N - 1))
        for s, c in enumerate(centres):
            xs = (c - rho) + 2 * rho * xr
            ws = 2 * rho * wr / (2 * rho)
            hat = np.maximum(0.0, 1.0 - np.abs(xs[:, None] - self.x[None, 1:-1]) / self.h)
            Cm[s] = ws @ hat
        return Cm

    def forward_map(self, mu, centres, rho, obs_every):
        """G(mu) in R^{n_obs x S}: sensor averages at t_j = j*obs_every*tau, j = 1..Nt/obs_every."""
        U = self.solve(mu)
        Cm = self.sensor_matrix(centres, rho)
        return U[obs_every::obs_every] @ Cm.T
