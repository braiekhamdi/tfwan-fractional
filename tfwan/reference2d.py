"""Independent 2D reference solver: Q1 (bilinear) finite elements on a uniform N x N mesh + L1 scheme in time.

Used only to evaluate the solution map  mu -> u_mu  at neighbouring parameters (finite-difference sensitivities,
Gram matrix, identifiability index sigma_min); the data of the inverse problem come from the exact manufactured
solution.  It shares no code with the TF-WAN residual operator.

Tensor structure (D piecewise constant on layers in x1, hat functions phi_ij = a_i(x1) a_j(x2)):
  diffusion   sum_k mu_k ( Kx^k (x) M + Mx^k (x) K )           (k = layer, Kx^k / Mx^k: 1D P1 matrices on the elements of layer k)
  dispersion  lam ( Sx (x) M + M (x) Sy ),   S_i = D1^T (p_i G + q_i G^T) D1  (exact 1D Riemann-Liouville matrix, as in
              ``tfwan.reference``), because for tensor-product functions
              ((p I_+ + q I_-) d_1 u, d_1 v) = S_x[a, c] M_y[b, d].
  time        L1 scheme, D_t^beta u^n ~ tau^-beta/Gamma(2-beta) sum_k b_k (u^{n-k} - u^{n-k-1}).
  load        <f(t_n), phi_ij> = int F0 phi_ij + F1 . grad phi_ij  by n_q x n_q Gauss points per element.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy.linalg import lu_factor, lu_solve

from .quadrature import gauss_legendre


def _rl_matrix_1d(N, h, alpha, p, q, x):
    F = lambda r: np.maximum(r, 0.0) ** (alpha + 1.0) / (alpha * (alpha + 1.0))
    x1, x2 = x[:-1][:, None], x[1:][:, None]
    s1, s2 = x[:-1][None, :], x[1:][None, :]
    G = (F(x2 - s1) - F(x2 - s2) - F(x1 - s1) + F(x1 - s2)) / math.gamma(alpha)
    Dfull = np.zeros((N, N + 1))
    idx = np.arange(N)
    Dfull[idx, idx] = -1.0 / h
    Dfull[idx, idx + 1] = 1.0 / h
    D1 = Dfull[:, 1:N]
    return D1.T @ (p * G + q * G.T) @ D1


class FEMReference2D:
    def __init__(self, prob, N=16, Nt=100, n_q=3):
        assert prob.d == 2
        self.prob, self.N, self.Nt, self.n_q = prob, N, Nt, n_q
        m = prob.n_cells
        assert N % m == 0, "mesh must be aligned with the layers of D"
        self.h = 1.0 / N
        h = self.h
        self.x = h * np.arange(N + 1)
        self.tau = prob.T / Nt
        self.t = self.tau * np.arange(Nt + 1)
        a, b = prob.alpha, prob.beta
        n = N - 1
        self.n = n
        layer = np.repeat(np.arange(m), N // m)                       # layer of every element in x1

        def assemble(mask):
            K = np.zeros((N + 1, N + 1))
            M = np.zeros((N + 1, N + 1))
            for e in np.nonzero(mask)[0]:
                K[e:e + 2, e:e + 2] += np.array([[1, -1], [-1, 1]]) / h
                M[e:e + 2, e:e + 2] += h / 6.0 * np.array([[2, 1], [1, 2]])
            return K[1:-1, 1:-1], M[1:-1, 1:-1]

        self.Kl, self.Ml = zip(*[assemble(layer == k) for k in range(m)])
        self.K1 = sum(self.Kl)
        self.M1 = sum(self.Ml)
        self.Sx = _rl_matrix_1d(N, h, a, prob.p[0], prob.q[0], self.x)
        self.Sy = _rl_matrix_1d(N, h, a, prob.p[1], prob.q[1], self.x)
        self.M = np.kron(self.M1, self.M1)
        self.K_RL = np.kron(self.Sx, self.M1) + np.kron(self.M1, self.Sy)
        k = np.arange(Nt + 1, dtype=float)
        self.b = (k + 1) ** (1 - b) - k ** (1 - b)
        self.c = self.tau ** (-b) / math.gamma(2.0 - b)
        self._load = None

    def stiffness(self, mu):
        mu = np.asarray(mu, float)
        A = sum(mu[k] * (np.kron(self.Kl[k], self.M1) + np.kron(self.Ml[k], self.K1)) for k in range(len(mu)))
        return A + self.prob.lam * self.K_RL

    def load_vectors(self):
        """[Nt+1, (N-1)^2]; row 0 unused. Cached."""
        if self._load is not None:
            return self._load
        N, h, q = self.N, self.h, self.n_q
        xr, wr = gauss_legendre(q, 0.0, 1.0)
        ex, ey, qa, qb = np.meshgrid(np.arange(N), np.arange(N), np.arange(q), np.arange(q), indexing="ij")
        X = torch.as_tensor(np.stack([(h * (ex + xr[qa])).ravel(), (h * (ey + xr[qb])).ravel()], axis=1))
        wq = h * h * (wr[qa] * wr[qb])
        L = [1.0 - xr, xr]
        dL = [-1.0, 1.0]
        out = np.zeros((self.Nt + 1, (N - 1) ** 2))
        for nstep in range(1, self.Nt + 1):
            t = torch.full((X.shape[0],), float(self.t[nstep]), dtype=X.dtype)
            A = self.prob.source.F0(t, X).numpy().reshape(N, N, q, q)
            B = self.prob.source.F1(t, X).numpy().reshape(N, N, q, q, 2)
            r = np.zeros((N + 1, N + 1))
            for ca in (0, 1):
                for cb in (0, 1):
                    La, Lb = L[ca][None, None, :, None], L[cb][None, None, None, :]
                    loc = (wq * (A * La * Lb + B[..., 0] * dL[ca] / h * Lb + B[..., 1] * La * dL[cb] / h)).sum((2, 3))
                    r[ca:ca + N, cb:cb + N] += loc
            out[nstep] = r[1:-1, 1:-1].ravel()
        self._load = out
        return out

    def node_coords(self):
        """Interior nodes [(N-1)^2, 2] in the order of the unknowns (index i (N-1) + j)."""
        xi = self.x[1:-1]
        return np.stack(np.meshgrid(xi, xi, indexing="ij"), axis=-1).reshape(-1, 2)

    def u0_nodal(self):
        xi = self.x[1:-1]
        X = torch.as_tensor(np.stack(np.meshgrid(xi, xi, indexing="ij"), axis=-1).reshape(-1, 2))
        return self.prob.u0(X).numpy()

    def solve(self, mu):
        """Nodal solution U[n, i*(N-1)+j] at t_n."""
        A = self.stiffness(mu)
        c = self.c
        lu = lu_factor(c * self.M + A)
        F = self.load_vectors()
        U = np.zeros((self.Nt + 1, self.n ** 2))
        dU = np.zeros((self.Nt, self.n ** 2))
        U[0] = self.u0_nodal()
        for nstep in range(1, self.Nt + 1):
            hist = self.b[1:nstep] @ dU[nstep - 2::-1][: nstep - 1] if nstep >= 2 else 0.0
            rhs = F[nstep] + c * (self.M @ (U[nstep - 1] - hist))
            U[nstep] = lu_solve(lu, rhs)
            dU[nstep - 1] = U[nstep] - U[nstep - 1]
        return U

    def sensor_matrix(self, sensors):
        """[S, (N-1)^2]: (C u)_s = sum_q w_sq u_h(y_sq) for u_h = sum U_ij phi_ij (nodes y_sq of ``SensorSet2D``)."""
        xi = self.x[1:-1]
        S, q = sensors.nodes.shape[:2]
        Cm = np.zeros((S, self.n ** 2))
        for s in range(S):
            hx = np.maximum(0.0, 1.0 - np.abs(sensors.nodes[s, :, 0][:, None] - xi[None, :]) / self.h)
            hy = np.maximum(0.0, 1.0 - np.abs(sensors.nodes[s, :, 1][:, None] - xi[None, :]) / self.h)
            Cm[s] = np.einsum("q,qi,qj->ij", sensors.weights[s], hx, hy).ravel()
        return Cm

    def evaluate_pts(self, U, t, X):
        """u_h(t_k, X_k) (bilinear in space, linear in time) for arrays t [n], X [n,2]."""
        N, h = self.N, self.h
        Uf = np.zeros((U.shape[0], N + 1, N + 1))
        Uf[:, 1:-1, 1:-1] = U.reshape(-1, N - 1, N - 1)
        t = np.asarray(t, float)
        X = np.asarray(X, float)
        it = np.clip((t / self.tau).astype(int), 0, self.Nt - 1)
        w = (t - self.t[it]) / self.tau
        ix = np.clip((X[:, 0] / h).astype(int), 0, N - 1)
        iy = np.clip((X[:, 1] / h).astype(int), 0, N - 1)
        sx, sy = X[:, 0] / h - ix, X[:, 1] / h - iy

        def val(k):
            return ((1 - sx) * (1 - sy) * Uf[k, ix, iy] + sx * (1 - sy) * Uf[k, ix + 1, iy]
                    + (1 - sx) * sy * Uf[k, ix, iy + 1] + sx * sy * Uf[k, ix + 1, iy + 1])

        return (1 - w) * val(it) + w * val(it + 1)
