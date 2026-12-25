"""Inverse-problem utilities (1D): sensors, noisy data, mu parametrisation, identifiability, LM baseline."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import least_squares

from .quadrature import gauss_legendre


@dataclass
class SensorSet:
    """S sensors, (C w)_i = |B_i|^-1 int_{B_i} w dx with B_i = (c_i - rho, c_i + rho)."""
    centres: np.ndarray
    rho: float
    n_q: int = 12

    def __post_init__(self):
        self.centres = np.asarray(self.centres, float)
        xr, wr = gauss_legendre(self.n_q, 0.0, 1.0)
        self.nodes = (self.centres[:, None] - self.rho) + 2 * self.rho * xr[None, :]   # [S, n_q]
        self.weights = np.broadcast_to(wr, self.nodes.shape).copy()                    # sum = 1 -> average

    @property
    def S(self):
        return len(self.centres)

    @property
    def C_obs(self):
        """C_obs = sqrt(S) |B|^(-1/2)."""
        return math.sqrt(self.S) / math.sqrt(2 * self.rho)

    def apply(self, gen, t_obs):
        """C u_theta(t_j) for all observation times: [n_obs, S] (differentiable)."""
        n, S, q = len(t_obs), self.S, self.n_q
        X = torch.as_tensor(self.nodes.reshape(-1, 1), dtype=torch.float64)
        w = torch.as_tensor(self.weights, dtype=torch.float64)
        X = X.repeat(n, 1)
        t = t_obs.repeat_interleave(S * q)
        u = gen(t, X).view(n, S, q)
        return (u * w[None]).sum(2)


@dataclass
class SensorSet2D:
    """S sensors in 2D, (C w)_s = |B_s|^-1 int_{B_s} w dx with the disks B_s = B_rho(c_s).

    Quadrature: Gauss-Legendre in the radius variable s = (r/rho)^2 (weight 1 for the uniform average over the disk)
    and the trapezoidal rule in the angle (spectrally accurate)."""
    centres: np.ndarray               # [S, 2]
    rho: float
    n_r: int = 6
    n_theta: int = 12

    def __post_init__(self):
        self.centres = np.asarray(self.centres, float).reshape(-1, 2)
        s, ws = gauss_legendre(self.n_r, 0.0, 1.0)
        th = 2 * math.pi * (np.arange(self.n_theta) + 0.5) / self.n_theta
        r = self.rho * np.sqrt(s)
        R, TH = np.meshgrid(r, th, indexing="ij")
        W = np.outer(ws, np.full(self.n_theta, 1.0 / self.n_theta)).ravel()
        off = np.stack([(R * np.cos(TH)).ravel(), (R * np.sin(TH)).ravel()], axis=1)       # [n_q, 2]
        self.nodes = self.centres[:, None, :] + off[None]                                   # [S, n_q, 2]
        self.weights = np.broadcast_to(W, self.nodes.shape[:2]).copy()                      # rows sum to 1
        self.n_q = self.nodes.shape[1]

    @property
    def S(self):
        return len(self.centres)

    @property
    def C_obs(self):
        """C_obs = sqrt(S) |B|^(-1/2),  |B| = pi rho^2."""
        return math.sqrt(self.S) / math.sqrt(math.pi * self.rho ** 2)

    def apply(self, gen, t_obs):
        """C u_theta(t_j): [n_obs, S] (differentiable)."""
        n, S, q = len(t_obs), self.S, self.n_q
        X = torch.as_tensor(self.nodes.reshape(-1, 2), dtype=torch.float64).repeat(n, 1)
        w = torch.as_tensor(self.weights, dtype=torch.float64)
        t = t_obs.repeat_interleave(S * q)
        return (gen(t, X).view(n, S, q) * w[None]).sum(2)

    def apply_fn(self, fn, t_obs):
        """C applied to a function fn(t, X) -> [n] (for example the exact solution): [n_obs, S] (numpy)."""
        t_obs = torch.as_tensor(t_obs, dtype=torch.float64)
        n, S, q = len(t_obs), self.S, self.n_q
        X = torch.as_tensor(self.nodes.reshape(-1, 2), dtype=torch.float64).repeat(n, 1)
        t = t_obs.repeat_interleave(S * q)
        with torch.no_grad():
            u = fn(t, X).view(n, S, q).numpy()
        return (u * self.weights[None]).sum(2)


class TimeObs:
    """Observation times t_j = j T/n_obs and the weights of the L^2(0,T) inner product."""

    def __init__(self, T, n_obs):
        self.T, self.n_obs = T, n_obs
        self.t = T * np.arange(1, n_obs + 1) / n_obs
        self.w = np.full(n_obs, T / n_obs)

    def norm(self, G):
        return math.sqrt(float(np.sum(self.w[:, None] * np.asarray(G) ** 2)))


def add_noise(G, tobs: TimeObs, delta, rng):
    """F = G + eps with ||eps||_{L^2(0,T;R^S)} = delta ||G|| exactly (Gaussian direction, rescaled),
    so that sigma_eps is attained.  Returns F and sigma_eps."""
    sigma = delta * tobs.norm(G)
    if delta == 0.0:
        return np.array(G), 0.0
    e = rng.standard_normal(np.shape(G))
    e *= sigma / tobs.norm(e)
    return np.asarray(G) + e, sigma


# ---- box parametrisation of mu (sigmoid) ---------------------------------------------
def mu_from_eta(eta, Dmin, Dmax):
    return Dmin + (Dmax - Dmin) * torch.sigmoid(eta)


def eta_from_mu(mu, Dmin, Dmax):
    z = (np.asarray(mu, float) - Dmin) / (Dmax - Dmin)
    z = np.clip(z, 1e-6, 1 - 1e-6)
    return np.log(z / (1 - z))


# ---- identifiability index --------------------------------------------------------------
def gram_matrix(Gfun, mu, tobs: TimeObs, eps=1e-4, central=True):
    """Gram(mu)_{kl} = (g_k, g_l)_{L^2(0,T;R^S)},  g_k ~ dG/dmu_k by finite differences of the
    forward solver (Gfun: mu -> [n_obs, S])."""
    mu = np.asarray(mu, float)
    m = len(mu)
    g = []
    G0 = None if central else Gfun(mu)
    for k in range(m):
        e = np.zeros(m)
        e[k] = eps
        if central:
            g.append((Gfun(mu + e) - Gfun(mu - e)) / (2 * eps))
        else:
            g.append((Gfun(mu + e) - G0) / eps)
    Gm = np.array([[np.sum(tobs.w[:, None] * g[k] * g[l]) for l in range(m)] for k in range(m)])
    return Gm


def sigma_min(Gm):
    return math.sqrt(max(float(np.linalg.eigvalsh(Gm)[0]), 0.0))


# ---- classical output least squares (Levenberg-Marquardt) baseline -------------------------
def lm_output_least_squares(Gfun, F, mu0, tobs: TimeObs, Dmin, Dmax, max_nfev=200):
    """min_mu || G(mu) - F ||_{L^2(0,T;R^S)}^2 over the box, by Levenberg-Marquardt on the
    sigmoid-reparametrised variable eta (method='lm' does not support bounds)."""
    sw = np.sqrt(tobs.w)[:, None]

    def res(eta):
        mu = Dmin + (Dmax - Dmin) / (1 + np.exp(-eta))
        return (sw * (Gfun(mu) - F)).ravel()

    sol = least_squares(res, eta_from_mu(mu0, Dmin, Dmax), method="lm", max_nfev=max_nfev, xtol=1e-10, ftol=1e-12)
    mu = Dmin + (Dmax - Dmin) / (1 + np.exp(-sol.x))
    return mu, {"nfev": int(sol.nfev), "cost": float(sol.cost)}
