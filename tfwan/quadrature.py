"""Quadrature rules for TF-WAN.

Three kinds of rules are used:

* ``CaputoRule``  - the weakly singular integral of the Caputo derivative of the trial function,
      int_0^1 (1-z)^(-beta) z^(gamma-1) h(z) dz / Gamma(1-beta),
  evaluated by Gauss-Jacobi (``mode='gj'``) or by Beta-distributed Monte Carlo
  (``mode='mc'``, used for the "Gauss-Jacobi versus Monte Carlo" ablation).
* ``RLRule``      - the Riemann-Liouville kernel integral
      int_0^1 (1-z)^(alpha-1) h(z) dz / Gamma(alpha)
  (after the substitution s = x_l + tau z), again 'gj' or 'mc'.
* time rules      - Gauss-Legendre (optionally graded towards t = 0) or MC.

All rules return torch tensors in the requested dtype/device.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy.special import roots_legendre


# --------------------------------------------------------------------------
# basic building blocks
# --------------------------------------------------------------------------
def _jacobi_golub_welsch(n: int, a: float, b: float):
    """Nodes/weights of the n-point Gauss-Jacobi rule on [-1,1] for the weight (1-y)^a (1+y)^b,
    a, b > -1, by Golub-Welsch.

    scipy.special.roots_jacobi divides by zero in its recurrence when a + b = -1, which is
    exactly the case of the Caputo weight (1-z)^(-beta) z^(beta-1) (a = -beta, b = beta-1).
    For n = 1 the factors (n + a + b) and (2n + a + b - 1) cancel; that cancellation is done
    analytically below.
    """
    s = a + b
    k = np.arange(n, dtype=float)
    den = (2 * k + s) * (2 * k + s + 2)
    if abs(s) > 1e-14:
        diag = (b * b - a * a) / den
    else:                                  # s = 0: alpha_0 = (b-a)/(s+2) by cancellation
        diag = np.where(k == 0, (b - a) / (s + 2.0), (b * b - a * a) / np.where(k == 0, 1.0, den))
    if n > 1:
        kk = np.arange(1, n, dtype=float)
        num = 4.0 * kk * (kk + a) * (kk + b)
        d1 = (2 * kk + s) ** 2 * (2 * kk + s + 1)
        # beta_k = num*(k+s) / (d1*(2k+s-1)); for k=1 and s=-1:  (k+s)/(2k+s-1) = 1 exactly
        ratio = np.where(np.abs(2 * kk + s - 1) < 1e-14, 1.0, (kk + s) / np.where(np.abs(2 * kk + s - 1) < 1e-14, 1.0, 2 * kk + s - 1))
        off = np.sqrt(num * ratio / d1)
    else:
        off = np.zeros(0)
    from scipy.linalg import eigh_tridiagonal
    x, V = eigh_tridiagonal(diag, off)
    mu0 = 2.0 ** (s + 1.0) * math.gamma(a + 1.0) * math.gamma(b + 1.0) / math.gamma(s + 2.0)
    return x, mu0 * V[0, :] ** 2


def gauss_jacobi_unit(n: int, a: float, b: float):
    """Nodes z in (0,1) and weights w with

        int_0^1 (1-z)^a z^b h(z) dz  ~=  sum_j w_j h(z_j).

    The rule on [-1,1] for (1-y)^a (1+y)^b is mapped with z = (1+y)/2, which contributes the
    factor 2^-(a+b+1) to the weights.
    """
    y, w = _jacobi_golub_welsch(n, a, b)
    return 0.5 * (1.0 + y), w * 2.0 ** (-(a + b + 1.0))


def gauss_legendre(n: int, lo: float, hi: float):
    y, w = roots_legendre(n)
    return 0.5 * (hi - lo) * (y + 1.0) + lo, 0.5 * (hi - lo) * w


def _t(a, dtype, device):
    return torch.as_tensor(np.asarray(a), dtype=dtype, device=device)


# --------------------------------------------------------------------------
# Caputo rule
# --------------------------------------------------------------------------
class CaputoRule:
    """Rule for  D_t^beta (t^gamma g)(t) = t^(gamma-beta) * sum_j w_j h_t(z_j),

        h_t(z) = gamma * g(tz) + t z g_t(tz).

    gamma = beta reproduces the Caputo formula of the trial function (prefactor 1).
    Weights contain the 1/Gamma(1-beta).
    """

    def __init__(self, beta: float, n: int = 16, gamma: float | None = None,
                 mode: str = "gj", dtype=torch.float64, device="cpu"):
        self.beta, self.n, self.mode = beta, n, mode
        self.gamma = beta if gamma is None else gamma
        self.dtype, self.device = dtype, device
        if mode == "gj":
            z, w = gauss_jacobi_unit(n, -beta, self.gamma - 1.0)
            w = w / math.gamma(1.0 - beta)
            self.z, self.w = _t(z, dtype, device), _t(w, dtype, device)
        elif mode == "mc":
            self.resample()
        else:
            raise ValueError(mode)

    def resample(self, generator: torch.Generator | None = None):
        """Importance sampling: Z ~ Beta(gamma, 1-beta) has density
        z^(gamma-1)(1-z)^(-beta)/B(gamma,1-beta)."""
        if self.mode != "mc":
            return
        d = torch.distributions.Beta(torch.tensor(self.gamma, dtype=self.dtype),
                                     torch.tensor(1.0 - self.beta, dtype=self.dtype))
        z = d.sample((self.n,)).to(self.device)
        z = z.clamp(1e-12, 1 - 1e-12)
        B = math.gamma(self.gamma) * math.gamma(1 - self.beta) / math.gamma(1 + self.gamma - self.beta)
        self.z = z
        self.w = torch.full((self.n,), B / self.n / math.gamma(1.0 - self.beta),
                            dtype=self.dtype, device=self.device)


# --------------------------------------------------------------------------
# Riemann-Liouville rule
# --------------------------------------------------------------------------
class RLRule:
    """(I_+^alpha w)(x) = tau^alpha * sum_j w_j * w(x_l + tau z_j),  tau = x - x_l,
    (I_-^alpha w)(x) = tau'^alpha * sum_j w_j * w(x_r - tau' z_j), tau' = x_r - x.
    Weights contain 1/Gamma(alpha)."""

    def __init__(self, alpha: float, n: int = 16, mode: str = "gj",
                 dtype=torch.float64, device="cpu"):
        self.alpha, self.n, self.mode = alpha, n, mode
        self.dtype, self.device = dtype, device
        if mode == "gj":
            z, w = gauss_jacobi_unit(n, alpha - 1.0, 0.0)
            w = w / math.gamma(alpha)
            self.z, self.w = _t(z, dtype, device), _t(w, dtype, device)
        elif mode == "mc":
            self.resample()
        else:
            raise ValueError(mode)

    def resample(self, generator=None):
        """Z ~ Beta(1, alpha): density alpha (1-z)^(alpha-1)."""
        if self.mode != "mc":
            return
        d = torch.distributions.Beta(torch.tensor(1.0, dtype=self.dtype),
                                     torch.tensor(self.alpha, dtype=self.dtype))
        self.z = d.sample((self.n,)).to(self.device).clamp(1e-12, 1 - 1e-12)
        self.w = torch.full((self.n,), 1.0 / (math.gamma(self.alpha + 1.0) * self.n),
                            dtype=self.dtype, device=self.device)


# --------------------------------------------------------------------------
# time rules
# --------------------------------------------------------------------------
@dataclass
class TimeRule:
    t: torch.Tensor   # [Nt]
    w: torch.Tensor   # [Nt]


def time_rule(T: float, n: int, mode: str = "gauss", grading: float = 1.0,
              dtype=torch.float64, device="cpu") -> TimeRule:
    """Quadrature in (0,T).

    gauss : Gauss-Legendre on xi in (0,1), t = T xi^grading  (grading>1 clusters
            nodes near t=0 where u_theta - u_0 ~ t^beta is least smooth).
    mc    : n uniform random points, weight T/n.
    """
    if mode == "gauss":
        xi, w = gauss_legendre(n, 0.0, 1.0)
        t = T * xi ** grading
        w = w * T * grading * xi ** (grading - 1.0)
        return TimeRule(_t(t, dtype, device), _t(w, dtype, device))
    if mode == "mc":
        t = T * torch.rand(n, dtype=dtype, device=device).clamp(1e-9, 1 - 1e-9)
        return TimeRule(t, torch.full((n,), T / n, dtype=dtype, device=device))
    if mode == "strat":
        # stratified (jittered) sampling of xi in (0,1), one point per stratum; t = T xi^grading.
        xi = ((torch.arange(n, dtype=dtype, device=device) + torch.rand(n, dtype=dtype, device=device)) / n
              ).clamp(1e-9, 1 - 1e-9)
        return TimeRule(T * xi ** grading, T * grading * xi ** (grading - 1.0) / n)
    raise ValueError(mode)
