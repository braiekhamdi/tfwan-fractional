"""Manufactured solutions with *closed-form* fractional terms.

The source is represented as an element of H^{-1} through a pair (F0, F1):

        <f, v> = int F0 v dx + int F1 . grad v dx .

For a prescribed smooth u* take

        F0 = D_t^beta u*,
        F1 = D_mu grad u* + lam * ((p_i I_+ + q_i I_-) d_i u*)_i ,

then u* is *exactly* the weak solution of the problem with this f (f in L^2(0,T;H^-1)
it contains a surface term on the interfaces of D_mu if
mu is not constant).  No strong form of the dispersion operator is needed.

Closed forms
  * D_t^beta (1 + t^kappa) = Gamma(kappa+1)/Gamma(kappa+1-beta) t^(kappa-beta)
  * Riemann-Liouville integrals of polynomials: exact Taylor expansion about x,
        int_a^x (x-s)^(alpha-1) p(s) ds
              = sum_n (-1)^n p^(n)(x)/n! [(x-a)^(alpha+n) - (x-b)^(alpha+n)]/(alpha+n).

1D profile  u*(t,x) = (1 + t^kappa) s(x),  s = 16 x^2 (1-x)^2, kappa = 1+beta
(smooth in time, protocol example) or kappa = beta (typical Caputo singularity).
"""
from __future__ import annotations

import math

import numpy as np
import torch
from numpy.polynomial import Polynomial


def _spow(base, mask, e):
    """base**e where mask else 0; safe for autograd (no inf * 0)."""
    b = torch.where(mask, base, torch.ones_like(base))
    return torch.where(mask, b ** e, torch.zeros_like(base))


class PolyOnInterval:
    """A single polynomial on [a, b] (zero outside, as required by the RL extension)."""

    def __init__(self, coeffs, a=0.0, b=1.0):
        self.c = np.asarray(coeffs, dtype=float)
        self.a, self.b = float(a), float(b)

    def taylor(self, n, x):
        """p^(n)(x)/n!"""
        out = torch.zeros_like(x)
        for m in range(n, len(self.c)):
            if self.c[m] != 0.0:
                out = out + self.c[m] * math.comb(m, n) * x ** (m - n)
        return out

    def __call__(self, x, deriv=0):
        return self.taylor(deriv, x) * math.factorial(deriv)

    def I_plus(self, x, alpha):
        tot = torch.zeros_like(x)
        ma, mb = x > self.a, x > self.b
        for n in range(len(self.c)):
            term = _spow(x - self.a, ma, alpha + n) - _spow(x - self.b, mb, alpha + n)
            tot = tot + ((-1.0) ** n) * self.taylor(n, x) * term / (alpha + n)
        return tot / math.gamma(alpha)

    def I_minus(self, x, alpha):
        tot = torch.zeros_like(x)
        mb, ma = x < self.b, x < self.a
        for n in range(len(self.c)):
            term = _spow(self.b - x, mb, alpha + n) - _spow(self.a - x, ma, alpha + n)
            tot = tot + self.taylor(n, x) * term / (alpha + n)
        return tot / math.gamma(alpha)

    def RL(self, x, alpha, p, q):
        return p * self.I_plus(x, alpha) + q * self.I_minus(x, alpha)


def _bump(power=2):
    """16 x^2 (1-x)^2 as Polynomial (max value 1 at x = 1/2)."""
    return 16.0 * Polynomial([0, 0, 1, -2, 1])


def cell_values(mu, x, edges):
    """mu_k for the cell containing x (torch)."""
    inner = torch.as_tensor(edges[1:-1], dtype=x.dtype, device=x.device)
    idx = torch.bucketize(x.detach().contiguous(), inner) if len(inner) else \
        torch.zeros(x.shape, dtype=torch.long, device=x.device)
    return torch.as_tensor(mu, dtype=x.dtype, device=x.device)[idx]


class _TimeMixin:
    def _init_time(self, beta, kind):
        self.beta = beta
        self.kappa = 1.0 + beta if kind == "smooth" else beta

    def _T(self, t):
        return 1.0 + t ** self.kappa

    def _DT(self, t):
        return math.gamma(self.kappa + 1) / math.gamma(self.kappa + 1 - self.beta) * t ** (self.kappa - self.beta)


class Manufactured1D(_TimeMixin):
    """u*(t,x) = (1 + t^kappa) s(x) on (0,1), D = mu_k on m uniform cells."""

    def __init__(self, mu, alpha, beta, lam, p=0.5, q=None, kind="smooth"):
        q = 1.0 - p if q is None else q
        self.mu = np.atleast_1d(np.asarray(mu, dtype=float))
        self.edges = np.linspace(0.0, 1.0, len(self.mu) + 1)
        self.alpha, self.lam, self.p, self.q = alpha, lam, p, q
        self._init_time(beta, kind)
        P = _bump()
        self.s = PolyOnInterval(P.coef)
        self.sp = PolyOnInterval(P.deriv().coef)

    def u0(self, X):
        return self.s(X[:, 0])

    def exact(self, t, X):
        return self._T(t) * self.s(X[:, 0])

    def exact_grad(self, t, X):
        return (self._T(t) * self.sp(X[:, 0]))[:, None]

    def F0(self, t, X):
        return self._DT(t) * self.s(X[:, 0])

    def F1(self, t, X):
        x = X[:, 0]
        D = cell_values(self.mu, x, self.edges)
        return (self._T(t) * (D * self.sp(x) + self.lam * self.sp.RL(x, self.alpha, self.p, self.q)))[:, None]


class PiecewisePoly:
    """Piecewise polynomial on consecutive intervals [a_k, b_k] (continuous or not), zero outside [a_0, b_last].
    ``__call__`` evaluates it (autograd-safe); ``RL`` evaluates (p I_+ + q I_-) on the whole interval by summing
    the exact Taylor formulas of the pieces (each piece extended by zero)."""

    def __init__(self, pieces):
        self.pieces = [PolyOnInterval(c, a, b) for (c, a, b) in pieces]

    def __call__(self, x, deriv=0):
        out = torch.zeros_like(x)
        last = len(self.pieces) - 1
        for k, P in enumerate(self.pieces):
            m = (x >= P.a) & ((x < P.b) | ((x <= P.b) if k == last else torch.zeros_like(x, dtype=torch.bool)))
            out = out + torch.where(m, P(x, deriv), torch.zeros_like(x))
        return out

    def RL(self, x, alpha, p, q):
        out = torch.zeros_like(x)
        for P in self.pieces:
            out = out + P.RL(x, alpha, p, q)
        return out


def layered_profile(mu, normalise=True):
    """phi1 for the layered diffusivity D = mu_1 on (0,1/2), mu_2 on (1/2,1) (protocol, case F2).

    Flux  Q(x) = x (x-1/2)(x-1)(1 + s (x-1/2)),  s = 15 (mu_2 - mu_1) / (4 (mu_1 + mu_2)),
    phi1(x) = int_0^x Q(y)/D(y) dy.  Then D phi1' = Q is continuous, Q(0)=Q(1/2)=Q(1)=0 and phi1(1)=0.
    Returns (phi1, phi1') as PiecewisePoly objects and the exact value phi1(1) (should be 0)."""
    mu1, mu2 = float(mu[0]), float(mu[1])
    s = 15.0 * (mu2 - mu1) / (4.0 * (mu1 + mu2))
    Q = Polynomial([0, 1]) * Polynomial([-0.5, 1]) * Polynomial([-1, 1]) * Polynomial([1 - 0.5 * s, s])
    P1 = (Q / mu1).integ(lbnd=0.0)
    c = P1(0.5)
    P2 = (Q / mu2).integ(lbnd=0.5) + c
    if normalise:   # the unnormalised phi1 has max ~ 3e-3; scale so that max|phi1| = 1 (a constant factor: all properties kept)
        xs = np.linspace(0, 1, 20001)
        mx = max(np.abs(P1(xs[xs <= 0.5])).max(), np.abs(P2(xs[xs > 0.5])).max())
        P1, P2, Q1, Q2 = P1 / mx, P2 / mx, (Q / mu1) / mx, (Q / mu2) / mx
    else:
        Q1, Q2 = Q / mu1, Q / mu2
    phi = PiecewisePoly([(P1.coef, 0.0, 0.5), (P2.coef, 0.5, 1.0)])
    dphi = PiecewisePoly([(Q1.coef, 0.0, 0.5), (Q2.coef, 0.5, 1.0)])
    return phi, dphi, float(P2(1.0))


class Manufactured2D(_TimeMixin):
    """u*(t,x1,x2) = (1 + t^kappa) phi1(x1) phi2(x2),  phi2 = 16 x^2 (1-x)^2 (protocol phi2 times 16, so that max phi2 = 1),  D = mu_k on layers in x1.

    * one cell (constant D): phi1 = phi2 (case F1);
    * two cells:             phi1 from the flux construction ``layered_profile`` (case F2), so that D phi1' is
      continuous and the source stays bounded.
    The source is the pair (F0, F1) of the weak form: F0 = D_t^beta u*, F1 = D grad u* + lam ((p_i I_+ + q_i I_-) d_i u*)_i
    (for the weak solution it is not necessary to write the strong form)."""

    def __init__(self, mu, alpha, beta, lam, p=(0.5, 0.5), q=None, kind="smooth"):
        q = tuple(1.0 - v for v in p) if q is None else q
        self.mu = np.atleast_1d(np.asarray(mu, dtype=float))
        assert len(self.mu) in (1, 2), "2D manufactured problem: one or two layers in x1"
        self.edges = np.linspace(0.0, 1.0, len(self.mu) + 1)
        self.alpha, self.lam, self.p, self.q = alpha, lam, p, q
        self._init_time(beta, kind)
        c2 = 16.0 * Polynomial([0, 0, 1, -2, 1])                       # 16 x^2 (1-x)^2  (= protocol phi2 up to the factor 16, max = 1)
        self.phi2 = PiecewisePoly([(c2.coef, 0.0, 1.0)])
        self.dphi2 = PiecewisePoly([(c2.deriv().coef, 0.0, 1.0)])
        if len(self.mu) == 1:
            self.phi1, self.dphi1 = self.phi2, self.dphi2
        else:
            self.phi1, self.dphi1, self.phi1_at_1 = layered_profile(self.mu)

    def u0(self, X):
        return self.phi1(X[:, 0]) * self.phi2(X[:, 1])

    def exact(self, t, X):
        return self._T(t) * self.phi1(X[:, 0]) * self.phi2(X[:, 1])

    def exact_grad(self, t, X):
        T = self._T(t)
        return torch.stack([T * self.dphi1(X[:, 0]) * self.phi2(X[:, 1]),
                            T * self.phi1(X[:, 0]) * self.dphi2(X[:, 1])], dim=1)

    def F0(self, t, X):
        return self._DT(t) * self.phi1(X[:, 0]) * self.phi2(X[:, 1])

    def F1(self, t, X):
        x, y = X[:, 0], X[:, 1]
        T = self._T(t)
        D = cell_values(self.mu, x, self.edges)
        fx = T * self.phi2(y) * (D * self.dphi1(x) + self.lam * self.dphi1.RL(x, self.alpha, self.p[0], self.q[0]))
        fy = T * self.phi1(x) * (D * self.dphi2(y) + self.lam * self.dphi2.RL(y, self.alpha, self.p[1], self.q[1]))
        return torch.stack([fx, fy], dim=1)


# =====================================================================================================
# 2D protocol solutions:  u*(t,x1,x2) = T(t) phi1(x1) phi2(x2),  T = 1 + t^(1+beta),  phi2 = x^2 (1-x)^2,
# layered diffusivity D = mu_1 (x1 < 1/2), mu_2 (x1 > 1/2).
#   flux  Q(x) = x (x-1/2)(x-1)(1 + s (x-1/2)),  s = 15 (mu_2-mu_1) / (4 (mu_1+mu_2)),
#   phi1(x) = int_0^x Q(y)/D(y) dy      =>  D phi1' = Q is continuous, phi1(0)=phi1(1)=0, phi1'(0)=phi1'(1)=0.
# For mu_1 = mu_2 (case F1) phi1 = phi2.
# =====================================================================================================
class PiecewisePoly:
    """Sum of polynomials living on consecutive intervals [a_k, b_k]; value/derivative and the exact
    Riemann-Liouville integrals (each piece is extended by zero outside its interval)."""

    def __init__(self, pieces):
        self.pieces = [(np.asarray(c, float), float(a), float(b)) for c, a, b in pieces]
        self.P = [PolyOnInterval(c, a, b) for c, a, b in self.pieces]

    def __call__(self, x, deriv=0):
        out = torch.zeros_like(x)
        for k, ((c, a, b), P) in enumerate(zip(self.pieces, self.P)):
            last = k == len(self.pieces) - 1
            m = (x >= a) & ((x <= b) if last else (x < b))
            out = torch.where(m, P(x, deriv), out)
        return out

    def deriv(self):
        return PiecewisePoly([(Polynomial(c).deriv().coef, a, b) for c, a, b in self.pieces])

    def RL(self, x, alpha, p, q):
        tot = torch.zeros_like(x)
        for P in self.P:
            tot = tot + P.RL(x, alpha, p, q)
        return tot


class ManufacturedProtocol2D(_TimeMixin):
    def __init__(self, mu, alpha, beta, lam, p=(0.5, 0.5), q=None, normalise=True):
        """normalise=True rescales phi1, phi2 to max 1 (u0 in [0,1], like the 1D problems); the protocol functions are
        multiplied by a constant, the source (F0, F1) is the exact one of the rescaled solution (linear problem)."""
        q = tuple(1.0 - v for v in p) if q is None else q
        self.mu = np.atleast_1d(np.asarray(mu, dtype=float))
        assert len(self.mu) == 2, "protocol solutions are built for two layers in x1"
        self.edges = np.array([0.0, 0.5, 1.0])
        self.alpha, self.lam, self.p, self.q = alpha, lam, p, q
        self._init_time(beta, "smooth")
        m1, m2 = self.mu
        phi2 = Polynomial([0, 0, 1, -2, 1]) * (16.0 if normalise else 1.0)
        self.phi2 = PolyOnInterval(phi2.coef)
        self.phi2p = PolyOnInterval(phi2.deriv().coef)
        if abs(m1 - m2) < 1e-14:
            self.phi1 = PolyOnInterval(phi2.coef)
            self.phi1p = PolyOnInterval(phi2.deriv().coef)
        else:
            s = 15.0 * (m2 - m1) / (4.0 * (m1 + m2))
            Q = Polynomial([0, 1]) * Polynomial([-0.5, 1]) * Polynomial([-1, 1]) * Polynomial([1 - 0.5 * s, s])
            I1 = Q.integ(lbnd=0.0) / m1                       # phi1 on [0, 1/2]
            c = I1(0.5)
            I2 = Q.integ(lbnd=0.5) / m2 + c                   # phi1 on [1/2, 1]
            sc = 1.0
            if normalise:
                xx = np.linspace(0, 1, 4001)
                sc = 1.0 / max(float(I1(xx[xx <= 0.5]).max()), float(I2(xx[xx > 0.5]).max()))
            I1, I2 = I1 * sc, I2 * sc
            self.phi1 = PiecewisePoly([(I1.coef, 0.0, 0.5), (I2.coef, 0.5, 1.0)])
            self.phi1p = self.phi1.deriv()
            self.phi1_end = float(I2(1.0))                    # must vanish (checked in the tests)

    def u0(self, X):
        return self.phi1(X[:, 0]) * self.phi2(X[:, 1])

    def exact(self, t, X):
        return self._T(t) * self.phi1(X[:, 0]) * self.phi2(X[:, 1])

    def exact_grad(self, t, X):
        T = self._T(t)
        return torch.stack([T * self.phi1p(X[:, 0]) * self.phi2(X[:, 1]),
                            T * self.phi1(X[:, 0]) * self.phi2p(X[:, 1])], dim=1)

    def F0(self, t, X):
        return self._DT(t) * self.phi1(X[:, 0]) * self.phi2(X[:, 1])

    def F1(self, t, X):
        x, y = X[:, 0], X[:, 1]
        T = self._T(t)
        D = cell_values(self.mu, x, self.edges)
        fx = T * self.phi2(y) * (D * self.phi1p(x) + self.lam * self.phi1p.RL(x, self.alpha, self.p[0], self.q[0]))
        fy = T * self.phi1(x) * (D * self.phi2p(y) + self.lam * self.phi2p.RL(y, self.alpha, self.p[1], self.q[1]))
        return torch.stack([fx, fy], dim=1)
