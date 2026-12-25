"""Manufactured solutions with a KINK at the interface x_1 = 1/2: nonzero normal flux  Q(1/2) = D d_x u |_{x=1/2} != 0.

(The protocol solutions of ``manufactured.py`` have Q(1/2) = 0, hence u_x(1/2) = 0 on both sides: no kink.)

Flux   Q(x) = q0 + s1 (x - 1/2),   s1 = -4 q0 (mu_1 + mu_2)/(mu_1 - mu_2)   (mu_1 != mu_2),
profile phi(x) = int_0^x Q(y)/D(y) dy,   so that  D phi' = Q is continuous,  phi(0) = phi(1) = 0,
phi' jumps at 1/2 by  Q(1/2) (1/mu_2 - 1/mu_1).   q0 < 0 gives phi >= 0; phi is rescaled to max phi = 1.
The source (F0, F1) is the exact weak one, exactly as in ``manufactured.py`` (u* is the exact weak solution).
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial import Polynomial

from .manufactured import Manufactured1D, Manufactured2D, PiecewisePoly
from .problem import Box, Partition, Problem, make_manufactured  # noqa: F401


def kink_profile(mu, q0=-1.0):
    """Return phi, phi' (PiecewisePoly), the normalised flux Q(1/2) and the jump of phi' at 1/2."""
    mu1, mu2 = float(mu[0]), float(mu[1])
    assert abs(mu1 - mu2) > 1e-12, "kink profile needs two different diffusivities"
    s1 = -4.0 * q0 * (mu1 + mu2) / (mu1 - mu2)
    Q = Polynomial([q0 - 0.5 * s1, s1])
    P1 = (Q / mu1).integ(lbnd=0.0)
    c = P1(0.5)
    P2 = (Q / mu2).integ(lbnd=0.5) + c
    xs = np.linspace(0, 1, 20001)
    mx = max(np.abs(P1(xs[xs <= 0.5])).max(), np.abs(P2(xs[xs > 0.5])).max())
    P1, P2, Q1, Q2 = P1 / mx, P2 / mx, (Q / mu1) / mx, (Q / mu2) / mx
    assert abs(P2(1.0)) < 1e-10 * max(1.0, mx)
    phi = PiecewisePoly([(P1.coef, 0.0, 0.5), (P2.coef, 0.5, 1.0)])
    dphi = PiecewisePoly([(Q1.coef, 0.0, 0.5), (Q2.coef, 0.5, 1.0)])
    flux = float(q0 / mx)
    jump = flux * (1.0 / mu2 - 1.0 / mu1)
    return phi, dphi, flux, jump


class Kink1D(Manufactured1D):
    def __init__(self, mu, alpha, beta, lam, p=0.5, q=None, kind="smooth"):
        super().__init__(mu, alpha, beta, lam, p, q, kind)
        assert len(self.mu) == 2
        self.s, self.sp, self.flux, self.jump = kink_profile(self.mu)


class Kink2D(Manufactured2D):
    def __init__(self, mu, alpha, beta, lam, p=(0.5, 0.5), q=None, kind="smooth"):
        super().__init__(mu, alpha, beta, lam, p, q, kind)
        self.phi1, self.dphi1, self.flux, self.jump = kink_profile(self.mu)


def make_kink(d, mu, alpha=0.6, beta=0.5, lam=0.5, p=0.5, Dmin=None, Dmax=None):
    mu = np.atleast_1d(np.asarray(mu, float))
    if d == 1:
        ms = Kink1D(mu, alpha, beta, lam, p, 1.0 - p)
        box = Box((0.0,), (1.0,)); part = Partition(box, edges=[ms.edges]); pp, qq = (p,), (1.0 - p,)
    else:
        pp = (p, p) if np.isscalar(p) else tuple(p); qq = tuple(1.0 - v for v in pp)
        ms = Kink2D(mu, alpha, beta, lam, pp, qq)
        box = Box((0.0, 0.0), (1.0, 1.0)); part = Partition(box, edges=[ms.edges, np.array([0.0, 1.0])])
    pr = Problem(box, part, 1.0, alpha, beta, lam, pp, qq, ms.u0, ms, mu=mu,
                 Dmin=Dmin if Dmin is not None else float(mu.min()), Dmax=Dmax if Dmax is not None else float(mu.max()),
                 exact=ms.exact, exact_grad=ms.exact_grad,
                 name=f"kink{d}d_a{alpha}_b{beta}_p{p}_mu{'-'.join(f'{v:g}' for v in mu)}")
    pr.kink = dict(flux=ms.flux, jump=ms.jump)
    return pr
