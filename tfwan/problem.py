"""Problem container and source terms."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import torch

from .geometry import Box, Partition


class ForceSource:
    """Classical source f in L^2: <f,v> = int f v   (F0 = f, F1 = 0)."""

    def __init__(self, f: Callable):
        self.f = f

    def F0(self, t, X):
        return self.f(t, X)

    def F1(self, t, X):
        return torch.zeros_like(X)


@dataclass
class Problem:
    """D_t^beta u - div(D_mu grad u) + lam A_alpha u = f   on Omega x (0,T),  u=0 on bdry, u(0)=u0."""
    box: Box
    partition: Partition
    T: float
    alpha: float
    beta: float
    lam: float                       # dispersion strength lambda_alpha
    p: tuple                         # left weights  p_i
    q: tuple                         # right weights q_i  (p_i + q_i = 1)
    u0: Callable                     # X [n,d] -> [n], torch-differentiable
    source: object                   # has F0(t,X) -> [n] and F1(t,X) -> [n,d]
    mu: Optional[np.ndarray] = None  # true / forward-problem cell values
    Dmin: float = 0.1
    Dmax: float = 10.0
    exact: Optional[Callable] = None
    exact_grad: Optional[Callable] = None
    name: str = ""

    @property
    def d(self):
        return self.box.d

    @property
    def n_cells(self):
        return self.partition.n_cells


def make_manufactured(d=1, mu=(1.0,), alpha=0.6, beta=0.5, lam=0.5, p=0.5, kind="smooth",
                      Dmin=None, Dmax=None) -> Problem:
    """Smooth manufactured problem on the unit box, D piecewise constant on strips in x_1."""
    from .manufactured import Manufactured1D, Manufactured2D
    mu = np.atleast_1d(np.asarray(mu, float))
    if d == 1:
        ms = Manufactured1D(mu, alpha, beta, lam, p, 1.0 - p, kind)
        box = Box((0.0,), (1.0,))
        part = Partition(box, edges=[ms.edges])
        pp, qq = (p,), (1.0 - p,)
    else:
        pp = (p, p) if np.isscalar(p) else tuple(p)
        qq = tuple(1.0 - v for v in pp)
        ms = Manufactured2D(mu, alpha, beta, lam, pp, qq, kind)
        box = Box((0.0, 0.0), (1.0, 1.0))
        part = Partition(box, edges=[ms.edges, np.array([0.0, 1.0])])
    return Problem(box, part, 1.0, alpha, beta, lam, pp, qq, ms.u0, ms, mu=mu,
                   Dmin=Dmin if Dmin is not None else float(mu.min()),
                   Dmax=Dmax if Dmax is not None else float(mu.max()),
                   exact=ms.exact, exact_grad=ms.exact_grad,
                   name=f"manuf{d}d_a{alpha}_b{beta}_mu{'-'.join(f'{v:g}' for v in mu)}_{kind}")


def make_classical(d=1, mu=(1.0,), alpha=0.6, beta=0.5, lam=0.5, p=0.5, amp=20.0,
                   Dmin=None, Dmax=None) -> Problem:
    """Classical source f(t,x) = amp (1 + t) sin(pi x), u0 = 16 x^2(1-x)^2 (1D).  With piecewise-constant D
    the solution has kinks at the interfaces and no closed form: errors are measured against the
    reference solver (see ``tfwan.reference``)."""
    assert d == 1, "classical source implemented for d = 1"
    import math as _m
    from .manufactured import PolyOnInterval, _bump
    mu = np.atleast_1d(np.asarray(mu, float))
    box = Box((0.0,), (1.0,))
    part = Partition(box, cells=(len(mu),))
    s = PolyOnInterval(_bump().coef)
    f = lambda t, X: amp * (1.0 + t) * torch.sin(_m.pi * X[:, 0])
    return Problem(box, part, 1.0, alpha, beta, lam, (p,), (1.0 - p,), lambda X: s(X[:, 0]), ForceSource(f), mu=mu,
                   Dmin=Dmin if Dmin is not None else float(mu.min()),
                   Dmax=Dmax if Dmax is not None else float(mu.max()),
                   name=f"classical1d_a{alpha}_b{beta}_mu{'-'.join(f'{v:g}' for v in mu)}")


def make_protocol2d(mu=(1.0, 1.0), alpha=0.5, beta=0.5, lam=1.0, p=0.5, Dmin=None, Dmax=None, normalise=True) -> Problem:
    """2D protocol problem on (0,1)^2, T = 1: u* = (1 + t^(1+beta)) phi1(x1) phi2(x2), D layered in x1."""
    from .manufactured import ManufacturedProtocol2D
    mu = np.atleast_1d(np.asarray(mu, float))
    pp = (p, p) if np.isscalar(p) else tuple(p)
    qq = tuple(1.0 - v for v in pp)
    ms = ManufacturedProtocol2D(mu, alpha, beta, lam, pp, qq, normalise=normalise)
    box = Box((0.0, 0.0), (1.0, 1.0))
    part = Partition(box, edges=[ms.edges, np.array([0.0, 1.0])])
    return Problem(box, part, 1.0, alpha, beta, lam, pp, qq, ms.u0, ms, mu=mu,
                   Dmin=Dmin if Dmin is not None else float(mu.min()),
                   Dmax=Dmax if Dmax is not None else float(mu.max()),
                   exact=ms.exact, exact_grad=ms.exact_grad,
                   name=f"proto2d_a{alpha}_b{beta}_p{p}_mu{'-'.join(f'{v:g}' for v in mu)}")
