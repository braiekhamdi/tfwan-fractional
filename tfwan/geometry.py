"""Box domain, tensor-product partition into cells Omega_k, and spatial rules."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from .quadrature import gauss_legendre


@dataclass
class Box:
    lo: tuple
    hi: tuple

    @property
    def d(self):
        return len(self.lo)

    @property
    def ell(self):
        return np.array(self.hi) - np.array(self.lo)

    @property
    def diam(self):
        return float(self.ell.max())

    @property
    def CP(self):
        """Poincare constant of the box, C_P = (pi^2 sum_i ell_i^-2)^(-1/2)."""
        return float((math.pi ** 2 * np.sum(self.ell ** -2.0)) ** -0.5)

    @property
    def volume(self):
        return float(np.prod(self.ell))


class Partition:
    """Tensor-product partition of a box into cells Omega_k (row-major order).

    ``cells`` gives the number of (uniform) cells per axis, or ``edges`` lists the
    breakpoints per axis explicitly.
    """

    def __init__(self, box: Box, cells: Sequence[int] | None = None,
                 edges: Sequence[Sequence[float]] | None = None):
        self.box = box
        if edges is None:
            cells = cells if cells is not None else (1,) * box.d
            edges = [np.linspace(box.lo[i], box.hi[i], cells[i] + 1) for i in range(box.d)]
        self.edges = [np.asarray(e, dtype=float) for e in edges]
        self.shape = tuple(len(e) - 1 for e in self.edges)
        self.n_cells = int(np.prod(self.shape))
        self.strides = [int(np.prod(self.shape[i + 1:])) for i in range(box.d)]
        vols = np.ones(1)
        for e in self.edges:
            vols = np.outer(vols, np.diff(e)).ravel()
        self.volumes = vols

    def cell_index(self, X: torch.Tensor) -> torch.Tensor:
        """Flat cell index of every point of X [n, d]."""
        idx = torch.zeros(X.shape[0], dtype=torch.long, device=X.device)
        for i, e in enumerate(self.edges):
            inner = torch.as_tensor(e[1:-1], dtype=X.dtype, device=X.device)
            ai = torch.bucketize(X[:, i].detach().contiguous(), inner) if len(inner) else \
                torch.zeros(X.shape[0], dtype=torch.long, device=X.device)
            idx = idx + ai * self.strides[i]
        return idx


@dataclass
class SpatialRule:
    X: torch.Tensor       # [n, d]
    W: torch.Tensor       # [n]  quadrature weights (sum = |Omega|)
    cell: torch.Tensor    # [n]  long, cell index of every node

    @property
    def n(self):
        return self.X.shape[0]


def gauss_rule(part: Partition, n_per_cell: int | Sequence[int] = 12,
               dtype=torch.float64, device="cpu") -> SpatialRule:
    """Tensor Gauss-Legendre rule, n_per_cell nodes per cell and axis.

    Deterministic and exact for polynomials; because every cell carries its own
    rule, the jumps of D_mu at cell interfaces never fall inside a panel.
    """
    d = part.box.d
    npc = [n_per_cell] * d if isinstance(n_per_cell, int) else list(n_per_cell)
    axes = []
    for i, e in enumerate(part.edges):
        xs, ws = [], []
        for a, b in zip(e[:-1], e[1:]):
            x, w = gauss_legendre(npc[i], a, b)
            xs.append(x), ws.append(w)
        axes.append((np.concatenate(xs), np.concatenate(ws)))
    grids = np.meshgrid(*[a[0] for a in axes], indexing="ij")
    wgrids = np.meshgrid(*[a[1] for a in axes], indexing="ij")
    X = np.stack([g.ravel() for g in grids], axis=1)
    W = np.prod(np.stack([g.ravel() for g in wgrids], axis=1), axis=1)
    Xt = torch.as_tensor(X, dtype=dtype, device=device)
    return SpatialRule(Xt, torch.as_tensor(W, dtype=dtype, device=device), part.cell_index(Xt))


def mc_rule(part: Partition, n_total: int, dtype=torch.float64, device="cpu") -> SpatialRule:
    """Stratified Monte-Carlo rule: n_k ~ n_total |Omega_k|/|Omega| uniform points in
    every cell (at least one), weight |Omega_k| / n_k."""
    d = part.box.d
    xs, ws = [], []
    for k in range(part.n_cells):
        mult = np.unravel_index(k, part.shape)
        lo = np.array([part.edges[i][mult[i]] for i in range(d)])
        hi = np.array([part.edges[i][mult[i] + 1] for i in range(d)])
        nk = max(1, int(round(n_total * part.volumes[k] / part.box.volume)))
        u = np.random.rand(nk, d)
        xs.append(lo + u * (hi - lo))
        ws.append(np.full(nk, part.volumes[k] / nk))
    X = torch.as_tensor(np.concatenate(xs), dtype=dtype, device=device)
    W = torch.as_tensor(np.concatenate(ws), dtype=dtype, device=device)
    return SpatialRule(X, W, part.cell_index(X))


def uniform_points(box: Box, n: int, dtype=torch.float64, device="cpu", seed=None) -> torch.Tensor:
    g = np.random.default_rng(seed)
    lo, hi = np.array(box.lo), np.array(box.hi)
    return torch.as_tensor(lo + g.random((n, box.d)) * (hi - lo), dtype=dtype, device=device)
