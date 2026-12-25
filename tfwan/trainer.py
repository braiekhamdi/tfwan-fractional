"""TF-WAN training: alternating K_psi ascent / K_theta descent steps; optional joint identification of mu."""
from __future__ import annotations

import csv
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np
import torch

from .diagnostics import (h1_space_time_error, l2_space_time_error, make_eval_set, relative_errors,
                          riesz_R)
from .geometry import gauss_rule, mc_rule
from .inverse import SensorSet, TimeObs, mu_from_eta, eta_from_mu
from .networks import Discriminator, Generator
from .quadrature import time_rule
from .residual import ResidualOperator


@dataclass
class Config:
    # networks (Zang et al. 2020: 6x40 solution net, 8x50 test-function net)
    width_g: int = 40
    depth_g: int = 6
    width_d: int = 50
    depth_d: int = 8
    act_g: str = "tanh"
    act_d: str = "tanh"
    kappa0: float = 0.1               # kappa_0
    norm: str = "grad"                # 'grad' = ||grad v|| (default) | 'l2' = ||v|| (original WAN)
    # optimisation
    opt_g: str = "adam"
    lr_g: float = 1e-3
    opt_d: str = "adam"
    lr_d: float = 1e-3
    k_d: int = 1                      # discriminator ascent steps per iteration (K_psi)
    k_g: int = 1                      # generator descent steps per iteration (K_theta)
    adv_log: bool = True              # ascend log(L_res) (same maximiser, better scaled gradient)
    lr_decay: float = 0.01            # cosine decay of both learning rates to lr*lr_decay
    n_iter: int = 5000
    # sampling / quadrature
    n_t: int = 16                     # stratified random time points per iteration
    t_grading: float = 1.0
    n_x_per_cell: int = 24            # Gauss-Legendre nodes per cell
    n_caputo: int = 16
    n_rl: int = 16
    # inverse problem
    lam_data: float = 10.0            # assimilation weight lambda
    lr_mu: float = 1e-2               # slowest time scale
    mu_start: int = 0                 # iteration at which mu starts to be updated
    clip: float = 0.0                 # gradient-norm clipping of the generator (and mu); 0 = off (default, as in all reported runs)
    # bookkeeping
    log_every: int = 100
    riesz_every: int = 500
    riesz_nfe: int = 16               # 2D: elements per axis of the Q1 mesh used for the logged R (training log)
    riesz_nt: int = 8                 # 2D: Gauss points in time for the logged R
    eval_n: int = 20000
    seed: int = 0
    dtype: str = "float64"


def _opt(name, params, lr):
    if name == "adam":
        return torch.optim.Adam(params, lr=lr)
    if name == "adagrad":
        return torch.optim.Adagrad(params, lr=lr)
    raise ValueError(name)


class Trainer:
    def __init__(self, prob, cfg: Config, inverse: Optional[dict] = None, device="cpu"):
        """inverse = dict(sensors=SensorSet, tobs=TimeObs, F=array [n_obs,S], mu0=array, mu_true=array)."""
        self.prob, self.cfg, self.inv = prob, cfg, inverse
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        dt = getattr(torch, cfg.dtype)
        self.gen = Generator(prob, cfg.width_g, cfg.depth_g, cfg.act_g, dt).to(device)
        self.dis = Discriminator(prob.box, prob.T, cfg.width_d, cfg.depth_d, cfg.act_d, dt).to(device)
        self.op = ResidualOperator(prob, self.gen, cfg.n_caputo, cfg.n_rl)
        self.rule = gauss_rule(prob.partition, cfg.n_x_per_cell, dtype=dt, device=device)
        self.eval_set = make_eval_set(prob, cfg.eval_n)
        self.opt_g = _opt(cfg.opt_g, self.gen.parameters(), cfg.lr_g)
        self.opt_d = _opt(cfg.opt_d, self.dis.parameters(), cfg.lr_d)
        if inverse is None:
            self.mu = torch.as_tensor(np.asarray(prob.mu, float), dtype=dt)
            self.eta = None
        else:
            self.eta = torch.nn.Parameter(torch.as_tensor(eta_from_mu(inverse["mu0"], prob.Dmin, prob.Dmax), dtype=dt))
            self.opt_mu = torch.optim.Adam([self.eta], lr=cfg.lr_mu)
            self.tobs_t = torch.as_tensor(inverse["tobs"].t, dtype=dt)
            self.tobs_w = torch.as_tensor(inverse["tobs"].w, dtype=dt)
            self.F = torch.as_tensor(inverse["F"], dtype=dt)
        self.history = []
        self.t0 = None

    # ---- current mu -------------------------------------------------------------
    def current_mu(self):
        if self.eta is None:
            return self.mu
        return mu_from_eta(self.eta, self.prob.Dmin, self.prob.Dmax)

    # ---- pieces of the loss ---------------------------------------------------------
    def _nodes(self):
        c = self.cfg
        tr = time_rule(self.prob.T, c.n_t, "strat", c.t_grading, dtype=self.rule.X.dtype)
        Nt, Nx = len(tr.t), self.rule.n
        t = tr.t.repeat_interleave(Nx)
        X = self.rule.X.repeat(Nt, 1)
        cell = self.rule.cell.repeat(Nt)
        return tr, Nt, Nx, t, X, cell

    def _disc_terms(self, t, X, Nt, Nx, create_graph):
        """v = omega Phi, grad v, and the squared norm  S2(t) = ||.||^2 + kappa0^2  per time point."""
        Xg = X.clone().requires_grad_(True)
        v = self.dis(t, Xg)
        gv = torch.autograd.grad(v.sum(), Xg, create_graph=create_graph)[0]
        W = self.rule.W[None, :]
        if self.cfg.norm == "grad":
            S2 = (W * (gv ** 2).sum(1).view(Nt, Nx)).sum(1) + self.cfg.kappa0 ** 2
        else:   # 'l2'
            S2 = (W * (v ** 2).view(Nt, Nx)).sum(1) + self.cfg.kappa0 ** 2
        return v, gv, S2

    def _pairing(self, A, B, v, gv, Nt, Nx):
        integrand = A * v + (B * gv).sum(1)
        return (self.rule.W[None, :] * integrand.view(Nt, Nx)).sum(1)

    # ---- one outer iteration -------------------------------------------------------
    def step(self, it):
        c = self.cfg
        tr, Nt, Nx, t, X, cell = self._nodes()
        mu = self.current_mu().detach()

        # (1) discriminator ascent on fixed residual density
        with torch.enable_grad():
            A, B, _ = self.op.density(t, X, cell, mu)
        A, B = A.detach(), B.detach()
        for p in self.gen.parameters():
            p.requires_grad_(False)
        for _ in range(c.k_d):
            v, gv, S2 = self._disc_terms(t, X, Nt, Nx, True)
            P = self._pairing(A, B, v, gv, Nt, Nx)
            L = (tr.w * P ** 2 / S2).sum()
            loss_d = -torch.log(L + 1e-30) if c.adv_log else -L
            self.opt_d.zero_grad()
            loss_d.backward()
            self.opt_d.step()
        for p in self.gen.parameters():
            p.requires_grad_(True)

        # (2) generator (and mu) descent with the discriminator frozen
        for p in self.dis.parameters():
            p.requires_grad_(False)
        v, gv, S2 = self._disc_terms(t, X, Nt, Nx, False)
        v, gv, S2 = v.detach(), gv.detach(), S2.detach()
        for p in self.dis.parameters():
            p.requires_grad_(True)
        info = {}
        for _ in range(c.k_g):
            tr, Nt, Nx, t, X, cell = self._nodes() if _ > 0 else (tr, Nt, Nx, t, X, cell)
            if _ > 0:
                v, gv, S2 = (x.detach() for x in self._disc_terms(t, X, Nt, Nx, False))
            mu_cur = self.current_mu()
            A, B, _u = self.op.density(t, X, cell, mu_cur)
            P = self._pairing(A, B, v, gv, Nt, Nx)
            L_res = (tr.w * P ** 2 / S2).sum()
            loss = L_res
            if self.inv is not None:
                Cu = self.inv["sensors"].apply(self.gen, self.tobs_t)
                data = (self.tobs_w[:, None] * (Cu - self.F) ** 2).sum()
                loss = loss + c.lam_data ** 2 * data
                info["data"] = data.item()
            self.opt_g.zero_grad()
            if self.inv is not None:
                self.opt_mu.zero_grad()
            loss.backward()
            if c.clip > 0:
                torch.nn.utils.clip_grad_norm_(self.gen.parameters(), c.clip)
                if self.eta is not None:
                    torch.nn.utils.clip_grad_norm_([self.eta], c.clip)
            self.opt_g.step()
            if self.inv is not None and it >= c.mu_start:
                self.opt_mu.step()
        info["L_res"] = L_res.item()
        info["loss"] = loss.item()
        return info

    # ---- evaluation ----------------------------------------------------------------
    def evaluate(self, with_riesz=False):
        out = {}
        out.update(relative_errors(self.gen, self.prob, self.eval_set))
        if with_riesz:
            mu = self.current_mu().detach()
            if self.prob.d == 1:
                R = riesz_R(self.op, self.prob, mu, n_t=16, n_fe=64 * max(1, self.prob.n_cells))
                h1kw = {}
            else:
                R = riesz_R(self.op, self.prob, mu, n_t=self.cfg.riesz_nt, n_fe=self.cfg.riesz_nfe, n_q=3)
                h1kw = dict(n_t=12, n_x=8)
            out["R"] = R
            if self.prob.exact_grad is not None and self.inv is None:
                eh = h1_space_time_error(self.gen, self.prob, **h1kw)
                out["err_H1"] = eh
                out["bound"] = R / self.prob.Dmin
                out["effectivity"] = out["bound"] / max(eh, 1e-300)
        if self.inv is not None:
            mu = self.current_mu().detach().numpy()
            out["mu"] = mu.tolist()
            for k, v in enumerate(mu):
                out[f"mu_{k}"] = float(v)
            out["mu_err"] = float(np.linalg.norm(mu - np.asarray(self.inv["mu_true"])))
            with torch.no_grad():
                Cu = self.inv["sensors"].apply(self.gen, self.tobs_t)
                out["E_data"] = float(((self.tobs_w[:, None] * (Cu - self.F) ** 2).sum()).sqrt())
        return out

    def _set_lr(self, it):
        c = self.cfg
        f = c.lr_decay + (1 - c.lr_decay) * 0.5 * (1 + math.cos(math.pi * it / max(1, c.n_iter)))
        for g in self.opt_g.param_groups:
            g["lr"] = c.lr_g * f
        for g in self.opt_d.param_groups:
            g["lr"] = c.lr_d * f
        if self.inv is not None:
            for g in self.opt_mu.param_groups:
                g["lr"] = c.lr_mu * f

    # ---- main loop ----------------------------------------------------------------------
    def train(self, out_dir=None, verbose=True):
        c = self.cfg
        self.t0 = time.time()
        for it in range(1, c.n_iter + 1):
            self._set_lr(it)
            info = self.step(it)
            if it % c.log_every == 0 or it == 1 or it == c.n_iter:
                ev = self.evaluate(with_riesz=(it % c.riesz_every == 0 or it == c.n_iter))
                rec = {"iter": it, "time": time.time() - self.t0, **info, **ev}
                self.history.append(rec)
                if verbose:
                    s = f"it {it:6d} | L_res {info['L_res']:.3e} | relL2 {ev['rel_l2']:.3e}"
                    if "mu" in ev:
                        s += f" | mu {np.round(ev['mu'], 4)} | E_data {ev['E_data']:.2e}"
                    if "effectivity" in ev:
                        s += f" | R/Dmin {ev['bound']:.2e} errH1 {ev['err_H1']:.2e} eff {ev['effectivity']:.1f}"
                    print(s + f" | {rec['time']:.0f}s", flush=True)
        self.train_time = time.time() - self.t0
        if out_dir:
            self.save(out_dir)
        return self.history

    def save(self, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "config.json"), "w") as f:
            json.dump({"config": asdict(self.cfg), "problem": self.prob.name,
                       "alpha": self.prob.alpha, "beta": self.prob.beta, "lam": self.prob.lam,
                       "p": self.prob.p, "q": self.prob.q,
                       "mu_true": None if self.prob.mu is None else list(map(float, self.prob.mu)),
                       "Dmin": self.prob.Dmin, "Dmax": self.prob.Dmax,
                       "train_time_s": self.train_time}, f, indent=2)
        keys = sorted({k for r in self.history for k in r if not isinstance(r[k], list)})
        with open(os.path.join(out_dir, "history.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["iter", "time"] + [k for k in keys if k not in ("iter", "time")])
            w.writeheader()
            for r in self.history:
                w.writerow({k: v for k, v in r.items() if not isinstance(v, list)})
        torch.save({"gen": self.gen.state_dict(), "dis": self.dis.state_dict(),
                    "eta": None if self.eta is None else self.eta.detach()}, os.path.join(out_dir, "model.pt"))
