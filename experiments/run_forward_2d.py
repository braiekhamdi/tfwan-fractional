"""2D forward problem (protocol cases F1, F2): TF-WAN against the manufactured solution

    D_t^beta u - div(D_mu grad u) + lam A_alpha u = f   on (0,1)^2 x (0,1),   u(0)=u0,  u=0 on the boundary,
    u* = (1 + t^(1+beta)) phi1(x1) phi2(x2),   D = mu_1 (x1<1/2), mu_2 (x1>1/2).

    --case F1 : mu = (1, 1)  (phi1 = phi2)          --case F2 : mu = (1, 3)  (interface at x1 = 1/2)
    --param P1/P2/P3 : (alpha, beta, p) = (0.5,0.5,0.5) / (0.3,0.8,0.7) / (0.8,0.3,0.3)

Outputs (in --out): config.json, history.csv, summary.json, model.pt, fields.npz (contours, E_max(t)).
"""
import argparse
import math
import os
import time

import numpy as np
import torch

from common import add_config_args, config_from_args, dump_json, set_threads
from tfwan import Trainer
from tfwan.problem import make_protocol2d
from tfwan.diagnostics import h1_space_time_error, l2_space_time_error, relative_errors, riesz_R

PARAMS = {"P1": (0.5, 0.5, 0.5), "P2": (0.3, 0.8, 0.7), "P3": (0.8, 0.3, 0.3)}
CASES = {"F1": (1.0, 1.0), "F2": (1.0, 3.0)}


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", default="F1", choices=list(CASES))
    ap.add_argument("--param", default="P1", choices=list(PARAMS))
    ap.add_argument("--lam", type=float, default=1.0, help="dispersion strength lambda_alpha")
    ap.add_argument("--Dmin", type=float, default=0.5, help="lower end of the admissible box (bound with the box value)")
    ap.add_argument("--Dmax", type=float, default=5.0)
    ap.add_argument("--riesz_N", type=int, nargs="+", default=[32, 64], help="Q1 meshes of the final R_h")
    ap.add_argument("--adv_steps", type=int, default=1000, help="steps of the psi-only run after training (0 = skip)")
    ap.add_argument("--kink", type=lambda s: s.lower() in ("1", "true", "yes"), default=False,
                    help="1: use the solution with NONZERO normal flux at x1=1/2 (only with --case F2)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--threads", type=int, default=None)
    add_config_args(ap)
    ap.set_defaults(n_iter=3000, log_every=250, riesz_every=500, kappa0=1e-2, n_x_per_cell=8, n_t=8, n_caputo=12, n_rl=12)
    return ap


def adversary_value(tr, steps, mu):
    """Freeze theta, keep training psi alone; return the mean of Phi_res over the last 20 % of the steps."""
    c = tr.cfg
    for p in tr.gen.parameters():
        p.requires_grad_(False)
    vals = []
    for k in range(steps):
        trr, Nt, Nx, t, X, cell = tr._nodes()
        with torch.enable_grad():
            A, B, _ = tr.op.density(t, X, cell, mu)
        A, B = A.detach(), B.detach()
        v, gv, S2 = tr._disc_terms(t, X, Nt, Nx, True)
        P = tr._pairing(A, B, v, gv, Nt, Nx)
        L = (trr.w * P ** 2 / S2).sum()
        loss_d = -torch.log(L + 1e-30)
        tr.opt_d.zero_grad()
        loss_d.backward()
        tr.opt_d.step()
        vals.append(float(L))
    for p in tr.gen.parameters():
        p.requires_grad_(True)
    tail = vals[int(0.8 * len(vals)):]
    return float(np.mean(tail)), vals


def run(args, verbose=True):
    set_threads(args.threads)
    a, b, p = PARAMS[args.param]
    mu = CASES[args.case]
    if args.kink:
        assert args.case == "F2", "--kink needs --case F2"
        from tfwan.kink import make_kink
        prob = make_kink(2, mu, a, b, args.lam, p, Dmin=min(mu), Dmax=args.Dmax)
        print("kink problem:", prob.name, prob.kink, flush=True)
    else:
        prob = make_protocol2d(mu, a, b, args.lam, p, Dmin=min(mu), Dmax=args.Dmax)     # Dmin = min(mu): tight bound
    cfg = config_from_args(args)
    out = args.out or os.path.join("results", "forward_2d", f"{args.case}_{args.param}_s{cfg.seed}")
    tr = Trainer(prob, cfg)
    tr.train(out_dir=out, verbose=verbose)
    gen = tr.gen
    mu_t = torch.as_tensor(np.asarray(mu, float))

    # ---- final diagnostics (float64, independent of the training samples) ---------------------------------
    ev = relative_errors(gen, prob, tr.eval_set)
    eH1 = h1_space_time_error(gen, prob, n_t=24, n_x=16)
    eL2 = l2_space_time_error(gen, prob, n_t=24, n_x=16)
    Rh = {}
    for N in args.riesz_N:
        t0 = time.time()
        Rh[str(N)] = riesz_R(tr.op, prob, mu_t, n_t=10, n_fe=N, n_q=3)
        if verbose:
            print(f"R_h (N={N}) = {Rh[str(N)]:.4e}  [{time.time() - t0:.0f}s]", flush=True)
    Rbest = Rh[str(max(args.riesz_N))]
    Dmin_true, Dmin_box = float(min(mu)), args.Dmin
    CP = prob.box.CP
    summary = {
        "case": args.case, "param": args.param, "alpha": a, "beta": b, "p": p, "lam": args.lam, "mu": list(mu),
        "rel_l2_grid": ev["rel_l2"], "rel_h1_grid": ev.get("rel_h1"), "linf_grid": ev["linf"],
        "E_L2abs": eL2, "E_H1": eH1, "R_h": Rh, "R_h_best": Rbest,
        "bound_H1_true": Rbest / Dmin_true, "bound_H1_box": Rbest / Dmin_box,
        "eff_H1_true": Rbest / Dmin_true / max(eH1, 1e-300), "eff_H1_box": Rbest / Dmin_box / max(eH1, 1e-300),
        "bound_L2_true": CP * Rbest / Dmin_true, "bound_L2_box": CP * Rbest / Dmin_box,
        "eff_L2_true": CP * Rbest / Dmin_true / max(eL2, 1e-300), "eff_L2_box": CP * Rbest / Dmin_box / max(eL2, 1e-300),
        "C_P": CP, "final_L_res": tr.history[-1]["L_res"], "train_time_s": tr.train_time,
        "time_per_iter_s": tr.train_time / cfg.n_iter, "n_iter": cfg.n_iter,
    }
    if args.adv_steps > 0:
        phi, vals = adversary_value(tr, args.adv_steps, mu_t)
        summary["Phi_res_after_psi_only"] = phi
        summary["Phi_res_over_Rh2"] = phi / Rbest ** 2
    dump_json(summary, os.path.join(out, "summary.json"))

    # ---- fields for the figures ---------------------------------------------------------------------------
    xs = np.linspace(0, 1, 101)
    G = torch.as_tensor(np.stack(np.meshgrid(xs, xs, indexing="ij"), -1).reshape(-1, 2))
    snaps_t = [0.25, 0.5, 1.0]
    with torch.no_grad():
        uh = np.stack([gen(torch.full((len(G),), s), G).numpy().reshape(101, 101) for s in snaps_t])
        ue = np.stack([prob.exact(torch.full((len(G),), s), G).numpy().reshape(101, 101) for s in snaps_t])
        ts = np.arange(1, 11) / 10.0
        emax = np.array([float((gen(torch.full((len(G),), s), G) - prob.exact(torch.full((len(G),), s), G)).abs().max())
                         for s in ts])
        emax_rel = np.array([float((gen(torch.full((len(G),), s), G) - prob.exact(torch.full((len(G),), s), G)).abs().max()
                                   / prob.exact(torch.full((len(G),), s), G).abs().max()) for s in ts])
    np.savez(os.path.join(out, "fields.npz"), x=xs, snap_t=snaps_t, u_h=uh, u_ex=ue, t_emax=ts, e_max=emax,
             e_max_rel=emax_rel)
    if verbose:
        print("\n=== summary ===")
        for k, v in summary.items():
            print(f"{k:>24}: {v}")
    return summary


if __name__ == "__main__":
    run(build_parser().parse_args())
