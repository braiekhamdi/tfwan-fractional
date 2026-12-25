"""1D forward problem: TF-WAN against the closed-form manufactured solution.

    D_t^beta u - d_x(D_mu d_x u) + lam A_alpha u = f   on (0,1) x (0,1),  u(0)=u0,  u=0 on the boundary,
    u*(t,x) = (1 + t^kappa) 16 x^2 (1-x)^2,  kappa = 1+beta ('smooth') or beta ('singular'),
    D_mu = mu_k on m uniform cells; f in H^-1 defined by (F0, F1) so that u* is the exact weak solution.

Outputs (in --out): config.json, history.csv, summary.json, model.pt, fields.npz (snapshots + error map).
"""
import argparse
import math
import os
import time

import numpy as np
import torch

from common import add_config_args, config_from_args, dump_json, set_threads
from tfwan import Trainer, make_manufactured
from tfwan.diagnostics import h1_space_time_error, l2_space_time_error, relative_errors, riesz_R


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--alpha", type=float, default=0.6, help="dispersion order alpha in (0,1)")
    ap.add_argument("--beta", type=float, default=0.5, help="Caputo order beta in (0,1)")
    ap.add_argument("--lam", type=float, default=0.5, help="dispersion strength lambda_alpha")
    ap.add_argument("--mu", type=float, nargs="+", default=[1.0], help="cell diffusivities (m values)")
    ap.add_argument("--p", type=float, default=0.5, help="left weight p (q = 1-p)")
    ap.add_argument("--kind", default="smooth", choices=["smooth", "singular"], help="time profile kappa=1+beta | beta")
    ap.add_argument("--kink", type=lambda s: s.lower() in ("1", "true", "yes"), default=False,
                    help="1: manufactured solution with NONZERO normal flux at the interface x=1/2 (two cells, mu_1 != mu_2)")
    ap.add_argument("--out", default=None, help="output directory")
    ap.add_argument("--threads", type=int, default=None)
    add_config_args(ap)
    return ap


def run(args, verbose=True):
    set_threads(args.threads)
    if args.kink:
        from tfwan.kink import make_kink
        prob = make_kink(1, mu=args.mu, alpha=args.alpha, beta=args.beta, lam=args.lam, p=args.p)
        print("kink problem:", prob.name, prob.kink, flush=True)
    else:
        prob = make_manufactured(1, mu=args.mu, alpha=args.alpha, beta=args.beta, lam=args.lam, p=args.p, kind=args.kind)
    cfg = config_from_args(args)
    out = args.out or os.path.join("results", "forward_1d", f"{prob.name}_s{cfg.seed}")
    tr = Trainer(prob, cfg)
    tr.train(out_dir=out, verbose=verbose)

    # ---- final diagnostics ---------------------------------------------------------
    gen = tr.gen
    ev = relative_errors(gen, prob, tr.eval_set)
    R = riesz_R(tr.op, prob, prob.mu, n_t=32, n_fe=256 * prob.n_cells)
    eH1 = h1_space_time_error(gen, prob, n_t=32, n_x=32)
    eL2 = l2_space_time_error(gen, prob, n_t=32, n_x=32)
    nparam = lambda m: sum(p.numel() for p in m.parameters())
    summary = {
        "problem": prob.name, "alpha": args.alpha, "beta": args.beta, "lam": args.lam, "mu": list(args.mu),
        "rel_l2_eval": ev["rel_l2"], "rel_h1_eval": ev.get("rel_h1"), "linf_eval": ev["linf"],
        "err_L2_L2": eL2, "err_L2_H1": eH1, "R": R, "bound_R_over_Dmin": R / prob.Dmin,
        "effectivity": R / prob.Dmin / max(eH1, 1e-300),
        "C_P": prob.box.CP, "bound_L2": prob.box.CP * R / prob.Dmin,
        "final_L_res": tr.history[-1]["L_res"], "train_time_s": tr.train_time,
        "time_per_iter_s": tr.train_time / cfg.n_iter, "n_params_gen": nparam(gen), "n_params_dis": nparam(tr.dis),
    }
    dump_json(summary, os.path.join(out, "summary.json"))

    # ---- fields for the figures ---------------------------------------------------------
    xs = torch.linspace(0, 1, 401)[:, None]
    snaps_t = [0.1, 0.25, 0.5, 0.75, 1.0]
    with torch.no_grad():
        snap_u = np.stack([gen(torch.full((401,), tt), xs).numpy() for tt in snaps_t])
        snap_e = np.stack([prob.exact(torch.full((401,), tt), xs).numpy() for tt in snaps_t])
        tg = torch.linspace(0, 1, 101)[1:]
        xg = torch.linspace(0, 1, 201)[:, None]
        TT, XX = torch.meshgrid(tg, xg[:, 0], indexing="ij")
        uh = gen(TT.reshape(-1), XX.reshape(-1, 1)).reshape(TT.shape).numpy()
        ue = prob.exact(TT.reshape(-1), XX.reshape(-1, 1)).reshape(TT.shape).numpy()
    np.savez(os.path.join(out, "fields.npz"), x=xs[:, 0].numpy(), snap_t=snaps_t, snap_u=snap_u, snap_exact=snap_e,
             t=tg.numpy(), xg=xg[:, 0].numpy(), u_h=uh, u_ex=ue)
    if verbose:
        print("\n=== summary ===")
        for k, v in summary.items():
            print(f"{k:>20}: {v}")
    return summary


if __name__ == "__main__":
    run(build_parser().parse_args())
