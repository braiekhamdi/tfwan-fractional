"""1D inverse problem: identify the piecewise-constant diffusivity mu from sparse noisy sensor records.

Pipeline for every (noise level delta, seed):
  1. data  F = C u_{mu^dagger} + eps  generated with the *independent* FEM/L1 reference solver on its own
     grid (--N_data, --Nt_data); eps has ||eps||_{L^2(0,T;R^S)} = delta ||C u|| exactly   (no inverse crime);
  2. TF-WAN  min_{theta, mu} sup_psi  L_res + lam^2 ||C u_theta - F||^2     , mu in [Dmin, Dmax]^m;
  3. baseline: output least squares by Levenberg-Marquardt on a *coarser* reference grid (--N_ls, --Nt_ls);
  4. theory: sigma_min(mu^dagger) (Gram matrix by finite differences of the reference solver), the
     residual R(theta_hat, mu_hat) from the independent Riesz solve, and the conditional stability bound (2/sigma_dagger) E.
"""
import argparse
import math
import os
import time

import numpy as np
import torch

from common import add_config_args, config_from_args, dump_json, set_threads
from tfwan import Trainer, make_manufactured
from tfwan.diagnostics import riesz_R, source_norm
from tfwan.inverse import (SensorSet, TimeObs, add_noise, gram_matrix, lm_output_least_squares, sigma_min)
from tfwan.problem import make_classical
from tfwan.reference import FEMReference1D


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--lam", type=float, default=0.5, help="dispersion strength lambda_alpha")
    ap.add_argument("--p", type=float, default=0.5)
    ap.add_argument("--source", default="manufactured", choices=["manufactured", "classical"],
                    help="manufactured: smooth u*, f in H^-1 | classical: f = 20(1+t) sin(pi x), kinked solution")
    ap.add_argument("--mu_true", type=float, nargs="+", default=[1.0, 4.0])
    ap.add_argument("--mu0", type=float, nargs="+", default=None, help="initial guess (default: box centre)")
    ap.add_argument("--Dmin", type=float, default=0.5)
    ap.add_argument("--Dmax", type=float, default=8.0)
    ap.add_argument("--sensors", type=float, nargs="+", default=[0.25, 0.75], help="sensor centres")
    ap.add_argument("--rho", type=float, default=0.05, help="sensor radius")
    ap.add_argument("--n_obs", type=int, default=20, help="number of observation times in (0,T]")
    ap.add_argument("--delta", type=float, nargs="+", default=[0.0, 0.01, 0.05, 0.10], help="relative noise levels")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="seeds (noise realisation and network init)")
    ap.add_argument("--N_data", type=int, default=400, help="FEM elements of the DATA solver")
    ap.add_argument("--Nt_data", type=int, default=1000, help="L1 steps of the DATA solver")
    ap.add_argument("--N_ls", type=int, default=100, help="FEM elements of the LM / Gram solver (different grid)")
    ap.add_argument("--Nt_ls", type=int, default=200, help="L1 steps of the LM / Gram solver")
    ap.add_argument("--no_lm", action="store_true", help="skip the Levenberg-Marquardt baseline")
    ap.add_argument("--out", default=os.path.join("results", "inverse_1d"))
    ap.add_argument("--threads", type=int, default=None)
    add_config_args(ap)
    ap.set_defaults(n_iter=4000, log_every=250, riesz_every=500, lr_mu=2e-2, lam_data=10.0)   # R logged every 500 it
    return ap


def theory_constants(prob, sensors, Dmin, f_norm, u0_norm):
    CP = prob.box.CP
    c_beta = prob.T ** (1 - prob.beta) / math.gamma(2 - prob.beta)
    C_E = (1 + CP ** 2) * max(c_beta / Dmin, 1 / Dmin ** 2)
    C_S = math.sqrt(C_E) / Dmin
    Lam0 = u0_norm + f_norm
    C_lin = C_S * Lam0
    Q = sensors.C_obs * CP * C_lin / Dmin
    return {"C_P": CP, "c_beta": c_beta, "C_E": C_E, "C_S": C_S, "Lambda0": Lam0, "C_lin": C_lin, "Q": Q,
            "C_obs": sensors.C_obs}


def l2_norm_u0(prob):
    x = torch.linspace(0, 1, 20001, dtype=torch.float64)[:, None]
    return float(torch.sqrt(torch.trapezoid(prob.u0(x) ** 2, x[:, 0])))


def main(args):
    set_threads(args.threads)
    m = len(args.mu_true)
    mu_true = np.array(args.mu_true)
    mu0 = np.array(args.mu0) if args.mu0 else np.full(m, 0.5 * (args.Dmin + args.Dmax))
    mk = make_manufactured if args.source == "manufactured" else make_classical
    kw = dict(mu=mu_true, alpha=args.alpha, beta=args.beta, lam=args.lam, p=args.p, Dmin=args.Dmin, Dmax=args.Dmax)
    prob = mk(1, **kw)
    sensors = SensorSet(args.sensors, args.rho)
    tobs = TimeObs(prob.T, args.n_obs)
    assert args.Nt_data % args.n_obs == 0 and args.Nt_ls % args.n_obs == 0 and args.N_data % m == 0 and args.N_ls % m == 0

    # ---- data solver (own grid) --------------------------------------------------------------------
    ref_d = FEMReference1D(prob, N=args.N_data, Nt=args.Nt_data)
    U_d = ref_d.solve(mu_true)
    G_clean = ref_d.forward_map(mu_true, sensors.centres, args.rho, args.Nt_data // args.n_obs)
    if args.source == "classical":
        # no closed form: measure the solution error against the reference solution
        prob.exact = lambda t, X: torch.as_tensor(ref_d.evaluate_pts(U_d, t.numpy(), X[:, 0].numpy()))
    # ---- LM / Gram solver (coarser grid, different from the data grid) -------------------------------
    ref_c = FEMReference1D(prob, N=args.N_ls, Nt=args.Nt_ls)
    Cm_c = ref_c.sensor_matrix(sensors.centres, args.rho)
    obs_c = args.Nt_ls // args.n_obs
    Gfun = lambda mu: ref_c.solve(mu)[obs_c::obs_c] @ Cm_c.T
    # ---- identifiability index at mu^dagger ----------------------------------------------------------
    Gm = gram_matrix(Gfun, mu_true, tobs)
    sig_dag = sigma_min(Gm)
    f_norm = source_norm(prob, n_t=24, n_fe=128 * m)
    consts = theory_constants(prob, sensors, args.Dmin, f_norm, l2_norm_u0(prob))
    print(f"sigma_min(mu^dagger) = {sig_dag:.4e}   Gram eig = {np.linalg.eigvalsh(Gm)}", flush=True)
    print("theory constants:", {k: round(v, 4) for k, v in consts.items()}, flush=True)

    rows = []
    for delta in args.delta:
        for seed in args.seeds:
            rng = np.random.default_rng(1000 + seed)
            F, sigma_eps = add_noise(G_clean, tobs, delta, rng)
            args.seed = seed
            cfg = config_from_args(args)
            run_dir = os.path.join(args.out, f"delta{delta:g}_seed{seed}")
            tr = Trainer(prob, cfg, inverse=dict(sensors=sensors, tobs=tobs, F=F, mu0=mu0, mu_true=mu_true))
            tr.train(out_dir=run_dir, verbose=True)
            mu_hat = tr.current_mu().detach().numpy()
            ev = tr.evaluate()
            R = riesz_R(tr.op, prob, mu_hat, n_t=24, n_fe=128 * m)
            E = ev["E_data"] + sigma_eps + consts["C_obs"] * consts["C_P"] / args.Dmin * R
            err = float(np.linalg.norm(mu_hat - mu_true))
            row = {"delta": delta, "seed": seed, "sigma_eps": sigma_eps, "mu_hat": mu_hat.tolist(), "mu_err": err,
                   "mu_err_rel": err / float(np.linalg.norm(mu_true)), "E_data": ev["E_data"], "R": R, "E": E,
                   "bound_thm43": 2.0 / sig_dag * E if sig_dag > 0 else float("inf"),
                   "proximity_limit": sig_dag / (2 * consts["Q"]), "rel_l2_u": ev["rel_l2"],
                   "train_time_s": tr.train_time, "sigma_min": sig_dag}
            if not args.no_lm:
                t0 = time.time()
                mu_lm, info = lm_output_least_squares(Gfun, F, mu0, tobs, args.Dmin, args.Dmax)
                row.update({"mu_lm": mu_lm.tolist(), "mu_lm_err": float(np.linalg.norm(mu_lm - mu_true)),
                            "lm_nfev": info["nfev"], "lm_time_s": time.time() - t0})
            rows.append(row)
            print(f"[delta={delta:g} seed={seed}] mu_hat={np.round(mu_hat, 4)} err={err:.3e} "
                  f"bound={row['bound_thm43']:.3e}" + (f" | LM err={row['mu_lm_err']:.3e}" if not args.no_lm else ""),
                  flush=True)
            dump_json(row, os.path.join(run_dir, "result.json"))
            dump_json({"rows": rows, "consts": consts, "sigma_min": sig_dag, "gram": Gm, "args": vars(args),
                       "mu_true": mu_true, "mu0": mu0, "f_norm": f_norm}, os.path.join(args.out, "all_results.json"))
    return rows


if __name__ == "__main__":
    main(build_parser().parse_args())
