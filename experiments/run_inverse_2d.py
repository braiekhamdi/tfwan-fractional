"""2D inverse problem (protocol case I1/I2): identify the two layer diffusivities mu = (mu_1, mu_2) from
noisy local averages of u over discs, with the exact manufactured solution generating the data (no inverse crime).

    TF-WAN:  min_{theta, mu} max_psi  L_res(theta, psi; mu) + lam^2 || C u_theta - F ||^2,   mu in [Dmin, Dmax]^2.

I1: 3x3 sensors at {0.25, 0.5, 0.75}^2;  I2: x1 in {0.15, 0.25, 0.35}, x2 in {0.25, 0.5, 0.75} (left half only).
sigma_min (identifiability index) comes from finite differences of the independent Q1/L1 reference solver.
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

from common import add_config_args, config_from_args, dump_json, set_threads
from tfwan import Trainer
from tfwan.problem import make_protocol2d
from tfwan.geometry import gauss_rule
from tfwan.inverse import SensorSet2D, TimeObs, add_noise, gram_matrix, sigma_min
from tfwan.reference2d import FEMReference2D
from tfwan.diagnostics import riesz_R, source_norm
from run_forward_2d import PARAMS

LAYOUTS = {
    "I1": [(a, b) for a in (0.25, 0.5, 0.75) for b in (0.25, 0.5, 0.75)],
    "I2": [(a, b) for a in (0.15, 0.25, 0.35) for b in (0.25, 0.5, 0.75)],
}


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--param", default="P1", choices=list(PARAMS))
    ap.add_argument("--layout", default="I1", choices=list(LAYOUTS))
    ap.add_argument("--lam", type=float, default=1.0, help="dispersion strength lambda_alpha")
    ap.add_argument("--mu_true", type=float, nargs=2, default=[1.0, 3.0])
    ap.add_argument("--mu0", type=float, nargs=2, default=None, help="initial guess (default: centre of the box)")
    ap.add_argument("--Dmin", type=float, default=0.5)
    ap.add_argument("--Dmax", type=float, default=5.0)
    ap.add_argument("--rho", type=float, default=0.1, help="sensor radius")
    ap.add_argument("--n_obs", type=int, default=20)
    ap.add_argument("--delta", type=float, nargs="+", default=[0.0, 0.01, 0.05, 0.10])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--N_ls", type=int, default=24, help="elements per axis of the reference solver used for sigma_min")
    ap.add_argument("--Nt_ls", type=int, default=100)
    ap.add_argument("--riesz_N", type=int, default=32)
    ap.add_argument("--out", default=os.path.join("results", "inverse_2d", "I1_P1"))
    ap.add_argument("--threads", type=int, default=None)
    add_config_args(ap)
    ap.set_defaults(n_iter=3000, log_every=250, riesz_every=500, kappa0=1e-2, n_x_per_cell=8, n_t=8, n_caputo=12,
                    n_rl=12, lr_mu=2e-2, lam_data=10.0)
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
    rule = gauss_rule(prob.partition, 24)
    return float(torch.sqrt((prob.u0(rule.X) ** 2 * rule.W).sum()))


def main(args):
    set_threads(args.threads)
    a, b, p = PARAMS[args.param]
    mu_true = np.array(args.mu_true)
    mu0 = np.array(args.mu0) if args.mu0 else np.full(2, 0.5 * (args.Dmin + args.Dmax))
    prob = make_protocol2d(mu_true, a, b, args.lam, p, Dmin=args.Dmin, Dmax=args.Dmax)
    sensors = SensorSet2D(np.array(LAYOUTS[args.layout]), args.rho)
    tobs = TimeObs(prob.T, args.n_obs)
    G_clean = sensors.apply_fn(prob.exact, tobs.t)                    # C u*  (exact data, no solver involved)
    # ---- identifiability index from the independent reference solver -------------------------------------
    ref = FEMReference2D(prob, N=args.N_ls, Nt=args.Nt_ls)
    Cm = ref.sensor_matrix(sensors)
    obs_every = args.Nt_ls // args.n_obs
    Gfun = lambda mu: ref.solve(mu)[obs_every::obs_every] @ Cm.T
    data_gap = tobs.norm(Gfun(mu_true) - G_clean) / tobs.norm(G_clean)
    Gm = gram_matrix(Gfun, mu_true, tobs, eps=1e-3)
    sig_dag = sigma_min(Gm)
    f_norm = source_norm(prob, n_t=10, n_fe=32)
    consts = theory_constants(prob, sensors, args.Dmin, f_norm, l2_norm_u0(prob))
    print(f"||C u*|| = {tobs.norm(G_clean):.4e}   reference-solver vs exact data (relative): {data_gap:.2e}", flush=True)
    print(f"sigma_min(mu^dagger) = {sig_dag:.4e}   Gram eig = {np.linalg.eigvalsh(Gm)}", flush=True)
    print("theory constants:", {k: round(v, 4) for k, v in consts.items()}, flush=True)

    xs = np.linspace(0, 1, 101)
    Gg = torch.as_tensor(np.stack(np.meshgrid(xs, xs, indexing="ij"), -1).reshape(-1, 2))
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
            R = riesz_R(tr.op, prob, mu_hat, n_t=10, n_fe=args.riesz_N, n_q=3)
            E = ev["E_data"] + sigma_eps + consts["C_obs"] * consts["C_P"] / args.Dmin * R
            err = float(np.linalg.norm(mu_hat - mu_true))
            row = {"delta": delta, "seed": seed, "sigma_eps": sigma_eps, "mu_hat": mu_hat.tolist(), "mu_err": err,
                   "mu_err_rel": err / float(np.linalg.norm(mu_true)), "E_data": ev["E_data"], "R": R, "E": E,
                   "bound_thm43": 2.0 / sig_dag * E if sig_dag > 0 else float("inf"),
                   "proximity_limit": sig_dag / (2 * consts["Q"]), "rel_l2_u": ev["rel_l2"],
                   "train_time_s": tr.train_time, "sigma_min": sig_dag}
            rows.append(row)
            print(f"[delta={delta:g} seed={seed}] mu_hat={np.round(mu_hat, 4)} err={err:.3e} rel={row['mu_err_rel']:.3e} "
                  f"R={R:.3e} bound={row['bound_thm43']:.3e}", flush=True)
            dump_json(row, os.path.join(run_dir, "result.json"))
            # fit of the data and error map (from the trained generator)
            with torch.no_grad():
                Cu = sensors.apply(tr.gen, torch.as_tensor(tobs.t)).numpy()
                err_map = (tr.gen(torch.full((len(Gg),), 1.0), Gg) - prob.exact(torch.full((len(Gg),), 1.0), Gg)).numpy().reshape(101, 101)
            np.savez(os.path.join(run_dir, "fit.npz"), t_obs=tobs.t, F=F, Cu_hat=Cu, G_clean=G_clean,
                     sensors=sensors.centres, x=xs, err_map_t1=err_map)
            dump_json({"rows": rows, "consts": consts, "sigma_min": sig_dag, "gram": Gm, "args": vars(args),
                       "mu_true": mu_true, "mu0": mu0, "f_norm": f_norm, "data_gap_reference_vs_exact": data_gap,
                       "sensors": sensors.centres}, os.path.join(args.out, "all_results.json"))
    return rows


if __name__ == "__main__":
    main(build_parser().parse_args())
