"""Local identifiability index sigma_dagger of the sensor map  G(mu) = C u_mu.

sigma_dagger is the square root of the smallest eigenvalue of the Gram matrix of the sensitivities
dG/dmu_k (finite differences of an independent finite-element/L1 solver).  The script needs no training.
It prints the Gram eigenvalues and the index for several numbers of observation times, and checks the
stability condition  ||G(mu) - G(mu_true)|| >= (sigma_dagger/2) ||mu - mu_true||  at random points of the box.

Examples
  python identifiability_index.py --dim 1 --mu_true 1 4 --sensors 0.25 0.75 --rho 0.05
  python identifiability_index.py --dim 2 --mu_true 1 3 --rho 0.1
"""
import argparse
import itertools
import math

import numpy as np

from common import set_threads
from tfwan.inverse import SensorSet, SensorSet2D, TimeObs, gram_matrix, sigma_min
from tfwan.problem import make_classical, make_manufactured, make_protocol2d
from tfwan.reference import FEMReference1D
from tfwan.reference2d import FEMReference2D


def build_map(args):
    """Return (Gfun, T): Gfun(mu, n_obs) -> array [n_obs, S] of sensor records."""
    mu = np.asarray(args.mu_true, float)
    if args.dim == 1:
        prob = make_manufactured(1, mu=mu, alpha=args.alpha, beta=args.beta, lam=args.lam, p=args.p,
                                 Dmin=args.Dmin, Dmax=args.Dmax)
        ref = FEMReference1D(prob, N=args.N, Nt=args.Nt)
        Cm = ref.sensor_matrix(args.sensors, args.rho)
    else:
        prob = make_protocol2d(mu, args.alpha, args.beta, args.lam, args.p, Dmin=args.Dmin, Dmax=args.Dmax)
        grid = np.array(list(itertools.product(args.sensors, args.sensors)))
        ref = FEMReference2D(prob, N=args.N, Nt=args.Nt)
        Cm = ref.sensor_matrix(SensorSet2D(grid, args.rho))

    def Gfun(m, n_obs):
        every = args.Nt // n_obs
        return ref.solve(m)[every::every] @ Cm.T

    return Gfun, prob.T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dim", type=int, choices=[1, 2], default=1)
    ap.add_argument("--mu_true", type=float, nargs="+", default=[1.0, 4.0])
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--lam", type=float, default=0.5, help="dispersion strength lambda_alpha")
    ap.add_argument("--p", type=float, default=0.5)
    ap.add_argument("--Dmin", type=float, default=0.5)
    ap.add_argument("--Dmax", type=float, default=8.0)
    ap.add_argument("--sensors", type=float, nargs="+", default=[0.25, 0.75],
                    help="1D: sensor centres; 2D: coordinates, the sensors are all pairs (c_i, c_j)")
    ap.add_argument("--rho", type=float, default=0.05, help="sensor radius")
    ap.add_argument("--N", type=int, default=400, help="finite-element cells (per axis in 2D)")
    ap.add_argument("--Nt", type=int, default=1000, help="time steps")
    ap.add_argument("--n_obs", type=int, nargs="+", default=[5, 10, 20, 50], help="numbers of observation times")
    ap.add_argument("--n_rand", type=int, default=40, help="random points for the stability condition")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()
    set_threads(args.threads)

    mu0 = np.asarray(args.mu_true, float)
    Gfun, T = build_map(args)
    print("n_obs   sigma_dagger   Gram eigenvalues")
    sig = {}
    for n in args.n_obs:
        tobs = TimeObs(T, n)
        Gm = gram_matrix(lambda m: Gfun(m, n), mu0, tobs, eps=1e-3 if args.dim == 2 else 1e-4)
        sig[n] = sigma_min(Gm)
        print(f"{n:5d}   {sig[n]:.4e}   {np.linalg.eigvalsh(Gm)}")

    n = args.n_obs[-1]
    tobs = TimeObs(T, n)
    rng = np.random.default_rng(args.seed)
    G0 = Gfun(mu0, n)
    ratios = []
    for _ in range(args.n_rand):
        mu = rng.uniform(args.Dmin, args.Dmax, size=len(mu0))
        ratios.append(tobs.norm(Gfun(mu, n) - G0) / np.linalg.norm(mu - mu0))
    print(f"\nsecant ratio ||G(mu)-G(mu_true)|| / ||mu-mu_true|| at {args.n_rand} random points (n_obs={n}):"
          f" min {min(ratios):.4e}, sigma_dagger/2 = {sig[n] / 2:.4e}")
    print("stability condition holds at all sampled points:", bool(min(ratios) >= sig[n] / 2))


if __name__ == "__main__":
    main()
