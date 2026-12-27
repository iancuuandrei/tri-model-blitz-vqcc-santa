"""Stage 2 (fast): dense-core THC error floor for M atoms (preconditioned L-BFGS, float32)."""
from nla_common import *  # noqa: F401,F403

import argparse
import time

from lbfgs import lbfgs
from thc_fast import Target, dense_exact_error, dense_fg

ap = argparse.ArgumentParser()
ap.add_argument("M", type=int)
ap.add_argument("--init-file", default=None)
ap.add_argument("--iters", type=int, default=2000)
ap.add_argument("--rank", type=int, default=500)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--tag", default=None)
ap.add_argument("--minutes", type=float, default=15)
args = ap.parse_args()

rng = np.random.default_rng(args.seed)
T = Target(args.rank, np.float32)
M = args.M
if args.init_file:
    U0 = np.load(args.init_file)["U"].reshape(-1, N)
    if U0.shape[0] >= M:
        U0 = U0[:M]
    else:
        U0 = np.vstack([U0, unit_rows(rng.standard_normal((M - U0.shape[0], N)))])
else:
    U0 = unit_rows(rng.standard_normal((M, N)))
print(f"M={M} rank={args.rank}", flush=True)

state = {"C": None}
t0 = time.time()


def fg(x):
    f, g, C = dense_fg(x, M, T, need_C=True)
    state["C"] = C
    return f, g


def metric(x):
    d = np.linalg.norm(state["C"], axis=1)
    d = d + 0.2 * np.median(d) + 1e-12
    return np.repeat(1.0 / d**2, N)


def cb(it, x, f, ok=True):
    if it % 50 == 0:
        e = np.sqrt(max(f + T.tail2, 0.0)) * 1e3
        print(f"  it {it:5d} err2~{e:9.3f} mHa ({time.time()-t0:.0f}s){'' if ok else ' LSfail'}", flush=True)
        U = unit_rows(x.reshape(M, N))
        np.savez(WORK / f"s02_dense_{tag}.npz", U=U, M=M, it=it, err_surrogate=e)
    return time.time() - t0 > args.minutes * 60


tag = args.tag or f"M{M}_s{args.seed}"
x0 = U0.ravel()
fg(x0)
x, f, g = lbfgs(fg, x0, iters=args.iters, mem=40, metric=metric, refresh=200, callback=cb)
U = unit_rows(x.reshape(M, N))
G = load_problem()["G"]
err = dense_exact_error(U, G)
print(f"M={M} FINAL exact err2 = {err*1e3:.3f} mHa  ({time.time()-t0:.0f}s)")
np.savez(WORK / f"s02_dense_{tag}.npz", U=U, M=M, err=err)
dump_json(WORK / f"s02_dense_{tag}.json", {"M": M, "err2_mHa": err * 1e3, "seconds": time.time() - t0})
