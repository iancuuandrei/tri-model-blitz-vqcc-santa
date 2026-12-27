"""Stage 2: variable-projection THC with a DENSE symmetric core.

For M unit vectors u_b, the best possible core Z gives
    err(U)^2 = ||G||_F^2 - ||Q^T G Q||_F^2,   Q = orth basis of span{vec(u_b u_b^T)}.
Every block-diagonal (R, B, C) factorization with R*B = M is a special case of this
family, so min_U err(U) is a numerical lower bound for every shape with R*B <= M.
(Numerical: the minimisation over U is nonconvex; several starts are used.)

Usage: python s02_dense_thc_bound.py M [--init random|pivot] [--iters N] [--seed S]
"""
from nla_common import *  # noqa: F401,F403

import argparse
import time

import scipy.linalg as sla
from scipy.optimize import minimize

ap = argparse.ArgumentParser()
ap.add_argument("M", type=int)
ap.add_argument("--init", default="pivot", choices=("random", "pivot", "file"))
ap.add_argument("--init-file", default=None)
ap.add_argument("--iters", type=int, default=1500)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--rank", type=int, default=700)
ap.add_argument("--tag", default=None)
args = ap.parse_args()

rng = np.random.default_rng(args.seed)
P = load_problem()
G = P["G"]
normG2 = float(np.sum(G * G))
Y, tail = low_rank_target(args.rank)
normY2 = float(np.sum((Y.T @ Y) ** 2))
print(f"rank {args.rank} surrogate: tail {tail*1e3:.4f} mHa", flush=True)


def pivot_init(M: int) -> np.ndarray:
    """Greedy pivoted-QR selection of M rank-one atoms, candidates = eigenvectors of the
    leading (localised) modes of G, weighted by their mode energy."""
    lam, V = load_eig()
    cands, weights = [], []
    for k in range(340):
        v = V[:, k] * np.sqrt(max(lam[k], 0.0))
        X = voigt_to_mats(v[None, :])[0]
        ev, U = np.linalg.eigh(X)
        idx = np.argsort(-np.abs(ev))[:12]
        for i in idx:
            if abs(ev[i]) > 2e-3:
                cands.append(U[:, i])
                weights.append(abs(ev[i]))
    cands = np.array(cands)
    print(f"  candidate atoms: {len(cands)}", flush=True)
    Yk = V[:, :340] * np.sqrt(np.maximum(lam[:340], 0.0))
    A = (phi(cands) @ Yk).T  # columns = candidates, expressed in the energy basis
    _, _, piv = sla.qr(A, mode="economic", pivoting=True)
    sel = cands[piv[: min(M, A.shape[0])]]
    if M > sel.shape[0]:
        extra = rng.standard_normal((M - sel.shape[0], N))
        sel = np.vstack([sel, unit_rows(extra)])
    return unit_rows(sel)


if args.init == "random":
    U0 = unit_rows(rng.standard_normal((args.M, N)))
elif args.init == "file":
    U0 = np.load(args.init_file)["U"].reshape(-1, N)[: args.M]
else:
    U0 = pivot_init(args.M)

M = U0.shape[0]
hist = []
t0 = time.time()


def fg(x: np.ndarray):
    Vm = x.reshape(M, N)
    nrm = np.linalg.norm(Vm, axis=1, keepdims=True)
    U = Vm / nrm
    Ph = phi(U)
    gram = (U @ U.T) ** 2
    gram[np.diag_indices(M)] += 1e-9
    L = sla.cholesky(gram, lower=True, check_finite=False)
    Qt = sla.solve_triangular(L, Ph, lower=True, check_finite=False)  # M x M_PAIRS
    QtY = Qt @ Y
    B = QtY @ QtY.T
    cap = float(np.sum(B * B))
    f = normG2 - cap
    T = B @ QtY
    g = T @ Y.T - B @ (B @ Qt)  # = B Q^T G (I - Q Q^T)  (rank-truncated G)
    g = -4.0 * sla.solve_triangular(L, g, lower=True, trans="T", check_finite=False)
    S = voigt_to_mats(g)
    gu = 2.0 * np.einsum("bij,bj->bi", S, U, optimize=True)
    gu -= U * np.sum(gu * U, axis=1, keepdims=True)
    gu /= nrm
    return f * 1e4, gu.ravel() * 1e4


it = [0]


def cb(xk):
    it[0] += 1
    if it[0] % 100 == 0:
        fv, _ = fg(xk)
        e = np.sqrt(max(fv / 1e4, 0.0)) * 1e3
        hist.append((it[0], e))
        print(f"  it {it[0]:5d}  err2 = {e:9.3f} mHa   ({time.time()-t0:.0f}s)", flush=True)


f0, _ = fg(U0.ravel())
print(f"M={M} init err2 = {np.sqrt(f0/1e4)*1e3:.2f} mHa", flush=True)
res = minimize(
    fg, U0.ravel(), jac=True, method="L-BFGS-B", callback=cb,
    options={"maxiter": args.iters, "maxcor": 40, "ftol": 1e-14, "gtol": 1e-10, "maxfun": 10**7},
)
Uf = unit_rows(res.x.reshape(M, N))
# exact final error against the full G
Ph = phi(Uf)
Q, _ = np.linalg.qr(Ph.T)
Bf = Q.T @ G @ Q
err = float(np.sqrt(max(normG2 - np.sum(Bf * Bf), 0.0)))
print(f"M={M} FINAL exact err2 = {err*1e3:.3f} mHa after {res.nit} its, {time.time()-t0:.0f}s ({res.message})")
tag = args.tag or f"M{M}_{args.init}_s{args.seed}"
np.savez(WORK / f"s02_dense_{tag}.npz", U=Uf, err=err, M=M)
dump_json(WORK / f"s02_dense_{tag}.json", {"M": M, "init": args.init, "seed": args.seed, "err2_mHa": err * 1e3, "iters": res.nit, "history": hist})
