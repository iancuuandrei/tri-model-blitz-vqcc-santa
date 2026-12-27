"""t01b -- does the exact block (Kronecker) preconditioner change the picture?  Same start, same wall-clock.

  lbfgs        SciPy L-BFGS-B, unit-norm start (well scaled)
  lbfgs_bad    same, but rows of the start scaled to norm sqrt(n) (the scaling used in council_chem Round 1/2 labs)
  plbfgs       L-BFGS, H0 = block preconditioner {8||a_d||^2 I ; 4 K_rr (x) Y_r Y_r^T}
  lmcg_jac     LM-CG, Jacobi metric
  lmcg_kron    LM-CG, block-Kronecker metric
  hybrid       plbfgs for 60 % of the budget, then lmcg_kron

usage: python t01b_precond.py DESIGN budget seeds
"""
import sys
import time

import tlab as T
import numpy as np
from scipy.optimize import minimize

name = sys.argv[1]
budget = float(sys.argv[2])
seeds = [int(s) for s in sys.argv[3].split(",")]
m = T.load_m(24)
tie = {"U": T.unshared(6, 40), "S2": T.subset2(6, 40), "S3": T.subset3(6, 40)}[name]
out = {"design": name, "budget_s": budget, "runs": []}


def summ(h):
    res = {"final": 1e3 * float(np.sqrt(min(f for _, _, f in h))), "its": len(h)}
    for fr in (0.1, 0.25, 0.5, 1.0):
        v = [f for _, t, f in h if t <= fr * budget]
        res[f"t{fr}"] = 1e3 * float(np.sqrt(min(v))) if v else None
    return res


def scipy_lbfgs(md, P, x0, scale):
    h = []
    t0 = time.time()
    z0 = x0.copy()
    z0[:md.nu] *= scale

    def fun(z):
        V = z[:md.nu].reshape(md.N, md.n)
        nrm = np.linalg.norm(V, axis=1, keepdims=True)
        f, g, _ = P.fg(np.concatenate([(V / nrm).ravel(), z[md.nu:]]))
        g = g.copy()
        g[:md.nu] = (g[:md.nu].reshape(md.N, md.n) / nrm).ravel()
        h.append((len(h) + 1, time.time() - t0, f))
        if time.time() - t0 > budget:
            raise StopIteration
        return f, g
    try:
        minimize(fun, z0, jac=True, method="L-BFGS-B",
                 options={"maxiter": 10 ** 7, "maxcor": 40, "ftol": 1e-16, "gtol": 1e-12, "maxfun": 10 ** 7})
    except StopIteration:
        pass
    return h


for seed in seeds:
    md = T.Model(m, tie, 15)
    P = T.ProbU(md)
    U0, W0 = md.random_init(1000 * seed + 17)
    x0 = P.join(U0, W0)
    rec = {"seed": seed}
    rec["lbfgs"] = summ(scipy_lbfgs(md, P, x0, 1.0))
    print(seed, "lbfgs", rec["lbfgs"], flush=True)
    rec["lbfgs_bad"] = summ(scipy_lbfgs(md, P, x0, np.sqrt(md.n)))
    print(seed, "lbfgs_bad", rec["lbfgs_bad"], flush=True)
    h = []
    T.plbfgs(P, x0.copy(), 10 ** 7, tmax=budget, hist=h, kron=True)
    rec["plbfgs"] = summ(h)
    print(seed, "plbfgs", rec["plbfgs"], flush=True)
    for key, kron in (("lmcg_jac", False), ("lmcg_kron", True)):
        h = []
        md.evals = md.hvps = 0
        T.lmcg(P, x0.copy(), 10 ** 7, lam=1e-2, cg_max=40, cg_tol=0.05, tmax=budget, hist=h, kron=kron)
        rec[key] = summ(h)
        rec[key].update(grads=md.evals, hvps=md.hvps)
        print(seed, key, rec[key], flush=True)
    h = []
    x1, _ = T.plbfgs(P, x0.copy(), 10 ** 7, tmax=0.6 * budget, hist=h, kron=True)
    h2 = []
    T.lmcg(P, x1, 10 ** 7, lam=1e-3, cg_max=40, cg_tol=0.05, tmax=0.4 * budget, hist=h2, kron=True)
    h += [(i, 0.6 * budget + t, f) for i, t, f in h2]
    rec["hybrid"] = summ(h)
    print(seed, "hybrid", rec["hybrid"], flush=True)
    out["runs"].append(rec)
    T.dump(f"t01b_precond_{name}.json", out)
print("done")
