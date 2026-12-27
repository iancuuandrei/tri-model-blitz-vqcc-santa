"""t01 -- continuous optimisers on reduced FeMoCo (n = 24), identical random starts, equal wall-clock budget.

  adam      joint Adam on (U, W), cosine lr                        (first-order baseline)
  lbfgs     joint L-BFGS-B (maxcor 40)                             (what council_chem labs used)
  lmcg      joint Levenberg-Marquardt, exact GN-HVP, truncated PCG (Riemannian Gauss-Newton)
  vp_lbfgs  variable projection: L-BFGS on U only, W = exact block Eckart-Young solve each evaluation
  vp_lmcg   LM-CG step on (U, W), then exact W re-solve (Kaufman-type VarPro Gauss-Newton)

usage: python t01_continuous.py [budget_seconds] [seeds] [designs]
"""
import sys
import time

import tlab as T
import numpy as np
from scipy.optimize import minimize

budget = float(sys.argv[1]) if len(sys.argv) > 1 else 90.0
seeds = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0, 1]
names = sys.argv[3].split(",") if len(sys.argv) > 3 else ["U", "S2", "S3"]
m = T.load_m(24)
designs = {"U": T.unshared(6, 40), "S2": T.subset2(6, 40), "S3": T.subset3(6, 40)}
out = {"budget_s": budget, "runs": []}


def trace(hist, marks=(0.1, 0.25, 0.5, 1.0)):
    """best-so-far e2 [mHa] at fractions of the budget."""
    res = {}
    for fr in marks:
        vals = [f for _, t, f in hist if t <= fr * budget]
        res[str(fr)] = 1e3 * float(np.sqrt(max(min(vals), 0))) if vals else None
    return res


def vp_lbfgs(md, U0, W0, tmax):
    hist = []
    t0 = time.time()
    state = {"W": None}

    def fun(z):
        V = z.reshape(md.N, md.n)
        nrm = np.linalg.norm(V, axis=1, keepdims=True)
        U = V / nrm
        W, _, _ = md.w_solve(U, state["W"], sweeps=60, tol=1e-10)
        state["W"] = W
        f, gU, _, _ = md.fg(U, W)
        hist.append((len(hist) + 1, time.time() - t0, f))
        if time.time() - t0 > tmax:
            raise StopIteration
        return f, (gU / nrm).ravel()
    try:
        minimize(fun, U0.ravel(), jac=True, method="L-BFGS-B",
                 options={"maxiter": 100000, "maxcor": 40, "ftol": 1e-16, "gtol": 1e-12, "maxfun": 200000})
    except StopIteration:
        pass
    return hist


def vp_lmcg(md, U0, W0, tmax):
    P = T.ProbU(md)
    hist = []
    t0 = time.time()
    U, W = U0.copy(), W0.copy()
    W, f, _ = md.w_solve(U, W, sweeps=60, tol=1e-10)
    lam = 1e-2
    it = 0
    while time.time() - t0 < tmax:
        x, f1 = T.lmcg(P, P.join(U, W), 1, lam=lam, cg_max=40, cg_tol=0.05)
        U, W = P.split(x)
        U, W = U.copy(), W.copy()
        W, f2, _ = md.w_solve(U, W, sweeps=20, tol=1e-9)
        lam = lam / 2 if f2 < f else lam * 4
        lam = min(max(lam, 1e-8), 1e6)
        f = min(f, f2)
        it += 1
        hist.append((it, time.time() - t0, f2))
    return hist


for name in names:
    for seed in seeds:
        md = T.Model(m, designs[name], 15)
        P = T.ProbU(md)
        U0, W0 = md.random_init(1000 * seed + 17)
        x0 = P.join(U0, W0)
        rec = {"design": name, "seed": seed, "N": md.N}
        # --- Adam (two learning rates, half budget each -> report the better)
        best = None
        for lr in (0.01, 0.003):
            h = []
            t0 = time.time()
            steps = 0
            x = x0.copy()
            mom = np.zeros_like(x)
            vel = np.zeros_like(x)
            total = int(budget / 2 / 0.0075)          # cosine horizon from the measured cost per evaluation
            while time.time() - t0 < budget / 2 and steps < total:
                steps += 1
                f, g, _ = P.fg(x)
                mom = 0.9 * mom + 0.1 * g
                vel = 0.999 * vel + 0.001 * g * g
                lr_t = lr * 0.5 * (1 + np.cos(np.pi * steps / total))
                x = P.retract(x, -lr_t * (mom / (1 - 0.9 ** steps)) / (np.sqrt(vel / (1 - 0.999 ** steps)) + 1e-12))
                h.append((steps, 2 * (time.time() - t0), f))
            e = 1e3 * np.sqrt(min(v for _, _, v in h))
            if best is None or e < best[0]:
                best = (e, lr, steps, trace(h))
        rec["adam"] = {"e_mHa": best[0], "lr": best[1], "steps": best[2], "trace": best[3]}
        print(name, seed, "adam", rec["adam"], flush=True)
        # --- joint L-BFGS
        h = []
        t0 = time.time()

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
            minimize(fun, x0, jac=True, method="L-BFGS-B",
                     options={"maxiter": 1000000, "maxcor": 40, "ftol": 1e-16, "gtol": 1e-12, "maxfun": 2000000})
        except StopIteration:
            pass
        rec["lbfgs"] = {"e_mHa": 1e3 * np.sqrt(min(v for _, _, v in h)), "evals": len(h), "trace": trace(h)}
        print(name, seed, "lbfgs", rec["lbfgs"], flush=True)
        # --- joint LM-CG
        h = []
        md.evals = md.hvps = 0
        T.lmcg(P, x0.copy(), 100000, lam=1e-2, cg_max=40, cg_tol=0.05, tmax=budget, hist=h)
        rec["lmcg"] = {"e_mHa": 1e3 * np.sqrt(min(v for _, _, v in h)), "outer": len(h), "grads": md.evals,
                       "hvps": md.hvps, "trace": trace(h)}
        print(name, seed, "lmcg", rec["lmcg"], flush=True)
        # --- VarPro L-BFGS
        md.evals = 0
        h = vp_lbfgs(md, U0, W0, budget)
        rec["vp_lbfgs"] = {"e_mHa": 1e3 * np.sqrt(min(v for _, _, v in h)), "evals": len(h), "trace": trace(h)}
        print(name, seed, "vp_lbfgs", rec["vp_lbfgs"], flush=True)
        # --- VarPro LM-CG
        md.evals = md.hvps = 0
        h = vp_lmcg(md, U0, W0, budget)
        rec["vp_lmcg"] = {"e_mHa": 1e3 * np.sqrt(min(v for _, _, v in h)), "outer": len(h), "grads": md.evals,
                          "hvps": md.hvps, "trace": trace(h)}
        print(name, seed, "vp_lmcg", rec["vp_lmcg"], flush=True)
        out["runs"].append(rec)
        T.dump(f"t01_continuous_{'_'.join(names)}.json", out)
print("done")
