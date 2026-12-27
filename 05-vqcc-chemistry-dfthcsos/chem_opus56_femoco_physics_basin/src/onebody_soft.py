# SPDX-License-Identifier: Apache-2.0
"""Offsets that trade a little energy gap for a smaller one-body matrix.

W minimizes  sum |e| - sum e + sum W^2 / 2 + kappa |h1'|_F^2,  h1' = base - sum W X.  kappa = 0 is the SOS optimum.
Usage: onebody_soft.py <submission.npz> <kappa,kappa,...> <tree,...|-> [brot] [share]
"""
import guard
import trees

import importlib.util
import json
import sys
import time

import numpy as np
import torch
from scipy.optimize import minimize

torch.set_num_threads(guard.THREADS)
spec = importlib.util.spec_from_file_location("train", guard.ROOT / "train_femoco_sub190m.py")
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)
path, kappas = sys.argv[1], [float(x) for x in sys.argv[2].split(",")]
names = [] if sys.argv[3] == "-" else sys.argv[3].split(",")
brot = int(sys.argv[4]) if len(sys.argv) > 4 else 7
share = float(sys.argv[5]) if len(sys.argv) > 5 else 0.1
ham = dict(np.load(guard.WORK / "hamiltonian.npz"))
z = np.load(path)
w, u = np.asarray(z["W"], float), np.asarray(z["U"], float)
W0 = np.asarray(z["H2_I"], float) - w.sum(1)
y = tr.factors(u, w)
X = tr.unpack(y)


def solve(kappa, x0):
    eps = 1e-4

    def fun(v):
        h = ham["base"] - np.tensordot(v, X, 1)
        ev, q = np.linalg.eigh(h)
        s = np.sqrt(ev**2 + eps**2)
        val = s.sum() - ev.sum() + 0.5 * v @ v + kappa * (ev @ ev)
        dh = (q * (ev / s - 1.0 + 2 * kappa * ev)) @ q.T
        return val, v - np.einsum("kij,ij->k", X, dh)

    r = minimize(fun, x0, jac=True, method="L-BFGS-B", options=dict(maxiter=4000, maxfun=6000, ftol=1e-15, gtol=1e-7, maxcor=40))
    return r.x, r.nit


x = W0.ravel()
for kappa in kappas:
    x, it = solve(kappa, x)
    h = ham["base"] - np.tensordot(x, X, 1)
    ev = np.linalg.eigvalsh(h)
    gap = float(ham["g0"]) + abs(ev).sum() - ev.sum() + 0.5 * x @ x
    lam = abs(ev).sum() + tr.dm.lambda_h2(w, x.reshape(W0.shape))
    row = dict(kappa=kappa, iterations=it, gap=gap, lambda_h1=float(abs(ev).sum()), h_fro=float(np.linalg.norm(ev)), Lambda=float(lam),
               lambda_eff=float(np.sqrt(gap * (2 * lam - gap))), weak=int((abs(ev) < 0.05).sum()))
    print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    for name in names:
        t0 = time.time()
        one = tr.OneBody(h, trees.starter() if name == "starter" else np.load(guard.WORK / f"tree-{name}.npy"), brot)
        a = 1e3 * one.run(share)
        b = 1e3 * one.polish()
        print(f"   {name}: locked {a:.3f} polished {b:.3f} mHa [{time.time() - t0:.0f}s]", flush=True)
        with open(guard.WORK / "onebody_soft.jsonl", "a") as o:
            o.write(json.dumps(dict(path=path, tree=name, brot=brot, locked=a, polished=b, **row)) + "\n")
