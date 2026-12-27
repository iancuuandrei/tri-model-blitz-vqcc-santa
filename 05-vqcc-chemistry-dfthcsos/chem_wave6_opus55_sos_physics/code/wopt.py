# SPDX-License-Identifier: Apache-2.0
"""Optimal identity offsets W for FIXED copies X_rc (CPU, float64).

    minimize lambda_eff^2(W) = E_gap (2 Lambda - E_gap)   s.t.  E_gap >= floor + margin
with h1'(W) = h - sum_k W_k X_k, Lambda = sum|eig h1'| + 1/4 sum_k (l1_k + |W_k + t_k|)^2,
E_gap = const + sum|eig| - sum eig + 1/2 ||W||^2  (t_k = Tr X_k = sum_b w_b, l1_k = ||w_k||_1).
error_1 is not included (exact one-body rows).
"""
from __future__ import annotations

import numpy as np
import torch
torch.set_num_threads(2)
from scipy.optimize import minimize

import ref as RF


def opt_W(X, l1, t, W0=None, margin=5e-8, outer=30, rho=10.0, ref=None, verbose=False):
    ref = RF.load() if ref is None else ref
    K = X.shape[0] * X.shape[1] if X.ndim == 4 else X.shape[0]
    Xk = torch.tensor(np.asarray(X).reshape(K, RF.N, RF.N), dtype=torch.float64)
    l1 = torch.tensor(np.asarray(l1).reshape(K), dtype=torch.float64)
    t = torch.tensor(np.asarray(t).reshape(K), dtype=torch.float64)
    h = torch.tensor(ref["h"], dtype=torch.float64)
    const = float(ref["const"])
    floor = RF.E_GAP_FLOOR + margin
    if W0 is None:
        W0 = -1.4 * t.numpy()  # over-centering start
    W0 = np.asarray(W0).reshape(K)
    c0 = W0 + t.numpy()
    x0 = np.concatenate([np.maximum(c0, 0), np.maximum(-c0, 0)])

    def parts(x):
        cp, cn = x[:K], x[K:]
        W = cp - cn - t
        h1p = h - torch.einsum("k,kpq->pq", W, Xk)
        lam = torch.linalg.eigvalsh(0.5 * (h1p + h1p.T))
        Lam = lam.abs().sum() + 0.25 * ((l1 + cp + cn) ** 2).sum()
        Eg = const + lam.abs().sum() - lam.sum() + 0.5 * (W ** 2).sum()
        return Lam, Eg, W, lam

    with torch.no_grad():
        L0, E0, _, _ = parts(torch.tensor(x0))
    f0 = float(E0 * (2 * L0 - E0)) if E0 > 0 else 1e4
    mu = 0.0
    x = x0
    best = None
    for it in range(outer):
        def fg(xn):
            xt = torch.tensor(xn, requires_grad=True)
            Lam, Eg, _, _ = parts(xt)
            f = Eg * (2 * Lam - Eg) / abs(f0)
            g = floor - Eg
            tt = torch.clamp(mu + rho * g, min=0.0)
            L = f + (tt ** 2 - mu ** 2) / (2 * rho)
            L.backward()
            return float(L.detach()), xt.grad.numpy()
        res = minimize(fg, x, jac=True, method="L-BFGS-B", bounds=[(0, None)] * (2 * K),
                       options=dict(maxiter=500, ftol=1e-16, gtol=1e-12))
        x = res.x
        with torch.no_grad():
            Lam, Eg, W, lam = parts(torch.tensor(x))
        g = float(floor - Eg)
        mu = max(0.0, mu + rho * g)
        leff = float(np.sqrt(max(float(Eg * (2 * Lam - Eg)), 0)))
        if verbose:
            print("   Wopt it %d Lam %.5f Eg %.8f leff %.6f mu %.4f" % (it, float(Lam), float(Eg), leff, mu))
        if float(Eg) >= floor and (best is None or leff < best[0]):
            best = (leff, W.numpy().copy(), float(Lam), float(Eg), float(lam.clamp(min=0).sum()))
        if it > 3 and abs(g) < 1e-9:
            break
    return best
