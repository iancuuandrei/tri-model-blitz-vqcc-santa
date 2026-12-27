# SPDX-License-Identifier: Apache-2.0
"""Continuous (pre-quantization) lambda_eff minimization for a DF-THC-SOS shape.

    minimize   lambda_eff^2 = E_gap (2 Lambda - E_gap)
    subject to error_2 <= eps,  E_gap >= floor + margin
over unit two-body vectors u (R,B,N) (free, normalized in the forward pass), weights
w = wp - wn (R,B,C) and w_B = cp - cn (R,C) (W = w_B - sum_b w), all exactly as the
official verifier.  error_1 is 0 for continuous one-body rows (exact eigenvectors), so
it is not a constraint here; Lambda_1 = sum|eig(h1')| and the E_gap negative-eigenvalue
term are included exactly.

The heavy residual F = V V^T - G is evaluated in float32 relative to a float64 anchor
(F = F0 + D V0^T + V0 D^T + D D^T, D = V - V0), re-anchored at every outer iteration.
PHR augmented Lagrangian, scipy L-BFGS-B inner solves, gradients from PyTorch (CUDA).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
torch.set_num_threads(2)
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ref as RF  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False


class Problem:
    def __init__(self, u, w, wB, ref, dev="cuda", eps=0.02, margin=5e-8, lam1_mode="exact"):
        self.dev = torch.device(dev)
        self.R, self.B, self.C = w.shape
        self.N = RF.N
        self.ref = ref
        self.G64 = torch.tensor(ref["G"], device=self.dev, dtype=torch.float64)
        self.h = torch.tensor(ref["h"], device=self.dev, dtype=torch.float64)
        self.const = float(ref["const"])
        self.ii = torch.tensor(RF.I_IDX, device=self.dev)
        self.jj = torch.tensor(RF.J_IDX, device=self.dev)
        self.sc64 = torch.tensor(RF.SCALE, device=self.dev, dtype=torch.float64)
        self.pair = torch.tensor(RF.PAIR, device=self.dev)
        self.eps = eps
        self.floor = RF.E_GAP_FLOOR + margin
        R, B, C, N = self.R, self.B, self.C, self.N
        self.sizes = [R * B * N, R * B * C, R * B * C, R * C, R * C]
        self.offs = np.cumsum([0] + self.sizes)
        self.x0 = np.concatenate([u.ravel(), np.maximum(w, 0).ravel(), np.maximum(-w, 0).ravel(),
                                  np.maximum(wB, 0).ravel(), np.maximum(-wB, 0).ravel()])
        self.bounds = [(None, None)] * self.sizes[0] + [(0, None)] * (len(self.x0) - self.sizes[0])
        self.anchor(self.x0)

    def split(self, x):
        R, B, C, N = self.R, self.B, self.C, self.N
        o = self.offs
        u = x[o[0]:o[1]].view(R, B, N)
        wp = x[o[1]:o[2]].view(R, B, C)
        wn = x[o[2]:o[3]].view(R, B, C)
        cp = x[o[3]:o[4]].view(R, C)
        cn = x[o[4]:o[5]].view(R, C)
        return u, wp, wn, cp, cn

    def V(self, u, w):
        u = u / torch.linalg.norm(u, dim=-1, keepdim=True)
        sc = self.sc64.to(u.dtype)
        Pk = u[..., self.ii] * u[..., self.jj] * sc
        return torch.einsum("rbp,rbc->prc", Pk, w).reshape(Pk.shape[-1], -1)

    def anchor(self, xnp):
        x = torch.tensor(xnp, device=self.dev, dtype=torch.float64)
        u, wp, wn, cp, cn = self.split(x)
        V0 = self.V(u, wp - wn)
        F0 = V0 @ V0.T - self.G64
        self.V0_64 = V0
        self.V0 = V0.float()
        self.F0 = F0.float()
        self.e2_anchor = float(torch.linalg.norm(F0))

    def evaluate(self, x, exact=False):
        u, wp, wn, cp, cn = self.split(x)
        w = wp - wn
        V = self.V(u, w)
        if exact:
            F = V @ V.T - self.G64
            e2 = torch.linalg.norm(F)
        else:
            D = (V - self.V0_64).float()
            F = self.F0 + D @ self.V0.T + self.V0 @ D.T + D @ D.T
            e2 = torch.linalg.norm(F).double()
        Xm = (V / self.sc64[:, None]).T[:, self.pair]  # RC,N,N
        cB = cp - cn
        W = cB - w.sum(dim=1)
        h1p = self.h - torch.einsum("k,kpq->pq", W.reshape(-1), Xm)
        h1p = 0.5 * (h1p + h1p.T)
        lam = torch.linalg.eigvalsh(h1p)
        lam1 = lam.abs().sum()
        l1 = (wp + wn).sum(dim=1)
        lam2 = 0.25 * ((l1 + cp + cn) ** 2).sum()
        Lam = lam1 + lam2
        Eg = self.const + lam.abs().sum() - lam.sum() + 0.5 * (W ** 2).sum()
        leff2 = Eg * (2 * Lam - Eg)
        return dict(e2=e2, Lam=Lam, lam1=lam1, lam2=lam2, Eg=Eg, leff2=leff2)

    def exact_numpy(self, xnp):
        x = torch.tensor(xnp, device=self.dev, dtype=torch.float64)
        u, wp, wn, cp, cn = self.split(x)
        w = (wp - wn).cpu().numpy()
        cB = (cp - cn).cpu().numpy()
        W = cB - w.sum(axis=1)
        uu = u.cpu().numpy()
        return uu, w, W


def run(prob, x, outer, inner, rho, f0, log=print, mu=None):
    mu = np.zeros(2) if mu is None else mu
    dev = prob.dev
    n = [0]

    def cons(d):
        return [(d["e2"] / prob.eps) ** 2 - 1.0, prob.floor - d["Eg"]]

    def fg(xnp):
        xt = torch.tensor(xnp, device=dev, dtype=torch.float64, requires_grad=True)
        d = prob.evaluate(xt)
        g = cons(d)
        L = d["leff2"] / f0
        for i in range(2):
            t = torch.clamp(mu[i] + rho * g[i], min=0.0)
            L = L + (t ** 2 - mu[i] ** 2) / (2 * rho)
        L.backward()
        n[0] += 1
        return float(L.detach()), xt.grad.detach().cpu().numpy()

    best = None
    t0 = time.time()
    for it in range(outer):
        prob.anchor(x)
        res = minimize(fg, x, jac=True, method="L-BFGS-B", bounds=prob.bounds,
                       options=dict(maxiter=inner, maxcor=30, ftol=1e-16, gtol=1e-14))
        x = res.x
        with torch.no_grad():
            d = prob.evaluate(torch.tensor(x, device=dev, dtype=torch.float64), exact=True)
        g = [float(v) for v in cons(d)]
        for i in range(2):
            mu[i] = max(0.0, mu[i] + rho * g[i])
        feas = float(d["e2"]) <= prob.eps and float(d["Eg"]) >= prob.floor
        log("outer %3d nfev %6d  e2 %.9f  Eg %.9f  Lam %.6f (L1 %.4f L2 %.4f)  leff %.6f  mu %s  feas %s  %.0fs" % (
            it, n[0], float(d["e2"]), float(d["Eg"]), float(d["Lam"]), float(d["lam1"]), float(d["lam2"]),
            float(torch.sqrt(d["leff2"])), np.array2string(mu, precision=4), feas, time.time() - t0))
        if feas and (best is None or float(d["leff2"]) < best[0]):
            best = (float(d["leff2"]), x.copy())
    return x, best, mu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("init", help="submission.npz (decoded words) or cont checkpoint .npz")
    ap.add_argument("out")
    ap.add_argument("--brot", type=int, default=7)
    ap.add_argument("--eps", type=float, default=0.02)
    ap.add_argument("--margin", type=float, default=5e-8)
    ap.add_argument("--outer", type=int, default=20)
    ap.add_argument("--inner", type=int, default=300)
    ap.add_argument("--rho", type=float, default=100.0)
    args = ap.parse_args()
    ref = RF.load()
    d = np.load(args.init)
    if "angle_words" in d.files:
        w, W, edges, words = RF.load_submission(args.init)
        u_all = RF.decode(words / (1 << (args.brot - 1)), edges)
        R, B, C = w.shape
        u = u_all[RF.N:].reshape(R, B, RF.N)
        mu = None
    else:
        u, w, W = d["u"], d["w"], d["Wid"]
        mu = d["mu"] if "mu" in d.files else None
    wB = W + w.sum(axis=1)
    prob = Problem(u, w, wB, ref, eps=args.eps, margin=args.margin)
    with torch.no_grad():
        d0 = prob.evaluate(torch.tensor(prob.x0, device=prob.dev, dtype=torch.float64), exact=True)
    f0 = float(d0["leff2"])
    print("init: e2 %.9f Eg %.9f Lam %.6f leff %.6f" % (float(d0["e2"]), float(d0["Eg"]), float(d0["Lam"]), np.sqrt(f0)), flush=True)
    logf = open(str(args.out) + ".log", "a")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    x, best, mu = run(prob, prob.x0.copy(), args.outer, args.inner, args.rho, f0, log=log, mu=mu)
    xs = best[1] if best is not None else x
    uu, w, W = prob.exact_numpy(xs)
    np.savez(args.out, u=uu, w=w, Wid=W, mu=mu, feasible=best is not None)
    # exact numpy metrics with exact one-body rows (error_1 = 0)
    u_all = np.concatenate([np.eye(RF.N), uu.reshape(-1, RF.N)], axis=0)
    m = RF.metrics(u_all, w, W, ref)
    log("final numpy (one-body rows = identity placeholder; e1 not meaningful): " + json.dumps(
        {k: m[k] for k in ("error_2", "Lambda", "Lambda_1", "Lambda_2", "E_gap", "lambda_eff")}))


if __name__ == "__main__":
    main()
