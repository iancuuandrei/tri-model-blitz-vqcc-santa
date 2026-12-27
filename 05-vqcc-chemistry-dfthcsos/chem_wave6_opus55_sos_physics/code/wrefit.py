# SPDX-License-Identifier: Apache-2.0
"""Exact constrained refit of the continuous weights (w, W) at FIXED angle words.

The circuits only load angle words; w (R,B,C) and W (R,C) live in submission.npz.
So any (w, W) that keeps error_1, error_2 <= 20 mHa and E_gap > floor with the
same words reuses the certified loaders unchanged.

Problem (all quantities exactly as the official verifier):
    minimize   lambda_eff^2 = E_gap (2 Lambda - E_gap)
    subject to error_1(w, W) <= eps1, error_2(w) <= eps2, E_gap(w, W) >= floor + margin
Variables split w = wp - wn, w_B = bp - bn (all >= 0) so the L1 terms are linear;
solved by a PHR augmented Lagrangian with scipy L-BFGS-B inner solves, GPU float64
gradients.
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
from torchmet import Metric  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sub")
    ap.add_argument("out")
    ap.add_argument("--brot", type=int, default=7)
    ap.add_argument("--eps1", type=float, default=0.02)
    ap.add_argument("--eps2", type=float, default=0.02)
    ap.add_argument("--margin", type=float, default=5e-8)
    ap.add_argument("--outer", type=int, default=12)
    ap.add_argument("--inner", type=int, default=400)
    ap.add_argument("--rho", type=float, default=1e3)
    ap.add_argument("--fix-W", action="store_true", help="only refit w")
    args = ap.parse_args()

    w0, W0, edges, words = RF.load_submission(args.sub)
    u_all = RF.decode(words / (1 << (args.brot - 1)), edges)
    ref = RF.load()
    R, B, C = w0.shape
    met = Metric(u_all[RF.N:].reshape(R, B, RF.N), u_all[:RF.N], ref=ref)
    dev = met.dev
    floor = RF.E_GAP_FLOOR + args.margin

    nw = R * B * C
    nb = R * C

    def unpack_x(x):
        wp = x[:nw].view(R, B, C)
        wn = x[nw:2 * nw].view(R, B, C)
        bp = x[2 * nw:2 * nw + nb].view(R, C)
        bn = x[2 * nw + nb:].view(R, C)
        w = wp - wn
        wB = bp - bn
        W = wB - w.sum(dim=1)
        return w, W, (wp + wn).sum(dim=1), bp + bn

    wB0 = W0 + w0.sum(axis=1)
    x0 = np.concatenate([np.maximum(w0, 0).ravel(), np.maximum(-w0, 0).ravel(),
                         np.maximum(wB0, 0).ravel(), np.maximum(-wB0, 0).ravel()])
    with torch.no_grad():
        d0, assign0 = met.all(torch.tensor(w0, device=dev), torch.tensor(W0, device=dev))
    f0 = float(d0["leff2"])
    print("start: e1 %.10f e2 %.10f Lam %.8f Eg %.10f leff %.8f" % (
        float(d0["e1"]), float(d0["e2"]), float(d0["Lam"]), float(d0["Eg"]), np.sqrt(f0)), flush=True)

    mu = np.zeros(3)
    rho = args.rho
    state = {"assign": assign0, "n": 0}

    def cons(d):
        g1 = (d["e1"] / args.eps1) ** 2 - 1.0
        g2 = (d["e2"] / args.eps2) ** 2 - 1.0
        g3 = (floor - d["Eg"])
        return [g1, g2, g3]

    def fg(xnp):
        x = torch.tensor(xnp, device=dev, requires_grad=True)
        w, W, l1, awB = unpack_x(x)
        if args.fix_W:
            W = torch.tensor(W0, device=dev) + 0 * W
            awB = None
        d, _ = met.all(w, W, assign=state["assign"], l1=l1, abswB=awB)
        g = cons(d)
        L = d["leff2"] / f0
        for i in range(3):
            t = torch.clamp(mu[i] + rho * g[i], min=0.0)
            L = L + (t ** 2 - mu[i] ** 2) / (2 * rho)
        L.backward()
        state["n"] += 1
        return float(L.detach()), x.grad.detach().cpu().numpy().astype(np.float64)

    bounds = [(0, None)] * len(x0)
    x = x0.copy()
    t0 = time.time()
    best = None
    for it in range(args.outer):
        # refresh the one-body assignment at the current point
        with torch.no_grad():
            w, W, _, _ = unpack_x(torch.tensor(x, device=dev))
            _, state["assign"] = met.all(w, W)
        res = minimize(fg, x, jac=True, method="L-BFGS-B", bounds=bounds,
                       options=dict(maxiter=args.inner, maxcor=20, ftol=1e-15, gtol=1e-12))
        x = res.x
        with torch.no_grad():
            w, W, _, _ = unpack_x(torch.tensor(x, device=dev))
            if args.fix_W:
                W = torch.tensor(W0, device=dev)
            d, a = met.all(w, W)
        g = [float(v) for v in cons(d)]
        for i in range(3):
            mu[i] = max(0.0, mu[i] + rho * g[i])
        feas = float(d["e1"]) <= args.eps1 and float(d["e2"]) <= args.eps2 and float(d["Eg"]) >= floor
        print("outer %2d  nfev %5d  e1 %.9f e2 %.9f Eg %.9f Lam %.6f leff %.6f  mu %s feas %s  %.0fs" % (
            it, state["n"], float(d["e1"]), float(d["e2"]), float(d["Eg"]), float(d["Lam"]),
            float(torch.sqrt(d["leff2"])), np.array2string(mu, precision=3), feas, time.time() - t0), flush=True)
        if feas and (best is None or float(d["leff2"]) < best[0]):
            best = (float(d["leff2"]), x.copy())
    if best is None:
        print("no feasible iterate; saving last")
        best = (None, x)
    with torch.no_grad():
        w, W, _, _ = unpack_x(torch.tensor(best[1], device=dev))
        if args.fix_W:
            W = torch.tensor(W0, device=dev)
    w = w.cpu().numpy()
    W = W.cpu().numpy()
    src = np.load(args.sub)
    out = {k: src[k] for k in src.files}
    out["W"] = w
    out["H2_I"] = W + w.sum(axis=1)
    np.savez(args.out, **out)
    m = RF.metrics(u_all, w, W, ref)
    print("final (numpy exact):", json.dumps(m))


if __name__ == "__main__":
    main()
