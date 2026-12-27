# Copyright 2026 The claude_opus55_femoco_brot7_45x authors.
# SPDX-License-Identifier: Apache-2.0
"""Continuous DF-THC fit driver (fast objective).

Usage: python run_fit2.py R B C iters [--init NPZ] [--K 900] [--tag TAG] [--wfirst 100]
Init (default): Google sample -> top-R groups by energy, top-B points per
group by ||w_b||, top-C copies by per-group SVD, exact w re-solve.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
import sys  # noqa: E402

sys.path.insert(0, str(HERE))
import femoco_core as fc  # noqa: E402
from dfthc_fast import FastObjective, run_lbfgs  # noqa: E402
from dfthc_fit import resolve_w  # noqa: E402


def sample_subset_init(ctx, R, B, C):
    s = fc.load_sample()
    U = s["U"].astype(float)
    U /= np.linalg.norm(U, axis=2, keepdims=True)
    w = s["W"].astype(float)
    Phi = ctx.phi(U)
    X = np.einsum("rbc,rbp->rcp", w, Phi)
    E = np.sum(X ** 2, axis=(1, 2))
    groups = np.argsort(E)[::-1][:R]
    U0 = np.zeros((R, B, 76))
    w0 = np.zeros((R, B, C))
    for i, r in enumerate(groups):
        imp = np.linalg.norm(w[r], axis=1)
        keep = np.argsort(imp)[::-1][:B]
        _, s_, vt = np.linalg.svd(X[r], full_matrices=False)
        Xt = (s_[:C, None] * vt[:C])[None]
        U0[i] = U[r, keep]
        w0[i] = resolve_w(ctx, U0[i:i + 1], Xt, ridge=1e-8)[0]
    return U0, w0, s["tree_edges"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("R", type=int)
    ap.add_argument("B", type=int)
    ap.add_argument("C", type=int)
    ap.add_argument("iters", type=int)
    ap.add_argument("--init", type=str, default=None)
    ap.add_argument("--K", type=int, default=900)
    ap.add_argument("--tag", type=str, default=None)
    ap.add_argument("--wfirst", type=int, default=60)
    args = ap.parse_args()
    R, B, C = args.R, args.B, args.C
    ctx = fc.Ctx()
    tag = args.tag or f"R{R}_B{B}_C{C}"
    if args.init:
        d = np.load(args.init)
        U0, w0 = d["U"], d["w"]
        edges = d["tree_edges"] if "tree_edges" in d.files else fc.load_sample()["tree_edges"]
    else:
        U0, w0, edges = sample_subset_init(ctx, R, B, C)
    e0 = ctx.error2(ctx.xpk(U0, w0))
    print(f"[{tag}] init error_2 = {1e3 * e0:.2f} mHa", flush=True)
    out = HERE / "runs" / f"fit2_{tag}.npz"
    t0 = time.time()
    if args.wfirst:
        # w-only warm start (U frozen) to redistribute dropped energy
        obj = FastObjective(ctx, R, B, C, K=args.K)
        nP = obj.nP

        def fw(xw):
            f, g = obj(np.concatenate([U0.ravel(), xw]))
            return f, g[nP:]

        from scipy.optimize import minimize
        res = minimize(fw, w0.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": args.wfirst, "maxcor": 30})
        w0 = res.x.reshape(R, B, C)
        print(f"[{tag}] after w-only: {1e3 * ctx.error2(ctx.xpk(U0, w0)):.2f} mHa ({time.time() - t0:.0f}s)", flush=True)
    obj = FastObjective(ctx, R, B, C, K=args.K)
    traj = []

    def cb(it, xk, e2):
        traj.append((it, e2))
        P, w = obj.unpack(xk)
        np.savez(out, U=obj.vectors(P), w=w, tree_edges=edges, traj=np.array(traj))

    x = run_lbfgs(obj, obj.pack(U0, w0), args.iters, label=tag, log_every=100, callback=cb)
    P, w = obj.unpack(x)
    U = obj.vectors(P)
    e2 = ctx.error2(ctx.xpk(U, w))
    np.savez(out, U=U, w=w, tree_edges=edges, traj=np.array(traj))
    print(f"[{tag}] final error_2 = {1e3 * e2:.3f} mHa ({time.time() - t0:.0f}s)", flush=True)
    rp = HERE / "runs" / "fits2.json"
    allr = json.loads(rp.read_text()) if rp.exists() else {}
    allr[tag] = dict(init_mHa=1e3 * e0, final_mHa=1e3 * e2, iters=args.iters, seconds=time.time() - t0)
    rp.write_text(json.dumps(allr, indent=1))


if __name__ == "__main__":
    main()
