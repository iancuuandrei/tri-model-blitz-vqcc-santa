# Copyright 2026 The claude_opus55_femoco_brot7_45x authors.
# SPDX-License-Identifier: Apache-2.0
"""Fit a moderate/compact DF-THC shape from a baseline-subset initialization.

Usage: python run_compact_fit.py R B C iters [init_npz]
Writes runs/fit_R{R}_B{B}_C{C}.npz with U, w and the error trajectory.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import femoco_core as fc  # noqa: E402
from dfthc_fit import fit, resolve_w  # noqa: E402


def baseline_subset_init(ctx, R, B, C):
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
        # target copies: top-C right singular directions of the group's X (C0 x P)
        u_, s_, vt = np.linalg.svd(X[r], full_matrices=False)
        Xt = (s_[:C, None] * vt[:C])[None]
        U0[i] = U[r, keep]
        w0[i] = resolve_w(ctx, U0[i:i + 1], Xt, ridge=1e-8)[0]
    return U0, w0


def main():
    R, B, C, iters = map(int, sys.argv[1:5])
    ctx = fc.Ctx()
    tag = f"R{R}_B{B}_C{C}"
    if len(sys.argv) > 5:
        d = np.load(sys.argv[5])
        U0, w0 = d["U"], d["w"]
    else:
        U0, w0 = baseline_subset_init(ctx, R, B, C)
    e0 = ctx.error2(ctx.xpk(U0, w0))
    print(f"[{tag}] init error_2 = {1e3 * e0:.2f} mHa", flush=True)
    t0 = time.time()
    traj = []

    def cb(it, U, w, e2):
        traj.append((it, e2))
        np.savez(HERE / "runs" / f"fit_{tag}.npz", U=U, w=w, traj=np.array(traj))

    U, w, e2 = fit(ctx, U0, w0, iters=iters, label=tag, log_every=100, callback=cb, dtype=np.float64)
    np.savez(HERE / "runs" / f"fit_{tag}.npz", U=U, w=w, traj=np.array(traj))
    print(f"[{tag}] final error_2 = {1e3 * e2:.3f} mHa in {time.time() - t0:.0f}s", flush=True)
    res_path = HERE / "runs" / "compact_fits.json"
    allr = json.loads(res_path.read_text()) if res_path.exists() else {}
    allr[tag] = dict(init_mHa=1e3 * e0, final_mHa=1e3 * e2, iters=iters)
    res_path.write_text(json.dumps(allr, indent=1))


if __name__ == "__main__":
    main()
