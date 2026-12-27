# SPDX-License-Identifier: Apache-2.0
"""Start (2R, 63, C') from a cold (R, 127, C) fit: split every group into two halves with the weakest
coupling, compress each half to C' copies, refit weights, then write work/cont-c<shape>.npz for
coldfit.py to continue from.

Usage: splitfit.py <R_B_C of a fit-*.npz> <C'>
"""
import femoco as f
import gn
import guard

import sys
import time

import numpy as np

name, C2 = sys.argv[1], int(sys.argv[2])
z = np.load(guard.WORK / f"fit-{name}.npz")
w = np.asarray(z["w"], float)
R, B, C = w.shape
u = np.asarray(z["u"], float).reshape(R, B, f.N)
half = (B - 1) // 2
U, Wn, lost = [], [], []
for r in range(R):
    G = w[r] @ w[r].T
    S = (u[r] @ u[r].T) ** 2
    keep = np.argsort(-np.einsum("bc,bc->b", G @ S, G))[: 2 * half]  # drop the weakest row
    G, S, uu = G[np.ix_(keep, keep)], S[np.ix_(keep, keep)], u[r][keep]
    A = (G * G)
    np.fill_diagonal(A, 0)
    L = np.diag(A.sum(1)) - A
    side = np.zeros(2 * half, bool)
    side[np.argsort(np.linalg.eigh(L)[1][:, 1])[:half]] = True
    for _ in range(2000):  # pairwise swaps that lower the cut
        s = np.where(side, 1.0, -1.0)
        d = -s * (A @ s)  # external minus internal weight
        i, j = np.flatnonzero(side), np.flatnonzero(~side)
        g = d[i][:, None] + d[j][None] - 2 * A[np.ix_(i, j)]
        k = np.unravel_index(np.argmax(g), g.shape)
        if g[k] <= 1e-15:
            break
        side[i[k[0]]], side[j[k[1]]] = False, True
    s = np.where(side, 1.0, -1.0)
    lost.append(float(A[np.ix_(side, ~side)].sum() / A.sum() * 2))
    for part in (side, ~side):
        Sc, Gc = S[np.ix_(part, part)], G[np.ix_(part, part)]
        e, v = np.linalg.eigh(Sc)
        root, inv = (v * np.sqrt(e.clip(1e-12))) @ v.T, (v / np.sqrt(e.clip(1e-12))) @ v.T
        lam, q = np.linalg.eigh(root @ Gc @ root)
        U.append(uu[part])
        Wn.append(inv @ (q[:, -C2:] * np.sqrt(lam[-C2:].clip(0))))
print(f"share of coupling cut, by group: {np.round(lost, 3)}", flush=True)
U, Wn = np.concatenate(U), np.stack(Wn)
edges = np.load(guard.WORK / "tree-default.npy")
theta = f.angles_of(f.unit(U), edges)
ref = f.Ref()
prob = gn.Problem(ref, edges)
t0 = time.time()
print(f"split start e2 {1e3 * prob.value(theta, Wn)[0] ** 0.5:.1f} mHa", flush=True)
_, Wn, e, hist = gn.solve(prob, theta, Wn, free=np.zeros(theta.shape, bool), outer=12, itmax=40, tol=0.05, mu=1e-6, stop=1e-2, budget=240, log=lambda s: print(s, flush=True))
print(f"weights refitted: e2 {1e3 * e:.3f} mHa  {time.time() - t0:.0f}s", flush=True)
np.savez(guard.WORK / f"cont-c{2 * R}_{half}_{C2}.npz", theta=theta, w=Wn, edges=edges, e2=e, damp=1e-6, cg=0, step=40, seconds=0.0)
