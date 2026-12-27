# SPDX-License-Identifier: Apache-2.0
"""Where the one-body residual lives: diagonal of the eigenbasis, reachable part, row deviations."""
import guard

import importlib.util
import math

import numpy as np
import torch

torch.set_num_threads(guard.THREADS)
spec = importlib.util.spec_from_file_location("train", guard.ROOT / "train_femoco_sub190m.py")
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)

sub = np.load(guard.ROOT / "runs" / "r15-cpu" / "submission.npz")
base = np.load(guard.WORK / "hamiltonian.npz")["base"]
w, u = np.asarray(sub["W"], float), np.asarray(sub["U"], float)
W = np.asarray(sub["H2_I"], float) - w.sum(1)
h = base - tr.unpack(W.ravel() @ tr.factors(u, w))
ev, vec = np.linalg.eigh(h)
for tag, edges, words in (("default", np.array(tr.DEFAULT_TREE), np.load(guard.WORK / "one-default-b7.npz")["words"]),
                          ("own", sub["tree_edges"], sub["angle_words"][:76])):
    one = tr.OneBody(h, edges, 7)
    one.theta = torch.as_tensor(np.asarray(words) * one.grid)
    val, r = one.value(one.theta)
    R = vec.T @ tr.unpack(r.numpy()) @ vec
    rows = one.k.rows(one.theta, False)[0].numpy()
    X = rows @ vec  # overlap of row j with eigenvector i
    dev = 1.0 - np.diag(X) ** 2
    print(f"{tag}: e1 {1e3 * math.sqrt(val):.3f} mHa | diagonal part {1e3 * np.linalg.norm(np.diag(R)):.3f} | off-diagonal {1e3 * np.linalg.norm(R - np.diag(np.diag(R))):.3f}")
    print("   row deviation 1 - (r_j v_j)^2: quantiles", np.quantile(dev, [0, .25, .5, .75, .9, 1]).round(4))
    k = np.argsort(-abs(np.diag(R)))[:10]
    print("   largest diagonal residuals (mHa)", (1e3 * np.diag(R)[k]).round(2), "eigenvalues", ev[k].round(3), "deviation", dev[k].round(3))
    # reachable part of the residual: projection on the span of all tangents
    uu, T = one.k.rows(one.theta)
    A = torch.cat([one.ev[j] * one.k.dproject(uu[j:j + 1], T[j]) for j in range(76)])
    G = (A.T @ A).numpy()
    lam, q = np.linalg.eigh(G)
    c = q.T @ r.numpy()
    for cut in (1e-12, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3):
        print(f"   curvature eigenvalues above {cut:.0e}: {int((lam > cut).sum())}; residual inside {1e3 * np.linalg.norm(c[lam > cut]):.3f} mHa")
    by = np.sort(abs(ev))
    lo = abs(ev) < 0.05
    print("   off-diagonal residual between weak eigenvectors |e| < 0.05:", round(1e3 * float(np.linalg.norm((R - np.diag(np.diag(R)))[np.ix_(lo, lo)])), 3), "count", int(lo.sum()))
