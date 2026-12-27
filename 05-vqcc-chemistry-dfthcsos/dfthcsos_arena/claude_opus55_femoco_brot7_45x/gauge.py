# Copyright 2026 The claude_opus55_femoco_brot7_45x authors.
# SPDX-License-Identifier: Apache-2.0
"""Copy-rotation gauge optimization for the LCU norm.

For each group r, mixing the C copies by an orthogonal Q_r (w_r -> w_r Q_r,
W_r -> W_r Q_r) leaves sum_c X_rc (x) X_rc (hence error_2), sum_c W_rc X_rc
(hence h1_prime) and ||W||^2 (hence E_SOS, E_gap) unchanged, but changes
Lambda_2 = 1/4 sum_c (|w_B,rc| + ||w_rc||_1)^2.  We minimize Lambda_2 over
Q_r in O(C) by Riemannian gradient descent with a Cayley retraction on a
smoothed objective.
"""
from __future__ import annotations

import numpy as np


def lam2_group(w_r, wB_r):
    return 0.25 * float(np.sum((np.abs(wB_r) + np.abs(w_r).sum(axis=0)) ** 2))


def optimize_group(w_r, wB_r, iters=400, eps=1e-10, lr0=0.05):
    B, C = w_r.shape
    Q = np.eye(C)

    def f_and_g(Q):
        M = w_r @ Q
        a = wB_r @ Q
        aa = np.sqrt(a * a + eps)
        MM = np.sqrt(M * M + eps)
        t = aa + MM.sum(axis=0)
        f = 0.25 * float(np.sum(t * t))
        dt = 0.5 * t
        dM = dt[None, :] * (M / MM)
        da = dt * (a / aa)
        G = w_r.T @ dM + np.outer(wB_r, da)
        return f, G

    f, G = f_and_g(Q)
    lr = lr0
    for _ in range(iters):
        Om = Q.T @ G - G.T @ Q  # skew-symmetric Riemannian direction
        nrm = np.linalg.norm(Om)
        if nrm < 1e-12:
            break
        while True:
            A = -lr * Om / 2
            Qn = Q @ np.linalg.solve(np.eye(C) - A / 2, np.eye(C) + A / 2)  # Cayley
            fn, Gn = f_and_g(Qn)
            if fn < f - 1e-4 * lr * nrm * nrm / 4 or lr < 1e-8:
                break
            lr *= 0.5
        if fn >= f:
            break
        Q, f, G = Qn, fn, Gn
        lr *= 1.5
    # re-orthonormalize
    u, _, vt = np.linalg.svd(Q)
    return u @ vt


def optimize_gauge(w, W, iters=400):
    """Return rotated (w, W) minimizing Lambda_2; error_2 / h1' / E_gap unchanged."""
    R, B, C = w.shape
    w2, W2 = w.copy(), W.copy()
    for r in range(R):
        wB = W[r] + w[r].sum(axis=0)
        Q = optimize_group(w[r], wB, iters=iters)
        w2[r] = w[r] @ Q
        W2[r] = W[r] @ Q
    return w2, W2
