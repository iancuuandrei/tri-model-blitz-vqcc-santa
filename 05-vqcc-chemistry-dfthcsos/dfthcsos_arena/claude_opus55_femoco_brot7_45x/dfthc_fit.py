# Copyright 2026 The claude_opus55_femoco_brot7_45x authors.
# SPDX-License-Identifier: Apache-2.0
"""Continuous DF-THC two-body fit in packed pair space.

minimize_{U, w}  || Xpk^T Xpk - H ||_F^2,   Xpk[(r,c)] = sum_b w[r,b,c] phi(u_rb)

with phi(u) = vec_pk(u u^T) (scaled so the pair-space Frobenius norm equals the
official N^4 norm).  Loss and gradient use the Gram trick
    L = ||Xpk Xpk^T||^2 - 2 <Xpk H, Xpk> + ||H||^2,   dL/dXpk = 4 (Xpk Xpk^T Xpk - Xpk H)
so each step costs one (R*C, P) x (P, P) product.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import minimize


class DFTHCObjective:
    def __init__(self, ctx, R: int, B: int, C: int, dtype=np.float64,
                 frozen_U: np.ndarray | None = None, w_l2: float = 0.0):
        self.ctx = ctx
        self.R, self.B, self.C = R, B, C
        self.N = 76
        self.H = ctx.H.astype(dtype)
        self.dtype = dtype
        self.frozen = frozen_U  # bool mask (R,B): rows of U kept fixed
        self.w_l2 = w_l2
        self.nU = R * B * self.N
        self.calls = 0

    def pack(self, U, w):
        return np.concatenate([U.ravel(), w.ravel()])

    def unpack(self, x):
        U = x[: self.nU].reshape(self.R, self.B, self.N)
        w = x[self.nU:].reshape(self.R, self.B, self.C)
        return U, w

    def __call__(self, x):
        self.calls += 1
        ctx = self.ctx
        R, B, C, N = self.R, self.B, self.C, self.N
        Ur, w = self.unpack(x)
        nr = np.linalg.norm(Ur, axis=2, keepdims=True)
        U = Ur / nr
        Phi = U[:, :, ctx.rows] * U[:, :, ctx.cols] * ctx.sc  # (R,B,P)
        X = np.einsum("rbc,rbp->rcp", w, Phi, optimize=True).reshape(R * C, -1)
        Xd = X.astype(self.dtype)
        Y = (Xd @ self.H).astype(np.float64)
        G = X @ X.T
        loss = float(np.sum(G * G) - 2.0 * np.sum(Y * X) + ctx.Hn2)
        dX = 4.0 * (G @ X - Y)
        dX = dX.reshape(R, C, -1)
        dw = np.einsum("rcp,rbp->rbc", dX, Phi, optimize=True)
        dPhi = np.einsum("rbc,rcp->rbp", w, dX, optimize=True)
        Gm = np.zeros((R, B, N, N))
        Gm[:, :, ctx.rows, ctx.cols] = dPhi * ctx.sc
        gU = np.einsum("rbij,rbj->rbi", Gm, U, optimize=True) + np.einsum("rbji,rbj->rbi", Gm, U, optimize=True)
        gUr = (gU - np.sum(gU * U, axis=2, keepdims=True) * U) / nr
        if self.frozen is not None:
            gUr[self.frozen] = 0.0
        if self.w_l2:
            loss += self.w_l2 * float(np.sum(w * w))
            dw = dw + 2 * self.w_l2 * w
        return loss, np.concatenate([gUr.ravel(), dw.ravel()])


def fit(ctx, U0, w0, iters=500, frozen=None, log_every=50, label="", maxcor=30, w_l2=0.0,
        dtype=np.float64, callback=None):
    R, B, N = U0.shape
    C = w0.shape[2]
    obj = DFTHCObjective(ctx, R, B, C, frozen_U=frozen, w_l2=w_l2, dtype=dtype)
    x0 = obj.pack(U0 / np.linalg.norm(U0, axis=2, keepdims=True), w0)
    t0 = time.time()
    hist = []

    def cb(xk):
        it = len(hist) + 1
        if it % log_every == 0:
            U, w = obj.unpack(xk)
            U = U / np.linalg.norm(U, axis=2, keepdims=True)
            e2 = ctx.error2(ctx.xpk(U, w))
            hist.append(e2)
            print(f"  [{label}] it {it}: error_2 = {1e3 * e2:.3f} mHa  ({time.time() - t0:.0f}s)", flush=True)
            if callback is not None:
                callback(it, U, w, e2)
        else:
            hist.append(None)

    res = minimize(obj, x0, jac=True, method="L-BFGS-B", callback=cb,
                   options={"maxiter": iters, "maxcor": maxcor, "ftol": 1e-16, "gtol": 1e-14})
    U, w = obj.unpack(res.x)
    U = U / np.linalg.norm(U, axis=2, keepdims=True)
    e2 = ctx.error2(ctx.xpk(U, w))
    return U, w, e2


def resolve_w(ctx, U, Xpk_target, ridge=1e-10):
    """Exact per-group least squares of w given U to match target copies Xpk (R,C,P)."""
    R, B, N = U.shape
    Phi = ctx.phi(U)
    w = np.zeros((R, B, Xpk_target.shape[1]))
    for r in range(R):
        A = Phi[r]
        w[r] = np.linalg.solve(A @ A.T + ridge * np.eye(B), A @ Xpk_target[r].T)
    return w
