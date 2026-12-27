# Copyright 2026 The claude_opus55_femoco_brot7_45x authors.
# SPDX-License-Identifier: Apache-2.0
"""Faster DF-THC two-body objective.

L = ||G||^2 - 2 <X H_K, X> + ||H||^2  with
  * G = X X^T computed from point overlaps:  <phi(u), phi(v)> = (u.v)^2, so
    G = Wb^T S Wb with S = (U U^T)o2 and Wb the block-diagonal weight matrix;
  * H_K = V_K diag(ev_K) V_K^T the top-K eigen-part of H (the tail beyond
    K = 900 has Frobenius norm ~0.25 mHa and enters L only at second order
    near a fit).
Final numbers are always re-evaluated with the exact H (``Ctx.error2``).
The objective can be parametrized either by raw vectors (U) or by Givens
angles (theta) with an optional periodic quantization penalty.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import givens as gv

HERE = Path(__file__).resolve().parent


class FastObjective:
    def __init__(self, ctx, R, B, C, K=900, mode="U", edges=None, brot=None, mu=0.0,
                 frozen_theta=None, w_l2=0.0):
        e = np.load(HERE / "runs" / "H_eigh.npz")
        self.ev = e["ev"][:K].copy()
        V = e["V"][:, :K]
        self.V = np.ascontiguousarray(V)
        self.Vt = np.ascontiguousarray(V.T)
        self.ctx = ctx
        self.R, self.B, self.C, self.N = R, B, C, 76
        self.mode = mode
        self.edges = edges
        self.brot = brot
        self.mu = mu
        self.frozen_theta = frozen_theta  # bool (R*B, N-1) mask of fixed angles
        self.w_l2 = w_l2
        self.nP = R * B * (75 if mode == "theta" else 76)

    # -- packing --------------------------------------------------------------
    def pack(self, P, w):
        return np.concatenate([np.ravel(P), np.ravel(w)])

    def unpack(self, x):
        R, B, C = self.R, self.B, self.C
        if self.mode == "theta":
            P = x[: self.nP].reshape(R * B, 75)
        else:
            P = x[: self.nP].reshape(R, B, 76)
        w = x[self.nP:].reshape(R, B, C)
        return P, w

    def vectors(self, P):
        if self.mode == "theta":
            return gv.decode(P, self.edges).reshape(self.R, self.B, 76)
        return P / np.linalg.norm(P, axis=2, keepdims=True)

    # -- core -------------------------------------------------------------------
    def loss_grad_U(self, U, w):
        """U unit (R,B,N). Returns loss, dL/dU (unconstrained, R,B,N), dL/dw."""
        ctx = self.ctx
        R, B, C, N = self.R, self.B, self.C, self.N
        Phi = U[:, :, ctx.rows] * U[:, :, ctx.cols] * ctx.sc
        X = np.einsum("rbc,rbp->rcp", w, Phi, optimize=True).reshape(R * C, -1)
        Z = X @ self.V
        ZL = Z * self.ev
        LH = float(np.sum(Z * ZL))
        Uf = U.reshape(R * B, N)
        O = Uf @ Uf.T
        S = O * O
        # T = S Wb  (RB x RC);  G = Wb^T T
        T = np.einsum("ijb,jbc->ijc", S.reshape(R * B, R, B), w, optimize=True).reshape(R * B, R * C)
        G = np.einsum("rbc,rbm->rcm", w, T.reshape(R, B, R * C), optimize=True).reshape(R * C, R * C)
        loss = float(np.sum(G * G) - 2.0 * LH + ctx.Hn2)
        # H-term gradient through X
        dX = (-4.0 * (ZL @ self.Vt)).reshape(R, C, -1)
        dw = np.einsum("rcp,rbp->rbc", dX, Phi, optimize=True)
        dPhi = np.einsum("rbc,rcp->rbp", w, dX, optimize=True)
        Gm = np.zeros((R, B, N, N))
        Gm[:, :, ctx.rows, ctx.cols] = dPhi * ctx.sc
        dU = np.einsum("rbij,rbj->rbi", Gm, U, optimize=True) + np.einsum("rbji,rbj->rbi", Gm, U, optimize=True)
        # Gram-term gradients: dL/dG = 2G; dL/dWb = 4 S Wb G; dL/dS = 2 Wb G Wb^T
        WG = np.einsum("rbc,rcm->rbm", w, G.reshape(R, C, R * C), optimize=True).reshape(R * B, R * C)
        # dWb[(r,b),(r,c)] = 4 * (S Wb G)[(r,b),(r,c)]  = 4 (T G) on the diagonal blocks
        TG_blocks = np.einsum("rbm,rmc->rbc", T.reshape(R, B, R * C), G.reshape(R * C, R, C).transpose(1, 0, 2), optimize=True)
        dw = dw + 4.0 * TG_blocks
        # dL/dS = 2 * WG Wb^T  (RB x RB)
        dS = 2.0 * np.einsum("irc,rbc->irb", WG.reshape(R * B, R, C), w, optimize=True).reshape(R * B, R * B)
        dU += (4.0 * ((dS * O) @ Uf)).reshape(R, B, N)
        if self.w_l2:
            loss += self.w_l2 * float(np.sum(w * w))
            dw = dw + 2.0 * self.w_l2 * w
        return loss, dU, dw

    def __call__(self, x):
        P, w = self.unpack(x)
        if self.mode == "theta":
            v, back = gv.decode_with_grad(P, self.edges)
            U = v.reshape(self.R, self.B, 76)
            loss, dU, dw = self.loss_grad_U(U, w)
            gP = back(dU.reshape(-1, 76))
            if self.mu:
                s = 1 << (self.brot - 1)
                loss += self.mu * float(np.sum(np.sin(s * P) ** 2)) / s ** 2
                gP = gP + self.mu * np.sin(2 * s * P) / s
            if self.frozen_theta is not None:
                gP[self.frozen_theta] = 0.0
            return loss, np.concatenate([gP.ravel(), dw.ravel()])
        nr = np.linalg.norm(P, axis=2, keepdims=True)
        U = P / nr
        loss, dU, dw = self.loss_grad_U(U, w)
        gP = (dU - np.sum(dU * U, axis=2, keepdims=True) * U) / nr
        return loss, np.concatenate([gP.ravel(), dw.ravel()])


def run_lbfgs(obj, x0, iters, label="", log_every=50, callback=None, maxcor=30):
    ctx = obj.ctx
    t0 = time.time()
    count = [0]

    def cb(xk):
        count[0] += 1
        it = count[0]
        if it % log_every == 0:
            P, w = obj.unpack(xk)
            U = obj.vectors(P)
            e2 = ctx.error2(ctx.xpk(U, w))
            print(f"  [{label}] it {it}: error_2 = {1e3 * e2:.3f} mHa ({time.time() - t0:.0f}s)", flush=True)
            if callback is not None:
                callback(it, xk, e2)

    res = minimize(obj, x0, jac=True, method="L-BFGS-B", callback=cb,
                   options={"maxiter": iters, "maxcor": maxcor, "ftol": 1e-16, "gtol": 1e-14})
    return res.x
