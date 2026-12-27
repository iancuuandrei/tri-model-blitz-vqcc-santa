# Copyright 2026 The claude_opus55_femoco_brot7_45x authors.
# SPDX-License-Identifier: Apache-2.0
"""Lower-bound probe for compact DF-THC shapes via unrestricted THC.

DF-THC (R, B, C) = THC with M = R*B points and a block-diagonal, rank<=C
zeta.  Hence min error_2 over DF-THC with R*B = M points is >= min error_2
over THC with M points and a free PSD zeta.  For a fixed point set the best
free zeta gives error ||H - P H P||_F with P the projector onto
span{vec_pk(u u^T)}.  We (1) pick points by weighted pivoted QR over a large
physical candidate dictionary, then (2) refine them with L-BFGS on the exact
projected objective.  Any value found is an *upper* bound on the THC optimum;
a THC optimum above 20 mHa rules out every DF-THC shape with that many points.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import qr
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
N = 76


def load():
    d = np.load(HERE / "ref_cache.npz")
    e = np.load(HERE / "runs" / "H_eigh.npz")
    return d["H2_mat"], d["rows"], d["cols"], d["scale_pair"], e["ev"], e["V"]


def phi_of(U, rows, cols, sc):
    """(M, P) pair-space vectors vec_pk(u u^T) of unit rows U (M, N)."""
    return U[:, rows] * U[:, cols] * sc[None, :]


def proj_error(H, Phi, rcond=1e-10):
    # orthonormal basis of span(Phi rows)
    Q, s, _ = np.linalg.svd(Phi.T, full_matrices=False)
    Q = Q[:, s > rcond * s[0]]
    HQ = H @ Q
    QHQ = Q.T @ HQ
    # ||H - Q Q^T H Q Q^T||^2 = ||H||^2 - ||Q^T H Q||^2
    return float(np.sqrt(max(np.sum(H * H) - np.sum(QHQ * QHQ), 0.0))), Q.shape[1]


def candidates(H, ev, V, rows, cols, sc, K=400):
    cands = [np.eye(N)]
    for k in range(K):
        M = np.zeros((N, N))
        M[rows, cols] = V[:, k] / sc
        M[cols, rows] = V[:, k] / sc
        w, Z = np.linalg.eigh(M)
        o = np.argsort(np.abs(w))[::-1][:16]
        cands.append(Z[:, o].T)
    # orbital pair rotations
    I = np.eye(N)
    p, q = np.triu_indices(N, 1)
    cands.append((I[p] + I[q]) / np.sqrt(2))
    cands.append((I[p] - I[q]) / np.sqrt(2))
    U = np.vstack(cands)
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    # canonical sign
    s = np.sign(U[np.arange(len(U)), np.argmax(np.abs(U), axis=1)])
    U *= s[:, None]
    return U


def select_points(U_c, ev, V, rows, cols, sc, M, Kw=900):
    lam = np.clip(ev[:Kw], 0, None)
    Phi = phi_of(U_c, rows, cols, sc)
    Psi = (Phi @ V[:, :Kw]) * np.sqrt(lam)[None, :]  # (Ncand, Kw)
    _, _, piv = qr(Psi.T, mode="economic", pivoting=True)
    return piv[:M]


def refine(H, U0, rows, cols, sc, iters=300, ridge=1e-9):
    """L-BFGS on f(U) = ||H||^2 - ||Q^T H Q||^2 via the closed-form zeta.

    For Phi (M,P) with Gram S = Phi Phi^T, the captured energy is
    tr(S^-1 F S^-1 F) with F = Phi H Phi^T.  Gradient w.r.t. Phi:
    dE/dPhi = 4 (Z F' ...) -- we use the equivalent least-squares form
    E(Phi) = min_Z ||Phi^T Z Phi - H||^2, whose gradient at the optimal Z is
    4 Z Phi (Phi^T Z Phi - H)  (envelope theorem).
    """
    M = U0.shape[0]
    Hn2 = float(np.sum(H * H))

    def fg(x):
        Ur = x.reshape(M, N)
        nr = np.linalg.norm(Ur, axis=1, keepdims=True)
        U = Ur / nr
        Phi = phi_of(U, rows, cols, sc)
        S = Phi @ Phi.T
        Fm = Phi @ H
        F = Fm @ Phi.T
        Sinv = np.linalg.inv(S + ridge * np.eye(M))
        Z = Sinv @ F @ Sinv
        ZS = Z @ S
        # loss = ||Phi^T Z Phi - H||^2 = tr(Z S Z S) - 2 tr(Z F) + ||H||^2
        loss = float(np.sum(ZS * ZS.T) - 2 * np.sum(Z * F) + Hn2)
        # grad wrt Phi: 4 (Z S Z Phi - Z Fm)
        G = 4.0 * (ZS @ (Z @ Phi) - Z @ Fm)
        # back to U through Phi_p = s_p u_r u_c
        Gm = np.zeros((M, N, N))
        Gm[:, rows, cols] = G * sc[None, :]
        gU = np.einsum("mij,mj->mi", Gm, U) + np.einsum("mji,mj->mi", Gm, U)
        gUr = (gU - np.sum(gU * U, axis=1, keepdims=True) * U) / nr
        return loss, gUr.ravel()

    res = minimize(fg, U0.ravel(), jac=True, method="L-BFGS-B",
                   options={"maxiter": iters, "maxcor": 30})
    U = res.x.reshape(M, N)
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    return U, float(np.sqrt(max(res.fun, 0)))


def main():
    H, rows, cols, sc, ev, V = load()
    Uc = candidates(H, ev, V, rows, cols, sc)
    print("candidates:", Uc.shape, flush=True)
    out = {}
    Ms = [int(a) for a in sys.argv[1:]] or [200, 300, 400, 450, 500, 600]
    for M in Ms:
        t = time.time()
        idx = select_points(Uc, ev, V, rows, cols, sc, M)
        U0 = Uc[idx]
        e0, rk = proj_error(H, phi_of(U0, rows, cols, sc))
        print(f"M={M}: pivoted-QR THC error {1e3 * e0:.2f} mHa (span rank {rk}) [{time.time() - t:.1f}s]", flush=True)
        U1, e1 = refine(H, U0, rows, cols, sc, iters=400)
        e1b, _ = proj_error(H, phi_of(U1, rows, cols, sc))
        print(f"M={M}: refined THC error {1e3 * e1:.2f} mHa (check {1e3 * e1b:.2f}) [{time.time() - t:.1f}s]", flush=True)
        out[M] = dict(pivqr_mHa=1e3 * e0, refined_mHa=1e3 * e1b)
        np.save(HERE / "runs" / f"thc_points_M{M}.npy", U1)
        (HERE / "runs" / "thc_bound.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
