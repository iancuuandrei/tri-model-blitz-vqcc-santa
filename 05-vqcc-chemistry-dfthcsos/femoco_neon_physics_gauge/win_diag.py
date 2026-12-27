# SPDX-License-Identifier: Apache-2.0
"""Fast native-Windows diagnostic: exact analytic gradient check + BLAS timing + sample-merge SVD ceiling."""
from __future__ import annotations

import math
import os
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "3"
os.environ["OPENBLAS_NUM_THREADS"] = "3"
os.environ["MKL_NUM_THREADS"] = "3"

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
REF_CACHE = HERE / "ref_femoco.npz"
SAMPLE_NPZ = PROJECT / "data/official/sample_submission/dfthcsos/submission.npz"
N = 76
P = N * (N + 1) // 2


def pack_u(U: np.ndarray, rows: np.ndarray, cols: np.ndarray, sc: np.ndarray) -> np.ndarray:
    return U[..., rows] * U[..., cols] * sc


def loss_and_grad_Uw(
    U: np.ndarray,
    w: np.ndarray,
    H: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    sc: np.ndarray,
    idx_mat: np.ndarray,
    sc_mat: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact analytic gradient of F(U, w) = ||X(U, w)^T X(U, w) - H||_F^2 in pure NumPy/BLAS!

    Uses packed symmetric pair space P = 2926 -> zero N^4 arrays!
    """
    R, B, C = w.shape
    nrm = np.linalg.norm(U, axis=2, keepdims=True)  # (R, B, 1)
    Un = U / nrm  # (R, B, N)
    Phi = Un[..., rows] * Un[..., cols] * sc  # (R, B, P)
    # X[r] = w[r]^T @ Phi[r] -> (R, C, P)
    X = np.einsum("rbc,rbp->rcp", w, Phi)  # (R, C, P)
    Xf = X.reshape(R * C, P)
    D = Xf.T @ Xf - H  # (P, P) symmetric
    F = float(np.sum(D * D))
    # dF/dX = 4 * X @ D  -> (R*C, P)
    G_X = (4.0 * (Xf @ D)).reshape(R, C, P)
    # dF/dw[r, b, c] = sum_p Phi[r, b, p] * G_X[r, c, p]
    g_w = np.einsum("rbp,rcp->rbc", Phi, G_X)
    # dF/dPhi[r, b, p] = sum_c w[r, b, c] * G_X[r, c, p]
    G_Phi = np.einsum("rbc,rcp->rbp", w, G_X)  # (R, B, P)
    # Since Phi[r,b,p] = sc[p] * Un[r,b,i] * Un[r,b,j]:
    # Let S_mat[r, b, i, j] = G_Phi[r, b, idx(i,j)] * (1 if i==j else sqrt(2)/2 = 1/sqrt(2) * 2?)
    # Careful! For i == j: d(Un_i^2)/dUn_i = 2 * Un_i -> factor 2 * G_Phi[i,i].
    # For i != j: Phi[p] = sqrt(2) * Un_i * Un_j -> dPhi/dUn_i = sqrt(2) * Un_j,
    # so A_sym[i, j] = 2 * G_Phi[i,i] (diag), sqrt(2) * G_Phi[i,j] (off-diag)!
    # Equivalently: A_sym[i, j] = sc_grad[i, j] * G_Phi[idx(i, j)], where sc_grad = 2 on diag, sqrt(2) off-diag!
    A_sym = G_Phi[..., idx_mat] * sc_mat  # (R, B, N, N)
    g_Un = np.einsum("rbpq,rbq->rbp", A_sym, Un)  # (R, B, N)
    # Project through normalization Un = U / nrm: g_U = (g_Un - Un * <g_Un, Un>) / nrm
    g_U = (g_Un - Un * np.sum(g_Un * Un, axis=2, keepdims=True)) / nrm
    return F, g_U, g_w


def main() -> None:
    d = np.load(REF_CACHE)
    H64 = d["G_target"].astype(np.float64)
    H32 = H64.astype(np.float32)
    rows = d["rows"].astype(np.int64)
    cols = d["cols"].astype(np.int64)
    sc64 = d["scale_pair"].astype(np.float64)
    sc32 = sc64.astype(np.float32)

    idx_mat = np.zeros((N, N), dtype=np.int64)
    idx_mat[rows, cols] = np.arange(P)
    idx_mat[cols, rows] = np.arange(P)
    sc_mat64 = np.full((N, N), math.sqrt(2.0), dtype=np.float64)
    np.fill_diagonal(sc_mat64, 2.0)
    sc_mat32 = sc_mat64.astype(np.float32)

    # 1) Finite-difference gradient check on tiny random (2, 10, 4)
    rng = np.random.default_rng(0)
    Ut = rng.standard_normal((2, 10, N))
    wt = rng.standard_normal((2, 10, 4)) * 0.05
    F0, gU, gw = loss_and_grad_Uw(Ut, wt, H64, rows, cols, sc64, idx_mat, sc_mat64)
    eps = 1e-6
    Ut2 = Ut.copy(); Ut2[0, 3, 17] += eps
    Ut1 = Ut.copy(); Ut1[0, 3, 17] -= eps
    fd_u = (loss_and_grad_Uw(Ut2, wt, H64, rows, cols, sc64, idx_mat, sc_mat64)[0]
            - loss_and_grad_Uw(Ut1, wt, H64, rows, cols, sc64, idx_mat, sc_mat64)[0]) / (2 * eps)
    wt2 = wt.copy(); wt2[1, 4, 2] += eps
    wt1 = wt.copy(); wt1[1, 4, 2] -= eps
    fd_w = (loss_and_grad_Uw(Ut, wt2, H64, rows, cols, sc64, idx_mat, sc_mat64)[0]
            - loss_and_grad_Uw(Ut, wt1, H64, rows, cols, sc64, idx_mat, sc_mat64)[0]) / (2 * eps)
    print(f"Grad check U: analytic={gU[0,3,17]:.8e} fd={fd_u:.8e} rel={abs(gU[0,3,17]-fd_u)/abs(fd_u):.2e}")
    print(f"Grad check w: analytic={gw[1,4,2]:.8e} fd={fd_w:.8e} rel={abs(gw[1,4,2]-fd_w)/abs(fd_w):.2e}")

    # 2) Timing on (8, 127, 54) in FP32 and FP64!
    U8 = rng.standard_normal((8, 127, N))
    w8 = rng.standard_normal((8, 127, 54)) * 0.01
    t0 = time.time()
    for _ in range(3):
        loss_and_grad_Uw(U8.astype(np.float32), w8.astype(np.float32), H32, rows, cols, sc32, idx_mat, sc_mat32)
    print(f"Native WinPy (3 threads) FP32 (8,127,54): {(time.time()-t0)/3:.3f} s/step")
    t0 = time.time()
    for _ in range(2):
        loss_and_grad_Uw(U8, w8, H64, rows, cols, sc64, idx_mat, sc_mat64)
    print(f"Native WinPy (3 threads) FP64 (8,127,54): {(time.time()-t0)/2:.3f} s/step")

    # 3) Check exact sample-merge SVD ceiling for (R=8, C=54) and (R=7, C=62) BEFORE truncating B!
    samp = np.load(SAMPLE_NPZ)
    Us = samp["U"].astype(np.float64)
    Us /= np.linalg.norm(Us, axis=2, keepdims=True)
    ws = samp["W"].astype(np.float64)
    Phis = pack_u(Us, rows, cols, sc64)
    Xs = np.einsum("rbc,rbp->rcp", ws, Phis)  # (65, 60, P)
    # Exact sample e2
    Xsf = Xs.reshape(-1, P)
    print(f"Sample (65,60,60) exact e2 = {1e3*np.linalg.norm(Xsf.T @ Xsf - H64):.3f} mHa")

    # Round-robin merge 65 groups into R=8 and take top C=54 SVD per group!
    Ge = np.sum(Xs * Xs, axis=(1, 2))
    ord_g = np.argsort(-Ge)
    for R, C in ((8, 54), (8, 50), (7, 62), (9, 45)):
        X_list = []
        for r in range(R):
            gids = ord_g[r::R]
            Xcat = Xs[gids].reshape(-1, P)
            gram = Xcat @ Xcat.T
            ev, vec = np.linalg.eigh(0.5 * (gram + gram.T))
            top = np.argsort(ev)[::-1][:C]
            for idx_e in top:
                if ev[idx_e] > 0:
                    X_list.append(vec[:, idx_e] @ Xcat)
        Xm = np.array(X_list)
        e2m = 1e3 * float(np.linalg.norm(Xm.T @ Xm - H64))
        print(f"  Merged sample (R={R}, B=all, C={C}, RC={R*C}): e2 = {e2m:.3f} mHa")


if __name__ == "__main__":
    main()
