"""Explore exact DF-THC-SOS compression & fresh factorization on REAL FeMoCo76o113e.fcidump."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import numpy as np
from scipy.optimize import minimize

if sys.platform == "win32":
    BASE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc")
else:
    BASE = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc")

sys.path.insert(0, str(BASE / "data/official/verifiers"))
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
from dfthcsos.scoreinfra.reference import UPPER_ENERGY

OUT_DIR = BASE / "dfthcsos_arena/island_neon_real_femoco"
SAMPLE_NPZ = BASE / "data/official/sample_submission/dfthcsos/submission.npz"


def heuristic_costs(N: int, R: int, B: int, C: int, brot: int) -> dict[str, int]:
    m = SpinFreeData_V1(R=R, B=B, C=C, N=N, chi=10, beta=brot)
    oq, iq = m.outer_state_prep_qubit_cost(), m.inner_state_prep_qubit_cost()
    return {
        "toffoli": int(m.outer_state_prep() + m.inner_state_prep() + m.givens_rotations()),
        "outer_toffoli": int(m.outer_state_prep()),
        "inner_toffoli": int(m.inner_state_prep()),
        "givens_toffoli": int(m.givens_rotations()),
        "persistent_qubits": int(oq["persistent"] + iq["persistent"]),
        "temporary_qubits": int(max(oq["temporary"], iq["temporary"])),
    }


def est_score_for_shape(R: int, B: int, C: int, leff: float, beta: int = 10) -> dict:
    N = 76
    A = N + R * B
    n_sel = (A - 1).bit_length()
    hc = heuristic_costs(N, R, B, C, beta)
    best = None
    for J in range(1, 15):
        if n_sel + J * beta + max(0, n_sel - 1) > 128:
            continue
        K = (75 + J - 1) // J
        t_ang = 2 * K * max(0, A - 2)
        ang_temp = max(0, n_sel - 1)
        w_eff = max(1, int(0.80 * J * beta))
        for ell in [1, 2, 3]:
            lam = 1 << ell
            n_hi = max(0, n_sel - ell)
            t_anc = (lam - 1) * w_eff + max(0, n_hi - 1)
            if n_sel + J * beta + t_anc <= 128:
                M = (A + lam - 1) // lam
                t_cand = 2 * K * (max(0, M - 2) + 2 * (lam - 1) * w_eff + int(2.0 * (A ** 0.5)))
                if t_cand < t_ang:
                    t_ang = t_cand
                    ang_temp = t_anc
        t_tot = t_ang + hc["toffoli"]
        q_tot = hc["persistent_qubits"] + J * beta + max(hc["temporary_qubits"], ang_temp)
        sc = leff * t_tot * q_tot
        if best is None or sc < best["score"]:
            best = dict(
                R=R, B=B, C=C, A=A, beta=beta, J=J,
                t_ang=t_ang, t_heur=hc["toffoli"], t_tot=t_tot,
                q_ht=hc["temporary_qubits"], q_tot=q_tot,
                leff=leff, score=sc, speedup=3355599588.3155365 / sc,
            )
    return best


def eval_factorization_fast(
    U: np.ndarray,      # (R, B, N)
    w: np.ndarray,      # (R, B, C)
    W: np.ndarray,      # (R, C)
    H2_mat: np.ndarray, # (2926, 2926)
    h1_base: np.ndarray,
    ecore: float,
    eta: int,
    beta_1: float,
    rows: np.ndarray,
    cols: np.ndarray,
    scale_pair: np.ndarray,
) -> dict[str, float]:
    R, B, N = U.shape
    C = w.shape[2]
    Un = U / np.linalg.norm(U, axis=2, keepdims=True)
    # Build packed X directly: phi[r, b, p] = Un[r, b, rows[p]] * Un[r, b, cols[p]] * scale_pair[p]
    # X_packed[r, c, p] = sum_b w[r, b, c] * phi[r, b, p]
    X_full = np.einsum("rbp,rbq,rbc->rcpq", Un, Un, w, optimize=True)
    X_full = 0.5 * (X_full + np.swapaxes(X_full, -1, -2))
    X_packed = X_full[:, :, rows, cols] * scale_pair[None, None, :]  # (R, C, 2926)
    X_2d = X_packed.reshape(R * C, -1)

    # Exact error_2 via ||X^T X - H2_mat||_F without forming 2926x2926 if R*C is small!
    # Wait: ||X^T X - H2_mat||_F^2 = ||X X^T||_F^2 - 2 Tr(X H2_mat X^T) + ||H2_mat||_F^2
    # Wait: direct ||X^T X - H2_mat||_F is exact to machine precision (no cancellation near 0.01 Ha)!
    diff = (X_2d.T @ X_2d) - H2_mat
    error_2 = float(np.linalg.norm(diff))

    h1p = h1_base - np.einsum("rc,rcpq->pq", W, X_full, optimize=True)
    h1p = 0.5 * (h1p + h1p.T)
    ev = np.linalg.eigvalsh(h1p)
    lam1 = float(np.sum(np.abs(ev)))
    tr1 = float(np.sum(ev))
    w_B = W + np.sum(w, axis=1)
    lam2 = 0.25 * float(np.sum((np.abs(w_B) + np.sum(np.abs(w), axis=1)) ** 2))
    lam = lam1 + lam2
    e_sos = float(ecore - eta * beta_1 - (lam1 - tr1) - 0.5 * np.sum(W ** 2))
    e_gap = float(UPPER_ENERGY - e_sos)
    leff = float(np.sqrt(e_gap * (2.0 * lam - e_gap))) if 0.0 < e_gap < 2.0 * lam else float("nan")
    return dict(error_2=error_2, lam1=lam1, lam2=lam2, Lambda=lam, E_SOS=e_sos, E_gap=e_gap, lambda_eff=leff)


def optimize_W_for_fixed_X(
    X_full: np.ndarray,  # (R, C, N, N)
    w: np.ndarray,       # (R, B, C)
    W_init: np.ndarray,  # (R, C)
    h1_base: np.ndarray,
    ecore: float,
    eta: int,
    beta_1: float,
    egap_floor: float = 3.930,
    maxiter: int = 120,
) -> np.ndarray:
    R, B, C = w.shape
    N = h1_base.shape[0]
    w_sum = np.sum(w, axis=1).ravel()
    w_l1 = np.sum(np.abs(w), axis=1).ravel()
    X_flat = X_full.reshape(R * C, N, N)

    def obj(W_flat):
        wx = np.tensordot(W_flat, X_flat, axes=(0, 0))
        h1p = h1_base - wx
        h1p = 0.5 * (h1p + h1p.T)
        ev, V = np.linalg.eigh(h1p)
        lam1 = float(np.sum(np.abs(ev)))
        tr1 = float(np.sum(ev))
        w_B = W_flat + w_sum
        abs_wB = np.sqrt(w_B ** 2 + 1e-12)
        lam2 = 0.25 * float(np.sum((abs_wB + w_l1) ** 2))
        lam = lam1 + lam2
        e_sos = ecore - eta * beta_1 - (lam1 - tr1) - 0.5 * float(np.sum(W_flat ** 2))
        e_gap = UPPER_ENERGY - e_sos

        sgn = np.sign(ev)
        P_lam1 = (V * sgn) @ V.T
        P_neg = (V * (sgn - 1.0)) @ V.T
        dlam1_dW = -np.tensordot(X_flat, P_lam1, axes=([1, 2], [0, 1]))
        dlam2_dW = 0.5 * (abs_wB + w_l1) * (w_B / abs_wB)
        dlam_dW = dlam1_dW + dlam2_dW
        degap_dW = -np.tensordot(X_flat, P_neg, axes=([1, 2], [0, 1])) + W_flat

        if e_gap <= 0.1:
            # Push E_gap up first
            val = 1e4 * (egap_floor - e_gap) ** 2 + lam
            grad = -2e4 * (egap_floor - e_gap) * degap_dW + dlam_dW
            return float(val), grad

        rad = max(1e-6, e_gap * (2.0 * lam - e_gap))
        val = np.sqrt(rad)
        grad = ((lam - e_gap) * degap_dW + e_gap * dlam_dW) / val
        if e_gap < egap_floor:
            pen = 2e3 * (egap_floor - e_gap) ** 2
            val += pen
            grad += -4e3 * (egap_floor - e_gap) * degap_dW
        if lam < 50.0:
            pen = 2e3 * (50.0 - lam) ** 2
            val += pen
            grad += -4e3 * (50.0 - lam) * dlam_dW
        return float(val), grad

    res = minimize(obj, W_init.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
    return res.x.reshape(R, C)


def jacobi_rotate_copies(w_r: np.ndarray, W_r: np.ndarray, n_sweeps: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact orthogonal rotation Q in O(C) applied to columns of w_r (B, C) and W_r (C,):
    100% preserves X^T X, W^T X, ||W||^2 (ZERO change to error_2, h1_prime, E_gap!),
    while minimizing Lambda_2(r) = 0.25 * sum_c (|W_c + sum_b w_{bc}| + sum_b |w_{bc}|)^2!
    """
    w = w_r.copy()
    W = W_r.copy()
    B, C = w.shape
    thetas = np.linspace(0.0, np.pi / 2.0, 19, endpoint=False)
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)

    def pair_cost(wc1, wc2, W1, W2):
        c1 = (abs(W1 + wc1.sum()) + np.abs(wc1).sum()) ** 2
        c2 = (abs(W2 + wc2.sum()) + np.abs(wc2).sum()) ** 2
        return c1 + c2

    for _ in range(n_sweeps):
        improved = False
        for i in range(C):
            for j in range(i + 1, C):
                wi, wj = w[:, i], w[:, j]
                Wi, Wj = W[i], W[j]
                cur = pair_cost(wi, wj, Wi, Wj)
                if cur < 1e-6:
                    continue
                # Vectorized test over all 19 angles
                w1 = wi[:, None] * cos_t[None, :] + wj[:, None] * sin_t[None, :]  # (B, 19)
                w2 = -wi[:, None] * sin_t[None, :] + wj[:, None] * cos_t[None, :]
                W1 = Wi * cos_t + Wj * sin_t
                W2 = -Wi * sin_t + Wj * cos_t
                costs = (np.abs(W1 + w1.sum(axis=0)) + np.abs(w1).sum(axis=0)) ** 2 + (
                    np.abs(W2 + w2.sum(axis=0)) + np.abs(w2).sum(axis=0)
                ) ** 2
                best_k = int(np.argmin(costs))
                if costs[best_k] + 1e-10 < cur:
                    w[:, i] = w1[:, best_k]
                    w[:, j] = w2[:, best_k]
                    W[i] = W1[best_k]
                    W[j] = W2[best_k]
                    improved = True
        if not improved:
            break
    return w, W


def main():
    t0 = time.time()
    cache = np.load(OUT_DIR / "femoco_ref_cache.npz")
    eigs_data = np.load(OUT_DIR / "femoco_h2s_eigs.npz")

    N = int(cache["orbitals"])
    eta = int(cache["electrons"])
    ecore = float(cache["ecore"])
    h1_thc = cache["h1_thc"]
    S = cache["S"]
    beta_1 = float(cache["beta_1"])
    H2_mat = cache["H2_mat"]
    rows = cache["rows"]
    cols = cache["cols"]
    scale_pair = cache["scale_pair"]
    h1_base = h1_thc - 0.5 * eta * S + beta_1 * np.eye(N)

    eigs = eigs_data["eigs"]
    vecs = eigs_data["vecs"].astype(np.float64)
    print(f"Loaded caches in {time.time() - t0:.2f}s", flush=True)

    # =========================================================================
    # TEST 1: Baseline orthogonal copy rotation + W-opt (0 change to error_2!)
    # =========================================================================
    print("\n=== TEST 1: Baseline (65, 60, 60) Exact Invariant Copy Rotation + W-opt ===", flush=True)
    with np.load(SAMPLE_NPZ, allow_pickle=False) as d:
        U_base = np.array(d["U"], dtype=np.float64)
        w_base = np.array(d["W"], dtype=np.float64)
        W_base = np.array(d["H2_I"], dtype=np.float64) - np.sum(w_base, axis=1)
    U_base = U_base / np.linalg.norm(U_base, axis=2, keepdims=True)
    m0 = eval_factorization_fast(U_base, w_base, W_base, H2_mat, h1_base, ecore, eta, beta_1, rows, cols, scale_pair)
    print(f"  Baseline unrounded: err2={m0['error_2']:.6f}, lam1={m0['lam1']:.3f}, lam2={m0['lam2']:.3f}, Lambda={m0['Lambda']:.3f}, E_gap={m0['E_gap']:.5f}, leff={m0['lambda_eff']:.4f}", flush=True)

    # First check per-rho exact Gram-weighted SVD truncation of C!
    R0, B0, C0 = w_base.shape
    w_rot = w_base.copy()
    W_rot = W_base.copy()
    for r in range(R0):
        w_rot[r], W_rot[r] = jacobi_rotate_copies(w_rot[r], W_rot[r], n_sweeps=4)
    m1 = eval_factorization_fast(U_base, w_rot, W_rot, H2_mat, h1_base, ecore, eta, beta_1, rows, cols, scale_pair)
    print(f"  After copy-rotation: err2={m1['error_2']:.6f}, lam1={m1['lam1']:.3f}, lam2={m1['lam2']:.3f}, Lambda={m1['Lambda']:.3f}, E_gap={m1['E_gap']:.5f}, leff={m1['lambda_eff']:.4f}", flush=True)

    # Optimize W on baseline
    X_rot = np.einsum("rbp,rbq,rbc->rcpq", U_base, U_base, w_rot, optimize=True)
    W_opt = optimize_W_for_fixed_X(X_rot, w_rot, W_rot, h1_base, ecore, eta, beta_1, egap_floor=3.930, maxiter=80)
    m2 = eval_factorization_fast(U_base, w_rot, W_opt, H2_mat, h1_base, ecore, eta, beta_1, rows, cols, scale_pair)
    print(f"  After copy-rot + W:  err2={m2['error_2']:.6f}, lam1={m2['lam1']:.3f}, lam2={m2['lam2']:.3f}, Lambda={m2['Lambda']:.3f}, E_gap={m2['E_gap']:.5f}, leff={m2['lambda_eff']:.4f}", flush=True)

    # =========================================================================
    # TEST 2: Pure-DF SVD of H2_s -> Exact minimal Lambda_h2 & E_gap check!
    # =========================================================================
    print("\n=== TEST 2: Top-L exact eigenmodes of H2_s -> E_gap & Pure-DF Lambda_h2 ===", flush=True)
    L_use = 340
    F_packed = (np.sqrt(eigs[:L_use])[None, :] * vecs[:, :L_use]).T  # (L, 2926)
    raw = F_packed / scale_pair[None, :]
    F_mats = np.zeros((L_use, N, N), dtype=np.float64)
    F_mats[:, rows, cols] = raw
    F_mats[:, cols, rows] = raw

    # Project baseline's WX onto F_mats to initialize w_F
    WX_base = np.einsum("rc,rcpq->pq", W_base, X_rot, optimize=True)
    WX_packed = WX_base[rows, cols] * scale_pair
    w_F_init = (F_packed @ WX_packed) / eigs[:L_use]

    # Compute exact eigen-decomposition of each F_m (76x76)
    f_l1 = np.zeros(L_use)
    f_tr = np.zeros(L_use)
    f_ranks_1e2 = np.zeros(L_use, dtype=int)
    for m in range(L_use):
        ev = np.linalg.eigvalsh(F_mats[m])
        f_l1[m] = np.sum(np.abs(ev))
        f_tr[m] = np.sum(ev)
        f_ranks_1e2[m] = int(np.sum(np.abs(ev) > 1e-2))

    # Optimize w_F for min E_gap and min lambda_eff
    def obj_egap(w_F):
        wx = np.tensordot(w_F, F_mats, axes=(0, 0))
        h1p = 0.5 * ((h1_base - wx) + (h1_base - wx).T)
        ev, V = np.linalg.eigh(h1p)
        lam1 = float(np.sum(np.abs(ev)))
        tr1 = float(np.sum(ev))
        e_gap = UPPER_ENERGY - (ecore - eta * beta_1 - (lam1 - tr1) - 0.5 * float(np.sum(w_F ** 2)))
        Vneg = V[:, ev < 0]
        Pneg = Vneg @ Vneg.T
        grad = 2.0 * np.tensordot(F_mats, Pneg, axes=([1, 2], [0, 1])) + w_F
        return e_gap, grad

    res_eg = minimize(obj_egap, w_F_init, jac=True, method="L-BFGS-B", options={"maxiter": 200})
    w_F_opt = res_eg.x
    wx_f = np.tensordot(w_F_opt, F_mats, axes=(0, 0))
    ev_f = np.linalg.eigvalsh(0.5 * ((h1_base - wx_f) + (h1_base - wx_f).T))
    lam1_f = float(np.sum(np.abs(ev_f)))
    lam2_f = 0.25 * float(np.sum((np.abs(w_F_opt + f_tr) + f_l1) ** 2))
    eg_f = UPPER_ENERGY - (ecore - eta * beta_1 - (lam1_f - float(np.sum(ev_f))) - 0.5 * float(np.sum(w_F_opt ** 2)))
    leff_f = float(np.sqrt(eg_f * (2.0 * (lam1_f + lam2_f) - eg_f)))
    print(f"  Exact top-{L_use} eigenmodes (unrotated Pure-DF):", flush=True)
    print(f"    76x76 rank (|ev|>1e-2): min={f_ranks_1e2.min()}, med={np.median(f_ranks_1e2):.1f}, max={f_ranks_1e2.max()}", flush=True)
    print(f"    Lambda_1={lam1_f:.4f}, Lambda_2={lam2_f:.4f}, Lambda={lam1_f+lam2_f:.4f}, E_gap={eg_f:.6f}, lambda_eff={leff_f:.4f}", flush=True)

    # =========================================================================
    # TEST 3: Pure THC (R=1, B=250..500, C=320..360) closed-form w test!
    # =========================================================================
    print("\n=== TEST 3: Pure THC (R=1) closed-form PSD projection from localized/DF vectors ===", flush=True)
    # Build a rich candidate pool of unit vectors from eigenvectors of top F_m matrices!
    # Weight each eigenvector v_j of F_m by |lambda_{m,j}|^2 (its contribution to H2_s!)
    pool_vecs = []
    pool_weights = []
    for m in range(L_use):
        ev, V = np.linalg.eigh(F_mats[m])
        for j in range(N):
            if abs(ev[j]) > 1e-3:
                pool_vecs.append(V[:, j])
                pool_weights.append(ev[j] ** 2)
    pool_vecs = np.array(pool_vecs)  # (~10000, 76)
    pool_weights = np.array(pool_weights)
    print(f"  Collected {len(pool_vecs)} weighted DF eigenvectors from top {L_use} eigenmodes", flush=True)

    # Also build exact column-pivoted QR / greedy max-residual selection in Sym(76) for Pure THC!
    # Evaluate Phi_pool = packed rank-1 matrices for top-weight unique vectors!
    # First pick top 2500 by weight, then run pivoted Cholesky / QR on their Sym(76) outer products!
    top_idx = np.argsort(pool_weights)[::-1][:2000]
    cand_u = pool_vecs[top_idx]  # (2000, 76)
    # Pack cand_u into (2000, 2926)
    Phi_cand = cand_u[:, rows] * cand_u[:, cols] * scale_pair[None, :]
    # Weight each candidate by its alignment with top-400 eigenmodes of H2_s: ||F_400 @ phi||^2
    F400 = (np.sqrt(eigs[:400])[None, :] * vecs[:, :400]).T  # (400, 2926)
    # Greedy orthogonal matching / Gram-Schmidt in F400 space to select maximally spanning B vectors!
    Proj_cand = Phi_cand @ vecs[:, :400]  # (2000, 400)
    # Weight columns by eigs[:400]
    WProj = Proj_cand * np.sqrt(eigs[:400])[None, :]  # (2000, 400)
    # Greedy column-pivoted selection of B=450 unit vectors
    selected = []
    resid = WProj.copy()  # (2000, 400)
    # Also include canonical orbital basis e_0..e_75? Let's stick to DF eigenvectors + standard basis!
    eye_u = np.eye(N)
    all_cand_u = np.vstack([cand_u, eye_u])
    Phi_all = all_cand_u[:, rows] * all_cand_u[:, cols] * scale_pair[None, :]
    WProj_all = (Phi_all @ vecs[:, :400]) * np.sqrt(eigs[:400])[None, :]
    # Fast pivoted QR on WProj_all.T (400 x 2076) using scipy.linalg.qr(..., pivoting=True)!
    from scipy.linalg import qr as scipy_qr
    _, _, piv = scipy_qr(WProj_all.T, pivoting=True, mode="economic")
    # Also test greedy max-norm on full H2_mat space
    for B_thc in [250, 300, 350, 400, 450]:
        u_sel = all_cand_u[piv[:B_thc]]
        Phi = u_sel[:, rows] * u_sel[:, cols] * scale_pair[None, :]  # (B, 2926)
        U_p, S_p, Vt_p = np.linalg.svd(Phi, full_matrices=False)
        # Keep non-degenerate singular values
        keep = S_p > 1e-6 * S_p[0]
        U_p, S_p, Vt_p = U_p[:, keep], S_p[keep], Vt_p[keep, :]
        # Exact optimal PSD projection in span(Phi)!
        M_mat = (Vt_p @ H2_mat) @ Vt_p.T
        M_mat = 0.5 * (M_mat + M_mat.T)
        em, Vm = np.linalg.eigh(M_mat)
        pos = em > 0
        C_thc = min(350, int(np.sum(pos)))
        idx_c = np.argsort(em)[::-1][:C_thc]
        X_opt_packed = (np.sqrt(em[idx_c])[:, None] * (Vm[:, idx_c].T @ Vt_p))  # (C, 2926)
        err2_thc = float(np.linalg.norm((X_opt_packed.T @ X_opt_packed) - H2_mat))
        # Recover exact w = U_p @ diag(1/S_p) @ Vm[:, idx_c] @ diag(sqrt(em[idx_c]))
        w_thc = (U_p / S_p[None, :]) @ (Vm[:, idx_c] * np.sqrt(em[idx_c])[None, :])  # (B, C)
        # Compute Lambda_h2 (with W=0 rough upper bound, and with optimal W~proj)
        lam2_raw = 0.25 * float(np.sum((np.abs(w_thc.sum(axis=0)) + np.abs(w_thc).sum(axis=0)) ** 2))
        print(f"  Pure-THC (R=1, B={B_thc:3d}, C={C_thc:3d}, rankPhi={keep.sum():3d}): exact init err2={err2_thc:.6f} Ha, raw_lam2={lam2_raw:.1f}", flush=True)

    # =========================================================================
    # TEST 4: Subspace-Clustered DF-THC (R = 4, 8, 12, 16, 20, 24, 30)!!
    # =========================================================================
    print("\n=== TEST 4: Subspace-Clustered DF-THC Initialization on REAL FeMoCo ===", flush=True)
    # Represent each of the top L_use eigenmodes F_m by its normalized squared matrix F_m^2 (76x76)
    # Wait: F_m^2 captures the EXACT orbital subspace support of F_m!
    F_sq = np.einsum("mik,mjk->mij", F_mats, F_mats)  # (L, 76, 76)
    F_sq_flat = F_sq.reshape(L_use, -1)
    F_sq_norm = F_sq_flat / np.maximum(np.linalg.norm(F_sq_flat, axis=1, keepdims=True), 1e-12)

    from scipy.cluster.vq import kmeans2

    for R_try, B_try, C_try in [
        (4, 96, 85),
        (6, 70, 58),
        (8, 60, 44),
        (10, 52, 35),
        (12, 48, 30),
        (12, 40, 30),
        (12, 32, 30),
        (15, 44, 24),
        (16, 36, 22),
        (16, 30, 22),
        (16, 26, 22),
        (20, 32, 18),
        (20, 26, 18),
        (24, 28, 15),
        (24, 24, 15),
        (30, 24, 12),
    ]:
        # Balanced greedy clustering of top L_tot = min(L_use, R_try * C_try) eigenmodes into R_try groups of size <= C_try!
        L_tot = min(L_use, R_try * C_try)
        # K-means centroids on F_sq_norm[:L_tot]
        rng = np.random.default_rng(42)
        centroids, _ = kmeans2(F_sq_norm[:L_tot], R_try, minit="++", iter=30, seed=42)
        # Assign modes in descending eigenvalue order to closest non-full cluster!
        sim = F_sq_norm[:L_tot] @ centroids.T  # (L_tot, R_try)
        groups: list[list[int]] = [[] for _ in range(R_try)]
        for m in range(L_tot):
            order = np.argsort(sim[m])[::-1]
            for g in order:
                if len(groups[g]) < C_try:
                    groups[g].append(m)
                    break
        # For each group rho, find best B_try unit vectors u_b^(rho) and solve exact w!
        # Wait: if B_try <= 76, top B_try eigenvectors of sum_{m in G_rho} F_m^2 is the optimal ORTHONORMAL subspace,
        # OR even better: take the pool of eigenvectors of F_m (m in G_rho) and use pivoted QR on their Sym(76) projections!
        U_init = np.zeros((R_try, B_try, N), dtype=np.float64)
        w_init = np.zeros((R_try, B_try, C_try), dtype=np.float64)
        X_rec_packed = np.zeros((R_try, C_try, len(rows)), dtype=np.float64)
        for r in range(R_try):
            gm = groups[r]
            if not gm:
                U_init[r, :, 0] = 1.0
                continue
            # Pool of eigenvectors from all F_m in this cluster
            ev_list = []
            wt_list = []
            for m in gm:
                ev, V = np.linalg.eigh(F_mats[m])
                for j in range(N):
                    if abs(ev[j]) > 1e-4:
                        ev_list.append(V[:, j])
                        wt_list.append(ev[j] ** 2)
            ev_arr = np.array(ev_list)
            wt_arr = np.array(wt_list)
            # Pick top B_try via pivoted QR weighted by cluster's F_packed[gm]!
            Phi_g = ev_arr[:, rows] * ev_arr[:, cols] * scale_pair[None, :]  # (K_pool, 2926)
            Target_g = F_packed[gm]  # (c_g, 2926)
            # Project onto Target_g (tiny c_g x K_pool) + SVD of Target_g
            Proj_g = Target_g @ Phi_g.T  # (c_g, K_pool)
            # Actually rank of Target_g is c_g <= C_try <= B_try!
            # Better: select vectors that minimize residual of Target_g via greedy OMP / pivoted QR on Phi_g weighted by wt_arr!
            if len(ev_arr) <= B_try:
                sel_u = np.vstack([ev_arr, np.eye(N)[: B_try - len(ev_arr)]])
            else:
                # Take top-weight eigenvectors + pivoted QR on Phi_g.T projected onto span(Target_g)
                # First normalize Target_g rows to unit vectors (weighted by eigs!)
                _, _, piv_g = scipy_qr(Proj_g, pivoting=True, mode="economic")
                # Also fill remaining slots (beyond c_g) with highest-weight unused eigenvectors from ev_arr
                chosen = list(piv_g[: min(B_try, len(gm))])
                chosen_set = set(chosen)
                for idx in np.argsort(wt_arr)[::-1]:
                    if len(chosen) >= B_try:
                        break
                    if int(idx) not in chosen_set:
                        chosen.append(int(idx))
                        chosen_set.add(int(idx))
                sel_u = ev_arr[chosen[:B_try]]
            U_init[r] = sel_u / np.linalg.norm(sel_u, axis=1, keepdims=True)
            # Exact least-squares solve for w_init[r, :, :len(gm)]!
            # min_w || Phi_r^T w - Target_g^T ||_F^2 -> ridge regularized lstsq
            Phi_r = U_init[r, :, rows] * U_init[r, :, cols] * scale_pair[None, :]  # (B_try, 2926)
            G_r = Phi_r @ Phi_r.T + 1e-9 * np.eye(B_try)
            RHS_r = Phi_r @ Target_g.T  # (B_try, c_g)
            w_r = np.linalg.solve(G_r, RHS_r)
            w_init[r, :, : len(gm)] = w_r
            X_rec_packed[r, : len(gm)] = w_r.T @ Phi_r

        X_2d_init = X_rec_packed.reshape(R_try * C_try, -1)
        err2_init = float(np.linalg.norm((X_2d_init.T @ X_2d_init) - H2_mat))
        # Quick W projection
        W_proj = np.zeros((R_try, C_try), dtype=np.float64)
        for r in range(R_try):
            for c_idx, m in enumerate(groups[r]):
                W_proj[r, c_idx] = w_F_opt[m]
        lam2_init = 0.25 * float(np.sum((np.abs(W_proj + w_init.sum(axis=1)) + np.abs(w_init).sum(axis=1)) ** 2))
        est = est_score_for_shape(R_try, B_try, C_try, leff=np.sqrt(3.96 * (2 * (13.0 + lam2_init) - 3.96)), beta=10)
        print(
            f"  DF-THC ({R_try:2d},{B_try:2d},{C_try:2d}) A={N+R_try*B_try:4d} RBC={R_try*B_try*C_try:6d}: "
            f"init_err2={err2_init:.5f} Ha, init_lam2={lam2_init:6.1f}, "
            f"est_T={est['t_tot']:5d}, est_Q={est['q_tot']:3d}, est_speedup={est['speedup']:5.2f}x",
            flush=True,
        )


if __name__ == "__main__":
    main()
