# Copyright 2026 Moonshot Research Lab #3
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
"""Moonshot Lab #3 (v3 Ultimate) — Block-Schur Coulomb-Exchange Separation + brot=7 Gauge-CD + 1/2/3-Bit Folded MBU.

Zero-trust end-to-end pipeline verified directly against Google's unmodified
`data/official/verifiers/dfthcsos/verify.py` on real 128 MB FeMoCo76o113e.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")

import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.linalg
import scipy.optimize
from scipy.optimize import linear_sum_assignment

if Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc").exists():
    BASE_DIR = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc")
else:
    BASE_DIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc")

VERIFIERS_ROOT = BASE_DIR / "data" / "official" / "verifiers"
KICKMIX_ROOT = BASE_DIR / "data" / "official" / "kickmix"
SAMPLE_DIR = BASE_DIR / "data" / "official" / "sample_submission" / "dfthcsos"
WORK_DIR = BASE_DIR / "moonshot_dfthcsos"
WORK_DIR.mkdir(parents=True, exist_ok=True)

for p in (str(KICKMIX_ROOT), str(VERIFIERS_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import kickmix as km  # noqa: E402
from dfthcsos.example_submission.angle_k_reference_circuit import write_kmx_family  # noqa: E402
from dfthcsos.scoreinfra.circuits import SELECTION_REGISTER, word_register  # noqa: E402
from dfthcsos.scoreinfra.dfthc_math import (  # noqa: E402
    build_h1_prime,
    evaluate_dfthc_angle_words,
    h1_thc_reconstruction_error,
    lambda_h2,
    reconstruct_u_vectors,
    reconstruct_x,
)
from dfthcsos.scoreinfra.reference import ELECTRONS, ORBITALS, UPPER_ENERGY  # noqa: E402
from dfthcsos.verify import (  # noqa: E402
    E_GAP_FLOOR,
    ERROR_1_THRESHOLD,
    ERROR_2_THRESHOLD,
    LAMBDA_FLOOR,
    QUBIT_CAP,
    heuristic_costs,
    verify,
)

N = ORBITALS  # 76
ETA = ELECTRONS  # 113
TRIL_ROWS, TRIL_COLS = np.tril_indices(N)
VOIGT_SCALE = np.where(TRIL_ROWS == TRIL_COLS, 1.0, math.sqrt(2.0))
M_PAIRS = len(TRIL_ROWS)  # 2926
DIAG_IDX = np.flatnonzero(TRIL_ROWS == TRIL_COLS)  # 76
OFF_IDX = np.flatnonzero(TRIL_ROWS != TRIL_COLS)  # 2850
BASELINE_SCORE = 3355599588.3155365


# =============================================================================
# STEP 0: Live KMX MBU Syntax Probe
# =============================================================================


def probe_kickmix() -> dict[str, Any]:
    b = km.CircuitBuilder()
    sel = b.create_quantum_register(2, "selection")
    w0 = b.create_quantum_register(1, "word_0")
    anc = b.alloc_qubits(1)[0]
    b.init_and(sel[0], sel[1], anc)
    b.cx(anc, w0[0])
    b.del_and(sel[0], sel[1], anc)
    probe_text = str(b.finish_circuit())
    hmr_line = next((s.strip() for s in probe_text.splitlines() if "HMR" in s), None)
    info: dict[str, Any] = {"mbu_mode": None}

    def _test_mbu(circ: km.Circuit) -> bool:
        try:
            sim = km.Simulator(batch_size=8 * 16, debug_print=False, seed=42, counting_operations=True)
            sim.use_same_registers_as(circ)
            addrs = np.tile(np.arange(8, dtype=np.int64), 16)
            abits = ((addrs[None, :] >> np.arange(3)[:, None]) & 1).astype(bool)
            for init_z in (False, True):
                sim.clear_for_shot()
                sim.write_across_shots(circ.register_data["selection"], abits)
                sim.write_across_shots(circ.register_data["word_0"], np.full((1, 8 * 16), init_z, dtype=bool))
                sim.do(circ)
                if np.any(sim.read_phase_flipped_across_shots()):
                    return False
                a0, a1, a2 = (addrs >> 0) & 1, (addrs >> 1) & 1, (addrs >> 2) & 1
                exp = ((a0 & a1) ^ (a2 & (1 ^ a0 ^ a1 ^ (a0 & a1))) ^ int(init_z)).astype(bool)
                if not np.array_equal(sim.read_across_shots(circ.register_data["word_0"])[0], exp):
                    return False
                if np.any(sim.read_across_shots(km.array([km.q(4)]))):
                    return False
            return True
        except Exception:
            return False

    hmr_cands = []
    if hmr_line:
        if re.match(r"^HMR\s+q\d+\s+b\d+", hmr_line):
            hmr_cands.append("HMR q{q} b{b}")
        elif re.match(r"^b\d+\s*=\s*HMR\s+q\d+", hmr_line):
            hmr_cands.append("b{b} = HMR q{q}")
        elif re.match(r"^HMR\s+q\d+\s*->\s*b\d+", hmr_line):
            hmr_cands.append("HMR q{q} -> b{b}")
    for c in ("HMR q{q} b{b}", "HMR q{q} -> b{b}", "b{b} = HMR q{q}"):
        if c not in hmr_cands:
            hmr_cands.append(c)

    for cand_hmr in hmr_cands:
        for cand_neg in ("NEG if b{b}", "NEG b{b}"):
            bt = km.CircuitBuilder()
            bt.create_quantum_register(3, "selection")
            bt.create_quantum_register(1, "word_0")
            bt.alloc_qubits(1)
            base_txt = str(bt.finish_circuit()).rstrip()
            lines = [
                base_txt, "X q4", "CX q0 q4", "CX q1 q4", "CCX q0 q1 q4",
                "CCX q0 q1 q3", "CCX q2 q4 q3", cand_hmr.format(q=4, b=0),
                cand_neg.format(b=0), "Z q0 if b0", "Z q1 if b0", "CZ q0 q1 if b0",
            ]
            try:
                ct = km.Circuit("\n".join(lines))
                if _test_mbu(ct):
                    info["mbu_mode"] = "kmx"
                    info["kmx_hmr_fmt"] = cand_hmr
                    info["kmx_neg_fmt"] = cand_neg
                    print(f"[STEP 0] KMX MBU VERIFIED: hmr={cand_hmr!r}, neg={cand_neg!r}", flush=True)
                    return info
            except Exception:
                pass
    return info


# =============================================================================
# STEP 1: Instant Cached FeMoCo + Block-Schur Decomposition Cache
# =============================================================================


def load_femoco() -> dict[str, Any]:
    t0 = time.time()
    c = np.load(WORK_DIR / "femoco_cache.npz", allow_pickle=False)
    e = np.load(WORK_DIR / "femoco_eigh.npz", allow_pickle=False)
    ref = {
        "orbitals": int(c["orbitals"]),
        "electrons": int(c["electrons"]),
        "ecore": float(c["ecore"]),
        "oei": c["oei"],
        "tei": c["tei"],
        "h1_thc": c["h1_thc"],
    }
    S = c["S"]
    beta_1 = float(c["beta_1"])
    G_target = e["G_target"]
    evals_desc = e["evals_desc"]
    evecs_desc = e["evecs_desc"]

    schur_path = WORK_DIR / "femoco_schur.npz"
    if schur_path.exists():
        sc = np.load(schur_path, allow_pickle=False)
        ev_O_desc = sc["ev_O_desc"]
        V_O_desc = sc["V_O_desc"]
        J_blk = sc["J_blk"]
        B_blk = sc["B_blk"]
    else:
        t1 = time.time()
        J_blk = G_target[np.ix_(DIAG_IDX, DIAG_IDX)].copy()
        B_blk = G_target[np.ix_(DIAG_IDX, OFF_IDX)].copy()
        G_OO = G_target[np.ix_(OFF_IDX, OFF_IDX)].copy()
        ev_O, V_O = scipy.linalg.eigh(G_OO)
        ev_O_desc = ev_O[::-1].copy()
        V_O_desc = V_O[:, ::-1].copy()
        np.savez(schur_path, ev_O_desc=ev_O_desc, V_O_desc=V_O_desc, J_blk=J_blk, B_blk=B_blk)
        print(f"[STEP 1] Computed & cached Block-Schur eigh(G_OO 2850x2850) in {time.time() - t1:.2f}s", flush=True)

    print(f"[STEP 1] Loaded FeMoCo cache + Schur blocks in {time.time() - t0:.2f}s", flush=True)
    return {
        "ref": ref, "S": S, "beta_1": beta_1,
        "H1_I_fixed": c["H1_I"], "Hsym_lower_fixed": c["Hsym_lower"],
        "G_target": G_target, "evals_desc": evals_desc, "evecs_desc": evecs_desc,
        "J_blk": J_blk, "B_blk": B_blk, "ev_O_desc": ev_O_desc, "V_O_desc": V_O_desc,
        "h1_base": ref["h1_thc"] - 0.5 * ETA * S + beta_1 * np.eye(N),
        "C0_gap": float(UPPER_ENERGY - ref["ecore"] + ETA * beta_1),
    }


def X_to_voigt(X: np.ndarray) -> np.ndarray:
    return X[..., TRIL_ROWS, TRIL_COLS] * VOIGT_SCALE


def voigt_to_sym(v: np.ndarray) -> np.ndarray:
    mat = np.zeros((N, N), dtype=np.float64)
    mat[TRIL_ROWS, TRIL_COLS] = v / VOIGT_SCALE
    return mat + mat.T - np.diag(np.diag(mat))


# =============================================================================
# STEP 2A: Block-Schur Coulomb-Exchange Separation + Exact VarPro L-BFGS-B!
# =============================================================================


def compute_best_schur_split(ctx: dict[str, Any], max_K_O: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute optimal Loewner-maximal damped Schur split:
      G_target ~= G_pure_diag(S_J) + L_off @ L_off.T
    Returns: (S_J (76,76) PSD, L_off (2926, K_O), exact_err2).
    """
    J_blk = ctx["J_blk"]
    B_blk = ctx["B_blk"]
    ev_O = ctx["ev_O_desc"]
    V_O = ctx["V_O_desc"]
    G_target = ctx["G_target"]

    K_O = min(max_K_O, int(np.sum(ev_O > 1e-6)))
    s_o = ev_O[:K_O]
    v_o = V_O[:, :K_O]
    BV = B_blk @ v_o  # (76, K_O)

    best_err, best_pair = 1e9, None
    for reg in (0.0, 1e-5, 1e-4, 5e-4, 2e-3, 1e-2):
        inv_s = 1.0 / (s_o + reg)
        M_D = (BV * inv_s[None, :]) @ BV.T
        M_D = 0.5 * (M_D + M_D.T)
        S_raw = J_blk - M_D
        ev_j, V_j = np.linalg.eigh(S_raw)
        pos_j = np.maximum(ev_j, 0.0)
        S_J = (V_j * pos_j[None, :]) @ V_j.T
        # Exact off-diagonal factor L_off (2926, K_O)
        L_off = np.zeros((M_PAIRS, K_O), dtype=np.float64)
        # Choose top block scale = BV / sqrt(s_o + reg) and bottom = v_o * sqrt(s_o)
        # Note: cross block is BV * sqrt(s_o/(s_o+reg)) @ v_o.T ~= B_blk!
        L_off[DIAG_IDX, :] = BV * np.sqrt(inv_s)[None, :]
        L_off[OFF_IDX, :] = v_o * np.sqrt(s_o)[None, :]

        G_rec = L_off @ L_off.T
        G_rec[np.ix_(DIAG_IDX, DIAG_IDX)] += S_J
        err = float(np.linalg.norm(G_rec - G_target))
        if err < best_err:
            best_err = err
            best_pair = (S_J, L_off, err)
    return best_pair


def quartimax_localize_all(X_modes: np.ndarray, sweeps: int = 2) -> np.ndarray:
    """Fast vectorized closed-form 2D Quartimax O(K) rotation on all K modes."""
    K = X_modes.shape[0]
    X = X_modes.reshape(K, N * N).copy()
    for _ in range(sweeps):
        for i in range(K - 1):
            xi = X[i]
            xi2 = xi * xi
            # Vectorized evaluation against all j > i
            X_rem = X[i + 1 :]
            X_rem2 = X_rem * X_rem
            A_q = np.sum((xi2[None, :] - X_rem2) ** 2 - 4.0 * xi2[None, :] * X_rem2, axis=1)
            B_q = 4.0 * np.sum((xi[None, :] * X_rem) * (xi2[None, :] - X_rem2), axis=1)
            # Only apply top beneficial rotations
            mags = A_q * A_q + B_q * B_q
            if np.max(mags) < 1e-16:
                continue
            phis = 0.25 * np.arctan2(B_q, A_q)
            order = np.argsort(-np.abs(phis))[: min(16, K - 1 - i)]
            for idx_r in order:
                phi = float(phis[idx_r])
                if abs(phi) < 1e-3:
                    continue
                j = i + 1 + int(idx_r)
                xj = X[j]
                c, s = math.cos(phi), math.sin(phi)
                u, v = xi * c + xj * s, -xi * s + xj * c
                if float(np.sum(u ** 4 + v ** 4)) > float(np.sum(xi2 ** 2 + (xj * xj) ** 2)) + 1e-12:
                    X[i], X[j] = u, v
                    xi, xi2 = u, u * u
    return X.reshape(K, N, N)


def fit_group_varpro(
    X_grp: np.ndarray,
    B: int,
    maxiter: int = 35,
    ridge: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact Variable-Projection L-BFGS-B fitting B shared unit vectors U (B, N) + exact w*(U) (B, C)
    to C symmetric target matrices X_grp (C, N, N)."""
    C_grp = X_grp.shape[0]
    # Smart initialization: pivoted Cholesky on weighted eigenvectors of X_grp
    c_vecs, c_ws = [], []
    for mat in X_grp:
        ev_m, V_m = np.linalg.eigh(mat)
        ord_m = np.argsort(-np.abs(ev_m))
        for idx_e in ord_m[: min(N, max(8, B // max(1, C_grp) + 6))]:
            if abs(ev_m[idx_e]) > 1e-5:
                c_vecs.append(V_m[:, idx_e])
                c_ws.append(abs(ev_m[idx_e]))
    if len(c_vecs) < B:
        # Pad with canonical basis on highest-energy orbitals of X_grp
        orb_en = np.sum(X_grp ** 2, axis=(0, 2))
        for p in np.argsort(-orb_en):
            if len(c_vecs) >= B:
                break
            e_p = np.zeros(N)
            e_p[int(p)] = 1.0
            c_vecs.append(e_p)
            c_ws.append(1e-4)
    V_pool = np.asarray(c_vecs, dtype=np.float64)
    w_pool = np.asarray(c_ws, dtype=np.float64)
    top_m = min(len(V_pool), max(5 * B, 220))
    top_idx = np.argsort(-w_pool)[:top_m]
    V_pool, w_pool = V_pool[top_idx], w_pool[top_idx]

    P_pool = (V_pool @ V_pool.T) ** 2
    diag_res = (w_pool ** 2) * np.diag(P_pool)
    selected = []
    L_chol = np.zeros((top_m, B), dtype=np.float64)
    for bi in range(B):
        piv = int(np.argmax(diag_res))
        if diag_res[piv] <= 1e-14:
            for j in range(top_m):
                if j not in selected:
                    piv = j
                    break
            selected.append(piv)
            continue
        selected.append(piv)
        col = (w_pool * w_pool[piv]) * P_pool[:, piv]
        if bi > 0:
            col = col - L_chol[:, :bi] @ L_chol[piv, :bi]
        L_chol[:, bi] = col / math.sqrt(max(1e-18, float(col[piv])))
        diag_res = np.maximum(0.0, diag_res - L_chol[:, bi] ** 2)
        diag_res[piv] = -1.0
    U0 = V_pool[selected].copy()
    U0 /= np.maximum(np.linalg.norm(U0, axis=1, keepdims=True), 1e-12)
    I_B = ridge * np.eye(B)
    X_grp_flat = X_grp  # (C_grp, N, N)

    def obj_and_grad(u_flat: np.ndarray) -> tuple[float, np.ndarray]:
        U_raw = u_flat.reshape(B, N)
        nrm = np.maximum(np.linalg.norm(U_raw, axis=1, keepdims=True), 1e-12)
        U_n = U_raw / nrm
        P = (U_n @ U_n.T) ** 2
        RHS = np.einsum("bp,cpq,bq->bc", U_n, X_grp_flat, U_n, optimize=True)
        w_opt = scipy.linalg.solve(P + I_B, RHS, assume_a="pos")
        X_rec = np.einsum("bp,bq,bc->cpq", U_n, U_n, w_opt, optimize=True)
        E = X_rec - X_grp_flat
        loss = 0.5 * float(np.sum(E * E)) + 0.5 * ridge * float(np.sum(w_opt * w_opt))
        # Envelope theorem gradient w.r.t. U_n
        g_Un = 2.0 * np.einsum("bc,cpq,bq->bp", w_opt, E, U_n, optimize=True)
        # Chain rule through row normalization U_n = U_raw / nrm
        g_raw = (g_Un - np.sum(g_Un * U_n, axis=1, keepdims=True) * U_n) / nrm
        return loss, g_raw.ravel()

    res = scipy.optimize.minimize(
        obj_and_grad, U0.ravel(), method="L-BFGS-B", jac=True,
        options={"maxiter": maxiter, "ftol": 1e-10},
    )
    U_fin = res.x.reshape(B, N)
    U_fin /= np.maximum(np.linalg.norm(U_fin, axis=1, keepdims=True), 1e-12)
    P = (U_fin @ U_fin.T) ** 2
    RHS = np.einsum("bp,cpq,bq->bc", U_fin, X_grp_flat, U_fin, optimize=True)
    w_fin = scipy.linalg.solve(P + I_B, RHS, assume_a="pos")
    E_fin = np.einsum("bp,bq,bc->cpq", U_fin, U_fin, w_fin, optimize=True) - X_grp_flat
    return U_fin, w_fin, float(np.linalg.norm(E_fin))


def factor_sparse_diagonal_S(S_J: np.ndarray, B: int, M_modes: int, n_iters: int = 25) -> tuple[np.ndarray, np.ndarray, float]:
    """Factor 76x76 PSD S_J ~= A^T A where each column of A has <= B nonzeros (using ONLY 1-hot e_p vectors!).
    Wait: for DF-THC with R_d groups of (B, C_d), each group picks B orbitals S_rho and fits C_d diagonal modes!
    Here we return (U_d (R_d, B, 76), w_d (R_d, B, C_d), err) for R_d groups!
    """
    ev, V = np.linalg.eigh(S_J)
    pos = ev > 1e-8
    ev = ev[pos][::-1]
    V = V[:, pos][:, ::-1]
    L_s = V * np.sqrt(ev)[None, :]  # (76, r_s)
    r_s = L_s.shape[1]
    if B >= N:
        # Exact 1-group canonical representation!
        U_1 = np.eye(N, dtype=np.float64)[None, :, :]  # (1, 76, 76)
        w_1 = np.zeros((1, N, max(M_modes, r_s)), dtype=np.float64)
        w_1[0, :, :r_s] = L_s
        return U_1, w_1, 0.0
    # For B < 76: alternating B-sparse factorization S_J ~= A @ A.T with A (76, M_modes), col-sparsity <= B
    rng = np.random.default_rng(42)
    A = np.zeros((N, M_modes), dtype=np.float64)
    A[:, : min(r_s, M_modes)] = L_s[:, : min(r_s, M_modes)]
    if M_modes > r_s:
        A[:, r_s:] = 0.02 * rng.standard_normal((N, M_modes - r_s))
    # Enforce col B-sparsity and alternate Procrustes + B-sparse projection!
    for _ in range(n_iters):
        # Project each column to top-B magnitude entries
        idx_k = np.argpartition(np.abs(A), N - B, axis=0)[N - B :, :]
        mask = np.zeros_like(A, dtype=bool)
        np.put_along_axis(mask, idx_k, True, axis=0)
        A[~mask] = 0.0
        # Optimal orthogonal mixing Q in O(M_modes) aligning A to L_s (Procrustes!)
        U_p, _, Vt_p = np.linalg.svd(L_s.T @ A, full_matrices=False)
        # Update A -> L_s @ U_p @ Vt_p on support? Even better: direct projected gradient on 0.5||AA^T - S_J||_F^2
        R_s = A @ A.T - S_J
        grad = 2.0 * (R_s @ A)
        # Exact step size via line search along masked gradient
        g_m = np.where(mask, grad, 0.0)
        denom = float(np.sum(g_m * g_m)) + 1e-18
        step = min(0.05, 0.5 * float(np.sum(R_s * R_s)) / denom)
        A = A - step * g_m
    err = float(np.linalg.norm(A @ A.T - S_J))
    return A, mask, err


def track_schur_compact(ctx: dict[str, Any]) -> list[dict[str, Any]]:
    """Track S: Block-Schur Coulomb-Exchange Separation + Exact VarPro L-BFGS-B for brot=7 compact shapes!"""
    cands = []
    # Shape 1: (R=5, B=76, C=76) -> Group 0 is 100% EXACT canonical I_76 for S_J (0.000 mHa, ~90% hard DCs!),
    # Groups 1..4 fit K_O = 260..280 localized exchange modes with B=76 VarPro!
    for R, B, C, K_O in [(5, 76, 76, 280), (5, 76, 68, 256), (6, 60, 60, 280), (8, 44, 44, 280)]:
        t0 = time.time()
        S_J, L_off, schur_err = compute_best_schur_split(ctx, max_K_O=K_O)
        ev_j, V_j = np.linalg.eigh(S_J)
        pos_j = ev_j > 1e-7
        r_j = int(np.sum(pos_j))
        print(f"  [SCHUR ({R},{B},{C})] K_O={L_off.shape[1]}, rank(S_J)={r_j}, schur_err={schur_err*1e3:.3f} mHa", flush=True)

        # Unpack L_off columns to symmetric matrices and localize with Quartimax!
        K_eff = L_off.shape[1]
        X_off = np.array([voigt_to_sym(L_off[:, k]) for k in range(K_eff)])
        X_off = quartimax_localize_all(X_off, sweeps=2)

        if B >= N and C >= r_j:
            # Group 0 holds ALL of S_J EXACTLY in canonical basis I_76!
            R_off = R - 1
            U_all = np.zeros((R, B, N), dtype=np.float64)
            w_all = np.zeros((R, B, C), dtype=np.float64)
            U_all[0] = np.eye(N, dtype=np.float64)
            ev_jp = ev_j[pos_j][::-1]
            V_jp = V_j[:, pos_j][:, ::-1]
            w_all[0, :, :r_j] = V_jp * np.sqrt(ev_jp)[None, :]
            # If C > r_j, remaining slots in Group 0 stay 0
            modes_to_cluster = X_off
            start_r = 1
        else:
            # Combine S_J modes + X_off modes into R VarPro groups (with S_J modes kept pure-diagonal init!)
            R_off = R
            ev_jp = ev_j[pos_j][::-1]
            V_jp = V_j[:, pos_j][:, ::-1]
            X_diag = np.array([np.diag(V_jp[:, k] * math.sqrt(float(ev_jp[k]))) for k in range(r_j)])
            modes_to_cluster = np.concatenate([X_diag, X_off], axis=0)[: R * C]
            U_all = np.zeros((R, B, N), dtype=np.float64)
            w_all = np.zeros((R, B, C), dtype=np.float64)
            start_r = 0

        # Cluster modes_to_cluster into R_off balanced clusters of size <= C by orbital density profile!
        M_m = modes_to_cluster.shape[0]
        profs = np.sum(modes_to_cluster ** 2, axis=2)  # (M_m, N)
        profs /= np.maximum(np.linalg.norm(profs, axis=1, keepdims=True), 1e-15)
        m_norms = np.linalg.norm(modes_to_cluster.reshape(M_m, -1), axis=1)
        order_m = np.argsort(-m_norms)

        # Farthest-first seeds among highest-energy modes
        seeds = [int(order_m[0])]
        cents = [profs[seeds[0]].copy()]
        for _ in range(1, R_off):
            pool = order_m[: min(M_m, max(R_off * 6, 120))]
            sims = profs[pool] @ np.asarray(cents).T
            max_s = np.max(sims, axis=1)
            for si, p_idx in enumerate(pool):
                if int(p_idx) in seeds:
                    max_s[si] = 2.0
            nxt = int(pool[int(np.argmin(max_s))])
            seeds.append(nxt)
            cents.append(profs[nxt].copy())
        cents_arr = np.asarray(cents, dtype=np.float64)

        groups: list[list[int]] = [[] for _ in range(R_off)]
        for k in order_m:
            sims = cents_arr @ profs[int(k)]
            for g in np.argsort(-sims):
                if len(groups[int(g)]) < C:
                    groups[int(g)].append(int(k))
                    cents_arr[int(g)] = 0.85 * cents_arr[int(g)] + 0.15 * profs[int(k)]
                    cents_arr[int(g)] /= float(np.linalg.norm(cents_arr[int(g)])) + 1e-15
                    break

        for gi in range(R_off):
            idxs = groups[gi]
            if not idxs:
                U_all[start_r + gi] = np.eye(N)[:B]
                continue
            U_g, w_g, _ = fit_group_varpro(modes_to_cluster[idxs], B=B, maxiter=35)
            U_all[start_r + gi] = U_g
            w_all[start_r + gi, :, : len(idxs)] = w_g

        # Evaluate exact error_2 against full G_target!
        X_rec = reconstruct_x(U_all, w_all)
        X_rec = np.tril(X_rec) + np.swapaxes(np.tril(X_rec, k=-1), -1, -2)
        Xv = X_to_voigt(X_rec).reshape(R * C, M_PAIRS)
        err2 = float(np.linalg.norm(Xv.T @ Xv - ctx["G_target"]))
        print(f"  [SCHUR ({R},{B},{C})] VarPro done in {time.time()-t0:.1f}s -> exact err2 = {err2*1e3:.3f} mHa", flush=True)
        if err2 <= 0.0185:
            W_init = -np.sum(w_all, axis=1)
            cands.append({"name": f"schur_{R}_{B}_{C}", "U": U_all, "w": w_all, "W": W_init, "err2_cont": err2})
    return cands


# =============================================================================
# STEP 2B: Track B — Fast Surgical Baseline Compression (Guaranteed PASS @ brot=7!)
# =============================================================================


def re_solve_w_from_Xpk(U: np.ndarray, X_target_pk: np.ndarray, reg: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    R, B, _ = U.shape
    C = X_target_pk.shape[1]
    Un = U / np.maximum(np.linalg.norm(U, axis=2, keepdims=True), 1e-12)
    w_new = np.zeros((R, B, C), dtype=np.float64)
    X_new_pk = np.zeros_like(X_target_pk)
    I_B = reg * np.eye(B)
    for r in range(R):
        Phi = Un[r][:, TRIL_ROWS] * Un[r][:, TRIL_COLS] * VOIGT_SCALE[None, :]
        wr = scipy.linalg.solve(Phi @ Phi.T + I_B, Phi @ X_target_pk[r].T, assume_a="pos")
        w_new[r] = wr
        X_new_pk[r] = wr.T @ Phi
    return w_new, X_new_pk


def track_surgical_baseline(ctx: dict[str, Any], U_s: np.ndarray, w_s: np.ndarray, W_s: np.ndarray) -> list[dict[str, Any]]:
    R0, B0, C0 = w_s.shape
    U0 = U_s / np.linalg.norm(U_s, axis=2, keepdims=True)
    X0 = reconstruct_x(U0, w_s)
    X0 = 0.5 * (X0 + np.swapaxes(X0, -1, -2))
    X0_pk = X0[:, :, TRIL_ROWS, TRIL_COLS] * VOIGT_SCALE[None, None, :]
    r_en = np.sum(X0_pk ** 2, axis=(1, 2))
    r_ord = np.argsort(-r_en)

    cands = []
    # Shapes targeting brot=7 Qubit-Cliff Bypass (B in [33, 64] => Q_ht = 269!)
    for R, B, C in [(65, 60, 16), (65, 48, 16), (52, 48, 16), (48, 44, 16), (40, 44, 20), (36, 48, 20)]:
        sel_r = r_ord[:R]
        U_r, w_r, W_r, X_r = U0[sel_r].copy(), w_s[sel_r].copy(), W_s[sel_r].copy(), X0_pk[sel_r].copy()
        # Exact copy-SVD truncation to C
        w_c = np.zeros((R, B0, C))
        W_c = np.zeros((R, C))
        X_c = np.zeros((R, C, M_PAIRS))
        for r in range(R):
            us, ss, vts = np.linalg.svd(X_r[r], full_matrices=False)
            w_c[r] = w_r[r] @ us[:, :C]
            W_c[r] = W_r[r] @ us[:, :C]
            X_c[r] = ss[:C, None] * vts[:C]
        # Prune B and refit w
        U_b = np.zeros((R, B, N))
        for r in range(R):
            keep = np.argsort(-np.linalg.norm(w_c[r], axis=1))[:B]
            U_b[r] = U_r[r, keep]
        w_fin, X_fin_pk = re_solve_w_from_Xpk(U_b, X_c, reg=1e-5)
        err2 = float(np.linalg.norm(X_fin_pk.reshape(R * C, M_PAIRS).T @ X_fin_pk.reshape(R * C, M_PAIRS) - ctx["G_target"]))
        print(f"  [TRACK B] ({R:2d},{B:2d},{C:2d}) A={N+R*B:4d} err2={err2*1e3:6.3f} mHa", flush=True)
        if err2 <= 0.0190:
            cands.append({"name": f"surg_{R}_{B}_{C}", "U": U_b, "w": w_fin, "W": W_c, "X_pk": X_c, "err2_cont": err2})
    return cands


# =============================================================================
# STEP 3: Exact O(C) Jacobi + Convex W + Gauge-Constrained brot=7 Joint-CD + beta_2 Decoupling
# =============================================================================


def optimize_orthogonal_Q(w: np.ndarray, W: np.ndarray, sweeps: int = 2) -> tuple[np.ndarray, np.ndarray]:
    R, B, C = w.shape
    if C <= 1:
        return w.copy(), W.copy()
    w_out, W_out = w.copy(), W.copy()
    angles = np.linspace(-math.pi / 4.0, math.pi / 4.0, 21)
    ca, sa = np.cos(angles), np.sin(angles)
    mid = 10
    for rho in range(R):
        M = np.vstack([w_out[rho], (W_out[rho] + np.sum(w_out[rho], axis=0))[None, :]])
        Wv = W_out[rho].copy()
        for _ in range(sweeps):
            imp = False
            for i in range(C - 1):
                for j in range(i + 1, C):
                    u, v = M[:, i], M[:, j]
                    vals = np.sum(np.abs(u[:, None] * ca + v[:, None] * sa), axis=0) ** 2 + \
                           np.sum(np.abs(-u[:, None] * sa + v[:, None] * ca), axis=0) ** 2
                    bi = int(np.argmin(vals))
                    if vals[bi] + 1e-10 < vals[mid]:
                        c, s = math.cos(angles[bi]), math.sin(angles[bi])
                        M[:, i], M[:, j] = u * c + v * s, -u * s + v * c
                        Wv[i], Wv[j] = Wv[i] * c + Wv[j] * s, -Wv[i] * s + Wv[j] * c
                        imp = True
            if not imp:
                break
        w_out[rho], W_out[rho] = M[:B], Wv
    return w_out, W_out


def optimize_W_convex(
    X_dec: np.ndarray, w: np.ndarray, W_init: np.ndarray, ctx: dict[str, Any], maxiter: int = 80
) -> np.ndarray:
    R, B, C = w.shape
    X_flat = X_dec.reshape(R * C, N * N)
    s_rc = np.sum(w, axis=1).ravel()
    a_rc = np.sum(np.abs(w), axis=1).ravel()
    h1_base, C0_gap = ctx["h1_base"], ctx["C0_gap"]
    W_cur = W_init.ravel().copy()

    def obj(Wv: np.ndarray):
        h1_p = h1_base - (Wv @ X_flat).reshape(N, N)
        h1_p = 0.5 * (h1_p + h1_p.T)
        ev, V = np.linalg.eigh(h1_p)
        abs_ev = np.sqrt(ev * ev + 1e-8)
        sgn_ev = ev / abs_ev
        lam1 = float(np.sum(abs_ev))
        tr1 = float(np.sum(ev))
        u = Wv + s_rc
        abs_u = np.sqrt(u * u + 1e-8)
        term = abs_u + a_rc
        lam2 = 0.25 * float(np.sum(term * term))
        Lam = lam1 + lam2
        egap = float(C0_gap + (lam1 - tr1) + 0.5 * np.sum(Wv * Wv))
        rad = max(1e-6, egap * (2.0 * Lam - egap))
        leff = math.sqrt(rad)

        pen, dL, dG = 0.0, 0.0, 0.0
        if Lam < 49.30:
            d = 49.30 - Lam
            pen += 300.0 * d * d
            dL -= 600.0 * d
        if egap < 3.930:
            d = 3.930 - egap
            pen += 8000.0 * d * d
            dG -= 16000.0 * d
        if egap > 20.0:
            d = egap - 20.0
            pen += 100.0 * d * d
            dG += 200.0 * d
        cL = (egap / leff) + dL
        cG = ((Lam - egap) / leff) + dG
        G_h1 = (V * (cL * sgn_ev + cG * (sgn_ev - 1.0))[None, :]) @ V.T
        grad = -(X_flat @ G_h1.ravel()) + cL * (0.5 * term * (u / abs_u)) + cG * Wv
        return float(leff + pen), grad

    res = scipy.optimize.minimize(obj, W_cur, method="L-BFGS-B", jac=True, options={"maxiter": maxiter})
    return res.x.reshape(R, C)


def encode_vectors_gauge_a(vectors: np.ndarray, tree_edges: np.ndarray, brot: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact 1-bit sign-gauge elimination: word in [0, 2^(brot-1)-1] => MSB identically 0!
    Returns (words, exact_free_mask).
    """
    A = vectors.shape[0]
    half_scale = 1 << (brot - 1)
    nrms = np.linalg.norm(vectors, axis=1, keepdims=True)
    a = np.where(nrms > 0, vectors / np.maximum(nrms, 1e-30), 0.0)
    z = nrms[:, 0] == 0.0
    if np.any(z):
        a[z, 0] = 1.0
    words = np.zeros((A, N - 1), dtype=np.int64)
    for t in range(N - 2, -1, -1):
        p, c = int(tree_edges[t, 0]), int(tree_edges[t, 1])
        x, y = a[:, p], a[:, c]
        r = np.hypot(x, y)
        flip = (y < 0.0) | ((y == 0.0) & (x < 0.0))
        r_s = np.where(flip, -r, r)
        th = np.where(r == 0.0, 0.0, np.arctan2(np.where(flip, -y, y), np.where(flip, -x, x)))
        w = np.rint((th / math.pi) * half_scale).astype(np.int64)
        at_pi = w >= half_scale
        w = np.where(at_pi, 0, w)
        r_s = np.where(at_pi, -r_s, r_s)
        words[:, t] = np.where(r == 0.0, 0, w)
        a[:, p] = r_s
        a[:, c] = 0.0

    # Exact forward propagation to detect ALL exact zero-amplitude hard don't-cares!
    v = np.zeros((A, N), dtype=np.float64)
    v[:, 0] = 1.0
    exact_free = np.zeros((A, N - 1), dtype=bool)
    for t in range(N - 1):
        p, c = int(tree_edges[t, 0]), int(tree_edges[t, 1])
        vp, vc = v[:, p].copy(), v[:, c].copy()
        exact_free[:, t] = (vp == 0.0) & (vc == 0.0)
        th = math.pi * (words[:, t] / float(half_scale))
        ct, st = np.cos(th), np.sin(th)
        v[:, p] = ct * vp - st * vc
        v[:, c] = st * vp + ct * vc
    return words, exact_free


def joint_cd_h1_gauge(
    h1p: np.ndarray,
    tree_edges: np.ndarray,
    brot: int,
    gauge_constrain: bool = True,
    words_init: np.ndarray | None = None,
    n_sweeps: int = 6,
    deltas: tuple[int, ...] = (-2, -1, 0, 1, 2),
) -> tuple[np.ndarray, np.ndarray, float]:
    """Theorem F0 + Theorem 2: Joint Frobenius CD on h1_prime with optional Exact 1-Bit Sign-Gauge!"""
    ev1, V1 = np.linalg.eigh(h1p)
    targets = V1.T
    scale = 1 << (brot - 1)
    if words_init is None:
        words, _ = encode_vectors_gauge_a(targets, tree_edges, brot)
    else:
        words = words_init.copy()

    p_arr = tree_edges[:, 0].astype(np.int64)
    c_arr = tree_edges[:, 1].astype(np.int64)
    d_arr = np.array(deltas, dtype=np.int64)
    n_d = len(d_arr)
    max_w = (scale - 1) if gauge_constrain else ((1 << brot) - 1)

    def fast_rec_from(v_init: np.ndarray, angles: np.ndarray, start_idx: int) -> np.ndarray:
        vv = v_init.copy()
        for k in range(start_idx, N - 1):
            p, c = p_arr[k], c_arr[k]
            vp, vc = vv[:, p].copy(), vv[:, c].copy()
            th = math.pi * angles[:, k]
            cs, sn = np.cos(th), np.sin(th)
            vv[:, p] = cs * vp - sn * vc
            vv[:, c] = sn * vp + cs * vc
        return vv

    u_cur = reconstruct_u_vectors(words / float(scale), tree_edges)
    R_mat = np.einsum("j,jp,jq->pq", ev1, u_cur, u_cur) - h1p
    order_j = np.argsort(-np.abs(ev1))

    for _ in range(n_sweeps):
        for j in order_j:
            lam_j = float(ev1[j])
            if abs(lam_j) < 0.004:
                continue
            v_j = u_cur[j]
            R_wo = R_mat - lam_j * np.outer(v_j, v_j)
            w_row = words[j].copy()
            v_pref = np.zeros(N)
            v_pref[0] = 1.0
            for idx in range(N - 1):
                cw = int(w_row[idx])
                if gauge_constrain:
                    cand_w = np.clip(cw + d_arr, 0, max_w)
                else:
                    cand_w = (cw + d_arr) & max_w
                w_batch = np.tile(w_row, (n_d, 1))
                w_batch[:, idx] = cand_w
                v_batch = fast_rec_from(np.tile(v_pref, (n_d, 1)), w_batch / float(scale), idx)
                vals = lam_j * np.sum((v_batch @ R_wo) * v_batch, axis=1)
                w_row[idx] = cand_w[int(np.argmin(vals))]
                p, c = p_arr[idx], c_arr[idx]
                th = math.pi * (w_row[idx] / float(scale))
                cs, sn = math.cos(th), math.sin(th)
                vp, vc = v_pref[p], v_pref[c]
                v_pref[p] = cs * vp - sn * vc
                v_pref[c] = sn * vp + cs * vc
            words[j] = w_row
            u_cur[j] = v_pref
            R_mat = R_wo + lam_j * np.outer(v_pref, v_pref)
    return words, u_cur, float(np.linalg.norm(R_mat))


def solve_one_body_f0(
    X_dec: np.ndarray,
    W_init: np.ndarray,
    ctx: dict[str, Any],
    tree_edges: np.ndarray,
    brot: int,
    target_err1: float = 0.0190,
) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """Solve 1-body words with Gauge-Constrained Joint-CD + Tikhonov W-align (fallback to unconstrained if needed)."""
    R, C, _, _ = X_dec.shape
    X_pk = X_to_voigt(X_dec).reshape(R * C, M_PAIRS)
    Ux, Sx, Vtx = np.linalg.svd(X_pk, full_matrices=False)
    keep = Sx > 1e-5
    Ux, Sx, Vtx = Ux[:, keep], Sx[keep], Vtx[keep, :]

    for gauge_ok in (True, False):
        W_cur = W_init.copy()
        h1p = build_h1_prime(ctx["ref"]["h1_thc"], ctx["S"], ctx["beta_1"], ETA, W_cur, X_dec)
        words1, u1, _ = joint_cd_h1_gauge(h1p, tree_edges, brot, gauge_constrain=gauge_ok, n_sweeps=6 if brot <= 7 else 4)
        err1 = h1_thc_reconstruction_error(u1, ctx["ref"]["h1_thc"], ctx["S"], ctx["beta_1"], ETA, W_cur, X_dec)
        for _it in range(5):
            if err1 <= target_err1:
                break
            ev_c, V_c = np.linalg.eigh(h1p)
            ri, ci = linear_sum_assignment(-np.abs(u1 @ V_c))
            mev = np.empty_like(ev_c)
            mev[ri] = ev_c[ci]
            R_mat = np.einsum("j,jp,jq->pq", mev, u1, u1) - h1p
            R_pk = R_mat[TRIL_ROWS, TRIL_COLS] * VOIGT_SCALE
            coeff = (Sx / (Sx * Sx + 2e-3)) * (Vtx @ R_pk)
            W_cur = W_cur - (Ux @ coeff).reshape(R, C)
            h1p = build_h1_prime(ctx["ref"]["h1_thc"], ctx["S"], ctx["beta_1"], ETA, W_cur, X_dec)
            words1, u1, _ = joint_cd_h1_gauge(
                h1p, tree_edges, brot, gauge_constrain=gauge_ok, words_init=words1, n_sweeps=2, deltas=(-1, 0, 1)
            )
            err1 = h1_thc_reconstruction_error(u1, ctx["ref"]["h1_thc"], ctx["S"], ctx["beta_1"], ETA, W_cur, X_dec)
        if err1 <= 0.0196:
            return words1, W_cur, err1, gauge_ok
    return words1, W_cur, err1, False


def quantize_and_resolve_two_body(
    cand: dict[str, Any],
    ctx: dict[str, Any],
    tree_edges: np.ndarray,
    brot: int,
    beta2: int,
) -> dict[str, Any] | None:
    """Quantize two-body U at coarse beta2 (<= brot) with Exact 1-Bit Sign-Gauge,
    re-solve w EXACTLY on decoded U_dec (0 quantization error!), optimize Q & W, and run F0 1-body CD!"""
    U, w, W = cand["U"], cand["w"], cand["W"]
    R, B, C = w.shape
    # Build target X_pk from unquantized (U, w)
    if "X_pk" in cand:
        X_tgt_pk = cand["X_pk"]
    else:
        X_u = reconstruct_x(U, w)
        X_u = 0.5 * (X_u + np.swapaxes(X_u, -1, -2))
        X_tgt_pk = X_to_voigt(X_u)

    # Encode U at coarse beta2 with Gauge A (word in [0, 2^(beta2-1)-1]) and left-shift to brot bits!
    w2_coarse, dc2 = encode_vectors_gauge_a(U.reshape(R * B, N), tree_edges, beta2)
    words2 = w2_coarse << (brot - beta2)
    U_dec = reconstruct_u_vectors(words2 / float(1 << (brot - 1)), tree_edges).reshape(R, B, N)

    # Re-solve w EXACTLY on decoded U_dec!
    best_w, best_err2 = None, 1e9
    for reg in (1e-6, 1e-5, 1e-4):
        w_try, Xpk_try = re_solve_w_from_Xpk(U_dec, X_tgt_pk, reg=reg)
        e2 = float(np.linalg.norm(Xpk_try.reshape(R * C, M_PAIRS).T @ Xpk_try.reshape(R * C, M_PAIRS) - ctx["G_target"]))
        if e2 < best_err2:
            best_w, best_err2 = w_try, e2
    if best_err2 > 0.0196:
        return None

    w_opt = best_w
    W_opt = W.copy()
    w_opt, W_opt = optimize_orthogonal_Q(w_opt, W_opt, sweeps=2)
    X_dec = reconstruct_x(U_dec, w_opt)
    X_dec = np.tril(X_dec) + np.swapaxes(np.tril(X_dec, k=-1), -1, -2)
    W_opt = optimize_W_convex(X_dec, w_opt, W_opt, ctx, maxiter=80)
    w_opt, W_opt = optimize_orthogonal_Q(w_opt, W_opt, sweeps=2)
    # Recompute X_dec after Q rotation (identical up to 1e-14)
    X_dec = reconstruct_x(U_dec, w_opt)
    X_dec = np.tril(X_dec) + np.swapaxes(np.tril(X_dec, k=-1), -1, -2)

    # Theorem F0 + Gauge A for 1-body!
    words1, W_opt, err1, gauge_ok = solve_one_body_f0(X_dec, W_opt, ctx, tree_edges, brot=brot)
    if err1 > 0.0197:
        return None

    # Complementary-support address permutation of (0..75), (rho), and (b within rho)
    # Notice: permuting U_dec, words2, dc2, w_opt, W_opt identically preserves decoded X_dec & metrics BIT-FOR-BIT!
    zero_w = np.all(np.abs(w_opt) < 1e-13, axis=2).reshape(R * B)
    dc2[zero_w] = True
    # Forward-check exact dc1 on words1
    _, dc1 = encode_vectors_gauge_a(reconstruct_u_vectors(words1 / float(1 << (brot - 1)), tree_edges), tree_edges, brot)
    # Wait: use exact forward check on words1 directly (in case unconstrained)
    v1 = np.zeros((N, N), dtype=np.float64)
    v1[:, 0] = 1.0
    dc1_exact = np.zeros((N, N - 1), dtype=bool)
    for t in range(N - 1):
        p, c = int(tree_edges[t, 0]), int(tree_edges[t, 1])
        vp, vc = v1[:, p].copy(), v1[:, c].copy()
        dc1_exact[:, t] = (vp == 0.0) & (vc == 0.0)
        th = math.pi * (words1[:, t] / float(1 << (brot - 1)))
        ct, st = np.cos(th), np.sin(th)
        v1[:, p] = ct * vp - st * vc
        v1[:, c] = st * vp + ct * vc

    # Permute b within each rho to group/interleave complementary supports cleanly
    w2_3d = words2.reshape(R, B, N - 1)
    dc2_3d = dc2.reshape(R, B, N - 1)
    U_p, w_p, w2_p, dc2_p = U_dec.copy(), w_opt.copy(), w2_3d.copy(), dc2_3d.copy()
    for r in range(R):
        # Order rows within rho by descending care count then greedy minimum-overlap pairing
        care_r = (~dc2_3d[r]).astype(np.int32)
        ov = care_r @ care_r.T
        rem = list(np.argsort(-care_r.sum(axis=1)))
        used = np.zeros(B, dtype=bool)
        ord_b = []
        for idx in rem:
            if used[idx]:
                continue
            used[idx] = True
            ord_b.append(idx)
            bj, bov = -1, 10 ** 9
            for j in rem:
                if not used[j] and ov[idx, j] < bov:
                    bov, bj = int(ov[idx, j]), j
                    if bov == 0:
                        break
            if bj >= 0:
                used[bj] = True
                ord_b.append(bj)
        pb = np.asarray(ord_b, dtype=np.int64)
        U_p[r], w_p[r], w2_p[r], dc2_p[r] = U_dec[r, pb], w_opt[r, pb], w2_3d[r, pb], dc2_3d[r, pb]

    words_all = np.vstack([words1, w2_p.reshape(R * B, N - 1)])
    dc_all = np.vstack([dc1_exact, dc2_p.reshape(R * B, N - 1)])
    m_q = evaluate_dfthc_angle_words(
        words_all, w_p, W_opt, ctx["S"], ctx["beta_1"], ctx["ref"],
        brot=brot, tree_edges=tree_edges, energy_upper=UPPER_ENERGY,
    )
    if not (
        m_q["error_1"] <= 0.0197 and m_q["error_2"] <= 0.0197
        and m_q["gap_in_domain"] and m_q["Lambda"] > LAMBDA_FLOOR + 0.02 and m_q["E_gap"] > E_GAP_FLOOR + 0.002
    ):
        return None
    return {
        "name": f"{cand['name']}_b{brot}_b2_{beta2}",
        "R": R, "B": B, "C": C, "brot": brot, "beta2": beta2, "gauge1": gauge_ok,
        "U": U_p, "w": w_p, "W": W_opt, "tree_edges": tree_edges,
        "words_all": words_all, "dc_all": dc_all, "metrics": m_q,
    }


# =============================================================================
# STEP 4: Unified 5-Compiler Race (1/2/3-Bit Folded MBU + Davio FPRM + Pruned Unary)
# =============================================================================


def fast_mobius_anf(F: np.ndarray, n: int) -> np.ndarray:
    anf = F.copy()
    M = F.shape[1]
    for bit in range(n):
        view = anf.reshape(-1, 2, 1 << bit, M)
        view[:, 1] ^= view[:, 0]
    return anf


def davio_complete_topdown(V: np.ndarray, C: np.ndarray, n: int) -> np.ndarray:
    """Recursive Davio completion splitting axis 0 (MSB) down to LSB."""
    def _rec(v_s: np.ndarray, c_s: np.ndarray, rem: int) -> np.ndarray:
        if rem == 0:
            return (v_s & c_s).copy()
        half = v_s.shape[0] >> 1
        v0, v1, c0, c1 = v_s[:half], v_s[half:], c_s[:half], c_s[half:]
        ch = c0 & c1
        H = np.zeros_like(v0) if not np.any(ch) else _rec((v0 ^ v1) & ch, ch, rem - 1)
        cg = c0 | c1
        vg = np.where(c0.astype(bool), v0, v1 ^ H)
        G = _rec(vg, cg, rem - 1)
        return np.vstack([G, G ^ H])

    return _rec(V, C, n)


def best_trie_order(anf: np.ndarray, n: int) -> tuple[list[int], int]:
    active = np.flatnonzero(np.any(anf, axis=1))
    active2 = active[np.array([int(x).bit_count() >= 2 for x in active], dtype=bool)]
    if len(active2) == 0:
        return list(range(n)), 0
    freq = [int(np.sum((active2 >> b) & 1)) for b in range(n)]
    t_ord = sorted(range(n), key=lambda b: -freq[b])
    nodes: set[int] = set()
    for s in active2:
        si = int(s)
        cur, cnt = 0, 0
        for b in t_ord:
            if (si >> b) & 1:
                cur |= 1 << b
                cnt += 1
                if cnt >= 2:
                    nodes.add(cur)
    return t_ord, len(nodes)


def emit_pprm_trie(
    builder: km.CircuitBuilder,
    sel_q: list[Any],
    out_q: list[Any],
    anf: np.ndarray,
    bit_order: list[int],
    anc_pool: list[Any],
) -> int:
    n = len(sel_q)
    for m in np.flatnonzero(anf[0]):
        builder.x(out_q[int(m)])
    for b in range(n):
        for m in np.flatnonzero(anf[1 << b]):
            builder.cx(sel_q[b], out_q[int(m)])

    active_masks = [int(s) for s in np.flatnonzero(np.any(anf, axis=1)) if int(s).bit_count() >= 2]
    children: dict[int, list[tuple[int, int]]] = {}
    roots: set[int] = set()
    for s in active_masks:
        cur, first = 0, True
        for b in bit_order:
            if (s >> b) & 1:
                nxt = cur | (1 << b)
                if first:
                    roots.add(nxt)
                    first = False
                else:
                    lst = children.setdefault(cur, [])
                    if (b, nxt) not in lst:
                        lst.append((b, nxt))
                cur = nxt

    toff = 0

    def _dfs(pm: int, pq: Any, dep: int) -> None:
        nonlocal toff
        for b, cm in children.get(pm, []):
            anc = anc_pool[dep]
            builder.init_and(pq, sel_q[b], anc)
            toff += 1
            for m in np.flatnonzero(anf[cm]):
                builder.cx(anc, out_q[int(m)])
            if cm in children:
                _dfs(cm, anc, dep + 1)
            builder.del_and(pq, sel_q[b], anc)

    for b in bit_order:
        rm = 1 << b
        if rm in roots and rm in children:
            _dfs(rm, sel_q[b], 0)
    return toff


def gf2_factorize(H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    R_rows, M = H.shape
    uniq = np.unique(H, axis=0)
    basis, pivots = [], []
    for row in uniq:
        r = row.copy()
        for b_row, p in zip(basis, pivots):
            if r[p]:
                r ^= b_row
        nz = np.flatnonzero(r)
        if len(nz):
            basis.append(r)
            pivots.append(int(nz[0]))
    d = len(basis)
    if d == 0:
        return np.zeros((R_rows, 0), dtype=np.uint8), np.zeros((0, M), dtype=np.uint8)
    B_mat = np.asarray(basis, dtype=np.uint8)
    C_coord = np.zeros((R_rows, d), dtype=np.uint8)
    H_work = H.copy()
    for j, (b_row, p) in enumerate(zip(basis, pivots)):
        hit = H_work[:, p] == 1
        if np.any(hit):
            C_coord[hit, j] = 1
            H_work[hit] ^= b_row[None, :]
    return C_coord, B_mat


def _half_product_nodes(anf_c: np.ndarray, n_left: int, n_right: int) -> tuple[set[int], set[int]]:
    active_c = [int(s) for s in np.flatnonzero(np.any(anf_c, axis=1))]
    left_mask = (1 << n_left) - 1
    ln, rn = set(), set()
    for s in active_c:
        L, Rm = s & left_mask, s >> n_left
        if L.bit_count() >= 2:
            cur, cnt = 0, 0
            for b in range(n_left):
                if (L >> b) & 1:
                    cur |= 1 << b
                    cnt += 1
                    if cnt >= 2:
                        ln.add(cur)
        if Rm.bit_count() >= 2:
            cur, cnt = 0, 0
            for b in range(n_right):
                if (Rm >> b) & 1:
                    cur |= 1 << b
                    cnt += 1
                    if cnt >= 2:
                        rn.add(cur)
    return ln, rn


def _emit_kmx_half_product_mbu(
    lines: list[str], next_b: int, rest_q_ids: list[int], work_ids: list[int], b_ids: list[int],
    anf_c: np.ndarray, ln: set[int], rn: set[int], n_left: int, n_right: int, hmr_fmt: str, neg_fmt: str,
) -> int:
    t_add = 0

    def _del_and(qa: int, qb: int, qt: int) -> None:
        nonlocal next_b
        bid = next_b
        next_b += 1
        lines.append(hmr_fmt.format(q=qt, b=bid))
        lines.append(f"CZ q{qa} q{qb} if b{bid}")

    left_map = {1 << b: rest_q_ids[b] for b in range(n_left)}
    left_sorted = sorted(ln, key=lambda x: (x.bit_count(), x))
    left_alloc = []
    for idx_l, lm in enumerate(left_sorted):
        hb = lm.bit_length() - 1
        pm = lm ^ (1 << hb)
        qa = work_ids[idx_l]
        lines.append(f"CCX q{left_map[pm]} q{rest_q_ids[hb]} q{qa}")
        t_add += 1
        left_map[lm] = qa
        left_alloc.append((left_map[pm], rest_q_ids[hb], qa))

    left_mask = (1 << n_left) - 1
    by_right: dict[int, list[tuple[int, int]]] = {}
    for s in np.flatnonzero(np.any(anf_c, axis=1)):
        si = int(s)
        L, Rm = si & left_mask, si >> n_left
        for j in np.flatnonzero(anf_c[si]):
            by_right.setdefault(Rm, []).append((L, int(j)))

    def _fix_r(Rm: int, qr_id: int | None) -> None:
        for L, j in by_right.get(Rm, []):
            bid = b_ids[j]
            if L == 0 and Rm == 0:
                lines.append(neg_fmt.format(b=bid))
            elif L == 0:
                lines.append(f"Z q{qr_id} if b{bid}")
            elif Rm == 0:
                lines.append(f"Z q{left_map[L]} if b{bid}")
            else:
                lines.append(f"CZ q{left_map[L]} q{qr_id} if b{bid}")

    _fix_r(0, None)
    r_ch: dict[int, list[tuple[int, int]]] = {}
    for Rm in rn:
        cur, first = 0, True
        for b in range(n_right):
            if (Rm >> b) & 1:
                nxt = cur | (1 << b)
                if first:
                    first = False
                else:
                    lst = r_ch.setdefault(cur, [])
                    if (b, nxt) not in lst:
                        lst.append((b, nxt))
                cur = nxt
    r_anc = work_ids[len(left_sorted) :]

    def _dfs_r(pm: int, pq: int, dep: int) -> None:
        nonlocal t_add
        for b, cm in r_ch.get(pm, []):
            qa = r_anc[dep]
            lines.append(f"CCX q{pq} q{rest_q_ids[n_left + b]} q{qa}")
            t_add += 1
            _fix_r(cm, qa)
            if cm in r_ch:
                _dfs_r(cm, qa, dep + 1)
            _del_and(pq, rest_q_ids[n_left + b], qa)

    for b in range(n_right):
        rm1 = 1 << b
        qr1 = rest_q_ids[n_left + b]
        _fix_r(rm1, qr1)
        if rm1 in r_ch:
            _dfs_r(rm1, qr1, 0)
    for q1, q2, qa in reversed(left_alloc):
        _del_and(q1, q2, qa)
    return t_add


def compile_kbit_folded_mbu(
    V_full: np.ndarray, C_full: np.ndarray, n: int, J: int, brot: int, mbu_info: dict[str, Any]
) -> tuple[km.Circuit, np.ndarray, int, str] | None:
    """Unified 1-bit, 2-bit, AND 3-bit Folded GF(2)-Factored PPRM + Constant-Shift + Half-Product MBU!"""
    if mbu_info.get("mbu_mode") != "kmx" or n < 3:
        return None
    hmr_fmt, neg_fmt = mbu_info["kmx_hmr_fmt"], mbu_info["kmx_neg_fmt"]
    M = J * brot
    max_work = QUBIT_CAP - n - M
    if max_work < n + 3:
        return None

    # Candidate fold-bit tuples for k=1, k=2, k=3
    fold_candidates: list[tuple[int, ...]] = [(b,) for b in range(n)]
    if n >= 5:
        for p in ((0, 1), (0, n - 1), (n - 2, n - 1), (1, 2), (0, 2), (1, n - 1)):
            if p[1] < n:
                fold_candidates.append(p)
    if n >= 6 and max_work >= 24:
        for t3 in ((0, 1, 2), (0, 1, n - 1), (0, n - 2, n - 1), (n - 3, n - 2, n - 1)):
            if max(t3) < n and len(set(t3)) == 3:
                fold_candidates.append(t3)

    best_est = 10 ** 9
    best_plan = None

    for fold_bits in fold_candidates:
        k = len(fold_bits)
        n_k = n - k
        rest_bits = [b for b in range(n) if b not in fold_bits]
        axes_ord = [n - 1 - b for b in reversed(fold_bits)] + [n - 1 - r for r in reversed(rest_bits)] + [n]
        inv_axes = np.argsort(axes_ord)
        Vp = V_full.reshape((2,) * n + (M,)).transpose(axes_ord).reshape(1 << n, M)
        Cp = C_full.reshape((2,) * n + (M,)).transpose(axes_ord).reshape(1 << n, M)
        Fp = davio_complete_topdown(Vp, Cp, n).reshape(1 << k, 1 << n_k, M)

        # k-bit Mobius transform over fold_bits axis 0
        G_all = Fp.copy()
        for j in range(k):
            v_m = G_all.reshape(-1, 2, 1 << j, 1 << n_k, M)
            v_m[:, 1] ^= v_m[:, 0]

        # Constant-row subtraction + GF(2) factorization for each S in 1..(2^k - 1)
        h0_list = [np.zeros(M, dtype=np.uint8)]
        C_list, B_list = [], []
        d_tot = 0
        for S in range(1, 1 << k):
            g_s = G_all[S]
            h0 = g_s[0].copy()
            h0_list.append(h0)
            g_t = g_s ^ h0[None, :]
            cc, bm = gf2_factorize(g_t)
            C_list.append(cc)
            B_list.append(bm)
            d_tot += bm.shape[0]

        n_left = n_k // 2
        n_right = n_k - n_left
        half_anc = (1 << n_left) - n_left - 1 + max(0, n_right - 1)
        peak_anc = max(d_tot + max(0, n_k - 1), d_tot + max(0, k - 1), half_anc)
        if peak_anc > max_work:
            continue

        C_cat = np.hstack(C_list) if d_tot > 0 else np.zeros((1 << n_k, 0), dtype=np.uint8)
        anf_gc = fast_mobius_anf(np.hstack([G_all[0], C_cat]), n_k)
        anf_c = anf_gc[:, M:]
        t_ord, t_trie = best_trie_order(anf_gc, n_k)
        ln, rn = _half_product_nodes(anf_c, n_left, n_right)
        ctrl_toff = 0 if k == 1 else (1 if k == 2 else 4)
        est = t_trie + d_tot + ctrl_toff + len(ln) + len(rn)
        if est < best_est:
            best_est = est
            F_orig = Fp.reshape((2,) * n + (M,)).transpose(inv_axes).reshape(1 << n, M)
            best_plan = (k, fold_bits, rest_bits, t_ord, anf_gc, anf_c, h0_list, B_list, F_orig, ln, rn, peak_anc)

    if best_plan is None:
        return None

    k, fold_bits, rest_bits, t_ord, anf_gc, anf_c, h0_list, B_list, F_orig, ln, rn, peak_anc = best_plan
    n_k = len(rest_bits)
    d_list = [bm.shape[0] for bm in B_list]
    d_tot = sum(d_list)

    bt = km.CircuitBuilder()
    sel = bt.create_quantum_register(n, SELECTION_REGISTER)
    words = [bt.create_quantum_register(brot, word_register(j)) for j in range(J)]
    work = list(bt.alloc_qubits(max(1, peak_anc)))
    out_q = [words[j][b] for j in range(J) for b in range(brot)]
    coord_q = work[:d_tot]
    trie_anc = work[d_tot : d_tot + max(0, n_k - 1)]
    rest_q = [sel[b] for b in rest_bits]
    t_tot = emit_pprm_trie(bt, rest_q, out_q + coord_q, anf_gc, t_ord, trie_anc)
    prefix_kmx = str(bt.finish_circuit()).rstrip()
    used_b = [int(x) for x in re.findall(r"\bb(\d+)\b", prefix_kmx)]
    next_b = (max(used_b) + 1) if used_b else 0
    lines = [prefix_kmx]

    # Slice coord_q per S in 1..(2^k - 1)
    coord_slices: dict[int, tuple[list[Any], np.ndarray]] = {}
    off = 0
    for idx_s, bm in enumerate(B_list):
        S = idx_s + 1
        d_s = bm.shape[0]
        coord_slices[S] = (coord_q[off : off + d_s], bm)
        off += d_s

    def _apply_S(ctrl_id: int, S: int) -> None:
        nonlocal t_tot
        # 0-Toffoli constant shift CX(ctrl, Z[m])
        for m in np.flatnonzero(h0_list[S]):
            lines.append(f"CX q{ctrl_id} q{out_q[int(m)].id}")
        c_qs, bm = coord_slices[S]
        for j in range(bm.shape[0]):
            tgts = [int(m) for m in np.flatnonzero(bm[j])]
            piv = tgts[0]
            for m in tgts[1:]:
                lines.append(f"CX q{out_q[piv].id} q{out_q[m].id}")
            lines.append(f"CCX q{ctrl_id} q{c_qs[j].id} q{out_q[piv].id}")
            t_tot += 1
            for m in tgts[1:]:
                lines.append(f"CX q{out_q[piv].id} q{out_q[m].id}")

    def _has_S(S: int) -> bool:
        return bool(np.any(h0_list[S])) or (coord_slices[S][1].shape[0] > 0)

    def _del_and_line(qa: int, qb: int, qt: int) -> None:
        nonlocal next_b
        bid = next_b
        next_b += 1
        lines.append(hmr_fmt.format(q=qt, b=bid))
        lines.append(f"CZ q{qa} q{qb} if b{bid}")

    if k == 1:
        _apply_S(sel[fold_bits[0]].id, 1)
    elif k == 2:
        q0, q1 = sel[fold_bits[0]].id, sel[fold_bits[1]].id
        _apply_S(q0, 1)
        _apply_S(q1, 2)
        if _has_S(3):
            q01 = work[d_tot].id
            lines.append(f"CCX q{q0} q{q1} q{q01}")
            t_tot += 1
            _apply_S(q01, 3)
            _del_and_line(q0, q1, q01)
    elif k == 3:
        q0, q1, q2 = sel[fold_bits[0]].id, sel[fold_bits[1]].id, sel[fold_bits[2]].id
        _apply_S(q0, 1)
        _apply_S(q1, 2)
        _apply_S(q2, 4)
        if _has_S(3) or _has_S(7):
            q01 = work[d_tot].id
            lines.append(f"CCX q{q0} q{q1} q{q01}")
            t_tot += 1
            if _has_S(3):
                _apply_S(q01, 3)
            if _has_S(7):
                q012 = work[d_tot + 1].id
                lines.append(f"CCX q{q01} q{q2} q{q012}")
                t_tot += 1
                _apply_S(q012, 7)
                _del_and_line(q01, q2, q012)
            _del_and_line(q0, q1, q01)
        if _has_S(5):
            q02 = work[d_tot].id
            lines.append(f"CCX q{q0} q{q2} q{q02}")
            t_tot += 1
            _apply_S(q02, 5)
            _del_and_line(q0, q2, q02)
        if _has_S(6):
            q12 = work[d_tot].id
            lines.append(f"CCX q{q1} q{q2} q{q12}")
            t_tot += 1
            _apply_S(q12, 6)
            _del_and_line(q1, q2, q12)

    if d_tot > 0:
        b_ids = []
        for j in range(d_tot):
            b_ids.append(next_b)
            lines.append(hmr_fmt.format(q=coord_q[j].id, b=next_b))
            next_b += 1
        t_tot += _emit_kmx_half_product_mbu(
            lines, next_b, [q.id for q in rest_q], [q.id for q in work], b_ids,
            anf_c, ln, rn, n_k // 2, n_k - n_k // 2, hmr_fmt, neg_fmt,
        )

    try:
        return km.Circuit("\n".join(lines)), F_orig, t_tot, f"mbu_{k}b"
    except Exception:
        return None


def compile_davio_fprm(V_full: np.ndarray, C_full: np.ndarray, n: int, J: int, brot: int) -> tuple[km.Circuit, np.ndarray, int]:
    F = davio_complete_topdown(V_full, C_full, n)
    anf = fast_mobius_anf(F, n)
    t_ord, t_cnt = best_trie_order(anf, n)
    active = np.flatnonzero(np.any(anf, axis=1))
    n_anc = max(0, max((int(x).bit_count() for x in active), default=0) - 1)
    bt = km.CircuitBuilder()
    sel = bt.create_quantum_register(n, SELECTION_REGISTER)
    words = [bt.create_quantum_register(brot, word_register(j)) for j in range(J)]
    anc = list(bt.alloc_qubits(n_anc)) if n_anc > 0 else []
    out_q = [words[j][b] for j in range(J) for b in range(brot)]
    emit_pprm_trie(bt, list(sel), out_q, anf, t_ord, anc)
    return bt.finish_circuit(), F, t_cnt


def compile_pruned_unary(V_full: np.ndarray, C_full: np.ndarray, A: int, n: int, J: int, brot: int) -> tuple[km.Circuit, np.ndarray, int]:
    """Pruned Unary QROM with whole-row constant/zero subtree collapse & trailing [A, 2^n) folding."""
    M = J * brot
    # Persistent-carry / zero-fill don't-cares on delta = V_full & C_full (delta=0 on don't-cares!)
    delta_bits = (V_full[:A] & C_full[:A]).copy()
    bt = km.CircuitBuilder()
    sel = bt.create_quantum_register(n, SELECTION_REGISTER)
    words = [bt.create_quantum_register(brot, word_register(j)) for j in range(J)]
    anc = list(bt.alloc_qubits(max(0, n - 1))) if n > 1 else []
    out_q = [words[j][b] for j in range(J) for b in range(brot)]
    bits = [sel[i] for i in reversed(range(n))]
    toff = 0

    def load(row: int, ctrl: Any) -> None:
        for m in np.flatnonzero(delta_bits[row]):
            bt.cx(ctrl, out_q[int(m)])

    def node(ctrl: Any, level: int, lo: int, hi: int) -> None:
        nonlocal toff
        if lo >= A:
            return
        eff_hi = min(hi, A)
        if eff_hi - lo == 1 or np.all(delta_bits[lo:eff_hi] == delta_bits[lo : lo + 1]):
            if np.any(delta_bits[lo]):
                load(lo, ctrl)
            return
        mid = (lo + hi) // 2
        if A <= mid:
            node(ctrl, level + 1, lo, mid)
            return
        lnz = bool(np.any(delta_bits[lo:mid]))
        rnz = bool(np.any(delta_bits[mid:eff_hi]))
        if not lnz and not rnz:
            return
        bit, a = bits[level], anc[level - 1]
        if lnz and not rnz:
            bt.x(bit); bt.init_and(ctrl, bit, a); toff += 1; bt.x(bit)
            node(a, level + 1, lo, mid)
            bt.x(bit); bt.del_and(ctrl, bit, a); bt.x(bit)
        elif rnz and not lnz:
            bt.init_and(ctrl, bit, a); toff += 1
            node(a, level + 1, mid, hi)
            bt.del_and(ctrl, bit, a)
        else:
            bt.x(bit); bt.init_and(ctrl, bit, a); toff += 1; bt.x(bit)
            node(a, level + 1, lo, mid)
            bt.cx(ctrl, a)
            node(a, level + 1, mid, hi)
            bt.del_and(ctrl, bit, a)

    half = 1 << (n - 1)
    if np.any(delta_bits[: min(half, A)]):
        bt.x(bits[0]); node(bits[0], 1, 0, half); bt.x(bits[0])
    if half < A and np.any(delta_bits[half:A]):
        node(bits[0], 1, half, 2 * half)
    F_out = np.zeros_like(V_full)
    F_out[:A] = delta_bits
    return bt.finish_circuit(), F_out, toff


def verify_single_circuit_fast(circ: km.Circuit, expected_delta: np.ndarray, A: int, J: int, brot: int) -> bool:
    if circ.num_qubits > QUBIT_CAP:
        return False
    if any(line.startswith("Z_POW") for line in str(circ).splitlines()):
        return False
    n = (A - 1).bit_length()
    sim = km.Simulator(batch_size=A * 4, debug_print=False, seed=12345, counting_operations=False)
    sim.use_same_registers_as(circ)
    addrs = np.tile(np.arange(A, dtype=np.int64), 4)
    abits = ((addrs[None, :] >> np.arange(n)[:, None]) & 1).astype(bool)
    sim.write_across_shots(circ.register_data[SELECTION_REGISTER], abits)
    rng = np.random.default_rng(7)
    init_z = [rng.integers(0, 2, size=(brot, A * 4), dtype=np.int8).astype(bool) for _ in range(J)]
    for j in range(J):
        sim.write_across_shots(circ.register_data[word_register(j)], init_z[j])
    sim.do(circ)
    if np.any(sim.read_phase_flipped_across_shots()):
        return False
    if not np.array_equal(sim.read_across_shots(circ.register_data[SELECTION_REGISTER]), abits):
        return False
    public = {q.id for r in [circ.register_data[SELECTION_REGISTER]] + [circ.register_data[word_register(j)] for j in range(J)] for q in r}
    work = [km.q(i) for i in range(circ.num_qubits) if i not in public]
    if work and np.any(sim.read_across_shots(km.array(work))):
        return False
    for j in range(J):
        got = sim.read_across_shots(circ.register_data[word_register(j)])
        exp_j = np.tile(expected_delta[:A, j * brot : (j + 1) * brot].T, (1, 4)).astype(bool) ^ init_z[j]
        if not np.array_equal(got, exp_j):
            return False
    return True


def compile_family_race(
    words_target: np.ndarray, dc_mask: np.ndarray, brot: int, J: int, mbu_info: dict[str, Any]
) -> tuple[list[km.Circuit], np.ndarray, dict[str, Any]]:
    A, n_ang = words_target.shape
    n = (A - 1).bit_length()
    K = math.ceil(n_ang / J)
    M = J * brot
    N_full = 1 << n

    padded_w = np.zeros((A, K * J), dtype=np.int64)
    padded_w[:, :n_ang] = words_target
    padded_c = np.ones((A, K * J, brot), dtype=np.uint8)
    padded_c[:, :n_ang, :] = (~dc_mask[:, :, None]).astype(np.uint8)

    bit_pos = np.arange(brot, dtype=np.int64)
    target_bits = ((padded_w[:, :, None] >> bit_pos[None, None, :]) & 1).astype(np.uint8).reshape(A, K, M)
    care_flat = padded_c.reshape(A, K, M)

    current_batch = np.zeros((A, M), dtype=np.uint8)
    realized_batches = np.zeros((A, K, M), dtype=np.uint8)
    circuits: list[km.Circuit] = []
    stats = {"per_k": [], "total_toffoli_per_pass": 0, "max_qubits": 0}

    for k in range(K):
        V_full = np.zeros((N_full, M), dtype=np.uint8)
        C_full = np.zeros((N_full, M), dtype=np.uint8)
        V_full[:A] = target_bits[:, k, :] ^ current_batch
        C_full[:A] = care_flat[:, k, :]

        cands_k: list[tuple[str, km.Circuit, np.ndarray, int]] = []
        # Pruned Unary (always fast & valid!)
        cu, fu, tu = compile_pruned_unary(V_full, C_full, A, n, J, brot)
        cands_k.append(("pruned_unary", cu, fu, tu))
        # Davio FPRM (when n <= 12)
        if n <= 12:
            cf, ff, tf = compile_davio_fprm(V_full, C_full, n, J, brot)
            cands_k.append(("davio_fprm", cf, ff, tf))
        # 1/2/3-Bit Folded MBU
        if n <= 12:
            res_m = compile_kbit_folded_mbu(V_full, C_full, n, J, brot, mbu_info)
            if res_m is not None:
                cm, fm, tm, mname = res_m
                cands_k.append((mname, cm, fm, tm))

        cands_k.sort(key=lambda x: (x[3], x[1].num_qubits))
        chosen = None
        for cname, circ, F_real, _ in cands_k:
            if verify_single_circuit_fast(circ, F_real, A, J, brot):
                t_act = int(circ.operation_statistics().num_toffoli_like)
                chosen = (cname, circ, F_real, t_act)
                break
        if chosen is None:
            raise RuntimeError(f"All compilers failed fast verify on k={k}!")

        cname, circ, F_real, t_act = chosen
        current_batch ^= F_real[:A]
        realized_batches[:, k, :] = current_batch
        circuits.append(circ)
        stats["per_k"].append({"k": k, "compiler": cname, "toffoli": t_act, "qubits": int(circ.num_qubits)})
        stats["total_toffoli_per_pass"] += t_act
        stats["max_qubits"] = max(stats["max_qubits"], int(circ.num_qubits))

    realized_bits = realized_batches.reshape(A, K * J, brot)[:, :n_ang, :]
    realized_words = np.zeros((A, n_ang), dtype=np.int64)
    for b in range(brot):
        realized_words |= realized_bits[:, :, b].astype(np.int64) << b
    return circuits, realized_words, stats


def exact_score_from_parts(lam_eff: float, R: int, B: int, C: int, brot: int, J: int, toff_1p: int, max_ang_q: int) -> tuple[float, float, int]:
    h = heuristic_costs(N, R, B, C, brot)
    t_tot = 2.0 * toff_1p + h["toffoli"]
    sel_bits = (N + R * B - 1).bit_length()
    ang_temp = max_ang_q - sel_bits - J * brot
    q_tot = h["persistent_qubits"] + J * brot + max(h["temporary_qubits"], ang_temp)
    return lam_eff * t_tot * q_tot, t_tot, q_tot


def main() -> None:
    t0 = time.time()
    print("=" * 84)
    print("MOONSHOT LAB #3 (v3 ULTIMATE) — BLOCK-SCHUR + brot=7 GAUGE-CD + 1/2/3-BIT FOLDED MBU")
    print("=" * 84, flush=True)

    mbu_info = probe_kickmix()
    ctx = load_femoco()

    samp = np.load(SAMPLE_DIR / "submission.npz", allow_pickle=False)
    U_s = np.asarray(samp["U"], dtype=np.float64)
    w_s = np.asarray(samp["W"], dtype=np.float64)
    W_s = np.asarray(samp["H2_I"], dtype=np.float64) - np.sum(w_s, axis=1)
    tree_google = np.asarray(samp["tree_edges"], dtype=np.int64)

    # Track S: Block-Schur Coulomb-Exchange Separation + Exact VarPro
    print("\n[STEP 2A] Track S — Block-Schur Coulomb-Exchange Separation + Exact VarPro L-BFGS-B...", flush=True)
    cands_s = track_schur_compact(ctx)

    # Track B: Fast Surgical Baseline Compression (Guaranteed brot=7 Qubit-Cliff Bypass!)
    print("\n[STEP 2B] Track B — Surgical Baseline Compression (brot=7 Qubit-Cliff Bypass)...", flush=True)
    cands_b = track_surgical_baseline(ctx, U_s, w_s, W_s)

    all_raw = cands_s + cands_b
    print(f"\n[STEP 3] Quantizing {len(all_raw)} candidates at brot=7 (and brot=8 fallback) with Gauge-CD + beta_2 Decoupling...", flush=True)
    quant_ready = []
    for cand in all_raw:
        R, B, C = cand["w"].shape
        found_b7 = False
        for brot, beta2_list in ((7, (5, 6, 7)), (8, (5, 6, 8))):
            if brot == 8 and found_b7:
                break
            for b2 in beta2_list:
                qres = quantize_and_resolve_two_body(cand, ctx, tree_google, brot=brot, beta2=b2)
                if qres is not None:
                    m = qres["metrics"]
                    dc_pct = 100.0 * float(np.mean(qres["dc_all"]))
                    h = heuristic_costs(N, R, B, C, brot)
                    print(
                        f"  [PASS {qres['name']:22s}] A={N+R*B:4d} g1={int(qres['gauge1'])} "
                        f"e1={m['error_1']*1e3:5.2f} e2={m['error_2']*1e3:5.2f} | "
                        f"Lam={m['Lambda']:6.2f} gap={m['E_gap']:.4f} leff={m['lambda_eff']:5.2f} | "
                        f"hardDC={dc_pct:4.1f}% | heurT={h['toffoli']:5d} Q_ht={h['temporary_qubits']:3d}",
                        flush=True,
                    )
                    quant_ready.append(qres)
                    if brot == 7:
                        found_b7 = True
                    break  # Found lowest feasible beta2 for this brot!

    if not quant_ready:
        raise RuntimeError("No feasible brot=7/8 candidate survived!")

    # Rank quantized candidates by projected score and compile the top 3 across J in [5, 8, 15]!
    def _proj(q: dict[str, Any]) -> float:
        R, B, C, brot = q["R"], q["B"], q["C"], q["brot"]
        h = heuristic_costs(N, R, B, C, brot)
        A = N + R * B
        return float(q["metrics"]["lambda_eff"]) * (h["toffoli"] + 2.0 * 6.0 * A) * (h["persistent_qubits"] + 5 * brot + h["temporary_qubits"])

    quant_ready.sort(key=_proj)
    print(f"\n[STEP 4] Racing 5 Compilers (1/2/3-Bit Folded MBU, Davio FPRM, Pruned Unary) on top {min(3, len(quant_ready))} candidates...", flush=True)
    best_global = None

    for qres in quant_ready[:3]:
        R, B, C, brot = qres["R"], qres["B"], qres["C"], qres["brot"]
        A = N + R * B
        n_sel = (A - 1).bit_length()
        for J in (5, 8, 15, 3):
            if n_sel + J * brot + (n_sel - 1) > QUBIT_CAP:
                continue
            t_c = time.time()
            circs, real_words, cstats = compile_family_race(qres["words_all"], qres["dc_all"], brot, J, mbu_info)
            m_real = evaluate_dfthc_angle_words(
                real_words, qres["w"], qres["W"], ctx["S"], ctx["beta_1"], ctx["ref"],
                brot=brot, tree_edges=qres["tree_edges"], energy_upper=UPPER_ENERGY,
            )
            sc, t_tot, q_tot = exact_score_from_parts(
                float(m_real["lambda_eff"]), R, B, C, brot, J,
                cstats["total_toffoli_per_pass"], cstats["max_qubits"],
            )
            comps = {}
            for p in cstats["per_k"]:
                comps[p["compiler"]] = comps.get(p["compiler"], 0) + 1
            print(
                f"  [{qres['name']:22s}|J={J:2d}] ({time.time()-t_c:4.1f}s) T_ang_2p={2*cstats['total_toffoli_per_pass']:5d} "
                f"Q_ang={cstats['max_qubits']:3d} | T_tot={t_tot:6.0f} Q_tot={q_tot:3d} leff={m_real['lambda_eff']:.3f} | "
                f"score={sc:,.1f} ({BASELINE_SCORE/sc:5.2f}x!) {comps}",
                flush=True,
            )
            if best_global is None or sc < best_global["score"]:
                best_global = {
                    "score": sc, "qres": qres, "J": J,
                    "circuits": circs, "real_words": real_words, "cstats": cstats, "metrics": m_real,
                }

    # Save & Run UNMODIFIED Official verify.py!
    sub_dir = WORK_DIR / "submission_moonshot_v3"
    sub_dir.mkdir(parents=True, exist_ok=True)
    qwin = best_global["qres"]
    H2_I = qwin["W"] + np.sum(qwin["w"], axis=1)
    np.savez(
        sub_dir / "submission.npz",
        U=qwin["U"].astype(np.float64),
        W=qwin["w"].astype(np.float64),
        H2_I=H2_I.astype(np.float64),
        H1_I=ctx["H1_I_fixed"],
        Hsym_lower=ctx["Hsym_lower_fixed"],
        tree_edges=qwin["tree_edges"].astype(np.int64),
        angle_words=best_global["real_words"].astype(np.int64),
    )
    write_kmx_family(best_global["circuits"], sub_dir, format="kmb", overwrite=True)

    print("\n" + "=" * 84)
    print(f"[FINAL ZERO-TRUST OFFICIAL VERIFY] verify({sub_dir}) ...")
    print("=" * 84, flush=True)
    moon_verify = verify(sub_dir)
    speedup = BASELINE_SCORE / moon_verify["score"]
    print(json.dumps(moon_verify, indent=2), flush=True)
    print(f"\n>>> GOOGLE OFFICIAL BASELINE : {BASELINE_SCORE:,.2f}")
    print(f">>> MOONSHOT v3 VERIFIED     : {moon_verify['score']:,.2f}")
    print(f">>> EXACT VERIFIED SPEEDUP   : {speedup:.4f}x  (total runtime {time.time() - t0:.1f}s)", flush=True)

    results = {
        "benchmark": "dfthcsos_FeMoCo76o113e",
        "winner_config": {
            "name": qwin["name"],
            "R": qwin["R"], "B": qwin["B"], "C": qwin["C"],
            "brot": qwin["brot"], "beta2": qwin["beta2"], "J": best_global["J"],
            "gauge1": qwin["gauge1"],
            "per_circuit_stats": best_global["cstats"]["per_k"],
        },
        "official_baseline_score": BASELINE_SCORE,
        "moonshot_v3_verified": moon_verify,
        "speedup_ratio": speedup,
    }
    res_path = WORK_DIR / "results_moonshot_v3_dfthcsos.json"
    res_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {res_path}", flush=True)


if __name__ == "__main__":
    main()
