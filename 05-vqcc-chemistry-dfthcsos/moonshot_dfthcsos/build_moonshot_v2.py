# Copyright 2026 Moonshot Research Lab #3
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
"""Moonshot Research Lab #3 (v2) — Fast Real-FeMoCo DFTHC-SOS Optimizer & 1/2-Bit Folded MBU Compiler.

Runs in ~2-3 minutes using cached femoco_cache.npz + femoco_eigh.npz.
Verifies directly with Google's unmodified data/official/verifiers/dfthcsos/verify.py.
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
from dfthcsos.example_submission.angle_k_reference_circuit import (  # noqa: E402
    build_angle_k_circuit,
    write_kmx_family,
)
from dfthcsos.scoreinfra.circuits import (  # noqa: E402
    SELECTION_REGISTER,
    word_register,
)
from dfthcsos.scoreinfra.dfthc_math import (  # noqa: E402
    build_h1_prime,
    evaluate_dfthc_angle_words,
    lambda_h2,
    reconstruct_u_vectors,
    reconstruct_x,
    symmetric_from_lower,
)
from dfthcsos.scoreinfra.reference import (  # noqa: E402
    ELECTRONS,
    ORBITALS,
    UPPER_ENERGY,
    check_fcidump,
    load_fixed_shifts,
    load_reference,
)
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


# =============================================================================
# STEP 0: Kickmix MBU Syntax Probe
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
                base_txt,
                "X q4",
                "CX q0 q4",
                "CX q1 q4",
                "CCX q0 q1 q4",
                "CCX q0 q1 q3",
                "CCX q2 q4 q3",
                cand_hmr.format(q=4, b=0),
                cand_neg.format(b=0),
                "Z q0 if b0",
                "Z q1 if b0",
                "CZ q0 q1 if b0",
            ]
            try:
                ct = km.Circuit("\n".join(lines))
                if _test_mbu(ct):
                    info["mbu_mode"] = "kmx"
                    info["kmx_hmr_fmt"] = cand_hmr
                    info["kmx_neg_fmt"] = cand_neg
                    print(f"[STEP 0] KMX MBU VERIFIED: hmr={cand_hmr!r}, neg={cand_neg!r}")
                    return info
            except Exception:
                pass
    print("[STEP 0] WARNING: KMX MBU not activated; falling back to Davio/Tree only.")
    return info


# =============================================================================
# STEP 1: Instant Cached FeMoCo Loader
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
    evals_desc = e["evals_desc"]
    evecs_desc = e["evecs_desc"]
    G_target = e["G_target"]
    tot2 = float(np.sum(evals_desc ** 2))
    cum2 = np.cumsum(np.maximum(evals_desc, 0.0) ** 2)
    errs_mha = np.sqrt(np.maximum(0.0, tot2 - cum2)) * 1e3
    print(f"[STEP 1] Loaded cached FeMoCo + eigh in {time.time() - t0:.2f}s")
    for K in (290, 296, 300, 310, 320, 340, 360, 400):
        print(f"  PSD rank K={K:3d}: ev={evals_desc[K-1]:.6f}, err2={errs_mha[K-1]:.4f} mHa")
    return {
        "ref": ref,
        "S": S,
        "beta_1": beta_1,
        "H1_I_fixed": c["H1_I"],
        "Hsym_lower_fixed": c["Hsym_lower"],
        "G_target": G_target,
        "evals_desc": evals_desc,
        "evecs_desc": evecs_desc,
        "h1_base": ref["h1_thc"] - 0.5 * ETA * S + beta_1 * np.eye(N),
        "C0_gap": float(UPPER_ENERGY - ref["ecore"] + ETA * beta_1),
    }


def X_to_voigt(X: np.ndarray) -> np.ndarray:
    return X[..., TRIL_ROWS, TRIL_COLS] * VOIGT_SCALE


def voigt_to_sym(v: np.ndarray) -> np.ndarray:
    mat = np.zeros((N, N), dtype=np.float64)
    mat[TRIL_ROWS, TRIL_COLS] = v / VOIGT_SCALE
    return mat + mat.T - np.diag(np.diag(mat))


def fast_eval_factors(U: np.ndarray, w: np.ndarray, W: np.ndarray, ctx: dict[str, Any]) -> dict[str, float]:
    R, B, C = w.shape
    norms = np.linalg.norm(U, axis=2, keepdims=True)
    U_n = np.where(norms > 0, U / np.maximum(norms, 1e-30), 0.0)
    X = np.einsum("rbp,rbq,rbc->rcpq", U_n, U_n, w, optimize=True)
    X = np.tril(X) + np.swapaxes(np.tril(X, k=-1), -1, -2)
    Xv = X_to_voigt(X).reshape(R * C, M_PAIRS)
    G_approx = Xv.T @ Xv
    error_2 = float(np.linalg.norm(G_approx - ctx["G_target"]))

    h1_p = ctx["h1_base"] - np.einsum("rc,rcpq->pq", W, X, optimize=True)
    ev = np.linalg.eigvalsh(h1_p)
    lam_h1 = float(np.sum(np.abs(ev)))
    lam_h2 = lambda_h2(w, W)
    Lam = lam_h1 + lam_h2
    E_gap = float(ctx["C0_gap"] + (lam_h1 - np.sum(ev)) + 0.5 * np.sum(W ** 2))
    rad = E_gap * (2.0 * Lam - E_gap)
    lam_eff = math.sqrt(rad) if (E_gap > 0.0 and rad > 0.0) else float("inf")
    return {
        "error_2": error_2,
        "Lambda": Lam,
        "lam_h1": lam_h1,
        "lam_h2": lam_h2,
        "E_SOS": float(UPPER_ENERGY - E_gap),
        "E_gap": E_gap,
        "lambda_eff": lam_eff,
    }


# =============================================================================
# STEP 2: Exact O(C) Jacobi + Convex W + Track 1 (Low-C Base) + Track 2 (Pure DF Qubit-Cliff!)
# =============================================================================


def optimize_orthogonal_Q(w: np.ndarray, W: np.ndarray, sweeps: int = 3) -> tuple[np.ndarray, np.ndarray]:
    R, B, C = w.shape
    if C <= 1:
        return w.copy(), W.copy()
    w_out, W_out = w.copy(), W.copy()
    angles = np.linspace(-math.pi / 4.0, math.pi / 4.0, 25)
    cos_a, sin_a = np.cos(angles), np.sin(angles)
    mid = 12
    for rho in range(R):
        M = np.vstack([w_out[rho], (W_out[rho] + np.sum(w_out[rho], axis=0))[None, :]])
        W_vec = W_out[rho].copy()
        for _ in range(sweeps):
            improved = False
            for i in range(C - 1):
                for j in range(i + 1, C):
                    u, v = M[:, i], M[:, j]
                    up = u[:, None] * cos_a[None, :] + v[:, None] * sin_a[None, :]
                    vp = -u[:, None] * sin_a[None, :] + v[:, None] * cos_a[None, :]
                    vals = np.sum(np.abs(up), axis=0) ** 2 + np.sum(np.abs(vp), axis=0) ** 2
                    bi = int(np.argmin(vals))
                    if vals[bi] + 1e-10 < vals[mid]:
                        phi = angles[bi]
                        c, s = math.cos(phi), math.sin(phi)
                        M[:, i], M[:, j] = u * c + v * s, -u * s + v * c
                        wi, wj = W_vec[i], W_vec[j]
                        W_vec[i], W_vec[j] = wi * c + wj * s, -wi * s + wj * c
                        improved = True
            if not improved:
                break
        w_out[rho] = M[:B]
        W_out[rho] = W_vec
    return w_out, W_out


def optimize_W_convex(
    U: np.ndarray,
    w: np.ndarray,
    W_init: np.ndarray,
    ctx: dict[str, Any],
    lam_margin: float = 49.30,
    gap_margin: float = 3.928,
    maxiter: int = 120,
) -> np.ndarray:
    R, B, C = w.shape
    norms = np.linalg.norm(U, axis=2, keepdims=True)
    U_n = np.where(norms > 0, U / np.maximum(norms, 1e-30), 0.0)
    X = np.einsum("rbp,rbq,rbc->rcpq", U_n, U_n, w, optimize=True)
    X = np.tril(X) + np.swapaxes(np.tril(X, k=-1), -1, -2)
    X_flat = X.reshape(R * C, N * N)
    s_rc = np.sum(w, axis=1).reshape(R * C)
    a_rc = np.sum(np.abs(w), axis=1).reshape(R * C)
    h1_base = ctx["h1_base"]
    C0_gap = ctx["C0_gap"]

    W_cur = W_init.reshape(R * C).copy()
    for eps, iters in ((1e-2, maxiter // 2), (1e-4, maxiter // 2)):
        def obj_and_grad(W_vec: np.ndarray) -> tuple[float, np.ndarray]:
            h1_p = h1_base - (W_vec @ X_flat).reshape(N, N)
            h1_p = 0.5 * (h1_p + h1_p.T)
            ev, V = np.linalg.eigh(h1_p)
            abs_ev = np.sqrt(ev * ev + eps * eps)
            sgn_ev = ev / abs_ev

            lam_h1 = float(np.sum(abs_ev))
            tr_h1 = float(np.sum(ev))
            u = W_vec + s_rc
            abs_u = np.sqrt(u * u + eps * eps)
            sgn_u = u / abs_u
            term = abs_u + a_rc
            lam_h2 = float(0.25 * np.sum(term * term))
            Lam = lam_h1 + lam_h2
            E_gap = float(C0_gap + (lam_h1 - tr_h1) + 0.5 * np.sum(W_vec * W_vec))
            rad = max(1e-6, E_gap * (2.0 * Lam - E_gap))
            lam_eff = math.sqrt(rad)

            pen, d_Lam_pen, d_gap_pen = 0.0, 0.0, 0.0
            if Lam < lam_margin:
                d = lam_margin - Lam
                pen += 300.0 * d * d
                d_Lam_pen -= 600.0 * d
            if E_gap < gap_margin:
                d = gap_margin - E_gap
                pen += 8000.0 * d * d
                d_gap_pen -= 16000.0 * d
            if E_gap > 1.9 * Lam:
                d = E_gap - 1.9 * Lam
                pen += 500.0 * d * d
                d_gap_pen += 1000.0 * d
                d_Lam_pen -= 1900.0 * d

            c_Lam = (E_gap / lam_eff) + d_Lam_pen
            c_gap = ((Lam - E_gap) / lam_eff) + d_gap_pen
            w_eig = c_Lam * sgn_ev + c_gap * (sgn_ev - 1.0)
            G_h1 = (V * w_eig[None, :]) @ V.T
            grad = -(X_flat @ G_h1.ravel()) + c_Lam * (0.5 * term * sgn_u) + c_gap * W_vec
            return float(lam_eff + pen), grad

        res = scipy.optimize.minimize(obj_and_grad, W_cur, method="L-BFGS-B", jac=True, options={"maxiter": iters, "ftol": 1e-11})
        W_cur = res.x
    return W_cur.reshape(R, C)


def refit_w_given_U_and_targets(U_rho: np.ndarray, X_targets: np.ndarray, ridge: float = 1e-9) -> np.ndarray:
    U_n = U_rho / np.linalg.norm(U_rho, axis=1, keepdims=True)
    P = (U_n @ U_n.T) ** 2
    RHS = np.einsum("bp,cpq,bq->bc", U_n, X_targets, U_n, optimize=True)
    return scipy.linalg.solve(P + ridge * np.eye(P.shape[0]), RHS, assume_a="pos")


def track1_compress_baseline(U_base: np.ndarray, w_base: np.ndarray, W_base: np.ndarray, ctx: dict[str, Any]) -> list[dict[str, Any]]:
    """Track 1: Sweep low-C and low-B compressions of official baseline."""
    R0, B0, C0 = w_base.shape
    U0 = U_base / np.linalg.norm(U_base, axis=2, keepdims=True)
    w_svd = np.zeros_like(w_base)
    W_svd = np.zeros_like(W_base)
    copy_svals = np.zeros((R0, C0))
    for rho in range(R0):
        P = (U0[rho] @ U0[rho].T) ** 2
        K = 0.5 * (w_base[rho].T @ P @ w_base[rho] + (w_base[rho].T @ P @ w_base[rho]).T)
        ev, Q = np.linalg.eigh(K)
        idx = np.argsort(-ev)
        copy_svals[rho] = np.maximum(ev[idx], 0.0)
        w_svd[rho] = w_base[rho] @ Q[:, idx]
        W_svd[rho] = W_base[rho] @ Q[:, idx]

    print("[TRACK 1] Median copy-Gram evals c=0,4,8,12,16,24,32,48:",
          [round(float(np.median(copy_svals[:, c])), 6) for c in (0, 4, 8, 12, 16, 24, 32, 48)])

    cands = []
    shapes = [
        (65, 60, 60), (65, 60, 32), (65, 60, 20), (65, 60, 16), (65, 60, 12), (65, 60, 8), (65, 60, 6),
        (65, 48, 24), (65, 48, 16), (65, 48, 12), (65, 36, 16), (65, 32, 16),
    ]
    for R, B, C in shapes:
        U_sub = np.zeros((R, B, N), dtype=np.float64)
        w_sub = np.zeros((R, B, C), dtype=np.float64)
        W_sub = W_svd[:R, :C].copy()
        for r in range(R):
            w_r = w_svd[r, :, :C]
            if B == B0:
                U_sub[r], w_sub[r] = U0[r], w_r
            else:
                kept_b = np.argsort(-np.sum(w_r ** 2, axis=1))[:B]
                U_sub[r] = U0[r, kept_b]
                X_tgt = np.einsum("bp,bq,bc->cpq", U0[r], U0[r], w_r, optimize=True)
                w_sub[r] = refit_w_given_U_and_targets(U_sub[r], X_tgt)
        m = fast_eval_factors(U_sub, w_sub, W_sub, ctx)
        print(f"  [TRACK 1] ({R:2d},{B:2d},{C:2d}) RBC={R*B*C:6d} err2={m['error_2']*1e3:7.3f} mHa | Lam={m['Lambda']:7.2f} gap={m['E_gap']:.4f} lam_eff={m['lambda_eff']:6.2f}")
        if m["error_2"] <= 0.0185:
            cands.append({"name": f"base_{R}_{B}_{C}", "U": U_sub, "w": w_sub, "W": W_sub, "metrics": m})
    return cands


def scdf_localize_modes(X_modes: np.ndarray, sweeps: int = 2) -> np.ndarray:
    """Fast O(K) Jacobi localization maximizing sum_k ||X_k||_4^4 (localizes modes & reduces rank/nuclear norm)."""
    K = X_modes.shape[0]
    X = X_modes.reshape(K, N * N).copy()
    angles = np.linspace(-math.pi / 4.0, math.pi / 4.0, 17)
    ca, sa = np.cos(angles), np.sin(angles)
    # Only rotate top min(K, 120) highest-norm modes (where 95% of rank & nuclear norm live!)
    K_rot = min(K, 120)
    for _ in range(sweeps):
        for i in range(K_rot - 1):
            xi = X[i]
            for j in range(i + 1, K_rot):
                xj = X[j]
                # Quartimax: maximize sum((xi c + xj s)^4 + (-xi s + xj c)^4)
                # Fast exact 2D quartimax angle via closed-form sin/cos(4 phi)!
                # A = sum(xi^4 + xj^4 - 6 xi^2 xj^2), B = 4 sum(xi^3 xj - xi xj^3)
                # Wait: direct 4-angle formula: d/dphi [u^4 + v^4] = 0 -> tan(4 phi) = B / A!
                xi2, xj2 = xi * xi, xj * xj
                A_q = float(np.sum((xi2 - xj2) ** 2 - 4.0 * xi2 * xj2))
                B_q = float(4.0 * np.sum(xi * xj * (xi2 - xj2)))
                if A_q * A_q + B_q * B_q < 1e-18:
                    continue
                phi = 0.25 * math.atan2(B_q, A_q)
                if abs(phi) < 1e-4:
                    continue
                c, s = math.cos(phi), math.sin(phi)
                u, v = xi * c + xj * s, -xi * s + xj * c
                if float(np.sum(u ** 4 + v ** 4)) > float(np.sum(xi2 * xi2 + xj2 * xj2)) + 1e-12:
                    X[i], X[j] = u, v
                    xi = u
    return X.reshape(K, N, N)


def track2_pure_df_qubit_cliff(ctx: dict[str, Any]) -> list[dict[str, Any]]:
    """Track 2: Exact Pure-DF (C=1) + SCDF Localization + Global Eckart-Young Truncation + Zero-Weight Padding!

    Directly attacks the Qubit-Cliff (R*B*C <= 8,192) so k2_opt drops from 5 -> 4,
    slashing Q_total (~360-400 vs 730) and inner_state_prep (~1,200 vs 9,461)!
    """
    cands = []
    for use_scdf, tag in ((False, "df"), (True, "scdf")):
        for R in (304, 320, 340):
            ev_R = ctx["evals_desc"][:R]
            if np.any(ev_R <= 0):
                continue
            X_modes = np.array([voigt_to_sym(ctx["evecs_desc"][:, k] * math.sqrt(float(ev_R[k]))) for k in range(R)])
            if use_scdf:
                X_modes = scdf_localize_modes(X_modes, sweeps=2)

            # Exact eigendecomposition of every symmetric 76x76 mode X_k (takes ~0.04s!)
            all_ev = np.zeros((R, N), dtype=np.float64)
            all_V = np.zeros((R, N, N), dtype=np.float64)
            mode_frob = np.zeros(R, dtype=np.float64)
            for k in range(R):
                ev_k, V_k = np.linalg.eigh(X_modes[k])
                order = np.argsort(-np.abs(ev_k))
                all_ev[k] = ev_k[order]
                all_V[k] = V_k[:, order].T  # rows are eigenvectors
                mode_frob[k] = float(np.linalg.norm(ev_k))

            # Score every eigenvalue by exact first-order contribution to error_2^2: 2 * lam^2 * ||X_k||_F^2
            contrib = np.sqrt(2.0) * np.abs(all_ev) * mode_frob[:, None]
            # Test B caps targeting R*B*C <= 8192 (Qubit-Cliff!) AND slightly above
            for B in (16, 20, 24, 26, 32):
                # First try keeping top-B per mode (with optional inner pruning of tiny eigenvalues!)
                U_df = np.zeros((R, B, N), dtype=np.float64)
                w_df = np.zeros((R, B, 1), dtype=np.float64)
                # Keep top-B eigenvectors; set any with contrib < thr to w=0 (FULL-ROW DON'T-CARE!)
                U_df[:, :, :] = all_V[:, :B, :]
                w_df[:, :, 0] = all_ev[:, :B]
                # Find max threshold pruning w=0 while keeping total error_2 <= 0.0175!
                W_init = -np.sum(w_df, axis=1)  # trace-canceling init
                m0 = fast_eval_factors(U_df, w_df, W_init, ctx)
                if m0["error_2"] > 0.0185:
                    if B in (20, 26, 32):
                        print(f"  [TRACK 2 {tag}] ({R:3d},{B:2d}, 1) RBC={R*B:5d} err2={m0['error_2']*1e3:7.3f} mHa [HIGH_ERR]")
                    continue

                # Binary search global eigenvalue pruning threshold to maximize ZERO-WEIGHT FULL-ROW DON'T-CARES!
                c_sub = contrib[:, :B]
                lo, hi = 0.0, float(np.percentile(c_sub, 85))
                best_thr = 0.0
                for _ in range(10):
                    mid = 0.5 * (lo + hi)
                    w_try = np.where(c_sub[:, :, None] >= mid, w_df, 0.0)
                    # Compute fast error_2 via X
                    X_t = np.einsum("rbp,rbq,rbc->rcpq", U_df, U_df, w_try, optimize=True)
                    X_t = np.tril(X_t) + np.swapaxes(np.tril(X_t, k=-1), -1, -2)
                    Xv = X_to_voigt(X_t).reshape(R, M_PAIRS)
                    e2 = float(np.linalg.norm(Xv.T @ Xv - ctx["G_target"]))
                    if e2 <= 0.0175:
                        best_thr = mid
                        lo = mid
                    else:
                        hi = mid
                w_pruned = np.where(c_sub[:, :, None] >= best_thr, w_df, 0.0)
                zero_rows_pct = 100.0 * float(np.mean(w_pruned[:, :, 0] == 0.0))
                # Replace zero-weight rows with e_0 (arbitrary unit vector; all 75 edges are don't-cares!)
                W_opt = optimize_W_convex(U_df, w_pruned, -np.sum(w_pruned, axis=1), ctx, maxiter=100)
                m = fast_eval_factors(U_df, w_pruned, W_opt, ctx)
                h10 = heuristic_costs(N, R, B, 1, 10)
                print(f"  [TRACK 2 {tag}] ({R:3d},{B:2d}, 1) RBC={R*B:5d} err2={m['error_2']*1e3:6.3f} mHa | "
                      f"Lam={m['Lambda']:6.2f} gap={m['E_gap']:.4f} lam_eff={m['lambda_eff']:5.2f} | "
                      f"zero_rows={zero_rows_pct:4.1f}% | heurT={h10['toffoli']:5d} heurQ={h10['qubits']:3d}")
                if m["error_2"] <= 0.0185 and m["Lambda"] > LAMBDA_FLOOR + 0.05 and m["E_gap"] > E_GAP_FLOOR + 0.004:
                    cands.append({
                        "name": f"{tag}_{R}_{B}_1",
                        "U": U_df, "w": w_pruned, "W": W_opt, "metrics": m,
                    })
    return cands


# =============================================================================
# STEP 3: Balanced Depth-<=7 Givens Trees + Exact 1-Bit Sign-Gauge + TSP
# =============================================================================


def build_cluster_balanced_tree(U: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Balanced depth-<=7 binary Givens tree with orbitals ordered by Fiedler spectral clustering!"""
    norms = np.linalg.norm(U, axis=2, keepdims=True)
    U_n = np.where(norms > 0, U / np.maximum(norms, 1e-30), 0.0)
    vec_w = np.sqrt(np.sum(w ** 2, axis=2))
    A = np.einsum("rb,rbp,rbq->pq", vec_w, np.abs(U_n), np.abs(U_n), optimize=True)
    np.fill_diagonal(A, 0.0)
    # Spectral Fiedler ordering of orbitals 1..75 (keeping 0 at root!)
    deg = np.sum(A, axis=1)
    L = np.diag(deg) - A
    _, V = np.linalg.eigh(L)
    fiedler = V[:, 1]
    others = [i for i in np.argsort(fiedler) if i != 0]
    ordered = [0] + others  # length 76, root = 0

    # Build a balanced binomial/binary spanning tree of depth <= 7 on `ordered`
    # Recursive midpoint split: first element of each contiguous segment is its parent!
    edges = []

    def _split(seg: list[int]) -> None:
        if len(seg) <= 1:
            return
        mid = len(seg) // 2
        left, right = seg[:mid], seg[mid:]
        # Connect root of left (seg[0]) to root of right (right[0])!
        edges.append((left[0], right[0]))
        # Cluster-contiguous DFS: finish right subtree then left subtree!
        _split(right)
        _split(left)

    _split(ordered)
    return np.asarray(edges, dtype=np.int64)


def tree_depth(tree_edges: np.ndarray) -> int:
    depth = {0: 0}
    for p, c in tree_edges:
        depth[int(c)] = depth[int(p)] + 1
    return max(depth.values())


def encode_vectors_gauge_a(vectors: np.ndarray, tree_edges: np.ndarray, brot: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 1-bit sign-gauge elimination: theta in [0, pi) => MSB identically 0."""
    A = vectors.shape[0]
    half_scale = 1 << (brot - 1)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    a = np.where(norms > 0, vectors / np.maximum(norms, 1e-30), 0.0)
    # For any all-zero row, default to e_0
    zero_r = norms[:, 0] == 0.0
    if np.any(zero_r):
        a[zero_r, 0] = 1.0
    words = np.zeros((A, N - 1), dtype=np.int64)

    for t in range(N - 2, -1, -1):
        p, c = int(tree_edges[t, 0]), int(tree_edges[t, 1])
        x, y = a[:, p], a[:, c]
        r = np.hypot(x, y)
        flip = (y < 0.0) | ((y == 0.0) & (x < 0.0))
        r_s = np.where(flip, -r, r)
        theta = np.where(r == 0.0, 0.0, np.arctan2(np.where(flip, -y, y), np.where(flip, -x, x)))
        w = np.rint((theta / math.pi) * half_scale).astype(np.int64)
        at_pi = w >= half_scale
        w = np.where(at_pi, 0, w)
        r_s = np.where(at_pi, -r_s, r_s)
        w = np.where(r == 0.0, 0, w)
        words[:, t] = w
        a[:, p] = r_s
        a[:, c] = 0.0

    # Forward pass for exact zero-amplitude hard don't-cares and Jacobian amplitudes
    v = np.zeros((A, N), dtype=np.float64)
    v[:, 0] = 1.0
    exact_free = np.zeros((A, N - 1), dtype=bool)
    local_amp = np.zeros((A, N - 1), dtype=np.float64)
    for t in range(N - 1):
        p, c = int(tree_edges[t, 0]), int(tree_edges[t, 1])
        vp, vc = v[:, p].copy(), v[:, c].copy()
        local_amp[:, t] = np.hypot(vp, vc)
        exact_free[:, t] = (vp == 0.0) & (vc == 0.0)
        theta = math.pi * (words[:, t] / float(half_scale))
        ct, st = np.cos(theta), np.sin(theta)
        v[:, p] = ct * vp - st * vc
        v[:, c] = st * vp + ct * vc
    return words, exact_free, local_amp


def permute_addresses_complementary(
    U: np.ndarray, w: np.ndarray, W: np.ndarray, one_body_vecs: np.ndarray, tree_edges: np.ndarray, brot: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Complementary-support & zero-weight-row interleaving permutation of legal address blocks."""
    R, B, C = w.shape
    all_vecs = np.vstack([one_body_vecs, U.reshape(R * B, N)])
    _, free_mask, _ = encode_vectors_gauge_a(all_vecs, tree_edges, brot)
    # Mark zero-weight two-body rows as 100% free (Theorem 6)!
    zero_w = np.all(w == 0.0, axis=2).reshape(R * B)
    free_mask[N:][zero_w] = True
    care = (~free_mask).astype(np.uint8)

    def _order_comp(care_sub: np.ndarray) -> np.ndarray:
        m = care_sub.shape[0]
        if m <= 2:
            return np.arange(m, dtype=np.int64)
        pop = care_sub.sum(axis=1)
        rem = list(np.argsort(-pop))
        used = np.zeros(m, dtype=bool)
        ov = care_sub.astype(np.int32) @ care_sub.astype(np.int32).T
        order = []
        for idx in rem:
            if used[idx]:
                continue
            used[idx] = True
            order.append(idx)
            best_j, best_ov = -1, 10 ** 9
            for j in rem:
                if not used[j] and ov[idx, j] < best_ov:
                    best_ov, best_j = int(ov[idx, j]), j
                    if best_ov == 0:
                        break
            if best_j >= 0:
                used[best_j] = True
                order.append(best_j)
        return np.asarray(order, dtype=np.int64)

    p1 = _order_comp(care[:N])
    U_out, w_out = U.copy(), w.copy()
    for r in range(R):
        pb = _order_comp(care[N + r * B : N + (r + 1) * B])
        U_out[r] = U[r, pb]
        w_out[r] = w[r, pb]
    rho_care = (care[N:].reshape(R, B, N - 1).mean(axis=1) > 0.25).astype(np.uint8)
    pr = _order_comp(rho_care)
    return U_out[pr], w_out[pr], W[pr].copy(), one_body_vecs[p1]


# =============================================================================
# STEP 4: Multi-Strategy ANGLE_k Compiler (Davio FPRM + 1-Bit & 2-Bit Folded MBU + Adaptive Tree)
# =============================================================================


def fast_mobius_anf(F: np.ndarray, n: int) -> np.ndarray:
    anf = F.copy()
    M = F.shape[1]
    for bit in range(n):
        step = 1 << bit
        view = anf.reshape(-1, 2, step, M)
        view[:, 1] ^= view[:, 0]
    return anf


def davio_complete(V: np.ndarray, C: np.ndarray, bit_order: list[int]) -> np.ndarray:
    n_rows, M = V.shape
    if n_rows == 1:
        return (V & C).copy()

    def _rec(v_sub: np.ndarray, c_sub: np.ndarray, rem: int) -> np.ndarray:
        if rem == 0:
            return (v_sub & c_sub).copy()
        half = v_sub.shape[0] >> 1
        v0, v1 = v_sub[:half], v_sub[half:]
        c0, c1 = c_sub[:half], c_sub[half:]
        ch = c0 & c1
        H = np.zeros_like(v0) if not np.any(ch) else _rec((v0 ^ v1) & ch, ch, rem - 1)
        cg = c0 | c1
        vg = np.where(c0.astype(bool), v0, v1 ^ H)
        G = _rec(vg, cg, rem - 1)
        return np.vstack([G, G ^ H])

    n = len(bit_order)
    perm_axes = [n - 1 - b for b in bit_order] + [n]
    inv_perm = np.argsort(perm_axes)
    V_p = V.reshape((2,) * n + (M,)).transpose(perm_axes).reshape(1 << n, M)
    C_p = C.reshape((2,) * n + (M,)).transpose(perm_axes).reshape(1 << n, M)
    F_p = _rec(V_p, C_p, n)
    return F_p.reshape((2,) * n + (M,)).transpose(inv_perm).reshape(1 << n, M)


def count_pprm_trie_toffolis(anf: np.ndarray, bit_order: list[int]) -> int:
    active_masks = np.flatnonzero(np.any(anf, axis=1))
    nodes: set[int] = set()
    for s in active_masks:
        s_int = int(s)
        if s_int.bit_count() < 2:
            continue
        cur, cnt = 0, 0
        for b in bit_order:
            if (s_int >> b) & 1:
                cur |= 1 << b
                cnt += 1
                if cnt >= 2:
                    nodes.add(cur)
    return len(nodes)


def best_trie_order(anf: np.ndarray, n: int) -> tuple[list[int], int]:
    active_rows = np.flatnonzero(np.any(anf, axis=1))
    active_rows = active_rows[np.array([int(x).bit_count() >= 2 for x in active_rows], dtype=bool)]
    if len(active_rows) == 0:
        return list(range(n)), 0
    freq = [int(np.sum((active_rows >> b) & 1)) for b in range(n)]
    t_ord = sorted(range(n), key=lambda b: -freq[b])
    return t_ord, count_pprm_trie_toffolis(anf, t_ord)


def emit_pprm_trie_into_builder(
    builder: km.CircuitBuilder,
    sel_qubits: list[Any],
    out_qubits: list[Any],
    anf: np.ndarray,
    bit_order: list[int],
    anc_pool: list[Any],
    polarity_mask: int = 0,
) -> int:
    n = len(sel_qubits)
    for b in range(n):
        if (polarity_mask >> b) & 1:
            builder.x(sel_qubits[b])
    for m in np.flatnonzero(anf[0]):
        builder.x(out_qubits[int(m)])
    for b in range(n):
        for m in np.flatnonzero(anf[1 << b]):
            builder.cx(sel_qubits[b], out_qubits[int(m)])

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
            builder.init_and(pq, sel_qubits[b], anc)
            toff += 1
            for m in np.flatnonzero(anf[cm]):
                builder.cx(anc, out_qubits[int(m)])
            if cm in children:
                _dfs(cm, anc, dep + 1)
            builder.del_and(pq, sel_qubits[b], anc)

    for b in bit_order:
        rm = 1 << b
        if rm in roots and rm in children:
            _dfs(rm, sel_qubits[b], 0)
    for b in range(n):
        if (polarity_mask >> b) & 1:
            builder.x(sel_qubits[b])
    return toff


def compile_pprm_fprm(V_full: np.ndarray, C_full: np.ndarray, n: int, J: int, brot: int) -> tuple[km.Circuit, np.ndarray, int]:
    M = J * brot
    best_toff, best_cfg, best_F, best_anf = 10 ** 9, None, None, None
    orders = [list(range(n - 1, -1, -1)), list(range(n))]
    pol_auto = 0
    for b in range(n):
        c_view = C_full.reshape(-1, 2, 1 << b, M)
        if int(c_view[:, 1].sum()) > int(c_view[:, 0].sum()):
            pol_auto |= 1 << b
    pols = [0] if pol_auto == 0 else [0, pol_auto]

    for pol in pols:
        idx = np.arange(1 << n) ^ pol
        Vp, Cp = (V_full, C_full) if pol == 0 else (V_full[idx], C_full[idx])
        for order in orders:
            F_p = davio_complete(Vp, Cp, order)
            anf = fast_mobius_anf(F_p, n)
            t_ord, t_cnt = best_trie_order(anf, n)
            if t_cnt < best_toff:
                best_toff, best_cfg = t_cnt, (pol, t_ord)
                best_F = F_p if pol == 0 else F_p[idx]
                best_anf = anf

    pol, t_ord = best_cfg
    active_rows = np.flatnonzero(np.any(best_anf, axis=1))
    n_anc = max(0, max((int(x).bit_count() for x in active_rows), default=0) - 1)
    builder = km.CircuitBuilder()
    sel = builder.create_quantum_register(n, SELECTION_REGISTER)
    words = [builder.create_quantum_register(brot, word_register(j)) for j in range(J)]
    anc = list(builder.alloc_qubits(n_anc)) if n_anc > 0 else []
    out_q = [words[j][b] for j in range(J) for b in range(brot)]
    emit_pprm_trie_into_builder(builder, list(sel), out_q, best_anf, t_ord, anc, polarity_mask=pol)
    return builder.finish_circuit(), best_F, best_toff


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


def _half_product_node_sets(anf_c: np.ndarray, n_left: int, n_right: int) -> tuple[set[int], set[int]]:
    active_c = [int(s) for s in np.flatnonzero(np.any(anf_c, axis=1))]
    left_mask = (1 << n_left) - 1
    left_nodes: set[int] = set()
    right_nodes: set[int] = set()
    for s in active_c:
        L = s & left_mask
        Rm = s >> n_left
        if L.bit_count() >= 2:
            cur, cnt = 0, 0
            for b in range(n_left):
                if (L >> b) & 1:
                    cur |= 1 << b
                    cnt += 1
                    if cnt >= 2:
                        left_nodes.add(cur)
        if Rm.bit_count() >= 2:
            cur, cnt = 0, 0
            for b in range(n_right):
                if (Rm >> b) & 1:
                    cur |= 1 << b
                    cnt += 1
                    if cnt >= 2:
                        right_nodes.add(cur)
    return left_nodes, right_nodes


def _emit_kmx_half_product_mbu(
    lines: list[str],
    next_b: int,
    rest_q_ids: list[int],
    work_ids: list[int],
    b_ids: list[int],
    anf_c: np.ndarray,
    left_nodes: set[int],
    right_nodes: set[int],
    n_left: int,
    n_right: int,
    hmr_fmt: str,
    neg_fmt: str,
) -> int:
    """Append Fixed-Left / DFS-Right Half-Product Phase Fixup in KMX text. Returns Toffolis added."""
    t_add = 0

    def _del_and(qa: int, qb: int, qt: int) -> None:
        nonlocal next_b
        bid = next_b
        next_b += 1
        lines.append(hmr_fmt.format(q=qt, b=bid))
        lines.append(f"CZ q{qa} q{qb} if b{bid}")

    left_q_map: dict[int, int] = {1 << b: rest_q_ids[b] for b in range(n_left)}
    left_sorted = sorted(left_nodes, key=lambda x: (x.bit_count(), x))
    left_alloc = []
    for idx_l, lm in enumerate(left_sorted):
        hb = lm.bit_length() - 1
        pm = lm ^ (1 << hb)
        qa = work_ids[idx_l]
        lines.append(f"CCX q{left_q_map[pm]} q{rest_q_ids[hb]} q{qa}")
        t_add += 1
        left_q_map[lm] = qa
        left_alloc.append((left_q_map[pm], rest_q_ids[hb], qa))

    left_mask = (1 << n_left) - 1
    by_right: dict[int, list[tuple[int, int]]] = {}
    for s in np.flatnonzero(np.any(anf_c, axis=1)):
        s_i = int(s)
        L, Rm = s_i & left_mask, s_i >> n_left
        for j in np.flatnonzero(anf_c[s_i]):
            by_right.setdefault(Rm, []).append((L, int(j)))

    def _fix_r(Rm: int, qr_id: int | None) -> None:
        for L, j in by_right.get(Rm, []):
            bid = b_ids[j]
            if L == 0 and Rm == 0:
                lines.append(neg_fmt.format(b=bid))
            elif L == 0:
                lines.append(f"Z q{qr_id} if b{bid}")
            elif Rm == 0:
                lines.append(f"Z q{left_q_map[L]} if b{bid}")
            else:
                lines.append(f"CZ q{left_q_map[L]} q{qr_id} if b{bid}")

    _fix_r(0, None)
    r_children: dict[int, list[tuple[int, int]]] = {}
    for Rm in right_nodes:
        cur, first = 0, True
        for b in range(n_right):
            if (Rm >> b) & 1:
                nxt = cur | (1 << b)
                if first:
                    first = False
                else:
                    lst = r_children.setdefault(cur, [])
                    if (b, nxt) not in lst:
                        lst.append((b, nxt))
                cur = nxt
    r_anc_ids = work_ids[len(left_sorted) :]

    def _dfs_r(pm: int, pq_id: int, dep: int) -> None:
        nonlocal t_add
        for b, cm in r_children.get(pm, []):
            qa = r_anc_ids[dep]
            lines.append(f"CCX q{pq_id} q{rest_q_ids[n_left + b]} q{qa}")
            t_add += 1
            _fix_r(cm, qa)
            if cm in r_children:
                _dfs_r(cm, qa, dep + 1)
            _del_and(pq_id, rest_q_ids[n_left + b], qa)

    for b in range(n_right):
        rm1 = 1 << b
        qr1 = rest_q_ids[n_left + b]
        _fix_r(rm1, qr1)
        if rm1 in r_children:
            _dfs_r(rm1, qr1, 0)
    for q1, q2, qa in reversed(left_alloc):
        _del_and(q1, q2, qa)
    return t_add


def compile_folded_mbu_1bit_and_2bit(
    V_full: np.ndarray,
    C_full: np.ndarray,
    n: int,
    J: int,
    brot: int,
    mbu_info: dict[str, Any],
) -> tuple[km.Circuit, np.ndarray, int, str] | None:
    """Compiler 3: Searches BOTH 1-bit and 2-bit Folded GF(2)-Factored PPRM + Half-Product MBU!"""
    if mbu_info.get("mbu_mode") != "kmx" or n < 3:
        return None
    hmr_fmt = mbu_info["kmx_hmr_fmt"]
    neg_fmt = mbu_info["kmx_neg_fmt"]
    M = J * brot
    max_work = QUBIT_CAP - n - M
    if max_work < n + 4:
        return None

    best_est = 10 ** 9
    best_1bit = None
    best_2bit = None

    # --- 1-BIT FOLDING (search all n bits) ---
    idx_all = np.arange(1 << n)
    n1 = n - 1
    ord1 = list(range(n1 - 1, -1, -1))
    n1_left = n1 // 2
    n1_right = n1 - n1_left
    half1_anc = (1 << n1_left) - n1_left - 1 + max(0, n1_right - 1)

    for fb in range(n):
        rest_bits = [b for b in range(n) if b != fb]
        sel0 = idx_all[((idx_all >> fb) & 1) == 0]
        sel1 = sel0 | (1 << fb)
        V0, C0, V1, C1 = V_full[sel0], C_full[sel0], V_full[sel1], C_full[sel1]
        Ch = C0 & C1
        H = np.zeros_like(V0) if not np.any(Ch) else davio_complete((V0 ^ V1) & Ch, Ch, ord1)
        G = davio_complete(np.where(C0.astype(bool), V0, V1 ^ H), C0 | C1, ord1)
        C_coord, B_mat = gf2_factorize(H)
        d = B_mat.shape[0]
        peak_anc = max(d + max(0, n1 - 1), half1_anc)
        if peak_anc > max_work:
            continue
        anf_gc = fast_mobius_anf(np.hstack([G, C_coord]), n1)
        anf_c = anf_gc[:, M:]
        t_ord, t_trie = best_trie_order(anf_gc, n1)
        ln, rn = _half_product_node_sets(anf_c, n1_left, n1_right)
        est = t_trie + d + len(ln) + len(rn)
        if est < best_est:
            best_est = est
            F_out = np.zeros_like(V_full)
            F_out[sel0], F_out[sel1] = G, G ^ H
            best_1bit = (fb, rest_bits, t_ord, anf_gc, anf_c, B_mat, F_out, ln, rn, peak_anc)

    # --- 2-BIT FOLDING (try top 6 pairs of bits, e.g. lowest & highest bits!) ---
    if n >= 5 and max_work >= 20:
        n2 = n - 2
        ord2 = list(range(n2 - 1, -1, -1))
        n2_left = n2 // 2
        n2_right = n2 - n2_left
        half2_anc = (1 << n2_left) - n2_left - 1 + max(0, n2_right - 1)
        cand_pairs = [(0, 1), (0, n - 1), (n - 2, n - 1), (1, 2), (0, 2), (1, n - 1)]
        seen_p = set()
        for b1, b2 in cand_pairs:
            if b1 == b2 or b1 >= n or b2 >= n:
                continue
            key = (min(b1, b2), max(b1, b2))
            if key in seen_p:
                continue
            seen_p.add(key)
            b1, b2 = key
            rest_bits = [b for b in range(n) if b != b1 and b != b2]
            m00 = (((idx_all >> b1) & 1) == 0) & (((idx_all >> b2) & 1) == 0)
            s00 = idx_all[m00]
            s10 = s00 | (1 << b1)
            s01 = s00 | (1 << b2)
            s11 = s00 | (1 << b1) | (1 << b2)
            V00, C00 = V_full[s00], C_full[s00]
            V10, C10 = V_full[s10], C_full[s10]
            V01, C01 = V_full[s01], C_full[s01]
            V11, C11 = V_full[s11], C_full[s11]
            # Split along b2 first
            Ch2_0, Vh2_0 = C00 & C01, (V00 ^ V01) & (C00 & C01)
            Ch2_1, Vh2_1 = C10 & C11, (V10 ^ V11) & (C10 & C11)
            C_11 = Ch2_0 & Ch2_1
            G11 = np.zeros_like(V00) if not np.any(C_11) else davio_complete((Vh2_0 ^ Vh2_1) & C_11, C_11, ord2)
            C_01 = Ch2_0 | Ch2_1
            G01 = np.zeros_like(V00) if not np.any(C_01) else davio_complete(np.where(Ch2_0.astype(bool), Vh2_0, Vh2_1 ^ G11), C_01, ord2)
            # Now g2 on b1=0,1
            Cg2_0 = C00 | C01
            Vg2_0 = np.where(C00.astype(bool), V00, V01 ^ G01)
            Cg2_1 = C10 | C11
            Vg2_1 = np.where(C10.astype(bool), V10, V11 ^ (G01 ^ G11))
            C_10 = Cg2_0 & Cg2_1
            G10 = np.zeros_like(V00) if not np.any(C_10) else davio_complete((Vg2_0 ^ Vg2_1) & C_10, C_10, ord2)
            C_00 = Cg2_0 | Cg2_1
            G00 = davio_complete(np.where(Cg2_0.astype(bool), Vg2_0, Vg2_1 ^ G10), C_00, ord2)

            C10_c, B10 = gf2_factorize(G10)
            C01_c, B01 = gf2_factorize(G01)
            C11_c, B11 = gf2_factorize(G11)
            d10, d01, d11 = B10.shape[0], B01.shape[0], B11.shape[0]
            d_tot = d10 + d01 + d11
            peak_anc = max(d_tot + max(1, n2 - 1), half2_anc)
            if peak_anc > max_work:
                continue
            C_all = np.hstack([C10_c, C01_c, C11_c])
            anf_gc = fast_mobius_anf(np.hstack([G00, C_all]), n2)
            anf_c = anf_gc[:, M:]
            t_ord, t_trie = best_trie_order(anf_gc, n2)
            ln, rn = _half_product_node_sets(anf_c, n2_left, n2_right)
            est = t_trie + d_tot + (1 if d11 > 0 else 0) + len(ln) + len(rn)
            if est < best_est:
                best_est = est
                F_out = np.zeros_like(V_full)
                F_out[s00] = G00
                F_out[s10] = G00 ^ G10
                F_out[s01] = G00 ^ G01
                F_out[s11] = G00 ^ G10 ^ G01 ^ G11
                best_2bit = (b1, b2, rest_bits, t_ord, anf_gc, anf_c, B10, B01, B11, F_out, ln, rn, peak_anc)
                best_1bit = None

    if best_2bit is not None:
        b1, b2, rest_bits, t_ord, anf_gc, anf_c, B10, B01, B11, F_out, ln, rn, peak_anc = best_2bit
        n2 = len(rest_bits)
        d10, d01, d11 = B10.shape[0], B01.shape[0], B11.shape[0]
        d_tot = d10 + d01 + d11
        bt = km.CircuitBuilder()
        sel = bt.create_quantum_register(n, SELECTION_REGISTER)
        words = [bt.create_quantum_register(brot, word_register(j)) for j in range(J)]
        work = list(bt.alloc_qubits(peak_anc))
        out_q = [words[j][b] for j in range(J) for b in range(brot)]
        coord_q = work[:d_tot]
        trie_anc = work[d_tot : d_tot + max(0, n2 - 1)]
        rest_q = [sel[b] for b in rest_bits]
        t_tot = emit_pprm_trie_into_builder(bt, rest_q, out_q + coord_q, anf_gc, t_ord, trie_anc)
        prefix_kmx = str(bt.finish_circuit()).rstrip()
        used_b = [int(x) for x in re.findall(r"\bb(\d+)\b", prefix_kmx)]
        next_b = (max(used_b) + 1) if used_b else 0
        lines = [prefix_kmx]

        def _fanout_ccx(ctrl_id: int, c_qs: list[Any], B_m: np.ndarray) -> None:
            nonlocal t_tot
            for j in range(B_m.shape[0]):
                tgts = [int(m) for m in np.flatnonzero(B_m[j])]
                piv = tgts[0]
                for m in tgts[1:]:
                    lines.append(f"CX q{out_q[piv].id} q{out_q[m].id}")
                lines.append(f"CCX q{ctrl_id} q{c_qs[j].id} q{out_q[piv].id}")
                t_tot += 1
                for m in tgts[1:]:
                    lines.append(f"CX q{out_q[piv].id} q{out_q[m].id}")

        _fanout_ccx(sel[b1].id, coord_q[:d10], B10)
        _fanout_ccx(sel[b2].id, coord_q[d10 : d10 + d01], B01)
        if d11 > 0:
            q12_id = work[d_tot].id
            lines.append(f"CCX q{sel[b1].id} q{sel[b2].id} q{q12_id}")
            t_tot += 1
            _fanout_ccx(q12_id, coord_q[d10 + d01 :], B11)
            bid12 = next_b
            next_b += 1
            lines.append(hmr_fmt.format(q=q12_id, b=bid12))
            lines.append(f"CZ q{sel[b1].id} q{sel[b2].id} if b{bid12}")

        if d_tot > 0:
            b_ids = []
            for j in range(d_tot):
                b_ids.append(next_b)
                lines.append(hmr_fmt.format(q=coord_q[j].id, b=next_b))
                next_b += 1
            t_tot += _emit_kmx_half_product_mbu(
                lines, next_b, [q.id for q in rest_q], [q.id for q in work], b_ids,
                anf_c, ln, rn, n2 // 2, n2 - n2 // 2, hmr_fmt, neg_fmt,
            )
        try:
            return km.Circuit("\n".join(lines)), F_out, t_tot, "folded_mbu_2b"
        except Exception:
            return None

    if best_1bit is not None:
        fb, rest_bits, t_ord, anf_gc, anf_c, B_mat, F_out, ln, rn, peak_anc = best_1bit
        n1 = len(rest_bits)
        d = B_mat.shape[0]
        bt = km.CircuitBuilder()
        sel = bt.create_quantum_register(n, SELECTION_REGISTER)
        words = [bt.create_quantum_register(brot, word_register(j)) for j in range(J)]
        work = list(bt.alloc_qubits(peak_anc))
        out_q = [words[j][b] for j in range(J) for b in range(brot)]
        coord_q = work[:d]
        trie_anc = work[d : d + max(0, n1 - 1)]
        rest_q = [sel[b] for b in rest_bits]
        t_tot = emit_pprm_trie_into_builder(bt, rest_q, out_q + coord_q, anf_gc, t_ord, trie_anc)
        prefix_kmx = str(bt.finish_circuit()).rstrip()
        used_b = [int(x) for x in re.findall(r"\bb(\d+)\b", prefix_kmx)]
        next_b = (max(used_b) + 1) if used_b else 0
        lines = [prefix_kmx]
        for j in range(d):
            tgts = [int(m) for m in np.flatnonzero(B_mat[j])]
            piv = tgts[0]
            for m in tgts[1:]:
                lines.append(f"CX q{out_q[piv].id} q{out_q[m].id}")
            lines.append(f"CCX q{sel[fb].id} q{coord_q[j].id} q{out_q[piv].id}")
            t_tot += 1
            for m in tgts[1:]:
                lines.append(f"CX q{out_q[piv].id} q{out_q[m].id}")
        if d > 0:
            b_ids = []
            for j in range(d):
                b_ids.append(next_b)
                lines.append(hmr_fmt.format(q=coord_q[j].id, b=next_b))
                next_b += 1
            t_tot += _emit_kmx_half_product_mbu(
                lines, next_b, [q.id for q in rest_q], [q.id for q in work], b_ids,
                anf_c, ln, rn, n1 // 2, n1 - n1 // 2, hmr_fmt, neg_fmt,
            )
        try:
            return km.Circuit("\n".join(lines)), F_out, t_tot, "folded_mbu_1b"
        except Exception:
            return None
    return None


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


def compile_family(
    words_target: np.ndarray,
    care_bits: np.ndarray,
    brot: int,
    J: int,
    mbu_info: dict[str, Any],
) -> tuple[list[km.Circuit], np.ndarray, dict[str, Any]]:
    A, n_ang = words_target.shape
    n = (A - 1).bit_length()
    K = math.ceil(n_ang / J)
    M = J * brot
    N_full = 1 << n

    padded_w = np.zeros((A, K * J), dtype=np.int64)
    padded_w[:, :n_ang] = words_target
    padded_c = np.ones((A, K * J, brot), dtype=np.uint8)
    padded_c[:, :n_ang, :] = care_bits.astype(np.uint8)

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
        res_mbu = compile_folded_mbu_1bit_and_2bit(V_full, C_full, n, J, brot, mbu_info)
        if res_mbu is not None:
            cm, fm, tm, mname = res_mbu
            cands_k.append((mname, cm, fm, tm))
        c2, f2, t2 = compile_pprm_fprm(V_full, C_full, n, J, brot)
        cands_k.append(("davio_fprm", c2, f2, t2))

        cands_k.sort(key=lambda x: (x[3], x[1].num_qubits))
        chosen = None
        for cname, circ, F_real, _ in cands_k:
            if verify_single_circuit_fast(circ, F_real, A, J, brot):
                t_actual = int(circ.operation_statistics().num_toffoli_like)
                chosen = (cname, circ, F_real, t_actual)
                break
        if chosen is None:
            delta_int = np.zeros((A, J), dtype=np.int64)
            f_safe = (V_full[:A] & C_full[:A]).reshape(A, J, brot)
            for j in range(J):
                for b in range(brot):
                    delta_int[:, j] |= f_safe[:, j, b].astype(np.int64) << b
            c_ref = build_angle_k_circuit(delta_int, brot)
            chosen = ("ref_qrom", c_ref, (V_full & C_full), int(c_ref.operation_statistics().num_toffoli_like))

        cname, circ, F_real, t_actual = chosen
        current_batch ^= F_real[:A]
        realized_batches[:, k, :] = current_batch
        circuits.append(circ)
        stats["per_k"].append({"k": k, "compiler": cname, "toffoli": t_actual, "qubits": int(circ.num_qubits)})
        stats["total_toffoli_per_pass"] += t_actual
        stats["max_qubits"] = max(stats["max_qubits"], int(circ.num_qubits))

    realized_bits = realized_batches.reshape(A, K * J, brot)[:, :n_ang, :]
    realized_words = np.zeros((A, n_ang), dtype=np.int64)
    for b in range(brot):
        realized_words |= realized_bits[:, :, b].astype(np.int64) << b
    return circuits, realized_words, stats


def score_estimate(lam_eff: float, R: int, B: int, C: int, brot: int, J: int, toff_per_pass: float, max_ang_q: int) -> tuple[float, float, int]:
    h = heuristic_costs(N, R, B, C, brot)
    t_tot = 2.0 * toff_per_pass + h["toffoli"]
    sel_bits = (N + R * B - 1).bit_length()
    ang_temp = max_ang_q - sel_bits - J * brot
    q_tot = h["persistent_qubits"] + J * brot + max(h["temporary_qubits"], ang_temp)
    return lam_eff * t_tot * q_tot, t_tot, q_tot


def main() -> None:
    t0 = time.time()
    print("=" * 80)
    print("MOONSHOT LAB #3 (v2) — BALANCED DEPTH-7 + PURE-DF QUBIT-CLIFF + 1/2-BIT MBU")
    print("=" * 80)

    mbu_info = probe_kickmix()
    ctx = load_femoco()

    # Load baseline reference score (fast: ~25s)
    print("\n[BASELINE] Verifying official sample_submission/dfthcsos...")
    base_verify = verify(SAMPLE_DIR)
    print(f"[BASELINE] score={base_verify['score']:.2f} | lam_eff={base_verify['lambda_eff']:.6f} | "
          f"T={base_verify['toffoli_count']} (ang={base_verify['resources']['angles_toffoli']}) | Q={base_verify['num_qubits']}")

    samp = np.load(SAMPLE_DIR / "submission.npz", allow_pickle=False)
    U_s = np.asarray(samp["U"], dtype=np.float64)
    w_s = np.asarray(samp["W"], dtype=np.float64)
    W_s = np.asarray(samp["H2_I"], dtype=np.float64) - np.sum(w_s, axis=1)
    tree_google = np.asarray(samp["tree_edges"], dtype=np.int64)
    print(f"[TREES] Google sample tree depth = {tree_depth(tree_google)}")

    # Quick unit test of encode_vectors_gauge_a at brot=40 on Google's tree!
    w_ut, _, _ = encode_vectors_gauge_a(U_s[0], tree_google, brot=40)
    u_ut = reconstruct_u_vectors(w_ut / float(1 << 39), tree_google)
    u_ref = U_s[0] / np.linalg.norm(U_s[0], axis=1, keepdims=True)
    max_ut_err = float(np.max(np.minimum(np.linalg.norm(u_ut - u_ref, axis=1), np.linalg.norm(u_ut + u_ref, axis=1))))
    print(f"[UNIT TEST] Gauge-A exact encoding max error at brot=40: {max_ut_err:.3e}")
    assert max_ut_err < 1e-10, f"Gauge-A encoding bug: {max_ut_err}"

    # TRACK 1: Baseline low-C/B sweep
    print("\n[STEP 2A] Track 1 — Low-C/B Baseline Compression...")
    t1_cands = track1_compress_baseline(U_s, w_s, W_s, ctx)

    # TRACK 2: Exact Pure-DF Qubit-Cliff (C=1, R*B*C <= 8,192)
    print("\n[STEP 2B] Track 2 — Exact Pure-DF / SCDF Qubit-Cliff (C=1, R*B*C <= 8,192)...")
    t2_cands = track2_pure_df_qubit_cliff(ctx)

    # Optimize Q+W on top 3 Track 1 candidates + keep top 3 Track 2 candidates
    print("\n[STEP 2C] Optimizing Q+W on top Track 1 & Track 2 candidates...")
    t1_cands.sort(key=lambda c: heuristic_costs(N, *c["w"].shape, 10)["qubits"] * heuristic_costs(N, *c["w"].shape, 10)["toffoli"] * c["metrics"]["lambda_eff"])
    all_cands = []
    for cand in t1_cands[:3]:
        w_o, W_o = optimize_orthogonal_Q(cand["w"], cand["W"], sweeps=2)
        W_o = optimize_W_convex(cand["U"], w_o, W_o, ctx, maxiter=100)
        w_o, W_o = optimize_orthogonal_Q(w_o, W_o, sweeps=2)
        m_o = fast_eval_factors(cand["U"], w_o, W_o, ctx)
        print(f"  [OPT T1] {cand['name']}: err2={m_o['error_2']*1e3:.3f} mHa | Lam={m_o['Lambda']:.3f} gap={m_o['E_gap']:.4f} lam_eff={m_o['lambda_eff']:.4f}")
        all_cands.append({"name": cand["name"], "U": cand["U"], "w": w_o, "W": W_o, "metrics": m_o})

    t2_cands.sort(key=lambda c: heuristic_costs(N, *c["w"].shape, 10)["qubits"] * (heuristic_costs(N, *c["w"].shape, 10)["toffoli"] + 4000) * c["metrics"]["lambda_eff"])
    all_cands.extend(t2_cands[:3])

    # STEP 3: Fast quantization triage on balanced depth-<=7 trees!
    print("\n[STEP 3] Fast Quantization Triage across Balanced Depth-<=7 Trees & brot in [9,10,11,12]...")
    feasible_jobs = []
    for cand in all_cands:
        R, B, C = cand["w"].shape
        tree_bal = build_cluster_balanced_tree(cand["U"], cand["w"])
        d_bal = tree_depth(tree_bal)
        for tname, tree_use in (("google_d7", tree_google), (f"clust_d{d_bal}", tree_bal)):
            # Compute one-body init
            norms = np.linalg.norm(cand["U"], axis=2, keepdims=True)
            U_n = np.where(norms > 0, cand["U"] / np.maximum(norms, 1e-30), 0.0)
            X_u = np.einsum("rbp,rbq,rbc->rcpq", U_n, U_n, cand["w"], optimize=True)
            X_u = np.tril(X_u) + np.swapaxes(np.tril(X_u, k=-1), -1, -2)
            _, V1_u = np.linalg.eigh(build_h1_prime(ctx["ref"]["h1_thc"], ctx["S"], ctx["beta_1"], ETA, cand["W"], X_u))
            v1_init = V1_u.T.copy()

            for brot in (9, 10, 11, 12):
                U_p, w_p, W_p, _ = permute_addresses_complementary(cand["U"], cand["w"], cand["W"], v1_init, tree_use, brot)
                words2, free2, amp2 = encode_vectors_gauge_a(U_p.reshape(R * B, N), tree_use, brot)
                u2_q = reconstruct_u_vectors(words2 / float(1 << (brot - 1)), tree_use).reshape(R, B, N)
                X_q = reconstruct_x(u2_q, w_p)
                X_q = np.tril(X_q) + np.swapaxes(np.tril(X_q, k=-1), -1, -2)
                ev1_q, V1_q = np.linalg.eigh(build_h1_prime(ctx["ref"]["h1_thc"], ctx["S"], ctx["beta_1"], ETA, W_p, X_q))
                words1, free1, amp1 = encode_vectors_gauge_a(V1_q.T.copy(), tree_use, brot)
                words_all = np.vstack([words1, words2])
                free_all = np.vstack([free1, free2])
                # Theorem 6: zero-weight two-body rows are 100% hard don't-cares!
                zero_w = np.all(w_p == 0.0, axis=2).reshape(R * B)
                free_all[N:][zero_w] = True
                amp_all = np.vstack([amp1, amp2])

                m_q = evaluate_dfthc_angle_words(
                    words_all, w_p, W_p, ctx["S"], ctx["beta_1"], ctx["ref"],
                    brot=brot, tree_edges=tree_use, energy_upper=UPPER_ENERGY,
                )
                ok = (
                    m_q["error_1"] <= 0.0197
                    and m_q["error_2"] <= 0.0197
                    and m_q["gap_in_domain"]
                    and m_q["Lambda"] > LAMBDA_FLOOR + 0.02
                    and m_q["E_gap"] > E_GAP_FLOOR + 0.002
                )
                dc_pct = 100.0 * float(np.mean(free_all))
                print(f"  [{cand['name']:15s}|{tname:9s}|b={brot:2d}] e1={m_q['error_1']*1e3:5.2f} e2={m_q['error_2']*1e3:5.2f} "
                      f"Lam={m_q['Lambda']:6.2f} gap={m_q['E_gap']:.4f} leff={m_q['lambda_eff']:5.2f} hardDC={dc_pct:4.1f}% {'PASS' if ok else 'FAIL'}")
                if ok:
                    h = heuristic_costs(N, R, B, C, brot)
                    # Projected score using active rows estimate
                    act_rows = (N + R * B) * (1.0 - dc_pct / 100.0)
                    proj_sc = float(m_q["lambda_eff"]) * (h["toffoli"] + 2.0 * 15.0 * max(100.0, act_rows * 0.4)) * (h["persistent_qubits"] + 5 * brot + h["temporary_qubits"])
                    feasible_jobs.append({
                        "proj_sc": proj_sc, "name": cand["name"], "tname": tname,
                        "R": R, "B": B, "C": C, "brot": brot,
                        "U": U_p, "w": w_p, "W": W_p, "tree_edges": tree_use,
                        "words_all": words_all, "free_all": free_all, "amp_all": amp_all,
                        "ev1_q": ev1_q, "X_q": X_q, "metrics_q": m_q, "dc_pct": dc_pct,
                    })
                    break  # Found lowest feasible brot for this (cand, tree)!

    if not feasible_jobs:
        raise RuntimeError("No feasible quantized candidate found even on balanced depth-7 tree!")

    feasible_jobs.sort(key=lambda x: x["proj_sc"])
    print(f"\n[STEP 4] Compiling top {min(4, len(feasible_jobs))} quantized candidates with 1/2-Bit Folded MBU + Davio FPRM...")
    best_global = None

    for job in feasible_jobs[:4]:
        R, B, C, brot = job["R"], job["B"], job["C"], job["brot"]
        A = N + R * B
        sel_bits = (A - 1).bit_length()
        # Jacobian sensitivities for soft-LSB don't-cares
        omega_1 = np.abs(job["ev1_q"])
        X_frob = np.sqrt(np.sum(job["X_q"] ** 2, axis=(2, 3)))
        omega_2 = np.sqrt(np.einsum("rbc,rc->rb", job["w"] ** 2, X_frob ** 2, optimize=True)).reshape(R * B)
        omega = np.concatenate([omega_1, omega_2])
        bit_scales = (math.pi * (1 << np.arange(brot, dtype=np.int64))) / float(1 << (brot - 1))
        sens = omega[:, None, None] * job["amp_all"][:, :, None] * bit_scales[None, None, :]
        care_hard = np.broadcast_to((~job["free_all"])[:, :, None], (A, N - 1, brot)).copy()

        # Choose J values that leave generous MBU workspace inside QUBIT_CAP=128!
        for J in (3, 5, 4):
            if sel_bits + J * brot + sel_bits > QUBIT_CAP:
                continue
            soft_trials = [0.0]
            if job["metrics_q"]["error_2"] < 0.0190:
                s_pos = sens[care_hard]
                if len(s_pos) > 0:
                    for qp in (25.0, 45.0):
                        soft_trials.append(float(np.percentile(s_pos, qp)))

            for tau_soft in soft_trials:
                care_try = care_hard.copy()
                if tau_soft > 0.0:
                    sm = sens < tau_soft
                    sm[:, :, brot - 1] = False
                    care_try &= ~sm
                circs, real_words, cstats = compile_family(job["words_all"], care_try, brot, J, mbu_info)
                m_real = evaluate_dfthc_angle_words(
                    real_words, job["w"], job["W"], ctx["S"], ctx["beta_1"], ctx["ref"],
                    brot=brot, tree_edges=job["tree_edges"], energy_upper=UPPER_ENERGY,
                )
                ok = (
                    m_real["error_1"] <= ERROR_1_THRESHOLD - 1e-4
                    and m_real["error_2"] <= ERROR_2_THRESHOLD - 1e-4
                    and m_real["gap_in_domain"]
                    and m_real["Lambda"] > LAMBDA_FLOOR + 1e-3
                    and m_real["E_gap"] > E_GAP_FLOOR + 1e-4
                    and cstats["max_qubits"] <= QUBIT_CAP
                )
                if not ok:
                    if tau_soft > 0.0:
                        break
                    continue
                sc, t_tot, q_tot = score_estimate(
                    float(m_real["lambda_eff"]), R, B, C, brot, J,
                    cstats["total_toffoli_per_pass"], cstats["max_qubits"],
                )
                dc_all = 100.0 * (1.0 - float(np.mean(care_try[:, :, : brot - 1])))
                comps = {p["compiler"] for p in cstats["per_k"]}
                print(f"  [{job['name']}|{job['tname']}|b={brot}|J={J}|tau={tau_soft:.1e}|DC={dc_all:4.1f}%] "
                      f"T_ang1p={cstats['total_toffoli_per_pass']:6d} Q_ang={cstats['max_qubits']:3d} | "
                      f"T_tot={t_tot:7.0f} Q_tot={q_tot:3d} leff={m_real['lambda_eff']:.3f} | "
                      f"e1={m_real['error_1']*1e3:.2f} e2={m_real['error_2']*1e3:.2f} -> score={sc:.3e} ({base_verify['score']/sc:.2f}x) {comps}")
                if best_global is None or sc < best_global["score"]:
                    best_global = {
                        "score": sc, "name": job["name"], "tname": job["tname"],
                        "R": R, "B": B, "C": C, "brot": brot, "J": J,
                        "U": job["U"], "w": job["w"], "W": job["W"],
                        "tree_edges": job["tree_edges"], "angle_words": real_words,
                        "circuits": circs, "cstats": cstats, "metrics": m_real,
                        "tau_soft": tau_soft, "dc_pct": dc_all,
                    }

    if best_global is None:
        raise RuntimeError("Compilation produced no feasible submission!")

    sub_dir = WORK_DIR / "submission_moonshot"
    sub_dir.mkdir(parents=True, exist_ok=True)
    H2_I = best_global["W"] + np.sum(best_global["w"], axis=1)
    np.savez(
        sub_dir / "submission.npz",
        U=best_global["U"].astype(np.float64),
        W=best_global["w"].astype(np.float64),
        H2_I=H2_I.astype(np.float64),
        H1_I=ctx["H1_I_fixed"],
        Hsym_lower=ctx["Hsym_lower_fixed"],
        tree_edges=best_global["tree_edges"].astype(np.int64),
        angle_words=best_global["angle_words"].astype(np.int64),
    )
    write_kmx_family(best_global["circuits"], sub_dir, format="kmb", overwrite=True)

    print("\n" + "=" * 80)
    print(f"[FINAL ZERO-TRUST VERIFICATION] Running unmodified official verify.py on {sub_dir} ...")
    print("=" * 80)
    moon_verify = verify(sub_dir)
    speedup = base_verify["score"] / moon_verify["score"]
    print(json.dumps(moon_verify, indent=2))
    print(f"\n>>> OFFICIAL BASELINE SCORE: {base_verify['score']:.4f}")
    print(f">>> MOONSHOT VERIFIED SCORE: {moon_verify['score']:.4f}")
    print(f">>> EXACT SPEEDUP RATIO    : {speedup:.4f}x  (elapsed {time.time() - t0:.1f}s)")

    results = {
        "benchmark": "dfthcsos_FeMoCo76o113e",
        "winner_config": {
            "name": best_global["name"],
            "tree": best_global["tname"],
            "R": best_global["R"], "B": best_global["B"], "C": best_global["C"],
            "brot": best_global["brot"], "J": best_global["J"],
            "tau_soft": best_global["tau_soft"], "dc_pct": best_global["dc_pct"],
            "per_circuit_stats": best_global["cstats"]["per_k"],
        },
        "official_baseline": base_verify,
        "moonshot_verified": moon_verify,
        "speedup_ratio": speedup,
        "component_ratios": {
            "lambda_eff_ratio": base_verify["lambda_eff"] / moon_verify["lambda_eff"],
            "toffoli_ratio": base_verify["toffoli_count"] / moon_verify["toffoli_count"],
            "angles_toffoli_ratio": base_verify["resources"]["angles_toffoli"] / moon_verify["resources"]["angles_toffoli"],
            "qubits_ratio": base_verify["num_qubits"] / moon_verify["num_qubits"],
        },
    }
    res_path = WORK_DIR / "results_moonshot_dfthcsos.json"
    res_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved results to {res_path}")


if __name__ == "__main__":
    main()
