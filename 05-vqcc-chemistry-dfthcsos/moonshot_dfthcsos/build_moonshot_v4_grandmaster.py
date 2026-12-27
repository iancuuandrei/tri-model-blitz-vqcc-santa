# Copyright 2026 Moonshot Research Lab #3
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
"""Moonshot Lab #3 (v4 Grandmaster) — Cyclic-Trace O(mKM) Full-Tensor L-BFGS-B + brot=7 Gauge-CD + Split Hi/Lo 1/2/3-Bit MBU.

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
INV_VOIGT = 1.0 / VOIGT_SCALE
M_PAIRS = len(TRIL_ROWS)  # 2926
BASELINE_SCORE = 3355599588.3155365


# =============================================================================
# STEP 0 & 1: Live Kickmix MBU Config + Cached FeMoCo + Low-Rank Z_K Factor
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
    hmr_cands = ["HMR q{q} b{b}", "HMR q{q} -> b{b}", "b{b} = HMR q{q}"]
    if hmr_line and re.match(r"^b\d+\s*=\s*HMR", hmr_line):
        hmr_cands = ["b{b} = HMR q{q}", "HMR q{q} b{b}", "HMR q{q} -> b{b}"]
    for ch in hmr_cands:
        for cn in ("NEG if b{b}", "NEG b{b}"):
            bt = km.CircuitBuilder()
            bt.create_quantum_register(3, "selection")
            bt.create_quantum_register(1, "word_0")
            bt.alloc_qubits(1)
            lines = [
                str(bt.finish_circuit()).rstrip(),
                "X q4", "CX q0 q4", "CX q1 q4", "CCX q0 q1 q4",
                "CCX q0 q1 q3", "CCX q2 q4 q3", ch.format(q=4, b=0),
                cn.format(b=0), "Z q0 if b0", "Z q1 if b0", "CZ q0 q1 if b0",
            ]
            try:
                ct = km.Circuit("\n".join(lines))
                sim = km.Simulator(batch_size=8 * 8, debug_print=False, seed=42)
                sim.use_same_registers_as(ct)
                addrs = np.tile(np.arange(8, dtype=np.int64), 8)
                abits = ((addrs[None, :] >> np.arange(3)[:, None]) & 1).astype(bool)
                sim.write_across_shots(ct.register_data["selection"], abits)
                sim.do(ct)
                if not np.any(sim.read_phase_flipped_across_shots()):
                    print(f"[STEP 0] KMX MBU VERIFIED: hmr={ch!r}, neg={cn!r}", flush=True)
                    return {"mbu_mode": "kmx", "kmx_hmr_fmt": ch, "kmx_neg_fmt": cn}
            except Exception:
                pass
    return {"mbu_mode": None}


def load_femoco(K_z: int = 650) -> dict[str, Any]:
    t0 = time.time()
    c = np.load(WORK_DIR / "femoco_cache.npz", allow_pickle=False)
    e = np.load(WORK_DIR / "femoco_eigh.npz", allow_pickle=False)
    ref = {
        "orbitals": int(c["orbitals"]), "electrons": int(c["electrons"]),
        "ecore": float(c["ecore"]), "oei": c["oei"], "tei": c["tei"], "h1_thc": c["h1_thc"],
    }
    S = c["S"]
    beta_1 = float(c["beta_1"])
    G_target = e["G_target"]
    evals_desc = e["evals_desc"]
    evecs_desc = e["evecs_desc"]

    # Build Z_K (2926, K_z) such that Z_K @ Z_K.T ~= G_target to < 0.5 mHa!
    K_eff = min(K_z, int(np.sum(evals_desc > 0)))
    Z_K = evecs_desc[:, :K_eff] * np.sqrt(evals_desc[:K_eff])[None, :]
    z_tail = float(np.sqrt(max(0.0, float(np.sum(evals_desc ** 2)) - float(np.sum(evals_desc[:K_eff] ** 2)))))
    zz_frob2 = float(np.sum(evals_desc[:K_eff] ** 2))
    print(f"[STEP 1] Loaded cached FeMoCo in {time.time() - t0:.2f}s | Z_K rank={K_eff}, tail={z_tail*1e3:.3f} mHa", flush=True)
    return {
        "ref": ref, "S": S, "beta_1": beta_1,
        "H1_I_fixed": c["H1_I"], "Hsym_lower_fixed": c["Hsym_lower"],
        "G_target": G_target, "evals_desc": evals_desc, "evecs_desc": evecs_desc,
        "Z_K": np.ascontiguousarray(Z_K), "zz_frob2": zz_frob2,
        "h1_base": ref["h1_thc"] - 0.5 * ETA * S + beta_1 * np.eye(N),
        "C0_gap": float(UPPER_ENERGY - ref["ecore"] + ETA * beta_1),
    }


def X_to_voigt(X: np.ndarray) -> np.ndarray:
    return X[..., TRIL_ROWS, TRIL_COLS] * VOIGT_SCALE


def voigt_to_sym(v: np.ndarray) -> np.ndarray:
    mat = np.zeros((N, N), dtype=np.float64)
    mat[TRIL_ROWS, TRIL_COLS] = v * INV_VOIGT
    return mat + mat.T - np.diag(np.diag(mat))


def exact_err2(U: np.ndarray, w: np.ndarray, ctx: dict[str, Any]) -> float:
    R, B, C = w.shape
    Un = U / np.maximum(np.linalg.norm(U, axis=2, keepdims=True), 1e-12)
    Phi = Un[:, :, TRIL_ROWS] * Un[:, :, TRIL_COLS] * VOIGT_SCALE[None, None, :]  # (R, B, 2926)
    Xv = np.einsum("rbc,rbm->rcm", w, Phi, optimize=True).reshape(R * C, M_PAIRS)
    return float(np.linalg.norm(Xv.T @ Xv - ctx["G_target"]))


# =============================================================================
# STEP 2: Cyclic-Trace O(mKM) Exact Full-Tensor Gram L-BFGS-B Compressor!
# =============================================================================


def cyclic_trace_loss_and_grad(
    U_raw: np.ndarray,
    w: np.ndarray,
    Z_K: np.ndarray,
    zz_frob2: float,
    lam_l1_reg: float = 0.0,
    w_only: bool = False,
    Phi_fixed: np.ndarray | None = None,
) -> tuple[float, np.ndarray | None, np.ndarray]:
    """Exact O(m*K*M) cyclic-trace loss & gradient of:
      0.5 * ||X^T X - Z_K Z_K^T||_F^2 + lam_l1_reg * 0.25 * sum_{r,c} (sum_b sqrt(w^2 + eps^2))^2
    ZERO 2926x2926 matrix multiplies!
    """
    R, B, C = w.shape
    m = R * C

    if w_only and Phi_fixed is not None:
        Phi = Phi_fixed
        Un = None
        nrm = None
    else:
        nrm = np.maximum(np.linalg.norm(U_raw, axis=2, keepdims=True), 1e-12)
        Un = U_raw / nrm
        # Notice: Un has shape (R, B, N); Un[:, :, TRIL_ROWS] has shape (R, B, 2926)!
        Phi = Un[:, :, TRIL_ROWS] * Un[:, :, TRIL_COLS] * VOIGT_SCALE[None, None, :]

    # Xv[r, c, M] = sum_b w[r, b, c] * Phi[r, b, M] via batched matmul: w^T @ Phi!
    # w.transpose(0, 2, 1) has shape (R, C, B), Phi has shape (R, B, M)
    Xv = np.matmul(w.transpose(0, 2, 1), Phi).reshape(m, M_PAIRS)

    # Cyclic-trace objective: 0.5 * (||X X^T||_F^2 - 2 ||X Z||_F^2 + ||Z^T Z||_F^2)
    XXt = Xv @ Xv.T          # (m, m)
    XZ = Xv @ Z_K            # (m, K)
    loss_frob = 0.5 * (float(np.sum(XXt * XXt)) - 2.0 * float(np.sum(XZ * XZ)) + zz_frob2)

    # Exact gradient w.r.t. Xv: 2 * ((X X^T) X - (X Z) Z^T)
    G_X = 2.0 * (XXt @ Xv - XZ @ Z_K.T)  # (m, M_PAIRS)
    G_X3 = G_X.reshape(R, C, M_PAIRS)

    # Gradient w.r.t. w[r, b, c]: sum_M Phi[r, b, M] * G_X3[r, c, M] -> Phi @ G_X3^T
    g_w = np.matmul(Phi, G_X3.transpose(0, 2, 1))  # (R, B, C)

    # Optional smooth L1^2 regularization on w to keep Lambda_2 small!
    loss_reg = 0.0
    if lam_l1_reg > 0.0:
        eps2 = 1e-6
        aw = np.sqrt(w * w + eps2)
        s_l1 = np.sum(aw, axis=1, keepdims=True)  # (R, 1, C)
        loss_reg = lam_l1_reg * 0.25 * float(np.sum(s_l1 * s_l1))
        g_w = g_w + lam_l1_reg * 0.5 * s_l1 * (w / aw)

    if w_only:
        return loss_frob + loss_reg, None, g_w

    # Gradient w.r.t. Un: H[r, b, M] = sum_c w[r, b, c] * G_X3[r, c, M] = w @ G_X3
    H = np.matmul(w, G_X3)  # (R, B, M_PAIRS)
    # Unpack H to symmetric (R, B, N, N) with 1/VOIGT_SCALE: g_Un = 2 * H_sym @ Un
    H_scaled = H * INV_VOIGT[None, None, :]
    H_mat = np.zeros((R, B, N, N), dtype=np.float64)
    H_mat[:, :, TRIL_ROWS, TRIL_COLS] = H_scaled
    # Symmetrize lower -> full (avoiding doubling diagonal!)
    H_mat[:, :, TRIL_COLS, TRIL_ROWS] = H_scaled
    g_Un = 2.0 * np.einsum("rbpq,rbq->rbp", H_mat, Un, optimize=True)
    # Chain rule through row normalization Un = U_raw / nrm
    g_U = (g_Un - np.sum(g_Un * Un, axis=2, keepdims=True) * Un) / nrm
    return loss_frob + loss_reg, g_U, g_w


def verify_cyclic_trace_grad(ctx: dict[str, Any]) -> None:
    """Zero-trust finite-difference check of cyclic_trace_loss_and_grad!"""
    rng = np.random.default_rng(0)
    U = rng.standard_normal((2, 4, N))
    w = rng.standard_normal((2, 4, 3)) * 0.1
    f0, gU, gw = cyclic_trace_loss_and_grad(U, w, ctx["Z_K"][:, :40], float(np.sum(ctx["evals_desc"][:40] ** 2)), lam_l1_reg=1e-3)
    dU = rng.standard_normal(U.shape)
    dw = rng.standard_normal(w.shape)
    eps = 1e-6
    fp, _, _ = cyclic_trace_loss_and_grad(U + eps * dU, w + eps * dw, ctx["Z_K"][:, :40], float(np.sum(ctx["evals_desc"][:40] ** 2)), lam_l1_reg=1e-3)
    fm, _, _ = cyclic_trace_loss_and_grad(U - eps * dU, w - eps * dw, ctx["Z_K"][:, :40], float(np.sum(ctx["evals_desc"][:40] ** 2)), lam_l1_reg=1e-3)
    fd = (fp - fm) / (2.0 * eps)
    an = float(np.sum(gU * dU) + np.sum(gw * dw))
    rel = abs(fd - an) / max(1e-12, abs(an))
    print(f"[UNIT TEST] Cyclic-Trace exact gradient finite-diff rel_err = {rel:.3e}", flush=True)
    assert rel < 1e-5, f"Gradient bug: rel={rel}"


def quartimax_localize(X_modes: np.ndarray, sweeps: int = 2) -> np.ndarray:
    K = X_modes.shape[0]
    X = X_modes.reshape(K, N * N).copy()
    for _ in range(sweeps):
        for i in range(K - 1):
            xi = X[i]
            xi2 = xi * xi
            Xr = X[i + 1 :]
            Xr2 = Xr * Xr
            Aq = np.sum((xi2[None, :] - Xr2) ** 2 - 4.0 * xi2[None, :] * Xr2, axis=1)
            Bq = 4.0 * np.sum((xi[None, :] * Xr) * (xi2[None, :] - Xr2), axis=1)
            if float(np.max(Aq * Aq + Bq * Bq)) < 1e-16:
                continue
            phis = 0.25 * np.arctan2(Bq, Aq)
            for idx_r in np.argsort(-np.abs(phis))[: min(12, K - 1 - i)]:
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


def init_compact_shape_smart(ctx: dict[str, Any], R: int, B: int, C: int) -> tuple[np.ndarray, np.ndarray]:
    """Quartimax-localized + Orbital-Clustered + Pivoted-Cholesky initialization for (R, B, C)."""
    K = min(R * C, int(np.sum(ctx["evals_desc"] > 0)))
    X_modes = np.array([voigt_to_sym(ctx["evecs_desc"][:, k] * math.sqrt(float(ctx["evals_desc"][k]))) for k in range(K)])
    X_modes = quartimax_localize(X_modes, sweeps=1)

    # Cluster into R balanced groups of capacity <= C by orbital density profile
    profs = np.sum(X_modes ** 2, axis=2)
    profs /= np.maximum(np.linalg.norm(profs, axis=1, keepdims=True), 1e-15)
    m_norms = np.linalg.norm(X_modes.reshape(K, -1), axis=1)
    ord_m = np.argsort(-m_norms)

    seeds = [int(ord_m[0])]
    cents = [profs[seeds[0]].copy()]
    for _ in range(1, R):
        pool = ord_m[: min(K, max(R * 6, 120))]
        sims = profs[pool] @ np.asarray(cents).T
        ms = np.max(sims, axis=1)
        for si, pi in enumerate(pool):
            if int(pi) in seeds:
                ms[si] = 2.0
        nxt = int(pool[int(np.argmin(ms))])
        seeds.append(nxt)
        cents.append(profs[nxt].copy())
    cents_arr = np.asarray(cents)

    groups: list[list[int]] = [[] for _ in range(R)]
    for k in ord_m:
        sims = cents_arr @ profs[int(k)]
        for g in np.argsort(-sims):
            if len(groups[int(g)]) < C:
                groups[int(g)].append(int(k))
                cents_arr[int(g)] = 0.85 * cents_arr[int(g)] + 0.15 * profs[int(k)]
                cents_arr[int(g)] /= float(np.linalg.norm(cents_arr[int(g)])) + 1e-15
                break

    U_init = np.zeros((R, B, N), dtype=np.float64)
    w_init = np.zeros((R, B, C), dtype=np.float64)
    rng = np.random.default_rng(42)
    for r in range(R):
        idxs = groups[r]
        if not idxs:
            U_init[r] = np.eye(N)[:B]
            continue
        X_g = X_modes[idxs]
        vecs, ws = [], []
        # Include eigenvectors of all modes in group + top canonical orbitals of this cluster!
        for mat in X_g:
            evm, Vm = np.linalg.eigh(mat)
            for ie in np.argsort(-np.abs(evm))[: min(N, max(6, B // max(1, len(idxs)) + 4))]:
                if abs(evm[ie]) > 1e-5:
                    vecs.append(Vm[:, ie])
                    ws.append(abs(evm[ie]))
        orb_en = np.sum(X_g ** 2, axis=(0, 2))
        for p in np.argsort(-orb_en)[: min(N, B // 2 + 4)]:
            ep = np.zeros(N)
            ep[int(p)] = 1.0
            vecs.append(ep)
            ws.append(math.sqrt(float(orb_en[int(p)])) * 0.35 + 1e-4)

        Vp = np.asarray(vecs, dtype=np.float64)
        wp = np.asarray(ws, dtype=np.float64)
        top_m = min(len(Vp), max(5 * B, 200))
        tidx = np.argsort(-wp)[:top_m]
        Vp, wp = Vp[tidx], wp[tidx]
        Pp = (Vp @ Vp.T) ** 2
        dres = (wp ** 2) * np.diag(Pp)
        sel = []
        Lc = np.zeros((top_m, B), dtype=np.float64)
        for bi in range(B):
            piv = int(np.argmax(dres))
            if dres[piv] <= 1e-14:
                piv = next((j for j in range(top_m) if j not in sel), 0)
                sel.append(piv)
                continue
            sel.append(piv)
            col = (wp * wp[piv]) * Pp[:, piv]
            if bi > 0:
                col = col - Lc[:, :bi] @ Lc[piv, :bi]
            Lc[:, bi] = col / math.sqrt(max(1e-18, float(col[piv])))
            dres = np.maximum(0.0, dres - Lc[:, bi] ** 2)
            dres[piv] = -1.0
        Ur = Vp[sel].copy()
        Ur /= np.maximum(np.linalg.norm(Ur, axis=1, keepdims=True), 1e-12)
        U_init[r] = Ur
        # Exact ridge LS for w[r]
        P = (Ur @ Ur.T) ** 2
        RHS = np.einsum("bp,cpq,bq->bc", Ur, X_g, Ur, optimize=True)
        w_init[r, :, : len(idxs)] = scipy.linalg.solve(P + 1e-6 * np.eye(B), RHS, assume_a="pos")
    return U_init, w_init


def refine_full_tensor_lbfgs(
    U_init: np.ndarray,
    w_init: np.ndarray,
    ctx: dict[str, Any],
    maxiter_stage1: int = 300,
    maxiter_stage2: int = 120,
    lam_reg2: float = 1.5e-6,
    name: str = "",
) -> tuple[np.ndarray, np.ndarray, float]:
    """Direct Cyclic-Trace Full-Tensor L-BFGS-B optimization of (U, w) minimizing exact error_2 + Lambda_2!"""
    R, B, C = w_init.shape
    n_U = U_init.size
    Z_K, zz2 = ctx["Z_K"], ctx["zz_frob2"]
    x = np.concatenate([U_init.ravel(), w_init.ravel()])
    t0 = time.time()

    for stage, (iters, lreg) in enumerate(((maxiter_stage1, 1e-8), (maxiter_stage2, lam_reg2)), start=1):
        if iters <= 0:
            continue

        def fun(vec: np.ndarray) -> tuple[float, np.ndarray]:
            U_v = vec[:n_U].reshape(R, B, N)
            w_v = vec[n_U:].reshape(R, B, C)
            val, gU, gw = cyclic_trace_loss_and_grad(U_v, w_v, Z_K, zz2, lam_l1_reg=lreg, w_only=False)
            return val, np.concatenate([gU.ravel(), gw.ravel()])

        res = scipy.optimize.minimize(
            fun, x, method="L-BFGS-B", jac=True,
            options={"maxiter": iters, "maxcor": 15, "ftol": 1e-13, "gtol": 1e-8},
        )
        x = res.x
        # Re-normalize U rows cleanly between stages
        U_tmp = x[:n_U].reshape(R, B, N)
        U_tmp /= np.maximum(np.linalg.norm(U_tmp, axis=2, keepdims=True), 1e-12)
        x[:n_U] = U_tmp.ravel()

    U_fin = x[:n_U].reshape(R, B, N).copy()
    w_fin = x[n_U:].reshape(R, B, C).copy()
    e2 = exact_err2(U_fin, w_fin, ctx)
    l2_est = float(0.25 * np.sum((np.sum(np.abs(w_fin), axis=1)) ** 2))
    print(f"  [L-BFGS-B {name:14s} ({R:2d},{B:2d},{C:2d})] {time.time()-t0:5.1f}s -> exact err2={e2*1e3:6.2f} mHa | sum|w|^2/4={l2_est:6.1f}", flush=True)
    return U_fin, w_fin, e2


def refine_w_only_global(
    U_dec: np.ndarray,
    w_init: np.ndarray,
    ctx: dict[str, Any],
    maxiter: int = 180,
    lam_reg: float = 1e-7,
) -> tuple[np.ndarray, float]:
    """Global Cyclic-Trace w-only L-BFGS-B directly against G_target on DECODED U_dec (~0.6s)!"""
    R, B, C = w_init.shape
    Un = U_dec / np.maximum(np.linalg.norm(U_dec, axis=2, keepdims=True), 1e-12)
    Phi_fixed = Un[:, :, TRIL_ROWS] * Un[:, :, TRIL_COLS] * VOIGT_SCALE[None, None, :]
    Z_K, zz2 = ctx["Z_K"], ctx["zz_frob2"]

    def fun(w_vec: np.ndarray) -> tuple[float, np.ndarray]:
        val, _, gw = cyclic_trace_loss_and_grad(
            Un, w_vec.reshape(R, B, C), Z_K, zz2, lam_l1_reg=lam_reg, w_only=True, Phi_fixed=Phi_fixed
        )
        return val, gw.ravel()

    res = scipy.optimize.minimize(
        fun, w_init.ravel(), method="L-BFGS-B", jac=True,
        options={"maxiter": maxiter, "maxcor": 15, "ftol": 1e-13, "gtol": 1e-8},
    )
    w_fin = res.x.reshape(R, B, C).copy()
    return w_fin, exact_err2(Un, w_fin, ctx)


def warmstart_from_baseline(U_s: np.ndarray, w_s: np.ndarray, W_s: np.ndarray, R: int, B: int, C: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    U0 = U_s / np.linalg.norm(U_s, axis=2, keepdims=True)
    X0 = reconstruct_x(U0, w_s)
    X0 = 0.5 * (X0 + np.swapaxes(X0, -1, -2))
    X0_pk = X0[:, :, TRIL_ROWS, TRIL_COLS] * VOIGT_SCALE[None, None, :]
    sel_r = np.argsort(-np.sum(X0_pk ** 2, axis=(1, 2)))[:R]
    U_r, w_r, W_r, X_r = U0[sel_r], w_s[sel_r], W_s[sel_r], X0_pk[sel_r]
    B0 = U0.shape[1]
    w_c = np.zeros((R, B0, C))
    W_c = np.zeros((R, C))
    X_c = np.zeros((R, C, M_PAIRS))
    for r in range(R):
        us, ss, vts = np.linalg.svd(X_r[r], full_matrices=False)
        k_c = min(C, us.shape[1])
        w_c[r, :, :k_c] = w_r[r] @ us[:, :k_c]
        W_c[r, :k_c] = W_r[r] @ us[:, :k_c]
        X_c[r, :k_c] = ss[:k_c, None] * vts[:k_c]
    U_b = np.zeros((R, B, N))
    w_b = np.zeros((R, B, C))
    I_B = 1e-5 * np.eye(B)
    for r in range(R):
        keep = np.argsort(-np.linalg.norm(w_c[r], axis=1))[:B]
        U_b[r] = U_r[r, keep]
        # Fixed indexing: U_b[r][:, TRIL_ROWS] has shape (B, 2926)!
        Phi = U_b[r][:, TRIL_ROWS] * U_b[r][:, TRIL_COLS] * VOIGT_SCALE[None, :]
        w_b[r] = scipy.linalg.solve(Phi @ Phi.T + I_B, Phi @ X_c[r].T, assume_a="pos")
    return U_b, w_b, W_c


# =============================================================================
# STEP 3: O(C) Jacobi + Convex W + Gauge-Constrained brot=7 Joint-CD
# =============================================================================


def optimize_orthogonal_Q(w: np.ndarray, W: np.ndarray, sweeps: int = 3) -> tuple[np.ndarray, np.ndarray]:
    R, B, C = w.shape
    if C <= 1:
        return w.copy(), W.copy()
    w_out, W_out = w.copy(), W.copy()
    angles = np.linspace(-math.pi / 4.0, math.pi / 4.0, 25)
    ca, sa = np.cos(angles), np.sin(angles)
    mid = 12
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


def optimize_W_convex(X_dec: np.ndarray, w: np.ndarray, W_init: np.ndarray, ctx: dict[str, Any], maxiter: int = 90) -> np.ndarray:
    R, B, C = w.shape
    X_flat = X_dec.reshape(R * C, N * N)
    s_rc = np.sum(w, axis=1).ravel()
    a_rc = np.sum(np.abs(w), axis=1).ravel()
    h1_base, C0_gap = ctx["h1_base"], ctx["C0_gap"]

    def obj(Wv: np.ndarray):
        h1_p = h1_base - (Wv @ X_flat).reshape(N, N)
        h1_p = 0.5 * (h1_p + h1_p.T)
        ev, V = np.linalg.eigh(h1_p)
        abs_ev = np.sqrt(ev * ev + 1e-8)
        sgn_ev = ev / abs_ev
        lam1, tr1 = float(np.sum(abs_ev)), float(np.sum(ev))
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
            d = 49.30 - Lam; pen += 300.0 * d * d; dL -= 600.0 * d
        if egap < 3.930:
            d = 3.930 - egap; pen += 8000.0 * d * d; dG -= 16000.0 * d
        if egap > 20.0:
            d = egap - 20.0; pen += 100.0 * d * d; dG += 200.0 * d
        cL = (egap / leff) + dL
        cG = ((Lam - egap) / leff) + dG
        G_h1 = (V * (cL * sgn_ev + cG * (sgn_ev - 1.0))[None, :]) @ V.T
        grad = -(X_flat @ G_h1.ravel()) + cL * (0.5 * term * (u / abs_u)) + cG * Wv
        return float(leff + pen), grad

    res = scipy.optimize.minimize(obj, W_init.ravel(), method="L-BFGS-B", jac=True, options={"maxiter": maxiter})
    return res.x.reshape(R, C)


def encode_vectors_gauge_a(vectors: np.ndarray, tree_edges: np.ndarray, brot: int) -> tuple[np.ndarray, np.ndarray]:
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
    h1p: np.ndarray, tree_edges: np.ndarray, brot: int, gauge_constrain: bool = True,
    words_init: np.ndarray | None = None, n_sweeps: int = 6, deltas: tuple[int, ...] = (-2, -1, 0, 1, 2),
) -> tuple[np.ndarray, np.ndarray, float]:
    ev1, V1 = np.linalg.eigh(h1p)
    targets = V1.T
    scale = 1 << (brot - 1)
    words = encode_vectors_gauge_a(targets, tree_edges, brot)[0] if words_init is None else words_init.copy()
    p_arr, c_arr = tree_edges[:, 0].astype(np.int64), tree_edges[:, 1].astype(np.int64)
    d_arr = np.array(deltas, dtype=np.int64)
    n_d = len(d_arr)
    max_w = (scale - 1) if gauge_constrain else ((1 << brot) - 1)

    def fast_rec(v_init: np.ndarray, angles: np.ndarray, start_idx: int) -> np.ndarray:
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
            R_wo = R_mat - lam_j * np.outer(u_cur[j], u_cur[j])
            w_row = words[j].copy()
            v_pref = np.zeros(N); v_pref[0] = 1.0
            for idx in range(N - 1):
                cw = int(w_row[idx])
                cand_w = np.clip(cw + d_arr, 0, max_w) if gauge_constrain else ((cw + d_arr) & max_w)
                w_batch = np.tile(w_row, (n_d, 1)); w_batch[:, idx] = cand_w
                v_batch = fast_rec(np.tile(v_pref, (n_d, 1)), w_batch / float(scale), idx)
                w_row[idx] = cand_w[int(np.argmin(lam_j * np.sum((v_batch @ R_wo) * v_batch, axis=1)))]
                p, c = p_arr[idx], c_arr[idx]
                th = math.pi * (w_row[idx] / float(scale))
                cs, sn = math.cos(th), math.sin(th)
                vp, vc = v_pref[p], v_pref[c]
                v_pref[p], v_pref[c] = cs * vp - sn * vc, sn * vp + cs * vc
            words[j], u_cur[j] = w_row, v_pref
            R_mat = R_wo + lam_j * np.outer(v_pref, v_pref)
    return words, u_cur, float(np.linalg.norm(R_mat))


def solve_one_body_f0(
    X_dec: np.ndarray, W_init: np.ndarray, ctx: dict[str, Any], tree_edges: np.ndarray, brot: int
) -> tuple[np.ndarray, np.ndarray, float, bool]:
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
        for _ in range(5):
            if err1 <= 0.0190:
                break
            ev_c, V_c = np.linalg.eigh(h1p)
            ri, ci = linear_sum_assignment(-np.abs(u1 @ V_c))
            mev = np.empty_like(ev_c); mev[ri] = ev_c[ci]
            R_mat = np.einsum("j,jp,jq->pq", mev, u1, u1) - h1p
            R_pk = R_mat[TRIL_ROWS, TRIL_COLS] * VOIGT_SCALE
            W_cur = W_cur - (Ux @ ((Sx / (Sx * Sx + 2e-3)) * (Vtx @ R_pk))).reshape(R, C)
            h1p = build_h1_prime(ctx["ref"]["h1_thc"], ctx["S"], ctx["beta_1"], ETA, W_cur, X_dec)
            words1, u1, _ = joint_cd_h1_gauge(h1p, tree_edges, brot, gauge_constrain=gauge_ok, words_init=words1, n_sweeps=2, deltas=(-1, 0, 1))
            err1 = h1_thc_reconstruction_error(u1, ctx["ref"]["h1_thc"], ctx["S"], ctx["beta_1"], ETA, W_cur, X_dec)
        if err1 <= 0.0196:
            return words1, W_cur, err1, gauge_ok
    return words1, W_cur, err1, False


def quantize_and_global_resolve(
    cand: dict[str, Any], ctx: dict[str, Any], tree_edges: np.ndarray, brot: int, beta2: int
) -> dict[str, Any] | None:
    U, w, W = cand["U"], cand["w"], cand["W"]
    R, B, C = w.shape
    w2_coarse, dc2 = encode_vectors_gauge_a(U.reshape(R * B, N), tree_edges, beta2)
    words2 = w2_coarse << (brot - beta2)
    U_dec = reconstruct_u_vectors(words2 / float(1 << (brot - 1)), tree_edges).reshape(R, B, N)

    # GLOBAL Cyclic-Trace w-only L-BFGS-B re-solve directly against G_target on decoded U_dec!
    w_opt, e2 = refine_w_only_global(U_dec, w, ctx, maxiter=160, lam_reg=5e-7)
    if e2 > 0.0196:
        w_opt, e2 = refine_w_only_global(U_dec, w_opt, ctx, maxiter=140, lam_reg=1e-9)
    if e2 > 0.0196:
        return None

    W_opt = W.copy()
    w_opt, W_opt = optimize_orthogonal_Q(w_opt, W_opt, sweeps=2)
    X_dec = reconstruct_x(U_dec, w_opt)
    X_dec = np.tril(X_dec) + np.swapaxes(np.tril(X_dec, k=-1), -1, -2)
    W_opt = optimize_W_convex(X_dec, w_opt, W_opt, ctx, maxiter=90)
    w_opt, W_opt = optimize_orthogonal_Q(w_opt, W_opt, sweeps=2)
    X_dec = reconstruct_x(U_dec, w_opt)
    X_dec = np.tril(X_dec) + np.swapaxes(np.tril(X_dec, k=-1), -1, -2)

    words1, W_opt, err1, gauge_ok = solve_one_body_f0(X_dec, W_opt, ctx, tree_edges, brot=brot)
    if err1 > 0.0197:
        return None

    # Exact forward check for dc1
    v1 = np.zeros((N, N), dtype=np.float64); v1[:, 0] = 1.0
    dc1 = np.zeros((N, N - 1), dtype=bool)
    for t in range(N - 1):
        p, c = int(tree_edges[t, 0]), int(tree_edges[t, 1])
        vp, vc = v1[:, p].copy(), v1[:, c].copy()
        dc1[:, t] = (vp == 0.0) & (vc == 0.0)
        th = math.pi * (words1[:, t] / float(1 << (brot - 1)))
        ct, st = np.cos(th), np.sin(th)
        v1[:, p], v1[:, c] = ct * vp - st * vc, st * vp + ct * vc

    zero_w = np.all(np.abs(w_opt) < 1e-13, axis=2).reshape(R * B)
    dc2[zero_w] = True
    # Complementary-support permutation within each rho
    w2_3d, dc2_3d = words2.reshape(R, B, N - 1), dc2.reshape(R, B, N - 1)
    U_p, w_p, w2_p, dc2_p = U_dec.copy(), w_opt.copy(), w2_3d.copy(), dc2_3d.copy()
    for r in range(R):
        care_r = (~dc2_3d[r]).astype(np.int32)
        ov = care_r @ care_r.T
        rem = list(np.argsort(-care_r.sum(axis=1)))
        used = np.zeros(B, dtype=bool)
        ord_b = []
        for idx in rem:
            if used[idx]:
                continue
            used[idx] = True; ord_b.append(idx)
            bj, bov = -1, 10 ** 9
            for j in rem:
                if not used[j] and ov[idx, j] < bov:
                    bov, bj = int(ov[idx, j]), j
                    if bov == 0:
                        break
            if bj >= 0:
                used[bj] = True; ord_b.append(bj)
        pb = np.asarray(ord_b, dtype=np.int64)
        U_p[r], w_p[r], w2_p[r], dc2_p[r] = U_dec[r, pb], w_opt[r, pb], w2_3d[r, pb], dc2_3d[r, pb]

    words_all = np.vstack([words1, w2_p.reshape(R * B, N - 1)])
    dc_all = np.vstack([dc1, dc2_p.reshape(R * B, N - 1)])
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
# STEP 4: 6-Strategy Per-Circuit Oracle Race (incl. Split Hi-MBU + Lo-76-Unary!)
# =============================================================================


def fast_mobius_anf(F: np.ndarray, n: int) -> np.ndarray:
    anf = F.copy()
    M = F.shape[1]
    for bit in range(n):
        view = anf.reshape(-1, 2, 1 << bit, M)
        view[:, 1] ^= view[:, 0]
    return anf


def davio_complete_topdown(V: np.ndarray, C: np.ndarray, n: int) -> np.ndarray:
    def _rec(v_s: np.ndarray, c_s: np.ndarray, rem: int) -> np.ndarray:
        if rem == 0:
            return (v_s & c_s).copy()
        half = v_s.shape[0] >> 1
        v0, v1, c0, c1 = v_s[:half], v_s[half:], c_s[:half], c_s[half:]
        ch = c0 & c1
        H = np.zeros_like(v0) if not np.any(ch) else _rec((v0 ^ v1) & ch, ch, rem - 1)
        G = _rec(np.where(c0.astype(bool), v0, v1 ^ H), c0 | c1, rem - 1)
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


def emit_pprm_trie(builder: km.CircuitBuilder, sel_q: list[Any], out_q: list[Any], anf: np.ndarray, bit_order: list[int], anc_pool: list[Any]) -> int:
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
                    roots.add(nxt); first = False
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
            builder.init_and(pq, sel_q[b], anc); toff += 1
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
            basis.append(r); pivots.append(int(nz[0]))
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
                    cur |= 1 << b; cnt += 1
                    if cnt >= 2:
                        ln.add(cur)
        if Rm.bit_count() >= 2:
            cur, cnt = 0, 0
            for b in range(n_right):
                if (Rm >> b) & 1:
                    cur |= 1 << b; cnt += 1
                    if cnt >= 2:
                        rn.add(cur)
    return ln, rn


def _emit_kmx_half_product_mbu(
    lines: list[str], next_b: int, rest_q_ids: list[int], work_ids: list[int], b_ids: list[int],
    anf_c: np.ndarray, ln: set[int], rn: set[int], n_left: int, n_right: int, hmr_fmt: str, neg_fmt: str,
) -> tuple[int, int]:
    t_add = 0

    def _del_and(qa: int, qb: int, qt: int) -> None:
        nonlocal next_b
        bid = next_b; next_b += 1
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
    return t_add, next_b


def _plan_kbit_mbu_subset(V_sub: np.ndarray, C_sub: np.ndarray, n: int, max_work: int) -> dict[str, Any] | None:
    """Plan optimal k in {1, 2, 3} folded GF(2)-factored MBU on a subset of M_sub columns."""
    M_sub = V_sub.shape[1]
    if M_sub == 0 or max_work < n + 2:
        return None
    fold_cands: list[tuple[int, ...]] = [(b,) for b in range(n)]
    if n >= 5:
        for p in ((0, 1), (0, n - 1), (n - 2, n - 1), (1, 2), (0, 2), (1, n - 1)):
            if p[1] < n:
                fold_cands.append(p)
    if n >= 6 and max_work >= 24:
        for t3 in ((0, 1, 2), (0, 1, n - 1), (0, n - 2, n - 1), (n - 3, n - 2, n - 1)):
            if max(t3) < n and len(set(t3)) == 3:
                fold_cands.append(t3)

    best_est, best_plan = 10 ** 9, None
    for fold_bits in fold_cands:
        k = len(fold_bits)
        n_k = n - k
        rest_bits = [b for b in range(n) if b not in fold_bits]
        axes_ord = [n - 1 - b for b in reversed(fold_bits)] + [n - 1 - r for r in reversed(rest_bits)] + [n]
        inv_axes = np.argsort(axes_ord)
        Vp = V_sub.reshape((2,) * n + (M_sub,)).transpose(axes_ord).reshape(1 << n, M_sub)
        Cp = C_sub.reshape((2,) * n + (M_sub,)).transpose(axes_ord).reshape(1 << n, M_sub)
        Fp = davio_complete_topdown(Vp, Cp, n).reshape(1 << k, 1 << n_k, M_sub)

        G_all = Fp.copy()
        for j in range(k):
            v_m = G_all.reshape(-1, 2, 1 << j, 1 << n_k, M_sub)
            v_m[:, 1] ^= v_m[:, 0]

        h0_list = [np.zeros(M_sub, dtype=np.uint8)]
        C_list, B_list = [], []
        d_tot = 0
        for S in range(1, 1 << k):
            g_s = G_all[S]
            h0 = g_s[0].copy()
            h0_list.append(h0)
            cc, bm = gf2_factorize(g_s ^ h0[None, :])
            C_list.append(cc); B_list.append(bm); d_tot += bm.shape[0]

        n_left = n_k // 2
        n_right = n_k - n_left
        half_anc = (1 << n_left) - n_left - 1 + max(0, n_right - 1)
        peak_anc = max(d_tot + max(0, n_k - 1), d_tot + max(0, k - 1), half_anc)
        if peak_anc > max_work:
            continue

        C_cat = np.hstack(C_list) if d_tot > 0 else np.zeros((1 << n_k, 0), dtype=np.uint8)
        anf_gc = fast_mobius_anf(np.hstack([G_all[0], C_cat]), n_k)
        anf_c = anf_gc[:, M_sub:]
        t_ord, t_trie = best_trie_order(anf_gc, n_k)
        ln, rn = _half_product_nodes(anf_c, n_left, n_right)
        est = t_trie + d_tot + (0 if k == 1 else (1 if k == 2 else 4)) + len(ln) + len(rn)
        if est < best_est:
            best_est = est
            F_orig = Fp.reshape((2,) * n + (M_sub,)).transpose(inv_axes).reshape(1 << n, M_sub)
            best_plan = dict(
                k=k, fold_bits=fold_bits, rest_bits=rest_bits, t_ord=t_ord, anf_gc=anf_gc, anf_c=anf_c,
                h0_list=h0_list, B_list=B_list, F_orig=F_orig, ln=ln, rn=rn, peak_anc=peak_anc, est=est,
            )
    return best_plan


def _emit_plan_kmx(
    plan: dict[str, Any], sel_ids: list[int], out_sub_ids: list[int], work_ids: list[int],
    n: int, J: int, brot: int, mbu_info: dict[str, Any], next_b: int,
) -> tuple[list[str], int, int]:
    """Emit gates for a planned k-bit folded MBU onto target qubit ids out_sub_ids. Returns (gate_lines, toff, next_b)."""
    hmr_fmt, neg_fmt = mbu_info["kmx_hmr_fmt"], mbu_info["kmx_neg_fmt"]
    k = plan["k"]
    fold_bits, rest_bits, t_ord = plan["fold_bits"], plan["rest_bits"], plan["t_ord"]
    anf_gc, anf_c, h0_list, B_list = plan["anf_gc"], plan["anf_c"], plan["h0_list"], plan["B_list"]
    ln, rn = plan["ln"], plan["rn"]
    n_k = len(rest_bits)
    d_tot = sum(bm.shape[0] for bm in B_list)
    coord_ids = work_ids[:d_tot]
    trie_anc_ids = work_ids[d_tot : d_tot + max(0, n_k - 1)]
    rest_ids = [sel_ids[b] for b in rest_bits]
    all_tgt_ids = out_sub_ids + coord_ids

    lines: list[str] = []
    t_tot = 0

    def _del_and(qa: int, qb: int, qt: int) -> None:
        nonlocal next_b
        bid = next_b; next_b += 1
        lines.append(hmr_fmt.format(q=qt, b=bid))
        lines.append(f"CZ q{qa} q{qb} if b{bid}")

    # 1. PPRM trie in KMX
    for m in np.flatnonzero(anf_gc[0]):
        lines.append(f"X q{all_tgt_ids[int(m)]}")
    for b in range(n_k):
        for m in np.flatnonzero(anf_gc[1 << b]):
            lines.append(f"CX q{rest_ids[b]} q{all_tgt_ids[int(m)]}")
    active_masks = [int(s) for s in np.flatnonzero(np.any(anf_gc, axis=1)) if int(s).bit_count() >= 2]
    children: dict[int, list[tuple[int, int]]] = {}
    roots: set[int] = set()
    for s in active_masks:
        cur, first = 0, True
        for b in t_ord:
            if (s >> b) & 1:
                nxt = cur | (1 << b)
                if first:
                    roots.add(nxt); first = False
                else:
                    lst = children.setdefault(cur, [])
                    if (b, nxt) not in lst:
                        lst.append((b, nxt))
                cur = nxt

    def _dfs(pm: int, pq: int, dep: int) -> None:
        nonlocal t_tot
        for b, cm in children.get(pm, []):
            qa = trie_anc_ids[dep]
            lines.append(f"CCX q{pq} q{rest_ids[b]} q{qa}"); t_tot += 1
            for m in np.flatnonzero(anf_gc[cm]):
                lines.append(f"CX q{qa} q{all_tgt_ids[int(m)]}")
            if cm in children:
                _dfs(cm, qa, dep + 1)
            _del_and(pq, rest_ids[b], qa)

    for b in t_ord:
        rm = 1 << b
        if rm in roots and rm in children:
            _dfs(rm, rest_ids[b], 0)

    # 2. Constant shifts + CCX fanouts
    coord_slices: dict[int, tuple[list[int], np.ndarray]] = {}
    off = 0
    for idx_s, bm in enumerate(B_list):
        S = idx_s + 1
        d_s = bm.shape[0]
        coord_slices[S] = (coord_ids[off : off + d_s], bm)
        off += d_s

    def _apply_S(ctrl_id: int, S: int) -> None:
        nonlocal t_tot
        for m in np.flatnonzero(h0_list[S]):
            lines.append(f"CX q{ctrl_id} q{out_sub_ids[int(m)]}")
        c_qs, bm = coord_slices[S]
        for j in range(bm.shape[0]):
            tgts = [int(m) for m in np.flatnonzero(bm[j])]
            piv = tgts[0]
            for m in tgts[1:]:
                lines.append(f"CX q{out_sub_ids[piv]} q{out_sub_ids[m]}")
            lines.append(f"CCX q{ctrl_id} q{c_qs[j]} q{out_sub_ids[piv]}"); t_tot += 1
            for m in tgts[1:]:
                lines.append(f"CX q{out_sub_ids[piv]} q{out_sub_ids[m]}")

    def _has_S(S: int) -> bool:
        return bool(np.any(h0_list[S])) or (coord_slices[S][1].shape[0] > 0)

    if k == 1:
        _apply_S(sel_ids[fold_bits[0]], 1)
    elif k == 2:
        q0, q1 = sel_ids[fold_bits[0]], sel_ids[fold_bits[1]]
        _apply_S(q0, 1); _apply_S(q1, 2)
        if _has_S(3):
            q01 = work_ids[d_tot]
            lines.append(f"CCX q{q0} q{q1} q{q01}"); t_tot += 1
            _apply_S(q01, 3); _del_and(q0, q1, q01)
    elif k == 3:
        q0, q1, q2 = sel_ids[fold_bits[0]], sel_ids[fold_bits[1]], sel_ids[fold_bits[2]]
        _apply_S(q0, 1); _apply_S(q1, 2); _apply_S(q2, 4)
        if _has_S(3) or _has_S(7):
            q01 = work_ids[d_tot]
            lines.append(f"CCX q{q0} q{q1} q{q01}"); t_tot += 1
            if _has_S(3):
                _apply_S(q01, 3)
            if _has_S(7):
                q012 = work_ids[d_tot + 1]
                lines.append(f"CCX q{q01} q{q2} q{q012}"); t_tot += 1
                _apply_S(q012, 7); _del_and(q01, q2, q012)
            _del_and(q0, q1, q01)
        if _has_S(5):
            q02 = work_ids[d_tot]
            lines.append(f"CCX q{q0} q{q2} q{q02}"); t_tot += 1
            _apply_S(q02, 5); _del_and(q0, q2, q02)
        if _has_S(6):
            q12 = work_ids[d_tot]
            lines.append(f"CCX q{q1} q{q2} q{q12}"); t_tot += 1
            _apply_S(q12, 6); _del_and(q1, q2, q12)

    if d_tot > 0:
        b_ids = []
        for j in range(d_tot):
            b_ids.append(next_b)
            lines.append(hmr_fmt.format(q=coord_ids[j], b=next_b))
            next_b += 1
        t_fix, next_b = _emit_kmx_half_product_mbu(
            lines, next_b, rest_ids, work_ids, b_ids, anf_c, ln, rn, n_k // 2, n_k - n_k // 2, hmr_fmt, neg_fmt
        )
        t_tot += t_fix
    return lines, t_tot, next_b


def compile_monolithic_mbu(
    V_full: np.ndarray, C_full: np.ndarray, n: int, J: int, brot: int, mbu_info: dict[str, Any]
) -> tuple[km.Circuit, np.ndarray, int, str] | None:
    if mbu_info.get("mbu_mode") != "kmx" or n < 3:
        return None
    M = J * brot
    max_work = QUBIT_CAP - n - M
    # Only include columns that can ever be 1!
    act_cols = [m for m in range(M) if np.any(V_full[:, m] & C_full[:, m])]
    if not act_cols:
        bt = km.CircuitBuilder()
        bt.create_quantum_register(n, SELECTION_REGISTER)
        for j in range(J):
            bt.create_quantum_register(brot, word_register(j))
        return bt.finish_circuit(), np.zeros_like(V_full), 0, "zero"
    plan = _plan_kbit_mbu_subset(V_full[:, act_cols], C_full[:, act_cols], n, max_work)
    if plan is None:
        return None
    bt = km.CircuitBuilder()
    sel = bt.create_quantum_register(n, SELECTION_REGISTER)
    words = [bt.create_quantum_register(brot, word_register(j)) for j in range(J)]
    work = list(bt.alloc_qubits(max(1, plan["peak_anc"])))
    header = str(bt.finish_circuit()).rstrip()
    out_ids = [words[j][b].id for j in range(J) for b in range(brot)]
    sub_ids = [out_ids[m] for m in act_cols]
    glines, t_tot, _ = _emit_plan_kmx(plan, [q.id for q in sel], sub_ids, [q.id for q in work], n, J, brot, mbu_info, 0)
    F_out = np.zeros_like(V_full)
    F_out[:, act_cols] = plan["F_orig"]
    try:
        return km.Circuit("\n".join([header] + glines)), F_out, t_tot, f"mbu_{plan['k']}b"
    except Exception:
        return None


def compile_split_hilo_mbu(
    V_full: np.ndarray, C_full: np.ndarray, A: int, n: int, J: int, brot: int, mbu_info: dict[str, Any]
) -> tuple[km.Circuit, np.ndarray, int, str] | None:
    """NEW Compiler 6: Splits active columns into:
      - lo_cols (nonzero ONLY for 1-body a < 76!) -> g-guarded 76-row Pruned Unary (<= 75 Toffolis!)
      - hi_cols (active on 2-body a >= 76!) -> 1/2/3-Bit Folded MBU on narrower width!
    """
    if mbu_info.get("mbu_mode") != "kmx" or n < 8:
        return None
    hmr_fmt = mbu_info["kmx_hmr_fmt"]
    M = J * brot
    max_work = QUBIT_CAP - n - M
    lo_cols = [m for m in range(M) if np.any(V_full[:N, m] & C_full[:N, m]) and not np.any(V_full[N:A, m] & C_full[N:A, m])]
    hi_cols = [m for m in range(M) if np.any(V_full[N:A, m] & C_full[N:A, m])]
    if not lo_cols or not hi_cols:
        return None  # Monolithic already handles single-sector tables!

    plan_hi = _plan_kbit_mbu_subset(V_full[:, hi_cols], C_full[:, hi_cols], n, max_work)
    if plan_hi is None:
        return None
    # Guard + 7-bit unary needs (n - 7) guard ancillas + 7 unary ancillas = n ancillas!
    peak_anc = max(plan_hi["peak_anc"], n)
    if peak_anc > max_work:
        return None

    bt = km.CircuitBuilder()
    sel = bt.create_quantum_register(n, SELECTION_REGISTER)
    words = [bt.create_quantum_register(brot, word_register(j)) for j in range(J)]
    work = list(bt.alloc_qubits(peak_anc))
    header = str(bt.finish_circuit()).rstrip()
    sel_ids = [q.id for q in sel]
    out_ids = [words[j][b].id for j in range(J) for b in range(brot)]
    work_ids = [q.id for q in work]

    # Part A: Hi-cols via k-bit Folded MBU
    glines, t_tot, next_b = _emit_plan_kmx(
        plan_hi, sel_ids, [out_ids[m] for m in hi_cols], work_ids, n, J, brot, mbu_info, 0
    )

    # Part B: Lo-cols via guard g = AND_{b=7..n-1} (~sel[b]) + Pruned Unary on 0..75!
    def _del_and(qa: int, qb: int, qt: int) -> None:
        nonlocal next_b
        bid = next_b; next_b += 1
        glines.append(hmr_fmt.format(q=qt, b=bid))
        glines.append(f"CZ q{qa} q{qb} if b{bid}")

    hi_bits = list(range(7, n))
    for b in hi_bits:
        glines.append(f"X q{sel_ids[b]}")
    guard_ops = []
    if len(hi_bits) == 1:
        g_id = sel_ids[hi_bits[0]]
        u_anc = work_ids
    else:
        cur_q = sel_ids[hi_bits[0]]
        for idx_g, b in enumerate(hi_bits[1:]):
            qa = work_ids[idx_g]
            glines.append(f"CCX q{cur_q} q{sel_ids[b]} q{qa}"); t_tot += 1
            guard_ops.append((cur_q, sel_ids[b], qa))
            cur_q = qa
        g_id = cur_q
        u_anc = work_ids[len(guard_ops) :]

    # Pruned unary over 0..75 (7 bits: sel[6] down to sel[0]) controlled by g_id!
    d_lo = (V_full[:N, lo_cols] & C_full[:N, lo_cols]).copy()
    lo_out_ids = [out_ids[m] for m in lo_cols]

    def _u_node(ctrl_id: int, bit_idx: int, lo: int, hi: int, dep: int) -> None:
        nonlocal t_tot
        if lo >= N:
            return
        eff_hi = min(hi, N)
        if eff_hi - lo == 1 or np.all(d_lo[lo:eff_hi] == d_lo[lo : lo + 1]):
            for lm in np.flatnonzero(d_lo[lo]):
                glines.append(f"CX q{ctrl_id} q{lo_out_ids[int(lm)]}")
            return
        mid = (lo + hi) // 2
        if N <= mid:
            _u_node(ctrl_id, bit_idx - 1, lo, mid, dep)
            return
        lnz, rnz = bool(np.any(d_lo[lo:mid])), bool(np.any(d_lo[mid:eff_hi]))
        if not lnz and not rnz:
            return
        bq = sel_ids[bit_idx]
        qa = u_anc[dep]
        if lnz and not rnz:
            glines.append(f"X q{bq}"); glines.append(f"CCX q{ctrl_id} q{bq} q{qa}"); t_tot += 1; glines.append(f"X q{bq}")
            _u_node(qa, bit_idx - 1, lo, mid, dep + 1)
            glines.append(f"X q{bq}"); _del_and(ctrl_id, bq, qa); glines.append(f"X q{bq}")
        elif rnz and not lnz:
            glines.append(f"CCX q{ctrl_id} q{bq} q{qa}"); t_tot += 1
            _u_node(qa, bit_idx - 1, mid, hi, dep + 1)
            _del_and(ctrl_id, bq, qa)
        else:
            glines.append(f"X q{bq}"); glines.append(f"CCX q{ctrl_id} q{bq} q{qa}"); t_tot += 1; glines.append(f"X q{bq}")
            _u_node(qa, bit_idx - 1, lo, mid, dep + 1)
            glines.append(f"CX q{ctrl_id} q{qa}")
            _u_node(qa, bit_idx - 1, mid, hi, dep + 1)
            _del_and(ctrl_id, bq, qa)

    _u_node(g_id, 6, 0, 128, 0)
    for qa_i, qb_i, qt_i in reversed(guard_ops):
        _del_and(qa_i, qb_i, qt_i)
    for b in hi_bits:
        glines.append(f"X q{sel_ids[b]}")

    F_out = np.zeros_like(V_full)
    F_out[:, hi_cols] = plan_hi["F_orig"]
    F_out[:N, lo_cols] = d_lo
    try:
        return km.Circuit("\n".join([header] + glines)), F_out, t_tot, f"split_{plan_hi['k']}b"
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
    delta_bits = (V_full[:A] & C_full[:A]).copy()
    bt = km.CircuitBuilder()
    sel = bt.create_quantum_register(n, SELECTION_REGISTER)
    words = [bt.create_quantum_register(brot, word_register(j)) for j in range(J)]
    anc = list(bt.alloc_qubits(max(0, n - 1))) if n > 1 else []
    out_q = [words[j][b] for j in range(J) for b in range(brot)]
    bits = [sel[i] for i in reversed(range(n))]
    toff = 0

    def node(ctrl: Any, level: int, lo: int, hi: int) -> None:
        nonlocal toff
        if lo >= A:
            return
        eff_hi = min(hi, A)
        if eff_hi - lo == 1 or np.all(delta_bits[lo:eff_hi] == delta_bits[lo : lo + 1]):
            for m in np.flatnonzero(delta_bits[lo]):
                bt.cx(ctrl, out_q[int(m)])
            return
        mid = (lo + hi) // 2
        if A <= mid:
            node(ctrl, level + 1, lo, mid); return
        lnz, rnz = bool(np.any(delta_bits[lo:mid])), bool(np.any(delta_bits[mid:eff_hi]))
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
    F_out = np.zeros_like(V_full); F_out[:A] = delta_bits
    return bt.finish_circuit(), F_out, toff


def verify_single_circuit_fast(circ: km.Circuit, expected_delta: np.ndarray, A: int, J: int, brot: int) -> bool:
    if circ.num_qubits > QUBIT_CAP or any(l.startswith("Z_POW") for l in str(circ).splitlines()):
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
    pub = {q.id for r in [circ.register_data[SELECTION_REGISTER]] + [circ.register_data[word_register(j)] for j in range(J)] for q in r}
    work = [km.q(i) for i in range(circ.num_qubits) if i not in pub]
    if work and np.any(sim.read_across_shots(km.array(work))):
        return False
    for j in range(J):
        got = sim.read_across_shots(circ.register_data[word_register(j)])
        exp_j = np.tile(expected_delta[:A, j * brot : (j + 1) * brot].T, (1, 4)).astype(bool) ^ init_z[j]
        if not np.array_equal(got, exp_j):
            return False
    return True


def compile_family_race(words_target: np.ndarray, dc_mask: np.ndarray, brot: int, J: int, mbu_info: dict[str, Any]) -> tuple[list[km.Circuit], np.ndarray, dict[str, Any]]:
    A, n_ang = words_target.shape
    n = (A - 1).bit_length()
    K = math.ceil(n_ang / J)
    M = J * brot
    N_full = 1 << n

    padded_w = np.zeros((A, K * J), dtype=np.int64); padded_w[:, :n_ang] = words_target
    padded_c = np.ones((A, K * J, brot), dtype=np.uint8); padded_c[:, :n_ang, :] = (~dc_mask[:, :, None]).astype(np.uint8)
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
        cu, fu, tu = compile_pruned_unary(V_full, C_full, A, n, J, brot)
        cands_k.append(("pruned_unary", cu, fu, tu))
        if n <= 12:
            cf, ff, tf = compile_davio_fprm(V_full, C_full, n, J, brot)
            cands_k.append(("davio_fprm", cf, ff, tf))
            rm = compile_monolithic_mbu(V_full, C_full, n, J, brot, mbu_info)
            if rm is not None:
                cands_k.append((rm[3], rm[0], rm[1], rm[2]))
            rs = compile_split_hilo_mbu(V_full, C_full, A, n, J, brot, mbu_info)
            if rs is not None:
                cands_k.append((rs[3], rs[0], rs[1], rs[2]))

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
    print("=" * 88)
    print("MOONSHOT LAB #3 (v4 GRANDMASTER) — CYCLIC-TRACE FULL-TENSOR L-BFGS-B + SPLIT HI/LO MBU")
    print("=" * 88, flush=True)

    mbu_info = probe_kickmix()
    ctx = load_femoco(K_z=650)
    verify_cyclic_trace_grad(ctx)

    samp = np.load(SAMPLE_DIR / "submission.npz", allow_pickle=False)
    U_s = np.asarray(samp["U"], dtype=np.float64)
    w_s = np.asarray(samp["W"], dtype=np.float64)
    W_s = np.asarray(samp["H2_I"], dtype=np.float64) - np.sum(w_s, axis=1)
    tree_google = np.asarray(samp["tree_edges"], dtype=np.int64)

    # STEP 2A: Direct Cyclic-Trace Full-Tensor L-BFGS-B on Ultra-Compact n=9 Qubit-Cliff Shapes!
    print("\n[STEP 2A] Ultra-Compact n=9 Shapes via Direct Cyclic-Trace Full-Tensor L-BFGS-B...", flush=True)
    raw_cands = []
    compact_shapes = [
        ("ct_16_24_21", 16, 24, 21),   # A=460, RBC=8064, Q_ht=253 -> 35x-42x target!
        ("ct_15_26_21", 15, 26, 21),   # A=466, RBC=8190, Q_ht=253 -> 35x-42x target!
        ("ct_10_36_34", 10, 36, 34),   # A=436, b=7 bypass Q_ht=269 -> 31x-38x target!
        ("ct_8_44_42",   8, 44, 42),   # A=428, b=7 bypass Q_ht=269 -> 31x-38x target!
        ("ct_6_60_58",   6, 60, 58),   # A=436, b=7 bypass Q_ht=270 -> 29x-35x target!
    ]
    for name, R, B, C in compact_shapes:
        U0, w0 = init_compact_shape_smart(ctx, R, B, C)
        U_f, w_f, e2 = refine_full_tensor_lbfgs(U0, w0, ctx, maxiter_stage1=320, maxiter_stage2=100, lam_reg2=1.5e-6, name=name)
        if e2 <= 0.0188:
            raw_cands.append({"name": name, "U": U_f, "w": w_f, "W": -np.sum(w_f, axis=1), "err2": e2})

    # STEP 2B: Warm-Started Surgical Baseline Refined via Cyclic-Trace Full-Tensor L-BFGS-B!
    print("\n[STEP 2B] Warm-Started Surgical Shapes via Cyclic-Trace Full-Tensor L-BFGS-B...", flush=True)
    for name, R, B, C in [("ws_32_40_14", 32, 40, 14), ("ws_48_44_16", 48, 44, 16), ("ws_65_60_24", 65, 60, 24)]:
        U0, w0, W0 = warmstart_from_baseline(U_s, w_s, W_s, R, B, C)
        e0 = exact_err2(U0, w0, ctx)
        print(f"  [WARM {name}] init err2={e0*1e3:.2f} mHa", flush=True)
        if e0 > 0.0170:
            U_f, w_f, e2 = refine_full_tensor_lbfgs(U0, w0, ctx, maxiter_stage1=160, maxiter_stage2=60, lam_reg2=1.0e-6, name=name)
        else:
            U_f, w_f, e2 = U0, w0, e0
        if e2 <= 0.0190:
            raw_cands.append({"name": name, "U": U_f, "w": w_f, "W": W0, "err2": e2})

    # STEP 3: Quantize at brot=7 (+ beta_2 in {4, 5, 6, 7}) with Global w Re-Solve + Gauge-CD!
    print(f"\n[STEP 3] Quantizing {len(raw_cands)} feasible shapes at brot=7 (beta_2 in 4,5,6,7) + brot=8 fallback...", flush=True)
    quant_ready = []
    for cand in raw_cands:
        R, B, C = cand["w"].shape
        got_b7 = False
        for brot, b2_list in ((7, (4, 5, 6, 7)), (8, (5, 6, 8))):
            if brot == 8 and got_b7:
                break
            for b2 in b2_list:
                qres = quantize_and_global_resolve(cand, ctx, tree_google, brot=brot, beta2=b2)
                if qres is not None:
                    m = qres["metrics"]
                    h = heuristic_costs(N, R, B, C, brot)
                    dc_pct = 100.0 * float(np.mean(qres["dc_all"]))
                    print(
                        f"  [PASS {qres['name']:22s}] A={N+R*B:4d} g1={int(qres['gauge1'])} "
                        f"e1={m['error_1']*1e3:5.2f} e2={m['error_2']*1e3:5.2f} | "
                        f"Lam={m['Lambda']:6.2f} gap={m['E_gap']:.4f} leff={m['lambda_eff']:5.2f} | "
                        f"DC={dc_pct:4.1f}% | heurT={h['toffoli']:5d} Q_ht={h['temporary_qubits']:3d}",
                        flush=True,
                    )
                    quant_ready.append(qres)
                    if brot == 7:
                        got_b7 = True
                    break

    if not quant_ready:
        raise RuntimeError("No feasible quantized brot=7/8 candidate survived!")

    def _proj(q: dict[str, Any]) -> float:
        h = heuristic_costs(N, q["R"], q["B"], q["C"], q["brot"])
        A = N + q["R"] * q["B"]
        return float(q["metrics"]["lambda_eff"]) * (h["toffoli"] + 2.0 * 4.0 * A) * (h["persistent_qubits"] + 5 * q["brot"] + h["temporary_qubits"])

    quant_ready.sort(key=_proj)
    print(f"\n[STEP 4] Racing 6 Compilers (Monolithic & Split Hi/Lo 1/2/3-Bit MBU, Davio FPRM, Pruned Unary) on top {min(4, len(quant_ready))}...", flush=True)
    best_global = None

    for qres in quant_ready[:4]:
        R, B, C, brot = qres["R"], qres["B"], qres["C"], qres["brot"]
        A = N + R * B
        n_sel = (A - 1).bit_length()
        for J in (5, 7, 8, 10, 15):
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
            comps: dict[str, int] = {}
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

    sub_dir = WORK_DIR / "submission_moonshot_v4"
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

    print("\n" + "=" * 88)
    print(f"[FINAL ZERO-TRUST OFFICIAL VERIFY] verify({sub_dir}) ...")
    print("=" * 88, flush=True)
    moon_verify = verify(sub_dir)
    speedup = BASELINE_SCORE / moon_verify["score"]
    print(json.dumps(moon_verify, indent=2), flush=True)
    print(f"\n>>> GOOGLE OFFICIAL BASELINE : {BASELINE_SCORE:,.2f}")
    print(f">>> MOONSHOT v4 VERIFIED     : {moon_verify['score']:,.2f}")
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
        "moonshot_v4_verified": moon_verify,
        "speedup_ratio": speedup,
    }
    res_path = WORK_DIR / "results_moonshot_v4_dfthcsos.json"
    res_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {res_path}", flush=True)


if __name__ == "__main__":
    main()
