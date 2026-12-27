# Copyright 2026 Moonshot Research Lab #3
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
"""Grand Hybrid: Global Cyclic-Trace w-Refit + B/C/Zero-Row Pruning + NO-T0 SelectCopy Bilinear-MBU
applied directly to certified `official_dfthcsos.zip` (brot=8) and `lean7_dfthcsos.zip` (brot=7).

Outputs `hybrid_astra_neon_dfthcsos.zip`, `results_hybrid_astra_neon.json`, and unmodified verify.py PASS!
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")

import io
import json
import math
import sys
import time
import zipfile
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
ASTRA_DIR = BASE_DIR / "dfthcsos_arena" / "astra_theorem_c_brot7_40x"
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
    reconstruct_u_vectors,
    reconstruct_x,
)
from dfthcsos.scoreinfra.reference import ELECTRONS, ORBITALS, UPPER_ENERGY  # noqa: E402
from dfthcsos.verify import (  # noqa: E402
    E_GAP_FLOOR,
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
BASELINE_SCORE = 3355599588.3155365


# =============================================================================
# STEP 0: Load FeMoCo Cache + Kickmix KMX Probe
# =============================================================================


def load_ctx(K_z: int = 700) -> dict[str, Any]:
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
    K_eff = min(K_z, int(np.sum(evals_desc > 0)))
    Z_K = np.ascontiguousarray(evecs_desc[:, :K_eff] * np.sqrt(evals_desc[:K_eff])[None, :])
    zz_frob2 = float(np.sum(evals_desc[:K_eff] ** 2))
    print(f"[INIT] Loaded FeMoCo cache in {time.time() - t0:.2f}s (Z_K rank={K_eff})", flush=True)
    return {
        "ref": ref, "S": S, "beta_1": beta_1,
        "H1_I_fixed": c["H1_I"], "Hsym_lower_fixed": c["Hsym_lower"],
        "G_target": G_target, "Z_K": Z_K, "zz_frob2": zz_frob2,
        "h1_base": ref["h1_thc"] - 0.5 * ETA * S + beta_1 * np.eye(N),
        "C0_gap": float(UPPER_ENERGY - ref["ecore"] + ETA * beta_1),
    }


def probe_hmr_fmt() -> str:
    bt = km.CircuitBuilder()
    bt.create_quantum_register(2, "selection")
    bt.create_quantum_register(1, "word_0")
    bt.alloc_qubits(1)
    base = str(bt.finish_circuit()).rstrip()
    for ch in ("HMR q{q} b{b}", "HMR q{q} -> b{b}", "b{b} = HMR q{q}"):
        try:
            ct = km.Circuit(base + f"\nCCX q0 q1 q3\nCX q3 q2\n{ch.format(q=3, b=0)}\nCZ q0 q1 if b0")
            sim = km.Simulator(batch_size=32, debug_print=False, seed=7)
            sim.use_same_registers_as(ct)
            addrs = np.tile(np.arange(4, dtype=np.int64), 8)
            sim.write_across_shots(ct.register_data["selection"], ((addrs[None, :] >> np.arange(2)[:, None]) & 1).astype(bool))
            sim.do(ct)
            if not np.any(sim.read_phase_flipped_across_shots()):
                print(f"[INIT] Verified KMX HMR syntax: {ch!r}", flush=True)
                return ch
        except Exception:
            pass
    raise RuntimeError("Could not verify KMX HMR syntax!")


def load_zip_submission(zip_path: Path) -> dict[str, Any]:
    with zipfile.ZipFile(zip_path) as zf:
        raw = zf.read("dfthcsos/submission.npz")
        kmb0 = zf.read("dfthcsos/angle_k_0.kmb")
    # Detect exact brot from angle_k_0.kmb!
    c0 = km.Circuit.from_file(io.BytesIO(kmb0), format="kmb") if hasattr(km.Circuit, "from_file") else None
    with np.load(io.BytesIO(raw), allow_pickle=False) as d:
        data = {k: np.array(d[k]) for k in d.files}
    # Determine brot from zip name or angle_words
    brot = 7 if "lean7" in zip_path.name else 8
    if c0 is not None and "word_0" in c0.register_data:
        brot = len(c0.register_data["word_0"])
    w = data["W"].astype(np.float64)
    W = data["H2_I"].astype(np.float64) - np.sum(w, axis=1)
    return {
        "source": zip_path.stem,
        "brot": brot,
        "U": data["U"].astype(np.float64),
        "w": w,
        "W": W,
        "tree_edges": data["tree_edges"].astype(np.int64),
        "angle_words": data["angle_words"].astype(np.int64),
    }


# =============================================================================
# STEP 1: Global Cyclic-Trace w-Only Refit + Aggressive B/C/Zero-Row Pruning!
# =============================================================================


def exact_err2_from_U(U: np.ndarray, w: np.ndarray, ctx: dict[str, Any]) -> float:
    R, B, C = w.shape
    Un = U / np.maximum(np.linalg.norm(U, axis=2, keepdims=True), 1e-12)
    Phi = Un[:, :, TRIL_ROWS] * Un[:, :, TRIL_COLS] * VOIGT_SCALE[None, None, :]
    Xv = np.matmul(w.transpose(0, 2, 1), Phi).reshape(R * C, M_PAIRS)
    return float(np.linalg.norm(Xv.T @ Xv - ctx["G_target"]))


def global_w_only_lbfgs(
    U_dec: np.ndarray,
    w_init: np.ndarray,
    ctx: dict[str, Any],
    active_mask: np.ndarray | None = None,
    maxiter: int = 120,
    lam_reg: float = 5e-7,
) -> tuple[np.ndarray, float]:
    """Global Cyclic-Trace w-only L-BFGS-B directly against G_target on decoded U_dec!
    active_mask: optional (R, B) bool mask — rows with False are frozen identically at w = 0!
    """
    R, B, C = w_init.shape
    m = R * C
    Un = U_dec / np.maximum(np.linalg.norm(U_dec, axis=2, keepdims=True), 1e-12)
    Phi = Un[:, :, TRIL_ROWS] * Un[:, :, TRIL_COLS] * VOIGT_SCALE[None, None, :]
    Z_K, zz2 = ctx["Z_K"], ctx["zz_frob2"]
    w0 = w_init.copy()
    if active_mask is not None:
        w0[~active_mask] = 0.0
        mask3 = active_mask[:, :, None]
    else:
        mask3 = None

    def fun(wv: np.ndarray):
        w_cur = wv.reshape(R, B, C)
        if mask3 is not None:
            w_cur = np.where(mask3, w_cur, 0.0)
        Xv = np.matmul(w_cur.transpose(0, 2, 1), Phi).reshape(m, M_PAIRS)
        XXt = Xv @ Xv.T
        XZ = Xv @ Z_K
        loss = 0.5 * (float(np.sum(XXt * XXt)) - 2.0 * float(np.sum(XZ * XZ)) + zz2)
        G_X3 = (2.0 * (XXt @ Xv - XZ @ Z_K.T)).reshape(R, C, M_PAIRS)
        g_w = np.matmul(Phi, G_X3.transpose(0, 2, 1))
        if lam_reg > 0.0:
            aw = np.sqrt(w_cur * w_cur + 1e-6)
            s1 = np.sum(aw, axis=1, keepdims=True)
            loss += lam_reg * 0.25 * float(np.sum(s1 * s1))
            g_w = g_w + lam_reg * 0.5 * s1 * (w_cur / aw)
        if mask3 is not None:
            g_w = np.where(mask3, g_w, 0.0)
        return loss, g_w.ravel()

    res = scipy.optimize.minimize(fun, w0.ravel(), method="L-BFGS-B", jac=True, options={"maxiter": maxiter, "maxcor": 15, "ftol": 1e-13})
    w_fin = res.x.reshape(R, B, C).copy()
    if mask3 is not None:
        w_fin[~active_mask] = 0.0
    return w_fin, exact_err2_from_U(Un, w_fin, ctx)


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


def optimize_W_convex(X_dec: np.ndarray, w: np.ndarray, W_init: np.ndarray, ctx: dict[str, Any], maxiter: int = 80) -> np.ndarray:
    R, B, C = w.shape
    X_flat = X_dec.reshape(R * C, N * N)
    s_rc = np.sum(w, axis=1).ravel()
    a_rc = np.sum(np.abs(w), axis=1).ravel()
    h1_base, C0_gap = ctx["h1_base"], ctx["C0_gap"]

    def obj(Wv: np.ndarray):
        h1_p = h1_base - (Wv @ X_flat).reshape(N, N)
        h1_p = 0.5 * (h1_p + h1_p.T)
        ev, V = np.linalg.eigh(h1_p)
        abs_ev = np.sqrt(ev * ev + 1e-8); sgn_ev = ev / abs_ev
        lam1, tr1 = float(np.sum(abs_ev)), float(np.sum(ev))
        u = Wv + s_rc; abs_u = np.sqrt(u * u + 1e-8); term = abs_u + a_rc
        lam2 = 0.25 * float(np.sum(term * term))
        Lam = lam1 + lam2
        egap = float(C0_gap + (lam1 - tr1) + 0.5 * np.sum(Wv * Wv))
        leff = math.sqrt(max(1e-6, egap * (2.0 * Lam - egap)))
        pen, dL, dG = 0.0, 0.0, 0.0
        if Lam < 49.30:
            d = 49.30 - Lam; pen += 300.0 * d * d; dL -= 600.0 * d
        if egap < 3.925:
            d = 3.925 - egap; pen += 8000.0 * d * d; dG -= 16000.0 * d
        if egap > 20.0:
            d = egap - 20.0; pen += 100.0 * d * d; dG += 200.0 * d
        cL, cG = (egap / leff) + dL, ((Lam - egap) / leff) + dG
        G_h1 = (V * (cL * sgn_ev + cG * (sgn_ev - 1.0))[None, :]) @ V.T
        grad = -(X_flat @ G_h1.ravel()) + cL * (0.5 * term * (u / abs_u)) + cG * Wv
        return float(leff + pen), grad

    res = scipy.optimize.minimize(obj, W_init.ravel(), method="L-BFGS-B", jac=True, options={"maxiter": maxiter})
    return res.x.reshape(R, C)


def solve_one_body_fast(
    X_dec: np.ndarray, W_init: np.ndarray, words1_init: np.ndarray, ctx: dict[str, Any], tree_edges: np.ndarray, brot: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """Quickly re-align 1-body words (Gauge-A [0, 2^(brot-1)-1]) + tiny Tikhonov W-align if needed."""
    R, C, _, _ = X_dec.shape
    scale = 1 << (brot - 1)
    max_w = scale - 1
    p_arr, c_arr = tree_edges[:, 0].astype(np.int64), tree_edges[:, 1].astype(np.int64)
    W_cur = W_init.copy()
    words1 = words1_init.copy()
    u1 = reconstruct_u_vectors(words1 / float(scale), tree_edges)
    err1 = h1_thc_reconstruction_error(u1, ctx["ref"]["h1_thc"], ctx["S"], ctx["beta_1"], ETA, W_cur, X_dec)
    if err1 <= 0.0190:
        return words1, W_cur, err1

    # Run 2 sweeps of Gauge-A Joint-CD + Tikhonov W-align
    X_pk = (X_dec[:, :, TRIL_ROWS, TRIL_COLS] * VOIGT_SCALE[None, None, :]).reshape(R * C, M_PAIRS)
    Ux, Sx, Vtx = np.linalg.svd(X_pk, full_matrices=False)
    keep = Sx > 1e-5; Ux, Sx, Vtx = Ux[:, keep], Sx[keep], Vtx[keep, :]
    d_arr = np.array([-2, -1, 0, 1, 2], dtype=np.int64)

    def _cd(h1p: np.ndarray, w_in: np.ndarray, sweeps: int) -> tuple[np.ndarray, np.ndarray]:
        ev1, V1 = np.linalg.eigh(h1p)
        ws = w_in.copy()
        uc = reconstruct_u_vectors(ws / float(scale), tree_edges)
        Rm = np.einsum("j,jp,jq->pq", ev1, uc, uc) - h1p
        for _ in range(sweeps):
            for j in np.argsort(-np.abs(ev1)):
                lj = float(ev1[j])
                if abs(lj) < 0.004:
                    continue
                Rwo = Rm - lj * np.outer(uc[j], uc[j])
                wr = ws[j].copy(); vp = np.zeros(N); vp[0] = 1.0
                for idx in range(N - 1):
                    cw = int(wr[idx])
                    cand = np.clip(cw + d_arr, 0, max_w)
                    wb = np.tile(wr, (len(d_arr), 1)); wb[:, idx] = cand
                    vv = np.tile(vp, (len(d_arr), 1))
                    for k in range(idx, N - 1):
                        p, c = p_arr[k], c_arr[k]
                        vpk, vck = vv[:, p].copy(), vv[:, c].copy()
                        th = math.pi * (wb[:, k] / float(scale)); cs, sn = np.cos(th), np.sin(th)
                        vv[:, p], vv[:, c] = cs * vpk - sn * vck, sn * vpk + cs * vck
                    wr[idx] = cand[int(np.argmin(lj * np.sum((vv @ Rwo) * vv, axis=1)))]
                    p, c = p_arr[idx], c_arr[idx]
                    th = math.pi * (wr[idx] / float(scale)); cs, sn = math.cos(th), math.sin(th)
                    v0, v1_ = vp[p], vp[c]
                    vp[p], vp[c] = cs * v0 - sn * v1_, sn * v0 + cs * v1_
                ws[j], uc[j] = wr, vp
                Rm = Rwo + lj * np.outer(vp, vp)
        return ws, uc

    h1p = build_h1_prime(ctx["ref"]["h1_thc"], ctx["S"], ctx["beta_1"], ETA, W_cur, X_dec)
    words1, u1 = _cd(h1p, words1, 3)
    err1 = h1_thc_reconstruction_error(u1, ctx["ref"]["h1_thc"], ctx["S"], ctx["beta_1"], ETA, W_cur, X_dec)
    for _ in range(4):
        if err1 <= 0.0190:
            break
        ev_c, V_c = np.linalg.eigh(h1p)
        ri, ci = linear_sum_assignment(-np.abs(u1 @ V_c))
        mev = np.empty_like(ev_c); mev[ri] = ev_c[ci]
        R_mat = np.einsum("j,jp,jq->pq", mev, u1, u1) - h1p
        R_pk = R_mat[TRIL_ROWS, TRIL_COLS] * VOIGT_SCALE
        W_cur = W_cur - (Ux @ ((Sx / (Sx * Sx + 2e-3)) * (Vtx @ R_pk))).reshape(R, C)
        h1p = build_h1_prime(ctx["ref"]["h1_thc"], ctx["S"], ctx["beta_1"], ETA, W_cur, X_dec)
        words1, u1 = _cd(h1p, words1, 2)
        err1 = h1_thc_reconstruction_error(u1, ctx["ref"]["h1_thc"], ctx["S"], ctx["beta_1"], ETA, W_cur, X_dec)
    return words1, W_cur, err1


def pack_active_rows_front(U: np.ndarray, w: np.ndarray, words2: np.ndarray, dc2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Within each rho, put ALL active rows contiguously first and ALL zero-weight rows contiguously at the end!
    This maximizes all-DC x-blocks in SelectCopy QROAM and Pruned Unary!
    """
    R, B, C = w.shape
    w2 = words2.reshape(R, B, N - 1)
    d2 = dc2.reshape(R, B, N - 1)
    U_o, w_o, w2_o, d2_o = np.empty_like(U), np.empty_like(w), np.empty_like(w2), np.empty_like(d2)
    for r in range(R):
        zw = np.all(np.abs(w[r]) < 1e-13, axis=1)
        # Put active rows first (sorted by weight magnitude descending), zero-weight rows at the end!
        act_idx = np.flatnonzero(~zw)
        z_idx = np.flatnonzero(zw)
        perm = np.concatenate([act_idx, z_idx])
        U_o[r], w_o[r], w2_o[r], d2_o[r] = U[r, perm], w[r, perm], w2[r, perm], d2[r, perm]
        d2_o[r, len(act_idx) :, :] = True
    return U_o, w_o, w2_o.reshape(R * B, N - 1), d2_o.reshape(R * B, N - 1)


def detect_exact_dc(words: np.ndarray, tree_edges: np.ndarray, brot: int) -> np.ndarray:
    A = words.shape[0]; scale = float(1 << (brot - 1))
    v = np.zeros((A, N), dtype=np.float64); v[:, 0] = 1.0
    dc = np.zeros((A, N - 1), dtype=bool)
    for t in range(N - 1):
        p, c = int(tree_edges[t, 0]), int(tree_edges[t, 1])
        vp, vc = v[:, p].copy(), v[:, c].copy()
        dc[:, t] = (vp == 0.0) & (vc == 0.0)
        th = math.pi * (words[:, t] / scale); ct, st = np.cos(th), np.sin(th)
        v[:, p], v[:, c] = ct * vp - st * vc, st * vp + ct * vc
    return dc


def compress_zip_candidates(base: dict[str, Any], ctx: dict[str, Any]) -> list[dict[str, Any]]:
    """Generate both the unmodified base AND Global-w-refit + B/C/zero-row pruned champions!"""
    src, brot = base["source"], base["brot"]
    R0, B0, C0 = base["w"].shape
    te = base["tree_edges"]
    aw0 = base["angle_words"]
    U_dec0 = reconstruct_u_vectors(aw0[N:] / float(1 << (brot - 1)), te).reshape(R0, B0, N)
    dc0 = detect_exact_dc(aw0, te, brot)
    dc0[N:][np.all(np.abs(base["w"]) < 1e-13, axis=2).ravel()] = True

    cands = []
    # Candidate 0: Exact unmodified tensor from zip (with active rows packed front!)
    Up0, wp0, w2p0, d2p0 = pack_active_rows_front(U_dec0, base["w"], aw0[N:], dc0[N:])
    aw_p0 = np.vstack([aw0[:N], w2p0]); dc_p0 = np.vstack([dc0[:N], d2p0])
    m0 = evaluate_dfthc_angle_words(aw_p0, wp0, base["W"], ctx["S"], ctx["beta_1"], ctx["ref"], brot=brot, tree_edges=te, energy_upper=UPPER_ENERGY)
    print(f"\n[{src}] Unmodified exact check: R={R0}, B={B0}, C={C0}, brot={brot} | "
          f"e1={m0['error_1']*1e3:.2f} e2={m0['error_2']*1e3:.2f} mHa | Lam={m0['Lambda']:.2f} gap={m0['E_gap']:.4f} leff={m0['lambda_eff']:.3f}", flush=True)
    cands.append({
        "name": f"{src}_orig", "R": R0, "B": B0, "C": C0, "brot": brot,
        "U": Up0, "w": wp0, "W": base["W"].copy(), "tree_edges": te,
        "words_all": aw_p0, "dc_all": dc_p0, "metrics": m0,
    })

    # Step A: Global Cyclic-Trace w-only refit on ALL active rows of U_dec0!
    t1 = time.time()
    act0 = ~np.all(np.abs(base["w"]) < 1e-13, axis=2)
    w_ref, e2_ref = global_w_only_lbfgs(U_dec0, base["w"], ctx, active_mask=act0, maxiter=100, lam_reg=5e-7)
    print(f"[{src}] Global w-only L-BFGS-B ({time.time()-t1:.1f}s): err2 {m0['error_2']*1e3:.2f} -> {e2_ref*1e3:.2f} mHa!", flush=True)
    if e2_ref >= 0.0195:
        return cands

    # Define aggressive B/C compression targets respecting k2=4 cliff!
    # For brot=8: MUST keep B >= 129 (b2=19) so k2=4 stays locked! Shrink C and prune active rows to w=0!
    # For brot=7: k2=4 stays locked ALL THE WAY DOWN TO B=33!! Shrink BOTH B and C!
    if brot == 8:
        targets = [
            ("b129_c24_p35", 129, 24, 0.35),
            ("b129_c22_p25", 129, 22, 0.25),
            ("b129_c26_p45", 129, 26, 0.45),
            ("b129_c20_p20", 129, 20, 0.20),
        ]
    else:
        targets = [
            ("b111_c24", 111, 24, 0.15),
            ("b95_c24",   95, 24, 0.10),
            ("b79_c24",   79, 24, 0.05),
            ("b64_c24",   64, 24, 0.00),
            ("b111_c20", 111, 20, 0.10),
            ("b95_c20",   95, 20, 0.05),
        ]

    # Pre-SVD each rho of w_ref for clean C truncation
    X_ref = reconstruct_x(U_dec0, w_ref)
    X_ref = 0.5 * (X_ref + np.swapaxes(X_ref, -1, -2))
    X_ref_pk = X_ref[:, :, TRIL_ROWS, TRIL_COLS] * VOIGT_SCALE[None, None, :]
    w_svd = np.zeros_like(w_ref); W_svd = np.zeros_like(base["W"])
    for r in range(R0):
        us, _, _ = np.linalg.svd(X_ref_pk[r], full_matrices=False)
        w_svd[r] = w_ref[r] @ us
        W_svd[r] = base["W"][r] @ us

    for tag, B_t, C_t, extra_zero_frac in targets:
        # Select top B_t vectors per rho by L2 norm of w_svd[:, :C_t]
        U_t = np.zeros((R0, B_t, N), dtype=np.float64)
        w_t = np.zeros((R0, B_t, C_t), dtype=np.float64)
        w2_t = np.zeros((R0, B_t, N - 1), dtype=np.int64)
        W_t = W_svd[:, :C_t].copy()
        w2_0 = aw0[N:].reshape(R0, B0, N - 1)
        for r in range(R0):
            norms_b = np.linalg.norm(w_svd[r, :, :C_t], axis=1)
            # Keep top B_t (if B_t > B0 not possible here since B_t <= B0)
            keep = np.argsort(-norms_b)[:B_t]
            U_t[r] = U_dec0[r, keep]
            w_t[r] = w_svd[r, keep, :C_t]
            w2_t[r] = w2_0[r, keep]

        # Optionally zero out the weakest extra_zero_frac of currently active rows globally!
        act_t = ~np.all(np.abs(w_t) < 1e-13, axis=2)
        if extra_zero_frac > 0.0:
            row_imp = np.linalg.norm(w_t, axis=2)
            act_vals = row_imp[act_t]
            if len(act_vals) > 0:
                thr = float(np.percentile(act_vals, extra_zero_frac * 100.0))
                act_t = act_t & (row_imp >= thr)

        # Global Cyclic-Trace w-only refit on surviving (U_t, act_t)!
        w_opt, e2_t = global_w_only_lbfgs(U_t, w_t, ctx, active_mask=act_t, maxiter=110, lam_reg=5e-7)
        if e2_t > 0.0195 and extra_zero_frac == 0.0:
            w_opt, e2_t = global_w_only_lbfgs(U_t, w_opt, ctx, active_mask=act_t, maxiter=100, lam_reg=1e-9)
        n_act_rows = int(act_t.sum())
        h = heuristic_costs(N, R0, B_t, C_t, brot)
        print(f"  [{src}_{tag:12s}] ({R0},{B_t:3d},{C_t:2d}) act_2b={n_act_rows:4d}/{R0*B_t:4d} "
              f"err2={e2_t*1e3:6.2f} mHa | heurT={h['toffoli']:5d} Q_ht={h['temporary_qubits']:3d}", flush=True)
        if e2_t > 0.0196:
            continue

        # Optimize Q & W + re-align 1-body words cleanly!
        w_opt, W_opt = optimize_orthogonal_Q(w_opt, W_t, sweeps=2)
        X_dec = reconstruct_x(U_t, w_opt)
        X_dec = np.tril(X_dec) + np.swapaxes(np.tril(X_dec, k=-1), -1, -2)
        W_opt = optimize_W_convex(X_dec, w_opt, W_opt, ctx, maxiter=80)
        w_opt, W_opt = optimize_orthogonal_Q(w_opt, W_opt, sweeps=2)
        X_dec = reconstruct_x(U_t, w_opt)
        X_dec = np.tril(X_dec) + np.swapaxes(np.tril(X_dec, k=-1), -1, -2)
        w1_opt, W_opt, e1_opt = solve_one_body_fast(X_dec, W_opt, aw0[:N], ctx, te, brot)
        if e1_opt > 0.0196:
            print(f"    -> rejected on error_1={e1_opt*1e3:.2f} mHa", flush=True)
            continue

        dc2_t = detect_exact_dc(w2_t.reshape(R0 * B_t, N - 1), te, brot)
        dc2_t[~act_t.ravel()] = True
        Up, wp, w2p, d2p = pack_active_rows_front(U_t, w_opt, w2_t.reshape(R0 * B_t, N - 1), dc2_t)
        dc1_t = detect_exact_dc(w1_opt, te, brot)
        aw_all = np.vstack([w1_opt, w2p]); dc_all = np.vstack([dc1_t, d2p])
        m_fin = evaluate_dfthc_angle_words(aw_all, wp, W_opt, ctx["S"], ctx["beta_1"], ctx["ref"], brot=brot, tree_edges=te, energy_upper=UPPER_ENERGY)
        if (
            m_fin["error_1"] <= 0.0197 and m_fin["error_2"] <= 0.0197
            and m_fin["gap_in_domain"] and m_fin["Lambda"] > LAMBDA_FLOOR + 0.02 and m_fin["E_gap"] > E_GAP_FLOOR + 0.002
        ):
            print(f"    -> CERTIFIED FEASIBLE! e1={m_fin['error_1']*1e3:.2f} e2={m_fin['error_2']*1e3:.2f} "
                  f"Lam={m_fin['Lambda']:.2f} gap={m_fin['E_gap']:.4f} leff={m_fin['lambda_eff']:.3f}", flush=True)
            cands.append({
                "name": f"{src}_{tag}", "R": R0, "B": B_t, "C": C_t, "brot": brot,
                "U": Up, "w": wp, "W": W_opt, "tree_edges": te,
                "words_all": aw_all, "dc_all": dc_all, "metrics": m_fin,
            })
    return cands


# =============================================================================
# STEP 2: NO-T0 Clean SelectCopy QROAM (lam=2,4,8) + Residual Multi-lam Split + Bilinear MBU!
# =============================================================================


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
    C_coord = np.zeros((R_rows, d), dtype=np.uint8); Hw = H.copy()
    for j, (b_row, p) in enumerate(zip(basis, pivots)):
        hit = Hw[:, p] == 1
        if np.any(hit):
            C_coord[hit, j] = 1; Hw[hit] ^= b_row[None, :]
    return C_coord, B_mat


def _emit_pruned_unary_kmx(
    lines: list[str], next_b: int, ctrl_bits: list[int], tgt_ids: list[int],
    table: np.ndarray, anc_ids: list[int], hmr_fmt: str
) -> tuple[int, int]:
    """Emit Pruned Unary QROM over len(ctrl_bits) bits (little-endian ctrl_bits[0]=LSB .. ctrl_bits[-1]=MSB)
    for table (L_valid, M_tgt). Returns (toff, next_b)."""
    n_c = len(ctrl_bits)
    L_val = table.shape[0]
    toff = 0

    def _del_and(qa: int, qb: int, qt: int) -> None:
        nonlocal next_b
        bid = next_b; next_b += 1
        lines.append(hmr_fmt.format(q=qt, b=bid)); lines.append(f"CZ q{qa} q{qb} if b{bid}")

    if n_c == 0:
        if L_val > 0:
            for m in np.flatnonzero(table[0]):
                lines.append(f"X q{tgt_ids[int(m)]}")
        return 0, next_b

    bits_msb = list(reversed(ctrl_bits))  # bits_msb[0] = MSB

    def _node(ctrl_id: int, level: int, lo: int, hi: int) -> None:
        nonlocal toff
        if lo >= L_val:
            return
        eff_hi = min(hi, L_val)
        if eff_hi - lo == 1 or np.all(table[lo:eff_hi] == table[lo : lo + 1]):
            for m in np.flatnonzero(table[lo]):
                lines.append(f"CX q{ctrl_id} q{tgt_ids[int(m)]}")
            return
        mid = (lo + hi) // 2
        if L_val <= mid:
            _node(ctrl_id, level + 1, lo, mid); return
        lnz, rnz = bool(np.any(table[lo:mid])), bool(np.any(table[mid:eff_hi]))
        if not lnz and not rnz:
            return
        bq = bits_msb[level]; qa = anc_ids[level - 1]
        if lnz and not rnz:
            lines.append(f"X q{bq}"); lines.append(f"CCX q{ctrl_id} q{bq} q{qa}"); toff += 1; lines.append(f"X q{bq}")
            _node(qa, level + 1, lo, mid)
            lines.append(f"X q{bq}"); _del_and(ctrl_id, bq, qa); lines.append(f"X q{bq}")
        elif rnz and not lnz:
            lines.append(f"CCX q{ctrl_id} q{bq} q{qa}"); toff += 1
            _node(qa, level + 1, mid, hi)
            _del_and(ctrl_id, bq, qa)
        else:
            lines.append(f"X q{bq}"); lines.append(f"CCX q{ctrl_id} q{bq} q{qa}"); toff += 1; lines.append(f"X q{bq}")
            _node(qa, level + 1, lo, mid)
            lines.append(f"CX q{ctrl_id} q{qa}")
            _node(qa, level + 1, mid, hi)
            _del_and(ctrl_id, bq, qa)

    half = 1 << (n_c - 1)
    if np.any(table[: min(half, L_val)]):
        lines.append(f"X q{bits_msb[0]}"); _node(bits_msb[0], 1, 0, half); lines.append(f"X q{bits_msb[0]}")
    if half < L_val and np.any(table[half:L_val]):
        _node(bits_msb[0], 1, half, 2 * half)
    return toff, next_b


def _emit_bilinear_phase_fixup_kmx(
    lines: list[str], next_b: int, x_ids: list[int], work_ids: list[int],
    b_ids: list[int], T_bits: np.ndarray, hmr_fmt: str
) -> tuple[int, int]:
    """Exact Bilinear In-Place One-Hot HMR+CZ Phase Fixup on x_ids (n_1 bits) for T_bits (L_1, D).
    Uses ~2*sqrt(L_1) Toffolis total for ALL D measurement bits!"""
    n_1 = len(x_ids)
    L_1, D = T_bits.shape
    if D == 0 or not np.any(T_bits):
        return 0, next_b
    W = len(work_ids)
    # Pick optimal r (mu = 2^r) minimizing (mu - 2) + (L_1 / mu - 2) subject to mu + max(0, n_1 - r - 1) <= W!
    best_r, best_cost = 1, 10 ** 9
    for r in range(1, min(n_1, 8) + 1):
        mu = 1 << r
        n_H = n_1 - r
        if mu + max(0, n_H - 1) > W:
            continue
        L_H = math.ceil(L_1 / mu)
        cost = (mu - 2) + max(0, L_H - 2)
        if cost < best_cost:
            best_cost, best_r = cost, r
    r = best_r; mu = 1 << r; n_H = n_1 - r; L_H = math.ceil(L_1 / mu)
    c_ids = work_ids[:mu]
    u_anc = work_ids[mu : mu + max(0, n_H - 1)]
    xL_ids = x_ids[:r]
    xH_ids = x_ids[r:]
    toff = 0

    def _del_and(qa: int, qb: int, qt: int) -> None:
        nonlocal next_b
        bid = next_b; next_b += 1
        lines.append(hmr_fmt.format(q=qt, b=bid)); lines.append(f"CZ q{qa} q{qb} if b{bid}")

    # 1. In-place exact one-hot generator c[0..mu-1] for x_L (mu - 2 Toffolis!)
    lines.append(f"X q{c_ids[0]}")
    lines.append(f"CX q{xL_ids[0]} q{c_ids[1]}")
    lines.append(f"CX q{xL_ids[0]} q{c_ids[0]}")
    for s in range(1, r):
        stride = 1 << s; q = xL_ids[s]
        for i in range(stride):
            lines.append(f"CCX q{c_ids[i]} q{q} q{c_ids[i + stride]}"); toff += 1
            lines.append(f"CX q{c_ids[i + stride]} q{c_ids[i]}")

    # 2. Pruned unary over x_H emitting CZ(ctrl_H, c[v]) if b_u!
    # Reshape T_bits (padded to L_H * mu) to detect nonzero x_H blocks
    T_pad = np.zeros((L_H * mu, D), dtype=np.uint8)
    T_pad[:L_1] = T_bits
    T_blk = T_pad.reshape(L_H, mu, D)
    blk_nz = np.any(T_blk, axis=(1, 2))

    def _emit_cz_leaf(ctrl_id: int | None, xh: int) -> None:
        if not blk_nz[xh]:
            return
        for v in range(mu):
            us = np.flatnonzero(T_blk[xh, v])
            if len(us) == 0:
                continue
            cv = c_ids[v]
            if ctrl_id is None:
                for u in us:
                    lines.append(f"Z q{cv} if b{b_ids[int(u)]}")
            else:
                for u in us:
                    lines.append(f"CZ q{ctrl_id} q{cv} if b{b_ids[int(u)]}")

    if n_H == 0:
        _emit_cz_leaf(None, 0)
    else:
        bits_msb = list(reversed(xH_ids))

        def _h_node(ctrl_id: int, level: int, lo: int, hi: int) -> None:
            nonlocal toff
            if lo >= L_H:
                return
            eff_hi = min(hi, L_H)
            if not np.any(blk_nz[lo:eff_hi]):
                return
            if eff_hi - lo == 1:
                _emit_cz_leaf(ctrl_id, lo); return
            mid = (lo + hi) // 2
            if L_H <= mid:
                _h_node(ctrl_id, level + 1, lo, mid); return
            lnz, rnz = bool(np.any(blk_nz[lo:mid])), bool(np.any(blk_nz[mid:eff_hi]))
            bq = bits_msb[level]; qa = u_anc[level - 1]
            if lnz and not rnz:
                lines.append(f"X q{bq}"); lines.append(f"CCX q{ctrl_id} q{bq} q{qa}"); toff += 1; lines.append(f"X q{bq}")
                _h_node(qa, level + 1, lo, mid)
                lines.append(f"X q{bq}"); _del_and(ctrl_id, bq, qa); lines.append(f"X q{bq}")
            elif rnz and not lnz:
                lines.append(f"CCX q{ctrl_id} q{bq} q{qa}"); toff += 1
                _h_node(qa, level + 1, mid, hi)
                _del_and(ctrl_id, bq, qa)
            else:
                lines.append(f"X q{bq}"); lines.append(f"CCX q{ctrl_id} q{bq} q{qa}"); toff += 1; lines.append(f"X q{bq}")
                _h_node(qa, level + 1, lo, mid)
                lines.append(f"CX q{ctrl_id} q{qa}")
                _h_node(qa, level + 1, mid, hi)
                _del_and(ctrl_id, bq, qa)

        half_h = 1 << (n_H - 1)
        if np.any(blk_nz[: min(half_h, L_H)]):
            lines.append(f"X q{bits_msb[0]}"); _h_node(bits_msb[0], 1, 0, half_h); lines.append(f"X q{bits_msb[0]}")
        if half_h < L_H and np.any(blk_nz[half_h:L_H]):
            _h_node(bits_msb[0], 1, half_h, 2 * half_h)

    # 3. Uncompute one-hot c[0..mu-1] in exact reverse order (0 Toffolis!)
    for s in range(r - 1, 0, -1):
        stride = 1 << s; q = xL_ids[s]
        for i in range(stride - 1, -1, -1):
            lines.append(f"CX q{c_ids[i + stride]} q{c_ids[i]}")
            _del_and(c_ids[i], q, c_ids[i + stride])
    lines.append(f"CX q{xL_ids[0]} q{c_ids[0]}")
    lines.append(f"CX q{xL_ids[0]} q{c_ids[1]}")
    lines.append(f"X q{c_ids[0]}")
    return toff, next_b


def _emit_selectcopy_chunk_kmx(
    lines: list[str], next_b: int, sel_ids: list[int], tgt_sub_ids: list[int], work_ids: list[int],
    V_sub: np.ndarray, C_sub: np.ndarray, A: int, n: int, k: int, hmr_fmt: str
) -> tuple[np.ndarray, int, int]:
    """Emit ONE chunk of NO-T0 Clean SelectCopy QROAM (lam = 2^k) + Bilinear HMR+CZ Phase Fixup!
    Splits bottom k bits y = sel[0..k-1] and top n_1 = n - k bits x = sel[k..n-1].
    Returns (F_realized_sub (A, M_sub), toff, next_b).
    """
    lam = 1 << k; n_1 = n - k; M_sub = V_sub.shape[1]
    L_1 = math.ceil(A / lam)
    # Pad V_sub, C_sub to L_1 * lam
    V_pad = np.zeros((L_1 * lam, M_sub), dtype=np.uint8); V_pad[:A] = V_sub[:A]
    C_pad = np.zeros((L_1 * lam, M_sub), dtype=np.uint8); C_pad[:A] = C_sub[:A]
    V3 = V_pad.reshape(L_1, lam, M_sub)
    C3 = C_pad.reshape(L_1, lam, M_sub)

    # Optimal bit-level don't-care block collapse!
    # If all cared y in block x have identical value, D0 gets that value and ALL T_diff[x, :, m] = 0!
    has1 = np.any((V3 == 1) & (C3 == 1), axis=1)  # (L_1, M_sub)
    has0 = np.any((V3 == 0) & (C3 == 1), axis=1)
    const_ok = ~(has1 & has0)  # True where 1 single value fits ALL y in block x!
    D0 = np.where(const_ok, has1.astype(np.uint8), np.where(C3[:, 0, :].astype(bool), V3[:, 0, :], 0))
    T_diff = np.zeros((L_1, lam - 1, M_sub), dtype=np.uint8)
    for j in range(1, lam):
        need = (~const_ok) & C3[:, j, :].astype(bool)
        T_diff[:, j - 1, :] = np.where(need, V3[:, j, :] ^ D0, 0)

    # GF(2) factorize each T_diff[:, j-1, :] for compact ancilla count!
    C_list, B_list = [], []
    for j in range(lam - 1):
        cc, bm = gf2_factorize(T_diff[:, j, :])
        C_list.append(cc); B_list.append(bm)
    d_list = [bm.shape[0] for bm in B_list]
    d_tot = sum(d_list)
    W = len(work_ids)
    assert d_tot + max(0, n_1 - 1) <= W and d_tot + max(0, k - 1) <= W, f"SelectCopy chunk exceeds workspace {W}"

    T_all_bits = np.hstack(C_list) if d_tot > 0 else np.zeros((L_1, 0), dtype=np.uint8)
    load_mat = np.hstack([D0, T_all_bits])  # (L_1, M_sub + d_tot)
    T_q_ids = work_ids[:d_tot]
    u_anc_ids = work_ids[d_tot : d_tot + max(0, n_1 - 1)]
    x_ids = sel_ids[k:]
    y_ids = sel_ids[:k]

    # Step 1: Pruned Unary Load over x in [0, L_1) directly into tgt_sub_ids + T_q_ids!
    toff, next_b = _emit_pruned_unary_kmx(lines, next_b, x_ids, tgt_sub_ids + T_q_ids, load_mat, u_anc_ids, hmr_fmt)

    # Step 2: One-Hot y decode (y = 1..lam-1) + CNOT-conjugated CCX fanout (d_tot Toffolis!)
    def _del_and(qa: int, qb: int, qt: int) -> None:
        nonlocal next_b
        bid = next_b; next_b += 1
        lines.append(hmr_fmt.format(q=qt, b=bid)); lines.append(f"CZ q{qa} q{qb} if b{bid}")

    slices: list[tuple[list[int], np.ndarray]] = []
    off = 0
    for bm in B_list:
        ds = bm.shape[0]
        slices.append((T_q_ids[off : off + ds], bm)); off += ds

    def _fanout(ctrl_id: int, j_idx: int) -> None:
        nonlocal toff
        c_qs, bm = slices[j_idx]
        for i in range(bm.shape[0]):
            tgts = [int(m) for m in np.flatnonzero(bm[i])]; piv = tgts[0]
            for m in tgts[1:]:
                lines.append(f"CX q{tgt_sub_ids[piv]} q{tgt_sub_ids[m]}")
            lines.append(f"CCX q{ctrl_id} q{c_qs[i]} q{tgt_sub_ids[piv]}"); toff += 1
            for m in tgts[1:]:
                lines.append(f"CX q{tgt_sub_ids[piv]} q{tgt_sub_ids[m]}")

    if d_tot > 0:
        if k == 1:
            _fanout(y_ids[0], 0)
        elif k == 2:
            y0, y1 = y_ids[0], y_ids[1]; tmp = work_ids[d_tot]
            if d_list[0] > 0 or d_list[2] > 0:  # j=1 (01: y0 & ~y1) and j=3 (11: y0 & y1)
                lines.append(f"X q{y1}"); lines.append(f"CCX q{y0} q{y1} q{tmp}"); toff += 1; lines.append(f"X q{y1}")
                if d_list[0] > 0:
                    _fanout(tmp, 0)
                lines.append(f"CX q{y0} q{tmp}")
                if d_list[2] > 0:
                    _fanout(tmp, 2)
                _del_and(y0, y1, tmp)
            if d_list[1] > 0:  # j=2 (10: ~y0 & y1)
                lines.append(f"X q{y0}"); lines.append(f"CCX q{y0} q{y1} q{tmp}"); toff += 1; lines.append(f"X q{y0}")
                _fanout(tmp, 1)
                lines.append(f"X q{y0}"); _del_and(y0, y1, tmp); lines.append(f"X q{y0}")
        else:
            # General k >= 3 unary over y = 1 .. lam - 1 using work_ids[d_tot : d_tot + k - 1]!
            y_anc = work_ids[d_tot : d_tot + k - 1]
            y_msb = list(reversed(y_ids))

            def _y_node(ctrl_id: int, lvl: int, lo: int, hi: int) -> None:
                nonlocal toff
                if hi <= 1:
                    return
                if hi - lo == 1:
                    if lo >= 1 and d_list[lo - 1] > 0:
                        _fanout(ctrl_id, lo - 1)
                    return
                mid = (lo + hi) // 2
                lnz = any(d_list[j - 1] > 0 for j in range(max(1, lo), mid))
                rnz = any(d_list[j - 1] > 0 for j in range(max(1, mid), hi))
                if not lnz and not rnz:
                    return
                bq = y_msb[lvl]; qa = y_anc[lvl - 1]
                if lnz and not rnz:
                    lines.append(f"X q{bq}"); lines.append(f"CCX q{ctrl_id} q{bq} q{qa}"); toff += 1; lines.append(f"X q{bq}")
                    _y_node(qa, lvl + 1, lo, mid)
                    lines.append(f"X q{bq}"); _del_and(ctrl_id, bq, qa); lines.append(f"X q{bq}")
                elif rnz and not lnz:
                    lines.append(f"CCX q{ctrl_id} q{bq} q{qa}"); toff += 1
                    _y_node(qa, lvl + 1, mid, hi); _del_and(ctrl_id, bq, qa)
                else:
                    lines.append(f"X q{bq}"); lines.append(f"CCX q{ctrl_id} q{bq} q{qa}"); toff += 1; lines.append(f"X q{bq}")
                    _y_node(qa, lvl + 1, lo, mid); lines.append(f"CX q{ctrl_id} q{qa}")
                    _y_node(qa, lvl + 1, mid, hi); _del_and(ctrl_id, bq, qa)

            half_y = 1 << (k - 1)
            if any(d_list[j - 1] > 0 for j in range(1, half_y)):
                lines.append(f"X q{y_msb[0]}"); _y_node(y_msb[0], 1, 0, half_y); lines.append(f"X q{y_msb[0]}")
            if any(d_list[j - 1] > 0 for j in range(half_y, lam)):
                _y_node(y_msb[0], 1, half_y, lam)

        # Step 3: HMR all T_q_ids + Bilinear One-Hot Phase Fixup on x_ids!
        b_ids = []
        for i in range(d_tot):
            b_ids.append(next_b)
            lines.append(hmr_fmt.format(q=T_q_ids[i], b=next_b))
            next_b += 1
        t_fix, next_b = _emit_bilinear_phase_fixup_kmx(lines, next_b, x_ids, work_ids, b_ids, T_all_bits, hmr_fmt)
        toff += t_fix

    # Realized truth table F_realized_sub (A, M_sub)
    F3 = np.empty((L_1, lam, M_sub), dtype=np.uint8)
    F3[:, 0, :] = D0
    for j in range(1, lam):
        F3[:, j, :] = D0 ^ T_diff[:, j - 1, :]
    return F3.reshape(L_1 * lam, M_sub)[:A], toff, next_b


def compile_selectcopy_multilam(
    V_full: np.ndarray, C_full: np.ndarray, A: int, n: int, J: int, brot: int, hmr_fmt: str
) -> list[tuple[str, km.Circuit, np.ndarray, int]]:
    """Build NO-T0 SelectCopy QROAM candidates across k in {1, 2, 3, 4} (including Residual-Bit Multi-lam Split!)."""
    M = J * brot
    max_work = QUBIT_CAP - n - M
    act_cols = [m for m in range(M) if np.any(V_full[:A, m] & C_full[:A, m])]
    if not act_cols:
        bt = km.CircuitBuilder(); bt.create_quantum_register(n, SELECTION_REGISTER)
        for j in range(J):
            bt.create_quantum_register(brot, word_register(j))
        return [("zero", bt.finish_circuit(), np.zeros_like(V_full), 0)]
    if max_work < n + 2:
        return []

    M_act = len(act_cols)
    results = []

    # Try clean single-chunk k in {1, 2, 3} AND residual-bit split (chunk A at k_main + chunk B at highest fitting k_res)!
    plans = []
    for k in (1, 2, 3):
        lam = 1 << k; n_1 = n - k
        if n_1 < 2:
            continue
        cap_bits = (max_work - max(n_1 - 1, k - 1)) // (lam - 1)
        if cap_bits >= M_act:
            plans.append((f"selcopy_l{lam}", [(act_cols, k)]))
        elif cap_bits >= max(8, M_act - 8):
            # Residual-bit multi-lambda split! E.g. 46 bits @ lam=2 + 3 bits @ lam=16!
            rem_cols = act_cols[cap_bits:]
            m_rem = len(rem_cols)
            best_kr = 1
            for kr in (4, 3, 2, 1):
                if ((1 << kr) - 1) * m_rem + max(n - kr - 1, kr - 1) <= max_work:
                    best_kr = kr
                    break
            plans.append((f"selcopy_l{lam}+l{1<<best_kr}", [(act_cols[:cap_bits], k), (rem_cols, best_kr)]))

    for pname, chunks in plans:
        bt = km.CircuitBuilder()
        sel = bt.create_quantum_register(n, SELECTION_REGISTER)
        words = [bt.create_quantum_register(brot, word_register(j)) for j in range(J)]
        work = list(bt.alloc_qubits(max_work))
        header = str(bt.finish_circuit()).rstrip()
        sel_ids = [q.id for q in sel]
        out_ids = [words[j][b].id for j in range(J) for b in range(brot)]
        work_ids = [q.id for q in work]

        lines: list[str] = []
        next_b = 0; t_tot = 0
        F_out = np.zeros_like(V_full)
        ok = True
        for cols_c, k_c in chunks:
            try:
                Fc, tc, next_b = _emit_selectcopy_chunk_kmx(
                    lines, next_b, sel_ids, [out_ids[m] for m in cols_c], work_ids,
                    V_full[:A, cols_c], C_full[:A, cols_c], A, n, k_c, hmr_fmt
                )
                F_out[:A, cols_c] = Fc
                t_tot += tc
            except Exception:
                ok = False
                break
        if ok:
            try:
                circ = km.Circuit("\n".join([header] + lines))
                results.append((pname, circ, F_out, t_tot))
            except Exception:
                pass
    return results


def compile_pruned_unary(V_full: np.ndarray, C_full: np.ndarray, A: int, n: int, J: int, brot: int, hmr_fmt: str):
    delta_bits = (V_full[:A] & C_full[:A]).copy()
    bt = km.CircuitBuilder(); sel = bt.create_quantum_register(n, SELECTION_REGISTER)
    words = [bt.create_quantum_register(brot, word_register(j)) for j in range(J)]
    anc = list(bt.alloc_qubits(max(0, n - 1))) if n > 1 else []
    header = str(bt.finish_circuit()).rstrip()
    lines: list[str] = []
    toff, _ = _emit_pruned_unary_kmx(
        lines, 0, [q.id for q in sel], [words[j][b].id for j in range(J) for b in range(brot)],
        delta_bits, [q.id for q in anc], hmr_fmt
    )
    F_out = np.zeros_like(V_full); F_out[:A] = delta_bits
    return "pruned_unary", km.Circuit("\n".join([header] + lines)), F_out, toff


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
    if np.any(sim.read_phase_flipped_across_shots()) or not np.array_equal(sim.read_across_shots(circ.register_data[SELECTION_REGISTER]), abits):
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


def compile_family(words_target: np.ndarray, dc_mask: np.ndarray, brot: int, J: int, hmr_fmt: str):
    A, n_ang = words_target.shape
    n = (A - 1).bit_length(); K = math.ceil(n_ang / J); M = J * brot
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
        V_k = target_bits[:, k, :] ^ current_batch
        C_k = care_flat[:, k, :]
        cands_k = [compile_pruned_unary(V_k, C_k, A, n, J, brot, hmr_fmt)]
        cands_k.extend(compile_selectcopy_multilam(V_k, C_k, A, n, J, brot, hmr_fmt))
        cands_k.sort(key=lambda x: (x[3], x[1].num_qubits))
        chosen = None
        for cname, circ, F_real, _ in cands_k:
            if verify_single_circuit_fast(circ, F_real, A, J, brot):
                chosen = (cname, circ, F_real, int(circ.operation_statistics().num_toffoli_like))
                break
        if chosen is None:
            raise RuntimeError(f"All compilers failed on k={k}!")
        cname, circ, F_real, t_act = chosen
        current_batch ^= F_real[:A]; realized_batches[:, k, :] = current_batch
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
    print("GRAND HYBRID: GLOBAL w-REFIT + B/C PRUNING + NO-T0 SELECTCOPY BILINEAR-MBU ON ASTRA ZIPS")
    print("=" * 88, flush=True)

    hmr_fmt = probe_hmr_fmt()
    ctx = load_ctx(K_z=700)

    all_cands = []
    for zname in ("lean7_dfthcsos.zip", "official_dfthcsos.zip"):
        zp = ASTRA_DIR / zname
        if zp.exists():
            base = load_zip_submission(zp)
            all_cands.extend(compress_zip_candidates(base, ctx))

    # Rank candidates by estimated total score (using active rows / best lam estimate)
    def _proj(c: dict[str, Any]) -> float:
        R, B, C, brot = c["R"], c["B"], c["C"], c["brot"]
        h = heuristic_costs(N, R, B, C, brot)
        act_rows = int((~np.all(c["dc_all"], axis=1)).sum())
        # Space-time Shannon estimate for NO-T0 SelectCopy
        est_ang_1p = (act_rows * 75 * (brot - 1)) / 92.0
        return float(c["metrics"]["lambda_eff"]) * (h["toffoli"] + 2.0 * est_ang_1p) * (h["persistent_qubits"] + 7 * brot + h["temporary_qubits"])

    all_cands.sort(key=_proj)
    print(f"\n[STEP 2] Compiling top {min(5, len(all_cands))} candidates across optimal J values...", flush=True)
    best_global = None

    for cand in all_cands[:5]:
        R, B, C, brot = cand["R"], cand["B"], cand["C"], cand["brot"]
        A = N + R * B; n_sel = (A - 1).bit_length()
        J_list = (4, 5, 7, 8, 14, 15) if brot == 7 else (3, 6, 7, 13)
        for J in J_list:
            if n_sel + J * brot + (n_sel - 1) > QUBIT_CAP:
                continue
            t_c = time.time()
            circs, real_words, cstats = compile_family(cand["words_all"], cand["dc_all"], brot, J, hmr_fmt)
            m_real = evaluate_dfthc_angle_words(
                real_words, cand["w"], cand["W"], ctx["S"], ctx["beta_1"], ctx["ref"],
                brot=brot, tree_edges=cand["tree_edges"], energy_upper=UPPER_ENERGY,
            )
            sc, t_tot, q_tot = exact_score_from_parts(
                float(m_real["lambda_eff"]), R, B, C, brot, J,
                cstats["total_toffoli_per_pass"], cstats["max_qubits"],
            )
            comps: dict[str, int] = {}
            for p in cstats["per_k"]:
                comps[p["compiler"]] = comps.get(p["compiler"], 0) + 1
            print(
                f"  [{cand['name']:28s}|J={J:2d}] ({time.time()-t_c:4.1f}s) T_ang_2p={2*cstats['total_toffoli_per_pass']:6d} "
                f"Q_ang={cstats['max_qubits']:3d} | T_tot={t_tot:6.0f} Q_tot={q_tot:3d} leff={m_real['lambda_eff']:.3f} | "
                f"score={sc:,.1f} ({BASELINE_SCORE/sc:5.3f}x!) {comps}",
                flush=True,
            )
            if best_global is None or sc < best_global["score"]:
                best_global = {
                    "score": sc, "cand": cand, "J": J,
                    "circuits": circs, "real_words": real_words, "cstats": cstats, "metrics": m_real,
                }

    # Package winning hybrid into submission dir + hybrid_astra_neon_dfthcsos.zip & certify via UNMODIFIED verify.py!
    sub_dir = WORK_DIR / "hybrid_astra_neon" / "dfthcsos"
    sub_dir.mkdir(parents=True, exist_ok=True)
    cw = best_global["cand"]
    H2_I = cw["W"] + np.sum(cw["w"], axis=1)
    np.savez(
        sub_dir / "submission.npz",
        U=cw["U"].astype(np.float64),
        W=cw["w"].astype(np.float64),
        H2_I=H2_I.astype(np.float64),
        H1_I=ctx["H1_I_fixed"],
        Hsym_lower=ctx["Hsym_lower_fixed"],
        tree_edges=cw["tree_edges"].astype(np.int64),
        angle_words=best_global["real_words"].astype(np.int64),
    )
    kmb_paths = write_kmx_family(best_global["circuits"], sub_dir, format="kmb", overwrite=True)

    zip_out = WORK_DIR / "hybrid_astra_neon_dfthcsos.zip"
    with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(sub_dir / "submission.npz", "dfthcsos/submission.npz")
        for kp in kmb_paths:
            zf.write(kp, f"dfthcsos/{kp.name}")
    print(f"\nPackaged {zip_out} ({zip_out.stat().st_size:,} bytes)", flush=True)

    print("\n" + "=" * 88)
    print(f"[FINAL ZERO-TRUST OFFICIAL VERIFY] verify({sub_dir}) ...")
    print("=" * 88, flush=True)
    hyb_verify = verify(sub_dir)
    speedup = BASELINE_SCORE / hyb_verify["score"]
    print(json.dumps(hyb_verify, indent=2), flush=True)
    print(f"\n>>> GOOGLE OFFICIAL BASELINE : {BASELINE_SCORE:,.2f}")
    print(f">>> GRAND HYBRID VERIFIED    : {hyb_verify['score']:,.2f}")
    print(f">>> EXACT VERIFIED SPEEDUP   : {speedup:.5f}x  (total runtime {time.time() - t0:.1f}s)", flush=True)

    res = {
        "benchmark": "dfthcsos_FeMoCo76o113e",
        "winner_config": {
            "name": cw["name"], "R": cw["R"], "B": cw["B"], "C": cw["C"],
            "brot": cw["brot"], "J": best_global["J"],
            "per_circuit_stats": best_global["cstats"]["per_k"],
        },
        "official_baseline_score": BASELINE_SCORE,
        "hybrid_verified": hyb_verify,
        "speedup_ratio": speedup,
        "zip_path": str(zip_out),
    }
    (WORK_DIR / "results_hybrid_astra_neon.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
