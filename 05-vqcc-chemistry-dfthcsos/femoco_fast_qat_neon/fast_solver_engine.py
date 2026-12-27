# SPDX-License-Identifier: Apache-2.0
"""Cross-Platform (Native Windows + Linux/WSL2) Blazing FP64 VarPro + Depth-7 Signed-Gauge
QAT-Givens + libfemoco_fast C++20/AVX-512 Discrete brot=7 FeMoCo Solver.

Zero GPU/WSL dependency — runs at full Zen 5 AVX-512 OpenBLAS + C++20/AVX-512 speed
(capped strictly at <= 3 CPU threads!) with exact IEEE-754 FP64 precision throughout!
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "3"

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg
import scipy.optimize

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
VERIFIERS = BASE / "data" / "official" / "verifiers"
WIN_KICKMIX = BASE / "competitors" / "astra_max_quantum" / ".deps"
LIN_KICKMIX = BASE / "data" / "official" / "kickmix"
for p in (str(HERE), str(VERIFIERS), str(WIN_KICKMIX if os.name == "nt" else LIN_KICKMIX)):
    if p not in sys.path:
        sys.path.insert(0, p)

from dfthcsos.scoreinfra.dfthc_math import (
    evaluate_dfthc_angle_words,
    reconstruct_x,
)
from dfthcsos.scoreinfra.reference import UPPER_ENERGY
from femoco_fast import (
    FemocoFastSolver,
    balanced_depth7_tree,
    decode_batch_fast,
    optimize_1body_fast,
)

N = 76
TRIL_I, TRIL_J = np.tril_indices(N)
VOIGT_SC = np.where(TRIL_I == TRIL_J, 1.0, math.sqrt(2.0))
INV_VOIGT = 1.0 / VOIGT_SC
M_PAIRS = len(TRIL_I)  # 2926

# Depth-7 binomial tree level slices
DEPTH7_LEVELS = []
_off = 0
for _span in (1, 2, 4, 8, 16, 32, 64):
    _w = min(_span, N - _span)
    DEPTH7_LEVELS.append((_span, _w, _off, _off + _w))
    _off += _w


def load_femoco_data(K_z: int = 750) -> dict:
    t0 = time.time()
    cache = np.load(BASE / "moonshot_dfthcsos" / "femoco_cache.npz")
    eigh = np.load(BASE / "moonshot_dfthcsos" / "femoco_eigh.npz")
    ref = {
        "orbitals": int(cache["orbitals"]),
        "electrons": int(cache["electrons"]),
        "ecore": float(cache["ecore"]),
        "oei": cache["oei"],
        "tei": cache["tei"],
        "h1_thc": cache["h1_thc"],
    }
    G = np.ascontiguousarray(eigh["G_target"], dtype=np.float64)
    S = np.asarray(cache["S"], dtype=np.float64)
    beta1 = float(cache["beta_1"])
    ev = np.asarray(eigh["evals_desc"], dtype=np.float64)
    V = np.asarray(eigh["evecs_desc"], dtype=np.float64)
    K_eff = min(K_z, int(np.sum(ev > 0)))
    Z_K = np.ascontiguousarray(V[:, :K_eff] * np.sqrt(ev[:K_eff])[None, :], dtype=np.float64)
    zz_frob2 = float(np.sum(ev[:K_eff] ** 2))
    tail_frob2 = float(np.sum(ev[K_eff:] ** 2))
    h1_base = ref["h1_thc"] - 0.5 * ref["electrons"] * S + beta1 * np.eye(N)
    h1_base = 0.5 * (h1_base + h1_base.T)
    print(
        f"[DATA] Loaded FeMoCo in {time.time()-t0:.2f}s | K_z={K_eff} (tail={math.sqrt(tail_frob2)*1e3:.3f} mHa)",
        flush=True,
    )
    return {
        "ref": ref,
        "G": G,
        "S": S,
        "beta1": beta1,
        "H1_I": cache["H1_I"],
        "Hsym_lower": cache["Hsym_lower"],
        "h1_base": h1_base,
        "evals_desc": ev,
        "evecs_desc": V,
        "Z_K": Z_K,
        "Z_KT": np.ascontiguousarray(Z_K.T),
        "zz_frob2": zz_frob2,
        "tail_frob2": tail_frob2,
    }


def priority_perm(G: np.ndarray) -> np.ndarray:
    """Priority-topological orbital permutation (perm[0]=0): descending orbital energy."""
    diag = np.diag(G)
    orb_e = np.zeros(N, dtype=np.float64)
    for idx in range(M_PAIRS):
        i, j = int(TRIL_I[idx]), int(TRIL_J[idx])
        v = abs(float(diag[idx]))
        orb_e[i] += v
        if i != j:
            orb_e[j] += v
    rest = sorted(range(1, N), key=lambda o: -orb_e[o])
    return np.asarray([0] + rest, dtype=np.int64)


def exact_error2_np(U: np.ndarray, w: np.ndarray, G: np.ndarray) -> float:
    R, B, C = w.shape
    Un = U / np.maximum(np.linalg.norm(U, axis=2, keepdims=True), 1e-15)
    Phi = Un[:, :, TRIL_I] * Un[:, :, TRIL_J] * VOIGT_SC[None, None, :]
    X = np.matmul(w.transpose(0, 2, 1), Phi).reshape(R * C, M_PAIRS)
    E = X.T @ X - G
    return float(np.linalg.norm(E))


def encode_signed_gauge(U: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Signed-Gauge bottom-up encoding: theta in [-pi/2, pi/2), bit6 == bit5 on quantization."""
    v = np.asarray(U, dtype=np.float64).copy()
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-30)
    A = v.shape[0]
    th = np.zeros((A, 75), dtype=np.float64)
    dc = np.zeros((A, 75), dtype=bool)
    for t in range(74, -1, -1):
        p, c = int(edges[t, 0]), int(edges[t, 1])
        x, y = v[:, p].copy(), v[:, c].copy()
        r = np.hypot(x, y)
        z = r <= 1e-14
        dc[:, t] = z
        flip = (x < 0.0) | ((x == 0.0) & (y < 0.0))
        th_raw = np.where(z, 0.0, np.arctan2(np.where(flip, -y, y), np.where(flip, -x, x)))
        at_pos_half = th_raw >= (0.5 * math.pi - 1e-12)
        th[:, t] = np.where(at_pos_half, -0.5 * math.pi, th_raw)
        v[:, p] = np.where(flip ^ at_pos_half, -r, r)
        v[:, c] = 0.0
    return th, dc


def signed_theta_to_words(theta: np.ndarray, brot: int = 7) -> np.ndarray:
    half = 1 << (brot - 1)
    q_lo, q_hi = -(half >> 1), (half >> 1) - 1
    mod = 1 << brot
    s = np.clip(np.rint(theta * (half / math.pi)).astype(np.int32), q_lo, q_hi)
    return np.where(s >= 0, s, s + mod).astype(np.int32)


def depth7_forward_vjp(theta: np.ndarray, inv_perm: np.ndarray):
    """Blazing 7-layer vectorized NumPy forward + exact VJP for balanced_depth7_tree(perm)!
    theta: (M, 75) -> u_orb: (M, 76), plus fast backward(g_u_orb) -> g_theta (M, 75).
    """
    M = theta.shape[0]
    cs = np.cos(theta)
    sn = np.sin(theta)
    saved = []
    u = np.ones((M, 1), dtype=np.float64)
    for span, w, off, end in DEPTH7_LEVELS:
        up = u[:, :w]
        ck = cs[:, off:end]
        sk = sn[:, off:end]
        saved.append((span, w, off, end, up, ck, sk))
        if w < span:
            u = np.concatenate([up * ck, u[:, w:span], up * sk], axis=1)
        else:
            u = np.concatenate([up * ck, up * sk], axis=1)
    u_orb = u[:, inv_perm]

    def backward(g_orb: np.ndarray) -> np.ndarray:
        # Adjoint of u_orb = u[:, inv_perm]: g_tree[:, inv_perm] = g_orb -> g_tree = g_orb[:, perm]
        g = np.empty_like(g_orb)
        g[:, inv_perm] = g_orb
        g_th = np.empty((M, 75), dtype=np.float64)
        for span, w, off, end, up, ck, sk in reversed(saved):
            gp = g[:, :w]
            gc = g[:, span : span + w]
            # u_p_new = up * ck, u_c_new = up * sk
            g_th[:, off:end] = up * (gc * ck - gp * sk)
            g_up = gp * ck + gc * sk
            if w < span:
                g = np.concatenate([g_up, g[:, w:span]], axis=1)
            else:
                g = g_up
        return g_th

    return u_orb, backward


def parent_amplitudes_depth7(theta: np.ndarray) -> np.ndarray:
    """Exact incoming amplitude |up| entering every edge in depth-7 tree (7 vectorized steps!)."""
    M = theta.shape[0]
    cs, sn = np.cos(theta), np.sin(theta)
    u = np.ones((M, 1), dtype=np.float64)
    amp = np.empty((M, 75), dtype=np.float64)
    for span, w, off, end in DEPTH7_LEVELS:
        up = u[:, :w]
        amp[:, off:end] = np.abs(up)
        ck, sk = cs[:, off:end], sn[:, off:end]
        if w < span:
            u = np.concatenate([up * ck, u[:, w:span], up * sk], axis=1)
        else:
            u = np.concatenate([up * ck, up * sk], axis=1)
    return amp


# =============================================================================
# STAGE 1: Quartimax + VarPro Spectral Initializer (starts ~20-35 mHa in ~10s!)
# =============================================================================


def quartimax_localize(X_modes: np.ndarray, sweeps: int = 2) -> np.ndarray:
    """Orthogonally localize K symmetric (N, N) matrices in O(K) so correlated modes cluster cleanly."""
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


def init_varpro_spectral(data: dict, R: int, B: int, C: int, *, seed: int = 0, varpro_iters: int = 80) -> tuple[np.ndarray, np.ndarray]:
    """Build exact top-(R*C) Quartimax-clustered target modes and fit each group (U_r, w_r) via L-BFGS-B!"""
    t0 = time.time()
    ev, V = data["evals_desc"], data["evecs_desc"]
    K = min(R * C, int(np.sum(ev > 0)))
    Z_modes = V[:, :K] * np.sqrt(ev[:K])[None, :]  # (2926, K)
    X_modes = np.zeros((K, N, N), dtype=np.float64)
    for k in range(K):
        mat = np.zeros((N, N), dtype=np.float64)
        mat[TRIL_I, TRIL_J] = Z_modes[:, k] * INV_VOIGT
        X_modes[k] = mat + mat.T - np.diag(np.diag(mat))

    X_modes = quartimax_localize(X_modes, sweeps=2)
    # Cluster into R groups of C modes by orbital support profile
    profs = np.sum(X_modes * X_modes, axis=2)
    profs /= np.maximum(np.linalg.norm(profs, axis=1, keepdims=True), 1e-15)
    ord_m = np.argsort(-np.linalg.norm(X_modes.reshape(K, -1), axis=1))
    rng = np.random.default_rng(seed)
    seeds = [int(ord_m[0])]
    cents = [profs[seeds[0]].copy()]
    for _ in range(1, R):
        pool = ord_m[: min(K, max(R * 10, 160))]
        ms = np.max(profs[pool] @ np.asarray(cents).T, axis=1)
        for si, pi in enumerate(pool):
            if int(pi) in seeds:
                ms[si] = 2.0
        nxt = int(pool[int(np.argmin(ms))])
        seeds.append(nxt)
        cents.append(profs[nxt].copy())
    cents_arr = np.asarray(cents)
    groups: list[list[int]] = [[] for _ in range(R)]
    for k in ord_m:
        for g in np.argsort(-(cents_arr @ profs[int(k)])):
            if len(groups[int(g)]) < C:
                groups[int(g)].append(int(k))
                cents_arr[int(g)] = 0.85 * cents_arr[int(g)] + 0.15 * profs[int(k)]
                cents_arr[int(g)] /= float(np.linalg.norm(cents_arr[int(g)])) + 1e-15
                break

    U_out = np.zeros((R, B, N), dtype=np.float64)
    w_out = np.zeros((R, B, C), dtype=np.float64)
    for r in range(R):
        idxs = groups[r]
        X_g = X_modes[idxs]  # (Cc, N, N)
        Cc = len(idxs)
        X_tgt = X_g[:, TRIL_I, TRIL_J] * VOIGT_SC[None, :]  # (Cc, M_PAIRS)

        # Build rich candidate pool from eigenvectors of X_g + single orbitals
        vecs, ws = [], []
        for mat in X_g:
            evm, Vm = np.linalg.eigh(mat)
            for ie in np.argsort(-np.abs(evm))[: min(N, 12)]:
                if abs(evm[ie]) > 1e-5:
                    vecs.append(Vm[:, ie])
                    ws.append(abs(evm[ie]))
        orb_en = np.sum(X_g ** 2, axis=(0, 2))
        for p in np.argsort(-orb_en)[: min(N, 40)]:
            ep = np.zeros(N)
            ep[int(p)] = 1.0
            vecs.append(ep)
            ws.append(math.sqrt(float(orb_en[int(p)])) * 0.25 + 1e-4)
        Vp, wp = np.asarray(vecs), np.asarray(ws)
        top_m = min(len(Vp), max(5 * B, 600))
        tidx = np.argsort(-wp)[:top_m]
        Vp, wp = Vp[tidx], wp[tidx]
        Pp = (Vp @ Vp.T) ** 2
        dres = (wp ** 2) * np.diag(Pp)
        sel = []
        Lc = np.zeros((top_m, B), dtype=np.float64)
        for bi in range(B):
            piv = int(np.argmax(dres))
            if dres[piv] <= 1e-16:
                piv = next((j for j in range(top_m) if j not in sel), 0)
                sel.append(piv)
                dres[piv] = -1.0
                continue
            sel.append(piv)
            col = (wp * wp[piv]) * Pp[:, piv]
            if bi > 0:
                col = col - Lc[:, :bi] @ Lc[piv, :bi]
            Lc[:, bi] = col / math.sqrt(max(1e-18, float(col[piv])))
            dres = np.maximum(0.0, dres - Lc[:, bi] ** 2)
            dres[piv] = -1.0
        Ur = Vp[sel].copy()
        if seed > 0:
            Ur += 0.01 * rng.normal(size=Ur.shape)
        Ur /= np.linalg.norm(Ur, axis=1, keepdims=True)

        # Solve initial w_r via exact ridge LS
        Ph = Ur[:, TRIL_I] * Ur[:, TRIL_J] * VOIGT_SC[None, :]
        wr = scipy.linalg.solve(Ph @ Ph.T + 1e-5 * np.eye(B), Ph @ X_tgt.T, assume_a="pos")

        # Fast per-group quadratic refinement: min ||wr^T Phi(Ur) - X_tgt||_F^2!
        if varpro_iters > 0:
            n_u = B * N
            x0 = np.concatenate([Ur.ravel(), wr.ravel()])

            def g_fun(x):
                U_raw = x[:n_u].reshape(B, N)
                w_cur = x[n_u:].reshape(B, Cc)
                nr = np.linalg.norm(U_raw, axis=1, keepdims=True)
                Un = U_raw / nr
                Phi_r = Un[:, TRIL_I] * Un[:, TRIL_J] * VOIGT_SC[None, :]
                E = w_cur.T @ Phi_r - X_tgt  # (Cc, M_PAIRS)
                loss = 0.5 * float(np.sum(E * E)) + 1e-7 * 0.25 * float(np.sum(np.sum(np.sqrt(w_cur * w_cur + 1e-6), axis=0) ** 2))
                g_w = Phi_r @ E.T
                aw = np.sqrt(w_cur * w_cur + 1e-6)
                s1 = np.sum(aw, axis=0, keepdims=True)
                g_w += 1e-7 * 0.5 * s1 * (w_cur / aw)
                H_sc = (w_cur @ E) * INV_VOIGT[None, :]  # (B, M_PAIRS)
                Hm = np.zeros((B, N, N), dtype=np.float64)
                Hm[:, TRIL_I, TRIL_J] = H_sc
                Hm[:, TRIL_J, TRIL_I] = H_sc
                g_Un = 2.0 * np.einsum("bpq,bq->bp", Hm, Un)
                g_Uraw = (g_Un - np.sum(g_Un * Un, axis=1, keepdims=True) * Un) / nr
                return loss, np.concatenate([g_Uraw.ravel(), g_w.ravel()])

            res = scipy.optimize.minimize(
                g_fun, x0, method="L-BFGS-B", jac=True,
                options={"maxiter": varpro_iters, "maxcor": 20, "ftol": 1e-13},
            )
            Ur = res.x[:n_u].reshape(B, N)
            Ur /= np.linalg.norm(Ur, axis=1, keepdims=True)
            wr = res.x[n_u:].reshape(B, Cc)

        U_out[r] = Ur
        w_out[r, :, :Cc] = wr

    e0 = exact_error2_np(U_out, w_out, data["G"])
    lh2 = 0.25 * float(np.sum(np.sum(np.abs(w_out), axis=1) ** 2))
    print(f"[VARPRO INIT ({R},{B},{C})] {time.time()-t0:.1f}s | exact e2={e0*1e3:.3f} mHa | lam_h2~{lh2:.1f}", flush=True)
    return U_out, w_out


# =============================================================================
# STAGE 2: Exact FP64 Cyclic-Trace Continuous + Depth-7 Signed-Gauge QAT-Givens
# =============================================================================


def cyclic_trace_val_grad(
    Un: np.ndarray,
    w: np.ndarray,
    data: dict,
    *,
    lam_reg: float = 0.0,
    w_only: bool = False,
    Phi_fixed: np.ndarray | None = None,
) -> tuple[float, np.ndarray | None, np.ndarray]:
    """Exact FP64 cyclic-trace 0.5*||X^T X - G_K||_F^2 + lam_reg * 0.25 * sum (||w||_1)^2."""
    R, B, C = w.shape
    m = R * C
    Phi = Phi_fixed if (w_only and Phi_fixed is not None) else (Un[:, :, TRIL_I] * Un[:, :, TRIL_J] * VOIGT_SC[None, None, :])
    X = np.matmul(w.transpose(0, 2, 1), Phi).reshape(m, M_PAIRS)
    XXt = X @ X.T
    XZ = X @ data["Z_K"]
    loss = 0.5 * (float(np.sum(XXt * XXt)) - 2.0 * float(np.sum(XZ * XZ)) + data["zz_frob2"])

    G_X = (2.0 * (XXt @ X - XZ @ data["Z_KT"])).reshape(R, C, M_PAIRS)
    g_w = np.matmul(Phi, G_X.transpose(0, 2, 1))
    if lam_reg > 0.0:
        aw = np.sqrt(w * w + 1e-6)
        s1 = np.sum(aw, axis=1, keepdims=True)
        loss += lam_reg * 0.25 * float(np.sum(s1 * s1))
        g_w = g_w + lam_reg * 0.5 * s1 * (w / aw)
    if w_only:
        return loss, None, g_w

    H_sc = np.matmul(w, G_X) * INV_VOIGT[None, None, :]
    Hm = np.zeros((R, B, N, N), dtype=np.float64)
    Hm[:, :, TRIL_I, TRIL_J] = H_sc
    Hm[:, :, TRIL_J, TRIL_I] = H_sc
    g_Un = 2.0 * np.einsum("rbpq,rbq->rbp", Hm, Un, optimize=True)
    return loss, g_Un, g_w


def fit_continuous_fp64(
    data: dict, U0: np.ndarray, w0: np.ndarray, *, iters: int = 900, lam_reg: float = 1.5e-8, tag: str = "cont"
) -> tuple[np.ndarray, np.ndarray, float]:
    R, B, C = w0.shape
    n_u = R * B * N
    x = np.concatenate([U0.ravel(), w0.ravel()])
    t0 = time.time()
    step = [0]

    def fun(xv):
        U_raw = xv[:n_u].reshape(R, B, N)
        w_cur = xv[n_u:].reshape(R, B, C)
        nr = np.linalg.norm(U_raw, axis=2, keepdims=True)
        Un = U_raw / nr
        loss, g_Un, g_w = cyclic_trace_val_grad(Un, w_cur, data, lam_reg=lam_reg)
        g_Uraw = (g_Un - np.sum(g_Un * Un, axis=2, keepdims=True) * Un) / nr
        return loss, np.concatenate([g_Uraw.ravel(), g_w.ravel()])

    def cb(xk):
        step[0] += 1
        if step[0] % 150 == 0 or step[0] == iters:
            U_raw = xk[:n_u].reshape(R, B, N)
            Un = U_raw / np.linalg.norm(U_raw, axis=2, keepdims=True)
            wc = xk[n_u:].reshape(R, B, C)
            e2 = exact_error2_np(Un, wc, data["G"])
            lh2 = 0.25 * float(np.sum(np.sum(np.abs(wc), axis=1) ** 2))
            print(f"  [{tag}] cont {step[0]:4d}/{iters}: e2={e2*1e3:6.3f} mHa | lam_h2~{lh2:6.1f} ({time.time()-t0:5.1f}s)", flush=True)

    res = scipy.optimize.minimize(
        fun, x, method="L-BFGS-B", jac=True, callback=cb,
        options={"maxiter": iters, "maxcor": 25, "ftol": 1e-15, "gtol": 1e-10},
    )
    U_f = res.x[:n_u].reshape(R, B, N)
    U_f /= np.linalg.norm(U_f, axis=2, keepdims=True)
    w_f = res.x[n_u:].reshape(R, B, C).copy()
    e2_f = exact_error2_np(U_f, w_f, data["G"])
    print(f"  [{tag}] CONT DONE ({time.time()-t0:.1f}s): exact e2={e2_f*1e3:.4f} mHa", flush=True)
    return U_f, w_f, e2_f


def w_refit_fp64(data: dict, U_fixed: np.ndarray, w_init: np.ndarray, *, iters: int = 180, lam_reg: float = 0.0) -> tuple[np.ndarray, float]:
    R, B, C = w_init.shape
    Un = U_fixed / np.maximum(np.linalg.norm(U_fixed, axis=2, keepdims=True), 1e-15)
    Phi_fixed = Un[:, :, TRIL_I] * Un[:, :, TRIL_J] * VOIGT_SC[None, None, :]

    def fun(wv):
        val, _, gw = cyclic_trace_val_grad(Un, wv.reshape(R, B, C), data, lam_reg=lam_reg, w_only=True, Phi_fixed=Phi_fixed)
        return val, gw.ravel()

    res = scipy.optimize.minimize(
        fun, w_init.ravel(), method="L-BFGS-B", jac=True,
        options={"maxiter": iters, "maxcor": 25, "ftol": 1e-15, "gtol": 1e-10},
    )
    w_fin = res.x.reshape(R, B, C).copy()
    return w_fin, exact_error2_np(Un, w_fin, data["G"])


def qat_progressive_depth7_fp64(
    data: dict,
    U0: np.ndarray,
    w0: np.ndarray,
    perm: np.ndarray,
    edges: np.ndarray,
    *,
    brot: int = 7,
    lam_reg: float = 1.5e-8,
    pq_iters: int = 140,
    tag: str = "qat",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Exact FP64 Depth-7 Signed-Gauge Damage-Ordered Progressive Quantization + Lattice Pull!"""
    t0 = time.time()
    R, B, C = w0.shape
    A2 = R * B
    half = 1 << (brot - 1)  # 64
    q_lo, q_hi = -(half >> 1), (half >> 1) - 1  # -32..31
    th_lo = math.pi * q_lo / half
    th_hi = math.pi * q_hi / half
    inv_perm = np.argsort(perm)

    th_cur, _ = encode_signed_gauge(U0.reshape(A2, N), edges)
    th_cur = np.clip(th_cur, th_lo, th_hi)
    w_cur = w0.copy()
    frozen = np.zeros((A2, 75), dtype=bool)

    # Verify exact start parity!
    U_chk, _ = depth7_forward_vjp(th_cur, inv_perm)
    e_start = exact_error2_np(U_chk.reshape(R, B, N), w_cur, data["G"])
    print(f"  [{tag}] QAT start (exact signed depth-7): e2={e_start*1e3:.4f} mHa", flush=True)

    # Gentle properly-scaled sinusoidal pull (divided by half^2 = 4096!) + damage-ordered progressive freezing
    schedule = [
        (0.00, 1e-4, 100),  # gentle pre-alignment onto signed grid
        (0.45, 2e-4, pq_iters),
        (0.72, 4e-4, pq_iters),
        (0.88, 8e-4, pq_iters),
        (0.95, 1.5e-3, pq_iters),
        (0.985, 3e-3, pq_iters),
        (1.00, 0.0, 220),
    ]

    for frac, mu_lat, n_it in schedule:
        if frac > 0.0:
            q = th_cur * (half / math.pi)
            q_rnd = np.clip(np.rint(q), q_lo, q_hi)
            dist = np.abs(q - q_rnd)
            r_amp = parent_amplitudes_depth7(th_cur)
            wn2 = np.sum(w_cur * w_cur, axis=2).reshape(A2, 1)
            damage = (dist * r_amp) ** 2 * wn2
            n_target = int(round(frac * th_cur.size))
            n_new = n_target - int(np.sum(frozen))
            if n_new > 0:
                cand = damage.ravel().copy()
                cand[frozen.ravel()] = np.inf
                pick = np.argpartition(cand, n_new - 1)[:n_new]
                fl = frozen.ravel()
                fl[pick] = True
                frozen = fl.reshape(A2, 75)
                th_cur = np.where(frozen, q_rnd * (math.pi / half), th_cur)

        if frac >= 1.0:
            words2 = signed_theta_to_words(th_cur, brot=brot)
            U_dec = decode_batch_fast(edges, words2, brot=brot).reshape(R, B, N)
            w_cur, e2 = w_refit_fp64(data, U_dec, w_cur, iters=n_it, lam_reg=lam_reg)
            lh2 = 0.25 * float(np.sum(np.sum(np.abs(w_cur), axis=1) ** 2))
            print(f"  [{tag}] PQ frac=1.000 SNAPPED: e2={e2*1e3:6.4f} mHa | lam_h2~{lh2:6.1f} ({time.time()-t0:5.1f}s)", flush=True)
            return words2, U_dec, w_cur, e2

        free_idx = np.flatnonzero(~frozen.ravel())
        n_free = len(free_idx)
        th_base = th_cur.ravel().copy()
        x0 = np.concatenate([th_base[free_idx], w_cur.ravel()])
        bounds = [(th_lo, th_hi)] * n_free + [(None, None)] * w_cur.size
        inv_s2 = 1.0 / float(half * half)

        def fun_pq(xv):
            th_full = th_base.copy()
            th_full[free_idx] = xv[:n_free]
            th_2d = th_full.reshape(A2, 75)
            wv = xv[n_free:].reshape(R, B, C)
            U2, back = depth7_forward_vjp(th_2d, inv_perm)
            loss, g_U, g_w = cyclic_trace_val_grad(U2.reshape(R, B, N), wv, data, lam_reg=lam_reg)
            g_th = back(g_U.reshape(A2, N))
            if mu_lat > 0.0:
                th_f = xv[:n_free]
                arg = half * th_f
                loss += mu_lat * inv_s2 * float(np.sum(np.sin(arg) ** 2))
                g_th_f = g_th.ravel()[free_idx] + (mu_lat * inv_s2 * half) * np.sin(2.0 * arg)
            else:
                g_th_f = g_th.ravel()[free_idx]
            return loss, np.concatenate([g_th_f, g_w.ravel()])

        res = scipy.optimize.minimize(
            fun_pq, x0, method="L-BFGS-B", jac=True, bounds=bounds,
            options={"maxiter": n_it, "maxcor": 20, "ftol": 1e-14, "gtol": 1e-9},
        )
        th_base[free_idx] = res.x[:n_free]
        th_cur = th_base.reshape(A2, 75)
        w_cur = res.x[n_free:].reshape(R, B, C).copy()
        U_tmp, _ = depth7_forward_vjp(th_cur, inv_perm)
        e2 = exact_error2_np(U_tmp.reshape(R, B, N), w_cur, data["G"])
        lh2 = 0.25 * float(np.sum(np.sum(np.abs(w_cur), axis=1) ** 2))
        print(f"  [{tag}] PQ frac={frac:5.3f} mu={mu_lat:.0e}: e2={e2*1e3:6.4f} mHa | lam_h2~{lh2:6.1f} ({time.time()-t0:5.1f}s)", flush=True)

    raise RuntimeError("unreachable")


def cpp_discrete_crack_fp64(
    data: dict,
    words2_init: np.ndarray,
    w_init: np.ndarray,
    edges: np.ndarray,
    *,
    brot: int = 7,
    rounds: int = 12,
    lam_reg: float = 0.0,
    tag: str = "cd",
    save_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Stage 3: Alternating libfemoco_fast C++20/AVX-512 discrete CD/SA <-> Exact FP64 w-refit!"""
    R, B, C = w_init.shape
    t0 = time.time()
    solver = FemocoFastSolver(R, B, C, edges, data["G"], brot=brot, gauge_mode=2, num_threads=3)
    solver.set_state(words2_init, w_init)
    e2_best = solver.exact_resync_error2()
    w2_best, w_best, U_best = solver.get_state()
    w2_best = w2_best.reshape(R * B, 75).copy()
    w_best = w_best.copy()
    U_best = U_best.copy()
    print(f"  [{tag}] C++20/AVX-512 Discrete Start: e2={e2_best*1e3:.4f} mHa", flush=True)

    tot_evals = 0
    for rd in range(rounds):
        tr = time.time()
        st1 = solver.sweep_2body(radius=2, temp=0.0, max_edge_nnz=600, seed=100 + rd * 5)
        st2 = solver.sweep_2body(radius=1, temp=0.0, max_edge_nnz=3000, seed=101 + rd * 5)
        tot_evals += st1["evals"] + st2["evals"]
        acc = st1["accepted"] + st2["accepted"]
        if rd % 3 == 1:
            st_ex = solver.sweep_2body(radius=0, temp=0.0, max_edge_nnz=200, seed=102 + rd * 5)
            tot_evals += st_ex["evals"]
            acc += st_ex["accepted"]
        # Mild SA escape if stalled above 19.6 mHa
        if acc < 10 and e2_best > 0.0196 and rd < rounds - 2:
            temp = (0.0004 * e2_best) ** 2 * 4.0
            st_sa = solver.sweep_2body(radius=1, temp=temp, max_edge_nnz=600, seed=900 + rd)
            st_cd = solver.sweep_2body(radius=1, temp=0.0, max_edge_nnz=3000, seed=950 + rd)
            tot_evals += st_sa["evals"] + st_cd["evals"]
            acc += st_sa["accepted"] + st_cd["accepted"]

        w2_cur, w_cur, U_cur = solver.get_state()
        e2_cd = solver.exact_resync_error2()
        w_new, e2_w = w_refit_fp64(data, U_cur, w_cur, iters=160, lam_reg=lam_reg)
        solver.set_w(w_new)
        e2_ex = solver.exact_resync_error2()

        improved = e2_ex < e2_best - 1e-8
        if improved:
            e2_best = e2_ex
            w2_best = w2_cur.reshape(R * B, 75).copy()
            w_best = w_new.copy()
            U_best = U_cur.copy()
            if save_path is not None:
                np.savez(
                    save_path, words2=w2_best, w=w_best, U=U_best,
                    tree_edges=edges, brot=brot, gauge="signed", error2=e2_best,
                )
        print(
            f"  [{tag}] rd {rd+1:2d}/{rounds} ({time.time()-tr:4.1f}s): acc={acc:4d} "
            f"e2_cd={e2_cd*1e3:6.4f} -> e2_w={e2_ex*1e3:6.4f} mHa (best={e2_best*1e3:6.4f} | {tot_evals:,} evals)",
            flush=True,
        )
        if acc == 0 and not improved:
            break

    solver.close()
    print(f"  [{tag}] C++ DISCRETE DONE in {time.time()-t0:.1f}s | best e2={e2_best*1e3:.4f} mHa ({tot_evals:,} evals)", flush=True)
    return w2_best, U_best, w_best, e2_best


def run_shape(
    data: dict, R: int, B: int, C: int, *,
    lam_reg: float = 1.5e-8,
    cont_iters: int = 900,
    pq_iters: int = 140,
    cd_rounds: int = 12,
    seed: int = 0,
    tag: str | None = None,
    resume_cont: str | None = None,
) -> dict:
    ckpt_dir = HERE / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tag = tag or f"vp_R{R}_B{B}_C{C}_s{seed}"
    perm = priority_perm(data["G"])
    edges = balanced_depth7_tree(perm)

    print("=" * 90)
    print(f"[CRACK] {tag} | shape=({R},{B},{C}) A={N+R*B} RC={R*C} gauge=signed lam_reg={lam_reg:.1e}")
    print("=" * 90, flush=True)

    if resume_cont and Path(resume_cont).is_file():
        z = np.load(resume_cont, allow_pickle=False)
        U_c, w_c = z["U"], z["w"]
        e2_c = exact_error2_np(U_c, w_c, data["G"])
        print(f"  [{tag}] Resumed continuous {resume_cont}: e2={e2_c*1e3:.4f} mHa", flush=True)
    else:
        U0, w0 = init_varpro_spectral(data, R, B, C, seed=seed, varpro_iters=80)
        U_c, w_c, e2_c = fit_continuous_fp64(data, U0, w0, iters=cont_iters, lam_reg=lam_reg, tag=tag)
        np.savez(ckpt_dir / f"{tag}_cont.npz", U=U_c, w=w_c, tree_edges=edges, perm=perm, error2=e2_c)

    words2_q, U_q, w_q, e2_q = qat_progressive_depth7_fp64(
        data, U_c, w_c, perm, edges, brot=7, lam_reg=lam_reg, pq_iters=pq_iters, tag=tag
    )
    save_disc = ckpt_dir / f"{tag}_b7_disc.npz"
    np.savez(save_disc, words2=words2_q, w=w_q, U=U_q, tree_edges=edges, perm=perm, brot=7, gauge="signed", error2=e2_q)

    cd_lam = 0.0 if e2_q > 0.0190 else lam_reg
    words2_f, U_f, w_f, e2_f = cpp_discrete_crack_fp64(
        data, words2_q, w_q, edges, brot=7, rounds=cd_rounds, lam_reg=cd_lam, tag=tag, save_path=save_disc
    )

    # Optimize 1-body in Signed Gauge + official dfthc_math verification!
    W0 = -np.sum(w_f, axis=1)
    h1p = data["h1_base"] - np.einsum("rc,rcpq->pq", W0, reconstruct_x(U_f, w_f))
    h1p = 0.5 * (h1p + h1p.T)
    ev1, V1 = np.linalg.eigh(h1p)
    th1, _ = encode_signed_gauge(V1.T, edges)
    w1_init = signed_theta_to_words(th1, brot=7)
    w1_opt, _, _, _ = optimize_1body_fast(
        edges, h1p, ev1, w1_init, brot=7, gauge_mode=2, n_sweeps=8, exhaustive=True, do_pair_flips=True
    )
    words_all = np.vstack([w1_opt, words2_f])
    m_off = evaluate_dfthc_angle_words(
        words_all, w_f, W0, data["S"], data["beta1"], data["ref"],
        brot=7, tree_edges=edges, energy_upper=UPPER_ENERGY,
    )
    print(
        f"  [OFFICIAL {tag}] e1={m_off['error_1']*1e3:.4f} mHa | e2={m_off['error_2']*1e3:.4f} mHa | "
        f"Lam={m_off['Lambda']:.2f} | E_gap={m_off['E_gap']:.4f} | lam_eff={m_off['lambda_eff']:.3f} | "
        f"FEASIBLE={m_off['error_1'] <= 0.020 and m_off['error_2'] <= 0.020}",
        flush=True,
    )
    np.savez(
        save_disc,
        words_all=words_all, words1=w1_opt, words2=words2_f,
        w=w_f, W=W0, U=U_f, tree_edges=edges, perm=perm, brot=7, gauge="signed",
        error1=m_off["error_1"], error2=m_off["error_2"],
        Lambda=m_off["Lambda"], E_gap=m_off["E_gap"], lambda_eff=m_off["lambda_eff"],
    )
    return {
        "tag": tag, "R": R, "B": B, "C": C,
        "cont_e2_mHa": e2_c * 1e3, "qat_e2_mHa": e2_q * 1e3,
        "final_e2_mHa": m_off["error_2"] * 1e3, "final_e1_mHa": m_off["error_1"] * 1e3,
        "Lambda": m_off["Lambda"], "E_gap": m_off["E_gap"], "lambda_eff": m_off["lambda_eff"],
        "ckpt": str(save_disc),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("R", type=int)
    ap.add_argument("B", type=int)
    ap.add_argument("C", type=int)
    ap.add_argument("--lam-reg", type=float, default=1.5e-8)
    ap.add_argument("--cont-iters", type=int, default=900)
    ap.add_argument("--pq-iters", type=int, default=140)
    ap.add_argument("--cd-rounds", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", type=str, default=None)
    ap.add_argument("--resume-cont", type=str, default=None)
    args = ap.parse_args()

    data = load_femoco_data(K_z=750)
    res = run_shape(
        data, args.R, args.B, args.C,
        lam_reg=args.lam_reg, cont_iters=args.cont_iters,
        pq_iters=args.pq_iters, cd_rounds=args.cd_rounds,
        seed=args.seed, tag=args.tag, resume_cont=args.resume_cont,
    )
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
