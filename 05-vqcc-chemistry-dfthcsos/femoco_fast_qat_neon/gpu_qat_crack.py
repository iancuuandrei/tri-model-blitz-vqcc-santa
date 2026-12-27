# SPDX-License-Identifier: Apache-2.0
"""RTX 5050 GPU Depth-7 QAT-Givens + libfemoco_fast.so C++20/AVX-512 Discrete Solver.

Cracks brot=7 FeMoCo shapes:
  - (8, 127, 50), (8, 127, 49), (8, 127, 48), (8, 126, 50)
  - (7, 127, 58..60), (8, 118, 50), (8, 111, 50..52)
  - (9, 127, 44), (9, 127, 45)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")

import numpy as np
import scipy.linalg
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
WIN_KICKMIX = BASE / "competitors" / "astra_max_quantum" / ".deps"
LIN_KICKMIX = BASE / "data" / "official" / "kickmix"
for _p in (str(BASE / "data/official/verifiers"), str(WIN_KICKMIX if os.name == "nt" else LIN_KICKMIX), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dfthcsos.scoreinfra.dfthc_math import (
    evaluate_dfthc_angle_words,
    reconstruct_u_vectors,
    reconstruct_x,
)
from dfthcsos.scoreinfra.reference import UPPER_ENERGY
from fast_solver_engine import init_varpro_spectral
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
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Precomputed level slice metadata for balanced depth-7 tree:
# span = 1, 2, 4, 8, 16, 32, 64 -> widths = 1, 2, 4, 8, 16, 32, 12 (sum = 75)
DEPTH7_LEVELS = []
_off = 0
for _span in (1, 2, 4, 8, 16, 32, 64):
    _w = min(_span, N - _span)
    DEPTH7_LEVELS.append((_span, _w, _off, _off + _w))
    _off += _w
assert _off == 75


def load_femoco_data():
    cache = np.load(BASE / "moonshot_dfthcsos/femoco_cache.npz")
    eigh = np.load(BASE / "moonshot_dfthcsos/femoco_eigh.npz")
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
    h1_base = ref["h1_thc"] - 0.5 * ref["electrons"] * S + beta1 * np.eye(N)
    h1_base = 0.5 * (h1_base + h1_base.T)
    return {
        "ref": ref,
        "G": G,
        "S": S,
        "beta1": beta1,
        "H1_I": cache["H1_I"],
        "Hsym_lower": cache["Hsym_lower"],
        "h1_base": h1_base,
        "evals_desc": eigh["evals_desc"],
        "evecs_desc": eigh["evecs_desc"],
    }


def correlation_perm(G: np.ndarray) -> np.ndarray:
    """Build orbital permutation (with perm[0]=0) clustering strongly coupled orbitals in depth-7 tree."""
    # Orbital-pair coupling strength A[p, q] from diagonal of G_target
    diag = np.diag(G)
    A = np.zeros((N, N), dtype=np.float64)
    A[TRIL_I, TRIL_J] = np.abs(diag)
    A[TRIL_J, TRIL_I] = np.abs(diag)
    np.fill_diagonal(A, 0.0)
    # Greedy max-similarity chain starting from orbital 0
    used = np.zeros(N, dtype=bool)
    order = [0]
    used[0] = True
    for _ in range(N - 1):
        cur = order[-1]
        scores = A[cur].copy()
        scores[used] = -1.0
        nxt = int(np.argmax(scores))
        order.append(nxt)
        used[nxt] = True
    return np.asarray(order, dtype=np.int64)


def encode_signed_gauge(U: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Signed-Gauge bottom-up encoding: theta in [-pi/2, pi/2), reconstructing +-U to 1e-14.
    Zero-crossing at theta=0 lies in the INTERIOR (no wall at 0!), and quantized words satisfy bit6 == bit5!"""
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
        # Choose sign of r so x/r >= 0 (hence theta = atan2(y/r, x/r) in [-pi/2, pi/2]!)
        flip = (x < 0.0) | ((x == 0.0) & (y < 0.0))
        th_raw = np.where(z, 0.0, np.arctan2(np.where(flip, -y, y), np.where(flip, -x, x)))
        # Map +pi/2 -> -pi/2 by flipping r so every quantized word fits in [-32, +31] (bit6 == bit5!)
        at_pos_half = th_raw >= (0.5 * math.pi - 1e-12)
        th[:, t] = np.where(at_pos_half, -0.5 * math.pi, th_raw)
        flip_all = flip ^ at_pos_half
        v[:, p] = np.where(flip_all, -r, r)
        v[:, c] = 0.0
    return th, dc


def signed_theta_to_words(theta: np.ndarray, brot: int = 7) -> np.ndarray:
    """Quantize signed theta in [-pi/2, pi/2) to unsigned brot-bit words with exact bit[brot-1]==bit[brot-2]."""
    half = 1 << (brot - 1)
    q_lo = -(half >> 1)
    q_hi = (half >> 1) - 1
    mod = 1 << brot
    s = np.clip(np.rint(theta * (half / math.pi)).astype(np.int32), q_lo, q_hi)
    return np.where(s >= 0, s, s + mod).astype(np.int32)


def priority_perm(G: np.ndarray) -> np.ndarray:
    """Priority-topological orbital permutation (perm[0]=0): descending orbital energy so top levels
    and early batches carry maximum sensitivity while batches 6..14 carry minimal sensitivity!"""
    diag = np.diag(G)
    orb_e = np.zeros(N, dtype=np.float64)
    for idx in range(M_PAIRS):
        i, j = int(TRIL_I[idx]), int(TRIL_J[idx])
        v = abs(float(diag[idx]))
        orb_e[i] += v
        if i != j:
            orb_e[j] += v
    rest = [o for o in range(1, N)]
    rest.sort(key=lambda o: -orb_e[o])
    return np.asarray([0] + rest, dtype=np.int64)


def encode_gauge_a(U: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Gauge-A bottom-up encoding: theta in [0, pi), reconstructing +-U to 1e-14."""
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
        flip = (y < 0.0) | ((y == 0.0) & (x < 0.0))
        th[:, t] = np.where(z, 0.0, np.arctan2(np.where(flip, -y, y), np.where(flip, -x, x)))
        v[:, p] = np.where(flip, -r, r)
        v[:, c] = 0.0
    return th, dc


def decode_depth7_torch(theta: torch.Tensor, inv_perm_t: torch.Tensor | None = None) -> torch.Tensor:
    """Blazing 7-layer batched CUDA Givens decoder for balanced_depth7_tree(perm)!
    theta: (M, 75) -> unit vectors (M, 76). 10x faster than 75-step sequential loop!
    """
    M = theta.shape[0]
    cs = torch.cos(theta)
    sn = torch.sin(theta)
    u = torch.ones((M, 1), dtype=theta.dtype, device=theta.device)
    for span, width, off, end in DEPTH7_LEVELS:
        up = u[:, :width]
        ck = cs[:, off:end]
        sk = sn[:, off:end]
        if width < span:
            u = torch.cat([up * ck, u[:, width:span], up * sk], dim=1)
        else:
            u = torch.cat([up * ck, up * sk], dim=1)
    if inv_perm_t is not None:
        return u[:, inv_perm_t]
    return u


def parent_amplitudes_np(theta: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Exact incoming amplitude |v_pre[p]| entering each Givens edge t."""
    M = theta.shape[0]
    v = np.zeros((M, N), dtype=np.float64)
    v[:, 0] = 1.0
    amp = np.zeros((M, 75), dtype=np.float64)
    cs, sn = np.cos(theta), np.sin(theta)
    for t in range(75):
        p, c = int(edges[t, 0]), int(edges[t, 1])
        vp, vc = v[:, p].copy(), v[:, c].copy()
        amp[:, t] = np.hypot(vp, vc)
        v[:, p] = cs[:, t] * vp - sn[:, t] * vc
        v[:, c] = sn[:, t] * vp + cs[:, t] * vc
    return amp


class GpuTarget:
    """RTX 5050 GPU explicit-residual evaluator: FP32 fast path + exact FP64 audit."""

    def __init__(self, G_np: np.ndarray):
        self.H64 = torch.tensor(G_np, dtype=torch.float64, device=DEV)
        self.H32 = self.H64.to(torch.float32)
        self.ti = torch.tensor(TRIL_I, dtype=torch.long, device=DEV)
        self.tj = torch.tensor(TRIL_J, dtype=torch.long, device=DEV)
        self.sc64 = torch.tensor(VOIGT_SC, dtype=torch.float64, device=DEV)
        self.sc32 = self.sc64.to(torch.float32)

    def xpk(self, U: torch.Tensor, w: torch.Tensor, fp64: bool = False) -> torch.Tensor:
        sc = self.sc64 if fp64 else self.sc32
        Phi = U[..., self.ti] * U[..., self.tj] * sc
        # (R, B, C)^T @ (R, B, M) -> (R, C, M) via batched matmul (faster than einsum!)
        X = torch.bmm(w.transpose(1, 2), Phi)
        return X.reshape(-1, M_PAIRS)

    def loss_e2sq(self, U: torch.Tensor, w: torch.Tensor, fp64: bool = False) -> torch.Tensor:
        X = self.xpk(U, w, fp64=fp64)
        E = X.T @ X - (self.H64 if fp64 else self.H32)
        return (E * E).sum()

    @staticmethod
    def lam_h2_smooth(w: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
        # Proxy for 0.25 * sum_{r,c} (|sum_b w| + sum_b |w|)^2 using W ~ -sum_b w (or raw l1^2)
        s = torch.sqrt(w * w + eps * eps).sum(dim=1)
        return 0.25 * (s * s).sum()

    @torch.no_grad()
    def exact_error2(self, U: torch.Tensor, w: torch.Tensor) -> float:
        U64 = U.detach().to(torch.float64)
        U64 = U64 / U64.norm(dim=-1, keepdim=True)
        w64 = w.detach().to(torch.float64)
        return float(torch.sqrt(self.loss_e2sq(U64, w64, fp64=True)))

    @torch.no_grad()
    def exact_lam_h2_proxy(self, w: torch.Tensor) -> float:
        w64 = w.detach().to(torch.float64)
        return float(0.25 * (w64.abs().sum(dim=1) ** 2).sum())


def init_from_baseline_merge(R: int, B: int, C: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Merge Google's (65, 60, 60) baseline into R groups via spectral-energy balanced round-robin,
    then compress (B0, C0) -> (B, C) preserving low Lambda structure!"""
    samp = np.load(BASE / "data/official/sample_submission/dfthcsos/submission.npz", allow_pickle=False)
    U0 = np.asarray(samp["U"], dtype=np.float64)
    U0 /= np.linalg.norm(U0, axis=2, keepdims=True)
    w0 = np.asarray(samp["W"], dtype=np.float64)
    R0, B0, C0 = w0.shape
    Phi0 = U0[:, :, TRIL_I] * U0[:, :, TRIL_J] * VOIGT_SC[None, None, :]
    X0 = np.einsum("rbc,rbm->rcm", w0, Phi0)
    E_grp = np.sum(X0 * X0, axis=(1, 2))
    order = np.argsort(-E_grp)

    # Snake/round-robin partition of all 65 groups into R super-groups (balanced energy)
    buckets: list[list[int]] = [[] for _ in range(R)]
    for idx, g in enumerate(order):
        q, rem = divmod(idx, R)
        slot = rem if (q % 2 == 0) else (R - 1 - rem)
        buckets[slot].append(int(g))

    rng = np.random.default_rng(seed)
    U_out = np.zeros((R, B, N), dtype=np.float64)
    w_out = np.zeros((R, B, C), dtype=np.float64)

    for r in range(R):
        mem = buckets[r]
        # Stack all copies X_cat (len(mem)*C0, M_PAIRS) and take top-C SVD
        X_cat = np.concatenate([X0[g] for g in mem], axis=0)
        # Stack all candidate vectors U_cat (len(mem)*B0, N) weighted by their norm in w0
        U_cat = np.concatenate([U0[g] for g in mem], axis=0)
        imp_cat = np.concatenate([np.linalg.norm(w0[g], axis=1) for g in mem], axis=0)

        # SVD of X_cat to get top-C target matrices
        # Compute via smaller Gram X_cat @ X_cat.T if X_cat has fewer rows than M_PAIRS
        _, svals, Vt = np.linalg.svd(X_cat, full_matrices=False)
        Cc = min(C, len(svals))
        X_tgt = svals[:Cc, None] * Vt[:Cc]  # (Cc, M_PAIRS)

        # Pivoted Cholesky selection of B diverse, high-importance basis vectors from U_cat!
        top_k = min(len(U_cat), max(4 * B, 400))
        tidx = np.argsort(-imp_cat)[:top_k]
        Vp = U_cat[tidx]
        wp = imp_cat[tidx]
        Pp = (Vp @ Vp.T) ** 2
        dres = (wp ** 2) * np.diag(Pp)
        sel = []
        Lc = np.zeros((top_k, B), dtype=np.float64)
        for bi in range(B):
            piv = int(np.argmax(dres))
            if dres[piv] <= 1e-16:
                rem_idx = [j for j in range(top_k) if j not in sel]
                piv = rem_idx[0] if rem_idx else int(rng.integers(top_k))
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
            Ur += 0.015 * rng.normal(size=Ur.shape)
        Ur /= np.linalg.norm(Ur, axis=1, keepdims=True)
        U_out[r] = Ur

        Ph = Ur[:, TRIL_I] * Ur[:, TRIL_J] * VOIGT_SC[None, :]
        # Solve ridge LS for w_out[r, :, :Cc]
        ww = scipy.linalg.solve(Ph @ Ph.T + 1e-5 * np.eye(B), Ph @ X_tgt.T, assume_a="pos")
        w_out[r, :, :Cc] = ww

    return U_out, w_out


def init_from_spectral(data: dict, R: int, B: int, C: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Spectral top-(R*C) eigendecomposition initialization with energy-balanced grouping."""
    ev = data["evals_desc"]
    V = data["evecs_desc"]
    K = min(R * C, int(np.sum(ev > 0)))
    X_modes = np.zeros((K, N, N), dtype=np.float64)
    for k in range(K):
        v = V[:, k] * math.sqrt(float(ev[k]))
        mat = np.zeros((N, N), dtype=np.float64)
        mat[TRIL_I, TRIL_J] = v * INV_VOIGT
        X_modes[k] = mat + mat.T - np.diag(np.diag(mat))

    # Cluster modes into R groups by orbital energy profile
    profs = np.sum(X_modes * X_modes, axis=2)
    profs /= np.maximum(np.linalg.norm(profs, axis=1, keepdims=True), 1e-15)
    rng = np.random.default_rng(seed)
    ord_m = np.argsort(-np.linalg.norm(X_modes.reshape(K, -1), axis=1))
    seeds = [int(ord_m[0])]
    cents = [profs[seeds[0]].copy()]
    for _ in range(1, R):
        pool = ord_m[: min(K, max(R * 8, 120))]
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
        X_g = X_modes[idxs]
        vecs, ws = [], []
        for mat in X_g:
            evm, Vm = np.linalg.eigh(mat)
            for ie in np.argsort(-np.abs(evm))[: min(N, max(8, B // max(1, len(idxs)) + 6))]:
                if abs(evm[ie]) > 1e-5:
                    vecs.append(Vm[:, ie])
                    ws.append(abs(evm[ie]))
        Vp, wp = np.asarray(vecs), np.asarray(ws)
        top_m = min(len(Vp), max(5 * B, 500))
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
        U_out[r] = Ur
        Ph = Ur[:, TRIL_I] * Ur[:, TRIL_J] * VOIGT_SC[None, :]
        RHS = np.einsum("bp,cpq,bq->bc", Ur, X_g, Ur, optimize=True)
        w_out[r, :, : len(idxs)] = scipy.linalg.solve(Ph @ Ph.T + 1e-5 * np.eye(B), RHS, assume_a="pos")
    return U_out, w_out


def gpu_fit_continuous(
    tgt: GpuTarget,
    U0: np.ndarray,
    w0: np.ndarray,
    *,
    iters: int = 1200,
    lam_reg: float = 2e-8,
    tag: str = "cont",
    fp64_polish: int = 100,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fast RTX 5050 GPU L-BFGS continuous fit with mild L1^2 Lambda regularization."""
    t0 = time.time()
    U = torch.tensor(U0, dtype=torch.float32, device=DEV, requires_grad=True)
    w = torch.tensor(w0, dtype=torch.float32, device=DEV, requires_grad=True)
    opt = torch.optim.LBFGS(
        [U, w], lr=1.0, max_iter=50, history_size=25, line_search_fn="strong_wolfe",
        tolerance_grad=1e-12, tolerance_change=1e-16,
    )

    def closure():
        opt.zero_grad()
        Un = U / U.norm(dim=-1, keepdim=True)
        L = tgt.loss_e2sq(Un, w, fp64=False)
        if lam_reg > 0.0:
            L = L + lam_reg * tgt.lam_h2_smooth(w)
        L.backward()
        return L

    n_outer = max(1, iters // 50)
    best = (math.inf, None, None)
    for k in range(n_outer):
        opt.step(closure)
        if (k + 1) % max(1, n_outer // 6) == 0 or k == n_outer - 1:
            with torch.no_grad():
                Un = U / U.norm(dim=-1, keepdim=True)
            e2 = tgt.exact_error2(Un, w)
            lh2 = tgt.exact_lam_h2_proxy(w)
            if e2 < best[0]:
                best = (e2, Un.detach().cpu().numpy().astype(np.float64), w.detach().cpu().numpy().astype(np.float64))
            print(f"  [{tag}] cont {50*(k+1):4d}/{iters}: e2={e2*1e3:6.3f} mHa | lam_h2~{lh2:6.1f} ({time.time()-t0:4.1f}s)", flush=True)

    # Optional short FP64 polish on GPU for extra precision
    if fp64_polish > 0:
        U64 = torch.tensor(best[1], dtype=torch.float64, device=DEV, requires_grad=True)
        w64 = torch.tensor(best[2], dtype=torch.float64, device=DEV, requires_grad=True)
        opt64 = torch.optim.LBFGS(
            [U64, w64], lr=1.0, max_iter=fp64_polish, history_size=25, line_search_fn="strong_wolfe",
            tolerance_grad=1e-13, tolerance_change=1e-16,
        )

        def cl64():
            opt64.zero_grad()
            Un = U64 / U64.norm(dim=-1, keepdim=True)
            L = tgt.loss_e2sq(Un, w64, fp64=True)
            if lam_reg > 0.0:
                L = L + lam_reg * tgt.lam_h2_smooth(w64)
            L.backward()
            return L

        opt64.step(cl64)
        with torch.no_grad():
            Un = U64 / U64.norm(dim=-1, keepdim=True)
        e2 = tgt.exact_error2(Un, w64)
        if e2 < best[0]:
            best = (e2, Un.detach().cpu().numpy(), w64.detach().cpu().numpy())
        print(f"  [{tag}] FP64 polish: e2={best[0]*1e3:6.3f} mHa | lam_h2~{tgt.exact_lam_h2_proxy(w64):6.1f} ({time.time()-t0:4.1f}s)", flush=True)

    return best[1], best[2], best[0]


def gpu_w_refit(
    tgt: GpuTarget,
    U_fixed: np.ndarray,
    w_init: np.ndarray,
    *,
    iters: int = 200,
    lam_reg: float = 0.0,
    fp64: bool = False,
) -> tuple[np.ndarray, float]:
    """Ultra-fast GPU w-only L-BFGS refit (~0.3s in FP32, ~3s in FP64) with exact FP64 return."""
    dt = torch.float64 if fp64 else torch.float32
    Ut = torch.tensor(U_fixed, dtype=dt, device=DEV)
    Ut = Ut / Ut.norm(dim=-1, keepdim=True)
    sc = tgt.sc64 if fp64 else tgt.sc32
    H = tgt.H64 if fp64 else tgt.H32
    # Precompute Phi ONCE on GPU!
    Phi = (Ut[..., tgt.ti] * Ut[..., tgt.tj] * sc).detach()
    w = torch.tensor(w_init, dtype=dt, device=DEV, requires_grad=True)
    opt = torch.optim.LBFGS(
        [w], lr=1.0, max_iter=50, history_size=25, line_search_fn="strong_wolfe",
        tolerance_grad=1e-13, tolerance_change=1e-16,
    )

    def closure():
        opt.zero_grad()
        X = torch.bmm(w.transpose(1, 2), Phi).reshape(-1, M_PAIRS)
        E = X.T @ X - H
        L = (E * E).sum()
        if lam_reg > 0.0:
            L = L + lam_reg * tgt.lam_h2_smooth(w)
        L.backward()
        return L

    for _ in range(max(1, iters // 50)):
        opt.step(closure)
    e2 = tgt.exact_error2(Ut, w)
    return w.detach().cpu().numpy().astype(np.float64), e2


def gpu_qat_progressive_depth7(
    tgt: GpuTarget,
    U0: np.ndarray,
    w0: np.ndarray,
    perm: np.ndarray,
    edges: np.ndarray,
    *,
    brot: int = 7,
    gauge: str = "signed",
    lam_reg: float = 2e-8,
    anneal_iters: int = 400,
    pq_iters: int = 250,
    tag: str = "qat",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Stage 2B: Blazing 7-layer CUDA QAT-Givens annealing + damage-ordered progressive freezing!"""
    t0 = time.time()
    R, B, C = w0.shape
    half_scale = 1 << (brot - 1)
    inv_perm = np.argsort(perm)
    inv_perm_t = torch.tensor(inv_perm, dtype=torch.long, device=DEV)

    if gauge == "signed":
        q_lo, q_hi = -(half_scale >> 1), (half_scale >> 1) - 1
        th0, _ = encode_signed_gauge(U0.reshape(R * B, N), edges)
    else:
        q_lo, q_hi = 0, half_scale - 1
        th0, _ = encode_gauge_a(U0.reshape(R * B, N), edges)
    th_lo = math.pi * q_lo / half_scale
    th_hi = math.pi * q_hi / half_scale
    th0 = np.clip(th0, th_lo, th_hi)

    theta = torch.tensor(th0, dtype=torch.float32, device=DEV, requires_grad=True)
    w = torch.tensor(w0, dtype=torch.float32, device=DEV, requires_grad=True)
    inv_s2 = 1.0 / float(half_scale * half_scale)  # 1/4096 — properly scaled so gradient doesn't explode!

    for mu_lat, n_it in [(1e-4, anneal_iters // 2), (5e-4, anneal_iters // 2)]:
        if n_it <= 0:
            continue
        opt = torch.optim.LBFGS(
            [theta, w], lr=1.0, max_iter=50, history_size=20, line_search_fn="strong_wolfe",
            tolerance_grad=1e-12, tolerance_change=1e-16,
        )

        def cl_lat():
            opt.zero_grad()
            th_cl = torch.clamp(theta, th_lo, th_hi)
            U = decode_depth7_torch(th_cl, inv_perm_t).reshape(R, B, N)
            L = tgt.loss_e2sq(U, w, fp64=False)
            if lam_reg > 0.0:
                L = L + lam_reg * tgt.lam_h2_smooth(w)
            pen = (torch.sin(half_scale * th_cl) ** 2).sum() * inv_s2
            (L + mu_lat * pen).backward()
            return L + mu_lat * pen

        for _ in range(max(1, n_it // 50)):
            opt.step(cl_lat)
        with torch.no_grad():
            theta.clamp_(th_lo, th_hi)
            U = decode_depth7_torch(theta, inv_perm_t).reshape(R, B, N)
            e_c = tgt.exact_error2(U, w)
        print(f"  [{tag}] lat mu={mu_lat:.1e}: cont e2={e_c*1e3:6.3f} mHa ({time.time()-t0:4.1f}s)", flush=True)

    # Phase 2: Damage-ordered progressive freezing!
    fracs = [0.35, 0.60, 0.78, 0.89, 0.95, 0.98, 0.993, 1.0]
    th_cur = theta.detach().clone()
    w_cur = w.detach().clone()
    frozen = torch.zeros_like(th_cur, dtype=torch.bool)

    for frac in fracs:
        with torch.no_grad():
            q = th_cur * (half_scale / math.pi)
            q_round = torch.clamp(torch.round(q), float(q_lo), float(q_hi))
            dist = torch.abs(q - q_round)
            r_amp = torch.tensor(
                parent_amplitudes_np(th_cur.cpu().numpy().astype(np.float64), edges),
                dtype=torch.float32,
                device=DEV,
            )
            wn = (w_cur * w_cur).sum(dim=2).reshape(-1, 1)
            damage = (dist * r_amp) ** 2 * wn
            n_target = int(round(frac * th_cur.numel()))
            n_new = n_target - int(frozen.sum().item())
            if n_new > 0:
                cand = damage.clone()
                cand[frozen] = float("inf")
                idx = torch.topk(cand.flatten(), n_new, largest=False).indices
                fl = frozen.flatten().clone()
                fl[idx] = True
                frozen = fl.view_as(frozen)
                th_cur = torch.where(frozen, q_round * (math.pi / half_scale), th_cur)

        free_f = (~frozen).to(torch.float32)
        th_fix = th_cur.detach()
        th_free = th_cur.clone().requires_grad_(True)
        w_var = w_cur.clone().requires_grad_(True)
        params = [th_free, w_var] if frac < 1.0 else [w_var]
        opt = torch.optim.LBFGS(
            params, lr=1.0, max_iter=50, history_size=20, line_search_fn="strong_wolfe",
            tolerance_grad=1e-12, tolerance_change=1e-16,
        )

        def cl_pq():
            opt.zero_grad()
            th = th_fix * (1.0 - free_f) + torch.clamp(th_free, th_lo, th_hi) * free_f
            U = decode_depth7_torch(th, inv_perm_t).reshape(R, B, N)
            L = tgt.loss_e2sq(U, w_var, fp64=False)
            if lam_reg > 0.0:
                L = L + lam_reg * tgt.lam_h2_smooth(w_var)
            if frac < 1.0:
                L = L + 5e-4 * (((torch.sin(half_scale * th) ** 2) * free_f).sum() * inv_s2)
            L.backward()
            return L

        n_it = pq_iters if frac < 1.0 else 300
        for _ in range(max(1, n_it // 50)):
            opt.step(cl_pq)
        with torch.no_grad():
            th_cur = th_fix * (1.0 - free_f) + torch.clamp(th_free.detach(), th_lo, th_hi) * free_f
            w_cur = w_var.detach()
            U = decode_depth7_torch(th_cur, inv_perm_t).reshape(R, B, N)
            e2 = tgt.exact_error2(U, w_cur)
        print(f"  [{tag}] PQ frac={frac:5.3f}: e2={e2*1e3:6.3f} mHa | lam_h2~{tgt.exact_lam_h2_proxy(w_cur):6.1f} ({time.time()-t0:4.1f}s)", flush=True)

    th_np = th_cur.cpu().numpy().astype(np.float64)
    if gauge == "signed":
        words2 = signed_theta_to_words(th_np, brot=brot)
    else:
        words2 = np.clip(np.rint(th_np * (half_scale / math.pi)).astype(np.int32), 0, half_scale - 1)
    U_dec = decode_batch_fast(edges, words2, brot=brot).reshape(R, B, N)
    w_fin, e2_fin = gpu_w_refit(tgt, U_dec, w_cur.cpu().numpy().astype(np.float64), iters=250, lam_reg=lam_reg, fp64=True)
    print(f"  [{tag}] SNAPPED EXACT FP64 ({gauge}): e2={e2_fin*1e3:6.3f} mHa ({time.time()-t0:4.1f}s)", flush=True)
    return words2, U_dec, w_fin, e2_fin


def cpp_discrete_crack(
    tgt: GpuTarget,
    G_np: np.ndarray,
    words2_init: np.ndarray,
    w_init: np.ndarray,
    edges: np.ndarray,
    *,
    brot: int = 7,
    gauge: str = "signed",
    rounds: int = 12,
    lam_reg: float = 0.0,
    sa_rounds: int = 3,
    tag: str = "cd",
    save_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Stage 2C: Alternating libfemoco_fast.so C++20/AVX-512 discrete CD/SA <-> RTX 5050 GPU exact w-refit!"""
    R, B, C = w_init.shape
    t0 = time.time()
    gmode = 2 if gauge == "signed" else (1 if gauge == "gauge_a" else 0)
    solver = FemocoFastSolver(R, B, C, edges, G_np, brot=brot, gauge_mode=gmode, num_threads=3)
    solver.set_state(words2_init, w_init)
    e2_best = solver.exact_resync_error2()
    w2_best, w_best, U_best = solver.get_state()
    w2_best = w2_best.reshape(R * B, 75).copy()
    w_best = w_best.copy()
    U_best = U_best.copy()
    print(f"  [{tag}] C++ Discrete Start: e2={e2_best*1e3:6.4f} mHa", flush=True)

    tot_evals = 0
    for rd in range(rounds):
        t_rd = time.time()
        # 1. Fast leaf/mid sweep (nnz <= 600, radius=2) + full tree sweep (radius=1)!
        st1 = solver.sweep_2body(radius=2, temp=0.0, max_edge_nnz=600, w_steps=0, seed=100 + rd * 3)
        st2 = solver.sweep_2body(radius=1, temp=0.0, max_edge_nnz=3000, w_steps=0, seed=101 + rd * 3)
        tot_evals += st1["evals"] + st2["evals"]
        acc_cd = st1["accepted"] + st2["accepted"]

        # Every 3rd round: exhaustive [0..63] search on leaf edges (nnz <= 200)!
        if rd % 3 == 1:
            st_ex = solver.sweep_2body(radius=0, temp=0.0, max_edge_nnz=200, w_steps=0, seed=102 + rd * 3)
            tot_evals += st_ex["evals"]
            acc_cd += st_ex["accepted"]

        # Optional mild Simulated Annealing burst if CD stalled and we are still above 19.85 mHa!
        if acc_cd < 15 and rd < sa_rounds + 4 and e2_best > 0.0195:
            temp = (0.0005 * e2_best) ** 2 * 4.0  # tiny uphill tolerance to jump discrete ridges
            st_sa = solver.sweep_2body(radius=1, temp=temp, max_edge_nnz=600, w_steps=0, seed=900 + rd)
            st_cd2 = solver.sweep_2body(radius=1, temp=0.0, max_edge_nnz=3000, w_steps=0, seed=950 + rd)
            tot_evals += st_sa["evals"] + st_cd2["evals"]
            acc_cd += st_sa["accepted"] + st_cd2["accepted"]

        w2_cur, w_cur, U_cur = solver.get_state()
        e2_cd = solver.exact_resync_error2()

        # 2. RTX 5050 GPU exact w-refit!
        w_new, e2_w = gpu_w_refit(
            tgt, U_cur, w_cur, iters=200, lam_reg=lam_reg, fp64=(rd >= rounds - 2 or e2_cd < 0.0205)
        )
        solver.set_w(w_new)
        e2_exact = solver.exact_resync_error2()

        improved = e2_exact < e2_best - 1e-9
        if improved:
            e2_best = e2_exact
            w2_best = w2_cur.reshape(R * B, 75).copy()
            w_best = w_new.copy()
            U_best = U_cur.copy()
            if save_path is not None:
                np.savez(
                    save_path,
                    words2=w2_best,
                    w=w_best,
                    U=U_best,
                    tree_edges=edges,
                    brot=brot,
                    error2=e2_best,
                )
        print(
            f"  [{tag}] rd {rd+1:2d}/{rounds} ({time.time()-t_rd:4.1f}s): acc={acc_cd:4d} "
            f"e2_cd={e2_cd*1e3:6.4f} -> e2_w={e2_exact*1e3:6.4f} mHa (best={e2_best*1e3:6.4f} mHa | {tot_evals:,} evals)",
            flush=True,
        )
        if acc_cd == 0 and not improved:
            break

    solver.close()
    print(f"  [{tag}] FINISHED in {time.time()-t0:.1f}s | best exact FP64 error_2 = {e2_best*1e3:.4f} mHa ({tot_evals:,} discrete evals)", flush=True)
    return w2_best, U_best, w_best, e2_best


def gpu_varpro_init(
    tgt: GpuTarget, data: dict, R: int, B: int, C: int, *, seed: int = 0, varpro_iters: int = 250
) -> tuple[np.ndarray, np.ndarray]:
    """2-second RTX 5050 GPU Batched VarPro Spectral Initializer!
    Clusters top-(R*C) eigenmodes of G_target into R groups and fits all R groups simultaneously on GPU!"""
    t0 = time.time()
    ev, V = data["evals_desc"], data["evecs_desc"]
    K = min(R * C, int(np.sum(ev > 0)))
    Z_modes = V[:, :K] * np.sqrt(ev[:K])[None, :]  # (2926, K)

    # Fast GPU Quartimax localization in O(K) via orthogonal Cayley / Procrustes ascent (0.3s on RTX 5050!)
    # Expand Z_modes (2926, K) to symmetric (K, 76, 76) on GPU
    X_sym = torch.zeros((K, N, N), dtype=torch.float32, device=DEV)
    z_t = torch.tensor(Z_modes.T * INV_VOIGT[None, :], dtype=torch.float32, device=DEV)  # (K, 2926)
    X_sym[:, tgt.ti, tgt.tj] = z_t
    X_sym[:, tgt.tj, tgt.ti] = z_t
    M_flat = X_sym.reshape(K, N * N)
    # 30 steps of exact orthogonal Procrustes Quartimax: maximize sum M_flat^4 -> polar(M_flat @ (M_flat^3)^T)
    for _ in range(30):
        G_q = M_flat @ (M_flat * M_flat * M_flat).T  # (K, K)
        u_q, _, vh_q = torch.linalg.svd(G_q)
        Q = vh_q.T @ u_q.T
        M_flat = Q @ M_flat
    X_modes = M_flat.reshape(K, N, N).cpu().numpy().astype(np.float64)

    # Cluster K localized modes into R balanced groups of C modes by orbital support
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

    # Extract initial (U0, w0) and target X_tgt (R, C, 2926)
    U0 = np.zeros((R, B, N), dtype=np.float64)
    w0 = np.zeros((R, B, C), dtype=np.float64)
    X_tgt_np = np.zeros((R, C, M_PAIRS), dtype=np.float64)
    for r in range(R):
        idxs = groups[r]
        X_g = X_modes[idxs]
        Cc = len(idxs)
        X_tgt_np[r, :Cc] = X_g[:, TRIL_I, TRIL_J] * VOIGT_SC[None, :]
        vecs, ws = [], []
        for mat in X_g:
            evm, Vm = np.linalg.eigh(mat)
            for ie in np.argsort(-np.abs(evm))[: min(N, 12)]:
                if abs(evm[ie]) > 1e-5:
                    vecs.append(Vm[:, ie])
                    ws.append(abs(evm[ie]))
        orb_en = np.sum(X_g ** 2, axis=(0, 2))
        for p in np.argsort(-orb_en)[: min(N, 40)]:
            ep = np.zeros(N); ep[int(p)] = 1.0
            vecs.append(ep); ws.append(math.sqrt(float(orb_en[int(p)])) * 0.25 + 1e-4)
        Vp, wp = np.asarray(vecs), np.asarray(ws)
        top_m = min(len(Vp), max(5 * B, 500))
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
                sel.append(piv); dres[piv] = -1.0; continue
            sel.append(piv)
            col = (wp * wp[piv]) * Pp[:, piv]
            if bi > 0:
                col = col - Lc[:, :bi] @ Lc[piv, :bi]
            Lc[:, bi] = col / math.sqrt(max(1e-18, float(col[piv])))
            dres = np.maximum(0.0, dres - Lc[:, bi] ** 2); dres[piv] = -1.0
        Ur = Vp[sel].copy()
        if seed > 0:
            Ur += 0.01 * rng.normal(size=Ur.shape)
        Ur /= np.linalg.norm(Ur, axis=1, keepdims=True)
        U0[r] = Ur
        Ph = Ur[:, TRIL_I] * Ur[:, TRIL_J] * VOIGT_SC[None, :]
        w0[r, :, :Cc] = scipy.linalg.solve(Ph @ Ph.T + 1e-5 * np.eye(B), Ph @ X_tgt_np[r, :Cc].T, assume_a="pos")

    # Batched GPU quadratic refinement across ALL R groups simultaneously (~1.5s on RTX 5050!)
    if varpro_iters > 0:
        X_tgt = torch.tensor(X_tgt_np, dtype=torch.float32, device=DEV)
        Ut = torch.tensor(U0, dtype=torch.float32, device=DEV, requires_grad=True)
        wt = torch.tensor(w0, dtype=torch.float32, device=DEV, requires_grad=True)
        opt = torch.optim.LBFGS(
            [Ut, wt], lr=1.0, max_iter=50, history_size=20, line_search_fn="strong_wolfe",
            tolerance_grad=1e-12, tolerance_change=1e-16,
        )

        def cl_vp():
            opt.zero_grad()
            Un = Ut / Ut.norm(dim=-1, keepdim=True)
            Phi = Un[..., tgt.ti] * Un[..., tgt.tj] * tgt.sc32
            E = torch.bmm(wt.transpose(1, 2), Phi) - X_tgt
            L = (E * E).sum() + 1e-7 * tgt.lam_h2_smooth(wt)
            L.backward()
            return L

        for _ in range(max(1, varpro_iters // 50)):
            opt.step(cl_vp)
        with torch.no_grad():
            Un = Ut / Ut.norm(dim=-1, keepdim=True)
            U0 = Un.cpu().numpy().astype(np.float64)
            w0 = wt.cpu().numpy().astype(np.float64)

    e0 = tgt.exact_error2(torch.tensor(U0, device=DEV), torch.tensor(w0, device=DEV))
    lh2 = tgt.exact_lam_h2_proxy(torch.tensor(w0, device=DEV))
    print(f"  [GPU VARPRO ({R},{B},{C})] {time.time()-t0:.2f}s | exact e2={e0*1e3:.3f} mHa | lam_h2~{lh2:.1f}", flush=True)
    return U0, w0


def run_shape(
    data: dict,
    tgt: GpuTarget,
    R: int,
    B: int,
    C: int,
    *,
    init_mode: str = "baseline",
    tree_mode: str = "priority",
    gauge: str = "signed",
    lam_reg: float = 2e-8,
    cont_iters: int = 1200,
    anneal_iters: int = 400,
    pq_iters: int = 250,
    cd_rounds: int = 12,
    seed: int = 0,
    tag: str | None = None,
    resume_cont: str | None = None,
) -> dict:
    ckpt_dir = HERE / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tag = tag or f"R{R}_B{B}_C{C}_{init_mode}_{tree_mode}_{gauge}_s{seed}"
    if tree_mode == "priority":
        perm = priority_perm(data["G"])
    elif tree_mode == "corr":
        perm = correlation_perm(data["G"])
    else:
        perm = np.arange(N, dtype=np.int64)
    edges = balanced_depth7_tree(perm)

    print("=" * 90)
    print(f"[LAUNCH] {tag} | shape=({R},{B},{C}) A={N+R*B} RC={R*C} gauge={gauge} lam_reg={lam_reg:.1e}")
    print("=" * 90, flush=True)

    if resume_cont and Path(resume_cont).is_file():
        z = np.load(resume_cont, allow_pickle=False)
        U_c, w_c = z["U"], z["w"]
        e2_c = tgt.exact_error2(torch.tensor(U_c, device=DEV), torch.tensor(w_c, device=DEV))
        print(f"  [{tag}] Resumed continuous ckpt {resume_cont}: e2={e2_c*1e3:.3f} mHa", flush=True)
    else:
        if init_mode == "varpro":
            U0, w0 = gpu_varpro_init(tgt, data, R, B, C, seed=seed, varpro_iters=250)
        elif init_mode == "baseline":
            U0, w0 = init_from_baseline_merge(R, B, C, seed=seed)
        else:
            U0, w0 = init_from_spectral(data, R, B, C, seed=seed)
        e0 = tgt.exact_error2(torch.tensor(U0, device=DEV), torch.tensor(w0, device=DEV))
        print(f"  [{tag}] Initial ({init_mode}): e2={e0*1e3:.3f} mHa", flush=True)
        U_c, w_c, e2_c = gpu_fit_continuous(
            tgt, U0, w0, iters=cont_iters, lam_reg=lam_reg, tag=tag, fp64_polish=100
        )
        np.savez(ckpt_dir / f"{tag}_cont.npz", U=U_c, w=w_c, tree_edges=edges, perm=perm, error2=e2_c)

    words2_q, U_q, w_q, e2_q = gpu_qat_progressive_depth7(
        tgt, U_c, w_c, perm, edges, brot=7, gauge=gauge, lam_reg=lam_reg,
        anneal_iters=anneal_iters, pq_iters=pq_iters, tag=tag,
    )
    save_disc = ckpt_dir / f"{tag}_b7_disc.npz"
    np.savez(save_disc, words2=words2_q, w=w_q, U=U_q, tree_edges=edges, perm=perm, brot=7, gauge=gauge, error2=e2_q)

    cd_lam = 0.0 if e2_q > 0.0192 else lam_reg
    words2_f, U_f, w_f, e2_f = cpp_discrete_crack(
        tgt, data["G"], words2_q, w_q, edges, brot=7, gauge=gauge, rounds=cd_rounds,
        lam_reg=cd_lam, tag=tag, save_path=save_disc,
    )

    W0 = -np.sum(w_f, axis=1)
    h1p = data["h1_base"] - np.einsum("rc,rcpq->pq", W0, reconstruct_x(U_f, w_f))
    h1p = 0.5 * (h1p + h1p.T)
    ev1, V1 = np.linalg.eigh(h1p)
    gmode = 2 if gauge == "signed" else 1
    if gauge == "signed":
        th1, _ = encode_signed_gauge(V1.T, edges)
        w1_init = signed_theta_to_words(th1, brot=7)
    else:
        th1, _ = encode_gauge_a(V1.T, edges)
        w1_init = np.clip(np.rint(th1 * 64.0 / math.pi).astype(np.int32), 0, 63)
    w1_opt, _, e1_cpp, _ = optimize_1body_fast(
        edges, h1p, ev1, w1_init, brot=7, gauge_mode=gmode, n_sweeps=6, exhaustive=True, do_pair_flips=True
    )
    words_all = np.vstack([w1_opt, words2_f])
    m_off = evaluate_dfthc_angle_words(
        words_all, w_f, W0, data["S"], data["beta1"], data["ref"],
        brot=7, tree_edges=edges, energy_upper=UPPER_ENERGY,
    )
    print(
        f"  [OFFICIAL CHECK {tag}] e1={m_off['error_1']*1e3:.4f} mHa | e2={m_off['error_2']*1e3:.4f} mHa | "
        f"Lam={m_off['Lambda']:.2f} | E_gap={m_off['E_gap']:.4f} | lam_eff={m_off['lambda_eff']:.3f} | "
        f"PASS_E2={m_off['error_2'] <= 0.020}",
        flush=True,
    )
    np.savez(
        save_disc,
        words_all=words_all, words1=w1_opt, words2=words2_f,
        w=w_f, W=W0, U=U_f, tree_edges=edges, perm=perm, brot=7, gauge=gauge,
        error1=m_off["error_1"], error2=m_off["error_2"],
        Lambda=m_off["Lambda"], E_gap=m_off["E_gap"], lambda_eff=m_off["lambda_eff"],
    )
    return {
        "tag": tag, "R": R, "B": B, "C": C, "gauge": gauge,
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
    ap.add_argument("--init", choices=("varpro", "baseline", "spectral"), default="varpro")
    ap.add_argument("--tree", choices=("priority", "natural", "corr"), default="priority")
    ap.add_argument("--gauge", choices=("signed", "gauge_a"), default="signed")
    ap.add_argument("--lam-reg", type=float, default=2e-8)
    ap.add_argument("--cont-iters", type=int, default=1200)
    ap.add_argument("--anneal-iters", type=int, default=400)
    ap.add_argument("--pq-iters", type=int, default=250)
    ap.add_argument("--cd-rounds", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", type=str, default=None)
    ap.add_argument("--resume-cont", type=str, default=None)
    args = ap.parse_args()

    data = load_femoco_data()
    tgt = GpuTarget(data["G"])
    res = run_shape(
        data, tgt, args.R, args.B, args.C,
        init_mode=args.init, tree_mode=args.tree, gauge=args.gauge, lam_reg=args.lam_reg,
        cont_iters=args.cont_iters, anneal_iters=args.anneal_iters,
        pq_iters=args.pq_iters, cd_rounds=args.cd_rounds,
        seed=args.seed, tag=args.tag, resume_cont=args.resume_cont,
    )
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
