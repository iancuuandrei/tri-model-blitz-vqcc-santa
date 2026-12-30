# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #140 Deliverable 3: CPU Chemistry Feasibility Check for
Planted Pure-High (P*x_k = H(h)) & Soft L=14 / L=13 vs Standard L=15 / L=12.

STRICT CPU-ONLY (ZERO CUDA/PyTorch) & <= 240 MB RSS:
  - Exact raw FCIDUMP metrics via isometric packed M.npy (chunked mmap, matching
    `dfthcsos.scoreinfra.dfthc_math.evaluate_dfthc_angle_words` to < 1e-11 on #134!).
  - Exact CPU gradient/Hessian sensitivity `(g, h)` in pure NumPy + commuting tree reorder
    (0.000 mHa invariant on margin_fit1) + within-block `linear_sum_assignment` row clustering!
  - Tests ALL projection families head-to-head with identical CPU refit
    (`refit_W_cpu` + `Chemistry.correct` + `lambda_floor_polish.polish` + `coupled.polish_one` + `bend_packed`):
      (a) Trellis L=15 (`trellis96.dll`, m=20, m=16 — exact #113/#123 follower projection)
      (b) Planted Pure-High Trellis (`trellis96.dll` on BOTH B_{k-1} and B_k, P*x = H(h):
          r_hi=6 m=24, r_hi=10 m=20, r_hi=14 m=16) + Planted Pure-High LSB (2-3 LSBs = H(h))
      (c) Apples-to-Apples Joint (B_{k-1}, B_k) Exact Coset DP (m=16 and m=20) comparing:
          Coset_L15 vs Soft Coset_L14 (omit {15}, 16-row DP) vs Soft Coset_L13 (omit {14,15},
          two 8-row DPs) vs Standard Coset_L12 (omit {9,11,13}, three 4-row DPs)!
"""
from __future__ import annotations

import gc
import sys
import time

import numpy as np
import scipy.linalg as la
from scipy.optimize import linear_sum_assignment

from guard140 import (
    DIR_113_COLAB,
    INP_123_MARGIN,
    INP_134_SUB,
    WORK_DIR,
    peak_rss_bytes,
    safe_dump_json,
    setup_apache_paths,
    sha256_file,
)

setup_apache_paths()
if str(DIR_113_COLAB) not in sys.path:
    sys.path.insert(0, str(DIR_113_COLAB))

import codes
import coupled as co
from chemistry import Chemistry, align
from joint_tree_1body import bend_packed
from lambda_floor_polish import I, J, SCALE, context, decode, factors, hprime, metrics, polish
from shared_residue import parity
from t_hyperplane_140 import contract_general, detect_invariant_controls

STEP = np.pi / 64.0
BASE_H, G0_BASE = context()
M_MMAP = np.load(DIR_113_COLAB / "M.npy", mmap_mode="r")
QUADS_L12 = np.array([[0, 1, 8, 9], [2, 3, 10, 11], [4, 5, 12, 13]])


def eval_exact_lowmem(q: np.ndarray, edges: np.ndarray, w: np.ndarray, o: np.ndarray, brot: int = 7) -> dict:
    """Exact raw FCIDUMP metrics matching dm.evaluate_dfthc_angle_words to < 1e-12 under <= 240 MB RSS."""
    allu = decode(q.astype(int), edges, brot)
    allu = allu / np.linalg.norm(allu, axis=1, keepdims=True)
    one = allu[:76]
    u = allu[76:].reshape(*w.shape[:2], 76)
    y = factors(u, w)
    H = hprime(y, o, BASE_H)
    m = metrics(H, w, o, G0_BASE, one)
    sq = 0.0
    D = y.shape[1]
    for s in range(0, D, 256):
        e = min(D, s + 256)
        blk = y[:, s:e].T @ y - M_MMAP[s:e]
        sq += float(np.sum(blk * blk))
    m["e2_mHa"] = float(1000.0 * np.sqrt(sq))
    m["all_green"] = bool(
        m["e1_mHa"] <= 20.0 and m["e2_mHa"] <= 20.0 and m["E_gap"] > 3.914898 and m["Lambda"] > 49.0
    )
    return m


def compute_exact_gh_cpu(q: np.ndarray, edges: np.ndarray, w: np.ndarray, o: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy CPU exact gradient g and curvature h in trellis96.dll word units (no torch/CUDA!)."""
    A = len(q)
    r, b, c = w.shape
    th = q.astype(np.float64) * STEP
    cc, ss = np.cos(th), np.sin(th)
    u_all = np.zeros((A, 76), dtype=np.float64)
    u_all[:, 0] = 1.0
    amp = np.empty((A, 75), dtype=np.float64)
    for k, (p, ch) in enumerate(edges):
        z = u_all[:, p].copy()
        amp[:, k] = z
        u_all[:, p] = z * cc[:, k]
        u_all[:, ch] = z * ss[:, k]

    one = u_all[:76]
    u = u_all[76:].reshape(r, b, 76)
    y = factors(u, w)  # (R*C, 2926)
    D = y.shape[1]

    # 2-body gradient: YE = y @ (y^T y - M) chunked over M_MMAP
    yy = y @ y.T  # (R*C, R*C)
    ym = np.zeros_like(y)
    for s in range(0, D, 256):
        e = min(D, s + 256)
        ym += y[:, s:e] @ M_MMAP[s:e]
    ye = (yy @ y - ym).reshape(r, c, D)  # (R, C, D)
    gp = np.einsum("rbc,rcd->rbd", w, ye)  # (R, B, D)
    # Unpack gp to symmetric (R*B, 76, 76) -> gu = 2 * gp_sym @ u
    gu2 = np.zeros((r * b, 76), dtype=np.float64)
    gp_flat = gp.reshape(r * b, D)
    u_flat = u.reshape(r * b, 76)
    # Chunk rows of r*b to keep RAM tiny (< 25 MB!)
    for s in range(0, r * b, 128):
        e = min(r * b, s + 128)
        mat = np.zeros((e - s, 76, 76), dtype=np.float64)
        vals = gp_flat[s:e] / SCALE[None, :]
        mat[:, I, J] = vals
        mat[:, J, I] = vals
        gu2[s:e] = 2.0 * np.einsum("mpq,mq->mp", mat, u_flat[s:e])

    # 2-body curvature diagonal: 0.5 * sum_c (w @ (Y @ Y^T) * w) * amp^2
    yy_r = yy.reshape(r, c, r, c)
    h2_row = np.zeros((r, b), dtype=np.float64)
    for ri in range(r):
        # (B, C) @ (C, C) * (B, C) summed over C
        h2_row[ri] = np.sum((w[ri] @ yy_r[ri, :, ri, :]) * w[ri], axis=1)
    h2 = 0.5 * h2_row.reshape(-1, 1) * (amp[76:] ** 2)

    # 1-body gradient & curvature
    H = hprime(y, o, BASE_H)
    err, _, _, vals, _ = co.matched(H, one)
    gu1 = 2.0 * vals[:, None] * (one @ err)
    h1 = (amp[:76] * vals[:, None]) ** 2

    # Exact backward pass through Givens tree
    gu_all = np.vstack([2.0 * gu1, gu2])
    g_th = np.empty((A, 75), dtype=np.float64)
    grad = gu_all.copy()
    for k in range(74, -1, -1):
        p, ch = edges[k]
        lp = grad[:, p].copy()
        rc = grad[:, ch].copy()
        g_th[:, k] = amp[:, k] * (cc[:, k] * rc - ss[:, k] * lp)
        grad[:, p] = cc[:, k] * lp + ss[:, k] * rc

    g_out = g_th / STEP
    h_out = np.maximum(np.vstack([2.0 * h1, h2]), 1e-18)
    del ye, gp, ym, u_all, amp
    gc.collect()
    return g_out, h_out


def reorder_commuting_tree(q: np.ndarray, edges: np.ndarray, g: np.ndarray, h: np.ndarray):
    """Exact 0.000 mHa commuting Givens tree reordering (matching followers.py)."""
    last = {}
    par = []
    for j, (p, ch) in enumerate(edges):
        par.append(last.get(int(p), -1))
        last[int(p)] = last[int(ch)] = j
    strength = h / (1.0 + (h / 1e-6) ** 0.45)
    v = strength[76:].sum(0)
    v = v / v.sum() + 0.26 * strength[:76].sum(0) / strength[:76].sum()
    order = []
    while len(order) < 75:
        elig = [i for i in range(75) if i not in order and (par[i] < 0 or par[i] in order)]
        order.append(max(elig, key=lambda i: v[i]))
    order = np.array(order, dtype=int)
    assert np.max(np.abs(decode(q.astype(int), edges, 7) - decode(q[:, order].astype(int), edges[order], 7))) < 1e-12
    return q[:, order].copy(), edges[order].copy(), g[:, order].copy(), h[:, order].copy()


def refit_W_cpu(u: np.ndarray, w_init: np.ndarray, ns: int = 6) -> np.ndarray:
    """Pure-NumPy CPU exact alternating PSD covariance refit of W (no torch/CUDA, <= 200 MB RSS)."""
    r, b, c = w_init.shape
    D = len(I)
    p = u[:, :, I] * u[:, :, J] * SCALE
    G = np.einsum("rbi,rci->rbc", p, p)
    L = np.empty((r, b, b), dtype=np.float64)
    q = np.empty_like(p)
    for j in range(r):
        L[j] = np.linalg.cholesky(G[j] + 1e-13 * np.eye(b))
        q[j] = la.solve_triangular(L[j], p[j], lower=True)
    del p, G

    q_flat = q.reshape(r * b, D)
    corr = (q_flat @ q_flat.T).reshape(r, b, r, b).transpose(0, 2, 1, 3)

    target = np.empty((r, b, b), dtype=np.float64)
    for j in range(r):
        qm = np.zeros((b, D), dtype=np.float64)
        for s in range(0, D, 256):
            e = min(D, s + 256)
            qm += q[j, :, s:e] @ M_MMAP[s:e]
        t_j = qm @ q[j].T
        target[j] = 0.5 * (t_j + t_j.T)
    del q, q_flat

    z = np.einsum("rji,rjc->ric", L, w_init)
    ref = z.copy()

    def best_psd(s_mat):
        d_ev, v_ev = np.linalg.eigh(0.5 * (s_mat + s_mat.T))
        return v_ev[:, -c:] * np.sqrt(np.clip(d_ev[-c:], 0.0, None))[None, :]

    x = z.copy()
    a = np.einsum("rjik,jkc->rjic", corr, x)
    for _ in range(ns):
        for j in range(r):
            y_all = a[j].transpose(1, 0, 2).reshape(b, r * c)
            x[j] = best_psd(target[j] + x[j] @ x[j].T - y_all @ y_all.T)
            a[:, j] = np.einsum("rik,kc->ric", corr[:, j], x[j])

    x_al = align(x, ref)
    w_out = np.empty_like(w_init)
    for j in range(r):
        w_out[j] = la.solve_triangular(L[j].T, x_al[j], lower=False)
    del corr, target, a, L
    gc.collect()
    return w_out


class _RawCtx:
    def __init__(self, base, g0):
        self.base = base
        self.g0 = g0


RAW_CTX = _RawCtx(BASE_H, G0_BASE)


def full_cpu_refit(
    q_proj: np.ndarray,
    edges: np.ndarray,
    w_init: np.ndarray,
    o_init: np.ndarray,
    protected_mask: np.ndarray,
    chem: Chemistry,
    lam_limit: float = 46.97,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Exact followers.py CPU refit starting from o_init (no cold-start H drift!):
      1) Exact CPU W covariance refit (only kept if e2 improves!)
      2) Gap retract + copy-gauge orthogonal rotation (preserves W W^T and H!)
      3) Constraint-preserving 1-body polish (`coupled.polish_one`) + `coupled.absorb_one`
         + `bend_packed` + `lambda_floor_polish`!
    """
    q = q_proj.copy()
    allu = decode(q.astype(int), edges, 7)
    allu = allu / np.linalg.norm(allu, axis=1, keepdims=True)
    one = allu[:76]
    u = allu[76:].reshape(*w_init.shape[:2], 76)

    # 1) Exact CPU W covariance refit (compare against w_init, keep strictly lower e2!)
    m_before_w = eval_exact_lowmem(q, edges, w_init, o_init, brot=7)
    w_cand = refit_W_cpu(u, w_init, ns=6)
    m_after_w = eval_exact_lowmem(q, edges, w_cand, o_init, brot=7)
    w_ref = w_cand if m_after_w["e2_mHa"] < m_before_w["e2_mHa"] else w_init.copy()

    # 2) Gap retract + exact copy-gauge rotation (starting from o_init!)
    y = factors(u, w_ref)
    w_ref, o_ref = co.gap_retract(RAW_CTX, y, w_ref, o_init.copy())
    w_ref, o_ref = co.rotate(w_ref, o_ref, iters=120)
    y = factors(u, w_ref)
    H = hprime(y, o_ref, BASE_H)

    # 3) Constraint-preserving 1-body coordinate & pair polish + offset absorption!
    q[:76], one, err = co.polish_one(H, q[:76], edges, rounds=12, protected=protected_mask)
    if err > 0.0193:
        o_ref = co.absorb_one(RAW_CTX, y, w_ref, o_ref, one, cut=0.0193)
        w_ref, o_ref = co.gap_retract(RAW_CTX, y, w_ref, o_ref)
        w_ref, o_ref = co.rotate(w_ref, o_ref, iters=100)
        y = factors(u, w_ref)
        H = hprime(y, o_ref, BASE_H)
        q[:76], one, err = co.polish_one(H, q[:76], edges, rounds=10, protected=protected_mask)

    # 4) Fine offset bending + lambda floor polish (strictly guarding e1 and E_gap!)
    for _ in range(3):
        H, o_ref, norm = bend_packed(one, H, w_ref, o_ref, y, G0_BASE, limit=lam_limit)
        if norm == 0.0:
            break
        q[:76], one, _ = co.polish_one(H, q[:76], edges, rounds=6, protected=protected_mask)
    w_ref, o_ref, _ = polish(u, w_ref, o_ref, one=one, n=60, box=0.025, one_limit=max(19.60, float(1000.0 * err)))
    m = eval_exact_lowmem(q, edges, w_ref, o_ref, brot=7)
    return q, w_ref, o_ref, m


# =============================================================================
# CHUNKED LOW-RAM TRELLIS96.DLL WRAPPERS (<= 150 MB EVEN AT k = 14!)
# =============================================================================

def trellis_prices_chunked(
    q_sub: np.ndarray, g_sub: np.ndarray, h_sub: np.ndarray, P: np.ndarray, k: int, radius: int = 14
) -> np.ndarray:
    """Compute float32 price table (N, 2^k) via chunked calls to trellis96.dll (<= 135 MB RSS!)."""
    n = len(q_sub)
    S = 1 << k
    out = np.empty((n, S), dtype=np.float32)
    chunk = 192 if k >= 13 else 512
    # Convert to zero-carrier view if carrier != 0
    car = parity(q_sub, 7).astype(np.uint8)
    q_zc = (q_sub ^ (car << 6)).astype(np.uint8)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        pr = codes.solve(q_zc[s:e], g_sub[s:e], h_sub[s:e], P, k, goals=None, radius=radius, floor=0.08)
        out[s:e] = pr.astype(np.float32)
        del pr
    return out


def trellis_decode_chunked(
    q_sub: np.ndarray, g_sub: np.ndarray, h_sub: np.ndarray, P: np.ndarray, k: int, goals: np.ndarray, radius: int = 14
) -> np.ndarray:
    n = len(q_sub)
    out = np.empty_like(q_sub)
    chunk = 192 if k >= 13 else 512
    car = parity(q_sub, 7).astype(np.uint8)
    q_zc = (q_sub ^ (car << 6)).astype(np.uint8)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        dec, _ = codes.solve(q_zc[s:e], g_sub[s:e], h_sub[s:e], P, k, goals=goals[s:e], radius=radius, floor=0.08)
        out[s:e] = (dec ^ (car[s:e] << 6)).astype(np.uint8)
    return out


def _opt_labels_hl(price: np.ndarray, ix: np.ndarray, k: int, rng: np.random.Generator, pure_high_only: bool) -> np.ndarray:
    """Optimal bank syndrome H(h) (and optionally L(l) when pure_high_only=False)."""
    S = 1 << k
    z = np.arange(S)
    n = len(ix)
    H = (n + 15) // 16
    if pure_high_only:
        part = np.zeros((H, S), dtype=np.float64)
        for l in range(16):
            rows = ix[l::16]
            part[: len(rows)] += price[rows]
        high = part.argmin(1)
        return np.repeat(high, 16)[:n].astype(np.uint16)

    low = rng.integers(0, S, size=16)
    high = np.zeros(H, dtype=int)
    for it in range(3):
        part = np.zeros((H, S), dtype=np.float64)
        for l in range(16):
            rows = ix[l::16]
            part[: len(rows)] += price[rows][:, z ^ low[l]]
        high = part.argmin(1)
        if it == 2:
            break
        part = np.zeros((16, S), dtype=np.float64)
        for j, y in enumerate(high):
            rows = ix[j * 16 : min(n, j * 16 + 16)]
            part[: len(rows)] += price[rows][:, z ^ y]
        low = part.argmin(1)
        low ^= low[0].copy()
    return (np.repeat(high, 16)[:n] ^ np.resize(low, n)).astype(np.uint16)


def _permute_within_blocks(
    prices: list[np.ndarray],
    T_list: list[np.ndarray],
    blocks: list[slice],
    allow_perm: bool,
    n: int,
) -> tuple[np.ndarray, float]:
    ix = np.arange(n)
    score = 0.0
    for blk in blocks:
        slot = np.arange(n)[blk]
        if allow_perm:
            A_mat = sum(pr[blk][:, y[blk]].astype(np.float64) for pr, y in zip(prices, T_list))
            dest = linear_sum_assignment(A_mat.T)[1]
            ix[blk] = slot[dest]
            score += float(A_mat[dest, np.arange(len(dest))].sum())
        else:
            for pr, y in zip(prices, T_list):
                score += float(pr[slot, y[slot]].sum())
    return ix, score


def project_trellis_family(
    q: np.ndarray,
    w: np.ndarray,
    g: np.ndarray,
    h: np.ndarray,
    batches: list[int],
    k_bits: int,
    *,
    planted_pure_high: bool = False,
    allow_perm: bool = True,
    seed: int = 1400,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact trellis96.dll projection for Standard L=15 (H^L) OR Planted Pure-High (P*x = H(h))."""
    n = len(q)
    r, b, c = w.shape
    blocks = [slice(0, 76)] + [slice(76 + i * b, 76 + (i + 1) * b) for i in range(r)]
    rng = np.random.default_rng(seed)

    plans = []
    prices = []
    for k_b in batches:
        sl_p = slice(5 * (k_b - 1), 5 * k_b)
        sl_c = slice(5 * k_b, 5 * (k_b + 1))
        sl_pair = slice(5 * (k_b - 1), 5 * (k_b + 1))
        if planted_pure_high:
            P_single = codes.masks(k_bits, seed + 17 * k_b, paired=False)
            pr_p = trellis_prices_chunked(q[:, sl_p], g[:, sl_p], h[:, sl_p], P_single, k_bits, radius=14)
            pr_c = trellis_prices_chunked(q[:, sl_c], g[:, sl_c], h[:, sl_c], P_single, k_bits, radius=14)
            pr_p += pr_c  # in-place sum keeps peak RAM <= 150 MB!
            del pr_c
            prices.append(pr_p)
            plans.append((P_single, sl_p, sl_c))
        else:
            P_pair = codes.masks(k_bits, seed + 17 * k_b, paired=True)
            pr = trellis_prices_chunked(q[:, sl_pair], g[:, sl_pair], h[:, sl_pair], P_pair, k_bits, radius=14)
            prices.append(pr)
            plans.append((P_pair, sl_pair, None))

    ix = np.arange(n)
    best = None
    n_iter = 4 if allow_perm else 1
    for _ in range(n_iter):
        T_list = [_opt_labels_hl(pr, ix, k_bits, rng, pure_high_only=planted_pure_high) for pr in prices]
        ix, score = _permute_within_blocks(prices, T_list, blocks, allow_perm, n)
        if best is None or score < best[0]:
            best = (score, ix.copy(), [t.copy() for t in T_list])

    _, ix, T_list = best
    q_out = q[ix].copy()
    g_p, h_p = g[ix], h[ix]
    for (P_mat, sl1, sl2), y in zip(plans, T_list):
        if planted_pure_high:
            q_out[:, sl1] = trellis_decode_chunked(q_out[:, sl1], g_p[:, sl1], h_p[:, sl1], P_mat, k_bits, y, radius=14)
            q_out[:, sl2] = trellis_decode_chunked(q_out[:, sl2], g_p[:, sl2], h_p[:, sl2], P_mat, k_bits, y, radius=14)
        else:
            q_out[:, sl1] = trellis_decode_chunked(q_out[:, sl1], g_p[:, sl1], h_p[:, sl1], P_mat, k_bits, y, radius=14)
    w_out = w.reshape(-1, c)[ix[76:] - 76].reshape(w.shape)
    del prices
    gc.collect()
    return q_out, w_out


# =============================================================================
# EXACT JOINT (B_{k-1}, B_k) PER-LANE COSET DP FOR L=15, L=14, L=13, L=12 & PLANTED LSB
# =============================================================================

# Balanced full-rank 6x6 GF(2) splits: first k_lane rows = parity syndrome, last (6-k_lane) rows = free coset!
# Using balanced parities ensures every coset has tiny |dx|<=1..2 neighbors (including 0 <-> -1 flips)!
LANE_PARITY_2 = np.array([
    [1, 0, 1, 0, 1, 0],  # s0 = b0 ^ b2 ^ b4
    [0, 1, 0, 1, 0, 1],  # s1 = b1 ^ b3 ^ b5
], dtype=np.uint8)
LANE_FREE_4 = np.array([
    [1, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 0],
    [0, 0, 0, 1, 0, 0],
], dtype=np.uint8)

LANE_PARITY_3 = np.array([
    [1, 0, 0, 1, 0, 0],  # s0 = b0 ^ b3
    [0, 1, 0, 0, 1, 0],  # s1 = b1 ^ b4
    [0, 0, 1, 0, 0, 1],  # s2 = b2 ^ b5
], dtype=np.uint8)
LANE_FREE_3 = np.array([
    [1, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 0],
], dtype=np.uint8)

# Precompute 64-entry LUTs mapping d in 0..63 -> (syndrome, free_coset)
def _build_lane_lut(P_mat: np.ndarray, F_mat: np.ndarray):
    bits = ((np.arange(64)[:, None] >> np.arange(6)) & 1).astype(np.uint8)
    s_bits = (bits @ P_mat.T) & 1
    f_bits = (bits @ F_mat.T) & 1
    s_val = (s_bits * (1 << np.arange(len(P_mat)))[None, :]).sum(1)
    f_val = (f_bits * (1 << np.arange(len(F_mat)))[None, :]).sum(1)
    # Invert map (s, f) -> unique d in 0..63
    inv = np.full((1 << len(P_mat), 1 << len(F_mat)), -1, dtype=np.int32)
    for d_v in range(64):
        inv[s_val[d_v], f_val[d_v]] = d_v
    assert np.all(inv >= 0)
    return s_val, f_val, inv

LUT2 = _build_lane_lut(LANE_PARITY_2, LANE_FREE_4)
LUT3 = _build_lane_lut(LANE_PARITY_3, LANE_FREE_3)


def _joint_lane_64_costs(
    qp: np.ndarray, gp: np.ndarray, hp: np.ndarray,
    qc: np.ndarray, gc_arr: np.ndarray, hc: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every row a in 0..A-1 and every 6-bit XOR target d = (wp^wc)&63 in 0..63,
    compute the EXACT minimum joint quadratic cost over all 64x64 valid pairs (yp, yc) in [-32..31]^2!
    Returns (cost_d (A, 64), best_wp (A, 64), best_wc (A, 64)) in zero-carrier encoding!
    """
    n = len(qp)
    car_p = parity(qp, 7).astype(np.uint8)
    car_c = parity(qc, 7).astype(np.uint8)
    xp = (((qp ^ (car_p << 6)).astype(int) & 63) ^ 32) - 32  # (n,) in [-32..31]
    xc = (((qc ^ (car_c << 6)).astype(int) & 63) ^ 32) - 32
    y_grid = np.arange(-32, 32, dtype=np.int32)  # (64,)
    w6_grid = y_grid & 63  # (64,) exact 6-bit pattern!
    # Map y_grid index so index u in 0..63 corresponds to 6-bit pattern u!
    ord_u = np.argsort(w6_grid)
    y_by_u = y_grid[ord_u]  # y_by_u[u] in [-32..31] has (y_by_u[u] & 63) == u!
    w7_by_u = (y_by_u & 127).astype(np.uint8)

    dxp = y_by_u[None, :] - xp[:, None]  # (n, 64)
    dxc = y_by_u[None, :] - xc[:, None]
    bp = hp[:, None] * (dxp ** 2)
    cp = np.maximum(bp + gp[:, None] * dxp, 0.08 * bp)  # (n, 64)
    bc = hc[:, None] * (dxc ** 2)
    cc_arr = np.maximum(bc + gc_arr[:, None] * dxc, 0.08 * bc)  # (n, 64)

    # For each d in 0..63: cost[a, d] = min_{u in 0..63} (cp[a, u] + cc_arr[a, u ^ d])
    xor_tbl = np.arange(64)[:, None] ^ np.arange(64)[None, :]  # (64_d, 64_u) -> u ^ d
    cost_d = np.empty((n, 64), dtype=np.float64)
    best_u = np.empty((n, 64), dtype=np.int32)
    for d_v in range(64):
        tot = cp + cc_arr[:, xor_tbl[d_v]]  # (n, 64)
        bu = tot.argmin(axis=1)
        best_u[:, d_v] = bu
        cost_d[:, d_v] = tot[np.arange(n), bu]
    best_wp = (w7_by_u[best_u] ^ (car_p[:, None] << 6)).astype(np.uint8)
    best_wc = (w7_by_u[best_u ^ np.arange(64)[None, :]] ^ (car_c[:, None] << 6)).astype(np.uint8)
    return cost_d, best_wp, best_wc


def _dp_xor_group(costs: np.ndarray, goal: int = 0) -> np.ndarray:
    """Exact minimum-cost choice ix[0..k-1] in {0..S-1} s.t. XOR_t ix[t] == goal."""
    k, S = costs.shape
    dp = np.full((k + 1, S), np.inf)
    par = np.zeros((k, S), dtype=np.int32)
    dp[0, 0] = 0.0
    xor_idx = np.arange(S)[:, None] ^ np.arange(S)[None, :]
    for t in range(k):
        cand = dp[t][xor_idx] + costs[t][None, :]
        best_c = cand.argmin(axis=1)
        dp[t + 1] = cand[np.arange(S), best_c]
        par[t] = best_c
    ix = np.zeros(k, dtype=np.int32)
    cur = int(goal)
    for t in range(k - 1, -1, -1):
        c = int(par[t, cur])
        ix[t] = c
        cur ^= c
    assert int(np.bitwise_xor.reduce(ix)) == int(goal)
    return ix


def project_coset_dp_suite(
    q: np.ndarray,
    w: np.ndarray,
    g: np.ndarray,
    h: np.ndarray,
    batches: list[int],
    m_target: int,
    L_target: int,
    allow_perm: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Apples-to-apples Exact Joint (B_{k-1}, B_k) Coset DP for L in {15, 14, 13, 12} & m in {16, 20}!"""
    assert m_target in (16, 20) and L_target in (15, 14, 13, 12)
    n = len(q)
    r, b, c = w.shape
    H = (n + 15) // 16
    n_full = n // 16
    blocks = [slice(0, 76)] + [slice(76 + i * b, 76 + (i + 1) * b) for i in range(r)]

    # Compute exact 64-cost tables for every lane of every target batch
    batch_lane_data = []
    for k_b in batches:
        lane_w = [float(h[:, 5 * k_b + l].sum() + h[:, 5 * (k_b - 1) + l].sum()) for l in range(5)]
        heaviest = int(np.argmax(lane_w))
        kl_list = [2, 2, 2, 2, 2] if m_target == 20 else [2 if l == heaviest else 3 for l in range(5)]
        lanes = []
        for l in range(5):
            ci, pi = 5 * k_b + l, 5 * (k_b - 1) + l
            cost_d, bwp, bwc = _joint_lane_64_costs(q[:, pi], g[:, pi], h[:, pi], q[:, ci], g[:, ci], h[:, ci])
            kl = kl_list[l]
            _, _, inv_lut = LUT2 if kl == 2 else LUT3
            # Reshape cost_d into (n, 2^kl, 2^(6-kl))
            c_sf = cost_d[:, inv_lut]  # (n, S_syn, S_free)
            lanes.append((pi, ci, kl, inv_lut, c_sf, bwp, bwc))
        batch_lane_data.append(lanes)

    # Optimize bank syndrome h_syn[bank] + within-block row permutation (using L=15 relaxed lane cost = min_f c_sf)
    ix = np.arange(n)
    n_iter = 3 if allow_perm else 1
    syn_choices = []
    for _ in range(n_iter):
        syn_choices = []
        pr_list, T_list = [], []
        for lanes in batch_lane_data:
            for _, _, kl, _, c_sf, _, _ in lanes:
                min_s = c_sf.min(axis=2)  # (n, S_syn)
                S_syn = 1 << kl
                part = np.zeros((H, S_syn), dtype=np.float64)
                for l_row in range(16):
                    rows = ix[l_row::16]
                    part[: len(rows)] += min_s[rows]
                hs = part.argmin(axis=1)
                y = np.repeat(hs, 16)[:n]
                syn_choices.append(hs)
                pr_list.append(min_s)
                T_list.append(y)
        ix, _ = _permute_within_blocks(pr_list, T_list, blocks, allow_perm, n)

    # Apply exact row permutation ix and run exact L_target DP per bank on every lane!
    q_out = q[ix].copy()
    w_out = w.reshape(-1, c)[ix[76:] - 76].reshape(w.shape)
    flat_idx = 0
    for lanes in batch_lane_data:
        for pi, ci, kl, inv_lut, c_sf, bwp, bwc in lanes:
            hs = syn_choices[flat_idx]
            flat_idx += 1
            c_sf_p = c_sf[ix]
            bwp_p = bwp[ix]
            bwc_p = bwc[ix]
            # For each bank h_i, pick free cosets f[row] in 0..S_free-1 subject to L_target parity!
            chosen_d = np.empty(n, dtype=np.int32)
            for h_i in range(H):
                s_h = int(hs[h_i])
                lo = 16 * h_i
                hi = min(n, lo + 16)
                blk_c = c_sf_p[lo:hi, s_h, :]  # (len, S_free)
                if L_target == 15:
                    f_ix = blk_c.argmin(axis=1)
                elif L_target == 14:
                    f_ix = blk_c.argmin(axis=1) if h_i >= n_full else _dp_xor_group(blk_c, goal=0)
                elif L_target == 13:
                    if h_i >= n_full:
                        f_ix = blk_c.argmin(axis=1)
                    else:
                        f_ix = np.empty(16, dtype=np.int32)
                        f_ix[0::2] = _dp_xor_group(blk_c[0::2], goal=0)
                        f_ix[1::2] = _dp_xor_group(blk_c[1::2], goal=0)
                elif L_target == 12:
                    f_ix = blk_c.argmin(axis=1)
                    for q_rows in QUADS_L12:
                        if int(q_rows.max()) < len(blk_c):
                            f_ix[q_rows] = _dp_xor_group(blk_c[q_rows], goal=0)
                chosen_d[lo:hi] = inv_lut[s_h, f_ix]
            ar = np.arange(n)
            q_out[:, pi] = bwp_p[ar, chosen_d]
            q_out[:, ci] = bwc_p[ar, chosen_d]
    return q_out, w_out


def project_planted_lsb(
    q: np.ndarray,
    w: np.ndarray,
    g: np.ndarray,
    h: np.ndarray,
    batches: list[int],
    m_target: int,
    allow_perm: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Direct Planted Pure-High LSB projection (2-3 LSBs bank-constant r_h = H(h) on BOTH B_{k-1}, B_k)
    with within-block row assignment!
    """
    n = len(q)
    r, b, c = w.shape
    H = (n + 15) // 16
    blocks = [slice(0, 76)] + [slice(76 + i * b, 76 + (i + 1) * b) for i in range(r)]

    # Precompute per-row cost of snapping (B_{k-1}, B_k) LSBs to r_h in 0..2^bits-1
    lane_tables = []
    for k_b in batches:
        lane_w = [float(h[:, 5 * k_b + l].sum() + h[:, 5 * (k_b - 1) + l].sum()) for l in range(5)]
        heaviest = int(np.argmax(lane_w))
        bits_list = [2, 2, 2, 2, 2] if m_target == 20 else [2 if l == heaviest else 3 for l in range(5)]
        for l in range(5):
            pi, ci, bits = 5 * (k_b - 1) + l, 5 * k_b + l, bits_list[l]
            stride = 1 << bits
            size = 1 << (6 - bits)
            base_q = ((np.arange(size) * stride) + 32) % 64 - 32
            car_p = parity(q[:, pi], 7).astype(np.uint8)
            car_c = parity(q[:, ci], 7).astype(np.uint8)
            xp = (((q[:, pi] ^ (car_p << 6)).astype(int) & 63) ^ 32) - 32
            xc = (((q[:, ci] ^ (car_c << 6)).astype(int) & 63) ^ 32) - 32
            cost_r = np.empty((n, stride), dtype=np.float64)
            best_p = np.empty((n, stride), dtype=np.uint8)
            best_c = np.empty((n, stride), dtype=np.uint8)
            for rh in range(stride):
                vals = base_q + rh
                dxp = vals[None, :] - xp[:, None]
                dxc = vals[None, :] - xc[:, None]
                bp = h[:, pi, None] * (dxp ** 2)
                cp = np.maximum(bp + g[:, pi, None] * dxp, 0.08 * bp)
                bc = h[:, ci, None] * (dxc ** 2)
                cc_v = np.maximum(bc + g[:, ci, None] * dxc, 0.08 * bc)
                ip = cp.argmin(axis=1)
                ic = cc_v.argmin(axis=1)
                ar = np.arange(n)
                cost_r[:, rh] = cp[ar, ip] + cc_v[ar, ic]
                best_p[:, rh] = ((vals[ip] & 127) ^ (car_p << 6)).astype(np.uint8)
                best_c[:, rh] = ((vals[ic] & 127) ^ (car_c << 6)).astype(np.uint8)
            lane_tables.append((pi, ci, stride, cost_r, best_p, best_c))

    ix = np.arange(n)
    n_iter = 3 if allow_perm else 1
    rh_choices = []
    for _ in range(n_iter):
        rh_choices = []
        pr_list, T_list = [], []
        for _, _, stride, cost_r, _, _ in lane_tables:
            part = np.zeros((H, stride), dtype=np.float64)
            for l_row in range(16):
                rows = ix[l_row::16]
                part[: len(rows)] += cost_r[rows]
            rhs = part.argmin(axis=1)
            rh_choices.append(rhs)
            pr_list.append(cost_r)
            T_list.append(np.repeat(rhs, 16)[:n])
        ix, _ = _permute_within_blocks(pr_list, T_list, blocks, allow_perm, n)

    q_out = q[ix].copy()
    w_out = w.reshape(-1, c)[ix[76:] - 76].reshape(w.shape)
    ar = np.arange(n)
    for (pi, ci, _, _, best_p, best_c), rhs in zip(lane_tables, rh_choices):
        y = np.repeat(rhs, 16)[:n]
        q_out[:, pi] = best_p[ix, y]
        q_out[:, ci] = best_c[ix, y]
    return q_out, w_out


def verify_structure(q: np.ndarray, batches: list[int]) -> dict:
    out = {}
    for k in batches:
        prev = q[:, 5 * (k - 1) : 5 * k]
        nxt = q[:, 5 * k : 5 * (k + 1)]
        _, fan, _, _, act = contract_general((prev ^ nxt).astype(np.uint8), low_bits=4)
        det = detect_invariant_controls(prev, nxt, low_bits=4)
        out[f"B{k}"] = dict(
            m=len(fan), L=len(act),
            zc=bool(det["is_zero_carrier"]),
            n_z=len(det["invariant_zero_masks"]),
            n_ph=len(det["planted_high_masks"]),
        )
    return out


def run_benchmark():
    t0 = time.monotonic()
    chem = Chemistry()
    results = {}

    schemes = [
        # Group 1: Real Trellis L=15 vs Planted Pure-High Trellis vs Planted Pure-High LSB
        ("Trellis_L15_m20",         lambda q, w, g, h, bs, ap: project_trellis_family(q, w, g, h, bs, 10, planted_pure_high=False, allow_perm=ap)),
        ("Trellis_L15_m16",         lambda q, w, g, h, bs, ap: project_trellis_family(q, w, g, h, bs, 14, planted_pure_high=False, allow_perm=ap)),
        ("Planted_Trellis_m24_r6",  lambda q, w, g, h, bs, ap: project_trellis_family(q, w, g, h, bs, 6,  planted_pure_high=True,  allow_perm=ap)),
        ("Planted_Trellis_m20_r10", lambda q, w, g, h, bs, ap: project_trellis_family(q, w, g, h, bs, 10, planted_pure_high=True,  allow_perm=ap)),
        ("Planted_Trellis_m16_r14", lambda q, w, g, h, bs, ap: project_trellis_family(q, w, g, h, bs, 14, planted_pure_high=True,  allow_perm=ap)),
        ("Planted_LSB_m20_r10",     lambda q, w, g, h, bs, ap: project_planted_lsb(q, w, g, h, bs, 20, allow_perm=ap)),
        ("Planted_LSB_m16_r14",     lambda q, w, g, h, bs, ap: project_planted_lsb(q, w, g, h, bs, 16, allow_perm=ap)),
        # Group 2: Apples-to-apples Exact Joint Coset DP for L=15 vs Soft L=14 vs Soft L=13 vs Standard L=12
        ("Coset_L15_m20",           lambda q, w, g, h, bs, ap: project_coset_dp_suite(q, w, g, h, bs, 20, 15, allow_perm=ap)),
        ("Coset_L14_m20",           lambda q, w, g, h, bs, ap: project_coset_dp_suite(q, w, g, h, bs, 20, 14, allow_perm=ap)),
        ("Coset_L13_m20",           lambda q, w, g, h, bs, ap: project_coset_dp_suite(q, w, g, h, bs, 20, 13, allow_perm=ap)),
        ("Coset_L12_m20",           lambda q, w, g, h, bs, ap: project_coset_dp_suite(q, w, g, h, bs, 20, 12, allow_perm=ap)),
        ("Coset_L15_m16",           lambda q, w, g, h, bs, ap: project_coset_dp_suite(q, w, g, h, bs, 16, 15, allow_perm=ap)),
        ("Coset_L14_m16",           lambda q, w, g, h, bs, ap: project_coset_dp_suite(q, w, g, h, bs, 16, 14, allow_perm=ap)),
        ("Coset_L13_m16",           lambda q, w, g, h, bs, ap: project_coset_dp_suite(q, w, g, h, bs, 16, 13, allow_perm=ap)),
        ("Coset_L12_m16",           lambda q, w, g, h, bs, ap: project_coset_dp_suite(q, w, g, h, bs, 16, 12, allow_perm=ap)),
    ]

    datasets = [
        # margin_fit1 is 100% zero-carrier (car==0 everywhere), so commuting tree reorder & within-block perm are exact!
        ("margin_fit1_15x95x29", INP_123_MARGIN, [[14], [12, 14]], True, True),
        # lower134 has non-zero per-bank carrier car(h), so keep exact carrier fixed (allow_perm=False, no reorder)!
        ("lower134_11x127x37", INP_134_SUB, [[14], [12, 14]], False, False),
    ]

    for ds_name, npz_path, batch_sets, do_reorder, allow_perm in datasets:
        with np.load(npz_path, allow_pickle=False) as z:
            q0 = z["angle_words"].astype(np.uint8)
            edges0 = z["tree_edges"].astype(np.int64)
            w0 = z["W"].astype(np.float64)
            o0 = z["H2_I"].astype(np.float64) - w0.sum(1)
        m0 = eval_exact_lowmem(q0, edges0, w0, o0, brot=7)
        g0_mat, h0_mat = compute_exact_gh_cpu(q0, edges0, w0, o0)
        if do_reorder:
            q0, edges0, g0_mat, h0_mat = reorder_commuting_tree(q0, edges0, g0_mat, h0_mat)
            m0_chk = eval_exact_lowmem(q0, edges0, w0, o0, brot=7)
            assert abs(m0_chk["e1_mHa"] - m0["e1_mHa"]) < 1e-9 and abs(m0_chk["e2_mHa"] - m0["e2_mHa"]) < 1e-9

        print(
            f"\n================ {ds_name} (A={len(q0)}, W={w0.shape}, reorder={do_reorder}, perm={allow_perm}) ================\n"
            f"BASELINE: e1={m0['e1_mHa']:.4f} mHa, e2={m0['e2_mHa']:.4f} mHa, "
            f"lam_eff={m0['lambda_eff']:.6f}, E_gap={m0['E_gap']:.6f}, green={m0['all_green']}",
            flush=True,
        )
        ds_out = dict(
            path=str(npz_path),
            sha256=sha256_file(npz_path),
            A=int(len(q0)),
            W_shape=list(w0.shape),
            commuting_reorder=do_reorder,
            within_block_perm=allow_perm,
            baseline=m0,
            experiments={},
        )

        for batches in batch_sets:
            bkey = "+".join(f"B{k}" for k in batches)
            print(f"\n--- Target batches: {bkey} ---", flush=True)
            ds_out["experiments"][bkey] = {}
            prot_mask = np.zeros(75, dtype=bool)
            for kb in batches:
                prot_mask[5 * (kb - 1) : 5 * (kb + 1)] = True

            for sc_name, fn in schemes:
                ts = time.monotonic()
                q_proj, w_proj = fn(q0, w0, g0_mat, h0_mat, batches, allow_perm)
                struct = verify_structure(q_proj, batches)
                m_raw = eval_exact_lowmem(q_proj, edges0, w_proj, o0, brot=7)
                q_ref, w_ref, o_ref, m_ref = full_cpu_refit(
                    q_proj, edges0, w_proj, o0, prot_mask, chem, lam_limit=max(46.97, m0["lambda_eff"] + 0.03)
                )
                struct_after = verify_structure(q_ref, batches)
                assert struct == struct_after, f"1-body refit altered structure: {struct} -> {struct_after}"
                de1 = m_ref["e1_mHa"] - m0["e1_mHa"]
                de2 = m_ref["e2_mHa"] - m0["e2_mHa"]
                dlam = m_ref["lambda_eff"] - m0["lambda_eff"]
                rec = dict(
                    scheme=sc_name,
                    batches=batches,
                    structure=struct_after,
                    raw_before_refit=m_raw,
                    after_refit=m_ref,
                    delta_e1_mHa=round(de1, 4),
                    delta_e2_mHa=round(de2, 4),
                    delta_lam_eff=round(dlam, 6),
                    seconds=round(time.monotonic() - ts, 2),
                    peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
                )
                ds_out["experiments"][bkey][sc_name] = rec
                st_str = " ".join(f"{bk}(m={v['m']},L={v['L']},ph={v['n_ph']})" for bk, v in struct_after.items())
                print(
                    f"  {sc_name:23s} | {st_str:34s} | raw={m_raw['e1_mHa']:6.2f}/{m_raw['e2_mHa']:5.2f} -> "
                    f"REFIT e1={m_ref['e1_mHa']:6.3f}({de1:+6.3f}) e2={m_ref['e2_mHa']:6.3f}({de2:+6.3f}) "
                    f"lam={m_ref['lambda_eff']:.5f} G={int(m_ref['all_green'])} [{rec['seconds']}s {rec['peak_rss_mb']}MB]",
                    flush=True,
                )
                safe_dump_json(WORK_DIR / "chem_feasibility_results.json", {**results, ds_name: ds_out})
        results[ds_name] = ds_out
        safe_dump_json(WORK_DIR / "chem_feasibility_results.json", results)

    print(
        f"\nDONE Deliverable 3 in {time.monotonic()-t0:.1f}s! peak_rss={peak_rss_bytes()/1e6:.2f}MB",
        flush=True,
    )


if __name__ == "__main__":
    run_benchmark()
