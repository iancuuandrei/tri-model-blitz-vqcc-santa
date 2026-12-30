# SPDX-License-Identifier: Apache-2.0
"""Exhaustive fresh-LP sub-tolerance bit-dropping scan across ALL 3,133,452 inputs.
Verifies exact baseline margin (~38.67M for router.observable) and tests EVERY candidate
bit/control drop in j=1..15 under a fresh 33-angle + bias minimax LP."""

import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import sys
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

sys.path.insert(0, "architecture/council58/skip")
sys.path.insert(0, "architecture/council58/skip/vendor")
sys.path.insert(0, "architecture/q36_lin_sub58")

from numeric import reference
from exception import adjust_pre_div2, offset
from folded import correction
from idle import adjusted
import router
import router_lin


SHIFTS = np.arange(33, dtype=np.int64)


def solve_lp_margin(w, t_ref, tol, ofs, sub_idx):
    ws = w[sub_idx].astype(np.int64)
    ts = t_ref[sub_idx]
    tols = tol[sub_idx].astype(np.float64)
    ofss = ofs[sub_idx]
    e = ((ws.astype(np.uint64) << np.uint64(28)) + ofss - ts).view(np.int64).astype(np.float64)
    A = ((ws[:, None] >> SHIFTS) & np.int64(1)).astype(np.float64)
    M = len(sub_idx)
    SC = 1e-8
    nz_r, nz_c = np.nonzero(A)
    r_p = np.arange(M)
    r_m = np.arange(M, 2 * M)
    rows = np.concatenate([nz_r, r_p, r_p, nz_r + M, r_m, r_m])
    cols = np.concatenate([nz_c, np.full(M, 33), np.full(M, 34), nz_c, np.full(M, 33), np.full(M, 34)])
    vals = np.concatenate([A[nz_r, nz_c], np.ones(M), np.ones(M), -A[nz_r, nz_c], -np.ones(M), np.ones(M)])
    A_ub = csc_matrix((vals, (rows, cols)), shape=(2 * M, 35))
    b_ub = np.concatenate([(tols - e) * SC, (tols + e) * SC])
    c_obj = np.zeros(35)
    c_obj[34] = -1.0
    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)] * 35, method="highs")
    if not res.success:
        return None, None, -1e18
    d = np.round(res.x[:33] / SC).astype(np.int64)
    b = int(round(res.x[33] / SC))
    return d, b, float(res.x[34] / SC)


def eval_full_margin(w, t_ref, tol, ofs, d, b, collect_worst=False):
    N = len(w)
    min_sl = 1 << 62
    worst_x = -1
    worst_idxs = []
    for lo in range(0, N, 262144):
        hi = min(lo + 262144, N)
        ws = w[lo:hi].astype(np.int64)
        e = ((ws.astype(np.uint64) << np.uint64(28)) + ofs[lo:hi] - t_ref[lo:hi]).view(np.int64)
        acc = np.full(hi - lo, b, dtype=np.int64)
        for j in range(33):
            if d[j]:
                acc += ((ws >> np.int64(j)) & np.int64(1)) * d[j]
        sl = tol[lo:hi].astype(np.int64) - np.abs(e + acc)
        m = int(sl.min())
        if m < min_sl:
            min_sl = m
            worst_x = lo + int(sl.argmin()) + 1
        if collect_worst:
            k_pick = min(64, len(sl) - 1)
            idx = np.argpartition(sl, k_pick)[:k_pick]
            worst_idxs.append(lo + idx)
    return min_sl, worst_x, (np.concatenate(worst_idxs) if collect_worst else None)


def main():
    print("=== LOADING 3,133,452 DOMAIN ===")
    xs = np.arange(1, 3133453, dtype=np.int64)
    k, q, p, _, _ = adjust_pre_div2(xs)
    u = 2 * p + correction()[(p >> 7) + 2048]
    y, _ = adjusted(q, u, k)
    t_ref, tol = reference(xs)
    ofs = offset(xs).astype(np.uint64) << np.uint64(61)
    w_skip = router.observable(y, k).astype(np.int64)
    w_lin = router_lin.observable_lin(y, k).astype(np.int64)

    # Active seed set: all x <= 4096 (all k >= 5!) + WITNESS + 8000 stratified across k=0..4
    from angles import WITNESS
    rng = np.random.default_rng(123)
    sub0 = np.unique(np.concatenate([
        np.arange(0, 4096, dtype=np.int64),
        np.array(WITNESS, dtype=np.int64) - 1,
        rng.integers(4096, len(xs), 8000, dtype=np.int64),
    ]))

    def run_variant(name, w_mod):
        cur_sub = sub0.copy()
        for it in range(5):
            d, b, m_lp = solve_lp_margin(w_mod, t_ref, tol, ofs, cur_sub)
            if d is None or m_lp < -1e15:
                print(f"  {name:44s}: LP INFEASIBLE")
                return
            if m_lp < 0:
                print(f"  {name:44s}: INFEASIBLE on subset (sub_m = {int(m_lp):14,d})")
                return
            m, wx, add = eval_full_margin(w_mod, t_ref, tol, ofs, d, b, collect_worst=(it < 4))
            if abs(m_lp - m) < 5000 or it == 4:
                print(f"  {name:44s}: full_margin = {m:13,d} (wx={wx:7d}, k={int(k[wx-1])}) [lp={int(m_lp):11,d}]")
                return
            new_sub = np.unique(np.concatenate([cur_sub, add]))
            if len(new_sub) == len(cur_sub):
                print(f"  {name:44s}: full_margin = {m:13,d} (wx={wx:7d}, k={int(k[wx-1])}) [lp={int(m_lp):11,d}]")
                return
            cur_sub = new_sub

    print("\n=== FRESH-LP BIT-DROP & PADDING SCAN (ALL 3,133,452 INPUTS) ===")
    run_variant("BASELINE skip/router.py (with extra<<11)", w_skip)
    run_variant("BASELINE router_lin (NO extra<<11)", w_lin)

    # Pure y << k (zero padding for j < k)
    w_zero = ((y.astype(np.int64) << k) & ~np.int64(1)) | (w_skip & np.int64(1))
    run_variant("PURE y<<k (zero pad j<k)", w_zero)

    # Radix-8 g=0 padding (j=0..7 padded with y_{(j-k)&7} for j < k)
    w_r8 = (y.astype(np.int64) << k)
    for j in range(8):
        pad = (y >> ((j - k) & 7)) & 1
        w_r8 = np.where(k > j, (w_r8 & ~(np.int64(1) << j)) | (pad << j), w_r8)
    w_r8 = (w_r8 & ~np.int64(1)) | (w_skip & np.int64(1))
    run_variant("Radix-8 g=0 padding (j=0..7, j<k)", w_r8)

    # Drop l on j = 4, 5, 6, 7 individually (always d1 -> -1 T each!)
    for j in (4, 5, 6, 7):
        d1 = (y >> (4 + ((j - k) & 3))) & 1
        w_m = (w_skip & ~(np.int64(1) << j)) | (d1 << j)
        run_variant(f"Drop l on j={j} (always d1, -1 T)", w_m)

    # Drop h on j = 8, 9, 10, 11 individually (p>=2 uses d2 -> -1 T each!)
    for j in (8, 9, 10, 11):
        r = j & 3
        p_r = (k + 3 - r) >> 2
        d2 = (y >> (8 + ((r - k) & 3))) & 1
        w_m = np.where(p_r >= 2, (w_skip & ~(np.int64(1) << j)) | (d2 << j), w_skip)
        run_variant(f"Drop h on j={j} (p>=2 -> d2, -1 T)", w_m)

    # Drop ONLY k=9 (p=3) on j=8, 12, 16 (replace k=9 bit with p=2 or p=1 value)
    for j in (12, 16):
        # At k=9, r=0: p=3 uses d_{g-3}; test using d_{g-2} (same as h=1, l=0)
        g = j >> 2
        alt = (y >> (4 * (g - 2) + ((0 - k) & 3))) & 1
        w_m = np.where(k == 9, (w_skip & ~(np.int64(1) << j)) | (alt << j), w_skip)
        run_variant(f"Drop k=9 on j={j} (use d_{g-2})", w_m)

    # Test j=4 at k>=5 (h=1) set to 0 (our backwards odd-chain M_7 trick!)
    w_j4z = np.where(k >= 5, w_skip & ~(np.int64(1) << 4), w_skip)
    run_variant("r=0 j=4 = 0 at k>=5 (backwards M_7)", w_j4z)


if __name__ == "__main__":
    main()
