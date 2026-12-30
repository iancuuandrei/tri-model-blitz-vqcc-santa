# SPDX-License-Identifier: Apache-2.0
"""Exhaustive search for FOLD_K -1.00 T (9.00 -> 8.00 T):
Find PRE_FI = 1 ^ (A & B) on X26 (all 2^15 A's!) or X28 (all 2^17 A's!) such that:
  (1) fi == 0 on k=9 (12 rows: x=4..15), fi == 1 on k=8 (51 rows: x=1..3, 16..63)
  (2) PRE_NINE is PURE AFFINE on X28 (k9 U {k7: fi==0}) -> saves -1.00 T!!
  (3) Check free wires at classify() to see if X28 PRE_FI is also directly legal!
"""
import sys, time
from pathlib import Path
import numpy as np

SKIP = Path(__file__).resolve().parents[1] / "council58" / "skip"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))

from exception import adjust_pre_div2
from scale import low_carries
from rare import cols

x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
v_arr = q_in - 128
pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v_arr, 7)
pre += low_carries(pre)
X28 = np.column_stack([np.ones(255, dtype=np.uint8)] + [w.astype(np.uint8) for w in pre])
X26 = X28[:, :27]

k9_idx = np.flatnonzero(k_orig == 9)
k8p_idx = np.flatnonzero((np.arange(1, 256) <= 63) & (k_orig != 9))
k7_idx = np.flatnonzero(k_orig == 7)

def gf2_rref(M):
    M = M.copy().astype(np.uint8)
    m, n = M.shape
    pivs = []
    r = 0
    for c_i in range(n):
        p = -1
        for i in range(r, m):
            if M[i, c_i]: p = i; break
        if p < 0: continue
        M[[r, p]] = M[[p, r]]
        for i in range(m):
            if i != r and M[i, c_i]: M[i] ^= M[r]
        pivs.append((r, c_i))
        r += 1
    return M, pivs

def gf2_nullspace(M):
    M, pivs = gf2_rref(M)
    n = M.shape[1]
    piv_cols = {c_i for _, c_i in pivs}
    free_cols = [c_i for c_i in range(n) if c_i not in piv_cols]
    basis = []
    for fc in free_cols:
        v = np.zeros(n, dtype=np.uint8)
        v[fc] = 1
        for r_i, pc in pivs:
            v[pc] = M[r_i, fc]
        basis.append(v)
    return np.array(basis, dtype=np.uint8) if basis else np.zeros((0, n), dtype=np.uint8)

def gf2_solve_one(M, y):
    Aug = np.column_stack([M.astype(np.uint8), y.astype(np.uint8)])
    Aug, pivs = gf2_rref(Aug)
    m, n = M.shape
    for i in range(len(pivs), m):
        if Aug[i, n]: return None
    # Wait: check if last col became a pivot!
    if any(pc == n for _, pc in pivs): return None
    v = np.zeros(n, dtype=np.uint8)
    for r_i, pc in pivs:
        v[pc] = Aug[r_i, n]
    return v

def pack_rows_u64(M):
    """Pack binary matrix M (m x k, k <= 64) into uint64 bitmask per row (or column)."""
    m, k = M.shape
    assert k <= 64
    out = np.zeros(m, dtype=np.uint64)
    for j in range(k):
        out |= (M[:, j].astype(np.uint64) << np.uint64(j))
    return out

def search_exhaustive(label, Xm, max_wt8=17):
    t0 = time.time()
    p_k9 = gf2_solve_one(Xm[k9_idx], np.ones(len(k9_idx), dtype=np.uint8))
    ns_k9 = gf2_nullspace(Xm[k9_idx])
    d = len(ns_k9)
    p_8 = (Xm[k8p_idx] @ p_k9) & 1
    N_8 = (Xm[k8p_idx] @ ns_k9.T) & 1  # (51, d)
    p_7 = (Xm[k7_idx] @ p_k9) & 1
    N_7 = (Xm[k7_idx] @ ns_k9.T) & 1   # (192, d)

    # Pack p_8 and cols of N_8 as 51-bit uint64s!
    p8_u = np.uint64(0)
    for i in range(51):
        if p_8[i]: p8_u |= np.uint64(1 << i)
    N8_u = np.zeros(d, dtype=np.uint64)
    for j in range(d):
        v = np.uint64(0)
        for i in range(51):
            if N_8[i, j]: v |= np.uint64(1 << i)
        N8_u[j] = v

    # Vectorized Gray-code / batch evaluation of ALL 2^d vectors A on k8p!
    # Build all 2^d XOR combinations in blocks!
    N = 1 << d
    a8_all = np.full(N, p8_u, dtype=np.uint64)
    for j in range(d):
        step = 1 << j
        a8_all = a8_all.reshape(-1, 2, step)
        a8_all[:, 1, :] ^= N8_u[j]
        a8_all = a8_all.reshape(N)

    # Fast popcount for uint64!
    def popcount64(arr):
        x = arr.copy()
        x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
        x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
        x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
        return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.int32)

    wt8 = popcount64(a8_all)
    cand_c = np.flatnonzero(wt8 <= max_wt8)
    print(f"\n[{label}] d={d} (N={N}): {len(cand_c)} candidates with wt(A on k8) <= {max_wt8} (min wt8={wt8.min()}) in {time.time()-t0:.2f}s")

    # Also pack k7 as 3x uint64 (192 bits) for ultra-fast popcount!
    def pack192(vec):
        w0 = np.uint64(0); w1 = np.uint64(0); w2 = np.uint64(0)
        for i in range(64):
            if vec[i]: w0 |= np.uint64(1 << i)
            if vec[64+i]: w1 |= np.uint64(1 << i)
            if vec[128+i]: w2 |= np.uint64(1 << i)
        return w0, w1, w2

    p7_0, p7_1, p7_2 = pack192(p_7)
    N7_0 = np.zeros(d, dtype=np.uint64); N7_1 = np.zeros(d, dtype=np.uint64); N7_2 = np.zeros(d, dtype=np.uint64)
    for j in range(d):
        N7_0[j], N7_1[j], N7_2[j] = pack192(N_7[:, j])

    # Precompute a7 for ALL cand_c? Better: process each cand_c, find ALL B (up to 2^d_b) with A&B==0 on k8!
    # Wait: even faster! Notice: A&B == 0 on k8p iff (a8 & b8) == 0!
    # For each cand c in cand_c (ordered by wt8 ascending!), solve N_8[S] @ c_b = p_8[S]!
    order = np.argsort(wt8[cand_c])
    cand_c = cand_c[order]

    best_surv7 = 999
    valid_pairs = 0
    hits = []
    # Also test BOTH X28 and X26 for PRE_NINE (actually PRE_NINE can ALWAYS use X28!)
    for idx_ci, c_int in enumerate(cand_c):
        mask8 = int(a8_all[c_int])
        S = [i for i in range(51) if (mask8 >> i) & 1]
        if len(S) == 0:
            c_b = np.zeros(d, dtype=np.uint8)
            ns_b = np.eye(d, dtype=np.uint8)
        else:
            c_b = gf2_solve_one(N_8[S], p_8[S])
            if c_b is None: continue
            ns_b = gf2_nullspace(N_8[S])
        db = len(ns_b)
        valid_pairs += 1
        # Compute a7
        a7_0, a7_1, a7_2 = p7_0, p7_1, p7_2
        for j in range(d):
            if (int(c_int) >> j) & 1:
                a7_0 ^= N7_0[j]; a7_1 ^= N7_1[j]; a7_2 ^= N7_2[j]
        # Compute b7 base
        b7_0, b7_1, b7_2 = p7_0, p7_1, p7_2
        for j in range(d):
            if c_b[j]:
                b7_0 ^= N7_0[j]; b7_1 ^= N7_1[j]; b7_2 ^= N7_2[j]
        # Basis of b7 shifts
        nb0 = np.zeros(db, dtype=np.uint64); nb1 = np.zeros(db, dtype=np.uint64); nb2 = np.zeros(db, dtype=np.uint64)
        for bi in range(db):
            t0_, t1_, t2_ = np.uint64(0), np.uint64(0), np.uint64(0)
            for j in range(d):
                if ns_b[bi, j]:
                    t0_ ^= N7_0[j]; t1_ ^= N7_1[j]; t2_ ^= N7_2[j]
            nb0[bi] = t0_ & a7_0; nb1[bi] = t1_ & a7_1; nb2[bi] = t2_ & a7_2

        # Enumerate ALL 2^db values of B if db <= 12 (else greedy)!
        base0, base1, base2 = b7_0 & a7_0, b7_1 & a7_1, b7_2 & a7_2
        if db <= 11:
            NB = 1 << db
            v0 = np.full(NB, base0, dtype=np.uint64)
            v1 = np.full(NB, base1, dtype=np.uint64)
            v2 = np.full(NB, base2, dtype=np.uint64)
            for bi in range(db):
                st = 1 << bi
                v0 = v0.reshape(-1, 2, st); v0[:, 1, :] ^= nb0[bi]; v0 = v0.reshape(NB)
                v1 = v1.reshape(-1, 2, st); v1[:, 1, :] ^= nb1[bi]; v1 = v1.reshape(NB)
                v2 = v2.reshape(-1, 2, st); v2[:, 1, :] ^= nb2[bi]; v2 = v2.reshape(NB)
            wts = popcount64(v0) + popcount64(v1) + popcount64(v2)
            mw = int(wts.min())
            if mw < best_surv7:
                best_surv7 = mw
            # Check ALL B with wt <= 20 for AFFINE PRE_NINE on X28!!
            good_bs = np.flatnonzero(wts <= 20)
            for gb in good_bs:
                m0, m1, m2 = int(v0[gb]), int(v1[gb]), int(v2[gb])
                surv7 = [i for i in range(64) if (m0>>i)&1] + [64+i for i in range(64) if (m1>>i)&1] + [128+i for i in range(64) if (m2>>i)&1]
                rows_p9 = np.concatenate([k9_idx, k7_idx[surv7]])
                y_p9 = np.concatenate([np.ones(len(k9_idx), dtype=np.uint8), np.zeros(len(surv7), dtype=np.uint8)])
                sol_p9 = gf2_solve_one(X28[rows_p9], y_p9)
                if sol_p9 is not None:
                    # Recover full A, B masks!
                    c_a_vec = np.array([(int(c_int) >> j) & 1 for j in range(d)], dtype=np.uint8)
                    A_vec = (p_k9 ^ (c_a_vec @ ns_k9)) & 1
                    z_vec = np.array([(int(gb) >> bi) & 1 for bi in range(db)], dtype=np.uint8)
                    cb_full = (c_b ^ (z_vec @ ns_b)) & 1 if db > 0 else c_b
                    B_vec = (p_k9 ^ (cb_full @ ns_k9)) & 1
                    A_mask = sum(int(A_vec[j]) << j for j in range(len(A_vec)))
                    B_mask = sum(int(B_vec[j]) << j for j in range(len(B_vec)))
                    P9_mask = sum(int(sol_p9[j]) << j for j in range(len(sol_p9)))
                    hits.append((len(surv7), len(S), A_mask, B_mask, P9_mask))
                    print(f"  *** HIT!! [{label}] |surv7|={len(surv7)}, |S_k8|={len(S)}, A={A_mask}, B={B_mask}, P9={P9_mask} ***", flush=True)
                    if len(hits) >= 10: break
        if len(hits) >= 10: break
    print(f"  [{label}] DONE in {time.time()-t0:.2f}s: valid A's={valid_pairs}, best |surv7|={best_surv7}, hits={len(hits)}")
    return hits

h26 = search_exhaustive("X26 (joint+c2)", X26, max_wt8=17)
h28 = search_exhaustive("X28 (joint+c2,c3,c4)", X28, max_wt8=19)
