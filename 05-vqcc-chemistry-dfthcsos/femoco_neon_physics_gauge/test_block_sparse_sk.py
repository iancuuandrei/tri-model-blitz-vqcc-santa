# SPDX-License-Identifier: Apache-2.0
"""Test m=5,6,7,8 + k=14..22 block-sparse nullspace shared-kernel synthesis on A=965, 1020, 1092, 1219!"""
from __future__ import annotations

import math
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import full_xor_compiler as fxc
import shared_kernel_compiler as skc


def test_group(H_1: int, m: int, k_keep: int, mode: str = "random", seed: int = 0) -> tuple[int, int, int]:
    """Return (ccx, target_dim, n_paired_masks) for random m dense (15 x H_1) GF(2) matrices."""
    rng = np.random.default_rng(seed)
    Y = 15
    n_cols = m * Y
    A_rows = []
    for _ in range(H_1):
        v = 0
        for sh in range(0, n_cols, 30):
            v |= int(rng.integers(0, 1 << min(30, n_cols - sh))) << sh
        A_rows.append(v)
    rref, null_b = skc._gf2_nullspace(A_rows, n_cols)
    r_dim = len(rref)
    d_null = len(null_b)
    if k_keep > d_null:
        k_keep = d_null

    # Select k_keep vectors from span(null_b)
    if mode == "random":
        perm = rng.permutation(d_null)
        kept_null = [null_b[int(i)] for i in perm[:k_keep]]
    elif mode == "block_sparse":
        # Collect vectors in span(null_b) that vanish on one column j (or pair of columns)!
        pool = []
        for j in range(m):
            # Solve for linear combos of null_b whose 15 bits in block j are 0!
            # Matrix M has d_null rows and 15 cols (block j of null_b)
            # We want vectors c in GF(2)^{d_null} with c^T M = 0 => left nullspace!
            # Transpose: 15 rows of width d_null -> find nullspace!
            col_rows = []
            for bit in range(Y):
                pos = j * Y + bit
                rv = 0
                for idx_n, nu in enumerate(null_b):
                    if (nu >> pos) & 1:
                        rv |= 1 << idx_n
                col_rows.append(rv)
            _, coeffs = skc._gf2_nullspace(col_rows, d_null)
            for c_mask in coeffs:
                v = 0
                rem = c_mask
                while rem:
                    b = rem & -rem
                    idx_n = b.bit_length() - 1
                    rem ^= b
                    v ^= null_b[idx_n]
                if v:
                    pool.append(v)
        # Deduplicate linearly independent vectors from pool, taking round-robin across j
        rng.shuffle(pool)
        kept_null = []
        piv_k = {}
        for v in pool + list(null_b):
            t = v
            while t:
                p = t.bit_length() - 1
                if p in piv_k:
                    t ^= piv_k[p]
                else:
                    piv_k[p] = t
                    kept_null.append(v)
                    break
            if len(kept_null) == k_keep:
                break
    else:
        raise ValueError(mode)

    target_dim = n_cols - len(kept_null)
    offsets = [j * Y for j in range(m)]
    active_maps = [list(range(Y)) for _ in range(m)]

    # Build V_s for all masks s in 1..(2^m - 1)
    mask_feats = {}
    paired_masks = 0
    for s in range(1, 1 << m):
        cons = []
        for nu in kept_null:
            c_vec = 0
            for lo_i in range(Y):
                parity = 0
                for j in range(m):
                    if (s >> j) & 1:
                        parity ^= (nu >> (j * Y + lo_i)) & 1
                if parity:
                    c_vec |= 1 << lo_i
            if c_vec:
                cons.append(c_vec)
        basis_b = skc._kernel_of_constraints(cons, Y)
        if len(basis_b) >= 2:
            paired_masks += 1
        if basis_b:
            feats_s = []
            for bv in basis_b:
                pf = 0
                for j in range(m):
                    if (s >> j) & 1:
                        pf |= bv << (j * Y)
                feats_s.append((pf, bv))
            mask_feats[s] = feats_s

    # Greedy paired cover of rref
    best_ccx = 9999
    masks_list = list(mask_feats.keys())
    for _ in range(12):
        piv = {}
        chosen = []
        pairs_by_s = {}
        def try_ins(vec):
            v = vec
            while v:
                p = v.bit_length() - 1
                if p in piv:
                    v ^= piv[p]
                else:
                    return True, p, v
            return False, -1, 0
        def commit(vec, s):
            v = vec
            while v:
                p = v.bit_length() - 1
                if p in piv:
                    v ^= piv[p]
                else:
                    piv[p] = v
                    break
            chosen.append((s, vec))
            pairs_by_s.setdefault(s, []).append(vec)
        order_s = sorted(masks_list, key=lambda s: (-(len(mask_feats[s]) >= 2), -len(mask_feats[s]), float(rng.random())))
        for s in order_s:
            if len(chosen) >= target_dim:
                break
            cands = list(mask_feats[s])
            rng.shuffle(cands)
            i = 0
            while i < len(cands) and len(chosen) + 2 <= target_dim:
                pf1, _ = cands[i]; i += 1
                ok1, p1, v1 = try_ins(pf1)
                if not ok1:
                    continue
                for j in range(i, len(cands)):
                    pf2, _ = cands[j]
                    v2 = pf2
                    while v2:
                        p = v2.bit_length() - 1
                        if p in piv: v2 ^= piv[p]
                        elif p == p1: v2 ^= v1
                        else: break
                    if v2 != 0:
                        commit(pf1, s); commit(pf2, s); cands.pop(j)
                        break
        def spans():
            for rv in rref:
                v = rv
                while v:
                    p = v.bit_length() - 1
                    if p in piv: v ^= piv[p]
                    else: return False
            return True
        if not spans():
            for s in masks_list:
                if spans(): break
                for pf, _ in mask_feats[s]:
                    if try_ins(pf)[0]:
                        commit(pf, s)
                        if spans(): break
        if spans():
            ccx = sum((len(v) + 1) // 2 for v in pairs_by_s.values())
            if ccx < best_ccx:
                best_ccx = ccx
    return best_ccx, target_dim, paired_masks


for H_1, label in [(59, "A=965"), (62, "A=1020"), (67, "A=1092"), (75, "A=1219")]:
    print(f"\n=== {label} (H_1={H_1}) ===")
    for m in (5, 6, 7, 8):
        d_null = 15 * m - H_1
        for k_keep in sorted(set([min(d_null, k) for k in (13, 14, 15, 16, 17, 18, 20, 22, 24, d_null)])):
            if k_keep <= 0:
                continue
            for mode in ("random", "block_sparse"):
                if mode == "block_sparse" and d_null <= 15:
                    continue
                ccx, tdim, pm = test_group(H_1, m, k_keep, mode=mode, seed=7)
                if ccx < 9999:
                    print(f"  m={m} k={k_keep:2d}/{d_null:2d} [{mode:12s}] -> CCX={ccx:2d} ({ccx/m:.3f}/col) | tdim={tdim} | paired_masks={pm}")
