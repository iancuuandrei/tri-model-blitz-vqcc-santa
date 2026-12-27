# SPDX-License-Identifier: Apache-2.0
"""5-second exact prototype of our 100% Clean-From-Source Full-XOR
Disjoint-Bank Mixed-Slice Linear Compiler!

Tests dropping d=2 slices (c1=15, c2=14 -> 13 slices) and d=3 slices (12 slices)
on k=3 (m=23), k=2 (m=24), k=0 (m=30) using our C++20 libgf2plan.dll + exact GF(2)
linear solve on disjoint bank partitions B_0..B_{r-1} + paired tail products!
"""
from __future__ import annotations

import ctypes as C
import math
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(HERE))

from general_fullxor_compiler import _get_gf2_lib, find_exact_output_basis, _gf2_solve_linear, _complete_block_last_row
from fullxor_compiler import _set_bits, mobius_1d


def gf2_rank_and_residual(cols_int: list[int], target_int: int) -> tuple[int, int]:
    """Check if target_int is in GF(2) span of cols_int; return (rank, residual_popcount_after_elim)."""
    piv: dict[int, int] = {}
    for v in cols_int:
        while v:
            p = v.bit_length() - 1
            if p in piv:
                v ^= piv[p]
            else:
                piv[p] = v
                break
    r = target_int
    while r:
        p = r.bit_length() - 1
        if p in piv:
            r ^= piv[p]
        else:
            break
    # Reduce remaining bits of r greedily (only exact check is r == 0)
    rem = r
    res_bits = 0
    while rem:
        p = rem.bit_length() - 1
        if p in piv:
            rem ^= piv[p]
        else:
            res_bits += 1
            rem ^= 1 << p
    return len(piv), res_bits


def test_loader(delta: np.ndarray, A_real: int, name: str, d_drop: int, r_groups: int, blk_sizes: list[int]):
    t0 = time.time()
    lib = _get_gf2_lib()
    L = 16
    H = math.ceil(A_real / L)
    H_k = H - 2  # 75 full banks (h=1..75), h=76 is partial (l=0,1,2)
    piv_cols, R_mat, bits_real = find_exact_output_basis(delta, A_real, brot=7, lowbits=4)
    m = len(piv_cols)
    B_bits = bits_real[:, piv_cols]  # (A_real, m)

    # Build VALUE-SPACE mixed table T_val[h, l, o] = B[16*h+l, o] ^ B[16*h, o] ^ B[l, o] ^ B[0, o]
    # for h = 1..76 (indexed 0..75), l = 1..15 (indexed 0..14).
    # Note: on h = 76 (idx 75), only l = 1, 2 (slots 0, 1) are fixed!
    T_val = np.zeros((H - 1, 15, m), dtype=np.uint8)
    for h in range(1, H):
        l_max = L if 16 * (h + 1) <= A_real else (A_real - 16 * h)
        for l in range(1, l_max):
            T_val[h - 1, l - 1] = B_bits[16 * h + l] ^ B_bits[16 * h] ^ B_bits[l] ^ B_bits[0]

    # Convert to uint32 (H-1, 15)
    pow2 = (1 << np.arange(m, dtype=np.uint32))
    rows_val = np.ascontiguousarray((T_val.astype(np.uint32) * pow2[None, None, :]).sum(axis=2, dtype=np.uint32))
    # Dropped slices are the LAST d_drop slices: 15-d_drop .. 14 (i.e. LOW = 16-d_drop .. 15, all >= 3 -> FREE on h=76!)
    kept = list(range(15 - d_drop))
    dropped = list(range(15 - d_drop, 15))
    assert sum(blk_sizes) == len(kept)

    # Build blocks ensuring slot 0 (l=1) and slot 1 (l=2) are in different blocks!
    rng = np.random.default_rng(42)
    rest = list(range(2, len(kept)))
    rng.shuffle(rest)
    blocks = []
    pos = 0
    for bi, sz in enumerate(blk_sizes):
        if bi == 0:
            blk = [0] + rest[pos:pos + sz - 1]; pos += sz - 1
        elif bi == 1:
            blk = [1] + rest[pos:pos + sz - 1]; pos += sz - 1
        else:
            blk = rest[pos:pos + sz]; pos += sz
        blocks.append(sorted(blk))

    # Solve kept slices with libgf2plan.dll!
    prods = []  # list of (b1_75, b2_75, s_m)  (on banks h=1..75, i.e., 75-bit ints!)
    tot_rels = 0
    for bi, blk in enumerate(blocks):
        k = len(blk)
        sub_rows = np.ascontiguousarray(rows_val[:H_k, blk], dtype=np.uint32)
        fmask = 0
        rlast = np.zeros(k, dtype=np.uint32)
        for si, gslot in enumerate(blk):
            if gslot in (0, 1):
                fmask |= 1 << si
                rlast[si] = rows_val[H - 2, gslot]
        out_rels = np.zeros((k * m, 3), dtype=np.uint64)
        out_pairs = np.zeros((k * m, 3), dtype=np.uint32)
        out_singles = np.zeros((k * m, 2), dtype=np.uint32)
        out_counts = np.zeros(3, dtype=np.int32)
        pb = lib.gf2_plan_block(
            k, m, H_k,
            sub_rows.ctypes.data_as(C.POINTER(C.c_uint32)),
            fmask,
            rlast.ctypes.data_as(C.POINTER(C.c_uint32)),
            100 + bi * 131, 0.5,
            out_rels.ctypes.data_as(C.POINTER(C.c_uint64)),
            out_pairs.ctypes.data_as(C.POINTER(C.c_uint32)),
            out_singles.ctypes.data_as(C.POINTER(C.c_uint32)),
            out_counts.ctypes.data_as(C.POINTER(C.c_int32)),
        )
        nr, np_b, ns_b = int(out_counts[0]), int(out_counts[1]), int(out_counts[2])
        tot_rels += nr
        rels_b = [int(out_rels[i, 0]) | (int(out_rels[i, 1]) << 64) | (int(out_rels[i, 2]) << 128) for i in range(nr)]
        pairs_b = [(int(out_pairs[i, 0]), int(out_pairs[i, 1]), int(out_pairs[i, 2])) for i in range(np_b)]
        singles_b = [(int(out_singles[i, 0]), int(out_singles[i, 1])) for i in range(ns_b)]
        comp_last = _complete_block_last_row(k, m, rels_b, fmask, [int(x) for x in rlast])
        rhs_b = []
        for h in range(H_k):
            v = 0
            for si, gslot in enumerate(blk):
                v |= int(rows_val[h, gslot]) << (si * m)
            rhs_b.append(v)
        v = 0
        for si in range(k):
            v |= int(comp_last[si]) << (si * m)
        rhs_b.append(v)
        def col_local(fl, vm):
            res = 0
            for si in _set_bits(fl):
                res |= vm << (si * m)
            return res
        A_cols = []
        for f, g, vv in pairs_b:
            A_cols.append(col_local(f, vv))
            A_cols.append(col_local(g, vv))
        for f, vv in singles_b:
            A_cols.append(col_local(f, vv))
        coeffs = _gf2_solve_linear(A_cols, rhs_b, len(A_cols))
        idx = 0
        for f, g, vv in pairs_b:
            b1 = sum(1 << h for h in range(H_k) if (coeffs[h] >> idx) & 1)
            b2 = sum(1 << h for h in range(H_k) if (coeffs[h] >> (idx + 1)) & 1)
            idx += 2
            prods.append((b1, b2, vv))
        for f, vv in singles_b:
            b1 = sum(1 << h for h in range(H_k) if (coeffs[h] >> idx) & 1)
            idx += 1
            prods.append((b1, 0, vv))

    P = len(prods)
    # Now check EXACT linear solvability of each dropped slice using r_groups disjoint bank masks!
    # Partition banks 0..74 into r_groups disjoint chunks!
    bank_groups = [list(range(g, H_k, r_groups)) for g in range(r_groups)]
    # Notice: each dropped slice c has target vector T_val[:75, c, :] of size 75 * m bits.
    # For fixed b1_p, b2_p, s_p:
    #   - u_c[p] adds b1_p ⊗ s_p (on ALL 75 banks!)
    #   - v_c[p] adds b2_p ⊗ s_p (on ALL 75 banks!)
    #   - umx[p, g] adds (b1_p & mask(G_g)) ⊗ s_p (ONLY on banks in G_g!)
    #   - vmx[p, g] adds (b2_p & mask(G_g)) ⊗ s_p (ONLY on banks in G_g!)
    #   - R[g, o] adds mask(G_g) ⊗ e_o (ONLY on banks in G_g!)
    # Notice: since u_c[p] = sum_g umx[p, g], u_c[p] is redundant once ALL r_groups masks partition 0..74!
    # So each bank group G_g is 100% INDEPENDENT of the other groups!
    # Wait: if we ONLY use (r_groups - 1) mixed wires (since group r-1 = full ^ sum_{g<r-1} group_g = u_c ^ sum umx!!),
    # WE SAVE 1 FULL MIXED WIRE PER DROPPED SLICE FOR FREE!!
    # CHECK THAT! With r_groups disjoint groups, u_c (already FREE!) + (r_groups - 1) mixed wires spans ALL r_groups groups!!
    actual_mixed_per_slice = r_groups - 1
    max_def = 0
    tot_def_per_slice = []
    for c_slot in dropped:
        slice_def = 0
        for grp in bank_groups:
            ng = len(grp)
            # Pack target on banks in grp: ng * m bits
            tgt = 0
            for gi, h in enumerate(grp):
                tgt |= int(rows_val[h, c_slot]) << (gi * m)
            cols = []
            # R linear wires: mask(grp) ⊗ e_o for o in 0..m-1
            all_ones_g = sum(1 << (gi * m) for gi in range(ng))
            for o in range(m):
                cols.append(all_ones_g << o)
            # Product columns: (b1_p|_grp) ⊗ s_p and (b2_p|_grp) ⊗ s_p
            for b1, b2, sv in prods:
                v1 = 0
                v2 = 0
                for gi, h in enumerate(grp):
                    if (b1 >> h) & 1:
                        v1 |= sv << (gi * m)
                    if (b2 >> h) & 1:
                        v2 |= sv << (gi * m)
                if v1: cols.append(v1)
                if v2: cols.append(v2)
            rk, res = gf2_rank_and_residual(cols, tgt)
            deficit = ng * m - rk
            slice_def += max(0, res)
            max_def = max(max_def, deficit)
        tot_def_per_slice.append(slice_def)

    tot_mixed_wires = d_drop * actual_mixed_per_slice
    # Note: each residual bit on a slice can be fixed by extra tail products (each tail prod covers ~75 bits on 1 slice or 150 on 2!)
    print(
        f"[{name} m={m:2d}] d={d_drop} blks={blk_sizes} r_grp={r_groups} (mixed={actual_mixed_per_slice}/slice -> {tot_mixed_wires:2d} total) | "
        f"P={P:3d} rels={tot_rels:2d} | max_grp_def={max_def:3d} res_bits={tot_def_per_slice} | "
        f"IF 0-res CCX = 80 + {tot_mixed_wires} + {P} = {80 + tot_mixed_wires + P} ({time.time()-t0:.2f}s)"
    )


zg = np.load(BASE / "sota_strike/chem_astra_8_127_50/guarded.npz", allow_pickle=False)
w = zg["angle_words"].astype(np.int32)
A_real = len(w)
for k in (3, 2, 0):
    d = w[:, 5*k:5*(k+1)].copy()
    if k > 0: d ^= w[:, 5*(k-1):5*k]
    if k == 3:
        test_loader(d, A_real, "k=3", 2, 5, [5, 4, 4])
        test_loader(d, A_real, "k=3", 2, 6, [5, 4, 4])
        test_loader(d, A_real, "k=3", 3, 6, [4, 4, 4])
        test_loader(d, A_real, "k=3", 3, 7, [4, 4, 4])
    elif k == 2:
        test_loader(d, A_real, "k=2", 2, 6, [5, 4, 4])
        test_loader(d, A_real, "k=2", 3, 6, [4, 4, 4])
        test_loader(d, A_real, "k=2", 3, 7, [4, 4, 4])
    elif k == 0:
        test_loader(d, A_real, "k=0", 3, 6, [3, 3, 3, 3])
        test_loader(d, A_real, "k=0", 3, 7, [3, 3, 3, 3])
        test_loader(d, A_real, "k=0", 6, 8, [3, 3, 3])
        test_loader(d, A_real, "k=0", 6, 9, [3, 3, 3])
