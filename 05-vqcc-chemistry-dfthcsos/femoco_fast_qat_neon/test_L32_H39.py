# SPDX-License-Identifier: Apache-2.0
"""5-second benchmark of L=32, H=39 (only 32 bank ancillas -> 50 free ancillas inside 128 qubits!)
with our Disjoint-Bank Mixed-Slice Linear Compiler on k=0, 1, 5, 7, 11 (m=30) AND check m_red on k=0..14!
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
from fullxor_compiler import _set_bits


def gf2_rank_and_residual(cols_int: list[int], target_int: int) -> tuple[int, int]:
    piv: dict[int, int] = {}
    for v in cols_int:
        while v:
            p = v.bit_length() - 1
            if p in piv:
                v ^= piv[p]
            else:
                piv[p] = v
                break
    rem = target_int
    res_bits = 0
    while rem:
        p = rem.bit_length() - 1
        if p in piv:
            rem ^= piv[p]
        else:
            res_bits += 1
            rem ^= 1 << p
    return len(piv), res_bits

zg = np.load(BASE / "sota_strike/chem_astra_8_127_50/guarded.npz", allow_pickle=False)
w = zg["angle_words"].astype(np.int32)
A_real = len(w)

# Check m_red under L=8 (lowbits=3), L=16 (lowbits=4), L=32 (lowbits=5)!
for lb in (3, 4, 5):
    ms = []
    for k in range(15):
        d = w[:, 5*k:5*(k+1)].copy()
        if k > 0: d ^= w[:, 5*(k-1):5*k]
        piv, _, _ = find_exact_output_basis(d, A_real, brot=7, lowbits=lb)
        ms.append(len(piv))
    print(f"lowbits={lb} (L={1<<lb:2d}, H={math.ceil(A_real/(1<<lb)):3d}): sum(m_red)={sum(ms)} | {ms}")


def test_L32(delta: np.ndarray, A_real: int, name: str, d_drop: int, r_groups: int, blk_sizes: list[int]):
    t0 = time.time()
    lib = _get_gf2_lib()
    lowbits = 5
    L = 32
    H = math.ceil(A_real / L)  # 39
    H_k = H - 2  # 37 full non-constant banks (h=1..37), h=38 is partial (l=0,1,2)
    piv_cols, R_mat, bits_real = find_exact_output_basis(delta, A_real, brot=7, lowbits=lowbits)
    m = len(piv_cols)
    B_bits = bits_real[:, piv_cols]

    T_val = np.zeros((H - 1, L - 1, m), dtype=np.uint8)
    for h in range(1, H):
        l_max = L if L * (h + 1) <= A_real else (A_real - L * h)
        for l in range(1, l_max):
            T_val[h - 1, l - 1] = B_bits[L * h + l] ^ B_bits[L * h] ^ B_bits[l] ^ B_bits[0]

    pow2 = (1 << np.arange(m, dtype=np.uint32))
    rows_val = np.ascontiguousarray((T_val.astype(np.uint32) * pow2[None, None, :]).sum(axis=2, dtype=np.uint32))
    n_kept = (L - 1) - d_drop
    dropped = list(range(n_kept, L - 1))
    assert sum(blk_sizes) == n_kept

    rng = np.random.default_rng(42)
    rest = list(range(2, n_kept))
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

    prods = []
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
            100 + bi * 131, 0.4,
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
    bank_groups = [list(range(g, H_k, r_groups)) for g in range(r_groups)]
    actual_mixed_per_slice = r_groups - 1
    max_def = 0
    tot_res = 0
    for c_slot in dropped:
        for grp in bank_groups:
            ng = len(grp)
            tgt = 0
            for gi, h in enumerate(grp):
                tgt |= int(rows_val[h, c_slot]) << (gi * m)
            cols = []
            all_ones_g = sum(1 << (gi * m) for gi in range(ng))
            for o in range(m):
                cols.append(all_ones_g << o)
            for b1, b2, sv in prods:
                v1 = 0; v2 = 0
                for gi, h in enumerate(grp):
                    if (b1 >> h) & 1: v1 |= sv << (gi * m)
                    if (b2 >> h) & 1: v2 |= sv << (gi * m)
                if v1: cols.append(v1)
                if v2: cols.append(v2)
            rk, res = gf2_rank_and_residual(cols, tgt)
            max_def = max(max_def, ng * m - rk)
            tot_res += res
    tot_mixed = d_drop * actual_mixed_per_slice
    # Qubits if all 26 low + 32 high + tot_mixed live at once: 46 + 58 + tot_mixed (or sliding low -> 46 + 32 + 6 + tot_mixed!)
    q_slide = 46 + 32 + 6 + tot_mixed
    print(
        f"[L32 {name} m={m:2d}] d={d_drop:2d} n_kept={n_kept:2d} r_grp={r_groups} (mx={tot_mixed:2d}, q_slide={q_slide:3d}) | "
        f"P={P:3d} rels={tot_rels:3d} | max_def={max_def:3d} tot_res={tot_res:4d} | "
        f"CCX = 58 + {tot_mixed} + {P} = {58 + tot_mixed + P} ({time.time()-t0:.2f}s)"
    )

d0 = w[:, 0:5]
test_L32(d0, A_real, "k=0", 15, 3, [2]*8)
test_L32(d0, A_real, "k=0", 17, 3, [2]*7)
test_L32(d0, A_real, "k=0", 17, 4, [2]*7)
test_L32(d0, A_real, "k=0", 19, 4, [2]*6)
test_L32(d0, A_real, "k=0", 13, 3, [3]*6)
test_L32(d0, A_real, "k=0", 16, 3, [3]*5)
test_L32(d0, A_real, "k=0", 19, 4, [3]*4)
