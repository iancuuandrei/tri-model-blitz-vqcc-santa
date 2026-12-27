# SPDX-License-Identifier: Apache-2.0
"""Fast diagnostic:
1. Check exact dead words (AMP == 0) in guarded.npz per loader and whether optimizing dead words
   alone creates ANY extra zero-mixed output linear relations (lowering m_red at 0.000000 mHa!).
2. Benchmark [3, 3, 3, 3, 3] block partition on m=30 loaders (k=0, 1, 5, 7, 11) with libgf2plan.dll!
3. Price bit-1 AND bit-0 zero-mixed parities across ALL 15 loaders using C++20 femoco_price_bitplane_batch!
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "2"

import ctypes as C
import math
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
MANWITHACAT = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\tools\dfthc-refit")
for _p in (str(HERE), str(MANWITHACAT), str(BASE / "data/official/verifiers")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import price_words as pw
from fast_solver_engine import load_femoco_data
from femoco_fast import FemocoFastSolver
from general_fullxor_compiler import _get_gf2_lib, find_exact_output_basis
from fullxor_compiler import mobius_1d

t0 = time.time()
zg = np.load(BASE / "sota_strike/chem_astra_8_127_50/guarded.npz", allow_pickle=False)
w0 = zg["W"].astype(np.float64)
words0 = zg["angle_words"].astype(np.int32)
edges = zg["tree_edges"].astype(np.int64)
R, B, C_dim = w0.shape
A_real = words0.shape[0]
J = 5

# 1. Exact dead words per loader!
amp = pw.parent_amplitude(words0, edges, brot=7)
dead_mask = (amp == 0.0)
print(f"Total exact dead words (AMP==0): {int(dead_mask.sum())} / {dead_mask.size}")
for k in range(15):
    dm = dead_mask[:, 5*k:5*(k+1)]
    d = words0[:, 5*k:5*(k+1)].copy()
    if k > 0:
        d ^= words0[:, 5*(k-1):5*k]
    piv, _, _ = find_exact_output_basis(d, A_real, brot=7)
    print(f"  loader k={k:2d}: m_red={len(piv):2d} | dead={int(dm.sum()):3d} (by col: {[int(dm[:,j].sum()) for j in range(5)]})")

# 2. Test [3,3,3,3,3] on k=0 (m=30) with libgf2plan.dll!
lib = _get_gf2_lib()
d0 = words0[:, 0:5]
piv, R_mat, bits_real = find_exact_output_basis(d0, A_real, brot=7)
m_red = len(piv)
L = 16
H = math.ceil(A_real / L)
hb = (H - 1).bit_length()
pad_b = np.zeros((1 << hb, L, m_red), dtype=np.uint8)
flat_b = np.zeros((L * H, m_red), dtype=np.uint8)
flat_b[:A_real] = bits_real[:, piv]
pad_b[:H] = flat_b.reshape(H, L, m_red)
C_b = mobius_1d(np.moveaxis(mobius_1d(np.moveaxis(pad_b, 1, 0)), 0, 1))[:H].transpose(1, 0, 2)
pow2 = (1 << np.arange(m_red, dtype=np.uint32))
rows_all = np.ascontiguousarray((C_b[1:, 1:, :].astype(np.uint32) * pow2[None, None, :]).sum(axis=2, dtype=np.uint32).T)
H_k = 75
for name, blks in [("[4,4,4,3]", [[0,2,3,4],[1,5,6,7],[8,9,10,11],[12,13,14]]),
                   ("[3,3,3,3,3]", [[0,2,3],[1,4,5],[6,7,8],[9,10,11],[12,13,14]])]:
    tot_p = 0
    tot_r = 0
    for bi, blk in enumerate(blks):
        k_sz = len(blk)
        sub = np.ascontiguousarray(rows_all[:H_k, blk], dtype=np.uint32)
        fmask = 0
        rlast = np.zeros(k_sz, dtype=np.uint32)
        for si, gslot in enumerate(blk):
            if gslot in (0, 1):
                fmask |= 1 << si
                rlast[si] = rows_all[H - 2, gslot]
        out_rels = np.zeros((k_sz * m_red, 3), dtype=np.uint64)
        out_pairs = np.zeros((k_sz * m_red, 3), dtype=np.uint32)
        out_singles = np.zeros((k_sz * m_red, 2), dtype=np.uint32)
        out_counts = np.zeros(3, dtype=np.int32)
        pb = lib.gf2_plan_block(
            k_sz, m_red, H_k,
            sub.ctypes.data_as(C.POINTER(C.c_uint32)),
            fmask,
            rlast.ctypes.data_as(C.POINTER(C.c_uint32)),
            42 + bi * 131, 0.8,
            out_rels.ctypes.data_as(C.POINTER(C.c_uint64)),
            out_pairs.ctypes.data_as(C.POINTER(C.c_uint32)),
            out_singles.ctypes.data_as(C.POINTER(C.c_uint32)),
            out_counts.ctypes.data_as(C.POINTER(C.c_int32)),
        )
        tot_p += pb
        tot_r += int(out_counts[0])
    print(f"[k=0 m=30] {name:12s} -> prods={tot_p}, rels={tot_r}, total_ccx={80 + tot_p}")

# 3. Price bit-0 AND bit-1 single-column AND 5-column zero-mixed parity across ALL 15 loaders!
data = load_femoco_data(K_z=750)
solver = FemocoFastSolver(R, B, C_dim, edges, data["G"], brot=7, gauge_mode=0, num_threads=2)
solver.set_state(words0[76:], w0)
e2_base = solver.error2()
print(f"\nBase e2 = {e2_base*1e3:.6f} mHa ({time.time()-t0:.1f}s)")

# Price bit 0 and bit 1 across ALL 75 columns in ONE C++20 OpenMP pass each!
t1 = time.time()
c_b0, _ = solver.price_bitplane_batch(0, 75, 0)
c_b1, _ = solver.price_bitplane_batch(0, 75, 1)
solver.close()
print(f"C++20 priced ALL 75 cols x 1143 rows for bit0 & bit1 in {time.time()-t1:.2f}s!")

# For each loader k and bit b in (0, 1), compute exact cheapest 1-parity zero-mixed projection cost!
# Note: in delta = w_k ^ w_{k-1}, flipping bit b of column j in loader k flips delta_k[:, j] AND delta_{k+1}[:, j]!
# Wait: for a SINGLE-column bit-b zero-mixed target on delta_k, if we look at cumulative words0 directly:
# A zero-mixed parity across a linear combination of the 5 columns of delta_k (e.g. mask over 5 cols)
# costs at most sum_{(h,l) where mismatch} min_{j in mask} cost(row, 5*k+j) (on rows 76..1218; rows 0..75 fixed by g_high!).
# Even better: check per-loader cheapest column AND 5-col parity cost for bit0 & bit1!
print("\nPer-loader raw bit-plane parity cost estimates (e2 delta in mHa, BEFORE CD/refit recovery!):")
print("  k | m_red | b0_mincol(mHa) | b0_5xor(mHa) | b1_mincol(mHa) | b1_5xor(mHa) | b1_all5_sum(mHa)")
e2_sq0 = e2_base * e2_base
for k in range(15):
    d = words0[:, 5*k:5*(k+1)].copy()
    if k > 0:
        d ^= words0[:, 5*(k-1):5*k]
    piv, _, _ = find_exact_output_basis(d, A_real, brot=7)
    # Approximate cost of zero-mixing a random 50% bit vector by flipping cheapest col in mask:
    # ~0.5 * sum_rb cost_col (exact for 1 col, exact upper bound for 5-col XOR using min across 5 cols!)
    cs0 = c_b0[:, 5*k:5*(k+1)]
    cs1 = c_b1[:, 5*k:5*(k+1)]
    b0_mincol = (math.sqrt(e2_sq0 + 0.5 * float(np.min(cs0.sum(axis=0)))) - e2_base) * 1e3
    b0_5xor = (math.sqrt(e2_sq0 + 0.5 * float(np.min(cs0, axis=1).sum())) - e2_base) * 1e3
    b1_mincol = (math.sqrt(e2_sq0 + 0.5 * float(np.min(cs1.sum(axis=0)))) - e2_base) * 1e3
    b1_5xor = (math.sqrt(e2_sq0 + 0.5 * float(np.min(cs1, axis=1).sum())) - e2_base) * 1e3
    b1_all5 = (math.sqrt(e2_sq0 + 0.5 * float(cs1.sum())) - e2_base) * 1e3
    print(f" {k:2d} |  {len(piv):2d}   | {b0_mincol:14.4f} | {b0_5xor:12.4f} | {b1_mincol:14.4f} | {b1_5xor:12.4f} | {b1_all5:16.4f}")
