#!/usr/bin/env python3
"""Check EXACT subspace of linear combinations of the 34 U5 switch deltas + X[0..21]
that are quadratic WITHOUT P8 (or WITHOUT P8,P6; or WITHOUT P8,P6,P4),
and check if P8, P6, P4 can be erased in 0.00 T or 0.50 T (instead of 1.50 T each = 4.50 T)!"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import sys
import numpy as np
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT / "src"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))
from prefix import solve

u5_route = (
    (0, 4, (2,)), (2, 6, (1, 2)), (0, 8, (0, 2, 3)), (2, 10, (0, 1, 2, 3, 4)),
    (0, 2, (0, 1)), (4, 6, (0, 1)), (8, 10, (0, 1)), (1, 3, (1,)),
    (5, 7, (1, 4)), (1, 5, (1, 2)), (3, 7, (0, 2)), (1, 9, (0, 1, 2, 3, 4)),
    (9, 2, (0,)), (7, 4, (0,)), (5, 6, (0,)), (3, 8, (0,)), (1, 10, (0,)),
)
def eval_ctrl(k, indices):
    f0 = (k >> 0) & 1; f1 = (k >> 1) & 1; f2 = (k >> 2) & 1; f3 = (k >> 3) & 1
    U = [f0, f1, f2, f3, f1 & f2]
    v = 0
    for idx in indices: v ^= U[idx]
    return v

deltas = {}
for k in range(10):
    for lane in (0, 1):
        st = [None] * k + list(range(11 - k))
        for i in range(16, -1, -1):
            a, b, indices = u5_route[i]
            q = eval_ctrl(k, indices)
            d = set()
            if q:
                if st[a] is not None: d.symmetric_difference_update([2 * st[a] + lane])
                if st[b] is not None: d.symmetric_difference_update([2 * st[b] + lane])
                st[a], st[b] = st[b], st[a]
            deltas.setdefault((lane, i), {})[k] = d

# Build stratified test set
rng = np.random.default_rng(42)
xs = []
for k in range(10):
    if k == 9: xs.extend(range(1, 16))
    else:
        lo = 1 << (20 - 2 * k); hi = min(3133453, 1 << (22 - 2 * k))
        xs.extend(range(lo, hi) if hi - lo <= 300 else rng.integers(lo, hi, 350).tolist())
xs = np.array(sorted(set(xs)), dtype=np.int64)
M = len(xs)
k_inv = np.array([9 if x <= 3 else (22 - int(x).bit_length()) // 2 for x in xs], dtype=np.int64)
P = {j: (k_inv >= j).astype(np.uint8) for j in range(1, 10)}
P_odd = P[3] ^ P[5] ^ P[7] ^ P[9]
Xbits = [((xs >> b) & 1).astype(np.uint8) for b in range(22)]

def pack(arr):
    return int.from_bytes(np.packbits(arr.astype(np.uint8), bitorder="little"), "little")

D_keys = [(l, i) for l in (0, 1) for i in range(17)]
D_vals = []
for lane, i in D_keys:
    arr = np.zeros(M, dtype=np.uint8)
    for k in range(10):
        bs = deltas[(lane, i)][k]
        if not bs: continue
        mask_k = (k_inv == k)
        if not np.any(mask_k): continue
        v = np.zeros(M, dtype=np.uint8)
        for b in bs: v ^= Xbits[b]
        arr[mask_k] ^= v[mask_k]
    D_vals.append(arr)

ONE = (1 << M) - 1

def find_quad_subspace_of_D(base_arrs):
    """Find ALL linear combinations of D_vals that lie in quad(base_arrs)!"""
    b_pk = [pack(a) for a in base_arrs]
    q_cols = [ONE] + b_pk + [b_pk[i] & b_pk[j] for i in range(len(b_pk)) for j in range(i + 1, len(b_pk))]
    basis = {}
    for w in q_cols:
        while w:
            p = w.bit_length() - 1
            if p not in basis: basis[p] = w; break
            w ^= basis[p]
    # Reduce each D_val modulo basis, and find nullspace of the reduced D_vals!
    d_basis = {}
    in_q = []
    for idx, d_arr in enumerate(D_vals):
        w = pack(d_arr)
        while w:
            p = w.bit_length() - 1
            if p in basis: w ^= basis[p]
            else: break
        # Wait: need full reduction against basis!
        w = pack(d_arr)
        for p in sorted(basis.keys(), reverse=True):
            if (w >> p) & 1: w ^= basis[p]
        m = 1 << idx
        while w:
            p = w.bit_length() - 1
            if p not in d_basis: d_basis[p] = (w, m); break
            bw, bm = d_basis[p]
            w ^= bw; m ^= bm
        else:
            in_q.append(m)
    # Build arrays for each linear combination in in_q
    vecs = []
    for cm in in_q:
        arr = np.zeros(M, dtype=np.uint8)
        for j in range(len(D_vals)):
            if (cm >> j) & 1: arr ^= D_vals[j]
        vecs.append((cm, arr))
    return vecs

def is_quad(target_arr, arrs):
    b_pk = [pack(a) for a in arrs]
    cols = [ONE] + b_pk + [b_pk[i] & b_pk[j] for i in range(len(b_pk)) for j in range(i + 1, len(b_pk))]
    return solve(cols, pack(target_arr)) is not None

# Test 1: Linear combinations of D_vals quadratic in (P1, P2, P4, P6, P_odd, X) [NO P8!]
b_no8 = [P[1], P[2], P[4], P[6], P_odd] + Xbits
w_no8 = find_quad_subspace_of_D(b_no8)
print(f"Linear combos of D quadratic WITHOUT P8: dim = {len(w_no8)} / 34!")
print(f"  Is P8 quadratic in (P1..P6, P_odd, X, ALL {len(w_no8)} no-P8 combos)? {is_quad(P[8], b_no8 + [a for _, a in w_no8])}")

# Test 2: WITHOUT P8, P6!
b_no6 = [P[1], P[2], P[4], P_odd] + Xbits
w_no6 = find_quad_subspace_of_D(b_no6)
print(f"Linear combos of D quadratic WITHOUT P8,P6: dim = {len(w_no6)} / 34!")
print(f"  Is P6 quadratic in (P1..P4, P_odd, X, ALL {len(w_no6)} no-P8/P6 combos)? {is_quad(P[6], b_no6 + [a for _, a in w_no6])}")

# Test 3: WITHOUT P8, P6, P4!
b_no4 = [P[1], P[2], P_odd] + Xbits
w_no4 = find_quad_subspace_of_D(b_no4)
print(f"Linear combos of D quadratic WITHOUT P8,P6,P4: dim = {len(w_no4)} / 34!")
print(f"  Is P4 quadratic in (P1,P2, P_odd, X, ALL {len(w_no4)} no-P8/P6/P4 combos)? {is_quad(P[4], b_no4 + [a for _, a in w_no4])}")

# Test 4: WHAT IF WE ALSO ALLOW POSTPONING 1-3 SWITCHES (like skip did!), OR USING A 1-CCZ FOR P8, P6, P4?!
# Check if P8 = P6 & (~X6 & ~X7 & ~X8 & ~X9) has a 1-CCZ in (P6, P_odd, X[6..9], w_no8)!
# Wait: FIRST check if P8 is quadratic in (P1..P6, P_odd, X, A0, A1, w_no8) -- wait, A0 uses P8!
# Check what happens if we erase P8 FIRST using P_odd + w_no8 + 1 CCZ!
print("\n=== Check 1-CCZ (0.50 T!) for P8, P6, P4 using no-P_k witness combos ===")
# Even better: check on JUST (P6, P_odd, X6..X9) + any w_no8 that touches k6, k7!
for name, tgt, base_b, ws in [
    ("P8", P[8], b_no8, w_no8),
    ("P6", P[6], b_no6, w_no6),
    ("P4", P[4], b_no4, w_no4),
]:
    # Print which k's the combos in ws are non-zero on!
    print(f"  {name} no-self combos ({len(ws)}):")
    for cm, arr in ws[:8]:
        ks = [k for k in range(10) if np.any(arr[k_inv == k])]
        sws = [D_keys[j] for j in range(34) if (cm >> j) & 1]
        print(f"    ks={ks} sws={sws[:5]}{'...' if len(sws)>5 else ''}")
