#!/usr/bin/env python3
"""Check if recording 0-T witness parities during U5 reverse NORM's 34 CSWAPs
(using the 6 idle free wires at Q35!) turns P8, P6, P4 from 1.50 T each (4.50 T)
into 0.00 T (quadratic) or 0.50 T (1-CCZ) each -> saving 3.0 to 4.5 T in NORM!"""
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

# Exact u5_route from norm_root.py (executed in reverse i = 16..0):
u5_route = (
    (0, 4, (2,)),
    (2, 6, (1, 2)),
    (0, 8, (0, 2, 3)),
    (2, 10, (0, 1, 2, 3, 4)),
    (0, 2, (0, 1)),
    (4, 6, (0, 1)),
    (8, 10, (0, 1)),
    (1, 3, (1,)),
    (5, 7, (1, 4)),
    (1, 5, (1, 2)),
    (3, 7, (0, 2)),
    (1, 9, (0, 1, 2, 3, 4)),
    (9, 2, (0,)),
    (7, 4, (0,)),
    (5, 6, (0,)),
    (3, 8, (0,)),
    (1, 10, (0,)),
)

# For each k in 0..9, trace the exact permutation of positions 0..10 in even/odd lanes
# and record the EXACT delta (X_after ^ X_before) of each switch i=16..0!
# Remember: in reverse NORM, right before the 34 CSWAPs, for class k in 0..9:
#   X holds x << (2*k) (Wait: small inputs x=1,2,3 are at k=9 with x << 18).
#   After the 34 CSWAPs (in reverse i=16..0), X holds x (original unshifted word, bits 0..21)!
#   So at entry to reverse 34 CSWAPs: position p in lane `lane` holds original X[2*(p - k) + lane] if p >= k else 0!
#   Wait: let's verify by running the 17 switches forward vs reverse on symbolic labels 0..10!
def eval_ctrl(k, indices):
    f0 = (k >> 0) & 1; f1 = (k >> 1) & 1; f2 = (k >> 2) & 1; f3 = (k >> 3) & 1
    U = [f0, f1, f2, f3, f1 & f2]
    v = 0
    for idx in indices: v ^= U[idx]
    return v

print("=== Verify u5_route permutation & switch deltas for k = 0..9 ===")
# For each switch i (0..16), when we record `cx(y, rec); cswap(q, y, z); cx(y, rec)`,
# rec ^= q * (y ^ z)!
# Express each switch delta D[lane][i] as a vector of (k, bit_pos) where bit_pos in 0..21 (original X)!
deltas = {}  # (lane, i) -> {k: set of orig X bit indices}
for k in range(10):
    # Initial state at entry to reverse (i=16..0): shifted by k -> pos p holds orig pos (p - k) if p >= k else None
    st_even = [None] * k + list(range(11 - k))
    st_odd = [None] * k + list(range(11 - k))
    for lane, st in ((0, st_even), (1, st_odd)):
        for i in range(16, -1, -1):
            a, b, indices = u5_route[i]
            q = eval_ctrl(k, indices)
            d = set()
            if q:
                if st[a] is not None: d.symmetric_difference_update([2 * st[a] + lane])
                if st[b] is not None: d.symmetric_difference_update([2 * st[b] + lane])
                st[a], st[b] = st[b], st[a]
            deltas.setdefault((lane, i), {})[k] = d
    # Check if st_even == [0..10-k, None*k] (Wait: after reverse, it should be unshifted: [0..10-k] + [None]*k!)
    assert st_even[:11-k] == list(range(11 - k)) and all(x is None for x in st_even[11-k:]), (k, st_even)
    assert st_odd[:11-k] == list(range(11 - k)) and all(x is None for x in st_odd[11-k:]), (k, st_odd)
print("  u5_route verified exact unshift for all k=0..9!")

# Note: for k in 0..9, the leading bits of original X are:
#   bit 21-2*k (odd) and bit 20-2*k (even), with (X[20-2k] | X[21-2k]) == 1 and all higher bits == 0!
#   Wait: for k=9 (4 <= x <= 15 OR x <= 3): wait, for x=1,2,3 (mapped to k=9):
#   Look at norm_root.py lines 236-247: u1..u3 map x=1,2,3 to x << 18 (so bit 18, 19 -> after shift by 9 -> bits 0, 1!),
#   so at k=9, X[0..3] holds x (1..15) and X[4..21] == 0!
#   In general, for ANY k in 0..8: X[20-2k] | X[21-2k] == 1, and X[b] == 0 for all b >= 22-2k!
#   Specifically:
#     k=0: lead=(20,21)
#     k=1: lead=(18,19)
#     k=2: lead=(16,17)
#     k=3: lead=(14,15)
#     k=4: lead=(12,13)
#     k=5: lead=(10,11)
#     k=6: lead=(8,9)
#     k=7: lead=(6,7)
#     k=8: lead=(4,5)
#     k=9: lead=(0..3), X[4..21]=0!

print("\n=== Check switch deltas D[lane][i] (which orig X bits fire at each k=0..9) ===")
for lane in (0, 1):
    print(f"Lane {lane}:")
    for i in range(17):
        parts = []
        for k in range(10):
            # Keep ONLY bits b < 22 - 2*k (higher bits are guaranteed 0 on class k!)
            live_b = sorted(b for b in deltas[(lane, i)][k] if b < (4 if k == 9 else 22 - 2 * k))
            if live_b:
                parts.append(f"k{k}:{live_b}")
        print(f"  sw{i:2d} {u5_route[i][0]:2d}<->{u5_route[i][1]:2d} U={u5_route[i][2]}: " + ", ".join(parts))

# NOW TEST ON 8,192 RANDOM LEGAL INPUTS (spanning ALL k=0..9 including x=1..255!):
# What is the EXACT space of 0-T witness wires we can build (any XOR subset of the 34 switch deltas + X[0..21])
# that are PURE QUADRATIC in (P1, P2, P4, P6, P8, X[0..21]) (so they erase in 0.00 T!!)?
# Wait: remember ANY linear combination of switch deltas D[lane][i] is AUTOMATICALLY quadratic in
# (P1, P2, P4, P6, P8, P_odd, X[0..21]) IF its control U_i is linear in (P1, P2, P4, P6, P8, P_odd)!!
# Wait: ALL 17 switches have controls in span(U5) = span(P1, P2, P4, P6, P8, P_odd)!!
# So EVERY SINGLE switch delta D[lane][i] is AUTOMATICALLY quadratic in (P1, P2, P4, P6, P8, P_odd, X)!!
# WAIT A SECOND!! CHECK IF ANY SUBSET OF SWITCH DELTAS IS QUADRATIC IN (P1, P2, P4, P6, P8, X) *WITHOUT* P_odd!!
# Even better: we ONLY erase P_odd AFTER we use P_odd? NO! P_odd = P3^P5^P7^P9 is ALREADY erased in 0.00 T
# using (P1, P2, P4, P6, P8, A0, A1, X)!!
# So if we erase P8 FIRST (while P_odd is STILL LIVE?!), OR keep extra witness wires B0, B1, C0, C1...
# Let's test directly on 4,096 legal inputs (all k=0..9)!

rng = np.random.default_rng(42)
xs = []
for k in range(10):
    if k == 9:
        xs.extend(range(1, 16))
    else:
        lo = 1 << (20 - 2 * k)
        hi = min(3133453, 1 << (22 - 2 * k))
        if hi - lo <= 300:
            xs.extend(range(lo, hi))
        else:
            xs.extend(rng.integers(lo, hi, 350).tolist())
xs = np.array(sorted(set(xs)), dtype=np.int64)
M = len(xs)
print(f"\n=== Testing quadratic / 1-CCZ erasure of P8, P6, P4 on {M} stratified inputs across all k=0..9 ===")

# Compute k_inv (note x=1,2,3 -> k_inv=9!), P_even, P_odd, X bits, and all 34 switch deltas!
k_inv = np.zeros(M, dtype=np.int64)
for idx, x in enumerate(xs):
    if x <= 3: k_inv[idx] = 9
    else:
        bl = int(x).bit_length()
        k_inv[idx] = (22 - bl) // 2
P = {j: (k_inv >= j).astype(np.uint8) for j in range(1, 10)}
P_odd = P[3] ^ P[5] ^ P[7] ^ P[9]
Xbits = [((xs >> b) & 1).astype(np.uint8) for b in range(22)]

def pack(arr):
    return int.from_bytes(np.packbits(arr.astype(np.uint8), bitorder="little"), "little")

# Compute exact value of each switch delta (lane, i) on xs!
D_vals = {}
for lane in (0, 1):
    for i in range(17):
        arr = np.zeros(M, dtype=np.uint8)
        for k in range(10):
            bs = deltas[(lane, i)][k]
            if not bs: continue
            mask_k = (k_inv == k)
            if not np.any(mask_k): continue
            v = np.zeros(M, dtype=np.uint8)
            for b in bs: v ^= Xbits[b]
            arr[mask_k] ^= v[mask_k]
        D_vals[(lane, i)] = arr

# Verify which linear combinations of D_vals[(lane, i)] are quadratic in (P1, P2, P4, P6, P8, X) [NO P_odd!]:
# Note: U5 = [f0, f1, f2, f3, f1&f2]. In terms of P:
#   P_odd = f0 ^ f1 ^ P1, P2 = f1^f2^f3^f1&f2, P4 = f2^f3, P6 = f1&f2 ^ f3, P8 = f3!
# So a switch control uses P_odd iff index 0 (f0) is in its indices!
# Look at u5_route: indices WITHOUT 0 are i in {0, 1, 7, 8, 9} (ONLY 5 switches per lane don't use f0)!
# WAIT A SECOND!! We can STILL record ANY subset of all 34 switches onto witness wires W_0..W_r,
# and erase W_0..W_r BEFORE erasing P_odd (because W_r is linear in (U5 * X) = quadratic in (P_odd, P1, P2, P4, P6, P8, X)!!)!
# WAIT A SECOND!! If we erase P8, P6, P4 BEFORE erasing P_odd?
# Check if P_odd is STILL quadratic in (P1, P2, P4, P6, A0, A1, X) WITHOUT P8? No, P_odd uses P8!
# SO check: what can erase P8 using ONLY (P1, P2, P4, P6, A0, A1, X) + ANY subset of 34 switches (that don't use P8!)??
# Even better: check FIRST if P8, P6, P4 are quadratic in ALL (P1, P2, P4, P6, P_odd, X, D_even, D_odd)!!
# Wait: for P8 to be erased via HMR(P8), the repair formula MUST NOT use P8 itself!
# Which switch deltas do NOT depend on P8 (i.e. same value on k=8 and k=9? No, wait: switch control uses P8 iff
# changing k=6->8 or 7->9 changes the switch? No, when erasing P8, P8 is GONE, so the witness wire W must ALREADY
# be live BEFORE P8 is measured, AND AFTER P8 is measured W itself must be erased WITHOUT P8!!)!
# AHA!! Let's check:
# 1) When erasing P8 (first!): live wires are {P1, P2, P4, P6, P_odd, X[0..21]} + any recorded witnesses W!
#    For W to be erasable AFTER P8 is gone, W must be quadratic in {P1, P2, P4, P6, P_odd, X[0..21], other Ws}!
#    Wait: what if W DOES depend on P8, we just erase W BEFORE P8? Then W isn't live when P8 is erased!
#    What if W depends on P8 ONLY via `P8 * X[4]` -> wait, on k=9 X[4]=0, on k=8 X[4] might be 1!
# Let's check which of the 34 switch deltas are quadratic in {P1, P2, P4, P6, P_odd, X[0..21]} (NO P8!)!!
ONE = (1 << M) - 1
def check_in_quad(target_arr, basis_arrs, names):
    b_pk = [pack(a) for a in basis_arrs]
    cols = [ONE] + b_pk + [b_pk[i] & b_pk[j] for i in range(len(b_pk)) for j in range(i + 1, len(b_pk))]
    sol = solve(cols, pack(target_arr))
    return sol is not None

# Test for EACH target in (P8, P6, P4):
# First check if P8 is quadratic in {P1, P2, P4, P6, P_odd, X[0..21], ALL switch deltas that don't need P8}!
# Wait: in X[0..21], which bits are even relevant to k=6,7,8,9? X[0..11] (and P1,P2,P4,P6,P_odd)!
# Check ALL 34 switch deltas for quadraticity WITHOUT P8!
base_no8 = [P[1], P[2], P[4], P[6], P_odd] + Xbits
good_no8 = []
for lane in (0, 1):
    for i in range(17):
        if check_in_quad(D_vals[(lane, i)], base_no8, []):
            good_no8.append((lane, i))
print(f"  Switch deltas quadratic WITHOUT P8: {len(good_no8)}/34 -> {good_no8}")

# Check if P8 is quadratic in base_no8 + good_no8!!
ext_no8 = base_no8 + [D_vals[k] for k in good_no8]
print(f"  Is P8 PURE QUADRATIC (0.00 T!) in (P1,P2,P4,P6,P_odd,X,good_no8)? {check_in_quad(P[8], ext_no8, [])}")

# Also check WITH P_odd ALREADY ERASED (so no P_odd, using ONLY P1,P2,P4,P6,X + good_no8_noodd)!
base_no8_noodd = [P[1], P[2], P[4], P[6]] + Xbits
good_no8_noodd = [(l, i) for l in (0, 1) for i in range(17) if check_in_quad(D_vals[(l, i)], base_no8_noodd, [])]
print(f"  Switch deltas quadratic WITHOUT P8, P_odd: {len(good_no8_noodd)}/34 -> {good_no8_noodd}")
print(f"  Is P8 PURE QUADRATIC (0.00 T!) in (P1,P2,P4,P6,X,good_no8_noodd)? {check_in_quad(P[8], base_no8_noodd + [D_vals[k] for k in good_no8_noodd], [])}")

# Check if P8 is quadratic in (P1,P2,P4,P6,P_odd,X, ALL 34 switch deltas) — upper bound on what's even possible!
all_d = [D_vals[(l, i)] for l in (0, 1) for i in range(17)]
print(f"  Is P8 PURE QUADRATIC in (P1..P6, P_odd, X, ALL 34 deltas)? {check_in_quad(P[8], base_no8 + all_d, [])}")

# Check P6 without P8, P6!
base_no6 = [P[1], P[2], P[4], P_odd] + Xbits
good_no6 = [(l, i) for l in (0, 1) for i in range(17) if check_in_quad(D_vals[(l, i)], base_no6, [])]
print(f"  Switch deltas quadratic WITHOUT P8, P6: {len(good_no6)}/34")
print(f"  Is P6 PURE QUADRATIC (0.00 T!) in (P1,P2,P4,P_odd,X,good_no6)? {check_in_quad(P[6], base_no6 + [D_vals[k] for k in good_no6], [])}")
print(f"  Is P6 PURE QUADRATIC in (P1,P2,P4,P_odd,X,ALL 34 deltas)? {check_in_quad(P[6], base_no6 + all_d, [])}")

# Check P4 without P8, P6, P4!
base_no4 = [P[1], P[2], P_odd] + Xbits
good_no4 = [(l, i) for l in (0, 1) for i in range(17) if check_in_quad(D_vals[(l, i)], base_no4, [])]
print(f"  Switch deltas quadratic WITHOUT P8, P6, P4: {len(good_no4)}/34")
print(f"  Is P4 PURE QUADRATIC (0.00 T!) in (P1,P2,P_odd,X,good_no4)? {check_in_quad(P[4], base_no4 + [D_vals[k] for k in good_no4], [])}")
print(f"  Is P4 PURE QUADRATIC in (P1,P2,P_odd,X,ALL 34 deltas)? {check_in_quad(P[4], base_no4 + all_d, [])}")
