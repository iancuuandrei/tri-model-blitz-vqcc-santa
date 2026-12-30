#!/usr/bin/env python3
"""Test P^=1, U^=1 scale-folding precision & collisions, U[0] structure, and exact cost of
freeing q26 (reg[22]) and z (reg[23]) + END width bottlenecks."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys, math
import numpy as np
from pathlib import Path

KEY13 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\work\key13")
sys.path.insert(0, str(KEY13))
sys.path.insert(0, str(KEY13 / "vendor"))

import imodel as M, exception as E, folded as FL, idle as ID, router as RT, oracle as OR

coef = OR.config("root")
h_cor = FL.correction()
x_s = np.arange(1, 65536, dtype=np.int64)
k_s, q_s, P_s, D_in_s, _ = E.adjust_pre_div2(x_s)
tol_u64 = np.array([math.isqrt((1 << 130) // int(xi)) >> 25 for xi in x_s], dtype=np.uint64)
targ_u64 = np.array([((math.isqrt((1 << 130) // int(xi)) + 1) >> 1) & ((1 << 64) - 1) for xi in x_s], dtype=np.uint64)

def eval_from_u(xs, ks, qs, us):
    if us.min() < -524288 or us.max() >= 524288:
        return float("inf"), -1, len(xs)
    ys, _ = ID.adjusted(qs, us, ks)
    w = RT.observable(ys, ks)
    exp_ph = np.zeros(len(xs), dtype=np.uint64)
    for i in range(36):
        delta = coef["delta"][i] if i < 33 else 0
        bit = ((w >> i) & 1).astype(np.uint64)
        exp_ph += np.uint64(1 << (28 + i)) * bit
        if i < 33:
            exp_ph += np.uint64(delta & ((1 << 64) - 1)) * bit
    exp_ph += np.uint64(coef["bias"] % (1 << 64))
    exp_ph += E.offset(xs).astype(np.uint64) << 61
    err = np.abs((exp_ph - targ_u64[xs - 1]).view(np.int64)).astype(np.uint64)
    ratios = err / tol_u64[xs - 1].astype(np.float64)
    bad = int(np.sum(err > tol_u64[xs - 1]))
    idx = int(np.argmax(ratios))
    return float(ratios[idx]), int(xs[idx]), bad

print("=== 1. PERTURBING P^=1 OR U^=1 ON k in [4..6] AND [6..6] ===")
for km in (3, 4, 5, 6):
    mask = (k_s >= km) & (k_s <= 6)
    # P ^= 1
    Pp = P_s[mask] ^ 1
    up = 2 * Pp + h_cor[(Pp >> 7) + 2048]
    r, wx, bad = eval_from_u(x_s[mask], k_s[mask], q_s[mask], up)
    print(f"  P ^= 1 on k in [{km}..6]: max_ratio={r:.6f} at x={wx}, fails={bad}/{int(np.sum(mask))}")
    # U ^= 1 (flipping U[0])
    u0 = 2 * P_s[mask] + h_cor[(P_s[mask] >> 7) + 2048]
    r, wx, bad = eval_from_u(x_s[mask], k_s[mask], q_s[mask], u0 ^ 1)
    print(f"  U ^= 1 on k in [{km}..6]: max_ratio={r:.6f} at x={wx}, fails={bad}/{int(np.sum(mask))}")
    # U ^= 2
    r, wx, bad = eval_from_u(x_s[mask], k_s[mask], q_s[mask], u0 ^ 2)
    print(f"  U ^= 2 on k in [{km}..6]: max_ratio={r:.6f} at x={wx}, fails={bad}/{int(np.sum(mask))}")

print("\n=== 2. CHECKING h_cor & 1 (U[0]) DEPENDENCE ON P>>7 ===")
p_hi = np.arange(-2048, 2048, dtype=np.int64)
h_lsb = h_cor & 1
# Check if h_lsb is affine in the 12 bits of p_hi!
Xmat = np.zeros((4096, 13), dtype=np.uint8)
Xmat[:, 0] = 1
for b in range(12):
    Xmat[:, 1 + b] = (p_hi >> b) & 1
# Solve over GF(2)
A = np.column_stack([Xmat, h_lsb.astype(np.uint8)])
rk = 0
for col in range(13):
    piv = np.flatnonzero(A[rk:, col])
    if len(piv):
        p = rk + piv[0]
        A[[rk, p]] = A[[p, rk]]
        rows = np.flatnonzero(A[rk + 1:, col]) + rk + 1
        A[rows] ^= A[rk]
        rk += 1
inconsistent = np.any(A[rk:, 13])
print(f"Is h_cor & 1 strictly affine in (P>>7)? {not inconsistent}")
if not inconsistent:
    # back-substitute
    sol = np.zeros(13, dtype=np.uint8)
    for r in range(rk - 1, -1, -1):
        c_idx = int(np.flatnonzero(A[r, :13])[0])
        sol[c_idx] = A[r, 13] ^ (int(np.dot(A[r, c_idx+1:13], sol[c_idx+1:13])) & 1)
    terms = ["1"] if sol[0] else []
    terms += [f"T[{b}]" for b in range(12) if sol[1 + b]]
    print("  U[0] = h_cor & 1 =", " ^ ".join(terms))

print("\n=== 3. CHECKING IF U[0] IS IDENTICAL TO T[0] ^ carry[0]? Wait: check U[0] in key13 ===")
# Compare U[0] = (2*P + h) & 1 vs (P_new >> 7) bits!
# Note: in key13, after LIFT, T_new = (U >> 8) (signed 12 bits)!
u_s = 2 * P_s + h_cor[(P_s >> 7) + 2048]
T_old = (P_s >> 7) & 0xFFF
T_new = (u_s >> 8) & 0xFFF
u_lsb = u_s & 1
# Is u_lsb determined by (u_s >> 1)? Check collisions on x=1..65535
keys_u = ((q_s - 128) << 20) | ((u_s & 0xFFFFE) >> 0)  # ignore bit 0
# wait check if u_lsb is a function of T_new alone:
u_hi_keys = (T_new << 1) | u_lsb
uniq = np.unique(u_hi_keys)
bad_t = np.sum((uniq[1:] >> 1) == (uniq[:-1] >> 1))
print(f"Is U[0] determined by T_new = U[8..19] alone? collisions={int(bad_t)} / {len(uniq)}")
# Check if U[0] is determined by (L_new, T_new) = U[1..19]:
u19 = ((u_s >> 1) & 0x7FFFF)
u19_k = (u19 << 1) | u_lsb
uniq19 = np.unique(u19_k)
bad19 = np.sum((uniq19[1:] >> 1) == (uniq19[:-1] >> 1))
print(f"Is U[0] determined by U[1..19] alone? collisions={int(bad19)} / {len(uniq19)}")
