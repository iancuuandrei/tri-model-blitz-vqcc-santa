#!/usr/bin/env python3
"""Quantitative probe of Q35 architectural mechanisms on key13:
1. Exact redundancy / collision / phase-margin test of compressing F (3->2 bits) into D.
2. Exact redundancy of D (18 bits vs 15-bit delta) across full domain.
3. Exact optimal pebbling cost for L=1..12 at C=2..6 (including pay2 & CREDIT).
4. Exact width profile of END (recode, unscale, route, restore).
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys
import json
import math
import numpy as np
from pathlib import Path

KEY13 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\work\key13")
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(KEY13))
sys.path.insert(0, str(KEY13 / "vendor"))

import imodel as M
import exception as E
import folded as FL
import idle as ID
import router as RT
import oracle as OR
import invsqrt_fc_narrow as NW

print("=== 1. TESTING D REDUNDANCY & F-INTO-D PERTURBATION ===")
# Check on full domain in chunks of 250,000!
MAX_X = 3133452
coef = OR.config("root")
h_cor = FL.correction()

# Check exact mapping (q, D_raw) across ALL 3,133,452 x:
# Notice D_raw is 18-bit signed integer [-131072, 131071] and q is 128..255 (7 bits v).
# Check: how many distinct (v, D_raw) exist? Does D_raw ^ mask collide with D_raw for same v?
# Wait: key = (v << 18) | (D_raw & 0x3ffff) -> 2^25 = 33,554,432 bits = 4 MiB bitset!!
bitset_all = np.zeros(1 << 22, dtype=np.uint8)  # 2^25 bits = 4 MiB!
bitset_k0 = np.zeros(1 << 22, dtype=np.uint8)
bitset_kge4 = np.zeros(1 << 22, dtype=np.uint8)
bitset_kge3 = np.zeros(1 << 22, dtype=np.uint8)

# Also check parity of D_raw mod 8, or exact relationship between D_raw and (delta, v)
k_counts = np.zeros(10, dtype=np.int64)
d_mod8_counts = np.zeros((10, 8), dtype=np.int64)

# Also test phase error when D_in is perturbed by ^1, ^2, ^3, ^4 on k>=4 (and k>=3)!
from numeric import reference
worst_err_ratio = {}  # (k_min, xor_val) -> (max_ratio, worst_x, n_fail)
for km in (3, 4):
    for xv in (1, 2, 3, 4):
        worst_err_ratio[(km, xv)] = [0.0, 0, 0]

CHUNK = 200000
for start in range(1, MAX_X + 1, CHUNK):
    stop = min(MAX_X + 1, start + CHUNK)
    x = np.arange(start, stop, dtype=np.int64)
    k_route, q_in, P, D_in, k_orig = E.adjust_pre_div2(x)
    # Also compute D_raw (before CODE=(0,1,2))
    D_raw = D_in ^ np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k_route - 7)]
    v = q_in - 128
    keys = ((v.astype(np.int64) << 18) | (D_raw & 0x3FFFF)).astype(np.int64)
    # set bits in bitset_all
    np.bitwise_or.at(bitset_all, keys >> 3, (1 << (keys & 7)).astype(np.uint8))
    m0 = (k_route == 0)
    if np.any(m0):
        kk = keys[m0]
        np.bitwise_or.at(bitset_k0, kk >> 3, (1 << (kk & 7)).astype(np.uint8))
    m4 = (k_route >= 4)
    if np.any(m4):
        kk = keys[m4]
        np.bitwise_or.at(bitset_kge4, kk >> 3, (1 << (kk & 7)).astype(np.uint8))
    m3 = (k_route >= 3)
    if np.any(m3):
        kk = keys[m3]
        np.bitwise_or.at(bitset_kge3, kk >> 3, (1 << (kk & 7)).astype(np.uint8))
    for ki in range(10):
        mk = (k_route == ki)
        if np.any(mk):
            k_counts[ki] += int(np.sum(mk))
            for r8 in range(8):
                d_mod8_counts[ki, r8] += int(np.sum((D_raw[mk] & 7) == r8))

# Check k>=3 (only x <= 65535!) perturbation phase error accurately!
x_small = np.arange(1, 65536, dtype=np.int64)
k_s, q_s, P_s, D_in_s, _ = E.adjust_pre_div2(x_small)
t_ref, tol_s = reference(x_small)
# Actually compute exact 64-bit tol from verify_submission formula
tol_u64 = np.array([math.isqrt((1 << 130) // int(xi)) >> 25 for xi in x_small], dtype=np.uint64)
targ_u64 = np.array([((math.isqrt((1 << 130) // int(xi)) + 1) >> 1) & ((1 << 64) - 1) for xi in x_small], dtype=np.uint64)

def eval_phase_err(xs, ks, qs, Ds):
    z, _ = M.div2(qs, Ds)
    _, Ps = M.quotient(z)
    us = 2 * Ps + h_cor[(Ps >> 7) + 2048]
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

# Baseline check on x=1..65535
r0, x0, b0 = eval_phase_err(x_small, k_s, q_s, D_in_s)
print(f"Baseline key13 on x=1..65535: max_ratio={r0:.6f} at x={x0}, fails={b0}")

for km in (3, 4, 5, 6):
    mask = (k_s >= km) & (k_s <= 6)  # don't disturb k=7,8,9 yet
    for xv in (1, 2, 3, 4):
        D_pert = D_in_s.copy()
        D_pert[mask] ^= xv
        r, wx, bad = eval_phase_err(x_small[mask], k_s[mask], q_s[mask], D_pert[mask])
        print(f"  Perturb D ^= {xv} on k in [{km}..6]: max_ratio={r:.6f} at x={wx}, fails={bad} / {int(np.sum(mask))}")

# Check collision between (k=0, D_raw) and (k=4, D_raw ^ xv)!
# Specifically test if D_raw on k=0..3 collides with D_raw ^ xv on k=4..7 for each xv in 0..7!
print("\n=== 2. BITSET DENSITY & COLLISION CHECK FOR (v, D_raw) ===")
popcount_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)
print("Total distinct (v, D_raw) across ALL 3,133,452 x:", int(popcount_lut[bitset_all].sum()))
print("Distinct (v, D_raw) in k=0:", int(popcount_lut[bitset_k0].sum()), "vs k_counts[0]=", k_counts[0])
print("Distinct (v, D_raw) in k>=4:", int(popcount_lut[bitset_kge4].sum()), "vs sum=", k_counts[4:].sum())
print("Distinct (v, D_raw) in k>=3:", int(popcount_lut[bitset_kge3].sum()), "vs sum=", k_counts[3:].sum())

# Test collisions between k=0 and (k=4 with D^xv) for xv in 0..7!
x_k4 = np.arange(4096, 16384, dtype=np.int64)
k4, q4, _, D4_in, _ = E.adjust_pre_div2(x_k4)
v4 = q4 - 128
for xv in range(8):
    keys4 = ((v4 << 18) | ((D4_in ^ xv) & 0x3FFFF)).astype(np.int64)
    hits = ((bitset_k0[keys4 >> 3] >> (keys4 & 7)) & 1).sum()
    print(f"  Collisions between k=0 and (k=4, D^{xv}): {int(hits)} / {len(x_k4)}")

# Check D_raw mod 8 distribution for k=0 and k=4
print("\nD_raw mod 8 distribution:")
for ki in (0, 1, 2, 3, 4, 5, 6, 7):
    print(f"  k={ki} (n={k_counts[ki]:7d}): {d_mod8_counts[ki].tolist()}")

print("\n=== 3. CHECKING IF D_raw HAS ANY AFFINE OR EXACT RELATION OVER GF(2) ===")
# Sample 50,000 inputs from k=0..6 and test rank of [1, v(7), D_raw(18)] over GF(2), and check degree-1/degree-2!
rng = np.random.default_rng(123)
xs_samp = rng.integers(1, MAX_X + 1, size=50000, dtype=np.int64)
ks_s, qs_s, _, Ds_in, _ = E.adjust_pre_div2(xs_samp)
Ds_raw = Ds_in ^ np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, ks_s - 7)]
vs_s = qs_s - 128
# Build binary matrix of 1 + 7 + 18 = 26 cols
M_bin = np.zeros((len(xs_samp), 26), dtype=np.uint8)
M_bin[:, 0] = 1
for i in range(7):
    M_bin[:, 1 + i] = (vs_s >> i) & 1
for i in range(18):
    M_bin[:, 8 + i] = (Ds_raw >> i) & 1
# Compute GF(2) rank
A = M_bin.copy()
rank = 0
for col in range(26):
    piv = np.flatnonzero(A[rank:, col])
    if len(piv) == 0:
        continue
    p = rank + piv[0]
    A[[rank, p]] = A[[p, rank]]
    rows = np.flatnonzero(A[rank + 1:, col]) + rank + 1
    A[rows] ^= A[rank]
    rank += 1
print(f"GF(2) linear rank of [1, v(7), D_raw(18)]: {rank} / 26")

# Also check: for fixed v=0, how many distinct D_raw values exist, and what is the distribution of D_raw mod 2,4,8?
# Wait: check exact spacing between consecutive D_raw for fixed v!
x_v0 = np.arange(1, MAX_X + 1, dtype=np.int64)
# Only check x in [2^20, 2^20 + 100000] where v=0
x_seg = np.arange(1 << 20, (1 << 20) + 100000, dtype=np.int64)
k_seg, q_seg, _, D_seg, _ = E.adjust_pre_div2(x_seg)
m_v0 = (q_seg == 128)
ds_v0 = np.sort(np.unique(D_seg[m_v0]))
diffs = np.diff(ds_v0)
vals, cnts = np.unique(diffs, return_counts=True)
print(f"For v=0 in [2^20, 2^20+100k]: {len(ds_v0)} distinct D values; step sizes: {list(zip(vals.tolist(), cnts.tolist()))}")
