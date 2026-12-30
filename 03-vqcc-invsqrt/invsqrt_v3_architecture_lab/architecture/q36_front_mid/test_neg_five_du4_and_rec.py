# SPDX-License-Identifier: Apache-2.0
"""Test: (1) Negated-L FIVE const=384 (U-4) margin & LIFT/RECOVER on 3.13M, (2) ALL 64 FIVE sign-complement constants, (3) RECOVER < 8 ANDs search, (4) LIFT < 3 ANDs check."""
import sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

SKIP = Path(__file__).resolve().parents[1] / "council58" / "skip"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))

from oracle import words
from numeric import main, reference
from router import observable
from exception import offset
from folded import correction
from idle import adjusted

print("=== 1. TEST SHIFTED U (U + du for du in {-4, -2, 0, +2, +4, -16}) ON ALL 3,133,452 INPUTS ===")
x_all = np.arange(1, 3133453, dtype=np.int64)
k_all, q_all, p_all, u_all, y_all, _ = words(x_all, "root")
off_all = offset(x_all).astype(np.uint64) << 61
target_all, tol_all = reference(x_all)

# Fast 3x11-bit LUT LP helper
def fast_lp_rel33(w, target, tol, off):
    # w is uint64 / int64 observable
    err0 = ((w.astype(np.uint64) << 28) + off - target).view(np.int64).astype(np.float64)
    tol_f = tol.astype(np.float64)
    # Initial sample of 20000 + worst corners
    rng = np.random.default_rng(0)
    idx = np.unique(np.concatenate([np.arange(0, 2000), rng.integers(0, len(w), 18000)]))
    # Precompute 33-bit feature matrix on active set
    for it in range(12):
        A_sub = ((w[idx, None] >> np.arange(33, dtype=np.int64)) & 1).astype(np.float64)
        e_sub = err0[idx]
        t_sub = tol_f[idx]
        # LP: minimize -m s.t. e + A@d + b + m <= t  and -(e + A@d + b) + m <= t
        n = len(idx)
        # vars: d[0..32], b, m (35 vars)
        c_obj = np.zeros(35); c_obj[34] = -1.0
        # A_ub * x <= b_ub
        A_ub = np.empty((2*n, 35), dtype=np.float64)
        A_ub[:n, :33] = A_sub;  A_ub[:n, 33] = 1.0;  A_ub[:n, 34] = 1.0
        A_ub[n:, :33] = -A_sub; A_ub[n:, 33] = -1.0; A_ub[n:, 34] = 1.0
        b_ub = np.concatenate([t_sub - e_sub, t_sub + e_sub])
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=(None, None), method="highs")
        if not res.success:
            return -1e18, None, None
        d = res.x[:33]
        b = res.x[33]
        # Evaluate on ALL 3.13M using 3x11-bit LUT!
        lut0 = np.zeros(2048, dtype=np.float64)
        lut1 = np.zeros(2048, dtype=np.float64)
        lut2 = np.zeros(2048, dtype=np.float64)
        for bit in range(11):
            mask = (np.arange(2048) >> bit) & 1
            lut0 += mask * d[bit]
            lut1 += mask * d[11 + bit]
            lut2 += mask * d[22 + bit]
        pred = err0 + b + lut0[w & 2047] + lut1[(w >> 11) & 2047] + lut2[(w >> 22) & 2047]
        slack = tol_f - np.abs(pred)
        m_min = float(slack.min())
        if res.x[34] - m_min < 500.0:
            return m_min, d, b
        # Add worst 200 violating points
        worst = np.argpartition(slack, 200)[:200]
        idx = np.unique(np.concatenate([idx, worst]))
    return m_min, d, b

# Test du = 0 (skip), -4 (negated-L const=384!), -2, +2, +4, -16 (skip no +8!)
for du in (0, -4, +4, -16):
    # Wait: test BOTH raw main(q, u+du) (REL33) and idle.adjusted (with skip's exact TAPS!)
    u_sh = u_all + du
    y_raw, _ = main(q_all, u_sh)
    w_raw = observable(y_raw, k_all)
    m_rel, _, _ = fast_lp_rel33(w_raw, target_all, tol_all, off_all)
    # Also check with skip's exact TAPS (just as quick baseline!)
    y_tap, _ = adjusted(q_all, u_sh, k_all)
    w_tap = observable(y_tap, k_all)
    m_tap, _, _ = fast_lp_rel33(w_tap, target_all, tol_all, off_all)
    print(f"  du={du:+3d}: REL33={m_rel/1e6:+7.2f}M | with skip TAPS={m_tap/1e6:+7.2f}M")

print("\n=== 2. CHECK LIFT/RECOVER CARE SET & COLLISIONS FOR du = -4 (negated-L const=384!) ===")
# Check if C_new = (tot_orig - 2) // 128? Wait: tot_orig is in [0, 511]? No, check exact range of C for du = -4!
up, idx_u = np.unique(p_all, return_index=True)
L = up & 127
T = up >> 7
s = (T >> 11) & 1
Z = [None] + [((T >> (12 - j)) & 1) for j in range(1, 13)]
A = ((T >> 10) & 1) ^ s
B = ((T >> 9) & 1) ^ s
D = ((T >> 8) & 1) ^ s
corr = correction()
# Exact H(P) = 2*P + corr[T_signed] -> wait: T_signed = T - 2048? Check!
# In angles.py: 2*p + correction()[(p>>7)+2048] -> wait: p is signed? No, p>>7 is T in [-2048, 2047]!
# Wait: u_all = 2*p_all + corr[(p_all>>7) + 2048]? Let's check!
T_s = np.where(T >= 2048, T - 4096, T)
H_skip = corr[T_s + 2048]
# Check relation: u_all == 2*p_all + H_skip!
# In skip: P_signed = 128*T_s + L, 2*P_signed + H_skip = 256*T_s + (2*L + H_skip)
# C_skip = floor((2*L + H_skip) / 256) (wait: signed floor!)
# Wait: in h1, T_new = T_s - C_skip? No! 2*L + H_skip = 256*C + 2*L_new + slot -> T_new = T_s + C!
# Let's check directly from u_all[idx_u]!
u_u = u_all[idx_u]
# Wait: p_all is signed or unsigned? Let's print min/max of p_all and u_all!
print(f"  p_all min={p_all.min()}, max={p_all.max()}; u_all min={u_all.min()}, max={u_all.max()}")
# Compute exact C = (u_u >> 8) - (up >> 7) (mod 4096, signed)!
def check_C_shift(du):
    u_sh = u_u + du
    T_new_sh = (u_sh >> 8) & 4095
    C_sh = ((T_new_sh - T + 2048) & 4095) - 2048
    c_min, c_max = int(C_sh.min()), int(C_sh.max())
    # Check LIFT 5-bit (c0, c1, D, B, A) collisions for (-C_sh) >> 2!
    c0 = C_sh & 1
    c1 = (C_sh >> 1) & 1
    negC = -C_sh # wait: check sign!
    # Wait: in skip, C_sh = T_new - T is in [-8, +1] (so -C_sh is in [-1, 8]!)
    # Check both C_sh and -C_sh!
    h0 = (C_sh >> 2) & 1
    h1 = (C_sh >> 3) & 1
    lb = c0 | (c1 << 1) | (D << 2) | (B << 3) | (A << 4)
    col_l = 0
    tl0 = np.full(32, -1); tl1 = np.full(32, -1)
    for b, v0, v1 in zip(lb, h0, h1):
        if tl0[b] == -1: tl0[b] = v0; tl1[b] = v1
        elif tl0[b] != v0 or tl1[b] != v1: col_l += 1
    # Check RECOVER 7-bit (fold(T_new, 5), L_new[6], c0) collisions!
    s_n = (T_new_sh >> 11) & 1
    z_r = [((T_new_sh >> (6 + i)) & 1) ^ s_n for i in range(5)]
    L6 = (u_sh >> 7) & 1
    rb = z_r[0] | (z_r[1]<<1) | (z_r[2]<<2) | (z_r[3]<<3) | (z_r[4]<<4) | (L6<<5) | (c0<<6)
    col_r = 0
    tr_c1 = np.full(128, -1); tr_h0 = np.full(128, -1); tr_h1 = np.full(128, -1)
    for b, vc1, vh0, vh1 in zip(rb, c1, h0, h1):
        if tr_c1[b] == -1: tr_c1[b] = vc1; tr_h0[b] = vh0; tr_h1[b] = vh1
        elif tr_c1[b] != vc1 or tr_h0[b] != vh0 or tr_h1[b] != vh1: col_r += 1
    print(f"  du={du:+3d}: C_sh in [{c_min}, {c_max}] | LIFT care={int(np.sum(tl0>=0))}/32 col={col_l} | RECOVER care={int(np.sum(tr_c1>=0))}/128 col={col_r}")

for du in (0, -4, +4, -16):
    check_C_shift(du)

print("\n=== 3. ANALYZE RECOVER 7-BIT (c1, h0, h1) FOR du=0 (EXACT SKIP) ===")
# Check ANF degree & exact cofactors of c1, h0, h1 on the 113/128 care set!
u_sh = u_u
T_new_sh = (u_sh >> 8) & 4095
C_sh = ((T_new_sh - T + 2048) & 4095) - 2048
c0 = C_sh & 1; c1 = (C_sh >> 1) & 1; h0 = (C_sh >> 2) & 1; h1 = (C_sh >> 3) & 1
s_n = (T_new_sh >> 11) & 1
z_r = [((T_new_sh >> (6 + i)) & 1) ^ s_n for i in range(5)]
L6 = (u_sh >> 7) & 1
rb = z_r[0] | (z_r[1]<<1) | (z_r[2]<<2) | (z_r[3]<<3) | (z_r[4]<<4) | (L6<<5) | (c0<<6)
tr_c1 = np.full(128, -1); tr_h0 = np.full(128, -1); tr_h1 = np.full(128, -1)
for b, vc1, vh0, vh1 in zip(rb, c1, h0, h1):
    tr_c1[b] = vc1; tr_h0[b] = vh0; tr_h1[b] = vh1

# Check h1 dependence on inputs!
print("  Checking minimal variable support for (c1, h0, h1) and (h0, h1) given c1:")
# Wait: in residue.py, c1 is computed FIRST (6 ANDs), then h0 (1 AND), then h1 (1 AND)!
# Check if c1 depends on all 7 variables:
for name, arr in [("c1", tr_c1), ("h0", tr_h0), ("h1", tr_h1)]:
    # Check cofactor when L6=0 vs L6=1 (bit 5)
    diff_L6 = 0; both_L6 = 0
    for b in range(128):
        if (b >> 5) & 1: continue
        if arr[b] >= 0 and arr[b | 32] >= 0:
            both_L6 += 1
            if arr[b] != arr[b | 32]: diff_L6 += 1
    print(f"    {name}: care={int(np.sum(arr>=0))}, L6-flips={diff_L6}/{both_L6}")

# Check exact Hamming weight of (c1(L6=0) ^ c1(L6=1)) and check min ANF degree of c1, h0, h1!
# Also check exact ANF of lift_neg (h0, h1) on 5 bits (24/32 care)!
# Exhaustively check if h0 on 5 bits has a 2-AND circuit (given h1 = (c0^c1)|z2 uses 1 AND)!
print("  Checking if LIFT (h0, h1) can be done in 2 ANDs total (vs 3 ANDs):")
lb = c0 | (c1 << 1) | (D << 2) | (B << 3) | (A << 4)
tl0 = np.full(32, -1); tl1 = np.full(32, -1)
for b, v0, v1 in zip(lb, h0, h1):
    tl0[b] = v0; tl1[b] = v1
# Compute min ANF degree of tl0 across all 2^8 = 256 completions of the 8 don't-cares!
dc = [i for i in range(32) if tl0[i] < 0]
def anf(tt):
    a = tt.copy()
    n = len(a).bit_length() - 1
    for i in range(n):
        for j in range(1 << n):
            if j & (1 << i):
                a[j] ^= a[j ^ (1 << i)]
    return a
min_deg_h0 = 99; best_a0 = None
for mask in range(1 << len(dc)):
    tt = tl0.copy()
    for bi, pos in enumerate(dc):
        tt[pos] = (mask >> bi) & 1
    a = anf(tt)
    deg = max((bin(i).count("1") for i, v in enumerate(a) if v), default=0)
    if deg < min_deg_h0:
        min_deg_h0 = deg; best_a0 = a
print(f"    min ANF deg of LIFT h0 = {min_deg_h0} (deg 4 => >=3 ANDs unless deg<=3!)")
# Also check min ANF deg of h0 ^ h1!
min_deg_xor = 99
for mask in range(1 << len(dc)):
    tt = np.where(tl0 >= 0, tl0 ^ tl1, 0)
    for bi, pos in enumerate(dc):
        tt[pos] = (mask >> bi) & 1
    a = anf(tt)
    deg = max((bin(i).count("1") for i, v in enumerate(a) if v), default=0)
    if deg < min_deg_xor:
        min_deg_xor = deg
print(f"    min ANF deg of LIFT (h0^h1) = {min_deg_xor}")
