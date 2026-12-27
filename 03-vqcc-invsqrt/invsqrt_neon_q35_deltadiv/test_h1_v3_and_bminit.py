#!/usr/bin/env python3
"""
Fast exact verification over ALL 3,133,452 inputs of:
1. H1(m=6) 2-piece exact quadratic cubic (NO 128-entry LUT!) + 3*S13 + 2*S12 + 1*S11 + lin:
   - max |h_hw - h_id|
   - Full 3.13M LP for bt = 3 and bt = 4!
   - Step 2 q_pre, q_post, c_hi across ALL reachable U (and exact polynomial h_est for Step 2!).
2. BM_init mod-512 exact step-by-step signs s23, s22, s21 BEFORE and AFTER each row from (v6, R[8])!
3. Exact 0-ambiguity check of w[21..24] and cascade v6[5..1] for the EXACT circuit U_tot!
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
from explore_m6_model import get_reference, ref_norm, ref_root, nr_div_line, ref_main_w26, solve_lp_w26, MAX_X

target, tol = get_reference()
x = np.arange(1, MAX_X + 1, dtype=np.int64)
n, k = ref_norm(x)
m = 6
Q, _ = ref_root(n, m)
d = 2 * Q + 1
v6 = Q - 64
delta = n - 64 * d * d

s1 = [0, 0, 0, 1, 2, 3, 4]
s2 = [0, 0, 0, 1, 2, 3, 4]
_, v1 = nr_div_line(delta, d, 11, s1, F_shift=4)
_, v2 = nr_div_line(v1, d, 12, s2, F_shift=0)
U = -(v2 + 1) >> 1
s_u = (U < 0).astype(np.int64)
T_u = np.where(U < 0, ~U, U)
T_hi_u = T_u >> 6
print(f"F4_L7_L7 lvl1 U range: [{U.min()}, {U.max()}]", flush=True)

# ---------------------------------------------------------------------------
# 1. Exact hardware H1:
#    h_quad = (3*S13 + 2*S12 + 1*S11 + lin + 1) >> 1
#    h_cub(T) = exact integer 2-piece quadratic in Y = T[7..11] (5 bits!) + t_12 (1 bit!)
#    h_quart(T) = t_12 & t_11 & (t_10 | t_9)   (1 bit: 0 or 1!)
#    h_hw(T, s) = h_quad(T) + h_quart(T) + (h_cub(T) if s==0 else -h_cub(T))
# ---------------------------------------------------------------------------
T = np.arange(1 << 13, dtype=np.int64)
t_mid = (T.astype(np.float64) + 0.5) * 64.0
h_id_0 = 1.5 * t_mid**2 / 2**26 + 2.5 * t_mid**3 / 2**52 + 4.375 * t_mid**4 / 2**78
h_id_1 = 1.5 * t_mid**2 / 2**26 - 2.5 * t_mid**3 / 2**52 + 4.375 * t_mid**4 / 2**78

# Quadratic part
S13 = np.zeros(1 << 13, dtype=np.int64)
for i in range(7, 13):
    S13 += ((T >> i) & 1) << (2 * i - 14)
S12 = np.zeros(1 << 13, dtype=np.int64)
S11 = np.zeros(1 << 13, dtype=np.int64)
for j in range(13):
    tj = (T >> j) & 1
    for i in range(j):
        ti = (T >> i) & 1
        if i + j >= 13:
            S13 += (ti & tj) << (i + j - 13)
        elif i + j == 12:
            S12 += (ti & tj)
        elif i + j == 11:
            S11 += (ti & tj)

lin = np.zeros(1 << 13, dtype=np.int64)
lin_w = []
for i in range(13):
    w_ex = 3.0 * (2.0 ** (i - 14))
    if i < 7:
        w_ex += 3.0 * (2.0 ** (2 * i - 14))
    for j in range(13):
        if j == i:
            continue
        if i + j == 12:
            w_ex += 0.5 * (1.5 - 2.0)
        elif i + j == 11:
            w_ex += 0.5 * (0.75 - 1.0)
        elif i + j <= 10:
            w_ex += 0.5 * 3.0 * (2.0 ** (i + j - 14))
    wi = int(np.rint(w_ex))
    lin_w.append(wi)
    if wi != 0:
        lin += wi * ((T >> i) & 1)
print(f"Linear weights lin_w (half-units): {lin_w}", flush=True)
hq = (3 * S13 + 2 * S12 + 1 * S11 + lin + 1) >> 1

# 2-piece exact hardware quadratic for cubic term 80 * x^3 (x = (T+0.5)/8192)!
# Let t12 = (T >> 12) & 1, Y5 = (T >> 7) & 31 (5 bits: T[7..11]), Y6 = (T >> 6) & 63 (6 bits: T[6..11]).
# Exact 2-piece Chebyshev fit on [0, 1/2] and [1/2, 1]:
#   Let u = 2*y = Y6 / 64 in [0, 1).
#   t12=0: 15*u^2 - 5.625*u + 0.3125
#   t12=1: 45*u^2 + 24.375*u + 10.3125
# Notice:
#   45*u^2 = (1 + 2*t12) * 15*u^2!
#   Hardware integer version using Y5 (5 bits: 0..31, u ~ (Y5+0.5)/32):
#     Let Q_y = (Y5^2 + Y5 + 16) >> 6   (approx 16 * u^2 in 0..16, ONLY 5-bit square!)
#     Actually: Q_y = sum_{i<j in 0..4, i+j>=5} y_i*y_j * 2^(i+j-5) + linear(Y5)!
#     Check EXACT (15*u^2) = 15/16 * (16*u^2): even simpler, use 16*u^2 - u^2 = Q_y - (Q_y >> 4)!
#     Let's test a super-clean 100%-hardware bit formula for cub_hw(t12, Y6):
t12 = (T >> 12) & 1
Y6 = (T >> 6) & 63
Y5 = (T >> 7) & 31
# Exact Y5^2 >> 6 (in units of 16*u^2):
#   Y5 = sum_{a=0}^4 y_a 2^a (y_a = T[7+a])
#   (Y5^2) >> 6 = sum_{a>=3} y_a 2^(2a-6) + sum_{a<b, a+b>=5} y_a*y_b * 2^(a+b-5)
#   Pairs with a+b >= 5 (a < b <= 4):
#     b=4: a=1,2,3 (weights 1, 2, 4) -> 1 tiny 3-bit fadd!
#     b=3: a=2     (weight 1)        -> 1 CCX!
#   WAIT A SECOND!! THAT'S LITERALLY ONLY 4 BIT-PAIRS TOTAL!!
Qy = np.zeros(1 << 13, dtype=np.int64)
for a in (3, 4):
    Qy += ((Y5 >> a) & 1) << (2 * a - 6)
for b in range(5):
    yb = (Y5 >> b) & 1
    for a in range(b):
        if a + b >= 5:
            Qy += (((Y5 >> a) & 1) & yb) << (a + b - 5)
# Wait: Qy approximates 16 * u^2! Check max error of:
#   cub_hw = (1 + 2*t12) * Qy + t12 * (10 + (Y6 >> 1) - (Y6 >> 3)) - (Y6 >> 4) - (Y6 >> 5) ...
# Let's check exact optimal small-integer coefficients of (1+2*t12)*Qy + linear(Y6, t12)!
cub_ex = 2.5 * t_mid**3 / 2**52
# Quick test: Qy is ~ 16*u^2 - 0.5; multiply by (1 + 2*t12) gives 16*u^2 (t12=0) and 48*u^2 (t12=1)!
# Compare vs target 15*u^2 (diff -1*u^2 ~ -Y5/32) and 45*u^2 (diff -3*u^2 ~ -3*Y5/32)!
# Let's optimize linear weights on Y6 and t12:
#   t12=0: Qy - 7*Y6/64 = Qy - (Y6 >> 3) + (Y6 >> 6)  (actually -(Y6>>3) is -8*Y6/64)
#   t12=1: 3*Qy + 21*Y6/64 + 10 = 3*Qy + (Y6 >> 2) + (Y6 >> 4) + 10
# Wait: compare `3*Qy` vs `2*Qy + Qy` — BOTH are just the SAME 4-pair Qy added at weight 1 (uncond) and weight 2 (if t12)!
cub_hw_0 = Qy - ((Y6 + 3) >> 3)
cub_hw_1 = 3 * Qy + ((Y6 + 1) >> 2) + ((Y6 + 7) >> 4) + 10
cub_hw = np.where(t12 == 0, cub_hw_0, cub_hw_1)
print(f"2-piece 4-PAIR hardware cubic max |cub_hw - cub_ex| = {np.max(np.abs(cub_hw - cub_ex)):.3f} LSBs "
      f"(range [{(cub_hw - cub_ex).min():+.3f}, {(cub_hw - cub_ex).max():+.3f}])!", flush=True)

# Even cleaner: check WITHOUT "+3/+1/+7" rounding offsets (pure bit shifts of Y6 = T[6..11], 0 extra carries!):
#   t12=0: Qy - (Y6 >> 3) + 1  (only reads T[9..11]!)
#   t12=1: 3*Qy + (Y6 >> 2) + (Y6 >> 4) + 11  (reads T[8..11] and T[10..11]!)
# Check with pure bit shifts + constant!
best_err = 99.0
best_cfg = None
for c0_k in range(-2, 3):
    for c1_k in range(8, 14):
        for sh0 in ((3,), (3, 5)):
            for sh1 in ((2, 4), (2, 4, 5), (2, 3)):
                v0 = Qy + c0_k
                for s_ in sh0:
                    v0 = v0 - (Y6 >> s_)
                v1 = 3 * Qy + c1_k
                for s_ in sh1:
                    v1 = v1 + (Y6 >> s_)
                v = np.where(t12 == 0, v0, v1)
                e = float(np.max(np.abs(v - cub_ex)))
                if e < best_err:
                    best_err = e
                    best_cfg = (c0_k, c1_k, sh0, sh1, v)
c0_k, c1_k, sh0, sh1, cub_hw = best_cfg
print(f"Pure-shift 4-pair cubic best: c0={c0_k}, c1={c1_k}, sh0={sh0}, sh1={sh1}, "
      f"max |cub_hw - cub_ex| = {best_err:.3f} LSBs!", flush=True)

# Quartic 1-bit bump: t12 & t11 & (t10 | t9)
q_bit = ((T >> 12) & 1) & ((T >> 11) & 1) & (((T >> 10) & 1) | ((T >> 9) & 1))
h_hw = np.zeros((2, 1 << 13), dtype=np.int64)
h_hw[0] = hq + q_bit + cub_hw
h_hw[1] = hq + q_bit - cub_hw
# Check clamp / wrap
U_tot0 = U + h_hw[s_u, T_hi_u]
print(f"Before shift: U_tot=[{U_tot0.min()}, {U_tot0.max()}], "
      f"max |h_hw - h_id| = {max(np.max(np.abs(h_hw[0]-h_id_0)), np.max(np.abs(h_hw[1]-h_id_1))):.3f} LSBs", flush=True)
# Note: check if h_hw[1] can go negative near T=0!
print(f"  h_hw[0] min={h_hw[0].min()}, h_hw[1] min={h_hw[1].min()}", flush=True)
if h_hw[1].min() < 0:
    # Only at tiny T where cub_hw < 0 or > hq: check where!
    bad_t = np.nonzero(h_hw[1] < 0)[0]
    print(f"  h_hw[1] < 0 at T={bad_t[:10]} (values={h_hw[1, bad_t[:10]]})", flush=True)
# Notice if c0_k == 0 and we only subtract (Y6 >> 3), then for T < 512 (Y6 < 8), cub_hw == 0!
# Let's check exact c0_k=0:
v0_clean = Qy - (Y6 >> 3)
# Wait: at Y6 = 8 (T = 512), hq = 3*512^2/32768 = 24 >> 1 = 24, cub_hw = 0 - 1 = -1 -> h_hw[1] = 24 + 1 = 25 > 0!
# Check h_hw with c0_k=0, c1_k=11, sh0=(3,), sh1=(2,4):
cub_clean = np.where(t12 == 0, Qy - (Y6 >> 3), 3 * Qy + (Y6 >> 2) + (Y6 >> 4) + 11)
h_hw[0] = hq + q_bit + cub_clean
h_hw[1] = hq + q_bit - cub_clean
print(f"Clean (c0=0) 4-pair cubic: max |cub - cub_ex| = {np.max(np.abs(cub_clean - cub_ex)):.3f}, "
      f"h_hw[0] min={h_hw[0].min()}, h_hw[1] min={h_hw[1].min()}, "
      f"max |h_hw - h_id| = {max(np.max(np.abs(h_hw[0]-h_id_0)), np.max(np.abs(h_hw[1]-h_id_1))):.3f} LSBs!", flush=True)

U_tot = U + h_hw[s_u, T_hi_u]
n_wrap = int(np.sum((U_tot < -(1 << 19)) | (U_tot >= (1 << 19))))
print(f"U_tot range = [{U_tot.min()}, {U_tot.max()}], wrap = {n_wrap}!", flush=True)
# Test LP for bt = 3 and bt = 4!
for bt in (3, 4):
    Y, sigs, fin = ref_main_w26((1 << 26) + U_tot, d, m, bt=bt)
    lp = solve_lp_w26(Y, k, target, tol, n_tun_wraps=7)
    print(f"  4-PAIR CUBIC LP (bt={bt}): raw={lp['raw_worst_ratio']:.3f}x, LP_m={lp['final_margin']:+.3e} "
          f"({lp['worst_ratio']:.4f}x @x={lp['worst_rat_x']}), C_rot={lp['c_rot']:.2f}", flush=True)

# ---------------------------------------------------------------------------
# 2. Step 2 q_pre, q_post, c_hi on ALL reachable U (exact real domain!)
# ---------------------------------------------------------------------------
print("\n=== 2. Step 2 q_pre / q_post / c_hi on ALL reachable U ===", flush=True)
u_lo, u_hi = int(U.min()) - 50, int(U.max()) + 1  # exact reachable domain without overflowing +2^19!
all_U = np.arange(u_lo, u_hi + 1, dtype=np.int64)
s_all = (all_U < 0).astype(np.int64)
T_all = np.where(s_all == 0, all_U, ~all_U)
h_all = h_hw[s_all, T_all >> 6]
U_new = all_U + h_all
assert np.all((U_new >= -(1 << 19)) & (U_new < (1 << 19))), f"wrap! max={U_new.max()}"
assert np.array_equal((U_new < 0).astype(np.int64), s_all), "sign flip!"
L_new = U_new & 63
C = (U_new >> 6) - (all_U >> 6)
c0 = C & 1
q = C >> 1
c_hi = (((all_U >> 6) & 31) + c0 + 2 * q) >> 5
c_hi_rec = (c0 + 2 * q + (31 - ((U_new >> 6) & 31))) >> 5
print(f"  Domain [{u_lo}, {u_hi}] ({len(all_U)} U): wrap=0, sign_flip=0, "
      f"q=[{q.min()},{q.max()}], c_hi=[{c_hi.min()},{c_hi.max()}], c_hi_rec err={int(np.sum(c_hi_rec != c_hi))}", flush=True)
T_new = np.where(s_all == 0, U_new, ~U_new)
for tag, T_src in (("PRE (T_old)", T_all), ("POST (T_new)", T_new)):
    for b_top in (7, 8):
        sh_t = 19 - b_top
        b_idx = (s_all << b_top) | (T_src >> sh_t)
        h_lut = np.zeros(1 << (b_top + 1), dtype=np.int64)
        max_span = 0
        for bi in range(1 << (b_top + 1)):
            msk = (b_idx == bi)
            if msk.any():
                lo_h, hi_h = int(h_all[msk].min()), int(h_all[msk].max())
                h_lut[bi] = (lo_h + hi_h) // 2
                max_span = max(max_span, (hi_h - lo_h + 1) // 2)
        h_est = h_lut[b_idx]
        errs = []
        for lb in (1, 2, 3, 4, 6):
            sh_l = 6 - lb
            L_trunc = (L_new >> sh_l) << sh_l
            L_bias = (1 << (sh_l - 1)) if sh_l > 0 else 0
            q_rec = (h_est - L_trunc - L_bias - (c0 << 6) + 95) >> 7
            errs.append(f"L{lb}:{int(np.sum(q_rec != q))}")
        print(f"  {tag:12s} b_top={b_top} (span={max_span:2d}): {'  '.join(errs)}", flush=True)

# ---------------------------------------------------------------------------
# 3. BM_init mod-512 exact step-by-step signs BEFORE and AFTER each row from (v6, R[8])!
# ---------------------------------------------------------------------------
print("\n=== 3. BM_init mod-512 exact signs from (v6, R[8]) on ALL 3,133,452 inputs ===", flush=True)
Y, sigs, fin = ref_main_w26((1 << 26) + U_tot, d, m, bt=4)
z_hi = (U_tot >> 14) & 63
# Sign-extend z_hi to 9 bits mod 512:
R_mod = (U_tot >> 14) & 511
# Step 0: subtract 24 * d (rows 25 and 24, since sig[25]==0 and sig[24]==0 ALWAYS!)
R24 = (R_mod - 24 * d) & 511
def check_fn(key_arr, target_arr, label):
    order = np.argsort(key_arr)
    ks, ts = key_arr[order], target_arr[order]
    bad = int(np.sum((ks[1:] == ks[:-1]) & (ts[1:] != ts[:-1])))
    print(f"  {label:38s}: bad = {bad} ({'100% EXACT!' if bad == 0 else 'FAIL'})", flush=True)
    return bad

check_fn((v6 << 1) | ((R24 >> 8) & 1), sigs[23], "s23 BEFORE row 23 from (v6, R24[8])")
R23 = (R24 - np.where(sigs[23] == 0, 1, -1) * 4 * d) & 511
check_fn((v6 << 1) | ((R23 >> 8) & 1), sigs[23], "s23 AFTER  row 23 from (v6, R23[8])")
check_fn((v6 << 1) | ((R23 >> 8) & 1), sigs[22], "s22 BEFORE row 22 from (v6, R23[8])")
R22 = (R23 - np.where(sigs[22] == 0, 1, -1) * 2 * d) & 511
check_fn((v6 << 1) | ((R22 >> 8) & 1), sigs[22], "s22 AFTER  row 22 from (v6, R22[8])")
check_fn((v6 << 1) | ((R22 >> 8) & 1), sigs[21], "s21 BEFORE row 21 from (v6, R22[8])")
R21 = (R22 - np.where(sigs[21] == 0, 1, -1) * 1 * d) & 511
check_fn((v6 << 1) | ((R21 >> 8) & 1), sigs[21], "s21 AFTER  row 21 from (v6, R21[8])")
# Verify R21[8] == sigs[20] on ALL 3,133,452 inputs!
print(f"  R21[8] == sig[20] mismatch: {int(np.sum(((R21 >> 8) & 1) != sigs[20]))} / {len(x)}!!", flush=True)

# ---------------------------------------------------------------------------
# 4. Exact 0-ambiguity check of w[21..24] and cascade v6[5..1] for bt=3 AND bt=4!
# ---------------------------------------------------------------------------
print("\n=== 4. Exact w[21..24] and cascade v6[5..1] on ALL 3,133,452 inputs ===", flush=True)
for bt in (3, 4):
    Y, _, _ = ref_main_w26((1 << 26) + U_tot, d, m, bt=bt)
    w = [(Y >> j) & 1 for j in range(26)]
    print(f"  --- bt={bt} ---", flush=True)
    check_fn((v6 << 1) | w[20], w[21], "w[21] from (v6, w[20])")
    for j in (22, 23, 24):
        check_fn((v6 << 1) | w[21], w[j], f"w[{j}] from (v6, w[21])")
    # Cascade v[5..1] from (v[0..j-1], w[lo..24])
    for j, lo_w in ((5, 22), (4, 22), (3, 20), (2, 18), (1, 18)):
        v_lo = v6 & ((1 << j) - 1)
        w_hi = (Y >> lo_w) & ((1 << (25 - lo_w)) - 1)
        key = (w_hi << j) | v_lo
        check_fn(key, (v6 >> j) & 1, f"v[{j}] from (v[0..{j-1}], w[{lo_w}..24])")
