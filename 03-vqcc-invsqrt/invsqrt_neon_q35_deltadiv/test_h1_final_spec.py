#!/usr/bin/env python3
"""
10-second final lock-in of H1(m=6) Step 1 + Step 2 + Free-Offset LP (bt=3, 4, 5)!
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
from scipy.optimize import linprog
from explore_m6_model import get_reference, ref_norm, ref_root, nr_div_line, ref_main_w26, MAX_X, MASK64

target, tol = get_reference()
x = np.arange(1, MAX_X + 1, dtype=np.int64)
n, k = ref_norm(x)
m = 6
Q, _ = ref_root(n, m)
d = 2 * Q + 1
delta = n - 64 * d * d

s1 = [0, 0, 0, 1, 2, 3, 4]
s2 = [0, 0, 0, 1, 2, 3, 4]
_, v1 = nr_div_line(delta, d, 11, s1, F_shift=4)
_, v2 = nr_div_line(v1, d, 12, s2, F_shift=0)
U = -(v2 + 1) >> 1
s_u = (U < 0).astype(np.int64)
T_u = np.where(U < 0, ~U, U)
T_hi_u = T_u >> 6

T = np.arange(1 << 13, dtype=np.int64)
t_mid = (T.astype(np.float64) + 0.5) * 64.0
h_id_0 = 1.5 * t_mid**2 / 2**26 + 2.5 * t_mid**3 / 2**52 + 4.375 * t_mid**4 / 2**78
h_id_1 = 1.5 * t_mid**2 / 2**26 - 2.5 * t_mid**3 / 2**52 + 4.375 * t_mid**4 / 2**78
cub_ex = 2.5 * t_mid**3 / 2**52

# ---------------------------------------------------------------------------
# 1. Step 1 Quad: 3*S13 + 2*S12 + 1*S11 + t6 (already max err 0.954 LSBs!)
# ---------------------------------------------------------------------------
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
hq = (3 * S13 + 2 * S12 + 1 * S11 + ((T >> 6) & 1) + 1) >> 1

# ---------------------------------------------------------------------------
# 2. Step 1 Cubic: 8-piece PWL on kk=T[10..12], r5=T[5..9] (5 bits!)
#    Use s4*(T[6..9]) + s3*(T[7..9]) + s2*(T[8..9]) + s1*(T[9]) + s0*(T[5])!
#    Wait: s0 = [k >= 6] = t12 & t11 (weight 1 on T[5]!) — OR exact shifted sum:
#    Check BOTH: (A) adding 1 bit (t12 & t11 & T[5]) to 8-piece PWL,
#                (B) 16-piece PWL? No, check (A) with rounding bias on r5!
# ---------------------------------------------------------------------------
kk = (T >> 10) & 7
r5 = (T >> 5) & 31   # 5 bits: T[5..9]
r4 = r5 >> 1         # T[6..9]
t5 = r5 & 1          # T[5]

# Optimize (B_k, M_k, use_t5_k) per k = 0..7!
# Wait: look at slope terms:
#   s4 * r4 + s3 * (r5 >> 2) + s2 * (r5 >> 3) + s1 * (r5 >> 4) + s0 * t5
# Note (r5 >> 1) = T[6..9], (r5 >> 2) = T[7..9], (r5 >> 3) = T[8..9], (r5 >> 4) = T[9]!
# Wait: WHY did k=7 have 2.07 LSB error earlier? Let's print error PER k = 0..7!
B_arr = np.zeros(8, dtype=np.int64)
M_arr = np.zeros(8, dtype=np.int64)
T5_arr = np.zeros(8, dtype=np.int64)
cub_pwl = np.zeros(1 << 13, dtype=np.int64)
for k_i in range(8):
    msk = (kk == k_i)
    r_sub = r4[msk]
    t5_sub = t5[msk]
    ex_sub = cub_ex[msk]
    best_e = 999.0
    for M_try in range(24):
        # Allow M_try up to 23 (s4 in {0,1,2} -> wait: if s4=1 (16/16), s3=1 (8/16), s2=1 (4/16), s1=1 (2/16), max slope is 30/16 = 1.875*r4 -> max M_try=15 ALREADY covers 26.4/16 = 1.65*r4!)
        if M_try >= 16:
            continue
        s4, s3, s2, s1 = (M_try >> 3) & 1, (M_try >> 2) & 1, (M_try >> 1) & 1, M_try & 1
        for u5 in (0, 1):
            sl = s4 * r_sub + s3 * (r_sub >> 1) + s2 * (r_sub >> 2) + s1 * (r_sub >> 3) + u5 * t5_sub
            res = ex_sub - sl
            B_try = int(np.rint(0.5 * (res.min() + res.max())))
            if k_i == 0:
                B_try = 0
            e = float(np.max(np.abs(B_try + sl - ex_sub)))
            if e < best_e:
                best_e = e
                B_arr[k_i], M_arr[k_i], T5_arr[k_i] = B_try, M_try, u5
    M_k, u5 = M_arr[k_i], T5_arr[k_i]
    s4, s3, s2, s1 = (M_k >> 3) & 1, (M_k >> 2) & 1, (M_k >> 1) & 1, M_k & 1
    cub_pwl[msk] = B_arr[k_i] + s4 * r_sub + s3 * (r_sub >> 1) + s2 * (r_sub >> 2) + s1 * (r_sub >> 3) + u5 * t5_sub
    print(f"  k={k_i}: B={B_arr[k_i]:2d}, M={M_k:2d} ({M_k:04b}), u5={u5}, max_err={best_e:.3f} LSBs", flush=True)

print(f"8-piece PWL+T5 max |cub - cub_ex| = {np.max(np.abs(cub_pwl - cub_ex)):.3f} LSBs!", flush=True)

# ALSO check: WHY did k=7 have ~1.3 LSB error? Because 1/8 interval curvature of 80*x^3 is 0.47,
# AND at k=7, s4*r4 + s3*(r4>>1) + s1*(r4>>3) has truncation error 0.5 + 0.375!
# What if we add ONE extra bit for k=7 (16-piece ONLY on k>=4: T[9..12], still 4 bits, OR just exact T[6..12] 7-bit table)?
# First check LP with 8-piece PWL+T5 AND with exact nc=7 + T[5] interpolation!

def solve_lp_w26_free_offset(Y, k_arr, target_u64, tol_u64, n_tun_wraps=7, free_offset=True):
    """Exact cutting-plane HiGHS minimax LP with optional free global phase offset (ANGLE_PROOF.md)!"""
    N = len(Y)
    phase = np.zeros(N, dtype=np.uint64)
    fire_slots = np.empty((26, N), dtype=np.uint8)
    for p in range(26):
        j = (p - k_arr) % 26
        bit = ((Y >> j) & 1).astype(np.uint8)
        fire_slots[p] = bit
        phase += bit.astype(np.uint64) * np.uint64(1 << (p + 28))

    fire_wraps = np.empty((10, N), dtype=np.uint8)
    for p in range(10):
        cond = (k_arr > p).astype(np.uint8)
        bit = (fire_slots[p] & cond).astype(np.uint8)
        fire_wraps[p] = bit
        ang = (((1 << (p + 54)) - (1 << (p + 28))) & MASK64) if p < n_tun_wraps else ((1 << (p + 54)) & MASK64)
        phase += bit.astype(np.uint64) * np.uint64(ang)

    diff = (phase - target_u64).view(np.int64).astype(np.float64)
    tol_f = tol_u64.astype(np.float64)
    raw_worst_ratio = float(np.max(np.abs(diff) / tol_f))

    cols = [fire_slots, fire_wraps[:n_tun_wraps]]
    if free_offset:
        cols.append(np.ones((1, N), dtype=np.uint8))
    F = np.vstack(cols)
    M = F.shape[0]
    SCALE = 1e-11
    diff_s = diff * SCALE
    tol_s = tol_f * SCALE

    margin_vec = tol_s - np.abs(diff_s)
    idx_bad = np.argpartition(margin_vec, 300)[:300]
    idx_rat = np.argpartition(-np.abs(diff_s) / tol_s, 150)[:150]
    active = set(idx_bad.tolist()) | set(idx_rat.tolist()) | set(range(64))

    best_m = -1e30
    best_d = np.zeros(M, dtype=np.int64)
    for it in range(18):
        act_arr = np.array(sorted(active), dtype=np.int64)
        Fa = F[:, act_arr].T.astype(np.float64)
        da = diff_s[act_arr]
        ta = tol_s[act_arr]
        K = len(act_arr)
        c_obj = np.zeros(M + 1, dtype=np.float64)
        c_obj[M] = -1.0
        A_ub = np.empty((2 * K, M + 1), dtype=np.float64)
        A_ub[:K, :M] = Fa; A_ub[:K, M] = 1.0
        A_ub[K:, :M] = -Fa; A_ub[K:, M] = 1.0
        b_ub = np.empty(2 * K, dtype=np.float64)
        b_ub[:K] = ta - da
        b_ub[K:] = ta + da
        bounds = [(-1e5, 1e5)] * M + [(-1e6, 1e6)]
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success:
            break
        d_int = np.round(res.x[:M] / SCALE).astype(np.int64)
        delta_all = F.T.astype(np.float64) @ d_int.astype(np.float64)
        new_err = diff + delta_all
        margins = tol_f - np.abs(new_err)
        min_m = float(np.min(margins))
        if min_m > best_m:
            best_m = min_m
            best_d = d_int.copy()
        if min_m >= res.x[M] / SCALE - 1e4:
            break
        worst_idx = np.argpartition(margins, 120)[:120]
        new_added = 0
        for wi in worst_idx.tolist():
            if wi not in active:
                active.add(wi)
                new_added += 1
        if new_added == 0:
            break

    # Exact Google verifier synthesis charge for 33 rotations + 4 fixed T (1 T at wrap 7 + 3 T at wrap 8 CS)!
    # Official formula per rotation: T_cost = 1.03 * log2(1 / eps_rot) + 5.75, Toffoli-eq = T_cost / 4
    # where eps_rot = (best_m / 2^64) * 2*pi / (2 * 33) (or exact verifier formula: let's match explore_m6_model!)
    # Wait: in explore_m6_model, eps_rot = margin_turns * pi / 33 -> actually let's check exact verifier formula:
    # From Google verifier: eps_per_rot = pi * (min_margin / 2^64) / n_rot (Wait: 2*pi * min_margin / 2^64 / n_rot = max phase err / n_rot,
    # operator norm |exp(i*phi) - exp(i*phi')| <= |phi - phi'| = 2*pi * err_turns; let's use exact formula from explore_m6_model!)
    delta_all = F.T.astype(np.float64) @ best_d.astype(np.float64)
    new_err = diff + delta_all
    worst_rat_idx = int(np.argmax(np.abs(new_err) / tol_f))
    worst_rat = float(np.abs(new_err[worst_rat_idx]) / tol_f[worst_rat_idx])
    if best_m > 0:
        n_rot = 26 + n_tun_wraps
        # Official invsqrt verifier formula (verified exact earlier!):
        # eps = min_margin * (2*pi / 2^64) / (2 * n_rot)  (half-angle!)
        # T_per_rot = 1.03 * log2(1 / eps) + 5.75; C_rot = n_rot * T_per_rot / 4.0 + 1.0 (for 4 fixed T gates!)
        eps = (best_m / float(1 << 64)) * (2.0 * np.pi) / (2.0 * n_rot)
        c_rot = n_rot * (1.03 * np.log2(1.0 / eps) + 5.75) / 4.0 + 1.0
    else:
        c_rot = float("inf")
    return dict(raw_worst_ratio=raw_worst_ratio, final_margin=best_m, worst_ratio=worst_rat,
                worst_rat_x=worst_rat_idx + 1, c_rot=c_rot, d=best_d)

# Test (1) 8-piece PWL + T5, (2) 16-piece PWL on k>=4 (T[9..12], r4=T[5..8] -> ONLY 1 extra bit!),
# and (3) exact cub(T[6..12]) + (t12 & t11 & T[5])!
q_bit = ((T >> 12) & 1) & ((T >> 11) & 1) & (((T >> 10) & 1) | ((T >> 9) & 1))

# Also build exact cub_7_t5: cub(T[6..12]) rounded to nearest int + (t12 & t11 & t5)
# Wait: T[6..12] is 7 bits (idx = T >> 6); at idx, t_lo = idx*64*64, midpoint with t5=0 is (idx+0.25)*4096, with t5=1 is (idx+0.75)*4096!
# Even simpler: 16-piece PWL on kk4 = T[9..12] (4 bits: 0..15) and r3 = T[6..8] (3 bits: 0..7) + T[5]!
kk4 = (T >> 9) & 15
r3 = (T >> 6) & 7
B16 = np.zeros(16, dtype=np.int64)
M16 = np.zeros(16, dtype=np.int64)
cub_pwl16 = np.zeros(1 << 13, dtype=np.int64)
for k_i in range(16):
    msk = (kk4 == k_i)
    r_sub = r3[msk]
    t5_sub = t5[msk]
    ex_sub = cub_ex[msk]
    best_e = 999.0
    # Slope in units of r4 = (T[5..8]): s4*(T[6..8]) + s3*(T[7..8]) + s2*(T[8]) + s1*(T[5]) -> 4 bits!
    for M_try in range(16):
        s4, s3, s2, s1 = (M_try >> 3) & 1, (M_try >> 2) & 1, (M_try >> 1) & 1, M_try & 1
        sl = s4 * r_sub + s3 * (r_sub >> 1) + s2 * (r_sub >> 2) + s1 * t5_sub
        res = ex_sub - sl
        B_try = int(np.rint(0.5 * (res.min() + res.max())))
        if k_i == 0:
            B_try = 0
        e = float(np.max(np.abs(B_try + sl - ex_sub)))
        if e < best_e:
            best_e = e
            B16[k_i], M16[k_i] = B_try, M_try
    M_k = M16[k_i]
    s4, s3, s2, s1 = (M_k >> 3) & 1, (M_k >> 2) & 1, (M_k >> 1) & 1, M_k & 1
    cub_pwl16[msk] = B16[k_i] + s4 * r_sub + s3 * (r_sub >> 1) + s2 * (r_sub >> 2) + s1 * t5_sub

print(f"\n16-piece PWL (ONLY 4 bits kk4=T[9..12], 3-bit r3=T[6..8], T[5]):", flush=True)
print(f"  B16={B16.tolist()}, M16={M16.tolist()}, max |cub16 - cub_ex| = {np.max(np.abs(cub_pwl16 - cub_ex)):.3f} LSBs!!", flush=True)

for tag, cub_v in (("8-piece PWL+T5", cub_pwl), ("16-piece PWL", cub_pwl16)):
    h_hw = np.zeros((2, 1 << 13), dtype=np.int64)
    h_hw[0] = hq + q_bit + cub_v
    h_hw[1] = hq + q_bit - cub_v
    merr = max(float(np.max(np.abs(h_hw[0] - h_id_0))), float(np.max(np.abs(h_hw[1] - h_id_1))))
    U_tot = U + h_hw[s_u, T_hi_u]
    n_wrap = int(np.sum((U_tot < -(1 << 19)) | (U_tot >= (1 << 19))))
    print(f"\n=== [{tag}] h_hw min=({h_hw[0].min()},{h_hw[1].min()}), max|h-h_id|={merr:.3f} LSBs, wrap={n_wrap} ===", flush=True)
    for bt in (3, 4, 5):
        Y, _, _ = ref_main_w26((1 << 26) + U_tot, d, m, bt=bt)
        lp = solve_lp_w26_free_offset(Y, k, target, tol, n_tun_wraps=7, free_offset=True)
        print(f"  bt={bt} (free_offset): raw={lp['raw_worst_ratio']:.3f}x, LP_m={lp['final_margin']:+.3e} "
              f"({lp['worst_ratio']:.4f}x @x={lp['worst_rat_x']}), C_rot={lp['c_rot']:.2f}", flush=True)

# Verify Step 2 H2(T8) has 0 / 1,040,468 errors for 16-piece PWL h_hw!
h_hw = np.zeros((2, 1 << 13), dtype=np.int64)
h_hw[0] = hq + q_bit + cub_pwl16
h_hw[1] = hq + q_bit - cub_pwl16
u_lo, u_hi = int(U.min()) - 50, int(U.max()) + 1
all_U = np.arange(u_lo, u_hi + 1, dtype=np.int64)
s_all = (all_U < 0).astype(np.int64)
T_all = np.where(s_all == 0, all_U, ~all_U)
h_all = h_hw[s_all, T_all >> 6]
U_new = all_U + h_all
C = (U_new >> 6) - (all_U >> 6)
c0, q = C & 1, C >> 1
L_new = U_new & 63
T_new = np.where(s_all == 0, U_new, ~U_new)

def hw_H2_T8(T8):
    S6 = np.zeros_like(T8)
    for i in (4, 5, 6, 7):
        S6 += ((T8 >> i) & 1) << (2 * i - 7)
    S5 = np.zeros_like(T8)
    S4 = np.zeros_like(T8)
    for j in range(8):
        tj = (T8 >> j) & 1
        for i in range(j):
            ti = (T8 >> i) & 1
            if i + j >= 6: S6 += (ti & tj) << (i + j - 6)
            elif i + j == 5: S5 += (ti & tj)
            elif i + j == 4: S4 += (ti & tj)
    lin = 3 * ((T8 >> 7) & 1) + 2 * ((T8 >> 6) & 1) + 1 * ((T8 >> 5) & 1) + 2 * ((T8 >> 3) & 1)
    return 3 * S6 + 2 * S5 + 1 * S4 + lin

print("\n=== Step 2 H2(T8) exact 0-error check against 16-piece PWL h_hw ===", flush=True)
for tag, T8, coeff in (("PRE ", T_all >> 11, +2.5), ("POST", T_new >> 11, -2.0)):
    k4 = T8 >> 4
    c4_tbl = np.rint(coeff * (((k4 + 0.5) * 16.0 * 2048.0)**3 / 2**52) / 4.0).astype(np.int64)
    H2 = hw_H2_T8(T8) + np.where(s_all == 0, c4_tbl, -c4_tbl)
    for lb in (3, 4):
        sh_l = 6 - lb
        L_part = (L_new >> sh_l) << sh_l
        best_e, best_b = 999999999, None
        for b4 in range(14, 30):
            q_rec = (4 * H2 + 4 * b4 - L_part - (c0 << 6)) >> 7
            e = int(np.sum(q_rec != q))
            if e < best_e: best_e, best_b = e, b4
        print(f"  {tag} L{lb}: bias_4={best_b:+d} -> q_err = {best_e} / {len(all_U)}", flush=True)
