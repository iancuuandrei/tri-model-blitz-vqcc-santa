#!/usr/bin/env python3
"""
Fast exact test of:
1. High-accuracy hardware h_hw with w12=2, w11=1 (0-Tof degree-2 Gd!) + n_cub=6,7 (s-framed odd cubic!)
   AND exact 3.13M LP across bt=3, 4, 5!
2. Step 2 q_pre / q_post / c_hi recovery across ALL reachable U for L_bits = 1, 2, 3, 4, 6 & b_top = 7, 8!
3. BM_init exact sig[25..21] dependence on (v6, z_hi) over ALL 3,133,452 inputs!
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

T_all13 = np.arange(1 << 13, dtype=np.int64)
t_mid = (T_all13.astype(np.float64) + 0.5) * 64.0
h_id_0 = 1.5 * t_mid**2 / 2**26 + 2.5 * t_mid**3 / 2**52 + 4.375 * t_mid**4 / 2**78
h_id_1 = 1.5 * t_mid**2 / 2**26 - 2.5 * t_mid**3 / 2**52 + 4.375 * t_mid**4 / 2**78
h_quad_id = 1.5 * t_mid**2 / 2**26

# Precompute S13, S12, S11 (plus linear diagonal i>=7 and t_i linear bias!)
S13 = np.zeros(1 << 13, dtype=np.int64)
for i in range(7, 13):
    S13 += ((T_all13 >> i) & 1) << (2 * i - 14)
S12 = np.zeros(1 << 13, dtype=np.int64)
S11 = np.zeros(1 << 13, dtype=np.int64)
for j in range(13):
    tj = (T_all13 >> j) & 1
    for i in range(j):
        ti = (T_all13 >> i) & 1
        if i + j >= 13:
            S13 += (ti & tj) << (i + j - 13)
        elif i + j == 12:
            S12 += (ti & tj)
        elif i + j == 11:
            S11 += (ti & tj)

# Check linear residual of 3*S13 + 2*S12 + 1*S11 vs exact 2*h_quad_id!
# Remember: t_i has weight 3*(2^(2i-14) + 2^(i-14)) in 2*h_quad_id, PLUS dropped pairs i+j<=10 have mean linear slope in T!
# Let's include a single optimal linear vector `lin_w` (added to R in half-units!) for i = 0..12!
for name, w12, w11, add_lin, nc in (
    ("3*S13+2*S12+1*S11 nc=6", 2, 1, False, 6),
    ("3*S13+2*S12+1*S11+lin nc=6", 2, 1, True, 6),
    ("3*S13+2*S12+1*S11+lin nc=7", 2, 1, True, 7),
    ("3*S13+2*S12+1*S11+lin nc=7 (odd cub!)", 2, 1, True, -7),
):
    hq2 = 3 * S13 + w12 * S12 + w11 * S11
    if add_lin:
        # Optimal integer half-unit linear weights for t_i (0 extra Toffolis — just linear CX/add!)
        # Actually exact residual mean per bit i:
        #   dropped i+j<=10 gives E[sum_{j!=i, i+j<=10} 3*2^(i+j-14)*t_j] ~ 0.5 * sum_{j!=i, i+j<=10} 3*2^(i+j-14)
        #   plus +3*2^(i-14) from (T+0.5)^2, minus excess (2-1.5)*S12 = 0.5*0.5 and (1-0.75)*S11 = 0.25*0.5!
        lin = np.zeros(1 << 13, dtype=np.int64)
        for i in range(13):
            w_ex = 3.0 * (2.0 ** (i - 14))
            if i < 7:
                w_ex += 3.0 * (2.0 ** (2 * i - 14))
            for j in range(13):
                if j == i:
                    continue
                if i + j == 12:
                    w_ex += 0.5 * (1.5 - w12)
                elif i + j == 11:
                    w_ex += 0.5 * (0.75 - w11)
                elif i + j <= 10:
                    w_ex += 0.5 * 3.0 * (2.0 ** (i + j - 14))
            wi = int(np.rint(w_ex))
            if wi != 0:
                lin += wi * ((T_all13 >> i) & 1)
        hq2 = hq2 + lin
    hq = (hq2 + 1) >> 1
    print(f"\n=== {name} ===", flush=True)
    print(f"  quad-only max |hq - h_quad_id| = {np.max(np.abs(hq - h_quad_id)):.3f} LSBs "
          f"(range [{(hq - h_quad_id).min():+.3f}, {(hq - h_quad_id).max():+.3f}])", flush=True)

    # Build h_hw
    h_hw = np.zeros((2, 1 << 13), dtype=np.int64)
    if nc > 0:
        sh = 13 - nc
        for s_val, h_id in ((0, h_id_0), (1, h_id_1)):
            resid = h_id - hq.astype(np.float64)
            for idx in range(1 << nc):
                lo, hi = idx << sh, (idx + 1) << sh
                r_b = resid[lo:hi]
                val = int(np.rint(0.5 * (r_b.min() + r_b.max())))
                h_hw[s_val, lo:hi] = hq[lo:hi] + val
    else:
        # Purely s-framed ODD cubic table (depends ONLY on T >> (13 - 7), 7 bits -> 0..80!)
        # Plus 1-bit quartic bump (s-independent, 1 bit!)
        nc_abs = -nc
        sh = 13 - nc_abs
        cub_odd = np.zeros(1 << nc_abs, dtype=np.int64)
        q_even = np.zeros(1 << nc_abs, dtype=np.int64)
        for idx in range(1 << nc_abs):
            lo, hi = idx << sh, (idx + 1) << sh
            t_b = (0.5 * (lo + hi - 1) + 0.5) * 64.0
            cub_odd[idx] = int(np.rint(2.5 * t_b**3 / 2**52))
            # Check even residual (quartic + quad bias)
            ev = 0.5 * ((h_id_0[lo:hi] - hq[lo:hi]) + (h_id_1[lo:hi] - hq[lo:hi]))
            q_even[idx] = int(np.rint(0.5 * (ev.min() + ev.max())))
        for idx in range(1 << nc_abs):
            lo, hi = idx << sh, (idx + 1) << sh
            h_hw[0, lo:hi] = hq[lo:hi] + q_even[idx] + cub_odd[idx]
            h_hw[1, lo:hi] = hq[lo:hi] + q_even[idx] - cub_odd[idx]
        print(f"  odd cub range=[{cub_odd.min()},{cub_odd.max()}], even resid range=[{q_even.min()},{q_even.max()}]", flush=True)

    # Shift to prevent wrap >= 2^19 while clamping h >= 0
    mx = int((U + h_hw[s_u, T_hi_u]).max())
    sh_c = min(0, 524287 - mx)
    h_hw = np.maximum(h_hw + sh_c, 0)
    merr = max(float(np.max(np.abs(h_hw[0] - (h_id_0 + sh_c)))),
               float(np.max(np.abs(h_hw[1] - (h_id_1 + sh_c)))))
    U_tot = U + h_hw[s_u, T_hi_u]
    n_wrap = int(np.sum((U_tot < -(1 << 19)) | (U_tot >= (1 << 19))))
    print(f"  shift_c={sh_c}, max|h-h_id|={merr:.3f} LSBs, U_tot=[{U_tot.min()},{U_tot.max()}], wrap={n_wrap}", flush=True)

    for bt in (3, 4, 5):
        Y, sigs, fin = ref_main_w26((1 << 26) + U_tot, d, m, bt=bt)
        lp = solve_lp_w26(Y, k, target, tol, n_tun_wraps=7)
        print(f"  bt={bt}: raw={lp['raw_worst_ratio']:.3f}x, LP_m={lp['final_margin']:+.3e} "
              f"({lp['worst_ratio']:.4f}x @x={lp['worst_rat_x']}), C_rot={lp['c_rot']:.2f}", flush=True)

# Part 2: Check BM_init sig[25..21] dependence on (v6, z_hi) on ALL 3.13M inputs!
print("\n=== BM_init sig[25..21] dependence on v6 & z_hi ===", flush=True)
# Use last U_tot (w12=2, w11=1, odd cub nc=7)
Y, sigs, fin = ref_main_w26((1 << 26) + U_tot, d, m, bt=4)
z_hi = (U_tot >> 14) & 63  # 6 bits (signed two's complement)
for b in (25, 24, 23, 22, 21, 20):
    sb = sigs[b]
    # Check if constant:
    if sb.min() == sb.max():
        print(f"  sig[{b}]: CONSTANT = {int(sb[0])}!")
        continue
    # Check if pure function of v6 ALONE:
    ord_v = np.argsort(v6)
    bad_v = np.any((v6[ord_v][1:] == v6[ord_v][:-1]) & (sb[ord_v][1:] != sb[ord_v][:-1]))
    # Check if pure function of (v6, z_hi) (12 bits):
    key = (v6 << 6) | z_hi
    ord_k = np.argsort(key)
    bad_k = np.any((key[ord_k][1:] == key[ord_k][:-1]) & (sb[ord_k][1:] != sb[ord_k][:-1]))
    # Check which v6 values even have sig[b] depending on z_hi:
    dep_v = [int(vv) for vv in range(64) if len(np.unique(sb[v6 == vv])) > 1]
    print(f"  sig[{b}]: fn(v6)={'OK' if not bad_v else f'no({len(dep_v)} v6s: {dep_v[:8]})'}, "
          f"fn(v6,z_hi)={'OK' if not bad_k else 'NO'}")

# Part 3: Step 2 q_pre / q_post / c_hi with exact h_hw
print("\n=== Step 2 q_pre / q_post / c_hi on ALL reachable U ===", flush=True)
all_U = np.arange(-523000, 518500, dtype=np.int64)
s_all = (all_U < 0).astype(np.int64)
T_all = np.where(s_all == 0, all_U, ~all_U)
h_all = h_hw[s_all, T_all >> 6]
U_new = all_U + h_all
assert np.all((U_new >= -(1 << 19)) & (U_new < (1 << 19)))
assert np.array_equal((U_new < 0).astype(np.int64), s_all)
L_new = U_new & 63
C = (U_new >> 6) - (all_U >> 6)
c0 = C & 1
q = C >> 1
c_hi = (((all_U >> 6) & 31) + c0 + 2 * q) >> 5
c_hi_rec = (c0 + 2 * q + (31 - ((U_new >> 6) & 31))) >> 5
print(f"  c_hi_rec err={int(np.sum(c_hi_rec != c_hi))} / {len(all_U)}, q=[{q.min()},{q.max()}], c_hi=[{c_hi.min()},{c_hi.max()}]")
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
        print(f"  {tag:12s} b_top={b_top} (span={max_span:2d}): {'  '.join(errs)}")
