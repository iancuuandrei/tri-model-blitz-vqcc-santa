#!/usr/bin/env python3
"""
Fast exact check over all 3,133,452 inputs and all reachable U:
1. Compare hardware h_hw formulas (3*S13, 3*S13 + 1*S12, 3*S13 + 2*S12) with n_cub = 5, 6!
2. Full 3.13M LP (with wrap=0!) across MAIN bt = 2, 3, 4, 5!
3. Step 2 q_pre / q_post / c_hi recovery using ONLY L_bits = 1, 2, 3, 4, 6 and b_top = 7, 8!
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

# Exact F4_L7_L7 lvl1 (bit-identical to div_stages.py!)
s1 = [0, 0, 0, 1, 2, 3, 4]
s2 = [0, 0, 0, 1, 2, 3, 4]
_, v1 = nr_div_line(delta, d, 11, s1, F_shift=4)
_, v2 = nr_div_line(v1, d, 12, s2, F_shift=0)
U = -(v2 + 1) >> 1
s_u = (U < 0).astype(np.int64)
T_u = np.where(U < 0, ~U, U)
T_hi_u = T_u >> 6
print(f"F4_L7_L7 lvl1 U range: [{U.min()}, {U.max()}]", flush=True)


def build_h_hw(w12: int = 1, n_cub: int = 6, shift_c: int = -3):
    """
    2 * h_quad = 3 * S13 + w12 * S12 + 1   (half-units, where Gd = bit 0 is PURE DEGREE-2 -> 0-Tof HMR+CZ!)
    h_quad = (3 * S13 + w12 * S12 + 1) >> 1
    h_hw(T, s) = h_quad + cub_tbl(s, T >> (13 - n_cub)) + shift_c
    (Note: shift_c ensures U + h_hw <= 2^19 - 1 so wrap == 0 everywhere!)
    """
    T = np.arange(1 << 13, dtype=np.int64)
    t_mid = (T.astype(np.float64) + 0.5) * 64.0
    h_id_0 = 1.5 * t_mid**2 / 2**26 + 2.5 * t_mid**3 / 2**52 + 4.375 * t_mid**4 / 2**78
    h_id_1 = 1.5 * t_mid**2 / 2**26 - 2.5 * t_mid**3 / 2**52 + 4.375 * t_mid**4 / 2**78

    S13 = np.zeros(1 << 13, dtype=np.int64)
    for i in range(7, 13):
        S13 += ((T >> i) & 1) << (2 * i - 14)
    S12 = np.zeros(1 << 13, dtype=np.int64)
    for j in range(13):
        tj = (T >> j) & 1
        for i in range(j):
            ti = (T >> i) & 1
            if i + j >= 13:
                S13 += (ti & tj) << (i + j - 13)
            elif i + j == 12:
                S12 += (ti & tj)

    hq = (3 * S13 + w12 * S12 + 1) >> 1
    sh = 13 - n_cub
    h_hw = np.zeros((2, 1 << 13), dtype=np.int64)
    cub_tbl = np.zeros((2, 1 << n_cub), dtype=np.int64)
    max_err = 0.0
    for s_val, h_id in ((0, h_id_0), (1, h_id_1)):
        resid = (h_id + shift_c) - hq.astype(np.float64)
        for idx in range(1 << n_cub):
            lo, hi = idx << sh, (idx + 1) << sh
            r_b = resid[lo:hi]
            val = int(np.rint(0.5 * (r_b.min() + r_b.max())))
            cub_tbl[s_val, idx] = val
            h_hw[s_val, lo:hi] = hq[lo:hi] + val
        err = np.abs(h_hw[s_val].astype(np.float64) - (h_id + shift_c))
        max_err = max(max_err, float(err.max()))
    return h_hw, cub_tbl, max_err


print("\n=== 1. Hardware h_hw accuracy + Full 3.13M LP across w12 & bt ===", flush=True)
for w12, nc in ((0, 6), (1, 6), (2, 6), (2, 5)):
    # Pick shift_c so U + h_hw <= 524287 (0 wraps!)
    h0, _, _ = build_h_hw(w12, nc, shift_c=0)
    mx = int((U + h0[s_u, T_hi_u]).max())
    sh_c = min(0, 524287 - mx)
    h_hw, cub_tbl, merr = build_h_hw(w12, nc, shift_c=sh_c)
    U_tot = U + h_hw[s_u, T_hi_u]
    n_wrap = int(np.sum((U_tot < -(1 << 19)) | (U_tot >= (1 << 19))))
    print(f"\n--- w12={w12}, n_cub={nc}, shift_c={sh_c}: max|h-h_id|={merr:.3f} LSBs, "
          f"U_tot=[{U_tot.min()}, {U_tot.max()}], wrap={n_wrap} ---", flush=True)
    for bt in (2, 3, 4, 5):
        Y, _, _ = ref_main_w26((1 << 26) + U_tot, d, m, bt=bt)
        lp = solve_lp_w26(Y, k, target, tol, n_tun_wraps=7)
        print(f"  bt={bt}: raw={lp['raw_worst_ratio']:.3f}x, LP_m={lp['final_margin']:+.3e} "
              f"({lp['worst_ratio']:.4f}x @x={lp['worst_rat_x']}), C_rot={lp['c_rot']:.2f}", flush=True)

print("\n=== 2. Step 2 q_pre / q_post / c_hi recovery on ALL reachable U (w12=2, n_cub=6) ===", flush=True)
h0, _, _ = build_h_hw(2, 6, shift_c=0)
sh_c = min(0, 524287 - int((U + h0[s_u, T_hi_u]).max()))
h_hw, cub_tbl, _ = build_h_hw(2, 6, shift_c=sh_c)
# Restrict to full reachable signed range of U
u_lo = min(int(U.min()) - 100, -523000)
u_hi = max(int(U.max()) + 100, 518207)
all_U = np.arange(u_lo, u_hi + 1, dtype=np.int64)
s_all = (all_U < 0).astype(np.int64)
T_all = np.where(s_all == 0, all_U, ~all_U)
h_all = h_hw[s_all, T_all >> 6]
U_new = all_U + h_all
# Check wrap & sign flip
n_w = int(np.sum((U_new < -(1 << 19)) | (U_new >= (1 << 19))))
n_sf = int(np.sum((U_new < 0).astype(np.int64) != s_all))
print(f"  Domain [{u_lo}, {u_hi}] ({len(all_U)} U): wrap={n_w}, sign_flip={n_sf}, "
      f"h_all range=[{h_all.min()}, {h_all.max()}]", flush=True)
# Note: if shift_c < 0, near U=0 could h_all < 0 cause sign flip U=0 -> U=-1? CHECK!
if n_sf > 0:
    bad_idx = np.nonzero((U_new < 0).astype(np.int64) != s_all)[0]
    print(f"  WARNING: {n_sf} sign flips near U={all_U[bad_idx[:5]]} -> U_new={U_new[bad_idx[:5]]} (clamping h_hw >= 0 fixes!)", flush=True)
    # Clamp h_hw >= 0!
    h_hw = np.maximum(h_hw, 0)
    h_all = h_hw[s_all, T_all >> 6]
    U_new = all_U + h_all
    n_sf = int(np.sum((U_new < 0).astype(np.int64) != s_all))
    print(f"  After h_hw = max(h_hw, 0): sign_flip={n_sf}, max U_new={U_new.max()}", flush=True)

L_new = U_new & 63
C = (U_new >> 6) - (all_U >> 6)
c0 = C & 1
q = C >> 1
c_hi = (((all_U >> 6) & 31) + c0 + 2 * q) >> 5
c_hi_rec = (c0 + 2 * q + (31 - ((U_new >> 6) & 31))) >> 5
print(f"  q range=[{q.min()}, {q.max()}], c_hi range=[{c_hi.min()}, {c_hi.max()}], "
      f"c_hi_rec err={int(np.sum(c_hi_rec != c_hi))}", flush=True)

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
