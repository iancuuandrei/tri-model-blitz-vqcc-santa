#!/usr/bin/env python3
"""
10-second verification of:
1. Exact zero-held-wire F4_L7_L7 (held1=0, held2=0, R1=21w, R2=22w, U=20w -> live=30 at H1!)
   with exact / 1-AND dynamic tail carry rule on DIV1 & DIV2!
2. Exact (U_new, c0) injectivity & Chi_inv(T_new, L_new, c0, s) on ALL 2^20 values of U
   (BOTH s=0 and s=1!) for H1(m=6, nb=13, k_lo=6) AND H1(m=6, nb=12, k_lo=7)!
"""
import os, time
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
from explore_m6_model import get_reference, ref_norm, ref_root, ref_main_w26, solve_lp_w26, tail_dt, MAX_X

target, tol = get_reference()
x = np.arange(1, MAX_X + 1, dtype=np.int64)
n, k = ref_norm(x)
m = 6
Q, _ = ref_root(n, m)
d = 2 * Q + 1
delta = n - 64 * d * d
eps = delta.astype(np.float64) / (64.0 * d.astype(np.float64) ** 2)
u_lin_ex = -0.5 * eps * (2.0 ** 26)


def nr_div_f4(R_init, d, a, sched, F_shift=0, mode="plain"):
    """
    Exact line-form non-restoring division with odd-centered div2_input (R2 = [1, ~dig1[n-1..1], dig1[0]]).
    Modes for rotation tail row k (taper kk = sched[k-1]):
      'plain':   cin = V[kk]  (standard tail_dt, 0 extra ANDs)
      'exact_d': full exact d (upper bound on what carry rules / level rows can achieve!)
      'rule_1and': 1-AND dynamic carry-in using (sig, V[kk], V[kk-1]):
        In a framed add of Vb[kk+1:] + cin:
          sig=0 subtracts d -> rounded divisor = (V >> (kk+1)) + cin_0
          sig=1 adds      d -> rounded divisor = (V >> (kk+1)) + cin_1
        Wait: true truncated bits of d = 2*(V & ((1<<(kk+1))-1)) + 1 in [1, 2^(kk+2)-1],
        halfway point is 2^(kk+1). Since V[kk] = [2*(V & mask) >= 2^(kk+1)], V[kk] is ALREADY nearest rounding!
        Why did tail_dt(d, kk) still have error?!
        LOOK AT tail_dt(d, kk) FORMULA:
          Av = (((V >> (kk + 1)) + ((V >> kk) & 1)) << (kk + 1)) - (V & 1)
          return 2 * Av + 1
        Notice when kk=4, V >> 5 drops 5 bits of V (error up to +-16 out of 128)!
        No 1-bit carry-in at bit kk+1 can reduce +-16 below +-16 — ONLY keeping 1 extra bit below the window
        (level-1 held carry, like r49_lev / model.md §3.3's 1 extra wire at -1!) cuts +-16 -> +-8!
    """
    FS = len(sched) + 2
    R = (R_init.astype(np.int64) << F_shift) << FS
    sigs = []
    for t in range(a, -1, -1):
        neg = R < 0
        R = R - np.where(neg, -1, 1) * (d << (t + FS))
        sigs.append(neg.astype(np.int64))
    for k_idx, kk in enumerate(sched, start=1):
        neg = R < 0
        s_sgn = np.where(neg, -1, 1)
        if mode == "exact_d":
            db = d
        elif mode == "lvl1":
            db = tail_dt(d, max(0, kk - 1))
        elif mode == "lvl2":
            db = tail_dt(d, max(0, kk - 2))
        else:
            db = tail_dt(d, kk)
        R = R - s_sgn * (db << (FS - k_idx))
        sigs.append(neg.astype(np.int64))
    sigs.append((R < 0).astype(np.int64))
    n_d = len(sigs)
    val = np.ones_like(R_init, dtype=np.int64)
    for pos in range(1, n_d):
        val += (1 - sigs[n_d - pos]) << pos
    val -= sigs[0] << n_d
    return sigs, val


print("=== PART 1: Zero-held F4_L7_L7 (held1=0, held2=0!) precision ceiling ===", flush=True)
for mode in ("plain", "lvl1", "lvl2", "exact_d"):
    _, v1 = nr_div_f4(delta, d, 11, [0, 0, 1, 2, 3, 4, 5], F_shift=4, mode=mode)
    _, v2 = nr_div_f4(v1, d, 12, [0, 0, 1, 2, 3, 4, 5], F_shift=0, mode=mode)
    U = -(v2 + 1) >> 1
    eU = np.abs(U.astype(np.float64) - u_lin_ex)
    print(f"  F4_L7_L7 mode={mode:8s}: max |U - u_lin| = {eU.max():.3f} ({eU.max()/4.0:.3f}x tol)", flush=True)
    if mode in ("lvl1", "lvl2", "exact_d"):
        # Quick LP with nb=13, bt=3!
        s_u = (U < 0).astype(np.int64)
        T_u = np.where(U < 0, ~U, U)
        t_m = ((T_u >> 6).astype(np.float64) + 0.5) * 64.0
        u_m = np.where(s_u == 0, t_m, -t_m)
        h = np.rint(1.5*u_m**2/2**26 + 2.5*u_m**3/2**52 + 4.375*u_m**4/2**78).astype(np.int64)
        U_tot = U + h
        n_wrap = int(np.sum((U_tot < -(1 << 19)) | (U_tot >= (1 << 19))))
        if n_wrap > 0:
            U_tot = U_tot - 1
            n_wrap = int(np.sum((U_tot < -(1 << 19)) | (U_tot >= (1 << 19))))
        Y, _, _ = ref_main_w26((1 << 26) + U_tot, d, 6, bt=3)
        lp = solve_lp_w26(Y, k, target, tol, n_tun_wraps=7)
        print(f"    LP (bt=3, nb=13): wrap={n_wrap}, raw={lp['raw_worst_ratio']:.3f}x, "
              f"LP_m={lp['final_margin']:+.3e} ({lp['worst_ratio']:.4f}x @x={lp['worst_rat_x']}), C_rot={lp['c_rot']:.2f}", flush=True)

# ---------------------------------------------------------------------------
# PART 2: Verify (U_new, c0) 100% EXACT Chi recovery on ALL 2^20 signed U (s=0 AND s=1)!
# ---------------------------------------------------------------------------
print("\n=== PART 2: Exact (U_new, c0) Chi recovery on ALL 2^20 signed U (both s=0 and s=1!) ===", flush=True)
all_U = np.arange(-(1 << 19), 1 << 19, dtype=np.int64)  # ALL 1,048,576 values of 20-bit signed U!
# Restrict to reachable range |U| <= 523,000 (so U + h never wraps signed 20-bit!)
mask_ok = (all_U >= -523000) & (all_U <= 518207)
U_dom = all_U[mask_ok]
s_dom = (U_dom < 0).astype(np.int64)
T_dom = np.where(s_dom == 0, U_dom, ~U_dom)

for nb, k_lo in ((13, 6), (12, 7)):
    T_hi = T_dom >> k_lo
    t_mid = (T_hi.astype(np.float64) + 0.5) * (1 << k_lo)
    u_mid = np.where(s_dom == 0, t_mid, -t_mid)
    h_dom = np.rint(1.5 * u_mid**2 / 2**26 + 2.5 * u_mid**3 / 2**52 + 4.375 * u_mid**4 / 2**78).astype(np.int64)
    # In UN-FOLDED two's complement U (so L = U & (2^k - 1), U_hi = U >> k):
    # U_new = U_dom + h_dom (note: ALWAYS ADDING +h_dom >= 0 for BOTH s=0 AND s=1!!)
    L_old = U_dom & ((1 << k_lo) - 1)
    U_hi_old = U_dom >> k_lo
    U_new = U_dom + h_dom
    L_new = U_new & ((1 << k_lo) - 1)
    U_hi_new = U_new >> k_lo
    C = U_hi_new - U_hi_old
    c0 = C & 1
    q = C >> 1

    # Check exact injectivity of (U_new, c0)!
    keys = ((U_new + (1 << 19)) << 1) | c0
    n_uniq = len(np.unique(keys))
    print(f"  nb={nb} k_lo={k_lo}: domain={len(U_dom)}, unique (U_new, c0)={n_uniq} (100% injective={n_uniq==len(U_dom)}!)", flush=True)

    # Check Chi recovery of q = C >> 1 from (s_new, T_new >> sh_t, L_new, c0) using ONLY 8-bit top LUT (per s)!
    # Notice: s_new == s_dom EXCEPT possibly for tiny negative U near 0?
    # Check! At U = -1, h_dom = 0 => U_new = -1 (s unchanged)! For U = -64, h = 0 => s unchanged!
    s_new = (U_new < 0).astype(np.int64)
    assert np.array_equal(s_new, s_dom), "Sign flipped!"
    T_new = np.where(s_new == 0, U_new, ~U_new)
    for b_top in (7, 8):
        sh_t = 19 - b_top
        b_idx = (s_new << b_top) | (T_new >> sh_t)
        h_lut = np.zeros(1 << (b_top + 1), dtype=np.int64)
        max_hspan = 0
        for bi in range(1 << (b_top + 1)):
            msk = (b_idx == bi)
            if msk.any():
                lo_h, hi_h = int(h_dom[msk].min()), int(h_dom[msk].max())
                h_lut[bi] = (lo_h + hi_h) // 2
                max_hspan = max(max_hspan, (hi_h - lo_h + 1) // 2)
        h_est = h_lut[b_idx]
        # Forbidden-gap formula in U frame (L_old + h_dom = 2^(k+1)*q + L_new + 2^k*c0):
        q_rec = (h_est - L_new - (c0 << k_lo) + (3 << (k_lo - 1)) - 1) >> (k_lo + 1)
        q_err = int(np.sum(q_rec != q))
        print(f"    Chi b_top={b_top} (both s=0&1): max_half_span={max_hspan:2d} (<{1<<(k_lo-1)}), q_err = {q_err} / {len(U_dom)}!!")
