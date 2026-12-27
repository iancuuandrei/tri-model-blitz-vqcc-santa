"""test_ho_v2_budget.py — Exact gate-count & 0-error verification of Ultra-Compact HO_V2 (FWD ~65-75 Tof + UNDO ~105-120 Tof)!
Checks:
  1. Exact 10-bit F_11(H8') comparator for c_12 on ALL 447,323 reachable P19:
     Remember F_11(H8') = (h_s^2 >> 4) + (cube >> 1) + r(H8') where r in {-1, 0, +1} (only 51 nonzero!).
     EVEN BETTER: how many ANDs does computing `(N[1..10] < F_11(H8'))` take directly if we:
       Method A: compute F_11(H8') directly on 4 clean wires? No, F_11 is 10 bits!
       Method B: subtract the 3 pair-strings of `(h_s^2 >> 4)` (ONLY 12 pairs of bits in 7-bit |H8'|!!
                 Check: 7-bit M = |H8'| has M^2 = sum_i M_i 2^(2i) + 2 sum_{i<j} M_i M_j 2^(i+j),
                 shifted >> 4 keeps ONLY i+j >= 3: just 14 pairs, 3 short words of width 10, 8, 6!!
                 Wait: subtracting those 3 short words directly from N[1..10] + tiny r in {-1,0,+1}!)
       Method C: what if we synthesize F_11(H8')[0..9] bit-by-bit (only 8 inputs!) and feed each bit directly
                 into a 10-bit carry-only comparator?! Wait: let's check how many ANDs each bit of F_11(H8') takes!
  2. Exact `c_6` from `(L_mid, H8, q30=co_0)`:
     Remember `c_6 = co_0 | [lo6' < D_za_s(H8, eh6')]`!
     Check if `lo6'[1..5]` (5 bits!) or `lo6'[2..5]` (4 bits!) suffices, and exact AND count of `D_za_s`!
"""
from __future__ import annotations

import sys
import time
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
import imodel
from compare_q35_champions import MAX_X, norm_root_m
from verify_ho_c18_h4_3m import CUBE_H4, eval_2zone_ho_h4
from synth_bool import _synth_shannon_esop


def main():
    import os
    t0 = time.perf_counter()
    cache_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_cache_uP_c18.npy")
    if os.path.exists(cache_p):
        uP = np.load(cache_p)
    else:
        xs = np.arange(1, MAX_X + 1, dtype=np.int64)
        k, n, Q, d, delta = norm_root_m(xs, m=7)
        f8 = ((k == 8) | (k == 9)).astype(np.int64)
        s1, _ = imodel.div1(Q, delta, rows=17)
        D_div2 = (1 - s1[1]) << 17
        for j in range(2, 18):
            D_div2 = D_div2 + (s1[j] << (18 - j))
        D_div2 = imodel._wrap(D_div2 + (s1[18] ^ f8), 18)
        z2, _ = imodel.div2(Q, D_div2, rows=18)
        _, P19 = imodel.quotient(z2)
        uP = np.unique(P19)
        np.save(cache_p, uP)
    print(f"Got {len(uP):,d} reachable uP in {time.perf_counter()-t0:.2f}s")

    raw_N, C_tot, D_za, D_zb, info = eval_2zone_ho_h4(uP, off=0, za_shift=2)
    D_za_s = D_za + 14
    D_zb_s = D_zb - 14
    lo6 = (2 * uP) & 63
    eh6 = ((2 * uP) >> 6) & 63
    c6 = ((lo6 + D_za_s) >> 6).astype(np.int64)
    co_0 = ((eh6 + c6) >> 6).astype(np.int64)
    L_mid_12 = (((2 * uP) & 4095) + D_za_s) & 4095
    c12 = (co_0 + ((L_mid_12 + 4096 + D_zb_s) >> 12) - 1).astype(np.int64)

    N_u = raw_N & ((1 << 20) - 1)
    L_out = N_u & 4095
    H8_p = (N_u >> 12) & 255
    H8 = ((2 * uP) >> 12) & 255

    # 1. Exact reachable [F_lo, F_hi] for c_12!
    F_lo = np.zeros(256, dtype=np.int64)
    F_hi = np.full(256, 4096, dtype=np.int64)
    for h in range(256):
        m = (H8_p == h)
        if not np.any(m): continue
        m1 = m & (c12 == 1)
        m0 = m & (c12 == 0)
        F_lo[h] = int(L_out[m1].max()) + 1 if np.any(m1) else 0
        F_hi[h] = int(L_out[m0].min()) if np.any(m0) else 4096

    t_lo = (F_lo + 1) // 2
    t_hi = F_hi // 2
    assert np.all(t_lo <= t_hi), "t_lo > t_hi!"

    # Check exact M1 (7-bit 1's complement magnitude: M1 = (~H8')&127 if s==1 else H8'&127 -> 0 Toffolis via CX(s, H8'[0..6])!!):
    h_arr = np.arange(256, dtype=np.int64)
    s_arr = (h_arr >> 7) & 1
    M1 = np.where(s_arr == 1, (~h_arr) & 127, h_arr & 127)
    # Signed value of H8' is h_s = M1 if s==0 else -(M1 + 1)
    # Wait: (h_s)^2 = M1^2 if s==0 else (M1 + 1)^2 = M1^2 + 2*M1 + 1!
    # Look how clean `sq_term = (M1^2 + 2*s*M1 + s) >> 4` is!!
    # EVEN BETTER: `M1 = sum_{i=0..6} m_i 2^i` (0 Tof via CX(s, H8'[0..6])!)
    # Check `(M1^2 + s*(2*M1 + 1) + 8*cube_h4_signed) >> 4` vs `[t_lo, t_hi]`!!
    h_cube = np.where(s_arr == 0, CUBE_H4[(M1 >> 3) & 15], -CUBE_H4[(M1 >> 3) & 15])
    sq16 = (M1 * M1 + s_arr * (2 * M1 + 1)) >> 4
    approx1 = sq16 + (h_cube >> 1)
    # Check exact residual needed in [t_lo - approx1, t_hi - approx1]:
    r_lo = t_lo - approx1
    r_hi = t_hi - approx1
    # Check if there exists r(h) in {0, 1} ONLY (a SINGLE 1-bit residual!) by adding a constant offset `sh`!
    for sh in (-2, -1, 0, 1, 2):
        # Need r in {0, 1} such that r_lo <= sh + r <= r_hi => sh <= r_hi and r_lo <= sh + 1!
        ok_01 = (sh <= r_hi) & (r_lo <= sh + 1)
        bad = int(np.count_nonzero(~ok_01))
        print(f"  sq16 + (cube>>1) + ({sh:+d}) + r_bit in {{0,1}}: {bad}/256 bad! (max r_lo={r_lo.max()}, min r_hi={r_hi.min()})")
        if bad == 0:
            # Synthesize r_bit with don't-cares!
            # r_bit MUST be 1 when r_lo == sh + 1, MUST be 0 when r_hi == sh, don't-care otherwise!
            must1 = (r_lo == sh + 1)
            must0 = (r_hi == sh)
            care = must1 | must0
            X_c = ((h_arr[care, None] >> np.arange(8)[None, :]) & 1).astype(np.uint8)
            y_c = must1[care].astype(np.uint8)
            net_r = _synth_shannon_esop(X_c, y_c)
            print(f"    -> EXACT 1-BIT RESIDUAL NET: {int(care.sum())}/256 care rows -> {len(net_r.nodes)} ANDs!!")
            # Also try with (M1[0..6], s) features!
            X_m = np.column_stack([((M1[care] >> i) & 1) for i in range(7)] + [s_arr[care]]).astype(np.uint8)
            net_rm = _synth_shannon_esop(X_m, y_c)
            print(f"    -> EXACT 1-BIT RESIDUAL NET (M1, s): {len(net_rm.nodes)} ANDs!!")

    # ALSO test EVEN SIMPLER: Drop cube completely?! Check `sq16 + r2` where r2 is 2-bit or check `M1*(M1 + 2*s) >> 4`
    # WITHOUT exact M1^2 carry — using ONLY the 3 partial-product words of `M1^2 >> 4`!
    # Check exact partial-product words of `M1^2 >> 4` (m0..m6):
    #   M1^2 = sum_{i=0..6} m_i 2^(2i) + sum_{i<j} (m_i & m_j) 2^(i+j+1)
    #   Shifted >> 4 (drop terms with weight < 16 = 2^4, i.e., keep 2i>=4 -> i>=2, and i+j+1>=4 -> i+j>=3!):
    #   WAIT A SECOND!! Count how many `m_i & m_j` terms have `i + j >= 3` for `0 <= i < j <= 6`:
    #     j=6: i=0..5 (6), j=5: i=0..4 (5), j=4: i=0..3 (4), j=3: i=0..2 (3), j=2: i=1 (1) -> 19 pairs!
    #   Wait: we can pack `M1 * (M1 + 2*s)` as **ONLY 4 CONTIGUOUS `m_j`-CONTROLLED ADDS** (controlled on `m_6, m_5, m_4, m_3`,
    #   plus 1 tiny word for `m_2`) — OR even better, check exact `c_6` with `q30 == co_0`!
    lo6_p = L_mid_12 & 63
    eh6_p = (L_mid_12 >> 6) & 63
    P_fake = ((H8 << 11) | (eh6_p << 5))
    P_fake = np.where(P_fake >= (1 << 18), P_fake - (1 << 19), P_fake)
    _, _, D_za_fake, _, _ = eval_2zone_ho_h4(P_fake, off=0, za_shift=2)
    D_za_s_fake = D_za_fake + 14
    c6_pred = (co_0 | (lo6_p < D_za_s_fake)).astype(np.int64)
    err_c6 = int(np.count_nonzero(c6_pred != c6))
    print(f"\nEXACT c_6 == co_0 | [lo6' < D_za_s(H8, eh6')] check on ALL {len(uP):,d} reachable uP: {err_c6} errors!!")

    # Check if lo6'[1..5] (5-bit comparator!) also gives 0 errors for c_6!
    for sh6 in (0, 1, 2):
        # Test (lo6' >> sh6) < ((D_za_s_fake + off) >> sh6):
        best_e = 10**9
        best_o = 0
        for o in range(1 << sh6):
            cp = (co_0 | ((lo6_p >> sh6) < ((D_za_s_fake + o) >> sh6))).astype(np.int64)
            e = int(np.count_nonzero(cp != c6))
            if e < best_e:
                best_e, best_o = e, o
        print(f"  c_6 shift >> {sh6} (width {6-sh6}): best err = {best_e} (at o={best_o})")


if __name__ == "__main__":
    main()
