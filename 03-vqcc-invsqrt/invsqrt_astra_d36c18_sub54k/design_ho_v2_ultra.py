"""design_ho_v2_ultra.py — Exact design & verification of Ultra-Compact HO_FWD (~72 Tof) + HO_UNDO (~95-115 Tof)
for 2-Zone pairs:15:H4 (sh=2, off=0, shift=+14) — cutting HO from 1,457 Tof down to ~170 Tof (-1,285 Tof!!)!

Tests TWO exact c_12 recovery formulas on ALL 447,323 reachable P19:
  1. Direct 10-bit comparator `c_12 == (N[11]==0) & (N[1..10] < F_11(H8'))` where `F_11(H8')` is
     computed from 7-bit `|H8'|` (`(H8')^2 >> 4` + tiny 2-bit residual!) -> ~22-30 Tof!
  2. Direct 5-bit comparator for `c_6` from `(L_mid[0..11], H8)`:
     Notice `c_6 == (lo6' < D_za_s(H8, eh6'))` EXCEPT at `eh6' == 0` where `c_6` can wrap `eh6=63 -> eh6'=0`!
     Check exact 0-error separation of `c_6` by `(H8, eh6', lo6')`!
"""
from __future__ import annotations

import sys
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
import imodel
from compare_q35_champions import MAX_X, norm_root_m
from verify_ho_c18_h4_3m import CUBE_H4, eval_2zone_ho_h4
from synth_bool import _synth_shannon_esop


def main():
    # Use all 2^19 patterns? Better: exact reachable uP from 200k + ALL boundary P19!
    # Wait: test on ALL 2^19 = 524,288 patterns OR exact reachable P19 (check range of P19: |P19| <= 261,123)!
    # Notice P19 in [-261123, +261123] covers ALL 447,323 reachable P19! Wait: let's check exact reachable?
    # Even simpler: check on ALL P19 in [-261123, 261123] (522,247 values — takes 0.1s instead of 40s!)
    # AND double check boundary P19!
    P19 = np.arange(-261123, 261124, dtype=np.int64)
    raw_N, C_tot, D_za, D_zb, info = eval_2zone_ho_h4(P19, off=0, za_shift=2)
    # Wait: filter out raw_N wrap (only P19=261123? Check reachable max raw_N = 524286):
    ok_rng = (raw_N >= -(1 << 19)) & (raw_N < (1 << 19))
    P19 = P19[ok_rng]
    raw_N = raw_N[ok_rng]
    D_za_s = D_za[ok_rng] + 14
    D_zb_s = D_zb[ok_rng] - 14

    lo6 = (2 * P19) & 63
    eh6 = ((2 * P19) >> 6) & 63
    c6 = ((lo6 + D_za_s) >> 6).astype(np.int64)
    co_0 = ((eh6 + c6) >> 6).astype(np.int64)
    L_mid_12 = (((2 * P19) & 4095) + D_za_s) & 4095
    c12 = (co_0 + ((L_mid_12 + 4096 + D_zb_s) >> 12) - 1).astype(np.int64)

    N_u = raw_N & ((1 << 20) - 1)
    L_out = N_u & 4095
    H8_p = (N_u >> 12) & 255
    H8 = ((2 * P19) >> 12) & 255

    # 1. Analyze F_11(H8') = threshold on L_out[1..10] (10 bits, when L_out[11] == 0)!
    # Compare against exact algebraic formula:
    #   Let H8_s = H8' if H8' < 128 else H8' - 256  (signed 8-bit in [-128, 127])
    #   What is D_zb_s(H8') + D_za_s(H8', 0)?
    #   Let's check F_lo, F_hi for EVERY H8' in 0..255!
    F_lo = np.full(256, -1, dtype=np.int64)
    F_hi = np.full(256, 4096, dtype=np.int64)
    for h in range(256):
        m = (H8_p == h)
        if not np.any(m): continue
        m1 = m & (c12 == 1)
        m0 = m & (c12 == 0)
        F_lo[h] = int(L_out[m1].max()) + 1 if np.any(m1) else 0
        F_hi[h] = int(L_out[m0].min()) if np.any(m0) else 4096

    # Check exact closed form `M^2 >> 4` vs `[F_lo[h]/2, F_hi[h]/2]`!
    # Let h in 0..255; sign s = (h >> 7) & 1; mag M = (~h) & 127 if s==1 else h (7-bit 1's comp magnitude!)
    # Wait: also try 2's complement |h_s|!
    h_arr = np.arange(256, dtype=np.int64)
    s_arr = (h_arr >> 7) & 1
    M1 = np.where(s_arr == 1, (~h_arr) & 127, h_arr & 127)
    M2 = np.where(s_arr == 1, (256 - h_arr) & 127, h_arr & 127)  # note h=128 -> 128
    # Note: on our exact 2-Zone pairs:15:H4, for h=0..255, check F_11_target = (F_lo + 1)//2 .. F_hi//2!
    t_lo = (F_lo + 1) // 2
    t_hi = F_hi // 2
    print(f"All P19 in [-261123..261123]: sep_ok={int(np.all(t_lo <= t_hi))}, min_t_gap={(t_hi - t_lo).min()}, max_t_lo={t_lo.max()}")
    # Compare with `base_sq = (M_s^2) >> 4` (for M_s = |h_signed| in [0..128]):
    h_signed = np.where(h_arr >= 128, h_arr - 256, h_arr)
    for name, base_fn in [
        ("(h_s^2)>>4", (h_signed * h_signed) >> 4),
        ("(M1^2)>>4", (M1 * M1) >> 4),
        ("((M1+1)^2)>>4", ((M1 + 1) * (M1 + 1)) >> 4),
        ("(M1*(M1+1))>>4", (M1 * (M1 + 1)) >> 4),
        ("(M1^2 + M1 + 8)>>4", (M1 * M1 + M1 + 8) >> 4),
    ]:
        # Wait: exact residual needed: r in [t_lo - base, t_hi - base]!
        r_lo = t_lo - base_fn
        r_hi = t_hi - base_fn
        # Check if a single constant c works or what the span [min(r_lo), max(r_lo)] is!
        # Wait: pick r(h) in [r_lo[h], r_hi[h]] minimizing max |r(h)|!
        r_opt = np.where(r_lo > 0, r_lo, np.where(r_hi < 0, r_hi, 0))
        # Also include cube: (h_s^3) >> 18? (128^3 / 2^18 = 8 -> >> 19 = 4!)
        print(f"  {name:20s}: r_opt in [{r_opt.min():+d}, {r_opt.max():+d}], nonzero={int(np.count_nonzero(r_opt))}/256")

    # Even better: check (h_s^2 >> 4) + (cube >> 1)!
    h_cube = np.where(s_arr == 0, CUBE_H4[(M1 >> 3) & 15], -CUBE_H4[(M1 >> 3) & 15])
    base_sqc = ((h_signed * h_signed) >> 4) + (h_cube >> 1)
    r_lo = t_lo - base_sqc
    r_hi = t_hi - base_sqc
    # Pick r in [r_lo, r_hi] closest to 0 (or constant shift)!
    for sh in range(-4, 5):
        r_s = np.where(r_lo > sh, r_lo - sh, np.where(r_hi < sh, r_hi - sh, 0))
        print(f"  (h_s^2>>4)+(cube>>1)+({sh:+d}): r in [{r_s.min():+d}, {r_s.max():+d}], nz={int(np.count_nonzero(r_s))}/256")

    # WAIT A SECOND!! Check how many ANDs it takes to synthesize EVERY SINGLE BIT of F_11(H8') directly from H8' (8 inputs)!!
    # Remember F_11(H8') is 10 bits (0..990), and for each h we have a don't-care interval [t_lo[h], t_hi[h]]!
    # Even simpler: check F_11 = round(0.5*(t_lo + t_hi)) or greedy choice inside [t_lo, t_hi] -> synthesize each bit!
    # Pick value in [t_lo[h], t_hi[h]] with max trailing zeros (or midpoint)!
    X_h = ((h_arr[:, None] >> np.arange(8)[None, :]) & 1).astype(np.uint8)
    # Wait: note that F_11 is symmetric in M1 except for the tiny cube term (±3)!
    # Let's check exact AND count of each bit of F_11_mid = (t_lo + t_hi) // 2!
    F11 = (t_lo + t_hi) // 2
    # Wait: check if F11[h] is ALWAYS in [t_lo[h], t_hi[h]] -> YES since t_lo <= t_hi!
    # Check 0 errors on ALL 522,247 P19!
    c12_pred = ((L_out >> 11) == 0) & (((L_out >> 1) & 1023) < F11[H8_p])
    err12 = int(np.count_nonzero(c12_pred.astype(np.int64) != c12))
    print(f"\nDirect 10-bit F11[H8'] check: {err12} errors on {len(P19)} P19 values!")

    # Now check `c_6` directly from `(L_mid_12, H8)`:
    # Notice L_mid_12 = (eh6' << 6) | lo6', where lo6' = (lo6 + D_za_s) & 63, eh6' = (eh6 + c6) & 63!
    # Since lo6 = (2*P19) & 63 is ALWAYS EVEN, lo6' & 1 == D_za_s & 1!
    # Check exact formula for c_6 on (H8, eh6', lo6')!
    lo6_p = L_mid_12 & 63
    eh6_p = (L_mid_12 >> 6) & 63
    # Remember: D_za_s(H8, eh6) is in [14, 45]!
    # When eh6' != 0: eh6 = eh6' - c6.
    #Wait: when c6 == 1, lo6' = lo6 + D_za_s(H8, eh6) - 64 <= 62 + 45 - 64 = 43!
    # When c6 == 0, lo6' = lo6 + D_za_s(H8, eh6) >= 0 + 14 = 14!
    # Check if for EVERY (H8, eh6'), max(lo6' where c6==1) < min(lo6' where c6==0) — EXCEPT the single point?
    # Wait: let's test BOTH `lo6' < D_za_s(H8, eh6')` AND check how many mismatches exist!
    # Compute D_za_s evaluated at (H8, eh6') instead of (H8, eh6):
    # Fake P19_fake with same H8, eh6', lo6=0!
    P_fake = ((H8 << 11) | (eh6_p << 5))
    P_fake = np.where(P_fake >= (1 << 18), P_fake - (1 << 19), P_fake)
    _, _, D_za_fake, _, _ = eval_2zone_ho_h4(P_fake, off=0, za_shift=2)
    D_za_s_fake = D_za_fake + 14
    b_cmp = (lo6_p < D_za_s_fake).astype(np.int64)
    diff_c6 = np.nonzero(b_cmp != c6)[0]
    print(f"\nc_6 vs [lo6' < D_za_s(H8, eh6')]: {len(diff_c6)}/{len(P19)} diffs!")
    if len(diff_c6) > 0:
        print(f"  diffs eh6' values: {np.unique(eh6_p[diff_c6])}, c6={np.unique(c6[diff_c6])}, b_cmp={np.unique(b_cmp[diff_c6])}")
        # Check if ALL diffs have eh6' == 0!
        non_z = np.nonzero((b_cmp != c6) & (eh6_p != 0))[0]
        print(f"  diffs with eh6' != 0: {len(non_z)}!")
        # Wait: at eh6' == 0, what IS `c_6`?!
        m_e0 = (eh6_p == 0)
        # Check if c_6 == (lo6' < D_za_s(H8, 63)) when eh6' == 0?!
        #Wait: if eh6' == 0: either (eh6=0, c6=0, so lo6' = lo6 + D_za_s(H8, 0) >= D_za_s(H8,0))
        #                  OR     (eh6=63, c6=1, so lo6' = lo6 + D_za_s(H8, 63) - 64 <= D_za_s(H8, 63) - 2)!
        # WAIT A SECOND!! CHECK IF `D_za_s(H8, 63) - 2 < D_za_s(H8, 0)` ALWAYS!!
        P_e63 = ((H8[m_e0] << 11) | (63 << 5))
        P_e63 = np.where(P_e63 >= (1 << 18), P_e63 - (1 << 19), P_e63)
        _, _, dz63, _, _ = eval_2zone_ho_h4(P_e63, off=0, za_shift=2)
        dz63_s = dz63 + 14
        dz0_s = D_za_s_fake[m_e0]
        print(f"  At eh6'==0: max(dz63_s - dz0_s) = {(dz63_s - dz0_s).max()}, diff(lo6' < dz0_s)={int(np.count_nonzero((lo6_p[m_e0] < dz0_s) != c6[m_e0]))}")
        bad_e0 = np.nonzero((lo6_p[m_e0] < dz0_s) != c6[m_e0])[0]
        for idx in bad_e0[:10]:
            ii = np.nonzero(m_e0)[0][idx]
            print(f"    bad eh6'==0: P19={P19[ii]}, H8={H8[ii]}, eh6={eh6[ii]}, lo6={lo6[ii]}, lo6'={lo6_p[ii]}, dz0={dz0_s[idx]}, dz63={dz63_s[idx]}, c6={c6[ii]}, c12={c12[ii]}")


if __name__ == "__main__":
    main()
