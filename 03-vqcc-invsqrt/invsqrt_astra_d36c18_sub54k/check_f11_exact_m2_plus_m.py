"""check_f11_exact_m2_plus_m.py — Check exact `(m^2 + m)/16 + cube_h4` against `[lo11, hi11]` for ALL 256 H8'!
If 0/256 errors (or 1 tiny residual bit), U1: c12_f11 drops from 185.7 Tof down to ~35-45 Tof (-145 Tof!!)!
"""
from __future__ import annotations

import os
import sys
sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
import numpy as np
from verify_ho_c18_h4_3m import eval_2zone_ho_h4


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    uP = np.load(os.path.join(base_dir, "_cache_uP_c18.npy"))
    raw_N, C_tot, D_za, D_zb, _ = eval_2zone_ho_h4(uP, off=0, za_shift=2)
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
    F_lo = np.full(256, -1, dtype=np.int64)
    F_hi = np.full(256, 4096, dtype=np.int64)
    for h in range(256):
        mask = (H8_p == h)
        if not np.any(mask): continue
        m1 = mask & (c12 == 1)
        m0 = mask & (c12 == 0)
        F_lo[h] = int(L_out[m1].max()) + 1 if np.any(m1) else 0
        F_hi[h] = int(L_out[m0].min()) if np.any(m0) else 4096

    lo11 = (F_lo + 1) // 2
    hi11 = F_hi // 2
    valid = F_lo >= 0

    arr = np.arange(256, dtype=np.int64)
    s = (arr >> 7) & 1
    m = (arr ^ (s * 127)) & 127  # 0-Tof magnitude (0..127)!
    # Exact cube_h4 as used in verify_ho_c18_h4_3m (function of top 4 bits (s, m6, m5, m4)):
    # Wait: in verify_ho_c18_h4_3m, P_c = (s ? -(m+1) : m) >> 4? Let's compute exact CUBE_H4[m >> 4] with sign s!
    # Check h4 = (arr >> 3) & 15, signed value centered:
    h4 = arr >> 4  # top 4 bits of H8' (s, bit6, bit5, bit4)
    h4_s = np.where(h4 >= 8, h4 - 16, h4)
    P_h4 = (h4_s << 15) + (1 << 14)
    cube_h4 = np.floor((P_h4.astype(np.float64) ** 3) / (2.0 ** 51) + 0.5).astype(np.int64)
    # Wait: cube_h4 is in units of N (2^-0), so in u10 (units of 2) it's cube_h4 / 2!
    # Let's check exact `((m*m + m + c_add) >> 4) + (cube_h4 >> 1)`!
    for c_add in range(-16, 25):
        F_est = ((m * m + m + c_add) >> 4) + ((cube_h4 + 1) >> 1)
        # Note: for H8' == 0, F_lo = 0, F_hi = 0 (or 4096)!
        d_lo = lo11 - F_est
        d_hi = hi11 - F_est
        bad = [int(h) for h in range(256) if valid[h] and not (lo11[h] <= F_est[h] <= hi11[h])]
        if len(bad) <= 25:
            print(f"  c_add={c_add:+3d}: bad={len(bad):3d}/256 | d_lo=[{d_lo[valid].min():+d},{d_lo[valid].max():+d}] d_hi=[{d_hi[valid].min():+d},{d_hi[valid].max():+d}]", flush=True)

    # Now test exact 3-word partial-product sum of `m^2 + m` (ZERO full squarer, ONLY 3 short adds into u10!!):
    # m = m6*64 + m5*32 + m4*16 + m3*8 + m2*4 + m1*2 + m0
    # m*(m+1) = m6*(4160 + 128*r5) + m5*(1056 + 64*r4) + m4*(272 + 32*r3) + m3*(72 + 16*r2) + m2*(20 + 8*r1) + ...
    # Divided by 16:
    #   W1 (bits 2..9, 8b): m6*(260 + 8*r5) = m6*256 + m6*(r5<<3) + m6*4   [bits 2..9: m6 at bit 2, m6&r5[0..5] at bits 3..8, m6 at bit 8!]
    #   W2 (bits 1..7, 7b): m5*(66  + 4*r4) = m5*64  + m5*(r4<<2) + m5*2   [bits 1..7: m5 at bit 1, m5&r4[0..4] at bits 2..6, m5 at bit 6!]
    #   W3 (bits 0..5, 6b): m4*(17  + 2*r3) = m4*16  + m4*(r3<<1) + m4*1   [bits 0..5: m4 at bit 0, m4&r3[0..3] at bits 1..4, m4 at bit 4!]
    #   W4 (bits 0..3, 4b): m3*(4 + r2) + m2                                [bits 0..3: m3&r2[0..2] + m3*4 + m2!]
    # Notice W1..W4 = (8 + 7 + 6 + 4) = 25 bits total (vs 49 bits before!!) — AND m6, m5, m4 can be folded cleanly!
    # Wait: check exact residual of `((m*(m+1)) >> 4)` vs `[lo11, hi11]`!
    base = ((m * (m + 1) + 4) >> 4) + ((cube_h4 + 1) >> 1)
    # Wait: remember for s=1 (H8' >= 128), we subtracted 1 when c12==1 (H8 = H8' - 1 = -(m+2)), so the TRUE H8 at c12==1 is H8'-1!!
    # Check BOTH (m*(m+1) + s*...)!!
    print("\n=== Test exact s-asymmetry (H8 vs H8'-1) ===", flush=True)
    for k_s in (-2, -1, 0, 1, 2):
        for c_add in (-8, -4, 0, 4, 8):
            F_est = ((m * m + (1 + k_s * s) * m + c_add) >> 4) + (cube_h4 >> 1)
            bad = [int(h) for h in range(256) if valid[h] and not (lo11[h] <= F_est[h] <= hi11[h])]
            if len(bad) <= 20:
                print(f"  k_s={k_s:+d} c_add={c_add:+3d}: bad={len(bad):3d}/256, bad_list={bad[:12]}", flush=True)
                for h in bad[:6]:
                    print(f"    h={h:3d} (s={s[h]},m={m[h]:3d}): est={F_est[h]} vs [{lo11[h]}, {hi11[h]}] (cube={cube_h4[h]})")


if __name__ == "__main__":
    main()
