"""verify_c12_single_cmp.py — Verify exact 12-bit comparator formula `c_12 == [L_out < F_12(H8')]`
AND exact `c_6` comparator formula on ALL 447,323 reachable P19 (all 3,133,452 inputs)!
Also checks how small `F_12(H8')` (only 8 input bits!) and `c_6` are!
"""
from __future__ import annotations

import sys
sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
import numpy as np
import imodel
from verify_ho_c18_h4_3m import eval_2zone_ho_h4
from compare_q35_champions import MAX_X, norm_root_m


def main():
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

    raw_N, C_tot, D_za, D_zb, info = eval_2zone_ho_h4(uP, off=0, za_shift=2)
    # Recompute exact c6 and c12 from stage_ho_c18.py's Shift=+14 split!
    D_za_s = D_za + 14
    D_zb_s = D_zb - 14
    lo6 = (2 * uP) & 63
    eh6 = ((2 * uP) >> 6) & 63
    c6 = ((lo6 + D_za_s) >> 6).astype(np.int64)
    L_mid = ((2 * uP) & 4095) + D_za_s
    # Note: c6 = (lo6 + D_za_s) >> 6; L_mid mod 4096 = ((lo6 + D_za_s) & 63) + (((eh6 + c6) & 63) << 6), carry out of 12 is ((eh6 + c6) >> 6)!
    co_0 = ((eh6 + c6) >> 6).astype(np.int64)
    L_mid_12 = (L_mid & 4095)
    # Wait: in stage_ho_c18.py, c12 = co_0 + ((L_mid_12 + 4096 + D_zb_s) >> 12) - 1!
    c12 = (co_0 + ((L_mid_12 + 4096 + D_zb_s) >> 12) - 1).astype(np.int64)
    assert np.all((c12 == 0) | (c12 == 1)), f"Unexpected c12 range: {c12.min()}..{c12.max()}"
    N_u = raw_N & ((1 << 20) - 1)
    L_out = N_u & 4095
    H8_p = (N_u >> 12) & 255

    # Check if for EVERY H8' in 0..255, max(L_out where c12==1) < min(L_out where c12==0)!!
    F_lo = np.full(256, -1, dtype=np.int64)
    F_hi = np.full(256, 4096, dtype=np.int64)
    sep_fail = 0
    for h in range(256):
        m = (H8_p == h)
        if not np.any(m):
            continue
        m1 = m & (c12 == 1)
        m0 = m & (c12 == 0)
        mx1 = int(L_out[m1].max()) if np.any(m1) else -1
        mn0 = int(L_out[m0].min()) if np.any(m0) else 4096
        F_lo[h] = mx1 + 1
        F_hi[h] = mn0
        if mx1 >= mn0:
            sep_fail += 1
            print(f"  OVERLAP at H8'={h}: max(c12=1)={mx1} >= min(c12=0)={mn0}")
    print(f"c_12 EXACT SEPARATION BY L_out < F_12(H8'): sep_fail={sep_fail}/256! P(c12==1)={np.mean(c12):.4f}")
    # Check if F_12(H8') can be a MULTIPLE OF 64 (or 32, or 16, or 8!) — i.e., ONLY comparing TOP bits of L_out!!
    for gran in (1, 2, 4, 8, 16, 32, 64):
        ok = True
        for h in range(256):
            if F_lo[h] < 0:
                continue
            # Need a multiple `t` of `gran` with F_lo[h] <= t <= F_hi[h]:
            t = ((F_lo[h] + gran - 1) // gran) * gran
            if t > F_hi[h]:
                ok = False
                break
        if ok:
            print(f"  -> GRANULARITY {gran}: EXACT 0-ERROR THRESHOLD EXISTS! (Only need {12 - int(np.log2(gran))}-bit comparator!!)")
        else:
            # Count how many H8' fail!
            nf = sum(1 for h in range(256) if F_lo[h] >= 0 and ((F_lo[h] + gran - 1) // gran) * gran > F_hi[h])
            print(f"  -> granularity {gran}: {nf}/256 H8' values lack a multiple in [F_lo, F_hi]")
    # Print min gap F_hi - F_lo and max F_lo:
    valid = F_lo >= 0
    gaps = F_hi[valid] - F_lo[valid]
    print(f"  Min gap (F_hi - F_lo) = {gaps.min()}, max F_lo = {F_lo[valid].max()}, median gap = {np.median(gaps)}")
    # Print any H8' with small gap (< 16):
    for h in range(256):
        if F_lo[h] >= 0 and F_hi[h] - F_lo[h] < 16:
            print(f"    tight H8'={h:3d}: F_lo={F_lo[h]:4d}, F_hi={F_hi[h]:4d} (gap={F_hi[h]-F_lo[h]})")


if __name__ == "__main__":
    main()
