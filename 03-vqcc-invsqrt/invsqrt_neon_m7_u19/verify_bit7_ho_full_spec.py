"""verify_bit7_ho_full_spec.py — Verify COMPLETE exact spec of Bit-7 H5 HO (`~200` Tof RT vs 624.3 Tof!):
  1. Check `off in (+1, +2)` so `min(C) >= 0` -> `c_12 in {0, 1}` ALWAYS (ZERO negative borrow!)
  2. Check exact `c_7` recovery (`fix2 = 0/447,323`!) and exact `c_12` separation (`0/256` overlaps!)
  3. Find the EXACT minimal-word formula for `F_11(H8')` (target: 3 words = ~40 Tof vs 185.7 Tof!)
  4. Check full 3.13M LP at 32r & 33r!
"""
from __future__ import annotations

import gc
import os
import sys
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
import imodel
from compare_q35_champions import MAX_X, norm_root_m
from check_ho_bit7_clean import eval_bit7_ho_clean
from test_deltad_3m_lp import solve_lp_exact


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    uP = np.load(os.path.join(base_dir, "_cache_uP_c18.npy"))
    N0 = (2 * uP) & ((1 << 20) - 1)
    lo7 = N0 & 127
    m5 = (N0 >> 7) & 31
    H8 = (N0 >> 12) & 255

    D_za, D_zb0, C_id = eval_bit7_ho_clean(uP, cube_bits=5, p68_in_zb=True, off=0)
    mb = int(round(float(np.mean(C_id - (D_za + D_zb0)))))
    D_zb_base = D_zb0 + mb

    for off in (0, 1, 2):
        D_zb = D_zb_base + off
        C = D_za + D_zb
        raw = 2 * uP + C
        wr = int(np.count_nonzero((raw < -(1 << 19)) | (raw >= (1 << 19))))
        coll = len(uP) - len(np.unique(raw))
        # Check c12 range:
        L_full = (N0 & 4095) + C
        c12 = L_full >> 12
        vals, cnts = np.unique(c12, return_counts=True)
        print(f"off={off:+d}: C=[{C.min()},{C.max()}] wr={wr} coll={coll} c12_vals={list(zip(vals.tolist(), cnts.tolist()))}", flush=True)
        if wr == 0 and coll == 0 and np.all((c12 == 0) | (c12 == 1)):
            N_out = (N0 + C) & ((1 << 20) - 1)
            H8_p = (N_out >> 12) & 255
            L_out = N_out & 4095
            F_lo = np.full(256, -1, dtype=np.int64)
            F_hi = np.full(256, 4096, dtype=np.int64)
            sep_fail = 0
            for h in range(256):
                mask = (H8_p == h)
                if not np.any(mask): continue
                m1 = mask & (c12 == 1)
                m0 = mask & (c12 == 0)
                mx1 = int(L_out[m1].max()) if np.any(m1) else -1
                mn0 = int(L_out[m0].min()) if np.any(m0) else 4096
                F_lo[h] = mx1 + 1
                F_hi[h] = mn0
                if mx1 >= mn0:
                    sep_fail += 1
            valid = F_lo >= 0
            lo11 = (F_lo + 1) // 2
            hi11 = F_hi // 2
            gap11 = hi11[valid] - lo11[valid]
            print(f"  c12 sep_fail={sep_fail}/256, P(c12=1)={np.mean(c12):.4f}, min_gap11={gap11.min()}, max_lo11={lo11[valid].max()}", flush=True)

            # Inspect exact F_11 vs `((m*m + ...) >> 4)`!
            arr = np.arange(256, dtype=np.int64)
            s = (arr >> 7) & 1
            # For s=0: H8' = m in 0..127 -> when c12==1, H8 = H8' - 1 = m - 1!
            # Average P at boundary (L_out ≈ F_12) has H8 = m - 1, L_orig ≈ 4096 -> P ≈ m * 2^11!!
            # Wait: CHECK THAT!! At the carry boundary between H8 = m-1 (L_orig ≈ 4096) and H8 = m (L_orig ≈ 0),
            # P IS LITERALLY `m * 2^11` (NOT `(m+0.5)*2^11`!)!
            # So for s=0: P = h * 2^11 => P^2/2^25 = h^2 / 8 => in u10: `h^2 / 16`!!
            # For s=1: h = arr - 256 in [-128..-1], boundary is at `h * 2^11` => `(-h)^2 / 16 = (256 - arr)^2 / 16 = (m + 1)^2 / 16`!!
            # OH!! MY!! GOD!! THAT'S WHY `m` WAS OFF BY +1 ON `s=1`!!
            m0 = arr & 127
            h_abs = np.where(s == 0, arr, 256 - arr)  # exact |h|! Note for s=1, h_abs = (~arr & 127) + 1!
            # Cube at boundary P = h * 2^11: h^3 / 2^18 in N -> h^3 / 2^19 in u10!
            h_sgn = np.where(s == 0, arr, arr - 256)
            cube_bnd = np.floor((h_sgn.astype(np.float64) ** 3) / (2.0 ** 19) + 0.5).astype(np.int64)
            # Note C(P) has constant offset `off`! Wait: check `F_pred = (h_abs**2 >> 4) + cube_bnd` vs [lo11, hi11]!
            for c_add in (-8, -4, 0, 4, 8, 12, 16):
                Fp = ((h_abs * h_abs + c_add) >> 4) + cube_bnd
                bad = [int(h) for h in range(256) if valid[h] and not (lo11[h] <= Fp[h] <= hi11[h])]
                if len(bad) <= 15:
                    print(f"    EXACT BOUNDARY FORMULA c_add={c_add:+3d}: bad={len(bad)}/256! bad={bad[:10]}", flush=True)
                    for bh in bad[:5]:
                        print(f"      h={bh:3d} (sgn={h_sgn[bh]:+4d}): Fp={Fp[bh]} vs [{lo11[bh]}, {hi11[bh]}] (cube={cube_bnd[bh]})")
            # Print sample of lo11, hi11 vs Fp at c_add=8:
            Fp8 = ((h_abs * h_abs + 8) >> 4) + cube_bnd
            d_lo = lo11 - Fp8
            d_hi = hi11 - Fp8
            print(f"    Fp8 residual: lo-Fp8 in [{d_lo[valid].min():+d},{d_lo[valid].max():+d}], hi-Fp8 in [{d_hi[valid].min():+d},{d_hi[valid].max():+d}]", flush=True)

    # Run 3.13M LP on off=+2 (C >= 0 ALWAYS!) and off=+1!
    print("\n=== 3.13M LP FOR BIT-7 H5 off=+1, +2 (C >= 0 -> c_12 in {0, 1}!) ===", flush=True)
    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, Q, d, delta = norm_root_m(xs, m=7)
    f8 = ((k == 8) | (k == 9)).astype(np.int64)
    f9 = ((k == 9) | (k == 10)).astype(np.int64)
    s1, _ = imodel.div1(Q, delta, rows=17)
    D_div2 = (1 - s1[1]) << 17
    for j in range(2, 18): D_div2 = D_div2 + (s1[j] << (18 - j))
    D_div2 = imodel._wrap(D_div2 + (s1[18] ^ f8), 18)
    z2, _ = imodel.div2(Q, D_div2, rows=18)
    _, P19 = imodel.quotient(z2)
    del s1, D_div2, z2; gc.collect()

    for off in (1, 2):
        D_za_a, D_zb_a, _ = eval_bit7_ho_clean(P19, cube_bits=5, p68_in_zb=True, off=off)
        raw_N = 2 * P19 + D_za_a + D_zb_a + mb
        N20 = imodel._wrap(raw_N ^ f9, 20)
        y_m, _ = imodel.main_div(Q, N20, tail=7, top=18)
        W = imodel.end_word(k, y_m, digits=26, junk=True)
        del D_za_a, D_zb_a, raw_N, N20, y_m; gc.collect()
        sl32, mr32, cr32 = solve_lp_exact(xs, W, k, drop_lsb=True)
        sl33, mr33, cr33 = solve_lp_exact(xs, W, k, drop_lsb=False)
        del W; gc.collect()
        print(f"  BIT-7 H5 off={off:+d}: 32r={sl32:11.0f} ({mr32:.4f}x, C~{cr32:.1f}) | 33r={sl33:11.0f} (C~{cr33:.1f})", flush=True)


if __name__ == "__main__":
    main()
