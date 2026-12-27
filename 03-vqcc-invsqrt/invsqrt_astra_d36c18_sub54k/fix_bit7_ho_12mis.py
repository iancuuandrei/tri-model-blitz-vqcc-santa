"""fix_bit7_ho_12mis.py — Diagnose the 12 c7_mis cases of Bit-7 H5 HO, check exact 0-error c7 formula,
AND check exact 3.13M LP (32r & 33r) + exact c12 threshold separability!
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

    D_za, D_zb, C_id = eval_bit7_ho_clean(uP, cube_bits=5, p68_in_zb=True, off=0)
    mb = int(round(float(np.mean(C_id - (D_za + D_zb)))))
    D_zb = D_zb + mb

    # Shift D_za_s = D_za + sh_a, D_zb_s = D_zb - sh_a so D_za_s in [sh_a, sh_a+29] and check c7_mis!
    N0 = (2 * uP) & ((1 << 20) - 1)
    lo7 = N0 & 127
    m5 = (N0 >> 7) & 31
    H8 = (N0 >> 12) & 255

    for sh_a in (0, 2, 4, 8, 16, 24, 32):
        D_za_s = D_za + sh_a
        s7 = lo7 + D_za_s
        lo7_m = s7 & 127
        c7 = s7 >> 7
        sm = m5 + c7
        m5_m = sm & 31
        co0 = sm >> 5
        P_post = ((H8 << 11) | (m5_m << 6) | (lo7_m >> 1))
        P_post = np.where(P_post >= (1 << 18), P_post - (1 << 19), P_post)
        D_za_post, _, _ = eval_bit7_ho_clean(P_post, cube_bits=5, p68_in_zb=True, off=0)
        D_za_post_s = D_za_post + sh_a
        for bias in (-2, -1, 0, 1, 2):
            c7_pred = np.where(co0 == 1, 1, (lo7_m < D_za_post_s + bias).astype(np.int64))
            mis = int(np.count_nonzero(c7_pred != c7))
            if mis <= 12:
                print(f"  sh_a={sh_a:2d} bias={bias:+d}: c7_mis={mis}", flush=True)
                if sh_a == 0 and bias == 0 and mis > 0:
                    bad = np.where(c7_pred != c7)[0]
                    for idx in bad[:6]:
                        print(f"    bad: lo7={lo7[idx]}, m5={m5[idx]}->{m5_m[idx]}, D_za={D_za[idx]}->{D_za_post[idx]}, lo7_m={lo7_m[idx]}, c7={c7[idx]}, pred={c7_pred[idx]}")

    # Also test c_12 separability AND 3.13M LP for Bit-7 H5 (p68=1, off=0 and off=-1) & H6 (p68=1, off=0)!
    print("\n=== 3.13M LP FOR BIT-7 H5 & H6 (p68=1) ===", flush=True)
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

    for cb, off in [(5, 0), (5, -1), (6, 0), (4, 0)]:
        D_za_a, D_zb_a, _ = eval_bit7_ho_clean(P19, cube_bits=cb, p68_in_zb=True, off=off)
        raw_N = 2 * P19 + D_za_a + D_zb_a + mb
        N20 = imodel._wrap(raw_N ^ f9, 20)
        y_m, _ = imodel.main_div(Q, N20, tail=7, top=18)
        W = imodel.end_word(k, y_m, digits=26, junk=True)
        del D_za_a, D_zb_a, raw_N, N20, y_m; gc.collect()
        sl32, mr32, cr32 = solve_lp_exact(xs, W, k, drop_lsb=True)
        sl33, mr33, cr33 = solve_lp_exact(xs, W, k, drop_lsb=False)
        del W; gc.collect()
        print(f"  BIT-7 H{cb} p68=1 off={off:+d}: 32r={sl32:11.0f} ({mr32:.4f}x, C~{cr32:.1f}) | 33r={sl33:11.0f} (C~{cr33:.1f})", flush=True)


if __name__ == "__main__":
    main()
