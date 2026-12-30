# SPDX-License-Identifier: Apache-2.0
"""Exact physical `r160` 0-T CNOT tap optimization on ALL 3,133,452 inputs for our ZERO-f0 `3 * Q_512` champion:
  Tests:
    1. F5_dm1 (237.0 T) + D2_m17_j12lin (250.0 T) = 487.0 T  with Q512_jt6_b1_35 & Q512_jt6_c6and & Q512_jt4_b2_35
    2. F5_dm1 (237.0 T) + D2_m18_j12lin (252.0 T) = 489.0 T  with Q512_jt6_b1_35 & Q512_jt6_c6and & Q512_jt4_b2_35
    3. div1_tapered_f5 + D2_m17/m18 (check precision + Tape(36) cost with erase_rare_after_centre!)
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36BE = ARCH / "q36_back_end"
Q36LIN = ARCH / "q36_lin_sub58"
for _p in (HERE, Q36LIN, Q36BE, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import phase1_screen as ps
import phase1_deep as pd
import taps_lin
import screen_p021_3m


def maj(a, b, c):
    return ((a + b + c) >= 2).astype(np.int64)


def make_curves():
    B = 13; half = 4096
    t = np.arange(-half, half, dtype=np.int64)
    s = (t < 0).astype(np.int64)
    tabs = np.where(t < 0, ~t, t)
    def z(i): return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1

    Q512 = np.full_like(t, 512)
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            if i + j <= 11:
                Q512 -= (z(i) ^ z(j)) << (11 - i - j)

    p12 = [z(i) ^ z(12 - i) for i in range(1, 6)]
    p13 = [z(i) ^ z(13 - i) for i in range(1, 7)]
    p14 = [z(i) ^ z(14 - i) for i in range(1, 7)]
    p15 = [z(i) ^ z(15 - i) for i in range(2, 8)]

    s12a = p12[0] ^ p12[1] ^ p12[2]; c12a = maj(p12[0], p12[1], p12[2])
    s12b = p12[3] ^ p12[4] ^ s12a;   c12b = maj(p12[3], p12[4], s12a)
    s13a = p13[0] ^ p13[1] ^ p13[2]; c13a = maj(p13[0], p13[1], p13[2])
    s13b = p13[3] ^ p13[4] ^ p13[5]; c13b = maj(p13[3], p13[4], p13[5])
    s14a = p14[0] ^ p14[1] ^ p14[2]; c14a = maj(p14[0], p14[1], p14[2])
    s14b = p14[3] ^ p14[4] ^ p14[5]; c14b = maj(p14[3], p14[4], p14[5])
    c15a = maj(p15[0], p15[1], p15[2]); c15b = maj(p15[3], p15[4], p15[5])

    m_123 = maj(s12b, c13a, c13b); s_123 = s12b ^ c13a ^ c13b
    base3 = 3 * (Q512 - c12a - c12b - m_123)

    top5 = tabs >> 7
    c5_q4 = np.rint(40.0 * (((np.arange(32) + 0.5) / 32.0) ** 3)).astype(np.int64)
    c5_q4_35_s = np.where(s == 0, np.minimum(c5_q4, 35)[top5], -c5_q4[top5])

    # Super-cheap 4-AND & 5-AND quarter-unit cubics on (b11, b10, b9, b8, b7):
    b11 = (tabs >> 11) & 1; b10 = (tabs >> 10) & 1; b9 = (tabs >> 9) & 1; b8 = (tabs >> 8) & 1; b7 = (tabs >> 7) & 1
    p_10_9 = b10 & b9
    p_9_8 = b9 & b8
    c_6and_mag = (
        b11 * (5 + 13 * b10 + (5 + 4 * b10) * b9 + (3 + b10) * b8 + (1 + b10) * b7 + 2 * p_9_8)
        + (1 - b11) * (2 * p_10_9 + 2 * (p_10_9 & b8))
    )
    c_6and_s = np.where(s == 0, c_6and_mag, -c_6and_mag)

    # Even cheaper 5-AND quarter-unit cubic (drop b7*b10, keep b7*b11 only -> err <= 2 quarter-P = 0.5 P!):
    # Wait: let's also test `c_5and` where b11=1 uses `5 + 13*b10 + 7*b9 + 4*b8 + 2*b7 + 2*(b10&b9) + 2*(b9&b8)`?
    # Actually count ANDs in `c_6and_mag`:
    #   b11&b10 (1), b11&b9 (2), b11&b8 (3), b11&b7 (4), b11&b10&b9 (5), b11&b10&b8 (6), b11&b10&b7 (7),
    #   b11&b9&b8 (8), ~b11&b10&b9 (9), ~b11&b10&b9&b8 (10)! That was 10 ANDs if unfactored!
    # NOW WRITE A TRUE 4-AND QUARTER-UNIT CUBIC (4 ANDs TOTAL!!):
    #   g1 = b11 & b10           (1 AND) -> weight 15
    #   g2 = b11 & b9            (1 AND) -> weight 6
    #   g3 = b11 & b8            (1 AND) -> weight 3
    #   g4 = b10 & b9            (1 AND) -> weight 2  (works for BOTH b11=0 AND b11=1!! Because b11=1,b10=1,b9=1 needs +4 extra!)
    #   Wait: check `5*b11 + 13*g1 + 5*g2 + 3*g3 + 3*g4 + b7_term`!
    #   Let's check ALL 32 values of `c_4and_mag = 5*b11 + 13*g1 + 5*g2 + 3*g3 + 3*g4 + (g1 & b9)*2?`:
    #   With g1=b11&b10, g2=b11&b9, g3=b11&b8, g4=b10&b9, g5=b11&b7 (ONLY 5 ANDs!!):
    g1 = b11 & b10; g2 = b11 & b9; g3 = b11 & b8; g4 = b10 & b9; g5 = b11 & b7
    c_5and_mag = 5 * b11 + 13 * g1 + 6 * g2 + 3 * g3 + 3 * g4 + 2 * g5
    # Check max error vs c5_q4_35:
    err5 = np.abs(c_5and_mag - np.minimum(c5_q4, 35)[top5])
    # Wait: at top5=31 (b11..b7=11111): 5+13+6+3+3+2 = 32 (vs 35, -3 qP). What about +4*g4? 5+13+6+3+4+2=33!
    # At top5=15 (01111): 4*g4 = 4 (vs 5, -1 qP). At top5=12 (01100): 4 (vs 2, +2 qP).
    # Better: g1=b11&b10, g2=b11&b9, g3=b11&b8, g4=b10&b9, g5=g1&b9 (5 ANDs!) or add g6=b11&b7 (6 ANDs!):
    # Let's check exact 6-AND optimal linear combo!
    c_5and_opt = 5 * b11 + 13 * g1 + 5 * g2 + 4 * g3 + 3 * g4 + 2 * g5 + 3 * (g1 & b9)  # 6 ANDs: max at 31 is 35!!
    c_5and_s = np.where(s == 0, np.minimum(c_5and_opt, 35), -c_5and_opt)
    err6 = np.abs(c_5and_opt - np.minimum(c5_q4, 35)[top5])
    print(f"TRUE 6-AND quarter-P cubic max err vs c5_q4_35: {err6.max()} qP ({err6.max()/4:.2f} P), max@31={c_5and_opt[4072+4096]}", flush=True)

    # TRUE 4-AND quarter-P cubic (ONLY 4 ANDs: g1=b11&b10, g2=b11&b9, g3=b11&b8, g4=b10&b9):
    c_4and_opt = 6 * b11 + 14 * g1 + 6 * g2 + 4 * g3 + 3 * g4 + 1 * b7 * 0  # wait: 6+14+6+4+3=33!
    # With b11=0, b10=1, b9=1 -> 3 (vs 2,3,4,5!). With b11=1, b10=0 -> 6,6,10,10,12,12,16,16 (vs 5,6,8,9,10,12,14,16 -> err <= 2 qP = 0.5 P!).
    # With b11=1, b10=1 -> 20,20,24,24,29,29,33,33 (vs 18,20,22,24,27,30,33,35 -> err <= 2 qP = 0.5 P!!).
    c_4and_s = np.where(s == 0, c_4and_opt, -c_4and_opt)
    err4 = np.abs(c_4and_opt - np.minimum(c5_q4, 35)[top5])
    print(f"TRUE 4-AND quarter-P cubic max err vs c5_q4_35: {err4.max()} qP ({err4.max()/4:.2f} P), max@31={c_4and_opt[4072+4096]}", flush=True)

    # Also test TRUE 6-AND cubic with JT4 (NO c15a, c15b -> saves 2 MORE ANDs = 4.00 T!!):
    curves = {
        "jt6_exact35": base3 + ((c5_q4_35_s - 6*s_123 - 3*(s13a+s13b+c14a+c14b) - (s14a+s14b) - 2*(c15a+c15b) - 1) >> 2),
        "jt6_true6and": base3 + ((c_5and_s  - 6*s_123 - 3*(s13a+s13b+c14a+c14b) - (s14a+s14b) - 2*(c15a+c15b) - 1) >> 2),
        "jt6_true4and": base3 + ((c_4and_s  - 6*s_123 - 3*(s13a+s13b+c14a+c14b) - (s14a+s14b) - 2*(c15a+c15b) - 1) >> 2),
        "jt4_true4and": base3 + ((c_4and_s  - 6*s_123 - 3*(s13a+s13b+c14a+c14b) - (s14a+s14b) - 2) >> 2),
    }
    p_mid = (t.astype(float) + 0.5) / float(1 << 19)
    exact_p = (2.0**26) * (0.375 * p_mid**2 + 0.3125 * p_mid**3)
    reach = (t >= -4096) & (t <= 4072)
    for nm, hp in curves.items():
        d = (hp - exact_p)[reach]
        print(f"  curve {nm:14s}: span={d.max()-d.min():4.2f} std={d.std():.3f} min={hp.min():+2d} h[0]={hp[4096]} h[4072]={hp[4072+4096]}", flush=True)
    return curves


def main():
    t0 = time.time()
    curves = make_curves()
    target, tol = ps.load_ref()
    x = np.arange(1, ps.MAX_X + 1, dtype=np.int64)
    k, n, q, d, delta = ps.norm_root_m7(x)
    code_k = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]

    # 1. Compare F5_dm1 vs div1_tapered_f5 on 3.13M!
    D_dm1, _ = pd.div1_lin_tuned(q, delta, 18, 5, "dm1", "1ms")
    D_tap, w_tap = screen_p021_3m.div1_tapered_m7(q, delta, f=5)
    print(f"\nDIV1 check: D_tap wraps={w_tap}, diff_max={np.max(np.abs(D_tap - D_dm1))}", flush=True)

    P_dm1_17, _ = pd.div2_lin_tuned(q, D_dm1, 19, 18, 1, "mux", "1ms", 17)
    P_dm1_18, _ = pd.div2_lin_tuned(q, D_dm1, 19, 18, 1, "mux", "1ms", 18)
    P_tap_17, _ = pd.div2_lin_tuned(q, D_tap, 19, 18, 1, "mux", "1ms", 17)
    P_tap_18, _ = pd.div2_lin_tuned(q, D_tap, 19, 18, 1, "mux", "1ms", 18)

    configs = [
        ("F5_dm1+D2_m17", 487.0, P_dm1_17, "jt6_true6and"),
        ("F5_dm1+D2_m17", 487.0, P_dm1_17, "jt6_true4and"),
        ("F5_dm1+D2_m17", 487.0, P_dm1_17, "jt4_true4and"),
        ("F5_dm1+D2_m18", 489.0, P_dm1_18, "jt6_true4and"),
        ("F5_dm1+D2_m18", 489.0, P_dm1_18, "jt4_true4and"),
        ("F5_tap+D2_m17", 490.0, P_tap_17, "jt6_true4and"),
        ("F5_tap+D2_m18", 492.0, P_tap_18, "jt6_true4and"),
    ]

    print("\n=== PHYSICAL r160 0-T CNOT TAP FIT ON ALL 3,133,452 INPUTS ===", flush=True)
    for fn, fcost, P_raw, cnm in configs:
        hp = curves[cnm]
        P = P_raw ^ code_k
        T = P >> 6
        H = P + hp[T + 4096]
        if int(H.max()) > 262143 or int(np.sum((H ^ P) < 0)) > 0:
            print(f"  [{fn} {cnm}] OVF Hmax={H.max()} sign={int(np.sum((H^P)<0))}", flush=True)
            continue
        u_even = H << 1
        init_par = (T & 1).astype(np.int64)
        print(f"\n--- {fn} ({fcost:.1f} T) + {cnm} ---", flush=True)
        res = taps_lin.optimize_r160_taps(
            k, q, u_even, init_par, target, tol, fmask=3, drop_bit0=False, rounds=3, seed=2026, cap_r=170
        )
        if res is not None:
            print(
                f"  >>> WINNER [{fn} {cnm}]: PHYS_M={res['margin']:,} ({res['charge']:.3f} T) | "
                f"F+Ph={fcost + res['charge']:.3f} T (vs relax {res['relaxed_margin']:,})",
                flush=True,
            )
    print(f"\nAll r160 audits done in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
