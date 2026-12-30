# SPDX-License-Identifier: Apache-2.0
"""Fast 3.13M screen of ultra-cheap S_1024_W8 (L=6) curves with pairroute.observable on F5_dm1 + D2_m17/m18 (cP)!
Goal: find the CHEAPEST (fewest ANDs in post_val!) S_1024_W8 curve that passes ALL 3.13M inputs at R33 >= +45M!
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
PAIRCOST = ARCH / "paircost"
for _p in (PAIRCOST, SKIP / "vendor", SKIP, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import phase1_screen as ps
import phase1_deep as pd
import pairroute


def maj(a, b, c):
    return ((a + b + c) >= 2).astype(np.int64)


def main():
    t0 = time.time()
    L = 6; B = 13; half = 4096
    t = np.arange(-half, half, dtype=np.int64)
    s = (t < 0).astype(np.int64)
    tabs = np.where(t < 0, ~t, t)
    def z(i): return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1

    Q1024 = np.full_like(t, 1024)
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            if i + j <= 12: Q1024 -= (z(i) ^ z(j)) << (12 - i - j)

    p13 = [z(i) ^ z(13 - i) for i in range(1, 7)]
    p14 = [z(i) ^ z(14 - i) for i in range(1, 7)]
    p15 = [z(i) ^ z(15 - i) for i in range(2, 8)]
    s13a = p13[0] ^ p13[1] ^ p13[2]; c13a = maj(p13[0], p13[1], p13[2])
    s13b = p13[3] ^ p13[4] ^ p13[5]; c13b = maj(p13[3], p13[4], p13[5])
    s14a = p14[0] ^ p14[1] ^ p14[2]; c14a = maj(p14[0], p14[1], p14[2])
    s14b = p14[3] ^ p14[4] ^ p14[5]; c14b = maj(p14[3], p14[4], p14[5])
    c15a = maj(p15[0], p15[1], p15[2]); c15b = maj(p15[3], p15[4], p15[5])

    Q_in = Q1024 - (c13a + c13b)
    base_p = (3 * Q_in) >> 1
    f0 = Q_in & 1

    # Also test using Row 1's 4th FREE cin slot for m_extra = maj(s13a, s13b, c14a)!
    # Wait: if Row 1 cin = (1 - m_e), then Q_in2 = Q1024 - (c13a + c13b + m_e),
    #   and we already know s13a + s13b + c14a = 2*m_e + s_e!
    #   So -0.75*(s13a + s13b + c14a) = -1.5*m_e - 0.75*s_e!!
    #   OH!! MY!! GOD!! THAT ABSORBS 3 OF THE 4 WEIGHT-(-0.75) BITS INTO ROW 1'S FREE CIN AT 1 SINGLE AND!!
    #   Remaining tail after Row 1 cin = 1 - m_e:
    #     rem2 = +0.5*f0_2 - 0.75*(s_e + c14b) - 0.375*(s14a + s14b + c15a + c15b)!!
    #   LOOK HOW TINY rem2 IS: ONLY (s_e, c14b) LEFT AT WEIGHT -0.75!!
    #   Even simpler: rem2 is ONLY in [-3, +0.5] -> a 2-BIT integer!!
    m_e = maj(s13a, s13b, c14a)
    s_e = s13a ^ s13b ^ c14a
    Q_in2 = Q1024 - (c13a + c13b + m_e)
    base_p2 = (3 * Q_in2) >> 1
    f0_2 = Q_in2 & 1

    # Cubics:
    b11 = (tabs >> 11) & 1; b10 = (tabs >> 10) & 1; b9 = (tabs >> 9) & 1; b8 = (tabs >> 8) & 1; b7 = (tabs >> 7) & 1
    c_3and_mag = b11 * (1 + b9 + 3 * b10 + 2 * (b10 & b9) + (1 + b10) * b8) + ((1 - b11) & b10 & b9)
    c_4cap_mag = b11 * (1 + b9 + 3 * b10 + 2 * (b10 & b9) + (1 + b10) * b8 + ((b10 | b9) & ~(b10 & b9 & b8)) * b7) + ((1 - b11) & b10 & b9)
    c_3and = np.where(s == 0, c_3and_mag, -c_3and_mag)
    c_4cap = np.where(s == 0, c_4cap_mag, -c_4cap_mag)
    top5 = tabs >> 7
    c5_lut = np.rint(10.0 * (((np.arange(32) + 0.5) / 32.0) ** 3)).astype(np.int64)
    c5_cap = np.where(s == 0, np.minimum(c5_lut, 9)[top5], -c5_lut[top5])
    c5_q4 = np.rint(40.0 * (((np.arange(32) + 0.5) / 32.0) ** 3)).astype(np.int64)
    c5_q4_s = np.where(s == 0, np.minimum(c5_q4, 37)[top5], -c5_q4[top5])

    # ULTRA-CHEAP 1-BIT / 2-BIT TAILS FOR Q_in2 (USING ROW 1 FREE CIN = 1 - m_e!!):
    # Target for rem2 = +0.5*f0_2 - 0.75*(s_e + c14b) - 0.375*(s14a + s14b) - 0.375*(c15a + c15b)
    #   Notice: s_e + c14b in {0, 1, 2}!
    #   Wait: -(s_e + c14b) + (f0_2 & (s_e | c14b))?
    #   Even cleaner: put (1 - s_e) in post-row's FREE cin slot? No, s_e is -0.75, not -1.
    #   Look at exact quarter-unit sum of rem2:
    #     q4_rem2 = 2*f0_2 - 3*(s_e + c14b) - (s14a + s14b) - 2*(c15a + c15b)
    #   And WITHOUT c15a, c15b (ONLY 5 ANDs total: c13a, c13b, c14a, c14b, m_e!!):
    #     q4_rem2_no15 = 2*f0_2 - 3*(s_e + c14b) - (s14a + s14b) - 2
    #   AND ULTRA-CHEAP 1-AND / 2-AND TAIL ON TOP OF m_e (TOTAL 6-7 ANDs FOR ENTIRE TAIL!!):
    #     Look at `-(s_e & c14b)` (weight -1.5 -> -2 when both 1!) + ...
    #     Wait: -0.75*(s_e + c14b) + 0.5*f0_2 - 0.375*(s14a + s14b) - 0.56 (mean of S15+S16):
    #       Notice: s_e + c14b = (s_e ^ c14b) + 2*(s_e & c14b).
    #       Let m_t = maj(s_e, c14b, 1 - f0_2)  [1 AND!]:
    #         When s_e=c14b=1: m_t=1. When s_e=c14b=0: m_t=0. When s_e^c14b=1: m_t=1-f0_2!
    #       Test: -(s_e + c14b) + maj(f0_2, 1-s14a, 1-s14b)  [ONLY 6 ANDs TOTAL: c13a,b, c14a,b, m_e, m_f!!]!
    #       Test: -(s_e & c14b) - maj(s_e ^ c14b, s14a, s14b) - (1 - f0_2)? Let's test exact integer combos!
    m_f = maj(f0_2, 1 - s14a, 1 - s14b)  # 1 AND!
    m_g = maj(s_e, c14b, 1 - f0_2)       # 1 AND!
    m_h = maj(s14a, s14b, c15a)          # 1 AND!

    curves = {
        "jt6_c5q4 (ref)":      base_p  + ((c5_q4_s + 2*f0 - 3*(s13a+s13b+c14a+c14b) - (s14a+s14b) - 2*(c15a+c15b) - 2) >> 2),
        "jt4_c5q4 (no15)":     base_p  + ((c5_q4_s + 2*f0 - 3*(s13a+s13b+c14a+c14b) - (s14a+s14b) - 3) >> 2),
        "R1cin_jt4_c5q4":      base_p2 + ((c5_q4_s + 2*f0_2 - 3*(s_e + c14b) - (s14a + s14b) - 3) >> 2),
        "R1cin_jt6_c5q4":      base_p2 + ((c5_q4_s + 2*f0_2 - 3*(s_e + c14b) - (s14a + s14b) - 2*(c15a + c15b) - 2) >> 2),
        "R1cin_t4_c4cap":      base_p2 + ((2*f0_2 - 3*(s_e + c14b) - (s14a + s14b) - 3) >> 2) + c_4cap,
        "R1cin_t6_c4cap":      base_p2 + ((2*f0_2 - 3*(s_e + c14b) - (s14a + s14b) - 2*(c15a + c15b) - 2) >> 2) + c_4cap,
        "R1cin_6and_c4cap":    base_p2 - (s_e + c14b) + m_f - 1 + c_4cap,  # ONLY 6 TAIL ANDs + 4 CUBIC = 10 ANDs TOTAL!!
        "R1cin_6and_c5cap":    base_p2 - (s_e + c14b) + m_f - 1 + c5_cap,  # ONLY 6 TAIL ANDs!!
        "R1cin_7and_c4cap":    base_p2 - (s_e & c14b) - m_g - m_h + c_4cap, # ONLY 8 TAIL ANDs!
    }
    p_mid = (t.astype(float) + 0.5) / float(1 << 19)
    exact_p = (2.0**26) * (0.375 * p_mid**2 + 0.3125 * p_mid**3)
    reach = (t >= -4096) & (t <= 4072)
    print("=== CURVE ERRORS (P-UNITS, REACHABLE |t|<=4072) ===", flush=True)
    for nm, hp in curves.items():
        d = (hp - exact_p)[reach]
        print(f"  {nm:18s}: span={d.max()-d.min():4.2f} std={d.std():.3f} min={hp.min():+2d} h[4072]={hp[4072+4096]}", flush=True)

    target, tol = ps.load_ref()
    x = np.arange(1, ps.MAX_X + 1, dtype=np.int64)
    off = ps.offset(x)
    k, n, q, d, delta = ps.norm_root_m7(x)
    code_k = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]

    fronts = [
        ("F5_dm1+D2_m17", 5, "dm1", 17, 487.5),
        ("F5_dm1+D2_m18", 5, "dm1", 18, 489.5),
    ]
    fdata = {}
    for fn, F1, m1, mu2, fcost in fronts:
        D, _ = pd.div1_lin_tuned(q, delta, 18, F1, m1, "1ms")
        P, _ = pd.div2_lin_tuned(q, D, 19, 18, 1, "mux", "1ms", mu2)
        fdata[fn] = (P ^ code_k, fcost)  # cP!

    print("\n=== 3.13M EXACT LP RESULTS (cP, pairroute.observable) ===", flush=True)
    for nm, hp0 in curves.items():
        for fn, (P, fcost) in fdata.items():
            T = P >> 6
            # Clip hp0 to >= 0 at T=0 and <= 1528 at T=4072? Check raw hp0 first!
            hp = hp0
            H = P + hp[T + 4096]
            if int(H.max()) > 262143 or int(H.min()) < -262144 or int(np.sum((H ^ P) < 0)) > 0:
                print(f"  {nm:18s} [{fn}]: OVF Hmax={H.max()} sign={int(np.sum((H^P)<0))}", flush=True)
                continue
            U = (H << 1) | (T & 1)
            y0, _ = ps.skip_main(q, U)
            w0 = pairroute.observable(y0, k)
            m33, ch33, _ = ps.solve_lp_exact(w0, off, target, tol, 33)
            y1, _ = ps.skip_main(q, U ^ 1)
            w1 = pairroute.observable(y1, k)
            e0 = ((w0.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
            e1 = ((w1.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
            med = int(np.median(e0))
            wb = np.where(np.abs(e1 - med) < np.abs(e0 - med), w1, w0)
            mr33, chr33, _ = ps.solve_lp_exact(wb, off, target, tol, 33)
            tag = "WIN!" if mr33 > 0 else "FAIL"
            print(f"  {nm:18s} [{fn} {fcost:5.1f}T]: {tag} 33={m33/1e6:+6.1f}M R33={mr33/1e6:+6.1f}M({chr33:5.1f}T)", flush=True)
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
