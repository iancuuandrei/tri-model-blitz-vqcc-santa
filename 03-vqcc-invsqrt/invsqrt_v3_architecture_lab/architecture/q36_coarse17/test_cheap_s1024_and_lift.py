# SPDX-License-Identifier: Apache-2.0
"""Fast check of:
  1. Capped R1cin_jt4_c5q4, R1cin_6and_c5cap, R1cin_6and_c4cap (ZERO overflow!) on F5_dm1+D2_m17/18 & F6_dm1+D2_m15/16!
  2. Exact 0-conflict 1D collapse + AND-count of L=6 LIFT Chi(a7,c0,l5,l4) vs L=7 LIFT Chi(a6,c0,l6)!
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


def check_lift_collapse():
    print("=== 1. EXACT 0-CONFLICT 1D COLLAPSE FOR L=6 Chi (4b) AND L=7 Chi (3b) ===", flush=True)
    # L = 7 first:
    L = 7; B = 12; half = 2048
    t7 = np.arange(-half, half, dtype=np.int64)
    p7 = (t7.astype(float) + 0.5) / float(1 << 18)
    hp7 = np.minimum(np.rint((2.0**26) * (0.375 * p7**2 + 0.3125 * p7**3)).astype(np.int64), 1528)
    P = np.arange(-262144, 262144, dtype=np.int64)
    To = P >> L; Lin = P & 127; h = hp7[To + half]; H = P + h
    r7 = (H >= -262144) & (H < 262144) & ((H ^ P) >= 0)
    S = Lin[r7] + h[r7]; C = S >> L; Lo = S & 127
    To = To[r7]; Tn = To + C
    mo = np.where(To < 0, ~To, To); mn = np.where(Tn < 0, ~Tn, Tn)
    c0 = C & 1; Chi = C >> 1; l6 = (Lo >> 6) & 1; l5 = (Lo >> 5) & 1
    ao6 = mo >> 5; an6 = mn >> 5
    cl2 = (c0 << 1) | l6
    for name, fn in [
        ("L7 a6 - cl2", lambda a: a - cl2),
        ("L7 a6 - cl2 - (~b5)*cl2", lambda a: a - cl2 - (1 - ((a>>5)&1))*cl2),
        ("L7 a6 - cl2 - (~b5)*(2*c0)", lambda a: a - cl2 - (1 - ((a>>5)&1))*(2*c0)),
        ("L7 a6 - (2*c0+l6) - (~b5)*(c0+l6)", lambda a: a - cl2 - (1 - ((a>>5)&1))*(c0+l6)),
        ("L7 a6 - cl2 + (b5&b4)*c0 - (~b5)*cl2", lambda a: a - cl2 + (((a>>5)&1)&((a>>4)&1))*c0 - (1-((a>>5)&1))*cl2),
    ]:
        zo = fn(ao6); zn = fn(an6)
        mn_v = min(int(zo.min()), int(zn.min())); mx_v = max(int(zo.max()), int(zn.max()))
        lo = np.full(mx_v - mn_v + 1, 99, np.int64); hi = np.full(mx_v - mn_v + 1, -99, np.int64)
        np.minimum.at(lo, zo - mn_v, Chi); np.maximum.at(hi, zo - mn_v, Chi)
        np.minimum.at(lo, zn - mn_v, Chi); np.maximum.at(hi, zn - mn_v, Chi)
        confl = int(np.sum(hi > lo))
        print(f"  {name:42s}: range=[{mn_v:3d},{mx_v:3d}] conflicts={confl:2d} EXACT={confl==0}")
        if confl == 0:
            # Print exact thresholds of z!
            th = []
            for v in range(1, 7):
                # find first z where lo[z] >= v and last z where hi[z] < v
                z_lo = max([z for z in range(mn_v, mx_v + 1) if hi[z - mn_v] >= 0 and hi[z - mn_v] < v], default=mn_v - 1) + 1
                z_hi = min([z for z in range(mn_v, mx_v + 1) if lo[z - mn_v] < 99 and lo[z - mn_v] >= v], default=mx_v + 1)
                th.append((v, z_lo, z_hi))
            print(f"    L7 thresholds (Chi>=v -> z in [lo,hi]): {th}")

    # L = 6: search 2-bit/3-bit linear shift formulas with 0 conflicts on a7 (7 bits)!
    from synth_lift_l6_arith import make_hp_s1024_jt6
    hp6 = make_hp_s1024_jt6()
    L = 6; half = 4096
    To = P >> L; Lin = P & 63; h = hp6[To + half]; H = P + h
    r6 = (H >= -262144) & (H < 262144) & ((H ^ P) >= 0)
    S = Lin[r6] + h[r6]; C = S >> L; Lo = S & 63
    To = To[r6]; Tn = To + C
    mo = np.where(To < 0, ~To, To); mn = np.where(Tn < 0, ~Tn, Tn)
    c0 = C & 1; Chi = C >> 1; l5 = (Lo >> 5) & 1; l4 = (Lo >> 4) & 1
    ao7 = mo >> 5; an7 = mn >> 5
    cl = (c0 << 2) | (l5 << 1) | l4
    # Try simple shifts in (b6, b5, c0, l5, l4)!
    for name, fn in [
        ("L6 2*a7 - 2*cl + (b6&b5)*(2*c0+l5) - (~b6)*(2*cl)", lambda a: 2*a - 2*cl + (((a>>6)&1)&((a>>5)&1))*(2*c0+l5) - (1-((a>>6)&1))*(2*cl)),
        ("L6 a7 - cl + (b6&b5)*c0 - (~b6)*(cl - l4)", lambda a: a - cl + (((a>>6)&1)&((a>>5)&1))*c0 - (1-((a>>6)&1))*(cl - l4)),
        ("L6 a7 - cl + (b6&b5)*(c0 + (b4&l5)) - (~b6)*(cl - l4)", lambda a: a - cl + (((a>>6)&1)&((a>>5)&1))*(c0 + (((a>>4)&1)&l5)) - (1-((a>>6)&1))*(cl - l4)),
        ("L6 a7 - cl + (b6&b5&b4)*(2*c0+l5) + (b6&b5&~b4)*c0 - (~b6)*(cl-l4)", lambda a: a - cl + (((a>>6)&1)&((a>>5)&1)&((a>>4)&1))*(2*c0+l5) + (((a>>6)&1)&((a>>5)&1)&(1-((a>>4)&1)))*c0 - (1-((a>>6)&1))*(cl-l4)),
        ("L6 a7 - cl + (b6&b5&b4)*2*c0 + (b6&b5&~b4)*c0 - (~b6)*cl", lambda a: a - cl + (((a>>6)&1)&((a>>5)&1)&((a>>4)&1))*2*c0 + (((a>>6)&1)&((a>>5)&1)&(1-((a>>4)&1)))*c0 - (1-((a>>6)&1))*cl),
    ]:
        zo = fn(ao7); zn = fn(an7)
        mn_v = min(int(zo.min()), int(zn.min())); mx_v = max(int(zo.max()), int(zn.max()))
        lo = np.full(mx_v - mn_v + 1, 99, np.int64); hi = np.full(mx_v - mn_v + 1, -99, np.int64)
        np.minimum.at(lo, zo - mn_v, Chi); np.maximum.at(hi, zo - mn_v, Chi)
        np.minimum.at(lo, zn - mn_v, Chi); np.maximum.at(hi, zn - mn_v, Chi)
        confl = int(np.sum(hi > lo))
        print(f"  {name:64s}: conflicts={confl:2d} EXACT={confl==0}")


def screen_capped_cheap():
    print("\n=== 2. CAPPED ULTRA-CHEAP S_1024_W8 CURVES ON 3.13M (cP) ===", flush=True)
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
    m_e = maj(s13a, s13b, c14a); s_e = s13a ^ s13b ^ c14a
    Q_in2 = Q1024 - (c13a + c13b + m_e)
    base_p2 = (3 * Q_in2) >> 1; f0_2 = Q_in2 & 1
    m_f = maj(f0_2, 1 - s14a, 1 - s14b)

    top5 = tabs >> 7
    c5_lut = np.rint(10.0 * (((np.arange(32) + 0.5) / 32.0) ** 3)).astype(np.int64)
    c5_cap8 = np.where(s == 0, np.minimum(c5_lut, 8)[top5], -c5_lut[top5])
    c5_q4 = np.rint(40.0 * (((np.arange(32) + 0.5) / 32.0) ** 3)).astype(np.int64)
    c5_q4_35 = np.where(s == 0, np.minimum(c5_q4, 35)[top5], -c5_q4[top5])
    b11 = (tabs >> 11) & 1; b10 = (tabs >> 10) & 1; b9 = (tabs >> 9) & 1; b8 = (tabs >> 8) & 1; b7 = (tabs >> 7) & 1
    c_4cap_mag = b11 * (1 + b9 + 3 * b10 + 2 * (b10 & b9) + (1 + b10) * b8 + ((b10 | b9) & ~(b10 & b9 & b8)) * b7) + ((1 - b11) & b10 & b9)
    c_4cap8 = np.where(s == 0, np.minimum(c_4cap_mag, 8), -c_4cap_mag)

    # Note: make sure hp[4095], hp[4096] >= 0!
    curves = {
        "R1_jt4_c5q4_35":   np.maximum(0, base_p2 + ((c5_q4_35 + 2*f0_2 - 3*(s_e + c14b) - (s14a + s14b) - 3) >> 2)),
        "R1_6and_c5cap8":   base_p2 - (s_e + c14b) + m_f - 1 + c5_cap8,
        "R1_6and_c4cap8":   base_p2 - (s_e + c14b) + m_f - 1 + c_4cap8,
    }
    target, tol = ps.load_ref()
    x = np.arange(1, ps.MAX_X + 1, dtype=np.int64)
    off = ps.offset(x)
    k, n, q, d, delta = ps.norm_root_m7(x)
    code_k = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    for fn, F1, m1, mu2, fcost in [
        ("F5_dm1+D2_m17", 5, "dm1", 17, 487.0),
        ("F5_dm1+D2_m18", 5, "dm1", 18, 489.0),
        ("F6_dm1+D2_m15", 6, "dm1", 15, 501.0),
    ]:
        D, _ = pd.div1_lin_tuned(q, delta, 18, F1, m1, "1ms")
        P, _ = pd.div2_lin_tuned(q, D, 19, 18, 1, "mux", "1ms", mu2)
        P = P ^ code_k
        T = P >> 6
        for nm, hp in curves.items():
            H = P + hp[T + 4096]
            if int(H.max()) > 262143 or int(np.sum((H ^ P) < 0)) > 0:
                print(f"  {nm:16s} [{fn}]: OVF Hmax={H.max()} sign={int(np.sum((H^P)<0))}", flush=True)
                continue
            U = (H << 1) | (T & 1)
            y0, _ = ps.skip_main(q, U); w0 = pairroute.observable(y0, k)
            y1, _ = ps.skip_main(q, U ^ 1); w1 = pairroute.observable(y1, k)
            e0 = ((w0.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
            e1 = ((w1.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
            med = int(np.median(e0))
            wb = np.where(np.abs(e1 - med) < np.abs(e0 - med), w1, w0)
            mr33, chr33, _ = ps.solve_lp_exact(wb, off, target, tol, 33)
            print(f"  {nm:16s} [{fn} {fcost:5.1f}T]: R33={mr33/1e6:+6.1f}M({chr33:5.1f}T)", flush=True)


if __name__ == "__main__":
    check_lift_collapse()
    screen_capped_cheap()
