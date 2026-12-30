# SPDX-License-Identifier: Apache-2.0
"""15-second targeted 3.13M screen of ultra-cheap S14_fast / S14_2r / S13_2r / s14_full / s15_car2 on L=5!"""
from __future__ import annotations

import os, sys, time
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36M8 = ARCH / "q36_m8"
for _p in (HERE, SKIP, SKIP / "vendor", Q36M8):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from screen_front import load_reference, norm_root_m7_full, div2_m7_from_D19, main_m, MAX_X, offset
from screen_sandwich_3m import div1_f5_dm1
from screen_l6_l7_3m import eval_both_parity


def fa(a, b, c):
    return (a ^ b ^ c), ((a & b) | (a & c) | (b & c))


def main():
    t0 = time.time()
    target, tol = load_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    off_arr = offset(x).astype(np.uint64) << 61
    k, q, dl = norm_root_m7_full(x)
    D = div1_f5_dm1(q, dl, "1ms")
    _, P0, _ = div2_m7_from_D19(q, D, F2=1, mux_upto=17)
    P = P0 ^ np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    rand_idx = np.random.default_rng(12345).integers(256, MAX_X, 2500)

    L = 5; B = 14; half = 1 << (B - 1)
    t = np.arange(-half, half, dtype=np.int64)
    zb = lambda i: (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1
    S_eq = {}; pairs = {}
    for sv in range(3, 16):
        plist = [1 - (zb(i) ^ zb(sv - i)) for i in range(1, B + 1) if i < sv - i <= B]
        pairs[sv] = plist; S_eq[sv] = sum(plist) if plist else np.zeros_like(t)
    S_int = np.zeros_like(t)
    for sv in range(3, 12): S_int += S_eq[sv] << (11 - sv)
    p12, p13, p14, p15 = pairs[12], pairs[13], pairs[14], pairs[15]
    s1, c1 = fa(p12[0], p12[1], p12[2]); r12, c2 = fa(s1, p12[3], p12[4])
    s3, c3 = fa(p13[0], p13[1], p13[2]); s4, c4 = fa(p13[3], p13[4], p13[5])
    r_half, c_int = fa(r12, c3, c4)
    S_base = S_int + c1 + c2 + c_int
    s14a, c14a = fa(p14[0], p14[1], p14[2]); s14b, c14b = fa(p14[3], p14[4], p14[5])
    u0, u1 = fa(s3, s4, c14a); r2 = r_half ^ u1; c_ex = r_half & u1
    _, c15a = fa(p15[0], p15[1], p15[2]); _, c15b = fa(p15[3], p15[4], p15[5])

    # X_38 for s14_full:
    x0 = s14a ^ s14b; y0 = s14a & s14b
    y1, z1_c = fa(s3, s4, c14a)
    x1, z2_c = fa(c14b, y0, y1)
    x2, c_top = fa(r_half, z1_c, z2_c)
    # 1-AND Q_rem = x2 + x1 + (x2 & x0) (in 0..3 -> total 11 ANDs for s12..s14!!)
    qP_s14_11and = 3 * (S_base + c_top) + x2 + x1 + (x2 & x0)  # wait: S_base has c_int, c_top is weight 3!
    # Wait: S_base already used r_half; let's verify!
    # 48*S_int + 24*S_12 + 12*S_13 + 6*S_14 = 48*S_base + 24*r_half + 12*(s3+s4+c14a+c14b) + 6*(s14a+s14b)
    #   = 48*S_base + 24*r_half + 12*(s3+s4+c14a+c14b+y0) + 6*x0
    #   = 48*S_base + 24*(r_half+z1_c+z2_c) + 12*x1 + 6*x0
    #   = 48*(S_base + c_top) + 24*x2 + 12*x1 + 6*x0!  EXACT!!
    qP_s14_11and -= int(qP_s14_11and[half])
    # Also exact rounded s14_full + m5_ex (16th-P) and s15_car2 + m5_ex:
    q16_s14 = 48 * (S_base + c_top) + 24 * x2 + 12 * x1 + 6 * x0
    q16_s14 -= int(q16_s14[half])
    q16_s15c2 = 48 * S_int + 24 * S_eq[12] + 12 * S_eq[13] + 6 * S_eq[14] + 6 * (c15a + c15b) + 3
    q16_s15c2 -= int(q16_s15c2[half])
    # Pure integer-P S14_fast (9 ANDs) & S14_2r (10 ANDs) & S13_2r (6 ANDs)!
    qP_s14f = 3 * (S_base + c_ex) + r2 + u0 + c14b; qP_s14f -= int(qP_s14f[half])
    qP_s14r = 3 * (S_base + c_ex) + ((6 * r2 + 3 * (u0 + c14b) + 2) >> 2); qP_s14r -= int(qP_s14r[half])
    qP_s13r = 3 * S_base + ((6 * r_half + 3 * (s3 + s4) + 2) >> 2); qP_s13r -= int(qP_s13r[half])
    # Single-rounding S14_fast + m_h (24*r2 + 12*(u0+c14b) + 8*sgn*m_h)!
    q16_s14f = 48 * (S_base + c_ex) + 24 * r2 + 12 * (u0 + c14b) + 6
    q16_s14f -= int(q16_s14f[half])

    b = np.arange(32, dtype=np.int64)
    A = (b >> 4) & 1; Bb = (b >> 3) & 1; D_b = (b >> 2) & 1; E = (b >> 1) & 1; F_b = b & 1
    m5_ex = np.minimum(17, np.rint(20.0 * (((b + 0.5) / 32.0)**3)).astype(np.int64))
    MP_ex = np.minimum(8, np.rint(10.0 * (((b + 0.5) / 32.0)**3)).astype(np.int64))
    ab = A & Bb; ad = A & D_b; ae = A & E; bd = Bb & D_b; de = D_b & E
    MP_6ex = A + 3 * ab + 2 * ad + ae + bd + (ab & F_b & (1 ^ de))

    sgn = 1 - 2 * (t < 0).astype(np.int64)
    mag = np.where(t < 0, ~t, t)
    bin5 = ((mag >> (B - 2)) & 1) << 4 | ((mag >> (B - 3)) & 1) << 3 | ((mag >> (B - 4)) & 1) << 2 | ((mag >> (B - 5)) & 1) << 1 | ((mag >> (B - 6)) & 1)
    idx_top = (260615 >> L) + half; idx_15 = (-100656 >> L) + half; idx_3 = (151577 >> L) + half
    T_idx = (P >> L) + half

    tests = [
        ("s15_car2 + m5_ex (b4)  ", (q16_s15c2 + sgn * m5_ex[bin5] * 8 + 4) >> 4),
        ("s14_full + m5_ex (b4)  ", (q16_s14 + sgn * m5_ex[bin5] * 8 + 4) >> 4),
        ("s14_full + m5_ex (b8)  ", (q16_s14 + sgn * m5_ex[bin5] * 8 + 8) >> 4),
        ("S14_fast + m5_ex (b4)  ", (q16_s14f + sgn * m5_ex[bin5] * 8 + 4) >> 4),
        ("S14_fast + m5_ex (b8)  ", (q16_s14f + sgn * m5_ex[bin5] * 8 + 8) >> 4),
        ("s14_11and+ MP_ex (sh0) ", qP_s14_11and + sgn * MP_ex[bin5]),
        ("s14_11and+ MP_ex (sh1) ", qP_s14_11and + sgn * MP_ex[bin5] + 1),
        ("s14_11and+ MP_6ex(sh0) ", qP_s14_11and + sgn * MP_6ex[bin5]),
        ("S14_2r   + MP_ex (sh0) ", qP_s14r + sgn * MP_ex[bin5]),
        ("S14_2r   + MP_6ex(sh0) ", qP_s14r + sgn * MP_6ex[bin5]),
        ("S14_fast + MP_ex (sh0) ", qP_s14f + sgn * MP_ex[bin5]),
        ("S14_fast + MP_ex (sh1) ", qP_s14f + sgn * MP_ex[bin5] + 1),
        ("S13_2r   + MP_ex (sh0) ", qP_s13r + sgn * MP_ex[bin5]),
        ("S13_2r   + MP_ex (sh1) ", qP_s13r + sgn * MP_ex[bin5] + 1),
    ]
    for nm, hP in tests:
        if int(hP.min()) < 0 or int(hP[idx_top]) > 1528 or int(hP[idx_15]) < 226 or int(hP[idx_3]) < 516:
            print(f"  INV_FAIL {nm}: min={hP.min()} top={hP[idx_top]} h15={hP[idx_15]} h3={hP[idx_3]}", flush=True)
            continue
        hv = hP[T_idx]; u0 = 2 * (P + hv)
        if int((u0 ^ 1).max()) >= 524288 or int(u0.min()) < -524288:
            print(f"  OVF      {nm}: umax={u0.max()}", flush=True); continue
        y0, _, wb0 = main_m(q, u0, 7, 3); y1, _, wb1 = main_m(q, u0 ^ 1, 7, 3)
        if wb0 or wb1: continue
        m33, c33, wx33 = eval_both_parity(y0, y1, k, off_arr, target, tol, rand_idx, 33)
        print(f"  {'WIN!' if m33>55e6 else ('ok  ' if m33>0 else 'FAIL')} {nm} | R33={m33/1e6:+6.1f}M ({c33:6.2f}T, wx={wx33:7d})", flush=True)
    print(f"Done in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
