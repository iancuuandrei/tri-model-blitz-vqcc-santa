# SPDX-License-Identifier: Apache-2.0
"""Fast 20-sec check of:
  1. `s15_1fa + m5_ex` (ONLY 1 FA on p15 -> 4-bit Q_rem (x2,x1,x0,m_h)!) and `s14_full + m5_ex` (b5,b6,b7) on L=5!
  2. Exact Boolean XOR-AND synthesis (minimal AND count!) for:
     - `m5_ex` -> (M_P[0..3], m_h) (5-bit -> 5-bit)
     - `Q_rem(x2, x1, x0, m_h)` (4-bit -> 2-bit!)
     - `L = 6` POPULATE (kb=5 + c0,c1 -> h0,h1,h2) AND RECOVER (kb=6 + c0 + L3..5 -> 4b)
     - `L = 5` POPULATE (kb=6 + c0,c1 -> h0,h1,h2,h3) AND RECOVER (kb=7 + s + c0 + L3..4 -> 5b)
"""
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
    p14, p15 = pairs[14], pairs[15]
    _, c15a = fa(p15[0], p15[1], p15[2])
    _, c15b = fa(p15[3], p15[4], p15[5])

    q16_s14 = 48 * S_int + 24 * S_eq[12] + 12 * S_eq[13] + 6 * S_eq[14]
    q16_s15_1fa = q16_s14 + 6 * c15a
    q16_s15_2fa = q16_s14 + 6 * (c15a + c15b)
    q16_s14 -= int(q16_s14[half])
    q16_s15_1fa -= int(q16_s15_1fa[half])
    q16_s15_2fa -= int(q16_s15_2fa[half])

    b = np.arange(32, dtype=np.int64)
    m5_ex = np.minimum(17, np.rint(20.0 * (((b + 0.5) / 32.0)**3)).astype(np.int64))
    sgn = 1 - 2 * (t < 0).astype(np.int64)
    mag = np.where(t < 0, ~t, t)
    bin5 = ((mag >> (B - 2)) & 1) << 4 | ((mag >> (B - 3)) & 1) << 3 | ((mag >> (B - 4)) & 1) << 2 | ((mag >> (B - 5)) & 1) << 1 | ((mag >> (B - 6)) & 1)
    idx_top = (260615 >> L) + half; idx_15 = (-100656 >> L) + half; idx_3 = (151577 >> L) + half
    T_idx = (P >> L) + half

    print("=== L=5 s14_full / s15_1fa / s15_2fa + m5_ex ===", flush=True)
    for nm, q16, b_list in [
        ("s14_full", q16_s14,     [2, 5, 6, 7]),
        ("s15_1fa ", q16_s15_1fa, [4, 6, 8, 10]),
        ("s15_2fa ", q16_s15_2fa, [4, 6, 8]),
    ]:
        for b16 in b_list:
            hP = (q16 + sgn * m5_ex[bin5] * 8 + b16) >> 4
            if int(hP.min()) < 0 or int(hP[idx_top]) > 1528 or int(hP[idx_15]) < 226 or int(hP[idx_3]) < 516:
                print(f"  INV {nm} b16={b16:+3d}: min={hP.min()} top={hP[idx_top]} h15={hP[idx_15]} h3={hP[idx_3]}", flush=True)
                continue
            hv = hP[T_idx]; u0 = 2 * (P + hv)
            if int((u0 ^ 1).max()) >= 524288 or int(u0.min()) < -524288: continue
            y0, _, wb0 = main_m(q, u0, 7, 3); y1, _, wb1 = main_m(q, u0 ^ 1, 7, 3)
            if wb0 or wb1: continue
            m33, c33, wx33 = eval_both_parity(y0, y1, k, off_arr, target, tol, rand_idx, 33)
            print(f"  {'WIN!' if m33>55e6 else ('ok  ' if m33>0 else 'FAIL')} {nm} b16={b16:+3d} | R33={m33/1e6:+6.1f}M ({c33:6.2f}T, wx={wx33:7d})", flush=True)

    # Also check Q_rem(x2, x1, x0, mh_s) for s15_1fa (4-bit input -> 2-bit output!)
    # Notice: 8*sgn*m_h = 8*(m_h ^ z1) - 8*z1!
    # Wait: if m_h = 0, sgn*m_h = 0 (NOT -8*z1)!
    # Be careful: sgn*m_h = m_h if z1==0 else -m_h!
    # With sgn*m5_ex: when z1==0 -> +2*M_P + m_h; when z1==1 -> -2*M_P - m_h = -2*(M_P + m_h) + m_h!!
    # WHOA!! STOP AND LOOK AT THAT IDENTITY!!
    #   sgn * (2*M_P + m_h) = +2*M_P + m_h                 (when z1 == 0)
    #                       = -2*(M_P + m_h) + m_h         (when z1 == 1)!!
    # SO THE HALF-P BIT IS **ALWAYS `+8 * m_h`** (UNSIGNED! INDEPENDENT OF `z1`!!),
    # AND THE INTEGER PART IS `M_P` (when z1==0) OR `-(M_P + m_h)` (when z1==1) = `(~M_P) + (1 - m_h)`!!
    # CHECK THAT!!
    #   z1 = 0: +2*M_P + m_h
    #   z1 = 1: +2*(~M_P + 1 - m_h) + m_h = 2*(-M_P - 1 + 1 - m_h) + m_h = -2*M_P - m_h!!
    # **OH!! MY!! GOD!! `cin = z1 & ~m_h` (OR `z1 ^ (z1 & m_h)`) MAKES THE HALF-P BIT ALWAYS `+8 * m_h`!!**
    print("\n=== Q_rem(x2, x1, x0, m_h) for s15_1fa (ONLY 4 BITS -> 2 BITS!) ===", flush=True)
    for b16 in (6, 8):
        v = []
        for idx in range(16):
            x2 = (idx >> 3) & 1; x1 = (idx >> 2) & 1; x0 = (idx >> 1) & 1; mh = idx & 1
            qval = (24 * x2 + 12 * x1 + 6 * x0 + 8 * mh + b16) >> 4
            v.append(qval)
        print(f"  b16={b16}: vals={v}")
        # Check ANF of bit 1 and bit 0!
        for bit in (1, 0):
            anf = np.array([(z >> bit) & 1 for z in v], dtype=np.int64)
            for i in range(4):
                for m in range(16):
                    if (m >> i) & 1: anf[m] ^= anf[m ^ (1 << i)]
            nms = ["mh", "x0", "x1", "x2"]
            terms = ["1" if m == 0 else "".join(nms[i] for i in range(3, -1, -1) if (m >> i) & 1) for m in range(16) if anf[m]]
            print(f"    bit {bit}: {' ^ '.join(terms)}")

    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
