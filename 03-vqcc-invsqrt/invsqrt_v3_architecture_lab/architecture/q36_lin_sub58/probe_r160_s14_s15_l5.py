# SPDX-License-Identifier: Apache-2.0
"""Check exact physical r160 margins on L=5 s14_full (b16=+2) and L=5 s15_2fa (b16=+4)!"""
from __future__ import annotations

import os, sys, time, json
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36BE = ARCH / "q36_back_end"
for _p in (HERE, Q36BE, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from screen_front import load_reference, norm_root_m7_full, div2_m7_from_D19, MAX_X
from screen_sandwich_3m import div1_f5_dm1
import taps_lin


def fa(a, b, c):
    return (a ^ b ^ c), ((a & b) | (a & c) | (b & c))


def main():
    t0 = time.time()
    target, tol = load_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, q, dl = norm_root_m7_full(x)
    D = div1_f5_dm1(q, dl, "1ms")
    _, P0, _ = div2_m7_from_D19(q, D, F2=1, mux_upto=17)
    P = P0 ^ np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]

    L = 5; B = 14; half = 1 << (B - 1)
    t = np.arange(-half, half, dtype=np.int64)
    zb = lambda i: (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1
    S_eq = {}; pairs = {}
    for sv in range(3, 16):
        plist = [1 - (zb(i) ^ zb(sv - i)) for i in range(1, B + 1) if i < sv - i <= B]
        pairs[sv] = plist; S_eq[sv] = sum(plist) if plist else np.zeros_like(t)
    S_int = np.zeros_like(t)
    for sv in range(3, 12): S_int += S_eq[sv] << (11 - sv)
    p15 = pairs[15]
    _, c15a = fa(p15[0], p15[1], p15[2]); _, c15b = fa(p15[3], p15[4], p15[5])

    q16_s14 = 48 * S_int + 24 * S_eq[12] + 12 * S_eq[13] + 6 * S_eq[14]
    q16_s15c2 = q16_s14 + 6 * (c15a + c15b)
    q16_s14 -= int(q16_s14[half]); q16_s15c2 -= int(q16_s15c2[half])

    b = np.arange(32, dtype=np.int64)
    m5_ex = np.minimum(17, np.rint(20.0 * (((b + 0.5) / 32.0)**3)).astype(np.int64))
    sgn = 1 - 2 * (t < 0).astype(np.int64); mag = np.where(t < 0, ~t, t)
    bin5 = ((mag >> (B - 2)) & 1) << 4 | ((mag >> (B - 3)) & 1) << 3 | ((mag >> (B - 4)) & 1) << 2 | ((mag >> (B - 5)) & 1) << 1 | ((mag >> (B - 6)) & 1)

    for nm, q16, b16 in [
        ("L5_s14full_b2", q16_s14, 2),
        ("L5_s15car2_b4", q16_s15c2, 4),
    ]:
        hP = (q16 + sgn * m5_ex[bin5] * 8 + b16) >> 4
        u_even = 2 * (P + hP[(P >> L) + half])
        C_val = ((P & ((1 << L) - 1)) + hP[(P >> L) + half]) >> L
        init_par = ((P >> L) ^ C_val) & 1
        print(f"\n=== {nm} ===", flush=True)
        for fm in (3, 5):
            res = taps_lin.optimize_r160_taps(k, q, u_even, init_par, target, tol, fmask=fm, drop_bit0=False, rounds=5, seed=2026 + fm, cap_r=160)
            if res:
                print(f"  [{nm} fmask={fm}] BEST PHYS_M={res['margin']:,} ({res['charge']:.4f} T, wx={res['worst_x']})", flush=True)
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
