# SPDX-License-Identifier: Apache-2.0
"""Final 15-sec escape-hatch check:
Does an exact zero-error frontend (`F5_mux + D2_mux18 = 511.00 T`, +23.5 T over F5_1ms + D2_mux17!)
allow ultra-cheap `S13_fast` / `S14_fast` + `MP_4a` / `MP_6ex` OR true 32-rotation (`w & ~1`)
to break < 58,000 (1,611.11 T)?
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

from screen_front import load_reference, norm_root_m7_full, div1_lin_m7, div2_m7_from_D19, main_m, MAX_X, offset
from screen_l6_l7_3m import eval_both_parity


def fa(a, b, c):
    return (a ^ b ^ c), ((a & b) | (a & c) | (b & c))


def main():
    t0 = time.time()
    target, tol = load_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    off_arr = offset(x).astype(np.uint64) << 61
    k, q, dl = norm_root_m7_full(x)
    code = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    rand_idx = np.random.default_rng(12345).integers(256, MAX_X, 2500)

    # Exact F5_mux (258.5 T) + D2_mux18 (252.5 T) = 511.00 T!
    _, D_mux, w1 = div1_lin_m7(q, dl, F1=5, rows=18, mux_upto=18)
    assert not w1
    _, P0, w2 = div2_m7_from_D19(q, D_mux, F2=1, mux_upto=18)
    assert not w2
    P = P0 ^ code

    L = 5; B = 14; half = 1 << (B - 1); t = np.arange(-half, half, dtype=np.int64)
    zb = lambda i: (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1
    S_eq = {}; pairs = {}
    for sv in range(3, 16):
        plist = [1 - (zb(i) ^ zb(sv - i)) for i in range(1, B + 1) if i < sv - i <= B]
        pairs[sv] = plist; S_eq[sv] = sum(plist) if plist else np.zeros_like(t)
    S_int = np.zeros_like(t)
    for sv in range(3, 12): S_int += S_eq[sv] << (11 - sv)
    p12, p13, p14 = pairs[12], pairs[13], pairs[14]
    s1, c1 = fa(p12[0], p12[1], p12[2]); r12, c2 = fa(s1, p12[3], p12[4])
    s3, c3 = fa(p13[0], p13[1], p13[2]); s4, c4 = fa(p13[3], p13[4], p13[5])
    r_half, c_int = fa(r12, c3, c4)
    S_base = S_int + c1 + c2 + c_int
    _, c14a = fa(p14[0], p14[1], p14[2]); _, c14b = fa(p14[3], p14[4], p14[5])
    u0, u1 = fa(s3, s4, c14a); r2 = r_half ^ u1; c_ex = r_half & u1

    qP_s13f = 3 * S_base + r_half + s3 + s4; qP_s13f -= int(qP_s13f[half])
    qP_s14f = 3 * (S_base + c_ex) + r2 + u0 + c14b; qP_s14f -= int(qP_s14f[half])
    q16_s15 = 48 * S_int + 24 * S_eq[12] + 12 * S_eq[13] + 6 * S_eq[14] + 3 * S_eq[15]
    q16_s15 -= int(q16_s15[half])

    b = np.arange(32, dtype=np.int64)
    A = (b >> 4) & 1; Bb = (b >> 3) & 1; D_b = (b >> 2) & 1; E = (b >> 1) & 1; F_b = b & 1
    m5_ex = np.minimum(17, np.rint(20.0 * (((b + 0.5) / 32.0)**3)).astype(np.int64))
    ab = A & Bb; ad = A & D_b; ae = A & E; bd = Bb & D_b; de = D_b & E
    MP_4a = A + 3 * ab + 2 * ad + ae + bd
    MP_6ex = MP_4a + (ab & F_b & (1 ^ de))
    MP_4a_7 = MP_4a.copy(); MP_4a_7[31] = 7
    MP_6ex_7 = MP_6ex.copy(); MP_6ex_7[31] = 7

    sgn = 1 - 2 * (t < 0).astype(np.int64); mag = np.where(t < 0, ~t, t)
    bin5 = ((mag >> (B - 2)) & 1) << 4 | ((mag >> (B - 3)) & 1) << 3 | ((mag >> (B - 4)) & 1) << 2 | ((mag >> (B - 5)) & 1) << 1 | ((mag >> (B - 6)) & 1)
    T_idx = (P >> L) + half
    top_cap = 262143 - int(P.max())
    print(f"F5_mux + D2_mux18 (511.00 T): Pmax={P.max()}, top_cap={top_cap}", flush=True)

    # Exact cube reference (check BOTH 33-rot AND true 32-rot w & ~1!)
    a_mid = (t + 0.5) * (1 << L) / (2.0**25)
    hP_ex = np.minimum(top_cap, np.maximum(0, np.rint((1.5 * a_mid**2 + 1.25 * a_mid**3) * (2.0**24)).astype(np.int64)))

    for nm, hP, chk32 in [
        ("EXACT_CUBE       ", hP_ex, True),
        ("s15_full + m5_ex ", np.minimum(top_cap, (q16_s15 + sgn * m5_ex[bin5] * 8 + 4) >> 4), True),
        ("S14_fast + MP_6ex", np.minimum(top_cap, np.maximum(0, qP_s14f + sgn * MP_6ex_7[bin5])), False),
        ("S14_fast + MP_4a ", np.minimum(top_cap, np.maximum(0, qP_s14f + sgn * MP_4a_7[bin5])), False),
        ("S13_fast + MP_6ex", np.minimum(top_cap, np.maximum(0, qP_s13f + sgn * MP_6ex_7[bin5])), False),
        ("S13_fast + MP_4a ", np.minimum(top_cap, np.maximum(0, qP_s13f + sgn * MP_4a_7[bin5])), False),
    ]:
        u0 = 2 * (P + hP[T_idx])
        y0, _, wb0 = main_m(q, u0, 7, 3); y1, _, wb1 = main_m(q, u0 ^ 1, 7, 3)
        if wb0 or wb1: continue
        m33, c33, wx33 = eval_both_parity(y0, y1, k, off_arr, target, tol, rand_idx, 33)
        s32 = ""
        if chk32:
            m32, c32, wx32 = eval_both_parity(y0, y1, k, off_arr, target, tol, rand_idx, 32)
            s32 = f" | T32={m32/1e6:+6.1f}M({c32:6.2f}T,wx={wx32})"
        bud58k = 1611.1111 - (182.75 + 511.00 + 10.00 + 415.25 + 131.25 + c33)
        print(f"  {nm}: R33={m33/1e6:+6.1f}M({c33:6.2f}T,wx={wx33:7d}){s32} | BUD58k(FIVE+LIFT+REC)={bud58k:+6.2f}T", flush=True)

    print(f"Done in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
