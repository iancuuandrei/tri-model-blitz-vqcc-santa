# SPDX-License-Identifier: Apache-2.0
"""15-sec 3.13M test of centered DIV2_dm1_1ms & DIV2_dm1_s (235.00 T -> -15.50 T vs mux17!!)
AND check what happens if we ALSO add +1 to P_dm1_1ms (via b16 shift in FIVE)!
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

from screen_front import load_reference, norm_root_m7_full, main_m, MAX_X, offset, _wrap
from screen_sandwich_3m import div1_f5_dm1
from screen_l6_l7_3m import eval_both_parity


def div2_dm1_var(Q, D_in, c11_mode="1ms", invert_out=False):
    """Exact hardware DIV2_dm1 at F2=1 (ZERO physical u[-1] -> 235.00 T at C=6, -15.50 T vs mux17!)."""
    d = 2 * Q + 1
    u = D_in.astype(np.int64) << 1
    out = -(u < 0).astype(np.int64)
    wraps = 0
    for j in range(1, 19):
        t = 9 - j
        s = (u < 0).astype(np.int64)
        sh = -(t + 1)  # sh = j - 10
        if sh <= 0:
            u_next = u + (2 * s - 1) * (d << (-sh))
        elif j == 11:
            cin = (1 - s) if c11_mode == "1ms" else s
            frm = np.where(s == 1, u, ~u)
            res = frm + (d >> 1) + cin
            u_next = np.where(s == 1, res, ~res)
        else:
            if j == 12:
                s11 = s_prev
            um1 = (s11 ^ ((d >> (j - 11)) & 1)) if c11_mode == "1ms" else (1 ^ s11 ^ ((d >> (j - 11)) & 1))
            a_lo = (d >> sh) & 1
            c_in = (d >> (sh - 1)) & 1
            um1_f = um1 ^ (1 - s)
            cout = (a_lo & um1_f) | (a_lo & c_in) | (um1_f & c_in)
            u_hi = u >> 1
            frm = np.where(s == 1, u_hi, ~u_hi)
            res = frm + (d >> (sh + 1)) + cout
            u_next = (np.where(s == 1, res, ~res) << 1) | ((um1 ^ a_lo ^ c_in) & 1)
        s_prev = s
        wbits = 19 - j + 1
        lim = 1 << (wbits - 1)
        wraps += int(np.sum((u_next < -lim) | (u_next >= lim)))
        u = _wrap(u_next, wbits)
        out = 2 * out + (u >= 0)
    return (out + 1) if invert_out else out, wraps


def main():
    t0 = time.time()
    target, tol = load_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    off_arr = offset(x).astype(np.uint64) << 61
    k, q, dl = norm_root_m7_full(x)
    code = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    rand_idx = np.random.default_rng(12345).integers(256, MAX_X, 2500)

    D_1ms = div1_f5_dm1(q, dl, "1ms")
    D_s = div1_f5_dm1(q, dl, "s")

    # Build L=5 s15_full + m5_ex table (with variable b16!)
    L = 5; B = 14; half = 1 << (B - 1); t_arr = np.arange(-half, half, dtype=np.int64)
    zb = lambda i: (t_arr < 0).astype(np.int64) if i == 1 else (~t_arr >> (B - i)) & 1
    q16 = np.zeros_like(t_arr)
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            if i + j <= 15: q16 += 3 * (1 << (15 - i - j)) * (1 - (zb(i) ^ zb(j)))
    q16 -= q16[half]
    sgn = 1 - 2 * (t_arr < 0).astype(np.int64); mag = np.where(t_arr < 0, ~t_arr, t_arr)
    bin5 = ((mag >> (B - 2)) & 1) << 4 | ((mag >> (B - 3)) & 1) << 3 | ((mag >> (B - 4)) & 1) << 2 | ((mag >> (B - 5)) & 1) << 1 | ((mag >> (B - 6)) & 1)
    m5_ex = np.minimum(17, np.rint(20.0 * (((bin5 + 0.5) / 32.0)**3)).astype(np.int64))
    a_mid = (t_arr + 0.5) * (1 << L) / (2.0**25)
    hP_ex_base = np.rint((1.5 * a_mid**2 + 1.25 * a_mid**3) * (2.0**24)).astype(np.int64)

    for d1_nm, D in [("F5_1ms", D_1ms), ("F5_s  ", D_s)]:
        for c11 in ("1ms", "s"):
            P0, w2 = div2_dm1_var(q, D, c11_mode=c11)
            P = P0 ^ code
            print(f"\n=== {d1_nm} + DIV2_dm1_{c11} (472.00 T!! wraps={w2}, Pmax={P.max()}) ===", flush=True)
            # First test exact cube with shift sh in (0, +1, +2) (capped at 262143 - Pmax)!
            top_cap = 262143 - int(P.max())
            for sh in (0, 1, 2):
                hP = np.minimum(top_cap, np.maximum(0, hP_ex_base + sh))
                u0 = 2 * (P + hP[(P >> L) + half])
                if int((u0 ^ 1).max()) >= 524288 or int(u0.min()) < -524288: continue
                y0, _, wb0 = main_m(q, u0, 7, 3); y1, _, wb1 = main_m(q, u0 ^ 1, 7, 3)
                if wb0 or wb1: continue
                m33, c33, wx33 = eval_both_parity(y0, y1, k, off_arr, target, tol, rand_idx, 33)
                print(f"  EXACT_CUBE sh={sh:+d}: R33={m33/1e6:+6.1f}M ({c33:6.2f}T, wx={wx33:7d})", flush=True)
            # Test L=5 s15_full + m5_ex with b16 in (2, 10, 18, 26)!
            for b16 in (4, 12, 20, 28):
                hP = np.minimum(top_cap, (q16 + sgn * m5_ex[bin5] * 8 + b16) >> 4)
                if int(hP.min()) < 0: continue
                u0 = 2 * (P + hP[(P >> L) + half])
                if int((u0 ^ 1).max()) >= 524288 or int(u0.min()) < -524288: continue
                y0, _, wb0 = main_m(q, u0, 7, 3); y1, _, wb1 = main_m(q, u0 ^ 1, 7, 3)
                if wb0 or wb1: continue
                m33, c33, wx33 = eval_both_parity(y0, y1, k, off_arr, target, tol, rand_idx, 33)
                print(f"  L5_s15+m5  b16={b16:+3d}: R33={m33/1e6:+6.1f}M ({c33:6.2f}T, wx={wx33:7d})", flush=True)
    print(f"Done in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
