# SPDX-License-Identifier: Apache-2.0
"""15-sec 3.13M screen of DIV2_tapered (F2=1 -> ~223 T!!, F2=2 -> ~236 T!!) + DIV1_lin variants!
Check if DIV2_tapered(F2=1) or DIV2_tapered(F2=2) unlocks -14 to -27 T in DIV2 with huge R33 margin!!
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
from screen_p021_3m import div1_tapered_m7
from screen_l6_l7_3m import eval_both_parity


def div2_tapered_m7(Q, D, f=1, mode="round"):
    """Exact tapered linear DIV2 on 19-bit signed D by d = 2Q + 1, rows = 18 -> 19-bit signed P!
    f = number of extra fractional bits below u[0]:
      - f = 0: ZERO wires below u[0]! (~223 T!! -27.5 T vs mux17!!)
      - f = 1: 1 wire u[-1] below u[0] (NO mux! pure round/trunc! ~236 T!! -14.5 T vs mux17!!)
      - f = 2: 2 wires u[-1], u[-2] below u[0] (NO mux! ~248 T)
    """
    d = 2 * Q + 1
    u = D.astype(np.int64) << f
    # In DIV2, j = 1..18, shift t = 9 - j (so t = 8 down to -9):
    #   j = 1: t = 8, wbits = 19 + f (sign is u[18+f] = (u < 0), wait: in skip/div2_opt, s = u[19-j] = 1 when negative?
    #   Check div2_m7_from_D19:
    #     z[1] = (D >= 0)? Wait: in div2_opt.py, D[18] is sign bit (1 when D < 0), and row(c, s, div, win, cin):
    #     when s = 1 (D < 0), frames win with ~win -> adds +d; when s = 0 (D >= 0), adds -d!
    #     And at the end, P[18] = z[1], P[17..0] = ~z[2..19] -> P = -(D / d) * 2^9?
    #     Check: D = -(delta/d)*2^12, P = +(delta/(2d)^2)*2^25? No! D and P have SAME sign (check: P0(x=4)=+260615, D(x=4)=+130816!).
    #     Wait: D > 0 -> u >= 0 -> s = 0 -> subtract d<<8 -> u_next >= 0 -> bit = 1 -> ~bit = 0?
    #     Let's match div2_m7_from_D19 BIT-FOR-BIT when f is large (e.g. f = 9)!
    out = -(u < 0).astype(np.int64)
    wraps = 0
    for j in range(1, 19):
        t = 9 - j  # 8 down to -9
        s = (u < 0).astype(np.int64)  # 1 if negative (add), 0 if nonnegative (sub)
        sh = -(t + f)  # shift right of d!
        if sh <= 0:
            v = d << (-sh)
        else:
            if mode == "round":
                v = (d >> sh) + ((d >> (sh - 1)) & 1)
            elif mode == "trunc":
                v = d >> sh
            elif mode == "ceil":
                v = (d >> sh) + 1
            else:
                raise ValueError(mode)
        u_next = u + (2 * s - 1) * v
        wbits = 19 - j + f  # bit width of u_next: after j=1 (t=8), 18+f bits; after j=18 (t=-9), 1+f bits!
        lim = 1 << (wbits - 1)
        wraps += int(np.sum((u_next < -lim) | (u_next >= lim)))
        u = _wrap(u_next, wbits)
        out = 2 * out + (u >= 0)
    # Check sign! At D = +130816, out should be ~ +260615 -> out >= 0 has MSB=0, wait:
    # For D >= 0: out starts 0, after j=1 u_next >= 0 -> out=1, ..., Wait: `out` for D >= 0 starts 0 -> positive!
    # Wait: in two's complement, `-(u < 0)` is 0 for D >= 0, -1 for D < 0 -> `out` has sign = (D < 0), magnitude = +(D/d)*2^9!
    return out, wraps


def main():
    t0 = time.time()
    target, tol = load_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    off_arr = offset(x).astype(np.uint64) << 61
    k, q, dl = norm_root_m7_full(x)
    code = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    rand_idx = np.random.default_rng(12345).integers(256, MAX_X, 2500)

    # First verify div2_tapered_m7(f=9) matches exact div2_m7_from_D19!
    from screen_front import div2_m7_from_D19
    D_1ms = div1_f5_dm1(q, dl, "1ms")
    D_t5, _ = div1_tapered_m7(q, dl, f=5)
    D_t6, _ = div1_tapered_m7(q, dl, f=6)
    _, P_ex, _ = div2_m7_from_D19(q, D_1ms, F2=1, mux_upto=18)
    P_f9, w9 = div2_tapered_m7(q, D_1ms, f=9, mode="round")
    print(f"Sanity check f=9 vs mux18: wraps={w9}, diff in [{(P_f9-P_ex).min()}, {(P_f9-P_ex).max()}], mean={(P_f9-P_ex).mean():.4f}", flush=True)

    # Build L=5 s15_full + m5_ex (b16=+2) table (our verified +87.2M / 63.98M curve!)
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
    hP_l5 = (q16 + sgn * m5_ex * 8 + 2) >> 4

    # Test ALL combinations of (DIV1, DIV2_tapered f=0,1,2) on BOTH exact cube AND L=5 s15_full+m5_ex!
    frontends = [
        ("F5_1ms (237) + D2_tap_f0 (223=460T!)", D_1ms, 0, "round", 460.0),
        ("F5_1ms (237) + D2_tap_f1 (236=473T!)", D_1ms, 1, "round", 473.0),
        ("F5_1ms (237) + D2_tap_f2 (248=485T!)", D_1ms, 2, "round", 485.0),
        ("D1_t5  (240) + D2_tap_f0 (223=463T!)", D_t5,  0, "round", 463.0),
        ("D1_t5  (240) + D2_tap_f1 (236=476T!)", D_t5,  1, "round", 476.0),
        ("D1_t6  (258) + D2_tap_f0 (223=481T!)", D_t6,  0, "round", 481.0),
        ("D1_t6  (258) + D2_tap_f1 (236=494T!)", D_t6,  1, "round", 494.0),
    ]
    for nm, D, f2, md, est_c in frontends:
        P0, w2 = div2_tapered_m7(q, D, f=f2, mode=md)
        P = P0 ^ code
        diff_p = P0 - P_ex
        # Test L=5 curve AND exact cube!
        hv = hP_l5[(P >> L) + half]
        u0 = 2 * (P + hv)
        ovf = int(np.sum((u0 < -524288) | ((u0 ^ 1) >= 524288)))
        if ovf > 0 or w2 > 0:
            # Also check with exact cube capped at 1528
            print(f"  SKIP {nm}: wraps={w2} ovf={ovf} Pmax={P.max()} diff=[{diff_p.min()},{diff_p.max()}]", flush=True)
            continue
        y0, _, wb0 = main_m(q, u0, 7, 3); y1, _, wb1 = main_m(q, u0 ^ 1, 7, 3)
        if wb0 or wb1:
            print(f"  BM_WRAP {nm}", flush=True); continue
        m33, c33, wx33 = eval_both_parity(y0, y1, k, off_arr, target, tol, rand_idx, 33)
        print(
            f"  {'BOOM!' if m33>60e6 else ('ok   ' if m33>0 else 'FAIL ')} {nm} | diff=[{diff_p.min():+2d},{diff_p.max():+2d}] "
            f"| L5 R33={m33/1e6:+6.1f}M ({c33:6.2f}T, wx={wx33:7d}) | D12+Ph={est_c+c33:6.2f}T",
            flush=True,
        )
    print(f"Done in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
