# SPDX-License-Identifier: Apache-2.0
"""10-second diagnostic:
  1. Why did L7_exact_capped1528 get +78.8M (233.9 T!!) while L7_q512_jt6 got -2802M?!
  2. Test ALL cheap L = 7 `3 * Q_512` curves (incl. NO s15, NO s14, cheap cubics!) on D2_m16 (485 T) & D2_m17 (487 T)!
  3. Find exact minimum-AND circuit for L = 7 LIFT.populate(C[2], C[3]) (44 care rows!) & L = 7 RECOVER(c1)!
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
Q36LIN = ARCH / "q36_lin_sub58"
for _p in (SKIP / "vendor", SKIP, PAIRCOST, Q36LIN, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import phase1_screen as ps
import phase1_deep as pd
import pairroute


def maj(a, b, c):
    return ((a + b + c) >= 2).astype(np.int64)


def main():
    t0 = time.time()
    B = 12; half = 2048
    t = np.arange(-half, half, dtype=np.int64)
    s = (t < 0).astype(np.int64)
    tabs = np.where(t < 0, ~t, t)
    def z(i): return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1

    # CHECK EXACT Q512 vs 1536*u^2!
    # Wait: in compare_l6_vs_l7_q512.py, what was `t` at T=-2048..+2047?!
    p_mid = (t.astype(float) + 0.5) / float(1 << 18)
    exact_p = (2.0**26) * (0.375 * p_mid**2 + 0.3125 * p_mid**3)
    h7_ex = np.minimum(1528, np.rint(exact_p).astype(np.int64))

    Q512 = np.full_like(t, 512)
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            if i + j <= 11:
                Q512 -= (z(i) ^ z(j)) << (11 - i - j)

    p12 = [z(i) ^ z(12 - i) for i in range(1, 6)]
    p13 = [z(i) ^ z(13 - i) for i in range(1, 7)]
    p14 = [z(i) ^ z(14 - i) for i in range(2, 7)]
    p15 = [z(i) ^ z(15 - i) for i in range(3, 8)]

    s12a = p12[0] ^ p12[1] ^ p12[2]; c12a = maj(p12[0], p12[1], p12[2])
    s12b = p12[3] ^ p12[4] ^ s12a;   c12b = maj(p12[3], p12[4], s12a)
    s13a = p13[0] ^ p13[1] ^ p13[2]; c13a = maj(p13[0], p13[1], p13[2])
    s13b = p13[3] ^ p13[4] ^ p13[5]; c13b = maj(p13[3], p13[4], p13[5])
    s14a = p14[0] ^ p14[1] ^ p14[2]; c14a = maj(p14[0], p14[1], p14[2])
    s14b = p14[3] ^ p14[4] ^ s14a;   c14b = maj(p14[3], p14[4], s14a)
    c15a = maj(p15[0], p15[1], p15[2]); c15b = p15[3] & p15[4]

    m_123 = maj(s12b, c13a, c13b); s_123 = s12b ^ c13a ^ c13b
    base3 = 3 * (Q512 - c12a - c12b - m_123)

    top5 = tabs >> 6
    c5_q4 = np.rint(40.0 * (((np.arange(32) + 0.5) / 32.0) ** 3)).astype(np.int64)
    c5_q4_35_s = np.where(s == 0, np.minimum(c5_q4, 35)[top5], -c5_q4[top5])

    h7_jt6 = base3 + ((c5_q4_35_s - 6*s_123 - 3*(s13a+s13b+c14a+c14b) - s14b - 2*(c15a+c15b) - 1) >> 2)
    diff = h7_jt6 - h7_ex
    print(f"diff(h7_jt6 - h7_ex): min={diff.min()} max={diff.max()} | argmin t={t[diff.argmin()]} argmax t={t[diff.argmax()]}")
    print(f"  At t=2036: jt6={h7_jt6[2036+half]} ex={h7_ex[2036+half]} | at t=-2048: jt6={h7_jt6[0]} ex={h7_ex[0]}")
    print(f"  At t=2037..2047: jt6={h7_jt6[2037+half:].tolist()}")
    print(f"  At t=1184 (x=3): jt6={h7_jt6[1184+half]} ex={h7_ex[1184+half]} | at t=-787 (x=15): jt6={h7_jt6[-787+half]} ex={h7_ex[-787+half]}")
    # WAIT A SECOND!! Check `h7_jt6` vs `h7_ex` on ALL 3.13M `T = P >> 7`!!
    target, tol = ps.load_ref()
    x = np.arange(1, ps.MAX_X + 1, dtype=np.int64)
    off = ps.offset(x)
    k, n, q, d, delta = ps.norm_root_m7(x)
    code_k = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    D, _ = pd.div1_lin_tuned(q, delta, 18, 5, "dm1", "1ms")
    P_raw17, _ = pd.div2_lin_tuned(q, D, 19, 18, 1, "mux", "1ms", 17)
    P = P_raw17 ^ code_k
    T7 = P >> 7
    print(f"  Actual T7 range on 3.13M: [{T7.min()}, {T7.max()}]")
    print(f"  On 3.13M: max |h7_jt6[T7] - h7_ex[T7]| = {np.max(np.abs(h7_jt6[T7+half] - h7_ex[T7+half]))}")
    # Check why h7_jt6 got -2802M in compare_l6_vs_l7_q512.py!!
    for nm, hp in [("h7_ex", h7_ex), ("h7_jt6", h7_jt6)]:
        H = P + hp[T7 + half]
        U = (H << 1) | (T7 & 1)
        y0, _ = ps.skip_main(q, U); w0 = pairroute.observable(y0, k)
        y1, _ = ps.skip_main(q, U ^ 1); w1 = pairroute.observable(y1, k)
        e0 = ((w0.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
        e1 = ((w1.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
        med = int(np.median(e0))
        wb = np.where(np.abs(e1 - med) < np.abs(e0 - med), w1, w0)
        eb = np.where(np.abs(e1 - med) < np.abs(e0 - med), e1, e0)
        mr, ch, _ = ps.solve_lp_exact(wb, off, target, tol, 33)
        sl = tol - np.abs(eb - med)
        wi = int(np.argmin(sl))
        print(f"  {nm:10s}: R33={mr/1e6:+8.1f}M ({ch:5.1f}T) | raw worst x={x[wi]} T7={T7[wi]} H={H[wi]} hp={hp[T7[wi]+half]} ex={h7_ex[T7[wi]+half]}", flush=True)

    # ALSO TEST ALL S_eq curves on L = 7 (using exact S_eq formula from probe_exact_costs.py!)!
    S_eq = {}; pairs = {}
    for sv in range(3, 16):
        plist = [1 - (z(i) ^ z(sv - i)) for i in range(1, B + 1) if i < sv - i <= B]
        pairs[sv] = plist; S_eq[sv] = sum(plist) if plist else np.zeros_like(t)
    S_int = np.zeros_like(t)
    for sv in range(3, 12): S_int += S_eq[sv] << (11 - sv)
    q16_s13 = 48 * S_int + 24 * S_eq[12] + 12 * S_eq[13]
    q16_s14 = q16_s13 + 6 * S_eq[14]
    q16_s15 = q16_s14 + 3 * S_eq[15]
    q16_s15 -= int(q16_s15[half]); q16_s14 -= int(q16_s14[half]); q16_s13 -= int(q16_s13[half])
    sgn = 1 - 2 * s
    A = (tabs >> 10) & 1; Bb = (tabs >> 9) & 1; D_b = (tabs >> 8) & 1; E = (tabs >> 7) & 1; F = (tabs >> 6) & 1
    ab = A & Bb; u = A ^ Bb ^ ab; ud = u & D_b; ue = u & E; ad = A & D_b; abd = ab & D_b; w = ab ^ ad ^ abd
    m5_ex = np.minimum(17, np.rint(20.0 * (((top5 + 0.5) / 32.0)**3)).astype(np.int64))
    m5_7and = 3 * A + 6 * ab + ud + ue + ad + 2 * abd + (w & E) + (w & F)
    m5_4and = Bb + 3 * A + 5 * ab + 2 * ad + 2 * (A & E) + 3 * abd

    print("\n=== L = 7 CLEAN CURVES x D2_m16 (485 T) / D2_m17 (487 T) ===", flush=True)
    for mu2, fcost in [(17, 487.0), (16, 485.0)]:
        P_r, _ = pd.div2_lin_tuned(q, D, 19, 18, 1, "mux", "1ms", mu2)
        P_m = P_r ^ code_k; T_m = P_m >> 7
        for nm, q16, mv, b16 in [
            ("L7_s15+m5ex",   q16_s15, m5_ex,   4),
            ("L7_s14+m5ex",   q16_s14, m5_ex,   8),
            ("L7_s13+m5ex",   q16_s13, m5_ex,  16),
            ("L7_s15+m5_7",   q16_s15, m5_7and, 6),
            ("L7_s14+m5_7",   q16_s14, m5_7and, 8),
            ("L7_s15+m5_4",   q16_s15, m5_4and, 4),
            ("L7_s14+m5_4",   q16_s14, m5_4and, 8),
        ]:
            # Find best valid b16 around b16
            best = None
            for db in (-4, -2, 0, 2, 4, 6):
                hp = (q16 + sgn * mv * 8 + b16 + db) >> 4
                if int(hp.min()) < 0 or int(hp[2036 + half]) > 1528:
                    continue
                H = P_m + hp[T_m + half]
                if int(H.max()) > 262143 or int(np.sum((H ^ P_m) < 0)) > 0:
                    continue
                U = (H << 1) | (T_m & 1)
                y0, _ = ps.skip_main(q, U); w0 = pairroute.observable(y0, k)
                y1, _ = ps.skip_main(q, U ^ 1); w1 = pairroute.observable(y1, k)
                e0 = ((w0.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
                e1 = ((w1.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
                med = int(np.median(e0))
                wb = np.where(np.abs(e1 - med) < np.abs(e0 - med), w1, w0)
                mr, ch, _ = ps.solve_lp_exact(wb, off, target, tol, 33)
                if best is None or mr > best[0]:
                    best = (mr, ch, b16 + db)
                if mr > 55e6: break
            if best:
                print(f"  {nm:14s} [D2_m{mu2} {fcost:5.1f}T b={best[2]:+3d}]: R33={best[0]/1e6:+7.1f}M ({best[1]:5.1f}T) | F+Ph={fcost+best[1]:6.1f}T", flush=True)
            else:
                print(f"  {nm:14s} [D2_m{mu2}]: NO VALID b16", flush=True)

    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
