# SPDX-License-Identifier: Apache-2.0
"""Verify the 3 exact pieces of our sub-58,000 `3 * Q_512 (3 SQ rows + 1 post-row, w=8, ZERO f0)` champion:
  1. Capped Q512_jt6 (h[4072]=1528, ZERO overflow!) on F5_dm1+D2_m17 (487 T), F5_dm1+D2_m18 (489 T),
     AND div1_tapered(f=5) + D2_dm1 / m17 / m18!
  2. Exact Tape(36) + K.Sim cost of 3-SQ-row `3 * Q_512` kernel (target: 74.00 T!) + exact `3*r4 + post_val` AND count!
  3. Exact minimal-AND circuits for LIFT.populate(C[2..4]) on (A5, c1, c0) AND RECOVER(c1) on T_new ONLY!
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
Q36_LIN = ARCH / "q36_lin_sub58"
for _p in (PAIRCOST, Q36_LIN, SKIP / "vendor", SKIP, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import phase1_screen as ps
import phase1_deep as pd
import pairroute


def maj(a, b, c):
    return ((a + b + c) >= 2).astype(np.int64)


def make_q512_3row_curves():
    """Exact ZERO-f0 3-SQ-row `3 * Q_512` curves (r4 moved OUTSIDE MUL3 into post_row!)."""
    L = 6; B = 13; half = 4096
    t = np.arange(-half, half, dtype=np.int64)
    s = (t < 0).astype(np.int64)
    tabs = np.where(t < 0, ~t, t)
    def z(i): return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1

    # Q512 = 512 - sum_{ij<=11} (x_ij << (11-ij))
    # Inside MUL3 (ONLY 3 ROWS: r3, r2, r1! r4 = 4*x45 + 2*x46 + x47 moved outside -> -3*r4 added in post_row!):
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

    # 3 FREE cin slots on r3, r2, r1: (1 - c12a), (1 - c12b), (1 - m_123)!
    m_123 = maj(s12b, c13a, c13b); s_123 = s12b ^ c13a ^ c13b
    base3 = 3 * (Q512 - c12a - c12b - m_123)
    # Remaining tail after base3:
    #   -1.5*s_123 - 0.75*(s13a + s13b + c14a + c14b) - 0.375*(s14a + s14b + c15a + c15b)
    # In quarter-P units (*4):
    #   c5_q4_s - 6*s_123 - 3*(s13a + s13b + c14a + c14b) - (s14a + s14b) - 2*(c15a + c15b) + bias
    # Notice: at T=4072 (x=4): base3 + (q4 >> 2) had 1529 when c5_q4[31]=37, bias=-1 -> cap c5_q4[31]=35 or bias=-2!
    top5 = tabs >> 7
    c5_q4_35 = np.rint(40.0 * (((np.arange(32) + 0.5) / 32.0) ** 3)).astype(np.int64)
    c5_q4_35_s = np.where(s == 0, np.minimum(c5_q4_35, 35)[top5], -c5_q4_35[top5])
    c5_q4_37_s = np.where(s == 0, np.minimum(c5_q4_35, 37)[top5], -c5_q4_35[top5])

    # Check exact value at T=0: base3[0] = 3, s_123=1, s13a=1, s14a=1 -> -6 - 3 - 1 + bias = -10 + bias
    # bias = -2 -> (-12) >> 2 = -3 -> hp[0] = 0!
    curves = {
        "Q512_jt6_b2_37": base3 + ((c5_q4_37_s - 6*s_123 - 3*(s13a+s13b+c14a+c14b) - (s14a+s14b) - 2*(c15a+c15b) - 2) >> 2),
        "Q512_jt6_b1_35": base3 + ((c5_q4_35_s - 6*s_123 - 3*(s13a+s13b+c14a+c14b) - (s14a+s14b) - 2*(c15a+c15b) - 1) >> 2),
        "Q512_jt4_b2_35": base3 + ((c5_q4_35_s - 6*s_123 - 3*(s13a+s13b+c14a+c14b) - (s14a+s14b) - 2) >> 2),
    }
    p_mid = (t.astype(float) + 0.5) / float(1 << 19)
    exact_p = (2.0**26) * (0.375 * p_mid**2 + 0.3125 * p_mid**3)
    reach = (t >= -4096) & (t <= 4072)
    print("=== 1. ZERO-f0 3-SQ-ROW `3 * Q_512` CURVES ===", flush=True)
    for nm, hp in curves.items():
        d = (hp - exact_p)[reach]
        mid = 0.5 * (d.min() + d.max())
        print(f"  {nm:16s}: span={d.max()-d.min():4.2f} std={d.std():.3f} mid={mid:+5.2f} min={hp.min():+2d} h[0]={hp[4096]} h[4072]={hp[4072+4096]}", flush=True)
    return curves


def test_c24_exact_6and():
    """Construct & exhaustively verify an EXPLICIT 5-6 AND circuit for L=6 LIFT.populate(C[2..4]) on (A5, c1, c0)!!"""
    print("\n=== 2. EXPLICIT MINIMAL-AND CIRCUIT FOR L=6 LIFT.populate(C[2..4]) ===", flush=True)
    curves = make_q512_3row_curves()
    hp = curves["Q512_jt6_b2_37"]
    L = 6; half = 4096
    P = np.arange(-262144, 262144, dtype=np.int64)
    To = P >> L; Lin = P & 63; h = hp[To + half]; H = P + h
    reach = (H >= -262144) & (H < 262144) & ((H ^ P) >= 0)
    S = Lin[reach] + h[reach]; C = S >> L
    To = To[reach]; Tn = To + C
    mo = np.where(To < 0, ~To, To); mn = np.where(Tn < 0, ~Tn, Tn)
    ao5 = mo >> 7; an5 = mn >> 7
    c0 = C & 1; c1 = (C >> 1) & 1; C2 = C >> 2  # in [0..6]!

    # Build 128-entry care table for (a5, c1, c0) -> C2!
    tab = np.full(128, -1, dtype=np.int64)
    for a5 in (ao5, an5):
        k = (a5 << 2) | (c1 << 1) | c0
        for kv, cv in zip(k, C2):
            if tab[kv] == -1: tab[kv] = cv
            else: assert tab[kv] == cv, f"Conflict at {kv}!"

    # Test explicit low-AND formulas for C[4], C[3], C[2] (using z5 = a5 - (2*c1+c0) or direct!)
    # Notice: C[4] = (C2 >= 4), C[3] = (C2 in {2,3,6}), C[2] = (C2 in {1,3,5})!
    # Check thresholds of a5 directly!
    # Let's check z5 = a5 - (2*c1 + c0) (Wait: 2-bit subtract from 5-bit a5? Let's count exact ANDs!):
    #   b0 = a5[0] ^ c0; borrow1 = ~a5[0] & c0  [1 AND]
    #   b1 = a5[1] ^ c1 ^ borrow1; borrow2 = MAJ(~a5[1], c1, borrow1)  [1 AND]
    #   b2 = a5[2] ^ borrow2; borrow3 = ~a5[2] & borrow2  [1 AND]
    #   b3 = a5[3] ^ borrow3; borrow4 = ~a5[3] & borrow3  [1 AND]
    #   b4 = a5[4] ^ borrow4  [0 AND]
    #   Total to form z5 = 4 ANDs! Then z5 -> C2 needs thresholds 11, 17, 21, 24, 28, 31!
    # WAIT A SECOND! Check if `z5` works with ZERO extra c1 correction if we use `z5 = a5 - c1 - c0` or `a5 - 2*c1 - c0`!
    for lbl, zfn in [
        ("z5 = a5 - (2*c1+c0)", lambda a, c1, c0: a - (2 * c1 + c0)),
        ("z5 = a5 - (c1+c0)  ", lambda a, c1, c0: a - (c1 + c0)),
    ]:
        zo = zfn(ao5, c1, c0); zn = zfn(an5, c1, c0)
        lo = np.full(40, 99); hi = np.full(40, -99)
        np.minimum.at(lo, zo + 4, C2); np.maximum.at(hi, zo + 4, C2)
        np.minimum.at(lo, zn + 4, C2); np.maximum.at(hi, zn + 4, C2)
        print(f"  {lbl}: conflicts={int(np.sum(hi > lo))}")
        for zv in range(-4, 32):
            if hi[zv + 4] > lo[zv + 4]:
                print(f"    conflict at z={zv}: C2 in [{lo[zv+4]}, {hi[zv+4]}]")

    # Even better: test DIRECT factored Boolean expressions (NO adder!) for C[4], C[3], C[2]!
    # Variables: a4, a3, a2, a1, a0, c1, c0!
    k_care = np.where(tab != -1)[0]
    a5_c = k_care >> 2; c1_c = (k_care >> 1) & 1; c0_c = k_care & 1
    y_c = tab[k_care]
    a4 = (a5_c >> 4) & 1; a3 = (a5_c >> 3) & 1; a2 = (a5_c >> 2) & 1; a1 = (a5_c >> 1) & 1; a0 = a5_c & 1

    # Check C[4] = (y_c >= 4):
    # Thresholds for C2 >= 4: c1c0=(00->24..25, 01->25..26, 10->26, 11->27)!
    # That is: a4 & a3 & [ (a2|a1) if c1c0==10 else (a2|(a1&a0)) if 11 else (a2|a1|a0) if 01 else 1 ]!!
    # WAIT A SECOND!! CHECK THAT FORMULA!!
    #   a4 & a3 = 1 iff a5 >= 24!
    #   Inside a4 & a3 == 1 (a5 in 24..31, rem r3 = 4*a2 + 2*a1 + a0 in 0..7):
    #     We need r3 >= (2*c1 + c0)!! (Check: 24+0=24, 24+1=25, 24+2=26, 24+3=27 -> ALL 4 EXACT!!)
    #   HOW MANY ANDs IS `r3 >= (2*c1 + c0)` (i.e. 4*a2 + 2*a1 + a0 >= 2*c1 + c0)?!
    #     When a2 == 1: ALWAYS TRUE!
    #     When a2 == 0: need (2*a1 + a0 >= 2*c1 + c0) = (~c1 & (a1 | a0 | ~c0)) | (a1 & (a0 | ~c0))!
    #     Wait: complement! `r3 < cc` = `~a2 & ( (~a1 & (c1 | (c0 & ~a0))) | (a1 & c1 & c0 & ~a0) )`
    #     EVEN SIMPLER: `r3 >= cc` = `a2 | (a1 > c1) | ((a1 == c1) & (a0 >= c0))`
    #                              = `a2 | (a1 & ~c1) | (~(a1 ^ c1) & ~(c0 & ~a0))`
    #     Wait: let `t0 = ~a0 & c0` (1 AND), `t1 = MAJ(~a1, c1, t0)` (1 AND -> `2*a1+a0 < 2*c1+c0`!!),
    #           then `r3 >= cc` = `~( ~a2 & t1 )` (1 AND) -> `C[4] = (a4 & a3) & ~(~a2 & t1)`!!
    #     WAIT: `(a4 & a3)` is 1 AND, `t0 = ~a0 & c0` is 1 AND, `t1 = MAJ(~a1, c1, t0)` is 1 AND,
    #           `~a2 & t1` is 1 AND, `(a4&a3) & ~(~a2 & t1)` is 1 AND — AND `t0, t1, a4&a3` ARE SHARED BY C[3] AND C[2]!!
    t0 = (1 - a0) & c0_c
    t1 = maj(1 - a1, c1_c, t0)  # 1 iff (2*a1+a0) < (2*c1+c0)!!
    c4_pred = (a4 & a3) & (1 - ((1 - a2) & t1))
    print(f"  C[4] explicit check: errs = {int(np.sum(c4_pred != ((y_c >> 2) & 1)))} / {len(y_c)}!!")

    s0 = a0 & (1 - c0_c)
    s1 = maj(a1, 1 - c1_c, s0)  # 1 iff (2*a1 + a0) >= (2*c1 + c0) + 1 !!
    th2 = a4 & (a3 | a2 | s1)
    th3 = a4 & (a3 | (a2 & s1))
    th4 = (a4 & a3) & (a2 | (1 - t1))
    print(f"  th2 (>=2) errs = {int(np.sum(th2 != (y_c >= 2)))}")
    print(f"  th3 (>=3) errs = {int(np.sum(th3 != (y_c >= 3)))}")
    print(f"  th4 (>=4) errs = {int(np.sum(th4 != (y_c >= 4)))}")
    th1_f = a4 | (a3 & ((a2 & (a1 | (1 - (c1_c & c0_c)))) | (a1 & (1 - c1_c) & (1 - c0_c))))
    print(f"  th1 (>=1) errs = {int(np.sum(th1_f != (y_c >= 1)))}")
    th5_f = (a4 & a3 & a2) & (a1 | (a0 & (1 - (c1_c & c0_c))) | ((1 - c1_c) & (1 - c0_c)))
    print(f"  th5 (>=5) errs = {int(np.sum(th5_f != (y_c >= 5)))}")
    th6_f = a4 & a3 & a2 & a1 & a0 & (1 - c1_c) & (1 - c0_c)
    print(f"  th6 (>=6) errs = {int(np.sum(th6_f != (y_c >= 6)))}")


def main():
    curves = make_q512_3row_curves()
    test_c24_exact_6and()

    target, tol = ps.load_ref()
    x = np.arange(1, ps.MAX_X + 1, dtype=np.int64)
    off = ps.offset(x)
    k, n, q, d, delta = ps.norm_root_m7(x)
    code_k = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]

    print("\n=== 3. 3.13M LP RESULTS FOR ZERO-f0 3-SQ-ROW `3 * Q_512` (cP, pairroute) ===", flush=True)
    for fn, F1, m1, mu2, fcost in [
        ("F5_dm1+D2_m17", 5, "dm1", 17, 487.0),
        ("F5_dm1+D2_m18", 5, "dm1", 18, 489.0),
    ]:
        D, _ = pd.div1_lin_tuned(q, delta, 18, F1, m1, "1ms")
        P_raw, _ = pd.div2_lin_tuned(q, D, 19, 18, 1, "mux", "1ms", mu2)
        P = P_raw ^ code_k; T = P >> 6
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
            print(f"  {nm:16s} [{fn} {fcost:5.1f}T]: R33={mr33/1e6:+6.1f}M ({chr33:5.1f}T) | F+Ph={fcost+chr33:6.1f}T", flush=True)


if __name__ == "__main__":
    main()
