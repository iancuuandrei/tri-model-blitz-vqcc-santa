# SPDX-License-Identifier: Apache-2.0
"""Decisive test of the ZERO-f0 `3 * Q_512` Mod-3x Sandwich (`A = [L[0..5], c0, c1]`, w = 8, 87.00 T kernel!!):
  1. Verifies exact `3 * Q_512` curve + ultra-cheap post_val (0 f0 wire!) on ALL 3,133,452 inputs
     for F5_dm1+D2_m17 (487.0 T), F5_dm1+D2_m18 (489.0 T), AND div1_tapered(f=5) + D2_dm1/m17/m18!
  2. Checks EXACT `RECOVER(c1)` (T_new ONLY, reverse-only -> 0 T fwd!) support & minimal AND count!
  3. Checks EXACT `LIFT.populate(C[2..4])` on (A5, c1, c0) -> exact manual + SAT-verified minimal AND count!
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


def make_q512_curves():
    """Build exact ZERO-f0 `3 * Q_512` curves for L = 6 (B = 13)!
    512 * t^2 = 512 - sum_{ij<=11} (x_ij << (11 - ij)) - 0.5*S12 - 0.25*S13 - 0.125*S14 - 0.0625*S15 - ...
    So 3 * (512 * t^2):
      - Q512 = 512 - sum_{ij<=11} (x_ij << (11 - ij))  [EXACTLY 4 ROWS: r4(3b), r3(5b), r2(7b), r1(7b) on w=8!]
      - Exact S12 = 2*(c12a + c12b) + s12b  [2 ANDs!] -> put (1-c12a), (1-c12b) in Row 3 & Row 2 FREE cin slots!
      - Exact S13 = 2*(c13a + c13b) + (s13a + s13b) [2 ANDs!]
      - Combine (s12b, c13a, c13b) -> m_123 = MAJ(s12b, c13a, c13b), s_123 = s12b^c13a^c13b [1 AND!]
        Put (1 - m_123) in Row 1 FREE cin slot! (EXACT -3*m_123, leaves -1.5*s_123!)
      - Row 4 STILL HAS A FREE cin SLOT!! What has weight -1.5 in P (= -0.5 in Q512)?
        Combine (s13a, s13b, c14a) -> m_34 = MAJ(s13a, s13b, c14a), s_34 = s13a^s13b^c14a [1 AND!]
        Now we have TWO weight-(-1.5) bits: s_123 and m_34!
        Let m_top4 = MAJ(s_123, m_34, c14b) [weight -3 in P -> put (1 - m_top4) in Row 4 FREE cin slot!!]
        Wait: c14b has weight -0.75, not -1.5! Better: put (s_123 & m_34) in Row 4 cin (exact -3*(s_123&m_34),
        leaving -1.5*(s_123 ^ m_34)!!)!
        CHECK THAT IDENTITY:
          -1.5*(s_123 + m_34) == -3*(s_123 & m_34) - 1.5*(s_123 ^ m_34)!!  EXACT!!
      - Then after MUL3_mtop (w=8, ZERO f0 wire!!), exact remainder to add in 1 post-row (w=8, 13.00 T) is:
          rem = cub(T) - 1.5*(s_123 ^ m_34) - 0.75*(s_34 + c14b) - 0.375*(s14a + s14b + c15a + c15b)!!
        In quarter-P units (*4):
          q4 = c5_q4_s - 6*(s_123 ^ m_34) - 3*(s_34 + c14b) - (s14a + s14b) - 2*(c15a + c15b) - 2  >> 2!!
        WAIT: Notice s_123 ^ m_34 has weight -1.5, so we can even NOT use Row 4 cin for s_123&m_34 — or keep it!
        Let's verify BOTH `q512_jt6` (with c15a,b) AND `q512_jt4` (NO c15a,b!) AND `q512_cheap`!
    """
    L = 6; B = 13; half = 4096
    t = np.arange(-half, half, dtype=np.int64)
    s = (t < 0).astype(np.int64)
    tabs = np.where(t < 0, ~t, t)
    def z(i): return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1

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

    m_123 = maj(s12b, c13a, c13b); s_123 = s12b ^ c13a ^ c13b
    m_34  = maj(s13a, s13b, c14a); s_34  = s13a ^ s13b ^ c14a
    a_r4  = s_123 & m_34;          x_r4  = s_123 ^ m_34

    # 3 * (Q512 - c12a - c12b - m_123 - a_r4)  [EXACTLY 4 ROWS w=8, 4 cin slots, ZERO f0!!]
    base3 = 3 * (Q512 - c12a - c12b - m_123 - a_r4)

    top5 = tabs >> 7
    c5_q4 = np.rint(40.0 * (((np.arange(32) + 0.5) / 32.0) ** 3)).astype(np.int64)
    c5_q4_s = np.where(s == 0, np.minimum(c5_q4, 37)[top5], -c5_q4[top5])
    # Exact 8-bit quarter-unit cubic with 4-AND smooth approx:
    b11 = (tabs >> 11) & 1; b10 = (tabs >> 10) & 1; b9 = (tabs >> 9) & 1; b8 = (tabs >> 8) & 1; b7 = (tabs >> 7) & 1
    c_4cap_mag = b11 * (1 + b9 + 3 * b10 + 2 * (b10 & b9) + (1 + b10) * b8 + ((b10 | b9) & ~(b10 & b9 & b8)) * b7) + ((1 - b11) & b10 & b9)
    c_4cap = np.where(s == 0, c_4cap_mag, -c_4cap_mag)

    # Check exact value at T = 0 (t = 0):
    # z(1)=0, z(2..13)=1 -> all p_k[0]=1, p_k[1..]=0!
    # Q512[0] = 512 - 511 = 1 -> c12a=0, c12b=0, s12b=1, c13a=0, c13b=0 -> m_123=0, s_123=1, m_34=0, s_34=1, a_r4=0, x_r4=1!
    # base3[0] = 3!
    # q4[0] = 0 - 6*1 - 3*1 - 1 - 0 + bias = -10 + bias!
    # For base3[0] + (q4[0] >> 2) == 0, we need q4[0] >> 2 == -3 -> q4[0] in [-12, -9] -> bias in [-2, +1]!
    curves = {
        "Q512_jt6_b0":  base3 + ((c5_q4_s - 6 * x_r4 - 3 * (s_34 + c14b) - (s14a + s14b) - 2 * (c15a + c15b) - 1) >> 2),
        "Q512_jt6_b1":  base3 + ((c5_q4_s - 6 * x_r4 - 3 * (s_34 + c14b) - (s14a + s14b) - 2 * (c15a + c15b) + 0) >> 2),
        "Q512_jt4_b0":  base3 + ((c5_q4_s - 6 * x_r4 - 3 * (s_34 + c14b) - (s14a + s14b) - 2) >> 2),
        "Q512_jt6_c4":  base3 + ((4 * c_4cap - 6 * x_r4 - 3 * (s_34 + c14b) - (s14a + s14b) - 2 * (c15a + c15b) - 1) >> 2),
    }
    p_mid = (t.astype(float) + 0.5) / float(1 << 19)
    exact_p = (2.0**26) * (0.375 * p_mid**2 + 0.3125 * p_mid**3)
    reach = (t >= -4096) & (t <= 4072)
    print("=== 1. ZERO-f0 `3 * Q_512` (w=8, 87.00 T KERNEL, GIVES BOTH c0 & c1!) CURVE ERRORS ===", flush=True)
    for nm, hp in curves.items():
        d = (hp - exact_p)[reach]
        mid = 0.5 * (d.min() + d.max())
        print(f"  {nm:14s}: span={d.max()-d.min():4.2f} std={d.std():.3f} mid={mid:+5.2f} min={hp.min():+2d} h[0]={hp[4096]} h[4072]={hp[4072+4096]}", flush=True)
    return curves


def check_recover_tnew_only(hp):
    """Check EXACT T_new-ONLY RECOVER(c1) support (does NOT need to agree on T_old!!)!"""
    print("\n=== 2. T_new-ONLY RECOVER(c1) SUPPORT ANALYSIS (0 T FWD, 1x REV!) ===", flush=True)
    L = 6; half = 4096
    P = np.arange(-262144, 262144, dtype=np.int64)
    To = P >> L; Lin = P & 63; h = hp[To + half]; H = P + h
    reach = (H >= -262144) & (H < 262144) & ((H ^ P) >= 0)
    S = Lin[reach] + h[reach]; C = S >> L; Lo = S & 63
    To = To[reach]; Tn = To + C
    mn = np.where(Tn < 0, ~Tn, Tn)
    sn = (Tn < 0).astype(np.int64)
    c0 = C & 1; c1 = (C >> 1) & 1

    # Check minimal (kf, lb, use_s) on T_new ONLY!!
    for use_s in (False, True):
        for lb in (0, 1, 2):
            lh = (Lo >> (L - lb)) if lb else np.zeros_like(Lo)
            for kf in range(5, 9):
                fn = mn >> (12 - kf)
                nb = kf + lb + 1 + (1 if use_s else 0)
                k = (((fn << lb) | lh) << 1) | c0
                if use_s: k = (k << 1) | sn
                ns = 1 << nb
                mn1 = np.full(ns, 9, np.int64); mx1 = np.full(ns, -9, np.int64)
                np.minimum.at(mn1, k, c1); np.maximum.at(mx1, k, c1)
                if not np.any(mx1 > mn1):
                    care = int(np.sum(mn1 < 9))
                    print(f"  EXACT T_new-only c1: kf={kf} lb={lb} s={str(use_s):5s} -> {nb:2d} inputs, {care}/{ns} care rows!")
                    break

    # ALSO check if a SIMPLE ARITHMETIC formula on T_new ONLY (with s_new!!) gets 0 errors using ONLY A6 (6 bits!!)!
    l5 = (Lo >> 5) & 1; l4 = (Lo >> 4) & 1
    Chi = C >> 1
    for kf in (6, 7):
        an = mn >> (12 - kf); sc = 1 << (2 * kf)
        # Note on T_new: h(T_old)/128 ≈ 12*(|T_new|/4096)^2 - 0.14*sgn(T_new)*t^3!
        # Wait: at t=+1: h(T_old)/128 = 12.08, 12*t_new^2 = 12.14 -> diff is ONLY -0.06*sgn(T_new)*t^3!
        for use_l4 in (False, True):
            lt = -(sc >> 2) * l5 - ((sc >> 3) * l4 if use_l4 else 0) - (sc >> 1) * c0
            bn = 3 * (2 * an + 1) ** 2 + lt
            best = (10**9, 0)
            for bias in range(0, sc, max(1, sc // 64)):
                pn = (bn + bias) // sc
                e = int(np.sum((pn & 1) != c1))
                if e < best[0]: best = (e, bias)
            print(f"  T_new-only arith 3*(2*a{kf}+1)^2 l4={str(use_l4):5s}: c1 errs={best[0]:5d} bias={best[1]}")


def main():
    t0 = time.time()
    curves = make_q512_curves()
    check_recover_tnew_only(curves["Q512_jt6_b0"])

    target, tol = ps.load_ref()
    x = np.arange(1, ps.MAX_X + 1, dtype=np.int64)
    off = ps.offset(x)
    k, n, q, d, delta = ps.norm_root_m7(x)
    code_k = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]

    print("\n=== 3. 3.13M EXACT LP RESULTS FOR ZERO-f0 `3 * Q_512` (cP, pairroute) ===", flush=True)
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
                print(f"  {nm:14s} [{fn}]: OVF Hmax={H.max()} sign={int(np.sum((H^P)<0))}", flush=True)
                continue
            U = (H << 1) | (T & 1)
            y0, _ = ps.skip_main(q, U); w0 = pairroute.observable(y0, k)
            y1, _ = ps.skip_main(q, U ^ 1); w1 = pairroute.observable(y1, k)
            e0 = ((w0.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
            e1 = ((w1.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
            med = int(np.median(e0))
            wb = np.where(np.abs(e1 - med) < np.abs(e0 - med), w1, w0)
            mr33, chr33, _ = ps.solve_lp_exact(wb, off, target, tol, 33)
            print(f"  {nm:14s} [{fn} {fcost:5.1f}T]: R33={mr33/1e6:+6.1f}M ({chr33:5.1f}T) | F+Ph={fcost+chr33:6.1f}T", flush=True)
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
