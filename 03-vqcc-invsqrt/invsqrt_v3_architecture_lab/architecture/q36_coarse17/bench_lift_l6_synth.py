# SPDX-License-Identifier: Apache-2.0
"""Analyze exact per-bit support AND shared arithmetic circuit for L = 6 LIFT C[1..4] (0..24)!"""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np


def make_s1024_jt6():
    L = 6; B = 13; half = 4096
    t = np.arange(-half, half, dtype=np.int64)
    s = (t < 0).astype(np.int64)
    tabs = np.where(t < 0, ~t, t)
    def z(i): return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1
    def maj(a, b, c): return ((a + b + c) >= 2).astype(np.int64)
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
    Q_in = Q1024 - (c13a + c13b)
    base_p = (3 * Q_in) >> 1; f0 = Q_in & 1
    top5 = tabs >> 7
    c5_q4 = np.rint(40.0 * (((np.arange(32) + 0.5) / 32.0) ** 3)).astype(np.int64)
    c5_q4_s = np.where(s == 0, np.minimum(c5_q4, 37)[top5], -c5_q4[top5])
    jt6 = (c5_q4_s + 2 * f0 - 3 * (s13a + s13b + c14a + c14b) - (s14a + s14b) - 2 * (c15a + c15b) + 1) >> 2
    return base_p + jt6 - 1  # sh = -1 -> h[4072] = 1528


def main():
    hp = make_s1024_jt6()
    L = 6; B = 13; half = 4096
    P = np.arange(-262144, 262144, dtype=np.int64)
    T_o = P >> L; L_in = P & 63
    h = hp[T_o + half]
    H = P + h
    # Real reachable domain: H in [-262144, 262143] AND sign(H)==sign(P)!
    reach = (H >= -262144) & (H < 262144) & ((H ^ P) >= 0)
    S = L_in[reach] + h[reach]
    C = S >> L; L_out = S & 63
    To = T_o[reach]; Tn = To + C
    mo = np.where(To < 0, ~To, To); mn = np.where(Tn < 0, ~Tn, Tn)
    c0 = C & 1; c1 = (C >> 1) & 1

    print(f"Reachable P: {int(reach.sum())}/524288, C in [{C.min()}, {C.max()}]")

    # 1. Per-bit minimal support (kf, lb) for EACH bit b in {1, 2, 3, 4} (c0-only)!
    print("\n=== 1. PER-BIT MINIMAL SUPPORT (kf bits of |T|, lb top bits of L_out, + c0) ===")
    for b in (4, 3, 2, 1):
        yb = (C >> b) & 1
        found = []
        for lb in (0, 1, 2):
            lh = (L_out >> (L - lb)) if lb else np.zeros_like(L_out)
            for kf in range(3, 10):
                fo = mo >> (12 - kf); fn = mn >> (12 - kf)
                nb = kf + lb + 1
                ko = (((fo << lb) | lh) << 1) | c0
                kn = (((fn << lb) | lh) << 1) | c0
                ns = 1 << nb
                mn0 = np.full(ns, 9, np.int64); mx0 = np.full(ns, -9, np.int64)
                mn1 = np.full(ns, 9, np.int64); mx1 = np.full(ns, -9, np.int64)
                np.minimum.at(mn0, ko, yb); np.maximum.at(mx0, ko, yb)
                np.minimum.at(mn1, kn, yb); np.maximum.at(mx1, kn, yb)
                ok = (not np.any(mx0 > mn0)) and (not np.any(mx1 > mn1))
                if ok:
                    both = (mn0 < 9) & (mn1 < 9)
                    ok = not np.any(mn0[both] != mn1[both])
                if ok:
                    # Also check WITHOUT c0!
                    found.append((nb, kf, lb, True))
                    break
            # Check without c0 too!
            for kf in range(3, 10):
                fo = mo >> (12 - kf); fn = mn >> (12 - kf)
                nb = kf + lb
                ko = (fo << lb) | lh
                kn = (fn << lb) | lh
                ns = 1 << nb
                mn0 = np.full(ns, 9, np.int64); mx0 = np.full(ns, -9, np.int64)
                mn1 = np.full(ns, 9, np.int64); mx1 = np.full(ns, -9, np.int64)
                np.minimum.at(mn0, ko, yb); np.maximum.at(mx0, ko, yb)
                np.minimum.at(mn1, kn, yb); np.maximum.at(mx1, kn, yb)
                ok = (not np.any(mx0 > mn0)) and (not np.any(mx1 > mn1))
                if ok:
                    both = (mn0 < 9) & (mn1 < 9)
                    ok = not np.any(mn0[both] != mn1[both])
                if ok:
                    found.append((nb, kf, lb, False))
                    break
        print(f"  C[{b}]: {sorted(found)[:4]}")

    # 2. Test SHARED ARITHMETIC formula: C >> 1 == floor((3 * (2*a + 1)^2 + corr) / 16384) !!
    print("\n=== 2. SHARED ARITHMETIC SQUARER FORMULA FOR ALL 4 BITS C[1..4] AT ONCE! ===")
    l5 = (L_out >> 5) & 1; l4 = (L_out >> 4) & 1; l3 = (L_out >> 3) & 1
    Chi = C >> 1
    for kf in (6, 7, 8):
        ao = mo >> (12 - kf); an = mn >> (12 - kf)
        scale = 1 << (2 * kf)
        # 12 * ((a + 0.5) / 2^kf)^2 = 3 * (2*a + 1)^2 / scale
        # Target: Chi = floor(12*t^2 + (95.5 - L_out)/128 - 0.5*c0)
        # Multiply by scale: 3*(2*a+1)^2 + (scale >> 1) * (1 - c0 - 0.5*l5 - 0.25*l4 ...) + bias
        best_err = (10**9, None)
        for lb in (0, 1, 2):
            if lb == 0: lterm = np.zeros_like(l5)
            elif lb == 1: lterm = -(scale >> 1) * l5
            else: lterm = -(scale >> 1) * l5 - (scale >> 2) * l4
            # Wait: check sign of l5: L_out/128 = 0.5*l5 + 0.25*l4 + ... -> coeff is -0.5*l5 = -(scale>>1)*l5!
            # And -0.5*c0 = -(scale>>1)*c0!
            base_o = 3 * (2 * ao + 1) ** 2 + lterm - (scale >> 1) * c0
            base_n = 3 * (2 * an + 1) ** 2 + lterm - (scale >> 1) * c0
            for bias in range(0, scale, max(1, scale // 64)):
                po = (base_o + bias) // scale
                pn = (base_n + bias) // scale
                err = int(np.sum((po != Chi) | (pn != Chi)))
                if err < best_err[0]:
                    best_err = (err, (lb, bias))
        print(f"  kf={kf} (a^2 exact): min_errs={best_err[0]:6d} / {int(reach.sum())} at lb,bias={best_err[1]}")

    # 3. Also test TRUNCATED 6-bit / 7-bit squarer (only top products of a!)!
    print("\n=== 3. TRUNCATED ARITHMETIC SQUARER (3 * Q_trunc(a) + corr) ===")
    # With kf = 7 (a = a6..a0, 0..127), a^2 has 14 bits:
    # Let's see how few bit products of a[6..0] give 0 errors!
    for kf in (7, 8):
        ao = mo >> (12 - kf); an = mn >> (12 - kf)
        # Approximate (3 * a^2) >> (2*kf - 6) [in 1/64 units, i.e., 10-bit integer 0..768]
        #Wait: target is Chi in [0..12], and 1 unit of Chi = 1.0, so 1/8 unit = 0.125 (0..96 = 7 bits!)
        # 12 * (a / 2^kf)^2 * 8 = 96 * a^2 / 2^{2*kf} = (3 * a^2) >> (2*kf - 5)!
        # Let's check exact 1/8-unit (7-bit!) and 1/4-unit (6-bit!) arithmetic!
        for frac_bits in (2, 3, 4):
            sh = 2 * kf - 2 - frac_bits  # 3 * a^2 >> sh is in 1/2^frac_bits units of Chi!
            M = 1 << frac_bits
            # -0.5*c0 = -(M>>1)*c0, -0.5*l5 = -(M>>1)*l5, -0.25*l4 = -(M>>2)*l4
            for lb in (1, 2):
                lterm = -(M >> 1) * l5 - ((M >> 2) * l4 if lb == 2 else 0)
                bo = ((3 * (ao * ao)) >> sh) + lterm - (M >> 1) * c0
                bn = ((3 * (an * an)) >> sh) + lterm - (M >> 1) * c0
                best = (10**9, 0)
                for bias in range(-M, 2 * M):
                    po = (bo + bias) >> frac_bits
                    pn = (bn + bias) >> frac_bits
                    err = int(np.sum((po != Chi) | (pn != Chi)))
                    if err < best[0]:
                        best = (err, bias)
                print(f"  kf={kf} frac={frac_bits}b (1/{M} Chi, 7-bit) lb={lb}: errs={best[0]:5d} bias={best[1]}")

    # 4. Also check: what if we use c0 AND c1 (w=8 in FIVE? No, what if c1 is decoded from (A7, l5, c0) FIRST, then C[2..4] from (A5, c0, c1)!!)?!
    # OH!! WAIT A SECOND!! CHECK THAT!!
    # C[2..4] ONLY needs (A5, c0, c1) = 7 BITS TOTAL (A5 = ONLY 5 BITS OF |T|!!)!
    # And C[1] ONLY needs (A7, l5, l4, c0) OR (A8, l5, c0) — JUST 1 SINGLE BIT!!
    print("\n=== 4. TWO-STAGE DECODE: C[2..4] FROM (A5, c0, c1) (ONLY 7 BITS!) ===")
    for kf in (4, 5, 6):
        fo = mo >> (12 - kf); fn = mn >> (12 - kf)
        for b in (4, 3, 2):
            yb = (C >> b) & 1
            ko = (fo << 2) | (c1 << 1) | c0
            kn = (fn << 2) | (c1 << 1) | c0
            ns = 1 << (kf + 2)
            mn0 = np.full(ns, 9, np.int64); mx0 = np.full(ns, -9, np.int64)
            mn1 = np.full(ns, 9, np.int64); mx1 = np.full(ns, -9, np.int64)
            np.minimum.at(mn0, ko, yb); np.maximum.at(mx0, ko, yb)
            np.minimum.at(mn1, kn, yb); np.maximum.at(mx1, kn, yb)
            ok = (not np.any(mx0 > mn0)) and (not np.any(mx1 > mn1))
            if ok:
                both = (mn0 < 9) & (mn1 < 9)
                ok = not np.any(mn0[both] != mn1[both])
            print(f"  C[{b}] from (A{kf}, c1, c0) [{kf+2}b]: ok={ok}")


if __name__ == "__main__":
    main()
