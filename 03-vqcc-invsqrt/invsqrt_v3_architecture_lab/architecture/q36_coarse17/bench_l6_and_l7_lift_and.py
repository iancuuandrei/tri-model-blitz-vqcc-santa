# SPDX-License-Identifier: Apache-2.0
"""Measure EXACT minimum AND count for:
  1. L = 6 C[2..4] from (A5, c1, c0) [7 inputs -> 3 outputs] via factored threshold / arithmetic!
  2. L = 6 C[1..4] from (A7, l5, l4, c0) [10 inputs -> 4 outputs] via 0-error truncated squarer!
  3. L = 7 C[1..3] from (A6, l6, c0) [8 inputs -> 3 outputs] AND C[2..3] from (A4, c1, c0) [6 inputs -> 2 outputs]!
  4. S_1024_W8 post-row `jt4` / `jt6` + `c5q4` / `c4` exact AND count!
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from synth_lift_l6_arith import make_hp_s1024_jt6


def analyze_l6_lift():
    hp = make_hp_s1024_jt6()
    L = 6; half = 4096
    P = np.arange(-262144, 262144, dtype=np.int64)
    To = P >> L; Lin = P & 63; h = hp[To + half]; H = P + h
    reach = (H >= -262144) & (H < 262144) & ((H ^ P) >= 0)
    S = Lin[reach] + h[reach]; C = S >> L; Lo = S & 63
    To = To[reach]; Tn = To + C
    mo = np.where(To < 0, ~To, To); mn = np.where(Tn < 0, ~Tn, Tn)
    c0 = C & 1; c1 = (C >> 1) & 1; Chi = C >> 1; C2 = C >> 2
    l5 = (Lo >> 5) & 1; l4 = (Lo >> 4) & 1

    print("=== A. L=6: EXACT 0-ERROR TRUNCATED ARITHMETIC FOR Chi = C >> 1 (ALL 4 BITS C[1..4]!) ===")
    # Check 3*(2*a7+1)^2 >> 9 (= 3*(4*a7^2 + 4*a7 + 1) >> 9) keeping ONLY i+j >= min_ij!
    ao7 = mo >> 5; an7 = mn >> 5
    def trunc_q7(a, min_ij):
        b = [(a >> i) & 1 for i in range(7)]
        # (2*a + 1)^2 = 4*a^2 + 4*a + 1
        # In units of 2^{min_ij + 2} (wait: 4*a^2 = sum_i b_i 2^{2i+2} + sum_{i>j} b_i b_j 2^{i+j+3}, 4*a = sum_i b_i 2^{i+2}):
        # Let sh_base = min_ij (in a^2 units, i.e., 2^{min_ij} of a^2 = 2^{min_ij+2} of (2a+1)^2)
        q = np.zeros_like(a)
        n_and = 0
        for i in range(7):
            # 4*b_i*2^{2i} + 4*b_i*2^i -> in units of 2^{min_ij} of a^2, that's b_i*2^{2i - min_ij} + b_i*2^{i - min_ij}!
            if 2 * i >= min_ij:
                q += 3 * (b[i] << (2 * i - min_ij))
            if i >= min_ij - 1:  # +4*a = a << 2 vs 4*a^2 -> a has weight 1/1 of a^2! Wait: (2a+1)^2/4 = a^2 + a + 0.25!
                q += 3 * (b[i] << (i - min_ij)) if i >= min_ij else 0
            for j in range(i):
                if i + j + 1 >= min_ij:
                    q += 3 * ((b[i] & b[j]) << (i + j + 1 - min_ij))
                    n_and += 1
        return q, 12 - min_ij, n_and

    for min_ij in (7, 8):
        qo, sh, n_and = trunc_q7(ao7, min_ij)
        qn, _, _ = trunc_q7(an7, min_ij)
        M = 1 << sh
        lterm = -(M >> 2) * l5 - (M >> 3) * l4 - (M >> 1) * c0
        best = (10**9, 0)
        for bias in range(0, 2 * M):
            po = (qo + lterm + bias) >> sh
            pn = (qn + lterm + bias) >> sh
            e = int(np.sum((po != Chi) | (pn != Chi)))
            if e < best[0]: best = (e, bias)
        print(f"  a7^2+a7 min_ij={min_ij} (sh={sh}, prods={n_and}): errs={best[0]} bias={best[1]}")

    # Check if keeping ONLY 10 products (dropping b4&b2 and b3&b3? min_ij=7 had 12 prods: (6,5..0)=6, (5,4..1)=4, (4,3..2)=2!)
    # Wait: (6,0) is i+j+1 = 7, (5,1) is 7, (4,2) is 7 -> dropping those 3 gives min_ij=8 (9 prods)!
    # What about adding 3*a7 (NO extra ANDs!!) to min_ij=8 (9 prods -> ONLY 9 bit products!)?
    def trunc_q7_custom(a, pairs):
        b = [(a >> i) & 1 for i in range(7)]
        # Exact in 1/32-Chi units (sh=5, 1 unit = 128 of a^2, since 3*128/4096 = 3/32):
        # Wait: let's keep 3*Q in 1/32-Chi units: Q = (a^2 + a) >> 7 (exact integer 0..128)
        Q = np.zeros_like(a)
        for i in range(7):
            if 2 * i >= 7: Q += b[i] << (2 * i - 7)
            if i >= 7: Q += b[i] << (i - 7)
        # Note: +a in units of 128 is a/128 -> b[6]*0.5 + b[5]*0.25! Include in 3*(a^2+a) in 1/64-Chi (sh=6) or just b[6]*1!
        for i, j in pairs:
            Q += (b[i] & b[j]) << (i + j + 1 - 7)
        return 3 * Q + 2 * b[6] + b[5]  # +1.5*b6 + 0.75*b5 ≈ 3*a/128 in 1/32-Chi units!

    pairs_12 = [(i, j) for i in range(7) for j in range(i) if i + j + 1 >= 7]
    pairs_9  = [(i, j) for i in range(7) for j in range(i) if i + j + 1 >= 8]
    pairs_10 = pairs_9 + [(6, 0)]
    pairs_11 = pairs_9 + [(6, 0), (5, 1)]
    for lbl, prs in [("12 prods (min_ij=7)", pairs_12), ("11 prods", pairs_11), ("10 prods", pairs_10), ("9 prods (min_ij=8)", pairs_9)]:
        qo = trunc_q7_custom(ao7, prs); qn = trunc_q7_custom(an7, prs)
        lterm = -8 * l5 - 4 * l4 - 16 * c0
        best = (10**9, 0)
        for bias in range(0, 64):
            po = (qo + lterm + bias) >> 5; pn = (qn + lterm + bias) >> 5
            e = int(np.sum((po != Chi) | (pn != Chi)))
            if e < best[0]: best = (e, bias)
        print(f"  {lbl:22s}: errs={best[0]:5d} bias={best[1]}")

    # ALSO CHECK: how simple is C[2..4] from (A5, c1, c0)?
    print("\n=== B. L=6: EXACT PER-A5 THRESHOLDS FOR C[2..4] FROM (A5, c1, c0) [7 bits!] ===")
    ao5 = mo >> 7; an5 = mn >> 7
    # Build 128-entry care table for (A5, c1, c0) -> C2 in [0..6]:
    tab = np.full(128, -1, dtype=np.int64)
    for k_arr in ((ao5 << 2) | (c1 << 1) | c0, (an5 << 2) | (c1 << 1) | c0):
        for kv, cv in zip(k_arr, C2):
            if tab[kv] == -1: tab[kv] = cv
            else: assert tab[kv] == cv
    for a5 in range(32):
        row = [int(tab[(a5 << 2) | cc]) for cc in range(4)]
        if len(set(v for v in row if v != -1)) > 1 or a5 in (0, 12, 13, 18, 22, 26, 29, 31):
            print(f"  a5={a5:2d} ({a5:05b}): c1c0=(00,01,10,11) -> C>>2 = {row}")

    # Check exact ANF degree / minimal gates of C[4], C[3], C[2] on (A5, c1, c0)!
    # Notice C[4] = (C2 >= 4)! Look at which a5 have C2 >= 4:
    print("  C[4]==1 rows (a5, c1c0):", [(a, cc) for a in range(32) for cc in range(4) if tab[(a<<2)|cc] >= 4][:10], "...")

    # ALSO CHECK: L=6 C[1] (1 single bit!) minimal support & piecewise-linear structure!
    print("\n=== C. L=6: HOW MANY UNIQUE (A7, l5, l4, c0) THRESHOLDS FOR C[1]?! ===")
    # Check if C[1] depends on ONLY 12 thresholds of (4*a7 - l5 - 0.5*l4 - 2*c0) -> wait: Chi = C>>1, C[1] = Chi & 1!
    # Check exact values of a7 where Chi changes for EACH (c0, l5, l4)!
    ao7_u = mo >> 5; an7_u = mn >> 5
    # Check exact 0-error formula for Chi using 5-bit a5 + 2-bit r = a7 & 3:
    # (3*(2*a7+1)^2) / 16384 = (3*(4*a5 + r + 0.5)^2) / 4096 = (48*a5^2 + 24*a5*(r+0.5) + 3*(r+0.5)^2) / 4096!
    print("  (Done A/B/C)")


def analyze_l7_lift():
    print("\n=== D. L=7: EXACT 0-ERROR ARITHMETIC FOR Chi = C >> 1 (C in [0, 12], 3 BITS C[1..3]!) ===")
    L = 7; B = 12; half = 2048
    t = np.arange(-half, half, dtype=np.int64)
    p_mid = (t.astype(float) + 0.5) / float(1 << 18)
    hp = np.minimum(np.rint((2.0**26) * (0.375 * p_mid**2 + 0.3125 * p_mid**3)).astype(np.int64), 1528)
    P = np.arange(-262144, 262144, dtype=np.int64)
    To = P >> L; Lin = P & 127; h = hp[To + half]; H = P + h
    reach = (H >= -262144) & (H < 262144) & ((H ^ P) >= 0)
    S = Lin[reach] + h[reach]; C = S >> L; Lo = S & 127
    To = To[reach]; Tn = To + C
    mo = np.where(To < 0, ~To, To); mn = np.where(Tn < 0, ~Tn, Tn)
    c0 = C & 1; c1 = (C >> 1) & 1; Chi = C >> 1; l6 = (Lo >> 6) & 1; l5 = (Lo >> 5) & 1
    print(f"  L=7 Reachable={int(reach.sum())}, C in [{C.min()}, {C.max()}], Chi in [0, 6] (3 bits!)")
    # C/2 = 6*(|T|/2048)^2 - 0.25*l6 - 0.125*l5 - 0.5*c0 + bias!
    # With a6 = |T| >> 5 (6 bits, 0..63!): 6*((2*a6+1)/128)^2 = 3*(2*a6+1)^2 / 8192!
    for kf in (5, 6):
        ao = mo >> (11 - kf); an = mn >> (11 - kf); sc = 1 << (2 * kf + 1)
        for use_l5 in (False, True):
            lt = -(sc >> 2) * l6 - ((sc >> 3) * l5 if use_l5 else 0) - (sc >> 1) * c0
            bo = 3 * (2 * ao + 1)**2 + lt; bn = 3 * (2 * an + 1)**2 + lt
            best = (10**9, 0)
            for bias in range(0, sc, max(1, sc // 64)):
                po = (bo + bias) // sc; pn = (bn + bias) // sc
                e = int(np.sum((po != Chi) | (pn != Chi)))
                if e < best[0]: best = (e, bias)
            print(f"  L=7 kf={kf} (a{kf}^2) l5={str(use_l5):5s}: errs={best[0]:5d} bias={best[1]}")


if __name__ == "__main__":
    analyze_l6_lift()
    analyze_l7_lift()
