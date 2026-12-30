# SPDX-License-Identifier: Apache-2.0
"""Find the MINIMUM-AND reversible arithmetic circuit for L = 6 LIFT C[1..4] (0 errors on ALL 522,758 reachable P)!
Tests:
  A. Direct truncated 3*(2*a7+1)^2 (7-bit a7 -> 4 bits C[1..4]) with exact bit-product pruning!
  B. 5-bit C[2..4] from (a5, c1, c0) -> exact bit-product pruning!
  C. Also check if 1-bit `s = (T < 0)` or `l3` drops `a7` to `a6` (6 bits -> EVEN FEWER ANDs!)!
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


def make_hp_s1024_jt6():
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
    jt6 = (c5_q4_s + 2 * f0 - 3 * (s13a + s13b + c14a + c14b) - (s14a + s14b) - 2 * (c15a + c15b) - 2) >> 2
    return base_p + jt6


def main():
    hp = make_hp_s1024_jt6()
    print(f"hp min={hp.min()}, max={hp.max()}, hp[4095]={hp[4095]}, hp[4096]={hp[4096]}, hp[4072+4096]={hp[4072+4096]}")
    L = 6; half = 4096
    P = np.arange(-262144, 262144, dtype=np.int64)
    To = P >> L; Lin = P & 63; h = hp[To + half]; H = P + h
    reach = (H >= -262144) & (H < 262144) & ((H ^ P) >= 0)
    S = Lin[reach] + h[reach]; C = S >> L; Lo = S & 63
    To = To[reach]; Tn = To + C
    mo = np.where(To < 0, ~To, To); mn = np.where(Tn < 0, ~Tn, Tn)
    c0 = C & 1; c1 = (C >> 1) & 1; Chi = C >> 1; C2 = C >> 2
    l5 = (Lo >> 5) & 1; l4 = (Lo >> 4) & 1; l3 = (Lo >> 3) & 1
    print(f"Reachable={int(reach.sum())}, C in [{C.min()}, {C.max()}]")

    # 1. Test ultra-compact bit-product squarer for Chi = C >> 1 (7-bit a7 -> 0..12)!
    # Notice: (2*a7 + 1)^2 = 4*a7^2 + 4*a7 + 1.
    # Let's work in 1/4-Chi units (6 bits: 0..48) and 1/8-Chi units (7 bits: 0..96)!
    # Target: Chi = floor((12*(a7/128)^2 + 12*a7/16384 + ... - 0.5*c0 - 0.25*l5 - 0.125*l4 + bias))
    # In 1/4-Chi units (multiply by 4):
    #   48*(a7/128)^2 = 3*a7^2 / 1024 = (3 * (a7^2 >> 8)) / 4? Wait: check exact a7^2 >> k!
    ao7 = mo >> 5; an7 = mn >> 5
    print("\n=== 1. TRUNCATED 3 * (a7^2) FOR ALL 4 BITS C[1..4] AT ONCE ===")
    # Write a7 = sum_{i=0}^6 b_i 2^i.
    # a7^2 = sum_i b_i 2^{2i} + sum_{i>j} b_i b_j 2^{i+j+1}.
    # Scale by 3 / 2^{12} = 3 / 4096 (so 1 unit of Chi = 4096, 1/8 unit = 512, 1/4 unit = 1024):
    # Weight of b_i*b_j in 1/4-Chi units (1024): 3 * 2^{i+j+1} / 1024 = 3 * 2^{i+j-9}!!
    # Let's check exact weights of ALL terms in 1/8-Chi units (3 * 2^{i+j-8}):
    #   i+j = 11 (6,5): 24  (b6&b5)
    #   i+j = 10 (6,4): 12  (b6&b4)
    #   i+j =  9 (6,3),(5,4): 6
    #   i+j =  8 (6,2),(5,3): 3
    #   i+j =  7 (6,1),(5,2),(4,3): 1.5
    #   Singletons b_i^2 (weight 3 * 2^{2i-9} in 1/8-Chi units):
    #     b6: 24, b5: 6, b4: 1.5!
    #   Linear cross-term 12*a7/16384 * 8 = 6*a7/1024 -> tiny (< 0.75 in 1/8-Chi)!
    # TEST KEEPING ONLY TERMS WITH i+j >= thresh (AND count the exact ANDs!)!
    def eval_trunc_sq(a, min_ij, unit_bits=3):
        # unit_bits=3 -> 1/8 Chi (scale = 1/512 of 3*a^2), unit_bits=2 -> 1/4 Chi (scale = 1/1024 of 3*a^2)
        b = [(a >> i) & 1 for i in range(7)]
        # Compute in exact 1/16-Chi units (scale 1/256 of 3*(2*a+1)^2? Let's do exact integer sum!)
        # 3 * a^2 / 2^{12 - unit_bits} = (3 * a^2) >> (12 - unit_bits)
        # Keep only i>j with i+j >= min_ij (and singletons 2i >= min_ij):
        q = np.zeros_like(a)
        n_prods = 0
        for i in range(7):
            if 2 * i >= min_ij:
                q += 3 * (b[i] << (2 * i - min_ij))
            for j in range(i):
                if i + j + 1 >= min_ij:
                    q += 3 * ((b[i] & b[j]) << (i + j + 1 - min_ij))
                    n_prods += 1
        # Now q is in units of 2^{min_ij} / 4096 of Chi!
        # Let sh = 12 - min_ij (so Chi_approx = q >> sh):
        return q, 12 - min_ij, n_prods

    for min_ij in (7, 8, 9, 10):
        qo, sh, np7 = eval_trunc_sq(ao7, min_ij)
        qn, _, _ = eval_trunc_sq(an7, min_ij)
        M = 1 << sh  # 1 Chi unit = M ticks!
        for use_l4 in (True, False):
            lterm = -(M >> 2) * l5 - ((M >> 3) * l4 if use_l4 else 0) - (M >> 1) * c0
            best = (10**9, 0)
            for bias in range(0, 2 * M, max(1, M // 16)):
                po = (qo + lterm + bias) >> sh
                pn = (qn + lterm + bias) >> sh
                e = int(np.sum((po != Chi) | (pn != Chi)))
                if e < best[0]: best = (e, bias)
            print(f"  min_ij={min_ij:2d} (sh={sh}, 1Chi={M:2d}, prods={np7:2d}) l4={str(use_l4):5s}: errs={best[0]:5d} bias={best[1]}")

    # 2. ALSO TEST: factor b6*(...) + b5*(...) + b4*b3 -> HOW MANY ANDs IN A 6-BIT ADDER?!
    # Wait: look at min_ij = 8 (sh = 4, 1 Chi = 16 ticks, 7-bit register 0..192 -> divide by 3 first? NO, multiply by 3 via 2 adds!!):
    #   a7^2_trunc = b6*(16 + 16*b5 + 8*b4 + 4*b3 + 2*b2 + b1) + b5*(4 + 4*b4 + 2*b3 + b2) + b4*(1 + b3)!!
    #   OH!! MY!! GOD!! STOP AND READ THAT LINE!!
    #   Let Q = a7^2 >> 7 (ONLY 7 BITS: 0..127!!):
    #     - Term 1 (ctrl b6, 5 bits!): 16 + 16*b5 + 8*b4 + 4*b3 + 2*b2 + b1   [5 bits! Controlled by b6!]
    #     - Term 2 (ctrl b5, 3 bits!): 4 + 4*b4 + 2*b3 + b2                    [3 bits! Controlled by b5!]
    #     - Term 3 (1 bit!): b4 & b3 (+ b4)!                                   [1 AND!!]
    #   WAIT A SECOND!! Even better:
    #     3 * Q = (Q << 1) + Q!!
    #     Let's test `Q = b6*(16 + 16*b5 + 8*b4 + 4*b3 + 2*b2 + b1) + b5*(4 + 4*b4 + 2*b3 + b2) + b4*(1 + b3)`!
    print("\n=== 2. ULTRA-TINY FACTORED Q (3*Q + corr >> 5) FOR ALL 4 BITS C[1..4]! ===")
    def eval_Q(a, drop_b1=False, drop_b2=False):
        b = [(a >> i) & 1 for i in range(7)]
        t1 = b[6] * (16 + 16*b[5] + 8*b[4] + 4*b[3] + (0 if drop_b2 else 2*b[2]) + (0 if drop_b1 else b[1]))
        t2 = b[5] * (4 + 4*b[4] + 2*b[3] + (0 if drop_b2 else b[2]))
        t3 = b[4] * (1 + b[3])
        return t1 + t2 + t3

    for db1, db2 in [(False, False), (True, False), (True, True)]:
        Qo = eval_Q(ao7, db1, db2); Qn = eval_Q(an7, db1, db2)
        # 3*Q is in 1/32-Chi units (sh = 5, M = 32)!
        for use_l4 in (True, False):
            lterm = -8 * l5 - (4 * l4 if use_l4 else 0) - 16 * c0
            best = (10**9, 0)
            for bias in range(0, 64):
                po = (3 * Qo + lterm + bias) >> 5
                pn = (3 * Qn + lterm + bias) >> 5
                e = int(np.sum((po != Chi) | (pn != Chi)))
                if e < best[0]: best = (e, bias)
            print(f"  drop_b1={str(db1):5s} drop_b2={str(db2):5s} l4={str(use_l4):5s}: errs={best[0]:5d} bias={best[1]}")

    # 3. CHECK Q WITH 1/16-Chi (sh = 4, M = 16 -> ONLY 6 BITS!!):
    #   If drop_b1=True: Q is EVEN?! No, b5*b2 and b4*(1+b3) are odd.
    #   Check Q2 = (Q >> 1) (ONLY 6 BITS, 0..63!!) -> 3*Q2 >> 4!
    print("\n=== 3. EVEN SMALLER: 6-BIT Q2 = b6*(8+8*b5+4*b4+2*b3+b2) + b5*(2+2*b4+b3) + (b4&b3) ===")
    def eval_Q2(a):
        b = [(a >> i) & 1 for i in range(7)]
        return b[6] * (8 + 8*b[5] + 4*b[4] + 2*b[3] + b[2]) + b[5] * (2 + 2*b[4] + b[3]) + (b[4] & b[3])
    # Wait: notice b[6]..b[2] ONLY USES TOP 5 BITS OF a7 (= a5 = |T| >> 7!!)!
    #Wait: check if a6 (6 bits: b6..b1) with b5*b2 works!
    for label, fn in [
        ("Q2_5b (ONLY a5!!)", lambda a: eval_Q2(a)),
        ("Q2_6b (+b6*b1/2+b5*b2/2)", lambda a: 2*eval_Q2(a) + ((a>>6)&1)*((a>>1)&1) + ((a>>5)&1)*((a>>2)&1) + ((a>>4)&1)),
    ]:
        Qo = fn(ao7); Qn = fn(an7)
        sh = 4 if "5b" in label else 5
        M = 1 << sh
        for use_l4 in (True, False):
            lterm = -(M >> 2) * l5 - ((M >> 3) * l4 if use_l4 else 0) - (M >> 1) * c0
            best = (10**9, 0)
            for bias in range(0, 2 * M):
                po = (3 * Qo + lterm + bias) >> sh
                pn = (3 * Qn + lterm + bias) >> sh
                e = int(np.sum((po != Chi) | (pn != Chi)))
                if e < best[0]: best = (e, bias)
            print(f"  {label:28s} l4={str(use_l4):5s}: errs={best[0]:5d} bias={best[1]}")


if __name__ == "__main__":
    main()
