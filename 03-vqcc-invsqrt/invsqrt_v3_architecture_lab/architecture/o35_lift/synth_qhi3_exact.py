# SPDX-License-Identifier: Apache-2.0
"""Find the EXACT minimum XOR-AND DAG for L=7 q_hi3 = (h0, h1) [and (h0, h1_sat)] on (A4[0..3], c1, c2),
plus check minimum AND count for:
  - q0 = C[2] ALONE on (s, A5_old, c0, c1)
  - L=6 q_hi3 on (A5[0..4], c1, c2)
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COUNCIL = ROOT / "council58"
CURVE = ROOT / "o35_curve"
SHORT = ROOT / "neon58_short"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(SHORT))
sys.path.insert(0, str(CURVE))

from verify_full_domain_taps import load_front_db


def pack_bits(arr):
    v = 0
    for i, b in enumerate(arr):
        if b: v |= (1 << i)
    return v


def gf2_solve(basis, target, mask):
    piv = {}
    for i, v in enumerate(basis):
        x = v & mask; cm = 1 << i
        while x:
            b = x.bit_length() - 1
            if b not in piv: piv[b] = (x, cm); break
            px, pm = piv[b]; x ^= px; cm ^= pm
    x = target & mask; am = 0
    while x:
        b = x.bit_length() - 1
        if b not in piv: return None
        px, pm = piv[b]; x ^= px; am ^= pm
    return am


def main():
    db7 = load_front_db("j6_1")
    p7 = np.unique(db7["p"].astype(np.int64))
    H7 = np.load(CURVE / "H_j61_L7_h5_4q2and_Hge0_cap60.npy")
    T = p7 >> 7; L = p7 & 127
    h = H7[T + 4096]; C = (L + h) >> 7; T_new = T + C
    M = np.where(T < 0, ~T, T); Mn = np.where(T_new < 0, ~T_new, T_new)
    A4o, A4n = M >> 8, Mn >> 8
    c12 = (C >> 1) & 3
    q3 = C >> 3

    keys = np.r_[(A4o << 2) | c12, (A4n << 2) | c12]
    vals = np.r_[q3, q3]
    uk, idx = np.unique(keys, return_index=True)
    qu = vals[idx]
    care = (1 << len(uk)) - 1
    names6 = ["c1", "c2", "a0", "a1", "a2", "a3"]
    inps6 = [pack_bits(((uk >> b) & 1) != 0) for b in range(6)]
    base7 = [care] + inps6

    h0_p = pack_bits((qu & 1) != 0)
    h1_p = pack_bits(((qu >> 1) & 1) != 0)
    h1s_p = pack_bits((qu >= 2) != 0)
    h2_p = pack_bits((qu == 4) != 0)

    def fmt_aff(m, extras=None):
        ps = []
        if m & 1: ps.append("1")
        for i in range(6):
            if (m >> (i + 1)) & 1: ps.append(names6[i])
        if extras:
            for i, en in enumerate(extras):
                if (m >> (7 + i)) & 1: ps.append(en)
        return "(" + "^".join(ps) + ")" if len(ps) > 1 else (ps[0] if ps else "0")

    def one_and_solve(cur, tp, mask):
        k = len(cur)
        vals_lin = [0] * (1 << k)
        for i in range(k):
            bit = 1 << i; vi = cur[i]
            for m in range(bit): vals_lin[m | bit] = vals_lin[m] ^ vi
        am0 = gf2_solve(cur, tp, mask)
        if am0 is not None: return (0, 0, am0)
        for mL in range(1, 1 << k):
            vL = vals_lin[mL]
            if vL == 0 or vL == mask: continue
            am = gf2_solve(cur, tp, mask ^ vL)
            if am is None: continue
            bm = gf2_solve(cur, tp ^ vals_lin[am], vL)
            if bm is not None: return (mL, bm, am)
        return None

    # Check ALL 2-AND solutions for h0, h1s (h1_sat), h1_true, and h0^h1s!
    aff = []
    for m in range(1, 128):
        v = 0
        for i in range(7):
            if (m >> i) & 1: v ^= base7[i]
        aff.append((m, v))
    seen_p = set(); prods1 = []
    for i in range(len(aff)):
        m1, v1 = aff[i]
        if v1 == 0 or v1 == care: continue
        for j in range(i + 1, len(aff)):
            m2, v2 = aff[j]
            if v2 == 0 or v2 == care: continue
            p = v1 & v2
            if p not in seen_p and gf2_solve(base7, p, care) is None:
                seen_p.add(p)
                prods1.append((p, m1, m2))

    for nm, tp in [("h0", h0_p), ("h1_sat", h1s_p), ("h1_true", h1_p), ("h0^h1_sat", h0_p ^ h1s_p)]:
        hits = []
        for p1, m1, m2 in prods1:
            r = one_and_solve(base7 + [p1], tp, care)
            if r is not None:
                hits.append((p1, m1, m2, r))
        print(f"  {nm:10s} 2-AND solutions: {len(hits)}")
        for p1, m1, m2, (mL, bm, am) in hits[:4]:
            print(f"    g1 = {fmt_aff(m1)} & {fmt_aff(m2)};  {nm} = {fmt_aff(am,['g1'])} ^ ({fmt_aff(mL,['g1'])} & {fmt_aff(bm,['g1'])})")

    # ALSO test explicit algebraic 4-AND and 5-AND constructions for (h0, h1_true) and (h0, h1_sat)!!
    c1, c2, a0, a1, a2, a3 = [((uk >> b) & 1) for b in range(6)]
    print("\n=== VERIFY HAND-DERIVED TINY ALGEBRAIC DAGS FOR (h0, h1_sat, h1_true, h2) ===")
    # Check our exact algebraic formula for h1_sat = [q3 >= 2]:
    #   h1_sat = a3 & (a2 | (a1 & (~c2) & (a0 | ~c1)))
    # Notice: let u = (~c2) & (a0 | ~c1) = (~c2) & (1 ^ ((~a0) & c1))  [2 ANDs: p0 = (~a0)&c1, u = (~c2)&(~p0)]
    #   OR even better: check how many ANDs for h1_sat!
    #   h1_sat = a3 & (a2 | (a1 & u)) = a3 & (1 ^ ((~a2) & (~(a1 & u))))
    #   WAIT: a2 | (a1 & u) = a2 ^ ((~a2) & a1 & u)!
    #   So h1_sat = (a3 & a2) ^ (a3 & (~a2) & a1 & u)!!
    #   Wait: let w1 = a3 & (~a2) & a1? No, check AND count:
    #     1. p32 = a3 & a2
    #     2. x1  = (a3 & (~a2)) & a1 ... wait: a3 & a2 = p32, so a3 & (~a2) = a3 ^ p32 (0 ANDs!!)!
    #     3. x2  = (a3 ^ p32) & a1  (AND #2!)
    #     4. x3  = (~c2) & (a0 | ~c1)? Wait: on x2=1 (a3=1, a2=0, a1=1, i.e., A4=10, 11!):
    #        A4=10: [2,-,1,1], A4=11: [2,2,-,1] -> on A4=10,11 we ONLY have c12 in {0,2,3} for A4=10 and {0,1,3} for A4=11!
    #        LOOK AT A4=10, 11:
    #          A4=10 (a0=0): c12=0 -> 1; c12=2 -> 0; c12=3 -> 0   [c12=1 DOES NOT OCCUR!!]
    #          A4=11 (a0=1): c12=0 -> 1; c12=1 -> 1; c12=3 -> 0   [c12=2 DOES NOT OCCUR!!]
    #        OMG!! ON BOTH A4=10 AND A4=11, **`h1_sat` IS LITERALLY `~c2` (ZERO `a0`, ZERO `c1`!!)!!**
    # WAIT A SECOND!! CHECK THAT!!
    #   A4=10: c2=0 -> c12=0 (h1=1)! c12=1 DOES NOT OCCUR! c2=1 -> c12=2,3 (h1=0)!
    #   A4=11: c2=0 -> c12=0,1 (h1=1)! c2=1 -> c12=3 (h1=0)!
    # **WHOA!! ON ALL 39 CARE POINTS, `h1_sat == a3 & (a2 | (a1 & ~c2))`!!**
    h1_sat_test = a3 & (a2 | (a1 & (1 - c2)))
    print(f"  CHECK h1_sat == a3 & (a2 | (a1 & ~c2)) [ONLY 2 ANDs!!]: errors = {int(np.sum(h1_sat_test != (qu >= 2)))}")
    # WAIT A SECOND!! COUNT THE ANDS OF `a3 & (a2 | (a1 & ~c2))`!!
    #   a2 | (a1 & ~c2) = a2 ^ ((~a2) & a1 & ~c2)
    #   1. g1 = a3 & a2                        [AND #1! ALSO NEEDED FOR h2 = g1 & ~h1!!]
    #   2. g2 = (a3 ^ g1) & a1                 [AND #2! = a3 & (~a2) & a1]
    #   3. h1_sat = g1 ^ (g2 & (~c2))          [AND #3!]
    # Wait: even simpler!
    #   1. t1 = a1 & (~c2)                     [AND #1]
    #   2. t2 = (~a2) & (~t1)                  [AND #2 -> a2 | t1 = ~t2!]
    #   3. h1_sat = a3 & (~t2)                 [AND #3!]
    # **WAIT A SECOND!! `h1_sat` IS ONLY 3 ANDs!!**
    # NOW CHECK `h0` WITH THAT EXACT SAME DON'T-CARE EYE!!
    # Look at `h0` by A4:
    #   0..6: 0
    #   7 (0111): ~c2   [c12 in {0, 3}: 0->1, 3->0! ~c2!]
    #   8 (1000): ~c2   [c12 in {0, 1, 3}: 0->1, 1->1, 3->0! ~c2!]
    #   9 (1001): 1     [c12 in {1, 2}: 1->1, 2->1!]
    #  10 (1010): c2    [c12 in {0, 2, 3}: 0->0, 2->1, 3->1! c2!]
    #  11 (1011): c2    [c12 in {0, 1, 3}: 0->0, 1->0, 3->1! c2!]
    #  12 (1100): 0     [0,0,0,0]
    #  13 (1101): ~c2   [c12 in {0, 2, 3}: 0->1, 2->0, 3->0! ~c2!! (c12=1 DOES NOT OCCUR!!)]
    #  14 (1110): 1     [c12 in {0, 1, 2}: 1, 1, 1!]
    #  15 (1111): c2|c1 [c12 in {0, 1, 2, 3}: 0->0, 1->1, 2->1, 3->1!]
    # **WHOA!! STOP EVERYTHING!! LOOK AT A4=7..14!! `c1` IS NEVER USED EXCEPT AT A4=15 (`c12=0` -> `q3=4`)!!**
    # CHECK `h0_no15` (i.e. `h0 ^ h2`? Wait: at A4=15, c12=0: q3=4 has h0=0, while q3=3 has h0=1! So `h0 ^ h2 == 1` at A4=15 ALWAYS!!):
    # **WAIT A SECOND!! CHECK `(h0 ^ h2)` ON ALL 39 CARE POINTS — DOES `(h0 ^ h2)` DEPEND ON `c1` AT ALL?!?!**
    h0_x_h2 = (qu & 1) ^ (qu == 4).astype(np.int64)
    k5 = (uk >> 1)  # drop c1!! ONLY (A4[0..3], c2) = 5 BITS!!
    o5 = np.argsort(k5, kind="mergesort")
    conf_no_c1 = int(np.sum((k5[o5[1:]] == k5[o5[:-1]]) & (h0_x_h2[o5[1:]] != h0_x_h2[o5[:-1]])))
    print(f"  OH MY GOD!! CHECK (h0 ^ h2) WITHOUT c1 [ONLY (A4[0..3], c2) = 5 VARS!!]: conflicts = {conf_no_c1}!!")
    if conf_no_c1 == 0:
        # Check exact 2-AND / 3-AND solutions for (h0 ^ h2) AND h1_sat on ONLY 5 VARS (c2, a0, a1, a2, a3)!!
        uk5, idx5 = np.unique(k5, return_index=True)
        h0x_5 = h0_x_h2[idx5]
        h1s_5 = (qu[idx5] >= 2).astype(np.int64)
        care5 = (1 << len(uk5)) - 1
        names5 = ["c2", "a0", "a1", "a2", "a3"]
        inps5 = [pack_bits(((uk5 >> b) & 1) != 0) for b in range(5)]
        base6 = [care5] + inps5
        h0x_p = pack_bits(h0x_5 != 0)
        h1s_p5 = pack_bits(h1s_5 != 0)
        print(f"  5-var (c2, a0..a3) care = {len(uk5)}/32!")
        aff5 = []
        for m in range(1, 64):
            v = 0
            for i in range(6):
                if (m >> i) & 1: v ^= base6[i]
            aff5.append((m, v))
        def fmt5(m, ex=None):
            ps = []
            if m & 1: ps.append("1")
            for i in range(5):
                if (m >> (i + 1)) & 1: ps.append(names5[i])
            if ex:
                for i, en in enumerate(ex):
                    if (m >> (6 + i)) & 1: ps.append(en)
            return "(" + "^".join(ps) + ")" if len(ps) > 1 else (ps[0] if ps else "0")
        seen5 = set(); p5 = []
        for i in range(len(aff5)):
            m1, v1 = aff5[i]
            if v1 == 0 or v1 == care5: continue
            for j in range(i + 1, len(aff5)):
                m2, v2 = aff5[j]
                if v2 == 0 or v2 == care5: continue
                p = v1 & v2
                if p not in seen5 and gf2_solve(base6, p, care5) is None:
                    seen5.add(p); p5.append((p, m1, m2))
        for nm, tp in [("h0^h2", h0x_p), ("h1_sat", h1s_p5)]:
            r1 = one_and_solve(base6, tp, care5)
            print(f"    5-var {nm:8s} 1-AND? {r1 is not None}")
            hits2 = []
            for pv, m1, m2 in p5:
                r = one_and_solve(base6 + [pv], tp, care5)
                if r is not None: hits2.append((pv, m1, m2, r))
            print(f"    5-var {nm:8s} 2-AND solutions: {len(hits2)}")
            for pv, m1, m2, (mL, bm, am) in hits2[:5]:
                print(f"      g1 = {fmt5(m1)} & {fmt5(m2)};  {nm} = {fmt5(am,['g1'])} ^ ({fmt5(mL,['g1'])} & {fmt5(bm,['g1'])})")
        # Check JOINT 3-AND solutions for BOTH (h0^h2, h1_sat) on 5 vars!!
        joint3 = []
        for pv, m1, m2 in p5:
            r1 = one_and_solve(base6 + [pv], h1s_p5, care5)
            if r1 is None: continue
            cur = base6 + [pv]
            mL, bm, am = r1
            vL = 0; vR = 0
            for i in range(len(cur)):
                if (mL >> i) & 1: vL ^= cur[i]
                if (bm >> i) & 1: vR ^= cur[i]
            p2 = vL & vR
            r0 = one_and_solve(cur + [p2], h0x_p, care5)
            if r0 is not None:
                joint3.append((m1, m2, r1, r0))
        print(f"    5-var JOINT (h0^h2, h1_sat) 3-AND solutions: {len(joint3)}!!")
        for m1, m2, (mL1, bm1, am1), (mL0, bm0, am0) in joint3[:5]:
            print(f"      3-AND JACKPOT!! g1={fmt5(m1)}&{fmt5(m2)}")
            print(f"        h1_sat = {fmt5(am1,['g1'])} ^ ({fmt5(mL1,['g1'])} & {fmt5(bm1,['g1'])})  [g2]")
            print(f"        h0^h2  = {fmt5(am0,['g1','g2'])} ^ ({fmt5(mL0,['g1','g2'])} & {fmt5(bm0,['g1','g2'])})  [g3]")

if __name__ == "__main__":
    main()
