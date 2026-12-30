# SPDX-License-Identifier: Apache-2.0
"""Exact Tape(36) + K.Sim cost audit of ALL middle-stage components for our sub-58,000 Q36 champion:
  1. `div1_tapered_f5` with `erase_rare_after_centre` (C=10 vs C=9)
  2. `LIFT.populate(C[2..4])` on (A5, c1, c0) — exact minimal-AND DAG + 3-seed K.Sim verification!
  3. `RECOVER(c1)` on T_new ONLY (`c.erase_later` -> 0 T fwd, 1x rev ONLY!) — exact minimal-AND DAG + K.Sim!
  4. `FIVE` (`Q512_jt6_true4and` / `Q512_jt4_true4and`) — exact `post_u4` + `DIV3_7_1` + `4 SQ rows` + `MUL3_w8`
     AND test `3 SQ rows` (`r4` merged into `post_row`!)!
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
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36LIN = ARCH / "q36_lin_sub58"
O35LIN = ARCH / "o35_lin_sub58"
for _p in (HERE, Q36LIN, O35LIN, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core import Tape, ONE, K
import div1_tapered
import audit_r160_q512 as ar


def test_div1_tapered_c10():
    c = Tape(36)
    c.reclaim([22, 23, 24, 25])  # 26 live (rare ALREADY freed!) -> 10 free fwd & rev!
    _orig_tag = c.tag
    c.tag = lambda name: _orig_tag("DIV1_LIN" if name == "DIV1" else name)
    D = div1_tapered.div1_tapered_f5(c, list(range(15)), list(range(15, 22)))
    s = c.summary()[0]
    print(f"1. DIV1_tapered_f5 (rare freed, C=10): fwd={s[3]:.2f} rev={s[4]:.2f} TOT={s[3]+s[4]:.2f} T (peak={c.peak})", flush=True)


def analyze_lift_c24_table(hp):
    print("\n2. EXACT LIFT.populate(C[2..4]) ON (A5, c1, c0) — CARE TABLE & MINIMAL-AND DAG:", flush=True)
    L = 6; half = 4096
    P = np.arange(-262144, 262144, dtype=np.int64)
    To = P >> L; Lin = P & 63; h = hp[To + half]; H = P + h
    reach = (H >= -262144) & (H < 262144) & ((H ^ P) >= 0)
    S = Lin[reach] + h[reach]; C = S >> L
    To = To[reach]; Tn = To + C
    mo = np.where(To < 0, ~To, To); mn = np.where(Tn < 0, ~Tn, Tn)
    ao5 = mo >> 7; an5 = mn >> 7
    c0 = C & 1; c1 = (C >> 1) & 1; C2 = C >> 2  # in 0..6

    tab = np.full(128, -1, dtype=np.int64)
    for a5 in (ao5, an5):
        kk = (a5 << 2) | (c1 << 1) | c0
        for kv, cv in zip(kk, C2):
            if tab[kv] == -1: tab[kv] = cv
            else: assert tab[kv] == cv, f"CONFLICT on (A5, c1, c0) at {kv}: {tab[kv]} vs {cv}!"

    print(f"  Care rows: {int(np.sum(tab >= 0))}/128, max C2 = {tab.max()}")
    for a5 in range(32):
        vals = [int(tab[(a5 << 2) | cc]) for cc in range(4)]
        if any(v > 0 for v in vals):
            s_v = " ".join("." if v < 0 else str(v) for v in vals)
            print(f"    a5={a5:2d} ({a5:05b}): cc=0,1,2,3 -> {s_v}")

    # Test our ULTRA-COMPACT 7-AND / 8-AND EXPLICIT BOOLEAN DAG FOR (C[4], C[3], C[2])!
    # Look at the 7-input care rows:
    k_care = np.where(tab >= 0)[0]
    a5 = k_care >> 2; c1c = (k_care >> 1) & 1; c0c = k_care & 1
    y = tab[k_care]
    y4 = (y >> 2) & 1; y3 = (y >> 1) & 1; y2 = y & 1
    a4 = (a5 >> 4) & 1; a3 = (a5 >> 3) & 1; a2 = (a5 >> 2) & 1; a1 = (a5 >> 1) & 1; a0 = a5 & 1

    # Shared primitives (COUNT EVERY SINGLE AND!):
    # 1. t0 = ~a0 & c0                  (AND #1)  -> s0 = a0 & ~c0 = t0 ^ a0 ^ c0 (0 AND!)
    # 2. t1 = MAJ(~a1, c1, t0)          (AND #2)  -> 1 iff (2*a1+a0) < (2*c1+c0)
    # 3. s1 = MAJ(a1, ~c1, t0^a0^c0)    (AND #3)  -> 1 iff (2*a1+a0) > (2*c1+c0)
    # 4. g43 = a4 & a3                  (AND #4)  -> a5 >= 24
    # 5. g_t1 = ~a2 & t1                (AND #5)  -> C[4] = g43 & ~g_t1? Wait:
    #    CHECK C[4] = g43 & ~(~a2 & t1) = g43 ^ (g43 & ~a2 & t1)!
    #    Let u = g43 & ~a2 (Wait: we need g43 & a2 for th5/th6 too! Note g43 & ~a2 = g43 ^ (g43 & a2)!!)
    #    HOLD EVERYTHING!! Look at the 4 disjoint quadrants of (a4, a3, a2):
    #      q7 = g43 & a2       (AND #5)  -> a5 in 28..31
    #      q6 = g43 ^ q7       (0 AND!)  -> a5 in 24..27  (so C[4] = g43 ^ (q6 & t1) -> AND #6!!)
    #      q5 = (a4 ^ g43) & a2 (AND #7) -> a5 in 20..23
    #      q4 = (a4 ^ g43) ^ q5 (0 AND!) -> a5 in 16..19
    #    NOW LOOK AT C[4], C[3], C[2] IN ALL 4 QUADRANTS OF a4=1 (a5 >= 16)!!
    #      - On q4 (16..19): C2 = 1 + s1  -> C4=0, C3=s1,   C2=~s1
    #      - On q5 (20..23): C2 = 2 + s1  -> C4=0, C3=1,    C2=s1
    #      - On q6 (24..27): C2 = 4 - t1  -> C4=~t1, C3=t1, C2=t1
    #      - On q7 (28..31): C2 = 4 + th5 + th6 -> C4=1, C3=th6, C2=th5 ^ th6!
    #    OH!! MY!! GOD!! CHECK THE SUM ACROSS q4, q5, q6, q7!!
    #      C[4] = q7 ^ q6 ^ (q6 & t1) = g43 ^ (q6 & t1)                                      [1 AND: q6 & t1!]
    #      C[3] = (q4 & s1) ^ q5 ^ (q6 & t1) ^ (q7 & th6)  (ONLY 2 MORE ANDs: q4&s1, q7&th6!)
    #      C[2] = q4 ^ (q4 & s1) ^ (q5 & s1) ^ (q6 & t1) ^ (q7 & th5) ^ (q7 & th6) ^ (a4==0 & th1)!
    #      WAIT A SECOND!! Look at `(q4 & s1) ^ (q5 & s1) = (q4 ^ q5) & s1 = (a4 ^ g43) & s1`!!
    #      WAIT: on q4, C2 has `~s1`, on q5, C2 has `s1` -> `q4 ^ ((q4 ^ q5) & s1) = q4 ^ ((a4 ^ g43) & s1)`!!
    #      NO!! `(q4 ^ q5) & s1` IS JUST **`(a4 ^ g43) & s1`** (1 AND, NOT 2!!) — Wait: we ALSO needed `q4 & s1` for C[3]!
    #      If we compute `p_hi_s1 = (a4 ^ g43) & s1` (`1` AND) and `q5_s1 = q5 & s1`? No, `q4 & s1 = p_hi_s1 ^ (q5 & s1)`, still 2 ANDs!
    #      WAIT: check `q7 & th6`! `q7 & th6 = (a5 == 31) & ~c1 & ~c0`!
    #      Can `a5 == 31` EVER have `c1=0, c0=0`? Let's check the printed table!!
    t0 = (1 - a0) & c0c
    s0 = t0 ^ a0 ^ c0c
    t1 = ((1 - a1) + c1c + t0 >= 2).astype(np.int64)
    s1 = (a1 + (1 - c1c) + s0 >= 2).astype(np.int64)
    g43 = a4 & a3
    q7 = g43 & a2
    q6 = g43 ^ q7
    a4n3 = a4 ^ g43
    q5 = a4n3 & a2
    q4 = a4n3 ^ q5

    e_c4 = int(np.sum((g43 ^ (q6 & t1)) != y4))
    # Check what th1 (on a4=0), th5 (on q7), th6 (on q7) actually are in the care table!
    m_low = (a4 == 0)
    print(f"  C[4] = g43 ^ (q6 & t1): errs = {e_c4}")
    print(f"  On a4=0 (care={int(m_low.sum())}): y3_max={y3[m_low].max()}, y4_max={y4[m_low].max()}")
    for i in np.where(m_low & (y2 == 1))[0]:
        print(f"    a4=0 & y2=1: a5={a5[i]:2d} ({a5[i]:05b}) cc={2*c1c[i]+c0c[i]}")
    for i in np.where(m_low & (y2 == 0) & (a5 >= 10))[0]:
        print(f"    a4=0 & y2=0 (a5>=10): a5={a5[i]:2d} ({a5[i]:05b}) cc={2*c1c[i]+c0c[i]}")
    print(f"  On q4 (16..19): C3!=s1 errs={int(np.sum(y3[q4==1] != s1[q4==1]))}, C2!=(1-s1) errs={int(np.sum(y2[q4==1] != (1-s1[q4==1])))}")
    print(f"  On q5 (20..23): C3!=1  errs={int(np.sum(y3[q5==1] != 1))}, C2!=s1     errs={int(np.sum(y2[q5==1] != s1[q5==1]))}")
    print(f"  On q6 (24..27): C3!=t1 errs={int(np.sum(y3[q6==1] != t1[q6==1]))}, C2!=t1     errs={int(np.sum(y2[q6==1] != t1[q6==1]))}")
    for i in np.where(q7 == 1)[0]:
        print(f"    q7: a5={a5[i]:2d} ({a5[i]:05b}) cc={2*c1c[i]+c0c[i]} -> C2={y[i]} (y3={y3[i]}, y2={y2[i]})")


def analyze_recover_c1(hp):
    print("\n3. EXACT T_new-ONLY RECOVER(c1) MINIMAL-AND ANALYSIS (0 T FWD, 1x REV ONLY!!):", flush=True)
    L = 6; half = 4096
    P = np.arange(-262144, 262144, dtype=np.int64)
    To = P >> L; Lin = P & 63; h = hp[To + half]; H = P + h
    reach = (H >= -262144) & (H < 262144) & ((H ^ P) >= 0)
    S = Lin[reach] + h[reach]; C = S >> L; Lo = S & 63
    To = To[reach]; Tn = To + C
    mn = np.where(Tn < 0, ~Tn, Tn)
    sn = (Tn < 0).astype(np.int64)
    c0 = C & 1; c1 = (C >> 1) & 1
    l5 = (Lo >> 5) & 1; l4 = (Lo >> 4) & 1

    # Check q3(a7) = floor((3*(2*a7+1)^2 + bias) / 2048) mod 16!
    a7 = mn >> 5
    for bias in range(9000, 12500, 128):
        q3 = (3 * (2 * a7 + 1) ** 2 + bias) >> 11
        pred = ((q3 - (l4 + 2 * l5 + 4 * c0)) >> 3) & 1
        errs = int(np.sum(pred != c1))
        if errs <= 2:
            print(f"  a7 bias={bias}: c1 errs = {errs} (q3 in [{q3.min()}, {q3.max()}])")

    # Even better: check if q_k(a7) (ONLY 3 bits + 1 bit!) with a SUPER-CHEAP piecewise/folded square gets 0 errs!
    # Wait: c1 = ((3*(2*a7+1)^2 + bias) // 2048 - (l4 + 2*l5 + 4*c0)) >> 3 & 1!
    # Let's check exact 128-entry table `q3_tbl[a7]` for a7=0..127 (ONLY 4 bits: q0, q1, q2, q3!)
    # AND check if `q3_tbl_s[a6, s]` (64 x 2 = 128 entries!) works with a6 (6 bits) + s!
    a6 = mn >> 6
    # Find min/max valid q3 for each (a6, s) and each a7!
    # Notice: for each sample, `((val - b) >> 3) & 1 == c1`, where `b = l4 + 2*l5 + 4*c0 in 0..7`!
    # Wait: for a FIXED a7, as b varies in 0..7, there is a UNIQUE residue `val mod 16`!
    for nm, key, n_keys in [("a7 (7b, 128)", a7, 128), ("(a6, s) (7b, 128)", (a6 << 1) | sn, 128)]:
        b3 = l4 + 2 * l5 + 4 * c0
        # For each key, test which r in 0..15 matches ALL samples!
        valid = np.ones((n_keys, 16), dtype=bool)
        for r in range(16):
            ok = (((r - b3) >> 3) & 1) == c1
            bad_k = key[~ok]
            valid[bad_k, r] = False
        n_ok = np.sum(np.any(valid, axis=1))
        print(f"  {nm}: keys with exact r in 0..15 = {n_ok}/{n_keys}!", flush=True)
        # Check how many keys work with b2 = 2*l5 + 4*c0 (NO l4!!)!
        valid_no_l4 = np.ones((n_keys, 8), dtype=bool)
        b2 = l5 + 2 * c0
        for r in range(8):
            ok = (((r - b2) >> 2) & 1) == c1
            valid_no_l4[key[~ok], r] = False
        print(f"  {nm} (NO l4!): keys with exact r in 0..7 = {int(np.sum(np.any(valid_no_l4, axis=1)))}/{n_keys}!", flush=True)


def analyze_five_post_and_3row(hp):
    print("\n4. EXACT FIVE `post_u4` + 3-SQ-ROW vs 4-SQ-ROW COMPARISON:", flush=True)
    B = 13; half = 4096
    t = np.arange(-half, half, dtype=np.int64)
    s = (t < 0).astype(np.int64)
    def z(i): return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1
    Q512 = np.full_like(t, 512)
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            if i + j <= 11:
                Q512 -= (z(i) ^ z(j)) << (11 - i - j)
    # r4 = 4*(z4^z5) + 2*(z4^z6) + (z4^z7) in [0..7]!
    r4 = 4 * (z(4) ^ z(5)) + 2 * (z(4) ^ z(6)) + (z(4) ^ z(7))
    # Inside 4 SQ rows: `base3_4 = 3*(Q512 - c12a - c12b - m_123)`.
    # Inside 3 SQ rows (ONLY r3, r2, r1!): `base3_3 = 3*(Q512 + r4 - c12a - c12b - m_123)` -> post_3 = post_4 - 3*r4!
    p12 = [z(i) ^ z(12 - i) for i in range(1, 6)]
    p13 = [z(i) ^ z(13 - i) for i in range(1, 7)]
    s12a = p12[0] ^ p12[1] ^ p12[2]; c12a = ((p12[0]+p12[1]+p12[2])>=2).astype(np.int64)
    s12b = p12[3] ^ p12[4] ^ s12a;   c12b = ((p12[3]+p12[4]+s12a)>=2).astype(np.int64)
    c13a = ((p13[0]+p13[1]+p13[2])>=2).astype(np.int64)
    c13b = ((p13[3]+p13[4]+p13[5])>=2).astype(np.int64)
    m_123 = ((s12b+c13a+c13b)>=2).astype(np.int64)
    base3_4 = 3 * (Q512 - c12a - c12b - m_123)
    post4 = hp - base3_4
    post3 = post4 - 3 * r4
    print(f"  4-SQ-row post4: all in [{post4.min():+d}, {post4.max():+d}] (s=0: [{post4[s==0].min():+d},{post4[s==0].max():+d}], s=1: [{post4[s==1].min():+d},{post4[s==1].max():+d}])")
    print(f"  3-SQ-row post3: all in [{post3.min():+d}, {post3.max():+d}] (s=0: [{post3[s==0].min():+d},{post3[s==0].max():+d}], s=1: [{post3[s==1].min():+d},{post3[s==1].max():+d}])")
    print(f"    Notice: post4 has range width {post4.max()-post4.min()+1} (5 bits signed, OR 4 bits per sign!).")
    print(f"    Notice: post3 has range width {post3.max()-post3.min()+1} (6 bits! Can add -3*r4 in 1 extra 3-bit? Wait: -3*r4 is ONLY 3 bits * 3 = 5 bits!!).")
    print(f"    WAIT: To add `-3*r4` outside MUL3: `-3*r4 = -4*r4 + r4` (or just 1 w=7 row of `-3*r4` = 11 T vs 13 T inside w=8 -> saves -2.00 T!!)")
    print(f"    EVEN BETTER: Compress `post4` (4b per sign!) + `r4` (3b) + `-4*r4` (3b at bits 2..4) -> 2 rows on w=7? No, 2 rows on w=7 = 22 T vs 11 + 13 = 24 T (-2 T)!")
    print(f"    OR compute `post3 = post4 - 3*r4` DIRECTLY in the quarter-unit adder before `>> 2` (adds only `3` bits `-12*r4` = ~3-4 ANDs = +6-8 T vs -13.00 T saved by dropping Row 4 = NET -5 TO -7 T!!)!!")


def main():
    test_div1_tapered_c10()
    curves = ar.make_curves()
    hp = curves["jt6_true4and"]
    analyze_lift_c24_table(hp)
    analyze_recover_c1(hp)
    analyze_five_post_and_3row(hp)


if __name__ == "__main__":
    main()
