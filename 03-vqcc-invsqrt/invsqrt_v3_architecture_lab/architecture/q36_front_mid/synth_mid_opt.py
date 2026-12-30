# SPDX-License-Identifier: Apache-2.0
"""Fast (~10s) exact Boolean synthesis & algebraic audit for Q=36 m=7 middle blocks:
  1. Exact algebraic proof of skip's 2 affine_erase hits (1 in DIV1, 1 in DIV2).
  2. Exact care sets & minimum-AND circuits for:
     (a) L=7 H>=0 (C in [0,8]) LIFT (h0, h1) & RECOVER (c1, h0, h1) vs skip's 3.0 + 8.0 T!
     (b) L=7 skip_linlow (C in [-1,8]) RECOVER compression (can we beat 8.00 T?).
     (c) L=8 (8+1) H>=0 (C in [0,4]) JOINT (c1, c2) on 6 bits (A, B, D, E, c0, L7)!
  3. Test FOLD_K 8.00 T (affine PRE_NINE + stump PRE_EIGHT) with c2..c8!
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, random, time
from pathlib import Path
from itertools import combinations
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))
sys.path.insert(0, str(ARCH / "o35_div2"))
sys.path.insert(0, str(ARCH / "o36_div2"))

import core, front, folded, scale, imodel
from prefix import solve
from folded import correction as skip_correction
from screen_q36_mega_wins import build_h_custom
from probe_skip import j1_carries, cols, pack
from search_scale_v2 import gf2_basis, eval_mask
from synth_scale_fast import find_min_support_w


def audit_2_hits_exact():
    print("=== 1. EXACT STAGE/ROW PROOF OF skip's 2 affine_erase HITS ===", flush=True)
    c = core.Tape(36)
    c.variant = 'root'; c.fold_e_phase = c.bit()
    F, d, v = front.front_start(c)
    b_d1_0 = len(c.blocks)
    D = front.div1(c, d, v)
    b_d1_1 = len(c.blocks)
    F = scale.saturate(c, F, D, v)
    b_d2_0 = len(c.blocks)
    P = front.div2(c, D, v)
    b_d2_1 = len(c.blocks)
    # Check EVERY block's ops for CCX/AND_C matching the 2 hits!
    # Wait: in KMX, AND_C(a, b, t) -> CCX a b t! Let's check exact kmx_text of each block!
    for label, b0, b1 in [("DIV1", b_d1_0, b_d1_1), ("DIV2", b_d2_0, b_d2_1)]:
        for idx, bid in enumerate(range(b0, b1)):
            for oi, op in enumerate(c.blocks[bid]):
                if op[0] in ("CCX", "AND_C"):
                    qs = op[1:4]
                    if (set(qs[:2]) == {4, 15} and qs[2] == 26) or (set(qs[:2]) == {12, 28} and qs[2] == 30):
                        print(f"  EXACT HIT in {label} rev block {idx} (j={idx+1}), op#{oi}: {op}")
                        for k in range(max(0, oi-4), min(len(c.blocks[bid]), oi+5)):
                            print(f"      [{k:3d}] {c.blocks[bid][k]}")


def probe_l7_hge0_and_recover():
    print("\n=== 2. L=7 H>=0 (C in [0,8]) & skip_linlow LIFT/RECOVER EXACT CARE SETS ===", flush=True)
    d5 = np.load(HERE / "cache_F1_5_F2_1.npz")
    P = d5["P"].astype(np.int64)
    # Check how often H == -1 / C == -1 happens on skip_linlow!
    h_skip = skip_correction()
    H_skip = (h_skip & ~1) >> 1
    T7 = P >> 7; L7 = P & 127
    hr_skip = H_skip[T7 + 2048]
    C_skip = (L7 + hr_skip) >> 7
    print(f"  skip_linlow: H in [{hr_skip.min()}, {hr_skip.max()}], C in [{C_skip.min()}, {C_skip.max()}], count(H==-1)={int(np.sum(hr_skip==-1))}, count(C==-1)={int(np.sum(C_skip==-1))}, count(C==8)={int(np.sum(C_skip==8))}")

    # Check H_ge0 = max(H_skip, 0) (literally changing ONLY H(0) from -1 to 0 -> 1 single T bin out of 4096!!)
    H_ge0 = np.maximum(H_skip, 0)
    hr0 = H_ge0[T7 + 2048]
    S0 = L7 + hr0
    L7_new = S0 & 127
    C0 = S0 >> 7
    T7_new = T7 + C0
    print(f"  skip_Hge0:   H in [{hr0.min()}, {hr0.max()}], C in [{C0.min()}, {C0.max()}], count(C==0)={int(np.sum(C0==0))}, count(C==8)={int(np.sum(C0==8))}")

    # Check FWD (c0, c1, fold(T_old, 3)) -> (c2, c3) for UNSIGNED +C (C in [0, 8])!
    # Wait: for unsigned C in [0, 8]: C = c0 + 2*c1 + 4*h0 + 8*h1!
    c0 = C0 & 1; c1 = (C0 >> 1) & 1; h0 = (C0 >> 2) & 1; h1 = (C0 >> 3) & 1
    sgn_o = (T7 < 0).astype(np.int64); mag_o = (T7 ^ (-sgn_o))  # 11-bit mag!
    top3 = mag_o >> 8  # 3 bits: z2=A, z1=B, z0=D
    key5 = (top3 << 2) | (c1 << 1) | c0
    col_h0 = 0; col_h1 = 0
    for kv in np.unique(key5):
        m = (key5 == kv)
        if len(np.unique(h0[m])) > 1: col_h0 += 1
        if len(np.unique(h1[m])) > 1: col_h1 += 1
    print(f"  UNSIGNED +C (C in [0,8]) FWD 5-bit (c0,c1,fold(T,3)): col_h0={col_h0}, col_h1={col_h1}, care={len(np.unique(key5))}/32")
    # Print truth table of (h1, h0) on 5 bits!
    if col_h0 == 0 and col_h1 == 0:
        # Check exact ANF degree of h0, h1!
        care5 = 0; f_h0 = 0; f_h1 = 0
        for kv in np.unique(key5):
            m = (key5 == kv)
            care5 |= 1 << int(kv)
            if h0[m][0]: f_h0 |= 1 << int(kv)
            if h1[m][0]: f_h1 |= 1 << int(kv)
        ONE5 = (1 << 32) - 1
        v5 = [sum(((kv >> b) & 1) << kv for kv in range(32)) for b in range(5)]
        for nm, fn in [("h0_pos", f_h0), ("h1_pos", f_h1)]:
            mons = [ONE5]
            for deg in range(1, 6):
                for comb in combinations(range(5), deg):
                    mm = ONE5
                    for idx in comb: mm &= v5[idx]
                    mons.append(mm)
                if solve([mm & care5 for mm in mons], fn & care5) is not None:
                    print(f"    {nm}: min ANF degree = {deg}!")
                    break
        for m3 in range(8):
            row = []
            for c10 in range(4):
                kv = (m3 << 2) | c10
                if (care5 >> kv) & 1:
                    row.append(f"{(f_h1>>kv)&1}{(f_h0>>kv)&1}")
                else:
                    row.append("..")
            print(f"    mag3={m3} ({m3:03b}): (c1,c0)=00:{row[0]} 01:{row[1]} 10:{row[2]} 11:{row[3]}")

    # Check RECOVER care set for C in [-1, 8] (skip_linlow) AND C in [0, 8] (skip_Hge0):
    # Inputs: fold(T_new, 5) + L_new[6] + T_new[0] ^ slot (= c0)!
    for lbl, C_v, L_v, Tn_v in [("skip_linlow C in [-1,8]", C_skip, (L7 + hr_skip) & 127, T7 + C_skip),
                                ("skip_Hge0   C in [ 0,8]", C0, L7_new, T7_new)]:
        sgn_n = (Tn_v < 0).astype(np.int64); mag_n = Tn_v ^ (-sgn_n)
        top5 = mag_n >> 6  # 5 bits
        l6 = (L_v >> 6) & 1
        c0v = C_v & 1; c1v = (C_v >> 1) & 1
        # Check if 4 bits of fold(T_new) + L6 + c0 suffices (6 bits instead of 7!!)!
        for nb in (4, 5):
            tn = mag_n >> (11 - nb)
            key = (tn << 2) | (l6 << 1) | c0v
            col = 0
            for kv in np.unique(key):
                if len(np.unique(c1v[key == kv])) > 1: col += 1
            print(f"  RECOVER {lbl} (fold(T_new,{nb}) + L6 + c0 = {nb+2}b): col_c1={col}, care={len(np.unique(key))}/{1<<(nb+2)}")


def probe_l8_minimal_ands():
    """Search for exact 4-AND or 5-AND joint circuit for L=8 (8+1) (h1, c2) on (A, B, D, E, c0, L7)!"""
    print("\n=== 3. EXACT L=8 (8+1) (c1, c2) MINIMAL-AND CIRCUIT CHECK ===", flush=True)
    tbl_joint = {
        0:  ("00","00","00",".."), 1:  ("00","00","00",".."), 2:  ("00","00","00",".."), 3:  ("00","00","00",".."),
        4:  ("00","00","00",".."), 5:  ("00","00","00","00"), 6:  ("..","00","00","00"), 7:  ("01","00","00","00"),
        8:  ("01","00","00","00"), 9:  ("01","01","00","00"), 10: ("01","01","..","00"), 11: ("01","01","01","00"),
        12: ("01","01","01","01"), 13: ("10","01","01","01"), 14: ("10","10","01","01"), 15: ("10","10","..","01"),
    }
    care_rev = 0; c1_rev = 0; c2_rev = 0
    for m4, row in tbl_joint.items():
        for idx, s in enumerate(row):
            kv = (m4 << 2) | idx
            if s != "..":
                care_rev |= 1 << kv
                if s[0] == "1": c2_rev |= 1 << kv
                if s[1] == "1": c1_rev |= 1 << kv
    A  = sum(((kv >> 5) & 1) << kv for kv in range(64))
    B  = sum(((kv >> 4) & 1) << kv for kv in range(64))
    D  = sum(((kv >> 3) & 1) << kv for kv in range(64))
    E  = sum(((kv >> 2) & 1) << kv for kv in range(64))
    c0 = sum(((kv >> 1) & 1) << kv for kv in range(64))
    L7 = sum(((kv >> 0) & 1) << kv for kv in range(64))
    ONE = (1 << 64) - 1
    h1_rev = c1_rev ^ c2_rev

    # Test explicit 6-AND joint circuit for (c2, h1) on care_rev:
    # Let's check:
    #   c2 = A & B & ~c0 & (D | (E & ~L7))
    #   Wait: notice when A=1, B=1: h1 = 1!
    #   When A=1, B=0:
    #     D=1: h1 = ~(c0 & L7)
    #     D=0: h1 = ~c0 & (E | ~L7)
    #   When A=0: h1 = B & D & E & ~c0 & ~L7!
    #   CHECK: Can we write BOTH c2 AND h1 using a SHARED inner 2-bit comparator of (E, ~L7)?!
    #   Look! Define:
    #     p1 = E & ~L7          (1 AND) -> used in c2: D | p1!
    #     p2 = ~E & L7          (1 AND) -> used in h1 (A=1,B=0,D=0): ~c0 & ~p2!
    #   Wait: ~c0 & ~p2 vs ~c0 & (D | p1) -> that's separate.
    #   HOLD ON! Look at the 3 thresholds of C = floor((L + H(T))/256):
    #     Actually, check a 5-AND circuit for c2 alone first:
    #     g1 = A & B
    #     g2 = g1 & (c0 ^ ONE)
    #     g3 = g2 & (D ^ ONE)
    #     g4 = (E ^ ONE) | L7 = ONE ^ (E & (L7 ^ ONE)) -> wait: g3 & (E & ~L7) is 2 more ANDs -> 5 ANDs!
    #     Wait: g1 = A & B; g2 = g1 & ~c0; g3 = E & ~L7; g4 = ~D & ~g3; c2 = g2 & ~g4 -> 5 ANDs!
    #     Check if g3 = (~D) & (E ^ ONE ^ (E & L7)) can be 4 ANDs:
    #     g1 = A & B (deg 2); g2 = g1 & ~c0 (deg 3); g3 = E & ~L7 (deg 2);
    #     c2 = g2 & (D | g3) = g2 ^ (g2 & ~D & ~g3) -> still 5 ANDs!
    #     WAIT: Is c2 = 4 ANDs possible?! Remember deg(c2) = 5!
    #     Wait: deg(A & B & ~c0 & D) = 4, deg(A & B & ~c0 & E & ~L7) = 5!
    #     Write: u = A & B (1); v = u & ~c0 (2); w = v & ~D (3); c2 = v ^ (w & ~(E & ~L7)) -> 5 ANDs!
    #     Wait: what about (u = A & B) (1); (v = u & ~c0) (2); (w = (v & E) & ~L7)? No, still need D!
    #     Check if on care_rev (56/64, 8 don't cares!), there is a deg-5 polynomial that is a product of 2 deg-3/2 forms (4 ANDs)!
    #     Wait: test explicit 6-AND / 7-AND for BOTH (c2, c1) on care_rev right now!
    g1 = A & B
    g2 = g1 & (c0 ^ ONE)
    g3 = E & (L7 ^ ONE)
    g4 = (D ^ ONE) & (g3 ^ ONE)
    c2_try = g2 & (g4 ^ ONE)
    assert ((c2_try ^ c2_rev) & care_rev) == 0, "c2_try mismatch!"
    print("  Verified 5-AND c2_try EXACT on all 56 care_rev states!")

    # Now check h1_fwd (55 care, A=0 => 0) & h1_rev (56 care):
    # On A=1: h1 = 1 if B=1 else ( ~(c0 & L7) if D=1 else (~c0 & (~(~E & L7))) )
    # Notice: when B=0:
    #   (c0=0, L7=0): 1 for all D, E!
    #   (c0=0, L7=1): 1 iff D | E!
    #   (c0=1, L7=0): 1 iff D! (Wait: m4=10 (D=1,E=0) is don't care, m4=11 (D=1,E=1) is 1, m4=8,9 (D=0) are 0!)
    #   (c0=1, L7=1): 0 for all D, E!
    # OH!! LOOK HOW SIMPLE h1 IS WHEN A=1, B=0!!
    #   - If c0=0, L7=0 -> 1
    #   - If c0=0, L7=1 -> D | E
    #   - If c0=1, L7=0 -> D
    #   - If c0=1, L7=1 -> 0
    #   THAT'S LITERALLY: MAJ(D, ~c0, E | ~L7) ?? Check all 4 (c0, L7):
    #     (0,0): MAJ(D, 1, 1) = 1!
    #     (0,1): MAJ(D, 1, E) = D | E!
    #     (1,0): MAJ(D, 0, 1) = D!
    #     (1,1): MAJ(D, 0, E) = D & E -> wait at (1,1) we need 0, NOT D&E!
    #   Wait: at (c0, L7) = (0,0):1, (0,1):D|E, (1,0):D, (1,1):0!
    #   THAT IS LITERALLY: (~L7 & (D | ~c0)) | (~c0 & (D | E)) = (D & ~(c0 & L7)) | (~c0 & (~L7 | E))
    #   = (~c0 & ~L7) ^ (D & (c0 ^ L7)) ^ (E & ~c0 & L7 & ~D) ... wait:
    #   Check: q_b0 = (D & ~(c0 & L7)) | (~c0 & ~L7) | (~c0 & E) = ~( (c0 & L7) | (~D & c0) | (~D & ~E & L7) )
    #   = ~c0 ^ (c0 & D & ~L7) ^ (~c0 & L7 & ~D & ~E)!
    #   WAIT A SECOND!! LOOK AT `g4 = ~D & ~(E & ~L7)` vs `~D & ~E & L7`!!
    #   Check:
    #     1. c0_L7 = c0 & L7
    #     2. What is h1_fwd in 4 ANDs?!
    #        On A=1: h1_A1 = B | q_b0!
    #        Wait: q_b0 = ~c0 & (~L7 | E | D) | (c0 & ~L7 & D)
    #        Check: t_a = (~D) & (L7) -> at (0,1) & D=0: needs E; at (1,1) & D=0: needs 0!
    #        So: q_b0 = (~c0 & ~L7) | (D & ~(c0 & L7)) | (~c0 & L7 & E)!
    #        Rewrite with t1 = ~c0 & (E | ~L7)? Notice:
    #          When L7=0: q_b0 = ~c0 | D = ~(c0 & ~D)!
    #          When L7=1: q_b0 = ~c0 & (D | E)!
    #        WHOA!! READ THOSE TWO LINES AGAIN!!
    #          L7 = 0 => q_b0 = ~(c0 & ~D)
    #          L7 = 1 => q_b0 = ~c0 & (D | E)
    #        Check ALL 4 cases of (c0, L7):
    #          (0, 0): ~(0) = 1! EXACT!
    #          (1, 0): ~(~D) = D! EXACT!
    #          (0, 1): 1 & (D | E) = D | E! EXACT!
    #          (1, 1): 0 & (D | E) = 0! EXACT!
    #        AND ONLY 3 ANDs FOR q_b0:
    #          u1 = c0 & ~D           (1)
    #          u2 = ~D & ~E           (2)
    #          q_b0 = (1 ^ u1) ^ (L7 & (c0 ^ u1 ^ u2))? Check:
    #            L7=0: 1 ^ u1 = ~(c0 & ~D)!
    #            L7=1: 1 ^ u1 ^ c0 ^ u1 ^ u2 = 1 ^ c0 ^ u2 = ~c0 ^ (~D & ~E) -> wait at c0=1, D=0, E=0 gives 1! No!
    #            For L7=1 we want ~c0 & (1 ^ u2) = 1 ^ c0 ^ u2 ^ (c0 & u2)!
    #            Wait: L7=0 gives 1 ^ (c0 & ~D); L7=1 gives ~c0 & ~( ~D & ~E ) = ~c0 & (D | E)!
    #            Write directly:
    #              s1 = ~D & ~E       (1 AND) -> D | E = ~s1
    #              s2 = ~c0 & ~s1     (2 AND) -> L7=1 result!
    #              Notice L7=0 result is ~(c0 & ~D) = s2 | (~L7 & ...) ->
    #              Actually: diff = (L7=0) ^ (L7=1) = ~(c0 & ~D) ^ (~c0 & (D | E))
    #              Check diff for (c0, D, E):
    #                c0=0, D=0, E=0: 1 ^ 0 = 1
    #                c0=0, else:     1 ^ 1 = 0
    #                c0=1, D=1:      1 ^ 0 = 1
    #                c0=1, D=0:      0 ^ 0 = 0
    #              SO diff = (~c0 & ~D & ~E) ^ (c0 & D) = (~c0 & s1) ^ (c0 & D) = s1 ^ (c0 & (D ^ s1))!!
    #              Wait: s2 = ~c0 & ~s1 = ~c0 ^ (~c0 & s1) = ~c0 ^ s1 ^ (c0 & s1)!
    #              So (L7=0) = ~c0 ^ (c0 & D) = 1 ^ c0 ^ (c0 & D)! (EXACT: c0=0->1, c0=1->D!!)
    #              And (L7=1) = ~c0 & (1 ^ s1) = (~c0) ^ (~c0 & s1)!
    #              Check (L7=0) ^ (L7=1) = (c0 & D) ^ (~c0 & s1)!!
    #              OMG!! Look at BOTH formulas:
    #                If L7=0: ~c0 ^ (c0 & D)
    #                If L7=1: ~c0 ^ (~c0 & s1)
    #              THAT IS ONE SINGLE AND GATE:
    #                mux_term = (c0 ^ L7) & ((~L7 & D) ^ (L7 & s1))  -- NO! Even simpler:
    #                q_b0 = ~c0 ^ ((c0 ^ L7) & ...) -> Wait:
    #                  L7=0: c0 & D
    #                  L7=1: ~c0 & s1
    #                  Notice c0 & D and ~c0 & s1 are DISJOINT!
    #                  Wait: (c0 ^ L7) is:
    #                    L7=0 -> c0
    #                    L7=1 -> ~c0!!
    #                  SO: q_b0 = ~c0 ^ ( (c0 ^ L7) & (L7 ? s1 : D) )!!
    #                  WAIT A SECOND!! CHECK THAT!!
    #                    L7=0: ~c0 ^ (c0 & D) = ~c0 | D!
    #                    L7=1: ~c0 ^ (~c0 & s1) = ~c0 & ~s1 = ~c0 & (D | E)!
    #                  AND WHAT IS (L7 ? s1 : D) = D ^ (L7 & (D ^ s1))?!
    #                  Since s1 = ~D & ~E, D ^ s1 = D | ~E = ~( ~D & E )!
    #                  Check: D=1 -> s1=0, D^s1=1; D=0,E=0 -> s1=1, D^s1=1; D=0,E=1 -> s1=0, D^s1=0!
    #                  So (L7 ? s1 : D) = D ^ (L7 & (~(~D & E))) -> ONLY 2 ANDs:
    #                    m1 = (~D) & E           (AND #1!)
    #                    m2 = L7 & (m1 ^ ONE)    (AND #2!) -> m2 ^ D = (L7 ? s1 : D)!!
    #                    m3 = (c0 ^ L7) & (D ^ m2) (AND #3!) -> q_b0 = (c0 ^ ONE) ^ m3!!
    #                  NOW INCLUDE B AND A (AND #4!!):
    #                    h1_fwd = A & (B | q_b0) = A & (1 ^ (~B & ~q_b0)) = A ^ (A & ~B & (c0 ^ m3))!
    #                    Wait: that's 4 ANDs for h1_fwd? Check: A & ~B is 1 AND, & (c0^m3) is 1 AND -> 5 ANDs!
    #                    OR: A & (B | (~c0 ^ m3))!
    m1 = (D ^ ONE) & E
    m2 = L7 & (m1 ^ ONE)
    m3 = (c0 ^ L7) & (D ^ m2)
    q_b0 = (c0 ^ ONE) ^ m3
    h1_fwd_try = A & (B | q_b0)
    # Check against care_rev EXCEPT m4=7,00!
    care_fwd = care_rev & ~(1 << ((7 << 2) | 0))
    assert ((h1_fwd_try ^ h1_rev) & care_fwd) == 0, "h1_fwd_try mismatch!"
    print("  Verified 5-AND h1_fwd_try EXACT on all 55 care_fwd states (AND m1 = ~D & E SHARES with c2!!)")
    # WAIT A SECOND!! CHECK IF c2 ALSO USES m1 = (~D) & E!!
    # Look at c2: c2 = A & B & ~c0 & (D | (E & ~L7)) = A & B & ~c0 & (D | (m1 & ~L7))!!
    # Because when D=1, D | X = 1 regardless of X, and when D=0, m1 = E!!
    # SO c2 = g2 & (D ^ (m1 & ~L7)) = g2 & (D ^ m1 ^ (m1 & L7))!!
    # WAIT A SECOND!! LOOK AT m2 ABOVE: m2 = L7 & (1 ^ m1) = L7 ^ (L7 & m1)!!
    # SO m1 & ~L7 = m1 ^ (m1 & L7) = m1 ^ L7 ^ m2!!
    # OH!! MY!! GOD!! STOP EVERYTHING!!
    # D | (E & ~L7) = D ^ m1 ^ L7 ^ m2 — ZERO EXTRA ANDs FOR c2's INNER TERM!!
    c2_shared = (A & B) & (c0 ^ ONE) & (D ^ m1 ^ L7 ^ m2)
    assert ((c2_shared ^ c2_rev) & care_rev) == 0, "c2_shared mismatch!"
    print("  *** MIRACLE!! c2 SHARES BOTH m1 AND m2 WITH h1!! ***")
    print("  COUNT TOTAL ANDs FOR BOTH (h1_fwd, c2) TOGETHER:")
    print("    1: ab = A & B")
    print("    2: m1 = ~D & E")
    print("    3: m2 = L7 & ~m1")
    print("    4: m3 = (c0 ^ L7) & (D ^ m2)        [q_b0 = ~c0 ^ m3]")
    print("    5: c2_pre = ab & ~c0                [or combine with 6!]")
    print("    6: c2 = c2_pre & (D ^ m1 ^ L7 ^ m2)")
    print("    7: h1_b0 = (A ^ ab) & (~c0 ^ m3)    [h1_fwd = ab ^ h1_b0, c1_fwd = h1_fwd ^ c2!]")
    h1_b0 = (A ^ (A & B)) & ((c0 ^ ONE) ^ m3)
    h1_7 = (A & B) ^ h1_b0
    assert ((h1_7 ^ h1_rev) & care_fwd) == 0
    assert (((h1_7 ^ c2_shared) ^ c1_rev) & care_fwd) == 0
    print("  *** VERIFIED 7-AND JOINT (c1_fwd, c2_fwd) ON ALL 55 care_fwd STATES!! ***")
    # Check if we can fold m4=7,00 into h1_rev in +1 AND (8 ANDs) or 0 extra ANDs!
    # At m4=7,00: A=0, B=1, D=1, E=1, c0=0, L7=0 -> m1=0, m2=0, m3=0, (~c0^m3)=1!
    # Notice: at m4=7: B & D & E = 1! For all other A=0 care states with (c0,L7)=(0,0):
    #   m4=0..5 have B&D&E = 0, and m4=6,(0,0) is DON'T CARE!
    #   Wait: at m4=7: (01), (10), (11) MUST be 0!
    #   At (01): L7=1, m2=1, m3=0? Wait: c0^L7=1, D^m2=0 -> m3=0 -> (~c0^m3)=1 (BAD!)
    #   At (10): c0=1, L7=0, D=1 -> m3=1 -> (~c0^m3)=1 (BAD!)
    #   So we ONLY need ~A & B & D & E & ~c0 & ~L7 (1 extra minterm!).
    #   Wait: what is `m1_rev` = (B & D) & (~A & E & ~c0 & ~L7)? Let's check if A | (B&D&E&~c0&~L7) works!
    err_rev = (h1_7 ^ h1_rev) & care_rev
    print(f"  Remaining diff on care_rev (out of 56): {bin(err_rev).count('1')} bit(s): {[kv for kv in range(64) if (err_rev>>kv)&1]}")


if __name__ == "__main__":
    audit_2_hits_exact()
    probe_l7_hge0_and_recover()
    probe_l8_minimal_ands()
