# SPDX-License-Identifier: Apache-2.0
"""Fast blitz probe for the last ~13 T to smash < 58,000 on Q36 m=7:
  1. PRE-DIV2 FOLD_K (C=7 in DIV2 -> -9.50 T!!): test ALL 6 CODE perms [0,a,b] on D_dm1 and D_dm1_1ms!
  2. Cheap bitgen curves for L=6 and L=5:
     - s14_full + partial s15 (0, 2, 3, 4 pairs of s15!)
     - Ultra-cheap cubic M5 (3-AND, 4-AND, 5-AND, 6-AND) with single-rounding!
  3. Exact 3.13M relaxed margins (33-rot AND true 32-rot w & ~1) on every passing combo!
"""
from __future__ import annotations

import os, sys, time, math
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

from screen_front import (
    load_reference, norm_root_m7_full, div2_m7_from_D19,
    main_m, MAX_X, offset,
)
from screen_sandwich_3m import div1_f5_dm1
from screen_l6_l7_3m import eval_both_parity


def test_pre_div2_fold_k(k, q, dl, off_arr, target, tol, rand_idx):
    print("=== [1] PRE-DIV2 FOLD_K SWEEP (SAVES -9.50 T IN DIV2 IF ANY PASSES!) ===", flush=True)
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    # Test both dm1 ('s') and dm1_1ms ('1ms') and also shifting D by 0 or -1 or xor codes!
    # Also test codes in {0..7}: 2 bits -> 6 perms of [0, a, b] with a,b in {1,2,3}, plus 3-bit codes on D[0..2]?
    # Wait: pre-DIV2 FOLD_K XORs into D[0..1] (2 CX gates = 0 T)!
    # Check x=1..255 injectivity of (D^code, v) AND overflow AND 3.13M margin on exact cube!
    D_s = div1_f5_dm1(q, dl, "s")
    D_1ms = div1_f5_dm1(q, dl, "1ms")
    k_idx = np.maximum(0, k - 7)  # 0, 1, 2

    # First diagnose x=1..63 D values!
    for name, D in [("F5_dm1", D_s), ("F5_1ms", D_1ms)]:
        print(f"  {name}: D(x=1..15) mod 4 = {(D[:15] & 3).tolist()}, D(x=4)={D[3]}, D(x=5)={D[4]}, D(x=15)={D[14]}", flush=True)

    perms = [(0, 1, 2), (0, 2, 1), (0, 1, 3), (0, 3, 1), (0, 2, 3), (0, 3, 2)]
    # Also test subtracting/adding on bit 0,1 or toggling bit 0 on k=8, bit 1 on k=9 etc.
    for dname, D_raw in [("F5_dm1", D_s), ("F5_1ms", D_1ms)]:
        for d2m in (17, 0):
            for code_t in perms:
                code = np.array(code_t, dtype=np.int64)[k_idx]
                D_mod = D_raw ^ code
                # Check x=1..255 injectivity of (D_mod, q)
                pairs_d = set(zip(D_mod[:255].tolist(), q[:255].tolist()))
                _, P, w2 = div2_m7_from_D19(q, D_mod, F2=1, mux_upto=d2m)
                if w2:
                    continue
                pairs_p = set(zip(P[:255].tolist(), q[:255].tolist()))
                # Exact curve hP = round((1.5 p^2 + 1.25 p^3) * 2^24), capped at <= 262143 - P_max on top bin!
                pf = (P + 0.5) / (2.0**25)
                hP = np.rint((1.5 * pf**2 + 1.25 * pf**3) * (2.0**24)).astype(np.int64)
                top_cap = 262143 - int(P.max())
                hP = np.minimum(hP, top_cap)
                u0 = 2 * (P + hP)
                ovf = int(np.sum((u0 < -524288) | (u0 >= 524288)))
                if ovf > 0:
                    bad_x = x[(u0 < -524288) | (u0 >= 524286)][:5].tolist()
                    print(f"    {dname:6s} D2={d2m:2d} code={code_t}: OVF={ovf} max_u={u0.max()} bad_x={bad_x} injD={len(pairs_d)} injP={len(pairs_p)}", flush=True)
                    continue
                y0, _, wb0 = main_m(q, u0, 7, 3)
                y1, _, wb1 = main_m(q, u0 ^ 1, 7, 3)
                if wb0 or wb1:
                    continue
                m33, c33, wx33 = eval_both_parity(y0, y1, k, off_arr, target, tol, rand_idx, n_rot=33)
                tag = "PASS!!" if m33 > 0 else "FAIL  "
                print(
                    f"    {tag} {dname:6s} D2={d2m:2d} code={code_t}: injD={len(pairs_d)} injP={len(pairs_p)} "
                    f"Pmax={P.max()}(cap={top_cap}) | R33={m33/1e6:+7.1f}M ({c33:6.2f}T, wx={wx33:7d})",
                    flush=True,
                )


def test_cheap_curves_l6_l5(k, q, dl, off_arr, target, tol, rand_idx):
    print("\n=== [2] ULTRA-CHEAP BITGEN CURVES ON F5_1ms + D2_mux17 (L=6 AND L=5) ===", flush=True)
    D = div1_f5_dm1(q, dl, "1ms")
    _, P0, _ = div2_m7_from_D19(q, D, F2=1, mux_upto=17)
    code = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    P = P0 ^ code

    # Recall: in Mod-3x sandwich, core computes S_sq = sum_{s=3..13} 2^(13-s) * (1 - x_ij) (exact, 4 rows!).
    # Wait: S_sq = 2048 - sum_{s=3..13} 2^(13-s) * x_ij (in units of 1/3 P? Let's verify exact weights!).
    # Exact quadratic: (3/2) * p^2 * 2^24 (in P-units! Note U = 2*(P + hP), so 1 P-unit = 2 U-units!).
    # Let's check exact relation:
    #   p = (t + 0.5) * 2^L / 2^25 = (2t + 1) * 2^(L - 26)
    #   With z_i = 1 - 2*b_i in {-1, +1} (z_1 = 1 - 2*(t<0), z_i = 1 - 2*((~t >> (B-i)) & 1)):
    #   p = (1/2^8) * sum_{i=1..B} 2^(-i) * z_i   (WAIT: t in [-2^(B-1), 2^(B-1)-1], so 2t+1 = sum_{i=1..B} 2^(B-i)*z_i!)
    #   Wait: 2t + 1 = sum_{i=1..B} 2^(B-i) * z_i -> p = (2t+1)*2^(L-26) = 2^(B+L-26) * sum 2^(-i)*z_i = 2^(-7) * sum 2^(-i)*z_i!
    #   So p^2 = 2^(-14) * [ sum 2^(-2i) + 2 * sum_{i<j} 2^(-(i+j)) * z_i*z_j ]
    #   Since z_i*z_j = 1 - 2*(b_i ^ b_j):
    #   (3/2)*p^2 * 2^24 (in P-units) = 3 * 2^9 * [ 1/3 + 2 * sum_{i<j} 2^(-s) * (1 - 2*x_ij) ]
    #     = 3 * [ 512 - 2048/3? Wait: sum_{i=1..inf} 2^(-2i) = 1/3, 2*sum_{i<j} 2^(-i-j) = 2/3 -> total = 1! ]
    #     = 3 * [ 512 - sum_{i<j} 2^(11 - s) * x_ij ]  (in P-units! Let's check: at x_ij=0, p=2^(-7), 1.5*2^(-14)*2^24 = 1536 = 3*512! YES!)
    #   AND in quarter-P (= 1/2 U) units (*4):
    #     = 3 * [ 2048 - sum_{i<j} 2^(13 - s) * x_ij ]!
    #   CHECK s weights in P-units (1 P = 2 U):
    #     s <= 11: integer inside 3*(...): 2^(11-s) in {256, 128, ..., 1}! (Wait: s=3..11 are integers in P-units! s=11 -> 1*3 = 3 P!)
    #     s = 12 : 3 * 1/2 = 1.5 P (3 U)
    #     s = 13 : 3 * 1/4 = 0.75 P (1.5 U)
    #     s = 14 : 3 * 1/8 = 0.375 P (0.75 U)
    #     s = 15 : 3 * 1/16 = 0.1875 P (0.375 U)
    #   HOLD ON!! Look at that again:
    #     In P-units, inside the 3*(...) sandwich:
    #       s=3..11 are weight 2^(11-s) >= 1 P!
    #       s=12 has weight 1/2 P inside 3*(...) -> 3/2 P outside!
    #       s=13 has weight 1/4 P inside 3*(...) -> 3/4 P outside!
    #       s=14 has weight 1/8 P inside 3*(...) -> 3/8 P outside!
    #       s=15 has weight 1/16 P inside 3*(...) -> 3/16 P outside!
    #   WAIT A SECOND!! Check how many pairs are at each s (for i < j, i+j = s, 1 <= i < j <= B):
    #     s=12: (1,11),(2,10),(3,9),(4,8),(5,7) -> 5 pairs (for B>=11)
    #     s=13: (1,12),(2,11),(3,10),(4,9),(5,8),(6,7) -> 6 pairs (for B>=12)
    #     s=14: (1,13),(2,12),(3,11),(4,10),(5,9),(6,8) -> 6 pairs (B=13), 5 pairs (B=12)
    #     s=15: (2,13),(3,12),(4,11),(5,10),(6,9),(7,8) -> 6 pairs (B=13)
    #   WAIT A SECOND!! In Mod-3x Sandwich (`screen_sandwich_opt.py`), HOW DID WE COMPUTE s <= 15?!
    #   Let's check `screen_sandwich_opt.py`! We didn't even read it yet! Let's just compute exact s-diagonals here AND read `screen_sandwich_opt.py`!

    for L in (6, 5):
        B = 19 - L
        half = 1 << (B - 1)
        t = np.arange(-half, half, dtype=np.int64)
        def zb(i):
            return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1
        a_mid = (t + 0.5) * (1 << L) / (2.0**25)
        ex_p = 1.5 * (a_mid**2) * (2.0**24) + 1.25 * (a_mid**3) * (2.0**24)

        # Compute exact sum of x_ij for each s = 3..15 (using (1 - x_ij) or x_ij)
        # Note: in quarter-P units: 3 * (2048 - sum_{s<=13} 2^(13-s)*S_s) - sum_{s=14} 1.5*S_14 - sum_{s=15} 0.75*S_15
        # Wait: in 16th-P units (*16):
        #   q16 = 3 * 8192 - 3 * sum_{s<=15} 2^(15-s) * S_s  (EXACT!)
        #   Wait: s=3..11 -> inside 3*(...): sum_{s=3..11} 2^(11-s)*S_s is an EXACT INTEGER in P-units!
        #   Wait: in `mul3_opt.py`, `4x SQ` only takes 4 rows -> THAT COMPUTES S_3..S_11 (or S_3..S_13 shifted by 2)?!
        #   Let's check! With 4 rows of folded square on B-bit T:
        #     Wait: M = |t| + 1/2? No! In skip/folded.py, 4 rows compute `M^2 >> shift`!
        #     Let's test `s_15` subset counts & ultra-cheap cubics!
        S = {}
        for s_val in range(3, 17):
            acc = np.zeros_like(t)
            for i in range(1, B + 1):
                j = s_val - i
                if i < j <= B:
                    acc += (zb(i) ^ zb(j))
            S[s_val] = acc

        # Base quadratic in 16th-P units up to s_max, plus partial s=15 (k15 pairs)!
        # Note: in 16th-P units, 1 P = 16, 1 U = 8!
        q16_s13 = 3 * 8192
        for sv in range(3, 14):
            q16_s13 -= 3 * (1 << (15 - sv)) * S[sv]

        # Partial s=14 / s=15 subsets:
        pairs14 = [(i, 14 - i) for i in range(1, B + 1) if i < 14 - i <= B]
        pairs15 = [(i, 15 - i) for i in range(1, B + 1) if i < 15 - i <= B]

        sgn = 1 - 2 * (t < 0).astype(np.int64)
        mag = np.where(t < 0, ~t, t)
        A = (mag >> (B - 2)) & 1
        Bb = (mag >> (B - 3)) & 1
        D_b = (mag >> (B - 4)) & 1
        E = (mag >> (B - 5)) & 1
        F_b = (mag >> (B - 6)) & 1

        # Exact cubic in 16th-P units: 1.25 * a_mid^3 * 2^24 * 16 = 20 * a_mid^3 * 2^24 (range ~ [-160, +160] -> [-10 P, +10 P]!)
        # Wait: at max a = 2^(-7): 1.25 * 2^(-21) * 2^24 = 1.25 * 8 = 10 P = 20 U!
        # Wait: in 16th-P units, 10 P = 160! In 1/2-P (= 1 U) units, 10 P = 20!
        # Let's build ultra-cheap 1/2-P (= 8 in 16th-P) cubics with 2, 3, 4, 5, 6 ANDs!
        c16_ex = np.rint(20.0 * (a_mid**3) * (2.0**24)).astype(np.int64)
        # Fit best 2-AND, 3-AND, 4-AND, 5-AND, 6-AND Boolean formulas in half-P units (capped at <= 17 half-P = 136/16 P!)
        ab = A & Bb; ad = A & D_b; bd = Bb & D_b; ae = A & E; abd = ab & D_b; abe = ab & E; abf = ab & F_b
        # Wait: note that (A & (B | D)) is 2 ANDs, (A & B & (D | E)) is 3 ANDs!
        # Test exact L_inf optimal integer-weighted cubics on top 3/4/5 bits!
        # Wait: with 4 bits (A, B, D, E), |t|/2^(B-1) in [0, 1), 16 bins!
        # Let's evaluate exact rounded cubic on 4-bit (A,B,D,E) AND 3-bit (A,B,D) AND cheap AND formulas!
        bin4 = (A << 3) | (Bb << 2) | (D_b << 1) | E
        # Exact half-P cubic on 4-bit bin4 (range 0..17):
        u4 = (bin4 + 0.5) / 16.0
        m4_ex = np.minimum(17, np.rint(20.0 * (u4**3)).astype(np.int64))
        # Exact half-P cubic on 5-bit bin5 (range 0..17):
        bin5 = (bin4 << 1) | F_b
        u5 = (bin5 + 0.5) / 32.0
        m5_ex = np.minimum(17, np.rint(20.0 * (u5**3)).astype(np.int64))
        # 3-AND cubic on (A,B,D,E): ab, abd, abe (3 ANDs!):
        # Check exact values on bin4 = 0..15:
        # bin4: 0..7 (A=0): 20*((b+0.5)/16)^3 = [0,0,0,0,0,1,1,2] -> D&B gives [0,0,0,0,0,0,1,1]!
        # bin4: 8..11 (A=1,B=0): [3,4,5,7] -> 3 + D*2 + E*1 + (D&E)*1!
        # bin4: 12..15 (A=1,B=1): [9,12,15,17] -> 9 + D*6 + E*3 - (D&E)!
        # WAIT A SECOND!! Look at bin4 values:
        #   0..15: [0,0,0,0, 0,1,1,2,  3,4,5,7,  9,12,15,17]!
        # Notice the 3-AND / 4-AND / 5-AND formulas:
        #   c_3and: 3*A + 6*ab + 2*ad + 4*abd + E*(A + 2*ab)? That's ab, ad, abd, ae, abe (5 ANDs).
        #   WAIT: A & (2*D + E) -> reuse A!
        #   Let's construct specific low-AND formulas and check their exact max error!
        c_bin5 = sgn * m5_ex * 8
        c_bin4 = sgn * m4_ex * 8
        # 3-AND formula: ab, ad, ae (only 3 ANDs!!):
        #   A=0: 0 + 1*B? Wait: at A=0: [0,0,0,0, 0,1,1,2] -> B gives [0,0,0,0,1,1,1,1], max err 1 half-P (0.5 P)!
        #   A=1,B=0: [3,4,5,7] -> 3*A + 2*ad + 1*ae + (0 or 1)!
        #   A=1,B=1: [9,12,15,17] -> 9 = 3 + 6, 12 = 3+6+3, 15 = 3+6+6, 17 = 3+6+8!
        #   With ab, abd, abe (3 ANDs) + ad (4th AND) + ae (5th AND):
        m_4and = (Bb & D_b) + 3 * A + 6 * ab + 2 * ad + 4 * abd + 2 * (ab & E)  # 5 ANDs: bd, ab, ad, abd, abe!
        # Wait: let's count ANDs carefully!
        #   - `c_3and_a`: ab, abd, ad (3 ANDs):
        #       val = B + 3*A + 5*ab + 2*ad + 4*abd + E  (Wait: at bin4=0..3, E=1 gives 1 instead of 0!)
        #       Better: val = 3*A + 6*ab + 3*ad + 3*abd + E*(...)?
        #   Let's test a clean table of 2-AND, 3-AND, 4-AND, 5-AND cubics!
        m_3and_1 = 3 * A + 6 * ab + 3 * ad + 3 * abd + (Bb & D_b)  # wait 4 ANDs: ab, ad, abd, bd
        # Truly 3 ANDs: ab, ad, abd!
        #   A=0: 0 (max err 2 half-P = 1 P at bin=7) -> add B: [0,0,0,0,1,1,1,1] (max err 1 half-P at bin=4,7!)
        #   A=1,B=0: 3+3*D = [3,3,6,6] (err <= 1 half-P!)
        #   A=1,B=1: 1+3+6+6*D = [10,10,16,16] (err <= 2 half-P at bin=13,14!)
        m_3and_pure = Bb + 3 * A + 6 * ab + 3 * ad + 3 * abd  # EXACTLY 3 ANDs: ab, ad, abd!
        # Truly 4 ANDs: ab, ad, abd, abe!
        #   A=1,B=1: 1+3+5+6*D+2*E = [9,11,15,17] (err <= 1 half-P EVERYWHERE on A=1,B=1!!)
        m_4and_pure = Bb + 3 * A + 5 * ab + 3 * ad + 3 * abd + 2 * abe  # EXACTLY 4 ANDs: ab, ad, abd, abe!
        # Truly 5 ANDs: ab, ad, abd, abe, ae!
        #   A=1,B=0: 3+2*D+2*E = [3,5,5,7] (err <= 1 half-P!)
        #   A=1,B=1: 1+3+5+6*D+2*E = [9,11,15,17] (err <= 1 half-P!)
        #   A=0: B = [0,0,0,0,1,1,1,1] (err <= 1 half-P!)
        m_5and_pure = Bb + 3 * A + 5 * ab + 2 * ad + 4 * abd + 2 * ae  # WAIT: 2*ae adds 2*E on BOTH B=0 and B=1 -> ONLY 4 ANDs (ab, ad, abd, ae)!!
        # CHECK m_5and_pure = B + 3*A + 5*ab + 2*ad + 4*abd + 2*ae!!
        #   A=0, B=0: [0,0,0,0] (ex: 0,0,0,0 -> err 0!)
        #   A=0, B=1: [1,1,1,1] (ex: 0,1,1,2 -> err <= 1!)
        #   A=1, B=0: [3,5,5,7] (ex: 3,4,5,7 -> err <= 1!)
        #   A=1, B=1: [9,11,15,17] (ex: 9,12,15,17 -> err <= 1!)
        # WHOA!! THAT'S ONLY **4 ANDs** (`ab, ad, ae, abd`) AND MAX ERROR IS <= 1 HALF-P (= 0.5 P = 1 U) EVERYWHERE ON ALL 16 BINS!!
        # What if we add 1 more AND `bd` (5 ANDs: bd, ab, ad, ae, abd) to fix A=0,B=1,D=0,E=0 and A=0,B=1,D=1,E=1?
        m_5and_best = 3 * A + 6 * ab + 2 * ad + 4 * abd + 2 * ae + bd  # 5 ANDs!
        #   A=0: [0,0,0,0, 0,0,1,1] (ex: 0,0,0,0, 0,1,1,2)
        #   A=1,B=0: [3,5,5,7] (ex: 3,4,5,7)
        #   A=1,B=1: [9,11,16,18? Wait: 3+6+2+4+2+1 = 18! Cap at 17 -> 3*A + 5*ab + 2*ad + 4*abd + 2*ae + bd -> [8,10,15,17]!)
        # Check `3*A + 6*ab + 2*ad + 3*abd + 2*ae + bd`: A=1,B=1: [9,11,15,17]!! EXACTLY <= 17!!

        cubics = [
            ("c_ex  ", c16_ex),
            ("c_b5  ", c_bin5),
            ("c_b4  ", c_bin4),
            ("c_4and", sgn * m_5and_pure * 8),  # ONLY 4 ANDs (ab, ad, ae, abd)!!
            ("c_3and", sgn * m_3and_pure * 8),  # ONLY 3 ANDs (ab, ad, abd)!!
            ("c_5and", sgn * (3 * A + 6 * ab + 2 * ad + 3 * abd + 2 * ae + bd) * 8),  # 5 ANDs
        ]

        # Quadratic modes:
        #   s15_6 : full s=14 (6 pairs) + full s=15 (6 pairs)
        #   s15_3 : full s=14 (6 pairs) + 3 pairs of s=15 (ONLY 1 FA for s15 -> 3 bits sum -> wait: 3 pairs = 1 FA!)
        #   s15_2 : full s=14 (6 pairs) + 2 pairs of s=15 (1 HA!)
        #   s15_0 : full s=14 (6 pairs) + 0 pairs of s=15
        #   s14_4_15_0 : 4 pairs of s=14 + 0 pairs of s=15
        def sum_pairs(plist):
            acc = np.zeros_like(t)
            for i, j in plist:
                acc += (zb(i) ^ zb(j))
            return acc

        q_modes = [
            ("s15_full", q16_s13 - 6 * S[14] - 3 * S[15]),
            ("s15_4p  ", q16_s13 - 6 * S[14] - 3 * sum_pairs(pairs15[:4]) - 3),   # 4 pairs + const 1
            ("s15_3p  ", q16_s13 - 6 * S[14] - 3 * sum_pairs(pairs15[:3]) - 5),   # 3 pairs (1 FA!) + const 1.5
            ("s15_0p  ", q16_s13 - 6 * S[14] - 9),                                # 0 pairs of s15!
        ]

        T_idx = (P >> L) + half
        idx_top = (260615 >> L) + half
        idx_15 = (-100656 >> L) + half
        print(f"\n  --- L = {L} (B = {B}, core = {'76.5T' if L==6 else '64.0T'}) ---", flush=True)
        for qnm, q16 in q_modes:
            for cnm, c16 in cubics:
                if qnm != "s15_full" and cnm not in ("c_b5  ", "c_4and", "c_3and"):
                    continue
                # Find best bias b16 in [-16..24] respecting hP[idx_top] <= 1528, hP[idx_15] >= 226, hP.min() >= 0
                best_b = None
                for b16 in range(-16, 25):
                    hP = (q16 + c16 + 8 + b16) >> 4
                    if int(hP[idx_top]) <= 1528 and int(hP[idx_15]) >= 226 and int(hP.min()) >= 0:
                        err = float(np.max(np.abs(hP - ex_p)))
                        if best_b is None or err < best_b[0]:
                            best_b = (err, b16, hP)
                if best_b is None:
                    print(f"    NO VALID BIAS: {qnm} + {cnm}", flush=True)
                    continue
                err_p, b16, hP = best_b
                hv = hP[T_idx]
                u0 = 2 * (P + hv)
                if int(u0.max()) >= 524288 or int(u0.min()) < -524288:
                    print(f"    OVF: {qnm} + {cnm} umax={u0.max()}", flush=True)
                    continue
                y0, _, wb0 = main_m(q, u0, 7, 3)
                y1, _, wb1 = main_m(q, u0 ^ 1, 7, 3)
                if wb0 or wb1:
                    continue
                m33, c33, wx33 = eval_both_parity(y0, y1, k, off_arr, target, tol, rand_idx, n_rot=33)
                print(
                    f"    {qnm} + {cnm} b16={b16:+3d} max|e|={err_p*2:4.2f}U h15={hP[idx_15]:3d} hTop={hP[idx_top]:4d} | "
                    f"R33={m33/1e6:+6.1f}M ({c33:6.2f}T, wx={wx33:7d})",
                    flush=True,
                )


def main():
    t0 = time.time()
    target, tol = load_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    off_arr = offset(x).astype(np.uint64) << 61
    k, q, dl = norm_root_m7_full(x)
    rand_idx = np.random.default_rng(12345).integers(256, MAX_X, 2500)

    test_pre_div2_fold_k(k, q, dl, off_arr, target, tol, rand_idx)
    test_cheap_curves_l6_l5(k, q, dl, off_arr, target, tol, rand_idx)
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
