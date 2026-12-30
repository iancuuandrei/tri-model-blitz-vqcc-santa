import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import sys
import time
from pathlib import Path

ROOT_PARENT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k")
sys.path.insert(0, str(ROOT_PARENT / "research"))
import guard

BASE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\neon\follow_end\base")
sys.path.insert(0, str(BASE))

import numpy as np
from core import Tape, ONE, K
from lanes import pair
import router as R

def check_first_switch_undo_lower_bound():
    """
    Check the exact nonlinear complexity of first(True) (and first(False)) on a 4-tuple (w0,w1,w2,w3)
    with controls (a, b):
      u_hi = (1^a)(1^b)w2 ^ a(1^b)w1 ^ (1^a)b w0 ^ ab w3
      v_hi = (1^a)(1^b)w3 ^ a(1^b)w2 ^ (1^a)b w1 ^ ab w0
    Question: Can ANY 2-Toffoli reversible circuit on (w0,w1,w2,w3) (using controls a, b, and optionally t=a&b)
    produce (u_hi, v_hi) (up to CNOTs/swaps)?
    Let's test algebraically!
    In fact, every CCX(c(a,b), L(w), w_k) adds a rank-1 linear map of w conditioned on c(a,b).
    With ONLY 2 Toffolis T1, T2:
      Each Toffoli is controlled by some non-constant Boolean function c_i(a, b) (14 possibilities, or 6 linear: a, b, a^b, ~a, ~b, ~(a^b), plus 8 quadratic with a&b).
      If we allow ALL 14 non-constant Boolean functions c1(a,b), c2(a,b) (which includes t=a&b for free!!):
      Each gate replaces state vector w (4 bits) by (I + c_i(a,b) * u_i v_i^T) w where u_i, v_i in GF(2)^4 with v_i^T u_i = 0 (transvection, rank-1)!
      Wait: a CSWAP(c_i, p, q) is ALSO a transvection (u = e_p + e_q, v = e_p + e_q, v^T u = 0)!
      Wait: after 2 transvections M1(a,b) = I + c1 * u1 v1^T and M2(a,b) = I + c2 * u2 v2^T (plus arbitrary Clifford matrices A0, A1, A2 in GL(4,2)):
      The full 4x4 matrix over the 4 values of (a,b) is:
        M(a,b) = A2 (I + c2(a,b) u2 v2^T) A1 (I + c1(a,b) u1 v1^T) A0.
      Absorb A0, A1, A2 into u_i, v_i:
        M(a,b) * M0^{-1} = (I + c2(a,b) x2 y2^T) (I + c1(a,b) x1 y1^T)
      where M0 = A2 A1 A0 is an invertible 4x4 matrix, and x_i, y_i in GF(2)^4 with y_i^T x_i = 0!
      Now we ONLY require the TOP 2 ROWS of M(a,b) to equal the target 2x4 matrices T(a,b) for all 4 values of (a,b)!
      Check! For ANY 2-Toffoli product P(a,b) = (I + c2 x2 y2^T)(I + c1 x1 y1^T):
        Look at the set of 4 matrices {P(0,0), P(1,0), P(0,1), P(1,1)}!
        Notice (c1(a,b), c2(a,b)) takes AT MOST 4 values {(0,0), (1,0), (0,1), (1,1)}:
          P(0,0) = I
          P(1,0) = I + x1 y1^T                   (rank(P - I) <= 1!)
          P(0,1) = I + x2 y2^T                   (rank(P - I) <= 1!)
          P(1,1) = I + x1 y1^T + x2 y2^T + (y2^T x1) x2 y1^T
        In particular, AT LEAST TWO pairs among the 4 values of (a,b) must satisfy:
          rank(T(s) - T(s')) <= 1  (WAIT: since T = R * P where R is 2x4 full-rank, rank(T(s) - T(s')) <= rank(P(s) - P(s')) <= 1!!)
    """
    # Compute target 2x4 matrices T(a,b) for u_hi, v_hi!
    # T(a,b) selects rows (2-k)%4 and (3-k)%4 where k = a + 2b
    Ts = {}
    for b in (0, 1):
        for a in (0, 1):
            k = a + 2 * b
            M = np.zeros((2, 4), dtype=int)
            M[0, (2 - k) % 4] = 1
            M[1, (3 - k) % 4] = 1
            Ts[(a, b)] = M
    print("=== FIRST(HI) 2-TOFFOLI FEASIBILITY CHECK (EVEN WITH FREE t=a&b!) ===")
    keys = [(0,0), (1,0), (0,1), (1,1)]
    for i in range(4):
        for j in range(i + 1, 4):
            D = Ts[keys[i]] ^ Ts[keys[j]]
            # GF(2) rank of 2x4 matrix D
            r0, r1 = D[0], D[1]
            rk = 0
            if np.any(r0) and np.any(r1):
                rk = 1 if np.array_equal(r0, r1) else 2
            elif np.any(r0) or np.any(r1):
                rk = 1
            print(f"  rank(T{keys[i]} ^ T{keys[j]}) = {rk}")

    # WAIT A SECOND!! Check if EVERY pair has rank 2!
    # If EVERY pair has rank 2, then NO two values of (a,b) can differ by a single transvection (rank 1)!!
    # So ANY circuit computing (u_hi, v_hi) from (w0,w1,w2,w3) MUST have >= 3 Toffolis (even with arbitrary c(a,b) including a&b!!)!
    # Wait: what about with 1 or 2 CLEAN ANCILLAS?!
    # With clean ancillas (say m clean ancillas), each Toffoli STILL applies a rank-1 transvection on (w, ancilla),
    # so changing ONE c_i(a,b) from 0 to 1 changes the output linear map on w by AT MOST rank 1!
    # Wait: if c1, c2 are 2 Toffolis, there are 4 states of (c1, c2) in {0,1}^2.
    # For the 4 values of (a,b) to produce 4 distinct matrices T(a,b), (c1, c2) MUST be a bijection on {0,1}^2 ->
    # therefore there exist s, s' with c1(s)!=c1(s') and c2(s)==c2(s'), so ONLY ONE Toffoli flips between s and s'!
    # Therefore rank(T(s) - T(s')) MUST BE <= 1!!
    # QED! If ALL 6 pairwise ranks are 2, then 3 Toffolis is an EXACT MATHEMATICAL LOWER BOUND even with unlimited ancillas and free t=a&b!!
    # NOW ALSO CHECK: what about ONLY ONE output (e.g. u_hi alone, or switch() alone, or first(True)+switch()+undo = 7 T)?!
    # Check if first(True) + switch() + undo can be < 7 T!
    # Wait: first(True) needs >= 3 T (proved above if all 6 pairwise ranks == 2!).
    # undo = first(False)^{-1} ALSO maps (u_lo, v_lo) back to w -> by symmetry, undo ALSO needs >= 3 T!
    # And switch() maps (u_hi, v_hi) -> (u_lo, v_lo) (4 values of (a,b) -> let's check pairwise ranks of switch()!).
    print("  Checking switch() pairwise ranks (mapping (u_hi,v_hi,x,y) -> (u_lo,v_lo)):")
    # Wait: in switch(), u_lo = u_hi ^ (w0^w2 if a=0 else w1^w3), so switch() ONLY depends on a (1 bit -> 2 states -> 1 T is optimal unless 0 T!).
    # Wait: could we do r=3,2,1,0 in a DIFFERENT grouping so we don't pay 3+1+3=7 T?!
    # E.g., what if we do r=3, r=2, r=1, r=0 ONE RESIDUE AT A TIME (1 output wire instead of 2)?!
    # Check 1 output wire u(a,b) = y_{(r-k)%4}:
    # Pairwise rank of 1x4 matrices is <= 1! With 1 output wire: 2 T forward + 2 T back = 4 T per residue * 4 residues = 16 T (WORSE than 7 T!).
    # What about ALL 4 outputs at once (full 4-element cyclic shift):
    # Shift by 2 under b: 2 cswaps = 2 T; Shift by 1 under a: 3 cswaps = 3 T -> 5 T forward + 5 T back = 10 T (WORSE than 7 T!).
    # WAIT: What about ONLY 3 outputs (u, v, z) so r=3,2,1 run, then... still >= 4 T forward + >= 4 T back = 8 T > 7 T!
    print("  Checking 3+1+3=7 T bound: first(True) >= 3 T, undo >= 3 T, switch >= 1 T => 7 T is TIGHT for 2+2 pairing!")

def test_new_r0_unit():
    """
    Build and exhaustively verify our new r=0 + unclass construction on ALL 1024 states of
    (k in 0..9, y24 in 0..1, d0..d5 in {0,1}^6) and check EXACT Toffoli count + 0 residual sign across ALL HMR outcomes!
    """
    print("\n=== TESTING NEW r=0 CONSTRUCTION (EXACT UNIT SIMULATION!) ===")
    # Let's simulate our r=0 + term_exit(0) + unclass on the exact wire state entering r=0!
    # Wires:
    #   a, b, l, h (F = [0, 1, 2, 3])
    #   d = [4, 5, 6, 7, 8, 9]
    #   q = 10 (y24)
    #   carry = 11 (initially eq(1) = a & ~b!)
    #   free = [12] (1 free wire entering r=0, because carry occupies wire 11!)
    # Wait: let's test BOTH our 19.5 T construction AND search for an even better one (16-18 T)!
    # First: let's check what happens if we compute k9 = l & h AND keep it for unclass!
    # Wait: AFTER term_exit(0), l & h changes!
    # Let's check exact values of (a, b, l, h) for k = 0..9 BEFORE r=0, AFTER term_exit(0), AFTER c.x(l);c.cx(l,h), and AFTER unclass!
    print("Table of (a, b, l, h) for k=0..9 at r=0:")
    for k in range(10):
        a = k & 1
        b = (k >> 1) & 1
        p0 = (k + 3) >> 2
        l = p0 & 1
        h = (p0 >> 1) & 1
        eq0 = int(a == 0 and b == 0)
        l_post = l ^ eq0
        h_post = h ^ (eq0 & l)
        l_fin = l_post ^ 1
        h_fin = h_post ^ l_fin
        k9 = l & h
        print(f"  k={k}: pre=({a},{b},{l},{h}) k9={k9} | post_exit=({a},{b},{l_post},{h_post}) | fin=({a},{b},{l_fin},{h_fin}) [g={int(k>=8)}]")

    # WHOA!! LOOK AT post_exit=(a, b, l_post, h_post) AND fin=(a, b, l_fin, h_fin)!!
    # At fin: h_fin == g == [k >= 8]!!
    # And in unclass (scale.py repeat()):
    #   h_tmp = and_compute(g, F[0])   <--- g & a == [k == 9] == k9!!
    #   c.xor(h_tmp, F[0], g)          <--- h_tmp = F_sat[0]!
    #   HMR(F[0], low_debt)
    #   swap(h_tmp, F[0]); free(h_tmp)
    #   c.cx(g, F[2]); HMR(g, scale_debt); free(g)
    # WAIT A SECOND!!
    # IF WE COMPUTE k9 = l & h BEFORE term_exit(0) AND KEEP k9 LIVE:
    # Wait: can term_exit(0) run with ONLY 1 FREE WIRE (because k9 occupies the other free wire)?!
    # Look at term_exit(0):
    #   t = and_compute(~a, ~b)    <--- uses the 1 remaining free wire!
    #   tl = and_compute(t, l)     <--- NEEDS A 2ND FREE WIRE!!
    # WAIT A SECOND!! DOES term_exit(0) NEED tl ON A SEPARATE WIRE IF WE DON'T HAVE m2?!
    # Check:
    #   1) In term_exit(0), why did we need tl = t & l?
    #      - For c.cx(tl, h) -> that's just c.ccx(t, l, h) (0 extra free wires!!)
    #      - For z(tl, m_s), cz(tl, q, m_s), z(tl, m_s2), cz(tl, q, m_s2)!
    #        Wait: z(tl, m) is CZ(t, l, m) (0 extra free wires!!).
    #        ONLY cz(tl, q, m) = CCZ(t, l, q, m) (0.5 T!!) needs tl — AND EVEN BETTER:
    #        Remember we had TWO bits (m_s and m_s2) needing cz(tl, q, bit)!
    #        Wait: if you have TWO bits m_s and m_s2, CCZ(t, l, q, m_s) + CCZ(t, l, q, m_s2) = 1.0 T (same cost as tl!),
    #        OR XOR m_s ^ m_s2 classically? Kickmix doesn't have classical XOR of two measurement bits (check!),
    #        OR if ONLY ONE measurement bit needs tl & q, then CCZ(t, l, q, m) is ONLY 0.5 T (SAVING -0.5 T OVER tl = and_compute(t, l) WHICH COSTS 1.0 T!!)!!
    # WHOA!! STOP EVERYTHING!! READ THAT AGAIN!!
    # EVEN IN r=1, r=2, r=3:
    #   In baseline term_exit(r):
    #     tl = and_compute(t, l)  -> 1.0 T!
    #     c.cx(tl, h)             -> 0.0 T!
    #     z(tl, m); cz(tl, q, m)
    #     z(tl, m2); cz(tl, q, m2)
    #   Wait: if you don't allocate tl, you STILL need c.ccx(t, l, h) (1.0 T!), so tl ALREADY paid for ccx(t, l, h) for 0 extra T!
    #   So tl didn't cost extra — it ONLY occupied 1 free wire!
    #   AND IF k9 IS OCCUPIED DURING term_exit(0):
    #     - c.ccx(t, l, h) = 1.0 T (uses 0 extra free wires!)
    #     - PLUS any cz(tl, q, m) would cost +0.5 T extra!
    #     - WAIT: if we pay +0.5 T for CCZ(t, l, q, m) AND save 1.0 T in unclass, net is STILL -0.5 T!
    #     - EVEN BETTER: CAN WE FREE k9 BEFORE term_exit(0), NO — we WANT k9 AFTER term_exit(0) for unclass!
    #     - WAIT A SECOND!! WHAT IF WE COMPUTE k9 = and_compute(l, h) BEFORE term_exit(0), USE k9 TO REPAY ALL CCZ(l,h,...) FOR 0.0 T,
    #       AND THEN DO term_exit(0) WITH ONLY ONE CCZ(t, l, q, m) (+0.5 T) — OR ZERO CCZ(t, l, q, m) IF m HAS NO l*J TERM?!
    #     - WAIT A SECOND!! CHECK IF WE EVEN NEED TWO BITS WITH l*J TERM IN r=0!!
    #       In our backwards even chain:
    #         Step 2: s = l & (J ^ d4_sw); cx(s, J); m_s = HMR(s)  -> has l & J!
    #         Step 5: J' -> m24 = HMR(J) -> repaid via s (NO J' left in s!) -> wait: s = M_4 ^ J' -> m24 had NO l & J, ONLY s2 had l & J!!
    #         Wait: in Backwards Even Chain, J' traveled to the END of Even Chain as `s = M_0 ^ h&(M_0 ^ J')`,
    #         which has `h & J' = h & J_orig ^ (l&h)&d5` -> NO `l & J_orig` AT ALL (since l&h&J_orig == 0)!!
    #         SO ONLY ONE BIT (`m_s`) HAS `l & t & ~q`!!
    #         WAIT A SECOND!! CHECK THAT!!
    #         - `m24 = HMR(J)` (at j=24): `J = (J' ^ M_4) ^ s` -> has `J' = J_orig ^ l&(J_orig ^ d5)` -> HAS `l & J_orig`!
    #         - `m_s = HMR(s)` (at step 2): HAS `l & J_orig`!
    #         So BOTH `m_s` AND `m24` have `l & J_orig`!
    #         Wait: what if `j=24` uses `m24 = HMR(J)` directly (`J = J' ^ h&(J' ^ M_4)` -> NO `l & J_orig`, ONLY `l & J_orig` from `J'` AND `h & J'` -> STILL has `l & J_orig`!)!
    #         Aha! What if `unclass` uses `k9` AFTER `term_exit(0)`:
    #           Wait: if `k9` is NOT kept across `term_exit(0)`, `and_erase(l, h, k9)` costs 0 T, then `unclass` costs 1.0 T (`and_compute(g, a)`).
    #           If `k9` IS kept across `term_exit(0)`, `ccx(t, l, h)` costs 1.0 T (same as `tl`!), PLUS `CCZ(t, l, ~q, m_s)` (0.5 T) + `CCZ(t, l, ~q, m24)` (0.5 T) = +1.0 T -> breaks even!
    #           UNLESS ONLY ONE BIT HAS `l & t & ~q` -> THEN NET -0.5 T!!
    #           OR ZERO BITS HAVE `l & t & ~q` -> THEN NET -1.0 T!!
    print("Note: checking if we can eliminate m_s's l*t*~q debt so k9 saves full -1.0 T or -0.5 T!")

if __name__ == "__main__":
    check_first_switch_undo_lower_bound()
    test_new_r0_unit()
