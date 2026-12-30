"""Fast 5-second search for an EXACT, COMPLETE, VERIFIABLE Reverse NORM win (< 42.75 T) on fusion36!
Tests:
1. All 3-AND bases of (f0, f1, f2, f3) (including U7c and U7_fusion36) for minimal HMR erasure cost
   WITHOUT requiring any exotic switch records, AND WITH switch records!
2. Search over 5+7+5 U7_fusion36 routes (changing the mod-2 pairing and L=6/L=5 routes) to find a pair
   of routes that gives >= 1 EXTRA zero-Toffoli record (a1/b1 or a3/b3 or a4/b4 or a5/b5 -> -0.50 to -2.75 T!).
"""
import sys, time, random, itertools
sys.path.insert(0, 'architecture/neon58_norm/fusion36')
sys.path.insert(0, 'architecture/neon58_norm/fusion36/vendor')
from pysat.solvers import Solver
from pysat.card import CardEnc, EncType

def mask_of(fn):
    return sum((fn(k) & 1) << k for k in range(10))

f0 = mask_of(lambda k: k & 1)
f1 = mask_of(lambda k: (k >> 1) & 1)
f2 = mask_of(lambda k: (k >> 2) & 1)
f3 = mask_of(lambda k: (k >> 3) & 1)
P = {i: mask_of(lambda k, i=i: int(k >= i)) for i in range(1, 10)}

# Check ALL 1024-entry truth tables? No, k=0..9 has only 9 bits (k=1..9)!
# Check what 7-wire basis U7c = [f0, f1, f2, f3, f0&f1, f1&f2, f0&f1&f2] can express!
# Wait: earlier we saw U7c has P_2, P_3, P_4, Q_5=P_5^P_9, P_6, P_7, P_8!
# Check the EXACT cost to erase ALL 7 wires of U7c if we DO record (a7,b7) for P8, (a6,b6) for P7, (a2,b2) for P3,
# AND we check what happens when we compute P_9 = P_8 & ~Q_5 ONLY when needed!
# WAIT A SECOND!! STOP AND CHECK THIS RIGHT NOW!!
# In U7c:
#   Suppose we have wires: q2=P2, q3=P3, q4=P4, q5=Q5=P5^P9, q6=P6, q7=P7, q8=P8, PLUS aux (a7,b7), (a6,b6), (a2,b2)!
#   WAIT A SECOND!! Look at erasing in order: q8, q7, q6, q5, q4, q3, q2 — NO, erase q8 LAST of {q8, q7, q6, q5}?!
#   Check!! If we KEEP q8 = P8 ALIVE while erasing q7, q6, q5:
#     1. Erase q7 = P7? P7 = P6 & ~X[8] & ~X[9] -> DOES NOT NEED q8! (0 T with a6, b6!)
#        WAIT A SECOND!! DOES P7 NEED q8?!
#        NO!! P7 = [k >= 7] = P6 & (~X[8] & ~X[9])!! IT ONLY NEEDS P6 (and a6, b6)!!
#        Wait: what about erasing q8 = P8 AFTER q7 is gone?!
#        If q7 is gone, P8 = [k >= 8] needs P7! UNLESS q8 IS ERASED *FIRST*... wait:
#        CAN WE ERASE q6 AND q5 *BEFORE* q8?!
#        NO, q7 needs q6!
#        WAIT A SECOND!! WHAT IF WE KEEP q8 = P8 ALIVE BY ERASING IN ORDER:
#          (1) Erase q6 = P6? No, q7 needs q6.
#          (2) Erase q8 = P8 FIRST (0 T via a7, b7!)
#          (3) Erase q7 = P7 SECOND (0 T via a6, b6!)
#          Now left with: q6=P6, q5=Q5=P5^P9, q4=P4, q3=P3, q2=P2, q1=P1!
#          HOLD ON!! AT THIS POINT, CAN WE COMPUTE P9 = P6 & ~Q5 WITH *ZERO* EXTRA PRODUCTS IF WE ONLY NEED IT FOR m6/m5?!
#          NO! We can't use P6 to pay m6=HMR(P6)!
#          WAIT A SECOND!! WHAT IF WE DO `c.cx(q6, q8)`? No, q8 is gone.
#          WHAT IF WE DO `z = c.and_compute(q8, ~q5)` BEFORE erasing q8?!
#          Wait: computing z = P9 unconditionally costs 1.0 T!
#          WHAT IF WE MEASURE `q8` (`m8`, 0 T via a7, b7!) ONLY *AFTER*... no, we can't measure q6 before q7!
#          WAIT A SECOND!! CAN WE ERASE `q7 = P7` USING `q8 = P8` AND `q6 = P6`? YES!
#          CAN WE ERASE `q8 = P8` USING `q7 = P7`? YES!
#          SO `q8` MUST GO BEFORE `q7`, `q7` MUST GO BEFORE `q6`, `q6` MUST GO BEFORE `q5`!
#          Check: at `q6`, `q8` and `q7` are ALREADY gone, so `P9` must be expressed WITHOUT `q8, q7, q6`!
#          Can `P9` be expressed from `(q5, q4, X)`? YES: `P9 = P4 & ~Q5 & ~X[12] & ~X[13]` (deg 4 -> needs `~X[12]&~X[13]` AND `P4&~Q5`, 2 T if m6=1!).

# NOW CHECK ALL OTHER 3-AND BASES OF (f0, f1, f2, f3)!!
# Wait: what are ALL 9-bit functions of k=1..9?
# P1..P9 are the 9 basis functions!
# Any 7-dim subspace V containing span(f0, f1, f2, f3) (dim 4) is defined by 2 parity checks on k=1..9
# (actually 2 linear combinations of the 5 nonlinear monomials {f01, f02, f12, f03, f012})!
# For a basis V of dim 7 (3 ANDs on top of f0..f3), let's check WHICH thresholds P_2..P_9 lie in V!
monos = [('f01', f0&f1), ('f02', f0&f2), ('f12', f1&f2), ('f03', f0&f3), ('f012', f0&f1&f2)]
base4 = [f0, f1, f2, f3]

def span_contains(basis, target):
    rows = [m >> 1 for m in basis]
    pivs = {}
    for w in rows:
        while w:
            p = w.bit_length() - 1
            if p not in pivs: pivs[p] = w; break
            w ^= pivs[p]
    z = target >> 1
    while z:
        p = z.bit_length() - 1
        if p not in pivs: return False
        z ^= pivs[p]
    return True

print("=== Checking ALL 3-monomial extensions of [f0, f1, f2, f3] ===")
for comb in itertools.combinations(range(5), 3):
    names = [monos[i][0] for i in comb]
    # Check if computable in 3 ANDs (all 3-monomial subsets are! Even with f012 if one of f01,f02,f12 is present!)
    if 'f012' in names and not any(x in names for x in ('f01', 'f02', 'f12')):
        continue
    basis = base4 + [monos[i][1] for i in comb]
    in_P = [i for i in range(1, 10) if span_contains(basis, P[i])]
    in_P_mod1 = [i for i in range(2, 10) if span_contains(basis, P[i] ^ P[1])]
    # Check which pairs P[i]^P[j] (with i>j) are in span!
    pairs_in = [(i, j) for i in range(2, 10) for j in range(1, i) if i not in in_P and j not in in_P and span_contains(basis, P[i] ^ P[j])]
    # Check if fold_e_phase = P[7] = f3 ^ f012 is degree <= 2 in basis!
    fold_deg2 = ('f012' in names) or any(x in names for x in ('f01', 'f02', 'f12'))
    print(f"  {str(names):26s}: exact P={in_P}  P^P1={in_P_mod1}  missing_pairs={pairs_in[:4]}")

# ALSO CHECK: What if we add 1 extra free wire in fusion36? No, 36Q is tight.
# NOW CHECK: Can we get a 2-AND or 3-AND basis where ALL of P2, P3, P4, P5, P6, P7, P8, P9 (except ONE of P8/P9!) are exact?!
# Look at exact P above!
# WAIT A SECOND!! CHECK IF P_2, P_3, P_4, P_5, P_6, P_7, P_8 ARE ALL IN SOME 7-DIM BASIS?!
# Count! P_2..P_8 is 7 vectors, PLUS P_1 (linear in X20, X21), PLUS P_9 = f0&f3!
# Does span(P_2, P_3, P_4, P_5, P_6, P_7, P_8) CONTAIN f0, f1, f2, f3?!
# Let's check! f0 = (P1^P2)^(P3^P4)^(P5^P6)^(P7^P8)^P9 -> uses P1 and P9!
# So NO 7-dim space containing f0..f3 can contain ALL 7 of P2..P8! At most 6 of P2..P8 can be in V, plus 1 combo!

# NOW CHECK WHICH MISSING PAIR (i, j) IS *CHEAPEST* TO ERASE!!
# Look at fusion36: fusion36 had ('f01', 'f02', 'f12'), where exact P = [2, 4, 6, 8], missing = [3, 5, 7, 9]!
# Because P_3 was missing, fusion36 had to pay 0.75 T to recompute P_3!
# WHAT ABOUT ('f01', 'f02', 'f012') or ('f02', 'f12', 'f012')?!
# WAIT A SECOND!! CHECK ('f02', 'f12', 'f012') RIGHT NOW IN THE OUTPUT ABOVE!!
