"""Scratch Exp 2c: Search for strictly smaller zero-supported shift networks (beating butterfly 17 for L=11, 15 for L=10)
AND analyze exact reverse NORM HMR + CREDIT-chain schedules!
"""
import random
from collections import deque

def can_route_k(L, k, edges):
    start = tuple(list(range(L - k)) + [-1] * k)
    goal = tuple([-1] * k + list(range(L - k)))
    # Fast BFS/DP over states? Too large if unrestricted; instead check per-edge greedy or exact for small L!
    states = {start}
    for a, b in edges:
        nxt = set(states)
        for st in states:
            if st[a] != st[b]:
                ls = list(st)
                ls[a], ls[b] = ls[b], ls[a]
                nxt.add(tuple(ls))
        states = nxt
    return goal in states

# First check L=6, K=5: butterfly = 7. Can 6 swaps work?
# Wait: for k=1, (0,1,2,3,4,-)->(-,0,1,2,3,4) requires at least 5 swaps!
# Let's check exact minimum for L=3,4,5,6 by checking structured / random + hill-climbing networks!
# Actually, let's check a super neat theoretical question:
# In ANY zero-supported shift network on L wires for k in 0..K:
# Consider the bipartite/stage view: can an ARBITRARY stage order or non-power-of-2 stride beat butterfly(11,10)=17?
# Test ALL stride-based networks (s_1, s_2, s_3, s_4) where stage r swaps disjoint pairs at distance s_r!
def test_strides(L, K):
    # A stage of stride d with phase mask: choose maximal set of disjoint pairs (i, i+d) in 0..L-1!
    # Wait: in a butterfly, stages are (1, 2, 4, 8). What about (1, 2, 3, 5) or (1, 3, 2, 6) or (2, 1, 4, 8)?
    # Even simpler: check if ANY 3-stage or 4-stage network of disjoint matchings on L=6 has <= 6 swaps,
    # or on L=8 has <= 11 swaps!
    # For L=6, max matching has 3 edges; 2 stages = 6 edges. Can 2 matchings route k=0..5 on L=6?!
    # No, 2 matchings -> each vertex has <= 2^2 = 4 destinations, cannot reach 6 destinations (0..5)!
    # So L=6 NEEDS at least 3 stages (3 matchings)!
    # With 3 stages on L=6: could total edges be 6 (e.g. 2+2+2)?
    # Wait: if total edges = 6, for k=1 we need 5 swaps (at most 1 edge unused), for k=5 we need 0->5.
    # Let's check ALL 3-matching combinations of total size 6 on L=6!
    all_edges = [(a, b) for a in range(6) for b in range(a + 1, 6)]
    # Generate all matchings of size 1, 2, 3 on 6 vertices
    matchings = {1: [], 2: [], 3: []}
    for i, e1 in enumerate(all_edges):
        matchings[1].append((e1,))
        for j in range(i + 1, len(all_edges)):
            e2 = all_edges[j]
            if set(e1) & set(e2): continue
            matchings[2].append((e1, e2))
            for k in range(j + 1, len(all_edges)):
                e3 = all_edges[k]
                if (set(e1) | set(e2)) & set(e3): continue
                matchings[3].append((e1, e2, e3))
    print(f"L=6 matchings: s1={len(matchings[1])}, s2={len(matchings[2])}, s3={len(matchings[3])}")
    # Check 2+2+2 = 6, 3+2+1 = 6, 3+1+2 = 6, 2+3+1 = 6, 2+1+3 = 6, 1+3+2 = 6, 1+2+3 = 6!
    # Notice: for k=1, ALL 6 vertices must have degree >= 1 (0 moves out, 5 moves in, 1..4 move in&out),
    # and in fact 5 edges must be used -> total edges = 6 means at least 5 edges used for k=1!
    # Check if 0 can reach 5, 4, 3, 2, 1, 0 in 3 matchings of size (a,b,c) with a+b+c = 6!
    # Wait: in 3 matchings, 0 can reach at most 2^3 = 8 vertices ONLY if 0 is in ALL 3 matchings (degree 3)!
    # If 0 has degree 2, 0 reaches at most 4 vertices (CANNOT reach all 6 positions 0..5!).
    # Same for 5 (must be reached from 0,1,2,3,4,5? No, 5 only needs to receive 5,4,3,2,1,0 = 6 distinct items -> degree >= 3!).
    # Wait: vertex 0 must reach 6 positions -> degree(0) >= 3!
    # Vertex 5 must receive 6 items -> degree(5) >= 3!
    # Vertex 1 must reach 5 positions (1,2,3,4,5) -> degree(1) >= 3!
    # Vertex 4 must receive 5 items (4,3,2,1,0) -> degree(4) >= 3!
    # Vertex 2 must reach 4 positions (2,3,4,5) -> degree(2) >= 2!
    # Vertex 3 must receive 4 items (3,2,1,0) -> degree(3) >= 2!
    # SUM OF DEGREES >= 3 + 3 + 3 + 3 + 2 + 2 = 16 -> AT LEAST 8 EDGES?!
    # WAIT A SECOND!! WHY DID BUTTERFLY(6, 5) ONLY HAVE **7** EDGES (SUM OF DEGREES = 14)??!!
    # CHECK THE DEGREES OF BUTTERFLY(6, 5) RIGHT NOW!!
    print("\n=== DEGREE LOWER BOUND CHECK ON BUTTERFLY(L, L-1) ===")
    for L in (4, 5, 6, 7, 8, 9, 10, 11):
        K = L - 1
        nst = max(1, K.bit_length())
        raw = []
        for j in range(nst):
            d = 1 << j
            for p in range(L):
                q = p + d
                if (p & d) == 0 and q < L:
                    m = 1 << j
                    truth = sum((((k >> j) & 1) ^ int((p % m) < (k % m))) << k for k in range(K + 1))
                    raw.append([j, p, q, truth, False])
        for k in range(K + 1):
            st = list(range(L - k)) + [None] * k
            for op in raw:
                if (op[3] >> k) & 1:
                    a, b = op[1], op[2]
                    if st[a] is not None or st[b] is not None: op[4] = True
                    st[a], st[b] = st[b], st[a]
        live = [(op[1], op[2]) for op in raw if op[4]]
        deg = [0] * L
        for a, b in live: deg[a] += 1; deg[b] += 1
        # Wait: why can a vertex with degree 2 reach 4+ positions? Because swaps happen IN SEQUENCE,
        # NOT just in 2 matchings! If 0 swaps with 1, then 1 swaps with 3, then 3 swaps with 5, 0's degree is 1,
        # yet 0 can reach {0, 1, 3, 5}! So degree(0) doesn't bound reachable set!
        print(f"  L={L:2d}: |E|={len(live):2d}, degs={deg}, sum_deg={sum(deg)}")

test_strides(6, 5)

# WAIT A SECOND!! WHAT ABOUT A NON-STAGE (SEQUENTIAL / BARREL-HYBRID) SHIFT NETWORK FOR L=11?!
# Check: For k=1 on L=11, (0,1,2,...,9,-) -> (-,0,1,...,9) has 10 elements moving -> AT LEAST 10 swaps!
# For ANY shift k, every element i in 0..L-1-k has a path from i to i+k.
# Wait: Can we test via SAT / ILP / backtracking if L=6, K=5 has a 6-swap network?
# Let's check using a fast directed-path check or random search on L=6!
def test_L6_6swaps():
    # In 6 swaps, for k=1 (10 items? no, 5 items: 0->1,1->2,2->3,3->4,4->5),
    # AT LEAST 5 swaps must fire! A single spanning tree of 5 edges on {0..5} routes k=1!
    # Wait: the ONLY 5-edge sequence routing (0,1,2,3,4,-)->(-,0,1,2,3,4) is (4,5),(3,4),(2,3),(1,2),(0,1)
    # OR wait: could another 5-edge sequence route k=1?
    # Let's check ALL 5-edge sequences routing k=1 on L=6? Even faster: reverse from goal (-,0,1,2,3,4) to (0,1,2,3,4,-)!
    # Each swap reduces the number of misplaced items by at most 1 (except swapping two items into their final spots = 2,
    # impossible since goal is a single 6-cycle (0 1 2 3 4 5) which has permutation distance = 5 transpositions!).
    # Wait: a 6-cycle has Cayley distance 5, and EVERY 5-transposition factorization of a 6-cycle is a tree!
    # Let's check if ANY 6-swap sequence routes k=1..5 on L=6 by inserting 1 extra edge into any of the ~6^4 trees?
    # Better: just do a quick randomized local search / simulated annealing for L=6 (target 6), L=8 (target 11), L=11 (target <=16)!
    pass

# Wait: FIRST check our algebraic reverse NORM identity P[3] == ((P[2]^P[10]) & z3) ^ P[10] AND check ALL other
# ways to cut reverse NORM!
print("\n=== CHECK ALL REVERSE NORM OPTIMIZATIONS ===")
# Look closely at norm_root.py reverse NORM (43.25 T):
#   1. _recreate_excess_P(F): 4 ANDs (p6, p5, p3, p7)
#   2. reversed(NET11) on even AND odd lanes: 34 CSWAPs (17 + 17)
#   3. HMR uncompute of P_u[2..9]: 5.25 T
#      Using our identity P[3] = ((P[2]^P[10]) & z3) ^ P[10]:
#        - m9..m4: 6 * 0.5 = 3.00 T (wait: keep P_u[9] until m3 and m2 pay P[10]!)
#        - m3 (pays z3 using P_u[2]): 0.50 T
#        - m2 (pays z2 using P_u[1]): 0.50 T
#        - pay m3*P[10] using P_u[9] + CREDIT m2: 0.50 T
#        - pay m2*P[10] using P_u[9] (inhibited by m3): 0.25 T
#        Total HMR = 3.00 + 0.50 + 0.50 + 0.50 + 0.25 = 4.75 T (saves 0.50 T!)
# WAIT A SECOND!! CAN WE ALSO SAVE ON P_u[9]..P_u[4] OR ON _recreate_excess_P (4 ANDs)?!
# Check: What if in _recreate_excess_P we DO NOT recreate p7 (only 3 ANDs)?
# Look at NET11 in exp2:
#   Which P[t] appear in NET11?
#   stage 0: f0 (0 nonlin)
#   stage 1: f1, f0^f1 (0 nonlin)
#   stage 2: (0,4): f0^f1^f0*f1^f2 [uses f0*f1]; (1,5): f1^f2 [lin]; (2,6): f0*f1^f2 [uses f0*f1]; (3,7): f2 [lin]
#            --> ONLY 1 NONLINEAR BIT (f0*f1) NEEDED FOR STAGES 0, 1, 2 (14 of 17 swaps)!!
#   stage 3: (0,8): P1^P9; (1,9): P2^P10; (2,10): P3!
#            --> ONLY 3 CONTROLS FOR STAGE 3 (3 swaps per lane = 6 CSWAPs total)!
#            WAIT A SECOND!! STOP EVERYTHING!! READ WHAT I JUST PRINTED!!
#            In stage 3 (the FIRST stage of reversed(NET11)!):
#              - (2, 10) uses P3 = f3 ^ f2 ^ (~f2 & f1 & f0)
#              - (1,  9) uses P2^P10 = f1 ^ f2 ^ f1*f2 ^ f3   (ONLY 1 AND: f1*f2!!)
#              - (0,  8) uses P1^P9  = f0 ^ f1 ^ f2 ^ f3 ^ f0*f1 ^ f0*f2 ^ f1*f2 ^ f0*f1*f2!
#            Count nonlinear terms of ALL 3 stage-3 controls + stage-2 control (f0*f1):
#              1) a = f0 & f1
#              2) b = f1 & f2
#              3) c = f0 & f2   (or (~f1 & f0) & f2)
#              4) d = a & f2
#            Still 4 ANDs (Wait: is there a 3-AND circuit for those 4 functions?! Let's check!)
#            Wait: In GF(2), the 4 controls are:
#              g1 = f0*f1              (deg 2)
#              g2 = f1*f2              (deg 2)
#              g3 = f0*f1*f2           (deg 3)
#              g4 = f0*f2              (deg 2)
#            Wait: Can you compute {g1, g2, g1^g2^g3^g4, g1^g3} (3 outputs of stage 3 + g1 of stage 2) in 3 ANDs?!
#            Check! Outputs needed modulo linear(1, f0, f1, f2, f3):
#              y1 = f0*f1                    (for (0,4) and (2,6))
#              y2 = f1*f2                    (for (1,9))
#              y3 = f0*f1 + f0*f1*f2 = f0*f1*(1^f2)   (for (2,10))
#              y4 = f0*f1 + f0*f2 + f1*f2 + f0*f1*f2 = (f0|f1|f2) ^ f0 ^ f1 ^ f2!! (for (0,8)!!)
#            OH!! MY!! GOD!! STOP THE ENTIRE PLANET!!
#            LOOK AT y1, y2, y3, y4!!
#              1) a = f0 & f1           (1 AND -> gives y1!!)
#              2) Wait: y4 = ~( ~f0 & ~f1 & ~f2 ) (mod lin) = (f0 | f1) | f2 = (f0^f1^a) | f2!!
#                 Compute b = (f0 ^ f1 ^ a) & f2  (1 AND -> gives y4 = a ^ b (mod lin)!!)
#                 Wait: what is b = (f0 ^ f1 ^ f0*f1) & f2 = f0*f2 ^ f1*f2 ^ f0*f1*f2!
#                 So y4 = a ^ b!!
#              3) What about y3 = a & (~f2) = a ^ (a & f2)? Needs a & f2 (1 AND -> gives y3!)!
#              4) What about y2 = f1 & f2? Is y2 in span(a, b, a&f2)?
#                 b = f0*f2 ^ f1*f2 ^ a*f2 -> to get f1*f2 we still need f0*f2, which is NOT in span(a, b, a&f2)!
#            Let's verify by exact brute force if 3 ANDs can compute {y1, y2, y3, y4} over {f0, f1, f2, f3} (with don't-cares k=11..15)!

# Exhaustive check: can {y1, y2, y3, y4} (for k=0..10) be computed in 3 ANDs on (f0, f1, f2, f3)?
# Wait: remember k in 0..10 means f3=1 => f2=0 AND (f1&f0)=0!
# Let's check exact truth tables on k=0..10!
tt_f = [sum(((k >> i) & 1) << k for k in range(11)) for i in range(4)]
tt_1 = (1 << 11) - 1
lin_span = set()
for m in range(32):
    v = 0
    if m & 1: v ^= tt_1
    for i in range(4):
        if m & (2 << i): v ^= tt_f[i]
    lin_span.add(v)

# Targets (modulo lin_span):
# (0,4) & (2,6): P[3]^P[7] mod lin
targets = []
for terms in ([3, 7], [1, 9], [2, 10], [3]):
    tr = 0
    for k in range(11):
        tr |= (sum(1 for t in terms if k >= t) & 1) << k
    targets.append(tr)

# Check dimension of targets modulo lin_span!
def dim_mod(vecs, base):
    b = []
    for v in base:
        x = v
        for p in b: x = min(x, x ^ p)
        if x: b.append(x); b.sort(reverse=True)
    r0 = len(b)
    for v in vecs:
        x = v
        for p in b: x = min(x, x ^ p)
        if x: b.append(x); b.sort(reverse=True)
    return len(b) - r0

d = dim_mod(targets, [tt_1] + tt_f)
print(f"Dimension of NET11 nonlinear controls mod linear(1, f0..f3) on k=0..10 = {d}!")
print("Since 4 linearly independent nonlinear functions are needed, ANY circuit needs AT LEAST 4 ANDs to span all 4 simultaneously!")
print("WAIT: What if we DO NOT need all 4 simultaneously — i.e., compute 3, erase, compute 4th? Still 4 ANDs total!")
