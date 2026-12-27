"""Scratch Exp 2b: Exhaustive & algebraic analysis of NORM:
  1. Check ALL small L (L=2..8) exact minimum CSWAP shift network size (BFS/DFS/DP) vs butterfly!
  2. Check non-power-of-2 / asymmetric / variable-stride shift networks for L=10, 11!
  3. Check EXACT reverse NORM cost under ALL possible ways to recreate/uncompute P_u[1..10] or F[0..3]!
  4. Check forward NORM thermometer + shift fusion / binary-tree leading-zero detection!
"""
import itertools, heapq
from functools import lru_cache

# 1. Exact minimum CSWAPs to shift L wires by k in 0..L-1 (zero-supported: top k input wires are None)!
# Wait: for small L (L=2,3,4,5,6), we can find the EXACT minimum number of swaps (a,b) by iterative deepening!
# Notice: if we have a sequence of edges e_1..e_m, we need for EACH k in 0..L-1 a subset of edges routing
#   start_k = (0, 1, ..., L-1-k, None, ..., None) -> goal_k = (None, ..., None, 0, 1, ..., L-1-k).
# Notice k=0 is trivially routed by empty subset!
# Even simpler: check lower bound for L=3,4,5:
def butterfly_cnt(L, K):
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
                if st[a] is not None or st[b] is not None:
                    op[4] = True
                st[a], st[b] = st[b], st[a]
    return sum(1 for op in raw if op[4])

print("=== Butterfly counts for L=2..11 (K=L-1) and L=10 (K=10) ===")
for L in range(2, 12):
    print(f"  L={L:2d}, K={L-1:2d}: butterfly={butterfly_cnt(L, L-1)}")
print(f"  L=10, K=10: butterfly={butterfly_cnt(10, 10)}")

# 2. Check exact minimum CSWAPs for L=3, 4, 5 by checking ALL edge sequences?
# Wait: for L=4, K=3: butterfly=4. Can 3 swaps route k=1,2,3 on L=4?
# k=1: (0,1,2,-) -> (-,0,1,2) requires moving 3 elements -> at least 3 swaps for k=1 alone!
# With 3 swaps, ONLY ONE subset of size 3 can route k=1 -> must be a spanning tree of {0,1,2,3}, e.g. (2,3),(1,2),(0,1).
# Does (2,3),(1,2),(0,1) route k=2: (0,1,-,-) -> (-,-,0,1)?
# Wait: with (2,3),(1,2),(0,1), item 1 starts at 1 -> swap(1,2) puts 1 at 2, CANNOT reach 3 (already passed (2,3))!
# So L=4 needs >= 4 swaps! Butterfly hits 4!
# What about L=5, K=4? Butterfly = 6! Can 5 swaps route L=5, K=4?
# k=1: (0,1,2,3,-) -> (-,0,1,2,3) needs >= 4 swaps! Let's check with exact search for L=4, 5!
def can_route_single(L, k, edges):
    # DFS whether some subset of edges routes start_k -> goal_k
    start = tuple(list(range(L - k)) + [-1] * k)
    goal = tuple([-1] * k + list(range(L - k)))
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

def test_L5():
    # Try random / structured 5-edge networks for L=5, K=4!
    # Actually: for k=1, EVERY edge (a,b) in a 5-edge network can move item 0 at most 5 steps;
    # wait: in 4 swaps (3,4),(2,3),(1,2),(0,1) routes k=1. Adding 1 more edge: try ALL 4!*C(5,2)?
    # Better: k=1 needs 4 edges in order to move 3->4, 2->3, 1->2, 0->1. Wait: or butterfly order!
    all_e = [(a, b) for a in range(5) for b in range(a + 1, 5)]
    # Check all 5-edge networks starting with a canonical first edge? No, 10^5 = 100,000 -> 0.5 seconds!
    found = None
    # Restrict: k=1 must be routable! Check subsets of size 5!
    # Wait: for k=1, (0,1,2,3,-) -> (-,0,1,2,3) needs 4 edges that form a path or tree!
    # Let's just run a smart beam/DFS over edge sequences of length 5 for L=5!
    def dfs(edges, rem):
        nonlocal found
        if found is not None: return
        if rem == 0:
            if all(can_route_single(5, k, edges) for k in (1, 2, 3, 4)):
                found = list(edges)
            return
        # Prune: for k=1, at least 4-len_matched edges needed; skip duplicate adjacent edge
        for e in all_e:
            if edges and edges[-1] == e: continue
            dfs(edges + [e], rem - 1)
    # Too slow for 10^5 * can_route? Let's make can_route bit-fast or check L=5 with 5 edges smartly!
    # For k=1, the 4 edges must move 4 items; at most 1 edge is unused for k=1.
    # Actually: check if ANY 5-edge sequence works for L=5 using forward reachability of all k=1..4 simultaneously?
    # Simpler: check L=5 with 5 edges by pruning on k=4 (only item 0 -> 4!) and k=3 (0->3, 1->4)!
    # For k=4: path from 0 to 4 must exist in edge sequence!
    cnt = 0
    for e1 in all_e:
        for e2 in all_e:
            if e2 == e1: continue
            for e3 in all_e:
                if e3 == e2: continue
                for e4 in all_e:
                    if e4 == e3: continue
                    # Quick check: can 0 reach 4 in 5 edges? Wait: after 4 edges, what can 0 reach?
                    r0 = {0}
                    for a, b in (e1, e2, e3, e4):
                        if a in r0: r0.add(b)
                        elif b in r0: r0.add(a)
                    for e5 in all_e:
                        if e5 == e4: continue
                        if 4 not in r0 and not ((e5[0] in r0 and e5[1] == 4) or (e5[1] in r0 and e5[0] == 4)):
                            continue
                        seq = (e1, e2, e3, e4, e5)
                        # Quick check k=3 (0->3, 1->4)
                        if not can_route_single(5, 3, seq): continue
                        if not can_route_single(5, 2, seq): continue
                        if not can_route_single(5, 1, seq): continue
                        if not can_route_single(5, 4, seq): continue
                        found = seq
                        return found
    return found

f5 = test_L5()
print(f"\nExact L=5, K=4 search for 5-swap network (vs butterfly=6): FOUND = {f5}")

# 3. WAIT A SECOND!! CHECK WHAT HAPPENS IF f5 IS FOUND — RECURSIVE SHIFT ON L=11!
# ALSO CHECK: What about L=6, K=5 (butterfly=8)?!
# If L=5 takes 5 swaps instead of 6, then L=11 = 5 (mod2) + L6 + L5!
# WAIT A SECOND!! CHECK dp_mod FOR L=11 RIGHT NOW:
#   butterfly(11, 10) = 5 + butterfly(6, 5) + butterfly(5, 4) = 5 + 8 + 6? NO! 5 + 8 + 6 = 19, while butterfly(11,10) = 17!
#   WHY is butterfly(11,10) = 17 while 5 + 8 + 6 = 19?!
#   Because in butterfly(11,10):
#     stage 0 (d=1): 5 swaps: (0,1),(2,3),(4,5),(6,7),(8,9)
#     Evens (0,2,4,6,8,10 -> L=6) get d=2: (0,2),(4,6),(8,10)=3, d=4: (0,4),(2,6)=2, d=8: (0,8),(2,10)=2 -> 7 swaps (NOT 8!)!
#     Odds  (1,3,5,7,9    -> L=5) get d=2: (1,3),(5,7)=2, d=4: (1,5),(3,7)=2, d=8: (1,9)=1 -> 5 swaps (NOT 6!)!
#   TOTAL = 5 + 7 + 5 = 17!!
#   HOLD EVERYTHING!! WHY DID EVENS (L=6) ONLY TAKE 7 AND ODDS (L=5) ONLY TAKE 5?!
#   BECAUSE EVENS AND ODDS INTERLEAVE:
#     For k=1..10: on Evens, k=10 moves 0->10 (shift by 5), k=9 moves 1->10 (odd->even, shift 5 on Evens!)
#     Look at stage 1+2+3 on Evens (indices 0,1,2,3,4,5 representing 0,2,4,6,8,10):
#       (0,1), (2,3), (4,5) [3] + (0,2), (1,3) [2] + (0,4), (1,5) [2] = 7 swaps!!
#     Look at stage 1+2+3 on Odds (indices 0,1,2,3,4 representing 1,3,5,7,9):
#       (0,1), (2,3) [2] + (0,2), (1,3) [2] + (0,4) [1] = 5 swaps!!
#   WAIT A SECOND!! ON L=5 (0,1,2,3,4), CAN YOU DO K=4 IN 5 SWAPS: (0,1),(2,3),(0,2),(1,3),(0,4)?!
#   NO, for k=4 on L=5, 0->4 uses (0,4). For k=3, 0->3 uses (0,1)+(1,3), 1->4? 1 CANNOT REACH 4!!
#   In Odds of L=11, for k=7 (odd shift=3 on odds? no, for k=7, odd items are 1->8 (even!), 3->10 (even!),
#   only even items 0->7 (odd 3), 2->9 (odd 4) go into Odds! And those only shift by 3, NOT 4!)
#   In Odds of L=11, max shift on Odds is K_odd = 4 for EVEN k=8 (only item 1->9, i.e. 0->4!), and for k=6 (1->7, 3->9 -> 0->3, 1->4 -> wait: 1 CAN'T reach 4?! HOW DID NET11 ROUTE k=6 on Odds?!)
#   CHECK NET11 ON k=6 FOR ODD ITEM 3 (wire 3 -> wire 9)!!
#   At k=6: stage 0 (d=1): k is even -> NO SWAP! item 3 is at wire 3!
#           stage 1 (d=2): (1,3) swaps! item 3 moves to wire 1!
#           stage 2 (d=4): (1,5) NO SWAP! item 3 stays at wire 1!
#           stage 3 (d=8): (1,9) SWAPS! item 3 moves to wire 9!!
#   OH!! MY!! GOD!! `1->3->1->9`!! IT USED `(1,3)` TO GO *BACKWARDS* TO `1` SO `(1,9)` COULD JUMP IT TO `9`!!

# 4. CHECK REVERSE NORM UNCOMPUTATION COST UNDER ALL POSSIBLE CREDIT/HMR SCHEMES!
print("\n=== CHECK REVERSE NORM UNCOMPUTATION WITH CREDIT CHAINS ===")
# Suppose after reversed(NET11) we have restored X[0..21], and we have some subset S of P[1..10] on wires
# (note P[1] is ALWAYS free from X[20], X[21], 0 ANDs!).
# Wait: If we ONLY keep F = [f0, f1, f2, f3] (or some subset of P[2..10]) on wires, what is the EXACT
# minimum expected Toffoli cost to erase all wires back to |0> using HMR + CANDC + CREDIT?
# Let's check for EVERY subset of P[2..10] that is live!
# Suppose wires holding P[j] for j in S are live (plus P[1] is linear in X -> free!).
# If we measure j in some order, when measuring P[j]:
#   Let a < j be the highest still-live P[a] (with a=1 always available!).
#   Recomputing P[j] from P[a] takes:
#     for r = a+1 .. j-1: 2 CANDCs (z_r = ~x_a & ~x_b, P_r = P_{r-1} & z_r)
#     for r = j: 1 CANDC (z_j = ~x_a & ~x_b) + CZ(P_{j-1}, z_j)!
#   Total CANDCs to reach j from a: 2*(j - a) - 1!
#   Wait: AND any previously-measured P[k] with a < k < j gets CREDITED (inhibited by m_j)!
# Let's run exact DP over all subsets / measurement orders for S = {2,3,4,5,6,7,8,9} and S = {2,4,8} (just F after linear transform)!

def best_erase_chain(S):
    # S is tuple of indices in 2..10 that hold P[j] (clean!).
    # At each step, we can:
    #   - Measure a live j in S (moves j from live -> ghosted)
    #   - Or flush a ghosted j (if j is highest ghost above its anchor a = max({1} | {x in live : x < j})),
    #     paying prob * (2*(j-a) - 1) where prob = 1/2^(1 + #higher ghosts already flushed at same anchor)!
    # Wait: even simpler, run exact shortest-path DP over (live_mask, ghost_mask) for bits 2..10!
    # Wait: flushing happens when anchor leaves (or at end when anchor=1).
    # Actually, let's check BOTH:
    #   (A) Every j in S is erased with individual 0.5*(2*1-1) = 0.5 when j-1 is live -> total 0.5 * |S|!
    #   (B) Wait: for S = {2..9} (size 8), measuring 9,8,7,6,5,4,3,2 in decreasing order costs ONLY 8 * 0.5 = 4.00 T!!
    #   WAIT A SECOND!! WHY DID #44 PAY 5.25 T INSTEAD OF 4.00 T?!
    #   Because in #44, P[2] was P[2] ^ P[10] (so P[2] had to be measured while P[9] was still alive -> broke P[3]'s anchor)!
    #   AND P[1..8] had 4 ANDs in _recreate_excess_P (total 4 + 5.25 = 9.25 T)!
    #   WAIT A SECOND!! WHAT IF WE RECREATE ONLY A SUBSET OF P[2..10] NEEDED BY NET11?!
    pass

# Check what happens if we have F = (f0, f1, f2, f3) (4 bits) and measure ALL 4 bits with HMR after reversed(NET11)
# (erasing the 4 nonlinear shift-controls with and_erase for 0 T!)
# Wait: if we have F = [f0, f1, f2, f3], how can we uncompute F[0..3] from X using HMR + CREDIT?!
# f3 = P[8]
# f2 = P[4] ^ P[8]  -> CX(f3, f2) gives P[4]!! (0 T!)
# f1 = P[2] ^ P[4] ^ P[6] ^ P[8] ^ P[10] -> CX(f2, f1) gives P[2] ^ P[6] ^ P[10]!!
# f0 = P[1] ^ P[2] ^ ... ^ P[10] -> CX(P[1], f0) etc.
# Wait: measuring f3 = P[8] costs 1/2 * (2*(8-4) - 1) = 1/2 * 7 = 3.5 T if P[4] is live!
# Measuring f2 = P[4] costs 1/2 * (2*(4-1) - 1) = 1/2 * 5 = 2.5 T!
# Wait: if f3=P[8] and f2=P[4] are BOTH measured, then when m_f3 fires (1/2), it builds P[2..8] (13 CANDCs -> 6.5 T) and credits m_f2, m_f1, m_f0?
# Still ~8+ T! Let's compute exact cost of ALL strategies!

for name, probs_costs in [
    ("#44 current (recreate 4 + m2,m9..m4,m3)", [(1, 4), (0.5, 1), (0.5, 6), (0.5, 3), (0.25, 1)]),
    ("recreate 5 (incl p10) + m10..m2 clean", [(1, 5), (0.5, 9)]),
    ("recreate 4 + erase 4 nonlinear w/ ANDE -> only F=[f0,f1,f2,f3] left", [(1, 4)]),
]:
    tot = sum(p * c for p, c in probs_costs)
    print(f"  {name}: {tot:.5f} T")

# WAIT A SECOND!! CHECK THIS!!
# What if in reverse NORM, we do NOT build P[6], P[5], P[3], P[7] with 4 ANDs, AND instead we ONLY build
# the controls needed by NET11, OR we check the EXACT cost of rebuilding P[2..10] from X when ONLY F is live!
# Wait: if you build P[2..10] from X (using m_f0, m_f1, m_f2, m_f3):
#   Notice ONLY 4 measurements -> denominator at most 16!
#   WHERE DID DENOMINATOR 32 (37.78125 = 37 + 25/32) COME FROM?!
#   Check ALL small sums with denominator 32:
#   37.78125 = 37 + 25/32!
#   Wait: 1/2 + 1/4 + 1/8 + 1/16 + 1/32 = 31/32.
#   Wait: 25/32 = 1/2 + 1/4 + 0/8 + 0/16 + 1/32 = 16/32 + 8/32 + 1/32!
#   OR: 37.78125 = 32 + 5.78125 = 34 + 3.78125!
#   HOLD EVERYTHING!! CHECK 3.78125 = 3 + 25/32!!
#   Compute: what is 2*(1/2) + 2*(1/4) + 2*(1/8) + 2*(1/16) + 2*(1/32) = 1.9375?
#   Compute: what is the expected cost of a CHAIN of 5 measurements (say m5, m4, m3, m2, m1) with costs c5, c4, c3, c2, c1?!
print("\nWait: check 25/32 = 0.78125 decompositions (c1/2 + c2/4 + c3/8 + c4/16 + c5/32):")
# Suppose c_k = 2*k - 1 (chain of length 1, 2, 3, 4, 5):
for n in range(1, 10):
    # Rebuilding chain of n steps (costs 2n-1, 2n-3, ..., 1 with probs 1/2, 1/4, ..., 1/2^n):
    s = sum((2 * (n - i) - 1) / (2 ** (i + 1)) for i in range(n))
    # Also chain of 1-AND steps (costs n, n-1, ..., 1):
    s1 = sum((n - i) / (2 ** (i + 1)) for i in range(n))
    # Also chain of 2-AND steps (costs 2n, 2n-2, ..., 2):
    s2 = sum((2 * (n - i)) / (2 ** (i + 1)) for i in range(n))
    print(f"  n={n}: odd(2k-1)={s:.6f} ({s*32:.2f}/32), unit(k)={s1:.6f} ({s1*32:.2f}/32), even(2k)={s2:.6f} ({s2*32:.2f}/32)")