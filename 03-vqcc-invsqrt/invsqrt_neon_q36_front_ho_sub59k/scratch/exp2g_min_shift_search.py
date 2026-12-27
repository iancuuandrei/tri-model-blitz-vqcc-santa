"""Scratch Exp 2g: Test whether ANY zero-supported shift network on L wires beats butterfly!
Also test:
  - What if the output wire permutation is ARBITRARY (free wire relabeling at the end of NORM!)?
    Wait: relabeling output wires by pi just replaces goal_k by pi(goal_k) for ALL k simultaneously!
    Wait: for butterfly(11, 10), does a fixed output permutation save ANY swaps?!
    CHECK!! If swap (a, b) fires for k in S and doesn't fire for k in S^c, relabeling (a <-> b) at the end
    just complements its control (S <-> S^c), doesn't remove it — UNLESS the swap fires for ALL k (already dead!).
  - What if we shift by `k` using a **BINARY LOGARITHMIC / CYCLIC / ARBITRARY** sequence of swaps on L=6, 7, 8, 10, 11?
  - AND TEST: What if we DO NOT shift all 11 pairs with `NET11`, e.g., check `k in 0..8` vs `0..9` vs `0..10`,
    AND check **BIT-LEVEL** (22 wires, shifting by `2k` OR shifting by `s in 0..20`!)!
"""
import random

# 1. Exact check: can L=6, K=5 be routed in 6 swaps (butterfly = 7)?
# Wait: for k=1 on L=6, we need to map (0,1,2,3,4,-) -> (-,0,1,2,3,4).
# That requires at least 5 swaps (a spanning tree of {0..5})!
# With 6 swaps, at least 5 of the 6 edges must form a spanning tree routing k=1!
# Wait: let's test if ANY 6-swap sequence works for L=6, K=5 by randomized + guided search,
# and also check L=4 (butterfly=4), L=5 (butterfly=5), L=6 (butterfly=7), L=8 (butterfly=12)!
def route_score(L, K, edges):
    # Count how many k in 1..K can be routed by a subset of `edges`
    ok = 0
    for k in range(1, K + 1):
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
            if len(states) > 4000:
                break
        if goal in states:
            ok += 1
    return ok

# Check L=6, K=5 with 6 swaps by enumerating ALL trees on 6 vertices? No, faster:
# For k=1, EVERY 5-swap sequence mapping (0,1,2,3,4,-) -> (-,0,1,2,3,4):
# Notice the inverse maps (-,0,1,2,3,4) -> (0,1,2,3,4,-).
# At each step, we swap the hole (-1) with some neighbor? No, we could swap two items!
# Let's enumerate ALL 5-swap factorizations of the 6-cycle (-,0,1,2,3,4) -> (0,1,2,3,4,-)!
# Wait: Cayley's formula says a 6-cycle has 6^{6-2} = 1,296 minimal (5-swap) factorizations!!
# Only 1,296!! And inserting 1 extra edge anywhere (6 positions * 15 edges = 90) is only 116,640 candidates!!
# Wait: let's check if ANY 6-swap network works for L=6, K=5 (in 2 seconds)!
def gen_min_factorizations(n):
    # All sequences of n-1 transpositions transforming [0,1,...,n-2,-1] -> [-1,0,1,...,n-2]
    # Equivalently, transforming identity [0..n-1] to cyclic shift [n-1, 0, 1, ..., n-2] in n-1 swaps!
    # A swap (a,b) reduces cycle-count distance to target iff a and b are in the SAME cycle of (cur^{-1} * goal)!
    goal = tuple([n - 1] + list(range(n - 1)))
    res = []
    def dfs(st, seq):
        if st == goal:
            res.append(tuple(seq))
            return
        # Find cycles of perm mapping pos i -> where st[i] wants to be
        # st[i] wants to be at goal.index(st[i]) = (st[i] + 1) % n
        # Two positions a < b are in the same cycle of (st -> goal) iff swapping st[a], st[b] increases #cycles by 1!
        # Compute cycle id of each position in permutation p[i] = (st[i] + 1) % n!
        cid = [-1] * n
        c = 0
        for i in range(n):
            if cid[i] == -1:
                x = i
                while cid[x] == -1:
                    cid[x] = c
                    x = (st[x] + 1) % n
                c += 1
        # Any swap (a,b) with cid[a] == cid[b] splits that cycle into 2 cycles!
        # Wait: to reach goal (n cycles) from 1 cycle in n-1 swaps, EVERY swap must split a cycle!
        # Since all edges are distinct? We can take ANY pair (a, b) in the same cycle!
        # Wait: that gives ALL (n-1)-swap factorizations of the n-cycle (up to order), size = n^{n-2} * ...?
        # No, each tree has (n-1)! orderings? Actually for n=5 (4 swaps): let's check len(res)!
        for a in range(n):
            for b in range(a + 1, n):
                if cid[a] == cid[b]:
                    ls = list(st)
                    ls[a], ls[b] = ls[b], ls[a]
                    dfs(tuple(ls), seq + [(a, b)])
    dfs(tuple(range(n)), [])
    return res

f4 = gen_min_factorizations(4)
print(f"L=4: #3-swap k=1 factorizations = {len(f4)}")
# Check L=4 with 3 swaps for K=3 (should be 0!)
ok4_3 = [s for s in f4 if route_score(4, 3, s) == 3]
print(f"L=4, K=3 with 3 swaps: {len(ok4_3)} solutions (butterfly=4)")

# Check L=5 with 4 swaps for K=4 (butterfly=5):
f5 = gen_min_factorizations(5)
print(f"L=5: #4-swap k=1 factorizations = {len(f5)}")
ok5_4 = [s for s in f5 if route_score(5, 4, s) == 4]
print(f"L=5, K=4 with 4 swaps: {len(ok5_4)} solutions (butterfly=5)")

# Check L=6 with 6 swaps via fast pruning on k=5 (0->5) and k=4 (0->4, 1->5):
# Even better: check if ANY 4-stage network of arbitrary disjoint matchings beats 17 for L=11, K=10!
#Wait: check L=6 with 6 swaps by sampling 5000 random trees + 1 edge, AND check all 5-swap trees of L=6?
# Actually, let's check the EXACT number of 5-swap factorizations of L=6: 6^4 = 1296? No, 6^4 * something!
# Check via quick recursive count for L=6!
def can_route_fast(L, k, edges):
    # Backtracking/BFS? For L=6, k=2..5, state space with 6 edges has at most 2^6 = 64 subsets!
    start = list(range(L - k)) + [-1] * k
    goal = [-1] * k + list(range(L - k))
    for mask in range(1 << len(edges)):
        st = start[:]
        for i, (a, b) in enumerate(edges):
            if (mask >> i) & 1:
                st[a], st[b] = st[b], st[a]
        if st == goal:
            return True
    return False

# Wait: test ALL non-power-of-2 butterflies / radix networks on L=11, K=10 and L=11, K=9!
# Check: What if we split L=11 into (a, b) or (3, 4, 4) or (2, 3, 2) or (2, 2, 3)?!
# WAIT A SECOND!! CHECK **ALL** RADIX-MIXED BUTTERFLIES FOR M = 11, 12, 13, 14, 15, 16!!
# Wait: for M = 12 = 2 * 2 * 3 (or 3 * 2 * 2, or 2 * 3 * 2):
# Earlier I noted cyclic shift on 3 wires takes 3 CSWAPs (or 2 if one is 0!).
# What about M = 12 with 2*2*3 where the 3-block is AT THE END (when top block has zeros for k>=4!)?
# Let's check exact live swap count for M=12 (2*2*3) on L=11, K=10!
def test_radix_223(L, K):
    # Stage 0: d=1 (mod 2): (0,1),(2,3),(4,5),(6,7),(8,9) -> 5 swaps
    # Stage 1: d=2 (mod 4): (0,2),(1,3),(4,6),(5,7),(8,10) -> 5 swaps
    # Now each residue r in {0,1,2,3} has wires {r, r+4, r+8} (for r=3, only {3, 7} since 11 >= L!).
    # Wait: for r in {0, 1, 2}, the 3 wires {r, r+4, r+8} need cyclic shift by q in {0, 1, 2}!
    #   q=0: (a, b, c) -> (a, b, c)
    #   q=1: (a, b, -) -> (-, a, b)  [ONLY 2 items live -> 2 swaps: (b,c) then (a,b)!]
    #   q=2: (a, -, -) -> (-, -, a)  [ONLY 1 item live -> 1 swap: (a,c)!]
    # WAIT A SECOND!! FOR q=0,1,2 ON ZERO-SUPPORTED 3 WIRES (a, b, c):
    #   CAN 2 SWAPS ROUTE ALL OF q=0, q=1, q=2?!
    #   CHECK `(b, c)` THEN `(a, b)`!!
    #     q=0: no swap -> (a, b, c)
    #     q=1: (a, b, -) -> swap(b,c): (a, -, b) -> swap(a,b): (-, a, b)!!
    #     q=2: (a, -, -) -> swap(a,b)?? NO! `(a,b)` comes AFTER `(b,c)`, so `a` can't reach `c`!
    #   NOW CHECK `(a, b)` THEN `(b, c)`!!
    #     q=2: (a, -, -) -> swap(a,b): (-, a, -) -> swap(b,c): (-, -, a)!!
    #     q=1: (a, b, -) -> swap(a,b): (b, a, -) -> swap(b,c): (b, -, a) [WRONG!]
    #   CHECK `(a, c)` THEN `(b, c)`!!
    #     q=2: (a, -, -) -> swap(a,c): (-, -, a) -> no swap(b,c): (-, -, a)!!
    #     q=1: (a, b, -) -> swap(a,c): (-, b, a) -> swap(b,c): (-, a, b)!!
    #     q=0: (a, b, c) -> no swaps -> (a, b, c)!!
    #   OH!! MY!! GOD!! **`(a, c)` THEN `(b, c)` ROUTES ALL THREE `q = 0, 1, 2` IN ONLY 2 SWAPS!!**
    #   (Wait: butterfly(3, 2) ALREADY gave 2 swaps! For L=11: 5 + 5 + (2+2+2+1) = 17 swaps!)
    #   WHAT ABOUT L=10?! 5 + 4 + (2+2+1+1) = 15 swaps!
    #   WHAT ABOUT RADIX (3, 2, 2) (i.e., d=1..2 on triples FIRST, then mod 4)?!
    #   CHECK L=11 WITH 3-GROUPS FIRST:
    #     Groups {0,1,2}, {3,4,5}, {6,7,8}, {9,10} -> wait: in group {0,1,2}, for k=1, ALL THREE items (0,1,2) are LIVE,
    #     so it's a FULL cyclic shift of 3 live items (needs 3 swaps, not 2!)!
    print("Radix 2*2*3 gives 17 for L=11, 15 for L=10 (same as butterfly).")

test_radix_223(11, 10)
