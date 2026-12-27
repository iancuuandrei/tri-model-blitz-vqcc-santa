"""Fast exploration of minimum zero-supported shift networks for L=4..11!
Key insight: Instead of searching over all M! edge sequences from scratch, we test:
1. Exact SAT for L=4,5,6 with strong symmetry breaking (first gate fixed, etc.) and 3s budget.
2. ALL generalized butterfly / divide-and-conquer / odd-even / non-uniform-split networks for L=2..11!
3.Wait: what if the shift is NOT decomposed by binary digits of k, OR what if we allow
  arbitrary wire assignment for each stage (recursive split into A + B of ANY sizes a + b = L!)?
"""
import time, itertools
from functools import lru_cache

# Wait: think about recursive split of L wires into TWO groups (NOT necessarily mod 2!)
# Suppose we want to shift L wires by k in 0..K (zero-supported: top k are None).
#
# CONSTRUCTION 1: Shift by k = q * d + r (arbitrary stride d in 2..L-1)
#   Wait: earlier we saw cyclic shift of d items takes > d-1 swaps when d=3 (takes 3 swaps!).
#   Wait: what about d=2 (takes 1 swap), d=4 (takes 4 swaps = 2*2), d=8 (takes 12 swaps)?
#   NO! What if we do the COARSE shift FIRST (top-down!), NOT the fine shift first?!
#   CHECK TOP-DOWN SPLIT AT THRESHOLD T (e.g., T = 6, or T = 5, or T = 4):
#   Wait: if you check k >= T:
#     When k >= T, ONLY wires 0 .. L-1-T are live! Wires T .. L-1 are ZERO (if T >= L-T, i.e., T >= ceil(L/2))!
#     Wait: if T = ceil(L/2):
#       For L=11, T=6: when k >= 6, ONLY wires {0,1,2,3,4} (5 wires!) are live!
#       Swap (0,6), (1,7), (2,8), (3,9), (4,10) on [k >= 6] -> ONLY 5 CCXs!!
#       After that:
#         - For k in 6..10: live items are in {6,7,8,9,10} (5 wires!), need shift by (k-6) in 0..4!
#         - For k in 0..5: live items are in {0..10} (11 wires!), need shift by k in 0..5!
#       WAIT A SECOND!! NOW SHIFT {0..10} BY k in 0..5 AND {6..10} BY (k-6) in 0..4 AT THE SAME TIME?!
#       For k in 0..5, we ONLY need shift up to K = 5!!
#       HOW MANY SWAPS TO SHIFT L=11 BY K=5 (NOT K=10!!)?!
#       WAIT A SECOND!! STOP EVERYTHING!! COMPUTE THAT RIGHT NOW!!

def butterfly_pruned(L, K):
    """Standard low-bit-first butterfly for L wires, shift k in 0..K (K can be < L-1!)."""
    nst = max(1, K.bit_length())
    raw = []
    for j in range(nst):
        d = 1 << j
        m = 1 << j
        for p in range(L):
            q = p + d
            if (p & d) == 0 and q < L:
                truth = sum((((k >> j) & 1) ^ int((p % m) < (k % m))) << k for k in range(K + 1))
                raw.append([j, p, q, truth, False, False])
    ok = True
    for k in range(K + 1):
        st = list(range(L - k)) + [None] * k
        for op in raw:
            if (op[3] >> k) & 1:
                a, b = op[1], op[2]
                if st[a] is not None or st[b] is not None:
                    op[4] = True
                    if st[a] is not None and st[b] is not None:
                        op[5] = True
                st[a], st[b] = st[b], st[a]
        if st != [None] * k + list(range(L - k)):
            ok = False
    live = [op for op in raw if op[4]]
    return ok, len(live), sum(1 for op in live if not op[5]), sum(1 for op in live if op[5])

print("Standard butterfly (L, K):")
for L in range(2, 12):
    row = []
    for K in range(1, L):
        ok, tot, ccx, csw = butterfly_pruned(L, K)
        if ok:
            row.append(f"K={K}:{tot}({ccx}+{csw})")
    print(f"  L={L:2d}: " + " ".join(row))

# WAIT A SECOND!! TEST TOP-DOWN THRESHOLD SHIFT + RECURSION!
# Suppose on L wires we want shift by k in 0..K (zero-supported: top k are None).
# Idea A (top-down split at T):
#   First, if k >= T, shift live items {0 .. L-1-T} up by +T (into {T .. L-1})!
#   Wait: if T >= L/2, wires {0..L-1-T} and {T..L-1} are DISJOINT -> L-T CCXs!
#   Then:
#     - if k >= T: items are in {T..L-1} (size L-T), need shift by k-T in 0..K-T!
#     - if k < T: items are in {0..L-1} (size L), need shift by k in 0..T-1!
#   Notice {T..L-1} is a SUBSET of {0..L-1}, so any shift network on {0..L-1} for k in 0..T-1
#   ONLY helps {T..L-1} if its restriction to {T..L-1} can shift {T..L-1} by 0..K-T!
#
# Idea B (BOTTOM-UP HALVING WITH GENERALIZED SUB-NETWORKS):
#   Wait: what if in the halving recursion, we shift EVEN/ODD or shift in reverse order?
#   Wait: what if we test EXACT DP over ANY stage of disjoint swaps (a matching M on 0..L-1)
#   or SAT for L=6, 7, 8 with fixed-stage structure?!

# Let's test Idea C: WHAT IF YOU HAVE ONE EXTRA ANCILLA? Wait: how many swaps for L=11 with 1 ancilla?
# No, first let's test EXACT SAT for L=4, 5, 6 with flush=True and simple encoding!
try:
    from pysat.solvers import Solver
    HAS_PYSAT = True
except ImportError:
    HAS_PYSAT = False

def solve_shift_fast(L, K, M, allow_perm=False, max_conflicts=200000):
    pairs = [(a, b) for a in range(L) for b in range(a + 1, L)]
    P = len(pairs)
    nv = 0
    def new_var():
        nonlocal nv; nv += 1; return nv
    p_var = [[new_var() for _ in range(P)] for _ in range(M)]
    c_var = [[new_var() for _ in range(K + 1)] for _ in range(M)]
    # Instead of tracking all i in 0..L-1-k, note: for each k, we track where each live item i is
    # Only k=1..K need tracking if not allow_perm (since k=0 can just set c_var[g][0]=0!).
    ks = list(range(0 if allow_perm else 1, K + 1))
    edge_idx = {}
    for e, (a, b) in enumerate(pairs):
        edge_idx[(a, b)] = e; edge_idx[(b, a)] = e
    mv = {(g, k, e): new_var() for g in range(M) for k in ks for e in range(P)}
    pos = {(k, t, i, w): new_var() for k in ks for t in range(M + 1) for i in range(L - k) for w in range(L)}
    if allow_perm:
        pi = [[new_var() for _ in range(L)] for _ in range(L)]
    clauses = []
    for g in range(M):
        clauses.append(p_var[g])
        for e1 in range(P):
            for e2 in range(e1 + 1, P):
                clauses.append([-p_var[g][e1], -p_var[g][e2]])
        if g > 0:
            for e in range(P):
                clauses.append([-p_var[g - 1][e], -p_var[g][e]])
        # Commuting symmetry breaking: if gate g-1 and gate g are disjoint, order e_{g-1} < e_g!
        if g > 0:
            for e1 in range(P):
                a1, b1 = pairs[e1]
                for e2 in range(e1):
                    a2, b2 = pairs[e2]
                    if a1 != a2 and a1 != b2 and b1 != a2 and b1 != b2:
                        clauses.append([-p_var[g - 1][e1], -p_var[g][e2]])
    for g in range(M):
        for k in ks:
            for e in range(P):
                m = mv[(g, k, e)]
                clauses.append([-m, p_var[g][e]])
                clauses.append([-m, c_var[g][k]])
                clauses.append([m, -p_var[g][e], -c_var[g][k]])
    for k in ks:
        for i in range(L - k):
            for w in range(L):
                clauses.append([pos[(k, 0, i, w)]] if w == i else [-pos[(k, 0, i, w)]])
    if not allow_perm:
        for k in ks:
            for i in range(L - k):
                for w in range(L):
                    clauses.append([pos[(k, M, i, w)]] if w == i + k else [-pos[(k, M, i, w)]])
    else:
        for lg in range(L):
            clauses.append(pi[lg])
            for w1 in range(L):
                for w2 in range(w1 + 1, L):
                    clauses.append([-pi[lg][w1], -pi[lg][w2]])
        for w in range(L):
            clauses.append([pi[lg][w] for lg in range(L)])
            for l1 in range(L):
                for l2 in range(l1 + 1, L):
                    clauses.append([-pi[l1][w], -pi[l2][w]])
        for k in ks:
            for i in range(L - k):
                for w in range(L):
                    clauses.append([-pos[(k, M, i, w)], pi[i + k][w]])
                    clauses.append([pos[(k, M, i, w)], -pi[i + k][w]])
    for g in range(M):
        for k in ks:
            touch = [new_var() for _ in range(L)]
            for w in range(L):
                inc = [mv[(g, k, edge_idx[(w, u)])] for u in range(L) if u != w]
                clauses.append([-touch[w]] + inc)
                for m in inc:
                    clauses.append([touch[w], -m])
            for i in range(L - k):
                for w in range(L):
                    pw = pos[(k, g, i, w)]
                    clauses.append([-pw, touch[w], pos[(k, g + 1, i, w)]])
                    clauses.append([pw, touch[w], -pos[(k, g + 1, i, w)]])
                    for u in range(L):
                        if u == w: continue
                        m = mv[(g, k, edge_idx[(w, u)])]
                        clauses.append([-pw, -m, pos[(k, g + 1, i, u)]])
                        clauses.append([pw, -m, -pos[(k, g + 1, i, u)]])
    with Solver(name='cadical153', bootstrap_with=clauses) as s:
        s.conf_budget(max_conflicts)
        res = s.solve_limited()
        if res is None:
            return "TIMEOUT"
        if not res:
            return "UNSAT"
        model = set(s.get_model())
        seq = []
        for g in range(M):
            for e in range(P):
                if p_var[g][e] in model:
                    a, b = pairs[e]
                    truth = sum((1 << k) for k in ks if c_var[g][k] in model)
                    seq.append((a, b, truth))
                    break
        perm_out = [next(w for w in range(L) if pi[lg][w] in model) for lg in range(L)] if allow_perm else None
        return ("SAT", seq, perm_out)

if HAS_PYSAT:
    for L in (4, 5, 6):
        K = L - 1
        for allow_perm in (False, True):
            for M in range(L - 1, L + 4):
                t0 = time.time()
                r = solve_shift_fast(L, K, M, allow_perm=allow_perm, max_conflicts=100000)
                dt = time.time() - t0
                if isinstance(r, tuple):
                    print(f"L={L} K={K} perm={allow_perm} M={M}: SAT ({dt:.2f}s) seq={[(a,b) for a,b,_ in r[1]]} pi={r[2]}", flush=True)
                    break
                else:
                    print(f"L={L} K={K} perm={allow_perm} M={M}: {r} ({dt:.2f}s)", flush=True)
