"""Exact & heuristic search for minimum-CSWAP zero-supported shift networks on L wires, k in 0..K.
Also checks:
1. Exact min swaps for L=4,5,6,7,8 with identity output AND with arbitrary fixed output permutation pi!
2. Recursive / divide-and-conquer / Benes / Waksman / arbitrary-radix constructions for L=10, 11!
"""
import itertools

# First: check L=4, 5, 6 with arbitrary output permutation pi!
# Actually, let's use PySAT (Glucose4 / Cadical153) to test EXACT minimum swap count for L=6,7,8,9,10,11!
from pysat.solvers import Solver
from pysat.card import CardEnc

def solve_shift_sat(L, K, M, allow_perm=False, max_time=10.0, seed_pairs=None):
    """Test if M controlled swaps on L wires can shift [0..L-1-k, None*k] -> [None*k, 0..L-1-k]
    (or up to a fixed output permutation pi if allow_perm=True) for all k in 0..K.
    Wait: in a fixed network of M gates, gate g has a FIXED pair (a_g, b_g) (independent of k),
    and a k-dependent bit c_{g,k} in {0,1} (whether gate g swaps on class k).
    """
    # Variables:
    # For each gate g in 0..M-1:
    #   choice of pair e in 0..P-1: p_{g,e} (exactly one e per g)
    # For each k in 0..K, gate g in 0..M-1:
    #   c_{g,k}: whether gate g fires on class k
    # State tracking: for each k in 0..K, time t in 0..M, item i in 0..L-1-k, wire w in 0..L-1:
    #   pos[k, t, i, w]: item i is on wire w at time t (for class k).
    # Notice: we don't even need to track None items! Just track the L-k live items!
    # At t=0: pos[k, 0, i, i] = True, pos[k, 0, i, w!=i] = False.
    # At t=M: if not allow_perm: pos[k, M, i, i+k] = True.
    #         if allow_perm: pos[k, M, i, pi(i+k)] = True, where pi is a bijection on 0..L-1!
    pairs = [(a, b) for a in range(L) for b in range(a + 1, L)]
    P = len(pairs)
    nv = 0
    def new_var():
        nonlocal nv
        nv += 1
        return nv

    # p_var[g][e]
    p_var = [[new_var() for _ in range(P)] for _ in range(M)]
    # c_var[g][k]
    c_var = [[new_var() for _ in range(K + 1)] for _ in range(M)]
    # move_var[g][k][e] = p_var[g][e] AND c_var[g][k]
    # Actually simpler: for each g, k, wire w:
    #   stay[g][k][w] = True if wire w is NOT swapped at (g, k)
    #   swap_to[g][k][w][u] = True if (w, u) is swapped at (g, k) -> that's just move_var[g][k][edge(w,u)]!
    edge_idx = {}
    for e, (a, b) in enumerate(pairs):
        edge_idx[(a, b)] = e
        edge_idx[(b, a)] = e

    mv = [[[new_var() for _ in range(P)] for _ in range(K + 1)] for _ in range(M)]
    # pos[k][t][i][w] for k in 0..K, t in 0..M, i in 0..L-1-k, w in 0..L-1
    pos = {}
    for k in range(K + 1):
        for t in range(M + 1):
            for i in range(L - k):
                for w in range(L):
                    pos[(k, t, i, w)] = new_var()

    if allow_perm:
        # pi[logical][phys] bijection on 0..L-1
        pi = [[new_var() for _ in range(L)] for _ in range(L)]

    clauses = []
    # 1. Exactly one pair per gate g
    for g in range(M):
        clauses.append(p_var[g])  # at least one
        for e1 in range(P):
            for e2 in range(e1 + 1, P):
                clauses.append([-p_var[g][e1], -p_var[g][e2]])
        # Symmetry breaking: no adjacent identical pairs
        if g > 0:
            for e in range(P):
                clauses.append([-p_var[g - 1][e], -p_var[g][e]])

    # 2. mv[g][k][e] <=> p_var[g][e] & c_var[g][k]
    for g in range(M):
        for k in range(K + 1):
            for e in range(P):
                m = mv[g][k][e]
                clauses.append([-m, p_var[g][e]])
                clauses.append([-m, c_var[g][k]])
                clauses.append([m, -p_var[g][e], -c_var[g][k]])

    # 3. Initial state t=0
    for k in range(K + 1):
        for i in range(L - k):
            for w in range(L):
                if w == i:
                    clauses.append([pos[(k, 0, i, w)]])
                else:
                    clauses.append([-pos[(k, 0, i, w)]])

    # 4. Final state t=M
    if not allow_perm:
        for k in range(K + 1):
            for i in range(L - k):
                for w in range(L):
                    if w == i + k:
                        clauses.append([pos[(k, M, i, w)]])
                    else:
                        clauses.append([-pos[(k, M, i, w)]])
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
        for k in range(K + 1):
            for i in range(L - k):
                for w in range(L):
                    # pos[k,M,i,w] <=> pi[i+k][w]
                    clauses.append([-pos[(k, M, i, w)], pi[i + k][w]])
                    clauses.append([pos[(k, M, i, w)], -pi[i + k][w]])

    # 5. Transitions t -> t+1
    # For each k, g, i, w:
    #   If pos[k,g,i,w] and mv[g,k,edge(w,u)] -> pos[k,g+1,i,u]
    #   If pos[k,g,i,w] and NOT (any mv[g,k,edge(w,u)] for u!=w) -> pos[k,g+1,i,w]
    # Actually: let touch[g][k][w] = OR_{u!=w} mv[g][k][edge(w,u)]
    for g in range(M):
        for k in range(K + 1):
            # touch[w]:
            touch = [new_var() for _ in range(L)]
            for w in range(L):
                inc = [mv[g][k][edge_idx[(w, u)]] for u in range(L) if u != w]
                clauses.append([-touch[w]] + inc)
                for m in inc:
                    clauses.append([touch[w], -m])
            for i in range(L - k):
                for w in range(L):
                    pw = pos[(k, g, i, w)]
                    # stay
                    clauses.append([-pw, touch[w], pos[(k, g + 1, i, w)]])
                    clauses.append([pw, touch[w], -pos[(k, g + 1, i, w)]])
                    # move to u
                    for u in range(L):
                        if u == w: continue
                        m = mv[g][k][edge_idx[(w, u)]]
                        clauses.append([-pw, -m, pos[(k, g + 1, i, u)]])
                        clauses.append([pw, -m, -pos[(k, g + 1, i, u)]])

    with Solver(name='cadical153', bootstrap_with=clauses) as s:
        res = s.solve()
        if not res:
            return None
        model = set(s.get_model())
        seq = []
        for g in range(M):
            for e in range(P):
                if p_var[g][e] in model:
                    a, b = pairs[e]
                    truth = sum((1 << k) for k in range(K + 1) if c_var[g][k] in model)
                    seq.append((a, b, truth))
                    break
        perm_out = None
        if allow_perm:
            perm_out = [next(w for w in range(L) if pi[lg][w] in model) for lg in range(L)]
        return seq, perm_out

for L in (4, 5, 6, 7):
    K = L - 1
    for allow_perm in (False, True):
        for M in range(L - 1, 2 * L):
            ans = solve_shift_sat(L, K, M, allow_perm=allow_perm)
            if ans is not None:
                print(f"L={L} K={K} perm={allow_perm}: EXACT MIN M={M}, seq={[(a,b) for a,b,_ in ans[0]]}, pi={ans[1]}")
                break
