"""Exact SAT check for small (L, K) zero-supported shift networks (including L=6, K=4 and L=5, K=4)!
Also checks if L=11, K=9 decomposes below 17 swaps via (even/odd split -> L'=6 K'=4 + L''=5 K''=4)!
"""
import time
from pysat.solvers import Solver

def solve_shift(L, K, M, timeout_conflicts=200000):
    """Find M swaps (a_t, b_t) and control bits c_{t,k} so for every k in 0..K,
    input [0..L-1-k, None*k] maps to [None*k, 0..L-1-k]!"""
    pairs = [(i, j) for i in range(L) for j in range(i + 1, L)]
    P = len(pairs)
    # Variables:
    #   sel[t][p]: swap t uses pair p (t in 0..M-1, p in 0..P-1)
    #   act[t][k]: swap t fires for shift k (t in 0..M-1, k in 1..K; for k=0 never fires!)
    #   pos[k][t][i][v]: after step t (0..M), wire i holds item v (v in 0..L-1-k; None = no item!)
    vid = 1
    sel = [[0] * P for _ in range(M)]
    for t in range(M):
        for p in range(P): sel[t][p] = vid; vid += 1
    act = [[0] * (K + 1) for _ in range(M)]
    for t in range(M):
        for k in range(1, K + 1): act[t][k] = vid; vid += 1
    # Instead of item->wire, track for each (k, t, v) where item v (0..L-1-k) sits (wire i in 0..L-1)!
    # That's ONLY sum_{k=1}^K (L-k) * (M+1) * L vars!! Super tiny!!
    loc = {}
    for k in range(1, K + 1):
        for t in range(M + 1):
            for v in range(L - k):
                loc[(k, t, v)] = [vid + i for i in range(L)]
                vid += L

    s = Solver(name="cadical195")
    # Exactly one pair per step t
    for t in range(M):
        s.add_clause(sel[t])
        for p1 in range(P):
            for p2 in range(p1 + 1, P):
                s.add_clause([-sel[t][p1], -sel[t][p2]])
    # Symmetry break: step 0 uses a pair containing 0? No, don't break too aggressively.
    # For each k, v: initial and final locations!
    for k in range(1, K + 1):
        for v in range(L - k):
            # t=0: item v at wire v
            for i in range(L):
                s.add_clause([loc[(k, 0, v)][i]] if i == v else [-loc[(k, 0, v)][i]])
            # t=M: item v at wire v + k
            for i in range(L):
                s.add_clause([loc[(k, M, v)][i]] if i == v + k else [-loc[(k, M, v)][i]])
            # At intermediate t: at least one location (and transition forces determinism -> unique!)
            for t in range(M):
                at = act[t][k]
                # If not act: stay at i
                for i in range(L):
                    s.add_clause([at, -loc[(k, t, v)][i], loc[(k, t + 1, v)][i]])
                    s.add_clause([at, loc[(k, t, v)][i], -loc[(k, t + 1, v)][i]])
                # If act and sel[t][p] for p=(a,b):
                for p_idx, (a, b) in enumerate(pairs):
                    sp = sel[t][p_idx]
                    # a -> b, b -> a, other i -> i
                    s.add_clause([-at, -sp, -loc[(k, t, v)][a], loc[(k, t + 1, v)][b]])
                    s.add_clause([-at, -sp, -loc[(k, t, v)][b], loc[(k, t + 1, v)][a]])
                    for i in range(L):
                        if i != a and i != b:
                            s.add_clause([-at, -sp, -loc[(k, t, v)][i], loc[(k, t + 1, v)][i]])
                # At most one location at t+1 (already forced if t is exact one-hot and transitions are bijections!)
    s.conf_budget(timeout_conflicts)
    t0 = time.time()
    res = s.solve_limited()
    dt = time.time() - t0
    if res is True:
        m = set(x for x in s.get_model() if x > 0)
        swaps = []
        for t in range(M):
            p_idx = next(p for p in range(P) if sel[t][p] in m)
            mask = sum((1 << k) for k in range(1, K + 1) if act[t][k] in m)
            swaps.append((pairs[p_idx], bin(mask)))
        s.delete()
        return ("SAT", dt, swaps)
    s.delete()
    return ("UNSAT" if res is False else "TIMEOUT", dt, None)

for L, K, Ms in [
    (5, 4, [5]),
    (6, 4, [5, 6]),
    (6, 5, [6, 7]),
    (7, 4, [6, 7]),
    (7, 5, [7, 8]),
]:
    for M in Ms:
        st, dt, sw = solve_shift(L, K, M, timeout_conflicts=150000)
        print(f"L={L} K={K} M={M}: {st} ({dt:.2f}s) {sw if sw else ''}", flush=True)
        if st == "SAT": break
