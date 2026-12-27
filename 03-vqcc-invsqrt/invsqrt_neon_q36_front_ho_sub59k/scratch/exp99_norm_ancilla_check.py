"""Check if adding Z extra clean zero wires to a single-lane zero-supported CSWAP shift network
can beat M*(L, K) = 2L - 5 (specifically L=6, K=5, M=6 with Z=1, 2, 3 extra zero wires)!"""
import time
from pysat.solvers import Solver

def solve_shift_anc(L, K, M, Z, timeout_conflicts=150000):
    W = L + Z
    pairs = [(i, j) for i in range(W) for j in range(i + 1, W)]
    P = len(pairs)
    vid = 1
    sel = [[0] * P for _ in range(M)]
    for t in range(M):
        for p in range(P): sel[t][p] = vid; vid += 1
    act = [[0] * (K + 1) for _ in range(M)]
    for t in range(M):
        for k in range(1, K + 1): act[t][k] = vid; vid += 1
    loc = {}
    for k in range(1, K + 1):
        for t in range(M + 1):
            for v in range(L - k):
                loc[(k, t, v)] = [vid + i for i in range(W)]
                vid += W
    s = Solver(name="cadical195")
    for t in range(M):
        s.add_clause(sel[t])
        for p1 in range(P):
            for p2 in range(p1 + 1, P):
                s.add_clause([-sel[t][p1], -sel[t][p2]])
    for k in range(1, K + 1):
        for v in range(L - k):
            for i in range(W):
                s.add_clause([loc[(k, 0, v)][i]] if i == v else [-loc[(k, 0, v)][i]])
                s.add_clause([loc[(k, M, v)][i]] if i == v + k else [-loc[(k, M, v)][i]])
            for t in range(M):
                at = act[t][k]
                for i in range(W):
                    s.add_clause([at, -loc[(k, t, v)][i], loc[(k, t + 1, v)][i]])
                    s.add_clause([at, loc[(k, t, v)][i], -loc[(k, t + 1, v)][i]])
                for p_idx, (a, b) in enumerate(pairs):
                    sp = sel[t][p_idx]
                    s.add_clause([-at, -sp, -loc[(k, t, v)][a], loc[(k, t + 1, v)][b]])
                    s.add_clause([-at, -sp, -loc[(k, t, v)][b], loc[(k, t + 1, v)][a]])
                    for i in range(W):
                        if i != a and i != b:
                            s.add_clause([-at, -sp, -loc[(k, t, v)][i], loc[(k, t + 1, v)][i]])
    s.conf_budget(timeout_conflicts)
    t0 = time.time()
    res = s.solve_limited()
    dt = time.time() - t0
    sw = None
    if res is True:
        m = set(x for x in s.get_model() if x > 0)
        sw = [(pairs[next(p for p in range(P) if sel[t][p] in m)],
               bin(sum((1 << k) for k in range(1, K + 1) if act[t][k] in m))) for t in range(M)]
    s.delete()
    return ("SAT" if res is True else ("UNSAT" if res is False else "TIMEOUT"), dt, sw)

for Z in (1, 2):
    st, dt, sw = solve_shift_anc(6, 5, 6, Z, timeout_conflicts=200000)
    print(f"L=6 K=5 M=6 Z={Z}: {st} ({dt:.2f}s) {sw if sw else ''}", flush=True)
    if st == "SAT": break
