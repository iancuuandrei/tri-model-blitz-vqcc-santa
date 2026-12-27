"""Check exact minimum CSWAP shift network for L=7 (M=8?) and L=8 (M=10, 11?) via SAT with
strong symmetry breaking, AND check if L=10, 11 has any non-butterfly shift < 15, 17!
"""
import time
from pysat.solvers import Solver

def solve_cswap_sat(L, K, M, max_conflicts=300000):
    pairs = [(a, b) for a in range(L) for b in range(a + 1, L)]
    P = len(pairs)
    nv = 0
    def new_var():
        nonlocal nv; nv += 1; return nv
    p_var = [[new_var() for _ in range(P)] for _ in range(M)]
    ks = list(range(1, K + 1))
    c_var = {(g, k): new_var() for g in range(M) for k in ks}
    edge_idx = {}
    for e, (a, b) in enumerate(pairs):
        edge_idx[(a, b)] = e; edge_idx[(b, a)] = e
    mv = {(g, k, e): new_var() for g in range(M) for k in ks for e in range(P)}
    pos = {(k, t, i, w): new_var() for k in ks for t in range(M + 1) for i in range(L - k) for w in range(L)}
    clauses = []
    for g in range(M):
        clauses.append(p_var[g])
        for e1 in range(P):
            for e2 in range(e1 + 1, P):
                clauses.append([-p_var[g][e1], -p_var[g][e2]])
        if g > 0:
            for e in range(P):
                clauses.append([-p_var[g - 1][e], -p_var[g][e]])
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
                clauses.append([-m, c_var[(g, k)]])
                clauses.append([m, -p_var[g][e], -c_var[(g, k)]])
    for k in ks:
        for i in range(L - k):
            for w in range(L):
                clauses.append([pos[(k, 0, i, w)]] if w == i else [-pos[(k, 0, i, w)]])
                clauses.append([pos[(k, M, i, w)]] if w == i + k else [-pos[(k, M, i, w)]])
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
        if res is None: return "TIMEOUT"
        if not res: return "UNSAT"
        model = set(s.get_model())
        seq = []
        for g in range(M):
            for e in range(P):
                if p_var[g][e] in model:
                    a, b = pairs[e]
                    truth = sum((1 << k) for k in ks if c_var[(g, k)] in model)
                    seq.append((a, b, truth))
                    break
        return ("SAT", seq)

# Test L=7 M=8 (butterfly is 9) and L=8 M=10, 11 (butterfly is 12)!
for L, K, M in [(7, 6, 8), (8, 7, 10), (8, 7, 11)]:
    t0 = time.time()
    r = solve_cswap_sat(L, K, M, max_conflicts=150000)
    print(f"L={L} K={K} M={M}: {r if not isinstance(r, tuple) else ('SAT', [(a,b) for a,b,_ in r[1]])} ({time.time()-t0:.2f}s)", flush=True)
