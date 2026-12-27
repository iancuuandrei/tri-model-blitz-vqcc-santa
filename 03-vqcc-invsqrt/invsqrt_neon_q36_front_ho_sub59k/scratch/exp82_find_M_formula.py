"""Print exact minimal zero-supported shift networks for L=4,5,6,7,8 to discover the closed-form 14-swap law!"""
from pysat.solvers import Cadical195
import time

def solve_shift(L, K, M, timeout_conflicts=200000):
    pairs = [(a, b) for a in range(L) for b in range(a + 1, L)]
    P = len(pairs)
    nxt = 1
    def newv():
        nonlocal nxt
        v = nxt; nxt += 1; return v
    s = Cadical195()
    sw = [[newv() for _ in range(P)] for _ in range(M)]
    for t in range(M):
        s.add_clause(sw[t])
        for i in range(P):
            for j in range(i + 1, P):
                s.add_clause([-sw[t][i], -sw[t][j]])
    touch = [[] for _ in range(L)]
    for p, (a, b) in enumerate(pairs):
        touch[a].append((p, b)); touch[b].append((p, a))

    fires = {}
    for k in range(1, K + 1):
        n_items = L - k
        fire = [newv() for _ in range(M)]
        fires[k] = fire
        pos = [[[newv() for _ in range(L)] for _ in range(n_items)] for _ in range(M + 1)]
        for i in range(n_items):
            for w in range(L):
                s.add_clause([pos[0][i][w]] if w == i else [-pos[0][i][w]])
        for t in range(M):
            ap = [newv() for _ in range(P)]
            for p in range(P):
                s.add_clause([-ap[p], sw[t][p]])
                s.add_clause([-ap[p], fire[t]])
                s.add_clause([-sw[t][p], -fire[t], ap[p]])
            for i in range(n_items):
                for w in range(L):
                    for p, u in touch[w]:
                        s.add_clause([-ap[p], -pos[t][i][u], pos[t + 1][i][w]])
                        s.add_clause([-ap[p], pos[t][i][u], -pos[t + 1][i][w]])
                    nc = [ap[p] for p, _ in touch[w]]
                    s.add_clause(nc + [-pos[t][i][w], pos[t + 1][i][w]])
                    s.add_clause(nc + [pos[t][i][w], -pos[t + 1][i][w]])
        for i in range(n_items):
            for w in range(L):
                s.add_clause([pos[M][i][w]] if w == i + k else [-pos[M][i][w]])

    s.conf_budget(timeout_conflicts)
    ok = s.solve_limited()
    res = None
    if ok is True:
        mod = set(s.get_model())
        seq = [pairs[next(p for p in range(P) if sw[t][p] in mod)] for t in range(M)]
        fmat = {k: [int(fires[k][t] in mod) for t in range(M)] for k in range(1, K + 1)}
        res = (seq, fmat)
    s.delete()
    return ok, res

for L, K, Ms in [(4, 3, [3, 4]), (5, 4, [5]), (6, 5, [6, 7]), (7, 6, [8, 9]), (8, 7, [10, 11])]:
    for M in Ms:
        t0 = time.time()
        ok, res = solve_shift(L, K, M, timeout_conflicts=100000)
        dt = time.time() - t0
        st = "SAT" if ok is True else ("UNSAT" if ok is False else "TIMEOUT")
        print(f"L={L} K={K} M={M:2d}: {st:7s} ({dt:.2f}s)", flush=True)
        if res:
            seq, fmat = res
            print("  seq:", seq, flush=True)
            for k, fv in fmat.items():
                print(f"    k={k}: {''.join(map(str, fv))}", flush=True)
            break
