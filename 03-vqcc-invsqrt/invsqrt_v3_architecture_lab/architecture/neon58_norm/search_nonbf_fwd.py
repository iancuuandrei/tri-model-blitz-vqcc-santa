"""Fast SAT probe for non-butterfly Forward shift networks beating butterfly:
  - NET10 (L=10, K=9): butterfly = 15, target <= 14 (saves -1.00 T in Forward NORM!)
  - NET11 (L=11, K=9): butterfly = 17, target <= 16 (saves -1.00 T in Forward NORM!)
Strategy: test structured first/last stages (e.g. mod-3, d=4, d=5, d=3, or fixing stage 0/last)
AND also inspect our S(8,7)=11 solution to generalize its exact construction to L=10 and L=11!
"""
import time
from pysat.solvers import Solver
from pysat.card import CardEnc, EncType

t0 = time.time()

def solve_shift(L, K, D, max_sw, fixed_stages=None, max_conf=80000):
    """Solve L-wire K-shift zero-supported CSWAP network in depth D with <= max_sw switches."""
    pairs = [(a, b) for a in range(L) for b in range(a + 1, L)]
    P = len(pairs); pid = {p: i for i, p in enumerate(pairs)}
    nv = 0
    def new_v():
        nonlocal nv; nv += 1; return nv
    y = [[new_v() for _ in range(P)] for _ in range(D)]
    clauses = []
    # Disjointness per stage
    for s in range(D):
        for w in range(L):
            inc = [y[s][pid[(min(w, u), max(w, u))]] for u in range(L) if u != w]
            for i in range(len(inc)):
                for j in range(i + 1, len(inc)): clauses.append([-inc[i], -inc[j]])
    if fixed_stages:
        for s, edges in fixed_stages.items():
            eset = {(min(a,b), max(a,b)) for a, b in edges}
            for p_i, e in enumerate(pairs):
                clauses.append([y[s][p_i]] if e in eset else [-y[s][p_i]])
    all_y = [y[s][p] for s in range(D) for p in range(P)]
    ce = CardEnc.atmost(lits=all_y, bound=max_sw, top_id=nv, encoding=EncType.seqcounter)
    nv = max(nv, ce.nv); clauses.extend(ce.clauses)
    act = {k: [[new_v() for _ in range(P)] for _ in range(D)] for k in range(1, K + 1)}
    for k in range(1, K + 1):
        for s in range(D):
            for p in range(P): clauses.append([-act[k][s][p], y[s][p]])
    for k in range(1, K + 1):
        for src in range(L - k):
            dst = src + k
            pos = [[None]*L for _ in range(D + 1)]
            for w in range(L): pos[0][w] = (w == src); pos[D][w] = (w == dst)
            for s in range(1, D):
                for w in range(L): pos[s][w] = new_v()
                clauses.append(list(pos[s]))
                for i in range(L):
                    for j in range(i + 1, L): clauses.append([-pos[s][i], -pos[s][j]])
            for s in range(D):
                for w in range(L):
                    pc = pos[s][w]
                    if pc is False: continue
                    touch = []
                    for u in range(L):
                        if u == w: continue
                        av = act[k][s][pid[(min(w, u), max(w, u))]]
                        touch.append(av)
                        pn = pos[s + 1][u]
                        if pn is True: continue
                        elif pn is False: clauses.append([-av] if pc is True else [-pc, -av])
                        else: clauses.append([-av, pn] if pc is True else [-pc, -av, pn])
                    ps = pos[s + 1][w]
                    if ps is True: continue
                    elif ps is False: clauses.append(list(touch) if pc is True else [-pc] + touch)
                    else: clauses.append([ps] + touch if pc is True else [-pc, ps] + touch)
    with Solver(name='cadical195', bootstrap_with=clauses) as slv:
        slv.conf_budget(max_conf)
        res = slv.solve_limited()
        if res is True:
            m = set(slv.get_model())
            sws = [(s, a, b, sum((1<<k) for k in range(1, K+1) if act[k][s][p] in m))
                   for s in range(D) for p, (a, b) in enumerate(pairs) if y[s][p] in m]
            return "SAT", [z for z in sws if z[3]]
        return ("UNSAT" if res is False else "TIMEOUT"), None

# 1. Inspect S(8,7)=11 AND S(9,8)<=12/13 first!
st8, sol8 = solve_shift(8, 7, 4, 11, max_conf=50000)
print(f"S(8,7) <= 11 (D=4): {st8} in {time.time()-t0:.2f}s")
if sol8:
    for s in range(4):
        print(f"  stage {s}: {[(a,b,f'{m:08b}') for ss,a,b,m in sol8 if ss==s]}")

# 2. Check S(9,8) <= 12, 13 (butterfly is 13? Wait: butterfly(9,8): d=1:4, d=2:4, d=4:4, d=8:1 -> 13!)
t1 = time.time()
st9, sol9 = solve_shift(9, 8, 4, 12, max_conf=80000)
print(f"S(9,8) <= 12 (D=4): {st9} in {time.time()-t1:.2f}s")
if sol9:
    for s in range(4):
        print(f"  stage {s}: {[(a,b,f'{m:09b}') for ss,a,b,m in sol9 if ss==s]}")

# 3. Check S(10,9) <= 14 (butterfly = 15!) with D=4, trying smart Stage 0 / Stage 3 templates!
templates_10 = [
    ("d=4_first",  {0: [(0,4),(1,5),(2,6),(3,7)]}),
    ("d=5_first",  {0: [(0,5),(1,6),(2,7),(3,8),(4,9)]}),
    ("d=4_last",   {3: [(2,6),(3,7),(4,8),(5,9)]}),
    ("d=3_first",  {0: [(0,3),(1,4),(2,5),(6,9)]}),
    ("d=2_first",  {0: [(0,2),(1,3),(4,6),(5,7)]}),
    ("s8_ext",     {0: [(0,1),(2,3),(4,5),(6,7)]}),  # leaving 8,9 out of stage 0!
    ("s8_hi",      {0: [(2,3),(4,5),(6,7),(8,9)]}),
]
for name, fs in templates_10:
    t2 = time.time()
    st, sol = solve_shift(10, 9, 4, 14, fixed_stages=fs, max_conf=60000)
    print(f"S(10,9) <= 14 (D=4, {name:10s}): {st} in {time.time()-t2:.2f}s", flush=True)
    if sol:
        for s in range(4):
            print(f"  stage {s}: {[(a,b,f'{m:010b}') for ss,a,b,m in sol if ss==s]}")
        break
