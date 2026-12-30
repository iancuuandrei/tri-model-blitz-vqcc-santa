"""Fast self-contained search for:
1. Other mod-2 pairings (besides rev_all) that work in U5 (1.00 T) or U6 (2.00 T), especially ones with (8,9) or high-bit switches!
2. Whether ANY U5/U6 route (or fusion36's own U7 with tweaked routes!) beats fusion36's 5.75 T (3.00 + 2.75)!
3. Check if fusion36's routes[0] / routes[1] ALREADY have lower-cost HMR or a 2-AND U6 replacement!
"""
import time, itertools
import numpy as np
from pysat.solvers import Solver
from pysat.card import CardEnc, EncType

t0 = time.time()

def mask_of(fn):
    return sum((fn(k) & 1) << k for k in range(10))

f0 = mask_of(lambda k: k & 1)
f1 = mask_of(lambda k: (k >> 1) & 1)
f2 = mask_of(lambda k: (k >> 2) & 1)
f3 = mask_of(lambda k: (k >> 3) & 1)
U5 = [f0, f1, f2, f3, f1 & f2]
P10 = {j: mask_of(lambda k, j=j: int(k >= j)) for j in range(1, 10)}
one_10 = 0x3FF

def dual_checks(basis_masks):
    rows = [(m >> 1) for m in basis_masks]
    pivs = {}
    for w in rows:
        while w:
            p = w.bit_length() - 1
            if p not in pivs: pivs[p] = w; break
            w ^= pivs[p]
    for p in sorted(pivs):
        for q in pivs:
            if q != p and (pivs[q] >> p) & 1: pivs[q] ^= pivs[p]
    free = [c for c in range(9) if c not in pivs]
    checks = []
    for fc in free:
        v = (1 << fc)
        for p, w in pivs.items():
            if (w >> fc) & 1: v |= (1 << p)
        checks.append([k + 1 for k in range(9) if (v >> k) & 1])
    return len(pivs), checks

def solve_sub(L, reqs_by_k, D, max_sw, chks, max_sols=1, max_conf=8000):
    pairs = [(a, b) for a in range(L) for b in range(a + 1, L)]
    P_cnt = len(pairs); pair_id = {p: i for i, p in enumerate(pairs)}
    nv = 0
    def new_v():
        nonlocal nv; nv += 1; return nv
    y = [[new_v() for _ in range(P_cnt)] for _ in range(D)]
    clauses = []
    for s in range(D):
        for w in range(L):
            inc = [y[s][pair_id[(min(w, u), max(w, u))]] for u in range(L) if u != w]
            for a_i in range(len(inc)):
                for b_i in range(a_i + 1, len(inc)): clauses.append([-inc[a_i], -inc[b_i]])
    all_y = [y[s][p] for s in range(D) for p in range(P_cnt)]
    ce = CardEnc.atmost(lits=all_y, bound=max_sw, top_id=nv, encoding=EncType.seqcounter)
    nv = max(nv, ce.nv); clauses.extend(ce.clauses)
    act = {k: [[new_v() for _ in range(P_cnt)] for _ in range(D)] for k in range(1, 10)}
    for k in range(1, 10):
        for s in range(D):
            for p in range(P_cnt): clauses.append([-act[k][s][p], y[s][p]])
    def add_xor_zero(lits):
        if len(lits) == 1: clauses.append([-lits[0]]); return
        cur = lits[0]
        for nxt in lits[1:-1]:
            aux = new_v()
            clauses.append([-cur, -nxt, -aux]); clauses.append([-cur, nxt, aux])
            clauses.append([cur, -nxt, aux]); clauses.append([cur, nxt, -aux])
            cur = aux
        clauses.append([-cur, lits[-1]]); clauses.append([cur, -lits[-1]])
    for s in range(D):
        for p in range(P_cnt):
            for chk in chks: add_xor_zero([act[k][s][p] for k in chk])
    for k, plist in reqs_by_k.items():
        for src, dst in plist:
            pos = [[None]*L for _ in range(D + 1)]
            for w in range(L): pos[0][w] = (w == src); pos[D][w] = (w == dst)
            for s in range(1, D):
                for w in range(L): pos[s][w] = new_v()
                clauses.append(list(pos[s]))
                for a_i in range(L):
                    for b_i in range(a_i + 1, L): clauses.append([-pos[s][a_i], -pos[s][b_i]])
            for s in range(D):
                for w in range(L):
                    pc = pos[s][w]
                    if pc is False: continue
                    touch = []
                    for u in range(L):
                        if u == w: continue
                        av = act[k][s][pair_id[(min(w, u), max(w, u))]]
                        touch.append(av)
                        pn = pos[s + 1][u]
                        if pn is True: continue
                        elif pn is False: clauses.append([-av] if pc is True else [-pc, -av])
                        else: clauses.append([-av, pn] if pc is True else [-pc, -av, pn])
                    ps = pos[s + 1][w]
                    if ps is True: continue
                    elif ps is False: clauses.append(list(touch) if pc is True else [-pc] + touch)
                    else: clauses.append([ps] + touch if pc is True else [-pc, ps] + touch)
    sols = []
    with Solver(name='cadical195', bootstrap_with=clauses) as slv:
        for _ in range(max_sols):
            slv.conf_budget(max_conf)
            res = slv.solve_limited()
            if res is not True: break
            m = set(slv.get_model())
            sws = [(s, a, b, sum((1<<k) for k in range(1, 10) if act[k][s][p] in m))
                   for s in range(D) for p, (a, b) in enumerate(pairs) if y[s][p] in m]
            sols.append([z for z in sws if z[3]])
            block = [-y[s][p] for s in range(D) for p in range(P_cnt) if y[s][p] in m]
            slv.add_clause(block)
    return sols

# Part 1: Test which U6 bases (2.00 T!) work with fusion36's mod2 = [(0,7),(2,5),(4,3),(6,1),(8,9)]
# Wait: fusion36's mod2 has (8,9) with control f0 on k=1 (and 0 on k=0,2; don't-care on k>=3)!
# Wait: let's check BOTH (0,7),(2,5),(4,3),(6,1),(8,9) AND ALL simple cyclic/reversed mod-2 matchings under U5 and U6!
mod2_cands = [
    ("fusion36_m2", [(0,7,f0),(2,5,f0),(4,3,f0),(6,1,f0),(8,9,f0)]),
    ("shift1_m2",   [(0,1,f0),(2,3,f0),(4,5,f0),(6,7,f0),(8,9,f0)]),
    ("shift1_hi",   [(2,1,f0),(4,3,f0),(6,5,f0),(8,7,f0),(10,9,f0)]),
    ("rev_all",     [(0,9,f0),(2,7,f0),(4,5,f0),(6,3,f0),(8,1,f0)]),
    ("rev_hi",      [(2,9,f0),(4,7,f0),(6,5,f0),(8,3,f0),(10,1,f0)]),
    ("fus_flip",    [(2,1,f0),(4,9,f0),(6,7,f0),(8,5,f0),(10,3,f0)]),
    ("cyc3_m2",     [(0,3,f0),(2,5,f0),(4,7,f0),(6,9,f0),(8,1,f0)]),
    ("cyc5_m2",     [(0,5,f0),(2,7,f0),(4,9,f0),(6,1,f0),(8,3,f0)]),
    ("cyc7_m2",     [(0,7,f0),(2,9,f0),(4,1,f0),(6,3,f0),(8,5,f0)]),
]

bases = [
    ("U5 (1T: f1&f2)",             U5),
    ("U6_02 (2T: f0&f2,f1&f2)",    U5 + [f0 & f2]),
    ("U6_01 (2T: f0&f1,f1&f2)",    U5 + [f0 & f1]),
    ("U6_7  (2T: f1&f2,f0&f1&f2)", U5 + [f0 & f1 & f2]),
    ("U6_5  (2T: f1&f2,[k==5])",   U5 + [f0 & (f2 ^ (f1 & f2))]),
    ("U6_3  (2T: f1&f2,[k==3])",   U5 + [f0 & (f1 ^ (f1 & f2))]),
    ("U6_9  (2T: f1&f2,f0&f3)",    U5 + [f0 & f3]),
    ("U6_no12_01_02 (2T)",         [f0, f1, f2, f3, f0 & f1, f0 & f2]),
]

print("=== Scanning mod2 pairings x (U5 / U6 bases) for 5+7 = 17-switch routes ===")
for mname, m2 in mod2_cands:
    r6 = {}; r5 = {}
    for k in range(1, 10):
        st = list(range(11 - k)) + [None] * k
        for a, b, m in m2:
            if (m >> k) & 1: st[a], st[b] = st[b], st[a]
        r6[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
        r5[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]
    hits = []
    for bname, bas in bases:
        _, chks = dual_checks(bas)
        s5 = solve_sub(5, r5, 3, 5, chks, max_sols=1, max_conf=5000)
        if not s5: continue
        s6 = solve_sub(6, r6, 3, 7, chks, max_sols=1, max_conf=5000)
        if s6:
            hits.append(bname.split()[0])
    print(f"  {mname:12s}: {', '.join(hits) if hits else 'NONE'}")

# Part 2: Check fusion36's EXACT U7 routes: what happens if we check ALL erasable combos of fusion36's routes
# to see if fusion36 itself left any HMR Toffoli on the table (e.g., can q6/q5/q4/q2 be < 2.75 T?!),
# AND check if U6_02 (fusion36 minus f0&f1!!) works on fusion36_m2!!
print(f"\nDone Part 1 in {time.time()-t0:.2f}s")
