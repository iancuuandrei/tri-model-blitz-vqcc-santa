"""Test D=4 for L=6 on U7_std, U7_P9, U6_3, U6_5, U6_7!
Earlier D=3 missed fusion36's own L=6 topology (which has depth 4: 0 appears 3x, 2 appears 3x)!
Also check if U5 (1.00 T) + F_0_2 can beat 5.75 T via ANY postponed switch or D=4 L=6 route!
"""
import time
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
P10 = {j: mask_of(lambda k, j=j: int(k >= j)) for j in range(1, 10)}
one_10 = 0x3FF

U5     = [f0, f1, f2, f3, f1 & f2]
U6_3   = [f0, f1, f2, f3, f1 & f2, f0 & (f1 ^ (f1 & f2))]
U6_5   = [f0, f1, f2, f3, f1 & f2, f0 & (f2 ^ (f1 & f2))]
U6_7   = [f0, f1, f2, f3, f1 & f2, f0 & f1 & f2]
U7_std = [f0, f1, f2, f3, f0 & f1, f0 & f2, f1 & f2]
U7_P9  = [f0, f1, f2, f3, f0 & f1 & f2, f0 & f2, f1 & f2]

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

def solve_sub(L, reqs_by_k, D, max_sw, chks, max_sols=12, max_conf=15000):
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
            if slv.solve_limited() is not True: break
            m = set(slv.get_model())
            sws = [(s, a, b, sum((1<<k) for k in range(1, 10) if act[k][s][p] in m))
                   for s in range(D) for p, (a, b) in enumerate(pairs) if y[s][p] in m]
            sols.append([z for z in sws if z[3]])
            block = [-y[s][p] for s in range(D) for p in range(P_cnt) if y[s][p] in m]
            slv.add_clause(block)
    return sols

# Check D=4 L=6 AND D=4 L=5 for U7_P9 on fusion36's mod2 (fus_r0 & fus_r1) AND U7_std on fus_r0 & fus_r1!
m2_r0 = [(0,7,f0),(2,5,f0),(4,3,f0),(6,1,f0),(8,9,f0^(f0&f2))]
r6_0 = {}; r5_0 = {}
for k in range(1, 10):
    st = list(range(11 - k)) + [None] * k
    for a, b, m in m2_r0:
        if (m >> k) & 1: st[a], st[b] = st[b], st[a]
    r6_0[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
    r5_0[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]

m2_r1 = [(2,1,f0^(f0&f2)), (4,5,f0^(f1&f2)), (6,9,f0), (8,7,f0), (10,3,f0)]
r6_1 = {}; r5_1 = {}
for k in range(1, 10):
    tgt = [None]*k + list(range(11 - k))
    for a, b, m in reversed(m2_r1):
        if (m >> k) & 1: tgt[a], tgt[b] = tgt[b], tgt[a]
    pos_tgt = {v: p for p, v in enumerate(tgt) if v is not None}
    r5_1[k] = [(p // 2, pos_tgt[p] // 2) for p in range(1, 11 - k, 2)]
    r6_1[k] = [(p // 2, pos_tgt[p] // 2) for p in range(0, 11 - k, 2)]

for bname, bas in [("U5", U5), ("U6_3", U6_3), ("U6_5", U6_5), ("U6_7", U6_7), ("U7_P9", U7_P9), ("U7_std", U7_std)]:
    _, chks = dual_checks(bas)
    s5_0 = solve_sub(5, r5_0, 4, 5, chks, max_sols=4, max_conf=8000)
    s6_0 = solve_sub(6, r6_0, 4, 7, chks, max_sols=4, max_conf=8000)
    s5_1 = solve_sub(5, r5_1, 4, 5, chks, max_sols=4, max_conf=8000)
    s6_1 = solve_sub(6, r6_1, 4, 7, chks, max_sols=4, max_conf=8000)
    print(f"  {bname:6s} (D=4): r0=({len(s5_0)}x{len(s6_0)}), r1=({len(s5_1)}x{len(s6_1)})", flush=True)

print(f"Done in {time.time()-t0:.2f}s")
