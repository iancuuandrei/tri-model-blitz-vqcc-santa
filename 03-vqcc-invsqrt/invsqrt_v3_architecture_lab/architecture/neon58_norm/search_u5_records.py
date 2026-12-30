"""Generate diverse U5 = [f0, f1, f2, f3, f1&f2] (1-product!) 17-switch routes for L=11, K=9,
and check EXACT degree-2 repair coverage of P_2..P_9 (with AND without cross-lane hm/general degree-2 terms)!!"""
import time, random
import numpy as np
from pysat.solvers import Solver
from pysat.card import CardEnc, EncType

def mask_of(fn):
    return sum((fn(k) & 1) << k for k in range(10))

f0 = mask_of(lambda k: k & 1)
f1 = mask_of(lambda k: (k >> 1) & 1)
f2 = mask_of(lambda k: (k >> 2) & 1)
f3 = mask_of(lambda k: (k >> 3) & 1)
f12 = f1 & f2
U5 = [f0, f1, f2, f3, f12]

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

dim5, chks5 = dual_checks(U5)
assert dim5 == 5

def enumerate_sub_u5(L, reqs_by_k, D, max_sw, max_sols=15):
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
            for chk in chks5: add_xor_zero([act[k][s][p] for k in chk])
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
            if not slv.solve(): break
            m = set(slv.get_model())
            sws = [(s, a, b, sum((1<<k) for k in range(1, 10) if act[k][s][p] in m))
                   for s in range(D) for p, (a, b) in enumerate(pairs) if y[s][p] in m]
            sols.append([z for z in sws if z[3]])
            # Block exact same set of edges y
            block = [-y[s][p] for s in range(D) for p in range(P_cnt) if y[s][p] in m]
            slv.add_clause(block)
    return sols

# Compute reqs for rev_all (0,9),(2,7),(4,5),(6,3),(8,1) with f0
mod2 = [(0, 9, f0), (2, 7, f0), (4, 5, f0), (6, 3, f0), (8, 1, f0)]
r6 = {}; r5 = {}
for k in range(1, 10):
    st = list(range(11 - k)) + [None] * k
    for a, b, m in mod2:
        if (m >> k) & 1: st[a], st[b] = st[b], st[a]
    r6[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
    r5[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]

t0 = time.time()
sols5 = enumerate_sub_u5(5, r5, 3, 5, max_sols=12)
sols6 = enumerate_sub_u5(6, r6, 3, 7, max_sols=12)
print(f"Found {len(sols5)} L=5 U5 sols and {len(sols6)} L=6 U5 sols in {time.time()-t0:.2f}s!")

# Also check if rev_all applied at the END (i.e. mod-2 AFTER L=5/L=6, which is just time-reversed!)
# gives DIFFERENT switch diffs (just like routes[0] has mod2 at start and routes[1] has mod2 at end!!)!
# OH!! YES!! Look at fusion36: routes[0] put mod-2 FIRST (sw 0..4), routes[1] put mod-2 LAST (sw 12..16)!!
# Let's build BOTH forward-mod2 routes AND reverse-mod2 routes (conjugating i -> 10 - i reverses input/output!!)!
def make_route(s5, s6, flip=False):
    rt = list(mod2)
    for _, a, b, m in s5: rt.append((2*a+1, 2*b+1, m))
    for _, a, b, m in s6: rt.append((2*a, 2*b, m))
    if flip:
        # Time-reverse + position-reverse (i -> 10 - i): ALSO shifts [0..10-k, None*k] -> [None*k, 0..10-k]!!
        rt = [(10 - b, 10 - a, m) for a, b, m in reversed(rt)]
    for k in range(10):
        st = list(range(11 - k)) + [None] * k
        for a, b, m in rt:
            if (m >> k) & 1: st[a], st[b] = st[b], st[a]
        assert st == [None] * k + list(range(11 - k))
    return rt

def lane_sym_rev(rt):
    sw_sym = [[0]*10 for _ in range(len(rt))]
    for k in range(10):
        st = [0]*k + [1 << i for i in range(11 - k)]
        for i in range(len(rt) - 1, -1, -1):
            a, b, m = rt[i]
            if (m >> k) & 1:
                sw_sym[i][k] = st[a] ^ st[b]
                st[a], st[b] = st[b], st[a]
    x_sym = [[(1 << p) if p < 11 - k else 0 for k in range(10)] for p in range(11)]
    return x_sym, sw_sym

def solve_zero(x_sym, sw_sym, c_cls, zero_ks):
    cols = x_sym + sw_sym
    check_ks = list(zero_ks) + list(range(c_cls, 10))
    col_pk = [sum(col[k] << (11 * ik) for ik, k in enumerate(check_ks)) for col in cols]
    tgt = sum(((1 << (10 - c_cls)) if k == c_cls else 0) << (11 * ik) for ik, k in enumerate(check_ks))
    basis = {}
    for j, w in enumerate(col_pk):
        m = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in basis: basis[p] = (w, m); break
            a, b = basis[p]; w ^= a; m ^= b
    sol = 0; z = tgt
    while z:
        p = z.bit_length() - 1
        if p not in basis: return None
        a, b = basis[p]; sol ^= b; z ^= a
    return sol

# Build pool of U5 routes (normal + flipped!) and find the pair (even, odd) with MAXIMUM coverage of c=1..8!
pool = []
for i in range(min(4, len(sols5))):
    for j in range(min(4, len(sols6))):
        pool.append((f"N_{i}_{j}", make_route(sols5[i], sols6[j], False)))
        pool.append((f"F_{i}_{j}", make_route(sols5[i], sols6[j], True)))

syms = [(nm, rt, *lane_sym_rev(rt)) for nm, rt in pool]
best_pair = (-1, None)
# Check normal x flipped pairs first (just like fusion36!)
for i, (n1, r1, ex, es) in enumerate(syms):
    if not n1.startswith('N'): continue
    for j, (n2, r2, ox, os) in enumerate(syms):
        if not n2.startswith('F'): continue
        cov = []
        for c_cls in range(1, 9):
            ok = False
            for mask in range(1 << c_cls):
                ze = [k for k in range(c_cls) if (mask >> k) & 1]
                zo = [k for k in range(c_cls) if not ((mask >> k) & 1)]
                if solve_zero(ex, es, c_cls, ze) is not None and solve_zero(ox, os, c_cls, zo) is not None:
                    ok = True; break
            if ok: cov.append(c_cls)
        if len(cov) > best_pair[0]:
            best_pair = (len(cov), (n1, n2, cov))
            print(f"New best U5 pair ({n1}, {n2}): covered c={cov} (len={len(cov)})", flush=True)
print("Best U5 pair overall:", best_pair)
