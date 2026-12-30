"""Test U7_HOLY = [f0, f1, f2, f3, f0&f1, f1&f2, f0&f3] AND U7_M = [f0, f1, f2, f3, f0&f2, f1&f2, f0&f1&f2]:
1. Does a 17-switch L=11, K=9 route exist in span(U7_HOLY) / span(U7_M)?
2. Does a pair (rt_even, rt_odd) exist with ZERO-Toffoli degree-2 repairs for P9, P8, P7, P3 (giving <= 2.50 T vs 2.75 T,
   or even <= 2.00 T if P6/P5/P4/P2 also get a record!)?
"""
import time, itertools
from pysat.solvers import Solver
from pysat.card import CardEnc, EncType

def mask_of(fn):
    return sum((fn(k) & 1) << k for k in range(10))

f0 = mask_of(lambda k: k & 1)
f1 = mask_of(lambda k: (k >> 1) & 1)
f2 = mask_of(lambda k: (k >> 2) & 1)
f3 = mask_of(lambda k: (k >> 3) & 1)
P = {i: mask_of(lambda k, i=i: int(k >= i)) for i in range(1, 10)}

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

# Notice in fusion36 routes[0] and routes[1], HOW did fusion36 make a 5+7+5 route fit in U7_std = [f0..f3, f01, f02, f12]?
# Look at routes[0] sw 0..4:
#   (0,7), (2,5), (4,3), (6,1) with control f0, AND (8,9) with control f0 ^ f0f2!
# Because (0,7),(2,5),(4,3),(6,1) reverses {1,3,5,7} and (8,9) flips on k=1,3,9 (NOT 5,7!),
# let's check for ANY basis B of dim 7: does L=6 (sh=(k+1)>>1) OR L=6 with modified (8,9) fit in B?!
def solve_sub(L, reqs_by_k, D, max_sw, checks, conf_budget=50000):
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
            for chk in checks: add_xor_zero([act[k][s][p] for k in chk])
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
    t0 = time.time()
    with Solver(name='cadical195', bootstrap_with=clauses) as slv:
        slv.conf_budget(conf_budget)
        res = slv.solve_limited()
        dt = time.time() - t0
        if res is True:
            m = set(slv.get_model())
            sws = [(s, a, b, sum((1<<k) for k in range(1, 10) if act[k][s][p] in m))
                   for s in range(D) for p, (a, b) in enumerate(pairs) if y[s][p] in m]
            return "SAT", dt, [z for z in sws if z[3]]
        return ("UNSAT" if res is False else "TIMEOUT"), dt, None

# Test U7_HOLY = [f0, f1, f2, f3, f0&f1, f1&f2, f0&f3] AND U7_M = [f0, f1, f2, f3, f0&f2, f1&f2, f0&f1&f2]
# AND U7_N = [f0, f1, f2, f3, f0&f2, f1&f2, f0&f3] on standard (0,1),(2,3),(4,5),(6,7),(8,9) mod-2 split
# where (8,9) ONLY needs to swap at k == 1 (so its control can be ANY mask in span(B) with bit 1 == 1 and bit 2 == 0!!)!
# WAIT A SECOND!! CHECK THAT!!
# For k >= 3, at stage 0 (forward!), items 8 and 9 are BOTH ZERO (None)!!
# Wait: in forward order, for k=1: 0..9 live, 10 None -> (8,9) swaps live 8,9!
# For k=2: 0..8 live, 9,10 None -> (8,9) does NOT swap (k even!).
# For k>=3: 8 and 9 are BOTH None!! So (8,9)'s control at k=3,4,5,6,7,8,9 is 100% DON'T CARE!!
#Wait: for k=1, (8,9) MUST swap; for k=2, (8,9) MUST NOT swap!
# That's why fusion36 put (8,9) with control f0^f0f2 — ANY control in span(B) with c(1)=1, c(2)=0 works!
# AND similarly for (6,7): k>=5 BOTH 6,7 are None! For (4,5): k>=7 BOTH 4,5 are None! For (2,3): k>=9 BOTH 2,3 are None!
# Wait: if all 5 use f0, let's check both L=5 and L=6 in U7_HOLY, U7_M, U7_N!
reqs5 = {k: [(i, i + (k >> 1)) for i in range(5 - (k >> 1))] for k in range(1, 10)}
reqs6 = {k: [(i, i + ((k + 1) >> 1)) for i in range(6 - ((k + 1) >> 1))] for k in range(1, 10)}

for name, B in [
    ("U7_HOLY (f01, f12, f03)", [f0, f1, f2, f3, f0&f1, f1&f2, f0&f3]),
    ("U7_M    (f02, f12, f012)", [f0, f1, f2, f3, f0&f2, f1&f2, f0&f1&f2]),
    ("U7_N    (f02, f12, f03)", [f0, f1, f2, f3, f0&f2, f1&f2, f0&f3]),
    ("U7_C    (f01, f12, f012)", [f0, f1, f2, f3, f0&f1, f1&f2, f0&f1&f2]),
]:
    dim, chks = dual_checks(B)
    st5, dt5, sw5 = solve_sub(5, reqs5, 3, 5, chks)
    st6, dt6, sw6 = solve_sub(6, reqs6, 3, 7, chks)
    print(f"{name:26s}: L=5(D=3,5)={st5:7s}({dt5:.2f}s) | L=6(D=3,7)={st6:7s}({dt6:.2f}s)")
    if st6 != "SAT":
        st6b, dt6b, sw6b = solve_sub(6, reqs6, 4, 7, chks, conf_budget=30000)
        print(f"    -> L=6(D=4,7)={st6b:7s}({dt6b:.2f}s)")
    if sw6:
        print("    L=6 sws:", [(s, a, b, bin(m)) for s, a, b, m in sw6])
