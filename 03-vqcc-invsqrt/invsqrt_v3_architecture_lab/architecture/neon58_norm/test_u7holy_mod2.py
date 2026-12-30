"""2-second test of U7_HOLY = [f0, f1, f2, f3, f0&f1, f1&f2, f0&f3] and U7_M = [f0, f1, f2, f3, f0&f2, f1&f2, f0&f1&f2]
on fusion36's mod-2 pairings (and reversed/permuted pairings)!"""
import time
from pysat.solvers import Solver
from pysat.card import CardEnc, EncType

def mask_of(fn):
    return sum((fn(k) & 1) << k for k in range(10))

f0 = mask_of(lambda k: k & 1)
f1 = mask_of(lambda k: (k >> 1) & 1)
f2 = mask_of(lambda k: (k >> 2) & 1)
f3 = mask_of(lambda k: (k >> 3) & 1)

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

def reqs_after_mod2(mod2_sws):
    """Given 5 mod-2 swaps (a, b, mask) applied at start (forward order) on L=11,
    return (reqs_even_6, reqs_odd_5) on wires [0,2,4,6,8,10] and [1,3,5,7,9]!"""
    reqs6 = {}; reqs5 = {}
    for k in range(1, 10):
        st = list(range(11 - k)) + [None] * k
        for a, b, m in mod2_sws:
            if (m >> k) & 1: st[a], st[b] = st[b], st[a]
        # Every live item v at position p needs to reach v + k!
        # Check parity: p and v+k must have SAME parity so even stays in even and odd stays in odd!
        r6 = []; r5 = []
        for p, v in enumerate(st):
            if v is None: continue
            dst = v + k
            assert (p % 2) == (dst % 2), (k, p, v, dst)
            if p % 2 == 0:
                r6.append((p // 2, dst // 2))
            else:
                r5.append((p // 2, dst // 2))
        reqs6[k] = r6
        reqs5[k] = r5
    return reqs6, reqs5

def solve_sub(L, reqs_by_k, D, max_sw, checks, conf_budget=40000):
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

# Test fusion36's reversed pairing (0,7),(2,5),(4,3),(6,1),(8,9) with f0!
mod2_rev = [(0, 7, f0), (2, 5, f0), (4, 3, f0), (6, 1, f0), (8, 9, f0)]
r6_rev, r5_rev = reqs_after_mod2(mod2_rev)
# Also test shifted pairings: e.g. (0,3),(2,1),(4,7),(6,5),(8,9), (0,5),(2,3),(4,1),(6,7),(8,9), etc.!
pairings = [
    ("fusion36_rev (07,25,43,61,89)", [(0, 7, f0), (2, 5, f0), (4, 3, f0), (6, 1, f0), (8, 9, f0)]),
    ("rev_all      (09,27,45,63,81)", [(0, 9, f0), (2, 7, f0), (4, 5, f0), (6, 3, f0), (8, 1, f0)]),
    ("swap2        (03,21,47,65,89)", [(0, 3, f0), (2, 1, f0), (4, 7, f0), (6, 5, f0), (8, 9, f0)]),
    ("cyc1         (01,23,45,67,89)", [(0, 1, f0), (2, 3, f0), (4, 5, f0), (6, 7, f0), (8, 9, f0)]),
]

for bname, B in [
    ("U7_HOLY (f01,f12,f03)", [f0, f1, f2, f3, f0&f1, f1&f2, f0&f3]),
    ("U7_M    (f02,f12,f012)", [f0, f1, f2, f3, f0&f2, f1&f2, f0&f1&f2]),
    ("U7_N    (f02,f12,f03)", [f0, f1, f2, f3, f0&f2, f1&f2, f0&f3]),
]:
    dim, chks = dual_checks(B)
    print(f"\n=== {bname} ===", flush=True)
    for pname, m2 in pairings:
        r6, r5 = reqs_after_mod2(m2)
        st5, dt5, sw5 = solve_sub(5, r5, 3, 5, chks, 25000)
        st6, dt6, sw6 = solve_sub(6, r6, 3, 7, chks, 25000)
        print(f"  {pname:32s}: L5={st5:7s}({dt5:.2f}s) L6(D3)={st6:7s}({dt6:.2f}s)", flush=True)
        if st5 == "SAT" and st6 == "SAT":
            print("    *** BOTH SAT!! ***")
            print("    L5:", [(s, a, b, bin(m)) for s, a, b, m in sw5])
            print("    L6:", [(s, a, b, bin(m)) for s, a, b, m in sw6])
