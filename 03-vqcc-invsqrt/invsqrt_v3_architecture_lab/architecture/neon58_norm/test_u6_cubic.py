"""3-second test of U6 bases with f0&f1&f2 (2 products total instead of 3 -> -1.0 T in Reverse NORM!)
AND check if ANY 1-product change to routes[0]/routes[1] works with only 2 U-products,
AND check if SMALL_N with n1^n2==n3 exists!"""
import sys, time
sys.path.insert(0, 'architecture/neon58_norm/fusion36')
sys.path.insert(0, 'architecture/neon58_norm/fusion36/vendor')
from pysat.solvers import Solver
from pysat.card import CardEnc, EncType

def mask_of(fn):
    return sum((fn(k) & 1) << k for k in range(10))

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

def solve_sub6(shift_of_k, D, max_sw, checks, conf_budget=40000):
    L = 6
    pairs = [(a, b) for a in range(L) for b in range(a + 1, L)]
    P = len(pairs); pair_id = {p: i for i, p in enumerate(pairs)}
    nv = 0
    def new_v():
        nonlocal nv; nv += 1; return nv
    y = [[new_v() for _ in range(P)] for _ in range(D)]
    clauses = []
    for s in range(D):
        for w in range(L):
            inc = [y[s][pair_id[(min(w, u), max(w, u))]] for u in range(L) if u != w]
            for a_i in range(len(inc)):
                for b_i in range(a_i + 1, len(inc)): clauses.append([-inc[a_i], -inc[b_i]])
    all_y = [y[s][p] for s in range(D) for p in range(P)]
    ce = CardEnc.atmost(lits=all_y, bound=max_sw, top_id=nv, encoding=EncType.seqcounter)
    nv = max(nv, ce.nv); clauses.extend(ce.clauses)
    act = {k: [[new_v() for _ in range(P)] for _ in range(D)] for k in range(1, 10)}
    for k in range(1, 10):
        for s in range(D):
            for p in range(P): clauses.append([-act[k][s][p], y[s][p]])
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
        for p in range(P):
            for chk in checks: add_xor_zero([act[k][s][p] for k in chk])
    for k in range(1, 10):
        sh = shift_of_k(k)
        for i in range(6 - sh):
            pos = [[None]*L for _ in range(D + 1)]
            for w in range(L): pos[0][w] = (w == i); pos[D][w] = (w == i + sh)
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
            return "SAT", dt, len([z for z in sws if z[3]]), [z for z in sws if z[3]]
        return ("UNSAT" if res is False else "TIMEOUT"), dt, None, None

f0 = mask_of(lambda k: k & 1)
f1 = mask_of(lambda k: (k >> 1) & 1)
f2 = mask_of(lambda k: (k >> 2) & 1)
f3 = mask_of(lambda k: (k >> 3) & 1)
f01 = f0 & f1; f02 = f0 & f2; f12 = f1 & f2; f03 = f0 & f3; f012 = f0 & f1 & f2

# Test 2-product bases with cubic f012 (computed as t1=a&b, t2=t1&c -> ONLY 2 ANDs total!!):
for name, b in [
    ("t1=f0&f1, t2=f0&f1&f2", [f0, f1, f2, f3, f01, f012]),
    ("t1=f1&f2, t2=f0&f1&f2", [f0, f1, f2, f3, f12, f012]),
    ("t1=f0&f2, t2=f0&f1&f2", [f0, f1, f2, f3, f02, f012]),
    ("t1=f0&f1, t2=f1&f2, t3=f0&f1&f2 (U7c)", [f0, f1, f2, f3, f01, f12, f012]),
    ("U7 std (f01,f02,f12)", [f0, f1, f2, f3, f01, f02, f12]),
]:
    dim, chks = dual_checks(b)
    st, dt, cnt, sws = solve_sub6(lambda k: (k + 1) >> 1, 3, 7, chks)
    print(f"  L=6 {name:38s} (dim={dim}) D=3 bnd=7: {st:7s} ({dt:.2f}s) cnt={cnt}")
    if sws: print("    sws:", [(s, a, b, bin(m)) for s, a, b, m in sws])

# Check if L=5 (sh = k >> 1) works in [f0, f1, f2, f3, f01, f012]!
print("\nCheck L=5 (sh=k>>1) in [f0,f1,f2,f3,f01,f012] (no f12):")
# Note: sh=k>>1 only depends on f1,f2,f3 -> without f12, is L=5 possible in 5 swaps?
# Check dual_checks on L=5!
L = 5
pairs5 = [(a, b) for a in range(L) for b in range(a + 1, L)]
# In L=5, k=2,3 -> sh=1, k=4,5 -> sh=2, k=6,7 -> sh=3, k=8,9 -> sh=4.
# Without f1&f2, functions of (f1,f2,f3) only span {f1, f2, f3} (dim 3), whereas sh has 4 nonzero values -> need f1&f2!
# Wait: WITH t1 = f1&f2 and t2 = f0&f1&f2, L=5 ALREADY works (we proved U5=[f0,f1,f2,f3,f12] works in 5 swaps!)!
# Let's check if t1=f1&f2, t2=f0&f1&f2 works for L=6 in D=4!
dim, chks = dual_checks([f0, f1, f2, f3, f12, f012])
st, dt, cnt, sws = solve_sub6(lambda k: (k + 1) >> 1, 4, 7, chks, conf_budget=80000)
print(f"  L=6 [f0,f1,f2,f3,f12,f012] D=4 bnd=7: {st:7s} ({dt:.2f}s) cnt={cnt}")
if sws: print("    sws:", [(s, a, b, bin(m)) for s, a, b, m in sws])
