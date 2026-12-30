"""Test if Reverse NORM's 5+7+5 shift network fits in a 6-dim subspace U6 (2 ANDs instead of 3 -> -1.0 T!)
or 5-dim subspace U5 (1 AND instead of 3 -> -2.0 T!), AND check exact erasure cost of the 6 scale wires!
Remember:
  In fusion36 Reverse NORM:
    U = [f0, f1, f2, f3, f0&f1, f0&f2, f1&f2] (7 wires = 3 ANDs).
    fold_e_phase ONLY needs U[6] = f1&f2!
  If a 17-swap (or <=17-swap!) L=11, K=9 network uses ONLY controls in span(f0, f1, f2, f3, f1&f2, P_extra)
  (only 2 ANDs total -> saves 1.0 T!!), OR ONLY span(f0, f1, f2, f3, f1&f2) (only 1 AND total -> saves 2.0 T!!):
  Let's check ALL candidate 1-product (U5) and 2-product (U6) subspaces on the 5+7+5 decomposition in 2 seconds!
"""
import time, itertools
from pysat.solvers import Solver
from pysat.card import CardEnc, EncType

def u_vec(k):
    f0, f1, f2, f3 = k & 1, (k >> 1) & 1, (k >> 2) & 1, (k >> 3) & 1
    return [f0, f1, f2, f3, f0 & f1, f0 & f2, f1 & f2, f0 & f3, f0 & f1 & f2]

def mask_of(fn):
    return sum((fn(k) & 1) << k for k in range(10))

# Compute parity checks (dual space over k=1..9) for any list of basis masks (over k=1..9, bit 0 = 0)
def dual_checks(basis_masks):
    # Each mask is 9 bits (k=1..9 shifted right by 1)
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
    # Dual basis vectors
    free = [c for c in range(9) if c not in pivs]
    checks = []
    for fc in free:
        v = (1 << fc)
        for p, w in pivs.items():
            if (w >> fc) & 1:
                v |= (1 << p)
        checks.append([k + 1 for k in range(9) if (v >> k) & 1])
    return len(pivs), checks

# Wait: in a 5+7+5 network for L=11, K=9:
# Stage 0 (5 switches, applied LAST in reverse / FIRST in forward):
#   Pairs even positions {0,2,4,6,8} with odd positions {p0,p1,p2,p3,p4} = perm of {1,3,5,7,9}!
#   Control for EVERY switch is f0 (so at k odd, even <-> odd; at k even, no swap)!
#   WAIT A SECOND!! In fusion36 routes[0]:
#     (0,7), (2,5), (4,3), (6,1) ALL had control f0!
#     ONLY (8,9) had control f0 ^ f0f2 (and was postponed so it only used P1^P2, acting on k=1 only!).
#   WAIT: Why didn't (8,9) JUST USE f0 TOO?!
#   CHECK! If ALL 5 switches (0,1),(2,3),(4,5),(6,7),(8,9) use control f0 (just 1 wire, ZERO extra products!!):
#     At k=0..9:
#       If k even (k=2q, q=0..4): even positions {0,2,4,6,8,10} shift by q in {0,1,2,3,4};
#                                 odd  positions {1,3,5,7,9}   shift by q in {0,1,2,3,4}!
#       If k odd  (k=2q+1, q=0..4):
#         After swapping (0,1),(2,3),(4,5),(6,7),(8,9) (in forward order):
#           Original even 0,2,4,6,8 are at odd 1,3,5,7,9 -> need to reach 1+2q, 3+2q, ... = shift by q in {0..4} on {1,3,5,7,9}!!
#           Original odd 1,3,5,7,9 are at even 0,2,4,6,8 -> need to reach 2+2q, 4+2q, ... = shift by q+1 in {1..5} on {0,2,4,6,8,10}!!
#   HOLD EVERYTHING!! LOOK AT THE TWO SUBPROBLEMS WHEN ALL 5 MOD-2 SWITCHES USE PURE `f0`!!
#     1. Odd subproblem on 5 wires {1,3,5,7,9}:
#        Shift by q = (k >> 1) in {0, 1, 2, 3, 4}!!
#        NOTICE: q = (k >> 1) DEPENDS *ONLY* ON (f1, f2, f3) — IT DOES *NOT* DEPEND ON f0 AT ALL!!
#        Wait: q in {0, 1, 2, 3, 4} is a function of (f1, f2, f3) ONLY!
#        The ONLY nonlinear product of (f1, f2, f3) is **f1 & f2** (since f3&f1 = f3&f2 = 0!!)!!
#        SO THE ENTIRE 5-SWITCH ODD SUBPROBLEM USES *ONLY* {f1, f2, f3, f1&f2} — ZERO f0&f1, ZERO f0&f2!!
#     2. Even subproblem on 6 wires {0,2,4,6,8,10}:
#        Shift by s(k) = (k + 1) >> 1:
#          k=0 -> 0, k=1 -> 1, k=2 -> 1, k=3 -> 2, k=4 -> 2, k=5 -> 3, k=6 -> 3, k=7 -> 4, k=8 -> 4, k=9 -> 5!!
#        HOLD EVERYTHING!! CHECK IF THE 7-SWITCH L=6 SUBPROBLEM FOR s(k) = (k+1)>>1 FITS IN:
#          (a) U5 = {f0, f1, f2, f3, f1&f2} (ONLY 1 PRODUCT -> SAVES **2.0 FULL TOFFOLIS**!!)?!
#          (b) U6 = {f0, f1, f2, f3, f1&f2, P_extra} (ONLY 2 PRODUCTS -> SAVES **1.0 FULL TOFFOLI**!!)?!

def solve_sub(L, shift_of_k, D, max_sw, checks, conf_budget=100000):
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
                for b_i in range(a_i + 1, len(inc)):
                    clauses.append([-inc[a_i], -inc[b_i]])
    all_y = [y[s][p] for s in range(D) for p in range(P)]
    ce = CardEnc.atmost(lits=all_y, bound=max_sw, top_id=nv, encoding=EncType.seqcounter)
    nv = max(nv, ce.nv); clauses.extend(ce.clauses)
    act = {k: [[new_v() for _ in range(P)] for _ in range(D)] for k in range(1, 10)}
    for k in range(1, 10):
        for s in range(D):
            for p in range(P):
                clauses.append([-act[k][s][p], y[s][p]])
    def add_xor_zero(lits):
        if len(lits) == 1:
            clauses.append([-lits[0]]); return
        cur = lits[0]
        for nxt in lits[1:-1]:
            aux = new_v()
            clauses.append([-cur, -nxt, -aux]); clauses.append([-cur, nxt, aux])
            clauses.append([cur, -nxt, aux]); clauses.append([cur, nxt, -aux])
            cur = aux
        last = lits[-1]
        clauses.append([-cur, last]); clauses.append([cur, -last])
    for s in range(D):
        for p in range(P):
            for chk in checks:
                add_xor_zero([act[k][s][p] for k in chk])
    for k in range(1, 10):
        sh = shift_of_k(k)
        # Live items for k in original L=11:
        # In even subproblem (6 wires = pos 0,2,4,6,8,10):
        #   if k even: original even items 0..5-(k//2) -> shift by k//2
        #   if k odd:  original odd items now at even 0..4-(k//2) -> shift by (k+1)//2 (note: pos 5-(k//2)..5 are ZERO!)
        n_live = (11 - k + 1) // 2 if (k % 2 == 0) else (11 - k) // 2
        if L == 5:
            # Odd subproblem (5 wires = pos 1,3,5,7,9):
            n_live = (11 - k) // 2 if (k % 2 == 0) else (11 - k + 1) // 2
            # Wait: for k=1, original even 0,2,4,6,8 (5 items!) are at 1,3,5,7,9 -> shift by 0!
            # For k=0, 1,3,5,7,9 shift by 0.
            # For k=2, 1,3,5,7 (4 items) shift by 1 -> 3,5,7,9.
            # For k=3, original even 0,2,4,6 (4 items) at 1,3,5,7 shift by 1 -> 3,5,7,9.
            # In general for L=5: n_live = 5 - sh!
            n_live = 5 - sh
        else:
            # For L=6: check!
            # k=0: sh=0, 6 live (0..5)
            # k=1: sh=1, original odd 1,3,5,7,9 at even 0,2,4,6,8 -> 5 live (0..4 -> 1..5)! (pos 5 is x_10=0!)
            # k=2: sh=1, original even 0,2,4,6,8 -> 5 live (0..4 -> 1..5)!
            # k=3: sh=2, 4 live (0..3 -> 2..5)!
            # k=9: sh=5, 1 live (0 -> 5)!
            n_live = 6 - sh
        for i in range(n_live):
            pos = [[None]*L for _ in range(D + 1)]
            for w in range(L):
                pos[0][w] = (w == i); pos[D][w] = (w == i + sh)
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
            sws = [z for z in sws if z[3]]
            return "SAT", dt, len(sws), sws
        return ("UNSAT" if res is False else "TIMEOUT"), dt, None, None

# Test U4 (0 products!), U5 (1 product: f1&f2!), and U6 (2 products: f1&f2 + extra)!
f0_m = mask_of(lambda k: k & 1)
f1_m = mask_of(lambda k: (k >> 1) & 1)
f2_m = mask_of(lambda k: (k >> 2) & 1)
f3_m = mask_of(lambda k: (k >> 3) & 1)
f12_m = f1_m & f2_m
f01_m = f0_m & f1_m
f02_m = f0_m & f2_m
f03_m = f0_m & f3_m

print("=== Test Odd subproblem L=5 (sh = k >> 1) in U5 = [f0, f1, f2, f3, f1&f2] (ONLY 1 PRODUCT!) ===")
dim, chks5 = dual_checks([f0_m, f1_m, f2_m, f3_m, f12_m])
for max_sw in (5, 6):
    st, dt, cnt, sws = solve_sub(5, lambda k: k >> 1, 3, max_sw, chks5)
    print(f"  L=5 U5 D=3 max_sw={max_sw}: {st} ({dt:.2f}s) cnt={cnt}")
    if sws:
        print("    sws:", [(s, a, b, bin(m)) for s, a, b, m in sws])
        break

print("\n=== Test Even subproblem L=6 (sh = (k+1) >> 1) in U5 (1 prod) and U6 (2 prods)! ===")
candidates = [
    ("U5 (f1&f2 ONLY! -2 T!)", [f0_m, f1_m, f2_m, f3_m, f12_m]),
    ("U6 (f1&f2, f0&f1)", [f0_m, f1_m, f2_m, f3_m, f12_m, f01_m]),
    ("U6 (f1&f2, f0&f2)", [f0_m, f1_m, f2_m, f3_m, f12_m, f02_m]),
    ("U6 (f1&f2, f0&(f1^f2))", [f0_m, f1_m, f2_m, f3_m, f12_m, f01_m ^ f02_m]),
    ("U6 (f1&f2, f0&f3)", [f0_m, f1_m, f2_m, f3_m, f12_m, f03_m]),
    ("U6 (f1&f2, (f0^f1)&(f0^f2))", [f0_m, f1_m, f2_m, f3_m, f12_m, (f0_m ^ f1_m) & (f0_m ^ f2_m)]),
    ("U6 (f1&f2, f0&(f1^f3))", [f0_m, f1_m, f2_m, f3_m, f12_m, f0_m & (f1_m ^ f3_m)]),
    ("U6 (f1&f2, f0&(f2^f3))", [f0_m, f1_m, f2_m, f3_m, f12_m, f0_m & (f2_m ^ f3_m)]),
    ("U6 (f1&f2, f0&(f1^f2^f3))", [f0_m, f1_m, f2_m, f3_m, f12_m, f0_m & (f1_m ^ f2_m ^ f3_m)]),
]
for name, basis in candidates:
    dim, chks = dual_checks(basis)
    st, dt, cnt, sws = solve_sub(6, lambda k: (k + 1) >> 1, 3, 7, chks, conf_budget=80000)
    print(f"  L=6 {name:28s} (dim={dim}) D=3 bnd=7: {st:7s} ({dt:.2f}s) cnt={cnt}", flush=True)
    if st != "SAT":
        st4, dt4, cnt4, sws4 = solve_sub(6, lambda k: (k + 1) >> 1, 4, 7, chks, conf_budget=80000)
        print(f"      -> D=4 bnd=7: {st4:7s} ({dt4:.2f}s) cnt={cnt4}", flush=True)
        if sws4:
            print("         sws:", [(s, a, b, bin(m)) for s, a, b, m in sws4])
    else:
        print("      sws:", [(s, a, b, bin(m)) for s, a, b, m in sws])
