# SPDX-License-Identifier: Apache-2.0
"""Track C1: Focused SAT search for non-butterfly zero-supported shift networks beating butterfly:
  - NET10 (L=10, K=9): butterfly = 15 CSWAPs -> target <= 14 (-1.00 T drop-in in NORM_fwd!)
  - NET11 (L=11, K=9): butterfly = 17 CSWAPs -> target <= 16 (-1.00 T drop-in in NORM_fwd!)
Uses double-peeling and odd-even / mod-3 first-stage decompositions to shrink the SAT space!
"""
import time
from pysat.solvers import Solver
from pysat.card import CardEnc, EncType


def solve_peeled(L, K, D, max_rem_sw, peel_edges, max_conf=250000, block_wires=None):
    active_wires = sorted(set(range(L)) - set(block_wires or []))
    w2i = {w: i for i, w in enumerate(active_wires)}
    M = len(active_wires)
    reqs = {}
    for k in range(1, K + 1):
        st = list(range(L - k)) + [None] * k
        for a, b, km in peel_edges:
            if (km >> k) & 1:
                st[a], st[b] = st[b], st[a]
        for bw in (block_wires or []):
            want = None if bw < k else (bw - k)
            assert st[bw] == want, f"Blocked wire {bw} at k={k} has {st[bw]}, want {want}"
        plist = []
        for p, v in enumerate(st):
            if v is not None:
                dst = v + k
                if p in w2i:
                    assert dst in w2i
                    plist.append((w2i[p], w2i[dst]))
        if any(a != b for a, b in plist):
            reqs[k] = plist

    pairs = [(a, b) for a in range(M) for b in range(a + 1, M)]
    P = len(pairs); pid = {p: i for i, p in enumerate(pairs)}
    nv = 0
    def new_v():
        nonlocal nv; nv += 1; return nv
    y = [[new_v() for _ in range(P)] for _ in range(D)]
    clauses = []
    for s in range(D):
        for w in range(M):
            inc = [y[s][pid[(min(w, u), max(w, u))]] for u in range(M) if u != w]
            for i in range(len(inc)):
                for j in range(i + 1, len(inc)): clauses.append([-inc[i], -inc[j]])
    all_y = [y[s][p] for s in range(D) for p in range(P)]
    ce = CardEnc.atmost(lits=all_y, bound=max_rem_sw, top_id=nv, encoding=EncType.seqcounter)
    nv = max(nv, ce.nv); clauses.extend(ce.clauses)
    ks = sorted(reqs.keys())
    act = {k: [[new_v() for _ in range(P)] for _ in range(D)] for k in ks}
    for k in ks:
        for s in range(D):
            for p in range(P): clauses.append([-act[k][s][p], y[s][p]])
    for k in ks:
        for src, dst in reqs[k]:
            pos = [[None]*M for _ in range(D + 1)]
            for w in range(M): pos[0][w] = (w == src); pos[D][w] = (w == dst)
            for s in range(1, D):
                for w in range(M): pos[s][w] = new_v()
                clauses.append(list(pos[s]))
                for i in range(M):
                    for j in range(i + 1, M): clauses.append([-pos[s][i], -pos[s][j]])
            for s in range(D):
                for w in range(M):
                    pc = pos[s][w]
                    if pc is False: continue
                    touch = []
                    for u in range(M):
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
    t0 = time.time()
    with Solver(name="cadical195", bootstrap_with=clauses) as slv:
        slv.conf_budget(max_conf)
        res = slv.solve_limited()
        dt = time.time() - t0
        if res is True:
            m = set(slv.get_model())
            sws = [(s, active_wires[a], active_wires[b], sum((1<<k) for k in ks if act[k][s][p] in m))
                   for s in range(D) for p, (a, b) in enumerate(pairs) if y[s][p] in m]
            sws = [z for z in sws if z[3]]
            full = [(a, b, km) for a, b, km in peel_edges] + [(a, b, km) for _, a, b, km in sws]
            for k in range(K + 1):
                st = list(range(L - k)) + [None] * k
                for a, b, km in full:
                    if (km >> k) & 1: st[a], st[b] = st[b], st[a]
                assert st == [None] * k + list(range(L - k)), f"VERIFY FAILED k={k}: {st}"
            return "SAT", dt, full
        return ("UNSAT" if res is False else "TIMEOUT"), dt, None


all_k = lambda K, lo=1: sum(1 << k for k in range(lo, K + 1))

# Test 1: Double-peel on L=10, K=9 (butterfly=15 -> target 14!):
# Stage 0: (0,9) on k>=1 (kills wire 0!), (1,8) on k>=2 (kills wire 1 for k>=2!),
# Stage 1: (1,9) on k=1 -> puts item 0 into wire 1! Now wire 1 ALSO DONE for all k>=1!!
# WAIT A SECOND!! Check if wire 1 is DONE for ALL k>=1 after [(0,9,k>=1), (1,8,k>=2), (1,9,k==1)]!!
#   k=1: st initially [0,1,2,3,4,5,6,7,8,None]
#        (0,9): [None,1,2,3,4,5,6,7,8,0]
#        (1,9): [None,0,2,3,4,5,6,7,8,1] -> wire 0=None (DONE!), wire 1=0 (DONE!)!
#   k>=2: st initially [0..9-k, None..None] (wire 8 is None for k>=2!)
#        (0,9): wire 0=None (DONE!), wire 9=0
#        (1,8): wire 1=None (DONE!), wire 8=1 (or None if k=9)!!
#   SO AFTER ONLY 3 SWAPS, BOTH WIRE 0 AND WIRE 1 ARE 100% DONE FOR ALL k=0..9!!
#   Remaining: 8 wires {2..9} -> need <= 11 swaps (total 3+11 = 14 < 15!!)!!
print("=== DOUBLE-PEEL S(10,9) <= 14 (3 peel + <= 11 on 8 wires!) ===", flush=True)
peel10 = [(0, 9, all_k(9, 1)), (1, 8, all_k(9, 2)), (1, 9, 1 << 1)]
for D in (4, 5):
    for rem in (11, 10):
        st, dt, sol = solve_peeled(10, 9, D, rem, peel10, max_conf=250000, block_wires=[0, 1])
        print(f"  Double-peel S(10,9) <= {3+rem} (D={D}, rem<={rem}): {st} in {dt:.2f}s", flush=True)
        if sol:
            print("  *** FOUND NET10 <= 14!! ***", [(a, b, f"{km:010b}") for a, b, km in sol], flush=True)
            break

# Test 2: Double-peel on L=11, K=9 (butterfly=17 -> target 16!):
# Stage 0: (0,10) on k>=1, (1,9) on k>=2, (1,10) on k=1 -> BOTH wire 0 & wire 1 DONE!
# Remaining: 9 wires {2..10}, need <= 13 swaps (total 3+13 = 16 < 17!)
print("\n=== DOUBLE-PEEL S(11,9) <= 16 (3 peel + <= 13 on 9 wires!) ===", flush=True)
peel11 = [(0, 10, all_k(9, 1)), (1, 9, all_k(9, 2)), (1, 10, 1 << 1)]
for D in (4, 5):
    st, dt, sol = solve_peeled(11, 9, D, 13, peel11, max_conf=250000, block_wires=[0, 1])
    print(f"  Double-peel S(11,9) <= 16 (D={D}, rem<=13): {st} in {dt:.2f}s", flush=True)
    if sol:
        print("  *** FOUND NET11 <= 16!! ***", [(a, b, f"{km:010b}") for a, b, km in sol], flush=True)
        break

# Test 3: Triple-peel on L=10, K=9 -> kill wires 0, 1, 2 -> only 7 wires {3..9} left!
# Wait: wire 2 needs:
#   k>=3: None (swap (2,7) on k>=3 since wire 7 is None for k>=3!)
#   k=2: item 0 (which is on wire 9! swap (2,9) on k=2!)
#   k=1: item 1 (which is ALSO on wire 9! swap (2,9) on k=1 -> BOTH k=1 and k=2 use (2,9)!!)
# WHOA!! (2, 9) ON k in {1, 2} HANDLES BOTH k=1 AND k=2 IN ONE SINGLE SWAP!!
# Let's check! After [(0,9,k>=1), (1,8,k>=2), (1,9,k==1), (2,7,k>=3), (2,9,k in {1,2})]:
#   5 swaps, wires 0, 1, 2 ALL DONE -> ONLY 7 WIRES {3..9} LEFT -> need <= 9 swaps (total 5+9=14!)!!
print("\n=== TRIPLE-PEEL S(10,9) <= 14 (5 peel + <= 9 on 7 wires!) ===", flush=True)
peel10_3 = [
    (0, 9, all_k(9, 1)),
    (1, 8, all_k(9, 2)),
    (1, 9, 1 << 1),
    (2, 7, all_k(9, 3)),
    (2, 9, (1 << 1) | (1 << 2)),
]
for D in (4, 5):
    for rem in (9, 8):
        st, dt, sol = solve_peeled(10, 9, D, rem, peel10_3, max_conf=250000, block_wires=[0, 1, 2])
        print(f"  Triple-peel S(10,9) <= {5+rem} (D={D}, rem<={rem}): {st} in {dt:.2f}s", flush=True)
        if sol:
            print("  *** FOUND NET10 <= 14 (TRIPLE PEEL)!! ***", [(a, b, f"{km:010b}") for a, b, km in sol], flush=True)
            break

print("\n=== TRIPLE-PEEL S(11,9) <= 16 (5 peel + <= 11 on 8 wires!) ===", flush=True)
peel11_3 = [
    (0, 10, all_k(9, 1)),
    (1, 9, all_k(9, 2)),
    (1, 10, 1 << 1),
    (2, 8, all_k(9, 3)),
    (2, 10, (1 << 1) | (1 << 2)),
]
for D in (4, 5):
    for rem in (11, 10):
        st, dt, sol = solve_peeled(11, 9, D, rem, peel11_3, max_conf=250000, block_wires=[0, 1, 2])
        print(f"  Triple-peel S(11,9) <= {5+rem} (D={D}, rem<={rem}): {st} in {dt:.2f}s", flush=True)
        if sol:
            print("  *** FOUND NET11 <= 16 (TRIPLE PEEL)!! ***", [(a, b, f"{km:010b}") for a, b, km in sol], flush=True)
            break
