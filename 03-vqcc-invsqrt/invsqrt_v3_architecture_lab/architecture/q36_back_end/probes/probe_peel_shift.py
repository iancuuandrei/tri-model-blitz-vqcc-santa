# SPDX-License-Identifier: Apache-2.0
"""Proper 1-wire & 2-wire peeling SAT search generalizing S(8,7)=11 to:
  - S(9,8)  <= 12 (butterfly = 13)
  - S(10,9) <= 14 (butterfly = 15)  [NET10 in Forward NORM!]
  - S(11,9) <= 16 (butterfly = 17)  [NET11 in Forward NORM & Reverse NORM!]
Key insight from our S(8,7)=11 solution:
  Swap (0, L-1) fires on all k>=1 (or k in S_peel), RETIRING wire 0 forever!
  Other wires ARE ALLOWED to swap in stage 0 in parallel with (0, L-1)!
  Removing wire 0 reduces the problem from L wires to (L-1) wires and from K to (K-1) shifts!
"""
import os, sys, time
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

from pysat.solvers import Solver
from pysat.card import CardEnc, EncType

def solve_general_routing(L, req_by_k, D, max_sw, max_conf=150000, stage0_forbid=None, sym_break=False):
    """Find <= max_sw disjoint-matching swaps in D stages on wires 0..L-1 realizing req_by_k[k] = [(src, dst), ...]."""
    pairs = [(a, b) for a in range(L) for b in range(a + 1, L)]
    P = len(pairs)
    pid = {p: i for i, p in enumerate(pairs)}
    ks = sorted(req_by_k.keys())
    nv = 0
    def new_v():
        nonlocal nv; nv += 1; return nv
    y = [[new_v() for _ in range(P)] for _ in range(D)]
    clauses = []
    for s in range(D):
        for w in range(L):
            inc = [y[s][pid[(min(w, u), max(w, u))]] for u in range(L) if u != w]
            for i in range(len(inc)):
                for j in range(i + 1, len(inc)):
                    clauses.append([-inc[i], -inc[j]])
    if stage0_forbid:
        for w in stage0_forbid:
            for u in range(L):
                if u != w:
                    clauses.append([-y[0][pid[(min(w, u), max(w, u))]]])
    all_y = [y[s][p] for s in range(D) for p in range(P)]
    ce = CardEnc.atmost(lits=all_y, bound=max_sw, top_id=nv, encoding=EncType.seqcounter)
    nv = max(nv, ce.nv); clauses.extend(ce.clauses)

    act = {k: [[new_v() for _ in range(P)] for _ in range(D)] for k in ks}
    for k in ks:
        for s in range(D):
            for p in range(P):
                clauses.append([-act[k][s][p], y[s][p]])

    for k in ks:
        for src, dst in req_by_k[k]:
            pos = [[None] * L for _ in range(D + 1)]
            for w in range(L):
                pos[0][w] = (w == src)
                pos[D][w] = (w == dst)
            for s in range(1, D):
                for w in range(L):
                    pos[s][w] = new_v()
                clauses.append(list(pos[s]))
                for i in range(L):
                    for j in range(i + 1, L):
                        clauses.append([-pos[s][i], -pos[s][j]])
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

    t0 = time.time()
    with Solver(name="cadical195", bootstrap_with=clauses) as slv:
        slv.conf_budget(max_conf)
        res = slv.solve_limited()
        dt = time.time() - t0
        if res is True:
            m = set(slv.get_model())
            sws = [(s, a, b, sum((1 << k) for k in ks if act[k][s][p] in m))
                   for s in range(D) for p, (a, b) in enumerate(pairs) if y[s][p] in m]
            sws = [z for z in sws if z[3]]
            return "SAT", dt, sws
        return ("UNSAT" if res is False else "TIMEOUT"), dt, None

def test_peel_1wire(L, K, max_total, D=4, max_conf=120000):
    """Peel (0, L-1) on all k=1..K (retiring wire 0 forever! Note: wire L-1 is None for all k>=1!).
    After (0, L-1) on k=1..K:
      - item 0 is at position L-1, wants to reach k (already at L-1 if k == L-1!).
      - items 1..L-1-k are at 1..L-1-k, want to reach 1+k..L-1!
    Re-index remaining wires {1..L-1} -> {0..L-2} (size L-1)!
    Wire L-1 (now L-2) cannot be swapped in stage 0 (since (0, L-1) uses it in stage 0)!
    """
    req = {}
    for k in range(1, K + 1):
        pairs_k = []
        if k < L - 1:
            pairs_k.append((L - 2, k - 1))  # item 0 at old pos L-1 (new L-2) -> old pos k (new k-1)
        for src in range(1, L - k):
            pairs_k.append((src - 1, src + k - 1))
        if pairs_k:
            req[k] = pairs_k
    # Wait: if D=4 and stage0_forbid={L-2}, wire L-2 only gets stages 1..D-1!
    st, dt, sws = solve_general_routing(L - 1, req, D, max_total - 1, max_conf=max_conf, stage0_forbid={L - 2})
    print(f"  1-wire peel (0,{L-1}) L={L:2d}, K={K} <= {max_total:2d} (D={D}, sub={L-1}w <= {max_total-1}): {st} in {dt:.2f}s", flush=True)
    if sws:
        # Lift back to original wires 0..L-1 and verify!
        full = [(0, 0, L - 1, sum(1 << k for k in range(1, K + 1)))] + [(s, a + 1, b + 1, m) for s, a, b, m in sws]
        for k in range(K + 1):
            st_v = list(range(L - k)) + [None] * k
            for _, a, b, m in full:
                if (m >> k) & 1:
                    st_v[a], st_v[b] = st_v[b], st_v[a]
            assert st_v == [None] * k + list(range(L - k)), f"FAIL k={k}"
        print(f"    *** VERIFIED {len(full)} SWAPS FOR S({L},{K})!! ***", flush=True)
        for s in range(D):
            print(f"      st{s}: {[(a,b,f'{m:0{K+1}b}') for ss,a,b,m in full if ss==s]}", flush=True)
    return st, sws

def test_peel_2wire(L, K, max_total, D=4, max_conf=150000):
    """Peel TWO wires from L=10, K=9 (or L=11, K=9):
    Stage 0: (0, L-1) on k=1..K AND (1, L-2) on k=2..K!
    Wait: for k=1, wire 1 still needs to move from 1 -> 2, so wire 1 is NOT retired for k=1!
    Better: peel (0, L-1) on k=1..K (retires wire 0 completely!), AND in the subproblem on {1..L-1},
    peel (old_1, old_{L-2}) on k=2..K (retiring old_1 for k>=2, leaving only k=1 on old_1)!
    Even cleaner: test S(10, 9) by peeling (0, 9) on k=1..9 AND solving {1..9} with D=4, 5!
    And ALSO test peeling (0, 8) on k=2..9? No, at k=1 wire 0 -> 1.
    WAIT: test symmetric input-output peel:
      Stage 0: (0, L-1) on k=1..K (retires wire 0 at start)
      Stage D-1: (L-1, ...) wait: at end, wire L-1 is LIVE for all k, wire 0 is None for all k>=1!
      So wire 0 is ALREADY None after stage 0, and stays None forever!
    What about peeling (0, L-1) AND (1, L-2) ONLY for k >= 2, and fixing k=1 to a simple shift?!
    """
    pass

if __name__ == "__main__":
    print("=== Sanity: reproduce S(8,7)<=11 via 1-wire peel (sub=7w <= 10) ===", flush=True)
    test_peel_1wire(8, 7, 11, D=4, max_conf=50000)

    print("\n=== Target 1: S(9,8) <= 12 (butterfly = 13) via 1-wire peel (sub=8w <= 11) ===", flush=True)
    for D in (4, 5):
        st, sol = test_peel_1wire(9, 8, 12, D=D, max_conf=150000)
        if sol: break

    print("\n=== Target 2: NET10 S(10,9) <= 14 (butterfly = 15) via 1-wire peel (sub=9w <= 13) ===", flush=True)
    for D in (4, 5):
        st, sol = test_peel_1wire(10, 9, 14, D=D, max_conf=200000)
        if sol: break

    print("\n=== Target 3: NET11 S(11,9) <= 16 (butterfly = 17) via 1-wire peel (sub=10w <= 15) ===", flush=True)
    for D in (4, 5):
        st, sol = test_peel_1wire(11, 9, 16, D=D, max_conf=200000)
        if sol: break
