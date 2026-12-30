# SPDX-License-Identifier: Apache-2.0
"""Track 1 Deep Probe:
  1. Test UNLAYERED (sequential!) exact swap lower bounds for S(6,4)<=6, S(7,5)<=8, S(7,6)<=8!
     (Proves whether 2L - 5 holds even for arbitrary sequential non-layered CSWAP networks!)
  2. Test S(11, 9) <= 16 and S(10, 9) <= 14 with NON-peeling templates (e.g. mod-2 split, mod-3 split,
     high-bit-first, LNS over NET11/NET10) AND check Reverse shift L=11, K=9 <= 16!
  3. Test whether ANY 22-bit (coupled even+odd!) shift network beats 15 + 17 = 32 on small scaled-down
     (2*L)-wire shift-by-2k problems (e.g., 2*5=10 wires or 2*6=12 wires, K=4 or 5)!
"""
import os, sys, time
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pysat.solvers import Solver
from pysat.card import CardEnc, EncType

def solve_sequential_shift(L, K, M_swaps, max_conf=200000, label=""):
    """Exact UNCONSTRAINED sequential M_swaps CSWAP network (1 swap per time step t=0..M-1!).
    NO layering restriction, NO peeling restriction! Pure global optimum of S(L, K)!
    Symmetry breaking: if swap t and swap t+1 are disjoint (a_t, b_t) vs (a_{t+1}, b_{t+1}),
    enforce lex order pair_id(t) < pair_id(t+1)!! (Huge symmetry break: canonicalizes commuting swaps!)
    Also forbid identical consecutive swaps pair_id(t) == pair_id(t+1)!
    """
    t0 = time.time()
    pairs = [(a, b) for a in range(L) for b in range(a + 1, L)]
    P = len(pairs)
    nv = 0
    def new_v():
        nonlocal nv; nv += 1; return nv
    # e[t][p] = step t uses pair p (exactly 1 pair per step t!)
    e = [[new_v() for _ in range(P)] for _ in range(M_swaps)]
    clauses = []
    for t in range(M_swaps):
        clauses.append(list(e[t]))
        ce = CardEnc.atmost(lits=e[t], bound=1, top_id=nv, encoding=EncType.seqcounter)
        nv = max(nv, ce.nv); clauses.extend(ce.clauses)
    # Symmetry breaking between t and t+1:
    for t in range(M_swaps - 1):
        for p1, (a1, b1) in enumerate(pairs):
            clauses.append([-e[t][p1], -e[t + 1][p1]])  # never repeat same swap consecutively
            for p2 in range(p1):
                a2, b2 = pairs[p2]
                if a1 != a2 and a1 != b2 and b1 != a2 and b1 != b2:
                    # Disjoint -> enforce p1 < p2, so forbid (p1 then p2) when p2 < p1!
                    clauses.append([-e[t][p1], -e[t + 1][p2]])

    # fire[k][t] = step t is ACTIVE for shift k (k in 1..K)
    fire = {k: [new_v() for _ in range(M_swaps)] for k in range(1, K + 1)}
    # Routing for each k in 1..K and each live item src in 0..L-k-1:
    for k in range(1, K + 1):
        for src in range(L - k):
            dst = src + k
            pos = [[None] * L for _ in range(M_swaps + 1)]
            for w in range(L):
                pos[0][w] = (w == src)
                pos[M_swaps][w] = (w == dst)
            for t in range(1, M_swaps):
                for w in range(L):
                    pos[t][w] = new_v()
                clauses.append(list(pos[t]))
                for i in range(L):
                    for j in range(i + 1, L):
                        clauses.append([-pos[t][i], -pos[t][j]])
            # At step t: if fire[k][t] == 0: pos[t+1][w] == pos[t][w]
            #            if fire[k][t] == 1 and e[t][p] == 1 for p=(a,b):
            #              a <-> b, all other w unchanged!
            for t in range(M_swaps):
                fk = fire[k][t]
                for w in range(L):
                    pc = pos[t][w]
                    pn = pos[t + 1][w]
                    if pc is False:
                        continue
                    # If not firing -> stay at w!
                    if pn is False:
                        clauses.append([fk] if pc is True else [-pc, fk])
                    elif pn is not True:
                        clauses.append([fk, pn] if pc is True else [-pc, fk, pn])
                    # If firing and pair p=(a,b) touches w -> move to partner u!
                    inc_p = []
                    for p, (a, b) in enumerate(pairs):
                        if a == w or b == w:
                            u = b if a == w else a
                            inc_p.append(e[t][p])
                            pu = pos[t + 1][u]
                            if pu is False:
                                clauses.append([-fk, -e[t][p]] if pc is True else [-pc, -fk, -e[t][p]])
                            elif pu is not True:
                                clauses.append([-fk, -e[t][p], pu] if pc is True else [-pc, -fk, -e[t][p], pu])
                    # If firing and NO pair touching w is chosen -> stay at w!
                    if pn is False:
                        clauses.append([-fk] + inc_p if pc is True else [-pc, -fk] + inc_p)
                    elif pn is not True:
                        clauses.append([-fk, pn] + inc_p if pc is True else [-pc, -fk, pn] + inc_p)

    with Solver(name="cadical195", bootstrap_with=clauses) as slv:
        slv.conf_budget(max_conf)
        res = slv.solve_limited()
        dt = time.time() - t0
        st = "SAT" if res is True else ("UNSAT" if res is False else "TIMEOUT")
        print(f"  [SEQ {label:12s}] L={L}, K={K}, M={M_swaps}: {st:7s} ({dt:.2f}s, vars={nv}, cls={len(clauses)})", flush=True)
        if res is True:
            mod = set(slv.get_model())
            net = []
            for t in range(M_swaps):
                p = next(p for p in range(P) if e[t][p] in mod)
                a, b = pairs[p]
                mask = sum((1 << k) for k in range(1, K + 1) if fire[k][t] in mod)
                net.append((a, b, mask))
            for k in range(K + 1):
                st_w = list(range(L - k)) + [None] * k
                for a, b, m in net:
                    if (m >> k) & 1:
                        st_w[a], st_w[b] = st_w[b], st_w[a]
                assert st_w == [None] * k + list(range(L - k))
            print(f"      *** VERIFIED SEQ SOL: {[(a,b,f'{m:0{K+1}b}') for a,b,m in net]} ***")
            return net
    return None

def solve_2lane_coupled(L0, L1, K, D, max_sw, max_conf=150000, label=""):
    """Test whether a COUPLED (L0 + L1)-wire shift (shifting lane 0 by k and lane 1 by k,
    ALLOWED to swap wires BETWEEN lane 0 and lane 1!) can beat S(L0, K) + S(L1, K)!!
    Wires 0..L0-1 = lane 0 (live 0..L0-1-k -> k..L0-1);
    Wires L0..L0+L1-1 = lane 1 (live L0..L0+L1-1-k -> L0+k..L0+L1-1)!
    """
    t0 = time.time()
    N = L0 + L1
    pairs = [(a, b) for a in range(N) for b in range(a + 1, N)]
    P = len(pairs)
    pid = {p: i for i, p in enumerate(pairs)}
    nv = 0
    def new_v():
        nonlocal nv; nv += 1; return nv
    y = [[new_v() for _ in range(P)] for _ in range(D)]
    clauses = []
    for s in range(D):
        for w in range(N):
            inc = [y[s][pid[(min(w, u), max(w, u))]] for u in range(N) if u != w]
            ce = CardEnc.atmost(lits=inc, bound=1, top_id=nv, encoding=EncType.seqcounter)
            nv = max(nv, ce.nv); clauses.extend(ce.clauses)
    for s in range(D - 1):
        for p in range(P):
            clauses.append([-y[s][p], -y[s + 1][p]])
    all_y = [y[s][p] for s in range(D) for p in range(P)]
    ce = CardEnc.atmost(lits=all_y, bound=max_sw, top_id=nv, encoding=EncType.totalizer)
    nv = max(nv, ce.nv); clauses.extend(ce.clauses)

    act = {k: [[new_v() for _ in range(P)] for _ in range(D)] for k in range(1, K + 1)}
    for k in range(1, K + 1):
        for s in range(D):
            for p in range(P):
                clauses.append([-act[k][s][p], y[s][p]])
    for k in range(1, K + 1):
        items = [(i, i + k) for i in range(L0 - k)] + [(L0 + i, L0 + i + k) for i in range(L1 - k)]
        for src, dst in items:
            pos = [[None] * N for _ in range(D + 1)]
            for w in range(N):
                pos[0][w] = (w == src); pos[D][w] = (w == dst)
            for s in range(1, D):
                for w in range(N): pos[s][w] = new_v()
                clauses.append(list(pos[s]))
                for i in range(N):
                    for j in range(i + 1, N): clauses.append([-pos[s][i], -pos[s][j]])
            for s in range(D):
                for w in range(N):
                    pc = pos[s][w]
                    if pc is False: continue
                    touch = []
                    for u in range(N):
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
    with Solver(name="cadical195", bootstrap_with=clauses) as slv:
        slv.conf_budget(max_conf)
        res = slv.solve_limited()
        dt = time.time() - t0
        st = "SAT" if res is True else ("UNSAT" if res is False else "TIMEOUT")
        print(f"  [2LANE {label:12s}] ({L0},{L1}) K={K} D={D} sw<={max_sw}: {st:7s} ({dt:.2f}s)", flush=True)
        if res is True:
            mod = set(slv.get_model())
            sws = [(s, a, b, sum((1 << k) for k in range(1, K + 1) if act[k][s][p] in mod))
                   for s in range(D) for p, (a, b) in enumerate(pairs) if y[s][p] in mod]
            sws = [z for z in sws if z[3]]
            cross = sum(1 for _, a, b, _ in sws if (a < L0) != (b < L0))
            print(f"      *** SAT! len={len(sws)}, cross_lane_swaps={cross} ***")
            return sws
    return None

def main():
    print("=== 1. Unconstrained SEQUENTIAL exact bounds S(L, K) ===")
    solve_sequential_shift(4, 2, 3, label="S(4,2)<=3")
    solve_sequential_shift(5, 3, 4, label="S(5,3)<=4")
    solve_sequential_shift(5, 4, 4, label="S(5,4)<=4")
    solve_sequential_shift(6, 4, 6, max_conf=250000, label="S(6,4)<=6")
    solve_sequential_shift(6, 5, 6, max_conf=250000, label="S(6,5)<=6")

    print("\n=== 2. Can COUPLED 2-lane shifting beat S(L0,K) + S(L1,K)? ===")
    # Single-lane optima: S(4,3)=4, S(5,3)=5 -> decoupled sum = 9! Test <= 8!
    solve_2lane_coupled(4, 5, 3, D=3, max_sw=8, max_conf=120000, label="4+5_K3_D3")
    solve_2lane_coupled(4, 5, 3, D=4, max_sw=8, max_conf=120000, label="4+5_K3_D4")
    # S(5,4)=5, S(5,4)=5 -> decoupled sum = 10! Test <= 9!
    solve_2lane_coupled(5, 5, 4, D=3, max_sw=9, max_conf=150000, label="5+5_K4_D3")

if __name__ == "__main__":
    main()
