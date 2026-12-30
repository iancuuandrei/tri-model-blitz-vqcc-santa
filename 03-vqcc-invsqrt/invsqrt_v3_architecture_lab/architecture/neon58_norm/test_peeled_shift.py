"""Test our Top-Wire Peeling discovery: swap (0, L-1) on k>=1, killing wire 0 (and k=L-1!) forever!
Then solve the remaining (L-1)-wire network on {1..L-1} with cadical195!
Targets:
  - S(9, 8)  <= 12 (peel (0,8) -> 8 wires, <= 11 swaps! Butterfly = 13)
  - S(10, 9) <= 14 (peel (0,9) -> 9 wires, <= 13 swaps! Butterfly = 15 -> -1.0 T in Forward NORM!)
  - S(10, 9) <= 13 (peel (0,9) -> 9 wires, <= 12 swaps! -> -2.0 T!)
  - S(11, 9) <= 16 (peel (0,10) -> 10 wires, <= 15 swaps! Butterfly = 17 -> -1.0 T in Forward NORM!)
  - Also test double-peeling (0, L-1) + (1, L-2) for L=10, 11!
"""
import time
from pysat.solvers import Solver
from pysat.card import CardEnc, EncType

def solve_peeled(L, K, D, max_rem_sw, peel_edges, max_conf=100000, block_wires=None):
    """After applying `peel_edges` = [(a, b, k_mask), ...] in Stage 0, solve remaining network on active wires
    in depth D with <= max_rem_sw switches!"""
    # Compute remaining routing requirements per k in 1..K after peel_edges
    active_wires = sorted(set(range(L)) - set(block_wires or []))
    w2i = {w: i for i, w in enumerate(active_wires)}
    M = len(active_wires)
    reqs = {}
    for k in range(1, K + 1):
        st = list(range(L - k)) + [None] * k
        for a, b, km in peel_edges:
            if (km >> k) & 1:
                st[a], st[b] = st[b], st[a]
        # Verify blocked wires already hold their final value (None or exact item)!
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
    with Solver(name='cadical195', bootstrap_with=clauses) as slv:
        slv.conf_budget(max_conf)
        res = slv.solve_limited()
        dt = time.time() - t0
        if res is True:
            m = set(slv.get_model())
            sws = [(s, active_wires[a], active_wires[b], sum((1<<k) for k in ks if act[k][s][p] in m))
                   for s in range(D) for p, (a, b) in enumerate(pairs) if y[s][p] in m]
            sws = [z for z in sws if z[3]]
            # Full verification on ALL k=0..K!
            full = [(a, b, km) for a, b, km in peel_edges] + [(a, b, km) for _, a, b, km in sws]
            for k in range(K + 1):
                st = list(range(L - k)) + [None] * k
                for a, b, km in full:
                    if (km >> k) & 1: st[a], st[b] = st[b], st[a]
                assert st == [None] * k + list(range(L - k)), f"VERIFY FAILED k={k}: {st}"
            return "SAT", dt, full
        return ("UNSAT" if res is False else "TIMEOUT"), dt, None

# 1. Test S(9, 8) <= 12 (peel (0, 8) -> 8 wires, <= 11 swaps in D=4! Should be FAST!)
all_k = lambda K: sum(1 << k for k in range(1, K + 1))
for L, K, D, rem, conf in [
    (8,  7, 4, 10, 30000),
    (9,  8, 4, 11, 60000),
    (9,  8, 4, 12, 60000),
    (10, 9, 4, 13, 80000),
    (10, 9, 4, 12, 80000),
    (10, 9, 5, 13, 80000),
    (11, 9, 4, 15, 80000),
]:
    peel = [(0, L - 1, all_k(K))]
    st, dt, sol = solve_peeled(L, K, D, rem, peel, max_conf=conf, block_wires=[0])
    print(f"Peeled S({L},{K}) <= {1+rem} (D={D}, rem<={rem}): {st} in {dt:.2f}s (len={len(sol) if sol else '-'})", flush=True)
    if sol and L >= 9:
        print("  SOLUTION:", [(a, b, f"{km:0{K+1}b}") for a, b, km in sol], flush=True)
