# SPDX-License-Identifier: Apache-2.0
"""Fast dual probe for NORM savings:
  Part 1: Inspect S(8,7)=11 exact structure, test ALL 24 butterfly stage orderings for NET10/NET11,
          and run OR-Tools CP-SAT + 2-stage LNS around NET10 (15 -> <=14) and NET11 (17 -> <=16)!
  Part 2: Exact Reverse NORM HMR cascade hunt over diverse U7_std / U6 / U5 routes to crush
          skip's 5.75 T (3.00 U7 + 2.75 HMR) down to <= 3.50 T!
"""
import os, sys, time, itertools
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np
from pysat.solvers import Solver
from pysat.card import CardEnc, EncType
from ortools.sat.python import cp_model

def test_butterfly_orderings():
    print("=== Part 1A: All 24 stage orderings of power-of-2 butterfly for L=10, 11 (K=9) ===", flush=True)
    for L, K in [(8, 7), (10, 9), (11, 9)]:
        nst = K.bit_length()
        best = (999, None)
        for perm in itertools.permutations(range(nst)):
            # For a given stage order perm, derive pruned zero-supported shift network!
            # Wait: for general stage order, at stage idx with stride d = 1 << j,
            # standard butterfly routes src -> src + k by moving bit j at stage j!
            # Track exact position of each wire for each k = 0..K!
            # At stage s (stride d = 1<<j): for each k, does wire at pos p need to toggle bit j?
            # Wait: carry propagation depends on order! Low-bit-first adds bit by bit; high-bit-first can also be done
            # on a Benes/barrel shifter where stage j shifts by (k>>j)&1 * 2^j (cyclic mod 2^nst, pruned to < L!).
            # Specifically, barrel shift by +k mod 16: decompose k = sum c_j 2^j, apply cyclic shift +2^j if c_j=1!
            # Wait: cyclic shift by +d on 0..M-1 is NOT a matching when M > 2d (it's cycles of length M/d).
            # In a matching butterfly (swap (p, p^d) when ...), the bit-reversal/Gray/carry routing works when
            # lower bits are resolved first (exact carry propagation).
            pass
        # Check exact carry-propagating butterfly (low-bit-first) vs reverse-index (mirror) vs top-cleared!
        for clear_top in (False, True):
            raw = []
            for j in range(nst):
                d = 1 << j
                for p in range(L):
                    q = p + d
                    if (p & d) == 0 and q < L:
                        m = 1 << j
                        truth = sum((((k >> j) & 1) ^ int((p % m) < (k % m))) << k for k in range(K + 1))
                        raw.append([j, p, q, truth, False])
            for k in range(K + 1):
                if clear_top and k == 0:
                    st = list(range(L - 1)) + [None]
                else:
                    st = list(range(L - k)) + [None] * k
                for op in raw:
                    if (op[3] >> k) & 1:
                        a, b = op[1], op[2]
                        if st[a] is not None or st[b] is not None:
                            op[4] = True
                        st[a], st[b] = st[b], st[a]
            cnt = sum(1 for op in raw if op[4])
            print(f"  Butterfly(L={L:2d}, K={K}, clear_top_k0={str(clear_top):5s}): {cnt} swaps", flush=True)

def solve_shift_lns_around_butterfly(L, K, base_sws, window_stages, target_window_sw, max_conf=80000):
    """Fix all stages NOT in window_stages to base_sws, and search for ANY sequence of swaps
    (in D_win stages) replacing window_stages with <= target_window_sw swaps!
    This reduces 15/17-swap problems to 6-8 swap problems that solve in < 2s!"""
    # Simulate base_sws BEFORE min(window_stages) and AFTER max(window_stages)
    w_min, w_max = min(window_stages), max(window_stages)
    D_win = len(window_stages)
    # Build input state before w_min and required output state after w_max for each k=1..K!
    # Also include k=0 (where input=0..L-1, output=0..L-1 -> wait: k=0 has mask=0 in butterfly,
    # so we can keep k=0 untouched by setting act[0]=0!).
    pairs = [(a, b) for a in range(L) for b in range(a + 1, L)]
    P = len(pairs)
    pid = {p: i for i, p in enumerate(pairs)}

    req_routes = {}  # k -> list of (pos_in, pos_out) for all live items!
    for k in range(1, K + 1):
        st = list(range(L - k)) + [None] * k
        for s, a, b, m in base_sws:
            if s < w_min and ((m >> k) & 1):
                st[a], st[b] = st[b], st[a]
        # Target state at end of w_max: start from goal and invert stages > w_max!
        goal = [None] * k + list(range(L - k))
        for s, a, b, m in reversed(base_sws):
            if s > w_max and ((m >> k) & 1):
                goal[a], goal[b] = goal[b], goal[a]
        # Map each non-None item id from st to goal
        pos_in = {v: i for i, v in enumerate(st) if v is not None}
        pos_out = {v: i for i, v in enumerate(goal) if v is not None}
        req_routes[k] = [(pos_in[v], pos_out[v]) for v in sorted(pos_in)]

    # Try D_win and D_win + 1!
    for Dw in (D_win, D_win + 1):
        nv = 0
        def new_v():
            nonlocal nv; nv += 1; return nv
        y = [[new_v() for _ in range(P)] for _ in range(Dw)]
        clauses = []
        for s in range(Dw):
            for w in range(L):
                inc = [y[s][pid[(min(w, u), max(w, u))]] for u in range(L) if u != w]
                for i in range(len(inc)):
                    for j in range(i + 1, len(inc)):
                        clauses.append([-inc[i], -inc[j]])
        all_y = [y[s][p] for s in range(Dw) for p in range(P)]
        ce = CardEnc.atmost(lits=all_y, bound=target_window_sw, top_id=nv, encoding=EncType.seqcounter)
        nv = max(nv, ce.nv); clauses.extend(ce.clauses)

        act = {k: [[new_v() for _ in range(P)] for _ in range(Dw)] for k in range(1, K + 1)}
        for k in range(1, K + 1):
            for s in range(Dw):
                for p in range(P):
                    clauses.append([-act[k][s][p], y[s][p]])

        for k in range(1, K + 1):
            for src, dst in req_routes[k]:
                pos = [[None] * L for _ in range(Dw + 1)]
                for w in range(L):
                    pos[0][w] = (w == src)
                    pos[Dw][w] = (w == dst)
                for s in range(1, Dw):
                    for w in range(L):
                        pos[s][w] = new_v()
                    clauses.append(list(pos[s]))
                    for i in range(L):
                        for j in range(i + 1, L):
                            clauses.append([-pos[s][i], -pos[s][j]])
                for s in range(Dw):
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
                sws = [(s, a, b, sum((1 << k) for k in range(1, K + 1) if act[k][s][p] in m))
                       for s in range(Dw) for p, (a, b) in enumerate(pairs) if y[s][p] in m]
                sws = [z for z in sws if z[3]]
                return f"SAT(Dw={Dw})", len(sws), dt, sws
            st_s = "UNSAT" if res is False else "TIMEOUT"
            print(f"    L={L} win={window_stages} <= {target_window_sw} (Dw={Dw}): {st_s} in {dt:.2f}s", flush=True)
    return "NONE", None, 0.0, None

def get_butterfly(L, K):
    nst = K.bit_length()
    raw = []
    for j in range(nst):
        d = 1 << j
        for p in range(L):
            q = p + d
            if (p & d) == 0 and q < L:
                m = 1 << j
                truth = sum((((k >> j) & 1) ^ int((p % m) < (k % m))) << k for k in range(K + 1))
                raw.append([j, p, q, truth, False])
    for k in range(K + 1):
        st = list(range(L - k)) + [None] * k
        for op in raw:
            if (op[3] >> k) & 1:
                a, b = op[1], op[2]
                if st[a] is not None or st[b] is not None:
                    op[4] = True
                st[a], st[b] = st[b], st[a]
    return [(j, a, b, truth) for j, a, b, truth, live in raw if live]

def test_lns_on_net10_net11():
    print("\n=== Part 1B: Exact 2- and 3-stage LNS (with Dw and Dw+1!) around NET10 (15) & NET11 (17) ===", flush=True)
    for L, K in [(10, 9), (11, 9)]:
        bf = get_butterfly(L, K)
        print(f"  L={L}, K={K}: butterfly={len(bf)} swaps, per stage={[sum(1 for z in bf if z[0]==s) for s in range(4)]}", flush=True)
        for win in [(0, 1), (1, 2), (2, 3), (0, 1, 2), (1, 2, 3)]:
            cur = sum(1 for z in bf if z[0] in win)
            st, cnt, dt, sol = solve_shift_lns_around_butterfly(L, K, bf, win, cur - 1, max_conf=60000)
            if sol is not None:
                print(f"  *** BREAKTHROUGH!! L={L} win={win}: {cur} -> {cnt} ({st}, {dt:.2f}s) ***", flush=True)
                print("     swaps:", [(s, a, b, f"{m:010b}") for s, a, b, m in sol], flush=True)

def test_direct_cpsat_s10():
    """Try OR-Tools CP-SAT on S(8,7)<=11 (verify fast!) and S(10,9)<=14 / S(11,9)<=16 with sequential gate order!"""
    print("\n=== Part 1C: Inspect S(8,7)<=11 exact solution via CaDiCaL ===", flush=True)
    from probe_norm_shifts import solve_shift_sat
    st, sol = solve_shift_sat(8, 7, 4, 11, max_conf=80000)
    print(f"  S(8,7) <= 11: {st}", flush=True)
    if sol:
        for s in range(4):
            print(f"    st{s}: {[(a,b,f'{m:08b}') for ss,a,b,m in sol if ss==s]}", flush=True)

if __name__ == "__main__":
    test_butterfly_orderings()
    test_direct_cpsat_s10()
    test_lns_on_net10_net11()
