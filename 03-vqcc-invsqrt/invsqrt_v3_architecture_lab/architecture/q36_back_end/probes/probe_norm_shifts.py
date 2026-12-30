# SPDX-License-Identifier: Apache-2.0
"""Probe 1: Non-butterfly zero-supported shift networks for Forward & Reverse NORM.
Tests arbitrary-depth (D=5,6) and sequential M-CSWAP encodings via CaDiCaL SAT:
  - NET10 (L=10, K=9): butterfly = 15, target <= 14 (and <= 13!)
  - NET11 (L=11, K=9): butterfly = 17, target <= 16 (and <= 15!)
  - NET11 with X[20] cleared at k=0 (st[10]=None for all k=0..9): target <= 15 (or <= 14!)
  - Exact verification on all k=0..9.
"""
import os, sys, time
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

from pysat.solvers import Solver
from pysat.card import CardEnc, EncType

def verify_shift(L, K, sws, clear_top_at_k0=False):
    for k in range(0, K + 1):
        if clear_top_at_k0 and k == 0:
            st = list(range(L - 1)) + [None]
            want = list(range(L - 1)) + [None]
        else:
            st = list(range(L - k)) + [None] * k
            want = [None] * k + list(range(L - k))
        for _, a, b, m in sws:
            if (m >> k) & 1:
                st[a], st[b] = st[b], st[a]
        if st != want:
            return False, (k, st, want)
    return True, None

def solve_shift_sat(L, K, D, max_sw, clear_top_at_k0=False, fixed_stages=None,
                    allow_k0=False, max_conf=150000, forbid_pairs=None):
    """Depth-D disjoint-matching SAT encoding for L-wire K-shift zero-supported CSWAP network."""
    pairs = [(a, b) for a in range(L) for b in range(a + 1, L)]
    if forbid_pairs:
        pairs = [p for p in pairs if p not in forbid_pairs]
    P = len(pairs)
    pid = {p: i for i, p in enumerate(pairs)}
    nv = 0
    def new_v():
        nonlocal nv
        nv += 1
        return nv

    y = [[new_v() for _ in range(P)] for _ in range(D)]
    clauses = []
    for s in range(D):
        for w in range(L):
            inc = [y[s][pid[(min(w, u), max(w, u))]] for u in range(L) if u != w and (min(w, u), max(w, u)) in pid]
            for i in range(len(inc)):
                for j in range(i + 1, len(inc)):
                    clauses.append([-inc[i], -inc[j]])

    if fixed_stages:
        for s, edges in fixed_stages.items():
            eset = {(min(a, b), max(a, b)) for a, b in edges}
            for p_i, e in enumerate(pairs):
                clauses.append([y[s][p_i]] if e in eset else [-y[s][p_i]])

    all_y = [y[s][p] for s in range(D) for p in range(P)]
    ce = CardEnc.atmost(lits=all_y, bound=max_sw, top_id=nv, encoding=EncType.seqcounter)
    nv = max(nv, ce.nv)
    clauses.extend(ce.clauses)

    ks = list(range(0 if allow_k0 else 1, K + 1))
    act = {k: [[new_v() for _ in range(P)] for _ in range(D)] for k in ks}
    for k in ks:
        for s in range(D):
            for p in range(P):
                clauses.append([-act[k][s][p], y[s][p]])

    for k in ks:
        n_src = (L - 1) if (clear_top_at_k0 and k == 0) else (L - k)
        for src in range(n_src):
            dst = src + k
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
                    if pc is False:
                        continue
                    touch = []
                    for u in range(L):
                        if u == w:
                            continue
                        e = (min(w, u), max(w, u))
                        if e not in pid:
                            continue
                        av = act[k][s][pid[e]]
                        touch.append(av)
                        pn = pos[s + 1][u]
                        if pn is True:
                            continue
                        elif pn is False:
                            clauses.append([-av] if pc is True else [-pc, -av])
                        else:
                            clauses.append([-av, pn] if pc is True else [-pc, -av, pn])
                    ps = pos[s + 1][w]
                    if ps is True:
                        continue
                    elif ps is False:
                        clauses.append(list(touch) if pc is True else [-pc] + touch)
                    else:
                        clauses.append([ps] + touch if pc is True else [-pc, ps] + touch)

    with Solver(name="cadical195", bootstrap_with=clauses) as slv:
        slv.conf_budget(max_conf)
        res = slv.solve_limited()
        if res is True:
            m = set(slv.get_model())
            sws = [
                (s, a, b, sum((1 << k) for k in ks if act[k][s][p] in m))
                for s in range(D)
                for p, (a, b) in enumerate(pairs)
                if y[s][p] in m
            ]
            sws = [z for z in sws if z[3]]
            ok, err = verify_shift(L, K, sws, clear_top_at_k0=clear_top_at_k0)
            assert ok, f"Verification failed: {err}"
            return "SAT", sws
        return ("UNSAT" if res is False else "TIMEOUT"), None

def solve_peeled_shift(L, K, D, max_sw, peel_swaps, clear_top_at_k0=False, max_conf=150000):
    """Apply fixed peel_swaps at stage 0, OR restrict stage 0 to include peel_swaps."""
    # Here we pass stage 0 as fixed_stages!
    return solve_shift_sat(L, K, D, max_sw, clear_top_at_k0=clear_top_at_k0,
                           fixed_stages={0: peel_swaps}, max_conf=max_conf)

def main():
    t0 = time.time()
    print("=== 1. Test S(9,8) <= 12 at D=5 (butterfly=13) ===", flush=True)
    for D in (4, 5):
        t = time.time()
        st, sol = solve_shift_sat(9, 8, D, 12, max_conf=120000)
        print(f"  S(9,8) <= 12 (D={D}): {st} ({len(sol) if sol else '-'}) in {time.time()-t:.2f}s", flush=True)
        if sol:
            for s in range(D):
                print(f"    st{s}: {[(a,b,f'{m:09b}') for ss,a,b,m in sol if ss==s]}", flush=True)
            break

    print("\n=== 2. Test NET10: S(10,9) <= 14 (butterfly=15) at D=5,6 with & without templates ===", flush=True)
    # Try peeling (0,9) or (0,8),(1,9) or d=5 or d=4 or d=1 or unconstrained D=5!
    tests_10 = [
        ("D=5 free",         5, None),
        ("D=5 peel(0,9)",    5, {0: [(0,9)]}),
        ("D=5 peel(0,9)(1,8)", 5, {0: [(0,9),(1,8)]}),
        ("D=5 peel(0,8)(1,9)", 5, {0: [(0,8),(1,9)]}),
        ("D=5 d=5",          5, {0: [(0,5),(1,6),(2,7),(3,8),(4,9)]}),
        ("D=5 d=4_a",        5, {0: [(0,4),(1,5),(2,6),(3,7)]}),
        ("D=5 d=4_b",        5, {0: [(0,4),(1,5),(2,6),(3,7),(8,9)]}),
        ("D=5 d=3",          5, {0: [(0,3),(1,4),(2,5),(6,9)]}),
        ("D=5 last_peel",    5, {4: [(0,9)]}),
        ("D=6 peel(0,9)",    6, {0: [(0,9)]}),
    ]
    best_10 = None
    for name, D, fs in tests_10:
        t = time.time()
        st, sol = solve_shift_sat(10, 9, D, 14, fixed_stages=fs, max_conf=100000)
        print(f"  S(10,9)<=14 {name:20s}: {st} ({len(sol) if sol else '-'}) in {time.time()-t:.2f}s", flush=True)
        if sol:
            best_10 = sol
            for s in range(D):
                print(f"    st{s}: {[(a,b,f'{m:010b}') for ss,a,b,m in sol if ss==s]}", flush=True)
            break

    print("\n=== 3. Test NET11: S(11,9) <= 16 (butterfly=17) ===", flush=True)
    tests_11 = [
        ("D=5 peel(0,10)",        5, False, {0: [(0,10)]}),
        ("D=5 peel(0,9)(1,10)",   5, False, {0: [(0,9),(1,10)]}),
        ("D=5 peel(0,10)(1,9)",   5, False, {0: [(0,10),(1,9)]}),
        ("D=5 d=5",               5, False, {0: [(0,5),(1,6),(2,7),(3,8),(4,9)]}),
        ("D=5 d=4",               5, False, {0: [(0,4),(1,5),(2,6),(3,7)]}),
        ("D=5 free",              5, False, None),
        ("D=4 x20=0 <=15",        4, True,  None),
        ("D=5 x20=0 <=15 peel",   5, True,  {0: [(0,10)]}),
    ]
    for name, D, c0, fs in tests_11:
        bound = 15 if c0 else 16
        t = time.time()
        st, sol = solve_shift_sat(11, 9, D, bound, clear_top_at_k0=c0, fixed_stages=fs, max_conf=100000)
        print(f"  S(11,9)<={bound} {name:22s}: {st} ({len(sol) if sol else '-'}) in {time.time()-t:.2f}s", flush=True)
        if sol:
            for s in range(D):
                print(f"    st{s}: {[(a,b,f'{m:010b}') for ss,a,b,m in sol if ss==s]}", flush=True)
            if not c0:
                break

    print(f"\nTotal elapsed: {time.time()-t0:.2f}s", flush=True)

if __name__ == "__main__":
    main()
