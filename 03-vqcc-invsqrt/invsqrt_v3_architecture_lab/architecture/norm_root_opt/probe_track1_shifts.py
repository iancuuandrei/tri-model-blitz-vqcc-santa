# SPDX-License-Identifier: Apache-2.0
"""Track 1 Probe: Exact unconstrained (NON-peeled!) zero-supported shift network bounds S(L, K)
for BOTH K = L-1 AND K = L-2 (especially L=11, K=9!), plus non-layered (sequential) swap networks!
"""
import os, sys, time
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pysat.solvers import Solver
from pysat.card import CardEnc, EncType

def butterfly_count(L, K, high_first=False):
    nst = max(1, K.bit_length())
    order = range(nst - 1, -1, -1) if high_first else range(nst)
    raw = []
    for j in order:
        d = 1 << j
        for p in range(L):
            q = p + d
            if (p & d) == 0 and q < L:
                if not high_first:
                    m = 1 << j
                    truth = sum((((k >> j) & 1) ^ int((p % m) < (k % m))) << k for k in range(K + 1))
                else:
                    # High-bit-first cyclic/barrel shift only works cleanly for power-of-2; skip exact
                    truth = sum((((k >> j) & 1)) << k for k in range(K + 1))
                raw.append([j, p, q, truth, False])
    for k in range(K + 1):
        st = list(range(L - k)) + [None] * k
        for op in raw:
            if (op[3] >> k) & 1:
                a, b = op[1], op[2]
                if st[a] is not None or st[b] is not None:
                    op[4] = True
                st[a], st[b] = st[b], st[a]
        if st != [None] * k + list(range(L - k)):
            return None
    return sum(1 for op in raw if op[4])

def solve_shift_layered(L, K, D, max_sw, max_conf=120000, sym_break=True):
    """Exact unconstrained layered zero-supported shift network: L wires, k in 0..K, depth D, <= max_sw swaps."""
    pairs = [(a, b) for a in range(L) for b in range(a + 1, L)]
    P = len(pairs)
    pid = {p: i for i, p in enumerate(pairs)}
    nv = 0
    def new_v():
        nonlocal nv; nv += 1; return nv
    y = [[new_v() for _ in range(P)] for _ in range(D)]
    clauses = []
    for s in range(D):
        for w in range(L):
            inc = [y[s][pid[(min(w, u), max(w, u))]] for u in range(L) if u != w]
            if len(inc) > 1:
                ce = CardEnc.atmost(lits=inc, bound=1, top_id=nv, encoding=EncType.seqcounter)
                nv = max(nv, ce.nv); clauses.extend(ce.clauses)
    all_y = [y[s][p] for s in range(D) for p in range(P)]
    ce = CardEnc.atmost(lits=all_y, bound=max_sw, top_id=nv, encoding=EncType.totalizer)
    nv = max(nv, ce.nv); clauses.extend(ce.clauses)

    # Symmetry breaking: wire 0 MUST participate in at least one swap in stage 0?
    # Wait: no, wire 0 could swap in stage 1. Safe symmetry break: every stage has >= 1 swap if D minimal,
    # and no identical pair in consecutive stages (useless!).
    if sym_break:
        for s in range(D - 1):
            for p in range(P):
                clauses.append([-y[s][p], -y[s + 1][p]])

    act = {k: [[new_v() for _ in range(P)] for _ in range(D)] for k in range(1, K + 1)}
    for k in range(1, K + 1):
        for s in range(D):
            for p in range(P):
                clauses.append([-act[k][s][p], y[s][p]])
    for k in range(1, K + 1):
        for src in range(L - k):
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
                        av = act[k][s][pid[(min(w, u), max(w, u))]]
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
    t0 = time.time()
    with Solver(name='cadical195', bootstrap_with=clauses) as slv:
        slv.conf_budget(max_conf)
        res = slv.solve_limited()
        dt = time.time() - t0
        if res is True:
            m = set(slv.get_model())
            sws = [(s, a, b, sum((1 << k) for k in range(1, K + 1) if act[k][s][p] in m))
                   for s in range(D) for p, (a, b) in enumerate(pairs) if y[s][p] in m]
            sws = [z for z in sws if z[3]]
            # Verify!
            for k in range(K + 1):
                st = list(range(L - k)) + [None] * k
                for _, a, b, mask in sws:
                    if (mask >> k) & 1:
                        st[a], st[b] = st[b], st[a]
                assert st == [None] * k + list(range(L - k)), f"Bad sol k={k}"
            return "SAT", dt, sws
        return ("UNSAT" if res is False else "TIMEOUT"), dt, None

def main():
    print("=== 1. Exact unconstrained S(L, K) table for L=4..8 (K = L-1 and K = L-2!) ===", flush=True)
    for L in range(4, 9):
        for K in (L - 2, L - 1):
            if K < 2: continue
            bf = butterfly_count(L, K)
            ub = bf if bf is not None else 2 * L - 3
            print(f"\nL={L}, K={K} (butterfly={bf}, 2L-5={2*L-5}):", flush=True)
            for D in (3, 4):
                if (1 << D) < L and D < 4: continue
                for sw in range(max(2, ub - 4), ub + 1):
                    st, dt, sol = solve_shift_layered(L, K, D, sw, max_conf=60000)
                    print(f"  D={D} sw<={sw:2d}: {st:7s} ({dt:.2f}s)" + (f" -> len={len(sol)}" if sol else ""), flush=True)
                    if st == "SAT":
                        for s in range(D):
                            row = [(a, b, f"{m:0{K+1}b}") for ss, a, b, m in sol if ss == s]
                            if row: print(f"      st{s}: {row}")
                        break

if __name__ == "__main__":
    main()
