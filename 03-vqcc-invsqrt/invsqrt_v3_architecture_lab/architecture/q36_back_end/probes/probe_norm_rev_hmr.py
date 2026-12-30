# SPDX-License-Identifier: Apache-2.0
"""Probe 2: Reverse NORM — test (a) shorter <=16-swap reverse shift networks controlled by U5/U6/U7,
and (b) cheaper HMR erasure on existing skip U7 routes and U5/U6 routes!
"""
import os, sys, time
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np
from pysat.solvers import Solver
from pysat.card import CardEnc, EncType

def mask_of(fn):
    return sum((fn(k) & 1) << k for k in range(10))

f0 = mask_of(lambda k: k & 1)
f1 = mask_of(lambda k: (k >> 1) & 1)
f2 = mask_of(lambda k: (k >> 2) & 1)
f3 = mask_of(lambda k: (k >> 3) & 1)

def span_masks(U):
    out = set()
    for cm in range(1 << len(U)):
        m = 0
        for i, u in enumerate(U):
            if (cm >> i) & 1:
                m ^= u
        out.add(m)
    return sorted(out)

def dual_parity_checks(U):
    """Return list of 10-bit parity-check masks h such that m in span(U) iff popcount(m & h) even for all h."""
    # U has d vectors in GF(2)^10 (bit 0 = k=0 is always 0 since all f_i(0)=0).
    # We work on bits 1..9 (9 bits)!
    vecs = [u >> 1 for u in U]
    # RREF on 9 columns
    pivs = {}
    for v in vecs:
        x = v
        while x:
            p = x.bit_length() - 1
            if p not in pivs:
                pivs[p] = x
                break
            x ^= pivs[p]
    # Reduce upper
    for p in sorted(pivs):
        for q in list(pivs):
            if q != p and ((pivs[q] >> p) & 1):
                pivs[q] ^= pivs[p]
    # Dual basis: for each non-pivot bit j in 0..8, check vector has bit j and bits p where (pivs[p]>>j)&1
    checks = []
    for j in range(9):
        if j not in pivs:
            h = 1 << j
            for p, row in pivs.items():
                if (row >> j) & 1:
                    h |= (1 << p)
            checks.append(h << 1)  # shift back to 10-bit
    # Verify
    sp = set(span_masks(U))
    for m in range(0, 1024, 2):
        ok = all(((m & h).bit_count() & 1) == 0 for h in checks)
        assert ok == (m in sp)
    return checks

def solve_rev_shift_in_U(L, K, D, max_sw, U, fixed_stages=None, max_conf=150000):
    """Find L-wire K-shift network with <= max_sw switches whose EVERY switch mask lies in span(U)!"""
    checks = dual_parity_checks(U)
    pairs = [(a, b) for a in range(L) for b in range(a + 1, L)]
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
            inc = [y[s][pid[(min(w, u), max(w, u))]] for u in range(L) if u != w]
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

    # act[k][s][p] for k = 1..K
    act = {k: [[new_v() for _ in range(P)] for _ in range(D)] for k in range(1, K + 1)}
    for k in range(1, K + 1):
        for s in range(D):
            for p in range(P):
                clauses.append([-act[k][s][p], y[s][p]])

    # Linear subspace constraint: for every (s, p) and every dual check h, XOR_{k in h} act[k][s][p] = 0!
    def add_xor_zero(lits):
        # Tseitin chain for XOR(lits) = 0
        if len(lits) == 0:
            return
        if len(lits) == 1:
            clauses.append([-lits[0]])
            return
        cur = lits[0]
        for nxt in lits[1:-1]:
            z = new_v()
            # z <=> cur ^ nxt
            clauses.append([-cur, -nxt, -z])
            clauses.append([cur, nxt, -z])
            clauses.append([cur, -nxt, z])
            clauses.append([-cur, nxt, z])
            cur = z
        last = lits[-1]
        # cur ^ last = 0 <=> cur == last
        clauses.append([-cur, last])
        clauses.append([cur, -last])

    for s in range(D):
        for p in range(P):
            for h in checks:
                ks = [k for k in range(1, K + 1) if (h >> k) & 1]
                add_xor_zero([act[k][s][p] for k in ks])

    # Routing constraints (forward L=11, K=9: src in 0..L-1-k -> src+k; reverse is just reversed order!)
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

    with Solver(name="cadical195", bootstrap_with=clauses) as slv:
        slv.conf_budget(max_conf)
        res = slv.solve_limited()
        if res is True:
            m = set(slv.get_model())
            sws = [
                (s, a, b, sum((1 << k) for k in range(1, K + 1) if act[k][s][p] in m))
                for s in range(D)
                for p, (a, b) in enumerate(pairs)
                if y[s][p] in m
            ]
            sws = [z for z in sws if z[3]]
            sp = set(span_masks(U))
            for _, a, b, mm in sws:
                assert mm in sp
            for k in range(10):
                st = list(range(L - k)) + [None] * k
                for _, a, b, mm in sws:
                    if (mm >> k) & 1:
                        st[a], st[b] = st[b], st[a]
                assert st == [None] * k + list(range(L - k))
            return "SAT", sws
        return ("UNSAT" if res is False else "TIMEOUT"), None

def main():
    t0 = time.time()
    U5     = [f0, f1, f2, f3, f1 & f2]
    U7_std = [f0, f1, f2, f3, f0 & f1, f0 & f2, f1 & f2]
    U8_all = [f0, f1, f2, f3, f0 & f1, f0 & f2, f1 & f2, f0 & f1 & f2]

    print("=== Testing <=16-swap L=11, K=9 reverse shift networks in U5 / U7_std / U8 ===", flush=True)
    for name, U in [("U7_std", U7_std), ("U5", U5), ("U8", U8_all)]:
        for D, fs_nm, fs in [
            (4, "free", None),
            (5, "peel(0,10)", {0: [(0,10)]}),
            (5, "peel(0,9)(1,10)", {0: [(0,9),(1,10)]}),
            (5, "free", None),
        ]:
            t = time.time()
            st, sol = solve_rev_shift_in_U(11, 9, D, 16, U, fixed_stages=fs, max_conf=80000)
            print(f"  {name:6s} D={D} {fs_nm:16s} <=16: {st} ({len(sol) if sol else '-'}) in {time.time()-t:.2f}s", flush=True)
            if sol:
                for s in range(D):
                    print(f"    st{s}: {[(a,b,f'{m:010b}') for ss,a,b,m in sol if ss==s]}", flush=True)
                break
    print(f"Done in {time.time()-t0:.2f}s", flush=True)

if __name__ == "__main__":
    main()
