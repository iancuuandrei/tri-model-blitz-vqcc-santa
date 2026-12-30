# SPDX-License-Identifier: Apache-2.0
"""Fast symmetry-broken SAT test for 1-Toffoli controlled transvections T(6, 4) <= 6 (vs CSWAP = 7)!
If SAT: immediately drops L=11, K=9 mod-2 split from 5+5+7=17 -> 5+5+6=16 (-1 T fwd, -2 T rev = -3 T!!)!
Tests:
  1. Weight-bounded transvections wt(u) <= 3, wt(v) <= 3 for T(6, 4) <= 6 (fast!).
  2. Full general transvections for T(6, 4) <= 6 with exact rank lower bounds |act[k]| >= L - k
     and non-triviality u_t != 0, v_t != 0!
"""
import os, sys, time
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pysat.solvers import Solver
from pysat.card import CardEnc, EncType

def solve_transv_sym(L, K, M, max_wt=None, max_conf=800000, label=""):
    t0 = time.time()
    nv = 0
    def new_v():
        nonlocal nv; nv += 1; return nv
    clauses = []

    def add_and(a, b):
        z = new_v()
        clauses.extend([[-a, -b, z], [a, -z], [b, -z]])
        return z

    def add_xor(lits):
        if not lits:
            z = new_v(); clauses.append([-z]); return z
        cur = lits[0]
        for nxt in lits[1:]:
            z = new_v()
            clauses.extend([[-cur, -nxt, -z], [-cur, nxt, z], [cur, -nxt, z], [cur, nxt, -z]])
            cur = z
        return cur

    def add_xor_zero(lits):
        if not lits: return
        if len(lits) == 1: clauses.append([-lits[0]]); return
        cur = lits[0]
        for nxt in lits[1:-1]:
            z = new_v()
            clauses.extend([[-cur, -nxt, -z], [-cur, nxt, z], [cur, -nxt, z], [cur, nxt, -z]])
            cur = z
        last = lits[-1]
        clauses.extend([[-cur, last], [cur, -last]])

    u = [[new_v() for _ in range(L)] for _ in range(M)]
    v = [[new_v() for _ in range(L)] for _ in range(M)]
    act = {k: [new_v() for _ in range(M)] for k in range(1, K + 1)}

    for t in range(M):
        # Non-trivial: u[t] != 0, v[t] != 0, and at least one k fires!
        clauses.append(list(u[t]))
        clauses.append(list(v[t]))
        clauses.append([act[k][t] for k in range(1, K + 1)])
        # Orthogonality v[t]^T u[t] == 0
        add_xor_zero([add_and(u[t][i], v[t][i]) for i in range(L)])
        if max_wt is not None:
            ce1 = CardEnc.atmost(lits=u[t], bound=max_wt, top_id=nv, encoding=EncType.seqcounter)
            nv = max(nv, ce1.nv); clauses.extend(ce1.clauses)
            ce2 = CardEnc.atmost(lits=v[t], bound=max_wt, top_id=nv, encoding=EncType.seqcounter)
            nv = max(nv, ce2.nv); clauses.extend(ce2.clauses)

    # Exact rank lower bound: for every k in 1..K, rank(S_k - I on live) == L - k,
    # so AT LEAST L - k transvections MUST fire at shift k!
    for k in range(1, K + 1):
        ce = CardEnc.atleast(lits=act[k], bound=L - k, top_id=nv, encoding=EncType.seqcounter)
        nv = max(nv, ce.nv); clauses.extend(ce.clauses)

    # Symmetry breaking: for M = L (e.g. L=6, M=6), at k=1 either 5 or 6 fire;
    # If act[1][t] == 0 for one t, that can be any t -> cannot fix position because order matters.
    # Safe symmetry break: forbid identical consecutive transvections? (rare, skip).
    # Instead, forbid unused transvections (already done).

    for k in range(1, K + 1):
        for src in range(L - k):
            dst = src + k
            w = [[None] * L for _ in range(M + 1)]
            for i in range(L):
                w[0][i] = (i == src); w[M][i] = (i == dst)
            for t in range(1, M):
                for i in range(L): w[t][i] = new_v()
            for t in range(M):
                terms = []
                for i in range(L):
                    wi = w[t][i]
                    if wi is False: continue
                    elif wi is True: terms.append(v[t][i])
                    else: terms.append(add_and(v[t][i], wi))
                dot = add_xor(terms)
                p = add_and(act[k][t], dot)
                for i in range(L):
                    wi = w[t][i]; wn = w[t + 1][i]
                    pu = add_and(p, u[t][i])
                    if wi is False and wn is False: clauses.append([-pu])
                    elif wi is False and wn is True: clauses.append([pu])
                    elif wi is True and wn is False: clauses.append([pu])
                    elif wi is True and wn is True: clauses.append([-pu])
                    elif wi is False: clauses.extend([[-wn, pu], [wn, -pu]])
                    elif wi is True: clauses.extend([[-wn, -pu], [wn, pu]])
                    elif wn is False: clauses.extend([[-wi, pu], [wi, -pu]])
                    elif wn is True: clauses.extend([[-wi, -pu], [wi, pu]])
                    else: clauses.extend([[-wi, -pu, -wn], [-wi, pu, wn], [wi, -pu, wn], [wi, pu, -wn]])

    with Solver(name="cadical195", bootstrap_with=clauses) as slv:
        slv.conf_budget(max_conf)
        res = slv.solve_limited()
        dt = time.time() - t0
        st = "SAT" if res is True else ("UNSAT" if res is False else "TIMEOUT")
        print(f"  [{label:18s}] L={L} K={K} M={M} wt<={str(max_wt):4s}: {st:7s} ({dt:.2f}s, vars={nv})", flush=True)
        if res is True:
            mod = set(slv.get_model())
            net = []
            for t in range(M):
                um = sum((1 << i) for i in range(L) if u[t][i] in mod)
                vm = sum((1 << i) for i in range(L) if v[t][i] in mod)
                km = sum((1 << k) for k in range(1, K + 1) if act[k][t] in mod)
                assert (um & vm).bit_count() % 2 == 0
                net.append((um, vm, km))
            for k in range(K + 1):
                for src in range(L - k):
                    vec = 1 << src
                    for um, vm, km in net:
                        if (km >> k) & 1 and ((vec & vm).bit_count() & 1):
                            vec ^= um
                    assert vec == (1 << (src + k))
            print(f"      *** JACKPOT!! VERIFIED {M}-TOFFOLI TRANSVECTION SHIFT FOR L={L}, K={K}!! ***")
            for idx, (um, vm, km) in enumerate(net):
                print(f"        t={idx:2d}: u={um:0{L}b} v={vm:0{L}b} mask_k={km:0{K+1}b}")
            return net
    return None

def main():
    solve_transv_sym(6, 4, 6, max_wt=2, max_conf=400000, label="T(6,4)<=6_wt2")
    solve_transv_sym(6, 4, 6, max_wt=3, max_conf=600000, label="T(6,4)<=6_wt3")
    solve_transv_sym(6, 4, 6, max_wt=None, max_conf=1000000, label="T(6,4)<=6_full")

if __name__ == "__main__":
    main()
