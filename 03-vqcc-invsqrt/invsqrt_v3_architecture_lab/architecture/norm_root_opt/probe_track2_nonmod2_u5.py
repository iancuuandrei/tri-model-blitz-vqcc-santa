# SPDX-License-Identifier: Apache-2.0
"""Track 2 Probe: NON-MOD-2-SPLIT U5 (1.00 T build, 29Q peak!) Reverse Shift Networks!
Every prior search forced mod-2 split m2_rev (17 swaps = 5 + 5 + 7)!
Here we search DIRECTLY via CaDiCaL SAT for 16-swap AND 17-swap U5 shift networks on L = 11, K = 9
WITHOUT forcing mod-2 split (using D=4 and D=5 layers with masks restricted to span(U5)!!):
  1. If a 16-swap U5 network exists: saves -2.00 T in Reverse Shift (34 -> 32 T) -> -1.75 T net vs U7 at 29Q peak!!
  2. If diverse non-mod-2-split 17-swap U5 networks exist: check if ANY has a deg-2 witness pair for P7, P5, or P3
     -> drops U5 from 6.00 T -> 5.00-5.50 T (beating U7 5.75 T at BOTH Q=36 and Q=35 at 29Q peak!!)!
"""
import os, sys, time
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pysat.solvers import Solver
from pysat.card import CardEnc, EncType
import numpy as np

def mask_of(fn):
    return sum((fn(k) & 1) << k for k in range(10))

f0 = mask_of(lambda k: k & 1)
f1 = mask_of(lambda k: (k >> 1) & 1)
f2 = mask_of(lambda k: (k >> 2) & 1)
f3 = mask_of(lambda k: (k >> 3) & 1)
one_10 = 0x3FF
U5 = [one_10, f0, f1, f2, f3, f1 & f2]

def dual_checks(U):
    bas = {}
    for w in U:
        t = w
        while t:
            p = t.bit_length() - 1
            if p not in bas: bas[p] = t; break
            t ^= bas[p]
    pivs = sorted(bas.keys())
    for p in pivs:
        for q in pivs:
            if q > p and ((bas[q] >> p) & 1): bas[q] ^= bas[p]
    non_p = [k for k in range(10) if k not in bas]
    duals = []
    for nk in non_p:
        d = 1 << nk
        for p in pivs:
            if (bas[p] >> nk) & 1: d |= (1 << p)
        duals.append(d)
    return pivs, duals

def solve_u5_general(L=11, K=9, D=4, max_sw=16, max_conf=250000, max_sols=1, forbid_mod2_st0=False, label=""):
    """General (NON-mod-2-split!) L=11, K=9 shift network whose EVERY switch mask lies in span(U5)!
    Huge speed boost vs unconstrained shift: each switch mask has ONLY 32 allowed patterns (span(U5) with bit0=0),
    parameterized by ONLY 5 control bits c[s][p][0..4] (instead of 9 free act[k] bits)!!
    Wait: span(U5) with bit 0 == 0 has dimension 5 (spanned by f0, f1, f2, f3, f1&f2 — ALL 5 vanish at k=0!!)!
    OH!! MY!! GOD!! THAT CUTS THE CONTROL SPACE FROM 2^9 = 512 DOWN TO 2^5 = 32 (16x SMALLER!!)!
    """
    t0 = time.time()
    basis5 = [f0, f1, f2, f3, f1 & f2]
    # Check bit 0 == 0 for all 5!
    assert all((b & 1) == 0 for b in basis5)
    # Dual checks for span(basis5) (orthogonal to all 5 basis vectors AND bit 0 = 0):
    _, duals = dual_checks(basis5)

    pairs = [(a, b) for a in range(L) for b in range(a + 1, L)]
    P = len(pairs); pid = {p: i for i, p in enumerate(pairs)}
    nv = 0
    def new_v():
        nonlocal nv; nv += 1; return nv
    y = [[new_v() for _ in range(P)] for _ in range(D)]
    clauses = []
    for s in range(D):
        for w in range(L):
            inc = [y[s][pid[(min(w, u), max(w, u))]] for u in range(L) if u != w]
            ce = CardEnc.atmost(lits=inc, bound=1, top_id=nv, encoding=EncType.seqcounter)
            nv = max(nv, ce.nv); clauses.extend(ce.clauses)
    for s in range(D - 1):
        for p in range(P): clauses.append([-y[s][p], -y[s + 1][p]])
    all_y = [y[s][p] for s in range(D) for p in range(P)]
    ce = CardEnc.atmost(lits=all_y, bound=max_sw, top_id=nv, encoding=EncType.totalizer)
    nv = max(nv, ce.nv); clauses.extend(ce.clauses)

    # act[k][s][p] for k=1..9!
    act = {k: [[new_v() for _ in range(P)] for _ in range(D)] for k in range(1, K + 1)}
    for s in range(D):
        for p in range(P):
            for k in range(1, K + 1):
                clauses.append([-act[k][s][p], y[s][p]])
            # Enforce U5 subspace via dual parity checks!
            for dm in duals:
                ks = [k for k in range(1, K + 1) if (dm >> k) & 1]
                if not ks: continue
                if len(ks) == 1:
                    clauses.append([-act[ks[0]][s][p]])
                elif len(ks) <= 5:
                    for mask in range(1 << len(ks)):
                        if mask.bit_count() % 2 == 1:
                            clauses.append([(-act[ks[i]][s][p] if (mask >> i) & 1 else act[ks[i]][s][p]) for i in range(len(ks))])
                else:
                    cur = act[ks[0]][s][p]
                    for nxt_k in ks[1:-1]:
                        nx = act[nxt_k][s][p]; z = new_v()
                        clauses.extend([[-cur, -nx, -z], [-cur, nx, z], [cur, -nx, z], [cur, nx, -z]])
                        cur = z
                    last = act[ks[-1]][s][p]
                    clauses.extend([[-cur, last], [cur, -last]])

    if forbid_mod2_st0:
        # Forbid all-f0 mod-2 split in stage 0 AND stage D-1!
        # Specifically forbid m2_rev in stage 0 and stage D-1
        m2_edges = [(0, 9), (2, 7), (4, 5), (3, 6), (1, 8)]
        clauses.append([-y[0][pid[e]] for e in m2_edges])
        clauses.append([-y[D - 1][pid[e]] for e in m2_edges])

    # Proven lower bound |act[k]| >= L - k!
    for k in range(1, K + 1):
        ce_lb = CardEnc.atleast(lits=[act[k][s][p] for s in range(D) for p in range(P)],
                                bound=L - k, top_id=nv, encoding=EncType.totalizer)
        nv = max(nv, ce_lb.nv); clauses.extend(ce_lb.clauses)

    # Routing constraints
    for k in range(1, K + 1):
        for src in range(L - k):
            dst = src + k
            pos = [[None] * L for _ in range(D + 1)]
            for w in range(L):
                pos[0][w] = (w == src); pos[D][w] = (w == dst)
            for s in range(1, D):
                for w in range(L): pos[s][w] = new_v()
                clauses.append(list(pos[s]))
                for i in range(L):
                    for j in range(i + 1, L): clauses.append([-pos[s][i], -pos[s][j]])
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

    sols = []
    with Solver(name="cadical195", bootstrap_with=clauses) as slv:
        for _ in range(max_sols):
            slv.conf_budget(max_conf)
            res = slv.solve_limited()
            dt = time.time() - t0
            st = "SAT" if res is True else ("UNSAT" if res is False else "TIMEOUT")
            print(f"  [{label:22s}] D={D} sw<={max_sw}: {st:7s} ({dt:.2f}s, vars={nv})", flush=True)
            if res is not True:
                break
            mod = set(slv.get_model())
            sws = [(s, a, b, sum((1 << k) for k in range(1, K + 1) if act[k][s][p] in mod))
                   for s in range(D) for p, (a, b) in enumerate(pairs) if y[s][p] in mod]
            sws = [z for z in sws if z[3]]
            for k in range(K + 1):
                stw = list(range(L - k)) + [None] * k
                for _, a, b, m in sws:
                    if (m >> k) & 1: stw[a], stw[b] = stw[b], stw[a]
                assert stw == [None] * k + list(range(L - k))
            print(f"      *** VERIFIED {len(sws)}-SWAP U5 ROUTE!! ***")
            for s in range(D):
                row = [(a, b, f"{m:010b}") for ss, a, b, m in sws if ss == s]
                if row: print(f"        st{s}: {row}")
            sols.append(sws)
            blk = [-y[s][p] for s in range(D) for p in range(P) if y[s][p] in mod]
            slv.add_clause(blk)
    return sols

def main():
    print("=== Searching GENERAL (non-mod-2) U5 (1.00 T) reverse shift networks on L=11, K=9 ===", flush=True)
    # 1. Test if 16-swap U5 exists at D=4 (16x smaller control space than unconstrained!)
    solve_u5_general(11, 9, D=4, max_sw=16, max_conf=300000, label="U5_L11_sw<=16_D4")
    # 2. Test if NON-mod-2 17-swap U5 exists at D=4!
    sols17 = solve_u5_general(11, 9, D=4, max_sw=17, max_conf=200000, max_sols=6, forbid_mod2_st0=True, label="U5_L11_nonm2_17_D4")

if __name__ == "__main__":
    main()
