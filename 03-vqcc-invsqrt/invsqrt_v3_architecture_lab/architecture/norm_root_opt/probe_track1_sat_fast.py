# SPDX-License-Identifier: Apache-2.0
"""Track 1 Fast SAT Probe with exact lower-bound clauses |act[k]| >= L - k:
  1. Resolve S(7, 5) <= 8 and S(7, 6) <= 8 at D=4 (unconstrained!).
  2. Test S(8, 6) <= 10 and S(8, 7) <= 10 at D=4 (unconstrained!).
  3. Test LNS (large neighborhood search) on NET10 (15 -> 14) and NET11 (17 -> 16) by freeing
     subsets of stages (2 stages or 3 stages at a time) + testing high-bit-first / non-butterfly seeds!
"""
import os, sys, time
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pysat.solvers import Solver
from pysat.card import CardEnc, EncType

def solve_shift_lb(L, K, D, max_sw, fixed_stages=None, max_conf=300000, label=""):
    """Layered zero-supported shift network WITH exact proven lower-bound clauses |act[k]| >= L - k!"""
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
            ce = CardEnc.atmost(lits=inc, bound=1, top_id=nv, encoding=EncType.seqcounter)
            nv = max(nv, ce.nv); clauses.extend(ce.clauses)
    for s in range(D - 1):
        for p in range(P):
            clauses.append([-y[s][p], -y[s + 1][p]])
    if fixed_stages:
        for s, edges in fixed_stages.items():
            eset = {(min(a, b), max(a, b)) for a, b in edges}
            for p_i, e in enumerate(pairs):
                clauses.append([y[s][p_i]] if e in eset else [-y[s][p_i]])
    all_y = [y[s][p] for s in range(D) for p in range(P)]
    ce = CardEnc.atmost(lits=all_y, bound=max_sw, top_id=nv, encoding=EncType.totalizer)
    nv = max(nv, ce.nv); clauses.extend(ce.clauses)

    act = {k: [[new_v() for _ in range(P)] for _ in range(D)] for k in range(1, K + 1)}
    for k in range(1, K + 1):
        for s in range(D):
            for p in range(P):
                clauses.append([-act[k][s][p], y[s][p]])
        # PROVEN LOWER BOUND: at shift k, at least L - k swaps MUST fire!
        all_ak = [act[k][s][p] for s in range(D) for p in range(P)]
        ce_lb = CardEnc.atleast(lits=all_ak, bound=L - k, top_id=nv, encoding=EncType.totalizer)
        nv = max(nv, ce_lb.nv); clauses.extend(ce_lb.clauses)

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
    t0 = time.time()
    with Solver(name="cadical195", bootstrap_with=clauses) as slv:
        slv.conf_budget(max_conf)
        res = slv.solve_limited()
        dt = time.time() - t0
        st = "SAT" if res is True else ("UNSAT" if res is False else "TIMEOUT")
        print(f"  [{label:22s}] L={L:2d} K={K} D={D} sw<={max_sw:2d}: {st:7s} ({dt:.2f}s)", flush=True)
        if res is True:
            mod = set(slv.get_model())
            sws = [(s, a, b, sum((1 << k) for k in range(1, K + 1) if act[k][s][p] in mod))
                   for s in range(D) for p, (a, b) in enumerate(pairs) if y[s][p] in mod]
            sws = [z for z in sws if z[3]]
            for k in range(K + 1):
                stw = list(range(L - k)) + [None] * k
                for _, a, b, m in sws:
                    if (m >> k) & 1: stw[a], stw[b] = stw[b], stw[a]
                assert stw == [None] * k + list(range(L - k))
            print(f"      *** VERIFIED {len(sws)}-SWAP SOL! ***")
            for s in range(D):
                row = [(a, b, f"{m:0{K+1}b}") for ss, a, b, m in sws if ss == s]
                if row: print(f"        st{s}: {row}")
            return sws
    return None

def main():
    print("=== 1. Exact unconstrained tests with |act[k]| >= L - k ===")
    solve_shift_lb(7, 5, 4, 8, max_conf=300000, label="S(7,5)<=8_D4")
    solve_shift_lb(7, 6, 4, 8, max_conf=300000, label="S(7,6)<=8_D4")
    solve_shift_lb(8, 6, 4, 10, max_conf=300000, label="S(8,6)<=10_D4")
    solve_shift_lb(8, 7, 4, 10, max_conf=300000, label="S(8,7)<=10_D4")

    print("\n=== 2. Targeted S(11, 9) <= 16 and S(10, 9) <= 14 with fixed Stage 0 / Stage 3 templates ===")
    # Note: for L=11, K=9, butterfly has d=1 (5), d=2 (5), d=4 (4), d=8 (3) = 17!
    # Try fixing d=1 (5) -> remaining 3 stages need <= 11 swaps!
    # Try fixing d=8 (3) -> remaining 3 stages need <= 13 swaps!
    # Try fixing rev_all mod-2 (5) -> remaining 3 stages need <= 11 swaps!
    for lbl, fs in [
        ("L11_fix_d1_st0", {0: [(0,1),(2,3),(4,5),(6,7),(8,9)]}),
        ("L11_fix_d1_hi",  {0: [(1,2),(3,4),(5,6),(7,8),(9,10)]}),
        ("L11_fix_d8_st3", {3: [(0,8),(1,9),(2,10)]}),
        ("L11_fix_d8_st0", {0: [(0,8),(1,9),(2,10)]}),
        ("L11_fix_rev_m2", {0: [(0,9),(2,7),(4,5),(6,3),(8,1)]}),
        ("L11_fix_d4_st2", {2: [(0,4),(1,5),(2,6),(3,7)]}),
    ]:
        solve_shift_lb(11, 9, 4, 16, fixed_stages=fs, max_conf=120000, label=lbl)

    for lbl, fs in [
        ("L10_fix_d1_st0", {0: [(0,1),(2,3),(4,5),(6,7),(8,9)]}),
        ("L10_fix_d8_st3", {3: [(0,8),(1,9)]}),
        ("L10_fix_d8_st0", {0: [(0,8),(1,9)]}),
        ("L10_fix_d4_st2", {2: [(0,4),(1,5),(2,6),(3,7)]}),
        ("L10_fix_d2_st1", {1: [(0,2),(1,3),(4,6),(5,7)]}),
    ]:
        solve_shift_lb(10, 9, 4, 14, fixed_stages=fs, max_conf=120000, label=lbl)

if __name__ == "__main__":
    main()
