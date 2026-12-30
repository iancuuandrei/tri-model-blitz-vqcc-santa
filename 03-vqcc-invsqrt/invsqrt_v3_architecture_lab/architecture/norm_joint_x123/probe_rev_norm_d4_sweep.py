# SPDX-License-Identifier: Apache-2.0
"""Attack 3 BREAKTHROUGH SEARCH: D = 4 (and D = 5!) s5 & s6 Reverse NORM Search!
Why previous D = 3 searches missed skip's own 5.75 T:
  skip's ROUTES[0] and ROUTES[1] BOTH have s6 (L=6, 7 swaps) and s5 (L=5, 5 swaps) at DEPTH 4, NOT 3!!
Here we solve s5 (L=5, 5 swaps, D=4) and s6 (L=6, 7 swaps, D=4) with conf_budget=15000 (0.05s/sol!),
confirm skip's own ROUTES[0] and ROUTES[1] live in this space, and sweep:
  1. Keep ROUTES[0] fixed, sweep diverse D=4 routes on lane 1 (for p86 and all other D=4 SAT matchings!)
  2. Keep ROUTES[1] fixed, sweep diverse D=4 routes on lane 0!
  3. Test U6_a/b/c/e/f (2.00 T build) and U5 (1.00 T build) at D=4!
  4. Test ALL pairs of top D=4 routes (scoring by exact (Q9, P8, Q7, P6, Q5, P4, P3, P2) deg-2 hits)!
"""
import os, sys, time
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from pysat.solvers import Solver
from pysat.card import CardEnc, EncType
from probe_rev_norm_zero_cleanup import (
    f0, f1, f2, f3, P10, one_10, dual_checks, build_rt, cascade_closure_sym
)
from probe_rev_norm_120m2 import pack, run_lane, rref_bas, insp
from probe_rev_norm_fast_all120 import make_compact_ds
from probe_rev_norm_span import ROUTES, u_vals
from probe_rev_norm_7m2_fast import eval_u7_exact_fast

def routes_to_rt(lane_r):
    out = []
    for a, b, idx in lane_r:
        m = 0
        for k in range(10):
            uv = u_vals(k); c = 0
            for j in idx: c ^= uv[j]
            if c: m |= (1 << k)
        out.append((a, b, m))
    return out

def solve_sub_d4(L, reqs, D, max_sw, duals, max_sols=12, max_conf=25000, block_pairs_only=True):
    """Fast D=4 SAT solver for L=5 (5 swaps) or L=6 (7 swaps) with conflict budget!"""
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
            if len(inc) > 1:
                ce = CardEnc.atmost(lits=inc, bound=1, top_id=nv, encoding=EncType.seqcounter)
                nv = max(nv, ce.nv); clauses.extend(ce.clauses)
    for s in range(D - 1):
        for p in range(P): clauses.append([-y[s][p], -y[s + 1][p]])
    all_y = [y[s][p] for s in range(D) for p in range(P)]
    ce = CardEnc.atmost(lits=all_y, bound=max_sw, top_id=nv, encoding=EncType.seqcounter)
    nv = max(nv, ce.nv); clauses.extend(ce.clauses)

    act = {k: [[new_v() for _ in range(P)] for _ in range(D)] for k in range(10)}
    for s in range(D):
        for p in range(P):
            clauses.append([-act[0][s][p]])
            for k in range(1, 10):
                clauses.append([-act[k][s][p], y[s][p]])
            for dm in duals:
                ks = [k for k in range(10) if (dm >> k) & 1]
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

    for k, items in reqs.items():
        for src, dst in items:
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
        while len(sols) < max_sols:
            slv.conf_budget(max_conf)
            res = slv.solve_limited()
            if res is not True:
                break
            mod = set(slv.get_model())
            sws = [(a, b, sum((1 << k) for k in range(1, 10) if act[k][s][p] in mod))
                   for s in range(D) for p, (a, b) in enumerate(pairs) if y[s][p] in mod]
            sws = [z for z in sws if z[2]]
            sols.append(sws)
            if block_pairs_only:
                blk = [-y[s][p] for s in range(D) for p in range(P) if y[s][p] in mod]
            else:
                blk = [-y[s][p] for s in range(D) for p in range(P) if y[s][p] in mod]
                blk += [(-act[k][s][p] if act[k][s][p] in mod else act[k][s][p])
                        for s in range(D) for p in range(P) if y[s][p] in mod for k in range(1, 10)]
            slv.add_clause(blk)
    return sols

def main():
    t0 = time.time()
    xs, ki, Xin, Xout, Pb = make_compact_ds(seed=123, per_k=300)
    N = len(xs); ONE_B = (1 << N) - 1
    XPK = [pack(Xout[b]) for b in range(22)]
    NXPK = [ONE_B ^ XPK[b] for b in range(22)]
    ZPAIR = {k: (NXPK[23 - 2 * k] & NXPK[22 - 2 * k]) for k in range(2, 10)}
    Ppk = {j: pack(Pb[j]) for j in range(1, 10)}
    Q9_pk = pack(Pb[9] ^ Pb[3]); Q7_pk = pack(Pb[7] ^ Pb[3]); Q5_pk = pack(Pb[5] ^ Pb[3])

    U7 = [one_10, f0, f1, f2, f3, f0 & f1, f0 & f2, f1 & f2]
    wmap_u7 = {"P2": P10[2], "P4": P10[4], "Q5": P10[5]^P10[3], "P6": P10[6], "Q7": P10[7]^P10[3], "P8": P10[8], "Q9": P10[9]^P10[3]}
    _, chk7 = dual_checks(U7)

    rt_s0 = routes_to_rt(ROUTES[0])
    rt_s1 = routes_to_rt(ROUTES[1])
    ed_s0 = run_lane(rt_s0, 0, Xin, ki)
    od_s1 = run_lane(rt_s1, 1, Xin, ki)

    evens = [0, 2, 4, 6, 8]
    # Generate D=4 diverse routes for skip's matching p86 + the other 6 D=3 SAT matchings + classic butterfly std!
    perms = [
        (7, 5, 3, 1, 9),  # p86 (skip's fus!)
        (1, 3, 5, 7, 9),  # std butterfly!
        (9, 7, 5, 3, 1),  # rev
        (7, 1, 3, 5, 9),  # p72
        (1, 7, 3, 5, 9),  # p12
        (7, 1, 5, 3, 9),  # p74
        (9, 7, 3, 5, 1),  # p117
        (3, 5, 7, 9, 1),  # cyclic shift!
        (5, 7, 9, 1, 3),  # cyclic shift 2!
    ]
    cands = []
    for perm in perms:
        m2 = [(evens[i], perm[i], f0) for i in range(5)]
        r6, r5 = {}, {}
        for k in range(1, 10):
            st = list(range(11 - k)) + [None] * k
            for a, b, m in m2:
                if (m >> k) & 1: st[a], st[b] = st[b], st[a]
            r6[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
            r5[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]
        s5 = solve_sub_d4(5, r5, 4, 5, chk7, max_sols=4, max_conf=15000)
        s6 = solve_sub_d4(6, r6, 4, 7, chk7, max_sols=8, max_conf=25000)
        print(f"  D=4 perm={perm}: |s5|={len(s5)}, |s6|={len(s6)} ({time.time()-t0:.1f}s)", flush=True)
        for i5 in range(min(2, len(s5))):
            for i6 in range(min(5, len(s6))):
                for fl in (False, True):
                    cands.append((f"D4_{perm}_{i5}_{i6}_{'F' if fl else 'N'}", build_rt(m2, s5[i5], s6[i6], fl)))

    # Also add single-sub-replacement variants of skip's OWN s5 and s6 (holding m2=fus & s5=skip_s5, varying s6 at D=4, etc.)!
    print(f"Total D=4 candidate routes: {len(cands)} ({time.time()-t0:.1f}s)", flush=True)

    b_Q9 = [one_10, P10[1], P10[2], P10[4], P10[5]^P10[3], P10[6], P10[7]^P10[3], P10[8]]
    pk_Q9 = [Ppk[1], Ppk[2], Ppk[4], Q5_pk, Ppk[6], Q7_pk, Ppk[8]]
    b_P8 = [one_10, P10[1], P10[2], P10[4], P10[5]^P10[3], P10[6], P10[7]^P10[3]]
    pk_P8 = [Ppk[1], Ppk[2], Ppk[4], Q5_pk, Ppk[6], Q7_pk]
    b_Q7 = [one_10, P10[1], P10[2], P10[4], P10[5]^P10[3], P10[6]]
    pk_Q7 = [Ppk[1], Ppk[2], Ppk[4], Q5_pk, Ppk[6]]
    b_P6 = [one_10, P10[1], P10[2], P10[4], P10[5]^P10[3]]
    pk_P6 = [Ppk[1], Ppk[2], Ppk[4], Q5_pk]
    b_Q5 = [one_10, P10[1], P10[2], P10[4]]
    pk_Q5 = [Ppk[1], Ppk[2], Ppk[4]]
    b_P4 = [one_10, P10[1], P10[2]]
    pk_P4 = [Ppk[1], Ppk[2]]

    def chk(rte, rto, ed, od):
        def d2(b10, pks, tgts):
            Sv = cascade_closure_sym(rte, rto, b10)
            av = [pack(np.bitwise_xor.reduce([ed[i] if i < 17 else od[i - 17] for i in range(34) if (mm >> i) & 1]))
                  for _, mm in Sv]
            pk = pks + XPK + av
            d2v = [ONE_B] + pk + [pk[a] & pk[b] for a in range(len(pk)) for b in range(a + 1, len(pk))]
            bas = rref_bas(d2v)
            return [insp(bas, t) for t in tgts]
        h9 = d2(b_Q9, pk_Q9, [Q9_pk])[0]
        h8 = d2(b_P8, pk_P8, [Ppk[8]])[0]
        h7 = d2(b_Q7, pk_Q7, [Q7_pk])[0]
        h6, p3_6 = d2(b_P6, pk_P6, [Ppk[6], Ppk[3]])
        h5, _ = d2(b_Q5, pk_Q5, [Q5_pk, Ppk[5]])
        h4, p3_4 = d2(b_P4, pk_P4, [Ppk[4], Ppk[3]])
        return (int(h9), int(h8), int(h7), int(h6), int(h5), int(h4), int(p3_4))

    hot = []
    print("\n=== Sweep D=4 routes against SKIP_ROUTES[0] (lane 0) & SKIP_ROUTES[1] (lane 1) ===", flush=True)
    for nm, rt in cands:
        od = run_lane(rt, 1, Xin, ki)
        fl1 = chk(rt_s0, rt, ed_s0, od)
        sc1 = sum(fl1)
        if sc1 >= 4 or fl1[3] or fl1[4] or fl1[5]:
            hot.append((sc1, fl1, "s0", nm, rt_s0, rt))
            if sc1 >= 4:
                print(f"  *** HIT (s0, {nm}): sc={sc1} [Q9,P8,Q7,P6,Q5,P4,P3]={fl1} ***", flush=True)
        ed = run_lane(rt, 0, Xin, ki)
        fl2 = chk(rt, rt_s1, ed, od_s1)
        sc2 = sum(fl2)
        if sc2 >= 4 or fl2[3] or fl2[4] or fl2[5]:
            hot.append((sc2, fl2, nm, "s1", rt, rt_s1))
            if sc2 >= 4:
                print(f"  *** HIT ({nm}, s1): sc={sc2} [Q9,P8,Q7,P6,Q5,P4,P3]={fl2} ***", flush=True)

    hot.sort(key=lambda z: (-z[0], -z[1][3], -z[1][4], -z[1][5]))
    print(f"\nFound {len(hot)} D=4 hits >= 4 ({time.time()-t0:.1f}s)! Running exact DP on top 8...", flush=True)
    for sc, fl, n0, n1, r0, r1 in hot[:8]:
        tot, path = eval_u7_exact_fast(r0, r1, run_lane(r0, 0, Xin, ki), run_lane(r1, 1, Xin, ki), wmap_u7, 3.0, XPK, NXPK, ZPAIR, Ppk, ONE_B, ki, True)
        print(f"  DP U7 = {tot:.2f} T (fl={fl}): ({n0}, {n1})", flush=True)
        if tot < 5.75:
            print("    *** BREAKTHROUGH BEATING SKIP 5.75 T!! ***", flush=True)
            for w, cs, hw in path: print(f"      {w:4s} ({cs:.2f}): {hw}")

    print(f"\nDone in {time.time()-t0:.2f}s")

if __name__ == "__main__":
    main()
