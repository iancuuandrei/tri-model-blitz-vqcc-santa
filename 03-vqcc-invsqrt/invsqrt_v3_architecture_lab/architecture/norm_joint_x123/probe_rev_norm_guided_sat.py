# SPDX-License-Identifier: Apache-2.0
"""Guided SAT search for sub-5.75 T Reverse NORM (U7) via 5+ witness pairs (c in {8,7,6,5,4,3,2,1})!
Key discovery:
  skip's ROUTES[1] (flipped!) ALREADY has 5 witnesses: b8 (c=8), b7 (c=7), b6 (c=6), b5 (c=5: sw[2]^sw[3]!), b2 (c=2)!
  Its odd witnesses (b7, b5) live in s5, and its even witnesses (b8, b6, b2) live in s6!
  Here we:
    1. Check BOTH-flipped & mixed pairs where s6 + s5 are synthesized by CaDiCaL SAT with explicit
       target-witness constraints (e.g. a switch swapping leading bit x_{10-c} with a 0 slot on class c
       and inactive on k > c!), for c in {5, 4, 3, 2, 1}!
    2. Check if ANY U7 route pair achieves <= 5.25 T (or <= 4.75 T!) under exact full-rank N=2287 DP!
    3. Also check if U8 = U7 + [f0&f1&f2] (4.00 T build) can achieve <= 1.25 T cleanup (<= 5.25 T total)!
"""
import os, sys, time
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from pysat.solvers import Solver
from pysat.card import CardEnc, EncType
from probe_rev_norm_zero_cleanup import (
    f0, f1, f2, f3, P10, one_10, dual_checks, build_rt
)
from probe_rev_norm_120m2 import pack, run_lane, rref_bas, insp
from probe_rev_norm_fast_all120 import make_compact_ds
from probe_rev_norm_span import ROUTES, u_vals
from probe_rev_norm_7m2_fast import eval_u7_exact_fast
from probe_rev_norm_d4_sweep import routes_to_rt, solve_sub_d4

def lane_witness_profile(rt):
    """Exact pure-switch witness existence for c=1..8 on a 17-swap lane route rt=[(a,b,mask10),...]."""
    diffs = [[0] * 10 for _ in range(len(rt))]
    for k in range(10):
        st = [0] * k + [1 << j for j in range(11 - k)]
        for i in range(len(rt) - 1, -1, -1):
            a, b, m = rt[i]
            if (m >> k) & 1:
                diffs[i][k] = st[a] ^ st[b]
                st[a], st[b] = st[b], st[a]
        assert st == [1 << j for j in range(11 - k)] + [0] * k
    found = {}
    for c in range(1, 9):
        coords = [(k, b) for k in range(c, 10) for b in range(11 - k)]
        def pk(fn):
            v = 0
            for idx, (k, b) in enumerate(coords):
                if fn(k, b): v |= 1 << idx
            return v
        cols = [pk(lambda k, b, i=i: (diffs[i][k] >> b) & 1) for i in range(len(rt))]
        tgt = pk(lambda k, b: k == c and b == 10 - c)
        # Solve GF(2)
        piv = {}
        for j, col in enumerate(cols):
            v, m = col, 1 << j
            while v:
                p = v.bit_length() - 1
                if p not in piv:
                    piv[p] = (v, m); break
                pv, pm = piv[p]; v ^= pv; m ^= pm
        v, m = tgt, 0
        ok = True
        while v:
            p = v.bit_length() - 1
            if p not in piv: ok = False; break
            pv, pm = piv[p]; v ^= pv; m ^= pm
        if ok:
            found[c] = [i for i in range(len(rt)) if (m >> i) & 1]
    return found

def solve_sub_with_witness(L, reqs, D, max_sw, duals, zero_at_k, lead_at_k, target_cs, max_sols=15, max_conf=40000):
    """Synthesize D-layer sub-network with EXPLICIT single-switch witness constraints for target_cs!
    For each c in target_cs:
      Require at least one switch (s, a, b) that:
        - is INACTIVE on all k > c,
        - is ACTIVE on k = c,
        - at step s on class k = c, one of (a, b) holds lead_at_k[c] and the other holds a ZERO slot!
    """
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

    # Track ALL live items AND (for target_cs) track ZERO occupancy too!
    pos_map = {}  # (k, src) -> pos[s][w]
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
            pos_map[(k, src)] = pos

    # For each target c in target_cs, add direct witness indicator!
    # In reverse execution (s = D-1 down to 0? Wait: build_rt maps s = 0..D-1 in FORWARD order,
    # so in REVERSE order the network runs s = D-1 down to 0, where at layer s (BEFORE swap s in rev = AFTER swap s in fwd!),
    # the state is pos[s+1] (in forward numbering, item src starts at pos[0]=src (unshifted) and ends at pos[D]=dst (shifted))!
    # Check! At layer s in reverse: the two wires swapped hold whatever is in pos[s] (or pos[s+1] — same unordered pair!).
    # So a switch (s, a, b) produces PURE lead_at_k[c] iff:
    #   (1) act[c][s][p] == True,
    #   (2) for all k > c: either act[k][s][p] == False OR BOTH a and b hold ZERO on class k!
    #   (3) on class c: one of (a, b) holds lead_at_k[c] AND the other holds ZERO (i.e. NOT any live src in reqs[c])!
    # Track is_live[k][s][w] = OR_{src} pos_map[(k, src)][s][w] for needed k!
    need_k = set()
    for c in target_cs:
        for k in range(c, 10): need_k.add(k)
    is_live = {}
    for k in need_k:
        is_live[k] = [[None] * L for _ in range(D + 1)]
        srcs = [src for src, _ in reqs[k]]
        for s in range(D + 1):
            for w in range(L):
                lits = [pos_map[(k, src)][s][w] for src in srcs]
                if True in lits: is_live[k][s][w] = True
                else:
                    lits = [v for v in lits if v is not False]
                    if not lits: is_live[k][s][w] = False
                    elif len(lits) == 1: is_live[k][s][w] = lits[0]
                    else:
                        lv = new_v()
                        for lt in lits: clauses.append([-lt, lv])
                        clauses.append([-lv] + lits)
                        is_live[k][s][w] = lv

    for c in target_cs:
        lead_src = lead_at_k[c]
        if (c, lead_src) not in pos_map:
            return []
        wit_lits = []
        for s in range(D):
            for p, (a, b) in enumerate(pairs):
                # Can (s, a, b) be a pure single-switch witness for c?
                # Condition (3): (lead at a & b is dead) OR (lead at b & a is dead) at stage s!
                # Check if even feasible statically:
                la = pos_map[(c, lead_src)][s][a]; lb = pos_map[(c, lead_src)][s][b]
                da = is_live[c][s][a]; db = is_live[c][s][b]
                # Try both orientations:
                for (l_end, o_end) in ((la, db), (lb, da)):
                    if l_end is False or o_end is True: continue
                    wv = new_v()
                    clauses.append([-wv, act[c][s][p]])
                    if l_end is not True: clauses.append([-wv, l_end])
                    if o_end is not False: clauses.append([-wv, -o_end])
                    # Condition (2): for k > c, if act[k][s][p], BOTH a and b must be dead (so diff == 0)!
                    impossible = False
                    for k in range(c + 1, 10):
                        ka = is_live[k][s][a]; kb = is_live[k][s][b]
                        if ka is True or kb is True:
                            # Must have act[k][s][p] == False!
                            clauses.append([-wv, -act[k][s][p]])
                        else:
                            if ka is not False: clauses.append([-wv, -act[k][s][p], -ka])
                            if kb is not False: clauses.append([-wv, -act[k][s][p], -kb])
                    wit_lits.append(wv)
        if not wit_lits:
            return []
        clauses.append(wit_lits)

    sols = []
    with Solver(name="cadical195", bootstrap_with=clauses) as slv:
        while len(sols) < max_sols:
            slv.conf_budget(max_conf)
            res = slv.solve_limited()
            if res is not True: break
            mod = set(slv.get_model())
            sws = [(a, b, sum((1 << k) for k in range(1, 10) if act[k][s][p] in mod))
                   for s in range(D) for p, (a, b) in enumerate(pairs) if y[s][p] in mod]
            sws = [z for z in sws if z[2]]
            sols.append(sws)
            blk = [-y[s][p] for s in range(D) for p in range(P) if y[s][p] in mod]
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

    U7 = [one_10, f0, f1, f2, f3, f0 & f1, f0 & f2, f1 & f2]
    wmap_u7 = {"P2": P10[2], "P4": P10[4], "Q5": P10[5]^P10[3], "P6": P10[6], "Q7": P10[7]^P10[3], "P8": P10[8], "Q9": P10[9]^P10[3]}
    _, chk7 = dual_checks(U7)

    rt_s0 = routes_to_rt(ROUTES[0])
    rt_s1 = routes_to_rt(ROUTES[1])
    print("skip ROUTES[0] pure witnesses:", sorted(lane_witness_profile(rt_s0).keys()))
    print("skip ROUTES[1] pure witnesses:", sorted(lane_witness_profile(rt_s1).keys()))
    ed_s0 = run_lane(rt_s0, 0, Xin, ki)
    od_s1 = run_lane(rt_s1, 1, Xin, ki)
    b_tot, b_path = eval_u7_exact_fast(rt_s0, rt_s1, ed_s0, od_s1, wmap_u7, 3.0, XPK, NXPK, ZPAIR, Ppk, ONE_B, ki)
    print(f"Baseline skip exact DP = {b_tot:.2f} T {b_path}\n", flush=True)

    evens = [0, 2, 4, 6, 8]
    perms = [
        (7, 5, 3, 1, 9),  # p86 (skip)
        (1, 3, 5, 7, 9),  # std butterfly
        (9, 7, 5, 3, 1),  # rev
        (7, 1, 3, 5, 9),  # p72
        (3, 5, 7, 9, 1),  # cyc1
    ]
    gen_routes = []
    for perm in perms:
        m2 = [(evens[i], perm[i], f0) for i in range(5)]
        r6, r5 = {}, {}
        lead6, lead5 = {}, {}
        for k in range(1, 10):
            st = list(range(11 - k)) + [None] * k
            for a, b, m in m2:
                if (m >> k) & 1: st[a], st[b] = st[b], st[a]
            r6[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
            r5[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]
            pos_lead = st.index(10 - k)
            if pos_lead % 2 == 0:
                lead6[k] = pos_lead // 2
            else:
                lead5[k] = pos_lead // 2
        if perm == perms[0]:
            print(f"p86 lead6 keys={sorted(lead6.keys())}, lead5 keys={sorted(lead5.keys())}", flush=True)

        # Solve s6 with EXPLICIT witness sets!
        for target_cs in [(8, 6, 5), (8, 6, 4), (8, 6, 3), (8, 6, 2), (8, 6, 1), (8, 7, 6, 5), (8, 7, 6, 4), (8, 7, 6, 3), (8, 7, 6, 2), (8, 7, 6, 1), (6, 5, 4), (6, 5, 3), (6, 4, 2), (5, 4, 3), (5, 3, 2), (7, 5), (5, 3), (5, 1), (4, 2), (3, 1)]:
            if not all(c in lead6 for c in target_cs): continue
            s6s = solve_sub_with_witness(6, r6, 4, 7, chk7, None, lead6, target_cs, max_sols=6, max_conf=30000)
            if s6s:
                print(f"  SAT! perm={perm} s6 target={target_cs}: {len(s6s)} sols ({time.time()-t0:.1f}s)", flush=True)
                s5s = solve_sub_d4(5, r5, 4, 5, chk7, max_sols=3, max_conf=15000)
                for s6 in s6s[:4]:
                    for s5 in s5s[:2]:
                        for fl in (False, True):
                            rt = build_rt(m2, s5, s6, fl)
                            wp = sorted(lane_witness_profile(rt).keys())
                            if len(wp) >= 4:
                                gen_routes.append((f"{perm}_t{target_cs}_{'F' if fl else 'N'}", rt, wp))

    print(f"\nGenerated {len(gen_routes)} witness-rich U7 routes ({time.time()-t0:.1f}s)", flush=True)
    gen_routes.sort(key=lambda r: (-len(r[2]), r[0]))
    for nm, rt, wp in gen_routes[:20]:
        print(f"  {nm:42s}: pure witnesses = {wp}")

    best = (5.75, "baseline_skip", b_path)
    cache_e = {}
    cache_o = {}
    print("\n--- Testing witness-rich routes vs skip ROUTES[0] and ROUTES[1] ---", flush=True)
    for idx, (nm, rt, wp) in enumerate(gen_routes[:50]):
        ed = run_lane(rt, 0, Xin, ki)
        od = run_lane(rt, 1, Xin, ki)
        cache_e[idx] = ed; cache_o[idx] = od
        c0, p0 = eval_u7_exact_fast(rt_s0, rt, ed_s0, od, wmap_u7, 3.0, XPK, NXPK, ZPAIR, Ppk, ONE_B, ki)
        c1, p1 = eval_u7_exact_fast(rt, rt_s1, ed, od_s1, wmap_u7, 3.0, XPK, NXPK, ZPAIR, Ppk, ONE_B, ki)
        if c0 <= 5.75:
            print(f"  [s0 + {nm}] ({wp}) = {c0:.2f} T! {p0}", flush=True)
            if c0 < best[0]: best = (c0, f"s0 + {nm}", p0)
        if c1 <= 5.75:
            print(f"  [{nm} + s1] ({wp}) = {c1:.2f} T! {p1}", flush=True)
            if c1 < best[0]: best = (c1, f"{nm} + s1", p1)

    print("\n--- Testing top-25 x top-25 pairs ---", flush=True)
    Ktop = min(25, len(gen_routes))
    for i in range(Ktop):
        for j in range(Ktop):
            if i == j: continue
            c_ij, p_ij = eval_u7_exact_fast(gen_routes[i][1], gen_routes[j][1], cache_e[i], cache_o[j], wmap_u7, 3.0, XPK, NXPK, ZPAIR, Ppk, ONE_B, ki)
            if c_ij <= 5.75:
                print(f"  PAIR ({gen_routes[i][0]} {gen_routes[i][2]} | {gen_routes[j][0]} {gen_routes[j][2]}) = {c_ij:.2f} T! {p_ij}", flush=True)
                if c_ij < best[0]: best = (c_ij, f"{gen_routes[i][0]} + {gen_routes[j][0]}", p_ij)

    print(f"\nBEST U7 FOUND: {best[0]:.2f} T ({best[1]}) in {time.time()-t0:.1f}s")
    print(f"  path: {best[2]}")

if __name__ == "__main__":
    main()
