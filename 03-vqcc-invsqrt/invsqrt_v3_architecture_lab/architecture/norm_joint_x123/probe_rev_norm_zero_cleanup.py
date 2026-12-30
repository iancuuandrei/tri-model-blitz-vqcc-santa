# SPDX-License-Identifier: Apache-2.0
"""BREAKTHROUGH ATTACK 3: Co-design 17-swap reverse shift networks in U7 (3 T), U6 (2 T), U5 (1 T)
with TOP-ANCHORED / (9, 10)-matched m2 and general 4-layer shift networks so that ALL (or almost all)
of P9, P8, P7, P6, P5, P4, P2 erase for 0.00 T via degree-2 switch-difference witnesses!

KEY THEOREM:
  In reverse shift (running i = 16 down to 0, restoring k -> 0):
  At the END of reverse shift (i.e. FIRST stage of forward shift!), if m2 contains (9, 10) controlled by f0:
    - k = 0: f0 = 0 -> diff = 0
    - k = 1: pos 10 holds x18 (even) / x19 (odd), pos 9 holds 0 -> diff = x18 / x19!
    - k >= 2: BOTH pos 9 and pos 10 hold 0 -> diff = 0!!
  Hence diff(9, 10) == P1 * x18 (even) and P1 * x19 (odd) IDENTICALLY -> P2 = (a1^P1)*(b1^P1) erases for 0.00 T (-0.50 T)!!
  Similarly:
    - (8, 10) with f1 -> P2 * x16 (0.00 T P3!)
    - (6, 10) with f2 -> P4 * x12 (0.00 T P5!)
    - etc.!
Let's test ALL valid mod-2 matchings with (9, 10) (and general SAT-synthesized 17-swap networks!)
against our EXACT multi-step cascade S* + DAG DP evaluator right now!
"""
import os, sys, time
from functools import lru_cache
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from pysat.solvers import Solver
from pysat.card import CardEnc, EncType

def mask_of(fn): return sum((fn(k) & 1) << k for k in range(10))
f0 = mask_of(lambda k: k & 1)
f1 = mask_of(lambda k: (k >> 1) & 1)
f2 = mask_of(lambda k: (k >> 2) & 1)
f3 = mask_of(lambda k: (k >> 3) & 1)
P10 = {j: mask_of(lambda k, j=j: int(k >= j)) for j in range(1, 10)}
one_10 = 0x3FF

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

def solve_sub(L, reqs, D, max_sw, duals, max_sols=6, force_edges=None):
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

    if force_edges:
        for s_req, a_req, b_req in force_edges:
            clauses.append([y[s_req][pid[(min(a_req, b_req), max(a_req, b_req))]]])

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
        while len(sols) < max_sols and slv.solve():
            mod = set(slv.get_model())
            sws = [(a, b, sum((1 << k) for k in range(1, 10) if act[k][s][p] in mod))
                   for s in range(D) for p, (a, b) in enumerate(pairs) if y[s][p] in mod]
            sws = [z for z in sws if z[2]]
            sols.append(sws)
            blk = [-y[s][p] for s in range(D) for p in range(P) if y[s][p] in mod]
            slv.add_clause(blk)
    return sols

def build_rt(m2, s5, s6, flip=False, m2_at_end=False):
    # Note: m2 matches 5 even-odd pairs!
    # If m2_at_end=False (default): m2 runs FIRST in forward (= LAST in reverse!!), then s6 (even) & s5 (odd)!
    # Wait: if m2 leaves 0 unmatched (so even={0,2,4,6,8,10}, odd={1,3,5,7,9}):
    #   even positions are {0,2,4,6,8,10} (6 wires) and odd positions are {1,3,5,7,9} (5 wires).
    #   After m2 (at k odd), every live item i in 0..10-k has moved to a position of the SAME parity as (i + k)!!
    #   WAIT: check parity! If m2 swaps ONLY (even, odd) pairs AND leaves ONE even position unmatched:
    #     Wait: at k=1, live items are 0..9 -> destinations are 1..10.
    #     Every item changes parity EXCEPT None! Since 10 is None (doesn't need to move), leaving 10 unmatched
    #     gives 5 even-odd pairs on {0..9} -> ALL 10 live items 0..9 change parity!
    #     WHAT IF WE LEAVE 0 UNMATCHED (and pair (1,2),(3,4),(5,6),(7,8),(9,10))?!
    #     At k=1: item 0 (even) stays at pos 0 (even), BUT its destination is 1 (odd)!!
    #     WHOA!! GOOD CATCH!! Let's check parity!
    #     In a 2-step mod-2 split:
    #       - Step 1 (m2, f0): MUST flip parity of ALL live items when k is odd!
    #       - If m2 is at the END of forward (= START of reverse), then BEFORE m2 live items are at {k..10},
    #         so at k=1 live items are at {1..10} (10 items -> 0 is None -> leaving 0 unmatched pairs (1,2)..(9,10)!!)!
    #       - If m2 is at the START of forward (= END of reverse), then at k=1 live items are at {0..9} (10 is None -> 10 MUST be unmatched in a pure mod-2 split!).
    #     WAIT A SECOND!! WHAT IF WE DO **NOT** USE A PURE MOD-2 SPLIT (e.g., 16-17 swaps with (9,10) AT THE END OF REVERSE SHIFT!!)?!
    #     YES!! If we don't restrict to a pure mod-2 split, (9,10) CAN sit at the end of reverse shift —
    #     OR if (9,10) has control `f0` at the end of reverse shift, item 0 only needs 1 even-odd swap earlier!
    rt = list(m2) + [(2 * a, 2 * b, m) for a, b, m in s6] + [(2 * a + 1, 2 * b + 1, m) for a, b, m in s5]
    if flip:
        rt = [(10 - b, 10 - a, m) for a, b, m in reversed(rt)]
    for k in range(10):
        st = list(range(11 - k)) + [None] * k
        for a, b, m in rt:
            if (m >> k) & 1: st[a], st[b] = st[b], st[a]
        assert st == [None] * k + list(range(11 - k)), f"failed at k={k}"
    return rt

def sym_diffs_lane(rt):
    sw_sym = [[0] * 10 for _ in range(len(rt))]
    for k in range(10):
        st = [0] * k + [1 << i for i in range(11 - k)]
        for i in range(len(rt) - 1, -1, -1):
            a, b, m = rt[i]
            if (m >> k) & 1:
                sw_sym[i][k] = st[a] ^ st[b]
                st[a], st[b] = st[b], st[a]
    x_sym = [[(1 << p) if p < 11 - k else 0 for k in range(10)] for p in range(11)]
    return x_sym, sw_sym

def cascade_closure_sym(rt_e, rt_o, b10_list):
    ex, es = sym_diffs_lane(rt_e)
    ox, os_ = sym_diffs_lane(rt_o)
    active = 0
    for k in range(10):
        for b in range(22):
            if (b // 2) < 11 - k:
                active |= (1 << (22 * k + b))
    def encode_lane(sym_list, lane):
        out = []
        for col in sym_list:
            v = 0
            for k in range(10):
                for p in range(11):
                    if (col[k] >> p) & 1:
                        v |= (1 << (22 * k + 2 * p + lane))
            out.append(v & active)
        return out
    X_enc = encode_lane(ex, 0) + encode_lane(ox, 1)
    SW_enc = encode_lane(es, 0) + encode_lane(os_, 1)
    def mul_p(p10, vec220):
        res = 0
        for k in range(10):
            if (p10 >> k) & 1:
                res |= (vec220 & (0x3FFFFF << (22 * k)))
        return res & active

    S_vecs = []; S_piv = {}; target_piv = {}
    def add_target(v):
        while v:
            p = v.bit_length() - 1
            if p not in target_piv: target_piv[p] = v; return
            v ^= target_piv[p]
    for w in X_enc:
        for p10 in b10_list:
            add_target(mul_p(p10, w))

    for _ in range(10):
        rems = []
        for w in SW_enc:
            v = w
            for p in sorted(target_piv.keys(), reverse=True):
                if (v >> p) & 1: v ^= target_piv[p]
            rems.append(v)
        piv = {}; new_masks = []
        for i, r in enumerate(rems):
            x = r; mm = 1 << i
            while x:
                p = x.bit_length() - 1
                if p not in piv: piv[p] = (x, mm); break
                a, b = piv[p]; x ^= a; mm ^= b
            else:
                new_masks.append(mm)
        added = 0
        for mm in new_masks:
            v = 0
            for i in range(len(SW_enc)):
                if (mm >> i) & 1: v ^= SW_enc[i]
            t = v
            while t:
                p = t.bit_length() - 1
                if p not in S_piv:
                    S_piv[p] = t; S_vecs.append((v, mm))
                    for p10 in b10_list: add_target(mul_p(p10, v))
                    added += 1; break
                t ^= S_piv[p]
        if added == 0: break
    return S_vecs

def solve_general_17(U_basis, force_top_swaps, D=4, max_sw=17, max_sols=6, max_conf=200000):
    """Synthesize a GENERAL (non-mod-2-restricted!) 17-swap L=11 K=9 shift network in span(U_basis)
    with FORCED top-anchored switches at stage 0 (= LAST stage of reverse shift!!) so that
    P2, P3, P4, P5, P6 witnesses are directly recorded!!"""
    L = 11
    _, duals = dual_checks(U_basis)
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

    # Force specific top-anchored switches (s, a, b, exact_mask_or_None)!!
    for s_req, a_req, b_req, m_req in force_top_swaps:
        p_req = pid[(min(a_req, b_req), max(a_req, b_req))]
        clauses.append([y[s_req][p_req]])
        if m_req is not None:
            for k in range(1, 10):
                clauses.append([act[k][s_req][p_req] if ((m_req >> k) & 1) else -act[k][s_req][p_req]])

    for k in range(1, 10):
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
            blk = [-y[s][p] for s in range(D) for p in range(P) if y[s][p] in mod]
            slv.add_clause(blk)
    return sols

def main():
    t0 = time.time()
    # Quick exact test: can a 17-swap U7 (or U5/U6!) network have (9, 10) with control f0 at s=0 (= END of reverse shift!)
    # AND/OR (8, 10) with f1, (6, 10) with f2?!
    # Wait: remember at s=0 (= start of forward shift, end of reverse shift!):
    #   If a switch is (9, 10) at s=0, then at k=1: pos 9 has x_9 and pos 10 has None -> swaps x_9 to pos 10!
    #   Wait: in REVERSE shift, s=0 runs LAST, so right BEFORE s=0 runs, pos 10 has x_9 and pos 9 has 0!
    #   Wait: check if s=0=(9,10) with f0 is SAT at D=4, max_sw=17 (or even 16?!)!!
    U7 = [one_10, f0, f1, f2, f3, f0 & f1, f0 & f2, f1 & f2]
    U5 = [one_10, f0, f1, f2, f3, f1 & f2]
    U6_b = [one_10, f0, f1, f2, f3, f1 & f2, f0 & f2]

    tests = [
        ("U7 + (9,10)@s0=f0 [17sw]", U7, [(0, 9, 10, f0)], 4, 17),
        ("U7 + (9,10)@s0=f0 + (7,8)@s0=f0 [17sw]", U7, [(0, 9, 10, f0), (0, 7, 8, f0)], 4, 17),
        ("U7 + (9,10)@s0=any + (8,10)@s1=any [17sw]", U7, [(0, 9, 10, None), (1, 8, 10, None)], 4, 17),
        ("U7 + (9,10)@s0=f0 + (8,10)@s1=f1 [17sw]", U7, [(0, 9, 10, f0), (1, 8, 10, f1)], 4, 17),
        ("U7 + (9,10)@s0=f0 + (6,10)@s1=f2 [17sw]", U7, [(0, 9, 10, f0), (1, 6, 10, f2)], 4, 17),
        ("U7 + (9,10)@s0=f0 + (8,10)@s1=f1 + (6,10)@s2=f2 [17sw]", U7, [(0, 9, 10, f0), (1, 8, 10, f1), (2, 6, 10, f2)], 4, 17),
        ("U5 + (9,10)@s0=f0 [17sw]", U5, [(0, 9, 10, f0)], 4, 17),
        ("U6_b + (9,10)@s0=f0 [17sw]", U6_b, [(0, 9, 10, f0)], 4, 17),
    ]
    for label, U, forced, D, msw in tests:
        ts = time.time()
        sols = solve_general_17(U, forced, D=D, max_sw=msw, max_sols=2, max_conf=80000)
        print(f"  [{label:56s}]: {len(sols)} sols ({time.time()-ts:.2f}s)", flush=True)
        if sols:
            rt = sols[0]
            # Verify!
            for k in range(10):
                st = list(range(11 - k)) + [None] * k
                for a, b, m in rt:
                    if (m >> k) & 1: st[a], st[b] = st[b], st[a]
                assert st == [None] * k + list(range(11 - k))
            # Check which P_{c+1} have deg2 witnesses on (rt, rt)!!
            _, sw_sym = sym_diffs_lane(rt)
            print(f"      len={len(rt)}, sw0..2={[(a,b,f'{m:010b}') for a,b,m in rt[:4]]}")
            for i in range(len(rt)):
                # Check if sw_sym[i] is nonzero on ONLY ONE k (pure witness!!):
                nz = [(k, bin(sw_sym[i][k])) for k in range(10) if sw_sym[i][k]]
                if len(nz) <= 2:
                    print(f"      SPARSE sw[{i}] ({rt[i][0]},{rt[i][1]}): {nz}")

    print(f"\nTotal elapsed: {time.time()-t0:.2f}s")

if __name__ == "__main__":
    main()
