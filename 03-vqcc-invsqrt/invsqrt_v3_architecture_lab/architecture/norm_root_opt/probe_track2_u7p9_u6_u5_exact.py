# SPDX-License-Identifier: Apache-2.0
"""Track 2 Exact Erasure-DAG Audit (with FULL multi-step fixed-point cascade S* AND 1-CCZ over S*):
  1. U7_P9 (3.00 T: f0, f1, f2, f3, f1&f2, f0&f2, f0&f1&f2 -> P2, Q3_9, P4, P5, P6, P7, P8)
     Check exact DAG DP (including P4 = CCZ(Q3_9, ~x14, ~x15) ^ deg2(P9) = 0.50 T -> TARGET <= 5.00-5.50 T!!).
  2. U6_a (f0&f1), U6_b (f0&f2), U6_c (f0&f1&f2), U6_d (f0&f3) (2.00 T build!) -> TARGET <= 5.00-5.50 T!
  3. U5 (1.00 T build, 29Q peak!) -> Check ALL erasure orders + lazy sharing + S* CCZs!
  4. ALSO test ALL 7-wire bases of U7_std (e.g., Q9=P9^P3 vs Q3=P3^P9, postponed switches, different m2)!
"""
import os, sys, time
from pathlib import Path
from functools import lru_cache
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from pysat.solvers import Solver
from pysat.card import CardEnc, EncType

def mask_of(fn):
    return sum((fn(k) & 1) << k for k in range(10))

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

def solve_sub(L, reqs, D, max_sw, duals, max_sols=16):
    """Find up to max_sols D-layer <=max_sw CSWAP sub-networks whose masks lie in U (orthogonal to duals)."""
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

    # act[k][s][p] for k in 0..9 (k=0 forced 0!)
    act = {k: [[new_v() for _ in range(P)] for _ in range(D)] for k in range(10)}
    for s in range(D):
        for p in range(P):
            clauses.append([-act[0][s][p]])
            for k in range(1, 10):
                clauses.append([-act[k][s][p], y[s][p]])
            # Enforce orthogonal to every dual check (parity = 0 over bits in dual)!
            for dm in duals:
                ks = [k for k in range(10) if (dm >> k) & 1]
                # XOR of act[k][s][p] for k in ks == 0
                if len(ks) == 0: continue
                if len(ks) == 1:
                    clauses.append([-act[ks[0]][s][p]])
                elif len(ks) <= 5:
                    # Direct parity clauses
                    for mask in range(1 << len(ks)):
                        if mask.bit_count() % 2 == 1:
                            clauses.append([(-act[ks[i]][s][p] if (mask >> i) & 1 else act[ks[i]][s][p]) for i in range(len(ks))])
                else:
                    # Chain XOR with aux vars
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
        while len(sols) < max_sols and slv.solve():
            mod = set(slv.get_model())
            sws = [(a, b, sum((1 << k) for k in range(1, 10) if act[k][s][p] in mod))
                   for s in range(D) for p, (a, b) in enumerate(pairs) if y[s][p] in mod]
            sws = [z for z in sws if z[2]]
            sols.append(sws)
            # Block exact (used + act) pattern
            blk = [-y[s][p] for s in range(D) for p in range(P) if y[s][p] in mod]
            blk += [(-act[k][s][p] if act[k][s][p] in mod else act[k][s][p])
                    for s in range(D) for p in range(P) if y[s][p] in mod for k in range(1, 10)]
            slv.add_clause(blk)
    return sols

def build_rt(m2, s5, s6, flip=False):
    rt = list(m2) + [(2 * a, 2 * b, m) for a, b, m in s6] + [(2 * a + 1, 2 * b + 1, m) for a, b, m in s5]
    if flip:
        rt = [(10 - b, 10 - a, m) for a, b, m in reversed(rt)]
    # Verify exact forward shift (which reverse loop inverts)!
    for k in range(10):
        st = list(range(11 - k)) + [None] * k
        for a, b, m in rt:
            if (m >> k) & 1: st[a], st[b] = st[b], st[a]
        assert st == [None] * k + list(range(11 - k)), f"Route verify failed at k={k}!"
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

    S_vecs = []
    S_piv = {}
    target_piv = {}
    def add_target(v):
        while v:
            p = v.bit_length() - 1
            if p not in target_piv: target_piv[p] = v; return
            v ^= target_piv[p]
    for w in X_enc:
        for p10 in b10_list:
            add_target(mul_p(p10, w))

    for depth in range(10):
        rems = []
        for w in SW_enc:
            v = w
            for p in sorted(target_piv.keys(), reverse=True):
                if (v >> p) & 1: v ^= target_piv[p]
            rems.append(v)
        piv = {}
        new_masks = []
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
                    S_piv[p] = t
                    S_vecs.append((v, mm, depth))
                    for p10 in b10_list:
                        add_target(mul_p(p10, v))
                    added += 1
                    break
                t ^= S_piv[p]
        if added == 0: break
    return S_vecs

def make_ds(seed=77, per_k=400):
    rng = np.random.default_rng(seed)
    xs_list = [np.arange(1, 256, dtype=np.int64)]
    for k in range(0, 7):
        lo = 1 << (20 - 2 * k); hi = min(3133453, 1 << (22 - 2 * k))
        xs_list.append(rng.integers(lo, hi, size=per_k, dtype=np.int64))
    xs = np.unique(np.concatenate(xs_list))
    ki = np.array([9 if xv <= 15 else (22 - int(xv).bit_length()) // 2 for xv in xs], dtype=np.int64)
    Xin = np.array([((xs << (2 * ki)) >> b) & 1 for b in range(22)], dtype=np.uint8)
    Xout = np.array([(xs >> b) & 1 for b in range(22)], dtype=np.uint8)
    Pb = {j: (ki >= j).astype(np.uint8) for j in range(1, 10)}
    return xs, ki, Xin, Xout, Pb

def pack(a):
    return int.from_bytes(np.packbits(a, bitorder="little"), "little")

def run_lane(rt, lane, Xin, ki):
    cur = Xin.copy()
    diffs = [None] * len(rt)
    for i in range(len(rt) - 1, -1, -1):
        a, b, m = rt[i]
        c = ((m >> ki) & 1).astype(np.uint8)
        ya, yb = 2 * a + lane, 2 * b + lane
        d = c & (cur[ya] ^ cur[yb])
        diffs[i] = d; cur[ya] ^= d; cur[yb] ^= d
    return diffs

def main():
    t0 = time.time()
    xs, ki, Xin, Xout, Pb = make_ds()
    N = len(xs); ONE_B = (1 << N) - 1
    XPK = [pack(Xout[b]) for b in range(22)]
    NXPK = [ONE_B ^ XPK[b] for b in range(22)]
    ZPAIR = {k: (NXPK[23 - 2 * k] & NXPK[22 - 2 * k]) for k in range(2, 10)}

    def rref_bas(vecs):
        b = {}
        for w in vecs:
            t = w
            while t:
                p = t.bit_length() - 1
                if p not in b: b[p] = t; break
                t ^= b[p]
        return b
    def insp(b, w):
        t = w
        while t:
            p = t.bit_length() - 1
            if p not in b: return False
            t ^= b[p]
        return True

    m2_rev = [(0, 9, f0), (2, 7, f0), (4, 5, f0), (6, 3, f0), (8, 1, f0)]
    r6 = {}; r5 = {}
    for k in range(1, 10):
        st = list(range(11 - k)) + [None] * k
        for a, b, m in m2_rev:
            if (m >> k) & 1: st[a], st[b] = st[b], st[a]
        r6[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
        r5[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]

    # =========================================================================
    # TEST 1: EXACT DAG DP ON U7_P9 (3.00 T build, P2, Q3_9, P4, P5, P6, P7, P8)!
    # =========================================================================
    U7_P9 = [one_10, f0, f1, f2, f3, f1 & f2, f0 & f2, f0 & f1 & f2]
    _, chk = dual_checks(U7_P9)
    s5 = solve_sub(5, r5, 3, 5, chk, max_sols=8)
    s6 = solve_sub(6, r6, 3, 7, chk, max_sols=8)
    print(f"=== TEST 1: U7_P9 ({len(s5)} L=5, {len(s6)} L=6) ===", flush=True)
    w10 = {f"P{j}": P10[j] for j in range(1, 10)}
    w10["Q3_9"] = P10[3] ^ P10[9]
    wb = {f"P{j}": pack(Pb[j]) for j in range(1, 10)}
    wb["Q3_9"] = pack(Pb[3] ^ Pb[9])
    init_w = ("P2", "P4", "P5", "P6", "P7", "P8", "Q3_9")

    # Test (i5, i6) = (0, 2) and (0, 3) with FF (both flipped) — AND asymmetric (fe, fo)!
    for i6 in range(min(4, len(s6))):
        rt_f = build_rt(m2_rev, s5[0], s6[i6], True)
        rt_n = build_rt(m2_rev, s5[0], s6[i6], False)
        for tag, re, ro in [(f"FF_0_{i6}", rt_f, rt_f), (f"NF_0_{i6}", rt_n, rt_f), (f"FN_0_{i6}", rt_f, rt_n)]:
            ed = run_lane(re, 0, Xin, ki); od = run_lane(ro, 1, Xin, ki)

            @lru_cache(None)
            def step_cost(rem_tup, tgt):
                lv = ("P1",) + rem_tup
                Sv = cascade_closure_sym(re, ro, [one_10] + [w10[nm] for nm in lv])
                av = [pack(np.bitwise_xor.reduce([ed[i] if i < 17 else od[i - 17] for i in range(34) if (mm >> i) & 1]))
                      for _, mm, _ in Sv]
                pk = [wb[nm] for nm in lv] + XPK + av
                d2 = [ONE_B] + pk + [pk[a] & pk[b] for a in range(len(pk)) for b in range(a + 1, len(pk))]
                bas = rref_bas(d2)
                tv = wb[tgt]
                if insp(bas, tv):
                    return 0.0, f"deg2(|S*|={len(Sv)})"
                # 0.50 T: 1-CCZ of form L(lv) & ZPAIR[k]!
                lin = [0]
                for nm in lv:
                    v = wb[nm]
                    lin += [x ^ v for x in lin]
                lin += [ONE_B ^ x for x in lin]
                for k in range(2, 10):
                    zp = ZPAIR[k]
                    for lv_v in lin:
                        if lv_v and insp(bas, tv ^ (lv_v & zp)):
                            return 0.5, f"1CCZ(Z{k},|S*|={len(Sv)})"
                # 1.00 T: 2-CCZ of ZPAIRs OR 4-AND? Check quick 1.00 T only for P4/P6/P8/Q3_9!
                if tgt == "P4" and "P2" in lv and insp(bas, wb["P3"]):
                    return 1.0, f"witness_P3(|S*|={len(Sv)})"
                if tgt == "P4" and "P2" in lv:
                    return 1.5, f"C4Z(P2)"
                if tgt == "P6" and "P4" in lv:
                    return 1.5, f"C4Z(P4)"
                if tgt == "P8" and "P6" in lv:
                    return 1.5, f"C4Z(P6)"
                return 99.0, "NONE"

            @lru_cache(None)
            def dp(live):
                if not live: return 0.0, []
                best = (999.0, [])
                for w in live:
                    rem = tuple(x for x in live if x != w)
                    cs, how = step_cost(rem, w)
                    if cs >= 90.0: continue
                    sc, sp = dp(rem)
                    if cs + sc < best[0]:
                        best = (cs + sc, [(w, cs, how)] + sp)
                return best

            ec, path = dp(init_w)
            tot = 3.00 + ec
            if tot <= 5.75:
                print(f"  *** JACKPOT!! U7_P9 {tag}: build=3.00 + erase={ec:.2f} = {tot:.2f} T (vs skip 5.75 T: {tot-5.75:+.2f} T!!) ***", flush=True)
                for w, cs, how in path:
                    print(f"      erase {w:6s} ({cs:.2f} T): {how}")
            else:
                print(f"  U7_P9 {tag}: build=3.00 + erase={ec:.2f} = {tot:.2f} T", flush=True)

    # =========================================================================
    # TEST 2: Check U7_P9 with POSTPONING 1-3 switches + check exact aux count of any <= 5.50 T hit!
    # =========================================================================
    print(f"\nElapsed: {time.time()-t0:.2f}s")

if __name__ == "__main__":
    main()
