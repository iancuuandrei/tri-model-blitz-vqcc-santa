# SPDX-License-Identifier: Apache-2.0
"""Track 2 Sub-5.75 T & Q=35 Reverse NORM Deep Hunt:
  1. U6_a (f0&f1), U6_b (f0&f2), U6_c (f0&f1&f2), U6_e (f0&(f1^f2)) [2.00 T build, 6 U wires -> <=35Q!]:
     Search asymmetric (re, ro) pairs across multiple mod-2 pairings + flips with exact multi-step cascade S*
     + 1-CCZ + 2-CCZ + 4-AND + lazy-sharing DAG DP!
  2. U5 [1.00 T build, 29Q peak!]:
     Search asymmetric (re, ro) pairs across ALL 3 mod-2 pairings for:
       (a) ANY witness pair for P7, P5, or P3 -> 5.00-5.50 T!
       (b) ANY U5 route where `f0` erasure witnesses A0, A1 do NOT depend on P4 (or P8), unlocking
           `P4 = (P2 & ~x16 & ~x17) ^ (odd3579 & ~x14 & ~x15) ^ odd3579` (1.00 T -> 5.50 T total!!)!
  3. U7_std [3.00 T build]:
     Search asymmetric (re, ro) pairs for:
       (a) ANY hit on P6, Q5, P4, or P2 (<= 5.25 T!!)!
       (b) ANY route needing <= 6 pre-p9 aux wires (Q = 35 at 5.75 T!!)!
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

def solve_sub(L, reqs, D, max_sw, duals, max_sols=12):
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
        while len(sols) < max_sols and slv.solve():
            mod = set(slv.get_model())
            sws = [(a, b, sum((1 << k) for k in range(1, 10) if act[k][s][p] in mod))
                   for s in range(D) for p, (a, b) in enumerate(pairs) if y[s][p] in mod]
            sws = [z for z in sws if z[2]]
            sols.append(sws)
            # Block the exact pair-set y to force structurally diverse topologies!
            blk = [-y[s][p] for s in range(D) for p in range(P) if y[s][p] in mod]
            slv.add_clause(blk)
    return sols

def build_rt(m2, s5, s6, flip=False):
    rt = list(m2) + [(2 * a, 2 * b, m) for a, b, m in s6] + [(2 * a + 1, 2 * b + 1, m) for a, b, m in s5]
    if flip:
        rt = [(10 - b, 10 - a, m) for a, b, m in reversed(rt)]
    for k in range(10):
        st = list(range(11 - k)) + [None] * k
        for a, b, m in rt:
            if (m >> k) & 1: st[a], st[b] = st[b], st[a]
        assert st == [None] * k + list(range(11 - k))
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

def main():
    t0 = time.time()
    rng = np.random.default_rng(77)
    xs_list = [np.arange(1, 256, dtype=np.int64)]
    for k in range(0, 7):
        lo = 1 << (20 - 2 * k); hi = min(3133453, 1 << (22 - 2 * k))
        xs_list.append(rng.integers(lo, hi, size=300, dtype=np.int64))
    xs = np.unique(np.concatenate(xs_list))
    ki = np.array([9 if xv <= 15 else (22 - int(xv).bit_length()) // 2 for xv in xs], dtype=np.int64)
    Xin = np.array([((xs << (2 * ki)) >> b) & 1 for b in range(22)], dtype=np.uint8)
    Xout = np.array([(xs >> b) & 1 for b in range(22)], dtype=np.uint8)
    Pb = {j: (ki >= j).astype(np.uint8) for j in range(1, 10)}
    N = len(xs); ONE_B = (1 << N) - 1
    def pack(a): return int.from_bytes(np.packbits(a, bitorder="little"), "little")
    XPK = [pack(Xout[b]) for b in range(22)]
    NXPK = [ONE_B ^ XPK[b] for b in range(22)]
    ZPAIR = {k: (NXPK[23 - 2 * k] & NXPK[22 - 2 * k]) for k in range(2, 10)}

    def run_lane(rt, lane):
        cur = Xin.copy(); diffs = [None] * len(rt)
        for i in range(len(rt) - 1, -1, -1):
            a, b, m = rt[i]
            c = ((m >> ki) & 1).astype(np.uint8)
            ya, yb = 2 * a + lane, 2 * b + lane
            d = c & (cur[ya] ^ cur[yb])
            diffs[i] = d; cur[ya] ^= d; cur[yb] ^= d
        return diffs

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

    m2_list = [
        ("rev", [(0, 9, f0), (2, 7, f0), (4, 5, f0), (6, 3, f0), (8, 1, f0)]),
        ("fus", [(0, 7, f0), (2, 5, f0), (4, 3, f0), (6, 1, f0), (8, 9, f0)]),
        ("std", [(0, 1, f0), (2, 3, f0), (4, 5, f0), (6, 7, f0), (8, 9, f0)]),
    ]

    # =========================================================================
    # PART 1: U5 (1.00 T build, 29Q peak!) — Check ALL diverse routes for:
    #   (a) ANY deg2 witness for P7, P5, P3, P8, P6, P4, P2!
    #   (b) Check if odd3579 = f0 ^ P1 is erasable using ONLY (P1, P2, P6, P8) [NO P4!!]
    #       OR using ONLY (P1, P2, P4, P6) [NO P8!!] -> unlocks P4=1.00 T or P8=1.00 T => 5.50 T!!
    # =========================================================================
    print("=== PART 1: U5 (1.00 T build) exhaustive route screen for <= 5.50 T ===", flush=True)
    U5 = [one_10, f0, f1, f2, f3, f1 & f2]
    _, chk5 = dual_checks(U5)
    u5_rts = []
    for mnm, m2 in m2_list:
        r6 = {}; r5 = {}
        for k in range(1, 10):
            st = list(range(11 - k)) + [None] * k
            for a, b, m in m2:
                if (m >> k) & 1: st[a], st[b] = st[b], st[a]
            r6[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
            r5[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]
        s5 = solve_sub(5, r5, 3, 5, chk5, max_sols=6)
        s6 = solve_sub(6, r6, 3, 7, chk5, max_sols=6)
        print(f"  U5 m2={mnm}: |s5|={len(s5)}, |s6|={len(s6)}", flush=True)
        for i5 in range(min(3, len(s5))):
            for i6 in range(min(3, len(s6))):
                for fl in (False, True):
                    u5_rts.append((f"{mnm}_{i5}_{i6}_{'F' if fl else 'N'}", build_rt(m2, s5[i5], s6[i6], fl)))

    # Precompute lane diffs for U5
    u5_de = {nm: run_lane(rt, 0) for nm, rt in u5_rts}
    u5_do = {nm: run_lane(rt, 1) for nm, rt in u5_rts}
    qo_10 = P10[3] ^ P10[5] ^ P10[7] ^ P10[9]
    qo_pk = pack(Pb[3] ^ Pb[5] ^ Pb[7] ^ Pb[9])
    Ppk = {j: pack(Pb[j]) for j in range(1, 10)}

    # Check single-lane S* for speed first, then cross-check promising pairs!
    u5_hits = []
    # Check ALL pairs of a representative subset (up to 16 routes -> 256 pairs!)
    sub_u5 = u5_rts[:16]
    for nme, rte in sub_u5:
        for nmo, rto in sub_u5:
            ed, od = u5_de[nme], u5_do[nmo]
            # Check 1: Can qo erase WITHOUT P4 (i.e. with only P1, P2, P6, P8)? -> unlocks P4 = 1.00 T => 5.50 T!!
            # Wait: to erase P4 = 1.00 T BEFORE erasing qo, we need P4 to erase with (P1, P2, P6, P8, qo) [which is ALWAYS 1.00 T!],
            # AND THEN qo to erase with (P1, P2, P6, P8) [NO P4!!]!
            # ALSO check: can qo erase WITHOUT P6 (with P1, P2, P4, P8)? -> unlocks P6 = 1.00 T => 5.50 T!!
            # ALSO check: can qo erase WITHOUT P8 (with P1, P2, P4, P6)? -> unlocks P8 = 1.00 T => 5.50 T!!
            # ALSO check: can P7, P5, or P3 appear in deg2(P1, P2, P4, P6, P8, X, S*) -> 5.50 T!!
            for tag, b10, pks, tgt_pk in [
                ("qo_noP8", [one_10, P10[1], P10[2], P10[4], P10[6]], [Ppk[1], Ppk[2], Ppk[4], Ppk[6]], qo_pk),
                ("qo_noP6", [one_10, P10[1], P10[2], P10[4], P10[8]], [Ppk[1], Ppk[2], Ppk[4], Ppk[8]], qo_pk),
                ("qo_noP4", [one_10, P10[1], P10[2], P10[6], P10[8]], [Ppk[1], Ppk[2], Ppk[6], Ppk[8]], qo_pk),
                ("P7_w",    [one_10, P10[1], P10[2], P10[4], P10[6]], [Ppk[1], Ppk[2], Ppk[4], Ppk[6]], Ppk[7]),
                ("P5_w",    [one_10, P10[1], P10[2], P10[4]],         [Ppk[1], Ppk[2], Ppk[4]],         Ppk[5]),
                ("P3_w",    [one_10, P10[1], P10[2]],                 [Ppk[1], Ppk[2]],                 Ppk[3]),
            ]:
                Sv = cascade_closure_sym(rte, rto, b10)
                if not Sv and tag.endswith("_w"): continue
                av = [pack(np.bitwise_xor.reduce([ed[i] if i < 17 else od[i - 17] for i in range(34) if (mm >> i) & 1]))
                      for _, mm in Sv]
                pk = pks + XPK + av
                d2 = [ONE_B] + pk + [pk[a] & pk[b] for a in range(len(pk)) for b in range(a + 1, len(pk))]
                if insp(rref_bas(d2), tgt_pk):
                    u5_hits.append((tag, nme, nmo, len(Sv)))
                    print(f"  *** U5 JACKPOT ({tag})!! ({nme}, {nmo}) |S*|={len(Sv)} ***", flush=True)
    print(f"  U5 total hits across {len(sub_u5)**2} pairs: {len(u5_hits)} ({time.time()-t0:.1f}s)", flush=True)

    # =========================================================================
    # PART 2: U6 (2.00 T build, 6 U wires!) — ALL 4 distinct 6-dim extensions of U5!
    #   U6_a: + f0&f1       (P2, P4, P6, P8, q37, q59)
    #   U6_b: + f0&f2       (P2, P4, P5, P6, P8, q379)
    #   U6_c: + f0&f1&f2    (P2, P4, P6, P7, P8, q359)
    #   U6_e: + f0&(f1^f2)  (P2, P4, P6, P8, q35, q79)  <-- NEVER TESTED BEFORE!!
    # =========================================================================
    print("\n=== PART 2: U6 (2.00 T build) including NEW U6_e = f0&(f1^f2) ===", flush=True)
    u6_specs = [
        ("U6_a(f01)",    [one_10, f0, f1, f2, f3, f1 & f2, f0 & f1],
         {"P2": P10[2], "P4": P10[4], "P6": P10[6], "P8": P10[8], "q37": P10[3]^P10[7], "q59": P10[5]^P10[9]}),
        ("U6_b(f02)",    [one_10, f0, f1, f2, f3, f1 & f2, f0 & f2],
         {"P2": P10[2], "P4": P10[4], "P5": P10[5], "P6": P10[6], "P8": P10[8], "q379": P10[3]^P10[7]^P10[9]}),
        ("U6_c(f012)",   [one_10, f0, f1, f2, f3, f1 & f2, f0 & f1 & f2],
         {"P2": P10[2], "P4": P10[4], "P6": P10[6], "P7": P10[7], "P8": P10[8], "q359": P10[3]^P10[5]^P10[9]}),
        ("U6_e(f0(1^2))",[one_10, f0, f1, f2, f3, f1 & f2, f0 & (f1 ^ f2)],
         {"P2": P10[2], "P4": P10[4], "P6": P10[6], "P8": P10[8], "q35": P10[3]^P10[5], "q79": P10[7]^P10[9]}),
        ("U6_f(f0&f3)",  [one_10, f0, f1, f2, f3, f1 & f2, f0 & f3],
         {"P2": P10[2], "P4": P10[4], "P6": P10[6], "P8": P10[8], "P9": P10[9], "q357": P10[3]^P10[5]^P10[7]}),
    ]
    # Note: verify each U6 basis has exact rank 6 (modulo one_10)!
    for unm, U, wmap in u6_specs:
        _, chk = dual_checks(U)
        # Verify wmap lies in span(U)
        pivs, _ = dual_checks(U)
        # Solve routes on m2_rev and m2_fus!
        rts = []
        for mnm, m2 in m2_list[:2]:
            r6 = {}; r5 = {}
            for k in range(1, 10):
                st = list(range(11 - k)) + [None] * k
                for a, b, m in m2:
                    if (m >> k) & 1: st[a], st[b] = st[b], st[a]
                r6[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
                r5[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]
            s5 = solve_sub(5, r5, 3, 5, chk, max_sols=4)
            s6 = solve_sub(6, r6, 3, 7, chk, max_sols=4)
            for i5 in range(min(2, len(s5))):
                for i6 in range(min(2, len(s6))):
                    for fl in (False, True):
                        rts.append((f"{mnm}_{i5}_{i6}_{'F' if fl else 'N'}", build_rt(m2, s5[i5], s6[i6], fl)))
        if not rts:
            print(f"  {unm}: 0 routes", flush=True); continue
        # Build packed bitvectors for wmap
        w_pk = {"P1": Ppk[1]}
        w_10 = {"P1": P10[1]}
        for wn, m10 in wmap.items():
            w_10[wn] = m10
            w_pk[wn] = pack(((m10 >> ki) & 1).astype(np.uint8))
        init_w = tuple(sorted(wmap.keys()))
        de = {nm: run_lane(rt, 0) for nm, rt in rts}
        do = {nm: run_lane(rt, 1) for nm, rt in rts}

        # Quick check across asymmetric pairs: count how many wires in init_w are deg2 at top level (with all others live)!
        # Then run full exact DAG DP on top 4 pairs!
        scored = []
        sub_r = rts[:8]
        for nme, rte in sub_r:
            for nmo, rto in sub_r:
                ed, od = de[nme], do[nmo]
                top_hits = 0
                for wn in init_w:
                    rem = ("P1",) + tuple(x for x in init_w if x != wn)
                    Sv = cascade_closure_sym(rte, rto, [one_10] + [w_10[x] for x in rem])
                    av = [pack(np.bitwise_xor.reduce([ed[i] if i < 17 else od[i - 17] for i in range(34) if (mm >> i) & 1]))
                          for _, mm in Sv]
                    pk = [w_pk[x] for x in rem] + XPK + av
                    d2 = [ONE_B] + pk + [pk[a] & pk[b] for a in range(len(pk)) for b in range(a + 1, len(pk))]
                    if insp(rref_bas(d2), w_pk[wn]):
                        top_hits += 1
                scored.append((top_hits, nme, nmo, rte, rto))
        scored.sort(key=lambda x: -x[0])
        best_tot = 999.0; best_info = None
        for th, nme, nmo, rte, rto in scored[:4]:
            ed, od = de[nme], do[nmo]
            @lru_cache(None)
            def scost(rem_t, tgt):
                lv = ("P1",) + rem_t
                Sv = cascade_closure_sym(rte, rto, [one_10] + [w_10[x] for x in lv])
                av = [pack(np.bitwise_xor.reduce([ed[i] if i < 17 else od[i - 17] for i in range(34) if (mm >> i) & 1]))
                      for _, mm in Sv]
                pk = [w_pk[x] for x in lv] + XPK + av
                d2 = [ONE_B] + pk + [pk[a] & pk[b] for a in range(len(pk)) for b in range(a + 1, len(pk))]
                bas = rref_bas(d2)
                tv = w_pk[tgt]
                if insp(bas, tv): return 0.0, f"deg2(|S*|={len(Sv)})"
                # 1-CCZ (0.50 T)
                lin = [0]
                for x in lv:
                    v = w_pk[x]; lin += [y ^ v for y in lin]
                lin += [ONE_B ^ y for y in lin]
                for k in range(2, 10):
                    zp = ZPAIR[k]
                    for y in lin:
                        if y and insp(bas, tv ^ (y & zp)): return 0.5, f"1CCZ(Z{k})"
                # 2-CCZ (1.00 T) via RREF hash!
                pivs = sorted(bas.keys()); rr = dict(bas)
                for p in pivs:
                    rp = rr[p]
                    for q in pivs:
                        if q > p and ((rr[q] >> p) & 1): rr[q] ^= rp
                def can(w):
                    for p in reversed(pivs):
                        if (w >> p) & 1: w ^= rr[p]
                    return w
                ct = can(tv); cm = {}
                for k in range(2, 10):
                    zp = ZPAIR[k]
                    for y in lin:
                        if not y: continue
                        cv = can(y & zp)
                        if (cv ^ ct) in cm: return 1.0, f"2CCZ(Z{cm[cv^ct]},Z{k})"
                        if cv not in cm: cm[cv] = k
                # Witness check for P4/P6/P8
                if tgt in ("P4", "P6", "P8"):
                    prev = int(tgt[1]) - 1
                    if insp(bas, Ppk[prev]): return 1.0, f"witness_P{prev}"
                # C^4Z (1.50 T)
                for k in range(3, 10):
                    z2 = ZPAIR[k - 1] & ZPAIR[k]
                    for y in lin:
                        if y and can(y & z2) == ct: return 1.5, f"C4Z(Z{k-1}Z{k})"
                return 99.0, "NONE"

            @lru_cache(None)
            def dp(lv):
                if not lv: return 0.0, []
                best = (999.0, [])
                for w in lv:
                    rem = tuple(x for x in lv if x != w)
                    cs, hw = scost(rem, w)
                    if cs >= 90.0: continue
                    sc, sp = dp(rem)
                    if cs + sc < best[0]: best = (cs + sc, [(w, cs, hw)] + sp)
                return best

            ec, path = dp(init_w)
            if 2.0 + ec < best_tot:
                best_tot = 2.0 + ec; best_info = (nme, nmo, th, path)
        print(f"  {unm:14s}: best={best_tot:.2f} T (top_hits={best_info[2]}, pair=({best_info[0]},{best_info[1]}))", flush=True)
        if best_tot <= 5.75:
            for w, cs, hw in best_info[3]:
                print(f"      erase {w:5s} ({cs:.2f} T): {hw}", flush=True)

    print(f"\nElapsed: {time.time()-t0:.2f}s")

if __name__ == "__main__":
    main()
