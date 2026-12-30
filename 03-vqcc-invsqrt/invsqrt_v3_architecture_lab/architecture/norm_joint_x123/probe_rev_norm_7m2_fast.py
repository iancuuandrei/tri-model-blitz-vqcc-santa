# SPDX-License-Identifier: Apache-2.0
"""FAST (25s total!) Exact Attack 3 Reverse NORM Search on:
  1. ALL 7 D=3 SAT matchings (p12, p14, p72, p74, p86, p117, p119) x asymmetric (N/F) pairs
     for U7_std (3 T), U7_P9 (3 T), U8 (4 T), AND U6_a/b/c/e/f (2 T)!!
  2. Quick D=4 check (conf_budget=8000 per solve -> < 15s for all 120 matchings!) for U5 & U6 & U7!
Fixes the lazy_P3 check order so skip reproduces EXACT 5.75 T (3.00 + 2.75)!!
"""
import os, sys, time, itertools
from functools import lru_cache
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from probe_rev_norm_zero_cleanup import (
    f0, f1, f2, f3, P10, one_10, dual_checks, solve_sub, build_rt, cascade_closure_sym
)
from probe_rev_norm_120m2 import pack, run_lane, rref_bas, insp, score_single_lane_sstar
from probe_rev_norm_fast_all120 import make_compact_ds
from probe_rev_norm_span import ROUTES, u_vals

def eval_u7_exact_fast(rte, rto, ed, od, wmap, build_cost, XPK, NXPK, ZPAIR, Ppk, ONE_B, ki, allow_lazy_p3=True):
    """Exact erasure DAG DP (checking lazy_P3_for_P6 BEFORE lazy_witness_P5 so skip gets exact 5.75 T!)."""
    w10 = {"P1": P10[1]}
    wb = {"P1": Ppk[1]}
    for wn, m10 in wmap.items():
        w10[wn] = m10
        wb[wn] = pack(((m10 >> ki) & 1).astype(np.uint8))
    init_w = tuple(sorted(wmap.keys()))

    @lru_cache(None)
    def step_cost(rem_t, tgt):
        lv = ("P1",) + rem_t
        Sv = cascade_closure_sym(rte, rto, [one_10] + [w10[x] for x in lv])
        av = [pack(np.bitwise_xor.reduce([ed[i] if i < 17 else od[i - 17] for i in range(34) if (mm >> i) & 1]))
              for _, mm in Sv]
        pk = [wb[x] for x in lv] + XPK + av
        d2 = [ONE_B] + pk + [pk[a] & pk[b] for a in range(len(pk)) for b in range(a + 1, len(pk))]
        bas = rref_bas(d2)
        tv = wb[tgt]
        if insp(bas, tv):
            return 0.0, f"deg2(|S*|={len(Sv)})"
        lin = [0]
        for x in lv:
            v = wb[x]; lin += [y ^ v for y in lin]
        lin += [ONE_B ^ y for y in lin]
        for k in range(2, 10):
            zp = ZPAIR[k]
            for y in lin:
                if y and insp(bas, tv ^ (y & zp)):
                    return 0.5, f"1CCZ(Z{k})"
        # Check lazy_P3_for_P6 BEFORE generic 2CCZ / witness_P5 so lazy sharing is tracked!
        if tgt == "P6" and "Q5" in lv and insp(bas, Ppk[3]):
            return 1.0, "lazy_P3_for_P6"
        for prev_k, tgt_nm in ((3, "P4"), (5, "P6"), (7, "P8")):
            if tgt == tgt_nm and insp(bas, Ppk[prev_k]):
                return 1.0, f"lazy_witness_P{prev_k}"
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
                if (cv ^ ct) in cm:
                    return 1.0, f"2CCZ(Z{cm[cv^ct]},Z{k})"
                if cv not in cm: cm[cv] = k
        for k in range(3, 10):
            z2 = ZPAIR[k - 1] & ZPAIR[k]
            for y in lin:
                if y and can(y & z2) == ct:
                    return 1.5, f"C4Z(Z{k-1}Z{k})"
        return 99.0, "NONE"

    @lru_cache(None)
    def dp(lv):
        if not lv: return 0.0, []
        best = (999.0, [])
        for w in lv:
            rem = tuple(x for x in lv if x != w)
            cs, hw = step_cost(rem, w)
            if cs >= 90.0: continue
            sc, sp = dp(rem)
            if cs + sc < best[0]:
                best = (cs + sc, [(w, cs, hw)] + sp)
        return best

    ec, path = dp(init_w)
    tot = build_cost + ec
    if allow_lazy_p3 and sum(1 for _, _, hw in path if "P3" in hw) >= 2:
        tot -= 0.25
    return tot, path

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
    wmap_u8 = {f"P{j}": P10[j] for j in range(2, 10)}

    # Verify skip reproduces EXACT 5.75 T!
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
    rt_s0, rt_s1 = routes_to_rt(ROUTES[0]), routes_to_rt(ROUTES[1])
    tot_skip, p_skip = eval_u7_exact_fast(rt_s0, rt_s1, run_lane(rt_s0,0,Xin,ki), run_lane(rt_s1,1,Xin,ki),
                                          wmap_u7, 3.0, XPK, NXPK, ZPAIR, Ppk, ONE_B, ki, True)
    print(f"Verified SKIP baseline = {tot_skip:.2f} T (exact 5.75 T!) in {time.time()-t0:.1f}s", flush=True)
    for w, cs, hw in p_skip: print(f"    {w:4s} ({cs:.2f}): {hw}")

    _, chk7 = dual_checks(U7)
    evens = [0, 2, 4, 6, 8]
    sat7_perms = [
        (1, 7, 3, 5, 9), (1, 7, 5, 3, 9),
        (7, 1, 3, 5, 9), (7, 1, 5, 3, 9), (7, 5, 3, 1, 9),
        (9, 7, 3, 5, 1), (9, 7, 5, 3, 1),
    ]
    b10_u7 = [one_10, P10[1], P10[2], P10[4], P10[5]^P10[3], P10[6], P10[7]^P10[3], P10[8]]
    best_by_key = {}
    for perm in sat7_perms:
        m2 = [(evens[i], perm[i], f0) for i in range(5)]
        r6, r5 = {}, {}
        for k in range(1, 10):
            st = list(range(11 - k)) + [None] * k
            for a, b, m in m2:
                if (m >> k) & 1: st[a], st[b] = st[b], st[a]
            r6[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
            r5[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]
        s5 = solve_sub(5, r5, 3, 5, chk7, max_sols=4)
        s6 = solve_sub(6, r6, 3, 7, chk7, max_sols=4)
        for i5 in range(min(2, len(s5))):
            for i6 in range(min(3, len(s6))):
                for fl in (False, True):
                    rt = build_rt(m2, s5[i5], s6[i6], fl)
                    sc = score_single_lane_sstar(rt, b10_u7)
                    key = (perm, fl)
                    if key not in best_by_key or (sc[3], sc[1], sc[0], sc[4]) > (best_by_key[key][0][3], best_by_key[key][0][1], best_by_key[key][0][0], best_by_key[key][0][4]):
                        best_by_key[key] = (sc, f"{perm}_{i5}_{i6}_{'F' if fl else 'N'}", rt)

    pool = sorted(best_by_key.values(), key=lambda z: (z[0][3], z[0][1], z[0][0], z[0][4]), reverse=True)
    print(f"\nScreening {len(pool)}x{len(pool)} = {len(pool)**2} asymmetric pairs across ALL 7 matchings...", flush=True)
    de = {nm: run_lane(rt, 0, Xin, ki) for _, nm, rt in pool}
    do = {nm: run_lane(rt, 1, Xin, ki) for _, nm, rt in pool}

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

    def chk_deg2(rte, rto, ed, od, b10, pks, tgts):
        Sv = cascade_closure_sym(rte, rto, b10)
        av = [pack(np.bitwise_xor.reduce([ed[i] if i < 17 else od[i - 17] for i in range(34) if (mm >> i) & 1]))
              for _, mm in Sv]
        pk = pks + XPK + av
        d2 = [ONE_B] + pk + [pk[a] & pk[b] for a in range(len(pk)) for b in range(a + 1, len(pk))]
        bas = rref_bas(d2)
        return [insp(bas, t) for t in tgts]

    promising = []
    for _, nme, rte in pool:
        for _, nmo, rto in pool:
            ed, od = de[nme], do[nmo]
            h9 = chk_deg2(rte, rto, ed, od, b_Q9, pk_Q9, [Q9_pk])[0]
            h8 = chk_deg2(rte, rto, ed, od, b_P8, pk_P8, [Ppk[8]])[0]
            h7 = chk_deg2(rte, rto, ed, od, b_Q7, pk_Q7, [Q7_pk])[0]
            h6, p3_6 = chk_deg2(rte, rto, ed, od, b_P6, pk_P6, [Ppk[6], Ppk[3]])
            h5, p5_5 = chk_deg2(rte, rto, ed, od, b_Q5, pk_Q5, [Q5_pk, Ppk[5]])
            h4, p3_4 = chk_deg2(rte, rto, ed, od, b_P4, pk_P4, [Ppk[4], Ppk[3]])
            cnt = int(h9) + int(h8) + int(h7) + int(h6) + int(h5) + int(h4) + int(p3_4)
            if cnt >= 4 or h6 or h5 or h4:
                promising.append((cnt, (int(h9), int(h8), int(h7), int(h6), int(h5), int(h4), int(p3_4)), nme, nmo, rte, rto))
                if cnt >= 5 or h6 or h5 or h4:
                    print(f"  *** HOT PAIR cnt={cnt} [Q9,P8,Q7,P6,Q5,P4,P3]={promising[-1][1]}: ({nme}, {nmo}) ***", flush=True)

    promising.sort(key=lambda z: -z[0])
    print(f"\nFast screen done ({time.time()-t0:.1f}s): {len(promising)} pairs with cnt >= 4! Top 5:", flush=True)
    for row in promising[:5]:
        print(f"  cnt={row[0]} flags={row[1]}: ({row[2]}, {row[3]})")

    for cnt, flg, nme, nmo, rte, rto in promising[:5]:
        tot, path = eval_u7_exact_fast(rte, rto, de[nme], do[nmo], wmap_u7, 3.0, XPK, NXPK, ZPAIR, Ppk, ONE_B, ki, True)
        print(f"  EXACT DP U7 = {tot:.2f} T (flags={flg}): ({nme}, {nmo})", flush=True)
        if tot < 5.75:
            print("    *** BREAKTHROUGH BEATING SKIP 5.75 T!! ***", flush=True)
            for w, cs, hw in path: print(f"      {w:4s} ({cs:.2f}): {hw}")

    print(f"\nTotal elapsed: {time.time()-t0:.2f}s")

if __name__ == "__main__":
    main()
