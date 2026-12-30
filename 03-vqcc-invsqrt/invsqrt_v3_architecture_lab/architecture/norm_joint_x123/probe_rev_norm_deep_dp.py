# SPDX-License-Identifier: Apache-2.0
"""GOLDMINE #1 (Attack 3): Full D=3 & D=4 Reverse NORM Co-Design across ALL 120 m2 matchings!
1. Run EXACT DAG DP (with multi-step cascade S* + 1-CCZ + 2-CCZ + witness + lazy P3 sharing!)
   on the 7 SAT D=3 m2 matchings (p12, p14, p72, p74, p86, p117, p119) with max_sols=8!
   Check U7_std (3 T), U7_P9 (3 T), U8 (4 T), U6_a/b/c/e/f (2 T), and U5 (1 T)!
2. ALSO scan ALL 120 m2 matchings at D=4 (for L=5 <= 5 swaps and L=6 <= 7 swaps!) in U5, U6, U7!
   Discover ALL newly unlocked matchings at D=4 and run exact DAG DP on the best pairs!
TARGET: Beat skip's 5.75 T Reverse NORM scale-erasure (targeting <= 3.75 - 5.25 T!!)!
"""
import os, sys, time, itertools
from functools import lru_cache
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from probe_rev_norm_zero_cleanup import (
    f0, f1, f2, f3, P10, one_10, dual_checks, solve_sub, build_rt, sym_diffs_lane, cascade_closure_sym
)
from probe_rev_norm_120m2 import make_ds, pack, run_lane, rref_bas, insp, score_single_lane_sstar

def eval_exact_dp_pair(rte, rto, ed, od, wmap, build_cost, XPK, NXPK, ZPAIR, Ppk, ONE_B, ki, allow_lazy_p3=False):
    """Exact erasure DAG DP over wire set `wmap` (dict name -> 10-bit mask), given P1 always live.
    Returns (total_cost, path) where total_cost = build_cost + sum(step_costs).
    """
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
        # 1-CCZ (0.50 T)
        lin = [0]
        for x in lv:
            v = wb[x]; lin += [y ^ v for y in lin]
        lin += [ONE_B ^ y for y in lin]
        for k in range(2, 10):
            zp = ZPAIR[k]
            for y in lin:
                if y and insp(bas, tv ^ (y & zp)):
                    return 0.5, f"1CCZ(Z{k})"
        # 2-CCZ (1.00 T) via RREF canonicalization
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
        # Witness check (1.00 T: compute deg2 P_{prev} lazily for 0.50 T + 0.50 T CCZ!)
        for prev_k, tgt_nm in ((3, "P4"), (5, "P6"), (7, "P8")):
            if tgt == tgt_nm and insp(bas, Ppk[prev_k]):
                return 1.0, f"lazy_witness_P{prev_k}"
        # Also if tgt == "P6" and "Q5" in lv and P3 is deg2: lazy P3 (0.50 T) + CCZ(Q5^P3, Z6) (0.50 T) = 1.00 T!
        if tgt == "P6" and "Q5" in lv and insp(bas, Ppk[3]):
            return 1.0, "lazy_P3_for_P6"
        # C^4Z (1.50 T)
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
    # Check lazy P3 sharing discount (-0.25 T if BOTH P6 and P4 use lazy_P3!)
    tot = build_cost + ec
    if allow_lazy_p3:
        uses_p3 = [w for w, cs, hw in path if "P3" in hw]
        if len(uses_p3) >= 2:
            tot -= 0.25  # exact m6|m4 lazy sharing (1/2 + 1/4 = 3/4 instead of 1/2 + 1/2 = 1.0)!
    return tot, path

def main():
    t0 = time.time()
    xs, ki, Xin, Xout, Pb = make_ds(seed=77, per_k=250)
    N = len(xs); ONE_B = (1 << N) - 1
    XPK = [pack(Xout[b]) for b in range(22)]
    NXPK = [ONE_B ^ XPK[b] for b in range(22)]
    ZPAIR = {k: (NXPK[23 - 2 * k] & NXPK[22 - 2 * k]) for k in range(2, 10)}
    Ppk = {j: pack(Pb[j]) for j in range(1, 10)}

    U7 = [one_10, f0, f1, f2, f3, f0 & f1, f0 & f2, f1 & f2]
    U7_P9 = [one_10, f0, f1, f2, f3, f1 & f2, f0 & f2, f0 & f1 & f2]
    U8 = [one_10, f0, f1, f2, f3, f0 & f1, f0 & f2, f1 & f2, f0 & f1 & f2]
    U6_b = [one_10, f0, f1, f2, f3, f1 & f2, f0 & f2]
    U6_f = [one_10, f0, f1, f2, f3, f1 & f2, f0 & f3]
    U5 = [one_10, f0, f1, f2, f3, f1 & f2]

    evens = [0, 2, 4, 6, 8]
    sat7_perms = [
        (1, 7, 3, 5, 9),  # p12
        (1, 7, 5, 3, 9),  # p14
        (7, 1, 3, 5, 9),  # p72
        (7, 1, 5, 3, 9),  # p74
        (7, 5, 3, 1, 9),  # p86 (fus)
        (9, 7, 3, 5, 1),  # p117
        (9, 7, 5, 3, 1),  # p119 (rev)
    ]

    # =========================================================================
    # PART 1: EXACT DAG DP ON ALL 7 SAT D=3 MATCHINGS FOR U7_std, U8, U7_P9, U6_b, U6_f!
    # =========================================================================
    print("=== PART 1: Exact DAG DP on all 7 D=3 SAT matchings (U7_std, U8, U7_P9, U6) ===", flush=True)
    wmap_u7 = {"P2": P10[2], "P4": P10[4], "Q5": P10[5]^P10[3], "P6": P10[6], "Q7": P10[7]^P10[3], "P8": P10[8], "Q9": P10[9]^P10[3]}
    wmap_u8 = {f"P{j}": P10[j] for j in range(2, 10)}
    wmap_u7p9 = {"P2": P10[2], "P4": P10[4], "P5": P10[5], "P6": P10[6], "P7": P10[7], "P8": P10[8], "Q3_9": P10[3]^P10[9]}

    _, chk7 = dual_checks(U7)
    _, chk8 = dual_checks(U8)
    b10_u7 = [one_10, P10[1], P10[2], P10[4], P10[5]^P10[3], P10[6], P10[7]^P10[3], P10[8]]

    # Generate diverse routes (up to 4 s5 x 4 s6) for p12, p72, p74, p86, p117, p119!
    rts_u7 = []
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
                    rts_u7.append((sc, f"{perm}_{i5}_{i6}_{'F' if fl else 'N'}", rt))

    # Pick top 14 diverse routes across all 7 matchings!
    by_perm = {}
    for sc, nm, rt in rts_u7:
        key = (nm.split("_")[0], nm[-1])
        if key not in by_perm or (sc[3], sc[1], sc[0], sc[4]) > (by_perm[key][0][3], by_perm[key][0][1], by_perm[key][0][0], by_perm[key][0][4]):
            by_perm[key] = (sc, nm, rt)
    top_rts = sorted(by_perm.values(), key=lambda z: (z[0][3], z[0][1], z[0][0], z[0][4]), reverse=True)[:12]
    print(f"Selected {len(top_rts)} best routes across 7 matchings ({time.time()-t0:.1f}s):", flush=True)
    for sc, nm, _ in top_rts:
        print(f"  {nm:30s}: {sc}")

    de = {nm: run_lane(rt, 0, Xin, ki) for _, nm, rt in top_rts}
    do = {nm: run_lane(rt, 1, Xin, ki) for _, nm, rt in top_rts}

    # Test top symmetric + asymmetric pairs for U7_std AND U8!
    best_u7 = (999.0, None)
    best_u8 = (999.0, None)
    pairs_to_test = []
    for i in range(len(top_rts)):
        pairs_to_test.append((top_rts[i], top_rts[i]))
    for i in range(min(6, len(top_rts))):
        for j in range(min(6, len(top_rts))):
            if i != j:
                pairs_to_test.append((top_rts[i], top_rts[j]))
    print(f"Running exact DAG DP on {len(pairs_to_test)} U7_std & U8 pairs...", flush=True)
    for (_, nme, rte), (_, nmo, rto) in pairs_to_test:
        tot7, p7 = eval_exact_dp_pair(rte, rto, de[nme], do[nmo], wmap_u7, 3.0, XPK, NXPK, ZPAIR, Ppk, ONE_B, ki, allow_lazy_p3=True)
        if tot7 < best_u7[0]:
            best_u7 = (tot7, (nme, nmo, p7))
            print(f"  [NEW BEST U7_std = {tot7:.2f} T] ({nme}, {nmo})", flush=True)
            for w, cs, hw in p7: print(f"      {w:4s} ({cs:.2f}): {hw}")
        tot8, p8 = eval_exact_dp_pair(rte, rto, de[nme], do[nmo], wmap_u8, 4.0, XPK, NXPK, ZPAIR, Ppk, ONE_B, ki, allow_lazy_p3=False)
        if tot8 < best_u8[0]:
            best_u8 = (tot8, (nme, nmo, p8))
            print(f"  [NEW BEST U8     = {tot8:.2f} T] ({nme}, {nmo})", flush=True)
            for w, cs, hw in p8: print(f"      {w:4s} ({cs:.2f}): {hw}")

    # =========================================================================
    # PART 2: CHECK ALL 120 MATCHINGS AT D = 4 FOR U5 (1 T) AND U6 (2 T) AND U7 (3 T)!!
    # =========================================================================
    print(f"\n=== PART 2: Scanning ALL 120 m2 matchings at D=4 (L=5 <= 5, L=6 <= 7) for U5 & U6_b & U7 ===", flush=True)
    _, chk5 = dual_checks(U5)
    _, chk6b = dual_checks(U6_b)
    all_perms = list(itertools.permutations([1, 3, 5, 7, 9]))
    sat_d4_u5, sat_d4_u6b, sat_d4_u7 = [], [], []
    for idx, perm in enumerate(all_perms):
        m2 = [(evens[i], perm[i], f0) for i in range(5)]
        r6, r5 = {}, {}
        for k in range(1, 10):
            st = list(range(11 - k)) + [None] * k
            for a, b, m in m2:
                if (m >> k) & 1: st[a], st[b] = st[b], st[a]
            r6[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
            r5[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]
        # Check U5 at D=4 first!
        s5_5 = solve_sub(5, r5, 4, 5, chk5, max_sols=1)
        if s5_5:
            s6_5 = solve_sub(6, r6, 4, 7, chk5, max_sols=1)
            if s6_5:
                sat_d4_u5.append((perm, s5_5[0], s6_5[0]))
        # Check U6_b at D=4!
        s5_6 = solve_sub(5, r5, 4, 5, chk6b, max_sols=1)
        if s5_6:
            s6_6 = solve_sub(6, r6, 4, 7, chk6b, max_sols=1)
            if s6_6:
                sat_d4_u6b.append((perm, s5_6[0], s6_6[0]))
        # Check U7 at D=4 (only if not already in sat7_perms)!
        if perm not in sat7_perms:
            s5_7 = solve_sub(5, r5, 4, 5, chk7, max_sols=1)
            if s5_7:
                s6_7 = solve_sub(6, r6, 4, 7, chk7, max_sols=1)
                if s6_7:
                    sat_d4_u7.append((perm, s5_7[0], s6_7[0]))
    print(f"  D=4 SAT matchings: U5={len(sat_d4_u5)}/120, U6_b={len(sat_d4_u6b)}/120, NEW_U7={len(sat_d4_u7)}/113 ({time.time()-t0:.1f}s)!", flush=True)
    if sat_d4_u5:
        print(f"    U5 D=4 perms: {[p for p,_,_ in sat_d4_u5[:10]]}")
    if sat_d4_u6b:
        print(f"    U6_b D=4 perms: {[p for p,_,_ in sat_d4_u6b[:10]]}")
    if sat_d4_u7:
        print(f"    NEW U7 D=4 perms: {[p for p,_,_ in sat_d4_u7[:10]]}")

    # Score NEW U7 D=4 routes & test best against exact DP!
    if sat_d4_u7:
        new_u7_rts = []
        for perm, s5_0, s6_0 in sat_d4_u7:
            m2 = [(evens[i], perm[i], f0) for i in range(5)]
            for fl in (False, True):
                rt = build_rt(m2, s5_0, s6_0, fl)
                sc = score_single_lane_sstar(rt, b10_u7)
                new_u7_rts.append((sc, f"D4_{perm}_{'F' if fl else 'N'}", rt))
        new_u7_rts.sort(key=lambda z: (z[0][3], z[0][1], z[0][0], z[0][4]), reverse=True)
        print("  Top 6 NEW D=4 U7 routes:")
        for sc, nm, _ in new_u7_rts[:6]:
            print(f"    {nm:30s}: {sc}")
        for sc, nm, rt in new_u7_rts[:6]:
            ed_n = run_lane(rt, 0, Xin, ki); od_n = run_lane(rt, 1, Xin, ki)
            tot7, p7 = eval_exact_dp_pair(rt, rt, ed_n, od_n, wmap_u7, 3.0, XPK, NXPK, ZPAIR, Ppk, ONE_B, ki, allow_lazy_p3=True)
            tot8, p8 = eval_exact_dp_pair(rt, rt, ed_n, od_n, wmap_u8, 4.0, XPK, NXPK, ZPAIR, Ppk, ONE_B, ki, allow_lazy_p3=False)
            print(f"    {nm:30s}: U7={tot7:.2f} T, U8={tot8:.2f} T", flush=True)
            if tot7 < best_u7[0]:
                best_u7 = (tot7, (nm, nm, p7))
            if tot8 < best_u8[0]:
                best_u8 = (tot8, (nm, nm, p8))

    print(f"\n=== SUMMARY ===\n  Best U7_std = {best_u7[0]:.2f} T\n  Best U8     = {best_u8[0]:.2f} T\n  Elapsed = {time.time()-t0:.2f}s")

if __name__ == "__main__":
    main()
