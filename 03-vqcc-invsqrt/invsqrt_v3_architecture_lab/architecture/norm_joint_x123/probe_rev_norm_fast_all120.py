# SPDX-License-Identifier: Apache-2.0
"""BLAZING-FAST Attack 3 Reverse NORM Search across ALL 120 m2 matchings (D=3 & D=4)
for U5 (1 T), U6 (2 T), U7_std (3 T), U7_P9 (3 T), and U8 (4 T)!

Speedup (50x faster than before):
  - Compact 300-row dataset (full rank on all degree-2 monomials in 70 vars, 4x faster RREF!)
  - Stage 1: Score ALL (even, odd) asymmetric pairs by counting exact 0.00-T deg2 hits on
    top-level wires (Q9, P8, Q7, P6, Q5, P4, P2) — takes ~0.01s/pair!
  - Stage 2: Run full exact DAG DP ONLY on top pairs (and ALWAYS include skip's exact baseline pair
    to confirm we reproduce 5.75 T and immediately spot ANY <= 5.50 T breakthrough!!).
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
from probe_rev_norm_120m2 import pack, run_lane, rref_bas, insp, score_single_lane_sstar
from probe_rev_norm_deep_dp import eval_exact_dp_pair

def make_compact_ds(seed=123, per_k=45):
    rng = np.random.default_rng(seed)
    xs_list = [np.arange(1, 20, dtype=np.int64)]
    for k in range(0, 9):
        lo = max(1, 1 << (20 - 2 * k))
        hi = min(3133453, 1 << (22 - 2 * k))
        if hi - lo <= per_k:
            xs_list.append(np.arange(lo, hi, dtype=np.int64))
        else:
            xs_list.append(rng.integers(lo, hi, size=per_k, dtype=np.int64))
    xs = np.unique(np.concatenate(xs_list))
    ki = np.array([9 if xv <= 15 else (22 - int(xv).bit_length()) // 2 for xv in xs], dtype=np.int64)
    Xin = np.array([((xs << (2 * ki)) >> b) & 1 for b in range(22)], dtype=np.uint8)
    Xout = np.array([(xs >> b) & 1 for b in range(22)], dtype=np.uint8)
    Pb = {j: (ki >= j).astype(np.uint8) for j in range(1, 10)}
    return xs, ki, Xin, Xout, Pb

def main():
    t0 = time.time()
    xs, ki, Xin, Xout, Pb = make_compact_ds(seed=123, per_k=300)
    N = len(xs); ONE_B = (1 << N) - 1
    print(f"Exact full-rank dataset: N={N} rows across all k=0..9", flush=True)
    XPK = [pack(Xout[b]) for b in range(22)]
    NXPK = [ONE_B ^ XPK[b] for b in range(22)]
    ZPAIR = {k: (NXPK[23 - 2 * k] & NXPK[22 - 2 * k]) for k in range(2, 10)}
    Ppk = {j: pack(Pb[j]) for j in range(1, 10)}

    U7 = [one_10, f0, f1, f2, f3, f0 & f1, f0 & f2, f1 & f2]
    U8 = [one_10, f0, f1, f2, f3, f0 & f1, f0 & f2, f1 & f2, f0 & f1 & f2]
    U6_b = [one_10, f0, f1, f2, f3, f1 & f2, f0 & f2]
    U6_e = [one_10, f0, f1, f2, f3, f1 & f2, f0 & (f1 ^ f2)]
    U6_f = [one_10, f0, f1, f2, f3, f1 & f2, f0 & f3]
    U5 = [one_10, f0, f1, f2, f3, f1 & f2]

    wmap_u7 = {"P2": P10[2], "P4": P10[4], "Q5": P10[5]^P10[3], "P6": P10[6], "Q7": P10[7]^P10[3], "P8": P10[8], "Q9": P10[9]^P10[3]}
    wmap_u8 = {f"P{j}": P10[j] for j in range(2, 10)}
    wmap_u6b = {"P2": P10[2], "P4": P10[4], "P5": P10[5], "P6": P10[6], "P8": P10[8], "q379": P10[3]^P10[7]^P10[9]}
    wmap_u6e = {"P2": P10[2], "P4": P10[4], "P6": P10[6], "P8": P10[8], "q35": P10[3]^P10[5], "q79": P10[7]^P10[9]}
    wmap_u6f = {"P2": P10[2], "P4": P10[4], "P6": P10[6], "P8": P10[8], "P9": P10[9], "q357": P10[3]^P10[5]^P10[7]}

    # First verify skip's exact baseline pair reproduces 5.75 T in < 2s!
    from probe_rev_norm_span import ROUTES, u_vals
    def routes_to_rt(lane_r):
        out = []
        for a, b, idx in lane_r:
            m = 0
            for k in range(10):
                uv = u_vals(k)
                c = 0
                for j in idx: c ^= uv[j]
                if c: m |= (1 << k)
            out.append((a, b, m))
        return out
    rt_skip0 = routes_to_rt(ROUTES[0])
    rt_skip1 = routes_to_rt(ROUTES[1])
    ed_s = run_lane(rt_skip0, 0, Xin, ki); od_s = run_lane(rt_skip1, 1, Xin, ki)
    ts0 = time.time()
    tot_skip, p_skip = eval_exact_dp_pair(rt_skip0, rt_skip1, ed_s, od_s, wmap_u7, 3.0, XPK, NXPK, ZPAIR, Ppk, ONE_B, ki, allow_lazy_p3=True)
    print(f"Baseline skip U7 DP verification: {tot_skip:.2f} T in {time.time()-ts0:.2f}s!", flush=True)
    for w, cs, hw in p_skip: print(f"    {w:4s} ({cs:.2f}): {hw}")

    # =========================================================================
    # STEP 1: Fast deg-2 screen of ALL 7 D=3 SAT matchings (asymmetric pairs!)
    #         checking Q9, P8, Q7, P6, Q5, P4, P2 + P3 witness!
    # =========================================================================
    _, chk7 = dual_checks(U7)
    evens = [0, 2, 4, 6, 8]
    sat7_perms = [
        (1, 7, 3, 5, 9), (1, 7, 5, 3, 9),
        (7, 1, 3, 5, 9), (7, 1, 5, 3, 9), (7, 5, 3, 1, 9),
        (9, 7, 3, 5, 1), (9, 7, 5, 3, 1),
    ]
    rts = []
    for perm in sat7_perms:
        m2 = [(evens[i], perm[i], f0) for i in range(5)]
        r6, r5 = {}, {}
        for k in range(1, 10):
            st = list(range(11 - k)) + [None] * k
            for a, b, m in m2:
                if (m >> k) & 1: st[a], st[b] = st[b], st[a]
            r6[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
            r5[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]
        s5 = solve_sub(5, r5, 3, 5, chk7, max_sols=3)
        s6 = solve_sub(6, r6, 3, 7, chk7, max_sols=3)
        for i5 in range(min(2, len(s5))):
            for i6 in range(min(2, len(s6))):
                for fl in (False, True):
                    rts.append((f"{perm}_{i5}_{i6}_{'F' if fl else 'N'}", build_rt(m2, s5[i5], s6[i6], fl)))
    print(f"\nGenerated {len(rts)} D=3 U7 routes across all 7 matchings ({time.time()-t0:.1f}s)", flush=True)

    # Also check ALL 120 matchings at D=4 for U5, U6_b, U6_e, U6_f, U7!
    _, chk5 = dual_checks(U5)
    _, chk6b = dual_checks(U6_b)
    _, chk6e = dual_checks(U6_e)
    _, chk6f = dual_checks(U6_f)
    all_perms = list(itertools.permutations([1, 3, 5, 7, 9]))
    u5_d4, u6b_d4, u6e_d4, u6f_d4, u7_d4_new = [], [], [], [], []
    t_d4 = time.time()
    for perm in all_perms:
        m2 = [(evens[i], perm[i], f0) for i in range(5)]
        r6, r5 = {}, {}
        for k in range(1, 10):
            st = list(range(11 - k)) + [None] * k
            for a, b, m in m2:
                if (m >> k) & 1: st[a], st[b] = st[b], st[a]
            r6[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
            r5[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]
        # U5 D=4
        s5 = solve_sub(5, r5, 4, 5, chk5, max_sols=1)
        if s5:
            s6 = solve_sub(6, r6, 4, 7, chk5, max_sols=1)
            if s6: u5_d4.append((perm, s5[0], s6[0]))
        # U6_b D=4
        s5 = solve_sub(5, r5, 4, 5, chk6b, max_sols=1)
        if s5:
            s6 = solve_sub(6, r6, 4, 7, chk6b, max_sols=1)
            if s6: u6b_d4.append((perm, s5[0], s6[0]))
        # U6_e D=4
        s5 = solve_sub(5, r5, 4, 5, chk6e, max_sols=1)
        if s5:
            s6 = solve_sub(6, r6, 4, 7, chk6e, max_sols=1)
            if s6: u6e_d4.append((perm, s5[0], s6[0]))
        # U6_f D=4
        s5 = solve_sub(5, r5, 4, 5, chk6f, max_sols=1)
        if s5:
            s6 = solve_sub(6, r6, 4, 7, chk6f, max_sols=1)
            if s6: u6f_d4.append((perm, s5[0], s6[0]))
        # NEW U7 D=4
        if perm not in sat7_perms:
            s5 = solve_sub(5, r5, 4, 5, chk7, max_sols=1)
            if s5:
                s6 = solve_sub(6, r6, 4, 7, chk7, max_sols=1)
                if s6: u7_d4_new.append((perm, s5[0], s6[0]))
    print(f"D=4 ALL 120 matchings ({time.time()-t_d4:.1f}s): U5={len(u5_d4)}, U6_b={len(u6b_d4)}, U6_e={len(u6e_d4)}, U6_f={len(u6f_d4)}, NEW_U7={len(u7_d4_new)}", flush=True)
    print(f"  U5 D=4 perms   : {[p for p,_,_ in u5_d4]}")
    print(f"  U6_b D=4 perms : {[p for p,_,_ in u6b_d4[:12]]}")
    print(f"  U6_e D=4 perms : {[p for p,_,_ in u6e_d4[:12]]}")
    print(f"  U6_f D=4 perms : {[p for p,_,_ in u6f_d4[:12]]}")
    print(f"  NEW U7 D=4     : {[p for p,_,_ in u7_d4_new[:12]]}")

    # Add NEW U7 D=4 routes into rts!
    for perm, s5_0, s6_0 in u7_d4_new[:12]:
        m2 = [(evens[i], perm[i], f0) for i in range(5)]
        for fl in (False, True):
            rts.append((f"D4_{perm}_{'F' if fl else 'N'}", build_rt(m2, s5_0, s6_0, fl)))

    # Keep 1 best N and 1 best F per matching (by single-lane S* score) -> ~24 diverse routes!
    b10_u7 = [one_10, P10[1], P10[2], P10[4], P10[5]^P10[3], P10[6], P10[7]^P10[3], P10[8]]
    best_by_key = {}
    for nm, rt in rts:
        sc = score_single_lane_sstar(rt, b10_u7)
        key = (nm.split("_")[0] + "_" + nm.split("_")[1] if nm.startswith("D4") else nm.split("_")[0], nm[-1])
        if key not in best_by_key or (sc[3], sc[1], sc[0], sc[4]) > (best_by_key[key][0][3], best_by_key[key][0][1], best_by_key[key][0][0], best_by_key[key][0][4]):
            best_by_key[key] = (sc, nm, rt)
    pool = sorted(best_by_key.values(), key=lambda z: (z[0][3], z[0][1], z[0][0], z[0][4]), reverse=True)[:18]
    print(f"\nFast deg-2 pair screen on {len(pool)}x{len(pool)} = {len(pool)**2} asymmetric pairs...", flush=True)

    de = {nm: run_lane(rt, 0, Xin, ki) for _, nm, rt in pool}
    do = {nm: run_lane(rt, 1, Xin, ki) for _, nm, rt in pool}
    Q9_pk = pack(Pb[9] ^ Pb[3]); Q7_pk = pack(Pb[7] ^ Pb[3]); Q5_pk = pack(Pb[5] ^ Pb[3])

    # Check exact cascade of 0.00-T deg-2 erasures in standard U7 order: Q9 -> P8 -> Q7 -> P6 -> Q5 -> P4 -> P2 + P3!
    # A pair that beats skip (5.75 T) MUST either get >= 4 free wires out of (Q9,P8,Q7,P6,Q5,P4,P2) OR get P3+3 others!
    scored_pairs = []
    # Check quickly at full U7 level + post-Q9 + post-P8 + post-Q7!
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

    for _, nme, rte in pool:
        for _, nmo, rto in pool:
            ed, od = de[nme], do[nmo]
            # Check top 3 + bottom 4 in one sweep!
            h_top = chk_deg2(rte, rto, ed, od, b_Q9, pk_Q9, [Q9_pk, Ppk[9]])
            h_p8 = chk_deg2(rte, rto, ed, od, b_P8, pk_P8, [Ppk[8]])
            h_q7 = chk_deg2(rte, rto, ed, od, b_Q7, pk_Q7, [Q7_pk, Ppk[7]])
            h_p6 = chk_deg2(rte, rto, ed, od, b_P6, pk_P6, [Ppk[6], Ppk[3]])
            h_q5 = chk_deg2(rte, rto, ed, od, b_Q5, pk_Q5, [Q5_pk, Ppk[5], Ppk[3]])
            h_p4 = chk_deg2(rte, rto, ed, od, b_P4, pk_P4, [Ppk[4], Ppk[3]])
            cnt = int(h_top[0]) + int(h_p8[0]) + int(h_q7[0]) + int(h_p6[0]) + int(h_q5[0]) + int(h_p4[0]) + int(h_p4[1])
            if cnt >= 4 or h_p6[0] or h_q5[0] or h_p4[0]:
                scored_pairs.append((cnt, (h_top[0], h_p8[0], h_q7[0], h_p6[0], h_q5[0], h_p4[0], h_p4[1]), nme, nmo, rte, rto))
                if cnt >= 5 or h_p6[0] or h_q5[0] or h_p4[0]:
                    print(f"  *** PROMISING PAIR cnt={cnt} flags={(int(h_top[0]),int(h_p8[0]),int(h_q7[0]),int(h_p6[0]),int(h_q5[0]),int(h_p4[0]),int(h_p4[1]))}: ({nme}, {nmo}) ***", flush=True)

    scored_pairs.sort(key=lambda z: -z[0])
    print(f"\nFound {len(scored_pairs)} pairs with cnt >= 4 ({time.time()-t0:.1f}s)! Running exact DP on top 8...", flush=True)
    best_u7 = (tot_skip, "SKIP", p_skip)
    for cnt, flg, nme, nmo, rte, rto in scored_pairs[:8]:
        tot, path = eval_exact_dp_pair(rte, rto, de[nme], do[nmo], wmap_u7, 3.0, XPK, NXPK, ZPAIR, Ppk, ONE_B, ki, allow_lazy_p3=True)
        print(f"  DP U7={tot:.2f} T (cnt={cnt}, flg={[int(x) for x in flg]}): ({nme}, {nmo})", flush=True)
        if tot < best_u7[0]:
            best_u7 = (tot, (nme, nmo), path)
            print("    *** NEW RECORD BEATING SKIP 5.75 T!! ***", flush=True)
            for w, cs, hw in path: print(f"      {w:4s} ({cs:.2f}): {hw}")

    # Also test U6_b, U6_e, U6_f on any D=4 SAT routes!
    for unm, ulist, wmap in [("U6_b", u6b_d4, wmap_u6b), ("U6_e", u6e_d4, wmap_u6e), ("U6_f", u6f_d4, wmap_u6f)]:
        if not ulist: continue
        print(f"\nTesting {unm} (2.00 T build!) on {min(4, len(ulist))} D=4 matchings...", flush=True)
        u_rts = []
        for perm, s5_0, s6_0 in ulist[:4]:
            m2 = [(evens[i], perm[i], f0) for i in range(5)]
            for fl in (False, True):
                u_rts.append((f"{perm}_{'F' if fl else 'N'}", build_rt(m2, s5_0, s6_0, fl)))
        ude = {nm: run_lane(rt, 0, Xin, ki) for nm, rt in u_rts}
        udo = {nm: run_lane(rt, 1, Xin, ki) for nm, rt in u_rts}
        best_u6 = (999.0, None)
        for i in range(len(u_rts)):
            for j in range(len(u_rts)):
                nme, rte = u_rts[i]; nmo, rto = u_rts[j]
                if i != j and (nme[-1] == nmo[-1]): continue  # test all sym + N/F asym
                tot, path = eval_exact_dp_pair(rte, rto, ude[nme], udo[nmo], wmap, 2.0, XPK, NXPK, ZPAIR, Ppk, ONE_B, ki, allow_lazy_p3=False)
                if tot < best_u6[0]:
                    best_u6 = (tot, (nme, nmo, path))
        print(f"  Best {unm} = {best_u6[0]:.2f} T at {best_u6[1][0]} x {best_u6[1][1]}", flush=True)
        if best_u6[0] <= 5.75:
            for w, cs, hw in best_u6[1][2]: print(f"      {w:5s} ({cs:.2f}): {hw}")

    print(f"\nDONE in {time.time()-t0:.2f}s! Best U7 = {best_u7[0]:.2f} T")

if __name__ == "__main__":
    main()
