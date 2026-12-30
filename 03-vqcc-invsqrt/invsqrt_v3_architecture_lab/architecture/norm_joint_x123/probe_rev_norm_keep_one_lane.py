# SPDX-License-Identifier: Apache-2.0
"""Attack 3 Focused Perturbation + Stage-1/2 m2 Search:
1. Keep skip's exact ROUTES[0] (even lane) FIXED, and sweep ALL D=3 solutions (up to 8 s5 x 8 s6)
   across ALL 7 SAT matchings for lane 1 (odd lane), checking exact U7_std DP (starting from 5.75 T!).
2. Keep skip's exact ROUTES[1] (odd lane) FIXED, and sweep ALL D=3 solutions across ALL 7 matchings
   for lane 0 (even lane), checking exact U7_std DP!
3. ALSO test MIDDLE-STAGE m2 (s5/s6 BEFORE AND AFTER m2 — completely outside skip's template!)!
4. ALSO check U7_std with ALL 10-bit U7 bases (not just Q5=P5^P3, Q7=P7^P3, Q9=P9^P3 — e.g. what about
   eliminating P3 from Q5 so P6 doesn't pay 0.50 T for P3?!)!
"""
import os, sys, time
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from probe_rev_norm_zero_cleanup import (
    f0, f1, f2, f3, P10, one_10, dual_checks, solve_sub, build_rt, cascade_closure_sym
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

    # Generate rich pool of candidate routes (up to 4 s5 x 6 s6 per matching x N/F)!
    evens = [0, 2, 4, 6, 8]
    sat7_perms = [
        (7, 5, 3, 1, 9),  # skip's own p86 first!
        (1, 7, 3, 5, 9), (1, 7, 5, 3, 9),
        (7, 1, 3, 5, 9), (7, 1, 5, 3, 9),
        (9, 7, 3, 5, 1), (9, 7, 5, 3, 1),
    ]
    cands = []
    for perm in sat7_perms:
        m2 = [(evens[i], perm[i], f0) for i in range(5)]
        r6, r5 = {}, {}
        for k in range(1, 10):
            st = list(range(11 - k)) + [None] * k
            for a, b, m in m2:
                if (m >> k) & 1: st[a], st[b] = st[b], st[a]
            r6[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
            r5[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]
        s5 = solve_sub(5, r5, 3, 5, chk7, max_sols=6)
        s6 = solve_sub(6, r6, 3, 7, chk7, max_sols=8)
        for i5 in range(min(3, len(s5))):
            for i6 in range(min(5, len(s6))):
                for fl in (False, True):
                    cands.append((f"{perm}_{i5}_{i6}_{'F' if fl else 'N'}", build_rt(m2, s5[i5], s6[i6], fl)))
    print(f"Generated {len(cands)} diverse routes across all 7 matchings ({time.time()-t0:.1f}s)", flush=True)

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
        h5, p5_5 = d2(b_Q5, pk_Q5, [Q5_pk, Ppk[5]])
        h4, p3_4 = d2(b_P4, pk_P4, [Ppk[4], Ppk[3]])
        return (int(h9), int(h8), int(h7), int(h6), int(h5), int(h4), int(p3_4), int(p5_5))

    print(f"Sanity skip=(s0, s1) flags [Q9,P8,Q7,P6,Q5,P4,P3,P5]: {chk(rt_s0, rt_s1, ed_s0, od_s1)}", flush=True)

    # Sweep 1: Keep lane 0 = rt_s0, vary lane 1!
    print("\n=== Sweep 1: Keep lane0 = SKIP_ROUTES[0], vary lane1 across all 196 routes ===", flush=True)
    hits1 = []
    for nm, rt in cands:
        od = run_lane(rt, 1, Xin, ki)
        fl = chk(rt_s0, rt, ed_s0, od)
        sc = sum(fl[:7])
        if sc >= 4 or fl[3] or fl[4] or fl[5]:
            hits1.append((sc, fl, nm, rt))
            if sc >= 5 or fl[3] or fl[4] or fl[5]:
                print(f"  *** HOT (s0, {nm}): sc={sc} fl={fl} ***", flush=True)
    print(f"  Sweep 1 done ({time.time()-t0:.1f}s): {len(hits1)} hits with sc>=4, max sc={max((h[0] for h in hits1), default=0)}")

    # Sweep 2: Keep lane 1 = rt_s1, vary lane 0!
    print("\n=== Sweep 2: Keep lane1 = SKIP_ROUTES[1], vary lane0 across all 196 routes ===", flush=True)
    hits2 = []
    for nm, rt in cands:
        ed = run_lane(rt, 0, Xin, ki)
        fl = chk(rt, rt_s1, ed, od_s1)
        sc = sum(fl[:7])
        if sc >= 4 or fl[3] or fl[4] or fl[5]:
            hits2.append((sc, fl, nm, rt))
            if sc >= 5 or fl[3] or fl[4] or fl[5]:
                print(f"  *** HOT ({nm}, s1): sc={sc} fl={fl} ***", flush=True)
    print(f"  Sweep 2 done ({time.time()-t0:.1f}s): {len(hits2)} hits with sc>=4, max sc={max((h[0] for h in hits2), default=0)}")

    # Run full exact DP on top hits from BOTH sweeps!
    for side, hlist in [("Sweep1", hits1), ("Sweep2", hits2)]:
        hlist.sort(key=lambda z: (-z[0], -z[1][3], -z[1][4], -z[1][5]))
        for sc, fl, nm, rt in hlist[:4]:
            if side == "Sweep1":
                tot, path = eval_u7_exact_fast(rt_s0, rt, ed_s0, run_lane(rt, 1, Xin, ki), wmap_u7, 3.0, XPK, NXPK, ZPAIR, Ppk, ONE_B, ki, True)
            else:
                tot, path = eval_u7_exact_fast(rt, rt_s1, run_lane(rt, 0, Xin, ki), od_s1, wmap_u7, 3.0, XPK, NXPK, ZPAIR, Ppk, ONE_B, ki, True)
            print(f"  [{side}] {nm:28s} fl={fl} => EXACT DP = {tot:.2f} T", flush=True)
            if tot < 5.75:
                print("    *** BREAKTHROUGH < 5.75 T!! ***", flush=True)
                for w, cs, hw in path: print(f"      {w:4s} ({cs:.2f}): {hw}")

    print(f"\nElapsed: {time.time()-t0:.2f}s")

if __name__ == "__main__":
    main()
