# SPDX-License-Identifier: Apache-2.0
"""Search ALL U5 (1.00 T) and U6 (2.00 T) reverse-NORM routes for:
  1. Witness pairs (u, v) in span(P_live, X, S*) such that u * v == P3, P5, or P7 (mod deg-1/2),
     cutting P4 / P6 / P8 erasure from 1.50 T -> 1.00 T EACH!
     With U5 (1.00 T) + qo (0.00 T):
       - 1 witness pair  -> 5.50 T (BEATS skip's 5.75 T by -0.25 T!)
       - 2 witness pairs -> 5.00 T (BEATS skip by -0.75 T!)
       - 3 witness pairs -> 4.50 T (BEATS skip by -1.25 T!)
  2. Direct 1-CCZ / 2-CCZ decompositions of P8, P6, P4 using S*!
  3. Postponed switches (1 or 2 switches postponed until after qo/P8/P6 erasure) to unlock witness pairs!
"""
import os, sys, time
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np
NEON_NORM = Path(__file__).resolve().parents[2] / "neon58_norm"
sys.path.insert(0, str(NEON_NORM))

from probe_norm_rev_cascade import make_ds, pack, run_lane, cascade_closure_sym, f0, f1, f2, f3, P10, one_10, U5
from hunt_sub575 import solve_sub, dual_checks, build_rt

xs, ki, Xin, Xout, Pb = make_ds(seed=77, per_k=400)
N = len(xs)
ONE_B = (1 << N) - 1
q_odd_10 = P10[3] ^ P10[5] ^ P10[7] ^ P10[9]
q_odd_b  = Pb[3] ^ Pb[5] ^ Pb[7] ^ Pb[9]
NAME_TO_10 = {"P1": P10[1], "P2": P10[2], "P4": P10[4], "P6": P10[6], "P8": P10[8], "qo": q_odd_10}
NAME_TO_B  = {"P1": Pb[1],  "P2": Pb[2],  "P4": Pb[4],  "P6": Pb[6],  "P8": Pb[8],  "qo": q_odd_b}

def build_rref(vecs):
    bas = {}
    for w in vecs:
        t = w
        while t:
            p = t.bit_length() - 1
            if p not in bas:
                bas[p] = t
                break
            t ^= bas[p]
    return bas

def in_span(bas, w):
    t = w
    while t:
        p = t.bit_length() - 1
        if p not in bas:
            return False
        t ^= bas[p]
    return True

def test_witness_pairs(re, ro, ed, od, live_names, tag=""):
    """Check if P3, P5, P7, P9 are in the DEGREE-2 span of (1, P_live, X, S*)!
    WAIT A SECOND!
    If P3 is in span_deg2(1, P_live, X, S*), AND specifically if P3 = u * v (rank-1 product of two
    linear forms u, v in (1, P_live, X, S*)), then:
      - We can compute z = m4 & u & v via 1 CANDC (0.50 T) and do CCZ(z, ~x15, ~x14, m4) (0.50 T) -> 1.00 T!
      - Even better: if P3 itself is pure deg-2 of rank r, we see immediately!
    """
    b10 = [one_10] + [NAME_TO_10[nm] for nm in live_names]
    Sv = cascade_closure_sym(re, ro, b10)
    av = [np.bitwise_xor.reduce([ed[i] if i < 17 else od[i - 17] for i in range(34) if (mm >> i) & 1]) for _, mm, _ in Sv]
    pvecs = [NAME_TO_B[nm] for nm in live_names]
    base_all = pvecs + [Xout[b] for b in range(22)] + av
    names_all = list(live_names) + [f"x{b}" for b in range(22)] + [f"s{i}" for i in range(len(av))]
    pk = [pack(v) for v in base_all]

    # Build deg-2 span of (1, P_live, X, S*)
    deg2 = [ONE_B] + pk
    for i in range(len(pk)):
        wi = pk[i]
        for j in range(i + 1, len(pk)):
            deg2.append(wi & pk[j])
    bas2 = build_rref(deg2)

    hits = {}
    for pname, pv in [("qo", q_odd_b), ("P3", Pb[3]), ("P5", Pb[5]), ("P7", Pb[7]), ("P9", Pb[9])]:
        if pname in live_names: continue
        if in_span(bas2, pack(pv)):
            hits[pname] = True
    # Also check specifically rank-1 witness pairs (a2*b2 = P3, a4*b4 = P5, a6*b6 = P7)
    # Note: in S*, an even record a_{2j} has the form P_{2j}*x_{20-2j} (+ terms in P_{<2j}),
    # and an odd record b_{2j} has P_{2j}*x_{21-2j} (+ terms in P_{<2j})!
    # Check directly if P_{2j} * x_{20-2j} and P_{2j} * x_{21-2j} (mod span(1, P_live, X)) lie in span(S*)!
    lin_bas = build_rref([ONE_B] + pk)
    rec_hits = []
    for k_even, bx_e, bx_o in [(2, 16, 17), (4, 12, 13), (6, 8, 9), (8, 4, 5)]:
        ve = pack(Pb[k_even] & Xout[bx_e])
        vo = pack(Pb[k_even] & Xout[bx_o])
        he = in_span(lin_bas, ve)
        ho = in_span(lin_bas, vo)
        if he or ho:
            rec_hits.append((f"k={k_even}", he, ho))
    return len(Sv), sorted(hits.keys()), rec_hits, Sv

def main():
    t0 = time.time()
    m2_rev = [(0,9,f0),(2,7,f0),(4,5,f0),(6,3,f0),(8,1,f0)]
    r6_r = {}; r5_r = {}
    for k in range(1, 10):
        st = list(range(11 - k)) + [None] * k
        for a, b, m in m2_rev:
            if (m >> k) & 1: st[a], st[b] = st[b], st[a]
        r6_r[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
        r5_r[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]

    _, chk5 = dual_checks(U5)
    s5 = solve_sub(5, r5_r, 3, 5, chk5, max_sols=12)
    s6 = solve_sub(6, r6_r, 3, 7, chk5, max_sols=12)
    print(f"U5 sub-solutions: {len(s5)} L=5, {len(s6)} L=6 ({time.time()-t0:.2f}s)")

    # Test ALL (i5, i6, fe, fo) combinations for witness pairs on live = [P1, P2, P4, P6, P8]!
    live_after_qo = ["P1", "P2", "P4", "P6", "P8"]
    best = []
    for i5 in range(len(s5)):
        for i6 in range(len(s6)):
            for fe in (False, True):
                re = build_rt(m2_rev, s5[i5], s6[i6], fe)
                ed = run_lane(re, 0)
                for fo in (False, True):
                    ro = build_rt(m2_rev, s5[i5], s6[i6], fo)
                    od = run_lane(ro, 1)
                    ns, hits, rh, Sv = test_witness_pairs(re, ro, ed, od, live_after_qo)
                    if "qo" in hits and (len(hits) > 1 or rh):
                        best.append((len(hits), len(rh), i5, i6, fe, fo, ns, hits, rh))
    best.sort(reverse=True)
    print(f"\nU5 routes with qo=deg2 AND extra witness hits: {len(best)}")
    for row in best[:25]:
        print(" ", row)

    # Also test WITHOUT requiring qo in same step: check ALL 36 combos of (i5, i6, fe, fo) for ANY P3/P5/P7/P9 hit!
    all_hits = []
    for i5 in range(len(s5)):
        for i6 in range(len(s6)):
            for fe in (False, True):
                re = build_rt(m2_rev, s5[i5], s6[i6], fe)
                ed = run_lane(re, 0)
                for fo in (False, True):
                    ro = build_rt(m2_rev, s5[i5], s6[i6], fo)
                    od = run_lane(ro, 1)
                    ns, hits, rh, Sv = test_witness_pairs(re, ro, ed, od, live_after_qo)
                    if hits or rh:
                        all_hits.append((len(hits), len(rh), i5, i6, fe, fo, ns, hits, rh))
    all_hits.sort(reverse=True)
    print(f"\nTop 20 U5 routes (all deg2 hits in {{qo, P3, P5, P7, P9}}):")
    for row in all_hits[:20]:
        print(" ", row)

    # NOW TEST ALL 3 DIFFERENT U6 SPANS (2.00 T)!
    # U6_a: add f0&f1 -> span has P2, P4, P6, P8, plus TWO odd combinations!
    # U6_b: add f0&f2
    # U6_c: add f0&f1&f2 (= P7^P8^P9 -> P7 in span!)
    U6_list = [
        ("U6_f01",  [one_10, f0, f1, f2, f3, f1 & f2, f0 & f1]),
        ("U6_f02",  [one_10, f0, f1, f2, f3, f1 & f2, f0 & f2]),
        ("U6_f012", [one_10, f0, f1, f2, f3, f1 & f2, f0 & f1 & f2]),
    ]
    # Also test BOTH m2_rev AND fusion36's m2 = [(0,7),(2,5),(4,3),(6,1),(8,9)]!
    m2_fus = [(0,7,f0),(2,5,f0),(4,3,f0),(6,1,f0),(8,9,f0)]
    for uname, U6 in U6_list:
        for mname, m2 in [("rev_all", m2_rev), ("fus_m2", m2_fus)]:
            r6 = {}; r5 = {}
            for k in range(1, 10):
                st = list(range(11 - k)) + [None] * k
                for a, b, m in m2:
                    if (m >> k) & 1: st[a], st[b] = st[b], st[a]
                r6[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
                r5[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]
            _, chk6 = dual_checks(U6)
            u5s = solve_sub(5, r5, 3, 5, chk6, max_sols=6)
            u6s = solve_sub(6, r6, 3, 7, chk6, max_sols=6)
            print(f"\n=== {uname} on {mname}: {len(u5s)} L=5, {len(u6s)} L=6 ===")
            if not u5s or not u6s:
                continue
            # Determine exact 6 basis elements in U6 (P1, P2, P4, P6, P8 + extra odd wire!)
            # Check what odd thresholds lie in span(U6):
            # f0 = P1^P2^P3^P4^P5^P6^P7^P8^P9
            # f1 = P2^P4^P6^P8
            # f2 = P4^P8
            # f3 = P8
            # f1&f2 = P6^P8
            # f0&f1 = P3^P4^P7^P8 -> gives P3^P7! (and with qo = P3^P5^P7^P9 -> P5^P9!)
            # f0&f2 = P5^P8 -> gives P5!! (and with qo -> P3^P7^P9!)
            # f0&f1&f2 = P7^P8 -> gives P7!! (and with qo -> P3^P5^P9!)
            if uname == "U6_f01":
                extra_name = "P37"; extra_10 = P10[3] ^ P10[7]; extra_b = Pb[3] ^ Pb[7]
            elif uname == "U6_f02":
                extra_name = "P5"; extra_10 = P10[5]; extra_b = Pb[5]
            else:
                extra_name = "P7"; extra_10 = P10[7]; extra_b = Pb[7]
            NAME_TO_10[extra_name] = extra_10
            NAME_TO_B[extra_name] = extra_b
            live6 = ["P1", "P2", "P4", "P6", "P8", extra_name]
            u6_best = []
            for i5 in range(min(4, len(u5s))):
                for i6 in range(min(4, len(u6s))):
                    for fe in (False, True):
                        re = build_rt(m2, u5s[i5], u6s[i6], fe)
                        ed = run_lane(re, 0)
                        for fo in (False, True):
                            ro = build_rt(m2, u5s[i5], u6s[i6], fo)
                            od = run_lane(ro, 1)
                            # Check which of (qo, P8, P6, P4, extra_name, P3, P5, P7, P9) are deg2!
                            b10 = [one_10] + [NAME_TO_10[nm] for nm in live6]
                            Sv = cascade_closure_sym(re, ro, b10)
                            av = [np.bitwise_xor.reduce([ed[i] if i < 17 else od[i - 17] for i in range(34) if (mm >> i) & 1]) for _, mm, _ in Sv]
                            pvecs = [NAME_TO_B[nm] for nm in live6]
                            pk = [pack(v) for v in (pvecs + [Xout[b] for b in range(22)] + av)]
                            deg2 = [ONE_B] + pk + [pk[i] & pk[j] for i in range(len(pk)) for j in range(i + 1, len(pk))]
                            bas2 = build_rref(deg2)
                            h = [nm for nm, pv in [("qo", q_odd_b), ("P3", Pb[3]), ("P5", Pb[5]), ("P7", Pb[7]), ("P9", Pb[9])]
                                 if nm != extra_name and in_span(bas2, pack(pv))]
                            # Also check erasing P8 or extra_name while qo is live!
                            if len(h) >= 2 or ("qo" in h and len(h) >= 1):
                                u6_best.append((len(h), i5, i6, fe, fo, len(Sv), h))
            u6_best.sort(reverse=True)
            for row in u6_best[:10]:
                print(" ", row)

    print(f"\nTotal time: {time.time()-t0:.2f}s")

if __name__ == "__main__":
    main()
