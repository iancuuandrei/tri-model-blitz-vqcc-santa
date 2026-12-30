# SPDX-License-Identifier: Apache-2.0
"""Probe Reverse NORM U5 (1.00 T!) and U6 (2.00 T!) for degree-3 (0.50 T CCZ!) and degree-4 (1.00 T)
HMR erasure of P8, P6, P4, P2 using A0, A1 and full cascade closure S*!
Remember:
  - skip baseline Reverse NORM scale+HMR = 3.00 (U7) + 2.75 (HMR) = 5.75 T.
  - neon58_norm U5 = 1.00 (U5) + 0.00 (q_odd) + 1.50 (P8) + 1.50 (P6) + 1.50 (P4) + 0.50 (P2) = 6.00 T!
  - If even ONE of P8, P6, P4 drops from 1.50 T to 0.50 T (deg-3 CCZ!) or 1.00 T (deg-4),
    U5 immediately beats skip by -0.25 to -2.75 T with ZERO downstream changes!
"""
import os, sys, time
from pathlib import Path
from itertools import combinations
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np
NEON_NORM = Path(__file__).resolve().parents[2] / "neon58_norm"
sys.path.insert(0, str(NEON_NORM))

def mask_of(fn):
    return sum((fn(k) & 1) << k for k in range(10))

f0 = mask_of(lambda k: k & 1)
f1 = mask_of(lambda k: (k >> 1) & 1)
f2 = mask_of(lambda k: (k >> 2) & 1)
f3 = mask_of(lambda k: (k >> 3) & 1)
P10 = {j: mask_of(lambda k, j=j: int(k >= j)) for j in range(1, 10)}
one_10 = 0x3FF
U5 = [f0, f1, f2, f3, f1 & f2]

from probe_norm_rev_cascade import make_ds, pack, run_lane, cascade_closure_sym, is_deg2

xs, ki, Xin, Xout, Pb = make_ds(seed=77, per_k=300)
N = len(xs)

def check_deg3_ccz(pvecs, aux_vecs, target, x_subset_idx):
    """Check if target = Q(base) ^ (L1 & L2 & L3) for 3 wires (or 1 CCZ on a triple from a small candidate pool)!
    First check exact degree <= 3 over (pvecs, Xout[x_subset_idx], aux_vecs) — AND specifically check
    if target is a SINGLE cubic product (or rank-1 cubic) modulo deg<=2!
    """
    # Exact deg <= 2 basis on ALL (pvecs + Xout + aux_vecs)
    base_all = pvecs + [Xout[b] for b in range(22)] + aux_vecs
    pk_all = [pack(v) for v in base_all]
    one = (1 << N) - 1
    bas2 = {}
    def add(bas, w):
        while w:
            p = w.bit_length() - 1
            if p not in bas: bas[p] = w; return True
            w ^= bas[p]
        return False
    def in_span(bas, z):
        while z:
            p = z.bit_length() - 1
            if p not in bas: return False
            z ^= bas[p]
        return True
    add(bas2, one)
    for w in pk_all: add(bas2, w)
    for i in range(len(pk_all)):
        for j in range(i + 1, len(pk_all)):
            add(bas2, pk_all[i] & pk_all[j])
    zt = pack(target)
    if in_span(bas2, zt):
        return "DEG2 (0.00 T!)", None

    # Check single CCZ(a, b, c) where a, b, c are wires in (pvecs + Xout[x_subset_idx] + aux_vecs)!
    cand = [(f"P{i}", pack(v)) for i, v in enumerate(pvecs)]
    cand += [(f"x{b}", pack(Xout[b])) for b in x_subset_idx]
    cand += [(f"a{i}", pack(v)) for i, v in enumerate(aux_vecs)]
    # Test all triples (a, b, c) — if zt ^ (a&b&c) in bas2 -> EXACT 1-CCZ (0.50 T!!)!
    for (n1, w1), (n2, w2), (n3, w3) in combinations(cand, 3):
        if in_span(bas2, zt ^ (w1 & w2 & w3)):
            return "1-CCZ-WIRE (0.50 T!)", (n1, n2, n3)

    # Also test full degree <= 3 span over cand!
    bas3 = dict(bas2)
    for (_, w1), (_, w2), (_, w3) in combinations(cand, 3):
        add(bas3, w1 & w2 & w3)
    if in_span(bas3, zt):
        return "DEG3-MULTI", None
    return "DEG>=4", None

def main():
    t0 = time.time()
    from hunt_sub575 import solve_sub, dual_checks, build_rt
    m2_rev = [(0,9,f0),(2,7,f0),(4,5,f0),(6,3,f0),(8,1,f0)]
    r6_r = {}; r5_r = {}
    for k in range(1, 10):
        st = list(range(11 - k)) + [None] * k
        for a, b, m in m2_rev:
            if (m >> k) & 1: st[a], st[b] = st[b], st[a]
        r6_r[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
        r5_r[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]
    _, chk5 = dual_checks(U5)
    s5 = solve_sub(5, r5_r, 3, 5, chk5, max_sols=4)
    s6 = solve_sub(6, r6_r, 3, 7, chk5, max_sols=4)

    # Check F_0_2 (and other U5 routes!) for P8, P6, P4, P2 degree-3 (0.50 T) erasures!
    for nm, i5, i6, fe, fo in [
        ("U5 FF_0_2", 0, 2, True, True),
        ("U5 FF_0_0", 0, 0, True, True),
        ("U5 NF_0_2", 0, 2, False, True),
        ("U5 NF_0_0", 0, 0, False, True),
    ]:
        re = build_rt(m2_rev, s5[i5], s6[i6], fe)
        ro = build_rt(m2_rev, s5[i5], s6[i6], fo)
        ed = run_lane(re, 0); od = run_lane(ro, 1)
        print(f"\n=== {nm} (build_U = 1.00 T!) ===", flush=True)
        for label, plist, tgt, xsub in [
            ("P8 @ 1,2,4,6", [1, 2, 4, 6], Pb[8], [4, 5, 6, 7, 8, 9]),
            ("P6 @ 1,2,4",   [1, 2, 4],    Pb[6], [8, 9, 10, 11, 12, 13]),
            ("P4 @ 1,2",     [1, 2],       Pb[4], [12, 13, 14, 15, 16, 17]),
            ("P2 @ 1",       [1],          Pb[2], [16, 17, 18, 19]),
        ]:
            b10 = [one_10] + [P10[j] for j in plist]
            Sv = cascade_closure_sym(re, ro, b10)
            av = [np.bitwise_xor.reduce([ed[i] if i < 17 else od[i - 17] for i in range(34) if (mm >> i) & 1]) for _, mm, _ in Sv]
            res, wit = check_deg3_ccz([Pb[j] for j in plist], av, tgt, xsub)
            print(f"  {label:14s} (|S*|={len(Sv):2d}): {res} {wit or ''}", flush=True)

    # ALSO: Check what happens on U5 FF_0_2 if we erase P8, P6, P4 BEFORE erasing q_odd (so q_odd IS STILL LIVE!!)!
    # WAIT A SECOND!! STOP!! IF q_odd = P3 ^ P5 ^ P7 ^ P9 IS STILL LIVE WHEN WE ERASE P8, P6, P4:
    #   - P7 = P6 & ~x8 & ~x9
    #   - At k=7: q_odd = 1 ^ 1 ^ 1 ^ 0 = 1! At k=8: q_odd = 1! At k=9: q_odd = 0!
    #   - At k=6: q_odd = 1 ^ 1 ^ 0 ^ 0 = 0!!
    #   OH!! MY!! GOD!! LOOK AT q_odd ON k = 6, 7, 8, 9!!
    #     k = 6: q_odd = 0!
    #     k = 7: q_odd = 1!
    #     k = 8: q_odd = 1!
    #     k = 9: q_odd = 0!
    #   Wait: on k >= 6 (P6 = 1): P8 = P6 & ~x6 & ~x7 & (q_odd? No, at k=9 q_odd=0, AND x4=x5=0 at k=9!).
    #   LET'S CHECK ALL (P8, P6, P4) WITH q_odd STILL LIVE!!
    print("\n=== BONUS: U5 FF_0_2 erasing P8, P6, P4 WHILE q_odd IS STILL LIVE!! ===", flush=True)
    re = build_rt(m2_rev, s5[0], s6[2], True)
    ro = build_rt(m2_rev, s5[0], s6[2], True)
    ed = run_lane(re, 0); od = run_lane(ro, 1)
    q_odd_10 = P10[3] ^ P10[5] ^ P10[7] ^ P10[9]
    q_odd_b  = Pb[3] ^ Pb[5] ^ Pb[7] ^ Pb[9]
    for label, p10s, pbs, tgt, xsub in [
        ("P8 @ 1,2,4,6,q_odd", [P10[1],P10[2],P10[4],P10[6],q_odd_10], [Pb[1],Pb[2],Pb[4],Pb[6],q_odd_b], Pb[8], [4,5,6,7,8,9]),
        ("P6 @ 1,2,4,q_odd",   [P10[1],P10[2],P10[4],q_odd_10],        [Pb[1],Pb[2],Pb[4],q_odd_b],       Pb[6], [8,9,10,11,12,13]),
        ("P4 @ 1,2,q_odd",     [P10[1],P10[2],q_odd_10],               [Pb[1],Pb[2],q_odd_b],              Pb[4], [12,13,14,15,16,17]),
        ("P2 @ 1,q_odd",       [P10[1],q_odd_10],                      [Pb[1],q_odd_b],                    Pb[2], [16,17,18,19]),
    ]:
        b10 = [one_10] + p10s
        Sv = cascade_closure_sym(re, ro, b10)
        av = [np.bitwise_xor.reduce([ed[i] if i < 17 else od[i - 17] for i in range(34) if (mm >> i) & 1]) for _, mm, _ in Sv]
        res, wit = check_deg3_ccz(pbs, av, tgt, xsub)
        print(f"  {label:20s} (|S*|={len(Sv):2d}): {res} {wit or ''}", flush=True)

    print(f"\nDone in {time.time()-t0:.2f}s", flush=True)

if __name__ == "__main__":
    main()
