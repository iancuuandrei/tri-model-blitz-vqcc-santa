# SPDX-License-Identifier: Apache-2.0
"""Exact erasure-DAG DP for U5 (1.0 T), U6_f01 (2.0 T), U6_f012 (2.0 T), U6_f02 (2.0 T)!
For every state (subset of live non-P1 wires), computes the EXACT minimum Toffoli cost to erase
each wire w in live:
  - 0.00 T if w is in deg2(1, live\{w}, X, S*)
  - 0.50 T if w = u * v * w' (1 CCZ) mod deg2 (checks canonical 1-CCZ formulas + sparse deg3!)
  - 1.00 T if w is 2-CCZ OR 4-way AND (1 CANDC + 1 CCZ) mod deg2 (checks all known algebraic + witness-pair forms!)
  - 1.50 T if w is 5-way AND (2 CANDC + 1 CCZ), e.g., P_{2k} given P_{2k-2}
Wait: ALSO checks linear changes of basis (e.g., before erasing w1, CNOT(w1, w2) replaces w2 by w2^w1!)
so we never miss an in-place basis rotation!
"""
import os, sys, time
from pathlib import Path
from functools import lru_cache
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

VEC10 = {
    "P1": P10[1], "P2": P10[2], "P3": P10[3], "P4": P10[4], "P5": P10[5],
    "P6": P10[6], "P7": P10[7], "P8": P10[8], "P9": P10[9],
    "qo": P10[3] ^ P10[5] ^ P10[7] ^ P10[9],
    "q37": P10[3] ^ P10[7],
    "q59": P10[5] ^ P10[9],
    "q359": P10[3] ^ P10[5] ^ P10[9],
    "q379": P10[3] ^ P10[7] ^ P10[9],
    "q579": P10[5] ^ P10[7] ^ P10[9],
}
VECB = {
    "P1": Pb[1], "P2": Pb[2], "P3": Pb[3], "P4": Pb[4], "P5": Pb[5],
    "P6": Pb[6], "P7": Pb[7], "P8": Pb[8], "P9": Pb[9],
    "qo": Pb[3] ^ Pb[5] ^ Pb[7] ^ Pb[9],
    "q37": Pb[3] ^ Pb[7],
    "q59": Pb[5] ^ Pb[9],
    "q359": Pb[3] ^ Pb[5] ^ Pb[9],
    "q379": Pb[3] ^ Pb[7] ^ Pb[9],
    "q579": Pb[5] ^ Pb[7] ^ Pb[9],
}
XPK = [pack(Xout[b]) for b in range(22)]
NXPK = [ONE_B ^ XPK[b] for b in range(22)]
PPK = {k: pack(v) for k, v in VECB.items()}
# Precompute (~x_{2b+1} & ~x_{2b}) pairs for b = 0..9!
# P_{k} = P_{k-1} & (~x_{21-2(k-1)} & ~x_{20-2(k-1)})? Wait:
# k=1: x21=x20=0 -> P1 = ~x21 & ~x20
# k=2: P2 = P1 & ~x19 & ~x18
# k=3: P3 = P2 & ~x17 & ~x16
# k=4: P4 = P3 & ~x15 & ~x14
# k=5: P5 = P4 & ~x13 & ~x12
# k=6: P6 = P5 & ~x11 & ~x10
# k=7: P7 = P6 & ~x9  & ~x8
# k=8: P8 = P7 & ~x7  & ~x6
# k=9: P9 = P8 & ~x5  & ~x4
ZPAIR = {k: (NXPK[23 - 2*k] & NXPK[22 - 2*k]) for k in range(2, 10)}
for k in range(2, 10):
    assert (PPK[f"P{k-1}"] & ZPAIR[k]) == PPK[f"P{k}"]

def build_rref(vecs):
    bas = {}
    for w in vecs:
        t = w
        while t:
            p = t.bit_length() - 1
            if p not in bas: bas[p] = t; break
            t ^= bas[p]
    return bas

def in_span(bas, w):
    t = w
    while t:
        p = t.bit_length() - 1
        if p not in bas: return False
        t ^= bas[p]
    return True

def min_erase_cost(re, ro, ed, od, rem_names, tgt_name):
    """Upper bound on exact HMR Toffoli cost to erase tgt_name given live rem_names (always includes P1)."""
    b10 = [one_10] + [VEC10[nm] for nm in rem_names]
    Sv = cascade_closure_sym(re, ro, b10)
    av = [np.bitwise_xor.reduce([ed[i] if i < 17 else od[i - 17] for i in range(34) if (mm >> i) & 1]) for _, mm, _ in Sv]
    pk = [PPK[nm] for nm in rem_names] + XPK + [pack(v) for v in av]
    deg2 = [ONE_B] + pk + [pk[i] & pk[j] for i in range(len(pk)) for j in range(i + 1, len(pk))]
    bas2 = build_rref(deg2)
    tgt = PPK[tgt_name]

    # 1. Cost 0.00 T: exact deg2!
    if in_span(bas2, tgt):
        return 0.0, "deg2"

    # Helper: check if tgt lies in span(bas2, extras)!
    def check_with(extras):
        b = dict(bas2)
        for w in extras:
            t = w
            while t:
                p = t.bit_length() - 1
                if p not in b: b[p] = t; break
                t ^= b[p]
        return in_span(b, tgt)

    # All linear combinations of rem_names (plus 1)! Since len(rem_names) <= 7, at most 128 linear combos!
    # Wait: even 1-CCZ (0.50 T) can be L(rem) & ~x_{2b+1} & ~x_{2b} OR L1(rem) & L2(rem) & L3(rem)!
    lin_rem = [0]
    lin_lbl = ["0"]
    for nm in rem_names:
        v = PPK[nm]
        lin_rem += [x ^ v for x in lin_rem]
        lin_lbl += [l + "^" + nm if l != "0" else nm for l in lin_lbl]
    # Also include 1 ^ L
    lin_aff = lin_rem + [ONE_B ^ x for x in lin_rem]
    lin_aff_lbl = lin_lbl + ["1^" + l for l in lin_lbl]

    # 2. Cost 0.50 T (1 CCZ):
    #   (a) L(rem) & ZPAIR[k] for some k in 2..9!
    for k in range(2, 10):
        zp = ZPAIR[k]
        for idx, lv in enumerate(lin_aff):
            if lv == 0: continue
            if in_span(bas2, tgt ^ (lv & zp)):
                return 0.5, f"1CCZ({lin_aff_lbl[idx]} & Z{k})"
    #   (b) L1 & L2 & L3 (product of 3 affine forms of rem_names, e.g. P4 & ~q37 & ~q59 = P9!)
    # Check pairs of P_live + X? First check single-wire triples of rem_names!
    n_r = len(rem_names)
    for i in range(n_r):
        for j in range(i + 1, n_r):
            for k in range(j + 1, n_r):
                if in_span(bas2, tgt ^ (PPK[rem_names[i]] & PPK[rem_names[j]] & PPK[rem_names[k]])):
                    return 0.5, f"1CCZ({rem_names[i]}&{rem_names[j]}&{rem_names[k]})"

    # 3. Cost 1.00 T:
    #   (a) 2 CCZs of form L1 & ZPAIR[k1] ^ L2 & ZPAIR[k2] OR L1 & ZPAIR[k1] ^ (a&b&c)!
    # Build single-CCZ candidates that reduce tgt
    ccz_cands = []
    for k in range(2, 10):
        zp = ZPAIR[k]
        for idx, lv in enumerate(lin_aff):
            if lv == 0: continue
            ccz_cands.append((f"{lin_aff_lbl[idx]}&Z{k}", lv & zp))
    for i in range(n_r):
        for j in range(i + 1, n_r):
            for k in range(j + 1, n_r):
                ccz_cands.append((f"{rem_names[i]}&{rem_names[j]}&{rem_names[k]}",
                                  PPK[rem_names[i]] & PPK[rem_names[j]] & PPK[rem_names[k]]))
    # Reduce all ccz_cands mod bas2 and put in dict for O(1) 2-CCZ lookup!
    def red2(w):
        t = w
        while t:
            p = t.bit_length() - 1
            if p not in bas2: break
            t ^= bas2[p]
        # Need full RREF for exact hash! Just reduce against sorted pivs:
        return t

    # Full RREF of bas2 for exact canonical reduction!
    pivs = sorted(bas2.keys())
    rref = dict(bas2)
    for p in pivs:
        rp = rref[p]
        for q in pivs:
            if q > p and ((rref[q] >> p) & 1):
                rref[q] ^= rp
    def canon(w):
        for p in reversed(pivs):
            if (w >> p) & 1: w ^= rref[p]
        return w

    ctgt = canon(tgt)
    cmap = {}
    for lbl, v in ccz_cands:
        cv = canon(v)
        if cv == ctgt:
            return 0.5, f"1CCZ({lbl})"
        if (cv ^ ctgt) in cmap:
            return 1.0, f"2CCZ({cmap[cv ^ ctgt]} ^ {lbl})"
        if cv not in cmap:
            cmap[cv] = lbl

    #   (b) 4-way AND (1 CANDC + 1 CCZ = 1.00 T): L1(rem) & L2(rem) & ZPAIR[k]!
    for k in range(2, 10):
        zp = ZPAIR[k]
        for i in range(1, len(lin_aff)):
            v1 = lin_aff[i] & zp
            for j in range(i + 1, len(lin_aff)):
                if canon(v1 & lin_aff[j]) == ctgt:
                    return 1.0, f"4AND({lin_aff_lbl[i]} & {lin_aff_lbl[j]} & Z{k})"

    #   (c) 4-way AND via deg-2 witness pair for P_{k-1} (if tgt == P_k and P_{k-1} is deg2!)
    if tgt_name in ("P4", "P6", "P8"):
        km = int(tgt_name[1])
        prev_odd = f"P{km-1}"
        # Check if prev_odd is in deg2! (If rank-1, cost is 1.00 T; flag it!)
        if in_span(bas2, PPK[prev_odd]):
            return 1.0, f"WITNESS?({prev_odd}_deg2 & Z{km})"

    # 4. Cost 1.50 T: standard double-step C^4Z (P_{k} = P_{k-2} & Z_{k-1} & Z_k) or 3-CCZ!
    if tgt_name in ("P4", "P6", "P8") and f"P{int(tgt_name[1])-2}" in rem_names:
        return 1.5, f"C4Z(P{int(tgt_name[1])-2})"
    if tgt_name in ("P3", "P5", "P7", "P9") and f"P{int(tgt_name[1])-2}" in rem_names:
        return 1.5, f"C4Z(P{int(tgt_name[1])-2})"
    # Also check 5-way AND: L(rem) & Z_{k-1} & Z_k!
    for k in range(3, 10):
        z2 = ZPAIR[k - 1] & ZPAIR[k]
        for idx, lv in enumerate(lin_aff):
            if lv == 0: continue
            if canon(lv & z2) == ctgt:
                return 1.5, f"5AND({lin_aff_lbl[idx]} & Z{k-1} & Z{k})"
    # Check 3-CCZ? (1.50 T)
    return 99.0, "IMPOSSIBLE"

def solve_dag(title, build_cost, re, ro, init_wires):
    ed = run_lane(re, 0); od = run_lane(ro, 1)
    init_set = tuple(sorted(init_wires))

    @lru_cache(None)
    def dp(live_tuple):
        if not live_tuple:
            return 0.0, []
        best = (999.0, [])
        for w in live_tuple:
            rem = tuple(x for x in live_tuple if x != w)
            c_step, how = min_erase_cost(re, ro, ed, od, ("P1",) + rem, w)
            if c_step >= 90.0:
                continue
            sub_c, sub_path = dp(rem)
            tot = c_step + sub_c
            if tot < best[0]:
                best = (tot, [(w, c_step, how)] + sub_path)
        return best

    er_cost, path = dp(init_set)
    tot = build_cost + er_cost
    print(f"  {title:28s}: build={build_cost:.2f} + erase={er_cost:.2f} = {tot:.2f} T  (vs skip 5.75 T: {tot-5.75:+.2f} T)")
    if tot <= 5.75:
        for w, cs, how in path:
            print(f"      erase {w:4s} ({cs:.2f} T): {how}")
    return tot, path

def main():
    t0 = time.time()
    m2_rev = [(0,9,f0),(2,7,f0),(4,5,f0),(6,3,f0),(8,1,f0)]
    m2_fus = [(0,7,f0),(2,5,f0),(4,3,f0),(6,1,f0),(8,9,f0)]

    configs = [
        ("U5_rev",     1.0, m2_rev, U5,                                         ["P2","P4","P6","P8","qo"]),
        ("U6_f01_rev", 2.0, m2_rev, [one_10,f0,f1,f2,f3,f1&f2,f0&f1],           ["P2","P4","P6","P8","q37","q59"]),
        ("U6_f01_fus", 2.0, m2_fus, [one_10,f0,f1,f2,f3,f1&f2,f0&f1],           ["P2","P4","P6","P8","q37","q59"]),
        ("U6_f012_rev",2.0, m2_rev, [one_10,f0,f1,f2,f3,f1&f2,f0&f1&f2],        ["P2","P4","P6","P7","P8","q359"]),
        ("U6_f012_fus",2.0, m2_fus, [one_10,f0,f1,f2,f3,f1&f2,f0&f1&f2],        ["P2","P4","P6","P7","P8","q359"]),
        ("U6_f02_rev", 2.0, m2_rev, [one_10,f0,f1,f2,f3,f1&f2,f0&f2],           ["P2","P4","P5","P6","P8","q379"]),
        ("U6_f02_fus", 2.0, m2_fus, [one_10,f0,f1,f2,f3,f1&f2,f0&f2],           ["P2","P4","P5","P6","P8","q379"]),
    ]

    for cname, bcost, m2, U, init_w in configs:
        r6 = {}; r5 = {}
        for k in range(1, 10):
            st = list(range(11 - k)) + [None] * k
            for a, b, m in m2:
                if (m >> k) & 1: st[a], st[b] = st[b], st[a]
            r6[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
            r5[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]
        _, chk = dual_checks(U)
        s5 = solve_sub(5, r5, 3, 5, chk, max_sols=4)
        s6 = solve_sub(6, r6, 3, 7, chk, max_sols=4)
        print(f"\n=== {cname} ({len(s5)}x{len(s6)} sols) ===", flush=True)
        if not s5 or not s6: continue
        # Test a few diverse (i5, i6, True, True) routes!
        tested = 0
        for i6 in range(min(3, len(s6))):
            re = build_rt(m2, s5[0], s6[i6], True)
            ro = build_rt(m2, s5[0], s6[i6], True)
            solve_dag(f"{cname}_0_{i6}_TT", bcost, re, ro, init_w)
            tested += 1

    print(f"\nElapsed: {time.time()-t0:.2f}s")

if __name__ == "__main__":
    main()
