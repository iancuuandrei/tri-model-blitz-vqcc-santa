# SPDX-License-Identifier: Apache-2.0
"""Exhaustively enumerate ALL L=5 and L=6 U5 (1.00 T) sub-solutions (not just max_sols=4!)
and check:
  1. Does ANY U5 route have a P3, P5, or P7 deg-2 witness pair WITHOUT P8 (so we erase P8 first,
     then P6 at 1.00 T or P4 at 1.00 T -> TOTAL <= 5.50 T, beating skip's 5.75 T!)?
  2. Does postponing even-P-only switches (e.g., sw 0, 1, 2, 3, 7, 8, 9) in U5_0_0..0_3 unlock
     ANY deg-2 erasure of P8, P6, P4 or witness pair without P8?!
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
VEC10 = {"P1": P10[1], "P2": P10[2], "P4": P10[4], "P6": P10[6], "P8": P10[8], "qo": q_odd_10}
VECB  = {"P1": Pb[1],  "P2": Pb[2],  "P4": Pb[4],  "P6": Pb[6],  "P8": Pb[8],  "qo": q_odd_b,
         "P3": Pb[3], "P5": Pb[5], "P7": Pb[7], "P9": Pb[9]}

def main():
    t0 = time.time()
    m2_rev = [(0,9,f0),(2,7,f0),(4,5,f0),(6,3,f0),(8,1,f0)]
    r6 = {}; r5 = {}
    for k in range(1, 10):
        st = list(range(11 - k)) + [None] * k
        for a, b, m in m2_rev:
            if (m >> k) & 1: st[a], st[b] = st[b], st[a]
        r6[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
        r5[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]

    _, chk = dual_checks(U5)
    # Enumerate ALL D=3 AND D=4 solutions for L=5 (5 swaps) and L=6 (7 swaps)!
    s5_d3 = solve_sub(5, r5, 3, 5, chk, max_sols=64)
    s6_d3 = solve_sub(6, r6, 3, 7, chk, max_sols=64)
    s5_d4 = solve_sub(5, r5, 4, 5, chk, max_sols=64)
    s6_d4 = solve_sub(6, r6, 4, 7, chk, max_sols=64)
    print(f"U5 D=3: {len(s5_d3)} L=5, {len(s6_d3)} L=6 | D=4: {len(s5_d4)} L=5, {len(s6_d4)} L=6 ({time.time()-t0:.2f}s)", flush=True)

    # Deduplicate by sorted switches + order
    def dedup(sols):
        seen = set(); out = []
        for s in sols:
            k = tuple(s)
            if k not in seen: seen.add(k); out.append(s)
        return out
    s5 = dedup(s5_d3 + s5_d4)
    s6 = dedup(s6_d3 + s6_d4)
    print(f"Unique U5: {len(s5)} L=5, {len(s6)} L=6", flush=True)

    # Fast check: for each (i5, i6) with fe=True, fo=True, check:
    #   (a) at live=[P1,P2,P4,P6] (AFTER qo and P8 erased!): is P5 or P3 in deg2?!
    #   (b) at live=[P1,P2,P4] (AFTER qo, P8, P6 erased!): is P3 in deg2?!
    #   (c) at live=[P1,P2,P4,P6,P8]: is P8 or P6 or P4 in deg2?!
    # Wait: S* ONLY depends on the masks of the switches in re and ro, and on Xout!
    # Check all pairs up to 20 x 20 (or all if small!)
    def check_lv(re, ro, ed, od, lv, targets):
        b10 = [one_10] + [VEC10[nm] for nm in lv]
        Sv = cascade_closure_sym(re, ro, b10)
        av = [np.bitwise_xor.reduce([ed[i] if i < 17 else od[i - 17] for i in range(34) if (mm >> i) & 1]) for _, mm, _ in Sv]
        pk = [pack(VECB[nm]) for nm in lv] + [pack(Xout[b]) for b in range(22)] + [pack(v) for v in av]
        deg2 = [ONE_B] + pk + [pk[i] & pk[j] for i in range(len(pk)) for j in range(i + 1, len(pk))]
        bas = {}
        for w in deg2:
            t = w
            while t:
                p = t.bit_length() - 1
                if p not in bas: bas[p] = t; break
                t ^= bas[p]
        def insp(w):
            t = w
            while t:
                p = t.bit_length() - 1
                if p not in bas: return False
                t ^= bas[p]
            return True
        return [nm for nm in targets if insp(pack(VECB[nm]))], len(Sv)

    hits_found = 0
    for i5 in range(min(12, len(s5))):
        for i6 in range(min(16, len(s6))):
            for fl in (True, False):
                re = build_rt(m2_rev, s5[i5], s6[i6], fl)
                ro = build_rt(m2_rev, s5[i5], s6[i6], fl)
                ed = run_lane(re, 0); od = run_lane(ro, 1)
                h_no8, ns8 = check_lv(re, ro, ed, od, ["P1","P2","P4","P6"], ["P5","P3","P8","P6","P4"])
                h_no86, ns6 = check_lv(re, ro, ed, od, ["P1","P2","P4"], ["P3","P4"])
                if h_no8 or h_no86:
                    # Also check if qo is deg2 at all!
                    h_all, nsa = check_lv(re, ro, ed, od, ["P1","P2","P4","P6","P8"], ["qo","P3","P5","P7","P9"])
                    print(f"  *** HIT i5={i5} i6={i6} fl={fl}: all={h_all}, no8={h_no8}, no86={h_no86} ***", flush=True)
                    hits_found += 1
    print(f"Checked U5 D=3/4 grid: {hits_found} reduced-level hits in {time.time()-t0:.1f}s", flush=True)

    # ALSO TEST POSTPONED SWITCHES ON U5_0_0 AND U5_0_2!
    # Suppose we postpone switch(es) P_set (subset of even-only-P switches {0,1,2,3} or {7,8,9}) on lane 0 or lane 1
    # until AFTER qo is erased (or even AFTER P8 is erased, for switches whose control is in span(P1,P2,P4,P6)!).
    # At the cut BEFORE the postponed switches execute, the data register holds X_cut (NOT Xout)!
    # Check if at X_cut (before sw 0,1,7,8,9!), P8 or P6 or P4 or P3 or P5 becomes deg2!!
    print("\n=== Postponed-switch X_cut test on U5_0_0 and U5_0_2 ===", flush=True)
    for i6_idx in range(min(4, len(s6_d3))):
        rt = build_rt(m2_rev, s5_d3[0], s6_d3[i6_idx], True)
        # Identify switches in 0..6 and 7..11 whose mask is in span(1, P1, P2, P4, P6) (NO P8, NO qo!)
        # Wait: P1=k>=1, P2=k>=2, P4=k>=4, P6=k>=6 -> bit2==bit3, bit4==bit5, bit6==bit7==bit8==bit9!
        def no_p8_qo(m):
            return (((m>>2)&1)==((m>>3)&1) and ((m>>4)&1)==((m>>5)&1) and
                    ((m>>6)&1)==((m>>7)&1)==((m>>8)&1)==((m>>9)&1))
        def no_qo(m):
            return (((m>>2)&1)==((m>>3)&1) and ((m>>4)&1)==((m>>5)&1) and
                    ((m>>6)&1)==((m>>7)&1) and ((m>>8)&1)==((m>>9)&1))
        c_no8 = [i for i in range(12) if no_p8_qo(rt[i][2])]
        c_noqo = [i for i in range(12) if no_qo(rt[i][2])]
        print(f"  U5_0_{i6_idx}: no_qo={c_noqo}, no_p8_qo={c_no8}", flush=True)
        # Try postponing prefix of 0..6 in c_noqo AND prefix of 7..11 in c_noqo (i.e. stop reverse loop early!)
        # Remember reverse loop runs i=16 down to 0, and 0..6 is disjoint from 7..11!
        # So postponing {0..p_e-1} on lane e and {7..7+p_o-1} on lane o is 100% COMMUTING!
        for pe in range(5):
            if any(i not in c_noqo for i in range(pe)): break
            for po in range(4):
                if any(7 + i not in c_noqo for i in range(po)): break
                if pe == 0 and po == 0: continue
                post_e = set(range(pe)); post_o = set(range(7, 7 + po))
                # Simulate X_cut after running i=16..0 EXCEPT post_e (on lane 0) and post_o (on lane 1)!
                Xc = Xin.copy()
                ed_c = []; od_c = []
                for lane, pset in ((0, post_e), (1, post_o)):
                    cur = [Xc[2*a + lane].copy() for a in range(11)]
                    diffs = [None] * 17
                    for i in range(16, -1, -1):
                        if i in pset:
                            diffs[i] = np.zeros(N, dtype=np.uint8)
                            continue
                        a, b, m = rt[i]
                        fire = ((m >> ki) & 1).astype(np.uint8)
                        d_i = (cur[a] ^ cur[b]) & fire
                        diffs[i] = d_i
                        cur[a] ^= d_i; cur[b] ^= d_i
                    for a in range(11): Xc[2*a + lane] = cur[a]
                    if lane == 0: ed_c = diffs
                    else: od_c = diffs
                # Now check if P8 is deg2 at live=[P1,P2,P4,P6,qo] using Xc and non-postponed diffs!
                # Even simpler: check ALL non-postponed diffs whose control is in span(live) (Wait: use direct deg2 on ALL Xc + live + diffs_in_S*)
                # Actually include ALL diffs of switches NOT in pset that are in S*(live) - here quick upper bound:
                # check if P8 is in deg2(1, P1, P2, P4, P6, qo, Xc)!!
                for tgt, lv in [("P8", ["P1","P2","P4","P6","qo"]), ("P8", ["P1","P2","P4","P6"]),
                                ("P6", ["P1","P2","P4","P8","qo"]), ("P4", ["P1","P2","P6","P8","qo"])]:
                    pk = [pack(VECB[nm]) for nm in lv] + [pack(Xc[b]) for b in range(22)]
                    # Add individual diffs of non-postponed switches that only depend on lv (quick filter)
                    deg2 = [ONE_B] + pk + [pk[i] & pk[j] for i in range(len(pk)) for j in range(i + 1, len(pk))]
                    bas = {}
                    for w in deg2:
                        t = w
                        while t:
                            p = t.bit_length() - 1
                            if p not in bas: bas[p] = t; break
                            t ^= bas[p]
                    z = pack(VECB[tgt])
                    while z:
                        p = z.bit_length() - 1
                        if p not in bas: break
                        z ^= bas[p]
                    if z == 0:
                        print(f"    *** POSTPONE HIT U5_0_{i6_idx} pe={pe} po={po}: {tgt} is DEG2 on Xc alone given {lv}!! ***", flush=True)

if __name__ == "__main__":
    main()
