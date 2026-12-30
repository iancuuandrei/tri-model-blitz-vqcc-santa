# SPDX-License-Identifier: Apache-2.0
"""Inspect:
  1. Exact 4 terms of P5 and 8 terms of P9 on U5_rev_all_0_0 (after qo=0T!).
  2. Postponed switches in U5 (switches {0, 1, 7, 8, 9} that don't depend on f0/qo!):
     Test ALL postponed subsets on U5 F_0_2 and U5_0_0 to see if postponing unlocks P3/P5/P7 witness pairs
     or P8/P6/P4 deg-2 erasures, beating skip's 5.75 T!
  3. Also scan DIFFERENT mod-2 pairings m2 (other than rev_all and fus_m2) for U5!
"""
import os, sys, time
from pathlib import Path
from itertools import combinations, permutations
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

def inspect_u5_0_0():
    m2_rev = [(0,9,f0),(2,7,f0),(4,5,f0),(6,3,f0),(8,1,f0)]
    r6 = {}; r5 = {}
    for k in range(1, 10):
        st = list(range(11 - k)) + [None] * k
        for a, b, m in m2_rev:
            if (m >> k) & 1: st[a], st[b] = st[b], st[a]
        r6[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
        r5[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]
    _, chk = dual_checks(U5)
    s5 = solve_sub(5, r5, 3, 5, chk, max_sols=6)
    s6 = solve_sub(6, r6, 3, 7, chk, max_sols=6)

    re = build_rt(m2_rev, s5[0], s6[0], True)
    ro = build_rt(m2_rev, s5[0], s6[0], True)
    ed = run_lane(re, 0); od = run_lane(ro, 1)

    print("=== 1. Print exact switches of U5_0_0 (flipped) ===")
    for idx, (a, b, m) in enumerate(re):
        print(f"  sw {idx:2d}: ({a:2d},{b:2d}) mask={m:010b} (k={[k for k in range(10) if (m>>k)&1]})")

    # Inspect S* at live = [P1, P2, P4, P6, P8] and exact formula for P5 and P9!
    live = ["P1", "P2", "P4", "P6", "P8"]
    b10 = [one_10] + [VEC10[nm] for nm in live]
    Sv = cascade_closure_sym(re, ro, b10)
    print(f"\n  |S*| at {live} = {len(Sv)}:")
    for si, (tp, mm, dep) in enumerate(Sv):
        e_sw = [i for i in range(17) if (mm >> i) & 1]
        o_sw = [i for i in range(17) if (mm >> (17 + i)) & 1]
        print(f"    s{si:2d}: even={e_sw}, odd={o_sw}")

    # Solve P5 and P9 in deg2(1, live, X, S*) and print EXACT terms!
    av = [np.bitwise_xor.reduce([ed[i] if i < 17 else od[i - 17] for i in range(34) if (mm >> i) & 1]) for _, mm, _ in Sv]
    names = list(live) + [f"x{b}" for b in range(22)] + [f"s{i}" for i in range(len(av))]
    pk = [pack(VECB[nm]) for nm in live] + [pack(Xout[b]) for b in range(22)] + [pack(v) for v in av]
    terms = [("1", ONE_B)] + [(names[i], pk[i]) for i in range(len(pk))]
    for i in range(len(pk)):
        for j in range(i + 1, len(pk)):
            terms.append((f"{names[i]}*{names[j]}", pk[i] & pk[j]))
    bas = {}; bt = []
    for lbl, w in terms:
        t = w; cm = 1 << len(bt)
        while t:
            p = t.bit_length() - 1
            if p not in bas: bas[p] = (t, cm); bt.append(lbl); break
            bw, bcm = bas[p]; t ^= bw; cm ^= bcm
    for tgt in ("P3", "P5", "P7", "P9", "qo"):
        z = pack(VECB[tgt]); cm = 0; ok = True
        while z:
            p = z.bit_length() - 1
            if p not in bas: ok = False; break
            bw, bcm = bas[p]; z ^= bw; cm ^= bcm
        if ok:
            used = [bt[i] for i in range(len(bt)) if (cm >> i) & 1]
            print(f"  EXACT deg2 for {tgt}: ({len(used)} terms) {used}")

    # 2. TEST POSTPONING SWITCHES IN U5_0_0 AND U5_0_2!
    # In flipped route, switches run in reverse: i = 16 down to 0.
    # Remember: switches 0..6 are on EVEN positions {0,2,4,6,8,10}, switches 7..11 are on ODD positions {1,3,5,7,9}!
    # So we can postpone ANY prefix of 0..6 (like {0}, {0,1}) AND ANY prefix of 7..11 (like {7}, {7,8}, {7,8,9})
    # whose masks lie in span(P2, P4, P6, P8) (i.e. NO f0 dependency — bit 0 == bit 1, bit 2 == bit 3, etc. on k=2..9)!
    # Check which switches of re have mask in span(1, P1, P2, P4, P6, P8)!
    print("\n=== 2. Check postponable switches & partial-unshifted X_cut ===")
    def in_even_span(m):
        # On k=1..9, even P's cannot distinguish (2,3), (4,5), (6,7), (8,9) -> wait: P1 is k>=1, P2 is k>=2, P4 is k>=4, P6 is k>=6, P8 is k>=8!
        return (((m >> 2) & 1) == ((m >> 3) & 1) and ((m >> 4) & 1) == ((m >> 5) & 1) and
                ((m >> 6) & 1) == ((m >> 7) & 1) and ((m >> 8) & 1) == ((m >> 9) & 1))

    for i6 in range(len(s6)):
        rt = build_rt(m2_rev, s5[0], s6[i6], True)
        postp_e = [i for i in range(7) if in_even_span(rt[i][2])]
        postp_o = [i for i in range(7, 12) if in_even_span(rt[i][2])]
        print(f"  U5_0_{i6}: even-only-P switches in 0..6: {postp_e}, in 7..11: {postp_o}")

    # For U5_0_0 and U5_0_2: check what happens if we postpone switches {0}, {0,1}, {7}, {7,8}, {7,8,9} on lane 0 or lane 1
    # until AFTER qo is erased — Wait: if we postpone a switch i until AFTER qo is erased, then BEFORE qo is erased
    # X is X_cut (partial unshift), and AFTER qo is erased we run switch i and record its diff!
    # Wait: even better — what if we postpone switch i (which ONLY depends on P2, P4) until AFTER P8 and P6 are erased?!
    # Let's check for EACH i in {0..16} whether its control depends ONLY on {P1, P2, P4} (so it can run AFTER P8, P6!)!
    print("\n=== 3. Check ALL 120 mod-2 matchings for U5 (1.00 T)!! ===")
    # A matching pairs even {0,2,4,6,8} with odd {1,3,5,7,9} (leaving 10 fixed, since 10 is None for all k>=1!).
    # Wait: for each of 120 matchings m2, check how many L=5 and L=6 U5 sub-solutions exist, AND check if ANY gives
    # P8, P6, or P4 deg-2 OR P3, P5, P7 witness pairs AFTER P8/P6 are erased!!
    t0 = time.time()
    good_m2 = 0
    for perm in permutations([1, 3, 5, 7, 9]):
        m2 = [(2 * idx, perm[idx], f0) for idx in range(5)]
        r6 = {}; r5 = {}
        for k in range(1, 10):
            st = list(range(11 - k)) + [None] * k
            for a, b, m in m2:
                if (m >> k) & 1: st[a], st[b] = st[b], st[a]
            r6[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
            r5[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]
        s5m = solve_sub(5, r5, 3, 5, chk, max_sols=2)
        if not s5m: continue
        s6m = solve_sub(6, r6, 3, 7, chk, max_sols=2)
        if not s6m: continue
        good_m2 += 1
        # Test flipped (True, True) for deg2 hits on [P1,P2,P4,P6,P8] AND reduced [P1,P2,P4,P6], [P1,P2,P4], [P1,P2]!
        re = build_rt(m2, s5m[0], s6m[0], True)
        ro = build_rt(m2, s5m[0], s6m[0], True)
        ed = run_lane(re, 0); od = run_lane(ro, 1)
        # Check qo deg2 at [P1,P2,P4,P6,P8], AND P3/P5/P7 at reduced live sets!
        hits_all = {}
        for lv_name, lv in [("all", ["P1","P2","P4","P6","P8"]), ("no8", ["P1","P2","P4","P6"]), ("no86", ["P1","P2","P4"])]:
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
            h = [nm for nm in ("qo", "P3", "P5", "P7", "P8", "P6", "P4") if nm not in lv and insp(pack(VECB[nm]))]
            if h: hits_all[lv_name] = h
        if hits_all.get("no8") or hits_all.get("no86") or (len(hits_all.get("all", [])) >= 3):
            print(f"  m2={perm}: {hits_all}", flush=True)
    print(f"Checked all 120 m2 matchings: {good_m2} valid U5 matchings in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    inspect_u5_0_0()
