# SPDX-License-Identifier: Apache-2.0
"""Track 2 Probe A:
  1. Test EVERY way to drop skip's 5.75-T U7 Reverse NORM from 36Q -> 35Q at 0.00 T:
     - Check postponing ANY subset of disjoint switches in routes[0], routes[1] past erase('p9')
       (specifically freeing b2, a7, a6, or b7 before p9 -> 6 aux wires -> 22+7+6 = 35Q!).
     - Check EVERY don't-care class k where cur[ya] == cur[yb] for each switch in routes[0], routes[1]!
     - Check if ANY linear combination of (q['1','2','4','5','6','7','8']) works as control for a postponed switch!
  2. Check ALL 2-wire lazy sharing AND 3-wire lazy sharing in skip's U7 tail (2.75 T -> < 2.75 T?).
  3. Check if U7_std has ANY witness pair for P6, Q5, P4, or P2 in S* when postponing other switches!
"""
import os, sys, time
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

def mask_of(fn): return sum((fn(k) & 1) << k for k in range(10))
f0 = mask_of(lambda k: k & 1)
f1 = mask_of(lambda k: (k >> 1) & 1)
f2 = mask_of(lambda k: (k >> 2) & 1)
f3 = mask_of(lambda k: (k >> 3) & 1)
P10 = {j: mask_of(lambda k, j=j: int(k >= j)) for j in range(1, 10)}
U7 = [f0, f1, f2, f3, f0 & f1, f0 & f2, f1 & f2]

def to_m(inds):
    m = 0
    for j in inds: m ^= U7[j]
    return m

r0 = [(a, b, to_m(inds), recs) for a, b, inds, recs in [
    (0, 7, [0], []),
    (2, 5, [0], []),
    (4, 3, [0], []),
    (6, 1, [0], ['a8']),
    (8, 9, [0, 5], ['a2', 'a6']),
    (0, 4, [2], ['a7']),
    (0, 8, [0, 1, 2, 3, 4, 5], []),
    (0, 10, [0, 1, 4, 5], ['a6']),
    (2, 6, [0, 1, 2], []),
    (2, 8, [1], []),
    (2, 10, [2, 3, 4, 6], ['a8']),
    (4, 6, [1], []),
    (1, 3, [0, 1], ['hm']),
    (5, 7, [0, 1], []),
    (1, 5, [0, 1, 2], []),
    (1, 9, [1, 2, 3, 6], []),
    (3, 7, [0, 2], []),
]]
r1 = [(a, b, to_m(inds), recs) for a, b, inds, recs in [
    (7, 3, [2, 4], ['b8']),
    (9, 1, [1, 2, 3, 6], []),
    (9, 5, [0, 1, 2, 4], []),
    (5, 3, [0, 1], ['b7', 'b8', 'hm']),
    (9, 7, [1], []),
    (4, 0, [1, 2], []),
    (6, 2, [2], ['hm']),
    (4, 2, [1], ['b6']),
    (8, 0, [1, 2, 3, 6], []),
    (8, 6, [0, 1], []),
    (10, 0, [0, 1, 5, 6], ['b2', 'b8']),
    (10, 2, [0, 2, 3], ['b8', 'hm']),
    (2, 1, [0, 5], []),
    (4, 5, [0, 6], ['hm']),
    (6, 9, [0], []),
    (8, 7, [0], []),
    (10, 3, [0], ['b7', 'b8', 'hm']),
]]

# Basis of q wires AFTER erase('p9'): q1, q2, q4, q5=Q5, q6, q7=Q7, q8!
Q5 = P10[5] ^ P10[3]; Q7 = P10[7] ^ P10[3]; Q9 = P10[9] ^ P10[3]
POST_P9_BASIS = [("q1", P10[1]), ("q2", P10[2]), ("q4", P10[4]), ("q5", Q5), ("q6", P10[6]), ("q7", Q7), ("q8", P10[8])]
POST_P9_SPAN = {}
for msk in range(1 << len(POST_P9_BASIS)):
    val = 0; nms = []
    for i, (nm, v) in enumerate(POST_P9_BASIS):
        if (msk >> i) & 1:
            val ^= v; nms.append(nm)
    POST_P9_SPAN[val] = nms

def main():
    rng = np.random.default_rng(77)
    xs_list = [np.arange(1, 256, dtype=np.int64)]
    for k in range(0, 7):
        lo = 1 << (20 - 2 * k); hi = min(3133453, 1 << (22 - 2 * k))
        xs_list.append(rng.integers(lo, hi, size=400, dtype=np.int64))
    xs = np.unique(np.concatenate(xs_list))
    ki = np.array([9 if xv <= 15 else (22 - int(xv).bit_length()) // 2 for xv in xs], dtype=np.int64)
    Xin = np.array([((xs << (2 * ki)) >> b) & 1 for b in range(22)], dtype=np.uint8)
    Xout = np.array([(xs >> b) & 1 for b in range(22)], dtype=np.uint8)
    Pb = {j: (ki >= j).astype(np.uint8) for j in range(1, 10)}

    # Check exact care-mask for EVERY switch in r0 and r1 (in reverse order 16..0)!
    # A class k is a DON'T-CARE for switch i iff cur[ya] == cur[yb] for ALL x in class k!
    for lane, rt in [(0, r0), (1, r1)]:
        print(f"=== Lane {lane} switch care-masks & post-p9 availability ===")
        cur = Xin.copy()
        for i in range(16, -1, -1):
            a, b, m, recs = rt[i]
            ya, yb = 2 * a + lane, 2 * b + lane
            diff = cur[ya] ^ cur[yb]
            care = 0
            for k in range(10):
                if np.any(diff[ki == k]):
                    care |= (1 << k)
            # Check if ANY mask m2 in POST_P9_SPAN agrees with m on all care bits!
            matches = [nms for m2, nms in POST_P9_SPAN.items() if ((m2 ^ m) & care) == 0]
            # Update cur
            fire = ((m >> ki) & 1).astype(np.uint8)
            d = fire & diff
            cur[ya] ^= d; cur[yb] ^= d
            print(f"  L{lane}[{i:2d}] ({a:2d},{b:2d}) m={m:010b} care={care:010b} recs={str(recs):22s} post_p9_ctrl={matches[0] if matches else 'NONE'}")

    # NOW CHECK: In lane 1, i=11..5 are EVEN indices {0,2,4,6,8,10} and i=4..0 are ODD indices {1,3,5,7,9}!
    # So ANY suffix of {11, 10, 9, 8, 7, 6, 5} (i.e. {10,9,8,7,6,5}, or {11,10,9,8,7,6,5}) commutes 100% with i=4..0!
    # CHECK: What if we postpone i=10 (or i=10,9,8,7,6,5) until AFTER erase('p9')?!
    # Wait: first check if i=10's care mask allows a post-p9 control!
    # AND ALSO check: what if we postpone i=10,9,8,7,6,5 AFTER erase('p9') — does p9 STILL erase for 0 T (without b8 recording i=10)?!
    print("\n=== Checking if postponing lane-1 {10,9,8,7,6,5} (or {11..5}) keeps p9/a8 deg2! ===")
    def pack(a): return int.from_bytes(np.packbits(a, bitorder="little"), "little")
    ONE = (1 << len(xs)) - 1
    def check_deg2(pvecs, xcur, aux_list, target):
        pk = [pack(v) for v in (pvecs + [xcur[b] for b in range(22)] + aux_list)]
        bas = {}
        def add(w):
            while w:
                p = w.bit_length() - 1
                if p not in bas: bas[p] = w; return
                w ^= bas[p]
        add(ONE)
        for w in pk: add(w)
        for i in range(len(pk)):
            for j in range(i + 1, len(pk)):
                add(pk[i] & pk[j])
        z = pack(target)
        while z:
            p = z.bit_length() - 1
            if p not in bas: return False
            z ^= bas[p]
        return True

    # Run lane 0 (postponing i=4) and lane 1 (postponing various subsets of {11..5})!
    def sim_cut(post0, post1):
        cur = Xin.copy()
        d0 = {}; d1 = {}
        for i in range(16, -1, -1):
            if i in post0: continue
            a, b, m, _ = r0[i]
            d = ((m >> ki) & 1).astype(np.uint8) & (cur[2*a] ^ cur[2*b])
            d0[i] = d; cur[2*a] ^= d; cur[2*b] ^= d
        for i in range(16, -1, -1):
            if i in post1: continue
            a, b, m, _ = r1[i]
            d = ((m >> ki) & 1).astype(np.uint8) & (cur[2*a+1] ^ cur[2*b+1])
            d1[i] = d; cur[2*a+1] ^= d; cur[2*b+1] ^= d
        return cur, d0, d1

    Q5_b = Pb[5]^Pb[3]; Q7_b = Pb[7]^Pb[3]; Q9_b = Pb[9]^Pb[3]
    p_for_p9 = [Pb[2], Pb[4], Q5_b, Pb[6], Q7_b, Pb[8]]  # note: P1 = 1^X[20]^X[21] is affine in X!

    # Test postponing r1[10] (so b2 is NOT needed before p9 -> 6 aux wires -> 35Q!!)
    # Wait: if r1[10] is postponed, what switches MUST also be postponed because they share vertices (10, 0)?
    # i=10 is (10, 0). i=9 is (8, 6) [disjoint!]. i=8 is (8, 0) [shares 0!]. i=7 is (4, 2) [disjoint!].
    # i=6 is (6, 2) [disjoint!]. i=5 is (4, 0) [shares 0!].
    # So postponing {10, 8, 7, 6, 5} (or {10, 9, 8, 7, 6, 5}) is 100% legal!
    for post1 in [
        (7, 6, 5),
        (8, 7, 6, 5),
        (10, 8, 7, 6, 5),
        (10, 9, 8, 7, 6, 5),
        (11, 10, 9, 8, 7, 6, 5),
    ]:
        cur, d0, d1 = sim_cut((4,), post1)
        # Check exact aux at this cut (using skip's records restricted to executed switches!)
        aux_v = {}
        for k in ('a6', 'a7', 'a8', 'hm', 'b7', 'b8'):
            v = np.zeros(len(xs), dtype=np.uint8)
            for i, (_, _, _, recs) in enumerate(r0):
                if i not in (4,) and k in recs: v ^= d0[i]
            for i, (_, _, _, recs) in enumerate(r1):
                if i not in post1 and k in recs: v ^= d1[i]
            aux_v[k] = v
        aux_v['b8'] ^= cur[7]  # c.cx(X[7], aux['b8'])
        # Check if Q9 ^ P1 is deg2 in (q2,4,5,6,7,8, cur, aux_v)!
        ok_p9 = check_deg2(p_for_p9, cur, list(aux_v.values()), Q9_b ^ Pb[1])
        ok_a8 = check_deg2([Pb[1]] + p_for_p9, cur, [aux_v[k] for k in ('a6','a7','hm','b7','b8')], aux_v['a8'])
        # Also check with b8 modified (e.g. WITHOUT b8 recording i=10,11? already excluded!)
        print(f"  post1={str(post1):22s}: p9_deg2={ok_p9}, a8_deg2={ok_a8}")

    # ALSO CHECK: What if we don't allocate a6 until AFTER p9?!
    # Wait: in r0, a6 is ONLY recorded at i=7 (0, 10) and i=4 (8, 9).
    # Can i=7 (0, 10) be postponed? i=6 is (0, 8), i=5 is (0, 4), i=0 is (0, 7).
    # What about a7? ONLY recorded at i=5 (0, 4)!
    # WAIT A SECOND!! WHAT ABOUT COMPUTING a6 OR a7 OR b2 WITH ZERO EXTRA LIVE WIRES?!
    # Look at aux = ('a6', 'a7', 'a8', 'b2', 'hm', 'b7', 'b8')!
    # CHECK: In skip's norm_root.py, when are each of those 7 wires FIRST written during reverse shift?!
    #   r0 runs 16..0, THEN r1 runs 16..0!
    #   In r0: i=12 writes hm; i=10 writes a8; i=7 writes a6; i=5 writes a7; i=3 writes a8!
    #   In r1: i=16 writes b7, b8, hm; i=13 writes hm; i=11 writes b8, hm; i=10 writes b2, b8; i=3 writes b7, b8, hm; i=0 writes b8!
    #   WAIT A SECOND!! Is ANY linear combination of (a6, a7, a8, b2, hm, b7, b8) ALREADY EQUAL to 0 or X or U?!
    print("\n=== Checking linear dependencies among skip's 7 aux wires at p9 cut! ===")
    cur, d0, d1 = sim_cut((4,), (7, 6, 5))
    aux_names = ('a6', 'a7', 'a8', 'b2', 'hm', 'b7', 'b8')
    aux_v = {}
    for k in aux_names:
        v = np.zeros(len(xs), dtype=np.uint8)
        for i, (_, _, _, recs) in enumerate(r0):
            if i != 4 and k in recs: v ^= d0[i]
        for i, (_, _, _, recs) in enumerate(r1):
            if i not in (7, 6, 5) and k in recs: v ^= d1[i]
        aux_v[k] = v
    aux_v['b8'] ^= cur[7]
    # Check if ANY of the 7 aux wires is in deg1(U, cur, other 6 aux) or deg2(U, cur, other 6 aux)!
    U_all = [Pb[1], Pb[2], Pb[4], Q5_b, Pb[6], Q7_b, Pb[8], Q9_b]
    for k in aux_names:
        others = [aux_v[j] for j in aux_names if j != k]
        # Linear check:
        pk = [pack(v) for v in (U_all + [cur[b] for b in range(22)] + others)]
        bas = {}
        for w in [ONE] + pk:
            t = w
            while t:
                p = t.bit_length() - 1
                if p not in bas: bas[p] = t; break
                t ^= bas[p]
        z = pack(aux_v[k])
        while z:
            p = z.bit_length() - 1
            if p not in bas: break
            z ^= bas[p]
        print(f"  {k:4s}: in_deg1(U,X,other6)={z==0}")
    # Also check: BEFORE running r1, after r0 finishes (leaving a6, a7, a8, hm live), can we ALREADY erase something?!
    # No, Q9 needs b8 from r1!
    # WAIT: What if we run r1 FIRST (so b2, b7, b8, hm are live = 4 aux), then r0 (a6, a7, a8 = +3 -> still 7)!
    # UNLESS we erase one of {q9, ...} mid-r0!
    # CHECK: After r1 finishes AND r0 runs 16..6 (stopping BEFORE i=5 which writes a7!!), are p9 and a8 ALREADY ready?!
    # WAIT A SECOND!! STOP EVERYTHING!!
    # Look at r0 indices 5, 4, 3, 2, 1, 0:
    #   i=5: (0, 4) -> writes a7 (the ONLY switch that writes a7!!)
    #   i=4: (8, 9) -> ALREADY POSTPONED!!
    #   i=3: (6, 1) -> writes a8!
    #   i=2: (4, 3) -> []
    #   i=1: (2, 5) -> []
    #   i=0: (0, 7) -> []
    # WAIT A SECOND!! DOES i=5 (0, 4) COMMUTE WITH i=3 (6, 1) AND i=1 (2, 5)?! YES!!
    # IT ONLY CONFLICTS WITH i=2 (4, 3) AND i=0 (0, 7)!!
    # SO WE CAN RUN: r0[16..6], r0[3], r0[1], THEN ALL OF r1 (except 7,6,5)!!
    # AT THAT POINT: a8, b8, b2, b7, hm, a6 ARE LIVE (ONLY 6 AUX WIRES!! a7 HAS NOT BEEN ALLOCATED YET!!),
    # AND ONLY r0[5, 4, 2, 0] ARE POSTPONED!!
    # CHECK IF p9 IS STILL DEG2 AT THAT CUT AND IF r0[5, 2, 0] HAVE POST-p9 CONTROLS!!
    print("\n=== WHOA!! CHECKING POSTPONING r0[5, 4, 2, 0] (NO a7 ALLOCATED BEFORE p9 -> 35Q!!) ===")
    cur2, d0_2, d1_2 = sim_cut((5, 4, 2, 0), (7, 6, 5))
    # Verify running r0[5, 2, 0] then r0[4] after cur2 gives exact Xout (modulo r1[7,6,5])!
    chk_cur = cur2.copy()
    for i in (5, 4, 2, 0):
        a, b, m, _ = r0[i]
        d = ((m >> ki) & 1).astype(np.uint8) & (chk_cur[2*a] ^ chk_cur[2*b])
        chk_cur[2*a] ^= d; chk_cur[2*b] ^= d
    for i in (7, 6, 5):
        a, b, m, _ = r1[i]
        d = ((m >> ki) & 1).astype(np.uint8) & (chk_cur[2*a+1] ^ chk_cur[2*b+1])
        chk_cur[2*a+1] ^= d; chk_cur[2*b+1] ^= d
    ok_comm = all(np.array_equal(chk_cur[b], Xout[b]) for b in range(22))
    print(f"  Commutation of postponing r0[(5,4,2,0)] & r1[(7,6,5)]: {ok_comm}")
    # Check care masks of r0[5], r0[2], r0[0] at that cut!
    tmp = cur2.copy()
    for i in (5, 2, 0):
        a, b, m, recs = r0[i]
        diff = tmp[2*a] ^ tmp[2*b]
        care = sum((1 << k) for k in range(10) if np.any(diff[ki == k]))
        matches = [nms for m2, nms in POST_P9_SPAN.items() if ((m2 ^ m) & care) == 0]
        fire = ((m >> ki) & 1).astype(np.uint8)
        d = fire & diff; tmp[2*a] ^= d; tmp[2*b] ^= d
        print(f"    postponed r0[{i}] ({a},{b}) m={m:010b} care={care:010b} post_p9_ctrl={matches[0] if matches else 'NONE'}")

if __name__ == "__main__":
    main()
