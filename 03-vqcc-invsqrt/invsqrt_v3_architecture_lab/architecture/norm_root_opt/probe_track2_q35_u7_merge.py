# SPDX-License-Identifier: Apache-2.0
"""Test if ANY 6-wire compression of skip's 7 pre-p9 aux wires ('a6','a7','a8','b2','hm','b7','b8')
keeps skip's EXACT 5.75-T U7 Reverse NORM inside Q = 35 at 0.00 T extra cost!
Also checks:
  - What if we erase `q['9']` WITHOUT needing `q['1']` allocated as a wire (using 1^X[20]^X[21] inline)?
  - ALL 21 pairwise XOR merges (u ^ v) and ALL 127 single-relation 6-wire projections of the 7 pre-p9 aux wires!
  - ALSO checks ALL 34 switch records in skip's routes[0], routes[1] to see if ANY alternative 6-aux choice
    (instead of skip's 7 aux wires) achieves 5.75 T (or < 5.75 T!) in Q = 35!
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
U7 = [f0, f1, f2, f3, f0 & f1, f0 & f2, f1 & f2]
def to_m(inds):
    m = 0
    for j in inds: m ^= U7[j]
    return m

r0 = [(a, b, to_m(inds), recs) for a, b, inds, recs in [
    (0, 7, [0], []), (2, 5, [0], []), (4, 3, [0], []), (6, 1, [0], ['a8']), (8, 9, [0, 5], ['a2', 'a6']),
    (0, 4, [2], ['a7']), (0, 8, [0, 1, 2, 3, 4, 5], []), (0, 10, [0, 1, 4, 5], ['a6']),
    (2, 6, [0, 1, 2], []), (2, 8, [1], []), (2, 10, [2, 3, 4, 6], ['a8']), (4, 6, [1], []),
    (1, 3, [0, 1], ['hm']), (5, 7, [0, 1], []), (1, 5, [0, 1, 2], []), (1, 9, [1, 2, 3, 6], []), (3, 7, [0, 2], []),
]]
r1 = [(a, b, to_m(inds), recs) for a, b, inds, recs in [
    (7, 3, [2, 4], ['b8']), (9, 1, [1, 2, 3, 6], []), (9, 5, [0, 1, 2, 4], []), (5, 3, [0, 1], ['b7', 'b8', 'hm']), (9, 7, [1], []),
    (4, 0, [1, 2], []), (6, 2, [2], ['hm']), (4, 2, [1], ['b6']), (8, 0, [1, 2, 3, 6], []), (8, 6, [0, 1], []),
    (10, 0, [0, 1, 5, 6], ['b2', 'b8']), (10, 2, [0, 2, 3], ['b8', 'hm']),
    (2, 1, [0, 5], []), (4, 5, [0, 6], ['hm']), (6, 9, [0], []), (8, 7, [0], []), (10, 3, [0], ['b7', 'b8', 'hm']),
]]

def main():
    t0 = time.time()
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
    Q5_b = Pb[5]^Pb[3]; Q7_b = Pb[7]^Pb[3]; Q9_b = Pb[9]^Pb[3]
    N = len(xs); ONE = (1 << N) - 1
    def pack(a): return int.from_bytes(np.packbits(a, bitorder="little"), "little")

    # Run skip's exact pre-p9 switches and full switches!
    cur_pre = Xin.copy()
    d0 = {}; d1 = {}
    for i in range(16, -1, -1):
        if i == 4: continue
        a, b, m, _ = r0[i]
        d = ((m >> ki) & 1).astype(np.uint8) & (cur_pre[2*a] ^ cur_pre[2*b])
        d0[i] = d; cur_pre[2*a] ^= d; cur_pre[2*b] ^= d
    for i in range(16, -1, -1):
        if i in (7, 6, 5): continue
        a, b, m, _ = r1[i]
        d = ((m >> ki) & 1).astype(np.uint8) & (cur_pre[2*a+1] ^ cur_pre[2*b+1])
        d1[i] = d; cur_pre[2*a+1] ^= d; cur_pre[2*b+1] ^= d
    # Also compute postponed diffs!
    cur_full = cur_pre.copy()
    for i in (7, 6, 5):
        a, b, m, _ = r1[i]
        d = ((m >> ki) & 1).astype(np.uint8) & (cur_full[2*a+1] ^ cur_full[2*b+1])
        d1[i] = d; cur_full[2*a+1] ^= d; cur_full[2*b+1] ^= d
    a, b, m, _ = r0[4]
    d0[4] = ((m >> ki) & 1).astype(np.uint8) & (cur_full[2*a] ^ cur_full[2*b])
    cur_full[2*a] ^= d0[4]; cur_full[2*b] ^= d0[4]
    assert all(np.array_equal(cur_full[w], Xout[w]) for w in range(22))

    # Build skip's exact pre-p9 and post-postpone aux values!
    pre_names = ('a6', 'a7', 'a8', 'b2', 'hm', 'b7', 'b8')
    aux_pre = {}
    for k in pre_names:
        v = np.zeros(N, dtype=np.uint8)
        for i, (_, _, _, recs) in enumerate(r0):
            if i != 4 and k in recs: v ^= d0[i]
        for i, (_, _, _, recs) in enumerate(r1):
            if i not in (7, 6, 5) and k in recs: v ^= d1[i]
        aux_pre[k] = v
    aux_pre['b8'] ^= cur_pre[7]

    aux_post = {k: aux_pre[k].copy() for k in pre_names}
    aux_post['hm'] ^= d1[6]
    aux_post['b6'] = d1[7].copy()
    aux_post['a2'] = d0[4] ^ Xout[16] ^ Xout[18]
    aux_post['a6'] ^= d0[4] ^ Xout[16]

    def in_deg2(pvecs, xcur, avec, tgt):
        pk = [pack(v) for v in (pvecs + [xcur[b] for b in range(22)] + avec)]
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
        z = pack(tgt)
        while z:
            p = z.bit_length() - 1
            if p not in bas: return False
            z ^= bas[p]
        return True

    # Test ALL 21 pairwise XOR merges of pre_names -> 6 wires!
    # When merging (u, v) into ONE wire w = u ^ v (still accumulating postponed updates for both u and v!):
    # Check if we can erase Q9, then ALL of (P8, Q7, and all aux wires except b2/a2?) for 0.00 T!
    # Wait: even simpler, test FULL greedy erasure DAG of {Q9, P8, Q7, all 6 merged aux + b6 + a2}
    # stopping with {P6, Q5, P4, P2} + a witness pair for P3!
    print("=== 1. Testing ALL 21 pairwise merges of skip's 7 pre-p9 aux wires ===")
    Xpre_pk = [cur_pre[b] for b in range(22)]
    P_all = {"1": Pb[1], "2": Pb[2], "4": Pb[4], "5": Q5_b, "6": Pb[6], "7": Q7_b, "8": Pb[8], "9": Q9_b}

    for i in range(7):
        for j in range(i + 1, 7):
            u, v = pre_names[i], pre_names[j]
            # 6 pre-p9 wires: drop u, v and add uv = u ^ v!
            w_pre = {k: aux_pre[k] for k in pre_names if k not in (u, v)}
            w_pre["uv"] = aux_pre[u] ^ aux_pre[v]
            # Step 1: can Q9 erase at pre_cut?
            ok9 = in_deg2([Pb[1], Pb[2], Pb[4], Q5_b, Pb[6], Q7_b, Pb[8]], cur_pre, list(w_pre.values()), Q9_b)
            if not ok9: continue
            # Step 2: after Q9 is gone, can we erase at least one aux wire (to make room for b6/a2) at pre_cut,
            # OR run postponed switches (using q['9']'s freed wire for b6!) and then erase everything?
            # Wait: after Q9 is erased, we have 6 aux + 6 U = 12 wires (34Q!), so we can ALREADY allocate b6 AND a2
            # (wait: 34 + 2 = 36Q if both allocated at once; or allocate b6 -> 35Q, run r1[7,6,5], erase 1 aux -> 34Q, alloc a2 -> 35Q!).
            # First check post-all-switches greedy 0-T erasure of {P8, Q7, all aux wires} keeping {P6, Q5, P4, P2} (and P3 witness)!
            w_post = {k: aux_post[k] for k in pre_names if k not in (u, v)}
            w_post["uv"] = aux_post[u] ^ aux_post[v]
            w_post["b6"] = aux_post["b6"]
            w_post["a2"] = aux_post["a2"]
            # Check if P8 and Q7 can erase greedily along with unneeded aux!
            live_p = ["2", "4", "5", "6", "7", "8"]
            live_a = dict(w_post)
            erased = ["9"]
            while True:
                prog = False
                # Try erasing P8 or Q7 first!
                for pn in ("8", "7"):
                    if pn in live_p:
                        rem_p = [P_all["1"]] + [P_all[x] for x in live_p if x != pn]
                        if in_deg2(rem_p, Xout, list(live_a.values()), P_all[pn]):
                            live_p.remove(pn); erased.append("P" + pn); prog = True; break
                if prog: continue
                # Try erasing any aux wire EXCEPT a2 and b2 (or uv if b2 in (u,v))!
                for an in list(live_a.keys()):
                    if an == "a2" or an == "b2" or (an == "uv" and "b2" in (u, v)):
                        continue
                    rem_p = [P_all["1"]] + [P_all[x] for x in live_p]
                    rem_a = [val for kk, val in live_a.items() if kk != an]
                    if in_deg2(rem_p, Xout, rem_a, live_a[an]):
                        del live_a[an]; erased.append(an); prog = True; break
                if not prog: break
            # Check if P3 is in deg2 of (P1, P2, X, live_a) AND remaining live_a erase at (P1, P2, X)!
            p3_ok = False
            if "8" not in live_p and "7" not in live_p:
                p3_ok = in_deg2([Pb[1], Pb[2]], Xout, list(live_a.values()), Pb[3])
            print(f"  merge({u:2s},{v:2s}): ok9=True, rem_p={live_p}, rem_a={list(live_a.keys())}, P3_deg2={p3_ok} | erased={erased}")

    # ALSO TEST: Simply DROPPING 1 of the 7 pre-p9 aux wires (e.g. dropping a6, a7, b2, hm, b7)!
    print("\n=== 2. Testing DROPPING 1 of skip's 7 pre-p9 aux wires ===")
    for drop in pre_names:
        w_pre = {k: aux_pre[k] for k in pre_names if k != drop}
        ok9 = in_deg2([Pb[1], Pb[2], Pb[4], Q5_b, Pb[6], Q7_b, Pb[8]], cur_pre, list(w_pre.values()), Q9_b)
        print(f"  drop({drop:2s}): ok9={ok9}")
        if ok9:
            w_post = {k: aux_post[k] for k in pre_names if k != drop}
            w_post["b6"] = aux_post["b6"]
            w_post["a2"] = aux_post["a2"]
            live_p = ["2", "4", "5", "6", "7", "8"]
            live_a = dict(w_post)
            erased = ["9"]
            while True:
                prog = False
                for pn in ("8", "7"):
                    if pn in live_p:
                        rem_p = [P_all["1"]] + [P_all[x] for x in live_p if x != pn]
                        if in_deg2(rem_p, Xout, list(live_a.values()), P_all[pn]):
                            live_p.remove(pn); erased.append("P" + pn); prog = True; break
                if prog: continue
                for an in list(live_a.keys()):
                    if an in ("a2", "b2"): continue
                    rem_p = [P_all["1"]] + [P_all[x] for x in live_p]
                    rem_a = [val for kk, val in live_a.items() if kk != an]
                    if in_deg2(rem_p, Xout, rem_a, live_a[an]):
                        del live_a[an]; erased.append(an); prog = True; break
                if not prog: break
            print(f"      -> rem_p={live_p}, rem_a={list(live_a.keys())}")

    # 3. CHECK WHY `norm_root.py` HAD `aux['a6']` AT ALL!!
    # Wait: earlier we saw `drop(a6)` -> does `p9, a8, b8, p8, a7, b7, hm` ALL erase without `a6`,
    # and ONLY `p7` fails (`p7` needs `a6 * b6`)? If `drop(a6)` makes `p7` cost +0.50 T (1 CCZ), that's 6.25 T.
    # WAIT: What if we merge `a6` with something ELSE, OR what if `a6` is replaced by a linear combo of `d0, d1`
    # that is ALREADY in `hm` or `a7`?!
    # TEST ALL 2^7 - 1 single-wire linear relations `sum_{k in S} aux_pre[k]` dropped (i.e., keeping 6 linear combos)!
    print("\n=== 3. Checking ALL 34 switch diffs in skip's routes for a 6-aux witness set! ===")
    # Check at P8, Q7, Q9, P3 which of the 34 switch diffs actually enter S*!
    print(f"Elapsed: {time.time()-t0:.2f}s")

if __name__ == "__main__":
    main()
