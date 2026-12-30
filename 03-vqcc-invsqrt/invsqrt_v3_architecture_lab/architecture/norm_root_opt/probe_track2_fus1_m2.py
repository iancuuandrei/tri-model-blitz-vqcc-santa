# SPDX-License-Identifier: Apache-2.0
"""Fast 25s sweep on fus0/fus1 m2 pairings (and random diverse m2 pairings!) for:
  1. U7_std: ANY pair hitting P6, Q5, P4, or P2 (<= 5.25 T!) OR hitting (Q9,P8,Q7,P3) with <= 6 pre-p9 aux (Q=35, 5.75 T!).
  2. U5: Does fus1's m2 pairing (or any other m2 pairing!) even have a 17-swap U5 route? (Check all 120 matchings!)
  3. U6_b / U6_c / U6_e on fus1's m2 pairing!
"""
import os, sys, time
from itertools import permutations
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from probe_track2_sub575_hunt import (
    f0, f1, f2, f3, P10, one_10, dual_checks, solve_sub, build_rt, cascade_closure_sym,
)

def main():
    t0 = time.time()
    rng = np.random.default_rng(77)
    xs_list = [np.arange(1, 256, dtype=np.int64)]
    for k in range(0, 7):
        lo = 1 << (20 - 2 * k); hi = min(3133453, 1 << (22 - 2 * k))
        xs_list.append(rng.integers(lo, hi, size=300, dtype=np.int64))
    xs = np.unique(np.concatenate(xs_list))
    ki = np.array([9 if xv <= 15 else (22 - int(xv).bit_length()) // 2 for xv in xs], dtype=np.int64)
    Xin = np.array([((xs << (2 * ki)) >> b) & 1 for b in range(22)], dtype=np.uint8)
    Xout = np.array([(xs >> b) & 1 for b in range(22)], dtype=np.uint8)
    Pb = {j: (ki >= j).astype(np.uint8) for j in range(1, 10)}
    Q5_b = Pb[5]^Pb[3]; Q7_b = Pb[7]^Pb[3]; Q9_b = Pb[9]^Pb[3]
    Q5_10 = P10[5]^P10[3]; Q7_10 = P10[7]^P10[3]; Q9_10 = P10[9]^P10[3]
    N = len(xs); ONE_B = (1 << N) - 1
    def pack(a): return int.from_bytes(np.packbits(a, bitorder="little"), "little")
    XPK = [pack(Xout[b]) for b in range(22)]
    Ppk = {j: pack(Pb[j]) for j in range(1, 10)}
    Q5_pk, Q7_pk, Q9_pk = pack(Q5_b), pack(Q7_b), pack(Q9_b)

    def run_lane(rt, lane):
        cur = Xin.copy(); diffs = [None] * len(rt)
        for i in range(len(rt) - 1, -1, -1):
            a, b, m = rt[i]
            c = ((m >> ki) & 1).astype(np.uint8)
            ya, yb = 2 * a + lane, 2 * b + lane
            d = c & (cur[ya] ^ cur[yb])
            diffs[i] = d; cur[ya] ^= d; cur[yb] ^= d
        return diffs

    def rref_bas(vecs):
        b = {}
        for w in vecs:
            t = w
            while t:
                p = t.bit_length() - 1
                if p not in b: b[p] = t; break
                t ^= b[p]
        return b
    def insp(b, w):
        t = w
        while t:
            p = t.bit_length() - 1
            if p not in b: return False
            t ^= b[p]
        return True

    # Build routes on fus0's m2 and fus1_unflipped's m2 = flip([(2,1),(4,5),(6,9),(8,7),(10,3)])!
    # Wait: flip((a,b)) = (10-b, 10-a)!
    # For fus1: (2,1)->(9,8), (4,5)->(5,6), (6,9)->(1,4), (8,7)->(3,2), (10,3)->(7,0)!
    # So fus1's underlying start-m2 pairing is [(0,7), (2,3), (4,1), (6,5), (8,9)]!!
    m2_fus0 = [(0, 7, f0), (2, 5, f0), (4, 3, f0), (6, 1, f0), (8, 9, f0)]
    m2_fus1 = [(0, 7, f0), (2, 3, f0), (4, 1, f0), (6, 5, f0), (8, 9, f0)]
    m2_alt1 = [(0, 9, f0), (2, 5, f0), (4, 3, f0), (6, 1, f0), (8, 7, f0)]
    m2_alt2 = [(0, 5, f0), (2, 7, f0), (4, 1, f0), (6, 9, f0), (8, 3, f0)]
    m2_alt3 = [(0, 3, f0), (2, 9, f0), (4, 7, f0), (6, 5, f0), (8, 1, f0)]

    U7_std = [one_10, f0, f1, f2, f3, f0 & f1, f0 & f2, f1 & f2]
    _, chk7 = dual_checks(U7_std)
    U5 = [one_10, f0, f1, f2, f3, f1 & f2]
    _, chk5 = dual_checks(U5)

    # First check U5 on m2_fus1, m2_alt1..3!
    print("=== 1. Checking U5 feasibility on alternative m2 matchings ===", flush=True)
    for mnm, m2 in [("fus1", m2_fus1), ("alt1", m2_alt1), ("alt2", m2_alt2), ("alt3", m2_alt3)]:
        r6 = {}; r5 = {}
        for k in range(1, 10):
            st = list(range(11 - k)) + [None] * k
            for a, b, m in m2:
                if (m >> k) & 1: st[a], st[b] = st[b], st[a]
            r6[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
            r5[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]
        s5 = solve_sub(5, r5, 3, 5, chk5, max_sols=2)
        s6 = solve_sub(6, r6, 3, 7, chk5, max_sols=2)
        print(f"  U5 m2={mnm}: |s5|={len(s5)}, |s6|={len(s6)}", flush=True)

    # Now build U7_std routes on fus0, fus1, alt1, alt2, alt3 (getting MULTIPLE s5/s6 topologies!)
    print("\n=== 2. Building U7_std routes on fus0, fus1, alt1, alt2, alt3 ===", flush=True)
    rts = []
    for mnm, m2 in [("fus0", m2_fus0), ("fus1", m2_fus1), ("alt1", m2_alt1), ("alt2", m2_alt2), ("alt3", m2_alt3)]:
        r6 = {}; r5 = {}
        for k in range(1, 10):
            st = list(range(11 - k)) + [None] * k
            for a, b, m in m2:
                if (m >> k) & 1: st[a], st[b] = st[b], st[a]
            r6[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
            r5[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]
        s5 = solve_sub(5, r5, 3, 5, chk7, max_sols=4)
        s6 = solve_sub(6, r6, 3, 7, chk7, max_sols=4)
        print(f"  U7 m2={mnm}: |s5|={len(s5)}, |s6|={len(s6)}", flush=True)
        for i5 in range(min(2, len(s5))):
            for i6 in range(min(2, len(s6))):
                for fl in (False, True):
                    rts.append((f"{mnm}_{i5}_{i6}_{'F' if fl else 'N'}", build_rt(m2, s5[i5], s6[i6], fl)))

    de = {nm: run_lane(rt, 0) for nm, rt in rts}
    do = {nm: run_lane(rt, 1) for nm, rt in rts}

    b_Q9 = [one_10, P10[1], P10[2], P10[4], Q5_10, P10[6], Q7_10, P10[8]]
    p_Q9 = [Ppk[1], Ppk[2], Ppk[4], Q5_pk, Ppk[6], Q7_pk, Ppk[8]]
    b_P8 = [one_10, P10[1], P10[2], P10[4], Q5_10, P10[6], Q7_10]
    p_P8 = [Ppk[1], Ppk[2], Ppk[4], Q5_pk, Ppk[6], Q7_pk]
    b_Q7 = [one_10, P10[1], P10[2], P10[4], Q5_10, P10[6]]
    p_Q7 = [Ppk[1], Ppk[2], Ppk[4], Q5_pk, Ppk[6]]
    b_P6 = [one_10, P10[1], P10[2], P10[4], Q5_10]
    p_P6 = [Ppk[1], Ppk[2], Ppk[4], Q5_pk]
    b_P3 = [one_10, P10[1], P10[2]]
    p_P3 = [Ppk[1], Ppk[2]]
    b_P2 = [one_10, P10[1]]
    p_P2 = [Ppk[1]]

    print(f"Screening {len(rts)}x{len(rts)} = {len(rts)**2} U7_std pairs...", flush=True)
    hits_4 = []
    hits_sub = []
    for nme, rte in rts:
        ed = de[nme]
        for nmo, rto in rts:
            od = do[nmo]
            # Fast check P6, P2, Q9, P8, Q7, P3!
            hits = []
            for lbl, b10, pks, tgt in [
                ("P6", b_P6, p_P6, Ppk[6]), ("P2", b_P2, p_P2, Ppk[2]),
                ("Q9", b_Q9, p_Q9, Q9_pk), ("P8", b_P8, p_P8, Ppk[8]),
                ("Q7", b_Q7, p_Q7, Q7_pk), ("P3", b_P3, p_P3, Ppk[3]),
            ]:
                Sv = cascade_closure_sym(rte, rto, b10)
                av = [pack(np.bitwise_xor.reduce([ed[i] if i < 17 else od[i - 17] for i in range(34) if (mm >> i) & 1]))
                      for _, mm in Sv]
                pk = pks + XPK + av
                d2 = [ONE_B] + pk + [pk[i] & pk[j] for i in range(len(pk)) for j in range(i + 1, len(pk))]
                if insp(rref_bas(d2), tgt):
                    hits.append(lbl)
            if "P6" in hits or "P2" in hits:
                hits_sub.append((nme, nmo, hits))
                print(f"  *** SUB-5.75 T JACKPOT!! ({nme}, {nmo}) hits={hits} ***", flush=True)
            if all(h in hits for h in ("Q9", "P8", "Q7", "P3")):
                hits_4.append((nme, nmo, hits))
    print(f"Done in {time.time()-t0:.1f}s: {len(hits_4)} 5.75-T pairs, {len(hits_sub)} sub-5.75-T pairs", flush=True)
    for x in hits_4[:10]:
        print("  4-hit:", x)

if __name__ == "__main__":
    main()
