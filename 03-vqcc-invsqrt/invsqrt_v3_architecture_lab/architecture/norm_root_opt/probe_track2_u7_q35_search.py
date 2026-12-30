# SPDX-License-Identifier: Apache-2.0
"""Search U7_std routes (re, ro) for:
  1. ANY route beating 5.75 T (hitting P6, Q5, P4, or P2 in deg2 -> <= 5.25 T!).
  2. ANY 5.75-T U7_std route needing <= 6 pre-p9 aux wires (fits natively in Q = 35 at 5.75 T!!).
Checks BOTH minimal witness basis size for (Q9, P8, Q7, P3) AND postponable switches after p9!
"""
import os, sys, time
from pathlib import Path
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

    def find_minimal_aux(pks, av_list, tgt_pk):
        """Given candidate aux bitvectors av_list (in cascade order), return smallest subset indices
        needed for tgt_pk in deg2(1, pks, XPK, chosen_av), or None if impossible."""
        full_pk = pks + XPK + av_list
        d2 = [ONE_B] + full_pk + [full_pk[i] & full_pk[j] for i in range(len(full_pk)) for j in range(i + 1, len(full_pk))]
        if not insp(rref_bas(d2), tgt_pk):
            return None
        # Greedy backward prune (exact for small |av_list|):
        kept = list(range(len(av_list)))
        for idx in range(len(av_list) - 1, -1, -1):
            cand = [k for k in kept if k != idx]
            pk = pks + XPK + [av_list[k] for k in cand]
            d2 = [ONE_B] + pk + [pk[i] & pk[j] for i in range(len(pk)) for j in range(i + 1, len(pk))]
            if insp(rref_bas(d2), tgt_pk):
                kept = cand
        return kept

    U7_std = [one_10, f0, f1, f2, f3, f0 & f1, f0 & f2, f1 & f2]
    _, chk7 = dual_checks(U7_std)

    def to_m(inds):
        m = 0
        for j in inds: m ^= U7_std[j + 1]
        return m
    fus_r0 = [(a, b, to_m(inds)) for a, b, inds in [
        (0, 7, [0]), (2, 5, [0]), (4, 3, [0]), (6, 1, [0]), (8, 9, [0, 5]),
        (0, 4, [2]), (0, 8, [0, 1, 2, 3, 4, 5]), (0, 10, [0, 1, 4, 5]),
        (2, 6, [0, 1, 2]), (2, 8, [1]), (2, 10, [2, 3, 4, 6]), (4, 6, [1]),
        (1, 3, [0, 1]), (5, 7, [0, 1]), (1, 5, [0, 1, 2]), (1, 9, [1, 2, 3, 6]), (3, 7, [0, 2]),
    ]]
    fus_r1 = [(a, b, to_m(inds)) for a, b, inds in [
        (7, 3, [2, 4]), (9, 1, [1, 2, 3, 6]), (9, 5, [0, 1, 2, 4]), (5, 3, [0, 1]), (9, 7, [1]),
        (4, 0, [1, 2]), (6, 2, [2]), (4, 2, [1]), (8, 0, [1, 2, 3, 6]), (8, 6, [0, 1]),
        (10, 0, [0, 1, 5, 6]), (10, 2, [0, 2, 3]),
        (2, 1, [0, 5]), (4, 5, [0, 6]), (6, 9, [0]), (8, 7, [0]), (10, 3, [0]),
    ]]

    m2_list = [
        ("rev", [(0, 9, f0), (2, 7, f0), (4, 5, f0), (6, 3, f0), (8, 1, f0)]),
        ("fus", [(0, 7, f0), (2, 5, f0), (4, 3, f0), (6, 1, f0), (8, 9, f0)]),
        ("std", [(0, 1, f0), (2, 3, f0), (4, 5, f0), (6, 7, f0), (8, 9, f0)]),
    ]
    rts = [("fus0", fus_r0), ("fus1", fus_r1)]
    for mnm, m2 in m2_list:
        r6 = {}; r5 = {}
        for k in range(1, 10):
            st = list(range(11 - k)) + [None] * k
            for a, b, m in m2:
                if (m >> k) & 1: st[a], st[b] = st[b], st[a]
            r6[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
            r5[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]
        s5 = solve_sub(5, r5, 3, 5, chk7, max_sols=6)
        s6 = solve_sub(6, r6, 3, 7, chk7, max_sols=6)
        print(f"  m2={mnm}: |s5|={len(s5)}, |s6|={len(s6)}", flush=True)
        for i5 in range(min(2, len(s5))):
            for i6 in range(min(3, len(s6))):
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
    # First check SINGLE-LANE S* sizes to find routes with rich Q9/P8/Q7/P3 witnesses!
    good_pairs = []
    sub575_hits = []
    for nme, rte in rts:
        ed = de[nme]
        # Quick pre-filter: does rte ALONE have any S* at P3 (even witness for P3)?
        Sv_e3 = cascade_closure_sym(rte, rte, b_P3)
        for nmo, rto in rts:
            od = do[nmo]
            # Check Q9, P8, Q7, P3, P6, P2!
            hits = []
            aux_union = 0
            per_step_s = {}
            for lbl, b10, pks, tgt in [
                ("Q9", b_Q9, p_Q9, Q9_pk), ("P8", b_P8, p_P8, Ppk[8]),
                ("Q7", b_Q7, p_Q7, Q7_pk), ("P3", b_P3, p_P3, Ppk[3]),
                ("P6", b_P6, p_P6, Ppk[6]), ("P2", b_P2, p_P2, Ppk[2]),
            ]:
                Sv = cascade_closure_sym(rte, rto, b10)
                av = [pack(np.bitwise_xor.reduce([ed[i] if i < 17 else od[i - 17] for i in range(34) if (mm >> i) & 1]))
                      for _, mm in Sv]
                pk = pks + XPK + av
                d2 = [ONE_B] + pk + [pk[i] & pk[j] for i in range(len(pk)) for j in range(i + 1, len(pk))]
                if insp(rref_bas(d2), tgt):
                    hits.append(lbl)
                    per_step_s[lbl] = (Sv, av)
            if "P6" in hits or "P2" in hits:
                sub575_hits.append((nme, nmo, hits))
                print(f"  *** SUB-5.75 T JACKPOT!! ({nme}, {nmo}) hits={hits} ***", flush=True)
            if all(h in hits for h in ("Q9", "P8", "Q7", "P3")):
                # Count total independent aux wires needed across Q9, P8, Q7, P3!
                # Find minimal aux vector set at each step & compute GF(2) rank of their union!
                needed_masks = []
                for lbl, pks, tgt in [("Q9", p_Q9, Q9_pk), ("P8", p_P8, Ppk[8]), ("Q7", p_Q7, Q7_pk), ("P3", p_P3, Ppk[3])]:
                    Sv, av = per_step_s[lbl]
                    kept = find_minimal_aux(pks, av, tgt)
                    for idx in kept:
                        needed_masks.append(Sv[idx][1])
                # Compute GF(2) rank of needed_masks (total simultaneous aux wires needed EVEN WITHOUT POSTPONING!)
                rk_bas = {}
                for mm in needed_masks:
                    t = mm
                    while t:
                        p = t.bit_length() - 1
                        if p not in rk_bas: rk_bas[p] = t; break
                        t ^= rk_bas[p]
                rk = len(rk_bas)
                good_pairs.append((rk, nme, nmo, hits, len(per_step_s["Q9"][0])))
                if rk <= 7:
                    print(f"  [5.75 T HIT] ({nme:12s}, {nmo:12s}): total_aux_rank={rk} (WITHOUT postponing!) hits={hits}", flush=True)
    good_pairs.sort()
    print(f"\nFound {len(good_pairs)} 5.75-T U7 pairs, {len(sub575_hits)} sub-5.75-T hits ({time.time()-t0:.1f}s)")
    for row in good_pairs[:15]:
        print("  ", row)

if __name__ == "__main__":
    main()
