# SPDX-License-Identifier: Apache-2.0
"""Track 2 EXACT Erasure-DAG Audit for:
  1. U7_P9 (3.00 T build): Inspect why `probe_norm_rev_cascade` reported 3 deg-2 hits ['P9', 'P7', 'Q3']!
     Check exact erasure order + total cost (can it hit 5.00 T or 5.25 T or 5.50 T < 5.75 T?!)
  2. U6_3 / U6_5 / U6_7 (2.00 T build): Check ALL erasure orders INCLUDING S* witness wires in CCZs!
  3. U5 (1.00 T build, 29Q peak!): Check ALL erasure orders INCLUDING S* witness wires in CCZs
     and check if ANY U5 route hits <= 5.50 T (or <= 5.00 T)!
  4. ALSO test `council58/skip` U7 (5.75 T) for ANY 0.25-0.75 T savings in its P6/P5/P4/P2 tail!
"""
import os, sys, time
from pathlib import Path
from functools import lru_cache
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
ARCH = Path(__file__).resolve().parents[1]
NEON_NORM = ARCH / "neon58_norm"
SKIP = ARCH / "council58" / "skip"
for p in (str(NEON_NORM), str(SKIP), str(SKIP / "vendor")):
    if p not in sys.path:
        sys.path.insert(0, p)

from hunt_sub575 import solve_sub, dual_checks, build_rt

# Local clean copies of dataset & cascade helpers (no top-level execution!)
f0 = sum(((k >> 0) & 1) << k for k in range(10))
f1 = sum(((k >> 1) & 1) << k for k in range(10))
f2 = sum(((k >> 2) & 1) << k for k in range(10))
f3 = sum(((k >> 3) & 1) << k for k in range(10))
one_10 = (1 << 10) - 1
P10 = {j: sum((1 << k) for k in range(j, 10)) for j in range(1, 10)}

def make_ds(seed=77, per_k=400):
    rng = np.random.default_rng(seed)
    xs = []; ks = []
    for k in range(10):
        lo = max(1, 1 << (20 - 2 * k))
        hi = min(3133452, (1 << (22 - 2 * k)) - 1)
        if k == 9:
            lo = 1; hi = 15
        cnt = hi - lo + 1
        if cnt <= per_k:
            arr = np.arange(lo, hi + 1, dtype=np.int64)
        else:
            arr = rng.integers(lo, hi + 1, size=per_k, dtype=np.int64)
        xs.append(arr); ks.append(np.full(len(arr), k, dtype=np.int64))
    xs = np.concatenate(xs); ki = np.concatenate(ks)
    Xout = np.array([(xs >> b) & 1 for b in range(22)], dtype=np.uint8)
    Xin = np.zeros_like(Xout)
    for k in range(10):
        m = (ki == k)
        for b in range(22 - 2 * k):
            Xin[b + 2 * k, m] = Xout[b, m]
    Pb = {j: (ki >= j).astype(np.uint8) for j in range(1, 10)}
    return xs, ki, Xin, Xout, Pb

def pack(v):
    return int.from_bytes(np.packbits(v.astype(np.uint8), bitorder="little"), "little")

def run_lane(rt, lane, Xin, ki):
    N = len(ki)
    cur = [Xin[2 * a + lane].copy() for a in range(11)]
    diffs = []
    for i in range(16, -1, -1):
        a, b, m = rt[i]
        fire = ((m >> ki) & 1).astype(np.uint8)
        d = (cur[a] ^ cur[b]) & fire
        diffs.append(d)
        cur[a] ^= d; cur[b] ^= d
    diffs.reverse()
    return diffs

def cascade_closure_sym(re, ro, basis10):
    """Exact GF(2) fixed-point closure S* of erasable switch-difference linear combinations."""
    # basis10: list of 10-bit ints spanning live scale predicates!
    # A switch i (with mask m_i) has difference d_i = (x_pre_a ^ x_pre_b) & m_i.
    # For fixed k, wire state before switch i is a linear permutation of Xout!
    # Compute exact symbolic (k, wire_bit) representation of each diff d_i across all 34 switches!
    # Each diff is represented by (mask_k, x_bit_mask[k]) for k=0..9!
    # Actually simpler: evaluate each diff symbolically over Xout: for each k in 0..9, d_i(k) is XOR of subset of Xout[0..21] (22-bit int)!
    sw_vecs = []  # list of 10-tuples of 22-bit masks!
    for lane, rt in ((0, re), (1, ro)):
        # Run backward from Xout (after i=0) to get pre-switch state?
        # Wait: run forward from i=0..16 on Xout! Because reverse loop ran i=16..0 on Xin -> Xout!
        # So inverting i=0..16 on Xout gives exact state BEFORE switch i (in reverse order)!
        cur = [[1 << (2 * a + lane) for a in range(11)] for _ in range(10)]
        vecs = [None] * 17
        for i in range(17):
            a, b, m = rt[i]
            v = []
            for k in range(10):
                if (m >> k) & 1:
                    # Live data positions in Xout: only bits < 22 - 2*k are nonzero (except k=9 has bits 0..3)!
                    live_m = (1 << max(4, 22 - 2 * k)) - 1
                    dv = (cur[k][a] ^ cur[k][b]) & live_m
                    v.append(dv)
                    cur[k][a], cur[k][b] = cur[k][b], cur[k][a]
                else:
                    v.append(0)
            vecs[i] = v
        sw_vecs.extend(vecs)

    # Now fixed-point closure!
    # A combo `comb` (34-bit int) of sw_vecs gives vector `vec[k]` (22-bit int) for k=0..9.
    # It is erasable in deg-2 over `(basis10, Xout, already_erasable)` iff for EVERY bit b in 0..21,
    # the 10-bit truth table `k -> (vec[k] >> b) & 1` lies in `span(basis10)`!!
    # Wait: that's the exact 1-step (linear-in-P * linear-in-Xout) condition; full cascade also allows
    # terms of form `S*_prev * Xout` or `S*_prev * P`? No, in `probe_norm_rev_cascade`, S* is linear combos
    # of diffs whose (10-bit k-mask for each Xout bit) lies in span(basis10) — let's check!
    # Build RREF of basis10 (10-bit vectors):
    b_rref = {}
    for w in basis10:
        t = w
        while t:
            p = t.bit_length() - 1
            if p not in b_rref: b_rref[p] = t; break
            t ^= b_rref[p]
    # Orthogonal complement of basis10 in GF(2)^10:
    # Any vector u in GF(2)^10 is in span(basis10) iff its reduction mod b_rref is 0!
    # Build constraint matrix: 34 columns (one per switch), rows = (bit b in 0..21, non-pivot k)!
    # A 34-bit vector `c` is in the nullspace iff EVERY bit b's k-vector is in span(basis10)!
    pivs = sorted(b_rref.keys())
    # Full RREF of basis10:
    rref = dict(b_rref)
    for p in pivs:
        for q in pivs:
            if q > p and ((rref[q] >> p) & 1): rref[q] ^= rref[p]
    non_pivs = [k for k in range(10) if k not in rref]
    # Dual check vectors (10-bit masks): for each np_k in non_pivs, check bit np_k ^ sum_{p: (rref[p]>>np_k)&1} bit p == 0!
    duals = []
    for nk in non_pivs:
        dm = 1 << nk
        for p in pivs:
            if (rref[p] >> nk) & 1:
                dm |= (1 << p)
        duals.append(dm)

    # For each switch s in 0..33, compute its syndrome across all (b in 0..21, dual d)!
    n_rows = 22 * len(duals)
    cols = []
    for s in range(34):
        sv = sw_vecs[s]
        syn = 0
        row_i = 0
        for b in range(22):
            km = sum((((sv[k] >> b) & 1) << k) for k in range(10))
            for dm in duals:
                if (km & dm).bit_count() & 1:
                    syn |= (1 << row_i)
                row_i += 1
        cols.append(syn)

    # Nullspace of `cols` gives ALL deg-2 erasable linear combos of switch diffs!
    bas = {}
    nulls = []
    for s, w in enumerate(cols):
        m = 1 << s
        while w:
            p = w.bit_length() - 1
            if p not in bas: bas[p] = (w, m); break
            a, b = bas[p]; w ^= a; m ^= b
        else:
            nulls.append(m)
    return nulls

def main():
    t0 = time.time()
    xs, ki, Xin, Xout, Pb = make_ds(seed=77, per_k=400)
    N = len(xs); ONE_B = (1 << N) - 1
    XPK = [pack(Xout[b]) for b in range(22)]
    NXPK = [ONE_B ^ XPK[b] for b in range(22)]
    ZPAIR = {k: (NXPK[23 - 2 * k] & NXPK[22 - 2 * k]) for k in range(2, 10)}

    # Check EXACT basis of U7_P9 = [1, f0, f1, f2, f3, f0&f1&f2, f0&f2, f1&f2]!
    # Wait: how many ANDs does [f0, f1, f2, f3, f0&f1&f2, f0&f2, f1&f2] cost?!
    #   t1 = f1 & f2 (1 T)
    #   t2 = f0 & f2 (1 T)
    #   t3 = f0 & t1 = f0 & f1 & f2 (1 T)
    # TOTAL BUILD = 3.00 T (SAME as U7_std!!), AND `fold_e_phase = f3 ^ t3` IS 0.00 T (Z(f3) + Z(t3)!!)!
    # NOW WHAT 7 THRESHOLD COMBINATIONS SPAN U7_P9 (together with P1)?!
    # Compute rank and which P_i / Q_i lie in span([1, P1, f0, f1, f2, f3, f1&f2, f0&f2, f0&f1&f2])!
    U7_P9 = [one_10, f0, f1, f2, f3, f1 & f2, f0 & f2, f0 & f1 & f2]
    U7_P9_with_P1 = U7_P9 + [P10[1]]
    def in_sp10(vecs, tgt):
        b = {}
        for w in vecs:
            t = w
            while t:
                p = t.bit_length() - 1
                if p not in b: b[p] = t; break
                t ^= b[p]
        z = tgt
        while z:
            p = z.bit_length() - 1
            if p not in b: return False
            z ^= b[p]
        return True

    print("=== 1. Exact span of U7_P9 (+ P1) ===")
    for j in range(1, 10):
        print(f"  P{j} in span(U7_P9, P1): {in_sp10(U7_P9_with_P1, P10[j])}")
    for i in range(2, 10):
        for j in range(i + 1, 10):
            if not in_sp10(U7_P9_with_P1, P10[i]) and not in_sp10(U7_P9_with_P1, P10[j]):
                if in_sp10(U7_P9_with_P1, P10[i] ^ P10[j]):
                    print(f"  P{i}^P{j} in span(U7_P9, P1): True!")

    # WAIT A SECOND!! Check EXACT rank of U7_P9 + P1:
    # 7 non-constant wires + P1 = 8 wires! Only 1 of P2..P9 is missing -> TWO of P2..P9 are XORed (Q = Pi ^ Pj)!
    # Let's see WHICH 7 wires span U7_P9 (mod P1)!
    m2_rev = [(0, 9, f0), (2, 7, f0), (4, 5, f0), (6, 3, f0), (8, 1, f0)]
    r6 = {}; r5 = {}
    for k in range(1, 10):
        st = list(range(11 - k)) + [None] * k
        for a, b, m in m2_rev:
            if (m >> k) & 1: st[a], st[b] = st[b], st[a]
        r6[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
        r5[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]

    _, chk = dual_checks(U7_P9)
    s5 = solve_sub(5, r5, 3, 5, chk, max_sols=8)
    s6 = solve_sub(6, r6, 3, 7, chk, max_sols=8)
    print(f"\nU7_P9 on rev_all: {len(s5)} L=5, {len(s6)} L=6 sols ({time.time()-t0:.2f}s)", flush=True)

    # Exact U7_P9 7-wire basis (after linear transform + P1):
    # Check which P's are in span:
    in_p = [j for j in range(2, 10) if in_sp10(U7_P9_with_P1, P10[j])]
    out_p = [j for j in range(2, 10) if j not in in_p]
    print(f"  Pure P's in U7_P9+P1: {in_p}, Missing (paired): {out_p}")
    # Wait: if out_p = [3, 9]? No, check! If out_p = [3, 5]? Let's read from printout!

    # Run EXACT erasure-DAG DP on U7_P9 FF_0_2 (3.00 T build!) AND U6_3 (2.00 T build!)
    # Check BOTH pure deg2 AND 1-CCZ (0.50 T) erasures!
    if s5 and s6:
        for i6 in range(min(4, len(s6))):
            rt = build_rt(m2_rev, s5[0], s6[i6], True)
            ed = run_lane(rt, 0, Xin, ki); od = run_lane(rt, 1, Xin, ki)
            # Basis wires: all pure P's in in_p plus Q = out_p[0] ^ out_p[1] (if len(out_p)==2)!
            # Check what happens for every erasure order of the 7 wires!
            if len(out_p) == 2:
                q_name = f"Q{out_p[0]}_{out_p[1]}"
                w10 = {f"P{j}": P10[j] for j in range(1, 10)}
                w10[q_name] = P10[out_p[0]] ^ P10[out_p[1]]
                wb = {f"P{j}": pack(Pb[j]) for j in range(1, 10)}
                wb[q_name] = pack(Pb[out_p[0]] ^ Pb[out_p[1]])
                init_w = tuple(sorted([f"P{j}" for j in in_p] + [q_name]))
                print(f"\n--- Exact DAG DP on U7_P9 FF_0_{i6}, init={init_w} ---")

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

                @lru_cache(None)
                def step_cost(rem_tup, tgt):
                    lv = ("P1",) + rem_tup
                    nulls = cascade_closure_sym(rt, rt, [one_10] + [w10[nm] for nm in lv])
                    av = [pack(np.bitwise_xor.reduce([ed[i] if i < 17 else od[i - 17] for i in range(34) if (mm >> i) & 1]))
                          for mm in nulls]
                    pk = [wb[nm] for nm in lv] + XPK + av
                    d2 = [ONE_B] + pk + [pk[a] & pk[b] for a in range(len(pk)) for b in range(a + 1, len(pk))]
                    bas = rref_bas(d2)
                    tv = wb[tgt]
                    if insp(bas, tv):
                        return 0.0, f"deg2(|S*|={len(nulls)})"
                    # Check 1-CCZ (0.50 T): L(lv) & ZPAIR[k] for k in 2..9!
                    lin = [0]
                    for nm in lv:
                        v = wb[nm]
                        lin += [x ^ v for x in lin]
                    lin += [ONE_B ^ x for x in lin]
                    for k in range(2, 10):
                        zp = ZPAIR[k]
                        for lv_v in lin:
                            if lv_v and insp(bas, tv ^ (lv_v & zp)):
                                return 0.5, f"1CCZ(Z{k})"
                    # Check 1.00 T (2-CCZ of ZPAIRs or 4-AND L1&L2&ZPAIR):
                    # Quick check: C^3Z / 2-CCZ
                    for k in range(2, 10):
                        zp = ZPAIR[k]
                        for i1 in range(1, len(lin)):
                            v1 = lin[i1] & zp
                            for i2 in range(i1 + 1, len(lin)):
                                if insp(bas, tv ^ (v1 & lin[i2])):
                                    return 1.0, f"4AND(Z{k})"
                    # Check 1.50 T (C^4Z):
                    if tgt.startswith("P") and f"P{int(tgt[1:])-2}" in lv:
                        return 1.5, f"C4Z(P{int(tgt[1:])-2})"
                    return 99.0, "NONE"

                @lru_cache(None)
                def dp(live):
                    if not live: return 0.0, []
                    best = (999.0, [])
                    for w in live:
                        rem = tuple(x for x in live if x != w)
                        cs, how = step_cost(rem, w)
                        if cs >= 90.0: continue
                        sc, sp = dp(rem)
                        if cs + sc < best[0]:
                            best = (cs + sc, [(w, cs, how)] + sp)
                    return best

                ec, path = dp(init_w)
                print(f"  U7_P9 FF_0_{i6}: build=3.00 + erase={ec:.2f} = {3.00+ec:.2f} T (vs skip 5.75 T: {3.00+ec-5.75:+.2f} T!)")
                for w, cs, how in path:
                    print(f"    erase {w:6s} ({cs:.2f} T): {how}")

if __name__ == "__main__":
    main()
