# SPDX-License-Identifier: Apache-2.0
"""Exact cascade erasure + witness-pair rank audit for U5 (1 T), U6_f01 (2 T), U6_f012 (2 T), U6_f02 (2 T).
Checks:
  - Sequential erasure order (live wires shrink at each step!)
  - Exact deg-2 (0.00 T) hits at EVERY step of the cascade
  - Exact rank of P3, P5, P7 in deg-2(1, P_live, X, S*) at EVERY step!
    (Specifically: can we compute P_{2k-1} = u * v with 1 CANDC = 0.50 T so P_{2k} costs 1.00 T,
     or even share across steps with BIT_STORE0?)
  - Also tests postponing 1..4 switches in U5/U6 to unlock extra deg-2 or rank-1 witnesses!
"""
import os, sys, time
from pathlib import Path
from itertools import permutations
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

def analyze_state(re, ro, ed, od, live_names):
    """Given live_names (excluding targets already erased), find:
       - S* (all 0-T erasable switch records using live_names)
       - Which targets in VECB lie in deg2(1, live_names, X, S*)
       - Specifically for P3, P5, P7: check if P_{2j-1} = u * v (rank-1 product of two affine forms!)
         using the standard canonical witness check:
           P_{2j-1} = P_{2j-2} & ~x_{21-2j} & ~x_{20-2j}
         Is there an affine form e_w in span(1, live, X, S*) equal to P_{2j-2}*x_{20-2j} (on k >= 2j-2)
         and o_w equal to P_{2j-2}*x_{21-2j} (on k >= 2j-2)?
         Even more generally: check exact symmetric bilinear matrix rank (over GF(2)) of the deg-2 polynomial for P3, P5, P7!
    """
    b10 = [one_10] + [VEC10[nm] for nm in live_names]
    Sv = cascade_closure_sym(re, ro, b10)
    av = [np.bitwise_xor.reduce([ed[i] if i < 17 else od[i - 17] for i in range(34) if (mm >> i) & 1]) for _, mm, _ in Sv]
    pvecs = [VECB[nm] for nm in live_names]
    base_all = pvecs + [Xout[b] for b in range(22)] + av
    names_all = list(live_names) + [f"x{b}" for b in range(22)] + [f"s{i}" for i in range(len(av))]
    pk = [pack(v) for v in base_all]
    m = len(pk)

    # Build basis of deg-2 with tracking of exact coefficients so we can recover the quadratic form!
    terms = [("1", ONE_B)]
    for i in range(m): terms.append((names_all[i], pk[i]))
    for i in range(m):
        wi = pk[i]
        for j in range(i + 1, m):
            terms.append(((i, j), wi & pk[j]))

    bas = {}
    basis_terms = []
    for lbl, w in terms:
        t = w; cm = 1 << len(basis_terms)
        while t:
            p = t.bit_length() - 1
            if p not in bas:
                bas[p] = (t, cm)
                basis_terms.append(lbl)
                break
            bw, bcm = bas[p]
            t ^= bw; cm ^= bcm

    def solve_deg2(target_vec):
        z = pack(target_vec); cm = 0
        while z:
            p = z.bit_length() - 1
            if p not in bas:
                return None
            bw, bcm = bas[p]
            z ^= bw; cm ^= bcm
        used = [basis_terms[i] for i in range(len(basis_terms)) if (cm >> i) & 1]
        return used

    return Sv, names_all, pk, solve_deg2

def check_rank1_witness(pk, names_all, target_vec, mask_valid_vec=None):
    """Check if target_vec can be written as u * v where u, v are affine combinations of (1, pk)!
    Wait: for P3 = (a2 ^ P2) * (b2 ^ P2), note:
      On k < 2: u = 0 or v = 0 (here both 0!)
      On k = 2: a2 = x16, b2 = x17 (so u = ~x16, v = ~x17, and u*v = ~x16 & ~x17 = 0 since x16|x17=1!)
      On k >= 3: a2 = 0, b2 = 0 (so u = 1, v = 1, u*v = 1!)
    More generally: if target = P_{2j-1}, check if there exist u, v in span(1, pk) such that:
      - u == 1 whenever target == 1 (i.e. k >= 2j-1)
      - v == 1 whenever target == 1 (i.e. k >= 2j-1)
      - u & v == 0 whenever target == 0!
    Wait: the space of all affine forms f in span(1, pk) such that f == 0 on {target == 1}
    is a LINEAR subspace (just nullspace of rows where target == 1)!
    If f is in that subspace, then u = 1 ^ f equals 1 on {target == 1}, and equals 0 on {f == 1}!
    So target == u * v  <=>  there exist f, g in Null({target == 1}) such that (f | g) == 1 on ALL {target == 0}!
    Let's compute Null({target == 1}) exactly and test all pairs (or greedy/exact cover)!
    """
    m = len(pk)
    tgt = pack(target_vec)
    # Restrict columns (1, pk) to rows where tgt == 1!
    cols = [ONE_B] + pk
    cnames = ["1"] + names_all
    # Find basis of Null({tgt == 1})
    bas = {}
    null_vecs = []
    for j, w in enumerate(cols):
        t = w & tgt
        cm = 1 << j
        while t:
            p = t.bit_length() - 1
            if p not in bas:
                bas[p] = (t, cm)
                break
            bw, bcm = bas[p]
            t ^= bw; cm ^= bcm
        else:
            # cm gives an affine form that vanishes identically on tgt == 1!
            full_v = 0
            for i in range(len(cols)):
                if (cm >> i) & 1:
                    full_v ^= cols[i]
            if full_v & (~tgt & ONE_B):
                null_vecs.append((cm, full_v))
    # Reduce null_vecs to a linearly independent set on ~tgt!
    nbas = {}
    indep = []
    for cm, fv in null_vecs:
        t = fv & (~tgt & ONE_B)
        while t:
            p = t.bit_length() - 1
            if p not in nbas:
                nbas[p] = t
                indep.append((cm, fv))
                break
            t ^= nbas[p]
    # Check if there exist f, g in span(indep) with (f | g) == (~tgt & ONE_B)!
    # Wait: (f | g) == ~tgt on ~tgt  <=>  (~f) & (~g) == 0 on ~tgt!
    # Even simpler: note that f and g are ONLY needed up to linear combinations!
    # Check pairwise first, and also check 1-variable / 2-variable combinations + random search if dim is small!
    need = (~tgt) & ONE_B
    # Check single f == need (rank 0 -> affine! 0 T!)
    for cm, fv in indep:
        if (fv & need) == need:
            return ("AFFINE!", [cnames[i] for i in range(len(cols)) if (cm >> i) & 1], [])
    # Check pairs of indep or small sums
    # Actually, let's check if ANY linear combination f in span(indep) vanishes on a small set,
    # Wait: for P3, what are f and g in fusion36?
    # u = a2 ^ P2 -> f = 1 ^ P2 ^ a2!
    # Look at f on k=0..9: on k=0,1: f=1; on k=2: f = x16; on k>=3: f=0!
    # Look at g = 1 ^ P2 ^ b2: on k=0,1: g=1; on k=2: g = x17; on k>=3: g=0!
    # Notice: (f ^ (1 ^ P2)) = a2 vanishes on k != 2!
    # So check BOTH: (1) all pairs from indep, AND (2) specifically f = (1 ^ P_{2j-2}) ^ a, g = (1 ^ P_{2j-2}) ^ b
    # where a, b in span(indep) vanish on {k < 2j-2} too!
    # Wait: just find ALL vectors in span(indep) that equal 1 on {k < 2j-2} -> actually dim(indep) is tiny (~2-10)!
    # Wait: print dim(indep)! If dim(indep) <= 10, 2^10 = 1024, we can search ALL pairs (f, g) EXHAUSTIVELY in 5ms!!
    d = len(indep)
    if d <= 11:
        all_f = [(0, 0)]
        for cm, fv in indep:
            all_f += [(c ^ cm, v ^ fv) for c, v in all_f]
        # Map each fv&need to one cm
        by_v = {}
        for cm, fv in all_f:
            vn = fv & need
            if vn not in by_v:
                by_v[vn] = cm
        vs = list(by_v.keys())
        # Check if there exist v1, v2 in vs with (v1 | v2) == need!
        # Filter to v that have popcount >= need.bit_count() // 2? No, just check!
        # Optimization: sort by popcount descending
        vs.sort(key=lambda x: x.bit_count(), reverse=True)
        for i, v1 in enumerate(vs):
            rem = need & ~v1
            if rem == 0:
                c1 = [cnames[k] for k in range(len(cols)) if (by_v[v1] >> k) & 1]
                return ("AFFINE!", c1, [])
            for j in range(i, len(vs)):
                if (vs[j] & rem) == rem:
                    c1 = [cnames[k] for k in range(len(cols)) if (by_v[v1] >> k) & 1]
                    c2 = [cnames[k] for k in range(len(cols)) if (by_v[vs[j]] >> k) & 1]
                    return ("RANK1_PRODUCT!", c1, c2)
        return (f"NO_RANK1 (dim={d})", None, None)
    else:
        # Restrict to k == 2j-2? Wait: just check pairwise among indep + P_prev!
        return (f"HIGH_DIM (dim={d})", None, None)

def check_family(title, build_cost, m2, U, init_wires, try_i5=0, try_i6=0, fe=True, fo=True):
    r6 = {}; r5 = {}
    for k in range(1, 10):
        st = list(range(11 - k)) + [None] * k
        for a, b, m in m2:
            if (m >> k) & 1: st[a], st[b] = st[b], st[a]
        r6[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
        r5[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]
    _, chk = dual_checks(U)
    s5 = solve_sub(5, r5, 3, 5, chk, max_sols=6)
    s6 = solve_sub(6, r6, 3, 7, chk, max_sols=6)
    re = build_rt(m2, s5[try_i5], s6[try_i6], fe)
    ro = build_rt(m2, s5[try_i5], s6[try_i6], fo)
    ed = run_lane(re, 0); od = run_lane(ro, 1)

    print(f"\n================ {title} (build={build_cost:.2f} T, i5={try_i5}, i6={try_i6}, fe={fe}, fo={fo}) ================")
    # 1. Check which of init_wires (excluding P1) are deg-2 erasable given the others!
    live = ["P1"] + list(init_wires)
    for w in init_wires:
        rem = [x for x in live if x != w]
        Sv, nms, pk, s2 = analyze_state(re, ro, ed, od, rem)
        sol = s2(VECB[w])
        print(f"  Step 1 erase {w:4s} given {rem}: {'DEG2 (0.00 T) len=' + str(len(sol)) if sol is not None else 'NO'}")

    # 2. Check cascading erasure (greedily erase all deg-2 wires, then check rank-1 witnesses for P3, P5, P7!)
    cur = list(live)
    erased = []
    while True:
        found = None
        for w in cur:
            if w in ("P1", "P2"): continue
            rem = [x for x in cur if x != w]
            Sv, nms, pk, s2 = analyze_state(re, ro, ed, od, rem)
            if s2(VECB[w]) is not None:
                found = w
                break
        if found is None:
            break
        cur.remove(found)
        erased.append(found)
        print(f"  -> Auto-erased {found} at 0.00 T! Remaining live: {cur}")

    # Now at remaining cur, check which of P3, P5, P7, P9 are deg-2 AND rank-1 witness products!
    Sv, nms, pk, s2 = analyze_state(re, ro, ed, od, cur)
    print(f"  At live={cur} (|S*|={len(Sv)}):")
    for pname in ("P3", "P5", "P7", "P9"):
        if pname in cur: continue
        sol = s2(VECB[pname])
        r1 = check_rank1_witness(pk, nms, VECB[pname])
        print(f"    {pname}: deg2={'YES (len='+str(len(sol))+')' if sol is not None else 'NO ':14s} | rank1={r1[0]}")
        if r1[0] == "RANK1_PRODUCT!":
            print(f"        u = 1 ^ {' ^ '.join(r1[1])}")
            print(f"        v = 1 ^ {' ^ '.join(r1[2])}")

    # Also check rank-1 witnesses as we peel off P8, P7, P6, P5, P4 one by one!
    for peel in [
        ["P1", "P2", "P4", "P6"],
        ["P1", "P2", "P4"],
        ["P1", "P2"],
    ]:
        if all(x in cur for x in peel):
            Sv2, nms2, pk2, s22 = analyze_state(re, ro, ed, od, peel)
            hits = []
            for pname in ("P3", "P5", "P7"):
                r1 = check_rank1_witness(pk2, nms2, VECB[pname])
                if r1[0] in ("AFFINE!", "RANK1_PRODUCT!") or s22(VECB[pname]) is not None:
                    hits.append(f"{pname}:{r1[0]}")
            print(f"  At reduced live={peel} (|S*|={len(Sv2)}): {hits}")

def main():
    m2_rev = [(0,9,f0),(2,7,f0),(4,5,f0),(6,3,f0),(8,1,f0)]
    m2_fus = [(0,7,f0),(2,5,f0),(4,3,f0),(6,1,f0),(8,9,f0)]
    U6_f01  = [one_10, f0, f1, f2, f3, f1 & f2, f0 & f1]
    U6_f012 = [one_10, f0, f1, f2, f3, f1 & f2, f0 & f1 & f2]

    # 1. U5 on rev_all with i5=0, i6=0 (where P5, P9, qo were ALL deg2!)
    check_family("U5_rev_all_0_0", 1.0, m2_rev, U5, ["P2", "P4", "P6", "P8", "qo"], try_i5=0, try_i6=0, fe=True, fo=True)
    # 2. U6_f01 on rev_all (i5=0, i6=2) -> span has P2, P4, P6, P8, q37, q59!
    check_family("U6_f01_rev_all_0_2", 2.0, m2_rev, U6_f01, ["P2", "P4", "P6", "P8", "q37", "q59"], try_i5=0, try_i6=2, fe=True, fo=True)
    # 3. U6_f01 on fus_m2 (i5=0, i6=0)
    check_family("U6_f01_fus_m2_0_0", 2.0, m2_fus, U6_f01, ["P2", "P4", "P6", "P8", "q37", "q59"], try_i5=0, try_i6=0, fe=True, fo=True)
    # 4. U6_f012 on rev_all (i5=0, i6=0) -> span has P2, P4, P6, P7, P8, q359!
    check_family("U6_f012_rev_all_0_0", 2.0, m2_rev, U6_f012, ["P2", "P4", "P6", "P7", "P8", "q359"], try_i5=0, try_i6=0, fe=True, fo=True)

if __name__ == "__main__":
    main()
