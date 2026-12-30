# SPDX-License-Identifier: Apache-2.0
"""Check if computing w22 onto a clean wire t (and retiring t via HMR -> owed[13], 0.00 T repaid at t=14..17!)
using unframed R14[14..22] bits dramatically reduces MC(w22) below 6.0 T!
Also check ALL subsets of (v[0..5], R14[14..22]) for 0 conflicts, ANF degree, and Gr(k, n) / MC!
"""
import sys
import time
from pathlib import Path
from itertools import combinations
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fast_synth import load_cache, care_bitvecs, min_quad_rank
from probe_grassmann import check_grassmannian


def min_anf_deg(M, ones, xs, yt):
    n = len(xs)
    b = {}
    for d in range(n + 1):
        for comb in combinations(range(n), d):
            w = ones
            for i in comb:
                w &= xs[i]
            while w:
                p = w.bit_length() - 1
                if p not in b:
                    b[p] = w
                    break
                w ^= b[p]
        z = yt
        for p in sorted(b.keys(), reverse=True):
            if (z >> p) & 1:
                z ^= b[p]
        if z == 0:
            return d
    return n + 1


def main():
    v, u13s = load_cache()
    Xs = u13s >> 1; Xhi = Xs >> 1; d = 129 + 2 * v
    h = (4096 + Xhi) // d
    w22 = h & 1
    # Exact R14 (shifted by 14): R14 = 8192 + Xs - (2h + 1)*d in [-256, 255] (9-bit signed: bits 0..8 <-> r[14..22])
    R14 = 8192 + Xs - (2 * h + 1) * d
    assert np.all(R14 >= -256) and np.all(R14 < 256)
    vbits = [(v >> i) & 1 for i in range(6)]
    rbits = [(R14 >> i) & 1 for i in range(9)]  # rbits[0]=r[14], ..., rbits[7]=r[21], rbits[8]=r[22]=s13

    # Verify baseline (v[0..5], r[22])
    cv0 = care_bitvecs(vbits + [rbits[8]], w22)
    print(f"Baseline (v[0..5], r22): M={cv0[0]}, deg={min_anf_deg(*cv0)}", flush=True)

    # 1. Check ALL subsets of (v[0..5], r[22], r[21], r[20], r[19], r[18], r[17], r[16]) of size <= 7!
    pool_names = [f"v{i}" for i in range(6)] + [f"r{14+i}" for i in range(9)]
    pool_arrs = vbits + rbits

    print("\n=== Checking subsets with 0 conflicts (up to 7 vars from v[0..5] + r[18..22]) ===", flush=True)
    # Focus on v[0..5] (indices 0..5) and r[18..22] (indices 10..14)
    cand_idx = [0, 1, 2, 3, 4, 5, 14, 13, 12, 11, 10]
    best = []
    for k in range(3, 8):
        for comb in combinations(cand_idx, k):
            ins = [pool_arrs[i] for i in comb]
            cv = care_bitvecs(ins, w22)
            if cv is not None:
                M, ones, xs, yt = cv
                dg = min_anf_deg(M, ones, xs, yt)
                names = [pool_names[i] for i in comb]
                best.append((dg, k, M, names, comb))
    best.sort()
    print(f"Found {len(best)} conflict-free subsets! Top 25 by (deg, k, M):", flush=True)
    for dg, k, M, names, comb in best[:25]:
        print(f"  deg={dg}, n={k}, M={M:3d}, vars={names}", flush=True)

    # Also check ALL subsets of size 8 adding 1 bit to (v[0..5], r[22])!
    print("\n=== Adding 1-2 extra R14 bits to (v[0..5], r[22]) ===", flush=True)
    for extra in ([13], [12], [11], [10], [9], [8], [7], [6], [13, 12], [13, 11], [13, 12, 11]):
        comb = [0, 1, 2, 3, 4, 5, 14] + extra
        ins = [pool_arrs[i] for i in comb]
        cv = care_bitvecs(ins, w22)
        dg = min_anf_deg(*cv)
        print(f"  vars={[pool_names[i] for i in comb]}: M={cv[0]:3d}, deg={dg}", flush=True)

    # Check if ANY low-deg (deg<=4, n<=6) hit has small MC!
    print("\n=== Checking Gr(deg, n) on smallest conflict-free subsets ===", flush=True)
    seen = set()
    for dg, k, M, names, comb in best[:15]:
        if dg <= 4 and k <= 7 and tuple(comb) not in seen:
            seen.add(tuple(comb))
            ins = [pool_arrs[i] for i in comb]
            if dg <= 2:
                cv = care_bitvecs(ins, w22)
                r = min_quad_rank(cv[1], cv[2], cv[3])
                print(f"  QUADRATIC!! {names}: rk={r[0]}!!", flush=True)
            elif dg == 3:
                check_grassmannian(f"w22 {names}", ins, w22, 3)
            elif dg == 4 and k <= 7:
                check_grassmannian(f"w22 {names}", ins, w22, 4)

    # ALSO CHECK: What about R14[14..22] + (v[0..5]) for w22, w23, w24, w25?
    # Wait: what about computing s14 = ~w22 using R14 + v[0..5] with XOR features like r22^r21?
    print("\n=== Checking XOR feature r22^r21 (magnitude >= 128!) with v bits ===", flush=True)
    mag7 = rbits[8] ^ rbits[7]  # 1 iff R14 in [-128, 127]? Wait: in two's complement, R14 in [-128, 127] iff r22 == r21, so r22^r21 == 1 iff |R14| >= 128 (or R14 < -128 or R14 >= 128)!
    for comb_v in ([1, 2, 3, 4, 5], [2, 3, 4, 5], [0, 1, 2, 3, 4, 5]):
        for extra_nm, extra_arr in [("r22,r22^r21", [rbits[8], mag7]), ("r22^r21", [mag7])]:
            ins = [vbits[i] for i in comb_v] + extra_arr
            cv = care_bitvecs(ins, w22)
            if cv is None:
                print(f"  v{list(comb_v)} + {extra_nm}: CONFLICTS", flush=True)
            else:
                dg = min_anf_deg(*cv)
                print(f"  v{list(comb_v)} + {extra_nm}: M={cv[0]}, deg={dg}", flush=True)


if __name__ == "__main__":
    main()
