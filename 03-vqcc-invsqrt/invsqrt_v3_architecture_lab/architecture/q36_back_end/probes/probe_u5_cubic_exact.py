# SPDX-License-Identifier: Apache-2.0
"""Inspect the EXACT deg-3 polynomials discovered on U5 FF_0_2 (and ALL other U5 routes!):
  1. Why was P4 given [P1, P2, P6, P8] (after qo=0T!) DEG3-MULTI?!
     Count exact CCZ terms (0.50 T each!) -> if 1 CCZ (0.50 T) or 2 CCZ (1.00 T), U5 IMMEDIATELY BEATS skip's 5.75 T!
  2. Also check P6 given [P1, P2, P8] and P8 given [P1, P2, P6] and ALL 4! = 24 orders after qo=0T!
  3. Also check if postponing 1-2 switches in U5 (using its 7 free ancillas!) gives even MORE deg-2 / 1-CCZ hits!
"""
import os, sys, time
from pathlib import Path
from itertools import combinations
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np
NEON_NORM = Path(__file__).resolve().parents[2] / "neon58_norm"
sys.path.insert(0, str(NEON_NORM))

from probe_norm_rev_cascade import make_ds, pack, run_lane, cascade_closure_sym, f0, P10, one_10, U5
from hunt_sub575 import solve_sub, dual_checks, build_rt

xs, ki, Xin, Xout, Pb = make_ds(seed=77, per_k=400)
N = len(xs)
q_odd_10 = P10[3] ^ P10[5] ^ P10[7] ^ P10[9]
q_odd_b  = Pb[3] ^ Pb[5] ^ Pb[7] ^ Pb[9]
NAME_TO_10 = {"P1": P10[1], "P2": P10[2], "P4": P10[4], "P6": P10[6], "P8": P10[8], "qo": q_odd_10}
NAME_TO_B  = {"P1": Pb[1],  "P2": Pb[2],  "P4": Pb[4],  "P6": Pb[6],  "P8": Pb[8],  "qo": q_odd_b}

def decompose_cubic(re, ro, ed, od, live_names, target_name):
    b10 = [one_10] + [NAME_TO_10[nm] for nm in live_names]
    Sv = cascade_closure_sym(re, ro, b10)
    av = [np.bitwise_xor.reduce([ed[i] if i < 17 else od[i - 17] for i in range(34) if (mm >> i) & 1]) for _, mm, _ in Sv]
    pvecs = [NAME_TO_B[nm] for nm in live_names]
    base_all = pvecs + [Xout[b] for b in range(22)] + av
    names_all = list(live_names) + [f"x{b}" for b in range(22)] + [f"s{i}" for i in range(len(av))]
    pk = [pack(v) for v in base_all]
    one = (1 << N) - 1

    # Build RREF of deg <= 2!
    bas2 = {}
    def add(b, w):
        while w:
            p = w.bit_length() - 1
            if p not in b: b[p] = w; return True
            w ^= b[p]
        return False
    add(bas2, one)
    for w in pk: add(bas2, w)
    for i in range(len(pk)):
        for j in range(i + 1, len(pk)):
            add(bas2, pk[i] & pk[j])
    pivs = sorted(bas2.keys())
    for p in pivs:
        rp = bas2[p]
        for q in pivs:
            if q > p and ((bas2[q] >> p) & 1):
                bas2[q] ^= rp
    def red(z):
        for p in reversed(pivs):
            if (z >> p) & 1: z ^= bas2[p]
        return z

    zt = red(pack(NAME_TO_B[target_name]))
    if zt == 0:
        return "DEG2 (0.00 T!)", []

    # Solve exact sparse cubic expression for zt in terms of triples of (P_live + X4..X19 + S*)!
    idx = list(range(len(live_names))) + [len(live_names) + b for b in range(4, 20)] + [len(live_names) + 22 + i for i in range(len(av))]
    # Prefer triples with P_live and S* first so we find minimal sparse expression!
    triples = []
    b3 = {}
    for i in range(len(idx)):
        wi = pk[idx[i]]
        for j in range(i + 1, len(idx)):
            wij = wi & pk[idx[j]]
            for k in range(j + 1, len(idx)):
                v = red(wij & pk[idx[k]])
                if v == 0: continue
                lbl = (names_all[idx[i]], names_all[idx[j]], names_all[idx[k]])
                # Check if v adds to basis
                t = v; mask = 1 << len(triples)
                while t:
                    p = t.bit_length() - 1
                    if p not in b3:
                        b3[p] = (t, mask)
                        triples.append((lbl, v))
                        break
                    a, bm = b3[p]
                    t ^= a; mask ^= bm
    # Solve zt in b3!
    z = zt; sol_m = 0
    while z:
        p = z.bit_length() - 1
        if p not in b3:
            return "DEG>=4", []
        a, bm = b3[p]
        z ^= a; sol_m ^= bm
    used = [triples[i][0] for i in range(len(triples)) if (sol_m >> i) & 1]
    return f"DEG3 ({len(used)} terms)", used

def main():
    m2_rev = [(0,9,f0),(2,7,f0),(4,5,f0),(6,3,f0),(8,1,f0)]
    r6_r = {}; r5_r = {}
    for k in range(1, 10):
        st = list(range(11 - k)) + [None] * k
        for a, b, m in m2_rev:
            if (m >> k) & 1: st[a], st[b] = st[b], st[a]
        r6_r[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
        r5_r[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]
    _, chk5 = dual_checks(U5)
    s5 = solve_sub(5, r5_r, 3, 5, chk5, max_sols=6)
    s6 = solve_sub(6, r6_r, 3, 7, chk5, max_sols=6)

    re = build_rt(m2_rev, s5[0], s6[2], True)
    ro = build_rt(m2_rev, s5[0], s6[2], True)
    ed = run_lane(re, 0); od = run_lane(ro, 1)

    for tgt, live in [
        ("qo", ["P1", "P2", "P4", "P6", "P8"]),
        ("P4", ["P1", "P2", "P6", "P8"]),
        ("P4", ["P1", "P2", "P6"]),
        ("P6", ["P1", "P2", "P8"]),
        ("P8", ["P1", "P2", "P6"]),
        ("P8", ["P1", "P2", "P4", "P6", "qo"]),
        ("P6", ["P1", "P2", "P4", "P8", "qo"]),
        ("P4", ["P1", "P2", "P6", "P8", "qo"]),
        ("P4", ["P1", "P2", "qo"]),
        ("P6", ["P1", "P2", "P4", "qo"]),
    ]:
        st, terms = decompose_cubic(re, ro, ed, od, live, tgt)
        print(f"  erase {tgt:3s} given {str(live):32s}: {st} -> {terms[:12]}", flush=True)

if __name__ == "__main__":
    main()
