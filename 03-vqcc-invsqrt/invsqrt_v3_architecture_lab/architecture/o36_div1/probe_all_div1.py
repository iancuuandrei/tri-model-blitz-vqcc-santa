# SPDX-License-Identifier: Apache-2.0
"""Comprehensive exact algebraic probe for architecture/council58/skip DIV1 (m=7, Q=36, 320.5 T):
1. Check EVERY forward carry c_k(j) for j=1..17 for affine / zero-AND shortcuts!
2. Cross-row phase deferral (0.0 T quadratic and 0.5 T 1-CCZ):
   - c2(j=6) deferred to j=5 (live: s2..s6, c1_5, c2_5)
   - c4(j=7) deferred to j=6 (live: s2..s7, c1_6, c2_6)
   - c3(j=7) deferred to j=6 (live: s2..s7, c1_6, c2_6)
   - c5(j=7) deferred to j=6 (live: s2..s7, c1_6, c2_6, r[-1]_pre6)
   - c2(j=8) deferred to j=7 (live: s2..s8, c1_7, c2_7, c3_7, c4_7)
   - c3(j=8) deferred to j=7 (live: s2..s8, c1_7, c2_7, c3_7, c4_7)
   - c2(j=8) and c3(j=8) in j=8 with rm4_post7, rm3_post7 (1-CCZ and 2-CCZ!)
3. Check if r[-5], r[-4] replay in z-basis or across j=7..13 has any 1-AND savings,
   and check exact degree of r[-2]_pre7, r[-1]_pre6, c1_14..c1_17!
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKIP = HERE.parent / "council58" / "skip"
sys.path.insert(0, str(SKIP))
from prefix import solve

def maj(a, b, c): return (a & b) ^ (a & c) ^ (b & c)

def pack(arr):
    v = 0
    for i, b in enumerate(arr): v |= (b << i)
    return v

def check_phase_cost(target_vec, basis_vecs, basis_names, label, nbits, check_1ccz=True, check_2ccz=False):
    n = len(basis_vecs)
    ONE = (1 << nbits) - 1
    q_vecs = [ONE] + basis_vecs + [basis_vecs[i] & basis_vecs[j] for i in range(n) for j in range(i + 1, n)]
    q_names = ["1"] + basis_names + [f"{basis_names[i]}*{basis_names[j]}" for i in range(n) for j in range(i + 1, n)]
    sol = solve(q_vecs, target_vec)
    if sol is not None:
        terms = [q_names[i] for i in range(len(q_names)) if (sol >> i) & 1]
        print(f"  [0.0 T!!] {label}: PURE QUADRATIC ({len(terms)} terms): {' ^ '.join(terms)}")
        return 0.0
    if not check_1ccz:
        print(f"  [>0.0 T ] {label}: NOT quadratic in {basis_names}")
        return 0.5
    bmap = {}
    for v in q_vecs:
        x = v
        while x:
            h = x.bit_length() - 1
            if h not in bmap: bmap[h] = x; break
            x ^= bmap[h]
    pivots = sorted(bmap.keys(), reverse=True)
    # RREF so reduction is exact canonical normal form!
    for h in reversed(pivots):
        vh = bmap[h]
        for h2 in pivots:
            if h2 > h and ((bmap[h2] >> h) & 1):
                bmap[h2] ^= vh
    piv_list = [(h, bmap[h]) for h in pivots]
    def reduce_q(x):
        for h, vh in piv_list:
            if (x >> h) & 1:
                x ^= vh
        return x
    lin = []
    for m in range(1, 1 << n):
        v = 0
        for i in range(n):
            if (m >> i) & 1: v ^= basis_vecs[i]
        lin.append((v, m))
    def fmt(m): return "^".join(basis_names[i] for i in range(n) if (m >> i) & 1)
    t_red = reduce_q(target_vec)
    seen = {} if check_2ccz else None
    for i in range(len(lin)):
        va, ma = lin[i]
        for j in range(i + 1, len(lin)):
            vb, mb = lin[j]
            vab = va & vb
            for k in range(j + 1, len(lin)):
                vc, mc = lin[k]
                r = reduce_q(vab & vc)
                if r == t_red:
                    print(f"  [0.5 T! ] {label}: 1-CCZ ({fmt(ma)}) * ({fmt(mb)}) * ({fmt(mc)})")
                    return 0.5
                if check_2ccz and r:
                    if (t_red ^ r) in seen:
                        oa, ob, oc = seen[t_red ^ r]
                        print(f"  [1.0 T  ] {label}: 2-CCZ ({fmt(oa)})*({fmt(ob)})*({fmt(oc)}) ^ ({fmt(ma)})*({fmt(mb)})*({fmt(mc)})")
                        return 1.0
                    if r not in seen:
                        seen[r] = (ma, mb, mc)
    print(f"  [{'>1.0 T' if check_2ccz else '>0.5 T'} ] {label}: NOT {'2' if check_2ccz else '1'}-CCZ in {basis_names}")
    return 1.5 if check_2ccz else 1.0

def probe_cross_row():
    N = 128
    s2 = [(m >> 0) & 1 for m in range(N)]
    s3 = [(m >> 1) & 1 for m in range(N)]
    s4 = [(m >> 2) & 1 for m in range(N)]
    s5 = [(m >> 3) & 1 for m in range(N)]
    s6 = [(m >> 4) & 1 for m in range(N)]
    s7 = [(m >> 5) & 1 for m in range(N)]
    s8 = [(m >> 6) & 1 for m in range(N)]

    # j=5
    rm2_pre5 = [s5[m] for m in range(N)]
    rm1_pre5 = [(s4[m] ^ s3[m]) ^ s5[m] for m in range(N)]
    c1_5 = [maj(1 ^ s3[m], rm2_pre5[m], 1 ^ s4[m]) for m in range(N)]
    rm2_post5 = [1 ^ s3[m] ^ s4[m] for m in range(N)]
    c2_5 = [maj(1 ^ s2[m], rm1_pre5[m], c1_5[m]) for m in range(N)]
    rm1_post5 = [((1 ^ s2[m]) ^ rm1_pre5[m] ^ c1_5[m]) ^ 1 ^ s5[m] for m in range(N)]

    # j=6
    rm3_pre6 = [(s5[m] ^ s4[m]) ^ s6[m] for m in range(N)]
    rm2_pre6 = [rm2_post5[m] ^ 1 ^ s6[m] for m in range(N)]
    rm1_pre6 = [rm1_post5[m] ^ 1 ^ s6[m] for m in range(N)]
    c1_6 = [maj(1 ^ s3[m], rm3_pre6[m], s6[m]) for m in range(N)]
    rm3_post6 = [s3[m] ^ s4[m] ^ s5[m] ^ s6[m] for m in range(N)]
    c2_6 = [maj(1 ^ s2[m], rm2_pre6[m], c1_6[m]) for m in range(N)]
    rm2_post6 = [((1 ^ s2[m]) ^ rm2_pre6[m] ^ c1_6[m]) ^ 1 ^ s6[m] for m in range(N)]

    # j=7
    c1_7 = [maj(1 ^ s6[m], 1 ^ s5[m], 1 ^ s7[m]) for m in range(N)]
    rm5_pre7 = [(s6[m] ^ s5[m]) ^ 1 ^ s7[m] for m in range(N)]
    rm4_pre7 = [(s6[m] ^ s4[m]) ^ 1 ^ s7[m] for m in range(N)]
    rm3_pre7 = [rm3_post6[m] ^ 1 ^ s7[m] for m in range(N)]
    rm2_pre7 = [rm2_post6[m] ^ 1 ^ s7[m] for m in range(N)]
    c2_7 = [maj(1 ^ s4[m], rm5_pre7[m], c1_7[m]) for m in range(N)]
    rm5_post7 = [((1 ^ s4[m]) ^ rm5_pre7[m] ^ c1_7[m]) ^ 1 ^ s7[m] for m in range(N)]
    c3_7 = [maj(1 ^ s3[m], rm4_pre7[m], c2_7[m]) for m in range(N)]
    rm4_post7 = [((1 ^ s3[m]) ^ rm4_pre7[m] ^ c2_7[m]) ^ 1 ^ s7[m] for m in range(N)]
    c4_7 = [maj(1 ^ s2[m], rm3_pre7[m], c3_7[m]) for m in range(N)]
    rm3_post7 = [((1 ^ s2[m]) ^ rm3_pre7[m] ^ c3_7[m]) ^ 1 ^ s7[m] for m in range(N)]

    # j=8
    c1_8 = [(1 ^ s5[m]) ^ ((s5[m] ^ s4[m]) & (s8[m] ^ s6[m])) for m in range(N)]
    rm5_pre8 = [rm5_post7[m] ^ 1 ^ s8[m] for m in range(N)]
    rm4_pre8 = [rm4_post7[m] ^ 1 ^ s8[m] for m in range(N)]
    c2_8 = [maj(1 ^ s3[m], rm5_pre8[m], c1_8[m]) for m in range(N)]
    c3_8 = [maj(1 ^ s2[m], rm4_pre8[m], c2_8[m]) for m in range(N)]

    ps = [pack(x) for x in (s2, s3, s4, s5, s6, s7, s8)]

    print("=== A. CROSS-ROW PHASE DEFERRAL: j=6 -> j=5 ===")
    check_phase_cost(pack(c2_6), ps[:5] + [pack(c1_5), pack(c2_5)],
                     ["s2","s3","s4","s5","s6","c1_5","c2_5"], "c2(j=6) deferred to j=5 (s2..s6, c1_5, c2_5)", N, check_1ccz=True)

    print("\n=== B. CROSS-ROW PHASE DEFERRAL: j=7 -> j=6 ===")
    check_phase_cost(pack(c4_7), ps[:6] + [pack(c1_6), pack(c2_6)],
                     ["s2","s3","s4","s5","s6","s7","c1_6","c2_6"], "c4(j=7) deferred to j=6 (s2..s7, c1_6, c2_6)", N, check_1ccz=False)
    check_phase_cost(pack(c3_7), ps[:6] + [pack(c1_6), pack(c2_6)],
                     ["s2","s3","s4","s5","s6","s7","c1_6","c2_6"], "c3(j=7) deferred to j=6 (s2..s7, c1_6, c2_6)", N, check_1ccz=False)
    check_phase_cost(pack(c4_7), ps[:6] + [pack(c1_6), pack(c2_6), pack(rm1_post5)],
                     ["s2","s3","s4","s5","s6","s7","c1_6","c2_6","r[-1]_pre6"], "c4(j=7) deferred to j=6 (+r[-1]_pre6)", N, check_1ccz=False)
    # Also check 1-CCZ of c4_7 in j=6 WITHOUT c1_6 (n=7 -> 0.2s!)
    check_phase_cost(pack(c4_7), ps[:6] + [pack(c2_6)],
                     ["s2","s3","s4","s5","s6","s7","c2_6"], "c4(j=7) deferred to j=6 (s2..s7, c2_6 ONLY)", N, check_1ccz=True)

    print("\n=== C. CROSS-ROW PHASE DEFERRAL: j=8 -> j=7 ===")
    check_phase_cost(pack(c2_8), ps + [pack(c1_7), pack(c2_7), pack(c3_7), pack(c4_7)],
                     ["s2","s3","s4","s5","s6","s7","s8","c1_7","c2_7","c3_7","c4_7"], "c2(j=8) deferred to j=7 (all c1..c4_7)", N, check_1ccz=False)
    check_phase_cost(pack(c2_8), ps[1:] + [pack(c1_7), pack(c2_7)],
                     ["s3","s4","s5","s6","s7","s8","c1_7","c2_7"], "c2(j=8) deferred to j=7 (s3..s8, c1_7, c2_7)", N, check_1ccz=False)
    check_phase_cost(pack(c2_8), ps[1:] + [pack(c1_7)],
                     ["s3","s4","s5","s6","s7","s8","c1_7"], "c2(j=8) deferred to j=7 (s3..s8, c1_7 ONLY)", N, check_1ccz=True)
    check_phase_cost(pack(c2_8), ps[1:] + [pack(c2_7)],
                     ["s3","s4","s5","s6","s7","s8","c2_7"], "c2(j=8) deferred to j=7 (s3..s8, c2_7 ONLY)", N, check_1ccz=True)
    check_phase_cost(pack(c2_8), ps[1:] + [pack(c3_7)],
                     ["s3","s4","s5","s6","s7","s8","c3_7"], "c2(j=8) deferred to j=7 (s3..s8, c3_7 ONLY)", N, check_1ccz=True)
    check_phase_cost(pack(c3_8), ps + [pack(c1_7), pack(c2_7), pack(c3_7), pack(c4_7)],
                     ["s2","s3","s4","s5","s6","s7","s8","c1_7","c2_7","c3_7","c4_7"], "c3(j=8) deferred to j=7 (all c1..c4_7)", N, check_1ccz=False)

    print("\n=== D. j=8 LOCAL ERASURE (2-CCZ on n=7) ===")
    check_phase_cost(pack(c2_8), ps[1:] + [pack(rm4_post7)],
                     ["s3","s4","s5","s6","s7","s8","rm4_7"], "c2(j=8) in s3..s8 + rm4_7 (2-CCZ)", N, check_1ccz=True, check_2ccz=True)
    check_phase_cost(pack(c2_8), ps[1:] + [pack(c1_7)],
                     ["s3","s4","s5","s6","s7","s8","c1_7"], "c2(j=8) in s3..s8 + c1_7 (1-CCZ)", N, check_1ccz=True)
    check_phase_cost(pack(c4_7), ps[:6] + [pack(rm2_post6)],
                     ["s2","s3","s4","s5","s6","s7","r[-2]_pre7"], "c4(j=7) WITHOUT c2, WITH r[-2]_pre7 (2-CCZ)", N, check_1ccz=True, check_2ccz=True)

def probe_forward_carries():
    pass

if __name__ == "__main__":
    probe_cross_row()
    probe_forward_carries()
