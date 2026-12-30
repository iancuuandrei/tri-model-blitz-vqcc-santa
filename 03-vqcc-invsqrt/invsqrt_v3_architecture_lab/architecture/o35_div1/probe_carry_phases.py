# SPDX-License-Identifier: Apache-2.0
"""Check exact HMR phase cost (0.0 T quadratic vs 0.5 T 1-CCZ) for:
  - c3(j=8) given (s3..s8, r[-3]_before_8, r[-2]_before_8)
  - c4(j=8) given live wires
  - c2(j=7), c3(j=7) given live wires
  - c2(j=6) given live wires
  - AND check if j=8, j=9, j=10 have ANY free-carry / early-wire-freeing tricks!
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COUNCIL = ROOT / "council58"
sys.path.insert(0, str(COUNCIL / "engine"))
from prefix import solve

def maj(a, b, c): return (a & b) ^ (a & c) ^ (b & c)

def check_phase_cost(target_vec, basis_vecs, basis_names, label):
    n = len(basis_vecs)
    nbits = max(target_vec.bit_length(), *(v.bit_length() for v in basis_vecs))
    ONE = (1 << nbits) - 1
    q_vecs = [ONE] + basis_vecs + [basis_vecs[i] & basis_vecs[j] for i in range(n) for j in range(i + 1, n)]
    q_names = ["1"] + basis_names + [f"{basis_names[i]}*{basis_names[j]}" for i in range(n) for j in range(i + 1, n)]
    sol = solve(q_vecs, target_vec)
    if sol is not None:
        terms = [q_names[i] for i in range(len(q_names)) if (sol >> i) & 1]
        print(f"  {label}: 0.0 T (PURE QUADRATIC, {len(terms)} terms): {' ^ '.join(terms)}")
        return 0.0
    # Build GF(2) basis of q_vecs
    bmap = {}
    for v in q_vecs:
        x = v
        while x:
            h = x.bit_length() - 1
            if h not in bmap: bmap[h] = x; break
            x ^= bmap[h]
    def in_q(x):
        while x:
            h = x.bit_length() - 1
            if h not in bmap: return False
            x ^= bmap[h]
        return True
    # Check 1-CCZ: target ^ (L1 & L2 & L3) in quad
    lin = []
    for m in range(1, 1 << n):
        v = 0
        for i in range(n):
            if (m >> i) & 1: v ^= basis_vecs[i]
        lin.append((v, m))
    def fmt(m): return "^".join(basis_names[i] for i in range(n) if (m >> i) & 1)
    for i in range(len(lin)):
        va, ma = lin[i]
        for j in range(i + 1, len(lin)):
            vb, mb = lin[j]
            vab = va & vb
            for k in range(j + 1, len(lin)):
                vc, mc = lin[k]
                if in_q(target_vec ^ (vab & vc)):
                    print(f"  {label}: 0.5 T (1-CCZ!): ({fmt(ma)}) * ({fmt(mb)}) * ({fmt(mc)})")
                    return 0.5
    print(f"  {label}: > 0.5 T (not 1-CCZ in {basis_names})")
    return 1.0

def main():
    # 6 variables: s3, s4, s5, s6, s7, s8 (64 rows)
    N = 64
    def pack(arr):
        v = 0
        for i, b in enumerate(arr): v |= (b << i)
        return v
    s = [[(m >> i) & 1 for m in range(N)] for i in range(6)]
    s3, s4, s5, s6, s7, s8 = s

    # j=6 values
    cin6 = [s6[m] & (1 ^ s5[m]) for m in range(N)]
    rm2_post6 = [s4[m] ^ cin6[m] for m in range(N)]
    c1_6 = [maj(1 ^ s4[m], s6[m], cin6[m]) for m in range(N)]
    c2_6 = [maj(1 ^ s3[m], s4[m] ^ s5[m] ^ s6[m], c1_6[m]) for m in range(N)]

    # j=7 values
    cin7 = [1 ^ ((1 ^ s7[m]) & s6[m]) for m in range(N)]
    rm4_pre7 = [s6[m] ^ 1 ^ s7[m] for m in range(N)]
    rm3_pre7 = [s5[m] ^ 1 ^ s7[m] for m in range(N)]
    rm2_pre7 = [rm2_post6[m] ^ 1 ^ s7[m] for m in range(N)]
    c1_7 = [maj(1 ^ s5[m], rm4_pre7[m], cin7[m]) for m in range(N)]
    rm4_post7 = [s5[m] ^ (s6[m] & s7[m]) for m in range(N)]
    rm3_post7 = [(1 ^ s4[m]) ^ s5[m] ^ c1_7[m] for m in range(N)]
    c2_7 = [maj(1 ^ s4[m], rm3_pre7[m], c1_7[m]) for m in range(N)]
    rm2_post7 = [(1 ^ s3[m]) ^ rm2_post6[m] ^ c2_7[m] for m in range(N)]
    c3_7 = [maj(1 ^ s3[m], rm2_pre7[m], c2_7[m]) for m in range(N)]

    # j=8 values
    c1_8 = [maj(1 ^ s7[m], 1 ^ s6[m], 1 ^ s8[m]) for m in range(N)]
    rm5_pre8 = [s7[m] ^ s8[m] for m in range(N)]
    rm4_pre8 = [rm4_post7[m] ^ 1 ^ s8[m] for m in range(N)]
    c2_8 = [maj(1 ^ s5[m], rm5_pre8[m], c1_8[m]) for m in range(N)]
    c3_8 = [maj(1 ^ s4[m], rm4_pre8[m], c2_8[m]) for m in range(N)]
    rm3_pre8 = [rm3_post7[m] ^ 1 ^ s8[m] for m in range(N)]
    c4_8 = [maj(1 ^ s3[m], rm3_pre8[m], c3_8[m]) for m in range(N)]

    ps = [pack(x) for x in (s3, s4, s5, s6, s7, s8)]
    p_rm3_pre8 = pack(rm3_post7)
    p_rm2_pre8 = pack(rm2_post7)
    p_rm2_post6 = pack(rm2_post6)
    p_rm4_post7 = pack(rm4_post7)
    p_c1_7 = pack(c1_7)
    p_c2_7 = pack(c2_7)
    p_c1_6 = pack(c1_6)

    print("=== j=8 CARRIES PHASE COSTS ===")
    check_phase_cost(pack(c3_8), ps[1:] + [p_rm3_pre8], ["s4","s5","s6","s7","s8","r[-3]_pre8"], "c3(j=8) given s4..s8 + r[-3]_pre8")
    check_phase_cost(pack(c3_8), ps + [p_rm3_pre8, p_rm2_pre8], ["s3","s4","s5","s6","s7","s8","r[-3]_pre8","r[-2]_pre8"], "c3(j=8) given s3..s8 + r[-3]_pre8 + r[-2]_pre8")
    check_phase_cost(pack(c4_8), ps + [p_rm3_pre8], ["s3","s4","s5","s6","s7","s8","r[-3]_pre8"], "c4(j=8) given s3..s8 + r[-3]_pre8")

    print("\n=== j=7 CARRIES PHASE COSTS ===")
    check_phase_cost(pack(c2_7), ps[1:5] + [p_rm2_post6], ["s4","s5","s6","s7","r[-2]_pre7"], "c2(j=7) given s4..s7 + r[-2]_pre7")
    check_phase_cost(pack(c2_7), ps[1:5] + [p_rm2_post6, p_c1_6], ["s4","s5","s6","s7","r[-2]_pre7","c1(j=6)"], "c2(j=7) given s4..s7 + r[-2]_pre7 + c1(j=6)")
    check_phase_cost(pack(c3_7), ps[:5] + [p_rm2_post6], ["s3","s4","s5","s6","s7","r[-2]_pre7"], "c3(j=7) given s3..s7 + r[-2]_pre7")

    print("\n=== j=6 CARRIES PHASE COSTS ===")
    check_phase_cost(pack(c2_6), ps[:4] + [p_rm2_post6], ["s3","s4","s5","s6","r[-2]_post6"], "c2(j=6) given s3..s6 + r[-2]_post6")
    check_phase_cost(pack(c2_6), ps[:4], ["s3","s4","s5","s6"], "c2(j=6) given s3..s6 ONLY")

if __name__ == "__main__":
    main()
