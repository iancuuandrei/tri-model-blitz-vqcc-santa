# SPDX-License-Identifier: Apache-2.0
"""Systematically probe ALL exact algebraic erasure / early-wire-freeing wins in
architecture/council58/skip DIV1 (m=7, Q=36, 320.5 T):
  1. j=6: is c2(j=6) 0.0-T quadratic in (s2..s6, r[-1]_pre6)?  -> -0.50 T!
  2. j=7: is c4(j=7) 0.0-T or 0.5-T in (s2..s7, r[-2]_pre7, r[-1]_pre7) WITHOUT rm4 (c2)? -> -0.50 to -1.00 T!
          Also WITH rm4 (c2) + r[-2]_pre7!
  3. j=8 bundled with j=7: free r[-5] inside j=8 -> cost of erasing c2(j=8) in live wires! -> -0.50 to -1.00 T!
     Also free BOTH r[-5] and r[-4] (via cross) inside j=8 -> cost of erasing c3(j=8)!
  4. Check j=7..13 replay in z-basis (m=7) just in case!
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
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

def check_phase_cost(target_vec, basis_vecs, basis_names, label, nbits):
    n = len(basis_vecs)
    ONE = (1 << nbits) - 1
    q_vecs = [ONE] + basis_vecs + [basis_vecs[i] & basis_vecs[j] for i in range(n) for j in range(i + 1, n)]
    q_names = ["1"] + basis_names + [f"{basis_names[i]}*{basis_names[j]}" for i in range(n) for j in range(i + 1, n)]
    sol = solve(q_vecs, target_vec)
    if sol is not None:
        terms = [q_names[i] for i in range(len(q_names)) if (sol >> i) & 1]
        print(f"  [0.0 T!!] {label}: PURE QUADRATIC ({len(terms)} terms): {' ^ '.join(terms)}")
        return 0.0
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
                    print(f"  [0.5 T! ] {label}: 1-CCZ ({fmt(ma)}) * ({fmt(mb)}) * ({fmt(mc)})")
                    return 0.5
    print(f"  [>0.5 T ] {label}: NOT 1-CCZ in {basis_names}")
    return 1.0

def main():
    # Variables: s2, s3, s4, s5, s6, s7, s8 (7 vars = 128 rows!)
    N = 128
    s2 = [(m >> 0) & 1 for m in range(N)]
    s3 = [(m >> 1) & 1 for m in range(N)]
    s4 = [(m >> 2) & 1 for m in range(N)]
    s5 = [(m >> 3) & 1 for m in range(N)]
    s6 = [(m >> 4) & 1 for m in range(N)]
    s7 = [(m >> 5) & 1 for m in range(N)]
    s8 = [(m >> 6) & 1 for m in range(N)]

    # --- Exact j=5 low bits (r[-2], r[-1]) ---
    # Before j=5: r[-2]=1, r[-1]=1^s4^s3; cin=~s4, bits=[~s3, ~s2, ...]
    rm2_pre5 = [1 ^ 1 ^ s5[m] for m in range(N)]              # framed by ~s5
    rm1_pre5 = [(1 ^ s4[m] ^ s3[m]) ^ 1 ^ s5[m] for m in range(N)]
    c1_5 = [maj(1 ^ s3[m], rm2_pre5[m], 1 ^ s4[m]) for m in range(N)]
    rm2_post5 = [((1 ^ s3[m]) ^ rm2_pre5[m] ^ (1 ^ s4[m])) ^ 1 ^ s5[m] for m in range(N)]
    c2_5 = [maj(1 ^ s2[m], rm1_pre5[m], c1_5[m]) for m in range(N)]
    rm1_post5 = [((1 ^ s2[m]) ^ rm1_pre5[m] ^ c1_5[m]) ^ 1 ^ s5[m] for m in range(N)]
    # Check: rm2_post5 == 1^s3^s4
    assert rm2_post5 == [1 ^ s3[m] ^ s4[m] for m in range(N)]

    # --- Exact j=6 low bits (r[-3], r[-2], r[-1]) ---
    # Before j=6: r[-3]=1^s5^s4, r[-2]=rm2_post5, r[-1]=rm1_post5; cin=s6, bits=[~s3, ~s2, ~s1, ...]
    rm3_pre6 = [(1 ^ s5[m] ^ s4[m]) ^ 1 ^ s6[m] for m in range(N)]
    rm2_pre6 = [rm2_post5[m] ^ 1 ^ s6[m] for m in range(N)]
    rm1_pre6 = [rm1_post5[m] ^ 1 ^ s6[m] for m in range(N)]
    c1_6 = [maj(1 ^ s3[m], rm3_pre6[m], s6[m]) for m in range(N)]
    rm3_post6 = [((1 ^ s3[m]) ^ rm3_pre6[m] ^ s6[m]) ^ 1 ^ s6[m] for m in range(N)]
    c2_6 = [maj(1 ^ s2[m], rm2_pre6[m], c1_6[m]) for m in range(N)]
    rm2_post6 = [((1 ^ s2[m]) ^ rm2_pre6[m] ^ c1_6[m]) ^ 1 ^ s6[m] for m in range(N)]
    # Check rm3_post6 == s3^s4^s5^s6
    assert rm3_post6 == [s3[m] ^ s4[m] ^ s5[m] ^ s6[m] for m in range(N)]

    # --- Exact j=7 low bits ([y], r[-5], r[-4], r[-3], r[-2]) ---
    # x=dig(-7)=~s6, y=dig(-6)=~s5, cin=a^x^s6^one = ~s7 (since x==s6!)
    # bits=[-5:~s4, -4:~s3, -3:~s2, -2:~s1]
    # Before j=7: r[-5]=s6^s5, r[-4]=s6^s4, r[-3]=rm3_post6, r[-2]=rm2_post6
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

    # --- Exact j=8 low bits ([y], r[-5], r[-4], r[-3]) ---
    # x=dig(-7)=~s5, y=dig(-6)=~s4, ref=s6 (not in flip since -6+8=2<6 -> flip=[s5,s4], s6 not in flip!)
    # Wait: check dig(k) at j=8: i=k+8-6=k+2. k=-7->i=-5->s5, k=-6->i=-4->s4.
    # cin = where(s8 == s6, ~s5, ~s4) = (~s5) ^ ((s5^s4) & (s8^s6))!
    # bits=[-5:~s3, -4:~s2, -3:~s1]
    c1_8 = [(1 ^ s5[m]) ^ ((s5[m] ^ s4[m]) & (s8[m] ^ s6[m])) for m in range(N)]
    rm5_pre8 = [rm5_post7[m] ^ 1 ^ s8[m] for m in range(N)]
    rm4_pre8 = [rm4_post7[m] ^ 1 ^ s8[m] for m in range(N)]
    c2_8 = [maj(1 ^ s3[m], rm5_pre8[m], c1_8[m]) for m in range(N)]
    c3_8 = [maj(1 ^ s2[m], rm4_pre8[m], c2_8[m]) for m in range(N)]

    ps = [pack(x) for x in (s2, s3, s4, s5, s6, s7, s8)]

    print("=== 1. PROBE j=6: c2(j=6) ERASURE WITH r[-1]_pre6 LIVE ===")
    check_phase_cost(pack(c2_6), ps[:5] + [pack(rm1_post5)], ["s2","s3","s4","s5","s6","r[-1]_pre6"], "c2(j=6) given s2..s6 + r[-1]_pre6", N)
    check_phase_cost(pack(c2_6), ps[:5], ["s2","s3","s4","s5","s6"], "c2(j=6) given s2..s6 ONLY", N)

    print("\n=== 2. PROBE j=7: c4(j=7) ERASURE (WITH & WITHOUT c2(j=7), WITH r[-2]_pre7) ===")
    check_phase_cost(pack(c4_7), ps[:6] + [pack(rm2_post6)], ["s2","s3","s4","s5","s6","s7","r[-2]_pre7"], "c4(j=7) WITHOUT c2, WITH r[-2]_pre7", N)
    check_phase_cost(pack(c4_7), ps[:6] + [pack(c2_7), pack(rm2_post6)], ["s2","s3","s4","s5","s6","s7","c2_7","r[-2]_pre7"], "c4(j=7) WITH c2 + r[-2]_pre7", N)
    check_phase_cost(pack(c4_7), ps[:6] + [pack(c2_7)], ["s2","s3","s4","s5","s6","s7","c2_7"], "c4(j=7) WITH c2 ONLY (baseline=0.5 T)", N)
    check_phase_cost(pack(c4_7), ps[:6] + [pack(c1_7), pack(rm2_post6)], ["s2","s3","s4","s5","s6","s7","c1_7","r[-2]_pre7"], "c4(j=7) WITH c1_7 + r[-2]_pre7", N)

    print("\n=== 3. PROBE j=8 (BUNDLED WITH j=7): c2(j=8) & c3(j=8) ERASURE ===")
    # After game_add on r[-4..6] (with r[-5] freed inside j=8): live are s2..s8, r[-4]_pre8 (=rm4_post7), r[-3]_pre8 (=rm3_post7)!
    check_phase_cost(pack(c2_8), ps[1:] + [pack(rm4_post7)], ["s3","s4","s5","s6","s7","s8","r[-4]_pre8"], "c2(j=8) given s3..s8 + r[-4]_pre8", N)
    check_phase_cost(pack(c2_8), ps[1:], ["s3","s4","s5","s6","s7","s8"], "c2(j=8) given s3..s8 ONLY", N)
    check_phase_cost(pack(c2_8), ps[1:] + [pack(c1_8)], ["s3","s4","s5","s6","s7","s8","c1_8"], "c2(j=8) given s3..s8 + c1_8", N)
    check_phase_cost(pack(c2_8), ps[1:] + [pack(c1_8), pack(rm4_post7)], ["s3","s4","s5","s6","s7","s8","c1_8","r[-4]_pre8"], "c2(j=8) given s3..s8 + c1_8 + r[-4]_pre8", N)
    check_phase_cost(pack(c3_8), ps + [pack(rm3_post7)], ["s2","s3","s4","s5","s6","s7","s8","r[-3]_pre8"], "c3(j=8) given s2..s8 + r[-3]_pre8", N)
    check_phase_cost(pack(c3_8), ps + [pack(rm4_post7), pack(rm3_post7)], ["s2","s3","s4","s5","s6","s7","s8","r[-4]_pre8","r[-3]_pre8"], "c3(j=8) given s2..s8 + r[-4]_pre8 + r[-3]_pre8", N)

if __name__ == "__main__":
    main()
