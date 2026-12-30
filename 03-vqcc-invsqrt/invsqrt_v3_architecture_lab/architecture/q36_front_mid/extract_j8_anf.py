# SPDX-License-Identifier: Apache-2.0
"""Extract exact Z/CZ/CCZ ANF formulas for DIV1 j=8 early r[-5] release + 1-CCZ c2(j=8) erasure."""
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

def main():
    N = 256
    s1 = [(m >> 0) & 1 for m in range(N)]
    s2 = [(m >> 1) & 1 for m in range(N)]
    s3 = [(m >> 2) & 1 for m in range(N)]
    s4 = [(m >> 3) & 1 for m in range(N)]
    s5 = [(m >> 4) & 1 for m in range(N)]
    s6 = [(m >> 5) & 1 for m in range(N)]
    s7 = [(m >> 6) & 1 for m in range(N)]
    s8 = [(m >> 7) & 1 for m in range(N)]

    rm2_pre5 = [s5[m] for m in range(N)]
    rm1_pre5 = [(s4[m] ^ s3[m]) ^ s5[m] for m in range(N)]
    c1_5 = [maj(1 ^ s3[m], rm2_pre5[m], 1 ^ s4[m]) for m in range(N)]
    rm2_post5 = [1 ^ s3[m] ^ s4[m] for m in range(N)]
    c2_5 = [maj(1 ^ s2[m], rm1_pre5[m], c1_5[m]) for m in range(N)]
    rm1_post5 = [((1 ^ s2[m]) ^ rm1_pre5[m] ^ c1_5[m]) ^ 1 ^ s5[m] for m in range(N)]

    rm3_pre6 = [(s5[m] ^ s4[m]) ^ s6[m] for m in range(N)]
    rm2_pre6 = [rm2_post5[m] ^ 1 ^ s6[m] for m in range(N)]
    rm1_pre6 = [rm1_post5[m] ^ 1 ^ s6[m] for m in range(N)]
    c1_6 = [maj(1 ^ s3[m], rm3_pre6[m], s6[m]) for m in range(N)]
    rm3_post6 = [s3[m] ^ s4[m] ^ s5[m] ^ s6[m] for m in range(N)]
    c2_6 = [maj(1 ^ s2[m], rm2_pre6[m], c1_6[m]) for m in range(N)]
    rm2_post6 = [((1 ^ s2[m]) ^ rm2_pre6[m] ^ c1_6[m]) ^ 1 ^ s6[m] for m in range(N)]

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
    rm2_post7 = [((1 ^ s1[m]) ^ rm2_pre7[m] ^ c4_7[m]) ^ 1 ^ s7[m] for m in range(N)]

    c1_8 = [(1 ^ s5[m]) ^ ((s5[m] ^ s4[m]) & (s8[m] ^ s6[m])) for m in range(N)]
    rm5_pre8 = [rm5_post7[m] ^ 1 ^ s8[m] for m in range(N)]
    c2_8 = [maj(1 ^ s3[m], rm5_pre8[m], c1_8[m]) for m in range(N)]

    # 1. Exact quadratic ANF of rm5_post7 in (s4, s5, s6, s7)!
    ONE = (1 << N) - 1
    vs = [pack(x) for x in (s3, s4, s5, s6, s7, s8, rm4_post7, rm3_post7)]
    vnames = ["s3", "s4", "s5", "s6", "s7", "s8", "rm4", "rm3"]

    def solve_quad(target, vecs, names):
        q = [ONE] + list(vecs)
        qn = ["1"] + list(names)
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                q.append(vecs[i] & vecs[j])
                qn.append(f"{names[i]}*{names[j]}")
        sol = solve(q, target)
        assert sol is not None
        return [qn[i] for i in range(len(qn)) if (sol >> i) & 1]

    print("1. rm5_post7 =", " ^ ".join(solve_quad(pack(rm5_post7), vs[1:5], vnames[1:5])))
    # 2. Exact quadratic residual of c2_8 ^ ((s3^s5) & (s6^s8) & (s4^s7^rm4)) in (s3..s8, rm4, rm3)!
    ccz_term = [(s3[m] ^ s5[m]) & (s6[m] ^ s8[m]) & (s4[m] ^ s7[m] ^ rm4_post7[m]) for m in range(N)]
    rem = pack([c2_8[m] ^ ccz_term[m] for m in range(N)])
    vs_full = [pack(x) for x in (s1, s2, s3, s4, s5, s6, s7, s8, rm4_post7, rm3_post7, rm2_post7)]
    vn_full = ["s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "rm4", "rm3", "rm2"]
    print("2. c2_8 = (s3^s5)*(s6^s8)*(s4^s7^rm4) ^", " ^ ".join(solve_quad(rem, vs_full, vn_full)))
    # Check WITHOUT rm3! Notice vs[:7] doesn't even need rm3 or rm2!!

if __name__ == "__main__":
    main()
