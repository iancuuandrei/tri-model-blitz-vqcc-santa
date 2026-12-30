# SPDX-License-Identifier: Apache-2.0
"""Test multi-row SPLIT phase repayment across j=8, j=7, j=6, j=5!
Because HMR bit m is a classical bit, (-1)^(m * (f_A ^ f_B ^ f_C)) = (-1)^(m*f_A) (-1)^(m*f_B) (-1)^(m*f_C)
so ALL quadratic (CZ) terms from j=8, j=7, j=6, j=5 combine for 0.00 T!
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, time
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

def quad_space(vecs, nbits):
    ONE = (1 << nbits) - 1
    out = [ONE] + list(vecs)
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            out.append(vecs[i] & vecs[j])
    return out

def check_split(target_vec, q_union, ccz_sets, label, nbits, check_2ccz=False):
    """q_union: list of 0-T vectors available across all rows.
    ccz_sets: list of (row_name, basis_vecs, basis_names) where 1-CCZ (0.5 T) can be emitted.
    """
    t0 = time.time()
    bmap = {}
    for v in q_union:
        x = v
        while x:
            h = x.bit_length() - 1
            if h not in bmap: bmap[h] = x; break
            x ^= bmap[h]
    pivots = sorted(bmap.keys(), reverse=True)
    for h in reversed(pivots):
        vh = bmap[h]
        for h2 in pivots:
            if h2 > h and ((bmap[h2] >> h) & 1):
                bmap[h2] ^= vh
    non_pivs = [b for b in range(nbits) if b not in bmap]
    np_idx = {b: i for i, b in enumerate(non_pivs)}
    img = [0] * nbits
    for b, i in np_idx.items():
        img[b] = 1 << i
    for h in pivots:
        rem = bmap[h] ^ (1 << h)
        r = 0
        for b, i in np_idx.items():
            if (rem >> b) & 1:
                r |= (1 << i)
        img[h] = r
    byte_tbl = []
    for byte_i in range(nbits // 8):
        tbl = [0] * 256
        base = byte_i * 8
        for val in range(1, 256):
            lsb = (val & -val).bit_length() - 1
            tbl[val] = tbl[val ^ (1 << lsb)] ^ img[base + lsb]
        byte_tbl.append(tbl)
    def red(x):
        r = 0
        i = 0
        while x:
            b = x & 255
            if b: r ^= byte_tbl[i][b]
            x >>= 8
            i += 1
        return r

    t_red = red(target_vec)
    if t_red == 0:
        print(f"  [0.0 T!!] {label}: PURE MULTI-ROW QUADRATIC!! (non_pivs={len(non_pivs)}, {time.time()-t0:.2f}s)")
        return 0.0

    # Check 1-CCZ in each allowed row basis!
    all_1ccz = {} if check_2ccz else None
    for rname, bvecs, bnames in ccz_sets:
        n = len(bvecs)
        lin = []
        for m in range(1, 1 << n):
            v = 0
            for i in range(n):
                if (m >> i) & 1: v ^= bvecs[i]
            lin.append((v, m))
        def fmt(m): return "^".join(bnames[i] for i in range(n) if (m >> i) & 1)
        for i in range(len(lin)):
            va, ma = lin[i]
            for j in range(i + 1, len(lin)):
                vb, mb = lin[j]
                vab = va & vb
                gens = [red(vab & bv) for bv in bvecs]
                mc = solve(gens, t_red)
                if mc is not None:
                    print(f"  [0.5 T! ] {label}: 1-CCZ in {rname}: ({fmt(ma)}) * ({fmt(mb)}) * ({fmt(mc)}) ({time.time()-t0:.2f}s)")
                    return 0.5
                if check_2ccz:
                    span = [0]; masks = [0]
                    for r in range(n):
                        g = gens[r]; bit = 1 << r
                        for idx in range(len(span)):
                            nv = span[idx] ^ g; nm = masks[idx] | bit
                            span.append(nv); masks.append(nm)
                            if nv and (nv ^ t_red) in all_1ccz:
                                rn0, s0 = all_1ccz[nv ^ t_red]
                                print(f"  [1.0 T  ] {label}: 2-CCZ [{rn0}: {s0}] ^ [{rname}: ({fmt(ma)})*({fmt(mb)})*({fmt(nm)})] ({time.time()-t0:.2f}s)")
                                return 1.0
                            if nv and nv not in all_1ccz:
                                all_1ccz[nv] = (rname, f"({fmt(ma)})*({fmt(mb)})*({fmt(nm)})")
    print(f"  [{'>1.0 T' if check_2ccz else '>0.5 T'} ] {label}: NOT {'2' if check_2ccz else '1'}-CCZ (non_pivs={len(non_pivs)}, {time.time()-t0:.2f}s)")
    return 1.5 if check_2ccz else 1.0

def main():
    N = 128
    s2 = [(m >> 0) & 1 for m in range(N)]
    s3 = [(m >> 1) & 1 for m in range(N)]
    s4 = [(m >> 2) & 1 for m in range(N)]
    s5 = [(m >> 3) & 1 for m in range(N)]
    s6 = [(m >> 4) & 1 for m in range(N)]
    s7 = [(m >> 5) & 1 for m in range(N)]
    s8 = [(m >> 6) & 1 for m in range(N)]

    rm2_pre5 = [s5[m] for m in range(N)]
    rm1_pre5 = [(s4[m] ^ s3[m]) ^ s5[m] for m in range(N)]
    c1_5 = [maj(1 ^ s3[m], rm2_pre5[m], 1 ^ s4[m]) for m in range(N)]
    rm2_post5 = [1 ^ s3[m] ^ s4[m] for m in range(N)]
    c2_5 = [maj(1 ^ s2[m], rm1_pre5[m], c1_5[m]) for m in range(N)]
    rm1_post5 = [((1 ^ s2[m]) ^ rm1_pre5[m] ^ c1_5[m]) ^ 1 ^ s5[m] for m in range(N)]

    rm3_pre6 = [(s5[m] ^ s4[m]) ^ s6[m] for m in range(N)]
    rm2_pre6 = [rm2_post5[m] ^ 1 ^ s6[m] for m in range(N)]
    c1_6 = [maj(1 ^ s3[m], rm3_pre6[m], s6[m]) for m in range(N)]
    rm3_post6 = [s3[m] ^ s4[m] ^ s5[m] ^ s6[m] for m in range(N)]
    c2_6 = [maj(1 ^ s2[m], rm2_pre6[m], c1_6[m]) for m in range(N)]
    rm2_post6 = [((1 ^ s2[m]) ^ rm2_pre6[m] ^ c1_6[m]) ^ 1 ^ s6[m] for m in range(N)]

    c1_7 = [maj(1 ^ s6[m], 1 ^ s5[m], 1 ^ s7[m]) for m in range(N)]
    rm5_pre7 = [(s6[m] ^ s5[m]) ^ 1 ^ s7[m] for m in range(N)]
    rm4_pre7 = [(s6[m] ^ s4[m]) ^ 1 ^ s7[m] for m in range(N)]
    rm3_pre7 = [rm3_post6[m] ^ 1 ^ s7[m] for m in range(N)]
    c2_7 = [maj(1 ^ s4[m], rm5_pre7[m], c1_7[m]) for m in range(N)]
    rm5_post7 = [((1 ^ s4[m]) ^ rm5_pre7[m] ^ c1_7[m]) ^ 1 ^ s7[m] for m in range(N)]
    c3_7 = [maj(1 ^ s3[m], rm4_pre7[m], c2_7[m]) for m in range(N)]
    rm4_post7 = [((1 ^ s3[m]) ^ rm4_pre7[m] ^ c2_7[m]) ^ 1 ^ s7[m] for m in range(N)]
    c4_7 = [maj(1 ^ s2[m], rm3_pre7[m], c3_7[m]) for m in range(N)]
    rm3_post7 = [((1 ^ s2[m]) ^ rm3_pre7[m] ^ c3_7[m]) ^ 1 ^ s7[m] for m in range(N)]

    c1_8 = [(1 ^ s5[m]) ^ ((s5[m] ^ s4[m]) & (s8[m] ^ s6[m])) for m in range(N)]
    rm5_pre8 = [rm5_post7[m] ^ 1 ^ s8[m] for m in range(N)]
    rm4_pre8 = [rm4_post7[m] ^ 1 ^ s8[m] for m in range(N)]
    c2_8 = [maj(1 ^ s3[m], rm5_pre8[m], c1_8[m]) for m in range(N)]
    c3_8 = [maj(1 ^ s2[m], rm4_pre8[m], c2_8[m]) for m in range(N)]

    ps = [pack(x) for x in (s2, s3, s4, s5, s6, s7, s8)]
    p_c1_5, p_c2_5, p_rm1_5 = pack(c1_5), pack(c2_5), pack(rm1_post5)
    p_c1_6, p_c2_6, p_rm2_6 = pack(c1_6), pack(c2_6), pack(rm2_post6)
    p_c1_7, p_c2_7, p_c3_7, p_c4_7 = pack(c1_7), pack(c2_7), pack(c3_7), pack(c4_7)
    p_rm4_7, p_rm3_7 = pack(rm4_post7), pack(rm3_post7)

    # Row live wire sets (strictly valid at the point of payment!):
    # j=5 before game_add: s2..s6, c1_5, c2_5
    w5 = (ps[:5] + [p_c1_5, p_c2_5], ["s2","s3","s4","s5","s6","c1_5","c2_5"])
    # j=6 before game_add: s2..s7, c1_6, c2_6, r[-1]_pre6 (=rm1_post5)
    w6 = (ps[:6] + [p_c1_6, p_c2_6, p_rm1_5], ["s2","s3","s4","s5","s6","s7","c1_6","c2_6","rm1_5"])
    # j=6 after game_add (w_c2 erased): s2..s6, r[-1]_pre6
    w6_after = (ps[:5] + [p_rm1_5], ["s2","s3","s4","s5","s6","rm1_5"])
    # j=7 before game_add (with rm5 freed in j=8): s2..s8, c2_7, c3_7, c4_7, r[-2]_pre7 (=rm2_post6)
    w7_no_c1 = (ps + [p_c2_7, p_c3_7, p_c4_7, p_rm2_6], ["s2","s3","s4","s5","s6","s7","s8","c2_7","c3_7","c4_7","rm2_6"])
    # j=7 after game_add (rm5, rm4, rm3 freed): s2..s7, rm2_6
    w7_after = (ps[:6] + [p_rm2_6], ["s2","s3","s4","s5","s6","s7","rm2_6"])
    # j=8 after game_add (rm5 freed): s2..s8, rm4_7, rm3_7, rm2_6
    w8_after = (ps + [p_rm4_7, p_rm3_7, p_rm2_6], ["s2","s3","s4","s5","s6","s7","s8","rm4_7","rm3_7","rm2_6"])

    q5 = quad_space(w5[0], N)
    q6 = quad_space(w6[0], N)
    q6a = quad_space(w6_after[0], N)
    q7 = quad_space(w7_no_c1[0], N)
    q7a = quad_space(w7_after[0], N)
    q8a = quad_space(w8_after[0], N)

    print("=== 1. c2(j=6) SPLIT ACROSS j=6_after + j=5 ===")
    check_split(pack(c2_6), q6a + q5, [("j5", w5[0], w5[1])], "c2(j=6) split (j6_after + j5)", N)

    print("\n=== 2. c4(j=7) SPLIT ACROSS j=7_after + j=6 + j=5 ===")
    check_split(p_c4_7, q7a + q6 + q5, [("j6", ps[:6]+[p_c1_6,p_c2_6], ["s2","s3","s4","s5","s6","s7","c1_6","c2_6"])], "c4(j=7) split (j7_after + j6 + j5)", N)

    print("\n=== 3. c3(j=7) SPLIT ACROSS j=7_after + j=6 + j=5 ===")
    check_split(p_c3_7, q7a + q6 + q5, [("j6", ps[:6]+[p_c1_6,p_c2_6], ["s2","s3","s4","s5","s6","s7","c1_6","c2_6"])], "c3(j=7) split (j7_after + j6 + j5)", N)

    print("\n=== 4. c2(j=8) SPLIT ACROSS j=8_after + j=7(no c1_7) + j=6 + j=5 ===")
    check_split(pack(c2_8), q8a + q7 + q6 + q5,
                [("j8a_sub", ps[1:] + [p_rm4_7], ["s3","s4","s5","s6","s7","s8","rm4_7"]),
                 ("j6", ps[:6]+[p_c1_6,p_c2_6], ["s2","s3","s4","s5","s6","s7","c1_6","c2_6"]),
                 ("j5", w5[0], w5[1])],
                "c2(j=8) split (j8a + j7_noc1 + j6 + j5)", N)

    print("\n=== 5. c3(j=8) SPLIT ACROSS j=8_after + j=7(no c1_7) + j=6 + j=5 ===")
    check_split(pack(c3_8), q8a + q7 + q6 + q5,
                [("j8a_sub", ps + [p_rm4_7], ["s2","s3","s4","s5","s6","s7","s8","rm4_7"]),
                 ("j6", ps[:6]+[p_c1_6,p_c2_6], ["s2","s3","s4","s5","s6","s7","c1_6","c2_6"])],
                "c3(j=8) split (j8a + j7_noc1 + j6 + j5)", N)

if __name__ == "__main__":
    main()
