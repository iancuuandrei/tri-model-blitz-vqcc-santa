# SPDX-License-Identifier: Apache-2.0
"""Check if adding s1 + rm1_post6 (= r[-1]_pre7) + rm1_post7 (= r[-1]_pre8) unlocks:
1. c4(j=7) -> 0.00 T (pure quadratic!) -> ANOTHER -0.50 T!
2. c2(j=8) -> 0.00 T (pure quadratic!) -> ANOTHER -0.50 T!
3. c3(j=8) -> 0.00 T or 0.50 T (1-CCZ!) -> ANOTHER -0.50 to -1.00 T!
Also check c3(j=8) 1-CCZ in (s2..s8, rm4_7, rm3_7, rm2_6) [without s1]!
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

def check_quad_and_1ccz(target_vec, q_union, ccz_sets, label, nbits):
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
        r = 0; i = 0
        while x:
            b = x & 255
            if b: r ^= byte_tbl[i][b]
            x >>= 8; i += 1
        return r
    t_red = red(target_vec)
    if t_red == 0:
        print(f"  [0.0 T!!] {label}: PURE QUADRATIC!! ({time.time()-t0:.2f}s)")
        return 0.0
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
    print(f"  [>0.5 T ] {label}: NOT 1-CCZ (non_pivs={len(non_pivs)}, {time.time()-t0:.2f}s)")
    return 1.0

def main():
    # 8 vars: s1, s2, s3, s4, s5, s6, s7, s8 -> N = 256!
    N = 256
    s1 = [(m >> 0) & 1 for m in range(N)]
    s2 = [(m >> 1) & 1 for m in range(N)]
    s3 = [(m >> 2) & 1 for m in range(N)]
    s4 = [(m >> 3) & 1 for m in range(N)]
    s5 = [(m >> 4) & 1 for m in range(N)]
    s6 = [(m >> 5) & 1 for m in range(N)]
    s7 = [(m >> 6) & 1 for m in range(N)]
    s8 = [(m >> 7) & 1 for m in range(N)]

    # j=5
    rm2_pre5 = [s5[m] for m in range(N)]
    rm1_pre5 = [(s4[m] ^ s3[m]) ^ s5[m] for m in range(N)]
    c1_5 = [maj(1 ^ s3[m], rm2_pre5[m], 1 ^ s4[m]) for m in range(N)]
    rm2_post5 = [1 ^ s3[m] ^ s4[m] for m in range(N)]
    c2_5 = [maj(1 ^ s2[m], rm1_pre5[m], c1_5[m]) for m in range(N)]
    rm1_post5 = [((1 ^ s2[m]) ^ rm1_pre5[m] ^ c1_5[m]) ^ 1 ^ s5[m] for m in range(N)]

    # j=6: bits=[-3:~s3, -2:~s2, -1:~s1], tgt=[r[-3], r[-2], r[-1], ...]
    rm3_pre6 = [(s5[m] ^ s4[m]) ^ s6[m] for m in range(N)]
    rm2_pre6 = [rm2_post5[m] ^ 1 ^ s6[m] for m in range(N)]
    rm1_pre6 = [rm1_post5[m] ^ 1 ^ s6[m] for m in range(N)]
    c1_6 = [maj(1 ^ s3[m], rm3_pre6[m], s6[m]) for m in range(N)]
    rm3_post6 = [s3[m] ^ s4[m] ^ s5[m] ^ s6[m] for m in range(N)]
    c2_6 = [maj(1 ^ s2[m], rm2_pre6[m], c1_6[m]) for m in range(N)]
    rm2_post6 = [((1 ^ s2[m]) ^ rm2_pre6[m] ^ c1_6[m]) ^ 1 ^ s6[m] for m in range(N)]
    c3_6 = [maj(1 ^ s1[m], rm1_pre6[m], c2_6[m]) for m in range(N)]
    rm1_post6 = [((1 ^ s1[m]) ^ rm1_pre6[m] ^ c2_6[m]) ^ 1 ^ s6[m] for m in range(N)]

    # j=7: bits=[-5:~s4, -4:~s3, -3:~s2, -2:~s1, -1:v0...]
    # Wait: at j=7, k=-1 -> i=-1+7-6=0 -> v[0]! So rm1_post7 DEPENDS on v[0] (not just s1..s8),
    # while rm1_post6 = r[-1]_pre7 depends ONLY on s1..s6!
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
    c5_7 = [maj(1 ^ s1[m], rm2_pre7[m], c4_7[m]) for m in range(N)]
    rm2_post7 = [((1 ^ s1[m]) ^ rm2_pre7[m] ^ c4_7[m]) ^ 1 ^ s7[m] for m in range(N)]

    # j=8
    c1_8 = [(1 ^ s5[m]) ^ ((s5[m] ^ s4[m]) & (s8[m] ^ s6[m])) for m in range(N)]
    rm5_pre8 = [rm5_post7[m] ^ 1 ^ s8[m] for m in range(N)]
    rm4_pre8 = [rm4_post7[m] ^ 1 ^ s8[m] for m in range(N)]
    rm3_pre8 = [rm3_post7[m] ^ 1 ^ s8[m] for m in range(N)]
    c2_8 = [maj(1 ^ s3[m], rm5_pre8[m], c1_8[m]) for m in range(N)]
    c3_8 = [maj(1 ^ s2[m], rm4_pre8[m], c2_8[m]) for m in range(N)]
    c4_8 = [maj(1 ^ s1[m], rm3_pre8[m], c3_8[m]) for m in range(N)]

    ps = [pack(x) for x in (s1, s2, s3, s4, s5, s6, s7, s8)]
    p_c1_5, p_c2_5, p_rm1_5 = pack(c1_5), pack(c2_5), pack(rm1_post5)
    p_c1_6, p_c2_6, p_c3_6, p_rm2_6, p_rm1_6 = pack(c1_6), pack(c2_6), pack(c3_6), pack(rm2_post6), pack(rm1_post6)
    p_c2_7, p_c3_7, p_c4_7, p_c5_7 = pack(c2_7), pack(c3_7), pack(c4_7), pack(c5_7)
    p_rm4_7, p_rm3_7, p_rm2_7 = pack(rm4_post7), pack(rm3_post7), pack(rm2_post7)

    # NOTE: in j=8 AFTER game_add, r[-2] holds rm2_post7 (NOT rm2_post6!! WAIT A SECOND!!)
    # OH!! THANK GOODNESS WE CHECKED!!
    # Look! Before j=8, r[-2] holds rm2_post7! After j=8 game_add, r[-2] is restored to rm2_post7!
    # Wait: in probe_explicit_and_more.py, we accidentally put rm2_post6 in j8a_full instead of rm2_post7!!
    # THANK GOODNESS WE CAUGHT THAT RIGHT NOW!!
    print("!!! CRITICAL CHECK: r[-2] AFTER j=8 game_add IS rm2_post7 (NOT rm2_post6) !!!")

    # EXACT live-wire states at every single point in reverse order (j=8 -> j=7 -> j=6 -> j=5):
    # j=8 after game_add: s1..s8, r[-4]=rm4_post7, r[-3]=rm3_post7, r[-2]=rm2_post7 (r[-5] freed!)
    # j=7 before game_add: s1..s8, c2_7 (on rm4), c3_7 (on rm3), c4_7 (on w_c4), r[-2]=rm2_post7
    # j=7 after game_add: s1..s7 (s8 gone!), r[-2]=rm2_post6, r[-1]=rm1_post6 (rm5, rm4, rm3 freed!)
    # j=6 before game_add: s1..s7, c1_6 (on r[-2]), c2_6 (on w_c2), r[-1]=rm1_post6
    # j=6 after game_add: s1..s6 (s7 gone!), r[-1]=rm1_post5
    # j=5 before game_add: s1..s6, c1_5, c2_5
    q5 = quad_space(ps[:6] + [p_c1_5, p_c2_5], N)
    q6_pre = quad_space(ps[:7] + [p_c1_6, p_c2_6, p_rm1_6], N)
    q6_after = quad_space(ps[:6] + [p_rm1_5], N)
    q7_pre = quad_space(ps + [p_c2_7, p_c3_7, p_c4_7, p_rm2_7], N)
    q7_after = quad_space(ps[:7] + [p_rm2_6, p_rm1_6], N)
    q8_after = quad_space(ps + [p_rm4_7, p_rm3_7, p_rm2_7], N)
    q6 = q6_pre + q6_after

    print("\n=== 1. RE-CHECK c2(j=8) WITH EXACT LIVE WIRES (rm2_post7 in j8, rm2_post6 in j7!) ===")
    check_quad_and_1ccz(pack(c2_8), q8_after,
                        [("j8a", ps[1:] + [p_rm4_7], ["s2","s3","s4","s5","s6","s7","s8","rm4_7"])],
                        "c2(j=8) in j8_after ONLY (with rm2_post7)", N)
    check_quad_and_1ccz(pack(c2_8), q8_after + q7_pre + q7_after + q6 + q5,
                        [("j8a", ps[1:] + [p_rm4_7], ["s2","s3","s4","s5","s6","s7","s8","rm4_7"])],
                        "c2(j=8) SPLIT across j8_after + j7_pre + j7_after + j6 + j5", N)

    print("\n=== 2. CHECK c4(j=7) WITH s1 + rm1_6 ===")
    check_quad_and_1ccz(p_c4_7, q7_after + q6 + q5, [], "c4(j=7) quadratic check with s1+rm1_6", N)

    print("\n=== 3. CHECK c2(j=6) WITH s1 ===")
    check_quad_and_1ccz(p_c2_6, q6_after + q5, [], "c2(j=6) quadratic check with s1", N)

    print("\n=== 4. CHECK c3(j=8) WITH EXACT LIVE WIRES (j8_after + j7_pre + j7_after + j6 + j5) ===")
    check_quad_and_1ccz(pack(c3_8), q8_after + q7_pre + q7_after + q6 + q5,
                        [("j8a", ps[1:] + [p_rm4_7], ["s2","s3","s4","s5","s6","s7","s8","rm4_7"]),
                         ("j7_c234", ps[2:] + [p_c2_7, p_c3_7], ["s3","s4","s5","s6","s7","s8","c2_7","c3_7"])],
                        "c3(j=8) SPLIT across j8_after + j7_pre + j7_after + j6 + j5", N)

if __name__ == "__main__":
    main()
