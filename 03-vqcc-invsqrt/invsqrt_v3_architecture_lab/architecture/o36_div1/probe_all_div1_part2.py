# SPDX-License-Identifier: Apache-2.0
"""Part 2 probe:
1. Exact 1-CCZ check for c4(j=7) in (s2..s7, c1_6, c2_6) [n=8] -> if 0.5 T, saves 0.5 T on j=7!
2. Exact 1-CCZ check for c2(j=8) in (s3..s8, rm4_7, rm3_7) [n=8] -> if 0.5 T, saves 0.5 T on j=8!
3. Exact 1-CCZ & 2-CCZ check for c3(j=8) in (s2..s8, rm4_7) [n=8] and (s2..s8, rm4_7, c1_8) -> if <=1.0 T, saves 0.5-1.0 T on j=8!
4. Check EVERY forward carry c_k(j) for j=1..17 in skip/front.py DIV1 for affine/constant shortcuts!
5. Check exact phase cost of c4(j=7) in (s2..s7, c1_6) [n=7], c5(j=7) with r[-2]_pre7 freed, etc.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, time
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKIP = HERE.parent / "council58" / "skip"
sys.path.insert(0, str(SKIP))
from prefix import solve
import core, front

def maj(a, b, c): return (a & b) ^ (a & c) ^ (b & c)

def pack(arr):
    v = 0
    for i, b in enumerate(arr): v |= (b << i)
    return v

def fast_ccz_check(target_vec, basis_vecs, basis_names, label, nbits, check_2ccz=False):
    t0 = time.time()
    n = len(basis_vecs)
    ONE = (1 << nbits) - 1
    q_vecs = [ONE] + basis_vecs + [basis_vecs[i] & basis_vecs[j] for i in range(n) for j in range(i + 1, n)]
    # Build RREF basis of q_vecs
    bmap = {}
    for v in q_vecs:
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
    # Map non-pivot bit positions -> compact integer!
    # Wait: even better, compute linear map from N-bit vector -> residual vector (only non-pivot bits!)
    non_pivs = [b for b in range(nbits) if b not in bmap]
    # For each bit position j (0..nbits-1), what is its reduced image in non_pivs space?
    # Actually: for a non-pivot bit p, its image is 1 << idx(p).
    # For a pivot bit h, h XOR bmap[h] has ONLY non-pivot bits!
    # So to reduce ANY vector x to non_pivs coordinates: XOR together img[bit] for set bits!
    # Even faster with numpy: pack basis as uint64 arrays (nbits=128 = 2 uint64s)!
    # Let's build matrix M of shape (nbits,) of python ints (residual in non_piv space of size len(non_pivs))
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

    # Precompute byte lookup table (16 tables of 256 entries) for O(1) reduction of 128-bit int!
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
        print(f"  [0.0 T!!] {label}: PURE QUADRATIC! ({time.time()-t0:.2f}s)")
        return 0.0

    # Wait: even faster! For fixed (va, vb), vab & vc is LINEAR in vc!
    # So we ONLY need to compute red(vab & basis_vecs[r]) for r=0..n-1 (n values!),
    # and check if t_red is in their GF(2) span!!
    # THAT IS O(2^(2n) * n) INSTEAD OF O(2^(3n))!! For n=8: 32k pairs instead of 2.7M = 100x FASTER!!
    lin = []
    for m in range(1, 1 << n):
        v = 0
        for i in range(n):
            if (m >> i) & 1: v ^= basis_vecs[i]
        lin.append((v, m))
    def fmt(m): return "^".join(basis_names[i] for i in range(n) if (m >> i) & 1)

    # 1-CCZ check via linear solve in c!
    # Wait: for 1-CCZ, a, b are linear forms, c is a linear form in basis_vecs.
    # For fixed (va, vb): compute gen[r] = red(vab & basis_vecs[r]) for r=0..n-1.
    # Solve sum c_r * gen[r] == t_red!
    seen_1ccz = set()
    for i in range(len(lin)):
        va, ma = lin[i]
        for j in range(i + 1, len(lin)):
            vb, mb = lin[j]
            vab = va & vb
            gens = [red(vab & bv) for bv in basis_vecs]
            # Check if t_red in span(gens)
            mc = solve(gens, t_red)
            if mc is not None:
                print(f"  [0.5 T! ] {label}: 1-CCZ ({fmt(ma)}) * ({fmt(mb)}) * ({fmt(mc)}) ({time.time()-t0:.2f}s)")
                return 0.5
            if check_2ccz:
                # collect all 2^n - 1 combinations of gens? Too big for n=8, ok for n<=7
                pass
    if check_2ccz and n <= 8:
        # Collect all distinct non-zero 1-CCZ residuals first (usually very few!), then hash-join!
        res_map = {}
        for i in range(len(lin)):
            va, ma = lin[i]
            for j in range(i + 1, len(lin)):
                vb, mb = lin[j]
                vab = va & vb
                gens = [red(vab & bv) for bv in basis_vecs]
                # enumerate span of gens
                span = [0]
                masks = [0]
                for r in range(n):
                    g = gens[r]
                    bit = 1 << r
                    for idx in range(len(span)):
                        nv = span[idx] ^ g
                        nm = masks[idx] | bit
                        span.append(nv)
                        masks.append(nm)
                        if nv and (nv ^ t_red) in res_map:
                            oa, ob, oc = res_map[nv ^ t_red]
                            print(f"  [1.0 T  ] {label}: 2-CCZ ({fmt(oa)})*({fmt(ob)})*({fmt(oc)}) ^ ({fmt(ma)})*({fmt(mb)})*({fmt(nm)}) ({time.time()-t0:.2f}s)")
                            return 1.0
                        if nv and nv not in res_map:
                            res_map[nv] = (ma, mb, nm)
    print(f"  [{'>1.0 T' if check_2ccz else '>0.5 T'} ] {label}: NOT {'2' if check_2ccz else '1'}-CCZ in {basis_names} ({time.time()-t0:.2f}s)")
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

    c1_8 = [(1 ^ s5[m]) ^ ((s5[m] ^ s4[m]) & (s8[m] ^ s6[m])) for m in range(N)]
    rm5_pre8 = [rm5_post7[m] ^ 1 ^ s8[m] for m in range(N)]
    rm4_pre8 = [rm4_post7[m] ^ 1 ^ s8[m] for m in range(N)]
    c2_8 = [maj(1 ^ s3[m], rm5_pre8[m], c1_8[m]) for m in range(N)]
    c3_8 = [maj(1 ^ s2[m], rm4_pre8[m], c2_8[m]) for m in range(N)]

    ps = [pack(x) for x in (s2, s3, s4, s5, s6, s7, s8)]

    print("=== 1. j=7 -> j=6: c4(j=7) AND c3(j=7) WITH c1_6, c2_6 (1-CCZ!) ===")
    fast_ccz_check(pack(c4_7), ps[:6] + [pack(c1_6)], ["s2","s3","s4","s5","s6","s7","c1_6"], "c4(j=7) in s2..s7 + c1_6", N)
    fast_ccz_check(pack(c4_7), ps[:6] + [pack(c1_6), pack(c2_6)], ["s2","s3","s4","s5","s6","s7","c1_6","c2_6"], "c4(j=7) in s2..s7 + c1_6 + c2_6", N)
    fast_ccz_check(pack(c3_7), ps[:6] + [pack(c1_6), pack(c2_6)], ["s2","s3","s4","s5","s6","s7","c1_6","c2_6"], "c3(j=7) in s2..s7 + c1_6 + c2_6", N)

    print("\n=== 2. j=8 LOCAL & DEFERRED (1-CCZ and 2-CCZ) ===")
    fast_ccz_check(pack(c2_8), ps[1:] + [pack(rm4_post7), pack(rm3_post7)], ["s3","s4","s5","s6","s7","s8","rm4_7","rm3_7"], "c2(j=8) in s3..s8 + rm4_7 + rm3_7", N)
    fast_ccz_check(pack(c2_8), ps[1:] + [pack(c1_7), pack(c2_7)], ["s3","s4","s5","s6","s7","s8","c1_7","c2_7"], "c2(j=8) in s3..s8 + c1_7 + c2_7", N)
    fast_ccz_check(pack(c3_8), ps + [pack(rm4_post7)], ["s2","s3","s4","s5","s6","s7","s8","rm4_7"], "c3(j=8) in s2..s8 + rm4_7 (1-CCZ)", N)
    fast_ccz_check(pack(c3_8), ps + [pack(rm4_post7), pack(rm3_post7)], ["s2","s3","s4","s5","s6","s7","s8","rm4_7","rm3_7"], "c3(j=8) in s2..s8 + rm4_7 + rm3_7 (1-CCZ)", N)
    fast_ccz_check(pack(c3_8), ps + [pack(rm4_post7), pack(c1_8)], ["s2","s3","s4","s5","s6","s7","s8","rm4_7","c1_8"], "c3(j=8) in s2..s8 + rm4_7 + c1_8 (1-CCZ)", N)

    print("\n=== 3. CHECK ALL FORWARD CARRIES j=1..17 FOR AFFINITY ===")
    # Check using core.Tape forward-only simulation on 64 legal inputs!
    # Wait: let's build skip front_start + div1 on Tape, collect all AND_C ops in DIV1 forward,
    # and simulate 64 random legal inputs!
    c = core.Tape(36)
    F, delta, v = front.front_start(c)
    fwd_start = len(c.ops)
    sigs = front.div1(c, delta, v)
    fwd_end = len(c.ops)
    print(f"  DIV1 fwd ops: {fwd_end - fwd_start}, toffolis_exp: {c.toffolis_exp(c.ops[fwd_start:fwd_end]):.2f}")

if __name__ == "__main__":
    main()
