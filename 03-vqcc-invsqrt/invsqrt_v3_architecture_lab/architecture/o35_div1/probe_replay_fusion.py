# SPDX-License-Identifier: Apache-2.0
"""Check if R^(10) = (r[-5]^(10), r[-4]^(10)) can be computed in 3 ANDs instead of 4 ANDs!
Also check R^(9), R^(10), R^(11) multiplicative complexity and pairwise step fusion in replay(9..15)!"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
COUNCIL = ROOT / "council58"
sys.path.insert(0, str(COUNCIL / "engine"))
from prefix import solve

def maj(a, b, c): return (a & b) ^ (a & c) ^ (b & c)

def check_R10():
    print("=== CHECK R^(10) ON 6 VARS (s4, s5, s6, s7, s8, s9) [s3 stripped] ===")
    # 64 rows
    N = 64
    s4 = [(m >> 0) & 1 for m in range(N)]
    s5 = [(m >> 1) & 1 for m in range(N)]
    s6 = [(m >> 2) & 1 for m in range(N)]
    s7 = [(m >> 3) & 1 for m in range(N)]
    s8 = [(m >> 4) & 1 for m in range(N)]
    s9 = [(m >> 5) & 1 for m in range(N)]

    # Exact R^(9):
    w1 = [(s6[m] ^ s7[m]) & (s7[m] ^ s8[m]) for m in range(N)]
    w2 = [(1 ^ s5[m] ^ s6[m] ^ s8[m]) & (s5[m] ^ s6[m] ^ w1[m]) for m in range(N)]
    rm5_9 = [1 ^ s5[m] ^ w1[m] for m in range(N)]
    rm4_9 = [s4[m] ^ s7[m] ^ w2[m] for m in range(N)]

    # Step j=9: x=~s6, y=~s5, a=~s4, b=~s3 (strip s3 -> b=1), sj=s9, ref=s7
    # cb_9 = (~s6) ^ ((s6^s5) & (s9^s7))
    w3 = [(s5[m] ^ s6[m]) & (s7[m] ^ s9[m]) for m in range(N)]
    cb9 = [(1 ^ s6[m]) ^ w3[m] for m in range(N)]
    # In frame ~s9:
    rm5_9f = [rm5_9[m] ^ 1 ^ s9[m] for m in range(N)]
    rm4_9f = [rm4_9[m] ^ 1 ^ s9[m] for m in range(N)]
    c1_9 = [maj(1 ^ s4[m], rm5_9f[m], cb9[m]) for m in range(N)]
    rm5_10 = [((1 ^ s4[m]) ^ rm5_9f[m] ^ cb9[m]) ^ 1 ^ s9[m] for m in range(N)]
    rm4_10 = [(1 ^ rm4_9f[m] ^ c1_9[m]) ^ 1 ^ s9[m] for m in range(N)]  # s3 stripped

    def pack(arr):
        v = 0
        for i, b in enumerate(arr): v |= (b << i)
        return v
    ONE = (1 << N) - 1
    p_rm5 = pack(rm5_10)
    p_rm4 = pack(rm4_10)

    # Check if r[-4]^(10)^s3 is 1-AND in (s4..s9, w1, w3)!!
    vs = [pack(x) for x in (s4, s5, s6, s7, s8, s9, w1, w3)]
    vns = ["s4", "s5", "s6", "s7", "s8", "s9", "w1", "w3"]
    aff = {}
    for m in range(1 << 9):
        val = ONE if (m & 1) else 0
        for i in range(8):
            if (m >> (i + 1)) & 1: val ^= vs[i]
        aff[val] = m
    def fmt(m):
        ts = (["1"] if m & 1 else []) + [vns[i] for i in range(8) if (m >> (i + 1)) & 1]
        return "^".join(ts) if ts else "0"

    # Check if p_rm4 is 1-AND from (s4..s9, w1, w3):
    aff_items = list(aff.items())
    found = []
    for i in range(len(aff_items)):
        va, ma = aff_items[i]
        for j in range(i + 1, len(aff_items)):
            vb, mb = aff_items[j]
            rem = p_rm4 ^ (va & vb)
            if rem in aff:
                found.append((fmt(ma), fmt(mb), fmt(aff[rem])))
                if len(found) >= 5: break
        if len(found) >= 5: break
    print(f"  1-AND for r[-4]^(10) from (s4..s9, w1, w3) [total 3 ANDs for R^(10)]: found {len(found)}!")
    for fa, fb, fl in found[:5]:
        print(f"    r[-4]^(10)^s3 = ({fa}) & ({fb}) ^ ({fl})")

    # Also check: is r[-4]^(10) QUADRATIC in (s4..s9, w1, w3)?
    q_vecs = [ONE] + vs[:] + [vs[i] & vs[j] for i in range(8) for j in range(i + 1, 8)]
    q_names = ["1"] + vns[:] + [f"{vns[i]}*{vns[j]}" for i in range(8) for j in range(i + 1, 8)]
    sol = solve(q_vecs, p_rm4)
    if sol is not None:
        terms = [q_names[i] for i in range(len(q_names)) if (sol >> i) & 1]
        print(f"  r[-4]^(10) IS QUADRATIC in (s4..s9, w1, w3)! ({len(terms)} terms): {' ^ '.join(terms)}")
        # Compute alternating rank of the quadratic form!
        M = np.zeros((8, 8), dtype=int)
        idx = 9
        for i in range(8):
            for j in range(i + 1, 8):
                if (sol >> idx) & 1:
                    M[i, j] = M[j, i] = 1
                idx += 1
        # Rank over GF(2)
        rows = [sum(int(M[i, j]) << j for j in range(8)) for i in range(8)]
        b = {}
        for r in rows:
            x = r
            while x:
                h = x.bit_length() - 1
                if h not in b: b[h] = x; break
                x ^= b[h]
        rk = len(b)
        print(f"  Alternating matrix rank over GF(2) = {rk} -> needs {rk // 2} ANDs on top of (w1, w3)!")
    else:
        print("  r[-4]^(10) is NOT quadratic in (s4..s9, w1, w3)!")

    # WAIT: What about ANY pair of consecutive steps (j, j+1) in replay(9..15)?!
    # Suppose we have current r[-5] = r0, r[-4] = r1, and two steps j, j+1!
    # Step j:   x0, y0, a0, s0, s7  (note y0 == x1, a0 == x2? No, for j and j+1: y0 = x1, a0 = y1!)
    # CHECK THAT!!
    # At j:   x0 = dig(j,-7), y0 = dig(j,-6), a0 = dig(j,-5)
    # At j+1: x1 = dig(j+1,-7) = y0, y1 = dig(j+1,-6) = a0, a1 = dig(j+1,-5)!!
    # OMG!! y0 == x1 AND a0 == y1!!
    # So TWO consecutive steps j, j+1 depend on ONLY 7 bits: (r0, x0, y0, a0, a1, m0, m1, s7)
    # where m0 = s_j ^ s_7, m1 = s_{j+1} ^ s_7!
    print("\n=== CHECK PAIR OF CONSECUTIVE STEPS (j, j+1) IN REPLAY (currently 4 ANDs) ===")
    # Fix s7=0 and s7=1 separately first, or include s7!
    # Variables: r0, x0, y0, a0, a1, sj, sjp1, s7 (8 vars = 256 rows)
    M2 = 256
    r0   = [(m >> 0) & 1 for m in range(M2)]
    x0   = [(m >> 1) & 1 for m in range(M2)]
    y0   = [(m >> 2) & 1 for m in range(M2)]
    a0   = [(m >> 3) & 1 for m in range(M2)]
    a1   = [(m >> 4) & 1 for m in range(M2)]
    sj   = [(m >> 5) & 1 for m in range(M2)]
    sjp1 = [(m >> 6) & 1 for m in range(M2)]
    s7v  = [(m >> 7) & 1 for m in range(M2)]

    # Step j: (x=x0, y=y0, a=a0, s=sj, ref=s7v)
    d0 = [(x0[m] ^ y0[m]) & (sj[m] ^ s7v[m]) for m in range(M2)]
    cb0 = [x0[m] ^ d0[m] for m in range(M2)]
    r0f = [r0[m] ^ 1 ^ sj[m] for m in range(M2)]
    c0 = [maj(a0[m], r0f[m], cb0[m]) for m in range(M2)]
    r0_1 = [(a0[m] ^ r0f[m] ^ cb0[m]) ^ 1 ^ sj[m] for m in range(M2)]
    dr1_0 = [c0[m] ^ 1 ^ sj[m] for m in range(M2)]  # wait: framed r1_next = r1^1^sj ^ b ^ c0 -> unframed r1^b^c0 (no 1^sj! Check!)
    # Check framing of r1: r1_pre_f = r1 ^ 1 ^ sj; r1_post_f = r1_pre_f ^ b ^ c0; r1_post = r1_post_f ^ 1 ^ sj = r1 ^ b ^ c0!!
    # YES! (1^sj) cancels on r1! Only c0 enters r1!

    # Step j+1: (x=y0, y=a0, a=a1, s=sjp1, ref=s7v)
    d1 = [(y0[m] ^ a0[m]) & (sjp1[m] ^ s7v[m]) for m in range(M2)]
    cb1 = [y0[m] ^ d1[m] for m in range(M2)]
    r0_1f = [r0_1[m] ^ 1 ^ sjp1[m] for m in range(M2)]
    c1 = [maj(a1[m], r0_1f[m], cb1[m]) for m in range(M2)]
    r0_2 = [(a1[m] ^ r0_1f[m] ^ cb1[m]) ^ 1 ^ sjp1[m] for m in range(M2)]
    dr1 = [c0[m] ^ c1[m] for m in range(M2)]

    def pack256(arr):
        v = 0
        for i, b in enumerate(arr): v |= (b << i)
        return v
    ONE256 = (1 << M2) - 1
    vs2 = [pack256(x) for x in (r0, x0, y0, a0, a1, sj, sjp1, s7v, d0, d1)]
    vns2 = ["r0", "x0", "y0", "a0", "a1", "sj", "sjp1", "s7", "d0", "d1"]
    q2 = [ONE256] + vs2[:] + [vs2[i] & vs2[j] for i in range(10) for j in range(i + 1, 10)]
    q2n = ["1"] + vns2[:] + [f"{vns2[i]}*{vns2[j]}" for i in range(10) for j in range(i + 1, 10)]
    sol2 = solve(q2, pack256(dr1))
    if sol2 is not None:
        terms2 = [q2n[i] for i in range(len(q2n)) if (sol2 >> i) & 1]
        print(f"  dr1 = c0 ^ c1 IS QUADRATIC in (vars, d0, d1)!! ({len(terms2)} terms): {' ^ '.join(terms2)}")
        # Compute alternating rank!
        M = np.zeros((10, 10), dtype=int)
        idx = 11
        for i in range(10):
            for j in range(i + 1, 10):
                if (sol2 >> idx) & 1:
                    M[i, j] = M[j, i] = 1
                idx += 1
        rows = [sum(int(M[i, j]) << j for j in range(10)) for i in range(10)]
        b = {}
        for r in rows:
            x = r
            while x:
                h = x.bit_length() - 1
                if h not in b: b[h] = x; break
                x ^= b[h]
        rk = len(b)
        print(f"  Alternating matrix rank over GF(2) = {rk} -> needs {rk // 2} ANDs on top of (d0, d1)!")
        print(f"  TOTAL ANDs FOR TWO CONSECUTIVE REPLAY STEPS (j, j+1): {2 + rk // 2} (vs 4 baseline!!)")
    else:
        print("  dr1 is NOT quadratic in (vars, d0, d1)")

if __name__ == "__main__":
    check_R10()
