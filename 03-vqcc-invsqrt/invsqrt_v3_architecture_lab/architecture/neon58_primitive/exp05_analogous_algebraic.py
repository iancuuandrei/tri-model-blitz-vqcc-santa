# SPDX-License-Identifier: Apache-2.0
"""Runnable verification of two analogous algebraic primitives tested on fusion36:
  1. DIV1 restore_bundle j=7..13 low-slice (r[-5], r[-4]) mod-4 compression:
     Computes exact ANFs over GF(2) and exhaustively searches all 2^14 = 16,384
     quotient-ring reductions modulo q_j*(s_j^s_6^1)=0 and q_j*(d_{-7,j}^d_{-6,j}^1)=0
     to prove the minimum symplectic rank of r[-4] given q_7..q_13 is 7 (total 7+7 = 14 T).
  2. LIFT upper 8-bit sign-extended increment/decrement (src=[high[1]]*8, L=6, C=3):
     Verifies the associative carry identity c_{3+r} = h ^ ((c_3 ^ h) & prod_{j<r} u_j)
     exhaustively across all 2^10 = 1024 input states (h, c_3, s[0..7]).
"""
import sys
from pathlib import Path
import numpy as np

F36 = Path(__file__).resolve().parent / "fusion36_src"
sys.path.insert(0, str(F36))
sys.path.insert(0, str(F36 / "vendor"))

from logic import factors


def mul_anf(A, B):
    out = set()
    for a in A:
        for b in B:
            out.symmetric_difference_update([a | b])
    return out


def xor_anf(*args):
    out = set()
    for A in args:
        out.symmetric_difference_update(A)
    return out


def check_div1_mod4_rank():
    def var(idx):
        return {1 << idx}
    ONE_A = {0}

    # Variables: 0..12 = s[1..13], 13..16 = v[0..3], 17..23 = q_7..q_13
    r0_raw = xor_anf(var(5), var(4))
    r0_q = xor_anf(var(5), var(4))
    r1_q = xor_anf(var(5), var(3))
    rels = []
    for j in range(7, 14):
        sj = var(j - 1)
        s6 = var(5)
        qj = var(17 + j - 7)

        def dbit(k):
            i = k + j - 6
            if i >= 0:
                return var(13 + i)
            return xor_anf(ONE_A, var(-i - 1))

        d_m7, d_m6, d_m5, d_m4 = dbit(-7), dbit(-6), dbit(-5), dbit(-4)
        cin_raw = xor_anf(d_m7, mul_anf(xor_anf(sj, s6), xor_anf(d_m7, d_m6)))
        r0_raw = xor_anf(r0_raw, d_m5, cin_raw)

        rels.append(mul_anf(qj, xor_anf(sj, s6, ONE_A)))
        rels.append(mul_anf(qj, xor_anf(d_m7, d_m6, ONE_A)))

        cin_q = xor_anf(d_m7, qj)
        T0_q = xor_anf(d_m5, cin_q)
        T1_q = xor_anf(d_m4, mul_anf(d_m5, cin_q))
        add1_q = xor_anf(T1_q, mul_anf(xor_anf(ONE_A, sj), T0_q))
        r1_q = xor_anf(r1_q, add1_q, mul_anf(r0_q, T0_q))
        r0_q = xor_anf(r0_q, T0_q)

    def to_tuples(anf):
        return sorted(tuple(i for i in range(24) if (m >> i) & 1) for m in anf)

    def to_mat(anf):
        rows = [0] * 24
        for m in anf:
            if m.bit_count() == 2:
                b1 = (m & -m).bit_length() - 1
                m2 = m ^ (1 << b1)
                b2 = (m2 & -m2).bit_length() - 1
                rows[b1] ^= (1 << b2)
                rows[b2] ^= (1 << b1)
        return rows

    def gf2_rank(rows):
        basis = []
        for r in rows:
            x = r
            for b in basis:
                lb = b & -b
                if x & lb:
                    x ^= b
            if x:
                basis.append(x)
        return len(basis)

    _, pairs0 = factors(to_tuples(r0_raw))
    base = to_mat(r1_q)
    rel_mats = [to_mat(rel) for rel in rels]
    best_r = gf2_rank(base)
    cur = list(base)
    prev_g = 0
    for idx in range(1, 1 << 14):
        g = idx ^ (idx >> 1)
        bit = (g ^ prev_g).bit_length() - 1
        rm = rel_mats[bit]
        for i in range(24):
            cur[i] ^= rm[i]
        prev_g = g
        rk = gf2_rank(cur)
        if rk < best_r:
            best_r = rk

    print(f"DIV1 j=7..13 r[-5]: terms={len(r0_raw)}, deg={max(m.bit_count() for m in r0_raw)}, products={len(pairs0)}")
    print(f"DIV1 j=7..13 r[-4] given q_7..q_13: min symplectic rank over 2^14 reductions = {best_r} -> products = {best_r // 2}")
    print(f"DIV1 j=7..13 total minimum products = {len(pairs0) + best_r // 2} (matches existing 14 T sequential)")
    assert len(pairs0) == 7 and best_r // 2 == 7


def check_lift_associative_identity():
    # Exhaustive check over all 2^10 = 1024 states of (h, c3, b[0..7])
    for h in (0, 1):
        for c3 in (0, 1):
            b = np.arange(256, dtype=np.int64)
            addend = 255 if h == 1 else 0
            s = (b + addend + c3) & 255
            # Exact ripple carries c_{3+r} for r = 1..7
            c_cur = np.full(256, c3, dtype=np.int64)
            d_cur = np.full(256, c3 ^ h, dtype=np.int64)
            for r in range(1, 8):
                bi = (b >> (r - 1)) & 1
                si = (s >> (r - 1)) & 1
                c_cur = (bi & h) | (bi & c_cur) | (h & c_cur)
                u_prev = (si ^ 1) ^ h
                d_cur = d_cur & u_prev
                pred = h ^ d_cur
                assert np.array_equal(c_cur, pred), f"LIFT identity mismatch at h={h}, c3={c3}, r={r}"
    print("LIFT associative AND-chain identity verified exhaustively across all 1024 (h, c3, b[0..7]) states.")


if __name__ == "__main__":
    check_div1_mod4_rank()
    check_lift_associative_identity()
