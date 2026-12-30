# SPDX-License-Identifier: Apache-2.0
"""Check if the telescoped basis z_j = s_j & (x_j ^ y_j) drops the alternating rank
of r[-4]^(16) below 16 ANDs! Also verify s[5] restoration lower bound."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np

def gf2_alt_rank(M):
    n = M.shape[0]
    rows = [sum(int(M[i, j]) << j for j in range(n)) for i in range(n)]
    b = {}
    for r in rows:
        x = r
        while x:
            h = x.bit_length() - 1
            if h not in b: b[h] = x; break
            x ^= b[h]
    return len(b)

def test_z_basis(j_end=15):
    """Express r[-4]^(j_end+1) in terms of z_j = s_j & (x_j ^ y_j)!
    Wait: d_j = (x_j^y_j)&(s_j^s_7) = z_j ^ (s_7 & (x_j^y_j)).
    So in the (s, v, z) basis, s_7 & (x_j^y_j) is degree 2, meaning r[-4] might have degree 3
    unless we check! Actually, let's check via exact mod-4 formula:
      R^(j_end+1) = R^(8) + sum_{j=8}^{j_end} (2 b_j - x_j - a_j) + s_7*(x_8 - y_{j_end})
                    + sum_{j=8}^{j_end} s_j * (x_j + y_j + 2 a_j)   (mod 4)!
    Notice s_j*(x_j + y_j + 2 a_j) = (s_j&(x_j^y_j)) + 2*(s_j&((x_j&y_j)^a_j))
                                   = z_j + 2*((s_j^z_j)&x_j ^ (s_j&a_j))  (mod 4)!!
    OH!! IT *IS* PURE QUADRATIC IN (s, v, z_8..z_{j_end})!!
    CHECK THAT!!
      (s_j^z_j)&x_j IS QUADRATIC IN (s, v, z)!!
      AND z_i * z_j IS QUADRATIC IN (z)!!
      AND s_7 * y_{j_end} IS QUADRATIC IN (s, v)!!
    """
    m = j_end - 7
    NV = 25 + m
    def idx_s(k): return k
    def idx_v(t): return 19 + t
    def idx_z(j): return 25 + (j - 8)
    def vec(idxs):
        x = 0
        for i in idxs: x ^= (1 << i)
        return x
    def add_prod(Q, lin, a, b):
        a0 = a & 1; b0 = b & 1
        if a0 and b0: lin[0] ^= 1
        if a0: lin[0] ^= (b & ~1)
        if b0: lin[0] ^= (a & ~1)
        av = a & ~1; bv = b & ~1
        lin[0] ^= (av & bv)
        ia = [i for i in range(1, NV) if (av >> i) & 1]
        ib = [j for j in range(1, NV) if (bv >> j) & 1]
        for i in ia:
            for j in ib:
                if i != j:
                    u, w = (i, j) if i < j else (j, i)
                    Q[u, w] ^= 1
    def dig_mask(j, pos):
        if pos == 14 - j: return vec([0])
        t = pos + j - 8
        if t >= 0: return vec([idx_v(t)])
        return vec([0, idx_s(-t)])

    # Add integer terms modulo 4 by maintaining running bit0 (linear mask r0) and bit1 (Q, lin)!
    Q = np.zeros((NV, NV), dtype=np.uint8)
    lin = [0]
    r0 = 0
    def add_bit(u):
        nonlocal r0
        add_prod(Q, lin, r0, u)
        r0 ^= u
    def add_neg_bit(u):
        # -u = 3*u = u + 2*u (mod 4)
        add_bit(u)
        lin[0] ^= u
    def add_two(u):
        lin[0] ^= u

    # R^(8) = (~s7) + 2*(s5 ^ s6*s7)
    add_bit(vec([0, idx_s(7)]))
    add_two(vec([idx_s(5)]))
    add_prod(Q, lin, vec([idx_s(6)]), vec([idx_s(7)]))

    # Telescoped sum_{j=8..j_end}:
    # + 2*b_j - x_j - a_j
    for j in range(8, j_end + 1):
        add_two(dig_mask(j, -4))
        add_neg_bit(dig_mask(j, -7))
        add_neg_bit(dig_mask(j, -5))
    # + s_7 * (x_8 - y_{j_end}) = -s_7 * y_{j_end} (since x_8 = ~s_7 -> s_7 * ~s_7 = 0!)
    # Wait: -s_7 * y_{j_end} (mod 4) = 3 * (s_7 & y_{j_end})!
    # We need to add s_7 & y_{j_end} to bit 0!! Wait: THAT'S QUADRATIC IN r0!!
    # Check: r0 has s_7 & y_{j_end} -> adding a quadratic bit to r0 makes bit1 degree 3 unless s_7*y_{j_end} is a var!
    # WAIT: y_{15} = v1 (or y_{16} = v2)! That's ONLY ONE extra variable w_tel = s_7 & y_{j_end}!!
    # Let's include w_tel as variable 25+m!
    NV += 1
    idx_tel = NV - 1
    Q2 = np.zeros((NV, NV), dtype=np.uint8)
    Q2[:NV-1, :NV-1] = Q
    Q = Q2
    # Add -w_tel = w_tel + 2*w_tel
    add_neg_bit(vec([idx_tel]))

    # Now add sum_{j=8..j_end} (z_j + 2*((s_j^z_j)&x_j ^ (s_j&a_j)))!
    L1, L2 = [], []
    for j in range(8, j_end + 1):
        x = dig_mask(j, -7); y = dig_mask(j, -6); a = dig_mask(j, -5)
        sj = vec([idx_s(j)])
        zj = vec([idx_z(j)])
        add_bit(zj)
        add_prod(Q, lin, sj ^ zj, x)
        add_prod(Q, lin, sj, a)
        L1.append((x ^ y) >> 1)
        L2.append(sj >> 1)
    # Also w_tel = s_7 & y_{j_end}:
    L1.append(vec([idx_s(7)]) >> 1)
    L2.append(dig_mask(j_end, -6) >> 1)

    M = (Q[1:, 1:] ^ Q[1:, 1:].T)
    base_rk = gf2_alt_rank(M)
    # Now optimize over ALL 3 zero-forms for each z_j AND w_tel!
    nz = m + 1
    Nmat = NV - 1
    zmats = []
    for k in range(nz):
        z0 = np.zeros((Nmat, Nmat), dtype=np.uint8)
        z1 = np.zeros((Nmat, Nmat), dtype=np.uint8)
        z2 = np.zeros((Nmat, Nmat), dtype=np.uint8)
        for i in range(24):
            if (L1[k] >> i) & 1: z0[i, 24 + k] = z0[24 + k, i] = 1
            if (L2[k] >> i) & 1: z1[i, 24 + k] = z1[24 + k, i] = 1
        for i in range(24):
            if not ((L1[k] >> i) & 1): continue
            for j in range(24):
                if i != j and ((L2[k] >> j) & 1):
                    z2[i, j] ^= 1; z2[j, i] ^= 1
        zmats.append((k, z0, z1, z2))

    # Multi-start coordinate descent
    best_rk = base_rk
    rng = np.random.default_rng(77)
    for trial in range(80):
        cfg = [0] * nz if trial == 0 else [int(rng.integers(0, 8)) for _ in range(nz)]
        cur = M.copy()
        for idx, (k, z0, z1, z2) in enumerate(zmats):
            c = cfg[idx]
            if c & 1: cur ^= z0
            if c & 2: cur ^= z1
            if c & 4: cur ^= z2
        rk = gf2_alt_rank(cur)
        improved = True
        while improved:
            improved = False
            for idx, (k, z0, z1, z2) in enumerate(zmats):
                c0 = cfg[idx]
                brk, bc = rk, c0
                for c1 in range(8):
                    if c1 == c0: continue
                    dc = c1 ^ c0
                    tmp = cur.copy()
                    if dc & 1: tmp ^= z0
                    if dc & 2: tmp ^= z1
                    if dc & 4: tmp ^= z2
                    rk1 = gf2_alt_rank(tmp)
                    if rk1 < brk: brk, bc = rk1, c1
                if bc != c0:
                    dc = bc ^ c0
                    if dc & 1: cur ^= z0
                    if dc & 2: cur ^= z1
                    if dc & 4: cur ^= z2
                    cfg[idx] = bc; rk = brk; improved = True
        if rk < best_rk: best_rk = rk
    print(f"z-basis j=8..{j_end} (m={m} + 1 w_tel = {nz} ANDs): base_rk={base_rk} -> BEST_RK={best_rk} ({best_rk//2} ANDs) -> TOTAL={nz + best_rk//2} ANDs (vs {2+2*(m-1)} R9!)")

if __name__ == "__main__":
    for je in (9, 11, 13, 15):
        test_z_basis(je)
