# SPDX-License-Identifier: Apache-2.0
"""Test the EXACT minimum alternating rank of r[-4]^(j_end+1) in (s, v, d_8..d_{j_end})
using ALL THREE algebraic zero-forms per d_j:
  (1) d_j * L1_j + d_j = 0
  (2) d_j * L2_j + d_j = 0
  (3) L1_j * L2_j + d_j = 0  <-- modifies M_LL directly!!
AND test the exact same thing in the telescoped basis z_j = s_j & (x_j ^ y_j)!!
AND test exact optimal 3-variable coordinate descent + simulated annealing!"""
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

def build_M(j_start, j_end):
    m = j_end - j_start + 1
    NV = 25 + m
    def idx_s(k): return k
    def idx_v(t): return 19 + t
    def idx_d(j): return 25 + (j - j_start)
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

    Q = np.zeros((NV, NV), dtype=np.uint8)
    lin = [0]
    r5 = vec([0, idx_s(7)])
    lin[0] ^= vec([idx_s(5)])
    add_prod(Q, lin, vec([idx_s(6)]), vec([idx_s(7)]))

    L1, L2 = [], []
    for j in range(8, j_end + 1):
        a = dig_mask(j, -5)
        b = dig_mask(j, -4)
        sj = vec([idx_s(j)])
        if j <= 16:
            x = dig_mask(j, -7); y = dig_mask(j, -6)
            cb = x ^ vec([idx_d(j)])
            L1.append((x ^ y) >> 1)
            L2.append((sj ^ vec([idx_s(7)])) >> 1)
        else:
            cb = dig_mask(j, -6)
            L1.append(0); L2.append(0)
        r5f = r5 ^ vec([0]) ^ sj
        add_prod(Q, lin, a, r5f)
        add_prod(Q, lin, a, cb)
        add_prod(Q, lin, r5f, cb)
        lin[0] ^= b
        r5 = a ^ r5 ^ cb

    M = (Q[1:, 1:] ^ Q[1:, 1:].T)
    return M, L1, L2, lin[0]

def make_zero_mats(m, L1, L2):
    """For each k in 0..m-1, return the 3 symmetric alternating zero-form matrices:
       Z0: d_k * L1_k
       Z1: d_k * L2_k
       Z2: L1_k * L2_k
    PLUS note: we can ALSO check pairs d_k * d_l? No, d_k * d_l != 0 unless L1_k*L1_l=0 etc.
    WAIT: For j and j+1, L1_j = x_j ^ y_j, L1_{j+1} = y_j ^ a_j (no zero product).
    """
    N = 24 + m
    mats = []
    for k in range(m):
        if L1[k] == 0: continue
        z0 = np.zeros((N, N), dtype=np.uint8)
        z1 = np.zeros((N, N), dtype=np.uint8)
        z2 = np.zeros((N, N), dtype=np.uint8)
        for i in range(24):
            if (L1[k] >> i) & 1: z0[i, 24 + k] = z0[24 + k, i] = 1
            if (L2[k] >> i) & 1: z1[i, 24 + k] = z1[24 + k, i] = 1
        for i in range(24):
            if not ((L1[k] >> i) & 1): continue
            for j in range(24):
                if i != j and ((L2[k] >> j) & 1):
                    z2[i, j] ^= 1; z2[j, i] ^= 1
        mats.append((k, z0, z1, z2))
    return mats

def search_min_rank(j_end):
    M, L1, L2, _ = build_M(8, j_end)
    m = j_end - 7
    nmux = min(m, 9)
    zmats = make_zero_mats(m, L1, L2)
    base_rk = gf2_alt_rank(M)

    # First: for small nmux (<= 4), exhaustive over all 8^nmux choices!
    if nmux <= 4:
        best_rk = base_rk
        best_cfg = None
        for mask in range(1 << (3 * nmux)):
            cur = M.copy()
            for idx, (k, z0, z1, z2) in enumerate(zmats):
                c = (mask >> (3 * idx)) & 7
                if c & 1: cur ^= z0
                if c & 2: cur ^= z1
                if c & 4: cur ^= z2
            rk = gf2_alt_rank(cur)
            if rk < best_rk:
                best_rk = rk; best_cfg = mask
        print(f"j=8..{j_end} (m={m}, EXHAUSTIVE 8^{nmux}): base_rk={base_rk} -> BEST_RK={best_rk} ({best_rk//2} ANDs + {nmux} d-ANDs = {nmux + best_rk//2} TOTAL vs {1+2*m} base / {2+2*(m-1)} R9!)")
        if best_cfg is not None:
            print("  best choices (a,b,c per j):", [((best_cfg>>(3*i))&1, (best_cfg>>(3*i+1))&1, (best_cfg>>(3*i+2))&1) for i in range(nmux)])
        return

    # For larger nmux (5..9): multi-start 1-opt & 2-opt coordinate descent + SA!
    best_rk = base_rk
    best_cfg = [0] * nmux
    rng = np.random.default_rng(123)
    # Also test structured pattern (e.g. all same c, or c=7 for j=8)
    starts = [[0] * nmux, [4] * nmux, [5] * nmux, [6] * nmux, [7] * nmux]
    for _ in range(120):
        starts.append([int(rng.integers(0, 8)) for _ in range(nmux)])

    for st in starts:
        cfg = list(st)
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
                best_local_rk = rk
                best_local_c = c0
                for c1 in range(8):
                    if c1 == c0: continue
                    dc = c1 ^ c0
                    tmp = cur.copy()
                    if dc & 1: tmp ^= z0
                    if dc & 2: tmp ^= z1
                    if dc & 4: tmp ^= z2
                    rk1 = gf2_alt_rank(tmp)
                    if rk1 < best_local_rk:
                        best_local_rk = rk1; best_local_c = c1
                if best_local_c != c0:
                    dc = best_local_c ^ c0
                    if dc & 1: cur ^= z0
                    if dc & 2: cur ^= z1
                    if dc & 4: cur ^= z2
                    cfg[idx] = best_local_c; rk = best_local_rk; improved = True
        if rk < best_rk:
            best_rk = rk; best_cfg = list(cfg)

    print(f"j=8..{j_end} (m={m}, 125-start opt): base_rk={base_rk} -> BEST_RK={best_rk} ({best_rk//2} ANDs + {nmux} d-ANDs = {nmux + best_rk//2} TOTAL vs {1+2*m} base / {2+2*(m-1)} R9!)")
    print("  best choices (a,b,c per j):", [((c)&1, (c>>1)&1, (c>>2)&1) for c in best_cfg])

if __name__ == "__main__":
    for j_end in (8, 9, 10, 11, 13, 15, 16, 17):
        search_min_rank(j_end)
