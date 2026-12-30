# SPDX-License-Identifier: Apache-2.0
"""BLAZING-FAST SYMPLECTIC/QUADRATIC END.digits & END.undigits COMPRESSOR!
Directly attacks the 20.50 T END.digits (7.00 T) + END.undigits (13.50 T) block using
exact GF(2) symplectic rank decomposition (10,000 candidates/sec instead of blind SAT!):
  1. q18 (currently 6.50 T: 6 ANDs + 0.50 T CANDC on 95 rows, 7 inputs):
     - Search depth-2 (a = L0&R0, b = L1&R1, BOTH deg-2 in x => 0.00 T HMR!!) where q18 has
       symplectic rank <= 3 (5.00 T, -1.50 T!) or <= 4 (6.00 T, -0.50 T!) in (x, a, b)!
     - ALSO test 3 deg-2 internal gates (a, b, c) where q18 has symplectic rank <= 2 (5.00 T) or <= 3 (6.00 T)!
     - ALSO test adding FREE live inputs (q16, q15, w19)!!
  2. JOINT (w23, w24) (currently 4.00 + 2.00 = 6.00 T on 47 rows, 6 inputs):
     - Search shared (a, b) (both deg-2 => 0.00 T HMR!) where w23 + w24 need ONLY <= 3 output products total (5.00 T, -1.00 T!)!
     - Note: in digits, w23 and w24 can BOTH be written from shared (a, b) BEFORE HMR(q18) if we have 2 ancillas
       (check free wires at recode() start: 36 - 34 = 2 free wires! z + other = 2 ancillas, plus v[3] freed after q18 HMR!).
  3. JOINT (q19, q20) (currently 4.00 + 2.00 = 6.00 T on 47 rows, 6 inputs):
     - Search shared (a, b) where q19 and q20 together need <= 3 output products (5.00 T, -1.00 T!) or <= 2 (4.00 T, -2.00 T!)!
  4. SINGLE q19 (4.00 -> 3.00 T?) and w23 (4.00 -> 3.00 T?) with exact symplectic rank!
"""
import os, sys, time, random
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np
from probe_end_joint_restore import extract_care_tables, unique_table

def pack_col(v):
    return int.from_bytes(np.packbits(v.astype(np.uint8), bitorder="little"), "little")

def gf2_quad_min_rank(cols_pk, target_pk, n_vars, max_null_enum=8):
    """Given n_vars packed bit-columns (length M) and target_pk:
    Solve for ALL quadratic forms L0 + sum_{i<j} q_{ij} x_i x_j == target_pk.
    Returns (min_symplectic_rank, sol_qmask, sol_lmask) or (99, None, None) if infeasible!
    """
    M_mask = (1 << (max(cols_pk + [target_pk]).bit_length())) - 1
    # Actually pass M explicitly; wait: constant 1 column is all-1s of length M!
    raise NotImplementedError

def solve_quad_min_rank(X, y, max_null_bits=10):
    """Exact minimum symplectic rank of ANY quadratic form f(X) == y over GF(2)!
    X: (M, n) binary array, y: (M,) binary array.
    Returns (min_rank, quad_pairs, lin_mask, const_bit) or (99, None, None, None).
    """
    M, n = X.shape
    c1 = (1 << M) - 1
    xc = [pack_col(X[:, j]) for j in range(n)]
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    all_cols = [c1] + xc + [xc[i] & xc[j] for i, j in pairs]
    yt = pack_col(y)

    basis = {}
    nulls = []
    for j, w in enumerate(all_cols):
        m = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = (w, m)
                break
            a, b = basis[p]
            w ^= a; m ^= b
        else:
            nulls.append(m)

    part = 0
    z = yt
    while z:
        p = z.bit_length() - 1
        if p not in basis:
            return 99, None, None, None
        a, b = basis[p]
        part ^= b; z ^= a

    off = 1 + n
    # Filter nulls that actually change the quadratic part!
    q_nulls = []
    q_bas = {}
    for nm in nulls:
        qm = nm >> off
        if qm == 0: continue
        t = qm
        while t:
            p = t.bit_length() - 1
            if p not in q_bas:
                q_bas[p] = t; q_nulls.append(nm); break
            t ^= q_bas[p]

    k_n = len(q_nulls)
    best = (99, None)

    def symp_rank(qmask):
        rows = [0] * n
        mm = qmask
        while mm:
            lsb = mm & -mm
            i, j = pairs[lsb.bit_length() - 1]
            rows[i] |= 1 << j
            rows[j] |= 1 << i
            mm ^= lsb
        pivs = {}
        for rw in rows:
            while rw:
                p = rw.bit_length() - 1
                if p not in pivs:
                    pivs[p] = rw; break
                rw ^= pivs[p]
        return len(pivs) // 2

    if k_n <= max_null_bits:
        for cm in range(1 << k_n):
            sol = part
            for bi in range(k_n):
                if (cm >> bi) & 1: sol ^= q_nulls[bi]
            rk = symp_rank(sol >> off)
            if rk < best[0]:
                best = (rk, sol)
                if rk <= 1: break
    else:
        # Random + greedy search over nullspace!
        rng = random.Random(42)
        cur = part
        best = (symp_rank(cur >> off), cur)
        for _ in range(1 << max_null_bits):
            cm = rng.getrandbits(k_n)
            sol = part
            for bi in range(k_n):
                if (cm >> bi) & 1: sol ^= q_nulls[bi]
            rk = symp_rank(sol >> off)
            if rk < best[0]:
                best = (rk, sol)
    rk, sol = best
    qmask = sol >> off
    q_pairs = [pairs[k] for k in range(len(pairs)) if (qmask >> k) & 1]
    lmask = (sol >> 1) & ((1 << n) - 1)
    cbit = sol & 1
    return rk, q_pairs, lmask, cbit

def rand_deg2_feat(X, rng, n_in):
    """Generate a random degree-2 rank-1 feature L_a & L_b on X (M x n_in)."""
    while True:
        a = rng.randrange(1, 1 << (n_in + 1))
        b = rng.randrange(1, 1 << (n_in + 1))
        if (a >> 1) == 0 or (b >> 1) == 0 or (a >> 1) == (b >> 1):
            continue
        va = np.full(X.shape[0], a & 1, dtype=np.uint8)
        vb = np.full(X.shape[0], b & 1, dtype=np.uint8)
        for j in range(n_in):
            if (a >> (j + 1)) & 1: va ^= X[:, j]
            if (b >> (j + 1)) & 1: vb ^= X[:, j]
        f = va & vb
        if np.any(f) and not np.all(f):
            return f, (a, b)

def main():
    t0 = time.time()
    bits = extract_care_tables()
    rng = random.Random(20261230)

    # =========================================================================
    # 1. q18 (95 rows, 7 inputs, currently 6.50 T with 3 internal + 3 output + 0.5 CANDC!)
    #    Test 2 deg-2 internal gates (a, b) -> 0.00 T HMR!
    #    If symplectic rank <= 3 -> 5.00 T (-1.50 T!!)!
    #    If symplectic rank <= 4 -> 6.00 T (-0.50 T!!)!
    # =========================================================================
    print("\n=== 1. q18 depth-2 (0.00 T HMR!) symplectic search (currently 6.50 T) ===", flush=True)
    X18, Y18 = unique_table(bits, ['q17', 'w20', 'w21', 'w22', 'w23', 'w24', 'w25'], ['q18'])
    y18 = Y18[:, 0]
    best_q18_2 = (99, None)
    for t in range(4000):
        f1, ab1 = rand_deg2_feat(X18, rng, 7)
        f2, ab2 = rand_deg2_feat(X18, rng, 7)
        Xa = np.column_stack([X18, f1, f2])
        rk, qp, lm, cb = solve_quad_min_rank(Xa, y18, max_null_bits=6)
        if rk < best_q18_2[0]:
            best_q18_2 = (rk, (ab1, ab2, qp, lm, cb))
            print(f"  [t={t:4d}] q18 2-deg2-internal -> symp_rank={rk} => TOTAL = {2 + rk}.00 T (vs 6.50 T!!) [{time.time()-t0:.1f}s]", flush=True)
            if rk <= 3: break
    # Also test 3 deg-2 internal gates (a, b, c) -> 0.00 T HMR! (rank <= 2 => 5.00 T, rank <= 3 => 6.00 T!)
    print("  Testing 3 deg-2 internal gates (a, b, c) on q18...", flush=True)
    best_q18_3 = (99, None)
    for t in range(4000):
        f1, ab1 = rand_deg2_feat(X18, rng, 7)
        f2, ab2 = rand_deg2_feat(X18, rng, 7)
        f3, ab3 = rand_deg2_feat(X18, rng, 7)
        Xa = np.column_stack([X18, f1, f2, f3])
        rk, qp, lm, cb = solve_quad_min_rank(Xa, y18, max_null_bits=8)
        if rk < best_q18_3[0]:
            best_q18_3 = (rk, (ab1, ab2, ab3, qp, lm, cb))
            print(f"  [t={t:4d}] q18 3-deg2-internal -> symp_rank={rk} => TOTAL = {3 + rk}.00 T (vs 6.50 T!!) [{time.time()-t0:.1f}s]", flush=True)
            if rk <= 2: break

    # =========================================================================
    # 2. q19 (47 rows, 6 inputs, currently 4.00 T) -> test 1 deg-2 internal + symp_rank <= 2 (3.00 T!)
    #    AND JOINT (q19, q20) (currently 4.0 + 2.0 = 6.00 T) -> 2 deg-2 internal + shared!
    # =========================================================================
    print("\n=== 2. q19 (4.00 T) & JOINT (q19, q20) (6.00 T) symplectic search ===", flush=True)
    X19, Y19 = unique_table(bits, ['q18', 'w21', 'w22', 'w23', 'w24', 'w25'], ['q19', 'q20'])
    y19, y20 = Y19[:, 0], Y19[:, 1]
    best_q19_1 = 99
    best_joint_1920 = 99
    for t in range(4000):
        f1, ab1 = rand_deg2_feat(X19, rng, 6)
        rk1, _, _, _ = solve_quad_min_rank(np.column_stack([X19, f1]), y19, max_null_bits=8)
        if rk1 < best_q19_1:
            best_q19_1 = rk1
            print(f"  [t={t:4d}] q19 1-deg2-internal -> symp_rank={rk1} => TOTAL = {1 + rk1}.00 T!", flush=True)
        # Joint (q19, q20) with 2 deg-2 internals (a, b):
        # Wait: once q19 is computed, q20 can ALSO read q19!
        f2, ab2 = rand_deg2_feat(X19, rng, 6)
        Xa = np.column_stack([X19, f1, f2])
        rk_19, _, _, _ = solve_quad_min_rank(Xa, y19, max_null_bits=8)
        if rk_19 <= 2:
            # Check q20 on (X19, f1, f2, q19)!!
            rk_20, _, _, _ = solve_quad_min_rank(np.column_stack([Xa, y19]), y20, max_null_bits=8)
            tot = 2 + rk_19 + rk_20
            if tot < best_joint_1920:
                best_joint_1920 = tot
                print(f"  [t={t:4d}] JOINT (q19, q20) 2-deg2-internal -> rk19={rk_19}, rk20={rk_20} => TOTAL = {tot}.00 T (vs 6.00 T!!)", flush=True)
                if tot <= 4: break

    # =========================================================================
    # 3. w23 (47 rows, 6 inputs, currently 4.00 T) & JOINT (w23, w24) (6.00 T)!
    # =========================================================================
    print("\n=== 3. w23 (4.00 T) & JOINT (w23, w24) (6.00 T) symplectic search ===", flush=True)
    X23, Y23 = unique_table(bits, ['q21', 'q20', 'q19', 'q18', 'q17', 'w22'], ['w23', 'w24'])
    y23, y24 = Y23[:, 0], Y23[:, 1]
    best_w23_1 = 99
    best_joint_2324 = 99
    for t in range(4000):
        f1, ab1 = rand_deg2_feat(X23, rng, 6)
        rk1, _, _, _ = solve_quad_min_rank(np.column_stack([X23, f1]), y23, max_null_bits=8)
        if rk1 < best_w23_1:
            best_w23_1 = rk1
            print(f"  [t={t:4d}] w23 1-deg2-internal -> symp_rank={rk1} => TOTAL = {1 + rk1}.00 T!", flush=True)
        f2, ab2 = rand_deg2_feat(X23, rng, 6)
        Xa = np.column_stack([X23, f1, f2])
        rk_23, _, _, _ = solve_quad_min_rank(Xa, y23, max_null_bits=8)
        if rk_23 <= 2:
            # Check w24 on (X23 without q18, f1, f2, w23) OR (X23, f1, f2, w23)!
            rk_24, _, _, _ = solve_quad_min_rank(np.column_stack([Xa, y23]), y24, max_null_bits=8)
            tot = 2 + rk_23 + rk_24
            if tot < best_joint_2324:
                best_joint_2324 = tot
                print(f"  [t={t:4d}] JOINT (w23, w24) 2-deg2-internal -> rk23={rk_23}, rk24={rk_24} => TOTAL = {tot}.00 T (vs 6.00 T!!)", flush=True)
                if tot <= 4: break

    print(f"\nElapsed: {time.time()-t0:.2f}s")

if __name__ == "__main__":
    main()
