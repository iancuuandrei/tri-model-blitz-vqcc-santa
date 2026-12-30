# SPDX-License-Identifier: Apache-2.0
"""Fast algebraic compression search for SCALE_rev on (P_enc, v) [and optional D2_LOW features].
Tests:
  1. Product of rank-1 quadratics: Q1 & Q2, Q1 & Q2 & Q3 (with general L0 ^ A*B!)
  2. Product Q1 & Stump (L0 ^ w*(L1 ^ A*B)) (like fusion36 engine/scale.py!)
  3. Affine-split decision trees: e1 = e & w, e0 = e ^ e1, separate cheap leaves
  4. Minimum symplectic rank quadratic via iterative nullspace rank reduction (simulated annealing / greedy)
  5. Both direct (h=[k>=8], t=h&lo) AND disjoint (t=e&L1&L2&L3, i=[k==8])!
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
import random
import time
from itertools import combinations
from pathlib import Path
import numpy as np

COUNCIL = Path(__file__).resolve().parents[1] / "council58"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(COUNCIL / "engine/vendor"))
sys.path.insert(0, str(COUNCIL.parent / "neon58_short"))

import short_audit as SA
from prefix import solve

def pack(arr):
    return int.from_bytes(np.packbits(arr.astype(np.uint8), bitorder="little"), "little")

def gf2_basis(cols_int):
    basis = {}
    nulls = []
    for j, w in enumerate(cols_int):
        m = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = (w, m)
                break
            a, b = basis[p]
            w ^= a
            m ^= b
        else:
            nulls.append(m)
    return basis, nulls

def eval_mask(cc_one, mask):
    v = 0
    m = mask
    while m:
        lsb = m & -m
        v ^= cc_one[lsb.bit_length() - 1]
        m ^= lsb
    return v

def best_affine_on_subset(cc_one, must1_mask, kill_mask, rng, tries=16):
    """Find affine form L such that L == 1 on must1_mask, maximizing kills (L == 0) on kill_mask!"""
    # Solve L == 1 on must1_mask: trivial particular solution is mask=1 (constant 1)!
    # Nullspace of (cc_one & must1_mask) gives ALL affine forms vanishing on must1_mask!
    _, nulls = gf2_basis([c & must1_mask for c in cc_one])
    if not nulls:
        return 1, 0  # constant 1 kills 0 points
    # A form L = 1 ^ sum(c_i * null_i) kills point x in kill_mask iff (sum c_i * null_i)(x) == 1!
    nvals = [eval_mask(cc_one, nm) & kill_mask for nm in nulls]
    best_m = 0
    best_k = 0
    # Check each basis vector + random combos + greedy
    for nm, nv in zip(nulls, nvals):
        k = nv.bit_count()
        if k > best_k:
            best_k = k; best_m = nm
    for _ in range(tries):
        m = 0; v = 0
        for nm, nv in zip(nulls, nvals):
            if rng.getrandbits(1):
                m ^= nm; v ^= nv
        k = v.bit_count()
        if k > best_k:
            best_k = k; best_m = m
    # Local 1-bit flip hill climb on nulls
    cur_m = best_m
    cur_v = eval_mask(cc_one, cur_m) & kill_mask
    for _ in range(2):
        improved = False
        for nm, nv in zip(nulls, nvals):
            cand_v = cur_v ^ nv
            if cand_v.bit_count() > cur_v.bit_count():
                cur_v = cand_v
                cur_m ^= nm
                improved = True
        if not improved:
            break
    # L = 1 ^ cur_m (equals 1 on must1_mask, 0 on cur_v inside kill_mask!)
    return 1 ^ cur_m, cur_v

def find_best_q1(cc_one, yy, active_zeros, trials=4000, seed=1):
    """Find general rank-1 quadratic Q1 = L0 ^ (A & B) such that Q1 == 1 on ALL yy,
    minimizing surviving zeros (active_zeros & Q1)!"""
    n = len(cc_one) - 1
    rng = random.Random(seed)
    best = (active_zeros.bit_count() + 1, None)
    top_q1s = []
    for t in range(trials):
        am = rng.getrandbits(n + 1)
        if (am >> 1) == 0:
            continue
        A = eval_mask(cc_one, am)
        S0 = yy & ~A
        S1 = yy & A
        # Require at least one of S0, S1 to be <= n (otherwise both L0 and B' are constant 1!)
        if S0.bit_count() > n and S1.bit_count() > n:
            continue
        # On S0: Q1 = L0 = 1, kills active_zeros & ~A where L0 == 0
        L0_m, kill0 = best_affine_on_subset(cc_one, S0, active_zeros & ~A, rng, tries=8)
        # On S1: Q1 = L0 ^ B = Bp = 1, kills active_zeros & A where Bp == 0
        Bp_m, kill1 = best_affine_on_subset(cc_one, S1, active_zeros & A, rng, tries=8)
        B_m = L0_m ^ Bp_m
        killed = kill0 | kill1
        surv = active_zeros & ~killed
        sc = surv.bit_count()
        if sc < best[0]:
            best = (sc, (L0_m, am, B_m, surv))
            if sc == 0:
                break
        if sc <= 90:
            top_q1s.append((sc, L0_m, am, B_m, surv))
    return best, top_q1s

def find_chain_q(cc_one, yy, active_zeros, depth=3, trials_per_step=4000, seed=1):
    """Greedy + multi-branch search for Q1 & Q2 [& Q3] = yy on active_zeros | yy!"""
    cur_z = active_zeros
    chain = []
    for d in range(depth):
        # First check if a single affine form already kills all cur_z!
        rng = random.Random(seed + 100 * d)
        L_m, killed = best_affine_on_subset(cc_one, yy, cur_z, rng, tries=64)
        if (cur_z & ~killed) == 0:
            chain.append(("affine", L_m, 0))
            return chain, 0
        best, _ = find_best_q1(cc_one, yy, cur_z, trials=trials_per_step, seed=seed + 100 * d)
        sc, info = best
        if info is None:
            return chain, cur_z.bit_count()
        L0_m, am, B_m, surv = info
        chain.append(("rank1", (L0_m, am, B_m), sc))
        cur_z = surv
        if sc == 0:
            return chain, 0
    return chain, cur_z.bit_count()

def search_stump_after_q1(cc_one, yy, surv_zeros, trials=20000, seed=1):
    """Check if yy can be separated from surv_zeros by a 2.5-T stump L0 ^ (w & (L1 ^ A*B))!
    Equivalently: find affine w such that on {w=0} y is affine (or constant!),
    and on {w=1} y is rank-1!
    Better yet: for a stump with L0 = L_base, on w=0 we need L_base = y;
    for y to be affine on {w=0}, we only need to check solve_mask(cc_one, yy, sub & ~w)!"""
    sub = yy | surv_zeros
    n = len(cc_one) - 1
    rng = random.Random(seed)
    aff_hits = 0
    for t in range(trials):
        wm = rng.getrandbits(n + 1)
        if (wm >> 1) == 0:
            continue
        w = eval_mask(cc_one, wm)
        m0 = sub & ~w
        m1 = sub & w
        # Check affine on m0 (fast: skip if m0 > 2*n? No, could still be affine if y==0 on m0!)
        # Actually, if yy & m0 == 0, then y == 0 on m0 trivially (L0 = 0!!),
        # which is an affine filter! What if yy & m0 != 0? Solve affine!
        b0 = solve([c & m0 for c in cc_one], yy & m0)
        if b0 is None:
            # Try swapping w and ~w!
            m0, m1 = m1, m0
            wm ^= 1
            b0 = solve([c & m0 for c in cc_one], yy & m0)
            if b0 is None:
                continue
        aff_hits += 1
        # Check if y is affine on m1 too (that would mean rank-1!)
        b1 = solve([c & m1 for c in cc_one], yy & m1)
        if b1 is not None:
            return ("rank1_1T", t + 1, wm, b0, b1)
        # Check if y on m1 is rank-1 (L1 ^ A*B):
        # Need A such that y is affine on m1 & ~A AND m1 & A!
        # Or y1_m1 = yy & m1, z_m1 = surv_zeros & m1 -> try best_q1 on (y1_m1, z_m1)!
        y1 = yy & m1
        z1 = surv_zeros & m1
        # Quick random A search for rank-1 on m1:
        for _ in range(300):
            am = rng.getrandbits(n + 1)
            if (am >> 1) == 0:
                continue
            A = eval_mask(cc_one, am)
            c0 = solve([c & (m1 & ~A) for c in cc_one], y1 & ~A)
            if c0 is None:
                continue
            c1 = solve([c & (m1 & A) for c in cc_one], y1 & A)
            if c1 is not None:
                return ("stump_2.5T", t + 1, wm, b0, am, c0, c1)
    return ("none", aff_hits)

def search_low_rank_quad_sa(cols, y, steps=8000, seed=1):
    """Minimize symplectic rank of quadratic form over its GF(2) nullspace using
    greedy basis-element flips + subspace forcing!"""
    n = len(cols)
    one = (1 << len(y)) - 1
    cc = [pack(c) for c in cols]
    pairs = list(combinations(range(n), 2))
    arr = [one] + cc + [cc[i] & cc[j] for i, j in pairs]
    basis, nulls = gf2_basis(arr)
    z = pack(y)
    part = 0
    while z:
        p = z.bit_length() - 1
        if p not in basis:
            return None
        a, b = basis[p]
        part ^= b
        z ^= a

    def to_mat(sol):
        qmask = sol >> (1 + n)
        rows = [0] * n
        mm = qmask
        while mm:
            lsb = mm & -mm
            idx = lsb.bit_length() - 1
            i, j = pairs[idx]
            rows[i] |= 1 << j
            rows[j] |= 1 << i
            mm ^= lsb
        return rows

    def symp_rank(rows):
        pivs = {}
        for rw in rows:
            while rw:
                p = rw.bit_length() - 1
                if p not in pivs:
                    pivs[p] = rw
                    break
                rw ^= pivs[p]
        return len(pivs) // 2

    # First: for any d-dimensional subspace K of GF(2)^n, check if there is a solution with K in ker(M)!
    # A matrix M has v in ker(M) iff for every row i, popcount(M[i] & v) % 2 == 0!
    part_m = to_mat(part)
    null_ms = [to_mat(nm) for nm in nulls]
    # Filter nonzero
    nz = [(nm, m) for nm, m in zip(nulls, null_ms) if any(m)]
    nulls_nz = [x[0] for x in nz]
    null_ms = [x[1] for x in nz]
    m_cnt = len(null_ms)

    # Represent each matrix as a flat vector of n*(n-1)/2 bits? Actually we want M*v = 0!
    # For a given vector v (n-bit int), M*v is an n-bit int: bit i is popcount(M[i] & v) & 1.
    def mat_vec(M, v):
        out = 0
        for i in range(n):
            if (M[i] & v).bit_count() & 1:
                out |= 1 << i
        return out

    rng = random.Random(seed)
    best_rk = symp_rank(part_m)
    best_sol = part
    # Greedy kernel growing!
    # Start with full nullspace, iteratively pick a random vector v and solve for a matrix M with M*v == 0,
    # restricting the affine subspace of allowed solutions until dim == 0!
    for restart in range(60):
        cur_p = part_m[:]
        cur_p_sol = part
        cur_nulls = list(zip(nulls_nz, null_ms))
        while cur_nulls:
            # Pick a random nonzero v (or a unit vector / pair):
            v = rng.getrandbits(n)
            if v == 0:
                continue
            # Solve sum c_j (N_j * v) == cur_p * v (an n-bit linear system over GF(2)!)
            rhs = mat_vec(cur_p, v)
            cols_v = [mat_vec(M, v) for _, M in cur_nulls]
            bas, sub_nulls = gf2_basis(cols_v)
            # Check solvability
            t_rhs = rhs
            sol_c = 0
            ok = True
            while t_rhs:
                p = t_rhs.bit_length() - 1
                if p not in bas:
                    ok = False
                    break
                a, b = bas[p]
                t_rhs ^= a
                sol_c ^= b
            if not ok:
                # Can't force this v into kernel; stop if few nulls left or try another v
                break
            # Update cur_p and cur_nulls!
            mm = sol_c
            while mm:
                lsb = mm & -mm
                j = lsb.bit_length() - 1
                cur_p_sol ^= cur_nulls[j][0]
                nm_m = cur_nulls[j][1]
                for i in range(n):
                    cur_p[i] ^= nm_m[i]
                mm ^= lsb
            rk = symp_rank(cur_p)
            if rk < best_rk:
                best_rk = rk
                best_sol = cur_p_sol
                print(f"    Kernel-grow hit! restart={restart} rank={rk} (remaining nulls={len(sub_nulls)})", flush=True)
            # Rebuild cur_nulls from sub_nulls
            new_nulls = []
            for sn in sub_nulls:
                s_sol = 0
                s_m = [0] * n
                mm = sn
                while mm:
                    lsb = mm & -mm
                    j = lsb.bit_length() - 1
                    s_sol ^= cur_nulls[j][0]
                    nm_m = cur_nulls[j][1]
                    for i in range(n):
                        s_m[i] ^= nm_m[i]
                    mm ^= lsb
                new_nulls.append((s_sol, s_m))
            cur_nulls = new_nulls
    return best_rk, best_sol

def main():
    t0 = time.time()
    db = SA.front(0)
    k255 = db["k"][:255].astype(np.int64)
    v255 = db["q"][:255].astype(np.int64) - 64
    P_enc = db["p"][:255].astype(np.int64)
    one = (1 << 255) - 1

    cols_Pv = [((w >> b) & 1) for w, nb in [(P_enc, 20), (v255, 6)] for b in range(nb)]
    p_bits = [((P_enc >> b) & 1) for b in range(20)]
    v_bits = [((v255 >> b) & 1) for b in range(6)]
    w_terms = [v_bits[i] & (p_bits[6 - i] ^ p_bits[5 - i]) for i in range(4)] + [v_bits[4] & p_bits[2]]
    um1 = 1 ^ v_bits[5] ^ p_bits[6] ^ p_bits[7] ^ w_terms[0] ^ w_terms[1] ^ w_terms[2] ^ w_terms[3] ^ w_terms[4]

    for fname, cols in [
        ("P_enc + v (26b)", cols_Pv),
        ("P_enc + v + um1 (27b)", cols_Pv + [um1]),
        ("P_enc + v + D2_LOW (32b)", cols_Pv + [um1] + w_terms),
    ]:
        print(f"\n================ {fname} ================", flush=True)
        cc_one = [one] + [pack(c) for c in cols]
        for tname, y in [
            ("k>=8 (63 ones)", (k255 >= 8).astype(int)),
            ("k==8 (51 ones)", (k255 == 8).astype(int)),
        ]:
            yy = pack(y)
            y0 = one ^ yy
            print(f"\n--- Target: {tname} ---", flush=True)
            # 1) Chain of rank-1 quadratics Q1 & Q2 & ...
            for seed in (1, 2, 3):
                chain, rem = find_chain_q(cc_one, yy, y0, depth=4, trials_per_step=3000, seed=seed)
                summary = [(c[0], c[2]) for c in chain]
                print(f"  Chain seed={seed}: {summary}, rem={rem}", flush=True)
                # If after Q1 rem <= 85, test stump!
                if len(chain) >= 1 and chain[0][0] == "rank1" and chain[0][2] <= 115:
                    L0_m, am, B_m = chain[0][1]
                    Q1 = eval_mask(cc_one, L0_m) ^ (eval_mask(cc_one, am) & eval_mask(cc_one, B_m))
                    surv1 = y0 & Q1
                    if seed == 1:
                        st = search_stump_after_q1(cc_one, yy, surv1, trials=6000, seed=seed)
                        print(f"    Stump after Q1 (surv={surv1.bit_count()}): {st[:3]}", flush=True)
            # 2) Kernel-growing low-rank quadratic search!
            if fname != "P_enc + v + um1 (27b)":
                rk, _ = search_low_rank_quad_sa(cols, y, seed=7)
                print(f"  Kernel-grow best quadratic rank: {rk}", flush=True)

    print(f"\nTotal elapsed: {time.time() - t0:.2f}s")

if __name__ == "__main__":
    main()
