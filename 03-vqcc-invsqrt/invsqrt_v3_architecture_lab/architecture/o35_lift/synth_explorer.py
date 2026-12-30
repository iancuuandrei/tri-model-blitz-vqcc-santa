# SPDX-License-Identifier: Apache-2.0
"""Explore minimal XOR-AND DAGs (with don't-cares) and exact 4/5-wire pebbling costs for LIFT and RECOVER."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COUNCIL = ROOT / "council58"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(ROOT / "neon58_short"))

from short_audit import formula

def check_span_gf2(basis_vecs, target_vec, care_mask):
    """Check if target_vec (masked to care_mask) lies in GF(2) linear span of basis_vecs (masked)."""
    pivots = {}
    for v in basis_vecs:
        x = v & care_mask
        while x:
            b = x.bit_length() - 1
            if b not in pivots:
                pivots[b] = x
                break
            x ^= pivots[b]
    t = target_vec & care_mask
    while t:
        b = t.bit_length() - 1
        if b not in pivots:
            return False
        t ^= pivots[b]
    return True

def gf2_rank_masked(vecs, care_mask):
    pivots = {}
    for v in vecs:
        x = v & care_mask
        while x:
            b = x.bit_length() - 1
            if b not in pivots:
                pivots[b] = x
                break
            x ^= pivots[b]
    return len(pivots)

def min_degree_with_dc(inputs, y_val, care_mask, max_deg=6):
    """Find minimum algebraic degree of any completion of (y_val on care_mask) in variables `inputs`."""
    from itertools import combinations
    n = len(inputs)
    one = care_mask
    cols = [one]
    if check_span_gf2(cols, y_val, care_mask):
        return 0
    for d in range(1, max_deg + 1):
        for comb in combinations(range(n), d):
            v = one
            for idx in comb:
                v &= inputs[idx]
            if v:
                cols.append(v)
        if check_span_gf2(cols, y_val, care_mask):
            return d
    return max_deg + 1

def pack_bits(arr):
    """Pack boolean 1D array of length <= 1024 into Python int."""
    val = 0
    for i, b in enumerate(arr):
        if b:
            val |= (1 << i)
    return val

def greedy_xor_and_synth(inp_vecs, targets, care_mask, max_gates=25, seed=0, n_cands=200):
    """Quick greedy multiplicative-complexity search over GF(2) to estimate upper bound on AND count.
    Each step picks a pair of linear combinations (L, R) maximizing reduction in residual rank / weight.
    """
    rng = np.random.default_rng(seed)
    basis = [care_mask] + [v & care_mask for v in inp_vecs]
    gates = []

    def residual_dim(cur_basis):
        # Number of targets NOT in span(cur_basis) + rank of targets mod cur_basis
        piv = {}
        for v in cur_basis:
            x = v
            while x:
                b = x.bit_length() - 1
                if b not in piv:
                    piv[b] = x; break
                x ^= piv[b]
        # Reduce targets mod piv
        rem = []
        for t in targets:
            x = t & care_mask
            while x:
                b = x.bit_length() - 1
                if b in piv:
                    x ^= piv[b]
                else:
                    break
            if x:
                rem.append(x)
        return len(rem), rem

    nrem, rem = residual_dim(basis)
    if nrem == 0:
        return 0, []

    # Helper: compute min Hamming distance of target t to span(cur_basis) approximately?
    # Better: for small care_mask (<=512 bits), exact rank of (span + new_gate) vs targets, or
    # check if ANY single product solves a target!
    for step in range(max_gates):
        k = len(basis)
        # First check if any pair of basis vectors solves a target directly?
        # Even better: pick random linear combinations L, R and score by how much (L&R) reduces
        # degree / rank / or matches a quadratic factor of a remaining target!
        best_score = -1
        best_prod = None
        # Generate linear combinations
        # Include individual basis elements + random combinations
        lin_pool = list(basis)
        for _ in range(min(n_cands, 40)):
            m = int(rng.integers(1, 1 << min(k, 20)))
            v = 0
            for i in range(min(k, 20)):
                if (m >> i) & 1:
                    v ^= basis[i]
            if v:
                lin_pool.append(v)
        # For each remaining target t, check if t is solvable by 1 product with L in lin_pool!
        solved_direct = None
        for t in rem:
            for L in lin_pool[:60]:
                # t = A + L & B  <=>  t & (~L) = A & (~L)  and  t & L = (A ^ B) & L
                # Test if t & (~L) is in span(basis & (~L))!
                invL = care_mask ^ L
                if invL == 0 or L == 0:
                    continue
                if check_span_gf2(basis, t, invL):
                    # Found exact 1-product solution for t! Need B such that (t^A) & L = B & L!
                    # Actually check if t is solvable with L as one factor!
                    # Find A in span(basis) matching t on invL:
                    piv = {}
                    for idx, v in enumerate(basis):
                        x = v & invL
                        cm = 1 << idx
                        while x:
                            b = x.bit_length() - 1
                            if b not in piv:
                                piv[b] = (x, cm); break
                            px, pm = piv[b]
                            x ^= px; cm ^= pm
                    x = t & invL; am = 0
                    while x:
                        b = x.bit_length() - 1
                        px, pm = piv[b]
                        x ^= px; am ^= pm
                    A = 0
                    for idx in range(len(basis)):
                        if (am >> idx) & 1: A ^= basis[idx]
                    # Now need B in span(basis) matching (t ^ A) on L!
                    if check_span_gf2(basis, t ^ A, L):
                        piv2 = {}
                        for idx, v in enumerate(basis):
                            x = v & L
                            cm = 1 << idx
                            while x:
                                b = x.bit_length() - 1
                                if b not in piv2:
                                    piv2[b] = (x, cm); break
                                px, pm = piv2[b]
                                x ^= px; cm ^= pm
                        x = (t ^ A) & L; bm = 0
                        while x:
                            b = x.bit_length() - 1
                            px, pm = piv2[b]
                            x ^= px; bm ^= pm
                        B = 0
                        for idx in range(len(basis)):
                            if (bm >> idx) & 1: B ^= basis[idx]
                        solved_direct = L & B
                        break
            if solved_direct is not None:
                break
        if solved_direct is not None:
            basis.append(solved_direct)
            gates.append(solved_direct)
            nrem, rem = residual_dim(basis)
            if nrem == 0:
                return len(gates), gates
            continue
        # Otherwise, not 1-product away yet -> stop greedy report
        return None, (step, nrem)
    return None, (max_gates, nrem)

def main():
    t_all, sq, c3 = formula(0)
    c_cap = np.minimum(c3, 60)
    H = ((sq + c_cap + 1) & ~1) >> 1

    db = np.load(COUNCIL / "p0.npy", mmap_mode="r")
    p_u = np.unique(db["p"].astype(np.int64))
    T = p_u >> 6
    L = p_u & 63
    h = H[T + 8192]
    q = (L + h) >> 6
    L_out = (L + h) & 63
    T_new = T + q
    s = (T < 0).astype(np.int64)
    M = np.where(T < 0, ~T, T)
    M_new = np.where(T_new < 0, ~T_new, T_new)
    A6 = M >> 7
    A5 = M >> 8

    # 1. Check minimum degrees of q[2..6] on (s, A6, c0, c1) (376 care points!)
    print("=== 1. MINIMUM ALGEBRAIC DEGREES OF q[2..6] ON 6+2 INTERFACE (376 CARE POINTS) ===")
    key512 = (s << 8) | (A6 << 2) | (q & 3)
    uk, idx = np.unique(key512, return_index=True)
    quk = q[idx]
    n_pts = len(uk)
    care = (1 << n_pts) - 1
    inp9 = [pack_bits(((uk >> b) & 1) != 0) for b in range(9)]  # c0, c1, a0..a5, s
    for bit in range(2, 7):
        yb = pack_bits(((quk >> bit) & 1) != 0)
        deg = min_degree_with_dc(inp9, yb, care, max_deg=6)
        print(f"  q[{bit}] on (c0,c1,a0..a5,s): min algebraic degree = {deg}")

    # 2. Check minimum degrees of g[0..5] on (s, A6) WITH don't-cares [glo, ghi]!
    print("\n=== 2. MINIMUM ALGEBRAIC DEGREES OF g[0..5] ON (s, A6) WITH INDIVIDUAL-BIT DON'T-CARES ===")
    glo = np.zeros(128, dtype=np.int64)
    ghi = np.zeros(128, dtype=np.int64)
    for sv in (0, 1):
        for av in range(64):
            m = (s == sv) & (A6 == av)
            glo[sv * 64 + av] = q[m].max() - 3
            ghi[sv * 64 + av] = q[m].min()
    inp7 = [pack_bits(((np.arange(128) >> b) & 1) != 0) for b in range(7)]  # a0..a5, s
    for bit in range(6):
        # Care set = positions where all values in [glo, ghi] agree on bit `bit`!
        must0 = np.array([all(((v >> bit) & 1) == 0 for v in range(glo[i], ghi[i] + 1)) for i in range(128)])
        must1 = np.array([all(((v >> bit) & 1) == 1 for v in range(glo[i], ghi[i] + 1)) for i in range(128)])
        cm = pack_bits(must0 | must1)
        yb = pack_bits(must1)
        deg = min_degree_with_dc(inp7, yb, cm, max_deg=6)
        print(f"  g[{bit}] (care={int((must0|must1).sum()):3d}/128): min algebraic degree = {deg}")

    # 3. Check 6+3 interface (A5, q_mod8) -> q[3..6] (136 care points, NO s, BOTH sides!)
    print("\n=== 3. MINIMUM ALGEBRAIC DEGREES OF q[3..6] ON 6+3 INTERFACE (136 CARE POINTS, BOTH SIDES, NO s!) ===")
    key256 = (A5 << 3) | (q & 7)
    # Include BOTH A5_old and A5_new!
    key256_all = np.concatenate([key256, ((M_new >> 8) << 3) | (q & 7)])
    q_all = np.concatenate([q, q])
    uk3, idx3 = np.unique(key256_all, return_index=True)
    quk3 = q_all[idx3]
    care3 = (1 << len(uk3)) - 1
    inp8 = [pack_bits(((uk3 >> b) & 1) != 0) for b in range(8)]  # c0,c1,c2, a0..a4
    for bit in range(3, 7):
        yb = pack_bits(((quk3 >> bit) & 1) != 0)
        deg = min_degree_with_dc(inp8, yb, care3, max_deg=5)
        print(f"  6+3 q[{bit}] on (c0,c1,c2,a0..a4): min algebraic degree = {deg}")
    # Also check g5(A5) = (A5^2 - A5 - 6)>>4 (ONLY 5 inputs, 32 rows, EVEN so g5>>1 is only 5 bits!)
    lo5 = np.full(32, 999, dtype=np.int64)
    hi5 = np.full(32, -999, dtype=np.int64)
    for A5c in (A5, M_new >> 8):
        for i in range(32):
            m = (A5c == i)
            if np.any(m):
                lo5[i] = min(lo5[i], int(q[m].min()))
                hi5[i] = max(hi5[i], int(q[m].max()))
    inp5 = [pack_bits(((np.arange(32) >> b) & 1) != 0) for b in range(5)]
    print("  6+3 g5(A5) bit-level degrees (32 rows, BOTH sides, NO s!):")
    for bit in range(1, 6):
        must0 = np.array([all(((v >> bit) & 1) == 0 for v in range(hi5[i] - 7, lo5[i] + 1) if v % 2 == 0) for i in range(32)])
        must1 = np.array([all(((v >> bit) & 1) == 1 for v in range(hi5[i] - 7, lo5[i] + 1) if v % 2 == 0) for i in range(32)])
        cm = pack_bits(must0 | must1)
        yb = pack_bits(must1)
        deg = min_degree_with_dc(inp5, yb, cm, max_deg=5)
        print(f"    g5[{bit}] (care={int((must0|must1).sum()):2d}/32): min degree = {deg}")

    # 4. CHECK B2 RESIDUAL! Remember B2 = 4*a5 + a4 + 4*(a5&a4) + 2*(a5&a3) + (a5&a2) + (a4&a3) (4 ANDs)!
    print("\n=== 4. CHECKING RESIDUAL (q_hi - B2) AND (q_hi - (A5^2>>6)) ===")
    # Check A5 = A6 >> 1 (5 bits: a1..a5) for q_hi!
    A5_6 = A6 >> 1
    for c1 in (-1, 0, 1, 2):
        for c0_v in range(-16, 17, 2):
            pred = (A5_6 * A5_6 + c1 * A5_6 + c0_v) >> 6
            d = (q >> 2) - pred
            if int(d.max() - d.min()) <= 2:
                print(f"  q_hi - ((A5^2 + {c1}*A5 + {c0_v})>>6): in [{d.min()}, {d.max()}], hist={dict(zip(*np.unique(d, return_counts=True)))}")
                break

if __name__ == "__main__":
    main()
