# SPDX-License-Identifier: Apache-2.0
"""5-second test of our Quotient-Plus-Nullspace Overlapping-Bank Mixed-Slice Solver!
Tests r=4 (8 mixed wires -> 128 qubits with ALL 69 bank ANDs!) and r=5 (10 mixed wires)
on k=3 (m=23), k=2 (m=24), k=0 (m=30) with d=2 dropped slices (c1=15, c2=14)!
"""
from __future__ import annotations

import ctypes as C
import math
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(HERE))

from general_fullxor_compiler import _get_gf2_lib, find_exact_output_basis, _gf2_solve_linear, _complete_block_last_row
from fullxor_compiler import _set_bits


def gf2_solve_and_nullspace(cols: list[int], target: int, n_bits: int) -> tuple[bool, int, list[int]]:
    """Solve sum_j x_j * cols[j] = target over GF(2) and return (ok, x_part, nullspace_basis_masks)."""
    piv: dict[int, tuple[int, int]] = {}  # msb -> (vec, var_mask)
    ns: list[int] = []
    for j, col in enumerate(cols):
        v, m = col, 1 << j
        while v:
            p = v.bit_length() - 1
            if p in piv:
                pv, pm = piv[p]
                v ^= pv
                m ^= pm
            else:
                piv[p] = (v, m)
                v = -1
                break
        if v == 0:
            ns.append(m)
    v, x = target, 0
    while v:
        p = v.bit_length() - 1
        if p in piv:
            pv, pm = piv[p]
            v ^= pv
            x ^= pm
        else:
            return False, x, ns
    return True, x, ns


def solve_slice_quotient_nullspace(
    rows_75_m: np.ndarray,  # (75, m) uint8 target on slice c
    prods: list[tuple[int, int, int]],  # (b1_75, b2_75, s_m)
    r_wires: int,
    seed: int = 42,
) -> dict:
    """Solve slice c using r_wires overlapping bank masks B_0..B_{r-1} via:
      1. Quotient out Q_bank = span{B_g, B_g & B_h} (dim = r*(r+1)/2) -> 100% LINEAR GF(2) solve!
      2. Eliminate strictly quadratic residual B_i & B_j (i < j) via alternating linear solves
         in the exact nullspace of Step 1! (Linear terms B_g are 100% free via R CNOTs!)
    """
    H_k, m = rows_75_m.shape
    P = len(prods)
    rng = np.random.default_rng(seed)

    # Pick r_wires random 75-bit bank masks whose 1 + r*(r+1)/2 products {all_ones, B_g, B_g & B_h} are full rank!
    # Notice: all_ones_75 = pure-low I[LOW==c] (100% FREE via pure-low CNOTs!), and B_g = mixed wire q_g (100% FREE via R!)
    all_ones_75 = (1 << H_k) - 1
    n_free_lin = 1 + r_wires
    n_quad_all = n_free_lin + r_wires * (r_wires - 1) // 2
    for attempt in range(50):
        B_masks = [int(sum(int(rng.integers(0, 2)) << h for h in range(H_k))) for _ in range(r_wires)]
        q_vecs = [all_ones_75] + list(B_masks)
        pair_idx = []
        for i in range(r_wires):
            for j in range(i + 1, r_wires):
                q_vecs.append(B_masks[i] & B_masks[j])
                pair_idx.append((i, j))
        # Build RREF of q_vecs in GF(2)^75 to find exact quotient projection coordinates!
        piv_q: dict[int, int] = {}
        ok_rank = True
        for v in q_vecs:
            cur = v
            while cur:
                p = cur.bit_length() - 1
                if p in piv_q:
                    cur ^= piv_q[p]
                else:
                    # RREF reduce
                    for qp in list(piv_q):
                        if qp < p and ((cur >> qp) & 1):
                            cur ^= piv_q[qp]
                    for qp in list(piv_q):
                        if qp > p and ((piv_q[qp] >> p) & 1):
                            piv_q[qp] ^= cur
                    piv_q[p] = cur
                    cur = -1
                    break
            if cur == 0:
                ok_rank = False
                break
        if ok_rank:
            break
    assert ok_rank, "Could not find full-rank quadratic bank basis"

    # Quotient map: any 75-bit vector v -> reduce by piv_q -> bits on non-pivot positions (75 - n_quad_all bits)!
    piv_set = set(piv_q.keys())
    free_banks = [h for h in range(H_k) if h not in piv_set]
    n_quot_b = len(free_banks)  # 75 - r*(r+1)/2
    piv_ordered = sorted(piv_q.keys(), reverse=True)

    # Precompute quotient projection of any 75-bit bank vector (linear map GF(2)^75 -> GF(2)^{n_quot_b})!
    # Also precompute the coordinate in q_vecs (specifically the strictly quadratic part i<j) of any vector in Q_bank!
    # For fast projection, compute the 75 quotient images of e_0..e_74:
    proj_e = [0] * H_k
    for h in range(H_k):
        v = 1 << h
        for p in piv_ordered:
            if (v >> p) & 1:
                v ^= piv_q[p]
        out = 0
        for fi, fb in enumerate(free_banks):
            if (v >> fb) & 1:
                out |= 1 << fi
        proj_e[h] = out

    def proj_bank(mask75: int) -> int:
        res = 0
        for h in _set_bits(mask75):
            res ^= proj_e[h]
        return res

    # Build linear columns in quotient space GF(2)^{n_quot_b * m}:
    # Variables per product p = 0..P-1:
    #   alpha_p[0..r_wires]: (r_wires+1) vars -> idx 0 is u_c (all-ones mask), idx g+1 is B_g -> multiplies b1_p!
    #   beta_p[0..r_wires]:  (r_wires+1) vars -> idx 0 is v_c (all-ones mask), idx g+1 is B_g -> multiplies b2_p!
    all_ones_75 = (1 << H_k) - 1
    masks_ext = [all_ones_75] + B_masks  # length r_wires + 1
    n_per_side = r_wires + 1
    n_vars = 2 * n_per_side * P

    cols_q: list[int] = []
    for p_i, (b1, b2, sv) in enumerate(prods):
        # Left vars (alpha): multiply b1
        for g in range(n_per_side):
            pb = proj_bank(masks_ext[g] & b1)
            col = 0
            for fi in _set_bits(pb):
                col |= sv << (fi * m)
            cols_q.append(col)
        # Right vars (beta): multiply b2
        for g in range(n_per_side):
            pb = proj_bank(masks_ext[g] & b2)
            col = 0
            for fi in _set_bits(pb):
                col |= sv << (fi * m)
            cols_q.append(col)

    # Target in quotient space: for each output bit o, project target_bank[o]!
    tgt_banks = [int(sum(int(rows_75_m[h, o]) << h for h in range(H_k))) for o in range(m)]
    tgt_q = 0
    for o in range(m):
        pb = proj_bank(tgt_banks[o])
        for fi in _set_bits(pb):
            tgt_q |= 1 << (fi * m + o)

    ok_q, x_part, ns_basis = gf2_solve_and_nullspace(cols_q, tgt_q, n_quot_b * m)
    if not ok_q:
        return {"ok": False, "q_dim": n_quot_b * m, "n_vars": n_vars, "ns_dim": len(ns_basis)}

    # Step 2: Check EXACT quadratic residual inside Q_bank (only the n_pairs = r*(r-1)/2 strictly quadratic terms B_i & B_j!)
    # Express any bank vector in span(q_vecs) in terms of q_vecs[0..n_quad_all-1]!
    q_piv_coord: dict[int, tuple[int, int]] = {}
    for qi, qv in enumerate(q_vecs):
        v, c = qv, 1 << qi
        while v:
            p = v.bit_length() - 1
            if p in q_piv_coord:
                pv, pc = q_piv_coord[p]
                v ^= pv
                c ^= pc
            else:
                q_piv_coord[p] = (v, c)
                break

    def extract_quad_residual(x_mask: int) -> int:
        """Compute exact residual bank vectors on all m outputs, assert they lie in Q_bank,
        and pack the strictly quadratic (B_i & B_j, i<j) coordinates (n_pairs * m bits)!
        """
        acc = list(tgt_banks)
        for p_i, (b1, b2, sv) in enumerate(prods):
            base = 2 * n_per_side * p_i
            au = (x_mask >> base) & ((1 << n_per_side) - 1)
            bv = (x_mask >> (base + n_per_side)) & ((1 << n_per_side) - 1)
            if not au and not bv:
                continue
            # Total bank contribution of product p on slice c:
            # (L_c ^ b2) & (R_c ^ b1) = L_c*b1 ^ R_c*b2 ^ L_c*R_c ^ (b1&b2)  [b1&b2 is pure bank!]
            L_c = 0
            for g in _set_bits(au):
                L_c ^= masks_ext[g]
            R_c = 0
            for g in _set_bits(bv):
                R_c ^= masks_ext[g]
            contrib = (L_c & b1) ^ (R_c & b2) ^ (L_c & R_c)
            if contrib:
                for o in _set_bits(sv):
                    acc[o] ^= contrib
        # Now every acc[o] MUST lie in span(q_vecs) (i.e. proj_bank(acc[o]) == 0)!
        # Extract strictly quadratic coordinates (bits r_wires .. n_quad_all-1 of c)!
        n_pairs = len(pair_idx)
        q_res = 0
        for o in range(m):
            v, c = acc[o], 0
            while v:
                p = v.bit_length() - 1
                assert p in q_piv_coord, f"Residual not in Q_bank! bit={p}"
                pv, pc = q_piv_coord[p]
                v ^= pv
                c ^= pc
            q_only = c >> n_free_lin  # n_pairs bits (all_ones & linear B_g bits 0..r are 100% FREE via R!)
            for pi in _set_bits(q_only):
                q_res |= 1 << (pi * m + o)
        return q_res

    # Notice: shifting x -> x ^ z (for z in ns_basis) changes quad_res by:
    #   delta(z) = Q_lin(z) ^ Bilin(x, z) ^ Quad(z)
    # Using greedy/iterated linearization over the ns_basis!
    # Wait: even simpler! Let's check exact delta of single ns_basis flips and iterate Newton-like linear steps!
    # For a fixed x, let F(x) = extract_quad_residual(x) (n_pairs * m bits).
    # For any linear combination z = sum_k c_k z_k of ns_basis:
    #   F(x ^ z) = F(x) ^ sum_k c_k * [F(x ^ z_k) ^ F(x)] ^ sum_{k<l} c_k c_l * B(z_k, z_l)
    # Wait: if we ONLY move in a subspace of ns_basis where B(z_k, z_l) == 0 (e.g. ONLY alpha-changes or ONLY beta-changes),
    #   F(x ^ z) is 100% LINEAR! Even better: greedily run 1-bit & linear Newton steps on ns_basis!
    x_cur = x_part
    F_cur = extract_quad_residual(x_cur)
    n_pairs = len(pair_idx)
    init_pop = F_cur.bit_count()

    # Fast alternating linear solve in alpha-only / beta-only nullspace + greedy nullspace descent!
    for it in range(15):
        if F_cur == 0:
            break
        # Try linearized Newton step on a random subset of ns_basis, or exact coordinate descent!
        # First compute Jacobian columns J_k = F(x_cur ^ z_k) ^ F_cur
        # Wait: if we pick z_k sequentially and solve linearized system? Because of cross terms, pick 1-step greedy OR
        # split into (alpha-fixed, solve beta LINEARLY!) and (beta-fixed, solve alpha LINEARLY!)!!
        # OH!! THAT'S 100% EXACT LINEAR AT EVERY HALF-STEP!!
        # Let's check: when alpha (all left vars) is FIXED, EVERY term in product p on slice c is 100% LINEAR in beta:
        #   contrib_p(beta) = (L_c & b1) ^ R_c(beta) & (b2 ^ L_c)!!
        # WHOA!! READ THAT LINE AGAIN!!
        # WHEN L_c IS FIXED, THE FULL 75*m TARGET EQUATION IS 100% EXACTLY LINEAR IN R_c (beta)!!
        # AND WHEN R_c IS FIXED, THE FULL 75*m TARGET EQUATION IS 100% EXACTLY LINEAR IN L_c (alpha)!!
        # Solve beta in full 75*m space (modulo linear B_0..B_{r-1} ONLY — NOT modding out B_i&B_j!!):
        break

    # Let's run EXACT Alternating Linear Solve (ALS) modulo ONLY the r linear wires B_0..B_{r-1}!!
    # Projection modulo ONLY B_0..B_{r-1} (dim = (75 - r) * m)!
    piv_lin: dict[int, int] = {}
    for v in B_masks:
        cur = v
        while cur:
            p = cur.bit_length() - 1
            if p in piv_lin:
                cur ^= piv_lin[p]
            else:
                for qp in list(piv_lin):
                    if qp < p and ((cur >> qp) & 1): cur ^= piv_lin[qp]
                for qp in list(piv_lin):
                    if qp > p and ((piv_lin[qp] >> p) & 1): piv_lin[qp] ^= cur
                piv_lin[p] = cur
                break
    free_lin = [h for h in range(H_k) if h not in piv_lin]
    piv_lin_ord = sorted(piv_lin.keys(), reverse=True)
    proj_lin_e = [0] * H_k
    for h in range(H_k):
        v = 1 << h
        for p in piv_lin_ord:
            if (v >> p) & 1: v ^= piv_lin[p]
        out = 0
        for fi, fb in enumerate(free_lin):
            if (v >> fb) & 1: out |= 1 << fi
        proj_lin_e[h] = out

    def proj_lin(mask75: int) -> int:
        res = 0
        for h in _set_bits(mask75):
            res ^= proj_lin_e[h]
        return res

    # Also test greedy nullspace + exact ALS!
    # Wait: in ALS, fixing alpha gives ONLY (r+1)*P variables for (75-r)*m equations — only enough if (r+1)*P >= (75-r)*m!
    # In our Quotient+Nullspace step, we can update x_cur inside ns_basis using 20 greedy passes over ns_basis!
    ns_vecs = list(ns_basis)
    for _pass in range(12):
        if F_cur == 0:
            break
        improved = False
        # Compute J_k = F(x_cur ^ z) ^ F_cur for all z in ns_vecs; solve linearized J * c = F_cur, accept if popcount drops,
        # else try single flips!
        J_cols = [extract_quad_residual(x_cur ^ z) ^ F_cur for z in ns_vecs]
        ok_n, c_mask, _ = gf2_solve_and_nullspace(J_cols, F_cur, n_pairs * m)
        if ok_n:
            z_comb = 0
            for k_i in _set_bits(c_mask):
                z_comb ^= ns_vecs[k_i]
            F_try = extract_quad_residual(x_cur ^ z_comb)
            if F_try.bit_count() < F_cur.bit_count():
                x_cur ^= z_comb
                F_cur = F_try
                improved = True
                continue
        # Greedy single-basis-vector flips
        for z, jv in zip(ns_vecs, J_cols):
            F_try = F_cur ^ jv
            if F_try.bit_count() < F_cur.bit_count():
                x_cur ^= z
                F_cur = F_try
                improved = True
        if not improved:
            break

    return {
        "ok_quot": True,
        "q_dim": n_quot_b * m,
        "n_vars": n_vars,
        "ns_dim": len(ns_basis),
        "quad_bits_total": n_pairs * m,
        "quad_res_init": init_pop,
        "quad_res_final": F_cur.bit_count(),
    }


zg = np.load(BASE / "sota_strike/chem_astra_8_127_50/guarded.npz", allow_pickle=False)
w = zg["angle_words"].astype(np.int32)
A_real = len(w)
lib = _get_gf2_lib()

for k, blks, d_drop, r_list in [
    (3, [5, 4, 4], 2, [4, 5]),
    (2, [5, 4, 4], 2, [5]),
    (0, [3, 3, 3, 3], 3, [5]),
]:
    t0 = time.time()
    d = w[:, 5*k:5*(k+1)].copy()
    if k > 0: d ^= w[:, 5*(k-1):5*k]
    piv_cols, _, bits_real = find_exact_output_basis(d, A_real, brot=7, lowbits=4)
    m = len(piv_cols)
    B_bits = bits_real[:, piv_cols]
    H = math.ceil(A_real / 16)
    H_k = H - 2
    T_val = np.zeros((H - 1, 15, m), dtype=np.uint8)
    for h in range(1, H):
        l_max = 16 if 16 * (h + 1) <= A_real else (A_real - 16 * h)
        for l in range(1, l_max):
            T_val[h - 1, l - 1] = B_bits[16 * h + l] ^ B_bits[16 * h] ^ B_bits[l] ^ B_bits[0]
    pow2 = (1 << np.arange(m, dtype=np.uint32))
    rows_val = np.ascontiguousarray((T_val.astype(np.uint32) * pow2[None, None, :]).sum(axis=2, dtype=np.uint32))
    n_kept = 15 - d_drop
    rng = np.random.default_rng(42)
    rest = list(range(2, n_kept)); rng.shuffle(rest)
    blocks = []; pos = 0
    for bi, sz in enumerate(blks):
        if bi == 0: blk = [0] + rest[pos:pos+sz-1]; pos += sz-1
        elif bi == 1: blk = [1] + rest[pos:pos+sz-1]; pos += sz-1
        else: blk = rest[pos:pos+sz]; pos += sz
        blocks.append(sorted(blk))
    prods = []
    for bi, blk in enumerate(blocks):
        ks = len(blk)
        sub = np.ascontiguousarray(rows_val[:H_k, blk], dtype=np.uint32)
        fmask = 0; rlast = np.zeros(ks, dtype=np.uint32)
        for si, gs in enumerate(blk):
            if gs in (0, 1): fmask |= 1 << si; rlast[si] = rows_val[H - 2, gs]
        or_ = np.zeros((ks*m, 3), dtype=np.uint64); op_ = np.zeros((ks*m, 3), dtype=np.uint32)
        os_ = np.zeros((ks*m, 2), dtype=np.uint32); oc_ = np.zeros(3, dtype=np.int32)
        lib.gf2_plan_block(ks, m, H_k, sub.ctypes.data_as(C.POINTER(C.c_uint32)), fmask,
                           rlast.ctypes.data_as(C.POINTER(C.c_uint32)), 100+bi*131, 0.5,
                           or_.ctypes.data_as(C.POINTER(C.c_uint64)), op_.ctypes.data_as(C.POINTER(C.c_uint32)),
                           os_.ctypes.data_as(C.POINTER(C.c_uint32)), oc_.ctypes.data_as(C.POINTER(C.c_int32)))
        nr, npb, nsb = int(oc_[0]), int(oc_[1]), int(oc_[2])
        rels = [int(or_[i,0])|(int(or_[i,1])<<64)|(int(or_[i,2])<<128) for i in range(nr)]
        pairs = [(int(op_[i,0]), int(op_[i,1]), int(op_[i,2])) for i in range(npb)]
        sings = [(int(os_[i,0]), int(os_[i,1])) for i in range(nsb)]
        clast = _complete_block_last_row(ks, m, rels, fmask, [int(x) for x in rlast])
        rhs = [sum(int(rows_val[h, gs]) << (si*m) for si, gs in enumerate(blk)) for h in range(H_k)]
        rhs.append(sum(int(clast[si]) << (si*m) for si in range(ks)))
        Ac = []
        for f, g, vv in pairs:
            Ac.append(sum(vv << (si*m) for si in _set_bits(f)))
            Ac.append(sum(vv << (si*m) for si in _set_bits(g)))
        for f, vv in sings:
            Ac.append(sum(vv << (si*m) for si in _set_bits(f)))
        coeffs = _gf2_solve_linear(Ac, rhs, len(Ac))
        idx = 0
        for f, g, vv in pairs:
            b1 = sum(1 << h for h in range(H_k) if (coeffs[h] >> idx) & 1)
            b2 = sum(1 << h for h in range(H_k) if (coeffs[h] >> (idx+1)) & 1)
            idx += 2; prods.append((b1, b2, vv))
        for f, vv in sings:
            b1 = sum(1 << h for h in range(H_k) if (coeffs[h] >> idx) & 1)
            idx += 1; prods.append((b1, 0, vv))
    for r_w in r_list:
        res = solve_slice_quotient_nullspace(T_val[:H_k, 14, :], prods, r_w, seed=42)
        print(f"[k={k} m={m} d={d_drop} P={len(prods)} r={r_w} (mx={d_drop*r_w})] -> {res} ({time.time()-t0:.2f}s)", flush=True)
