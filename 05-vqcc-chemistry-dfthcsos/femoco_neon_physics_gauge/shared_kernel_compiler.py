# SPDX-License-Identifier: Apache-2.0
"""Shared-Kernel Grouped Paired-Bilinear Full-XOR Synthesizer v2 (100% clean-room Apache-2.0).

Improvements in v2:
  1. Pure same-support grouping (dense upper bit-planes grouped in 5s so EVERY output mask s
     has full k_lo = 15 intersection; RM(1,4) low-bit columns grouped together separately).
  2. Exact partial-block don't-care row completion (`A % 16 != 0`): drops the last high-monomial
     row `H_1 - 1` when building the shared feature basis, then completes its free low monomials
     `m_lo >= A % 16` to lie strictly inside the feature span — lowering effective H_1 by 1
     (e.g. A=1020: 63->62 => 31 CCX per 5-bit group; A=965: 60->59 => 30 CCX per 5-bit group!)
     with ZERO change on any valid address a < A!
  3. Complete `compile_shared_kernel_family` outputting verified `.kmb` circuits + symbolic proof.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np

import full_xor_compiler as fxc


def _gf2_nullspace(rows: list[int], n_cols: int) -> tuple[list[int], list[int]]:
    """Return (rowspace_rref_pivots, nullspace_basis) of binary matrix given as row bitmasks."""
    piv: dict[int, int] = {}
    for v in rows:
        while v:
            p = v.bit_length() - 1
            if p in piv:
                v ^= piv[p]
            else:
                piv[p] = v
                break
    piv_cols = sorted(piv.keys())
    rref = dict(piv)
    for p in piv_cols:
        for q in piv_cols:
            if q > p and ((rref[q] >> p) & 1):
                rref[q] ^= rref[p]
    piv_set = set(piv_cols)
    free_cols = [c for c in range(n_cols) if c not in piv_set]
    null_basis = []
    for fc in free_cols:
        vec = 1 << fc
        for p in piv_cols:
            if (rref[p] >> fc) & 1:
                vec |= 1 << p
        null_basis.append(vec)
    return list(rref.values()), null_basis


def _kernel_of_constraints(constraints: list[int], width: int) -> list[int]:
    _, null_b = _gf2_nullspace(constraints, width)
    return null_b


def _pack_feature(s_mask: int, b_vec: int, offsets: list[int], active_maps: list[list[int]], m: int) -> int:
    feat = 0
    for j in range(m):
        if not ((s_mask >> j) & 1):
            continue
        amap = active_maps[j]
        off = offsets[j]
        rem = b_vec
        while rem:
            bit = rem & -rem
            lo_i = bit.bit_length() - 1
            rem ^= bit
            pos = amap[lo_i]
            if pos < 0:
                return -1
            feat |= 1 << (off + pos)
    return feat


def _solve_fixed_prefix(feats: list[int], target: int, fixed_mask: int) -> int | None:
    """Find a vector w in span(feats) such that (w & fixed_mask) == (target & fixed_mask)."""
    piv: dict[int, tuple[int, int]] = {}
    for f in feats:
        v, full = f & fixed_mask, f
        while v:
            p = v.bit_length() - 1
            if p not in piv:
                piv[p] = (v, full)
                break
            v ^= piv[p][0]
            full ^= piv[p][1]
    t = target & fixed_mask
    w = 0
    while t:
        p = t.bit_length() - 1
        if p not in piv:
            return None
        t ^= piv[p][0]
        w ^= piv[p][1]
    return w


def _select_block_sparse_null(null_basis: list[int], k_keep: int, m: int, Y: int, rng: np.random.Generator) -> list[int]:
    """Select k_keep vectors from span(null_basis) prioritizing block-sparse vectors (zero on a column)."""
    d_null = len(null_basis)
    if k_keep >= d_null:
        return list(null_basis)
    if d_null <= Y:
        perm = rng.permutation(d_null)
        return [null_basis[int(i)] for i in perm[:k_keep]]
    pool = []
    for j in range(m):
        col_rows = []
        for bit in range(Y):
            pos = j * Y + bit
            rv = 0
            for idx_n, nu in enumerate(null_basis):
                if (nu >> pos) & 1:
                    rv |= 1 << idx_n
            col_rows.append(rv)
        _, coeffs = _gf2_nullspace(col_rows, d_null)
        for c_mask in coeffs:
            v = 0
            rem = c_mask
            while rem:
                b = rem & -rem
                idx_n = b.bit_length() - 1
                rem ^= b
                v ^= null_basis[idx_n]
            if v:
                pool.append(v)
    rng.shuffle(pool)
    kept: list[int] = []
    piv_k: dict[int, int] = {}
    for v in pool + list(null_basis):
        t = v
        while t:
            p = t.bit_length() - 1
            if p in piv_k:
                t ^= piv_k[p]
            else:
                piv_k[p] = t
                kept.append(v)
                break
        if len(kept) == k_keep:
            break
    return kept


def _optimal_dense_partition(n_dense: int, H_1: int) -> list[int]:
    """Exact DP partitioning n_dense 15-row columns into groups of sizes in {1..8} minimizing CCX."""
    if n_dense == 0:
        return []
    # Exact predicted CCX cost for a group of m dense (Y=15) columns at effective height H_1
    def grp_cost(m: int) -> int:
        if m <= 4:
            return (15 * m + 1) // 2
        if m == 5:
            t = max(H_1, 15 * 5 - 13)  # min 62 -> 31 CCX; for H_1=67 -> 34 CCX; H_1=75 -> 38 CCX
            return (min(75, t) + 1) // 2
        if m == 6:
            t = max(H_1, 15 * 6 - 13)  # 77 -> 39 CCX
            return (min(90, t) + 1) // 2
        if m == 7:
            t = max(H_1, 15 * 7 - 14)  # 91 -> 46 CCX
            return (min(105, t) + 1) // 2
        if m == 8:
            t = max(H_1, 15 * 8 - 14)  # 106 -> 53 CCX
            return (min(120, t) + 1) // 2
        return (15 * m + 1) // 2

    INF = 10**9
    dp = [INF] * (n_dense + 1)
    prev = [-1] * (n_dense + 1)
    dp[0] = 0
    for i in range(1, n_dense + 1):
        for m in range(1, min(8, i) + 1):
            c = dp[i - m] + grp_cost(m)
            if c < dp[i]:
                dp[i] = c
                prev[i] = m
    sizes = []
    cur = n_dense
    while cur > 0:
        m = prev[cur]
        sizes.append(m)
        cur -= m
    return sizes


def shared_kernel_factor_group(
    mixed_mats: list[np.ndarray],
    out_masks: list[int],
    free_last_row_lo_start: int | None = None,
    rng: np.random.Generator | None = None,
    restarts: int = 16,
) -> tuple[int, list[tuple[int, list[tuple[int, int]]]]] | None:
    """Factor m output bit-planes jointly via shared-kernel paired bilinear basis.

    If `free_last_row_lo_start` is an integer `n_real` in 1..L-1 (when A % L == n_real != 0),
    then on the last high row `h = H_1 - 1`, all low monomials `m_lo >= n_real` (i.e. `lo_i >= n_real - 1`)
    are 100% free don't-cares! We drop row `H_1 - 1` when building the feature basis, then complete
    row `H_1 - 1` into span(chosen_features) agreeing on all fixed low monomials `lo_i < n_real - 1`!
    """
    if rng is None:
        rng = np.random.default_rng(0)
    m = len(mixed_mats)
    Y, H_1 = mixed_mats[0].shape

    active_lo_lists = [list(np.flatnonzero(mat.any(axis=1))) for mat in mixed_mats]
    active_maps = []
    offsets = []
    n_cols = 0
    for act in active_lo_lists:
        offsets.append(n_cols)
        mp = [-1] * Y
        for idx, lo_i in enumerate(act):
            mp[int(lo_i)] = idx
        active_maps.append(mp)
        n_cols += len(act)

    if n_cols == 0:
        return 0, []

    A_rows = [0] * H_1
    for h in range(H_1):
        v = 0
        for j in range(m):
            off = offsets[j]
            act = active_lo_lists[j]
            col_slice = mixed_mats[j][act, h]
            for idx in np.flatnonzero(col_slice):
                v |= 1 << (off + int(idx))
        A_rows[h] = v

    # Build fixed_mask for the last high row if partial-block don't-cares exist
    use_partial_dc = free_last_row_lo_start is not None and 1 <= free_last_row_lo_start <= Y
    fixed_mask = 0
    if use_partial_dc:
        for j in range(m):
            off = offsets[j]
            for idx, lo_i in enumerate(active_lo_lists[j]):
                # lo_i is 0-indexed for monomial m_lo = lo_i + 1; fixed iff m_lo < n_real => lo_i < n_real - 1
                if int(lo_i) < free_last_row_lo_start - 1:
                    fixed_mask |= 1 << (off + idx)

    base_ccx = sum((fxc.gf2_rank_mat(mat) + 1) // 2 for mat in mixed_mats)

    all_lo_masks = []
    for j in range(m):
        mk = 0
        for lo_i in active_lo_lists[j]:
            mk |= 1 << int(lo_i)
        all_lo_masks.append(mk)

    best_sol = None  # (ccx, grouped_terms)

    # Try both WITH dropping last partial row (when applicable) and WITHOUT
    row_modes = [True, False] if use_partial_dc else [False]
    for drop_last in row_modes:
        core_rows = A_rows[:-1] if drop_last else A_rows
        rref_rows, null_basis = _gf2_nullspace(core_rows, n_cols)
        r_dim = len(rref_rows)
        d_null = len(null_basis)
        if (r_dim + 1) // 2 >= (best_sol[0] if best_sol else base_ccx):
            continue

        # When drop_last=True, check if A_rows[-1]'s fixed bits are ALREADY satisfiable in span(core_rows)
        if drop_last:
            w_last = _solve_fixed_prefix(rref_rows, A_rows[-1], fixed_mask)
            if w_last is None:
                continue  # Last row's fixed bits lie outside span(core_rows)

        # Directly target k_keep in {d_null} (if <=14) plus {14, 13, 12} (optimal paired-kernel window!)
        min_lo = min(len(act) for act in active_lo_lists)
        k_cands = []
        if d_null <= min_lo - 1:
            k_cands.append(d_null)
        for kk in (min_lo - 1, min_lo - 2, min_lo - 3):
            if 1 <= kk < d_null and kk not in k_cands:
                k_cands.append(kk)
        if not k_cands and d_null > 0:
            k_cands = [d_null]

        for k_keep in k_cands:
            target_dim = n_cols - k_keep
            if (target_dim + 1) // 2 >= (best_sol[0] if best_sol else base_ccx):
                continue

            use_bs = (k_keep == min_lo - 1 and d_null > min_lo and min_lo == Y)
            n_sub_tries = 1 if k_keep == d_null else (3 if use_bs else 2)
            for _sub_try in range(n_sub_tries):
                if k_keep == d_null:
                    kept_null = null_basis
                elif use_bs and _sub_try == 0:
                    kept_null = _select_block_sparse_null(null_basis, k_keep, m, Y, rng)
                else:
                    perm = rng.permutation(d_null)
                    kept_null = [null_basis[int(i)] for i in perm[:k_keep]]

                mask_feats: dict[int, list[tuple[int, int]]] = {}
                total_avail = 0
                for s in range(1, 1 << m):
                    inter = (1 << Y) - 1
                    for j in range(m):
                        if (s >> j) & 1:
                            inter &= all_lo_masks[j]
                    if inter == 0:
                        continue
                    inter_list = [i for i in range(Y) if (inter >> i) & 1]
                    k_lo = len(inter_list)
                    cons = []
                    for nu in kept_null:
                        c_vec = 0
                        for idx_b, lo_i in enumerate(inter_list):
                            parity = 0
                            for j in range(m):
                                if (s >> j) & 1:
                                    pos = active_maps[j][lo_i]
                                    parity ^= (nu >> (offsets[j] + pos)) & 1
                            if parity:
                                c_vec |= 1 << idx_b
                        if c_vec:
                            cons.append(c_vec)
                    basis_b = _kernel_of_constraints(cons, k_lo)
                    if not basis_b:
                        continue
                    feats_s = []
                    for bv in basis_b:
                        b_glob = 0
                        for idx_b, lo_i in enumerate(inter_list):
                            if (bv >> idx_b) & 1:
                                b_glob |= 1 << lo_i
                        pf = _pack_feature(s, b_glob, offsets, active_maps, m)
                        assert pf > 0
                        feats_s.append((pf, b_glob))
                    mask_feats[s] = feats_s
                    total_avail += len(feats_s)

                if total_avail < r_dim:
                    continue

                masks_list = list(mask_feats.keys())
                for _rest in range(restarts):
                    piv: dict[int, tuple[int, int]] = {}
                    chosen: list[tuple[int, int, int]] = []
                    pairs_by_s: dict[int, list[tuple[int, int]]] = {}

                    def try_insert(vec: int) -> tuple[bool, int, int]:
                        v = vec
                        while v:
                            p = v.bit_length() - 1
                            if p in piv:
                                v ^= piv[p][0]
                            else:
                                return True, p, v
                        return False, -1, 0

                    def commit(vec: int, s: int, b_glob: int) -> int:
                        idx = len(chosen)
                        v = vec
                        comb = 1 << idx
                        while v:
                            p = v.bit_length() - 1
                            if p in piv:
                                pv, pc = piv[p]
                                v ^= pv
                                comb ^= pc
                            else:
                                piv[p] = (v, comb)
                                break
                        chosen.append((s, b_glob, vec))
                        pairs_by_s.setdefault(s, []).append((b_glob, idx))
                        return idx

                    order_s = sorted(
                        masks_list,
                        key=lambda s: (-(len(mask_feats[s]) >= 2), -len(mask_feats[s]), float(rng.random())),
                    )
                    for s in order_s:
                        if len(chosen) >= target_dim:
                            break
                        cands = list(mask_feats[s])
                        rng.shuffle(cands)
                        idx_c = 0
                        while idx_c < len(cands) and len(chosen) + 2 <= target_dim:
                            pf1, b1 = cands[idx_c]
                            idx_c += 1
                            ok1, p1, v1 = try_insert(pf1)
                            if not ok1:
                                continue
                            for j_c in range(idx_c, len(cands)):
                                pf2, b2 = cands[j_c]
                                v2 = pf2
                                while v2:
                                    p = v2.bit_length() - 1
                                    if p in piv:
                                        v2 ^= piv[p][0]
                                    elif p == p1:
                                        v2 ^= v1
                                    else:
                                        break
                                if v2 != 0:
                                    commit(pf1, s, b1)
                                    commit(pf2, s, b2)
                                    cands.pop(j_c)
                                    break

                    def spans_all_core() -> bool:
                        for rv in rref_rows:
                            v = rv
                            while v:
                                p = v.bit_length() - 1
                                if p in piv:
                                    v ^= piv[p][0]
                                else:
                                    return False
                        return True

                    if not spans_all_core():
                        odd_s = [s for s in masks_list if len(pairs_by_s.get(s, [])) % 2 == 1]
                        even_s = [s for s in masks_list if len(pairs_by_s.get(s, [])) % 2 == 0]
                        rng.shuffle(odd_s)
                        rng.shuffle(even_s)
                        for s in odd_s + even_s:
                            if spans_all_core():
                                break
                            for pf, b_glob in mask_feats[s]:
                                ok, _, _ = try_insert(pf)
                                if ok:
                                    commit(pf, s, b_glob)
                                    if spans_all_core():
                                        break

                    if not spans_all_core():
                        continue

                    # Solve completed last row if drop_last=True
                    eff_rows = list(A_rows)
                    if drop_last:
                        w_last = _solve_fixed_prefix([c[2] for c in chosen], A_rows[-1], fixed_mask)
                        if w_last is None:
                            continue
                        eff_rows[-1] = w_last

                    ccx = sum((len(lst) + 1) // 2 for lst in pairs_by_s.values())
                    if best_sol is None or ccx < best_sol[0]:
                        feat_hi_masks = [0] * len(chosen)
                        for h in range(H_1):
                            v = eff_rows[h]
                            comb = 0
                            while v:
                                p = v.bit_length() - 1
                                pv, pc = piv[p]
                                v ^= pv
                                comb ^= pc
                            assert v == 0
                            rem = comb
                            while rem:
                                bit = rem & -rem
                                f_idx = bit.bit_length() - 1
                                rem ^= bit
                                feat_hi_masks[f_idx] |= 1 << h

                        grouped: dict[int, list[tuple[int, int]]] = {}
                        for f_idx, (s, b_glob, _) in enumerate(chosen):
                            hm = feat_hi_masks[f_idx]
                            if hm == 0:
                                continue
                            act_mask = 0
                            for j in range(m):
                                if (s >> j) & 1:
                                    act_mask ^= out_masks[j]
                            if act_mask == 0:
                                continue
                            grouped.setdefault(act_mask, []).append((hm, b_glob))

                        real_ccx = sum((len(t) + 1) // 2 for t in grouped.values())
                        if best_sol is None or real_ccx < best_sol[0]:
                            best_sol = (real_ccx, list(grouped.items()))
                            if real_ccx <= (r_dim + 1) // 2:
                                return best_sol

    if best_sol is not None and best_sol[0] < base_ccx:
        return best_sol
    return None


def compile_shared_kernel_circuit(
    delta_words: np.ndarray,
    brot: int,
    low_bits: tuple[int, ...] | None = None,
    group_size: int = 5,
    try_dc_opt: bool = True,
    seed: int = 0,
) -> tuple[list[str], dict]:
    """Compile ONE ANGLE_k circuit using Shared-Kernel v2 Grouped Paired-Bilinear synthesis."""
    delta_words = np.asarray(delta_words, dtype=np.int64)
    A, J = delta_words.shape
    n_sel = (A - 1).bit_length()
    n_out = J * brot
    pub_qubits = n_sel + n_out
    work_cap = 128 - pub_qubits

    values = np.zeros(A, dtype=np.int64)
    for j in range(J):
        values |= delta_words[:, j] << (j * brot)

    if low_bits is None:
        lb = None
        for l in (4, 3, 2):
            L = 1 << l
            H_used = math.ceil(A / L)
            low_ccx = (L - 1) - l
            high_ccx = sum(1 for m in range(1, H_used) if (m & (m - 1)) != 0)
            if low_ccx + high_ccx <= work_cap:
                lb = tuple(range(l))
                break
        assert lb is not None
    else:
        lb = tuple(low_bits)

    C, H_used, high_ccx, high_bits = fxc.compute_anf_split(values, n_sel, lb, n_out)
    l = len(lb)
    L = 1 << l
    low_ccx = (L - 1) - l
    assert low_ccx + high_ccx <= work_cap

    # Partial-block don't-cares valid iff lb == (0, 1, ..., l-1) and A % L != 0
    free_lo_start = (A % L) if (lb == tuple(range(l)) and (A % L) != 0) else None

    if try_dc_opt:
        # First, if a partial last high block exists, detect multi-way GF(2) linear relations
        # across outputs on the REAL addresses 0..A-1 (so don't-care fills on A..H*L-1 NEVER break
        # cross-slot separable relations like y_0 ^ y_1 ^ y_2 = g(lo) ^ h(hi)!!).
        if free_lo_start is not None:
            # Fill each output bit's don't-care rows on the last block, THEN enforce exact linear consistency
            # for every GF(2) combination of outputs whose real values are separable on 0..A-1!
            lo_idx = np.arange(A, dtype=np.int64) & (L - 1)
            hi_idx = np.arange(A, dtype=np.int64) >> l
            # Build separable basis rows on 0..A-1: lo==v (L-1) + hi==h (H_used)
            sep_vecs = []
            for lv in range(1, L):
                sep_vecs.append(int.from_bytes(np.packbits((lo_idx == lv).astype(np.uint8)).tobytes(), "big"))
            for hv in range(H_used):
                sep_vecs.append(int.from_bytes(np.packbits((hi_idx == hv).astype(np.uint8)).tobytes(), "big"))
            piv_s: dict[int, tuple[int, int]] = {}
            for sv in sep_vecs:
                v = sv
                while v:
                    p = v.bit_length() - 1
                    if p in piv_s:
                        v ^= piv_s[p][0]
                    else:
                        piv_s[p] = (v, 0)
                        break
            # Build padded values array (H_used * L, n_out) and optimize basis outputs first,
            # then fill dependent outputs on don't-care rows (A .. H_used*L-1) to satisfy their exact separable relation!
            Y_pad = np.zeros((H_used * L, n_out), dtype=np.uint8)
            for o in range(n_out):
                Y_pad[:A, o] = ((values >> o) & 1).astype(np.uint8)
            # First run per-output dc opt on independent outputs; dependent outputs inherit exact linear+separable fill!
            basis_outs: list[int] = []
            piv_out: dict[int, tuple[int, int]] = dict(piv_s)
            dep_specs: list[tuple[int, int]] = []  # (o, basis_coeff_mask)
            for o in range(n_out):
                v = int.from_bytes(np.packbits(Y_pad[:A, o]).tobytes(), "big")
                cm = 0
                while v:
                    p = v.bit_length() - 1
                    if p in piv_out:
                        pv, pc = piv_out[p]
                        v ^= pv
                        cm ^= pc
                    else:
                        b_i = len(basis_outs)
                        piv_out[p] = (v, cm | (1 << b_i))
                        basis_outs.append(o)
                        break
                else:
                    dep_specs.append((o, cm))
            # Apply standard per-output dc opt to basis outputs ONLY, then propagate to dependent outputs on A..H_used*L-1!
            C = fxc.optimize_partial_block_dc(C, A, lb)
            if dep_specs:
                # Reconstruct full padded truth table of basis outputs from C (after dc opt)
                # Fast exact Mobius inverse on last block (H_used - 1) only!
                def _anf_to_last_block(C_o: np.ndarray) -> np.ndarray:
                    # Evaluate C_o on hi = H_used - 1 for all lo in 0..L-1!
                    h_last = H_used - 1
                    coeff_lo = np.zeros(L, dtype=np.uint8)
                    for m_hi in range(H_used):
                        if (m_hi & h_last) == m_hi:
                            coeff_lo ^= C_o[:, m_hi]
                    # Mobius transform over l bits -> truth table for lo=0..L-1!
                    tt = coeff_lo.copy()
                    for bi in range(l):
                        st = 1 << bi
                        for s0 in range(0, L, 2 * st):
                            tt[s0 + st : s0 + 2 * st] ^= tt[s0 : s0 + st]
                    return tt

                last_b_start = (H_used - 1) * L
                basis_tt_last = {o: _anf_to_last_block(C[:, :, o]) for o in basis_outs}
                # Precompute exact g(lo) ^ h(hi) on 0..A-1 for each dependent output:
                # diff = Y_pad[:A, o] ^ XOR_{t in cm} Y_pad[:A, basis_outs[t]] IS separable g(lo) ^ h(hi)!
                # So on last block (h = H_used - 1), g(lo) ^ h(last) = diff(lo, h_ref) ^ diff(0, h_ref) ^ diff(0, last)!!
                for o_dep, cm in dep_specs:
                    diff_real = Y_pad[:A, o_dep].copy()
                    for t in fxc._set_bits(cm):
                        diff_real ^= Y_pad[:A, basis_outs[t]]
                    # g(lo) ^ h(0) = diff_real[0..L-1] (block 0 is 100% real since A >= L!)
                    # h(last) ^ h(0) = diff_real[last_b_start] ^ diff_real[0] (row last_b_start is real since A % L != 0!)
                    sep_last = diff_real[:L] ^ diff_real[0] ^ diff_real[last_b_start]
                    tt_dep_last = sep_last.copy()
                    for t in fxc._set_bits(cm):
                        tt_dep_last ^= basis_tt_last[basis_outs[t]]
                    # Verify real entries of last block match exactly!
                    assert np.array_equal(tt_dep_last[:free_lo_start], Y_pad[last_b_start:A, o_dep])
                    # Replace last block in C[:, :, o_dep] with exact Mobius transform of tt_dep_last!
                    # Change delta_tt = tt_dep_last ^ cur_tt_last (zero on 0..free_lo_start-1, only on don't-cares!)
                    cur_tt_last = _anf_to_last_block(C[:, :, o_dep])
                    delta_tt = tt_dep_last ^ cur_tt_last
                    if np.any(delta_tt):
                        # Mobius transform of delta_tt over lo
                        d_anf = delta_tt.copy()
                        for bi in range(l):
                            st = 1 << bi
                            for s0 in range(0, L, 2 * st):
                                d_anf[s0 + st : s0 + 2 * st] ^= d_anf[s0 : s0 + st]
                        # Indicator of hi == h_last in ANF over 0..H_used-1: all m_hi with (m_hi & h_last) == h_last?
                        # Exact: high ANF of [hi == h_last] on 0..H_used-1 is simply m_hi == h_last (since h_last is max index!)!
                        C[:, H_used - 1, o_dep] ^= d_anf
        else:
            C = fxc.optimize_partial_block_dc(C, A, lb)

    col_groups: dict[bytes, tuple[np.ndarray, int]] = {}
    for o in range(n_out):
        m_mat = C[1:, 1:, o]
        if not np.any(m_mat):
            continue
        key = m_mat.tobytes()
        if key in col_groups:
            prev_m, prev_mask = col_groups[key]
            col_groups[key] = (prev_m, prev_mask | (1 << o))
        else:
            col_groups[key] = (m_mat.copy(), 1 << o)

    mats = [v[0] for v in col_groups.values()]
    masks = [v[1] for v in col_groups.values()]
    if len(mats) > 1:
        # Exact multi-way GF(2) basis reduction over ALL output matrices (handles 2-way, 3-way, 5-way, cross-slot & cross-bit!):
        # Sort by ascending rank so low-rank (e.g. 4xFree / RM) matrices are ALWAYS chosen as basis vectors first!
        order_rk = sorted(range(len(mats)), key=lambda i: (fxc.gf2_rank_mat(mats[i]), int(mats[i].any(axis=1).sum())))
        piv_vec: dict[int, tuple[int, int]] = {}  # pivot_bit -> (reduced_int_vec, basis_coeff_mask)
        basis_mats: list[np.ndarray] = []
        basis_out_masks: list[int] = []
        for ii in order_rk:
            # Pack mat into Python int
            flat_b = np.packbits(mats[ii].ravel()).tobytes()
            v = int.from_bytes(flat_b, "big")
            coeff = 0
            while v:
                p = v.bit_length() - 1
                if p in piv_vec:
                    pv, pc = piv_vec[p]
                    v ^= pv
                    coeff ^= pc
                else:
                    b_idx = len(basis_mats)
                    piv_vec[p] = (v, coeff | (1 << b_idx))
                    basis_mats.append(mats[ii])
                    basis_out_masks.append(masks[ii])
                    break
            else:
                # mats[ii] == XOR_{t in coeff} basis_mats[t] -> pure CX fanout (0 CCX!!)!
                for t in fxc._set_bits(coeff):
                    basis_out_masks[t] ^= masks[ii]
        mats, masks = basis_mats, basis_out_masks
        if len(mats) > 1:
            mats, masks = fxc.optimize_output_basis(mats, masks)

    # Partition strictly by active low-row support signature so intersection is full!
    # Dense high-rank columns (active low rows >= 10 AND GF(2) rank >= 13) grouped via DP {1..8};
    # low-rank columns (rank <= 12, e.g. sparse bit5^bit4 or RM(1,4)) handled directly or grouped by support!
    act_counts = [int(mat.any(axis=1).sum()) for mat in mats]
    mat_ranks = [fxc.gf2_rank_mat(mat) for mat in mats]
    dense_idx = [i for i, (c, rk) in enumerate(zip(act_counts, mat_ranks)) if c >= 10 and rk >= 13]
    sparse_idx = [i for i, (c, rk) in enumerate(zip(act_counts, mat_ranks)) if not (c >= 10 and rk >= 13)]

    H_1 = H_used - 1
    eff_H1 = H_1 - 1 if free_lo_start is not None else H_1
    rng = np.random.default_rng(seed)

    groups: list[list[int]] = []
    if group_size <= 0:
        # Exact DP optimal partition of dense columns into sizes in {1..8}!
        sizes = _optimal_dense_partition(len(dense_idx), eff_H1)
        pos = 0
        for sz in sizes:
            groups.append(dense_idx[pos : pos + sz])
            pos += sz
    else:
        for i in range(0, len(dense_idx), group_size):
            groups.append(dense_idx[i : i + group_size])
    # Group sparse columns with identical support if >= 2 (else individually)
    # ALSO detect 4-block 1-body-bypass columns (all supported on the exact same <=4-dim high subspace
    # I_0..I_3 for rows 0..63!) and compress them in groups of 4 via transposed 4x15 shared-kernel (8 -> 7 CCX)!
    factored: list[tuple[int, list[tuple[int, int]]]] = []
    if sparse_idx:
        # Build exact ANF rows for the 4 high-block indicators [hi == 0..3] in high_bits space (shape 4 x H_1)
        # Note: in compute_anf_split, column j of mat (0..H_1-1) corresponds to high monomial m_hi = j + 1!
        # Check which sparse mats live entirely in span(H_4_anf)!
        used_sparse: set[int] = set()
        # Automatically cluster sparse mats sharing the exact same <=4-dim high row-space (e.g. 4xFree 1-body bypass!)
        # and compress in groups of 4 via transposed 4x15 shared-kernel (8 -> 7 CCX, 100% general for any H_used!)
        rk4_groups: dict[bytes, tuple[np.ndarray, list[int], np.ndarray, list[int], list[int]]] = {}
        for idx in sparse_idx:
            M_o = mats[idx]  # (Y, H_1)
            # Compute RREF of M_o to get canonical basis of its row space in F_2^{H_1}!
            R = M_o.copy()
            r_cur = 0
            pcols = []
            for ci in range(H_1):
                if r_cur >= R.shape[0]:
                    break
                hits = np.where(R[r_cur:, ci] == 1)[0]
                if len(hits) == 0:
                    continue
                hr = r_cur + int(hits[0])
                if hr != r_cur:
                    R[[r_cur, hr]] = R[[hr, r_cur]]
                for rr in range(R.shape[0]):
                    if rr != r_cur and R[rr, ci]:
                        R[rr] ^= R[r_cur]
                pcols.append(ci)
                r_cur += 1
            if r_cur == 4:
                H_basis = R[:4].copy()  # (4, H_1) canonical RREF basis!
                key_h = H_basis.tobytes()
                if key_h not in rk4_groups:
                    H4_masks = []
                    for bi in range(4):
                        hm = 0
                        for ci in np.where(H_basis[bi] == 1)[0]:
                            hm |= 1 << int(ci)
                        H4_masks.append(hm)
                    rk4_groups[key_h] = (H_basis, pcols, H_basis[:, pcols], H4_masks, [])
                rk4_groups[key_h][4].append(idx)

        for _kh, (H_basis, pcols, _eye4, H4_int_masks, idx_list) in rk4_groups.items():
            if len(idx_list) < 4:
                continue
            # Groups of 5 deterministically hit d_null >= 5 -> k_keep=3 -> 17 -> 9 CCX (vs 10 CCX, -1 CCX guaranteed!);
            # fallback to 4 on remainders (8 -> 7 CCX when r_dim <= 14)!
            pos_i = 0
            while pos_i + 4 <= len(idx_list):
                gsz = 5 if (pos_i + 5 <= len(idx_list)) else 4
                chunk = idx_list[pos_i : pos_i + gsz]
                t_mats = [mats[ii][:, pcols].T.astype(np.uint8) for ii in chunk]  # (4, 15) transposed!
                t_masks = [masks[ii] for ii in chunk]
                sk4 = shared_kernel_factor_group(t_mats, t_masks, rng=rng, restarts=24)
                if sk4 is not None and sk4[0] < 2 * gsz:
                    for out_mk, pairs_t in sk4[1]:
                        conv_pairs = []
                        # In shared_kernel_factor_group, pairs are (col_mask, row_mask);
                        # for transposed t_mats (4 rows = H4, 15 cols = L15), col_mask=lo15_mk, row_mask=hi4_mk!
                        for lo15_mk, hi4_mk in pairs_t:
                            hi76_mk = 0
                            for b_ind in range(4):
                                if (hi4_mk >> b_ind) & 1:
                                    hi76_mk ^= H4_int_masks[b_ind]
                            if lo15_mk and hi76_mk:
                                conv_pairs.append((hi76_mk, lo15_mk))
                        factored.append((out_mk, conv_pairs))
                    for ii in chunk:
                        used_sparse.add(ii)
                pos_i += gsz

        rem_sparse = [idx for idx in sparse_idx if idx not in used_sparse]
        if rem_sparse:
            by_sup: dict[bytes, list[int]] = {}
            for idx in rem_sparse:
                sup = mats[idx].any(axis=1).tobytes()
                by_sup.setdefault(sup, []).append(idx)
            for lst in by_sup.values():
                if len(lst) >= 2 and len(lst) <= 6:
                    groups.append(lst)
                else:
                    for idx in lst:
                        groups.append([idx])

    for grp in groups:
        g_mats = [mats[i] for i in grp]
        g_masks = [masks[i] for i in grp]
        sk = None
        if len(grp) >= 2:
            # Shared-kernel pays off whenever total active cols > H_1 OR joint rank < sum of individual ranks!
            sk = shared_kernel_factor_group(
                g_mats, g_masks, free_last_row_lo_start=free_lo_start, rng=rng, restarts=16
            )
        if sk is not None:
            factored.extend(sk[1])
        else:
            for m_mat, out_mask in zip(g_mats, g_masks):
                factored.append((out_mask, fxc.gf2_factor_mixed(m_mat)))

    # Emit KMX circuit
    lines: list[str] = []
    for i in range(n_sel):
        lines.append(f"APPEND_TO_REGISTER q{i} r0")
    lines.append('REGISTER r0 "selection"')
    for j in range(J):
        for b in range(brot):
            lines.append(f"APPEND_TO_REGISTER q{n_sel + j * brot + b} r{j + 1}")
        lines.append(f'REGISTER r{j + 1} "word_{j}"')

    low_wires: dict[int, int] = {1 << i: lb[i] for i in range(l)}
    high_wires: dict[int, int] = {1 << i: high_bits[i] for i in range(len(high_bits)) if (1 << i) < H_used}
    cleanup: list[tuple[int, int, int]] = []
    next_q = pub_qubits

    for m_lo in range(1, L):
        if m_lo in low_wires:
            continue
        bit = m_lo & -m_lo
        a_q, b_q = low_wires[bit], low_wires[m_lo ^ bit]
        t_q = next_q
        next_q += 1
        low_wires[m_lo] = t_q
        lines.append(f"CCX q{a_q} q{b_q} q{t_q}")
        cleanup.append((a_q, b_q, t_q))

    for m_hi in range(1, H_used):
        if m_hi in high_wires:
            continue
        bit = m_hi & -m_hi
        a_q, b_q = high_wires[bit], high_wires[m_hi ^ bit]
        t_q = next_q
        next_q += 1
        high_wires[m_hi] = t_q
        lines.append(f"CCX q{a_q} q{b_q} q{t_q}")
        cleanup.append((a_q, b_q, t_q))

    assert next_q <= 128

    const_mask = 0
    low_corr = [0] * L
    high_corr = [0] * H_used
    for o in range(n_out):
        if C[0, 0, o]:
            const_mask |= 1 << o
        for m_lo in range(1, L):
            if C[m_lo, 0, o]:
                low_corr[m_lo] |= 1 << o
        for m_hi in range(1, H_used):
            if C[0, m_hi, o]:
                high_corr[m_hi] |= 1 << o

    emitted_cross = 0
    for out_mask, terms in factored:
        if out_mask == 0 or not terms:
            continue
        targets = [n_sel + o for o in fxc._set_bits(out_mask)]
        t0, rest_t = targets[0], targets[1:]
        work_terms = list(terms)
        idx = 0
        while idx < len(work_terms):
            if idx + 1 == len(work_terms):
                a_mask, b_mask = work_terms[idx]
                idx += 1
                if a_mask == 0 or b_mask == 0:
                    continue
                a_list = [high_wires[i + 1] for i in fxc._set_bits(a_mask)]
                b_list = [low_wires[j + 1] for j in fxc._set_bits(b_mask)]
                x, y = a_list[0], b_list[0]
                fan = [f"CX q{q} q{x}" for q in a_list[1:]]
                fan += [f"CX q{q} q{y}" for q in b_list[1:]]
                fan += [f"CX q{t0} q{q}" for q in rest_t]
                lines.extend(fan + [f"CCX q{x} q{y} q{t0}"] + fan[::-1])
                emitted_cross += 1
            else:
                a_mask, b_mask = work_terms[idx]
                c_mask, d_mask = work_terms[idx + 1]
                idx += 2
                a_mask, b_mask, c_mask, d_mask = fxc._make_pair_disjoint_sides(a_mask, b_mask, c_mask, d_mask)
                if a_mask == 0 or b_mask == 0:
                    if c_mask and d_mask:
                        work_terms.append((c_mask, d_mask))
                    continue
                if c_mask == 0 or d_mask == 0:
                    work_terms.append((a_mask, b_mask))
                    continue
                a_mon = [i + 1 for i in fxc._set_bits(a_mask)]
                b_mon = [j + 1 for j in fxc._set_bits(b_mask)]
                c_mon = [i + 1 for i in fxc._set_bits(c_mask)]
                d_mon = [j + 1 for j in fxc._set_bits(d_mask)]
                for u in a_mon:
                    for v in c_mon:
                        uv = u | v
                        if uv < H_used:
                            high_corr[uv] ^= out_mask
                for u in b_mon:
                    for v in d_mon:
                        low_corr[u | v] ^= out_mask
                first_q = [high_wires[u] for u in a_mon] + [low_wires[u] for u in d_mon]
                second_q = [low_wires[u] for u in b_mon] + [high_wires[u] for u in c_mon]
                second_set = set(second_q)
                first_set = set(first_q)
                x = next(q for q in first_q if q not in second_set)
                y = next(q for q in second_q if q not in first_set)
                fan = [f"CX q{q} q{x}" for q in first_q if q != x]
                fan += [f"CX q{q} q{y}" for q in second_q if q != y]
                fan += [f"CX q{t0} q{q}" for q in rest_t]
                lines.extend(fan + [f"CCX q{x} q{y} q{t0}"] + fan[::-1])
                emitted_cross += 1

    for o in fxc._set_bits(const_mask):
        lines.append(f"X q{n_sel + o}")
    for m_lo in range(1, L):
        if low_corr[m_lo]:
            q_src = low_wires[m_lo]
            for o in fxc._set_bits(low_corr[m_lo]):
                lines.append(f"CX q{q_src} q{n_sel + o}")
    for m_hi in range(1, H_used):
        if high_corr[m_hi]:
            q_src = high_wires[m_hi]
            for o in fxc._set_bits(high_corr[m_hi]):
                lines.append(f"CX q{q_src} q{n_sel + o}")

    for a_q, b_q, t_q in reversed(cleanup):
        lines.append(f"HMR q{t_q} b0")
        lines.append(f"CZ q{a_q} q{b_q} if b0")

    stats = dict(
        ccx=low_ccx + high_ccx + emitted_cross,
        basis_ccx=low_ccx + high_ccx,
        cross_ccx=emitted_cross,
        qubits=next_q,
        H_used=H_used,
    )
    return lines, stats


def compile_shared_kernel_family(
    angle_words: np.ndarray,
    brot: int,
    J: int,
    out_dir: str | Path,
    submission_arrays: dict[str, np.ndarray],
    verify_symbolic: bool = True,
) -> dict:
    """Compile complete family with Shared-Kernel v2 (choosing best of group_size=5,4 and baseline)."""
    import kickmix as km

    angle_words = np.asarray(angle_words, dtype=np.int64)
    A, n_angles = angle_words.shape
    K = math.ceil(n_angles / J)
    pad = K * J - n_angles
    padded = np.pad(angle_words, ((0, 0), (0, pad)), mode="constant")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    for old in out_path.glob("angle_k_*"):
        old.unlink()
    np.savez(out_path / "submission.npz", **submission_arrays)

    prev = np.zeros((A, J), dtype=np.int64)
    per_circuit = []
    total_ccx = 0
    max_q = 0
    for k in range(K):
        cur = padded[:, k * J : (k + 1) * J]
        delta = cur ^ prev
        prev = cur
        best_lines, best_st = fxc.compile_paired_bilinear_circuit(delta, brot)
        for gs in (0, 6, 5, 4):
            l_sk, s_sk = compile_shared_kernel_circuit(delta, brot, group_size=gs, seed=k)
            if s_sk["ccx"] < best_st["ccx"]:
                best_lines, best_st = l_sk, s_sk
        if verify_symbolic:
            cert = fxc.certify_full_xor(best_lines, delta, brot)
            assert cert["ccx"] == best_st["ccx"]
            assert cert["qubits"] == best_st["qubits"]
        c = km.Circuit("\n".join(best_lines))
        assert int(c.operation_statistics().num_toffoli_like) == best_st["ccx"]
        assert c.num_qubits == best_st["qubits"] <= 128
        assert "Z_POW" not in str(c)
        c.to_file(out_path / f"angle_k_{k}.kmb", format="kmb")
        total_ccx += best_st["ccx"]
        max_q = max(max_q, best_st["qubits"])
        per_circuit.append({"k": k, **best_st})
        print(f"  [compile] ANGLE_{k:2d}: {best_st['ccx']:3d} CCX (basis={best_st['basis_ccx']}, cross={best_st['cross_ccx']}, Q={best_st['qubits']})", flush=True)

    summary = dict(
        A=A, brot=brot, J=J, K=K,
        ccx_per_pass=total_ccx,
        angles_toffoli=2 * total_ccx,
        max_qubits=max_q,
        per_circuit=per_circuit,
    )
    (out_path / "compile_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    for A in (965, 1020, 1092, 1219):
        # 1) Dense bit1..5 + RM(1,4) bit0
        raw = rng.integers(-32, 32, size=(A, 5), dtype=np.int64) % 128
        L = 16
        H = math.ceil(A / L)
        for j in range(5):
            for h in range(H):
                c0 = int(rng.integers(0, 2))
                sl = rng.integers(0, 2, size=4)
                for lo in range(L):
                    idx = h * L + lo
                    if idx >= A:
                        break
                    val = c0 ^ sum(int(sl[b]) * ((lo >> b) & 1) for b in range(4))
                    raw[idx, j] = (raw[idx, j] & ~1) | val
        l_sk, s_sk = compile_shared_kernel_circuit(raw, brot=7, group_size=0)
        fxc.certify_full_xor(l_sk, raw, brot=7)

        # 2) Bottom-level batch: RM(0,4) bit0 + RM(1,4) bit1 + dense bit2..5
        raw_bot = raw.copy()
        for j in range(5):
            for h in range(H):
                c0 = int(rng.integers(0, 2))
                c1 = int(rng.integers(0, 2))
                sl1 = rng.integers(0, 2, size=4)
                for lo in range(L):
                    idx = h * L + lo
                    if idx >= A:
                        break
                    v1 = c1 ^ sum(int(sl1[b]) * ((lo >> b) & 1) for b in range(4))
                    raw_bot[idx, j] = (raw_bot[idx, j] & ~3) | c0 | (v1 << 1)
        l_b, s_b = compile_shared_kernel_circuit(raw_bot, brot=7, group_size=0)
        fxc.certify_full_xor(l_b, raw_bot, brot=7)
        print(
            f"A={A:4d}: top(RM1 b0)={s_sk['ccx']:3d} CCX | bot(RM0 b0, RM1 b1)={s_b['ccx']:3d} CCX "
            f"| 6*top+9*bot={6*s_sk['ccx']+9*s_b['ccx']:4d}/pass (Q={s_sk['qubits']}) [CERTIFIED]",
            flush=True,
        )
