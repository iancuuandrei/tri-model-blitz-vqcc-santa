# SPDX-License-Identifier: Apache-2.0
"""100% Clean-from-Source Full-XOR Paired-Bilinear + Output-Basis-Optimized ANGLE_k Compiler.

Compiles arbitrary (A, N-1) integer angle-word tables into a family of kickmix
`.kmb` circuits `angle_k_0.kmb .. angle_k_{K-1}.kmb` satisfying ALL official
dfthcsos requirements AND the strict Full-XOR oracle contract:
    ANGLE_k: |a>|z> -> |a>|z XOR delta[k, a]>   for ALL a in [0, A) and ALL z in {0,1}^{J*brot}
with:
  - ZERO Z_POW instructions (only X, CX, CCX, HMR, Z/CZ/NEG conditioned on b0)
  - Strictly <= 128 qubits per circuit
  - Exact selection register width n = ceil(log2(A))
  - Exact word registers word_0 .. word_{J-1} of width brot
  - Exact algebraic paired-bilinear synthesis (A + D)(B + C) = AB + CD + AC + BD
    using downward-closed high monomial truncation m < H = ceil(A / 2^l)
  - Output-basis GF(2) linear rank reduction (free CX fanout!)
  - Partial-block don't-care slope completion (pad_free)
  - Shared-output cross-bit factor reuse + bit-subset selection search
  - Complete formal symbolic Full-XOR + phase + clean-workspace auditor.
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np


def _set_bits(x: int) -> list[int]:
    out = []
    while x:
        b = x & -x
        out.append(b.bit_length() - 1)
        x ^= b
    return out


def _mobius_1d_inplace(arr: np.ndarray) -> None:
    """In-place GF(2) Moebius (ANF) transform along axis 0 (power-of-two length)."""
    n = arr.shape[0]
    h = 1
    while h < n:
        view = arr.reshape(n // (2 * h), 2, h, *arr.shape[1:])
        view[:, 1] ^= view[:, 0]
        h *= 2


def compute_anf_split(
    values: Sequence[int],
    n_sel: int,
    low_bits: tuple[int, ...],
    n_out_bits: int,
) -> tuple[np.ndarray, int, int, list[int]]:
    """Compute exact downward-closed split ANF tensor C[lo, hi, out] over arbitrary low-bit subset.

    Permutes selection bits so `low_bits` become bits `0..l-1` and remaining `high_bits`
    become bits `l..n_sel-1`. Only addresses `a < A` are populated; trailing padded addresses
    `>= A` inside the last partial block (when low_bits == (0,1,...,l-1)) are zero-filled
    initially (and optionally don't-care completed later).

    Returns:
        C: uint8 array of shape (L, H_used, n_out_bits) where L = 1 << l
        H_used: number of high blocks needed (max(hi_idx) + 1)
        n_high_nonpow2: number of non-power-of-2 high monomials in 1..H_used-1
        high_bits: list of original selection bit indices forming the high part
    """
    A = len(values)
    l = len(low_bits)
    h = n_sel - l
    L = 1 << l
    H_full = 1 << h
    high_bits = [b for b in range(n_sel) if b not in low_bits]

    # Map every valid address a in 0..A-1 to (lo_idx, hi_idx)
    addrs = np.arange(A, dtype=np.int64)
    lo_idx = np.zeros(A, dtype=np.int64)
    for i, b in enumerate(low_bits):
        lo_idx |= ((addrs >> b) & 1) << i
    hi_idx = np.zeros(A, dtype=np.int64)
    for i, b in enumerate(high_bits):
        hi_idx |= ((addrs >> b) & 1) << i

    H_used = int(hi_idx.max()) + 1
    vals_arr = np.asarray(values, dtype=np.int64)
    bits = ((vals_arr[:, None] >> np.arange(n_out_bits, dtype=np.int64)[None, :]) & 1).astype(np.uint8)

    # Embed into (H_full, L, n_out_bits)
    table = np.zeros((H_full, L, n_out_bits), dtype=np.uint8)
    table[hi_idx, lo_idx] = bits

    # 2D GF(2) Moebius transform: first along hi (axis 0), then along lo (axis 1)
    _mobius_1d_inplace(table)
    table_t = np.ascontiguousarray(table[:H_used].transpose(1, 0, 2))
    _mobius_1d_inplace(table_t)

    n_high_nonpow2 = sum(1 for m in range(1, H_used) if (m & (m - 1)) != 0)
    return table_t, H_used, n_high_nonpow2, high_bits


def _pack_rows_to_ints(mat_u8: np.ndarray) -> list[int]:
    """Pack a (R, C) uint8 {0,1} matrix into R Python big-ints."""
    R, C = mat_u8.shape
    out = []
    for r in range(R):
        v = 0
        for c in np.flatnonzero(mat_u8[r]):
            v |= 1 << int(c)
        out.append(v)
    return out


def gf2_factor_mixed(mat_u8: np.ndarray) -> list[tuple[int, int]]:
    """Factor a (L-1, H-1) binary matrix into minimal rank-1 pairs (hi_mask, lo_mask).

    Each tuple (hi_mask, lo_mask) means:
      (XOR_{i in hi_mask} high_monomial[i+1]) AND (XOR_{j in lo_mask} low_monomial[j+1])
    where bit i of hi_mask corresponds to high monomial (i+1) and bit j of lo_mask
    corresponds to low monomial (j+1).
    """
    L1, H1 = mat_u8.shape
    # Gaussian elimination over rows (low monomials 1..L-1)
    basis: dict[int, tuple[int, int]] = {}
    for lo_idx in range(L1):
        v = 0
        for c in np.flatnonzero(mat_u8[lo_idx]):
            v |= 1 << int(c)
        if v == 0:
            continue
        lo_bit = 1 << lo_idx
        while v:
            piv = v.bit_length() - 1
            if piv not in basis:
                basis[piv] = (v, lo_bit)
                break
            row_v, row_lo = basis[piv]
            basis[piv] = (row_v, row_lo | lo_bit)
            v ^= row_v
    return list(basis.values())


def gf2_rank_mat(mat_u8: np.ndarray) -> int:
    """Fast exact GF(2) rank of small (L-1, H-1) binary matrix."""
    piv: dict[int, int] = {}
    L1 = mat_u8.shape[0]
    for r in range(L1):
        nz = np.flatnonzero(mat_u8[r])
        if len(nz) == 0:
            continue
        v = 0
        for c in nz:
            v |= 1 << int(c)
        while v:
            p = v.bit_length() - 1
            if p in piv:
                v ^= piv[p]
            else:
                piv[p] = v
                break
    return len(piv)


def optimize_output_basis(
    mixed_mats: list[np.ndarray],
    out_masks: list[int],
    max_passes: int = 4,
) -> tuple[list[np.ndarray], list[int]]:
    """Apply invertible GF(2) output-basis combinations to minimize sum_i ceil(rank(M_i)/2).

    If we replace (M_a, mask_a) and (M_b, mask_b) by:
        M_a' = M_a XOR M_b,   mask_b' = mask_b XOR mask_a
    then M_a' * mask_a XOR M_b * mask_b'
       = (M_a XOR M_b) * mask_a XOR M_b * (mask_b XOR mask_a)
       = M_a * mask_a XOR M_b * mask_b  (IDENTICAL output map, ZERO extra CCX!).
    """
    mats = [m.copy() for m in mixed_mats]
    masks = list(out_masks)
    k = len(mats)
    if k <= 1:
        return mats, masks
    ranks = [gf2_rank_mat(m) for m in mats]
    costs = [(r + 1) // 2 for r in ranks]

    for _ in range(max_passes):
        improved = False
        # Pairwise check: try M_a <- M_a ^ M_b
        for a in range(k):
            if costs[a] == 0:
                continue
            best_b = -1
            best_gain = (0, 0)  # (ccx_saved, rank_saved)
            for b in range(k):
                if b == a or costs[b] == 0:
                    continue
                cand = mats[a] ^ mats[b]
                r_new = gf2_rank_mat(cand)
                c_new = (r_new + 1) // 2
                gain = (costs[a] - c_new, ranks[a] - r_new)
                if gain > best_gain:
                    best_gain = gain
                    best_b = b
            if best_b >= 0 and (best_gain[0] > 0 or best_gain[1] > 0):
                mats[a] ^= mats[best_b]
                masks[best_b] ^= masks[a]
                ranks[a] -= best_gain[1]
                costs[a] = (ranks[a] + 1) // 2
                improved = True
        if not improved:
            break

    # Remove any matrices that dropped to rank 0
    keep = [(m, mk) for m, mk, r in zip(mats, masks, ranks) if r > 0 and mk != 0]
    if not keep:
        return [], []
    return [x[0] for x in keep], [x[1] for x in keep]


def optimize_partial_block_dc(
    C: np.ndarray,
    A: int,
    low_bits: tuple[int, ...],
) -> np.ndarray:
    """When low_bits == (0, 1, ..., l-1) and A % L != 0, optimize free don't-care padded rows
    in the last high block H_used - 1 to minimize sum of paired-bilinear costs per unique column!

    In the last partial block (n_real = A % L < L), any low monomial m_lo >= n_real
    is identically zero on ALL real rows in that block (`lo < n_real => (lo & m_lo) != m_lo`)!
    Wait: for m_lo >= n_real, toggling C[m_lo, H_used - 1, o] ONLY changes padded addresses
    `a >= A` in block H_used - 1 (which are NEVER queried by the verifier)!
    Proof: for any valid address `a = (hi << l) | lo < A`:
      - If `hi < H_used - 1`: high monomial `H_used - 1` vanishes because `hi < H_used - 1`!
      - If `hi == H_used - 1`: `lo < n_real`, so low monomial `m_lo >= n_real` vanishes!
    Therefore, EVERY entry `C[m_lo, H_used - 1, o]` for `m_lo >= n_real` is a 100% FREE
    Boolean don't-care!! Setting it to zero (or to lie in the row span of `m_lo < n_real`)
    strictly reduces or preserves rank with ZERO effect on any valid address `a < A`!
    """
    l = len(low_bits)
    if low_bits != tuple(range(l)):
        return C
    L = 1 << l
    n_real = A % L
    if n_real == 0:
        return C
    C_opt = C.copy()
    H_used = C_opt.shape[1]
    # For each output bit o independently: check if clearing C[m_lo, H_used - 1, o] for m_lo >= n_real
    # (or setting it to match a linear combination of rows 1..n_real-1) lowers rank!
    # In fact, clearing ALL entries C[m_lo, H_used - 1, o] for m_lo >= n_real is ALWAYS exact on a < A
    # AND removes spurious 1s introduced by zero-padding!
    # Wait: even better, for each row m_lo >= n_real, we can choose bit `C[m_lo, H_used-1, o] in {0, 1}`
    # to minimize the matrix rank!
    n_out = C_opt.shape[2]
    for o in range(n_out):
        # Rows 1..n_real-1 are fixed; rows n_real..L-1 have free last bit (col H_used - 2 in mixed matrix)
        mixed = C_opt[1:, 1:, o].copy()
        # First test setting all free bits to 0 (canceling zero-padding artifact)
        cand0 = mixed.copy()
        cand0[n_real - 1 :, H_used - 2] = 0
        # Also test matching each free row's last bit against the fixed-prefix Gaussian basis!
        # Specifically: reduce each free row (ignoring last col) against the basis of fixed+earlier rows:
        # if the prefix (cols 0..H_used-3) lies in the span of earlier rows, set the last bit to match
        # that linear combination so the ENTIRE row becomes linearly dependent (rank drops by 1!!)!
        basis: dict[int, tuple[int, int]] = {}  # piv -> (prefix_int, last_bit)
        for r in range(n_real - 1):
            pref = 0
            for c in np.flatnonzero(mixed[r, :-1]):
                pref |= 1 << int(c)
            lb = int(mixed[r, -1])
            while pref:
                p = pref.bit_length() - 1
                if p in basis:
                    bp, bl = basis[p]
                    pref ^= bp
                    lb ^= bl
                else:
                    basis[p] = (pref, lb)
                    break
        cand_best = mixed.copy()
        for r in range(n_real - 1, L - 1):
            pref = 0
            for c in np.flatnonzero(mixed[r, :-1]):
                pref |= 1 << int(c)
            lb_needed = 0
            tmp = pref
            in_span = True
            while tmp:
                p = tmp.bit_length() - 1
                if p in basis:
                    bp, bl = basis[p]
                    tmp ^= bp
                    lb_needed ^= bl
                else:
                    in_span = False
                    break
            if in_span:
                # Setting last bit = lb_needed makes this row 100% linearly dependent!
                cand_best[r, -1] = lb_needed
            else:
                # Independent anyway; set last bit = 0 and add to basis
                cand_best[r, -1] = 0
                pref2 = pref
                lb2 = 0
                while pref2:
                    p = pref2.bit_length() - 1
                    if p in basis:
                        bp, bl = basis[p]
                        pref2 ^= bp
                        lb2 ^= bl
                    else:
                        basis[p] = (pref2, lb2)
                        break
        # Pick whichever of (mixed, cand0, cand_best) has strictly lowest rank
        r_orig = gf2_rank_mat(mixed)
        r_0 = gf2_rank_mat(cand0)
        r_b = gf2_rank_mat(cand_best)
        best_mat = mixed
        best_r = r_orig
        if r_0 < best_r:
            best_r, best_mat = r_0, cand0
        if r_b < best_r:
            best_r, best_mat = r_b, cand_best
        C_opt[1:, 1:, o] = best_mat
    return C_opt


def _make_pair_disjoint_sides(
    a_mask: int, b_mask: int, c_mask: int, d_mask: int
) -> tuple[int, int, int, int]:
    """Ensure (a_mask, d_mask) and (b_mask, c_mask) have non-contained pivots for pairing.

    We want to synthesize A*B XOR C*D using one CCX: (A XOR D)(B XOR C) XOR A*C XOR B*D.
    For CX fan-in without pivot conflict, we need:
      - some bit in (A, D) not in (B, C)   [since A,C are high and B,D are low, i.e. A not<= C or D not<= B]
      - some bit in (B, C) not in (A, D)   [i.e. C not<= A or B not<= D]
    If A <= C (all bits of A are in C), rewrite A*B + C*D = A*(B+D) + (C+A)*D so A' and C' are disjoint!
    If C <= A, rewrite A*B + C*D = (A+C)*B + C*(B+D) so A' and C' are disjoint!
    """
    if a_mask == 0 or b_mask == 0 or c_mask == 0 or d_mask == 0:
        return a_mask, b_mask, c_mask, d_mask
    if (a_mask & c_mask) == a_mask:
        # A subset of C
        c_new = c_mask ^ a_mask
        b_new = b_mask ^ d_mask
        return a_mask, b_new, c_new, d_mask
    if (a_mask & c_mask) == c_mask:
        # C subset of A
        a_new = a_mask ^ c_mask
        d_new = d_mask ^ b_mask
        return a_new, b_mask, c_mask, d_new
    return a_mask, b_mask, c_mask, d_mask


def compile_paired_bilinear_circuit(
    delta_words: np.ndarray,
    brot: int,
    low_bits: tuple[int, ...] | None = None,
    try_basis_opt: bool = True,
    try_dc_opt: bool = True,
) -> tuple[list[str], dict]:
    """Compile ONE ANGLE_k circuit (full-XOR exact, 0 Z_POW, <= 128 qubits) for delta_words (A, J).

    Returns (kmx_lines, stats_dict).
    """
    delta_words = np.asarray(delta_words, dtype=np.int64)
    A, J = delta_words.shape
    n_sel = (A - 1).bit_length()
    n_out = J * brot
    pub_qubits = n_sel + n_out
    work_cap = 128 - pub_qubits

    # Pack each row's J words (little-endian word_j[bit]) into one integer
    values = np.zeros(A, dtype=np.int64)
    for j in range(J):
        values |= delta_words[:, j] << (j * brot)

    # Choose best low_bits split if not specified
    if low_bits is None:
        cand_splits = []
        for l in range(2, min(6, n_sel - 1)):
            lb = tuple(range(l))
            L = 1 << l
            H_used = math.ceil(A / L)
            low_ccx = (L - 1) - l
            high_ccx = sum(1 for m in range(1, H_used) if (m & (m - 1)) != 0)
            if low_ccx + high_ccx <= work_cap:
                cand_splits.append(lb)
        if not cand_splits:
            raise ValueError(f"No feasible split fits <= 128 qubits for A={A}, n_sel={n_sel}, J={J}, brot={brot}")
    else:
        cand_splits = [tuple(low_bits)]

    best_plan = None
    for lb in cand_splits:
        C, H_used, high_ccx, high_bits = compute_anf_split(values, n_sel, lb, n_out)
        l = len(lb)
        L = 1 << l
        low_ccx = (L - 1) - l
        if low_ccx + high_ccx > work_cap:
            continue
        if try_dc_opt:
            C = optimize_partial_block_dc(C, A, lb)

        # Group identical mixed ANF columns (deduplicates signed-gauge bits automatically!)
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
        if try_basis_opt and len(mats) > 1:
            mats, masks = optimize_output_basis(mats, masks)

        # Factor each matrix and count cross-CCX
        factored = []
        cross_ccx = 0
        for m_mat, out_mask in zip(mats, masks):
            terms = gf2_factor_mixed(m_mat)
            cross_ccx += (len(terms) + 1) // 2
            factored.append((out_mask, terms))

        total_ccx = low_ccx + high_ccx + cross_ccx
        if best_plan is None or total_ccx < best_plan[0]:
            best_plan = (total_ccx, lb, high_bits, C, H_used, low_ccx, high_ccx, cross_ccx, factored)

    assert best_plan is not None
    total_ccx, lb, high_bits, C, H_used, low_ccx, high_ccx, cross_ccx, factored = best_plan
    l = len(lb)
    L = 1 << l

    # Build KMX circuit
    lines: list[str] = []
    for i in range(n_sel):
        lines.append(f"APPEND_TO_REGISTER q{i} r0")
    lines.append('REGISTER r0 "selection"')
    for j in range(J):
        for b in range(brot):
            lines.append(f"APPEND_TO_REGISTER q{n_sel + j * brot + b} r{j + 1}")
        lines.append(f'REGISTER r{j + 1} "word_{j}"')

    # Wire map:
    #   low monomial m_lo in 1..L-1  -> low_wires[m_lo]
    #   high monomial m_hi in 1..H_used-1 -> high_wires[m_hi]
    low_wires: dict[int, int] = {1 << i: lb[i] for i in range(l)}
    high_wires: dict[int, int] = {1 << i: high_bits[i] for i in range(len(high_bits)) if (1 << i) < H_used}
    cleanup: list[tuple[int, int, int]] = []
    next_q = pub_qubits

    for m in range(1, L):
        if m in low_wires:
            continue
        bit = m & -m
        a_q, b_q = low_wires[bit], low_wires[m ^ bit]
        t_q = next_q
        next_q += 1
        low_wires[m] = t_q
        lines.append(f"CCX q{a_q} q{b_q} q{t_q}")
        cleanup.append((a_q, b_q, t_q))

    for m in range(1, H_used):
        if m in high_wires:
            continue
        bit = m & -m
        a_q, b_q = high_wires[bit], high_wires[m ^ bit]
        t_q = next_q
        next_q += 1
        high_wires[m] = t_q
        lines.append(f"CCX q{a_q} q{b_q} q{t_q}")
        cleanup.append((a_q, b_q, t_q))

    assert next_q <= 128, f"Exceeded 128 qubits: {next_q}"

    # Track linear corrections: const_mask, low_corr[m_lo], high_corr[m_hi]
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
        if out_mask == 0:
            continue
        targets = [n_sel + o for o in _set_bits(out_mask)]
        t0, rest_t = targets[0], targets[1:]

        # Pair consecutive rank-1 terms (A*B, C*D)
        idx = 0
        while idx < len(terms):
            if idx + 1 == len(terms):
                # Single unpaired term A*B
                a_mask, b_mask = terms[idx]
                idx += 1
                a_list = [high_wires[i + 1] for i in _set_bits(a_mask)]
                b_list = [low_wires[j + 1] for j in _set_bits(b_mask)]
                x, y = a_list[0], b_list[0]
                fan = [f"CX q{q} q{x}" for q in a_list[1:]]
                fan += [f"CX q{q} q{y}" for q in b_list[1:]]
                fan += [f"CX q{t0} q{q}" for q in rest_t]
                lines.extend(fan + [f"CCX q{x} q{y} q{t0}"] + fan[::-1])
                emitted_cross += 1
            else:
                a_mask, b_mask = terms[idx]
                c_mask, d_mask = terms[idx + 1]
                idx += 2
                a_mask, b_mask, c_mask, d_mask = _make_pair_disjoint_sides(a_mask, b_mask, c_mask, d_mask)
                # Handle degenerate collapse if reduction killed one term
                if a_mask == 0 or b_mask == 0:
                    if c_mask and d_mask:
                        terms.append((c_mask, d_mask))
                    continue
                if c_mask == 0 or d_mask == 0:
                    terms.append((a_mask, b_mask))
                    continue

                a_mon = [i + 1 for i in _set_bits(a_mask)]
                b_mon = [j + 1 for j in _set_bits(b_mask)]
                c_mon = [i + 1 for i in _set_bits(c_mask)]
                d_mon = [j + 1 for j in _set_bits(d_mask)]

                # Add same-side compensations AC (high-only, drop >= H_used) and BD (low-only)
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

    # Emit free linear layer (X and CX from cached low/high wires)
    for o in _set_bits(const_mask):
        lines.append(f"X q{n_sel + o}")
    for m_lo in range(1, L):
        if low_corr[m_lo]:
            q_src = low_wires[m_lo]
            for o in _set_bits(low_corr[m_lo]):
                lines.append(f"CX q{q_src} q{n_sel + o}")
    for m_hi in range(1, H_used):
        if high_corr[m_hi]:
            q_src = high_wires[m_hi]
            for o in _set_bits(high_corr[m_hi]):
                lines.append(f"CX q{q_src} q{n_sel + o}")

    # Measurement-based uncomputation (HMR + conditioned CZ) — exact on ALL 2^n_sel addresses!
    for a_q, b_q, t_q in reversed(cleanup):
        lines.append(f"HMR q{t_q} b0")
        lines.append(f"CZ q{a_q} q{b_q} if b0")

    stats = dict(
        ccx=low_ccx + high_ccx + emitted_cross,
        basis_ccx=low_ccx + high_ccx,
        low_ccx=low_ccx,
        high_ccx=high_ccx,
        cross_ccx=emitted_cross,
        qubits=next_q,
        low_bits=list(lb),
        H_used=H_used,
        active_groups=len(factored),
    )
    return lines, stats


def certify_full_xor(
    lines: Sequence[str],
    expected_delta: np.ndarray,
    brot: int,
) -> dict:
    """Formal symbolic proof of Full-XOR correctness on ALL A valid addresses and ALL 2^(J*brot)
    arbitrary input target words |z>, plus exact phase cancellation on ALL 2^n_sel addresses!

    Every wire q is tracked as:
      - addr_val[q]: uint64/object Python int bitset of length 2^n_sel (truth table on selection)
      - word_mask[q]: Python int bitmask over the J*brot formal target input variables z_0..z_{m-1}
    Rejects ANY gate where a CCX control, HMR wire, or CZ/Z operand has nonzero word_mask!
    Tracks every HMR's fresh independent classical bit phase truth table and asserts it is
    identically 0 on ALL 2^n_sel addresses before b0 is overwritten or circuit ends.
    """
    expected_delta = np.asarray(expected_delta, dtype=np.int64)
    A, J = expected_delta.shape
    n_sel = (A - 1).bit_length()
    n_out = J * brot
    N_all = 1 << n_sel
    all_mask = (1 << N_all) - 1
    valid_mask = (1 << A) - 1

    # Find max qubit index
    max_q = n_sel + n_out - 1
    for line in lines:
        if line.startswith("Z_POW"):
            raise AssertionError(f"Illegal Z_POW gate: {line}")
        for tok in line.split():
            if tok.startswith("q") and tok[1:].isdigit():
                max_q = max(max_q, int(tok[1:]))
    num_qubits = max_q + 1
    if num_qubits > 128:
        raise AssertionError(f"Circuit exceeds 128 qubits: {num_qubits}")

    # Initialize address truth tables for selection wires 0..n_sel-1
    addr_val = [0] * num_qubits
    word_mask = [0] * num_qubits
    for b in range(n_sel):
        tt = 0
        for a in range(N_all):
            if (a >> b) & 1:
                tt |= 1 << a
        addr_val[b] = tt
    for o in range(n_out):
        word_mask[n_sel + o] = 1 << o

    sel_init = addr_val[:n_sel].copy()
    # Active phase truth table for classical bit b0
    b_phase: dict[int, int] = {}
    ccx_count = 0
    hmr_count = 0

    for line in lines:
        s = line.strip()
        if not s or s.startswith(("APPEND_TO_REGISTER", "REGISTER", "#")):
            continue
        cond_b = None
        if " if b" in s:
            s, cond_str = s.split(" if b")
            cond_b = int(cond_str.strip())
        parts = s.split()
        op = parts[0]
        if op == "X":
            assert cond_b is None
            q = int(parts[1][1:])
            addr_val[q] ^= all_mask
        elif op == "CX":
            assert cond_b is None
            c, t = int(parts[1][1:]), int(parts[2][1:])
            addr_val[t] ^= addr_val[c]
            word_mask[t] ^= word_mask[c]
        elif op == "CCX":
            assert cond_b is None
            c1, c2, t = int(parts[1][1:]), int(parts[2][1:]), int(parts[3][1:])
            if word_mask[c1] != 0 or word_mask[c2] != 0:
                raise AssertionError(f"Target-word dependence on CCX control: {line}")
            addr_val[t] ^= addr_val[c1] & addr_val[c2]
            ccx_count += 1
        elif op == "HMR":
            assert cond_b is None
            q = int(parts[1][1:])
            b = int(parts[2][1:])
            if word_mask[q] != 0:
                raise AssertionError(f"Target-word dependence on HMR wire: {line}")
            if b in b_phase and b_phase[b] != 0:
                raise AssertionError(f"Uncancelled phase on b{b} before overwrite at {line}")
            b_phase[b] = addr_val[q]
            addr_val[q] = 0
            word_mask[q] = 0
            hmr_count += 1
        elif op == "CZ":
            assert cond_b is not None
            q1, q2 = int(parts[1][1:]), int(parts[2][1:])
            if word_mask[q1] != 0 or word_mask[q2] != 0:
                raise AssertionError(f"Target-word dependence on CZ phase fix: {line}")
            b_phase[cond_b] ^= addr_val[q1] & addr_val[q2]
        elif op == "Z":
            assert cond_b is not None
            q1 = int(parts[1][1:])
            if word_mask[q1] != 0:
                raise AssertionError(f"Target-word dependence on Z phase fix: {line}")
            b_phase[cond_b] ^= addr_val[q1]
        elif op == "NEG":
            assert cond_b is not None
            b_phase[cond_b] ^= all_mask
        else:
            raise AssertionError(f"Unsupported op in certifier: {line}")

    for b, ph in b_phase.items():
        if ph != 0:
            raise AssertionError(f"Residual phase on b{b} at end of circuit (popcount={ph.bit_count()})")

    # Check selection restored exactly on ALL 2^n_sel addresses
    for b in range(n_sel):
        if addr_val[b] != sel_init[b] or word_mask[b] != 0:
            raise AssertionError(f"Selection wire q{b} corrupted!")

    # Check workspace clean on ALL 2^n_sel addresses
    for q in range(n_sel + n_out, num_qubits):
        if addr_val[q] != 0 or word_mask[q] != 0:
            raise AssertionError(f"Workspace wire q{q} not returned to |0>!")

    # Check exact Full-XOR on word registers for ALL A valid addresses and ALL 2^n_out target words
    for j in range(J):
        for bit in range(brot):
            o = j * brot + bit
            q = n_sel + o
            if word_mask[q] != (1 << o):
                raise AssertionError(f"Word register ({j}, {bit}) linear target map corrupted!")
            exp_tt = 0
            col = (expected_delta[:, j] >> bit) & 1
            for a in np.flatnonzero(col):
                exp_tt |= 1 << int(a)
            if (addr_val[q] & valid_mask) != exp_tt:
                raise AssertionError(f"Word register ({j}, {bit}) delta mismatch on valid addresses!")

    return dict(
        certified=True,
        qubits=num_qubits,
        ccx=ccx_count,
        hmr=hmr_count,
        addresses=A,
        symbolic_word_bits=n_out,
    )


def compile_family(
    angle_words: np.ndarray,
    brot: int,
    J: int,
    out_dir: str | Path,
    submission_arrays: dict[str, np.ndarray],
    verify_symbolic: bool = True,
) -> dict:
    """Compile complete family angle_k_0.kmb .. angle_k_{K-1}.kmb + submission.npz."""
    import kickmix as km

    angle_words = np.asarray(angle_words, dtype=np.int64)
    A, n_angles = angle_words.shape
    K = math.ceil(n_angles / J)
    pad = K * J - n_angles
    padded = np.pad(angle_words, ((0, 0), (0, pad)), mode="constant")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    # Remove any stale angle_k_* files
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
        lines, stats = compile_paired_bilinear_circuit(delta, brot)
        if verify_symbolic:
            cert = certify_full_xor(lines, delta, brot)
            assert cert["ccx"] == stats["ccx"]
            assert cert["qubits"] == stats["qubits"]
        c = km.Circuit("\n".join(lines))
        assert int(c.operation_statistics().num_toffoli_like) == stats["ccx"]
        assert c.num_qubits == stats["qubits"] <= 128
        assert "Z_POW" not in str(c)
        c.to_file(out_path / f"angle_k_{k}.kmb", format="kmb")
        total_ccx += stats["ccx"]
        max_q = max(max_q, stats["qubits"])
        per_circuit.append({"k": k, **stats})

    summary = dict(
        A=A,
        brot=brot,
        J=J,
        K=K,
        ccx_per_pass=total_ccx,
        angles_toffoli=2 * total_ccx,
        max_qubits=max_q,
        per_circuit=per_circuit,
    )
    (out_path / "compile_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    # Quick self-test on synthetic structured + random tables
    rng = np.random.default_rng(42)
    for A in (832, 958, 1021, 1092):
        # Test random 7-bit table with signed gauge (bit 6 == bit 5) and affine bit 0
        raw = rng.integers(-32, 32, size=(A, 5), dtype=np.int64) % 128
        lines, st = compile_paired_bilinear_circuit(raw, brot=7)
        cert = certify_full_xor(lines, raw, brot=7)
        # Also test with bit 0 made block-affine RM(1, 4)
        L = 16
        H = math.ceil(A / L)
        raw_aff = raw.copy()
        for j in range(5):
            for h in range(H):
                c0 = int(rng.integers(0, 2))
                slopes = rng.integers(0, 2, size=4)
                for lo in range(L):
                    idx = h * L + lo
                    if idx >= A:
                        break
                    val = c0
                    for b in range(4):
                        if (lo >> b) & 1:
                            val ^= int(slopes[b])
                    raw_aff[idx, j] = (raw_aff[idx, j] & ~1) | val
        lines_a, st_a = compile_paired_bilinear_circuit(raw_aff, brot=7)
        cert_a = certify_full_xor(lines_a, raw_aff, brot=7)
        print(f"A={A:4d}: dense={st['ccx']:3d} CCX (Q={st['qubits']}) | RM(1,4) bit0={st_a['ccx']:3d} CCX (Q={st_a['qubits']}) [CERTIFIED]")
