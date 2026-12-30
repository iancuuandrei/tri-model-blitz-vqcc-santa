# SPDX-License-Identifier: Apache-2.0
"""Clean-room GL(11, 2) affine selection-basis rotations (0 CCX: pure CX + X gates).

Represents an affine bijection on 11-bit selection addresses a in {0..2047}:
    a' = M * a ^ c   (mod 2)
where M is an invertible 11x11 binary matrix (row i gives output bit i as a bitmask
of input bits 0..10, i.e., bit i of a' = popcount(M_rows[i] & a) & 1), and
c in {0..2047} is a constant XOR mask.
"""
from __future__ import annotations

import numpy as np


def mat_from_rows(rows: list[int], n: int = 11) -> np.ndarray:
    """Convert list of n integer bitmasks into (n, n) uint8 matrix."""
    M = np.zeros((n, n), dtype=np.uint8)
    for i, r in enumerate(rows):
        for j in range(n):
            M[i, j] = (r >> j) & 1
    return M


def rows_from_mat(M: np.ndarray) -> list[int]:
    n = M.shape[0]
    return [sum(int(M[i, j]) << j for j in range(n)) for i in range(n)]


def gf2_inv(M: np.ndarray) -> np.ndarray | None:
    """Invert binary matrix M over GF(2), returning None if singular."""
    n = M.shape[0]
    A = np.hstack([M.astype(np.uint8) & 1, np.eye(n, dtype=np.uint8)])
    for col in range(n):
        piv = None
        for r in range(col, n):
            if A[r, col]:
                piv = r
                break
        if piv is None:
            return None
        if piv != col:
            A[[col, piv]] = A[[piv, col]]
        for r in range(n):
            if r != col and A[r, col]:
                A[r] ^= A[col]
    return A[:, n:].copy()


def apply_affine_vec(M: np.ndarray, c: int, addrs: np.ndarray) -> np.ndarray:
    """Map integer array addrs in {0..2047} to M * a ^ c (vectorized)."""
    n = M.shape[0]
    bits = ((addrs[:, None] >> np.arange(n, dtype=np.int64)[None, :]) & 1).astype(np.uint8)
    out_bits = (bits @ M.T) & 1
    out = (out_bits.astype(np.int64) * (1 << np.arange(n, dtype=np.int64))[None, :]).sum(axis=1)
    return out ^ int(c)


def synthesize_affine_ops(M: np.ndarray, c: int = 0) -> list[tuple]:
    """Synthesize a 0-CCX sequence of ('CX', ctrl, tgt) and ('X', tgt) gates mapping |a> -> |M*a ^ c>.

    Proof of correctness:
      Track each qubit wire q's current linear expression `expr[q]` (11-bit mask of initial input bits)
      and constant bit `const[q]`.
      Start with expr[q] = 1 << q, const[q] = 0.
      A gate ('CX', ctrl, tgt) updates: expr[tgt] ^= expr[ctrl]; const[tgt] ^= const[ctrl].
      A gate ('X', tgt) updates: const[tgt] ^= 1.
      We reduce M^{-1} -> I by row operations, or equivalently transform current basis -> target M
      by applying Gaussian elimination to M (recording elementary ops in reverse)!

    Let's do it directly by reducing target rows -> I via row XORs (and swaps = 3 CX), then reversing!
    """
    n = M.shape[0]
    assert gf2_inv(M) is not None, "Matrix M must be invertible over GF(2)!"
    # Reduce A = M to I via elementary row ops: row[tgt] ^= row[ctrl]
    # If E_t ... E_1 M = I, then M = E_1^{-1} ... E_t^{-1} = E_1 ... E_t (each CX is self-inverse!).
    # Applying E_t first, then ..., then E_1 to vector x produces E_1 ... E_t x = M x!
    # Wait: verify! If E_1 is row[b] ^= row[a], on state vector x:
    # (E_1 x)_b = x_b ^ x_a, so applying ops in REVERSE order (E_t, ..., E_1) computes M x!
    A = (M.astype(np.uint8) & 1).copy()
    rev_ops: list[tuple] = []

    def row_xor(src: int, dst: int):
        assert src != dst
        A[dst] ^= A[src]
        rev_ops.append(("CX", src, dst))

    def row_swap(i: int, j: int):
        if i == j:
            return
        row_xor(i, j)
        row_xor(j, i)
        row_xor(i, j)

    for col in range(n):
        piv = next(r for r in range(col, n) if A[r, col])
        if piv != col:
            row_swap(col, piv)
        for r in range(n):
            if r != col and A[r, col]:
                row_xor(col, r)
    assert np.array_equal(A, np.eye(n, dtype=np.uint8))

    ops = list(reversed(rev_ops))
    # Finally apply affine constant c via X gates
    for q in range(n):
        if (int(c) >> q) & 1:
            ops.append(("X", q))

    # Exhaustive exact verification on all 2^n states (n=11 -> 2048 states, takes < 1 ms)
    all_a = np.arange(1 << n, dtype=np.int64)
    state = all_a.copy()
    for g in ops:
        if g[0] == "X":
            state ^= 1 << g[1]
        elif g[0] == "CX":
            state ^= ((state >> g[1]) & 1) << g[2]
        else:
            raise ValueError(g)
    expected = apply_affine_vec(M, c, all_a)
    assert np.array_equal(state, expected), "Synthesized affine ops mismatch!"
    # Also verify exact self-cancellation ops + ops[::-1] == identity
    for g in reversed(ops):
        if g[0] == "X":
            state ^= 1 << g[1]
        elif g[0] == "CX":
            state ^= ((state >> g[1]) & 1) << g[2]
    assert np.array_equal(state, all_a), "Inverse affine ops failed to restore identity!"
    return ops


def analyze_map(M: np.ndarray, c: int, A: int, low_bits: int = 4, n_onebody: int = 76) -> dict:
    """Compute exact bank structure, H_eff, full/free quads, and 1-body quad mixing."""
    addrs = np.arange(A, dtype=np.int64)
    ap = apply_affine_vec(M, c, addrs)
    mask_l = (1 << low_bits) - 1
    hp = ap >> low_bits
    lp = ap & mask_l
    uniq_h = np.unique(hp)
    H_eff = int(len(uniq_h))
    max_h = int(hp.max()) + 1
    contiguous = bool(H_eff == max_h and uniq_h[0] == 0)

    # Build lookup bank -> array of 2^low_bits original addresses (-1 if illegal / don't-care)
    sz = 1 << low_bits
    bank_map = np.full((max_h, sz), -1, dtype=np.int64)
    bank_map[hp, lp] = addrs

    if low_bits == 4:
        locked_cosets = ((0, 1, 8, 9), (2, 3, 10, 11), (4, 5, 12, 13))
        free_coset = (6, 7, 14, 15)
        full_quads = []
        dc_freed_quads = 0
        onebody_in_free = 0
        onebody_quad_hist = [0, 0, 0, 0, 0]  # count of full locked quads having 0,1,2,3,4 one-body rows
        for h in uniq_h:
            row_h = bank_map[h]
            for l in free_coset:
                if 0 <= row_h[l] < n_onebody:
                    onebody_in_free += 1
            for cs in locked_cosets:
                orig = [int(row_h[l]) for l in cs]
                if all(x >= 0 for x in orig):
                    full_quads.append(orig)
                    n1 = sum(1 for x in orig if x < n_onebody)
                    onebody_quad_hist[n1] += 1
                elif any(x >= 0 for x in orig):
                    dc_freed_quads += 1
        quads_arr = np.array(full_quads, dtype=np.int32) if full_quads else np.zeros((0, 4), dtype=np.int32)
        return dict(
            A=A,
            H_eff=H_eff,
            max_h=max_h,
            contiguous=contiguous,
            n_full_quads=len(quads_arr),
            n_dc_freed_quads=dc_freed_quads,
            onebody_in_free=onebody_in_free,
            onebody_quad_hist=onebody_quad_hist,
            quads=quads_arr,
            bank_map=bank_map,
            ap=ap,
        )
    else:
        return dict(
            A=A,
            H_eff=H_eff,
            max_h=max_h,
            contiguous=contiguous,
            bank_map=bank_map,
            ap=ap,
        )


def make_perm_mat(perm: list[int]) -> np.ndarray:
    """perm[out_bit] = in_bit (length 11 permutation of 0..10)."""
    assert sorted(perm) == list(range(11))
    M = np.zeros((11, 11), dtype=np.uint8)
    for out_b, in_b in enumerate(perm):
        M[out_b, in_b] = 1
    return M


def make_cross_bank_1b_shielded(A: int) -> tuple[np.ndarray, int]:
    """0-CCX cross-bank rotation with l'=(q4..q7) shielded so ALL 64 one-body rows a<64
    land in the FREE coset {6,7,14,15}, rows 64..75 land 1-per-quad with 3 two-body rows,
    and H_eff <= 96 for A<=1536!
    Mapping:
      l'_0 = q_4, l'_1 = q_6 ^ 1, l'_2 = q_7 ^ 1, l'_3 = q_5
      h'_0..h'_3 = q_0..q_3, h'_4..h'_6 = q_8..q_10
    """
    perm = [4, 6, 7, 5, 0, 1, 2, 3, 8, 9, 10]
    M = make_perm_mat(perm)
    c = (1 << 1) | (1 << 2)  # = 6
    return M, c


def make_cross_bank_raw_swap() -> tuple[np.ndarray, int]:
    """Pure swap of q0..q3 with q4..q7: l'=(q4,q5,q6,q7), h'=(q0,q1,q2,q3,q8,q9,q10)."""
    perm = [4, 5, 6, 7, 0, 1, 2, 3, 8, 9, 10]
    return make_perm_mat(perm), 0


def make_q2345_1b_shielded() -> tuple[np.ndarray, int]:
    """Cross-bank rotation inside q0..q5 (keeps q6..q10 in h' -> H_eff = 100 on A=1588, 96 on 1501, 93 on 1473!).
    Maps l' from (q2, q3, q4, q5) and h' = (q0, q1, q6, q7, q8, q9, q10).
    """
    perm = [2, 4, 5, 3, 0, 1, 6, 7, 8, 9, 10]
    return make_perm_mat(perm), 6


def sample_subspace_gl(
    active_bits: list[int],
    rng: np.random.Generator,
    random_c_low: bool = True,
) -> tuple[np.ndarray, int]:
    """Sample a random invertible GL(len(active_bits), 2) acting on active_bits, identity on remaining bits.

    Crucial guarantee: if active_bits = [0..7] (fixing q8..q10), H_eff <= 96 on A<=1536 and <= 80 on A<=1280!
    If active_bits = [0..5] (fixing q6..q10), H_eff <= 100 on A=1588, <= 96 on 1501, <= 93 on 1473!
    Wait: we put the first 4 rows of the active submatrix into l'=(0..3) and the remaining
    len(active_bits)-4 rows into h'=(4..len(active_bits)-1)!
    """
    k = len(active_bits)
    assert k >= 4
    while True:
        G = rng.integers(0, 2, size=(k, k), dtype=np.uint8)
        if gf2_inv(G) is not None:
            break
    M = np.eye(11, dtype=np.uint8)
    # Zero out rows/cols for active_bits and place G
    for ii, bi in enumerate(active_bits):
        M[bi, :] = 0
        for jj, bj in enumerate(active_bits):
            M[bi, bj] = G[ii, jj]
    c = int(rng.integers(0, 16)) if random_c_low else 0
    return M, c


def sample_block_triangular(
    rng: np.random.Generator,
    allow_B: bool = True,
    allow_C: bool = True,
    low_bits: int = 4,
) -> tuple[np.ndarray, int]:
    """Sample block-triangular M: h' = h (exact bank preservation!), l' = B*l ^ C*h ^ c_low."""
    M = np.eye(11, dtype=np.uint8)
    if allow_B:
        while True:
            B = rng.integers(0, 2, size=(low_bits, low_bits), dtype=np.uint8)
            if gf2_inv(B) is not None:
                break
        M[:low_bits, :low_bits] = B
    if allow_C:
        C = rng.integers(0, 2, size=(low_bits, 11 - low_bits), dtype=np.uint8)
        M[:low_bits, low_bits:] = C
    c = int(rng.integers(0, 1 << low_bits))
    return M, c


if __name__ == "__main__":
    # Self-test all constructors and print exact H_eff + 1-body stats!
    for A in (1219, 1473, 1501, 1588):
        print(f"=== A = {A} ===")
        for name, (M, c) in [
            ("identity", (np.eye(11, dtype=np.uint8), 0)),
            ("swap_q4567", make_cross_bank_raw_swap()),
            ("shield_q4567", make_cross_bank_1b_shielded(A)),
            ("shield_q2345", make_q2345_1b_shielded()),
        ]:
            ops = synthesize_affine_ops(M, c)
            info = analyze_map(M, c, A)
            print(
                f"  {name:14s}: H_eff={info['H_eff']:3d} max_h={info['max_h']:3d} "
                f"contig={str(info['contiguous']):5s} fullQ={info['n_full_quads']:3d} "
                f"dcFreeQ={info['n_dc_freed_quads']:2d} 1bFree={info['onebody_in_free']:2d} "
                f"1bHist={info['onebody_quad_hist']} cx_x={len(ops)}"
            )
