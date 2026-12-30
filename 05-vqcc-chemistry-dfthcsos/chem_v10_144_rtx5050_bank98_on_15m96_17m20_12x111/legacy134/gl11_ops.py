# SPDX-License-Identifier: Apache-2.0
# Astra 134 retains the affine primitives of #125.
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
