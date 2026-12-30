# SPDX-License-Identifier: Apache-2.0
"""Clean-room 0-CCX GL(11, 2) affine selection-basis shears (pure CX + X gates).

Any invertible M in GL(11, 2) and shift c in GF(2)^11 synthesizes a' = M*a ^ c
using pure CX and X gates (0 CCX, 0 extra qubits). Conjugating an involution V
gives U = C V C^{-1} with U^2 = I and identical expected Toffoli cost.
"""
from __future__ import annotations

import numpy as np


def gf2_inv(M: np.ndarray) -> np.ndarray | None:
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
    n = M.shape[0]
    bits = ((addrs[:, None] >> np.arange(n, dtype=np.int64)[None, :]) & 1).astype(np.uint8)
    out_bits = (bits @ M.T) & 1
    out = (out_bits.astype(np.int64) * (1 << np.arange(n, dtype=np.int64))[None, :]).sum(axis=1)
    return out ^ int(c)


def synthesize_affine_ops(M: np.ndarray, c: int = 0) -> list[tuple]:
    """Synthesize exact 0-CCX ('CX', ctrl, tgt) / ('X', tgt) circuit for |a> -> |M*a ^ c>."""
    n = M.shape[0]
    assert gf2_inv(M) is not None, "Matrix M must be invertible over GF(2)"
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
    for q in range(n):
        if (int(c) >> q) & 1:
            ops.append(("X", q))

    # Exhaustive verification on all 2^n states
    all_a = np.arange(1 << n, dtype=np.int64)
    state = all_a.copy()
    for g in ops:
        if g[0] == "X":
            state ^= 1 << g[1]
        else:
            state ^= ((state >> g[1]) & 1) << g[2]
    assert np.array_equal(state, apply_affine_vec(M, c, all_a))
    for g in reversed(ops):
        if g[0] == "X":
            state ^= 1 << g[1]
        else:
            state ^= ((state >> g[1]) & 1) << g[2]
    assert np.array_equal(state, all_a)
    return ops


def sample_bt_shear(
    A: int,
    low_bits: int,
    rng: np.random.Generator,
    mix_low: bool = True,
    preserve_masks: set[int] | None = None,
) -> tuple[np.ndarray, int]:
    """Sample a bank-preserving block-triangular GL(11, 2) shear:
        h' = h  (exact H_eff = ceil(A / 2^low_bits)!)
        l' = B * l ^ C * h ^ c_low
    fixing the last ragged bank (if A % 2^low_bits != 0) so ap in [0..A-1] bijectively!
    """
    sz = 1 << low_bits
    rem = A % sz
    h_last = A // sz
    M = np.eye(11, dtype=np.uint8)

    if mix_low:
        if rem == 0:
            while True:
                B = rng.integers(0, 2, size=(low_bits, low_bits), dtype=np.uint8)
                if gf2_inv(B) is not None:
                    break
            M[:low_bits, :low_bits] = B
        elif rem == 1:
            # Any invertible B fixes l=0!
            while True:
                B = rng.integers(0, 2, size=(low_bits, low_bits), dtype=np.uint8)
                if gf2_inv(B) is not None:
                    break
            M[:low_bits, :low_bits] = B
        else:
            # Keep only permutations/rotations of low bits that map [0..rem-1] into [0..rem-1]!
            # Specifically, bits b with (1<<b) < rem can be permuted if rem is a power of 2,
            # or use identity on bits >= floor(log2(rem)).
            if rem & (rem - 1) == 0:
                k = rem.bit_length() - 1
                while True:
                    Bk = rng.integers(0, 2, size=(k, k), dtype=np.uint8)
                    if gf2_inv(Bk) is not None:
                        break
                M[:k, :k] = Bk
            elif rem >= 4:
                # Bits 0, 1 map [0..3] -> [0..3] and [4..rem-1] stays valid if bit 2 fixed and B on [0,1] maps [0..rem-5]
                if rem == 4 or rem == 6:
                    # Wait: for rem=6 (e.g., A=1588 % 8 = 4, A=1714 % 8 = 2, A=1588 % 16 = 4, A=1714 % 16 = 2)
                    pass
                # General safe low-bit mix: permute bits 0..k-1 where (1<<k) divides rem!
                k = (rem & -rem).bit_length() - 1
                if k >= 2:
                    while True:
                        Bk = rng.integers(0, 2, size=(k, k), dtype=np.uint8)
                        if gf2_inv(Bk) is not None:
                            break
                    M[:k, :k] = Bk

    # Shear C: l' ^= C * h ^ c_low; fix shift = 0 on h = h_last when rem != 0!
    C = rng.integers(0, 2, size=(low_bits, 11 - low_bits), dtype=np.uint8)
    M[:low_bits, low_bits:] = C
    if rem != 0:
        h_vec = np.array([(h_last >> b) & 1 for b in range(11 - low_bits)], dtype=np.uint8)
        c_vec = (C @ h_vec) & 1
        c_int = sum(int(c_vec[b]) << b for b in range(low_bits))
    else:
        c_int = int(rng.integers(0, sz))

    ap = apply_affine_vec(M, c_int, np.arange(A, dtype=np.int64))
    assert int(ap.max()) == A - 1 and len(np.unique(ap)) == A, (
        f"Bijection check failed for A={A}, low_bits={low_bits}: max={ap.max()}"
    )
    return M, c_int


def sample_l12_bt_shear(A: int, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Sample a 4|7 block-triangular GL(11,2) shear preserving L12 (omitted masks 9,11,13)
    and exact bijection on [0..A-1]!
    For L12, V0 = {0,1,8,9} and free coset {6,7,14,15} are preserved by shifting ONLY l0 and l3
    by arbitrary linear functions of h (fixing h = h_last if A % 16 != 0)!
    """
    rem = A % 16
    h_last = A // 16
    M = np.eye(11, dtype=np.uint8)
    # Optionally apply B4 preserving V0={0,1,8,9} & FREE={6,7,14,15} when rem in (0, 1)
    if rem in (0, 1):
        # Swap (bit0, bit3) or shear bit0/3 into bit1/2
        if rng.integers(0, 2):
            M[[0, 3]] = M[[3, 0]]
        if rng.integers(0, 2):
            M[[1, 2]] = M[[2, 1]]
        for dst in (1, 2):
            for src in (0, 3):
                if rng.integers(0, 2):
                    M[dst] ^= M[src]
    # Shear ONLY rows 0 and 3 by h (preserves V0={0,1,8,9} coset partition AND free coset {6,7,14,15}!)
    a0 = int(rng.integers(0, 128))
    a3 = int(rng.integers(0, 128))
    for hb in range(7):
        if (a0 >> hb) & 1:
            M[0, 4 + hb] = 1
        if (a3 >> hb) & 1:
            M[3, 4 + hb] = 1
    if rem != 0:
        c0 = (a0 & h_last).bit_count() & 1
        c3 = (a3 & h_last).bit_count() & 1
        c_int = (c0 << 0) | (c3 << 3)
    else:
        c_int = (int(rng.integers(0, 2)) << 0) | (int(rng.integers(0, 2)) << 3)
    ap = apply_affine_vec(M, c_int, np.arange(A, dtype=np.int64))
    assert int(ap.max()) == A - 1 and len(np.unique(ap)) == A
    return M, c_int


def rotate_table(arr: np.ndarray, M: np.ndarray, c: int) -> tuple[np.ndarray, np.ndarray]:
    """Given table arr[a] (shape (A, ...)), return (arr_rot, ap) where arr_rot[M*a ^ c] = arr[a]."""
    A = len(arr)
    ap = apply_affine_vec(M, c, np.arange(A, dtype=np.int64))
    assert int(ap.max()) == A - 1 and len(np.unique(ap)) == A
    inv_ap = np.empty(A, dtype=np.int64)
    inv_ap[ap] = np.arange(A, dtype=np.int64)
    return arr[inv_ap].copy(), ap
