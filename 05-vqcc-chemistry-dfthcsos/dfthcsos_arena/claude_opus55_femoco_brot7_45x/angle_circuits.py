# Copyright 2026 The claude_opus55_femoco_brot7_45x authors.
# SPDX-License-Identifier: Apache-2.0
"""ANGLE_k XOR-oracle circuits (kickmix) from an angle-word table.

Circuit k: |a>|z> -> |a>|z XOR delta[k, a]>, delta[0] = batch[0],
delta[k] = batch[k] XOR batch[k-1] (official contract).

Construction: segment-tree unary iteration over ``selection`` (MSB first),
ANDs computed with ``init_and`` (1 Toffoli each) and uncomputed by
measurement (``del_and``: HMR + classically controlled CZ, no Toffoli).
Pruning (all exact, address-wise):
  * a node whose valid rows [lo, min(hi, A)) all carry the same delta loads it
    once under the node's control (rows >= A are never addressed);
  * an all-zero child is skipped entirely (no AND computed for it);
  * a node whose upper half lies beyond A recurses without a new AND.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

SELECTION = "selection"


def batch_deltas(words: np.ndarray, J: int) -> np.ndarray:
    words = np.asarray(words, dtype=np.int64)
    A, E = words.shape
    K = math.ceil(E / J)
    padded = np.zeros((A, K * J), dtype=np.int64)
    padded[:, :E] = words
    batches = padded.reshape(A, K, J).transpose(1, 0, 2)
    deltas = batches.copy()
    deltas[1:] ^= batches[:-1]
    return deltas


def carry_dont_cares(words: np.ndarray, dc: np.ndarray, J: int) -> np.ndarray:
    """Set don't-care words equal to the same slot of the previous batch (delta 0)."""
    out = np.array(words, dtype=np.int64, copy=True)
    A, E = out.shape
    K = math.ceil(E / J)
    for k in range(1, K):
        for j in range(J):
            e, ep = k * J + j, (k - 1) * J + j
            if e < E:
                m = dc[:, e]
                out[m, e] = out[m, ep]
    return out


def build_unary(delta: np.ndarray, brot: int, num_bits: int):
    import kickmix as km

    delta = np.asarray(delta, dtype=np.int64)
    A, J = delta.shape
    nz_row = np.any(delta != 0, axis=1)
    # prefix sums for fast "any nonzero in [lo, hi)" queries
    pref = np.concatenate([[0], np.cumsum(nz_row)])

    def any_nz(lo, hi):
        hi = min(hi, A)
        return lo < hi and pref[hi] - pref[lo] > 0

    b = km.CircuitBuilder()
    sel = b.create_quantum_register(num_bits, SELECTION)
    words = [b.create_quantum_register(brot, f"word_{j}") for j in range(J)]
    anc = b.alloc_qubits(num_bits - 1) if num_bits > 1 else []
    bits = [sel[i] for i in reversed(range(num_bits))]

    def load(row: int, control: Any) -> None:
        for j in range(J):
            v = int(delta[row, j])
            if v:
                for bit in reversed(range(brot)):
                    if (v >> bit) & 1:
                        b.cx(control, words[j][bit])

    def constant(lo, hi):
        hi = min(hi, A)
        return hi - lo == 1 or bool(np.all(delta[lo:hi] == delta[lo]))

    def node(control, level, lo, hi):
        if lo >= A or not any_nz(lo, hi):
            return
        if constant(lo, hi):
            load(lo, control)
            return
        mid = (lo + hi) // 2
        if mid >= A:
            node(control, level + 1, lo, mid)
            return
        bit, a = bits[level], anc[level - 1]
        L, Rr = any_nz(lo, mid), any_nz(mid, hi)
        if L and not Rr:
            b.x(bit)
            b.init_and(control, bit, a)
            b.x(bit)
            node(a, level + 1, lo, mid)
            b.x(bit)
            b.del_and(control, bit, a)
            b.x(bit)
        elif Rr and not L:
            b.init_and(control, bit, a)
            node(a, level + 1, mid, hi)
            b.del_and(control, bit, a)
        else:
            b.x(bit)
            b.init_and(control, bit, a)
            b.x(bit)
            node(a, level + 1, lo, mid)
            b.cx(control, a)
            node(a, level + 1, mid, hi)
            b.del_and(control, bit, a)

    half = 1 << (num_bits - 1)
    if any_nz(0, half):
        b.x(bits[0])
        node(bits[0], 1, 0, half)
        b.x(bits[0])
    if any_nz(half, 2 * half):
        node(bits[0], 1, half, 2 * half)
    return b.finish_circuit()


def build_family(words: np.ndarray, brot: int, J: int):
    A = words.shape[0]
    nb = (A - 1).bit_length()
    return [build_unary(d, brot, nb) for d in batch_deltas(words, J)]
