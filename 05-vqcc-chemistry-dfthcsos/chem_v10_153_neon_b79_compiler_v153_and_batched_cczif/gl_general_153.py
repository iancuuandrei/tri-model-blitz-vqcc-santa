# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #153 General ns-Aware Algebraic Primitives for ANY A in [900..1536] (ns in {10, 11}).

Provides:
  - `make_car5_quad_rows(A)` verified rank +5 on BOTH H_16 and H_8 for EVERY A in [900..1536]!
  - `detect_invariant_controls_153(prev, nxt, low_bits)` supporting ns=10 AND ns=11!
  - `sample_joint_gl_153(A, low_bits, rng, preserve_l12=False, allow_high_perm=True)`:
    Exact 0-CCX GL(ns, 2) affine bijection sampler fixing `[0..A-1]` AND `h_last` for ANY A in [513..2048]!
  - `solve_exact_terminal_lift_153(...)`: ns-aware pre-prefix T-hyperplane lift!
  - `basehi_153(H, low_bits, ns)`: ns-aware linear high base wires!
"""
from __future__ import annotations

import numpy as np

from guard153 import setup_apache_paths

setup_apache_paths()
import algebra as d47
import compile_table as d
import window as w
from car5_quad_143 import (
    DEFAULT_QUAD_PAIRS,
    canonicalize_with_car5,
    compute_quad_rank,
    convert_words_to_car5,
    make_car5_quad_lin_rows,
    make_car5_quad_rows,
    make_car5_random_rows,
)
from gl11_shears import apply_affine_vec, gf2_inv, rotate_table, synthesize_affine_ops
from native import pack
from t_hyperplane_140 import (
    contract_general,
    pack_bits_35,
    sample_joint_gl11_b95,
    synthesize_word_basis_transform,
    unpack_bits_35,
)

__all__ = [
    "DEFAULT_QUAD_PAIRS",
    "basehi_153",
    "canonicalize_with_car5",
    "compute_quad_rank",
    "contract_general",
    "convert_words_to_car5",
    "detect_invariant_controls_153",
    "make_car5_quad_lin_rows",
    "make_car5_quad_rows",
    "make_car5_random_rows",
    "pack_bits_35",
    "sample_joint_gl_153",
    "solve_exact_terminal_lift_153",
    "synthesize_word_basis_transform",
    "unpack_bits_35",
]


def basehi_153(H: int, low_bits: int, ns: int) -> dict[int, int]:
    """Return `{128: all_ones, low_bits+i: bit_i_of_h}` for `i in range(ns - low_bits)`."""
    hi_bits = ns - low_bits
    return {128: (1 << H) - 1, **{low_bits + i: w.mon(1 << i, H) for i in range(hi_bits)}}


def _rand_gl(k: int, rng: np.random.Generator) -> np.ndarray:
    while True:
        B = rng.integers(0, 2, size=(k, k), dtype=np.uint8)
        if gf2_inv(B) is not None:
            return B


def detect_invariant_controls_153(
    prev: np.ndarray,
    nxt: np.ndarray,
    low_bits: int = 4,
) -> dict:
    """ns-aware invariant-zero and planted pure-high control detector for ANY A in [513..2048]."""
    a, j = prev.shape
    ns = (a - 1).bit_length()
    nb = 7 * j
    M_sz = 1 << low_bits
    H = (a + M_sz - 1) // M_sz

    bx = unpack_bits_35(prev)
    by = unpack_bits_35(nxt)
    bd = bx ^ by

    inv_basis = d47._gf2_nullspace(bd)
    if len(inv_basis) == 0:
        return dict(
            invariant_zero_masks=[],
            planted_high_masks=[],
            planted_high_vecs=[],
            is_zero_carrier=bool(
                not np.any((prev ^ (prev >> 1)) & 32) and not np.any((nxt ^ (nxt >> 1)) & 32)
            ),
        )

    vals = (bx @ inv_basis.T) & 1
    z_coeffs = d47._gf2_nullspace(vals)
    zero_basis = (z_coeffs @ inv_basis) & 1 if len(z_coeffs) else np.zeros((0, nb), dtype=np.uint8)
    zero_masks = [sum(int(row[b]) << b for b in range(nb)) for row in zero_basis]

    base_idx = (np.arange(a) // M_sz) * M_sz
    diff_low = vals ^ vals[base_idx]
    ph_coeffs = d47._gf2_nullspace(diff_low)
    ph_all = (ph_coeffs @ inv_basis) & 1 if len(ph_coeffs) else np.zeros((0, nb), dtype=np.uint8)

    z_span = d47._span(zero_masks)
    planted_masks = []
    planted_vecs = []
    hi_bits = ns - low_bits
    h_span = d47._span([(1 << H) - 1] + [pack((np.arange(H) >> b) & 1) for b in range(hi_bits)])
    for row in ph_all:
        mask = sum(int(row[b]) << b for b in range(nb))
        if d47._add(z_span, mask) is None:
            h_vals = (bx[::M_sz] @ row) & 1
            h_vec = pack(h_vals)
            if d47._add(h_span, h_vec) is None:
                planted_masks.append(mask)
                planted_vecs.append(h_vec)

    return dict(
        invariant_zero_masks=zero_masks,
        planted_high_masks=planted_masks,
        planted_high_vecs=planted_vecs,
        is_zero_carrier=bool(
            not np.any((prev ^ (prev >> 1)) & 32) and not np.any((nxt ^ (nxt >> 1)) & 32)
        ),
    )


def solve_exact_terminal_lift_153(
    delta_t: np.ndarray,
    stages: list[list[tuple]],
    low_bits: int = 4,
    extra_base_vecs: list[int] | None = None,
) -> tuple[int, list[list[tuple]]] | None:
    """ns-aware exact quadratic-spill terminal hyperplane lift for ANY A % (1<<low_bits) != 0."""
    a, j = delta_t.shape
    ns = (a - 1).bit_length()
    M = 1 << low_bits
    rem = a % M
    if rem == 0:
        return None
    H_steer = a // M
    H = H_steer + 1
    mask = (1 << H_steer) - 1
    hi_bits = ns - low_bits

    bits = unpack_bits_35(delta_t)
    D_cols = [pack(bits[:, c]) for c in range(7 * j)]

    equations = [(1 << H) - 1] + [pack((np.arange(H) >> b) & 1) for b in range(hi_bits)]
    if extra_base_vecs:
        equations.extend(extra_base_vecs)
    for i in range(1, rem):
        row = bits[i::M] ^ bits[::M] ^ bits[i] ^ bits[0]
        for c in range(7 * j):
            v = pack(row[:, c])
            if v:
                equations.append(v)

    stripped = [(s, ma, mb, x_h & mask, y_h & mask) for g in stages for s, ma, mb, x_h, y_h in g]
    T = d.solve_terminal_hyperplane(D_cols, equations, stripped, H_steer, low_bits)
    if T is None:
        return None

    def lift(z: int) -> int:
        return (z & mask) | (((T & z).bit_count() % 2) << H_steer)

    assert all(lift(v) == v for v in equations), "Terminal lift violated base/mixed equation!"
    lifted = [
        [(s, ma, mb, lift(x_h), lift(y_h)) for s, ma, mb, x_h, y_h in g]
        for g in stages
    ]
    T_mask = T | (1 << H_steer)
    return T_mask, lifted


def sample_joint_gl_153(
    A: int,
    low_bits: int,
    rng: np.random.Generator,
    preserve_l12: bool = False,
    allow_high_perm: bool = True,
) -> tuple[np.ndarray, int]:
    """General 0-CCX GL(ns, 2) affine bijection fixing `[0..A-1]` AND `h_last` for ANY A in [513..2048]!

    Automatically discovers exact valid high-bank GL(k,2) / permutation / shear subgroups from the
    binary expansion of `H` (when `rem == 0`) or `h_last = A // (1 << low_bits)` (when `rem != 0`)!
    """
    ns = (A - 1).bit_length()
    if ns == 11 and A in (1311, 1406, 1408, 1473, 1501, 1588, 1714):
        return sample_joint_gl11_b95(A, low_bits, rng, preserve_l12=preserve_l12, allow_high_perm=allow_high_perm)

    sz = 1 << low_bits
    rem = A % sz
    h_last = A // sz
    hi_bits = ns - low_bits
    M = np.eye(ns, dtype=np.uint8)
    c_int = 0

    if allow_high_perm:
        if rem == 0:
            # Set of valid banks is [0..H-1] where H = h_last.
            # Any trailing k zeros of H allow full GL(k,2) on low k high-bits + arbitrary shears
            # from upper high-bits + arbitrary constant shift on those k bits!
            tz = (h_last & -h_last).bit_length() - 1
            if tz >= 1:
                if tz >= 2:
                    M[low_bits : low_bits + tz, low_bits : low_bits + tz] = _rand_gl(tz, rng)
                if tz < hi_bits:
                    M[low_bits : low_bits + tz, low_bits + tz : ns] ^= rng.integers(
                        0, 2, size=(tz, hi_bits - tz), dtype=np.uint8
                    )
                c_int ^= int(rng.integers(0, 1 << tz)) << low_bits
        else:
            # Must fix [0..h_last-1] AND fix h_last -> h_last!
            # Analyze trailing run of identical bits in h_last:
            #   Case 1: trailing k >= 1 zeros in h_last (h_last = prefix << k):
            #     [0..h_last-1] is a union of full 2^k-blocks, and h_last has 0..0 in lowest k bits!
            #     -> ANY GL(k,2) on bits 0..k-1 fixes 0..0 (so h_last -> h_last) AND permutes every 2^k-block!
            #     -> Plus for any upper bit b >= k:
            #        - if bit b of h_last is 0: shear b -> 0..k-1 is 0 on h_last AND stays inside every 2^k-block!
            #        - if bit b of h_last is 1 (and b < msb): shear (msb ^ b) -> 0..k-1 is 0 on h_last AND preserves every 2^k-block!
            #   Case 2: trailing k >= 1 ones in h_last (e.g. h_last = ...0111):
            #     Every 2^k-block up to h_last is FULL (since h_last ends in 2^k - 1!),
            #     so ANY permutation S_k of the lowest k bits fixes 1..1 (h_last -> h_last) and keeps every 2^k-block intact!
            #     And the exact same upper-bit shears vanish on h_last and preserve every 2^k-block!
            msb = h_last.bit_length() - 1
            if (h_last & 1) == 0:
                k = (h_last & -h_last).bit_length() - 1
                if k >= 2:
                    M[low_bits : low_bits + k, low_bits : low_bits + k] = _rand_gl(k, rng)
            else:
                k = ((~h_last) & -((~h_last))).bit_length() - 1
                if k >= 2:
                    perm = rng.permutation(k)
                    M[low_bits : low_bits + k] = M[low_bits + perm]
            if k >= 1:
                for dst in range(low_bits, low_bits + k):
                    for b in range(k, hi_bits):
                        if b == msb:
                            continue
                        if ((h_last >> b) & 1) == 0:
                            if rng.integers(0, 2):
                                M[dst, low_bits + b] ^= 1
                        else:
                            if rng.integers(0, 2):
                                M[dst, low_bits + msb] ^= 1
                                M[dst, low_bits + b] ^= 1

    # 2) Low-bit mix + C * h shear fixing h_last when rem != 0!
    if preserve_l12 and low_bits == 4:
        a0 = int(rng.integers(0, 1 << hi_bits))
        a3 = int(rng.integers(0, 1 << hi_bits))
        for hb in range(hi_bits):
            if (a0 >> hb) & 1:
                M[0, 4 + hb] ^= 1
            if (a3 >> hb) & 1:
                M[3, 4 + hb] ^= 1
        if rem != 0:
            c0 = (a0 & h_last).bit_count() & 1
            c3 = (a3 & h_last).bit_count() & 1
            c_int ^= (c0 << 0) | (c3 << 3)
        else:
            c_int ^= (int(rng.integers(0, 2)) << 0) | (int(rng.integers(0, 2)) << 3)
    else:
        if rem in (0, 1):
            M[:low_bits, :low_bits] = _rand_gl(low_bits, rng)
        else:
            k_lo = (rem & -rem).bit_length() - 1
            if k_lo >= 2:
                M[:k_lo, :k_lo] = _rand_gl(k_lo, rng)
        C = rng.integers(0, 2, size=(low_bits, hi_bits), dtype=np.uint8)
        M[:low_bits, low_bits:] ^= C
        if rem != 0:
            h_vec = np.array([(h_last >> b) & 1 for b in range(hi_bits)], dtype=np.uint8)
            c_vec = (C @ h_vec) & 1
            c_int ^= sum(int(c_vec[b]) << b for b in range(low_bits))
        else:
            c_int ^= int(rng.integers(0, sz))

    ap = apply_affine_vec(M, c_int, np.arange(A, dtype=np.int64))
    assert int(ap.max()) == A - 1 and len(np.unique(ap)) == A, (
        f"General GL({ns},2) bijection failed for A={A}, low_bits={low_bits}: max={ap.max()}"
    )
    if rem != 0:
        assert np.all((ap[A - rem :] >> low_bits) == h_last), f"Tail bank not preserved for A={A}!"
    return M, c_int
