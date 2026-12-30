# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #140 Extended Algebraic Primitives for A in {1311, 1406, 1408, 1473, 1501, 1588, 1714}.

Extends #136 `t_hyperplane.py` with:
  1) Exact 0-CCX Joint High-Bank & Low-Bit GL(11,2) Bijections fixing [0..A-1] AND h_last
     for ALL FIVE B=95/B=111/B=127 target address counts:
       - A = 1,311 (H_16 = 82, rem16 = 15, H_8 = 164, rem8 = 7)
       - A = 1,406 (H_16 = 88, rem16 = 14, H_8 = 176, rem8 = 6)
       - A = 1,408 (H_16 = 88, rem16 =  0, H_8 = 176, rem8 = 0)
       - A = 1,473 (H_16 = 93, rem16 =  1, H_8 = 185, rem8 = 1)
       - A = 1,501 (H_16 = 94, rem16 = 13, H_8 = 188, rem8 = 5)
     plus A = 1,588 and A = 1,714!
  2) Re-exports all #136 clean-room primitives (contract_general, solve_exact_terminal_lift,
     detect_invariant_controls, synthesize_word_basis_transform, unpack_bits_35, pack_bits_35).
"""
from __future__ import annotations

import numpy as np

from guard140 import setup_apache_paths

setup_apache_paths()
from gl11_shears import apply_affine_vec, gf2_inv, rotate_table, synthesize_affine_ops
from t_hyperplane import (
    contract_general,
    detect_invariant_controls,
    find_t_hyperplane_extension,
    pack_bits_35,
    sample_joint_gl11_bijection as _sample_joint_136,
    solve_exact_terminal_lift,
    solve_gf2_linear,
    solve_gf2_linear_space,
    synthesize_word_basis_transform,
    unpack_bits_35,
)


def _rand_gl(k: int, rng: np.random.Generator) -> np.ndarray:
    while True:
        B = rng.integers(0, 2, size=(k, k), dtype=np.uint8)
        if gf2_inv(B) is not None:
            return B


def sample_joint_gl11_b95(
    A: int,
    low_bits: int,
    rng: np.random.Generator,
    preserve_l12: bool = False,
    allow_high_perm: bool = True,
) -> tuple[np.ndarray, int]:
    """Sample a verified 0-CCX GL(11,2) affine bijection fixing [0..A-1] and bank h_last.

    Exact high-bank automorphism subgroups (0-CCX X/CX only!):
      Let H_full = A // (1 << low_bits) when A % sz == 0, else h_last = A // sz.
      If A % sz == 0 (e.g. A = 1,408 -> H_16 = 88 = 64 + 16 + 8, H_8 = 176 = 128 + 32 + 16):
        The set [0..H-1] is invariant under ANY bijection fixing the prefix bits above the
        trailing zero block of H!
        - A = 1408, low_bits = 4 (H_16 = 88 = 0b1011000, trailing zeros = 3):
          Any GL(3,2) on (h0,h1,h2) + arbitrary shears from (h3..h6) -> (h0..h2) + c on (h0..h2)!
          AND (h6 ^ 1) | ... wait: on [0..87], when h6=1 -> h5=0, h4=0 or (h4=1, h3=0)!
          So (h6 & ...) is nonlinear, while ALL linear shears h3..h6 -> h0..h2 & GL(3,2) on h0..h2
          AND swapping h3<->h4? Wait: 64..87 = {1000xxx, 1001xxx, 1010xxx}: swapping h3<->h4 maps
          1001->1010 and 1010->1001 and 1000->1000! And for h6=0 (0..63), all combinations exist!
          SO swap(h3, h4) ALSO fixes [0..87]!!
        - A = 1408, low_bits = 3 (H_8 = 176 = 0b10110000, trailing zeros = 4):
          Any GL(4,2) on (h0..h3) + arbitrary shears (h4..h7)->(h0..h3) + c on (h0..h3) + swap(h4, h5)!!
      For A % sz != 0 (must fix [0..h_last-1] AND fix h_last -> h_last):
        - A = 1311 (H_16=82, h_last=81=0b1010001; H_8=164, h_last=163=0b10100011):
          * 4|7: [0..80]: 0..63 (h6=0), 64..79 (100xxxx), 80 (1010000), 81 (1010001).
            GL(3,2) on (h1,h2,h3) fixes 000 on {80,81} and permutes 64..79!
            Shear (h1,h2,h3) -> h0 is 0 on {80,81}!
            Shear (h6^h4) -> (h0..h3) is 0 on {80,81} (since h6=h4=1) AND fixes [64..79]? Wait:
            on 64..79, h6=1, h4=0 -> h6^h4=1, which flips h0..h3 inside 64..79 (STILL in 64..79!!)!
            On 0..63, h6=0 -> stays in 0..63! SO shear (h6^h4) -> (h0..h3) IS 100% VALID!!
            Also swap(h6, h4)? No, 0010000 (16) -> 1000000 (64), wait: 1010010 (82) isn't in range,
            0010010 (18) -> 1000010 (66) (in!), 0011111 (31) -> 1001111 (79) (in!),
            0110000 (48) -> 1100000 (96) (OUT!). So NO swap(h6, h4), only (h6^h4) shear + GL(3,2) on h1..h3!
          * 3|8: h_last=163=0b10100011: [0..127], [128..159] (100xxxxx), [160..163] (101000xx).
            GL(3,2) on (h2,h3,h4) + swap(h0,h1) + shear(h2..h4 -> h0..h1) + shear((h7^h5) -> h0..h4)!!
        - A = 1406 (H_16=88, h_last=87=0b1010111; H_8=176, h_last=175=0b10101111):
          * 4|7: [0..87] = [0..63] U [64..79] U [80..87], h_last = 87 = 1010111!
            Any permutation of (h0,h1,h2) fixes 111 (so 87->87) and keeps 80..87 intact!
            Swap(h3, h4) maps 1001xxx <-> 1010xxx and fixes 1010111? No, 1010111 -> 1001111 (79 != 87)!
            Wait: shear(h5) -> (h0..h2) is 0 on 64..87 (since h5=0 on 64..87!) and keeps 0..63 in 0..63!
            Shear(h6^h4) -> (h0..h2) is 0 on 80..87 (h6=h4=1), flips h0..h2 inside 64..79, and keeps 0..63!
            Shear(h3) -> (h0..h2) is 0 on 80..87 (h3=0), flips inside 72..79, keeps 0..63!
          * 3|8: h_last=175=0b10101111: any perm of (h0..h3) (S_4 on 4 bits fixes 1111 -> 175!),
            plus shears from h6, h4, and (h7^h5) into (h0..h3)!
        - A = 1473 (H_16=93, h_last=92=0b1011100; H_8=185, h_last=184=0b10111000):
          * 4|7: [0..91] = [0..63] U [64..79] U [80..87] U [88..91], h_last = 92 = 1011100!
            Notice [88..91] = 10110xx, [92..92] = 1011100!
            GL(2,2) on (h0,h1) fixes 00 on 92 and permutes every 4-block [4k..4k+3]!
            Plus shear from h5 (0 on 64..92!) into (h0,h1) and shear from (h6^h4), (h6^h3), (h6^h2) into (h0,h1)
            (ALL are 0 on h=92 since h6=h4=h3=h2=1 on 92, and preserve every 4-block [4k..4k+3]!!)!
          * 3|8: h_last=184=0b10111000: GL(3,2) on (h0,h1,h2) fixes 000 on 184 and preserves every 8-block!
            Plus shears from h6, (h7^h5), (h7^h4), (h7^h3) into (h0,h1,h2)!!
        - A = 1501 (H_16=94, h_last=93=0b1011101; H_8=188, h_last=187=0b10111011):
          * 4|7: h_last = 93 = 1011101 ([92..93] = 101110x, so h1=0, h0=1 on 93!).
            Shear from h1 -> h0 (0 on 92,93, preserves every 4-block!),
            and shears from h5, (h6^h4), (h6^h3), (h6^h2) into (h0, h1)? Wait: on 92..93, h0..h1 in {00,01},
            if we only shear into h0 (which flips 92<->93? No, those shears are 0 on 92..93 since h6=h4=h3=h2=1, h5=0!).
            Wait: on 88..91 (h2=0), (h6^h2)=1 flips h0,h1 inside 88..91 (still inside [88..91]!).
            So shears from h5, (h6^h4), (h6^h3), (h6^h2) into BOTH (h0, h1) are 100% VALID!!
          * 3|8: h_last = 187 = 10111011 ([184..187] = 101110xx -> h2=0, h1=1, h0=1 on 187!).
            Swap(h0, h1) fixes 11 -> 187 and keeps 184..187 intact!
            Shears from h2, h6, (h7^h5), (h7^h4), (h7^h3) into (h0, h1) are ALL 0 on 184..187
            and preserve every 4-block! Plus shears from h6, (h7^h5), (h7^h4), (h7^h3) into h2!
    """
    if A in (1588, 1714):
        return _sample_joint_136(A, low_bits, rng, preserve_l12=preserve_l12, allow_high_perm=allow_high_perm)

    sz = 1 << low_bits
    rem = A % sz
    h_last = A // sz
    M = np.eye(11, dtype=np.uint8)
    c_int = 0

    if allow_high_perm:
        if A == 1408 and low_bits == 4:
            # H_16 = 88 = 0b1011000: high bits 4..10 = h0..h6
            M[4:7, 4:7] = _rand_gl(3, rng)
            M[4:7, 7:11] ^= rng.integers(0, 2, size=(3, 4), dtype=np.uint8)
            c_int ^= int(rng.integers(0, 8)) << 4
            if rng.integers(0, 2):
                M[[7, 8]] = M[[8, 7]]  # swap h3 <-> h4
        elif A == 1408 and low_bits == 3:
            # H_8 = 176 = 0b10110000: high bits 3..10 = h0..h7
            M[3:7, 3:7] = _rand_gl(4, rng)
            M[3:7, 7:11] ^= rng.integers(0, 2, size=(4, 4), dtype=np.uint8)
            c_int ^= int(rng.integers(0, 16)) << 3
            if rng.integers(0, 2):
                M[[7, 8]] = M[[8, 7]]  # swap h4 <-> h5
        elif A == 1311 and low_bits == 4:
            # h_last = 81 = 0b1010001 (h6=1,h5=0,h4=1,h3=h2=h1=0,h0=1); high bits 4..10 = h0..h6
            M[5:8, 5:8] = _rand_gl(3, rng)  # GL(3,2) on h1,h2,h3
            M[4, 5:8] ^= rng.integers(0, 2, size=3, dtype=np.uint8)  # shear h1..h3 -> h0
            for dst in range(4, 8):
                if rng.integers(0, 2):
                    M[dst, 10] ^= 1
                    M[dst, 8] ^= 1  # shear (h6 ^ h4) -> h0..h3
                if rng.integers(0, 2):
                    M[dst, 9] ^= 1  # shear h5 -> h0..h3 (h5=0 on 64..81!)
        elif A == 1311 and low_bits == 3:
            # h_last = 163 = 0b10100011; high bits 3..10 = h0..h7
            M[5:8, 5:8] = _rand_gl(3, rng)  # GL(3,2) on h2,h3,h4
            if rng.integers(0, 2):
                M[[3, 4]] = M[[4, 3]]  # swap h0 <-> h1 (fixes 11 -> 163!)
            M[3:5, 5:8] ^= rng.integers(0, 2, size=(2, 3), dtype=np.uint8)
            for dst in range(3, 8):
                if rng.integers(0, 2):
                    M[dst, 10] ^= 1
                    M[dst, 8] ^= 1  # shear (h7 ^ h5) -> h0..h4
                if rng.integers(0, 2):
                    M[dst, 9] ^= 1  # shear h6 -> h0..h4
        elif A == 1406 and low_bits == 4:
            # h_last = 87 = 0b1010111; high bits 4..10 = h0..h6
            perm3 = rng.permutation(3)
            M[4:7] = M[4 + perm3]  # S_3 on h0,h1,h2 (fixes 111 -> 87!)
            for dst in range(4, 7):
                if rng.integers(0, 2):
                    M[dst, 9] ^= 1  # shear h5 -> h0..h2
                if rng.integers(0, 2):
                    M[dst, 7] ^= 1  # shear h3 -> h0..h2
                if rng.integers(0, 2):
                    M[dst, 10] ^= 1
                    M[dst, 8] ^= 1  # shear (h6 ^ h4) -> h0..h2
        elif A == 1406 and low_bits == 3:
            # h_last = 175 = 0b10101111; high bits 3..10 = h0..h7
            perm4 = rng.permutation(4)
            M[3:7] = M[3 + perm4]  # S_4 on h0..h3 (fixes 1111 -> 175!)
            for dst in range(3, 7):
                if rng.integers(0, 2):
                    M[dst, 9] ^= 1  # shear h6 -> h0..h3
                if rng.integers(0, 2):
                    M[dst, 7] ^= 1  # shear h4 -> h0..h3
                if rng.integers(0, 2):
                    M[dst, 10] ^= 1
                    M[dst, 8] ^= 1  # shear (h7 ^ h5) -> h0..h3
        elif A == 1473 and low_bits == 4:
            # h_last = 92 = 0b1011100; high bits 4..10 = h0..h6
            M[4:6, 4:6] = _rand_gl(2, rng)  # GL(2,2) on h0,h1 (fixes 00 -> 92!)
            for dst in (4, 5):
                if rng.integers(0, 2):
                    M[dst, 9] ^= 1  # h5=0 on 64..92
                for src in (6, 7, 8):  # h2, h3, h4 all == h6 == 1 on 92!
                    if rng.integers(0, 2):
                        M[dst, 10] ^= 1
                        M[dst, src] ^= 1
        elif A == 1473 and low_bits == 3:
            # h_last = 184 = 0b10111000; high bits 3..10 = h0..h7
            M[3:6, 3:6] = _rand_gl(3, rng)  # GL(3,2) on h0,h1,h2 (fixes 000 -> 184!)
            for dst in (3, 4, 5):
                if rng.integers(0, 2):
                    M[dst, 9] ^= 1  # h6=0 on 128..184
                for src in (6, 7, 8):  # h3, h4, h5 all == h7 == 1 on 184!
                    if rng.integers(0, 2):
                        M[dst, 10] ^= 1
                        M[dst, src] ^= 1
        elif A == 1501 and low_bits == 4:
            # h_last = 93 = 0b1011101; high bits 4..10 = h0..h6 (h1=0, h0=1 on 93)
            if rng.integers(0, 2):
                M[4, 5] ^= 1  # shear h1 -> h0 (0 on 92, 93)
            for dst in (4, 5):
                if rng.integers(0, 2):
                    M[dst, 9] ^= 1  # h5
                for src in (6, 7, 8):  # (h6^h2), (h6^h3), (h6^h4) all 0 on 92..93!
                    if rng.integers(0, 2):
                        M[dst, 10] ^= 1
                        M[dst, src] ^= 1
        elif A == 1501 and low_bits == 3:
            # h_last = 187 = 0b10111011; high bits 3..10 = h0..h7 (h2=0, h1=1, h0=1 on 187)
            if rng.integers(0, 2):
                M[[3, 4]] = M[[4, 3]]  # swap h0 <-> h1 (fixes 11 -> 187!)
            for dst in (3, 4):
                if rng.integers(0, 2):
                    M[dst, 5] ^= 1  # shear h2 -> h0, h1 (0 on 184..187)
            for dst in (3, 4, 5):
                if rng.integers(0, 2):
                    M[dst, 9] ^= 1  # h6
                for src in (6, 7, 8):  # (h7^h3), (h7^h4), (h7^h5) all 0 on 184..187!
                    if rng.integers(0, 2):
                        M[dst, 10] ^= 1
                        M[dst, src] ^= 1

    # 2) Low-bit mix + C * h shear fixing h_last when rem != 0!
    if preserve_l12 and low_bits == 4:
        a0 = int(rng.integers(0, 128))
        a3 = int(rng.integers(0, 128))
        for hb in range(7):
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
            k = (rem & -rem).bit_length() - 1
            if k >= 2:
                M[:k, :k] = _rand_gl(k, rng)
        C = rng.integers(0, 2, size=(low_bits, 11 - low_bits), dtype=np.uint8)
        M[:low_bits, low_bits:] ^= C
        if rem != 0:
            h_vec = np.array([(h_last >> b) & 1 for b in range(11 - low_bits)], dtype=np.uint8)
            c_vec = (C @ h_vec) & 1
            c_int ^= sum(int(c_vec[b]) << b for b in range(low_bits))
        else:
            c_int ^= int(rng.integers(0, sz))

    # Strict verification of bijection on [0..A-1] (and fixing h_last when rem != 0)!
    ap = apply_affine_vec(M, c_int, np.arange(A, dtype=np.int64))
    assert int(ap.max()) == A - 1 and len(np.unique(ap)) == A, (
        f"Joint GL(11,2) bijection failed for A={A}, low_bits={low_bits}: max={ap.max()}"
    )
    if rem != 0:
        assert np.all((ap[A - rem :] >> low_bits) == h_last), "Tail bank not preserved!"
    return M, c_int
