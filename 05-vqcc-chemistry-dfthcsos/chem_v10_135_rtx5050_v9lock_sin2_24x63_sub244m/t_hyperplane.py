# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #136 Core Algebraic Primitives:
  1) Generalized 0-CCX T-Hyperplane Don't-Care Extension for arbitrary A % M != 0
     (works for A=1,588 rem=4, A=1,714 rem=2, A=1,501 rem=13, A=1,473 rem=1 in 4|7 and 3|8!)
  2) Joint High-Bank & Low-Bit GL(11,2) Bijection Sampler fixing [0..A-1] at 0 CCX
  3) Exact Automatic Invariant-Zero & Planted Pure-High Control Detector (P*x_k = H(h))
"""
from __future__ import annotations

import itertools
import numpy as np

from guard136 import setup_apache_paths

setup_apache_paths()
import algebra as d
from algebra import each, pack
from gl11_shears import apply_affine_vec, gf2_inv, rotate_table, synthesize_affine_ops


def unpack_bits_35(arr: np.ndarray) -> np.ndarray:
    """Return (A, 7*J) uint8 bit matrix in little-endian (word_0 b0..b6, word_1 b0..b6, ...)."""
    a, j = arr.shape
    return np.unpackbits(arr[..., None], axis=-1, bitorder="little")[:, :, :7].reshape(a, 7 * j)


def pack_bits_35(bits: np.ndarray, j: int = 5) -> np.ndarray:
    a = len(bits)
    b = bits.reshape(a, j, 7).astype(np.uint8)
    w = (b * (1 << np.arange(7, dtype=np.uint8))[None, None, :]).sum(axis=-1)
    return w.astype(np.uint8)


def solve_gf2_linear(A_mat: np.ndarray, rhs: np.ndarray) -> np.ndarray | None:
    """Solve A_mat @ s = rhs (mod 2) where A_mat is (n_eq, n_var), rhs is (n_eq,).
    Returns one solution s of shape (n_var,) uint8, or None if inconsistent.
    """
    n_eq, n_var = A_mat.shape
    M = np.hstack([A_mat.astype(np.uint8) & 1, (rhs.astype(np.uint8) & 1)[:, None]])
    piv_cols = []
    r = 0
    for c in range(n_var):
        piv = None
        for i in range(r, n_eq):
            if M[i, c]:
                piv = i
                break
        if piv is None:
            continue
        if piv != r:
            M[[r, piv]] = M[[piv, r]]
        for i in range(n_eq):
            if i != r and M[i, c]:
                M[i] ^= M[r]
        piv_cols.append((r, c))
        r += 1
        if r == n_eq:
            break
    # Check consistency on zero rows
    if np.any(M[r:, n_var]):
        return None
    s = np.zeros(n_var, dtype=np.uint8)
    for row_i, col_i in piv_cols:
        s[col_i] = M[row_i, n_var]
    assert np.array_equal((A_mat @ s) & 1, rhs & 1)
    return s


def solve_gf2_linear_space(A_mat: np.ndarray, rhs: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (particular_s, null_basis) for A_mat @ s = rhs (mod 2), or None if inconsistent."""
    n_eq, n_var = A_mat.shape
    M = np.hstack([A_mat.astype(np.uint8) & 1, (rhs.astype(np.uint8) & 1)[:, None]])
    piv_cols = []
    piv_set = set()
    r = 0
    for c in range(n_var):
        piv = None
        for i in range(r, n_eq):
            if M[i, c]:
                piv = i
                break
        if piv is None:
            continue
        if piv != r:
            M[[r, piv]] = M[[piv, r]]
        for i in range(n_eq):
            if i != r and M[i, c]:
                M[i] ^= M[r]
        piv_cols.append((r, c))
        piv_set.add(c)
        r += 1
        if r == n_eq:
            break
    if np.any(M[r:, n_var]):
        return None
    s0 = np.zeros(n_var, dtype=np.uint8)
    for row_i, col_i in piv_cols:
        s0[col_i] = M[row_i, n_var]
    free_cols = [c for c in range(n_var) if c not in piv_set]
    null_basis = np.zeros((len(free_cols), n_var), dtype=np.uint8)
    for k, fc in enumerate(free_cols):
        null_basis[k, fc] = 1
        for row_i, col_i in piv_cols:
            if M[row_i, fc]:
                null_basis[k, col_i] = 1
    return s0, null_basis


def contract_general(delta: np.ndarray, low_bits: int = 4):
    """Contract delta (A, J) into ANF mixed tensor x[H, M, m], fan, hi, lo, active_masks.

    Does NOT force-fit L into {8, 10, 12, 15} — returns exact sorted active_masks so
    L = 14 (omit {15}) and L = 13 (omit {14, 15}) work seamlessly!
    """
    a, j = delta.shape
    M = 1 << low_bits
    h = (a + M - 1) // M
    bits = unpack_bits_35(delta)
    high = [pack(c) for c in bits[::M].T]
    mixed = bits ^ bits[np.arange(a) % M] ^ bits[(np.arange(a) // M) * M] ^ bits[0]
    idx, fan = d._gf2_col_basis(mixed)
    x = np.zeros((h * M, len(idx)), dtype=np.uint8)
    x[:a] = mixed[:, idx]
    x = x.reshape(h, M, len(fan))
    lo = [sum(int(b) << i for i, b in enumerate(row)) for row in bits[:M]]
    lo[0] = 0
    b0_mask = sum(int(b) << q for q, b in enumerate(bits[0]))
    for i in range(1, M):
        lo[i] ^= b0_mask
    # Mobius transform on low axis
    for b_idx in range(low_bits):
        b = 1 << b_idx
        for i in range(M):
            if i & b:
                x[:, i] ^= x[:, i ^ b]
                lo[i] ^= lo[i ^ b]
    rem = a % M
    if rem:
        x[-1, rem:] = 0
    active = [i for i in range(1, M) if lo[i] or x[:, i].any()]
    return x, fan, high, lo, active


def find_t_hyperplane_extension(
    delta: np.ndarray,
    low_bits: int = 4,
    extra_base_vecs: list[int] | None = None,
    seed: int = 136,
) -> tuple[int, np.ndarray, tuple] | None:
    """Generalized 0-CCX T-Hyperplane Don't-Care Extension!

    When A % M != 0 (rem = A % M in 1..M-1), bank h = H - 1 has M - rem unobservable
    low ANF masks (rem..M-1). We solve for a hyperplane normal T (with T[H-1] = 1,
    T[0..H-2] = S) such that:
      1) Every base wire (1, q_{low_bits}..q_10, plus any extra_base_vecs like planted H(h))
         satisfies v . T == 0  (lies in H_S!)
      2) Every pure-high vector hi[c] satisfies hi[c] . T == 0  (lies in H_S!)
      3) Every observable mixed mask k in 1..rem-1 satisfies x[:, k, i] . T == 0!

    Then setting the free don't-care ANF masks k in rem..M-1 on bank H-1 to:
        x_ext[H-1, k, i] := XOR_{h=1}^{H-2} S_h * x[h, k, i]
    is 100% EQUIVALENT on all legal addresses a in [0..A-1], preserves ALL omitted low
    masks (L=15,14,13,12,10,8), and collapses BOTH the mixed tensor AND pure-high targets
    into the (H-1)-dimensional hyperplane H_S containing the entire base — reducing
    H_eff: H -> H - 1 and high_LB: (H - base_dim) -> (H - 1 - base_dim) at ZERO CCX!!

    Returns (T_mask, x_ext, (x_ext, fan, high, lo, active)) or None if unsolvable.
    """
    a, j = delta.shape
    M = 1 << low_bits
    rem = a % M
    if rem == 0:
        return None
    x, fan, high, lo, active = contract_general(delta, low_bits=low_bits)
    H = len(x)
    m = len(fan)
    hi_bits = 11 - low_bits

    # Base vectors over h in 0..H-1: constant 1, linear high bits, plus extra_base_vecs
    base_vecs = [(1 << H) - 1] + [pack((np.arange(H) >> b) & 1) for b in range(hi_bits)]
    if extra_base_vecs:
        base_vecs.extend(extra_base_vecs)

    # Build linear system A_mat @ S = rhs over S in GF(2)^{H-1} (h = 0..H-2)
    eq_rows = []
    rhs_vals = []

    def add_vec_eq(vec: int):
        row = np.array([(vec >> h) & 1 for h in range(H - 1)], dtype=np.uint8)
        eq_rows.append(row)
        rhs_vals.append((vec >> (H - 1)) & 1)

    for bv in base_vecs:
        add_vec_eq(bv)
    for hv in high:
        if hv:
            add_vec_eq(hv)
    # Observable mixed masks: 1 .. rem - 1
    for k in range(1, rem):
        for col in range(m):
            # Note x[0, k, col] == 0 always
            row = x[: H - 1, k, col].copy()
            eq_rows.append(row)
            rhs_vals.append(int(x[H - 1, k, col]))

    A_mat = np.asarray(eq_rows, dtype=np.uint8)
    rhs = np.asarray(rhs_vals, dtype=np.uint8)
    sol = solve_gf2_linear_space(A_mat, rhs)
    if sol is None:
        return None
    s0, null_basis = sol
    rng = np.random.default_rng(seed)
    if len(null_basis) > 0:
        # Random point in affine solution space (avoids degenerate low-weight T if desired)
        coeff = rng.integers(0, 2, size=len(null_basis), dtype=np.uint8)
        S = (s0 ^ ((coeff @ null_basis) & 1)).astype(np.uint8)
    else:
        S = s0

    # Construct T bitmask (bit H-1 is 1, bits 0..H-2 are S)
    T_mask = (1 << (H - 1)) | sum(int(S[h]) << h for h in range(H - 1))

    # Extend don't-care masks k in rem..M-1 on bank H-1
    x_ext = x.copy()
    for k in range(rem, M):
        # x_ext[H-1, k] = XOR_{h=1}^{H-2} S[h] * x[h, k]
        # Note: if mask k is identically 0 across h=1..H-2 (omitted mask!), x_ext[H-1, k] stays 0!
        x_ext[H - 1, k] = (S[1:] @ x[1 : H - 1, k]) & 1

    # Verify exact hyperplane membership!
    for bv in base_vecs:
        assert (bv & T_mask).bit_count() % 2 == 0
    for hv in high:
        assert (hv & T_mask).bit_count() % 2 == 0
    for k in range(1, M):
        for col in range(m):
            v_col = pack(x_ext[:, k, col])
            assert (v_col & T_mask).bit_count() % 2 == 0
    # Verify exact agreement with legal addresses!
    assert np.array_equal(x_ext[: H - 1], x[: H - 1])
    assert np.array_equal(x_ext[H - 1, :rem], x[H - 1, :rem])
    # Verify no previously omitted mask became nonzero!
    active_ext = [i for i in range(1, M) if lo[i] or x_ext[:, i].any()]
    assert active_ext == active, f"Mask set changed: {active} -> {active_ext}"

    return T_mask, x_ext, (x_ext, fan, high, lo, active)


def solve_exact_terminal_lift(
    delta_t: np.ndarray,
    stages: list[list[tuple]],
    low_bits: int = 4,
    extra_base_vecs: list[int] | None = None,
) -> tuple[int, list[list[tuple]]] | None:
    """Exact Quadratic-Spill Terminal Hyperplane Lift (generalizing D-CHEM-0032 to 4|7 & arbitrary rem!).

    Given `stages` solved on the first H_steer = A // (1 << low_bits) full banks of `delta_t`,
    solves the exact GF(2) quadratic system `d_ct.solve_terminal_hyperplane` for a hyperplane
    normal T on {0..H_steer-1} such that lifting EVERY write pair (u, v) by:
        lift(z) = (z & mask) | (((T & z).bit_count() % 2) << H_steer)
    guarantees:
      1) Exact agreement on ALL A legal addresses (including all `rem = A % M` rows of bank H_steer!),
      2) Every base wire (1, q_{low_bits}..q_10, and any extra_base_vecs) satisfies lift(v) == v,
      3) Every post-write accumulated pure-high vector hi[c] = hi0[c] ^ XOR(lift(u) & lift(v))
         satisfies lift(hi[c]) == hi[c] (ZERO spill escape from the (H-1)-dim hyperplane!!).

    Returns (T_mask, lifted_stages) where T_mask = T | (1 << H_steer), or None if unsolvable.
    """
    import compile_table as ct_mod

    a, j = delta_t.shape
    M = 1 << low_bits
    rem = a % M
    if rem == 0:
        return None
    H_steer = a // M
    H = H_steer + 1
    mask = (1 << H_steer) - 1
    hi_bits = 11 - low_bits

    bits = unpack_bits_35(delta_t)
    D_cols = [pack(bits[:, c]) for c in range(7 * j)]

    # Equations: linear base wires + optional planted pure-high controls + observable mixed rows 1..rem-1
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
    T = ct_mod.solve_terminal_hyperplane(D_cols, equations, stripped, H_steer, low_bits)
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


def sample_joint_gl11_bijection(
    A: int,
    low_bits: int,
    rng: np.random.Generator,
    preserve_l12: bool = False,
    allow_high_perm: bool = True,
) -> tuple[np.ndarray, int]:
    """Sample a 0-CCX GL(11,2) affine bijection on [0..A-1] that permutes BOTH
    high bank indices h AND low bits l (generalizing #131's h'=h bt-shears)!

    For A = 1,588 (H_16 = 100 = 96 + 4, H_8 = 199 = 192 + 7):
      - In 4|7: h in [0..99] has 96..99 = (h6=1, h5=1, h4=h3=h2=0, h1,h0 in 0..3).
        Valid 0-CCX high bijections fixing [0..99]:
          * swap h5 <-> h6 (fixes (1,1)!)
          * any GL(3,2) on (h2, h3, h4) (fixes 000!)
          * any GL(2,2) on (h0, h1) (permutes 0..3!)
          * shear (h2, h3, h4) -> (h0, h1) (zero on 96..99!)
          * shear (h5 ^ h6) -> (h0..h4) (zero on 96..99!)
      - In 3|8: h in [0..198] has 192..198 = (h7=1, h6=1, h5=h4=h3=0, h2..h0 in 0..6):
        Valid 0-CCX high bijections fixing [0..198]:
          * swap h6 <-> h7 (fixes (1,1)!)
          * any GL(3,2) on (h3, h4, h5) (fixes 000!)
          * permute (h0, h1, h2) keeping 7=(1,1,1) fixed (any S_3 permutation of bits 0,1,2!)
          * shear (h3, h4, h5) -> (h0, h1, h2) (zero on 192..198!)
          * shear (h6 ^ h7) -> (h0..h5) (zero on 192..198!)
      - General A: automatically falls back to safe bank-preserving bt-shear + bit swaps!
    """
    sz = 1 << low_bits
    rem = A % sz
    h_last = A // sz
    M = np.eye(11, dtype=np.uint8)
    c_int = 0

    # 1) High-bank bijection fixing [0..h_last] and fixing h_last itself (when rem != 0)!
    if allow_high_perm:
        if A == 1588 and low_bits == 4:
            # High bits are indices 4..10 (h0..h6); h_last = 99 = 0b1100011
            # Fixing h_last = 99 requires mapping 96..99 -> 96..99 and fixing 99 -> 99
            # (or fixing 99 via c_high = 0: swap h5<->h6, GL(3,2) on h2..h4, swap h0<->h1,
            # shear h2..h4 -> h0..h1, shear (h5^h6) -> h0..h4!)
            if rng.integers(0, 2):
                M[[9, 10]] = M[[10, 9]]  # swap h5 <-> h6
            if rng.integers(0, 2):
                M[[4, 5]] = M[[5, 4]]  # swap h0 <-> h1 (fixes 11 -> 11, so 99 -> 99!)
            while True:
                B3 = rng.integers(0, 2, size=(3, 3), dtype=np.uint8)
                if gf2_inv(B3) is not None:
                    break
            M[6:9, 6:9] = B3  # GL(3,2) on h2, h3, h4
            # Shear h2..h4 into h0..h1 (0 on h=96..99!)
            M[4:6, 6:9] ^= rng.integers(0, 2, size=(2, 3), dtype=np.uint8)
            # Shear (h5 ^ h6) into h0..h4 (0 when h5=h6=1, i.e., h=96..99!)
            for dst in range(4, 9):
                if rng.integers(0, 2):
                    M[dst, 9] ^= 1
                    M[dst, 10] ^= 1
        elif A == 1588 and low_bits == 3:
            # High bits are indices 3..10 (h0..h7); h_last = 198 = 0b11000110
            # Fixing 198 = (h7=1, h6=1, h5=h4=h3=0, h2=1, h1=1, h0=0) AND keeping 199=(...111) out of [0..198]!
            if rng.integers(0, 2):
                M[[9, 10]] = M[[10, 9]]  # swap h6 <-> h7
            if rng.integers(0, 2):
                M[[4, 5]] = M[[5, 4]]  # swap h1 <-> h2 (fixes h2=1,h1=1,h0=0 -> 198, and 111 -> 111!)
            while True:
                B3 = rng.integers(0, 2, size=(3, 3), dtype=np.uint8)
                if gf2_inv(B3) is not None:
                    break
            M[6:9, 6:9] = B3  # GL(3,2) on h3, h4, h5
            M[3:6, 6:9] ^= rng.integers(0, 2, size=(3, 3), dtype=np.uint8)
            for dst in range(3, 9):
                if rng.integers(0, 2):
                    M[dst, 9] ^= 1
                    M[dst, 10] ^= 1
        elif A == 1714 and low_bits == 4:
            # H_16 = 108, h_last = 107 = 0b1101011 (104..107: h6=1,h5=1,h4=0,h3=1,h2=0,h1..h0 in 0..3)
            # Wait: 0..107 = [0..63] U [64..95] U [96..103] U [104..107]
            # Swap h0<->h1 fixes 107, and any shear of (h6 ^ h5) or (h5 & ... no linear):
            # Safe linear swaps fixing [0..107] and h_last=107:
            # On h=107=1101011: h6=1, h5=1, h4=0, h3=1, h2=0, h1=1, h0=1.
            # Notice h4=0, h2=0 on [104..107], and any h with h6=1,h5=1,h4=0,h3=1,h2=0 is in [104..107]!
            # Even simpler: swapping h0<->h1 keeps EVERY 4-block [4k..4k+3] intact and fixes 107!
            if rng.integers(0, 2):
                M[[4, 5]] = M[[5, 4]]
            # Also any shear from (h6^h5) into h0, h1 keeps [96..111] fixed!
            for dst in (4, 5):
                if rng.integers(0, 2):
                    M[dst, 9] ^= 1
                    M[dst, 10] ^= 1

    # 2) Low-bit mix + C * h shear fixing h = h_last when rem != 0!
    if preserve_l12 and low_bits == 4:
        # Preserve L12 omitted masks {9, 11, 13}: shear ONLY l0 and l3 by h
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
            while True:
                B = rng.integers(0, 2, size=(low_bits, low_bits), dtype=np.uint8)
                if gf2_inv(B) is not None:
                    break
            M[:low_bits, :low_bits] = B
        else:
            k = (rem & -rem).bit_length() - 1
            if k >= 2:
                while True:
                    Bk = rng.integers(0, 2, size=(k, k), dtype=np.uint8)
                    if gf2_inv(Bk) is not None:
                        break
                M[:k, :k] = Bk
        C = rng.integers(0, 2, size=(low_bits, 11 - low_bits), dtype=np.uint8)
        M[:low_bits, low_bits:] ^= C
        if rem != 0:
            h_vec = np.array([(h_last >> b) & 1 for b in range(11 - low_bits)], dtype=np.uint8)
            c_vec = (C @ h_vec) & 1
            c_int ^= sum(int(c_vec[b]) << b for b in range(low_bits))
        else:
            c_int ^= int(rng.integers(0, sz))

    # Strict verification of bijection on [0..A-1]!
    ap = apply_affine_vec(M, c_int, np.arange(A, dtype=np.int64))
    assert int(ap.max()) == A - 1 and len(np.unique(ap)) == A, (
        f"Joint GL(11,2) bijection failed for A={A}, low_bits={low_bits}: max={ap.max()}"
    )
    return M, c_int


def detect_invariant_controls(
    prev: np.ndarray,
    nxt: np.ndarray,
    low_bits: int = 4,
) -> dict:
    """Detect ALL exact 0-CCX invariant linear parities across transition (prev -> nxt):
      1) invariant_zero_masks: basis of u in GF(2)^{7J} with u.prev == 0 AND u.nxt == 0 on all A rows
         (e.g. the 5 sign bits b6^b5 == 0 for zero-carrier tables, OR up to 10+ on narrower B0!).
      2) planted_high_controls: basis of u in GF(2)^{7J} (outside invariant_zero_masks) with
         u.prev == u.nxt == H(a >> low_bits) identically on all A rows (pure function of bank h!).
         These are #84 planted pure-high controls that inject FREE base wires directly into W.live!
    """
    a, j = prev.shape
    nb = 7 * j
    M_sz = 1 << low_bits
    H = (a + M_sz - 1) // M_sz

    bx = unpack_bits_35(prev)
    by = unpack_bits_35(nxt)
    bd = bx ^ by

    # 1) All invariant parities u: bd @ u == 0 (mod 2)
    inv_basis = d._gf2_nullspace(bd)  # shape (n_inv, nb)
    if len(inv_basis) == 0:
        return dict(
            invariant_zero_masks=[],
            planted_high_masks=[],
            planted_high_vecs=[],
            is_zero_carrier=bool(not np.any((prev ^ (prev >> 1)) & 32) and not np.any((nxt ^ (nxt >> 1)) & 32)),
        )

    # Evaluate each invariant parity on bx (equals by on all A rows!)
    vals = (bx @ inv_basis.T) & 1  # shape (A, n_inv)

    # 1a) Find invariant-ZERO subspace: vals @ c == 0 (mod 2)
    z_coeffs = d._gf2_nullspace(vals)
    zero_basis = (z_coeffs @ inv_basis) & 1 if len(z_coeffs) else np.zeros((0, nb), dtype=np.uint8)
    zero_masks = [sum(int(row[b]) << b for b in range(nb)) for row in zero_basis]

    # 1b) Find pure-HIGH subspace: vals[a] == vals[(a // M_sz) * M_sz] for all a in [0..A-1]
    base_idx = (np.arange(a) // M_sz) * M_sz
    diff_low = vals ^ vals[base_idx]  # (A, n_inv); 0 iff independent of low bits l!
    ph_coeffs = d._gf2_nullspace(diff_low)
    ph_all = (ph_coeffs @ inv_basis) & 1 if len(ph_coeffs) else np.zeros((0, nb), dtype=np.uint8)

    # Reduce ph_all modulo zero_basis so planted_high are strictly nonzero pure-high functions!
    z_span = d._span(zero_masks)
    planted_masks = []
    planted_vecs = []
    # Also keep only controls whose high-bank functions H(h) are linearly independent of {1, h_0..h_{hi-1}}
    hi_bits = 11 - low_bits
    h_span = d._span([(1 << H) - 1] + [pack((np.arange(H) >> b) & 1) for b in range(hi_bits)])
    for row in ph_all:
        mask = sum(int(row[b]) << b for b in range(nb))
        if d._add(z_span, mask) is None:
            # Compute high-bank vector H(h) for h = 0..H-1 (reading row h*M_sz)
            h_vals = (bx[::M_sz] @ row) & 1
            h_vec = pack(h_vals)
            # Only keep if linearly independent of base linear high wires AND previously kept planted controls!
            if d._add(h_span, h_vec) is None:
                planted_masks.append(mask)
                planted_vecs.append(h_vec)

    return dict(
        invariant_zero_masks=zero_masks,
        planted_high_masks=planted_masks,
        planted_high_vecs=planted_vecs,
        is_zero_carrier=bool(not np.any((prev ^ (prev >> 1)) & 32) and not np.any((nxt ^ (nxt >> 1)) & 32)),
    )


def synthesize_word_basis_transform(
    control_masks: list[int],
    n_word_bits: int = 35,
    word_offset: int = 11,
) -> tuple[list[tuple], list[int], np.ndarray]:
    """Synthesize pure-CX transform C on word qubits (word_offset .. word_offset+n_word_bits-1)
    such that designated pivot qubits `pivot_wires` hold the exact linear parities `control_masks`!

    Given linearly independent bitmasks control_masks[0..k-1] over 0..n_word_bits-1:
    Returns (cx_ops, pivot_qubit_ids, M_word) where M_word in GL(n_word_bits, 2) maps
    input word bits w -> M_word @ w, and row `p - word_offset` of M_word equals control_masks[i]!
    Applying C before the core circuit and C^{-1} = reversed(C) after:
      - Exposes all k invariant parities on `pivot_qubit_ids` at 0 CCX!
      - Transforms delta -> delta_t = M_word @ delta (so delta_t has 0 on all pivot_qubit_ids!).
    """
    k = len(control_masks)
    if k == 0:
        return [], [], np.eye(n_word_bits, dtype=np.uint8)

    # First check if masks are standard sign bits (b6^b5 = (1<<5)|(1<<6) per lane) for super-sparse CX!
    # In general, find k distinct pivot columns forming an invertible k x k submatrix!
    R_mat = np.array([[(m >> b) & 1 for b in range(n_word_bits)] for m in control_masks], dtype=np.uint8)
    # Prefer high bit indices (e.g. b6=6,13,20,27,34) as pivots so CX count is minimal
    pref_order = list(range(n_word_bits - 1, -1, -1))
    # Greedy selection of k independent columns of R_mat
    piv_cols = []
    col_basis = {}
    for col in pref_order:
        cv = sum(int(R_mat[r, col]) << r for r in range(k))
        if cv == 0:
            continue
        x = cv
        while x:
            p = x.bit_length() - 1
            if p in col_basis:
                x ^= col_basis[p]
            else:
                col_basis[p] = x
                piv_cols.append(col)
                break
        if len(piv_cols) == k:
            break
    assert len(piv_cols) == k, "control_masks are not linearly independent!"

    M_word = np.eye(n_word_bits, dtype=np.uint8)
    for r, pc in enumerate(piv_cols):
        M_word[pc] = R_mat[r]
    assert gf2_inv(M_word) is not None

    # Synthesize M_word with minimal CX (direct synthesis on word_offset + 0..n_word_bits-1)
    # Note: since non-pivot rows are identity, we only need to synthesize the k x k submatrix on piv_cols
    # and then XOR non-pivot columns into piv_cols!
    A = M_word[np.ix_(piv_cols, piv_cols)].copy()
    rev_ops = []

    def rxor(src_i, dst_i):
        A[dst_i] ^= A[src_i]
        rev_ops.append(("CX", word_offset + piv_cols[src_i], word_offset + piv_cols[dst_i]))

    def rswap(i, j):
        if i == j:
            return
        rxor(i, j)
        rxor(j, i)
        rxor(i, j)

    for col in range(k):
        piv = next(r for r in range(col, k) if A[r, col])
        if piv != col:
            rswap(col, piv)
        for r in range(k):
            if r != col and A[r, col]:
                rxor(col, r)
    ops = list(reversed(rev_ops))
    piv_set = set(piv_cols)
    for r, pc in enumerate(piv_cols):
        for b in range(n_word_bits):
            if b not in piv_set and M_word[pc, b]:
                ops.append(("CX", word_offset + b, word_offset + pc))

    # Fast symbolic verification on all n_word_bits basis vectors
    state = [1 << b for b in range(n_word_bits)]
    for _, src, dst in ops:
        state[dst - word_offset] ^= state[src - word_offset]
    for r, pc in enumerate(piv_cols):
        assert state[pc] == control_masks[r]
    for b in range(n_word_bits):
        if b not in piv_set:
            assert state[b] == (1 << b)

    pivot_qubits = [word_offset + pc for pc in piv_cols]
    return ops, pivot_qubits, M_word
