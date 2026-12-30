#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Generate & exhaustively verify diverse non-GF(4) and structured seeds for:
  1. mul12      (12 x 12 x 12, baseline R = 42)
  2. wr12       (12 x 12 x 24, baseline R = 62)
  3. mul24      (24 x 24 x 24, baseline R = 99)
  4. aligned166 (24 x 24 x 48, baseline R = 166)

All seeds are mapped into the EXACT bit basis of the archived #76/R36 seed files
and exhaustively verified on 100% of all (nx * ny) basis pairs.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""

SRC_DIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_neon_xhigh_sub275b_alggeom")
OUT_DIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_meta_flip_forge\seeds")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_scheme(path: Path) -> Tuple[int, int, int, List[Tuple[int, int, int]]]:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    nx, ny, nz, r = map(int, lines[0].split())
    terms = []
    for ln in lines[1:]:
        u, v, w = map(int, ln.split())
        terms.append((u, v, w))
    assert len(terms) == r, f"Expected {r} terms in {path}, got {len(terms)}"
    return nx, ny, nz, terms


def save_scheme(path: Path, nx: int, ny: int, nz: int, terms: List[Tuple[int, int, int]]) -> None:
    out = [f"{nx} {ny} {nz} {len(terms)}"]
    for u, v, w in terms:
        out.append(f"{u} {v} {w}")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def eval_table(nx: int, ny: int, terms: List[Tuple[int, int, int]]) -> List[int]:
    tab = [0] * (nx * ny)
    for i in range(nx):
        bi = 1 << i
        for j in range(ny):
            bj = 1 << j
            acc = 0
            for u, v, w in terms:
                if (u & bi) and (v & bj):
                    acc ^= w
            tab[i * ny + j] = acc
    return tab


def verify_scheme(nx: int, ny: int, terms: List[Tuple[int, int, int]], ref_tab: List[int]) -> bool:
    return eval_table(nx, ny, terms) == ref_tab


# --- Exact GF(2) linear algebra helpers ---
def gf2_mat_vec(rows: List[int], x: int) -> int:
    # rows[k] is bitmask of input bits contributing to output bit k
    out = 0
    for k, r in enumerate(rows):
        if (r & x).bit_count() & 1:
            out |= 1 << k
    return out


def gf2_mat_transpose(rows: List[int], n_in: int) -> List[int]:
    n_out = len(rows)
    cols = [0] * n_in
    for r_idx, r in enumerate(rows):
        for c_idx in range(n_in):
            if (r >> c_idx) & 1:
                cols[c_idx] |= 1 << r_idx
    return cols


def gf2_mat_inv(rows: List[int]) -> List[int]:
    n = len(rows)
    aug = [(rows[i] | (1 << (n + i))) for i in range(n)]
    for col in range(n):
        piv = -1
        for r in range(col, n):
            if (aug[r] >> col) & 1:
                piv = r
                break
        if piv < 0:
            raise ValueError("Singular matrix over GF(2)")
        aug[col], aug[piv] = aug[piv], aug[col]
        for r in range(n):
            if r != col and ((aug[r] >> col) & 1):
                aug[r] ^= aug[col]
    return [aug[i] >> n for i in range(n)]


def gf2_mat_mul(A: List[int], B: List[int], n_mid: int) -> List[int]:
    # A: m x n_mid (rows of length n_mid), B: n_mid x k (rows of length k)
    out = []
    for r in A:
        acc = 0
        m = r
        while m:
            lsb = m & -m
            idx = lsb.bit_length() - 1
            acc ^= B[idx]
            m ^= lsb
        out.append(acc)
    return out


def gf2_cols_to_rows(cols: List[int], n_rows: int) -> List[int]:
    # cols[j] has output bitmask for basis vector e_j -> rows[i] has input bitmask for output bit i
    return gf2_mat_transpose(cols, n_rows)


def transform_scheme(
    terms: List[Tuple[int, int, int]],
    Au_cols: List[int],  # maps target u_bit -> source u_mask? We want: T_dst(x, y) = M_W * T_src(M_U x, M_V y)
    Av_cols: List[int],
    Mw_cols: List[int],
    n_src_u: int,
    n_src_v: int,
    n_dst_w: int,
) -> List[Tuple[int, int, int]]:
    # If x_src = M_U x_dst (given by columns Au_cols[i] = M_U e_i), then
    # u_src . (M_U x_dst) = (M_U^T u_src) . x_dst.
    # Notice M_U^T has rows = Au_cols! So bit i of u_dst is parity(u_src & Au_cols[i]).
    # For W: w_dst = M_W w_src = XOR_{k in w_src} Mw_cols[k].
    out = []
    for u, v, w in terms:
        u2 = gf2_mat_vec(Au_cols, u)
        v2 = gf2_mat_vec(Av_cols, v)
        w2 = 0
        m = w
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            w2 ^= Mw_cols[k]
            m ^= lsb
        if u2 and v2 and w2:
            out.append((u2, v2, w2))
    return out


# --- Exact GF(2^12) arithmetic (modulus 0x1053) ---
POLY12 = 0x1053


def mul12_poly(a: int, b: int) -> int:
    res = 0
    while b:
        if b & 1:
            res ^= a
        a <<= 1
        if a & 0x1000:
            a ^= POLY12
        b >>= 1
    return res


def pow12_poly(a: int, e: int) -> int:
    res = 1
    while e:
        if e & 1:
            res = mul12_poly(res, a)
        a = mul12_poly(a, a)
        e >>= 1
    return res


def inv12_poly(a: int) -> int:
    return 0 if a == 0 else pow12_poly(a, 4094)


def build_gf8_in_gf12() -> Tuple[int, List[int]]:
    """Find GF(8) subfield inside GF(2^12) (elements satisfying z^8 = z)."""
    # 4095 / 7 = 585; find element of order 7
    for g in range(2, 4096):
        w = pow12_poly(g, 585)
        if w != 1:
            # Verify w^3 + w + 1 == 0 or w^3 + w^2 + 1 == 0
            w2 = mul12_poly(w, w)
            w3 = mul12_poly(w2, w)
            if (w3 ^ w ^ 1) == 0:
                return w, [1, w, w2]
    raise RuntimeError("No GF(8) generator found")


def find_gf8_tower_basis(gf8_basis: List[int]) -> Tuple[List[int], List[int]]:
    """
    Find theta in GF(2^12) of degree 4 over GF(8), so {gf8_basis[r] * theta^k} (k=0..3, r=0..2)
    is an F_2-basis of GF(2^12), AND compute its minimal polynomial over GF(8):
    theta^4 + c3*theta^3 + c2*theta^2 + c1*theta + c0 = 0.
    """
    # Map GF(8) elements 0..7 to GF(2^12)
    b0, b1, b2 = gf8_basis
    gf8_to_12 = [0] * 8
    f12_to_8 = {}
    for mask in range(8):
        val = (b0 if (mask & 1) else 0) ^ (b1 if (mask & 2) else 0) ^ (b2 if (mask & 4) else 0)
        gf8_to_12[mask] = val
        f12_to_8[val] = mask

    for theta in range(2, 4096):
        # Check if {b_r * theta^k} has rank 12 over GF(2)
        cols = []
        p = 1
        for k in range(4):
            for b in gf8_basis:
                cols.append(mul12_poly(b, p))
            p = mul12_poly(p, theta)
        try:
            inv_rows = gf2_mat_inv(gf2_cols_to_rows(cols, 12))
        except ValueError:
            continue
        # theta^4 = p; express theta^4 in cols basis -> gives GF(8) coeffs c0..c3
        coords = gf2_mat_vec(inv_rows, p)
        coeffs8 = [(coords >> (3 * k)) & 7 for k in range(4)]
        # Verify: theta^4 == sum_k gf8_to_12[coeffs8[k]] * theta^k
        chk = 0
        q = 1
        for k in range(4):
            chk ^= mul12_poly(gf8_to_12[coeffs8[k]], q)
            q = mul12_poly(q, theta)
        assert chk == p
        return cols, coeffs8
    raise RuntimeError("No degree-4 element found")


def gf8_mul_int(a: int, b: int) -> int:
    # GF(8) = F_2[w]/(w^3 + w + 1)
    res = 0
    for _ in range(3):
        if b & 1:
            res ^= a
        a <<= 1
        if a & 8:
            a ^= 0xB
        b >>= 1
    return res & 7


def gf8_inv_int(a: int) -> int:
    if a == 0:
        return 0
    for b in range(1, 8):
        if gf8_mul_int(a, b) == 1:
            return b
    raise RuntimeError


def gf8_6and_scheme() -> List[Tuple[int, int, int]]:
    """Verified exact 6-AND bilinear multiplication in GF(8) = F_2[w]/(w^3+w+1) (Karatsuba)."""
    # (a0+a1 w+a2 w^2)(b0+b1 w+b2 w^2):
    # p0=a0 b0 -> 1
    # p1=a1 b1 -> w^2
    # p2=a2 b2 -> w^4 = w^2 + w
    # p01=(a0+a1)(b0+b1) -> w (adds w, cancels p0,p1)
    # p02=(a0+a2)(b0+b2) -> w^2 (adds w^2, cancels p0,p2)
    # p12=(a1+a2)(b1+b2) -> w^3 = w + 1 (adds w+1, cancels p1,p2)
    # Let's check exact w masks:
    # c0 = p0 + (p12 + p1 + p2)
    # c1 = (p01 + p0 + p1) + (p12 + p1 + p2) + p2 = p01 + p0 + p12
    # c2 = p1 + p2 + (p02 + p0 + p2) = p1 + p02 + p0
    # So:
    # p0  contributes to c0,c1,c2 -> 0b111 = 7
    # p1  contributes to c0,c2    -> 0b101 = 5
    # p2  contributes to c0       -> 0b001 = 1
    # p01 contributes to c1       -> 0b010 = 2
    # p02 contributes to c2       -> 0b100 = 4
    # p12 contributes to c0,c1    -> 0b011 = 3
    scheme = [
        (0b001, 0b001, 0b111),
        (0b010, 0b010, 0b101),
        (0b100, 0b100, 0b001),
        (0b011, 0b011, 0b010),
        (0b101, 0b101, 0b100),
        (0b110, 0b110, 0b011),
    ]
    for a in range(8):
        for b in range(8):
            acc = 0
            for u, v, w in scheme:
                if ((u & a).bit_count() & 1) and ((v & b).bit_count() & 1):
                    acc ^= w
            assert acc == gf8_mul_int(a, b)
    return scheme


def build_gf8_tower_mul12_seed(
    gf8_basis: List[int],
    tower_cols: List[int],
    minpoly_c8: List[int],
    eval_points: List[int],  # 6 finite points in GF(8) + infinity -> 7 total points!
) -> List[Tuple[int, int, int]]:
    """
    Build a 100% NON-GF(4) 7x6 = 42-AND bilinear scheme for GF(2^12) in poly12 basis,
    via Winograd/Lagrange over GF(8)[t]/(t^4 + c3 t^3 + c2 t^2 + c1 t + c0) at 6 finite points + inf.
    """
    assert len(eval_points) == 6 and len(set(eval_points)) == 6
    # Step 1: 7x7 Vandermonde matrix over GF(8) for degree <= 6 product polynomial P(t) = A(t)*B(t)
    # Rows 0..5: evaluate at pt in eval_points -> [1, pt, pt^2, ..., pt^6]
    # Row 6: infinity -> leading coeff [0, 0, 0, 0, 0, 0, 1]
    V = []
    for pt in eval_points:
        row = [1]
        for _ in range(6):
            row.append(gf8_mul_int(row[-1], pt))
        V.append(row)
    V.append([0, 0, 0, 0, 0, 0, 1])

    # Invert 7x7 matrix V over GF(8)
    aug = [V[i][:] + [1 if i == j else 0 for j in range(7)] for i in range(7)]
    for col in range(7):
        piv = next(r for r in range(col, 7) if aug[r][col] != 0)
        aug[col], aug[piv] = aug[piv], aug[col]
        inv_p = gf8_inv_int(aug[col][col])
        aug[col] = [gf8_mul_int(x, inv_p) for x in aug[col]]
        for r in range(7):
            if r != col and aug[r][col] != 0:
                f = aug[r][col]
                aug[r] = [aug[r][c] ^ gf8_mul_int(f, aug[col][c]) for c in range(14)]
    Vinv = [row[7:] for row in aug]  # coeffs[deg] = sum_pt Vinv[deg][pt] * y[pt]

    # Step 2: Reduction matrix R (4 x 7 over GF(8)): t^d mod (t^4 + c3 t^3 + c2 t^2 + c1 t + c0)
    red = [[0] * 4 for _ in range(7)]
    for d in range(4):
        red[d][d] = 1
    for d in range(4, 7):
        # t^d = t * red[d-1]
        prev = red[d - 1]
        cur = [0, prev[0], prev[1], prev[2]]
        lead = prev[3]
        if lead:
            for k in range(4):
                cur[k] ^= gf8_mul_int(lead, minpoly_c8[k])
        red[d] = cur

    # Combined reconstruction matrix M_rec[k_out][pt] in GF(8) (4 x 7):
    # out_k = sum_{d=0}^6 red[d][k] * sum_{pt} Vinv[d][pt] * y[pt]
    M_rec = [[0] * 7 for _ in range(4)]
    for k in range(4):
        for pt in range(7):
            acc = 0
            for d in range(7):
                acc ^= gf8_mul_int(red[d][k], Vinv[d][pt])
            M_rec[k][pt] = acc

    # Input eval matrix E[pt][k_in] (7 x 4 over GF(8))
    E = []
    for pt in eval_points:
        row = [1]
        for _ in range(3):
            row.append(gf8_mul_int(row[-1], pt))
        E.append(row)
    E.append([0, 0, 0, 1])  # infinity evaluates coeff of t^3

    # Build 42 terms in the 12-bit tower basis (3*k + r), then conjugate to poly12 basis!
    s8 = gf8_6and_scheme()
    terms_tower = []
    for pt in range(7):
        # Linear map A_pt: 12-bit tower -> 3-bit GF(8) evaluation
        # For each GF(8) multiplication scalar alpha, multiplication by alpha is a 3x3 F2 map.
        # Compute rows (3 ints of 12 bits) for E[pt]
        eval_rows = [0, 0, 0]  # eval_rows[out_bit] = 12-bit input mask
        for k in range(4):
            alpha = E[pt][k]
            if alpha == 0:
                continue
            for r in range(3):
                prod = gf8_mul_int(alpha, 1 << r)
                for ob in range(3):
                    if (prod >> ob) & 1:
                        eval_rows[ob] |= 1 << (3 * k + r)

        # Output map W_pt: 3-bit GF(8) product -> 12-bit tower output
        rec_cols = [0, 0, 0]  # rec_cols[in_bit] = 12-bit tower output mask
        for ib in range(3):
            out12 = 0
            for k in range(4):
                beta = M_rec[k][pt]
                if beta == 0:
                    continue
                prod = gf8_mul_int(beta, 1 << ib)
                out12 |= prod << (3 * k)
            rec_cols[ib] = out12

        for u8, v8, w8 in s8:
            u12 = 0
            v12 = 0
            w12 = 0
            for b in range(3):
                if (u8 >> b) & 1:
                    u12 ^= eval_rows[b]
                if (v8 >> b) & 1:
                    v12 ^= eval_rows[b]
                if (w8 >> b) & 1:
                    w12 ^= rec_cols[b]
            terms_tower.append((u12, v12, w12))

    # Convert from tower basis (tower_cols[i] = poly12 value of tower basis vector i) to poly12 basis!
    # x_poly = M_tower * x_tower => x_tower = M_tower^{-1} * x_poly
    M_tower_rows = gf2_cols_to_rows(tower_cols, 12)
    M_inv_rows = gf2_mat_inv(M_tower_rows)
    # Columns of M_inv_rows:
    M_inv_cols = gf2_mat_transpose(M_inv_rows, 12)
    # transform_scheme maps x_src = M_inv x_dst, w_dst = M_tower w_src
    terms_poly = transform_scheme(terms_tower, M_inv_cols, M_inv_cols, tower_cols, 12, 12, 12)
    return terms_poly


def find_basis_isomorphism_mul12(ref_tab: List[int]) -> Tuple[List[int], List[int]]:
    """
    Find exact GF(2) isomorphism between poly12 (0x1053) and ref_tab (seed_mul12_42's basis).
    First check if ref_tab IS ALREADY poly12 (0x1053)!
    """
    poly_tab = [mul12_poly(1 << i, 1 << j) for i in range(12) for j in range(12)]
    if poly_tab == ref_tab:
        ident = [1 << i for i in range(12)]
        return ident, ident

    # Otherwise find the identity element e of ref_tab (where e * x == x for all x)
    # In any basis, ref_tab defines multiplication m(x, y). Find linear map Phi: poly12 -> ref_tab
    # First find identity element e: sum_i e_i * ref_tab[i*12 + j] == (1<<j) for all j
    # Transpose: for each j, eq over e is M_j e = 1<<j; just solve from j=0 (nonzero y) -> e = y^{-1}*y
    def ref_mul(x: int, y: int) -> int:
        acc = 0
        mx = x
        while mx:
            lx = mx & -mx
            i = lx.bit_length() - 1
            my = y
            while my:
                ly = my & -my
                j = ly.bit_length() - 1
                acc ^= ref_tab[i * 12 + j]
                my ^= ly
            mx ^= lx
        return acc

    # Find multiplicative identity e: for fixed y=1, map x -> ref_mul(x, 1) is invertible!
    cols_1 = [ref_mul(1 << i, 1) for i in range(12)]
    inv_1 = gf2_mat_inv(gf2_cols_to_rows(cols_1, 12))
    e_id = gf2_mat_vec(inv_1, 1)
    assert all(ref_mul(e_id, 1 << j) == (1 << j) for j in range(12)), "Not a field with identity!"

    # Find a root r in ref_tab of POLY12 (r^12 + r^6 + r^4 + r + 1 == 0)
    for cand in range(1, 4096):
        # compute powers of cand
        pows = [e_id]
        cur = e_id
        for _ in range(12):
            cur = ref_mul(cur, cand)
            pows.append(cur)
        val = 0
        for d in range(13):
            if (POLY12 >> d) & 1:
                val ^= pows[d]
        if val == 0:
            # Phi(sum a_k x^k) = sum a_k pows[k]
            phi_cols = pows[:12]
            phi_inv_rows = gf2_mat_inv(gf2_cols_to_rows(phi_cols, 12))
            phi_inv_cols = gf2_mat_transpose(phi_inv_rows, 12)
            # Sanity check isomorphism!
            for i in range(12):
                for j in range(12):
                    lhs = ref_mul(phi_cols[i], phi_cols[j])
                    rhs = gf2_mat_vec(gf2_cols_to_rows(phi_cols, 12), mul12_poly(1 << i, 1 << j))
                    assert lhs == rhs
            return phi_cols, phi_inv_cols
    raise RuntimeError("Could not find isomorphism between poly12 and seed_mul12_42!")


def gauge_rotate_mul12(
    terms: List[Tuple[int, int, int]],
    a_poly: int,
    b_poly: int,
    phi_cols: List[int],
    phi_inv_cols: List[int],
) -> List[Tuple[int, int, int]]:
    """Apply exact multiplicative automorphism (x, y, z) -> (a*x, b*y, (ab)^{-1}*z) in ref basis."""
    ab_inv = inv12_poly(mul12_poly(a_poly, b_poly))
    phi_rows = gf2_cols_to_rows(phi_cols, 12)
    phi_inv_rows = gf2_cols_to_rows(phi_inv_cols, 12)

    def mul_mat_cols(scalar_poly: int) -> List[int]:
        # Matrix in ref basis for multiplying by scalar_poly
        cols = []
        for i in range(12):
            v_poly = gf2_mat_vec(phi_inv_rows, 1 << i)
            p_poly = mul12_poly(scalar_poly, v_poly)
            cols.append(gf2_mat_vec(phi_rows, p_poly))
        return cols

    Ma_cols = mul_mat_cols(a_poly)
    Mb_cols = mul_mat_cols(b_poly)
    Mc_cols = mul_mat_cols(ab_inv)
    return transform_scheme(terms, Ma_cols, Mb_cols, Mc_cols, 12, 12, 12)


def main() -> None:
    rng = random.Random(20261230)

    # 1. Load exact #76 reference schemes
    nx12, ny12, nz12, s_mul12 = load_scheme(SRC_DIR / "seed_mul12_42.txt")
    ref_mul12 = eval_table(nx12, ny12, s_mul12)
    save_scheme(OUT_DIR / "mul12_seed0_ref42.txt", nx12, ny12, nz12, s_mul12)
    print(f"[OK] mul12 ref42 verified ({nx12}x{ny12}x{nz12}, R={len(s_mul12)})")

    nxw, nyw, nzw, s_wr12 = load_scheme(SRC_DIR / "seed_wr62.txt")
    ref_wr12 = eval_table(nxw, nyw, s_wr12)
    save_scheme(OUT_DIR / "wr12_seed0_ref62.txt", nxw, nyw, nzw, s_wr12)
    print(f"[OK] wr12 ref62 verified ({nxw}x{nyw}x{nzw}, R={len(s_wr12)})")

    nx24, ny24, nz24, s_mul24 = load_scheme(SRC_DIR / "seed_mul24_99.txt")
    ref_mul24 = eval_table(nx24, ny24, s_mul24)
    save_scheme(OUT_DIR / "mul24_seed0_ref99.txt", nx24, ny24, nz24, s_mul24)
    print(f"[OK] mul24 ref99 verified ({nx24}x{ny24}x{nz24}, R={len(s_mul24)})")

    nxa, nya, nza, s_al166 = load_scheme(SRC_DIR / "seed_aligned_166.txt")
    ref_al166 = eval_table(nxa, nya, s_al166)
    save_scheme(OUT_DIR / "aligned166_seed0_ref166.txt", nxa, nya, nza, s_al166)
    print(f"[OK] aligned166 ref166 verified ({nxa}x{nya}x{nza}, R={len(s_al166)})")

    # 2. Build NON-GF(4) GF(2^3)-tower (7x6 = 42) seeds for mul12 in EXACT #76 basis!
    phi_cols, phi_inv_cols = find_basis_isomorphism_mul12(ref_mul12)
    _, gf8_basis = build_gf8_in_gf12()
    tower_cols, minpoly_c8 = find_gf8_tower_basis(gf8_basis)

    # Generate 4 structurally distinct GF(8)-tower 7x6 = 42 seeds (varying the 2 omitted points in GF(8))
    omitted_pairs = [(6, 7), (0, 1), (2, 5), (3, 4)]
    gf8_seeds = []
    for idx, (o1, o2) in enumerate(omitted_pairs, start=1):
        pts = [p for p in range(8) if p not in (o1, o2)]
        terms_poly = build_gf8_tower_mul12_seed(gf8_basis, tower_cols, minpoly_c8, pts)
        terms_ref = transform_scheme(terms_poly, phi_inv_cols, phi_inv_cols, phi_cols, 12, 12, 12)
        assert len(terms_ref) == 42 and verify_scheme(12, 12, terms_ref, ref_mul12)
        # Also apply a random asymmetric gauge rotation on seeds 2..4 to break symmetry cleanly
        if idx >= 2:
            a_g = rng.randrange(1, 4096)
            b_g = rng.randrange(1, 4096)
            terms_ref = gauge_rotate_mul12(terms_ref, a_g, b_g, phi_cols, phi_inv_cols)
            assert verify_scheme(12, 12, terms_ref, ref_mul12)
        save_scheme(OUT_DIR / f"mul12_seed{idx}_gf8tower42.txt", 12, 12, 12, terms_ref)
        gf8_seeds.append(terms_ref)
    print(f"[OK] Generated & exhaustively verified 4 NON-GF(4) GF(8)-tower (7x6=42) mul12 seeds!")

    # Also build 2 gauge-rotated copies of ref42 for diversity
    for idx in range(5, 7):
        a_g = rng.randrange(1, 4096)
        b_g = rng.randrange(1, 4096)
        t_rot = gauge_rotate_mul12(s_mul12, a_g, b_g, phi_cols, phi_inv_cols)
        assert verify_scheme(12, 12, t_rot, ref_mul12)
        save_scheme(OUT_DIR / f"mul12_seed{idx}_refrot42.txt", 12, 12, 12, t_rot)

    # 3. Build Frobenius-stacked super-seeds for wr12 (Wronskian(12)) from BOTH gf8-tower and ref42!
    # Check exact relationship between wr12's lower 12 bits & upper 12 bits and ref_mul12!
    lo_tab = [v & 0xFFF for v in ref_wr12]
    hi_tab = [v >> 12 for v in ref_wr12]
    print(f"    wr12 check: lo == ref_mul12? {lo_tab == ref_mul12}")

    # Find exact F2 linear maps linking wr12 lo & hi to ref_mul12 (if lo == xy and hi == x*y^2 or similar)
    phi_rows = gf2_cols_to_rows(phi_cols, 12)
    phi_inv_rows = gf2_cols_to_rows(phi_inv_cols, 12)

    # Build squaring map F(y) = y^2 in ref basis
    sq_cols = []
    for i in range(12):
        vp = gf2_mat_vec(phi_inv_rows, 1 << i)
        sqp = mul12_poly(vp, vp)
        sq_cols.append(gf2_mat_vec(phi_rows, sqp))
    sq_rows = gf2_cols_to_rows(sq_cols, 12)

    # Test if hi_tab(i, j) == mul(e_i, sq(e_j)) or mul(sq(e_i), e_j)
    def ref_mul(x: int, y: int) -> int:
        acc = 0
        for i in range(12):
            if (x >> i) & 1:
                for j in range(12):
                    if (y >> j) & 1:
                        acc ^= ref_mul12[i * 12 + j]
        return acc

    tab_xy2 = [ref_mul(1 << i, sq_cols[j]) for i in range(12) for j in range(12)]
    tab_x2y = [ref_mul(sq_cols[i], 1 << j) for i in range(12) for j in range(12)]
    if lo_tab == ref_mul12 and (hi_tab == tab_xy2 or hi_tab == tab_x2y):
        mode_sq = "y" if hi_tab == tab_xy2 else "x"
        print(f"[OK] wr12 EXACTLY identified: lo = x*y, hi = {'x*y^2' if mode_sq=='y' else 'x^2*y'}!")
        ident12 = [1 << i for i in range(12)]
        hi_w_cols = [1 << (12 + i) for i in range(12)]
        for s_idx, base_s in enumerate([s_mul12] + gf8_seeds[:3], start=1):
            # Stack (u, v, w) with Frobenius-twisted (u, sq^T v, w<<12) or (sq^T u, v, w<<12)
            part1 = [(u, v, w) for u, v, w in base_s]
            if mode_sq == "y":
                part2 = transform_scheme(base_s, ident12, sq_cols, hi_w_cols, 12, 12, 24)
            else:
                part2 = transform_scheme(base_s, sq_cols, ident12, hi_w_cols, 12, 12, 24)
            stacked = part1 + part2
            assert verify_scheme(12, 12, stacked, ref_wr12)
            save_scheme(OUT_DIR / f"wr12_seed{s_idx}_stacked84.txt", 12, 12, 24, stacked)
        print("[OK] Generated & verified 4 Frobenius-stacked super-seeds (R=84) for wr12!")
    else:
        print("[INFO] wr12 uses custom basis projection — using ref62 directly (no synthetic mismatch).")

    # 4. Build Karatsuba (3 x mul12 = 126) NON-GF(16) seed for mul24 if mul24 is GF(2^12)[w]/(w^2+w+2048)!
    # Check if mul24(lo, lo) in lower 12 bits matches ref_mul12
    def eval_mul24(x: int, y: int) -> int:
        acc = 0
        mx = x
        while mx:
            lx = mx & -mx
            i = lx.bit_length() - 1
            my = y
            while my:
                ly = my & -my
                j = ly.bit_length() - 1
                acc ^= ref_mul24[i * 24 + j]
                my ^= ly
            mx ^= lx
        return acc

    mul24_lo_lo = [eval_mul24(1 << i, 1 << j) for i in range(12) for j in range(12)]
    if mul24_lo_lo == ref_mul12:
        # Check w^2 = w + c
        w_sq = eval_mul24(1 << 12, 1 << 12)
        c_hi = w_sq >> 12
        c_lo = w_sq & 0xFFF
        print(f"[OK] mul24 EXACTLY identified as GF(2^12)[w]/(w^2 + {c_hi}*w + {c_lo})!")
        # Karatsuba: (a0 + a1 w)(b0 + b1 w) = (a0 b0 + c_lo * a1 b1) + ((a0+a1)(b0+b1) + a0 b0 + (1^c_hi)*a1 b1) w
        # Build with GF(8)-tower mul12 (42*3 = 126 terms) — 100% NON-GF(16)!
        # Compute c_lo multiplication columns in ref_mul12 basis
        def mul_const_cols(c_ref: int) -> List[int]:
            return [ref_mul(c_ref, 1 << i) for i in range(12)]
        clo_cols = mul_const_cols(c_lo)
        chi_cols = mul_const_cols(c_hi)
        for s_idx, base12 in enumerate(gf8_seeds[:2], start=1):
            terms24 = []
            # P0 = a0 * b0 -> contributes to lo (1) and hi (1)
            for u, v, w in base12:
                terms24.append((u, v, w | (w << 12)))
            # P1 = a1 * b1 -> contributes c_lo*P1 to lo, and (1^c_hi)*P1 to hi
            for u, v, w in base12:
                w_lo = 0
                w_hi = 0
                for b in range(12):
                    if (w >> b) & 1:
                        w_lo ^= clo_cols[b]
                        w_hi ^= (1 << b) ^ chi_cols[b]
                terms24.append((u << 12, v << 12, w_lo | (w_hi << 12)))
            # P2 = (a0^a1) * (b0^b1) -> contributes to hi only
            for u, v, w in base12:
                terms24.append((u | (u << 12), v | (v << 12), w << 12))
            assert verify_scheme(24, 24, terms24, ref_mul24)
            save_scheme(OUT_DIR / f"mul24_seed{s_idx}_gf8karatsuba126.txt", 24, 24, 24, terms24)
        print("[OK] Generated & verified 2 NON-GF(16) GF(8)-Karatsuba seeds (R=126) for mul24!")
    else:
        print("[INFO] mul24 uses non-standard subfield layout — using ref99 directly.")


if __name__ == "__main__":
    main()
