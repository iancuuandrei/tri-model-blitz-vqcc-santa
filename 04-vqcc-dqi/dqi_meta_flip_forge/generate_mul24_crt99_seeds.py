#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Generate & exhaustively verify structurally distinct R=99 seeds for mul24 (24x24x24)
using heterogeneous P^1(GF(4)) Chinese Remainder Theorem:
  5 degree-1 places (GF(4), 3 ANDs each -> 15)
+ 6 degree-2 places (GF(16)/GF(4), 9 ANDs each -> 54)
+ 2 degree-3 places (GF(64)/GF(4), 5*3=15 ANDs each -> 30)
= 99 ANDs (degree sum 5 + 12 + 6 = 23 >= 22+1), 100% verified in #76's exact basis!
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import generate_diverse_seeds as g

OUT_DIR = g.OUT_DIR


# --- Exact GF(4) = F_2[w]/(w^2 + w + 1) arithmetic ---
GF4_MUL = [
    [0, 0, 0, 0],
    [0, 1, 2, 3],
    [0, 2, 3, 1],
    [0, 3, 1, 2],
]
GF4_INV = [0, 1, 3, 2]


def poly4_trim(p: List[int]) -> List[int]:
    p = p[:]
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    return p


def poly4_add(a: List[int], b: List[int]) -> List[int]:
    n = max(len(a), len(b))
    res = [0] * n
    for i in range(len(a)):
        res[i] ^= a[i]
    for i in range(len(b)):
        res[i] ^= b[i]
    return poly4_trim(res)


def poly4_mul(a: List[int], b: List[int]) -> List[int]:
    res = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if not ai:
            continue
        for j, bj in enumerate(b):
            if bj:
                res[i + j] ^= GF4_MUL[ai][bj]
    return poly4_trim(res)


def poly4_divmod(a: List[int], b: List[int]) -> Tuple[List[int], List[int]]:
    a = poly4_trim(a)
    b = poly4_trim(b)
    db = len(b) - 1
    if len(a) - 1 < db:
        return [0], a
    inv_lc = GF4_INV[b[-1]]
    q = [0] * (len(a) - db)
    rem = a[:]
    for i in range(len(a) - 1, db - 1, -1):
        c = rem[i]
        if c:
            fac = GF4_MUL[c][inv_lc]
            q[i - db] = fac
            for j in range(db + 1):
                rem[i - db + j] ^= GF4_MUL[fac][b[j]]
    return poly4_trim(q), poly4_trim(rem)


def poly4_xgcd(a: List[int], b: List[int]) -> Tuple[List[int], List[int], List[int]]:
    old_r, r = poly4_trim(a), poly4_trim(b)
    old_s, s = [1], [0]
    old_t, t = [0], [1]
    while not (len(r) == 1 and r[0] == 0):
        q, rem = poly4_divmod(old_r, r)
        old_r, r = r, rem
        old_s, s = s, poly4_add(old_s, poly4_mul(q, s))
        old_t, t = t, poly4_add(old_t, poly4_mul(q, t))
    inv_lc = GF4_INV[old_r[-1]]
    old_r = [GF4_MUL[c][inv_lc] for c in old_r]
    old_s = [GF4_MUL[c][inv_lc] for c in old_s]
    old_t = [GF4_MUL[c][inv_lc] for c in old_t]
    return old_r, old_s, old_t


def poly4_eval(p: List[int], x: int) -> int:
    acc = 0
    for c in reversed(p):
        acc = GF4_MUL[acc][x] ^ c
    return acc


def all_irred_poly4(deg: int) -> List[List[int]]:
    """Enumerate all monic irreducible polynomials of degree `deg` over GF(4) (deg <= 3)."""
    res = []
    for mask in range(4**deg):
        coeffs = [(mask >> (2 * i)) & 3 for i in range(deg)] + [1]
        if any(poly4_eval(coeffs, x) == 0 for x in range(4)):
            continue
        res.append(coeffs)
    return res


def gf4_3and_scheme() -> List[Tuple[int, int, int]]:
    # GF(4) = F2[w]/(w^2+w+1):
    # (a0+a1 w)(b0+b1 w) = (a0 b0 + a1 b1) + ((a0+a1)(b0+b1) + a0 b0) w
    return [
        (0b01, 0b01, 0b11),
        (0b10, 0b10, 0b01),
        (0b11, 0b11, 0b10),
    ]


def gf4_poly_mul_deg2_3muls(q: List[int]) -> List[Tuple[List[int], List[int], List[int]]]:
    """3-GF(4)-mul bilinear scheme for GF(4)[t]/(q(t)), deg(q)=2: Karatsuba (0, 1, inf)."""
    # A(t)=a0+a1 t, B(t)=b0+b1 t, q(t) = q0 + q1 t + t^2 -> t^2 = q0 + q1 t
    # P0 = a0 b0 -> 1
    # P1 = a1 b1 -> t^2 = q0 + q1 t
    # P2 = (a0+a1)(b0+b1) -> t (so c0 = P0 + q0 P1, c1 = P2 + P0 + (1^q1) P1)
    q0, q1 = q[0], q[1]
    return [
        ([1, 0], [1, 0], [1, 1]),
        ([0, 1], [0, 1], [q0, 1 ^ q1]),
        ([1, 1], [1, 1], [0, 1]),
    ]


def gf4_poly_mul_deg3_5muls(q: List[int]) -> List[Tuple[List[int], List[int], List[int]]]:
    """Exact 5-GF(4)-mul Lagrange scheme for GF(4)[t]/(q(t)), deg(q)=3 using ALL 5 points of P^1(GF(4))!"""
    # Product deg <= 4 -> 5 evaluation points: 0, 1, 2, 3, inf!
    pts = [0, 1, 2, 3]
    # Vandermonde 5x5 over GF(4)
    V = []
    for x in pts:
        row = [1]
        for _ in range(4):
            row.append(GF4_MUL[row[-1]][x])
        V.append(row)
    V.append([0, 0, 0, 0, 1])

    # Invert V over GF(4)
    aug = [V[i][:] + [1 if i == j else 0 for j in range(5)] for i in range(5)]
    for col in range(5):
        piv = next(r for r in range(col, 5) if aug[r][col] != 0)
        aug[col], aug[piv] = aug[piv], aug[col]
        inv_p = GF4_INV[aug[col][col]]
        aug[col] = [GF4_MUL[x][inv_p] for x in aug[col]]
        for r in range(5):
            if r != col and aug[r][col] != 0:
                f = aug[r][col]
                aug[r] = [aug[r][c] ^ GF4_MUL[f][aug[col][c]] for c in range(10)]
    Vinv = [row[5:] for row in aug]

    # Reduction of t^d mod q(t) for d=0..4
    red = [[0, 0, 0] for _ in range(5)]
    for d in range(3):
        red[d][d] = 1
    red[3] = [q[0], q[1], q[2]]
    # t^4 = t*(q0 + q1 t + q2 t^2) = q0 t + q1 t^2 + q2*(q0 + q1 t + q2 t^2)
    red[4] = [
        GF4_MUL[q[2]][q[0]],
        q[0] ^ GF4_MUL[q[2]][q[1]],
        q[1] ^ GF4_MUL[q[2]][q[2]],
    ]

    scheme = []
    for pt_idx in range(5):
        if pt_idx < 4:
            x = pts[pt_idx]
            ev = [1, x, GF4_MUL[x][x]]
        else:
            ev = [0, 0, 1]
        rec = [0, 0, 0]
        for k in range(3):
            acc = 0
            for d in range(5):
                acc ^= GF4_MUL[red[d][k]][Vinv[d][pt_idx]]
            rec[k] = acc
        scheme.append((ev, ev, rec))
    return scheme


def find_gf4_tower_for_mul24(ref_tab24: List[int]) -> Tuple[List[int], List[int], List[int]]:
    """Express ref_mul24 (24-bit field) as GF(4)[t]/(P_12(t)) explicitly."""
    def m24(x: int, y: int) -> int:
        acc = 0
        mx = x
        while mx:
            lx = mx & -mx
            i = lx.bit_length() - 1
            my = y
            while my:
                ly = my & -my
                j = ly.bit_length() - 1
                acc ^= ref_tab24[i * 24 + j]
                my ^= ly
            mx ^= lx
        return acc

    def pow24(a: int, e: int) -> int:
        # find identity first
        res = e_id
        while e:
            if e & 1:
                res = m24(res, a)
            a = m24(a, a)
            e >>= 1
        return res

    # Find multiplicative identity e_id: solve M_1 * e = 1
    cols_1 = [m24(1 << i, 1) for i in range(24)]
    inv_1 = g.gf2_mat_inv(g.gf2_cols_to_rows(cols_1, 24))
    e_id = g.gf2_mat_vec(inv_1, 1)
    assert all(m24(e_id, 1 << j) == (1 << j) for j in range(24))

    # Find w in GF(4) inside GF(2^24): w^2 + w + e_id == 0 -> order 3 -> g^((2^24-1)/3)
    exp3 = ((1 << 24) - 1) // 3
    w4 = 0
    for cand in range(2, 1000):
        z = pow24(cand, exp3)
        if z != e_id and (m24(z, z) ^ z ^ e_id) == 0:
            w4 = z
            break
    assert w4 != 0, "No GF(4) subfield found!"

    # Map GF(4) element c in {0,1,2,3} to GF(2^24)
    gf4_to_24 = [0, e_id, w4, e_id ^ w4]

    # Find theta of degree 12 over GF(4)
    for theta in range(2, 5000):
        cols = []
        p = e_id
        for _ in range(12):
            cols.append(p)
            cols.append(m24(w4, p))
            p = m24(p, theta)
        try:
            inv_rows = g.gf2_mat_inv(g.gf2_cols_to_rows(cols, 24))
        except ValueError:
            continue
        # theta^12 = p -> get GF(4) coords!
        coords = g.gf2_mat_vec(inv_rows, p)
        minpoly = [(coords >> (2 * k)) & 3 for k in range(12)] + [1]
        # Verify!
        chk = 0
        q = e_id
        for k in range(12):
            chk ^= m24(gf4_to_24[minpoly[k]], q)
            q = m24(q, theta)
        assert chk == p
        return cols, g.gf2_mat_transpose(inv_rows, 24), minpoly
    raise RuntimeError("No degree-12 generator found over GF(4)")


def build_mul24_crt99_seed(
    tower_cols: List[int],
    tower_inv_cols: List[int],
    minpoly4: List[int],
    chosen_deg3: List[List[int]],
) -> List[Tuple[int, int, int]]:
    """Build exact 99-AND CRT scheme over P^1(GF(4)): 4 finite deg-1 + inf + 6 deg-2 + 2 deg-3."""
    assert len(chosen_deg3) == 2
    deg1_polys = [[x, 1] for x in range(4)]  # t + x for x in GF(4)
    deg2_polys = all_irred_poly4(2)          # exactly 6 irreducible monic quadratics over GF(4)
    assert len(deg2_polys) == 6

    # Finite moduli: 4 deg-1 + 6 deg-2 + 2 deg-3 -> total degree = 4 + 12 + 6 = 22!
    # Plus infinity (leading coeff t^22) -> covers degree 0..22 = exact 23 coeffs!
    moduli = deg1_polys + deg2_polys + chosen_deg3
    M_all = [1]
    for q in moduli:
        M_all = poly4_mul(M_all, q)
    assert len(M_all) - 1 == 22

    # Precompute CRT reconstruction polynomials E_idx(t) of deg < 22 such that:
    #   E_idx(t) == 1 (mod q_idx) and 0 (mod q_other)
    # Then for any P(t) of deg <= 22 with leading coeff p_22:
    #   P(t) = p_22 * M_all(t) + sum_idx ((P(t) - p_22 M_all(t)) mod q_idx) * E_idx(t) mod M_all(t)
    #        = p_22 * M_all(t) + sum_idx (P(t) mod q_idx) * E_idx(t) mod M_all(t)!
    # (Because M_all(t) == 0 mod q_idx, subtracting p_22*M_all(t) doesn't even change P(t) mod q_idx!!)
    crt_idemp = []
    for q in moduli:
        Mq, rem0 = poly4_divmod(M_all, q)
        assert rem0 == [0]
        g_gcd, s_inv, _ = poly4_xgcd(Mq, q)
        assert g_gcd == [1]
        e_poly = poly4_mul(Mq, s_inv)
        _, e_poly = poly4_divmod(e_poly, M_all)
        crt_idemp.append(e_poly)

    # Reduction of t^d mod minpoly4(t) for d = 0..22 (returns length-12 list over GF(4))
    def reduce_mod_P12(poly: List[int]) -> List[int]:
        _, rem = poly4_divmod(poly, minpoly4)
        return rem + [0] * (12 - len(rem))

    s4 = gf4_3and_scheme()
    terms_tower: List[Tuple[int, int, int]] = []

    def emit_gf4_mul(u_poly_vec: List[int], v_poly_vec: List[int], w_poly_vec: List[int]) -> None:
        """
        Given GF(4) linear forms u_poly_vec[0..11], v_poly_vec[0..11] (mapping 12 GF(4) inputs -> 1 GF(4) scalar)
        and GF(4) output vector w_poly_vec[0..11] (mapping 1 GF(4) product -> 12 GF(4) outputs),
        emit 3 F_2 rank-1 terms in the 24-bit tower basis.
        """
        # u_rows[out_bit in 0..1] = 24-bit mask over tower input bits (2*k + r)
        u_rows = [0, 0]
        v_rows = [0, 0]
        for k in range(12):
            cu = u_poly_vec[k]
            if cu:
                for r in range(2):
                    pr = GF4_MUL[cu][1 << r]
                    if pr & 1:
                        u_rows[0] |= 1 << (2 * k + r)
                    if pr & 2:
                        u_rows[1] |= 1 << (2 * k + r)
            cv = v_poly_vec[k]
            if cv:
                for r in range(2):
                    pr = GF4_MUL[cv][1 << r]
                    if pr & 1:
                        v_rows[0] |= 1 << (2 * k + r)
                    if pr & 2:
                        v_rows[1] |= 1 << (2 * k + r)

        w_cols = [0, 0]
        for ib in range(2):
            out24 = 0
            for k in range(12):
                cw = w_poly_vec[k]
                if cw:
                    pr = GF4_MUL[cw][1 << ib]
                    out24 |= pr << (2 * k)
            w_cols[ib] = out24

        for u2, v2, w2 in s4:
            u24 = (u_rows[0] if (u2 & 1) else 0) ^ (u_rows[1] if (u2 & 2) else 0)
            v24 = (v_rows[0] if (v2 & 1) else 0) ^ (v_rows[1] if (v2 & 2) else 0)
            w24 = (w_cols[0] if (w2 & 1) else 0) ^ (w_cols[1] if (w2 & 2) else 0)
            terms_tower.append((u24, v24, w24))

    # 1. Infinity place: p_22 = a_11 * b_11, contributes M_all(t) mod minpoly4(t)
    u_inf = [0] * 11 + [1]
    w_inf = reduce_mod_P12(M_all)
    emit_gf4_mul(u_inf, u_inf, w_inf)

    # 2. All 12 finite moduli (4 deg-1, 6 deg-2, 2 deg-3)
    for m_idx, q in enumerate(moduli):
        dq = len(q) - 1
        e_poly = crt_idemp[m_idx]

        # Reduction matrix R_in[k][j] = coeff of t^j in (t^k mod q) for k=0..11, j=0..dq-1
        R_in = []
        for k in range(12):
            mon = [0] * k + [1]
            _, rem = poly4_divmod(mon, q)
            rem += [0] * (dq - len(rem))
            R_in.append(rem)

        # Output lifting vectors W_out[j] = reduce_mod_P12((t^j * e_poly) mod M_all) for j=0..dq-1
        W_out = []
        for j in range(dq):
            tj_e = [0] * j + e_poly
            _, tj_e_mod = poly4_divmod(tj_e, M_all)
            W_out.append(reduce_mod_P12(tj_e_mod))

        if dq == 1:
            local_scheme = [([1], [1], [1])]
        elif dq == 2:
            local_scheme = gf4_poly_mul_deg2_3muls(q)
        else:
            local_scheme = gf4_poly_mul_deg3_5muls(q)

        for lu, lv, lw in local_scheme:
            u_vec = [0] * 12
            v_vec = [0] * 12
            for k in range(12):
                su = 0
                sv = 0
                for j in range(dq):
                    su ^= GF4_MUL[lu[j]][R_in[k][j]]
                    sv ^= GF4_MUL[lv[j]][R_in[k][j]]
                u_vec[k] = su
                v_vec[k] = sv
            w_vec = [0] * 12
            for k in range(12):
                sw = 0
                for j in range(dq):
                    sw ^= GF4_MUL[lw[j]][W_out[j][k]]
                w_vec[k] = sw
            emit_gf4_mul(u_vec, v_vec, w_vec)

    assert len(terms_tower) == 99
    # Convert from tower basis to #76 ref_mul24 basis!
    return g.transform_scheme(terms_tower, tower_inv_cols, tower_inv_cols, tower_cols, 24, 24, 24)


def main() -> None:
    nx, ny, nz, s24 = g.load_scheme(g.SRC_DIR / "seed_mul24_99.txt")
    ref24 = g.eval_table(nx, ny, s24)
    tower_cols, tower_inv_cols, minpoly4 = find_gf4_tower_for_mul24(ref24)
    deg3_all = all_irred_poly4(3)
    print(f"[INFO] Found {len(deg3_all)} irreducible monic cubics over GF(4); building 3 distinct CRT R=99 seeds...")

    pairs = [(0, 1), (3, 7), (10, 15)]
    for idx, (a, b) in enumerate(pairs, start=3):
        terms = build_mul24_crt99_seed(tower_cols, tower_inv_cols, minpoly4, [deg3_all[a], deg3_all[b]])
        assert len(terms) == 99 and g.verify_scheme(24, 24, terms, ref24)
        out_path = OUT_DIR / f"mul24_seed{idx}_gf4crt99.txt"
        g.save_scheme(out_path, 24, 24, 24, terms)
        print(f"[OK] Generated & exhaustively verified {out_path.name} (R=99, 5 F4 + 6 F16 + 2 F64 CRT)!")


if __name__ == "__main__":
    main()
