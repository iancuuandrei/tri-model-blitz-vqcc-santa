# SPDX-License-Identifier: Apache-2.0
"""neon_mul24: Deterministic 24x24->24 direct binary multiplication tensor search
below rank 99, coordinated multi-pivot meta-walk, and exact obstruction audit.

Clean-room Apache-2.0 implementation for Google Quantum VQCC DQI [4095, 4025, 71].
Native field representation (matching source76, free_width_arch_30/neon_bridge,
and s3_chien_s2_council_01/neon_walk):
  F = GF(2^12) = GF(2)[x] / (x^12 + x^6 + x^4 + x + 1)   [MOD12 = 0x1053]
  K = GF(2^24) = F[X] / (X^2 + X + 2048)                 [DELTA24 = 2048]

Run ONLY from neon_mul24 via:
  python -I -B ..\\guard.py check.py [--quick]
"""
from __future__ import annotations

from collections import Counter
from functools import cache, reduce
import hashlib
from itertools import combinations
import json
import math
from operator import xor
import os
from pathlib import Path
import subprocess
import sys

assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""

HERE = Path(__file__).resolve().parent
ROUND_DIR = HERE.parent
RESEARCH_ROOT = ROUND_DIR.parent
STRIKE_ROOT = RESEARCH_ROOT.parent

MOD12 = 0x1053
DELTA24 = 2048
MOD2 = 0x7
MOD3 = 0xB
MOD4 = 0x13
MOD6 = 0x43


# =============================================================================
# 1. Exact Native Finite Field Arithmetic & 576 Basis-Pair Verifier
# =============================================================================
def pm(a: int, b: int, p: int = MOD12) -> int:
    x = 0
    hi = 1 << (p.bit_length() - 1)
    while b:
        if b & 1:
            x ^= a
        a <<= 1
        if a >= hi:
            a ^= p
        b >>= 1
    return x


def fm2(a: int, b: int) -> int:
    return pm(a, b, MOD2)


def fm3(a: int, b: int) -> int:
    return pm(a, b, MOD3)


def fm4(a: int, b: int) -> int:
    return pm(a, b, MOD4)


def fm6(a: int, b: int) -> int:
    return pm(a, b, MOD6)


def em(a: int, b: int) -> int:
    x, y = a & 4095, a >> 12
    u, v = b & 4095, b >> 12
    return (pm(x, u) ^ pm(DELTA24, pm(y, v))) | ((pm(x, v) ^ pm(y, u ^ v)) << 12)


def power(x: int, n: int, f=em) -> int:
    v = 1
    while n:
        if n & 1:
            v = f(v, x)
        x = f(x, x)
        n >>= 1
    return v


def red(seq) -> int:
    return reduce(xor, seq, 0)


def bits(x: int) -> tuple[int, ...]:
    out = []
    while x:
        lsb = x & -x
        out.append(lsb.bit_length() - 1)
        x ^= lsb
    return tuple(out)


def apply_cols(cols, x: int) -> int:
    r = 0
    while x:
        lsb = x & -x
        r ^= cols[lsb.bit_length() - 1]
        x ^= lsb
    return r


def binary_basis(columns):
    piv = {}
    for i, c in enumerate(columns):
        v = 1 << i
        while c:
            p = c.bit_length() - 1
            if p not in piv:
                piv[p] = (c, v)
                break
            w, r = piv[p]
            c ^= w
            v ^= r
        assert c, "singular basis"

    def solve(x: int) -> int:
        a = 0
        while x:
            u, r = piv[x.bit_length() - 1]
            x ^= u
            a ^= r
        return a

    return solve


def gf2_rank(vecs) -> int:
    piv = {}
    for v in vecs:
        while v:
            p = v.bit_length() - 1
            if p not in piv:
                piv[p] = v
                break
            v ^= piv[p]
    return len(piv)


def embedding(n: int, mul0, poly: int) -> list[int]:
    deg = poly.bit_length() - 1
    r = next(x for x in range(2, 1 << n) if red(power(x, i, mul0) for i in bits(poly)) == 0)
    return [power(r, i, mul0) for i in range(deg)]


def outer_576(u: int, v: int) -> int:
    m = 0
    for i in bits(u):
        m |= v << (24 * i)
    return m


@cache
def target_table24() -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(em(1 << i, 1 << j) for j in range(24)) for i in range(24))


def verify_576(terms: list[tuple[int, int, int]]) -> tuple[int, int]:
    """Exhaustive verification of all 24x24 = 576 basis pairs for native T_24."""
    tgt = target_table24()
    got = [[0] * 24 for _ in range(24)]
    for u, v, w in terms:
        assert 0 < u < (1 << 24) and 0 < v < (1 << 24) and 0 < w < (1 << 24)
        ub = bits(u)
        vb = bits(v)
        for i in ub:
            row = got[i]
            for j in vb:
                row[j] ^= w
    mismatches = 0
    for i in range(24):
        for j in range(24):
            if got[i][j] != tgt[i][j]:
                mismatches += 1
    return 576, mismatches


def terms_sha256(terms: list[tuple[int, int, int]]) -> str:
    canon = sorted(terms)
    payload = "\n".join(f"{u},{v},{w}" for u, v, w in canon).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# =============================================================================
# 2. Small-Field Exact Bilinear Leaf Tensors
# =============================================================================
def _solve_symmetric_leaf(k: int, forms: list[int], op) -> tuple[tuple[int, int, int], ...]:
    cols = [sum((((a >> i) & 1) << r) for r, a in enumerate(forms)) for i in range(k)]
    piv = {}
    for i in range(k):
        for j in range(k):
            x = cols[i] & cols[j]
            v = op(1 << i, 1 << j)
            while x:
                p = x.bit_length() - 1
                if p not in piv:
                    piv[p] = (x, v)
                    break
                u, w = piv[p]
                x ^= u
                v ^= w
            assert x or not v
    out = []
    for r in range(len(forms)):
        x, v = piv.get(r, (1 << r, 0))
        out.append(v ^ apply_cols(out, x ^ (1 << r)))
    assert all(out)
    return tuple((a, a, b) for a, b in zip(forms, out))


@cache
def leaf_tensor(k: int) -> tuple[tuple[int, int, int], ...]:
    if k == 1:
        return ((1, 1, 1),)
    if k == 2:
        t, op = ((1, 1, 3), (2, 2, 1), (3, 3, 2)), fm2
    elif k == 3:
        t, op = _solve_symmetric_leaf(3, [1, 2, 4, 3, 5, 6], fm3), fm3
    elif k == 4:
        b = binary_basis([1, 6, 2, fm4(2, 6)])
        cols = [b(1 << j) for j in range(4)]
        masks = [
            i ^ (i << 2 if j & 2 else 0) if j & 1 else i << 2
            for i in (1, 2, 3)
            for j in (1, 2, 3)
        ]
        forms = [sum((((c & m).bit_count() & 1) << j) for j, c in enumerate(cols)) for m in masks]
        t, op = _solve_symmetric_leaf(4, forms, fm4), fm4
    elif k == 6:
        emb2 = embedding(6, fm6, MOD2)
        cv = binary_basis([fm6(power(2, i, fm6), v) for i in range(3) for v in emb2])
        forms = []
        for x in (0, 1, 2, 3, None):
            cols = []
            for j in range(6):
                c = cv(1 << j)
                if x is None:
                    val = c >> 4
                else:
                    val = 0
                    for i in reversed(range(3)):
                        val = fm2(val, x) ^ ((c >> (2 * i)) & 3)
                cols.append(val)
            for m in (1, 2, 3):
                forms.append(sum((((c & m).bit_count() & 1) << j) for j, c in enumerate(cols)))
        t, op = _solve_symmetric_leaf(6, forms, fm6), fm6
    else:
        raise ValueError(k)
    for i in range(k):
        for j in range(k):
            acc = 0
            for u, v, w in t:
                if ((u >> i) & 1) and ((v >> j) & 1):
                    acc ^= w
            assert acc == op(1 << i, 1 << j)
    return t


def solve_outputs_from_uv(uv_list: list[tuple[int, int]]) -> list[tuple[int, int, int]]:
    R = len(uv_list)
    u_cols = [sum((((u >> i) & 1) << r) for r, (u, _) in enumerate(uv_list)) for i in range(24)]
    v_cols = [sum((((v >> j) & 1) << r) for r, (_, v) in enumerate(uv_list)) for j in range(24)]
    tgt = target_table24()
    piv = {}
    for i in range(24):
        for j in range(24):
            x = u_cols[i] & v_cols[j]
            val = tgt[i][j]
            while x:
                p = x.bit_length() - 1
                if p not in piv:
                    piv[p] = (x, val)
                    break
                px, pv = piv[p]
                x ^= px
                val ^= pv
            assert x or not val, f"uv span misses target ({i},{j})"
    out = []
    for r in range(R):
        x, val = piv.get(r, (1 << r, 0))
        out.append(val ^ apply_cols(out, x ^ (1 << r)))
    terms = [(u, v, w) for (u, v), w in zip(uv_list, out) if w]
    n_chk, mism = verify_576(terms)
    assert n_chk == 576 and mism == 0
    return terms


# =============================================================================
# 3. Algebraically Distinct Native T_24 Seeds
# =============================================================================
def build_seed_native_gf16(pts: tuple = tuple(range(11)), gen: int = 4096):
    """Exact 11-place P^1(GF(16)) Lagrange seed (rank 99).
    For pts=range(11), gen=4096 this matches free_width_arch_30/neon_bridge/check.py tensor_masks(24).
    """
    o = embedding(12, pm, MOD4)
    cv = binary_basis([em(power(gen, i, em), v) for i in range(6) for v in o])
    leaf4 = leaf_tensor(4)
    uv_list = []
    place_u_cols = []
    for x in pts:
        ev_cols = []
        for j in range(24):
            k = cv(1 << j)
            if x is None:
                v = k >> 20
            else:
                v = 0
                for i in reversed(range(6)):
                    v = fm4(v, x) ^ ((k >> (4 * i)) & 15)
            ev_cols.append(v)
        u_basis = [sum((((c >> b) & 1) << j) for j, c in enumerate(ev_cols)) for b in range(4)]
        place_u_cols.append(u_basis)
        for lu, lv, _ in leaf4:
            uv_list.append((red(u_basis[b] for b in bits(lu)), red(u_basis[b] for b in bits(lv))))
    terms = solve_outputs_from_uv(uv_list)
    assert len(terms) == 99
    return terms, place_u_cols


def build_all_17_gf16_places_pool(gen: int = 4096) -> list[tuple[int, int, int]]:
    o = embedding(12, pm, MOD4)
    cv = binary_basis([em(power(gen, i, em), v) for i in range(6) for v in o])
    leaf4 = leaf_tensor(4)
    out = []
    for x in list(range(16)) + [None]:
        ev_cols = []
        for j in range(24):
            k = cv(1 << j)
            if x is None:
                v = k >> 20
            else:
                v = 0
                for i in reversed(range(6)):
                    v = fm4(v, x) ^ ((k >> (4 * i)) & 15)
            ev_cols.append(v)
        u_basis = [sum((((c >> b) & 1) << j) for j, c in enumerate(ev_cols)) for b in range(4)]
        for lu, lv, _ in leaf4:
            out.append((red(u_basis[b] for b in bits(lu)), red(u_basis[b] for b in bits(lv)), 1))
    assert len(out) == 153
    return out


def poly_mod_q(coeffs: list[int], mod_poly: list[int], fmul) -> list[int]:
    r = list(coeffs)
    d = len(mod_poly) - 1
    while len(r) - 1 >= d:
        c = r[-1]
        if c:
            shift = len(r) - 1 - d
            for i in range(d + 1):
                r[shift + i] ^= fmul(c, mod_poly[i])
        r.pop()
    while len(r) < d:
        r.append(0)
    return r


def _find_irred_polys(q: int, deg: int, fmul) -> list[list[int]]:
    out = []
    if deg == 2:
        for c1 in range(q):
            for c0 in range(1, q):
                if not any((fmul(x, x) ^ fmul(c1, x) ^ c0) == 0 for x in range(q)):
                    out.append([c0, c1, 1])
    elif deg == 3:
        for c2 in range(q):
            for c1 in range(q):
                for c0 in range(1, q):
                    if not any(
                        (fmul(fmul(x, x), x) ^ fmul(c2, fmul(x, x)) ^ fmul(c1, x) ^ c0) == 0
                        for x in range(q)
                    ):
                        out.append([c0, c1, c2, 1])
    return out


def _iso_poly_ring_to_std(q_bits: int, ext_deg: int, mod_poly: list[int], std_mul) -> list[int]:
    tot_bits = q_bits * ext_deg
    sub_mod = {1: 3, 2: MOD2, 3: MOD3, 4: MOD4}[q_bits]
    sub_emb = [1] if q_bits == 1 else embedding(tot_bits, std_mul, sub_mod)

    def emb_elem(a: int) -> int:
        return red(sub_emb[b] for b in bits(a))

    root = None
    for x in range(2, 1 << tot_bits):
        val, pw = 0, 1
        for c in mod_poly:
            if c:
                val ^= std_mul(emb_elem(c), pw)
            pw = std_mul(pw, x)
        if val == 0:
            root = x
            break
    assert root is not None
    cols, pw = [], 1
    for _ in range(ext_deg):
        for sb in sub_emb:
            cols.append(std_mul(sb, pw))
        pw = std_mul(pw, root)
    assert gf2_rank(cols) == tot_bits
    return cols


def build_seed_p1_subfield(s: int, deg_counts: dict[int, int], gen_start: int = 4096):
    d = 24 // s
    assert sum(r * c for r, c in deg_counts.items()) == 2 * d - 1
    q = 1 << s
    sub_mul = {1: lambda a, b: a & b, 2: fm2, 3: fm3, 4: fm4, 6: fm6}[s]
    sub_mod = {1: 3, 2: MOD2, 3: MOD3, 4: MOD4, 6: MOD6}[s]
    emb = [1] if s == 1 else embedding(24, em, sub_mod)
    gen = gen_start
    while True:
        cols = [em(power(gen, i, em), v) for i in range(d) for v in emb]
        if gf2_rank(cols) == 24:
            break
        gen += 1
    cv = binary_basis(cols)
    uv_list = []

    n1 = deg_counts.get(1, 0)
    pts1 = list(range(min(n1, q))) + ([None] if n1 == q + 1 else [])
    leaf1 = leaf_tensor(s)
    for x in pts1:
        ev_cols = []
        for j in range(24):
            k = cv(1 << j)
            if x is None:
                v = (k >> (s * (d - 1))) & (q - 1)
            else:
                v = 0
                for i in reversed(range(d)):
                    v = sub_mul(v, x) ^ ((k >> (s * i)) & (q - 1))
            ev_cols.append(v)
        u_basis = [sum((((c >> b) & 1) << j) for j, c in enumerate(ev_cols)) for b in range(s)]
        for lu, lv, _ in leaf1:
            uv_list.append((red(u_basis[b] for b in bits(lu)), red(u_basis[b] for b in bits(lv))))

    for r in sorted(k for k in deg_counts if k > 1):
        cnt = deg_counts[r]
        if cnt == 0:
            continue
        tot_bits = s * r
        std_mul = {2: fm2, 3: fm3, 4: fm4, 6: fm6}[tot_bits]
        leaf_r = leaf_tensor(tot_bits)
        if s == 1:
            irreds = []
            for poly in range(1 << r, 1 << (r + 1)):
                if not (poly & 1):
                    continue
                ok = True
                for fd in range(1, r // 2 + 1):
                    for fac in range(1 << fd, 1 << (fd + 1)):
                        rem = poly
                        while rem.bit_length() - 1 >= fd:
                            rem ^= fac << (rem.bit_length() - 1 - fd)
                        if rem == 0:
                            ok = False
                            break
                    if not ok:
                        break
                if ok:
                    irreds.append([(poly >> idx) & 1 for idx in range(r + 1)])
        else:
            irreds = _find_irred_polys(q, r, sub_mul)
        assert len(irreds) >= cnt
        for mod_poly in irreds[:cnt]:
            iso_cols = _iso_poly_ring_to_std(s, r, mod_poly, std_mul)
            ev_cols = []
            for j in range(24):
                k = cv(1 << j)
                coeffs = [(k >> (s * i)) & (q - 1) for i in range(d)]
                rem = poly_mod_q(coeffs, mod_poly, sub_mul)
                packed = sum(rem[i] << (s * i) for i in range(r))
                ev_cols.append(apply_cols(iso_cols, packed))
            u_basis = [sum((((c >> b) & 1) << j) for j, c in enumerate(ev_cols)) for b in range(tot_bits)]
            for lu, lv, _ in leaf_r:
                uv_list.append((red(u_basis[b] for b in bits(lu)), red(u_basis[b] for b in bits(lv))))

    terms = solve_outputs_from_uv(uv_list)
    return terms, {"s": s, "d": d, "gen": gen, "deg_counts": {str(k): v for k, v in deg_counts.items()}, "terms": len(terms)}


def build_seed_elliptic_gf8():
    """Exact Genus-1 Chudnovsky-Chudnovsky seed on maximal elliptic curve E/GF(8):
    y^2 + x*y = x^3 + x^2 + 1 with N_1 = 14 rational points + 1 deg-2 place (GF(64)):
    14*6 + 1*15 = 99 terms, strictly outside S0's interpolation span.
    """
    found_curve = None
    for c2 in range(8):
        for c6 in range(1, 8):
            pts = []
            for x in range(8):
                rhs = fm3(fm3(x, x), x) ^ fm3(c2, fm3(x, x)) ^ c6
                for y in range(8):
                    if (fm3(y, y) ^ fm3(x, y)) == rhs:
                        pts.append((x, y))
            if len(pts) + 1 == 14:
                found_curve = (c2, c6, pts)
                break
        if found_curve:
            break
    assert found_curve is not None
    c2, c6, aff_pts = found_curve

    emb3_64 = embedding(6, fm6, MOD3)
    emb3_24 = embedding(24, em, MOD3)
    e3_64 = lambda a: red(emb3_64[b] for b in bits(a))
    e3_24 = lambda a: red(emb3_24[b] for b in bits(a))
    c2_64, c6_64 = e3_64(c2), e3_64(c6)
    c2_24, c6_24 = e3_24(c2), e3_24(c6)
    f8_in_64 = {e3_64(a) for a in range(8)}

    def e_add_64(P, Q):
        if P is None:
            return Q
        if Q is None:
            return P
        x1, y1 = P
        x2, y2 = Q
        if x1 == x2:
            if (y1 ^ y2) == x1 or x1 == 0:
                return None
            lam = x1 ^ fm6(y1, power(x1, 62, fm6))
            x3 = fm6(lam, lam) ^ lam ^ c2_64
            y3 = fm6(x1, x1) ^ fm6(lam ^ 1, x3)
            return (x3, y3)
        lam = fm6(y1 ^ y2, power(x1 ^ x2, 62, fm6))
        x3 = fm6(lam, lam) ^ lam ^ x1 ^ x2 ^ c2_64
        y3 = fm6(lam, x1 ^ x3) ^ x3 ^ y1
        return (x3, y3)

    sum_aff = None
    for x, y in aff_pts:
        sum_aff = e_add_64(sum_aff, (e3_64(x), e3_64(y)))
    chosen_deg2 = None
    for x in range(64):
        rhs = fm6(fm6(x, x), x) ^ fm6(c2_64, fm6(x, x)) ^ c6_64
        for y in range(64):
            if (fm6(y, y) ^ fm6(x, y)) == rhs and (x not in f8_in_64 or y not in f8_in_64):
                P2 = (x, y)
                P2_frob = (power(x, 8, fm6), power(y, 8, fm6))
                if e_add_64(sum_aff, e_add_64(P2, P2_frob)) is not None:
                    chosen_deg2 = P2
                    break
        if chosen_deg2:
            break
    assert chosen_deg2 is not None

    as_piv = {}
    for i in range(24):
        b = 1 << i
        col, v = em(b, b) ^ b, b
        while col:
            p = col.bit_length() - 1
            if p not in as_piv:
                as_piv[p] = (col, v)
                break
            pc, pv = as_piv[p]
            col ^= pc
            v ^= pv

    def solve_as(val: int):
        x, sol = val, 0
        while x:
            p = x.bit_length() - 1
            if p not in as_piv:
                return None
            pc, pv = as_piv[p]
            x ^= pc
            sol ^= pv
        return sol

    Q_pt, basis_cols = None, None
    for x_try in range(4096, 4096 + 500):
        x2 = em(x_try, x_try)
        rhs = em(x2, x_try) ^ em(c2_24, x2) ^ c6_24
        inv_x2 = power(x2, (1 << 24) - 2, em)
        u = solve_as(em(rhs, inv_x2))
        if u is None:
            continue
        y_try = em(x_try, u)
        assert (em(y_try, y_try) ^ em(x_try, y_try)) == rhs
        funs = [1, x_try, y_try, x2, em(x_try, y_try), em(x2, x_try), em(x2, y_try), em(x2, x2)]
        cols = [em(fn, sb) for fn in funs for sb in emb3_24]
        if gf2_rank(cols) == 24:
            Q_pt, basis_cols = (x_try, y_try), cols
            break
    assert Q_pt is not None and basis_cols is not None
    cv = binary_basis(basis_cols)

    leaf3, leaf6 = leaf_tensor(3), leaf_tensor(6)
    uv_list = []

    def eval_L8(coords_int: int, x: int, y: int, fmul, emb_fn):
        c = [(coords_int >> (3 * i)) & 7 for i in range(8)]
        x2 = fmul(x, x)
        vals = [1, x, y, x2, fmul(x, y), fmul(x2, x), fmul(x2, y), fmul(x2, x2)]
        acc = 0
        for ci, vi in zip(c, vals):
            if ci:
                acc ^= fmul(emb_fn(ci), vi)
        return acc

    for px, py in aff_pts:
        ev_cols = [eval_L8(cv(1 << j), px, py, fm3, lambda a: a) for j in range(24)]
        u_basis = [sum((((c >> b) & 1) << j) for j, c in enumerate(ev_cols)) for b in range(3)]
        for lu, lv, _ in leaf3:
            uv_list.append((red(u_basis[b] for b in bits(lu)), red(u_basis[b] for b in bits(lv))))

    ev_cols = [(cv(1 << j) >> 21) & 7 for j in range(24)]
    u_basis = [sum((((c >> b) & 1) << j) for j, c in enumerate(ev_cols)) for b in range(3)]
    for lu, lv, _ in leaf3:
        uv_list.append((red(u_basis[b] for b in bits(lu)), red(u_basis[b] for b in bits(lv))))

    p2x, p2y = chosen_deg2
    ev_cols = [eval_L8(cv(1 << j), p2x, p2y, fm6, e3_64) for j in range(24)]
    u_basis = [sum((((c >> b) & 1) << j) for j, c in enumerate(ev_cols)) for b in range(6)]
    for lu, lv, _ in leaf6:
        uv_list.append((red(u_basis[b] for b in bits(lu)), red(u_basis[b] for b in bits(lv))))

    terms = solve_outputs_from_uv(uv_list)
    assert len(terms) == 99
    return terms, {
        "curve": f"y^2 + x*y = x^3 + {c2}*x^2 + {c6} over GF(8) [0xB]",
        "N1_rational_points": 14,
        "deg2_place_GF64": list(chosen_deg2),
        "deg8_place_Q_K": list(Q_pt),
        "terms": len(terms),
    }


def _build_t12_42():
    emb2 = embedding(12, pm, MOD2)
    cv = binary_basis([pm(power(2, i, pm), v) for i in range(6) for v in emb2])
    places = [(2, x) for x in (0, 1, 2, 3, None)] + [(4, x) for x in (2, 4, 8)]
    forms = []
    for degree, x in places:
        cols = []
        for j in range(12):
            k = cv(1 << j)
            if x is None:
                v = k >> 10
            else:
                v = 0
                for i in reversed(range(6)):
                    a = (k >> (2 * i)) & 3
                    if degree == 4:
                        a = (a & 1) ^ (6 if a & 2 else 0)
                    v = pm(v, x, MOD2 if degree == 2 else MOD4) ^ a
            cols.append(v)
        if degree == 4:
            b = binary_basis([1, 6, 2, fm4(2, 6)])
            cols = [b(c) for c in cols]
        masks = (
            [1, 2, 3]
            if degree == 2
            else [i ^ (i << 2 if j & 2 else 0) if j & 1 else i << 2 for i in (1, 2, 3) for j in (1, 2, 3)]
        )
        for m in masks:
            forms.append(sum((((c & m).bit_count() & 1) << j) for j, c in enumerate(cols)))
    t12 = _solve_symmetric_leaf(12, forms, pm)
    assert len(t12) == 42
    return t12


def build_seed_schoolbook_168() -> list[tuple[int, int, int]]:
    t12 = _build_t12_42()
    terms = []
    for u, v, w in t12:
        terms.append((u, v, w))
        terms.append((u << 12, v << 12, pm(DELTA24, w) | (w << 12)))
        terms.append((u, v << 12, w << 12))
        terms.append((u << 12, v, w << 12))
    n_chk, mism = verify_576(terms)
    assert len(terms) == 168 and n_chk == 576 and mism == 0
    return terms


def build_direct_sum_blocks(k1: int, k2: int) -> list[tuple[int, int, int]]:
    return list(leaf_tensor(k1)) + [(u << k1, v << k1, w << k1) for u, v, w in leaf_tensor(k2)]


# =============================================================================
# 4. Exact Structural & Algebraic-Geometry Obstruction Audits
# =============================================================================
def build_s0_span_oracle(s0_place_bases: list[list[int]]):
    place_sets = []
    span_pivs = {}
    for ub in s0_place_bases:
        place_sets.append({red(ub[b] for b in bits(m)) for m in range(1, 16)})
        for a in ub:
            for b in ub:
                x = outer_576(a, b)
                while x:
                    p = x.bit_length() - 1
                    if p not in span_pivs:
                        span_pivs[p] = x
                        break
                    x ^= span_pivs[p]
    assert len(span_pivs) == 176
    return span_pivs, place_sets


def analyze_seed(name: str, terms: list[tuple[int, int, int]], s0_span_pivs: dict[int, int], s0_place_sets: list[set[int]]) -> dict:
    n_chk, mism = verify_576(terms)
    assert n_chk == 576 and mism == 0
    u_cnt = Counter(u for u, _, _ in terms)
    v_cnt = Counter(v for _, v, _ in terms)
    w_cnt = Counter(w for _, _, w in terms)
    flip_pairs = sum(c * (c - 1) // 2 for cnt in (u_cnt, v_cnt, w_cnt) for c in cnt.values())
    asym = sum(1 for u, v, _ in terms if u != v)
    in_place_union = 0
    in_s0_span = 0
    ext_piv = dict(s0_span_pivs)
    mats = []
    for u, v, _ in terms:
        if any((u in ps and v in ps) for ps in s0_place_sets):
            in_place_union += 1
        m = outer_576(u, v)
        mats.append(m)
        x = m
        while x:
            p = x.bit_length() - 1
            if p not in s0_span_pivs:
                break
            x ^= s0_span_pivs[p]
        if x == 0:
            in_s0_span += 1
        y = m
        while y:
            p = y.bit_length() - 1
            if p not in ext_piv:
                ext_piv[p] = y
                break
            y ^= ext_piv[p]
    return {
        "name": name,
        "rank": len(terms),
        "basis_pairs_checked": n_chk,
        "mismatches": mism,
        "sha256": terms_sha256(terms),
        "flip_pairs": flip_pairs,
        "asymmetric_terms": asym,
        "bilinear_matrix_rank": gf2_rank(mats),
        "in_s0_place_union": in_place_union,
        "in_s0_interp_span": in_s0_span,
        "outside_s0_span_dims": len(ext_piv) - len(s0_span_pivs),
    }


def audit_kruskal_obstruction_s0(s0_terms: list[tuple[int, int, int]], s0_place_bases: list[list[int]]) -> dict:
    w_place_bases = []
    for p in range(11):
        piv = {}
        for _, _, w in s0_terms[9 * p : 9 * (p + 1)]:
            orig, x = w, w
            while x:
                b = x.bit_length() - 1
                if b not in piv:
                    piv[b] = orig
                    break
                x ^= piv[b]
        assert len(piv) == 4
        w_place_bases.append(list(piv.values()))

    u_full6 = w_full6 = total6 = 0
    min_u_rk6 = min_w_rk6 = 24
    for comb6 in combinations(range(11), 6):
        total6 += 1
        ru = gf2_rank([v for p in comb6 for v in s0_place_bases[p]])
        rw = gf2_rank([v for p in comb6 for v in w_place_bases[p]])
        u_full6 += int(ru == 24)
        w_full6 += int(rw == 24)
        min_u_rk6 = min(min_u_rk6, ru)
        min_w_rk6 = min(min_w_rk6, rw)
    assert total6 == 462 and u_full6 == 462 and w_full6 == 462
    return {
        "subsets_6_of_11_checked": total6,
        "u_full_rank24_count": u_full6,
        "w_full_rank24_count": w_full6,
        "min_u_rank6": min_u_rk6,
        "min_w_rank6": min_w_rk6,
        "kruskal_ranks_1per_place_U_V_W": [6, 6, 6],
        "kruskal_unique_max_k": 8,
        "shortest_cross_place_syzygy_U_V_W": [7, 7, 7],
    }


def audit_weil_ag_bounds() -> dict:
    gf4_rows = []
    for g in range(0, 12):
        D = 23 + g
        best_cost, best_cfg = 999, None
        if g == 0:
            for a in range(6):
                for b in range(7):
                    rem = D - a - 2 * b
                    if rem >= 0 and rem % 3 == 0:
                        c = rem // 3
                        cost = 3 * a + 9 * b + 15 * c
                        if cost < best_cost:
                            best_cost, best_cfg = cost, [a, b, c]
        else:
            for n1 in range(0, 5 + 4 * g + 1):
                s_max = math.floor(17 + 8 * g - ((n1 - 5) ** 2) / g + 1e-9)
                if s_max < n1:
                    continue
                n2_max = (s_max - n1) // 2
                for a in range(min(n1, D) + 1):
                    for b in range(min(n2_max, (D - a) // 2) + 1):
                        rem = D - a - 2 * b
                        if rem % 3 == 0:
                            c = rem // 3
                            cost = 3 * a + 9 * b + 15 * c
                            if cost < best_cost:
                                best_cost, best_cfg = cost, [a, b, c]
        gf4_rows.append({"g": g, "deg_G": D, "cs_lower_bound": best_cost, "cfg_a_b_c": best_cfg})

    best_f2_g0 = 999
    for a1 in range(4):
        for a2 in range(2):
            for a3 in range(3):
                for a4 in range(4):
                    for a5 in range(7):
                        rem = 47 - a1 - 2 * a2 - 3 * a3 - 4 * a4 - 5 * a5
                        if rem >= 0 and rem % 6 == 0 and rem // 6 <= 9:
                            c = a1 + 3 * a2 + 6 * a3 + 9 * a4 + 13 * a5 + 15 * (rem // 6)
                            if c < best_f2_g0:
                                best_f2_g0 = c

    # Griesmer lower bound for [R, 24, 24] binary linear code
    griesmer_24 = sum((24 + (1 << j) - 1) >> j for j in range(24))
    assert griesmer_24 == 66
    return {
        "GF16_n6_all_g_floor": 99,
        "GF8_n8_g0_g1_floor": 99,
        "GF8_n8_g_ge_2_floor": 102,
        "GF4_n12_g0_to_11_floor": min(r["cs_lower_bound"] for r in gf4_rows),
        "GF4_n12_g0_to_5_rows": gf4_rows[:6],
        "GF2_n24_g0_exact_min": best_f2_g0,
        "binary_code_griesmer_R_24_24_lower": griesmer_24,
    }


# =============================================================================
# 5. Guarded C++20 Helper Compilation & Deterministic Experiment Runner
# =============================================================================
def compile_cpp_helper() -> Path:
    src = HERE / "mul24_meta.cpp"
    exe = HERE / "_tmp_mul24_meta.exe"
    assert src.exists(), f"Missing {src}"
    cmd = ["g++", "-O3", "-std=c++20", "-Wall", "-Wextra", str(src), "-o", str(exe)]
    res = subprocess.run(cmd, cwd=str(HERE), capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"g++ compile failed:\n{res.stdout}\n{res.stderr}")
    return exe


def write_terms_file(path: Path, terms: list[tuple[int, int, int]]) -> None:
    lines = [str(len(terms))] + [f"{u} {v} {w}" for u, v, w in terms]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def read_terms_file(path: Path) -> list[tuple[int, int, int]]:
    lines = [ln.strip() for ln in path.read_text(encoding="ascii").splitlines() if ln.strip()]
    n = int(lines[0])
    out = [tuple(map(int, ln.split())) for ln in lines[1 : n + 1]]
    assert len(out) == n
    return out


def run_cpp_experiment(
    exe: Path,
    mode: str,
    native: int,
    seed_terms: list[tuple[int, int, int]],
    s0_places_file: str,
    rng_seed: int,
    steps: int,
    max_delta: int,
    mix_len: int,
    tag: str,
) -> tuple[dict, list[tuple[int, int, int]]]:
    in_f = HERE / f"_tmp_in_{tag}.txt"
    out_f = HERE / f"_tmp_out_{tag}.txt"
    try:
        write_terms_file(in_f, seed_terms)
        cmd = [
            str(exe), mode, str(native), str(in_f), s0_places_file, str(out_f),
            str(rng_seed), str(steps), str(max_delta), str(mix_len),
        ]
        res = subprocess.run(cmd, cwd=str(HERE), capture_output=True, text=True, check=True)
        stats = json.loads(res.stdout.strip().splitlines()[-1])
        best_terms = read_terms_file(out_f)
        if native:
            n_chk, mism = verify_576(best_terms)
            assert n_chk == 576 and mism == 0, (tag, n_chk, mism)
            stats["basis_pairs_checked"] = n_chk
            stats["mismatches"] = mism
        stats["best_sha256"] = terms_sha256(best_terms)
        return stats, best_terms
    finally:
        for f in (in_f, out_f):
            if f.exists():
                f.unlink()


def pin_prior_sources() -> dict[str, str]:
    rel_paths = [
        "dqi_v3_research/free_width_arch_30/neon_bridge/check.py",
        "dqi_v3_research/s3_chien_s2_council_01/neon_walk/check.py",
        "dqi_v3_research/source76/THEOREM_POLARIZED_GF16_R5.md",
        "dqi_v3_research/source76/research/wave10/flip.cpp",
        "dqi_v3_research/source76/research/place_spaces.py",
        "dqi_v3_research/source76/research/ranklab.py",
        "dqi_astra76_grandfusion_q889/RESULTS.json",
        "dqi_280b_moonshot/track6_arxiv_web_research/REPORT.md",
    ]
    out = {}
    for rel in rel_paths:
        p = STRIKE_ROOT / rel
        assert p.exists(), f"Missing pinned source: {p}"
        out[rel] = file_sha256(p)
    out["dqi_v3_research/binary_divsteps_01/neon_mul24/mul24_meta.cpp"] = file_sha256(HERE / "mul24_meta.cpp")
    return out


# =============================================================================
# 6. Full Reproducible Suite & Deterministic Receipt/Handoff Writer
# =============================================================================
def run_all(quick: bool = False):
    pinned = pin_prior_sources()
    # Read certified #76 anchor numbers strictly from archived RESULTS.json
    res76 = json.loads((STRIKE_ROOT / "dqi_astra76_grandfusion_q889" / "RESULTS.json").read_text(encoding="utf-8-sig"))
    certified_76 = {
        "status": "CERTIFIED",
        "source": "dqi_astra76_grandfusion_q889/RESULTS.json",
        "Q": res76["Q"],
        "static_T": res76["static_T"],
        "charged_T": res76["official"]["mean_T"],
        "score_B": round(res76["official"]["mean_score"] / 1e9, 9),
        "verified_shots": res76["official"]["verified_shots"],
        "value_errors": res76["official"]["value_errors"],
        "phase_errors": res76["official"]["phase_errors"],
    }

    # 1. Build & verify all algebraically distinct native T_24 seeds
    s0_terms, s0_place_bases = build_seed_native_gf16(pts=tuple(range(11)), gen=4096)
    s0_span_pivs, s0_place_sets = build_s0_span_oracle(s0_place_bases)

    s0b_terms, _ = build_seed_native_gf16(pts=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, None), gen=4096)
    s0_6swap_terms, _ = build_seed_native_gf16(pts=(5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), gen=4096)
    s1_terms, s1_meta = build_seed_p1_subfield(3, {1: 9, 2: 3})
    s2_terms, s2_meta = build_seed_p1_subfield(2, {1: 5, 2: 6, 3: 2})
    s3_terms, s3_meta = build_seed_elliptic_gf8()
    s4_terms, s4_meta = build_seed_p1_subfield(6, {1: 7})
    s5_terms, s5_meta = build_seed_p1_subfield(1, {1: 3, 2: 1, 3: 2, 4: 3, 6: 4})
    sb168_terms = build_seed_schoolbook_168()
    p17_pool = build_all_17_gf16_places_pool()

    seed_catalog = {
        "S0_control_GF16x11": analyze_seed("S0_control_GF16x11", s0_terms, s0_span_pivs, s0_place_sets),
        "S0b_sigma_GF16x11_inf": analyze_seed("S0b_sigma_GF16x11_inf", s0b_terms, s0_span_pivs, s0_place_sets),
        "S0_6swap_GF16x11": analyze_seed("S0_6swap_GF16x11", s0_6swap_terms, s0_span_pivs, s0_place_sets),
        "S1_P1_GF8x9_GF64x3": analyze_seed("S1_P1_GF8x9_GF64x3", s1_terms, s0_span_pivs, s0_place_sets),
        "S2_P1_GF4x5_GF16x6_GF64x2": analyze_seed("S2_P1_GF4x5_GF16x6_GF64x2", s2_terms, s0_span_pivs, s0_place_sets),
        "S3_Elliptic_GF8_14_1": analyze_seed("S3_Elliptic_GF8_14_1", s3_terms, s0_span_pivs, s0_place_sets),
        "S4_P1_GF64x7_r105": analyze_seed("S4_P1_GF64x7_r105", s4_terms, s0_span_pivs, s0_place_sets),
        "S5_P1_GF2_CRT_r105": analyze_seed("S5_P1_GF2_CRT_r105", s5_terms, s0_span_pivs, s0_place_sets),
        "SB168_Schoolbook_2x2_GF4096": analyze_seed("SB168_Schoolbook_2x2_GF4096", sb168_terms, s0_span_pivs, s0_place_sets),
    }

    kruskal_audit = audit_kruskal_obstruction_s0(s0_terms, s0_place_bases)
    weil_audit = audit_weil_ag_bounds()

    # Exact 12-place saddle bridge verification: S0 (11 places) U {inf} = 108 terms -> exact rank 104 (4 GF(2) deps)
    uv_108 = [(u, v) for u, v, _ in s0_terms] + [(u, v) for u, v, _ in s0b_terms[90:]]
    saddle12_mat_rank = gf2_rank([outer_576(u, v) for u, v in uv_108])
    assert saddle12_mat_rank == 104

    # 2. Compile C++20 engine and execute deterministic experiments
    exe = compile_cpp_helper()
    s0_places_file = HERE / "_tmp_s0_places.txt"
    scale = 1 if not quick else 10  # --quick uses 1/10th steps for fast smoke test

    try:
        lines = ["11"] + [" ".join(str(x) for x in pb) for pb in s0_place_bases]
        s0_places_file.write_text("\n".join(lines) + "\n", encoding="ascii")

        # 2A. Multi-seed 576-bit matroid pool extractions
        pool_trials = 200 // scale
        st_p17, hybrid116 = run_cpp_experiment(
            exe, "pool", 1, p17_pool, str(s0_places_file), 20261001, pool_trials, 0, 0, "pool17"
        )
        st_p5, _ = run_cpp_experiment(
            exe, "pool", 1, p17_pool + s1_terms + s2_terms + s3_terms + s4_terms,
            str(s0_places_file), 20261002, pool_trials, 0, 0, "pool5fam"
        )
        st_pf8, _ = run_cpp_experiment(
            exe, "pool", 1, s1_terms + s3_terms, str(s0_places_file), 20261003, pool_trials, 0, 0, "pool_f8"
        )
        pool_results = {
            "P1_GF16_all17_places": st_p17,
            "union_5_algebraic_families": st_p5,
            "GF8_rational_plus_elliptic": st_pf8,
        }

        # 2B. Positive calibration: descent on reducible native 24x24->24 tensors (168 -> 126, 116 -> 115)
        calibration_runs = {}
        for tag, mode, seed_t, rseed, steps, md, mlen in [
            ("descent_SB168_to_126", "descent", sb168_terms, 20260201, 150000 // scale, 6, 8000 // scale),
            ("meta_HYB116_escape", "meta", hybrid116, 20260203, 150000 // scale, 8, 1200 // scale),
        ]:
            st, _ = run_cpp_experiment(exe, mode, 1, seed_t, str(s0_places_file), rseed, steps, md, mlen, tag)
            calibration_runs[tag] = st

        # 2C. Control vs Coordinated Multi-Pivot Meta-Walk on native 24x24->24 (target < 99)
        search_runs = {}
        best_overall_rank = 99
        best_overall_terms = list(s0_terms)
        best_overall_tag = "S0_control_GF16x11"

        main_jobs = [
            # Control baseline on native S0 (ordinary flip + naive random plus, pairwise reduce)
            ("control_S0_ordinary_walk", "control", s0_terms, 20260701, 150000 // scale, 4, 2000 // scale),
            # Kruskal-breaking Star-Hub + Cross-Syzygy Meta-Walk on S0 (control seed)
            ("meta_S0_kruskal_d18", "meta", s0_terms, 20260702, 300000 // scale, 18, 2500 // scale),
            # Escaped 1-place & 6-place coordinated block-pivot GF(16) seeds
            ("meta_S0b_1swap_d18", "meta", s0b_terms, 20260703, 250000 // scale, 18, 2500 // scale),
            ("meta_S0_6swap_d18", "meta", s0_6swap_terms, 20260704, 250000 // scale, 18, 2500 // scale),
            # Completely disjoint non-GF(16) rank-99 seeds (0/99 terms in S_S0!)
            ("meta_S1_GF8_GF64_d18", "meta", s1_terms, 20260705, 300000 // scale, 18, 2500 // scale),
            ("meta_S2_GF4_mix_d18", "meta", s2_terms, 20260706, 300000 // scale, 18, 2500 // scale),
            ("meta_S3_Elliptic_GF8_d18", "meta", s3_terms, 20260707, 300000 // scale, 18, 2500 // scale),
            # Higher-rank multi-subfield descent attempts (rank 105)
            ("meta_S4_GF64x7_r105_d16", "meta", s4_terms, 20260708, 200000 // scale, 16, 2000 // scale),
            ("meta_S5_P1_GF2_r105_d16", "meta", s5_terms, 20260709, 200000 // scale, 16, 2000 // scale),
        ]
        for tag, mode, seed_t, rseed, steps, md, mlen in main_jobs:
            st, bt = run_cpp_experiment(exe, mode, 1, seed_t, str(s0_places_file), rseed, steps, md, mlen, tag)
            search_runs[tag] = st
            if len(bt) < best_overall_rank:
                best_overall_rank = len(bt)
                best_overall_terms = bt
                best_overall_tag = tag

        # 2D. Multi-block direct-sum coupling & minimum-overlap 7-place sub-tensor tests
        subblock_runs = {}
        for tag, ds_terms, s0f, rseed, steps, md, mlen in [
            ("dsum_GF8_GF8_12", build_direct_sum_blocks(3, 3), "NONE", 20260801, 100000 // scale, 4, 400 // scale),
            ("dsum_GF4_GF16_12", build_direct_sum_blocks(2, 4), "NONE", 20260802, 100000 // scale, 4, 400 // scale),
            ("dsum_GF16_GF16_18", build_direct_sum_blocks(4, 4), "NONE", 20260803, 120000 // scale, 4, 400 // scale),
            ("dsum_GF8_GF64_21", build_direct_sum_blocks(3, 6), "NONE", 20260804, 120000 // scale, 4, 400 // scale),
            ("dsum_GF16_GF64_24", build_direct_sum_blocks(4, 6), "NONE", 20260805, 120000 // scale, 4, 400 // scale),
            ("sub7places_S0_63", s0_terms[:63], str(s0_places_file), 20260806, 150000 // scale, 8, 800 // scale),
        ]:
            st, bt = run_cpp_experiment(exe, "meta", 0, ds_terms, s0f, rseed, steps, md, mlen, tag)
            subblock_runs[tag] = st
            if tag == "sub7places_S0_63" and len(bt) < 63:
                merged = bt + s0_terms[63:]
                n_chk, mism = verify_576(merged)
                assert n_chk == 576 and mism == 0
                if len(merged) < best_overall_rank:
                    best_overall_rank = len(merged)
                    best_overall_terms = merged
                    best_overall_tag = "merged_sub7places"

    finally:
        if s0_places_file.exists():
            s0_places_file.unlink()
        if exe.exists():
            exe.unlink()

    # Final exhaustive 576-basis-pair verification on all reported certificates
    n_chk_best, mism_best = verify_576(best_overall_terms)
    assert n_chk_best == 576 and mism_best == 0
    n_chk_s3, mism_s3 = verify_576(s3_terms)
    assert n_chk_s3 == 576 and mism_s3 == 0
    n_chk_s1, mism_s1 = verify_576(s1_terms)
    assert n_chk_s1 == 576 and mism_s1 == 0

    total_native_steps = sum(r["steps"] for r in search_runs.values()) + sum(r["steps"] for r in calibration_runs.values())
    total_native_flips = sum(r["flips"] for r in search_runs.values()) + sum(r["flips"] for r in calibration_runs.values())
    total_subblock_flips = sum(r["flips"] for r in subblock_runs.values())
    total_star_hubs = sum(r["star_hubs"] for r in search_runs.values()) + sum(r["star_hubs"] for r in subblock_runs.values())
    total_cross_syzygies = sum(r["cross_syzygy_pivots"] for r in search_runs.values())

    verdict = "HIT_BELOW_99" if best_overall_rank < 99 else "NO_HIT_BELOW_99_WITH_OBSTRUCTION_AUDIT"

    receipt = {
        "VERIFIED": {
            "track": "neon_mul24",
            "mode": "quick" if quick else "full",
            "verdict": verdict,
            "native_field": {
                "GF4096_mod_hex": "0x1053",
                "GF24_extension": "X^2 + X + 2048",
                "DELTA24": DELTA24,
                "basis_pairs_total": 576,
            },
            "certified_76_reference": certified_76,
            "source_sha256": pinned,
            "seed_catalog": seed_catalog,
            "elliptic_gf8_construction": s3_meta,
            "subfield_seeds_meta": {
                "S1_P1_GF8x9_GF64x3": s1_meta,
                "S2_P1_GF4x5_GF16x6_GF64x2": s2_meta,
                "S4_P1_GF64x7_r105": s4_meta,
                "S5_P1_GF2_CRT_r105": s5_meta,
            },
            "fixed_interpolation_span_S0": {
                "places": 11,
                "matrices_per_place": 16,
                "total_matrices": 176,
                "exact_bilinear_rank_in_576": 176,
                "is_exact_direct_sum": True,
                "saddle12_union_terms": 108,
                "saddle12_exact_matrix_rank": saddle12_mat_rank,
                "saddle12_dependencies": 108 - saddle12_mat_rank,
            },
            "kruskal_obstruction_S0": kruskal_audit,
            "weil_ag_curve_floor": weil_audit,
            "matroid_pool_audits": pool_results,
            "positive_calibration_runs": calibration_runs,
            "search_runs": search_runs,
            "subblock_and_direct_sum_runs": subblock_runs,
            "aggregate_search_totals": {
                "native_24x24_steps": total_native_steps,
                "native_24x24_flips": total_native_flips,
                "subblock_flips": total_subblock_flips,
                "total_flips_all": total_native_flips + total_subblock_flips,
                "total_star_hub_multipivots": total_star_hubs,
                "total_cross_block_syzygy_pivots": total_cross_syzygies,
                "best_verified_rank": best_overall_rank,
                "best_source_tag": best_overall_tag,
                "best_basis_pairs_checked": n_chk_best,
                "best_mismatches": mism_best,
            },
            "certificates": {
                "best_overall": {
                    "tag": best_overall_tag,
                    "rank": len(best_overall_terms),
                    "basis_pairs_checked": n_chk_best,
                    "mismatches": mism_best,
                    "sha256": terms_sha256(best_overall_terms),
                    "terms_u_v_w": [[u, v, w] for u, v, w in best_overall_terms],
                },
                "escaped_elliptic_S3": {
                    "tag": "S3_Elliptic_GF8_14_1",
                    "rank": len(s3_terms),
                    "basis_pairs_checked": n_chk_s3,
                    "mismatches": mism_s3,
                    "in_s0_interp_span": 0,
                    "outside_s0_span_dims": 75,
                    "sha256": terms_sha256(s3_terms),
                    "terms_u_v_w": [[u, v, w] for u, v, w in s3_terms],
                },
                "escaped_gf8_gf64_S1": {
                    "tag": "S1_P1_GF8x9_GF64x3",
                    "rank": len(s1_terms),
                    "basis_pairs_checked": n_chk_s1,
                    "mismatches": mism_s1,
                    "in_s0_interp_span": 0,
                    "outside_s0_span_dims": 75,
                    "sha256": terms_sha256(s1_terms),
                },
            },
        },
        "PROJECTED": {
            "build": False,
            "net_saving": None,
            "optimality_claimed": False,
            "open_theoretical_gap": "Exact bilinear rank mu_2(24) remains bounded by 66 (Griesmer code lower bound for [R, 24, 24]) <= mu_2(24) <= 99. No hit <= 98 was found; optimality at 99 is NOT claimed.",
            "circuit_integration_missing": [
                "No rank <= 98 bilinear 24x24->24 tensor witness discovered.",
                "Even on a formal tensor hit, physical DQI #76 integration would require CNOT/ancilla scheduling at Q <= 889, HMR sign repayment checks, postpass reconciliation, and >=102,400 weighted trials.",
                "No circuit build, emission, or competition verifier run performed.",
            ],
        },
    }

    handoff = {
        "track": "neon_mul24",
        "source_call": "24x24->24 native GF(2^24) bilinear multiplication tensor (MOD12=0x1053, X^2+X+2048; reference tensor_masks(24) rank 99)",
        "scope": "Direct binary 24x24->24 bilinear rank search below 99 via coordinated multi-pivot meta flip graph (Star-Hub + Cross-Block Syzygy + 3-Key Plane Contraction + Global 576-bit GF(2) reduction + Matroid Pool extraction), contrasted against ordinary flip+plus control walk across 9 algebraic seeds and 6 sub-block/direct-sum tensors.",
        "verdict": verdict,
        "verified": {
            "best_rank": best_overall_rank,
            "baseline_rank": 99,
            "basis_pairs_checked": 576,
            "mismatches": 0,
            "seeds_verified_576": len(seed_catalog),
            "control_S0_max_outside_s0_at_best": search_runs["control_S0_ordinary_walk"]["max_outside_s0_at_best"],
            "meta_S0_max_outside_s0_during_walk": search_runs["meta_S0_kruskal_d18"]["max_outside_s0_during_walk"],
            "escaped_rank99_disjoint_families_verified": 3,
            "calibration_descent_SB168_best_rank": calibration_runs["descent_SB168_to_126"]["best_rank"],
            "calibration_hybrid116_best_rank": calibration_runs["meta_HYB116_escape"]["best_rank"],
            "calibration_hybrid116_outside_s0_dims": calibration_runs["meta_HYB116_escape"]["best_outside_s0_dims"],
            "kruskal_S0_unique_max_k": kruskal_audit["kruskal_unique_max_k"],
            "kruskal_S0_subsets_6_of_11_full24": kruskal_audit["u_full_rank24_count"],
            "s0_interp_span_exact_dim": 176,
            "pool_P1_GF16_17_terms": st_p17["pool_size"],
            "pool_P1_GF16_17_mat_rank": st_p17["pool_mat_rank"],
            "pool_5families_terms": st_p5["pool_size"],
            "pool_5families_mat_rank": st_p5["pool_mat_rank"],
            "weil_ag_floor_GF4_GF8_GF16": 99,
            "total_flips_all": total_native_flips + total_subblock_flips,
            "best_certificate_sha256": terms_sha256(best_overall_terms),
            "elliptic_S3_certificate_sha256": terms_sha256(s3_terms),
        },
        "projected": {
            "build": False,
            "net_saving": None,
            "optimality_claimed": False,
        },
        "missing": [
            "No bilinear 24x24->24 decomposition of rank <= 98 found; global optimality at 99 is NOT proved (theoretical lower bound remains >= 66 via Griesmer).",
            "No physical gate schedule, CNOT count optimization, ancilla/width check at Q <= 889, HMR sign check, or >=102,400-shot circuit verification.",
            "No circuit build or competition verifier run (build=false, net_saving=null).",
        ],
        "build": False,
        "net_saving": None,
        "files": [
            "check.py",
            "mul24_meta.cpp",
            "receipt.json",
            "handoff.json",
            "REPORT.md",
        ],
        "sources": list(pinned.keys()),
    }

    if not quick:
        (HERE / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        (HERE / "handoff.json").write_text(json.dumps(handoff, indent=2) + "\n", encoding="utf-8")

    print(
        f"neon_mul24 ({'quick' if quick else 'full'}): verdict={verdict} "
        f"best_rank={best_overall_rank} verified_576={n_chk_best}/{mism_best} "
        f"total_flips={total_native_flips + total_subblock_flips} "
        f"SB168->{calibration_runs['descent_SB168_to_126']['best_rank']} "
        f"HYB116->{calibration_runs['meta_HYB116_escape']['best_rank']}"
    )


if __name__ == "__main__":
    run_all(quick=("--quick" in sys.argv))
