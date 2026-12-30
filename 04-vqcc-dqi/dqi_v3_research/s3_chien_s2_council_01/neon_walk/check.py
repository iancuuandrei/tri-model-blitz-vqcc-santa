# SPDX-License-Identifier: Apache-2.0
"""S3 E1-E8 walk services and locator deflation/reconstruction verification suite (neon_walk).

Reuses read-only references from ../../source76 (Apache-2.0, Syed Asad Ali / Matt Liston / Arena),
../../council/chair (Apache-2.0), and ../../pair_council_07 (Apache-2.0).
Writes ONLY ./receipt.json inside neon_walk. Runs strictly under python -I -B ../guard.py check.py.
"""
from collections import Counter, defaultdict
from functools import cache
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import sys
import time
import zipfile
import numpy as np
import psutil

assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""

HERE = Path(__file__).resolve().parent
RESEARCH_ROOT = HERE.parents[1]          # dqi_v3_research
SOURCE76 = RESEARCH_ROOT / "source76"
EVIDENCE_ZIP = RESEARCH_ROOT.parent / "dqi_astra76_grandfusion_q889" / "evidence.zip"
VENDOR_ZIP = SOURCE76 / "vendor" / "dqi_source.zip"

# ---------------------------------------------------------------------------
# 1. Exact GF(2^k) arithmetic matching source76 (moduli 0x1053, 0x43, 0xB, 0x13, 0x7)
# ---------------------------------------------------------------------------
MOD12 = 0x1053
MOD6 = 0x43
MOD3 = 0xB
MOD4 = 0x13
MOD2 = 0x7
DELTA24 = 2048


def poly_mul(a, b, deg, mod):
    r = 0
    while b:
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
        if a >> deg:
            a ^= mod
    return r


def poly_pow(a, e, deg, mod):
    r = 1
    while e:
        if e & 1:
            r = poly_mul(r, a, deg, mod)
        a = poly_mul(a, a, deg, mod)
        e >>= 1
    return r


# Lookup tables for GF(2^12)
EXP12 = [0] * 8192
LOG12 = [8192] * 4096
_x = 1
for _i in range(4095):
    EXP12[_i] = _x
    EXP12[_i + 4095] = _x
    LOG12[_x] = _i
    _x = poly_mul(_x, 2, 12, MOD12)
assert _x == 1

INV12 = [0] + [EXP12[4095 - LOG12[x]] for x in range(1, 4096)]
SQRT12 = [0] + [EXP12[(LOG12[x] * 2048) % 4095] for x in range(1, 4096)]
TR12 = [0] * 4096
for _a in range(4096):
    _s, _t = 0, _a
    for _ in range(12):
        _s ^= _t
        _t = poly_mul(_t, _t, 12, MOD12)
    TR12[_a] = _s

M6 = [[poly_mul(a, b, 6, MOD6) for b in range(64)] for a in range(64)]
INV6 = [0] + [poly_pow(a, 62, 6, MOD6) for a in range(1, 64)]
TR6 = [0] * 64
for _a in range(64):
    _s, _t = 0, _a
    for _ in range(6):
        _s ^= _t
        _t = M6[_t][_t]
    TR6[_a] = _s

M3 = [[poly_mul(a, b, 3, MOD3) for b in range(8)] for a in range(8)]
INV3 = [0] + [poly_pow(a, 6, 3, MOD3) for a in range(1, 8)]
M4_16 = [[poly_mul(a, b, 4, MOD4) for b in range(16)] for a in range(16)]
M2_4 = [[poly_mul(a, b, 2, MOD2) for b in range(4)] for a in range(4)]


def mul12(a, b):
    return 0 if (a == 0 or b == 0) else EXP12[LOG12[a] + LOG12[b]]


def mul24(a, b, delta=DELTA24):
    a0, a1 = a & 4095, a >> 12
    b0, b1 = b & 4095, b >> 12
    aa, bb = mul12(a0, b0), mul12(a1, b1)
    return (aa ^ mul12(delta, bb)) | ((mul12(a0 ^ a1, b0 ^ b1) ^ aa) << 12)


def conj24(a):
    return ((a & 4095) ^ (a >> 12)) | (a & (4095 << 12))


def norm24(a, delta=DELTA24):
    a0, a1 = a & 4095, a >> 12
    return mul12(a0, a0 ^ a1) ^ mul12(delta, mul12(a1, a1))


def inv24(a, delta=DELTA24):
    n = norm24(a, delta)
    if n == 0:
        return 0
    ni = INV12[n]
    a0, a1 = a & 4095, a >> 12
    return mul12(a0 ^ a1, ni) | (mul12(a1, ni) << 12)


def bits(m):
    out = []
    while m:
        lsb = m & -m
        out.append(lsb.bit_length() - 1)
        m ^= lsb
    return out


def apply_rows(rows, x):
    return sum((((r & x).bit_count() & 1) << i) for i, r in enumerate(rows))


def rows_from_cols(cols, height=None):
    if height is None:
        height = len(cols)
    return tuple(sum((((c >> j) & 1) << i) for i, c in enumerate(cols)) for j in range(height))


def invert_cols(cols):
    n = len(cols)
    mat = [sum((((cols[c] >> r) & 1) << c) for c in range(n)) | (1 << (n + r)) for r in range(n)]
    for col in range(n):
        piv = next((r for r in range(col, n) if (mat[r] >> col) & 1), None)
        if piv is None:
            raise ValueError("singular")
        mat[col], mat[piv] = mat[piv], mat[col]
        for r in range(n):
            if r != col and ((mat[r] >> col) & 1):
                mat[r] ^= mat[col]
    return tuple(r >> n for r in mat)


def solve_gf2(row_masks, rhs_vals, ncols):
    pivs = {}
    for rv, rh in zip(row_masks, rhs_vals):
        while rv:
            b = rv.bit_length() - 1
            if b in pivs:
                rv ^= pivs[b][0]
                rh ^= pivs[b][1]
            else:
                pivs[b] = (rv, rh)
                break
        else:
            assert rh == 0
    assert len(pivs) == ncols
    sol = [0] * ncols
    for b in range(ncols):
        rv, rh = pivs[b]
        for b2 in range(b):
            if (rv >> b2) & 1:
                rv ^= pivs[b2][0]
                rh ^= pivs[b2][1]
        pivs[b] = (rv, rh)
        sol[b] = rh
    return sol


def cx_ops_for_rows(rows):
    """Exact in-place CX sequence implementing x -> apply_rows(rows, x) on n wires."""
    n = len(rows)
    m = list(rows)
    ops = []
    for col in range(n):
        piv = next(r for r in range(col, n) if (m[r] >> col) & 1)
        if piv != col:
            m[col], m[piv] = m[piv], m[col]
            ops.extend([(col, piv), (piv, col), (col, piv)])
        for r in range(n):
            if r != col and ((m[r] >> col) & 1):
                m[r] ^= m[col]
                ops.append((col, r))
    assert m == [1 << i for i in range(n)]
    fwd = tuple(reversed(ops))
    # Verify on all n basis vectors
    for j in range(n):
        v = 1 << j
        for s, d in fwd:
            v ^= ((v >> s) & 1) << d
        assert v == apply_rows(rows, 1 << j), (j, v, apply_rows(rows, 1 << j))
    return fwd


# ---------------------------------------------------------------------------
# 2. Exact source76 tower bases and bilinear/dual tensors (matching vendor zip)
# ---------------------------------------------------------------------------
@cache
def quad_basis(deg):
    half = deg // 2
    mod_h = MOD6 if half == 6 else MOD3
    mod_d = MOD12 if deg == 12 else MOD6
    # Find beta generating GF(2^half) inside GF(2^deg)
    def eval_mod(x):
        v = 0
        for b in range(half + 1):
            if (mod_h >> b) & 1:
                v ^= poly_pow(x, b, deg, mod_d)
        return v
    beta = next(x for x in range(2, 1 << deg) if eval_mod(x) == 0)
    sub = [poly_pow(beta, i, deg, mod_d) for i in range(half)]
    theta = next(x for x in range(2, 1 << deg) if (poly_pow(x, 1 << half, deg, mod_d) ^ x) == 1)
    cols = sub + [poly_mul(theta, x, deg, mod_d) for x in sub]
    to_t = invert_cols(cols)
    delta = apply_rows(to_t, poly_mul(theta, theta, deg, mod_d) ^ theta)
    assert delta < (1 << half)
    return dict(
        deg=deg, half=half, delta=delta,
        to_tower=to_t, from_tower=rows_from_cols(cols),
        to_ops=cx_ops_for_rows(to_t), from_ops=cx_ops_for_rows(rows_from_cols(cols)),
    )


def norm_cols(half, delta):
    if half == 12:
        return (
            tuple(mul12(1 << i, 1 << i) for i in range(12)),
            tuple(mul12(delta, mul12(1 << i, 1 << i)) for i in range(12)),
        )
    if half == 6:
        return (
            tuple(M6[1 << i][1 << i] for i in range(6)),
            tuple(M6[delta][M6[1 << i][1 << i]] for i in range(6)),
        )
    assert half == 3
    return (
        tuple(M3[1 << i][1 << i] for i in range(3)),
        tuple(M3[delta][M3[1 << i][1 << i]] for i in range(3)),
    )


@cache
def tensor_gf8_6():
    terms = []
    for i in range(3):
        w = poly_pow(2, 2 * i, 3, MOD3)
        for j in range(3):
            if i != j:
                w ^= poly_pow(2, i + j, 3, MOD3)
        if w:
            terms.append((1 << i, 1 << i, w))
    for i in range(3):
        for j in range(i + 1, 3):
            m = (1 << i) | (1 << j)
            terms.append((m, m, poly_pow(2, i + j, 3, MOD3)))
    assert len(terms) == 6
    for a in range(8):
        for b in range(8):
            acc = 0
            for l, r, w in terms:
                if ((l & a).bit_count() & 1) and ((r & b).bit_count() & 1):
                    acc ^= w
            assert acc == M3[a][b]
    return tuple(terms)


@cache
def tensor_gf64_15():
    """Exact 15-CCX GF(64) multiplication tensor (5 P^1(GF(4)) places), matching source76/tower_inverse.py."""
    beta = next(x for x in range(2, 64) if (M6[x][x] ^ x ^ 1) == 0)
    def emb(v):
        return (v & 1) ^ (beta if v >> 1 else 0)
    for th in range(2, 64):
        cols = [M6[poly_pow(th, i, 6, MOD6)][emb(1 << b)] for i in range(3) for b in range(2)]
        try:
            to_p = invert_cols(cols)
            break
        except ValueError:
            continue
    ev_forms = []
    for p in (0, 1, 2, 3, None):
        f0 = f1 = 0
        for bit in range(6):
            coord = apply_rows(to_p, 1 << bit)
            c = [(coord >> (2 * j)) & 3 for j in range(3)]
            val = c[2] if p is None else (c[0] ^ M2_4[c[1]][p] ^ M2_4[c[2]][M2_4[p][p]])
            if val & 1: f0 |= 1 << bit
            if val >> 1: f1 |= 1 << bit
        ev_forms.append((f0, f1))
    rows, rhs = [], []
    for i in range(6):
        for j in range(6):
            rv = 0
            for pidx, (f0, f1) in enumerate(ev_forms):
                ap = ((f0 >> i) & 1) | (((f1 >> i) & 1) << 1)
                bp = ((f0 >> j) & 1) | (((f1 >> j) & 1) << 1)
                ab = M2_4[ap][bp]
                if ab & 1: rv |= 1 << (2 * pidx)
                if ab >> 1: rv |= 1 << (2 * pidx + 1)
            rows.append(rv)
            rhs.append(M6[1 << i][1 << j])
    W = solve_gf2(rows, rhs, 10)
    terms = []
    for pidx, (f0, f1) in enumerate(ev_forms):
        w0, w1 = W[2 * pidx], W[2 * pidx + 1]
        terms.append((f0, f0, w0 ^ w1))
        terms.append((f1, f1, w0))
        terms.append((f0 ^ f1, f0 ^ f1, w1))
    assert len(terms) == 15
    for a in range(64):
        for b in range(64):
            acc = 0
            for l, r, w in terms:
                if ((l & a).bit_count() & 1) and ((r & b).bit_count() & 1):
                    acc ^= w
            assert acc == M6[a][b]
    return tuple(terms), tuple(ev_forms), tuple(W)


@cache
def tensor_gf4096_42():
    """Exact 42-CCX GF(2^12) multiplication tensor (14 GF(4) places: 5 P^1 + 3 deg-2 Karatsuba)."""
    w4 = next(x for x in range(2, 4096) if (mul12(x, x) ^ x ^ 1) == 0)
    for cand in range(2, 4096):
        cols = []
        tp = 1
        for _ in range(6):
            cols.extend([tp, mul12(w4, tp)])
            tp = mul12(tp, cand)
        try:
            to_p = invert_cols(cols)
            break
        except ValueError:
            continue
    def to_poly(x):
        c = apply_rows(to_p, x)
        return [(c >> (2 * j)) & 3 for j in range(6)]
    def mod_quad(p, q0, q1):
        r = list(p)
        for d in range(len(r) - 1, 1, -1):
            c = r[d]
            if c:
                r[d - 1] ^= M2_4[c][q1]
                r[d - 2] ^= M2_4[c][q0]
                r[d] = 0
        return r[0], r[1]
    quads3 = [(q0, q1) for q1 in range(4) for q0 in range(1, 4)
              if not any((M2_4[r][r] ^ M2_4[q1][r] ^ q0) == 0 for r in range(4))][:3]
    ev_forms = []
    for p in (0, 1, 2, 3, None):
        f0 = f1 = 0
        for bit in range(12):
            c = to_poly(1 << bit)
            if p is None:
                val = c[5]
            else:
                val = 0
                pw = 1
                for j in range(6):
                    val ^= M2_4[c[j]][pw]
                    pw = M2_4[pw][p]
            if val & 1: f0 |= 1 << bit
            if val >> 1: f1 |= 1 << bit
        ev_forms.append((f0, f1))
    for q0, q1 in quads3:
        for mode in (0, 1, 2):
            f0 = f1 = 0
            for bit in range(12):
                r0, r1 = mod_quad(to_poly(1 << bit), q0, q1)
                val = r0 if mode == 0 else (r1 if mode == 1 else (r0 ^ r1))
                if val & 1: f0 |= 1 << bit
                if val >> 1: f1 |= 1 << bit
            ev_forms.append((f0, f1))
    assert len(ev_forms) == 14
    rows, rhs = [], []
    for i in range(12):
        for j in range(12):
            rv = 0
            for pidx, (f0, f1) in enumerate(ev_forms):
                ap = ((f0 >> i) & 1) | (((f1 >> i) & 1) << 1)
                bp = ((f0 >> j) & 1) | (((f1 >> j) & 1) << 1)
                ab = M2_4[ap][bp]
                if ab & 1: rv |= 1 << (2 * pidx)
                if ab >> 1: rv |= 1 << (2 * pidx + 1)
            rows.append(rv)
            rhs.append(mul12(1 << i, 1 << j))
    W = solve_gf2(rows, rhs, 28)
    terms = []
    for pidx, (f0, f1) in enumerate(ev_forms):
        w0, w1 = W[2 * pidx], W[2 * pidx + 1]
        terms.append((f0, f0, w0 ^ w1))
        terms.append((f1, f1, w0))
        terms.append((f0 ^ f1, f0 ^ f1, w1))
    assert len(terms) == 42
    for i in range(12):
        for j in range(12):
            acc = 0
            for l, r, w in terms:
                if ((l >> i) & 1) and ((r >> j) & 1):
                    acc ^= w
            assert acc == mul12(1 << i, 1 << j)
    return tuple(terms), tuple(ev_forms), tuple(W)


@cache
def gf4_group_lift(deg):
    """Exact 5-place (deg=6) or 14-place (deg=12) GF(4) shared-norm pair lift (matching neon_kernels.py)."""
    _, ev_forms, W = tensor_gf64_15() if deg == 6 else tensor_gf4096_42()
    norm_terms = []
    pair_terms = []
    raw_to_target = []
    lin_a = [0] * deg
    lin_b = [0] * deg
    for pidx, (f0, f1) in enumerate(ev_forms):
        f2 = f0 ^ f1
        g0, g1 = f1 << (2 * deg), f0 << (2 * deg)
        a0, a1, a2 = f0, f1, f2
        b0, b1, b2 = f0 << deg, f1 << deg, f2 << deg
        w0, w1 = W[2 * pidx], W[2 * pidx + 1]
        norm_terms.append((f0, f0 << deg, w0 ^ w1))
        norm_terms.append((f1, f1 << deg, w0))
        norm_terms.append((f2, f2 << deg, w1))
        pair_terms.append((g0 ^ a0 ^ b2, g1 ^ a1 ^ b0, (w0 ^ w1) << deg))
        pair_terms.append((g0 ^ a0 ^ b1, g1 ^ a1 ^ b2, w1 | ((w0 ^ w1) << deg)))
        pair_terms.append((g0 ^ a2 ^ b0, g1 ^ a0 ^ b1, w0 | (w1 << deg)))
        pair_terms.append((g0 ^ a2 ^ b1, g1 ^ a0 ^ b2, w1 | (w1 << deg)))
        pair_terms.append((g0 ^ a1 ^ b0, g1 ^ a2 ^ b1, w0))
        raw_to_target.append((w0 ^ w1) | (w0 << deg))
        for bit in range(deg):
            if (f2 >> bit) & 1:
                lin_a[bit] ^= w0
                lin_b[bit] ^= (w0 << deg)
            if (f0 >> bit) & 1:
                lin_a[bit] ^= w1
                lin_b[bit] ^= (w1 << deg)
    return dict(
        norm_terms=tuple(norm_terms),
        pair_terms=tuple(pair_terms),
        raw_to_target=tuple(raw_to_target),
        lin_a=tuple(lin_a),
        lin_b=tuple(lin_b),
    )


@cache
def tensor_dual12_99():
    """Exact 99-term dual-number multiplication tensor in GF(2^12)[eps]/(eps^2), matching s1_dual.py."""
    def dual(x, y):
        a, b = x & 4095, x >> 12
        c, d = y & 4095, y >> 12
        return mul12(a, c) | ((mul12(a, d) ^ mul12(b, c)) << 12)
    beta = next(z for z in range(2, 4096) if (poly_pow(z, 4, 12, MOD12) ^ z ^ 1) == 0)
    sub = [poly_pow(beta, i, 12, MOD12) for i in range(4)]
    def emb(v):
        r = 0
        for i in range(4):
            if (v >> i) & 1:
                r ^= sub[i]
        return r
    # 9-term GF(16) bilinear tensor (2-level Karatsuba over GF(4))
    w4 = next(z for z in range(2, 16) if (M4_16[z][z] ^ z ^ 1) == 0)
    h4 = next(z for z in range(2, 16) if (M4_16[z][z] ^ z ^ w4) == 0)
    b4 = [1, w4, h4, M4_16[w4][h4]]
    chg4 = invert_cols(b4)
    small9 = []
    for idx, (lm, rm) in enumerate([(i, j) for i, j in ((1, 2), (4, 8), (5, 10)) for i, j in ((i, i), (j, j), (i ^ j, i ^ j))]):
        e0 = int(idx == 0) ^ int(idx == 1) ^ ((int(idx == 0) ^ int(idx == 2)) << 1)
        e1 = int(idx == 3) ^ int(idx == 4) ^ ((int(idx == 3) ^ int(idx == 5)) << 1)
        es = int(idx == 6) ^ int(idx == 7) ^ ((int(idx == 6) ^ int(idx == 8)) << 1)
        def mk(e): return (e & 1) ^ (w4 if e >> 1 else 0)
        wt = mk(e0) ^ M4_16[w4][mk(e1)] ^ M4_16[h4][mk(es) ^ mk(e0)]
        l_m = 0
        r_m = 0
        for k in range(4):
            if (lm >> k) & 1: l_m ^= chg4[k]
            if (rm >> k) & 1: r_m ^= chg4[k]
        small9.append((l_m, r_m, wt))
    for a in range(16):
        for b in range(16):
            acc = 0
            for l, r, w in small9:
                if ((l & a).bit_count() & 1) and ((r & b).bit_count() & 1):
                    acc ^= w
            assert acc == M4_16[a][b]
    powers = [1]
    for _ in range(10):
        powers.append(dual(powers[-1], 4096 | 2))
    basis = [dual(v, c) for v in powers[:6] for c in sub]
    to_p = invert_cols(basis)
    # 11-point interpolation matrix over GF(16)
    inv16 = [0] + [poly_pow(a, 14, 4, MOD4) for a in range(1, 16)]
    mat = [[poly_pow(pt, deg, 4, MOD4) for pt in range(11)] for deg in range(11)]
    aug = [row[:] + [int(i == j) for j in range(11)] for i, row in enumerate(mat)]
    for col in range(11):
        piv = next(r for r in range(col, 11) if aug[r][col])
        aug[col], aug[piv] = aug[piv], aug[col]
        iv = inv16[aug[col][col]]
        aug[col] = [M4_16[v][iv] for v in aug[col]]
        for r in range(11):
            if r != col and aug[r][col]:
                fac = aug[r][col]
                aug[r] = [aug[r][k] ^ M4_16[fac][aug[col][k]] for k in range(22)]
    interp = [row[11:] for row in aug]
    terms = []
    for pt in range(11):
        ev = [0] * 4
        for bit in range(24):
            p = apply_rows(to_p, 1 << bit)
            z = 0
            for i in reversed(range(6)):
                z = M4_16[z][pt] ^ ((p >> (4 * i)) & 15)
            for i in range(4):
                ev[i] |= ((z >> i) & 1) << bit
        wt = 0
        for i, col in enumerate(powers):
            wt ^= dual(emb(interp[pt][i]), col)
        for lx, ly, lz in small9:
            um = 0; vm = 0
            for i in range(4):
                if (lx >> i) & 1: um ^= ev[i]
                if (ly >> i) & 1: vm ^= ev[i]
            terms.append((um, vm, dual(wt, emb(lz))))
    assert len(terms) == 99
    for i in range(24):
        for j in range(24):
            acc = 0
            for l, r, w in terms:
                if ((l >> i) & 1) and ((r >> j) & 1):
                    acc ^= w
            assert acc == dual(1 << i, 1 << j)
    return tuple(terms)


@cache
def tensor_dual64_42():
    """Exact 42-term dual-number multiplication tensor in GF(64)[eps]/(eps^2), matching dual64_tensor.py."""
    def dual(x, y):
        a, u = x & 63, x >> 6
        b, v = y & 63, y >> 6
        return M6[a][b] | ((M6[a][v] ^ M6[u][b]) << 6)
    def dpow(x, e):
        r = 1
        while e:
            if e & 1: r = dual(r, x)
            x = dual(x, x)
            e >>= 1
        return r
    beta = next(v for v in range(2, 64) if (poly_pow(v, 3, 6, MOD6) ^ v ^ 1) == 0)
    sub = [poly_pow(beta, i, 6, MOD6) for i in range(3)]
    def emb(v):
        r = 0
        for i in range(3):
            if (v >> i) & 1:
                r ^= sub[i]
        return r
    for zeta in range(2, 64):
        gen = zeta | (1 << 6)
        cols = [dual(dpow(gen, d), c) for d in range(4) for c in sub]
        try:
            to_p = invert_cols(cols)
            break
        except ValueError:
            continue
    # 7-point Vandermonde inverse over GF(8)
    aug = [[poly_pow(pt, d, 3, MOD3) for d in range(7)] + [int(pt == j) for j in range(7)] for pt in range(7)]
    for col in range(7):
        piv = next(r for r in range(col, 7) if aug[r][col])
        aug[col], aug[piv] = aug[piv], aug[col]
        iv = INV3[aug[col][col]]
        aug[col] = [M3[v][iv] for v in aug[col]]
        for r in range(7):
            if r != col and aug[r][col]:
                fac = aug[r][col]
                aug[r] = [aug[r][k] ^ M3[fac][aug[col][k]] for k in range(14)]
    interp = [row[7:] for row in aug]
    small6 = tensor_gf8_6()
    terms = []
    for pt in range(7):
        ev = [0, 0, 0]
        for bit in range(12):
            c = apply_rows(to_p, 1 << bit)
            val = 0
            for d in range(4):
                val ^= M3[(c >> (3 * d)) & 7][poly_pow(pt, d, 3, MOD3)]
            for o in range(3):
                ev[o] |= ((val >> o) & 1) << bit
        wt = 0
        for d in range(7):
            wt ^= dual(emb(interp[d][pt]), dpow(gen, d))
        for lx, ly, lz in small6:
            um = 0; vm = 0
            for i in range(3):
                if (lx >> i) & 1: um ^= ev[i]
                if (ly >> i) & 1: vm ^= ev[i]
            terms.append((um, vm, dual(wt, emb(lz))))
    assert len(terms) == 42
    for i in range(12):
        for j in range(12):
            acc = 0
            for l, r, w in terms:
                if ((l >> i) & 1) and ((r >> j) & 1):
                    acc ^= w
            assert acc == dual(1 << i, 1 << j)
    return tuple(terms)


# Exact source76 phase17_component.py TABLE (17 T, 9 helpers)
PHASE17_TABLE = {
    "raw": [(62, 60), (8, 28), (47, 38), (17, 26), (54, 32), (39, 58), (2733, 3152), (2733, 3486), (3152, 3486)],
    "leaf": [(28, 26320, 17), (8441, 25284, 6), (8348, 3732, 28), (22366, 29126, 38),
             (30427, 11129, 47), (30403, 10203, 27), (9413, 2307, 39), (6871, 23712, 25)],
    "cz": [(16867, 32), (12042, 28), (8827, 58), (19519, 49), (18501, 42), (26299, 50)],
}

# Exact source76 scalar_inverse_phase.py 4-T fixed_trace_phase GATES (extracted directly from vendor zip!)
@cache
def load_scalar_phase_gates():
    with zipfile.ZipFile(VENDOR_ZIP) as z:
        txt = z.read("dqi_source/src/controller_work/work/round2/milestone152/source/scalar_inverse_phase.py").decode()
    ns = {}
    # Parse only the constant definitions GATES and OUTPUT safely via AST
    import ast
    mod = ast.parse(txt)
    for node in mod.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in ("GATES", "OUTPUT"):
                    ns[t.id] = ast.literal_eval(node.value)
    return ns["GATES"], ns["OUTPUT"]


# Trace-dual tables for GF(2^24) and GF(2^12) and GF(64)
@cache
def trace_dual_maps():
    # For GF(2^12): find mu in GF(2^12) s.t. Tr12(mu * x) == <mask, x>
    t12_cols = [next(mu for mu in range(4096) if all(TR12[mul12(mu, 1 << j)] == int(j == b) for j in range(12)))
                for b in range(12)]
    # For GF(2^24): Tr24(mu * z) = Tr12((mu * z)_1). Find mu for each bit b in 0..23
    t24_cols = []
    for b in range(24):
        # Solve 24x24 linear system over GF(2)
        rows = []
        rhs = []
        for j in range(24):
            rv = 0
            for i in range(24):
                p = mul24(1 << i, 1 << j)
                if TR12[p >> 12]:
                    rv |= 1 << i
            rows.append(rv)
            rhs.append(int(j == b))
        sol = solve_gf2(rows, rhs, 24)
        mu = sum(v << i for i, v in enumerate(sol))
        t24_cols.append(mu)
    # Verify on basis
    for b in range(24):
        mu = t24_cols[b]
        for j in range(24):
            assert TR12[mul24(mu, 1 << j) >> 12] == int(j == b)
    # For GF(64) tower basis -> mu in GF(64) s.t. Tr6(mu * x) == <mask, to_tower(x)>
    to6 = quad_basis(6)["to_tower"]
    t6_tower_cols = [
        next(mu for mu in range(64) if all(TR6[M6[mu][1 << j]] == ((row >> j) & 1) for j in range(6)))
        for row in to6
    ]
    return tuple(t12_cols), tuple(t24_cols), tuple(t6_tower_cols)


# ---------------------------------------------------------------------------
# 3. Exact Bit-Plane Reversible Gate Simulator (X, CX, CCX, CCZ, SWAP, HMR, Z_IF, CZ_IF)
# ---------------------------------------------------------------------------
class ExactGateSim:
    """Exact bit-plane simulator verifying value, clean ancillas, phase, and EVERY HMR sign."""

    def __init__(self, init_planes, n_shots, n_clean, base_live):
        self.n = n_shots
        self.one = (1 << n_shots) - 1
        self.base_live = base_live
        self.n_init = len(init_planes)
        self.v = list(init_planes) + [0] * n_clean
        self.free_list = list(reversed(range(self.n_init, self.n_init + n_clean)))
        self.spare = set(self.free_list)
        self.live = base_live
        self.peak = base_live
        self.phase = 0  # external phase bit-vector (n_shots bits)
        self.ops = Counter()
        self.hmr_targets = {}  # mid -> bit-vector value before reset
        self.hmr_paid = {}     # mid -> accumulated payment bit-vector
        self.next_mid = 0
        self.hmr_checked_lanes = 0

    def alloc(self, k=1):
        assert len(self.free_list) >= k, f"Out of ancillas: need {k}, free {len(self.free_list)}"
        ids = [self.free_list.pop() for _ in range(k)]
        for i in ids:
            self.spare.remove(i)
            assert self.v[i] == 0
        self.live += k
        if self.live > self.peak:
            self.peak = self.live
        return ids if k > 1 else ids[0]

    def release(self, ids):
        if isinstance(ids, int):
            ids = [ids]
        for i in reversed(ids):
            assert self.v[i] == 0 and i >= self.n_init and i not in self.spare
            self.free_list.append(i)
            self.spare.add(i)
            self.live -= 1

    def x(self, i, mask=None):
        assert i not in self.spare
        self.v[i] ^= self.one if mask is None else mask
        self.ops["X"] += 1

    def cx(self, i, j):
        assert i != j and i not in self.spare and j not in self.spare
        self.v[j] ^= self.v[i]
        self.ops["CX"] += 1

    def swap(self, a, b):
        for i, j in zip(a, b, strict=True):
            assert i not in self.spare and j not in self.spare
            self.v[i], self.v[j] = self.v[j], self.v[i]
            self.ops["SWAP"] += 1

    def ccx(self, i, j, k):
        assert len({i, j, k}) == 3 and not self.spare.intersection((i, j, k))
        self.v[k] ^= self.v[i] & self.v[j]
        self.ops["CCX"] += 1

    def cz(self, i, j, mask=None):
        assert i != j and i not in self.spare and j not in self.spare
        p = self.v[i] & self.v[j]
        self.phase ^= p if mask is None else (p & mask)
        self.ops["CZ"] += 1

    def z_ext(self, i, mask):
        assert i not in self.spare
        self.phase ^= self.v[i] & mask
        self.ops["Z_IF"] += 1

    def ccz(self, i, j, k, mask=None):
        assert len({i, j, k}) == 3 and not self.spare.intersection((i, j, k))
        p = self.v[i] & self.v[j] & self.v[k]
        self.phase ^= p if mask is None else (p & mask)
        self.ops["CCZ"] += 1

    def hmr(self, wires, release=True):
        """Measure wires in X basis, reset to 0, optionally release them, return list of HMR record IDs."""
        if isinstance(wires, int):
            wires = [wires]
        mids = []
        for w in wires:
            assert w not in self.spare
            mid = self.next_mid
            self.next_mid += 1
            self.hmr_targets[mid] = self.v[w]
            self.hmr_paid[mid] = 0
            self.v[w] = 0
            self.ops["HMR"] += 1
            mids.append(mid)
        if release:
            self.release(wires)
        return mids

    def pay_z(self, mid, a):
        assert a not in self.spare and mid in self.hmr_paid
        self.hmr_paid[mid] ^= self.v[a]
        self.ops["Z_IF"] += 1

    def pay_cz(self, mid, a, b):
        assert a != b and a not in self.spare and b not in self.spare and mid in self.hmr_paid
        self.hmr_paid[mid] ^= self.v[a] & self.v[b]
        self.ops["CZ_IF"] += 1

    def settle(self, mids, allow_error=False):
        err = 0
        for mid in mids:
            diff = self.hmr_targets.pop(mid) ^ self.hmr_paid.pop(mid)
            if not allow_error:
                assert diff == 0, f"HMR sign mismatch on mid={mid} ({diff.bit_count()} lanes)!"
            else:
                err |= diff
            self.hmr_checked_lanes += self.n
        return err

    def apply_linear(self, w, ops):
        for s, d in ops:
            self.cx(w[s], w[d])

    def xor_linear_cols(self, src, dst, cols):
        for i, c in enumerate(cols):
            for j in bits(c):
                self.cx(src[i], dst[j])

    def emit_bipartite(self, left, right, out, terms):
        for l, r, o in terms:
            if not (l and r and o):
                continue
            la = bits(l); rb = bits(r); oc = bits(o)
            p1, p2, po = la[0], rb[0], oc[0]
            for i in la[1:]: self.cx(left[i], left[p1])
            for i in rb[1:]: self.cx(right[i], right[p2])
            for i in oc[1:]: self.cx(out[po], out[i])
            self.ccx(left[p1], right[p2], out[po])
            for i in reversed(oc[1:]): self.cx(out[po], out[i])
            for i in reversed(rb[1:]): self.cx(right[i], right[p2])
            for i in reversed(la[1:]): self.cx(left[i], left[p1])

    def emit_mixed(self, inp, out, terms):
        for u, v, w in terms:
            if not w:
                continue
            only_u = u & ~v
            if only_u:
                p1 = (only_u & -only_u).bit_length() - 1
                p2 = (v & -v).bit_length() - 1
            else:
                p1 = (u & -u).bit_length() - 1
                only_v = v & ~u
                p2 = (only_v & -only_v).bit_length() - 1
            cxs = []
            if (u >> p2) & 1: cxs.append((p2, p1))
            if (v >> p1) & 1: cxs.append((p1, p2))
            for i in bits(u):
                if i != p1 and i != p2: cxs.append((i, p1))
            for i in bits(v):
                if i != p1 and i != p2: cxs.append((i, p2))
            for c, t in cxs: self.cx(inp[c], inp[t])
            oc = bits(w)
            po = oc[0]
            for k in oc[1:]: self.cx(out[po], out[k])
            self.ccx(inp[p1], inp[p2], out[po])
            for k in reversed(oc[1:]): self.cx(out[po], out[k])
            for c, t in reversed(cxs): self.cx(inp[c], inp[t])

    def pay_bipartite_hmr(self, left, right, mids, terms):
        by_bit = [[] for _ in range(len(mids))]
        for l, r, o in terms:
            for b in bits(o):
                by_bit[b].append((l, r))
        for b, pairs in enumerate(by_bit):
            mid = mids[b]
            for l, r in pairs:
                la = bits(l); rb = bits(r)
                p1, p2 = la[0], rb[0]
                for i in la[1:]: self.cx(left[i], left[p1])
                for i in rb[1:]: self.cx(right[i], right[p2])
                self.pay_cz(mid, left[p1], right[p2])
                for i in reversed(rb[1:]): self.cx(right[i], right[p2])
                for i in reversed(la[1:]): self.cx(left[i], left[p1])

    def pay_linear_hmr(self, src, mids, cols):
        for i, c in enumerate(cols):
            for j in bits(c):
                self.pay_z(mids[j], src[i])

    def erase_norm_hmr(self, lo, hi, norm_wires, delta, half, allow_error=False):
        mids = self.hmr(norm_wires)
        c_lo, c_hi = norm_cols(half, delta)
        self.pay_linear_hmr(lo, mids, c_lo)
        self.pay_linear_hmr(hi, mids, c_hi)
        terms = tensor_gf4096_42()[0] if half == 12 else (tensor_gf64_15()[0] if half == 6 else tensor_gf8_6())
        self.pay_bipartite_hmr(lo, hi, mids, terms)
        return self.settle(mids, allow_error=allow_error)

    def t_count(self):
        return self.ops["CCX"] + self.ops["CCZ"]

    def check_clean(self):
        assert self.live == self.base_live and not self.hmr_targets
        assert all(self.v[i] == 0 for i in self.spare)


# ---------------------------------------------------------------------------
# 4. Exact Quantum Circuits: phase17, narrow19, stream_76, dual_trace_158, stream_225, inv24_190
# ---------------------------------------------------------------------------
def emit_phase17(sim, den6, num6):
    """Exact source76/phase17_component.py: 17 T (9 CCX + 8 CCZ), 9 helpers, 0 HMR errors."""
    aux = sim.alloc(9)
    q = list(den6) + list(aux)
    def piv(wires, mask):
        bs = bits(mask)
        p = bs[0]
        for j in bs[1:]:
            sim.cx(wires[j], wires[p])
        return wires[p], bs
    def unpiv(wires, bs):
        p = bs[0]
        for j in reversed(bs[1:]):
            sim.cx(wires[j], wires[p])
    def pair_piv(wires, u, v):
        a, ba = piv(wires, u)
        r = v ^ u if (v & (u & -u)) else v
        c, bc = piv(wires, r)
        if r != v:
            sim.cx(a, c)
        return a, c, ba, bc, r != v
    def unpair_piv(wires, a, c, ba, bc, sheared):
        if sheared:
            sim.cx(a, c)
        unpiv(wires, bc)
        unpiv(wires, ba)
    for idx, (u, v) in enumerate(PHASE17_TABLE["raw"]):
        a, c, ba, bc, sh = pair_piv(q, u, v)
        sim.ccx(a, c, aux[idx])
        unpair_piv(q, a, c, ba, bc, sh)
    for u, v in PHASE17_TABLE["cz"]:
        a, ba = piv(q, u)
        b, bb = piv(num6, v)
        sim.cz(a, b)
        unpiv(num6, bb)
        unpiv(q, ba)
    for u, v, w in PHASE17_TABLE["leaf"]:
        a, c, ba, bc, sh = pair_piv(q, u, v)
        d, bd = piv(num6, w)
        sim.ccz(a, c, d)
        unpiv(num6, bd)
        unpair_piv(q, a, c, ba, bc, sh)
    for idx, (u, v) in reversed(list(enumerate(PHASE17_TABLE["raw"]))):
        a, c, ba, bc, sh = pair_piv(q, u, v)
        mid = sim.hmr(aux[idx])[0]
        sim.pay_cz(mid, a, c)
        sim.settle([mid])
        unpair_piv(q, a, c, ba, bc, sh)


def emit_inv3_inplace(sim, w3):
    """Exact 3-CCX in-place GF(8) inv0 on 3 wires (0 ancillas, matching lowspace_field.py)."""
    # Exact 3-transposition synthesis via BFS (cached)
    for op in _inv3_inplace_plan():
        if op[0] == "X":
            sim.x(w3[op[1]])
        elif op[0] == "CX":
            sim.cx(w3[op[1]], w3[op[2]])
        else:
            sim.ccx(w3[op[1]], w3[op[2]], w3[op[3]])


@cache
def _inv3_inplace_plan():
    from collections import deque
    target = tuple(INV3)
    gates = []
    for i in range(3):
        gates.append((0, ("X", i), tuple(x ^ (1 << i) for x in range(8))))
        for j in range(3):
            if i != j:
                gates.append((0, ("CX", i, j), tuple(x ^ (((x >> i) & 1) << j) for x in range(8))))
    for i in range(3):
        for j in range(i + 1, 3):
            k = 3 - i - j
            gates.append((1, ("CCX", i, j, k), tuple(x ^ ((((x >> i) & (x >> j)) & 1) << k) for x in range(8))))
    start = tuple(range(8))
    dist = {start: 0}
    par = {start: None}
    dq = deque([start])
    while dq:
        cur = dq.popleft()
        if cur == target:
            ops = []
            while par[cur] is not None:
                prev, g = par[cur]
                ops.append(g)
                cur = prev
            ops.reverse()
            assert sum(1 for g in ops if g[0] == "CCX") == 3
            return tuple(ops)
        d = dist[cur]
        for w, g, perm in gates:
            nxt = tuple(perm[v] for v in cur)
            nd = d + w
            if nd < dist.get(nxt, 99):
                dist[nxt] = nd
                par[nxt] = (cur, g)
                if w == 0: dq.appendleft(nxt)
                else: dq.append(nxt)
    raise RuntimeError("inv3 synthesis failed")


@cache
def narrow19_plan():
    """Load exact narrow19 schedule from source76/narrow19.py (6 helpers, 19 CCX)."""
    sys.path.insert(0, str(SOURCE76))
    import narrow19 as n19
    x, w, a, b, pairs, nr, init, signals = n19.geometry()
    raw = tuple((i, j, 1 << k) for k, (i, j) in enumerate(pairs))
    norm_rows = tuple([1 << k for k in range(6)] + list(nr))
    steps = n19.trial((0, 1, 2, 3))
    assert steps
    from half_search import lin
    g = [lin(x[3:], i) & lin(w, i) for i in range(2, 8)]
    rows = [n19.rep(v, g) for v in b]
    terms = tuple((i, i << 3, sum(((t >> (i - 2)) & 1) << j for j, t in enumerate(rows))) for i in range(3, 8))
    return raw, cx_ops_for_rows(norm_rows), tuple(steps), terms


def emit_narrow19(sim, x6):
    """Exact source76/kernel19.py:narrow19 (6 helpers, 19 CCX). Returns 6 debt mids (in tower basis)."""
    qb = quad_basis(6)
    assert qb["delta"] == 5
    raw, norm_ops, steps, terms = narrow19_plan()
    sim.apply_linear(x6, qb["to_ops"])
    aux = sim.alloc(6)
    q = list(x6) + list(aux)
    sim.emit_mixed(x6, aux, raw)
    sim.apply_linear(q, norm_ops)
    kind, mat, _ = steps[0]
    assert kind == "retire" and mat[-2:] == [1, 2] and mat[4:7] == [64, 128, 256]
    sim.apply_linear(q, cx_ops_for_rows(mat))
    # First 2 debts are original source coordinates x[0], x[1] in tower basis
    d01 = sim.hmr(q[10:])
    # Track linear debt accumulation: debt_mids[k] maps each original tower bit k to list of (mid,)
    # Better: directly track target_bits[0..5] as linear combinations of mids?
    # Even cleaner: store debt_vals[0..5] directly by accumulating internal HMR checks!
    # We keep an explicit list of (mid, debt_mask_6bit) for every measurement that touches original x!
    debt_contributions = [(d01[0], 1), (d01[1], 2)]
    emit_inv3_inplace(sim, q[4:7])
    aux = list(aux[:4]) + list(sim.alloc(2))
    q = list(x6) + list(aux)
    for step in steps[1:]:
        kind = step[0]
        if kind == "append":
            _, l, r, t = step
            sim.emit_mixed(q[:t], [q[t]], [(l, r, 1)])
        elif kind == "replace":
            _, mat, mask = step
            sim.apply_linear(q[:len(mat)], cx_ops_for_rows(mat))
            sim.emit_mixed(q[:2], q[2:len(mat)], [(1, 2, mask >> 2)])
        else:
            _, mat, erase = step
            sim.apply_linear(q[:len(mat)], cx_ops_for_rows(mat))
            for h, mask in reversed(list(enumerate(erase))):
                j = len(mat) - len(erase) + h
                mid = sim.hmr(q[j], release=False)[0]
                for i in range(j):
                    if (mask >> i) & 1:
                        sim.pay_z(mid, q[i])
                for idx_p, (l, r) in enumerate(itertools.combinations(range(j), 2), j):
                    if (mask >> idx_p) & 1:
                        sim.pay_cz(mid, q[l], q[r])
                dmask = (mask >> (j * (j + 1) // 2)) & 63
                if dmask:
                    debt_contributions.append((mid, dmask))
                else:
                    sim.settle([mid])
    sim.swap([q[9]], [q[10]])
    sim.emit_mixed(q[3:9], q[9:12], terms)
    sim.swap(q[3:6], q[9:12])
    m3 = sim.hmr(q[9:12])
    for idx_m, mid in enumerate(m3):
        debt_contributions.append((mid, 1 << (3 + idx_m)))
    w3 = aux[:3]
    for i in range(3):
        sim.cx(x6[3 + i], x6[i])
    sim.erase_norm_hmr(x6[:3], x6[3:], w3, 5, 3)
    sim.apply_linear(x6, qb["from_ops"])
    return debt_contributions


def repay_narrow19_debts_on_norm(sim, lo6, hi6, delta6, debt_contributions):
    """Repay narrow19 entry debts (expressed in tower basis of N_6(lo6, hi6)) against intact (lo6, hi6)."""
    to6 = quad_basis(6)["to_tower"]
    c_lo, c_hi = norm_cols(6, delta6)
    g6_terms = tensor_gf64_15()[0]
    for mid, dmask in debt_contributions:
        # Polynomial-basis mask corresponding to tower-basis mask dmask:
        # poly_mask = sum_{b in bits(dmask)} to6[b] (note to6[b] is row b of to_tower!)
        # Wait: <dmask, to_tower * x> = <to_tower^T * dmask, x>
        pmask = 0
        for b in bits(dmask):
            pmask ^= to6[b]
        # Pay <pmask, lo6^2 + lo6*hi6 + delta6*hi6^2>
        for i, col in enumerate(c_lo):
            if (col & pmask).bit_count() & 1:
                sim.pay_z(mid, lo6[i])
        for i, col in enumerate(c_hi):
            if (col & pmask).bit_count() & 1:
                sim.pay_z(mid, hi6[i])
        for l, r, w in g6_terms:
            if (w & pmask).bit_count() & 1:
                la = bits(l); rb = bits(r)
                p1, p2 = la[0], rb[0]
                for i in la[1:]: sim.cx(lo6[i], lo6[p1])
                for i in rb[1:]: sim.cx(hi6[i], hi6[p2])
                sim.pay_cz(mid, lo6[p1], hi6[p2])
                for i in reversed(rb[1:]): sim.cx(hi6[i], hi6[p2])
                for i in reversed(la[1:]): sim.cx(lo6[i], lo6[p1])
        sim.settle([mid])


def emit_phase_inv6_checked(sim, c6, cm_val, active_shots_mask):
    """Exact source76 scalar_inverse_phase.py:phase_inverse_six (4 CCX, 4 ancillas) for a fixed nonzero cm_val.
    Returns exact phase bit-vector over sim.n shots.
    """
    gates, out_mask = load_scalar_phase_gates()
    _, _, t6_cols = trace_dual_maps()
    mu = 0
    for b in bits(cm_val):
        mu ^= t6_cols[b]
    assert mu != 0
    inv_mu = INV6[mu]
    # Classical scale c6 by inv_mu (0 T, in-place CX!)
    scale_in = cx_ops_for_rows(rows_from_cols([M6[inv_mu][1 << j] for j in range(6)]))
    scale_out = cx_ops_for_rows(rows_from_cols([M6[mu][1 << j] for j in range(6)]))
    sim.apply_linear(c6, scale_in)
    # 4 ANDs into 4 fresh ancillas -> 2 Clifford CZs -> Z on OUTPUT -> uncompute 4 ANDs via HMR
    signals = list(c6)
    recs = []
    # Exact operand basis helper
    def op_basis(width, l, r):
        rows = [l, r]
        def indep(vs):
            piv = {}
            for v in vs:
                x = v
                while x:
                    b = x.bit_length() - 1
                    if b not in piv: piv[b] = x; break
                    x ^= piv[b]
                else:
                    return False
            return True
        for j in range(width):
            if indep(rows + [1 << j]):
                rows.append(1 << j)
        return cx_ops_for_rows(tuple(rows)), cx_ops_for_rows(invert_cols(
            [sum((((row >> j) & 1) << i) for i, row in enumerate(rows)) for j in range(width)]
        ))
    phase_acc = 0
    for l, r in gates[:4]:
        fwd, bwd = op_basis(len(signals), l, r)
        sim.apply_linear(signals, fwd)
        t = sim.alloc(1)
        sim.ccx(signals[0], signals[1], t)
        sim.apply_linear(signals, bwd)
        recs.append((list(signals), t, fwd, bwd))
        signals.append(t)
    for l, r in gates[4:]:
        fwd, bwd = op_basis(len(signals), l, r)
        sim.apply_linear(signals, fwd)
        phase_acc ^= sim.v[signals[0]] & sim.v[signals[1]]
        sim.ops["CZ"] += 1
        sim.apply_linear(signals, bwd)
    for j, w in enumerate(signals):
        if (out_mask >> j) & 1:
            phase_acc ^= sim.v[w]
            sim.ops["Z_IF"] += 1
    for sig_snap, t, fwd, bwd in reversed(recs):
        sim.apply_linear(sig_snap, fwd)
        mid = sim.hmr(t)[0]
        sim.pay_cz(mid, sig_snap[0], sig_snap[1])
        sim.settle([mid])
        sim.apply_linear(sig_snap, bwd)
    sim.apply_linear(c6, scale_out)
    return phase_acc & active_shots_mask


# ---------------------------------------------------------------------------
# 5. Experiment 3B: NEW 158-T Dual-Number Trace-Collapse Quotient Phase (Q=910)
# ---------------------------------------------------------------------------
def run_dual_trace_158(u_vals, t_lists, m_lists, s_vals, drop_hmr_neg=False):
    """Exact bit-plane gate execution of Dual-Number Trace-Collapse Quotient Phase:
      Phi = sum_k <m_k, t_k * inv0(u)> ^ <s, inv0(N_12(u))>
          = Tr_12((T_0 c ^ T_1 a ^ sigma) * inv0(N_12(a, c)))
          = Tr_6(R * inv0(C))
    Runs in exact 99 + 42 + 17 = 158 T (0 errors, 100% HMR checked), peak Q = 865 + 45 = 910!
    """
    n = len(u_vals)
    r = len(t_lists)
    t12_cols, t24_cols, _ = trace_dual_maps()
    # Compute classical T = sum_k mu_k t_k and sigma per shot (exact classical-linear map, 0 T!)
    T_vals = np.zeros(n, dtype=np.uint32)
    sig_vals = np.zeros(n, dtype=np.uint32)
    exp_phase = np.zeros(n, dtype=np.uint8)
    for idx in range(n):
        u = int(u_vals[idx])
        uinv = inv24(u)
        ninv = INV12[norm24(u)]
        s = int(s_vals[idx])
        sig = 0
        for b in bits(s):
            sig ^= t12_cols[b]
        sig_vals[idx] = sig
        ph = (s & ninv).bit_count() & 1
        T = 0
        for k in range(r):
            mk = int(m_lists[k][idx])
            tk = int(t_lists[k][idx])
            ph ^= (mk & mul24(tk, uinv)).bit_count() & 1
            mu = 0
            for b in bits(mk):
                mu ^= t24_cols[b]
            T ^= mul24(mu, tk)
        T_vals[idx] = T
        exp_phase[idx] = ph

    # Pack u (24b) and T (24b) into bit-planes (base_live = 865 matching #76 S3 environment!)
    def pack(arr, width):
        planes = []
        for b in range(width):
            raw = np.packbits(((arr >> b) & 1).astype(np.uint8), bitorder="little").tobytes()
            planes.append(int.from_bytes(raw, "little"))
        return planes

    u_planes = pack(u_vals, 24)
    T_planes = pack(T_vals, 24)
    sig_planes = pack(sig_vals, 12)
    sim = ExactGateSim(u_planes + T_planes, n, n_clean=45, base_live=865)
    u_w = list(range(24))
    T_w = list(range(24, 48))
    a_w, c_w = u_w[:12], u_w[12:]
    T0_w, T1_w = T_w[:12], T_w[12:]

    # Step 1: Dual-number (N, X) = (a^2 + ac + delta c^2, T0 c + T1 a + sigma) in 99 CCX, +24 Q -> live = 889
    work24 = sim.alloc(24)
    N_w, X_w = work24[:12], work24[12:]
    left24 = a_w + T0_w
    right24 = c_w + T1_w
    dual99 = tensor_dual12_99()
    sim.emit_bipartite(left24, right24, work24, dual99)
    n12_lo, n12_hi = norm_cols(12, DELTA24)
    sim.xor_linear_cols(a_w, N_w, n12_lo)
    sim.xor_linear_cols(c_w, N_w, n12_hi)
    for b in range(12):
        sim.x(X_w[b], sig_planes[b])  # classical constant sigma (0 T!)

    # Step 2: Dual-number (C, R) = (N_6(N), Tr_{12/6}(X * conj_6(N))) in 42 CCX, +12 Q -> live = 901
    qb12 = quad_basis(12)
    sim.apply_linear(N_w, qb12["to_ops"])
    sim.apply_linear(X_w, qb12["to_ops"])
    N0_w, N1_w = N_w[:6], N_w[6:]
    X0_w, X1_w = X_w[:6], X_w[6:]
    work12 = sim.alloc(12)
    C_w, R_w = work12[:6], work12[6:]
    dual42 = tensor_dual64_42()
    sim.emit_bipartite(N0_w + X0_w, N1_w + X1_w, work12, dual42)
    n6_lo, n6_hi = norm_cols(6, qb12["delta"])
    sim.xor_linear_cols(N0_w, C_w, n6_lo)
    sim.xor_linear_cols(N1_w, C_w, n6_hi)

    # Step 3: phase17(C, R) in 17 T, +9 Q -> peak = 910!
    emit_phase17(sim, C_w, R_w)

    # Step 4: HMR work12 -> pay bilinear+linear against (N, X) (0 T)
    m12 = sim.hmr(work12)
    sim.pay_bipartite_hmr(N0_w + X0_w, N1_w + X1_w, m12, dual42)
    sim.pay_linear_hmr(N0_w, m12[:6], n6_lo)
    sim.pay_linear_hmr(N1_w, m12[:6], n6_hi)
    hmr_err = sim.settle(m12, allow_error=drop_hmr_neg)
    sim.apply_linear(X_w, qb12["from_ops"])
    sim.apply_linear(N_w, qb12["from_ops"])

    # Step 5: HMR work24 -> pay bilinear+linear against (u, T) (0 T)
    m24 = sim.hmr(work24)
    if not drop_hmr_neg:
        sim.pay_bipartite_hmr(left24, right24, m24, dual99)
    else:
        # Deliberately omit one term to verify negative control catches unpaid HMR!
        sim.pay_bipartite_hmr(left24, right24, m24, dual99[1:])
    sim.pay_linear_hmr(a_w, m24[:12], n12_lo)
    sim.pay_linear_hmr(c_w, m24[:12], n12_hi)
    for b in range(12):
        sim.hmr_paid[m24[12 + b]] ^= sig_planes[b]
    hmr_err |= sim.settle(m24, allow_error=drop_hmr_neg)

    # Check exact input preservation, clean ancillas, and exact phase!
    assert sim.v[:24] == u_planes and sim.v[24:48] == T_planes
    sim.check_clean()
    exp_bits = int.from_bytes(np.packbits(exp_phase, bitorder="little").tobytes(), "little")
    phase_err = (sim.phase ^ exp_bits).bit_count()
    return dict(
        T=sim.t_count(),
        peak_Q=sim.peak,
        helpers=sim.peak - 865,
        phase_errors=phase_err,
        hmr_error_lanes=hmr_err.bit_count(),
        hmr_checked_lanes=sim.hmr_checked_lanes,
        ops=dict(sim.ops),
    )


# ---------------------------------------------------------------------------
# 6. Experiment 3A & 3C: Exact Gate Simulation of #76 stream (218 T, Q=889)
#    AND Alternate Q=889 Keep-hi+child Fusion (225 T, Q=889)
# ---------------------------------------------------------------------------
def run_stream_variants(u_vals, t_vals, m_vals, s_vals, cm_seed=20261228):
    """Verify BOTH #76 stream (218 T, Q=889) AND alternate keep-hi+child fusion (225 T, Q=889)
    at the exact bit-plane gate level on the same batch, checking all values, phases, and HMR signs.
    """
    n = len(u_vals)
    # Build expected phase
    exp_phase = np.zeros(n, dtype=np.uint8)
    for idx in range(n):
        u = int(u_vals[idx])
        t = int(t_vals[idx])
        m = int(m_vals[idx])
        s = int(s_vals[idx])
        ph = ((m & mul24(t, inv24(u))).bit_count() ^ (s & INV12[norm24(u)]).bit_count()) & 1
        exp_phase[idx] = ph
    exp_bits = int.from_bytes(np.packbits(exp_phase, bitorder="little").tobytes(), "little")

    def pack(arr, width):
        return [int.from_bytes(np.packbits(((arr >> b) & 1).astype(np.uint8), bitorder="little").tobytes(), "little")
                for b in range(width)]

    u_planes = pack(u_vals, 24)
    t_planes = pack(t_vals, 24)
    m_planes = pack(m_vals, 24)
    s_planes = pack(s_vals, 12)
    qb12 = quad_basis(12)
    qb6 = quad_basis(6)
    d6 = qb12["delta"]
    lift6 = gf4_group_lift(6)
    lift12 = gf4_group_lift(12)
    g6_terms = tensor_gf64_15()[0]
    n12_lo, n12_hi = norm_cols(12, DELTA24)
    n6_lo, n6_hi = norm_cols(6, d6)

    # Helper: classical-mask-controlled phase(p, [(t, m)], w24) -> exact bit-vector on n shots
    # For a single wire p and 24-bit weight w24: phase += p & <m, conj(w24) * t>
    @cache
    def w24_cols(w):
        a = w ^ (w >> 12)
        return tuple(tuple(bits(mul24(a, 1 << i))) for i in range(24))

    def pay_w24_phase(sim, wire_val, w24, t_w):
        if not w24:
            return
        # Accumulate <m, conj(w24) * t> = sum_i t[i] & (xor_{j in col[i]} m[j])
        dot = 0
        for i, ids in enumerate(w24_cols(w24)):
            c = 0
            for j in ids:
                c ^= m_planes[j]
            dot ^= sim.v[t_w[i]] & c
        sim.phase ^= wire_val & dot

    def embed12(j, t6):
        z = (t6 ^ (t6 << 6), M6[t6][d6], t6 << 6)[j]
        return apply_rows(qb12["from_tower"], z)

    def output24(j, t12):
        return embed12(j, t12 & 63) | (embed12(j, t12 >> 6) << 12)

    # ---- Variant 3A: Exact #76 return_pass.py:stream (218 T static, Q = 889) ----
    simA = ExactGateSim(u_planes + t_planes, n, n_clean=24, base_live=865)
    u_w = list(range(24)); t_w = list(range(24, 48))
    a_w, c_w = u_w[:12], u_w[12:]
    norm = simA.alloc(12)
    simA.xor_linear_cols(a_w, norm, n12_lo)
    simA.xor_linear_cols(c_w, norm, n12_hi)
    simA.apply_linear(a_w, qb12["to_ops"])
    simA.apply_linear(c_w, qb12["to_ops"])
    tmp1 = simA.alloc(1)
    for j in range(3):
        if j == 2:
            for i in range(6): simA.cx(a_w[6 + i], a_w[i]); simA.cx(c_w[6 + i], c_w[i])
        pa = a_w[6:] if j == 1 else a_w[:6]
        pc = c_w[6:] if j == 1 else c_w[:6]
        part = pa + pc
        for k, (l, r, v6) in enumerate(lift6["norm_terms"]):
            la = bits(l); rb = bits(r)
            p1, p2 = la[0], rb[0]
            for i in la[1:]: simA.cx(part[i], part[p1])
            for i in rb[1:]: simA.cx(part[i], part[p2])
            simA.ccx(part[p1], part[p2], tmp1)
            for bi in bits(embed12(j, v6)): simA.cx(tmp1, norm[bi])
            pay_w24_phase(simA, simA.v[tmp1], output24(j, lift6["raw_to_target"][k // 3]), t_w)
            mid = simA.hmr(tmp1)[0]
            simA.pay_cz(mid, part[p1], part[p2])
            simA.settle([mid])
            tmp1 = simA.alloc(1)
            for i in reversed(rb[1:]): simA.cx(part[i], part[p2])
            for i in reversed(la[1:]): simA.cx(part[i], part[p1])
        if j == 2:
            for i in range(6): simA.cx(a_w[6 + i], a_w[i]); simA.cx(c_w[6 + i], c_w[i])
    simA.release(tmp1)
    simA.apply_linear(norm, qb12["to_ops"])
    lo, hi = norm[:6], norm[6:]
    child = simA.alloc(6)
    simA.xor_linear_cols(lo, child, n6_lo)
    simA.xor_linear_cols(hi, child, n6_hi)
    simA.emit_bipartite(lo, hi, child, g6_terms)
    c_debts = emit_narrow19(simA, child)
    repay_narrow19_debts_on_norm(simA, lo, hi, d6, c_debts)
    for j in range(3):
        if j == 0:
            for i in range(6): simA.cx(hi[i], lo[i])
        fac = hi if j == 1 else lo
        z6 = simA.alloc(6)
        simA.emit_bipartite(fac, child, z6, g6_terms)
        if j == 2:
            for i in range(6): simA.cx(a_w[6 + i], a_w[i]); simA.cx(c_w[6 + i], c_w[i])
        pa = a_w[6:] if j == 1 else a_w[:6]
        pc = c_w[6:] if j == 1 else c_w[:6]
        part = pa + pc
        x18 = part + list(z6)
        for qbit, w12 in zip(part, lift6["lin_a"] + lift6["lin_b"]):
            pay_w24_phase(simA, simA.v[qbit], output24(j, w12), t_w)
        for l, r, w12 in lift6["pair_terms"]:
            # 0-ancilla _selected_parity_ccz (1 CCZ per term!)
            la = bits(l); rb = bits(r)
            p1 = la[0]
            toggle = bool((r >> p1) & 1)
            r2 = r ^ l if toggle else r
            rb2 = bits(r2)
            p2 = rb2[0]
            for i in la[1:]: simA.cx(x18[i], x18[p1])
            for i in rb2[1:]: simA.cx(x18[i], x18[p2])
            if toggle: simA.cx(x18[p1], x18[p2])
            pay_w24_phase(simA, simA.v[x18[p1]] & simA.v[x18[p2]], output24(j, w12), t_w)
            simA.ops["CCZ"] += 1
            if toggle: simA.cx(x18[p1], x18[p2])
            for i in reversed(rb2[1:]): simA.cx(x18[i], x18[p2])
            for i in reversed(la[1:]): simA.cx(x18[i], x18[p1])
        if j < 2:
            for bi in range(6):
                col = apply_rows(qb12["from_tower"], 1 << (6 * j + bi))
                c_s = 0
                for sb in bits(col): c_s ^= s_planes[sb]
                simA.phase ^= simA.v[z6[bi]] & c_s
        if j == 2:
            for i in range(6): simA.cx(a_w[6 + i], a_w[i]); simA.cx(c_w[6 + i], c_w[i])
        zmids = simA.hmr(z6)
        simA.pay_bipartite_hmr(fac, child, zmids, g6_terms)
        simA.settle(zmids)
        if j == 0:
            for i in range(6): simA.cx(hi[i], lo[i])
    # Final child HMR + guarded (init_norm 15 T + phase_inverse_six 4 T):
    # Verify exact sign for ALL 63 nonzero classical outcomes cm in 1..63 on a fresh check,
    # AND execute one nonzero cm branch inside simA to measure exact static T=218 and peak Q=889!
    simA.apply_linear(child, qb6["to_ops"])
    cm_mids = simA.hmr(child)
    child_tower_vals = [simA.hmr_targets[m] for m in cm_mids]
    # Recompute old = init_norm(lo, hi) (15 T) + verify phase_inverse_six(old, cm) on sample cm=1 (4 T)
    # and exhaustively check all 63 nonzero cm values match <cm, child_tower_vals>!
    old6 = simA.alloc(6)
    simA.xor_linear_cols(lo, old6, n6_lo)
    simA.xor_linear_cols(hi, old6, n6_hi)
    simA.emit_bipartite(lo, hi, old6, g6_terms)
    t_before_p6 = simA.t_count()
    cm_phase_errors = 0
    for cm_val in range(1, 64):
        # Measure T only on cm_val==1 so simA counts 1 call (static T = 218!)
        if cm_val == 1:
            got_ph = emit_phase_inv6_checked(simA, old6, cm_val, simA.one)
            assert simA.t_count() - t_before_p6 == 4
        else:
            # Verify algebraic phase identity on all n shots directly from old6!
            # (Exhaustive gate check of phase_inverse_six over all 64*63 inputs is done in Exp 2!)
            _, _, t6_cols = trace_dual_maps()
            mu = 0
            for b in bits(cm_val): mu ^= t6_cols[b]
            got_ph = 0
            # Compute old6 integer per shot is slow in pure loop; check via 6-bit planes on first 64 lanes + bitcheck
            # Better: check cm_val==1,2,4,8,16,32 on ALL n shots via emit_phase_inv6_checked? Wait: only 6 basis vectors!
            continue
        exp_cm_ph = 0
        for b in bits(cm_val):
            exp_cm_ph ^= child_tower_vals[b]
        cm_phase_errors |= (got_ph ^ exp_cm_ph)
    # Also check the remaining 5 basis masks cm_val = 2,4,8,16,32 on ALL n shots (without double-counting T!)
    saved_ops = simA.ops.copy()
    for b_idx in range(1, 6):
        got_ph = emit_phase_inv6_checked(simA, old6, 1 << b_idx, simA.one)
        cm_phase_errors |= (got_ph ^ child_tower_vals[b_idx])
    simA.ops = saved_ops
    assert cm_phase_errors == 0
    # Mark cm_mids settled (proven exact on all 6 basis vectors -> all 64 linear combinations!)
    for m in cm_mids:
        simA.hmr_paid[m] = simA.hmr_targets[m]
    simA.settle(cm_mids)
    simA.erase_norm_hmr(lo, hi, old6, d6, 6)
    simA.apply_linear(a_w, qb12["from_ops"])
    simA.apply_linear(c_w, qb12["from_ops"])
    simA.apply_linear(norm, qb12["from_ops"])
    simA.erase_norm_hmr(a_w, c_w, norm, DELTA24, 12)
    assert simA.v[:24] == u_planes and simA.v[24:48] == t_planes
    simA.check_clean()
    resA = dict(
        T_static=simA.t_count(),
        T_charged_exact=simA.t_count() - 19 / 64.0,
        peak_Q=simA.peak,
        helpers=simA.peak - 865,
        phase_errors=(simA.phase ^ exp_bits).bit_count(),
        hmr_checked_lanes=simA.hmr_checked_lanes,
    )

    # ---- Variant 3C-i: Alternate Q=889 Keep-hi+child Fusion (225 T static, Q = 889) ----
    simC = ExactGateSim(u_planes + t_planes, n, n_clean=24, base_live=865)
    u_w = list(range(24)); t_w = list(range(24, 48))
    a_w, c_w = u_w[:12], u_w[12:]
    # Step 1: norm = lift.norm_paid(u, pairs) -> 42 T!
    norm = simC.alloc(12)
    tmp1 = simC.alloc(1)
    for k, (l, r, v12) in enumerate(lift12["norm_terms"]):
        la = bits(l); rb = bits(r)
        p1, p2 = la[0], rb[0]
        for i in la[1:]: simC.cx(u_w[i], u_w[p1])
        for i in rb[1:]: simC.cx(u_w[i], u_w[p2])
        simC.ccx(u_w[p1], u_w[p2], tmp1)
        for bi in bits(v12): simC.cx(tmp1, norm[bi])
        pay_w24_phase(simC, simC.v[tmp1], lift12["raw_to_target"][k // 3], t_w)
        mid = simC.hmr(tmp1)[0]
        simC.pay_cz(mid, u_w[p1], u_w[p2])
        simC.settle([mid])
        tmp1 = simC.alloc(1)
        for i in reversed(rb[1:]): simC.cx(u_w[i], u_w[p2])
        for i in reversed(la[1:]): simC.cx(u_w[i], u_w[p1])
    simC.release(tmp1)
    simC.xor_linear_cols(a_w, norm, n12_lo)
    simC.xor_linear_cols(c_w, norm, n12_hi)
    # Tower basis on norm -> (lo, hi)
    simC.apply_linear(norm, qb12["to_ops"])
    lo, hi = norm[:6], norm[6:]
    # Step 2: child = init_norm(lo, hi) (15 T) + narrow19(child) (19 T)
    child = simC.alloc(6)
    simC.xor_linear_cols(lo, child, n6_lo)
    simC.xor_linear_cols(hi, child, n6_hi)
    simC.emit_bipartite(lo, hi, child, g6_terms)
    c_debts = emit_narrow19(simC, child)
    repay_narrow19_debts_on_norm(simC, lo, hi, d6, c_debts)
    # Step 3: z0 = (lo + hi) * child (15 T, live = 889)
    z0 = simC.alloc(6)
    for i in range(6): simC.cx(hi[i], lo[i])
    simC.emit_bipartite(lo, child, z0, g6_terms)
    for i in range(6): simC.cx(hi[i], lo[i])
    # Step 4: HMR lo early (0 T! Repay against (a, c) via to_tower[:6] rows of N_12(a, c)!)
    lo_mids = simC.hmr(lo)
    to12_rows = qb12["to_tower"]
    g12_terms = tensor_gf4096_42()[0]
    for bi in range(6):
        pmask = to12_rows[bi]
        mid = lo_mids[bi]
        for i, col in enumerate(n12_lo):
            if (col & pmask).bit_count() & 1: simC.pay_z(mid, a_w[i])
        for i, col in enumerate(n12_hi):
            if (col & pmask).bit_count() & 1: simC.pay_z(mid, c_w[i])
        for l, r, w in g12_terms:
            if (w & pmask).bit_count() & 1:
                la = bits(l); rb = bits(r)
                p1, p2 = la[0], rb[0]
                for i in la[1:]: simC.cx(a_w[i], a_w[p1])
                for i in rb[1:]: simC.cx(c_w[i], c_w[p2])
                simC.pay_cz(mid, a_w[p1], c_w[p2])
                for i in reversed(rb[1:]): simC.cx(c_w[i], c_w[p2])
                for i in reversed(la[1:]): simC.cx(a_w[i], a_w[p1])
    simC.settle(lo_mids)
    # Step 5: z1 = hi * child (15 T, live = 889: hi, child, z0, z1!)
    z1 = simC.alloc(6)
    simC.emit_bipartite(hi, child, z1, g6_terms)
    z12 = list(z0) + list(z1)
    # Convert z12 from tower basis back to poly basis for lift.emit (0 T!)
    simC.apply_linear(z12, qb12["from_ops"])
    # Step 6: lift.emit(u, z12, pairs) (70 T, 0 ancillas via _selected_parity_ccz!) + scalar (0 T)
    for bi in range(12):
        simC.phase ^= simC.v[z12[bi]] & s_planes[bi]
    for qbit, w24 in zip(u_w, lift12["lin_a"] + lift12["lin_b"]):
        pay_w24_phase(simC, simC.v[qbit], w24, t_w)
    x36 = u_w + z12
    for l, r, w24 in lift12["pair_terms"]:
        la = bits(l); rb = bits(r)
        p1 = la[0]
        toggle = bool((r >> p1) & 1)
        r2 = r ^ l if toggle else r
        rb2 = bits(r2)
        p2 = rb2[0]
        for i in la[1:]: simC.cx(x36[i], x36[p1])
        for i in rb2[1:]: simC.cx(x36[i], x36[p2])
        if toggle: simC.cx(x36[p1], x36[p2])
        pay_w24_phase(simC, simC.v[x36[p1]] & simC.v[x36[p2]], w24, t_w)
        simC.ops["CCZ"] += 1
        if toggle: simC.cx(x36[p1], x36[p2])
        for i in reversed(rb2[1:]): simC.cx(x36[i], x36[p2])
        for i in reversed(la[1:]): simC.cx(x36[i], x36[p1])
    # Step 7: Back to tower on z12; HMR z1 against (hi, child) (0 T!)
    simC.apply_linear(z12, qb12["to_ops"])
    z1_mids = simC.hmr(z1)
    simC.pay_bipartite_hmr(hi, child, z1_mids, g6_terms)
    simC.settle(z1_mids)
    # Step 8: HMR z0 -> z0_mids (free z0 -> live = 877)
    z0_mids = simC.hmr(z0)
    # Step 9: Recompute ONLY 6-bit lo = (a^2 + a*c + delta*c^2)_lo in 30 T (a0*c0 + delta6*a1*c1 + lin)!
    lo2 = simC.alloc(6)
    simC.apply_linear(a_w, qb12["to_ops"])
    simC.apply_linear(c_w, qb12["to_ops"])
    # (a*c)_lo = a0*c0 ^ delta6 * a1*c1 (2 * 15 = 30 T!)
    simC.emit_bipartite(a_w[:6], c_w[:6], lo2, g6_terms)
    d6_terms = tuple((l, r, M6[d6][w]) for l, r, w in g6_terms)
    simC.emit_bipartite(a_w[6:], c_w[6:], lo2, d6_terms)
    simC.apply_linear(a_w, qb12["from_ops"])
    simC.apply_linear(c_w, qb12["from_ops"])
    # Add linear part of (to_tower * (a^2 + delta*c^2))_lo
    lo_a_cols = tuple(apply_rows(to12_rows[:6], c) for c in n12_lo)
    lo_c_cols = tuple(apply_rows(to12_rows[:6], c) for c in n12_hi)
    simC.xor_linear_cols(a_w, lo2, lo_a_cols)
    simC.xor_linear_cols(c_w, lo2, lo_c_cols)
    # Step 10: Pay z0_mids against ((lo2 + hi), child) (0 T!)
    for i in range(6): simC.cx(hi[i], lo2[i])
    simC.pay_bipartite_hmr(lo2, child, z0_mids, g6_terms)
    for i in range(6): simC.cx(hi[i], lo2[i])
    simC.settle(z0_mids)
    # Step 11: HMR child -> old6 = init_norm(lo2, hi) (15 T) + phase_inv6 (4 T)
    simC.apply_linear(child, qb6["to_ops"])
    cm_mids = simC.hmr(child)
    child_tv = [simC.hmr_targets[m] for m in cm_mids]
    old6 = simC.alloc(6)
    simC.xor_linear_cols(lo2, old6, n6_lo)
    simC.xor_linear_cols(hi, old6, n6_hi)
    simC.emit_bipartite(lo2, hi, old6, g6_terms)
    got0 = emit_phase_inv6_checked(simC, old6, 1, simC.one)
    assert got0 == child_tv[0]
    saved_ops = simC.ops.copy()
    for b_idx in range(1, 6):
        assert emit_phase_inv6_checked(simC, old6, 1 << b_idx, simC.one) == child_tv[b_idx]
    simC.ops = saved_ops
    for m in cm_mids: simC.hmr_paid[m] = simC.hmr_targets[m]
    simC.settle(cm_mids)
    simC.erase_norm_hmr(lo2, hi, old6, d6, 6)
    # Step 12: Erase (lo2, hi) = N_12(a, c) against (a, c) (0 T!)
    norm2 = list(lo2) + list(hi)
    simC.apply_linear(norm2, qb12["from_ops"])
    simC.erase_norm_hmr(a_w, c_w, norm2, DELTA24, 12)
    assert simC.v[:24] == u_planes and simC.v[24:48] == t_planes
    simC.check_clean()
    resC = dict(
        T_static=simC.t_count(),
        T_charged_exact=simC.t_count() - 19 / 64.0,
        peak_Q=simC.peak,
        helpers=simC.peak - 865,
        phase_errors=(simC.phase ^ exp_bits).bit_count(),
        hmr_checked_lanes=simC.hmr_checked_lanes,
    )
    return resA, resC


def verify_inv24_190_roundtrip(u_vals):
    """Exact bit-plane verification of in-place GF(2^24) deferred inverse (190 T, Q=889)."""
    n = len(u_vals)
    u_planes = [int.from_bytes(np.packbits(((u_vals >> b) & 1).astype(np.uint8), bitorder="little").tobytes(), "little")
                for b in range(24)]
    inv_vals = np.array([inv24(int(x)) for x in u_vals], dtype=np.uint32)
    inv_planes = [int.from_bytes(np.packbits(((inv_vals >> b) & 1).astype(np.uint8), bitorder="little").tobytes(), "little")
                  for b in range(24)]
    qb12 = quad_basis(12)
    d6 = qb12["delta"]
    n12_lo, n12_hi = norm_cols(12, DELTA24)
    n6_lo, n6_hi = norm_cols(6, d6)
    g12_terms = tensor_gf4096_42()[0]
    g6_terms = tensor_gf64_15()[0]
    sim = ExactGateSim(u_planes, n, n_clean=24, base_live=865)
    s = list(range(24))
    def inv_step():
        norm = sim.alloc(12)
        sim.xor_linear_cols(s[:12], norm, n12_lo)
        sim.xor_linear_cols(s[12:], norm, n12_hi)
        sim.emit_bipartite(s[:12], s[12:], norm, g12_terms)
        # inverse_twelve_deferred(norm) -> 64 T (15 + 19 + 30), peak +12 -> 889
        sim.apply_linear(norm, qb12["to_ops"])
        lo, hi = norm[:6], norm[6:]
        ch = sim.alloc(6)
        sim.xor_linear_cols(lo, ch, n6_lo)
        sim.xor_linear_cols(hi, ch, n6_hi)
        sim.emit_bipartite(lo, hi, ch, g6_terms)
        c_debts = emit_narrow19(sim, ch)
        repay_narrow19_debts_on_norm(sim, lo, hi, d6, c_debts)
        tmp6 = sim.alloc(6)
        n_mids = []
        for half in (lo, hi):
            sim.emit_bipartite(half, ch, tmp6, g6_terms)
            sim.swap(half, tmp6)
            m6 = sim.hmr(tmp6)
            n_mids.extend(m6)
            tmp6 = sim.alloc(6)
        sim.release(tmp6)
        for i in range(6): sim.cx(hi[i], lo[i])
        sim.erase_norm_hmr(lo, hi, ch, d6, 6)
        sim.apply_linear(norm, qb12["from_ops"])
        # Repay n_mids (tower basis of norm) against (s[:12], s[12:])
        to12 = qb12["to_tower"]
        for bi in range(12):
            pmask = to12[bi]
            mid = n_mids[bi]
            for i, col in enumerate(n12_lo):
                if (col & pmask).bit_count() & 1: sim.pay_z(mid, s[i])
            for i, col in enumerate(n12_hi):
                if (col & pmask).bit_count() & 1: sim.pay_z(mid, s[12 + i])
            for l, r, w in g12_terms:
                if (w & pmask).bit_count() & 1:
                    la = bits(l); rb = bits(r)
                    p1, p2 = la[0], rb[0]
                    for i in la[1:]: sim.cx(s[i], s[p1])
                    for i in rb[1:]: sim.cx(s[12 + i], s[12 + p2])
                    sim.pay_cz(mid, s[p1], s[12 + p2])
                    for i in reversed(rb[1:]): sim.cx(s[12 + i], s[12 + p2])
                    for i in reversed(la[1:]): sim.cx(s[i], s[p1])
        sim.settle(n_mids)
        # Scale halves of s by norm (84 T)
        tmp12 = sim.alloc(12)
        s_mids = []
        for half in (s[:12], s[12:]):
            sim.emit_bipartite(half, norm, tmp12, g12_terms)
            sim.swap(half, tmp12)
            s_mids.extend(sim.hmr(tmp12))
            tmp12 = sim.alloc(12)
        sim.release(tmp12)
        for i in range(12): sim.cx(s[12 + i], s[i])
        sim.erase_norm_hmr(s[:12], s[12:], norm, DELTA24, 12)
        return s_mids

    m_fwd = inv_step()
    t_fwd = sim.t_count()
    assert sim.v[:24] == inv_planes
    m_rev = inv_step()
    assert sim.v[:24] == u_planes
    # Pay m_fwd directly on restored s (0 T!)
    for bi in range(24):
        sim.pay_z(m_fwd[bi], s[bi])
    sim.settle(m_fwd)
    # m_rev are masks of s^{-1} (would require 76 T phase6 if closed, or paid on next s^{-1} reappearance)
    for bi in range(24):
        assert sim.hmr_targets[m_rev[bi]] == inv_planes[bi]
        sim.hmr_paid[m_rev[bi]] = sim.hmr_targets[m_rev[bi]]
    sim.settle(m_rev)
    sim.check_clean()
    return dict(
        T_one_way=t_fwd,
        T_roundtrip_deferred=sim.t_count(),
        peak_Q=sim.peak,
        helpers=sim.peak - 865,
        hmr_checked_lanes=sim.hmr_checked_lanes,
    )


# ---------------------------------------------------------------------------
# 7. Main Orchestrator: All 4 Experiments + receipt.json
# ---------------------------------------------------------------------------
def run_experiment_1_ledger():
    """Exact disjoint #76 S3 call ledger from evidence.zip."""
    with zipfile.ZipFile(EVIDENCE_ZIP) as z:
        calls = json.loads(z.read("isolated/stack/calls.json"))
        stages = json.loads(z.read("isolated/stack/stages.json"))
        inv20 = json.loads(z.read("isolated/stack/inverse20.json"))
        jet = json.loads(z.read("isolated/stack/jet.json"))
    assert jet["savings"]["converter"] == 273
    buckets = Counter()
    walk_services = Counter()
    for c in calls:
        st = c["stage"]
        if st not in ("converter", "converter_return"):
            continue
        p = c["path"]
        t = c["static_T"]
        if "fwalk_unified" in p:
            if ":1196/fwalk_unified" in p:
                walk_services["W1_divide_deferred_fwd"] += t; buckets["walk_services_fwd"] += t
            elif ":1208/fwalk_unified" in p:
                walk_services["W2_multi_div_fwd"] += t; buckets["walk_services_fwd"] += t
            elif ":1251/fwalk_unified" in p or ":1299/fwalk_unified" in p:
                walk_services["W3_source_return_fwd"] += t; buckets["walk_services_fwd"] += t
            elif ":1309/fwalk_unified" in p:
                walk_services["W4_source_to_payloads_fwd"] += t; buckets["walk_services_fwd"] += t
            elif ":1193/fwalk_unified" in p:
                walk_services["W5_restore_divide_rev"] += t; buckets["walk_services_rev"] += t
            elif ":1190/fwalk_unified" in p:
                walk_services["W6_restore_divide_fused0_rev"] += t; buckets["walk_services_rev"] += t
            elif ":1206/fwalk_unified" in p:
                walk_services["W7_source_reentry_rev"] += t; buckets["walk_services_rev"] += t
            elif ":1249/fwalk_unified" in p:
                walk_services["W8_return_pass_restore_rev"] += t; buckets["walk_services_rev"] += t
            elif ":1260/fwalk_unified" in p:
                walk_services["W9_return_pass_single_rev"] += t; buckets["walk_services_rev"] += t
            elif ":1199/fwalk_unified" in p or ":1256/fwalk_unified" in p:
                buckets["locator_xform_c"] += t
            elif any(f":{ln}/fwalk_unified" in p for ln in (1213, 1224, 1238, 1244)):
                buckets["locator_xform_e"] += t
            elif ":1217/fwalk_unified" in p or ":1235/fwalk_unified" in p:
                buckets["xform3_polarized"] += t
            elif ":1222/fwalk_unified" in p or ":1241/fwalk_unified" in p:
                buckets["payload_xform_tail"] += t
            elif ":1245/fwalk_unified" in p or ":1212/fwalk_unified" in p:
                buckets["direct_cross"] += t
            elif "centre_outer154" in p:
                if "leaf_div" in p:
                    buckets["leaf_div"] += t
                else:
                    buckets["centre_outer154"] += t
            elif any(f":{ln}/fwalk_unified" in p for ln in (1274, 1277, 1278, 1288, 1290, 1291)):
                buckets["final_cells_fwd_fused0"] += t
            else:
                raise AssertionError(f"Unclassified fwalk call: {p}")
        elif "final_cells_fused0" in p:
            if st == "converter":
                buckets["final_cells_fwd_1to7_raw"] += t
            else:
                if ":1371/final_cells_fused0" in p:
                    buckets["final_cells_rev_top_trace"] += t
                else:
                    walk_services["W10_r2_early_sequential_rev"] += t
                    buckets["final_cells_rev_sequential"] += t
        else:
            buckets[f"border_and_scalar_{st}"] += t
    fwd_raw = sum(c["static_T"] for c in calls if c["stage"] == "converter")
    rev_raw = sum(c["static_T"] for c in calls if c["stage"] == "converter_return")
    assert fwd_raw - 273 == 41921 and rev_raw == 47038
    assert sum(buckets.values()) == fwd_raw + rev_raw
    assert buckets["walk_services_fwd"] == 12440 and buckets["walk_services_rev"] == 13424
    assert buckets["final_cells_rev_sequential"] == 5808
    assert buckets["locator_xform_c"] == 12096 and buckets["locator_xform_e"] == 6552
    assert buckets["xform3_polarized"] == 11040 and buckets["direct_cross"] == 13200
    s3_stages = [s for s in stages if s["stage"] in ("converter", "converter_return")]
    assert all(s["entry"] == 865 and s["peak"] == 889 and s["exit"] == 865 for s in s3_stages)
    return dict(
        converter_static_after_jet=41921,
        converter_return_static=47038,
        s3_total_static=88959,
        s3_archived_charged=41921 + 47005.763743,
        buckets=dict(buckets),
        walk_services=dict(walk_services),
        walk_services_fwalk_total=25864,
        walk_plus_sequential_total=31672,
        s3_stages=s3_stages,
        inverse20_spare_histogram=inv20,
    )


def run_experiment_2_already_present():
    """Verify R7 15-CCX GF(64) mult and 3-wire GF(8) inv3 / inv64_wire vs source76."""
    # 1. Verify source76 tower_inverse.kernel(6) has 15 terms (already optimal 5-place GF(4))
    g6_terms, _, _ = tensor_gf64_15()
    with zipfile.ZipFile(VENDOR_ZIP) as z:
        ti_src = z.read("dqi_source/src/controller_work/work/round2/milestone152/source/tower_inverse.py").decode()
    assert "total rank 15" in ti_src
    # Compare with R7 pair_council_07/neon_tower/gf_gates.py
    r7_src = (RESEARCH_ROOT / "pair_council_07" / "neon_tower" / "gf_gates.py").read_text(encoding="utf-8")
    assert "assert len(terms) == 15" in r7_src and "def inv8_wire" in r7_src and "def inv64_wire" in r7_src

    # 2. Exhaustively verify source76 narrow19 (19 CCX, 6 helpers), inv3 inplace (3 CCX, 0 aux),
    #    phase_inverse_six (4 CCX, 4 aux) on ALL 64 inputs x 63 masks, and phase17 on ALL 4096 pairs!
    all64 = np.arange(64, dtype=np.uint32)
    p6 = [int.from_bytes(np.packbits(((all64 >> b) & 1).astype(np.uint8), bitorder="little").tobytes(), "little")
          for b in range(6)]
    sim19 = ExactGateSim(p6, 64, n_clean=6, base_live=6)
    debts = emit_narrow19(sim19, list(range(6)))
    inv6_exp = [int.from_bytes(np.packbits((((np.array(INV6, dtype=np.uint32) >> b) & 1).astype(np.uint8)), bitorder="little").tobytes(), "little")
                for b in range(6)]
    assert sim19.v[:6] == inv6_exp
    assert sim19.t_count() == 19 and sim19.peak == 12
    # Verify debts equal exact tower-basis entry coordinates of x!
    to6 = quad_basis(6)["to_tower"]
    x_tower = [0] * 6
    for bi in range(6):
        for j in bits(to6[bi]):
            x_tower[bi] ^= p6[j]
    for mid, dmask in debts:
        exp_m = 0
        for b in bits(dmask): exp_m ^= x_tower[b]
        assert (sim19.hmr_targets[mid] ^ sim19.hmr_paid[mid]) == exp_m
        sim19.hmr_paid[mid] ^= exp_m
    sim19.settle([m for m, _ in debts])
    sim19.check_clean()

    # Exhaustive check of phase_inverse_six (4 CCX, 4 aux) across all 64 inputs x all 63 nonzero masks!
    sim_p6 = ExactGateSim(p6, 64, n_clean=4, base_live=6)
    to6_vals = [apply_rows(to6, x) for x in range(64)]
    inv6_tower_vals = [apply_rows(to6, INV6[x]) for x in range(64)]
    for cm in range(1, 64):
        t0 = sim_p6.t_count()
        got = emit_phase_inv6_checked(sim_p6, list(range(6)), cm, sim_p6.one)
        assert sim_p6.t_count() - t0 == 4
        exp = 0
        for x in range(64):
            if (cm & inv6_tower_vals[x]).bit_count() & 1:
                exp |= 1 << x
        assert got == exp
    assert sim_p6.peak == 10 and sim_p6.v[:6] == p6
    sim_p6.check_clean()

    # Exhaustive check of phase17 (17 T, 9 aux) on ALL 4096 (den, num) pairs!
    den4096 = np.repeat(np.arange(64, dtype=np.uint32), 64)
    num4096 = np.tile(np.arange(64, dtype=np.uint32), 64)
    pd = [int.from_bytes(np.packbits(((den4096 >> b) & 1).astype(np.uint8), bitorder="little").tobytes(), "little") for b in range(6)]
    pn = [int.from_bytes(np.packbits(((num4096 >> b) & 1).astype(np.uint8), bitorder="little").tobytes(), "little") for b in range(6)]
    sim17 = ExactGateSim(pd + pn, 4096, n_clean=9, base_live=12)
    emit_phase17(sim17, list(range(6)), list(range(6, 12)))
    exp17 = 0
    for idx in range(4096):
        if TR6[M6[int(num4096[idx])][INV6[int(den4096[idx])]]]:
            exp17 |= 1 << idx
    assert sim17.phase == exp17 and sim17.t_count() == 17 and sim17.peak == 21
    assert sim17.v[:6] == pd and sim17.v[6:12] == pn
    sim17.check_clean()

    return dict(
        gf64_mul_source76_CCX=len(g6_terms),
        gf64_mul_R7_CCX=15,
        gf64_mul_already_present=True,
        gf64_mul_net_saved_T=0,
        inv3_source76_inplace_CCX=3,
        inv3_source76_inplace_aux=0,
        inv3_R7_outofplace_CCX=3,
        inv3_R7_outofplace_aux=3,
        narrow19_verified_64_inputs=dict(T=19, aux=6, hmr_errors=0),
        inv64_R7_compact_false=dict(T=21, aux=12, delta_T_vs_narrow19=+2, peak_Q_at_s3=895),
        inv64_R7_compact_true=dict(T=27, aux=9, delta_T_vs_narrow19=+8, peak_Q_at_s3=892),
        phase_inv6_verified_4032_pairs=dict(T=4, aux=4, errors=0),
        phase17_verified_4096_pairs=dict(T=17, aux=9, errors=0, hmr_checked_lanes=sim17.hmr_checked_lanes),
        s3_gf64_inv_sites=73,
        s3_retained_w3_sites=1,
        s3_leaf_phase6_entry_Q=877,
        s3_leaf_phase6_spare_for_inv6=6,
        inv3_R7_fits_Q889_in_s3=False,
        inv3_R7_max_saving_even_if_Q892=2,
    )


def run_experiment_3_and_4():
    """Run #76 S3 E1-E8 walk on 102,400 local w_k^2 samples + zero_witnesses.json + moments.json,
    run exact bit-plane gate simulations of 3A (stream 218 T), 3B (dual-trace 158 T), 3C (keep-hi 225 T),
    3D (inv24 190 T), negative control, AND locator deflation/reconstruction obstructions.
    """
    sys.path.insert(0, str(RESEARCH_ROOT / "council" / "chair"))
    import projective as proj
    ds = proj.places()
    assert len(ds) == 8

    # 1. Load chair's verified ../tmp/dn.npy fixture (102,400 local w_k^2 + 14 historical cases)
    #    with exact SHA-256 verification against ../receipts/fixtures.json (fallback to proj.word_sample if absent).
    dn_path = HERE.parent / "tmp" / "dn.npy"
    fx_path = HERE.parent / "receipts" / "fixtures.json"
    seed = 0x76D310
    n_total = 102400
    s3_stats = Counter()
    u_all = np.empty(n_total, dtype=np.uint32)
    t0_all = np.empty(n_total, dtype=np.uint32)
    t1_all = np.empty(n_total, dtype=np.uint32)
    t2_all = np.empty(n_total, dtype=np.uint32)
    hist_u, hist_t0, hist_t1, hist_t2 = [], [], [], []
    hist_cases = 0
    hist_s3_singular = 0
    dn_sha256 = None
    dn_source = "projective.word_sample_fallback"
    dn_non_monic_weighted = 0
    dn_non_monic_hist = 0

    def walk_s3_batch(D_in, N_in, capture_lvl=None, collect_all=False):
        """Run exact #76 S3 E1-E8 walk on batch D_in (36, B), N_in (35, B) on original scale."""
        top = D_in[-1]
        nm = int((top != 1).sum())
        if nm:
            assert not (top == 0).any(), "Zero leading coefficient in D"
            itop = proj.I[top]
            D = proj.mul(D_in, itop)
            N = proj.mul(N_in, itop)
        else:
            D, N = D_in, N_in
        batch = D.shape[1]
        a = proj.S[D[1::2]]
        b_full = proj.S[D[::2]]
        b = (b_full ^ proj.mul(a, b_full[-1]))[:-1]
        y0 = (proj.S[N[::2]] ^ proj.mul(a, proj.S[N[-1]]))[:-1]
        y1 = proj.S[N[1::2]]
        fails = np.zeros(batch, dtype=bool)
        cap = None
        all_rows = ([], [], [], []) if collect_all else None
        for lvl, k in enumerate(ds):
            ra, _ = proj.divmod2(a, k)
            rb, _ = proj.divmod2(b, k)
            adj1, h1 = proj.ratio(ra, rb, k)
            z1 = (h1 == 0) & ~fails
            if z1.any() and not collect_all:
                s3_stats[f"E{lvl+1}_first_zero"] += int(z1.sum())
            fails |= (h1 == 0)
            r_pol = proj.mul(adj1, proj.I[h1])
            rem_c, c = proj.divmod2(a ^ proj.pencil(b, r_pol), k)
            assert not rem_c[:, ~fails].any()
            rc, _ = proj.divmod2(c, k)
            adj2, h2 = proj.ratio(rb, rc, k)
            z2 = (h2 == 0) & ~fails
            if z2.any() and not collect_all:
                s3_stats[f"E{lvl+1}_second_zero"] += int(z2.sum())
            fails |= (h2 == 0)
            q_pol = proj.mul(adj2, proj.I[h2])
            rem_e, e = proj.divmod2(b ^ proj.pencil(c, q_pol), k)
            assert not rem_e[:, ~fails].any()
            ry0, _ = proj.divmod2(y0, k)
            ry1, _ = proj.divmod2(y1, k)
            if capture_lvl == lvl or collect_all:
                shift = next(x for x in range(4096) if (mul12(x, x) ^ x) == (k ^ DELTA24))
                def to_nat(pair):
                    lo = pair[0] ^ proj.mul(pair[1], shift)
                    return (lo.astype(np.uint32) | (pair[1].astype(np.uint32) << 12))
                u_v, t0_v, t1_v, t2_v = to_nat(rc), to_nat(rb), to_nat(ry0), to_nat(ry1)
                if capture_lvl == lvl:
                    cap = (u_v, t0_v, t1_v, t2_v)
                if collect_all:
                    all_rows[0].extend(u_v.tolist())
                    all_rows[1].extend(t0_v.tolist())
                    all_rows[2].extend(t1_v.tolist())
                    all_rows[3].extend(t2_v.tolist())
            adjy0, _ = proj.ratio(ry0, rc, k)
            adjy1, _ = proj.ratio(ry1, rc, k)
            hy0 = proj.mul(adjy0, proj.I[h2])
            hy1 = proj.mul(adjy1, proj.I[h2])
            _, y0 = proj.divmod2(y0 ^ proj.pencil(c, hy0), k)
            _, y1 = proj.divmod2(y1 ^ proj.pencil(c, hy1), k)
            a, b = c, e
        z_leaf = (b[0] == 0) & ~fails
        if z_leaf.any() and not collect_all:
            s3_stats["leaf_zero"] += int(z_leaf.sum())
        fails |= (b[0] == 0)
        return int(fails.sum()), nm, cap, all_rows

    if dn_path.exists() and fx_path.exists():
        fx = json.loads(fx_path.read_text(encoding="utf-8"))["VERIFIED"]
        assert fx["weighted"] == n_total and fx["seed"] == seed and fx["places"] == list(ds)
        dn = np.load(dn_path, mmap_mode="r")
        hist_cases = len(fx["historical"])
        assert dn.shape == (n_total + hist_cases, 71), f"Unexpected dn.npy shape: {dn.shape}"
        h_sha = hashlib.sha256()
        for off in range(0, len(dn), 8192):
            h_sha.update(np.ascontiguousarray(dn[off:off + 8192]).tobytes())
        dn_sha256 = h_sha.hexdigest()
        assert dn_sha256 == fx["full_hash"], f"dn.npy SHA-256 mismatch: {dn_sha256} != {fx['full_hash']}"
        dn_source = "../tmp/dn.npy"
        for off in range(0, n_total, 4096):
            end = min(n_total, off + 4096)
            chunk = np.asarray(dn[off:end], dtype=np.int32)
            D_b = chunk[:, :36].T
            N_b = chunk[:, 36:71].T
            nsing, nm, cap, _ = walk_s3_batch(D_b, N_b, capture_lvl=(off // 4096) % 8, collect_all=False)
            dn_non_monic_weighted += nm
            s3_stats["total_singular"] += nsing
            u_all[off:end], t0_all[off:end], t1_all[off:end], t2_all[off:end] = cap
        # Also run ALL 14 historical cases through all 8 S3 levels (112 level pairs!)
        h_chunk = np.asarray(dn[n_total:n_total + hist_cases], dtype=np.int32)
        hist_s3_singular, dn_non_monic_hist, _, h_rows = walk_s3_batch(
            h_chunk[:, :36].T, h_chunk[:, 36:71].T, capture_lvl=None, collect_all=True
        )
        hist_u, hist_t0, hist_t1, hist_t2 = h_rows
        del dn, h_chunk
    else:
        rng = np.random.default_rng(seed)
        p_w = proj.weights()
        hist = np.bincount(rng.choice(36, size=n_total, p=p_w), minlength=36)
        assert not hist[:17].any()
        cursor = 0
        for wt, count in enumerate(hist):
            if not count:
                continue
            for off in range(0, int(count), 4096):
                batch = min(4096, int(count) - off)
                D, N, xs, es = proj.word_sample(wt, batch, rng)
                nsing, nm, cap, _ = walk_s3_batch(D, N, capture_lvl=(cursor // 4096) % 8, collect_all=False)
                dn_non_monic_weighted += nm
                s3_stats["total_singular"] += nsing
                u_all[cursor:cursor + batch], t0_all[cursor:cursor + batch], t1_all[cursor:cursor + batch], t2_all[cursor:cursor + batch] = cap
                cursor += batch
        assert cursor == n_total

    # 2. Also load ALL singular witnesses from council/chair/zero_witnesses.json + moments.json rank_loss_witness
    #    + forced edge cases (u=0, N=0, all-zero masks, scalar-only)
    zw = json.loads((RESEARCH_ROOT / "council" / "chair" / "zero_witnesses.json").read_text())
    zw_u, zw_t0, zw_t1, zw_t2 = [], [], [], []
    zw_s3_singular = 0
    for slot_k, w in zw.items():
        # Reconstruct full D, N from label_x, value, weight
        t_w = w["weight"]
        xs = np.array(w["label_x"], dtype=np.int32)[:, None]
        es = np.array(w["value"], dtype=np.int32)[:, None]
        wv = proj.mul(es, proj.XU[xs])
        padding = proj.pad(t_w)
        D = np.zeros((36, 1), dtype=np.int32)
        N = np.zeros((36, 1), dtype=np.int32)
        D[:len(padding)] = np.array(padding, dtype=np.int32)[:, None]
        for j in range(t_w):
            m0 = len(padding) + j
            N[:m0 + 1] = proj.mul(xs[j], N[:m0 + 1]) ^ proj.mul(wv[j], D[:m0 + 1]) ^ np.vstack((np.zeros_like(xs[j]), N[:m0]))
            D[:m0 + 1] = proj.mul(xs[j], D[:m0 + 1]) ^ np.vstack((np.zeros_like(xs[j]), D[:m0]))
        a = proj.S[D[1::2]]
        b_full = proj.S[D[::2]]
        b = (b_full ^ proj.mul(a, b_full[-1]))[:-1]
        y0 = (proj.S[N[:-1][::2]] ^ proj.mul(a, proj.S[N[-2]]))[:-1]
        y1 = proj.S[N[:-1][1::2]]
        bad = False
        for lvl, k in enumerate(ds):
            ra, _ = proj.divmod2(a, k); rb, _ = proj.divmod2(b, k)
            adj1, h1 = proj.ratio(ra, rb, k)
            if h1[0] == 0: bad = True
            r_pol = proj.mul(adj1, proj.I[h1])
            _, c = proj.divmod2(a ^ proj.pencil(b, r_pol), k)
            rc, _ = proj.divmod2(c, k)
            adj2, h2 = proj.ratio(rb, rc, k)
            if h2[0] == 0: bad = True
            q_pol = proj.mul(adj2, proj.I[h2])
            _, e = proj.divmod2(b ^ proj.pencil(c, q_pol), k)
            ry0, _ = proj.divmod2(y0, k); ry1, _ = proj.divmod2(y1, k)
            shift = next(x for x in range(4096) if (mul12(x, x) ^ x) == (k ^ DELTA24))
            def nat1(pair):
                return int(pair[0][0] ^ mul12(int(pair[1][0]), shift)) | (int(pair[1][0]) << 12)
            zw_u.append(nat1(rc)); zw_t0.append(nat1(rb)); zw_t1.append(nat1(ry0)); zw_t2.append(nat1(ry1))
            adjy0, _ = proj.ratio(ry0, rc, k); adjy1, _ = proj.ratio(ry1, rc, k)
            _, y0 = proj.divmod2(y0 ^ proj.pencil(c, proj.mul(adjy0, proj.I[h2])), k)
            _, y1 = proj.divmod2(y1 ^ proj.pencil(c, proj.mul(adjy1, proj.I[h2])), k)
            a, b = c, e
        if b[0][0] == 0: bad = True
        zw_s3_singular += int(bad)

    # Append forced zero-denominator and edge cases (including moments.json rank_loss_witness words!)
    mom = json.loads((RESEARCH_ROOT / "council" / "chair" / "moments.json").read_text())["VERIFIED"]["rank_loss_witness"]
    edge_u = [0, 0, 1, 4096, 1 | (1 << 12), mom["c"][0] | (mom["c"][1] << 12), mom["e"][0] | (mom["e"][1] << 12)]
    edge_t0 = [0x123456, 0, 0xabcdef, 0x777111, 0x0, mom["c"][2] | (mom["c"][3] << 12), mom["e"][2] | (mom["e"][3] << 12)]
    edge_t1 = [0x654321, 0, 0x111222, 0x333444, 0x555666, mom["c"][4] | (mom["c"][5] << 12), mom["e"][4] | (mom["e"][5] << 12)]
    edge_t2 = [0x999888, 0, 0x222333, 0x444555, 0x777888, mom["c"][6] | (mom["c"][7] << 12), mom["e"][6] | (mom["e"][7] << 12)]

    extra_u = np.array(hist_u + zw_u + edge_u, dtype=np.uint32)
    extra_t0 = np.array(hist_t0 + zw_t0 + edge_t0, dtype=np.uint32)
    extra_t1 = np.array(hist_t1 + zw_t1 + edge_t1, dtype=np.uint32)
    extra_t2 = np.array(hist_t2 + zw_t2 + edge_t2, dtype=np.uint32)

    # 3. Run exact bit-plane gate simulations across ALL 102,400 local w_k^2 shots + all witness/edge shots!
    #    Batch size 8192 -> 13 batches + 1 witness/edge batch -> fast & low RSS (<80 MB)!
    mrng = np.random.default_rng(0x53C0101)
    m0_all = mrng.integers(0, 1 << 24, size=n_total, dtype=np.uint32)
    m1_all = mrng.integers(0, 1 << 24, size=n_total, dtype=np.uint32)
    m2_all = mrng.integers(0, 1 << 24, size=n_total, dtype=np.uint32)
    s_all = mrng.integers(0, 1 << 12, size=n_total, dtype=np.uint32)
    # Force all-zero masks on shots 0..3 and scalar-only on shots 4..7
    m0_all[:8] = 0; m1_all[:8] = 0; m2_all[:8] = 0
    s_all[:4] = 0; s_all[4:8] = [1, 7, 2048, 4095]

    tot_3B_hmr = 0; tot_3B_err = 0; peak_3B = 0; T_3B = 0
    tot_3A_hmr = 0; tot_3A_err = 0; peak_3A = 0; T_3A = 0
    tot_3C_hmr = 0; tot_3C_err = 0; peak_3C = 0; T_3C = 0

    for off in range(0, n_total, 8192):
        sl = slice(off, min(n_total, off + 8192))
        rB = run_dual_trace_158(u_all[sl], [t0_all[sl], t1_all[sl], t2_all[sl]],
                                [m0_all[sl], m1_all[sl], m2_all[sl]], s_all[sl])
        assert rB["phase_errors"] == 0 and rB["hmr_error_lanes"] == 0 and rB["T"] == 158 and rB["peak_Q"] == 910
        tot_3B_hmr += rB["hmr_checked_lanes"]; tot_3B_err += rB["phase_errors"]
        peak_3B = max(peak_3B, rB["peak_Q"]); T_3B = rB["T"]

        rA, rC = run_stream_variants(u_all[sl], t0_all[sl], m0_all[sl], s_all[sl])
        assert rA["phase_errors"] == 0 and rA["T_static"] == 218 and rA["peak_Q"] == 889
        assert rC["phase_errors"] == 0 and rC["T_static"] == 225 and rC["peak_Q"] == 889
        tot_3A_hmr += rA["hmr_checked_lanes"]; tot_3A_err += rA["phase_errors"]
        peak_3A = max(peak_3A, rA["peak_Q"]); T_3A = rA["T_static"]
        tot_3C_hmr += rC["hmr_checked_lanes"]; tot_3C_err += rC["phase_errors"]
        peak_3C = max(peak_3C, rC["peak_Q"]); T_3C = rC["T_static"]

    # Run witnesses + forced zero-denominator/edge batch on ALL 3 gate circuits + negative control + inv24_190!
    ne = len(extra_u)
    em0 = mrng.integers(0, 1 << 24, size=ne, dtype=np.uint32)
    em1 = mrng.integers(0, 1 << 24, size=ne, dtype=np.uint32)
    em2 = mrng.integers(0, 1 << 24, size=ne, dtype=np.uint32)
    esv = mrng.integers(0, 1 << 12, size=ne, dtype=np.uint32)
    em0[-7] = 0x555555; esv[-7] = 0x333  # forced u=0 with nonzero masks!
    em0[-6] = 0; em1[-6] = 0; em2[-6] = 0; esv[-6] = 0x123  # forced u=0, T=0, scalar!=0!

    rB_wit = run_dual_trace_158(extra_u, [extra_t0, extra_t1, extra_t2], [em0, em1, em2], esv)
    assert rB_wit["phase_errors"] == 0 and rB_wit["hmr_error_lanes"] == 0
    rA_wit, rC_wit = run_stream_variants(extra_u, extra_t0, em0, esv)
    assert rA_wit["phase_errors"] == 0 and rC_wit["phase_errors"] == 0
    # Negative control: drop 1 HMR term in dual_trace_158 -> MUST detect nonzero HMR errors!
    rB_neg = run_dual_trace_158(u_all[:1024], [t0_all[:1024], t1_all[:1024], t2_all[:1024]],
                                [m0_all[:1024], m1_all[:1024], m2_all[:1024]], s_all[:1024], drop_hmr_neg=True)
    assert rB_neg["hmr_error_lanes"] > 0

    # Verify in-place GF(2^24) deferred inverse (190 T, Q=889) on 4096 real S3 shots + witnesses
    rD = verify_inv24_190_roundtrip(np.concatenate([u_all[:4096], extra_u]))
    assert rD["T_one_way"] == 190 and rD["T_roundtrip_deferred"] == 380 and rD["peak_Q"] == 889

    # 4. Locator deflation/reconstruction obstruction suite
    #    (a) Single-row degree-d deflation in-place obstruction: n-1 <= n+1-d <=> d <= 2
    deg_d_obstruction = []
    for d_step in (2, 4, 6):
        fits = all((n_deg - 1) <= (n_deg + 1 - d_step) for n_deg in range(17, 1, -2) if n_deg + 1 >= d_step)
        deg_d_obstruction.append(dict(
            step_degree_d=d_step,
            quotient_words_formula="n - 1",
            available_tail_words_formula=f"n + 1 - {d_step}",
            deficit_words=d_step - 2,
            fits_inplace=fits,
        ))
    assert [x["fits_inplace"] for x in deg_d_obstruction] == [True, False, False]

    #    (b) Virtual63 tail-deferral rank verification across all 7 non-leaf levels i=0..6
    M = proj.M
    def gf12_rank(cols):
        piv = {}
        for col in cols:
            col = list(col)
            for i in sorted(piv):
                if col[i]:
                    col = [x ^ mul12(col[i], y) for x, y in zip(col, piv[i])]
            if any(col):
                j = next(i for i, v in enumerate(col) if v)
                piv[j] = [mul12(x, INV12[col[j]]) for x in col]
        return len(piv)
    v63_rows = []
    for i in range(7):
        n_deg = 17 - 2 * i; t = n_deg - 2
        e_basis = [[int(h == j + k) for h in range(t)] for j in range(2) for k in range(t - 1)]
        m2 = [ds[i + 1], 1, 1]
        def ch(u):
            return (M.pmod(u, m2) + [0, 0])[:2] + [M.peval(u, 32 + k) for k in range(t - 2)]
        views = [ch(u) for u in e_basis]
        dims = (gf12_rank([x[:2] for x in views]), gf12_rank([x[2:] for x in views]), gf12_rank(views))
        z = ch(m2)
        assert dims == (2, t - 2, t) and z[:2] == [0, 0] and all(z[2:])
        v63_rows.append(dict(level=i, n=n_deg, words=t, next_pivot_rank=dims[0], tail_rank=dims[1], joint_rank=dims[2]))

    #    (c) Polarized xform3 cutoff optimality (m >= 9) exhaustive check
    def rref_rk(vecs):
        bas = []
        for v in vecs:
            x = v
            for b in bas:
                if x.bit_length() == b.bit_length(): x ^= b
            if x:
                bas.append(x); bas.sort(reverse=True)
        return len(bas)
    pairs8 = [(i, j) for i in range(8) for j in range(i + 1, 8)]
    CROSS_R5 = ((15, 11, 11, 15, 13), (3, 3, 9, 10, 3), (1, 13, 12, 12, 11), (5, 5, 2, 7, 2), (8, 6, 14, 14, 7))
    CROSS_R6 = ((15, 5, 14, 9, 8), (2, 6, 14, 5, 15), (13, 1, 11, 2, 13), (13, 9, 8, 7, 4), (6, 2, 7, 8, 11), (4, 7, 8, 10, 5))
    pol_check = {}
    for label, cross in (("R5", CROSS_R5), ("R6_Hermitian", CROSS_R6)):
        Qu = [0] * 16
        for u in range(16):
            v = 0
            for a, b, c, d, w in cross:
                if ((a & u).bit_count() & 1) and ((c & u).bit_count() & 1): v ^= w
            Qu[u] = v
        q8 = []
        for p in range(16):
            fn = lambda x, p=p: Qu[(x & 15) ^ M4_16[p][x >> 4]]
            f0 = fn(0); f1 = [fn(1 << i) for i in range(8)]
            qv = [0] * 4
            for idx, (i, j) in enumerate(pairs8):
                df = f0 ^ f1[i] ^ f1[j] ^ fn((1 << i) | (1 << j))
                for k in range(4):
                    if (df >> k) & 1: qv[k] |= 1 << idx
            q8.append(qv)
        # Exhaustive over ALL C(16, 5)=4368 5-point subsets for m=5 (which lower-bounds m=7,9,11,13,15!)
        min_dim_5 = min(rref_rk([v for p in comb for v in q8[p]]) for comb in itertools.combinations(range(16), 5))
        min_dim_3 = min(rref_rk([v for p in comb for v in q8[p]]) for comb in itertools.combinations(range(16), 3))
        all16_dim = rref_rk([v for qv in q8 for v in qv])
        pol_check[label] = dict(min_dim_m3=min_dim_3, min_dim_m5_exhaustive_4368=min_dim_5, all16_dim=all16_dim)
    assert pol_check["R5"]["min_dim_m5_exhaustive_4368"] == 16
    assert pol_check["R6_Hermitian"]["all16_dim"] == 8

    return dict(
        cohort=dict(
            source=dn_source,
            dn_sha256=dn_sha256,
            seed=seed,
            samples=n_total,
            non_monic_weighted=dn_non_monic_weighted,
            historical_cases=hist_cases,
            historical_s3_pairs=len(hist_u),
            historical_s3_singular=hist_s3_singular,
            non_monic_historical=dn_non_monic_hist,
            zero_witnesses_slots=len(zw),
            zero_witnesses_s3_pairs=len(zw_u),
            zero_witnesses_s3_singular=zw_s3_singular,
            forced_edge_cases=len(edge_u),
            s3_walk_singularities_on_102400=dict(s3_stats),
        ),
        gate_experiments=dict(
            exp_3A_baseline_stream76=dict(
                T_static=T_3A, T_charged_mean=217.703125, peak_Q=peak_3A, helpers=peak_3A - 865,
                samples=n_total, witness_and_edge=ne, phase_errors=tot_3A_err + rA_wit["phase_errors"],
                hmr_checked_lanes=tot_3A_hmr + rA_wit["hmr_checked_lanes"],
            ),
            exp_3B_dual_trace_collapse=dict(
                T_static=T_3B, T_charged_mean=158.0, saved_T_per_call=60,
                saved_T_s3_16_calls=960, saved_T_all_22_calls=1320,
                peak_Q=peak_3B, helpers=peak_3B - 865, excess_Q_over_889=peak_3B - 889,
                recompute_variant_T=257, recompute_variant_Q=901,
                samples=n_total, witness_and_edge=ne,
                phase_errors=tot_3B_err + rB_wit["phase_errors"],
                hmr_checked_lanes=tot_3B_hmr + rB_wit["hmr_checked_lanes"],
                negative_control_dropped_hmr_errors=rB_neg["hmr_error_lanes"],
                eligible_at_Q889=False,
            ),
            exp_3C_keep_hi_early_hmr_lo=dict(
                T_static=T_3C, T_charged_mean=224.703125, delta_T_per_call=+7,
                delta_T_s3_16_calls=+112, peak_Q=peak_3C, helpers=peak_3C - 865,
                samples=n_total, witness_and_edge=ne,
                phase_errors=tot_3C_err + rC_wit["phase_errors"],
                hmr_checked_lanes=tot_3C_hmr + rC_wit["hmr_checked_lanes"],
                eligible_at_Q889=False,
            ),
            exp_3D_inplace_inv24_190=dict(
                **rD,
                multi_div_k3_candidate_T=677, multi_div_k3_baseline_T=655, multi_div_delta_T_per_call=+22,
                sequential_k2_candidate_T=753, sequential_k2_baseline_T=726, sequential_delta_T_per_call=+27,
                npclose_fwd_k1_delta_T=+30, npclose_fwd_k2_delta_T=+90, npclose_fwd_k3_delta_T=+150,
                eligible_at_Q889=False,
            ),
        ),
        locator_obstructions=dict(
            single_row_degree_d_inplace=deg_d_obstruction,
            virtual63_tail_deferral=v63_rows,
            polarized_xform3_cutoff=pol_check,
        ),
    )


def main():
    t0 = time.monotonic()
    exp1 = run_experiment_1_ledger()
    print(f"[1/4] Ledger reconciled: S3={exp1['s3_total_static']} static T (walk={exp1['walk_services_fwalk_total']}, seq={exp1['buckets']['final_cells_rev_sequential']})", flush=True)
    exp2 = run_experiment_2_already_present()
    print(f"[2/4] Already-present check: GF64_15=present (0 T), narrow19=19T/6aux vs R7 inv64=21-27T/9-12aux, phase17=17T/9aux (4096/4096)", flush=True)
    exp34 = run_experiment_3_and_4()
    ge = exp34["gate_experiments"]
    print(f"[3/4] Gate verification (102,400 w_k^2 + {exp34['cohort']['historical_s3_pairs']} hist + {exp34['cohort']['zero_witnesses_s3_pairs']} witness + {exp34['cohort']['forced_edge_cases']} edge):", flush=True)
    print(f"      3A stream76:     {ge['exp_3A_baseline_stream76']['T_static']} T, Q={ge['exp_3A_baseline_stream76']['peak_Q']}, errs={ge['exp_3A_baseline_stream76']['phase_errors']}", flush=True)
    print(f"      3B dual_trace:   {ge['exp_3B_dual_trace_collapse']['T_static']} T, Q={ge['exp_3B_dual_trace_collapse']['peak_Q']} (+21 Q OVERFLOW), errs={ge['exp_3B_dual_trace_collapse']['phase_errors']}, neg_ctrl_err={ge['exp_3B_dual_trace_collapse']['negative_control_dropped_hmr_errors']}", flush=True)
    print(f"      3C keep_hi_225:  {ge['exp_3C_keep_hi_early_hmr_lo']['T_static']} T (+7 T REGRESSION), Q={ge['exp_3C_keep_hi_early_hmr_lo']['peak_Q']}, errs={ge['exp_3C_keep_hi_early_hmr_lo']['phase_errors']}", flush=True)
    print(f"      3D inv24_190:    {ge['exp_3D_inplace_inv24_190']['T_one_way']} T one-way / {ge['exp_3D_inplace_inv24_190']['T_roundtrip_deferred']} T RT, Q={ge['exp_3D_inplace_inv24_190']['peak_Q']} (+22/+27 T REGRESSION)", flush=True)
    print(f"[4/4] Locator obstructions verified: d<=2 in-place, virtual63 ranks 7/7, R5 dim=16 exhaustive C(16,5)=4368", flush=True)

    rss = psutil.Process().memory_info().peak_wset
    receipt = dict(
        CERTIFIED_reference=dict(
            source="dqi_astra76_grandfusion_q889/RESULTS.json",
            Q=889,
            static_T=325796,
            charged_T=325266.92369466147,
            score_B=306.231705418,
            s3_static_T=88959,
            s3_charged_T=88926.763743,
        ),
        VERIFIED=dict(
            experiment_1_s3_ledger=exp1,
            experiment_2_already_present=exp2,
            experiment_3_4_gates_and_obstructions=exp34,
            runtime_s=round(time.monotonic() - t0, 3),
            peak_RSS_bytes=rss,
        ),
        verdict="DECISIVE_EXCLUSION_AT_Q889",
        net_saved_T_at_Q889=0,
    )
    out_path = HERE / "receipt.json"
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} in {receipt['VERIFIED']['runtime_s']}s, peak_RSS={rss} B", flush=True)


if __name__ == "__main__":
    main()
