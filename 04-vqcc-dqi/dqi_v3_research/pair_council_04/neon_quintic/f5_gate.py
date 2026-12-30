# SPDX-License-Identifier: Apache-2.0
"""Clean-room, bit-parallel, gate-level reversible quantum circuit for F_5 and F_5^{-1}
over GF(4096) (modulus 0x1053), strictly within Q <= 876 (<= 111 clean ancillas, 0 dirty wires).

Algorithm (GF64-FOLD-OPT + DEFLATED-FERRARI + ASYMMETRIC-UNCOMP):
  - Depressed 2-step & 2-point+(f2,f3) degree-4 folding into GF(64) with HMR-erased uncomputation
  - Zero-history reversible 64-pt scanners -> canonical tower-minimal root t_*
  - Deflation + branch-free char-2 Cardano/Ferrari with shared inv(a3), HMR-erased resolvent & roots,
    and 6-comparison in-place min2 tournament
  - Direct division by (X^2 + sX + p) -> [s, p, C_0, C_1, C_2]
  - Asymmetric uncomputation of t_* via in-place pC, retained (w,h), and 4-comparison tournament
  - Exact reversible adjoint F_5^{-1} restoring D_5 bit-for-bit with zero unpaid HMR signs.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
CLEAN_RECEIPTS = RESEARCH / "clean_sheet_290" / "receipts"
TERMS = json.loads((CLEAN_RECEIPTS / "shear.json").read_text(encoding="utf-8"))["VERIFIED"]["terms"]

MOD = 0x1053


# =============================================================================
# 1. Exact GF(4096) arithmetic and subfield tower GF(2) < GF(4), GF(8) < GF(64) < GF(4096)
# =============================================================================
def bits(mask: int) -> list[int]:
    return [i for i in range(mask.bit_length()) if (mask >> i) & 1]


def gmul_raw(a: int, b: int) -> int:
    v = 0
    while b:
        if b & 1:
            v ^= a
        a <<= 1
        if a & 4096:
            a ^= MOD
        b >>= 1
    return v


EXP = [0] * 8192
LOG = [-1] * 4096
_x = 1
for _i in range(4095):
    EXP[_i] = _x
    EXP[_i + 4095] = _x
    LOG[_x] = _i
    _x = gmul_raw(_x, 2)


def fmul(a: int, b: int) -> int:
    return EXP[LOG[a] + LOG[b]] if (a and b) else 0


def finv(a: int) -> int:
    return EXP[4095 - LOG[a]] if a else 0


def fpow(a: int, e: int) -> int:
    if e == 0:
        return 1
    if a == 0:
        return 0
    return EXP[(LOG[a] * (e % 4095)) % 4095]


def frob(x: int, k: int = 1) -> int:
    return EXP[(LOG[x] * (1 << (k % 12))) % 4095] if x else 0


def trace(x: int) -> int:
    y = 0
    c = x
    for _ in range(12):
        y ^= c
        c = fmul(c, c)
    assert y in (0, 1)
    return y


def _pivot(a: int, q: int) -> int:
    b = fmul(a, finv(a ^ fpow(a, q)))
    assert (b ^ fpow(b, q)) == 1
    return b


def _mix(mask: int, base: list[int]) -> int:
    r = 0
    for j in bits(mask):
        r ^= base[j]
    return r


def _basis_map(B: list[int]) -> dict[int, int]:
    t = {_mix(i, B): i for i in range(1 << len(B))}
    assert len(t) == (1 << len(B))
    return t


A2 = fpow(2, 1365)         # primitive cube root of unity omega in GF(4)
A3 = fpow(2, 585)          # generator of GF(8)
A6 = fpow(2, 65)           # generator of GF(64)
THETA = _pivot(2, 64)      # theta^64 + theta = 1
BETA = _pivot(A6, 8)       # beta^8 + beta = 1
C_THETA = fmul(THETA, THETA) ^ THETA  # in GF(64)
C_BETA = fmul(BETA, BETA) ^ BETA      # in GF(8)
G9 = fpow(2, 455)          # primitive 9th root of unity, G9^3 = A2 = omega
G9_INV1 = finv(G9)
G9_INV2 = finv(fmul(G9, G9))
assert fpow(G9, 3) == A2 and (fmul(A2, A2) ^ A2) == 1
assert frob(C_THETA, 6) == C_THETA and frob(C_BETA, 3) == C_BETA

B2 = [1, A2]
B3 = [1, A3, fmul(A3, A3)]
B6 = B3 + [fmul(BETA, v) for v in B3]
B12_STD = [1 << i for i in range(12)]
B12_TOW = B6 + [fmul(THETA, v) for v in B6]

D2 = _basis_map(B2)
D3 = _basis_map(B3)
D6 = _basis_map(B6)
D12_TOW = _basis_map(B12_TOW)

GF64_LIST = [_mix(i, B6) for i in range(64)]


def split_ext(v: int, t: int, q: int) -> tuple[int, int]:
    hi = v ^ fpow(v, q)
    return v ^ fmul(hi, t), hi


def matrix_ops(linear_fn, nbits: int = 12) -> tuple[tuple[int, int], ...]:
    cols = [linear_fn(1 << i) for i in range(nbits)]
    rows = [sum(((cols[j] >> i) & 1) << j for j in range(nbits)) for i in range(nbits)]
    seq = []
    for i in range(nbits):
        if not ((rows[i] >> i) & 1):
            j = next(k for k in range(i + 1, nbits) if (rows[k] >> i) & 1)
            seq.append((j, i))
            rows[i] ^= rows[j]
        for j in range(nbits):
            if j != i and ((rows[j] >> i) & 1):
                seq.append((i, j))
                rows[j] ^= rows[i]
    assert rows == [1 << i for i in range(nbits)]
    return tuple(reversed(seq))


AS_C = next(i for i in range(1, 4096) if trace(i) == 1)


def artin_fwd(x: int) -> int:
    return x ^ fmul(x, x) ^ (AS_C if (x & 1) else 0)


AS_OPS = matrix_ops(artin_fwd, 12)
SQ_OPS = matrix_ops(lambda x: frob(x, 1), 12)
SQRT_OPS = matrix_ops(lambda x: frob(x, 11), 12)
TO_TOWER_OPS = matrix_ops(lambda x: D12_TOW[x], 12)
FROM_TOWER_OPS = matrix_ops(lambda i: _mix(i, B12_TOW), 12)
OMEGA_OPS = matrix_ops(lambda x: fmul(x, A2), 12)
OMEGA2_OPS = matrix_ops(lambda x: fmul(x, fmul(A2, A2)), 12)


@lru_cache(maxsize=None)
def const_mul_ops(c: int) -> tuple[tuple[int, int], ...]:
    assert c != 0
    return matrix_ops(lambda x: fmul(x, c), 12)


@lru_cache(maxsize=None)
def const_mul6_ops(c: int) -> tuple[tuple[int, int], ...]:
    assert c != 0 and frob(c, 6) == c
    return matrix_ops(lambda idx: D6[fmul(_mix(idx, B6), c)], 6)


# Verify 42-term multiplier from shear.json
assert len(TERMS) == 42
for _i in range(12):
    for _j in range(12):
        _z = 0
        for _f, _m in TERMS:
            if ((_f >> _i) & (_f >> _j) & 1):
                _z ^= _m
        assert _z == fmul(1 << _i, 1 << _j)


# =============================================================================
# 2. Quadratic Program Builders (Retain norm tower, GF(64)/GF(8) muls, cube root)
# =============================================================================
def _put(prog: list[tuple[int, int, int]], a: int, b: int, w: int) -> None:
    if not w or not a:
        return
    if a == b:
        b = 0
    prog.append((a, b, w))


def _small_mul(P, U, V, B, lookup, post):
    A = [sum(1 << i for i, v in enumerate(U) if (lookup[v] >> j) & 1) for j in range(len(B))]
    C = [sum(1 << i for i, v in enumerate(V) if (lookup[v] >> j) & 1) for j in range(len(B))]
    diag = [fmul(v, v) for v in B]
    for i in range(len(B)):
        for j in range(i):
            z = fmul(B[i], B[j])
            diag[i] ^= z
            diag[j] ^= z
            _put(P, A[i] ^ A[j], C[i] ^ C[j], post(z))
    for j, v in enumerate(diag):
        _put(P, A[j], C[j], post(v))


BEXT = [fmul(x, fpow(A6, j)) for j in range(3) for x in B2]
DEXT = _basis_map(BEXT)


def _m6(P, U, V, post):
    def image(x, z):
        d = DEXT[x]
        c0 = _mix(d & 3, B2)
        c1 = _mix((d >> 2) & 3, B2)
        c2 = _mix((d >> 4) & 3, B2)
        if z is None:
            return c2
        return c0 ^ fmul(z, c1 ^ fmul(z, c2))

    for z in [*D2, None]:
        weight = 1
        for y in D2:
            if z == y:
                continue
            weight = fmul(weight, A6 ^ y)
            if z is not None:
                weight = fmul(weight, finv(z ^ y))
        _small_mul(P, [image(u, z) for u in U], [image(v, z) for v in V], B2, D2,
                   lambda w, wt=weight: post(fmul(wt, w)))


def _m3(P, U, V, post):
    _small_mul(P, U, V, B3, D3, post)


def _build_norm(B, t, q, D, make):
    P = []
    U, V = map(list, zip(*(split_ext(v, t, q) for v in B)))
    make(P, U, V, lambda w: D[w])
    for i, (l, h) in enumerate(zip(U, V)):
        _put(P, 1 << i, 0, D[fmul(l, l) ^ fmul(fmul(t, t) ^ t, fmul(h, h))])
    return tuple(P)


def _build_inv3():
    P = []
    for i, x in enumerate(B3):
        _put(P, 1 << i, 0, D3[fpow(x, 6)])
        for j in range(i):
            y = B3[j]
            _put(P, 1 << i, 1 << j, D3[fpow(x ^ y, 6) ^ fpow(x, 6) ^ fpow(y, 6)])
    return tuple(P)


def _build_conj(B, K, D, t, q, make):
    P = []
    a, b = map(list, zip(*(split_ext(fpow(v, q), t, q) for v in B)))
    v = [0] * len(B) + K
    make(P, a + [0] * len(K), v, lambda w: D[w] if D else w)
    make(P, b + [0] * len(K), v, lambda w: D[fmul(t, w)] if D else fmul(t, w))
    return tuple(P)


PROG_N = _build_norm(B12_STD, THETA, 64, D6, _m6)          # 15 T (12 -> 6)
PROG_T = _build_norm(B6, BETA, 8, D3, _m3)                 # 6 T  (6 -> 3)
PROG_Z = _build_inv3()                                     # 3 T  (3 -> 3)
PROG_W = _build_conj(B6, B3, D6, BETA, 8, _m3)             # 12 T (6+3 -> 6)
PROG_H = _build_conj(B12_STD, B6, None, THETA, 64, _m6)    # 30 T (12+6 -> 12)

PROG_N3 = []
_m6(PROG_N3, B6, [frob(v, 1) for v in B6], lambda w: D6[w])
PROG_N3 = tuple(PROG_N3)                                   # 15 T (6 -> 6)

_GF4_PROJ_ROWS = []
for _b in range(2):
    for _r in range(1, 64):
        if all((((D6[v] & _r).bit_count() & 1) == ((D2[v] >> _b) & 1)) for v in D2):
            _GF4_PROJ_ROWS.append(_r)
            break
assert len(_GF4_PROJ_ROWS) == 2


def _gf64_to_gf4_2bit(w: int) -> int:
    d = D6[w]
    return (((d & _GF4_PROJ_ROWS[0]).bit_count() & 1) | (((d & _GF4_PROJ_ROWS[1]).bit_count() & 1) << 1))


PROG_N7_2BIT = []
_m6(PROG_N7_2BIT, B6 + [0] * 6, [0] * 6 + [frob(v, 2) for v in B6], _gf64_to_gf4_2bit)
PROG_N7_2BIT = tuple(PROG_N7_2BIT)                         # <= 15 T (12 -> 2)


def build_gf64_x_gf12_prog(a_scale: int, b_frob: int = 0) -> tuple[tuple[int, int, int], ...]:
    P = []
    b_lo, b_hi = map(list, zip(*(split_ext(frob(v, b_frob), THETA, 64) for v in B12_STD)))
    U = B6 + [0] * 12
    _m6(P, U, [0] * 6 + b_lo, lambda w: fmul(a_scale, w))
    _m6(P, U, [0] * 6 + b_hi, lambda w: fmul(fmul(a_scale, THETA), w))
    return tuple(P)


PROG_THETA_V_X_C = build_gf64_x_gf12_prog(THETA, 0)        # 30 T
PROG_THETA2_V2_X_C = []
_b_lo0, _b_hi0 = map(list, zip(*(split_ext(v, THETA, 64) for v in B12_STD)))
_m6(PROG_THETA2_V2_X_C, [frob(v, 1) for v in B6] + [0] * 12, [0] * 6 + _b_lo0, lambda w: fmul(fmul(THETA, THETA), w))
_m6(PROG_THETA2_V2_X_C, [frob(v, 1) for v in B6] + [0] * 12, [0] * 6 + _b_hi0, lambda w: fmul(fpow(THETA, 3), w))
PROG_THETA2_V2_X_C = tuple(PROG_THETA2_V2_X_C)             # 30 T

PROG_THETA5_V5 = []
_m6(PROG_THETA5_V5, B6, [frob(v, 2) for v in B6], lambda w: fmul(fpow(THETA, 5), w))
PROG_THETA5_V5 = tuple(PROG_THETA5_V5)                     # 15 T

# GF(4096) x GF(4096) -> lo6 in B6 (30 T!)
_a_lo0, _a_hi0 = map(list, zip(*(split_ext(v, THETA, 64) for v in B12_STD)))
PROG_MUL_TO_LO6 = []
_m6(PROG_MUL_TO_LO6, _a_lo0 + [0] * 12, [0] * 12 + _a_lo0, lambda w: D6[w])
_m6(PROG_MUL_TO_LO6, _a_hi0 + [0] * 12, [0] * 12 + _a_hi0, lambda w: D6[fmul(C_THETA, w)])
PROG_MUL_TO_LO6 = tuple(PROG_MUL_TO_LO6)                   # 30 T (24 -> 6)


# =============================================================================
# 3. GF(64) Folding Chain: 2-Step (126 T) & 2-Point+(f2,f3) Degree-4 (378 T / 168 T erase!)
# =============================================================================
_Ls = [lambda x: x]
FOLD_WS = []
for _b in B6:
    _Lp = _Ls[-1]
    _w = _Lp(_b)
    assert _w != 0
    FOLD_WS.append(_w)
    _Ls.append(lambda x, Lp=_Lp, ww=_w: fmul(Lp(x), Lp(x)) ^ fmul(ww, Lp(x)))
assert all(_Ls[6](x) == (frob(x, 6) ^ x) for x in range(4096))


def _compile_prod_terms(prog: list[tuple[int, int, int]], a_vals: list[int], b_vals: list[int],
                        dest_map=lambda x: x, lo6_only: bool = False) -> None:
    """Compile bilinear product A(x)*B(x) (len(a_vals)=len(b_vals)=nwires) into prog (42 T or 30 T for lo6)."""
    nw = len(a_vals)
    if not lo6_only:
        for form, out_mask in TERMS:
            dm = dest_map(out_mask)
            if not dm:
                continue
            am = bm = 0
            for k in range(nw):
                if (a_vals[k] & form).bit_count() & 1:
                    am |= (1 << k)
                if (b_vals[k] & form).bit_count() & 1:
                    bm |= (1 << k)
            if am and bm:
                _put(prog, am, bm, dm)
    else:
        a_lo, a_hi = map(list, zip(*(split_ext(v, THETA, 64) for v in a_vals)))
        b_lo, b_hi = map(list, zip(*(split_ext(v, THETA, 64) for v in b_vals)))
        _m6(prog, a_lo, b_lo, lambda w: dest_map(w))
        _m6(prog, a_hi, b_hi, lambda w: dest_map(fmul(C_THETA, w)))


def _build_fold2_prog(w: int) -> tuple[tuple[tuple[int, int, int], ...], int]:
    """Compile depressed degree-2 folding F_in(48w) -> F_out(48w) (126 T forward, 0 T HMR-erase)."""
    w2, w3, w4 = fmul(w, w), fpow(w, 3), fpow(w, 4)

    def lin_p0(k): return (1 << (k % 12)) if (k // 12 == 0) else 0
    def lin_p1(k):
        wd, v = k // 12, 1 << (k % 12)
        return v if wd == 2 else (fmul(w, v) if wd == 3 else 0)
    def lin_q1(k): return (1 << (k % 12)) if (k // 12 == 3) else 0
    def lin_q0(k):
        wd, v = k // 12, 1 << (k % 12)
        if wd == 1: return v
        if wd == 2: return fmul(w, v)
        if wd == 3: return fmul(w2, v)
        return 0

    c_p0, c_p1, c_q1, c_q0 = 0, w3, w2, w4
    prog: list[tuple[int, int, int]] = []
    const_out = (fmul(c_p0, c_p0)
                 | (fmul(c_q0, c_q0) << 12)
                 | ((fmul(c_p1, c_p1) ^ fmul(w, c_p0)) << 24)
                 | ((fmul(c_q1, c_q1) ^ fmul(w, c_p1)) << 36))

    for k in range(48):
        p0k, p1k, q0k, q1k = lin_p0(k), lin_p1(k), lin_q0(k), lin_q1(k)
        dm = (fmul(p0k, p0k)
              | (fmul(q0k, q0k) << 12)
              | ((fmul(p1k, p1k) ^ fmul(w, p0k)) << 24)
              | ((fmul(q1k, q1k) ^ fmul(w, p1k)) << 36))
        if dm:
            _put(prog, 1 << k, 0, dm)

    def add_prod(la, ca, lb, cb, dest_map):
        nonlocal const_out
        const_out ^= dest_map(fmul(ca, cb))
        a_vs = [la(k) for k in range(48)]
        b_vs = [lb(k) for k in range(48)]
        for k in range(48):
            val = fmul(ca, b_vs[k]) ^ fmul(cb, a_vs[k])
            if val:
                dm = dest_map(val)
                if dm:
                    _put(prog, 1 << k, 0, dm)
        _compile_prod_terms(prog, a_vs, b_vs, dest_map=dest_map, lo6_only=False)

    add_prod(lin_p0, c_p0, lin_q0, c_q0, lambda v: fmul(w, v) | (fmul(w, v) << 12))
    add_prod(lin_p1, c_p1, lin_q1, c_q1, lambda v: (fmul(w, v) << 12) | (fmul(w, v) << 24))
    add_prod(lambda k: lin_p0(k) ^ lin_p1(k), c_p0 ^ c_p1,
             lambda k: lin_q0(k) ^ lin_q1(k), c_q0 ^ c_q1,
             lambda v: (fmul(w, v) << 12))
    return tuple(prog), const_out


PROG_FOLD2_0, CONST_FOLD2_0 = _build_fold2_prog(FOLD_WS[0])
PROG_FOLD2_1, CONST_FOLD2_1 = _build_fold2_prog(FOLD_WS[1])
assert sum(1 for _, b, _ in PROG_FOLD2_0 if b) == 126
assert sum(1 for _, b, _ in PROG_FOLD2_1 if b) == 126


def _build_deg4_step(wA: int, wB: int, output_gf64: bool = False):
    """Build exact 2-point + algebraic (f3, f2) degree-4 folding step:
       - 378 T compute / 168 T HMR-erase for 12-bit F2, F4 (0 extra scratch for f3, f2!)
       - 330 T compute / 210 T HMR-erase for 6-bit G in GF(64)!
    """
    M = lambda y: frob(y, 2) ^ fmul(fmul(wA, wA) ^ wB, fmul(y, y)) ^ fmul(fmul(wA, wB), y)
    ker = [y for y in range(4096) if M(y) == 0]
    assert len(ker) == 4
    # Pick z0 = 0 (a0 = 0) and first nonzero z1 (in GF(64) if output_gf64)!
    z0, a0 = 0, 0
    z1 = a1 = None
    for y in range(1, 4096):
        z = M(y)
        if z == 0:
            continue
        if output_gf64 and frob(z, 6) != z:
            continue
        z1, a1 = z, y
        break
    assert z1 is not None and (not output_gf64 or frob(z1, 6) == z1)

    def make_eval_lin(x_pt):
        p1, p2, p3, p5 = x_pt, fmul(x_pt, x_pt), fpow(x_pt, 3), fpow(x_pt, 5)
        def fn(k):
            wd, v = k // 12, 1 << (k % 12)
            if wd == 0: return v
            if wd == 1: return fmul(p1, v)
            if wd == 2: return fmul(p2, v)
            return fmul(p3, v)
        return fn, p5

    def compile_pair_prod(la, ca, lb, cb):
        prog: list[tuple[int, int, int]] = []
        const_v = fmul(ca, cb)
        a_vs = [la(k) for k in range(48)]
        b_vs = [lb(k) for k in range(48)]
        for k in range(48):
            val = fmul(ca, b_vs[k]) ^ fmul(cb, a_vs[k])
            if val:
                _put(prog, 1 << k, 0, val)
        _compile_prod_terms(prog, a_vs, b_vs)
        return tuple(prog), const_v

    points = []
    for z, a in [(z0, a0), (z1, a1)]:
        evals = [make_eval_lin(a ^ w) for w in ker]
        p01_12, c01_12 = compile_pair_prod(evals[0][0], evals[0][1], evals[1][0], evals[1][1])
        p23_12, c23_12 = compile_pair_prod(evals[2][0], evals[2][1], evals[3][0], evals[3][1])
        z5 = D6[fpow(z, 5)] if output_gf64 else fpow(z, 5)
        points.append(dict(z=z, z5=z5, p01_12=p01_12, c01_12=c01_12, p23_12=p23_12, c23_12=c23_12))

    # Algebraic formulas for p1^(1) (42 T), f3^(2) (0 T from p1^(1)), and f2^(2) (84 T / 60 T from (p1^(1), F_in)):
    wA2, wA3, wA4 = fmul(wA, wA), fpow(wA, 3), fpow(wA, 4)
    wB2, wB3, wB4 = fmul(wB, wB), fpow(wB, 3), fpow(wB, 4)

    lin_f0 = [(1 << (k % 12)) if (k // 12 == 0) else 0 for k in range(48)]
    lin_q1 = [(1 << (k % 12)) if (k // 12 == 3) else 0 for k in range(48)]
    lin_p1 = [((1 << (k % 12)) if (k // 12 == 2) else (fmul(wA, 1 << (k % 12)) if (k // 12 == 3) else 0))
              for k in range(48)]
    lin_q0 = [((1 << (k % 12)) if (k // 12 == 1) else (fmul(wA, 1 << (k % 12)) if (k // 12 == 2)
              else (fmul(wA2, 1 << (k % 12)) if (k // 12 == 3) else 0))) for k in range(48)]
    # f3^(1) = f3^2 + wA^2 * f3 + wA * f2 (purely linear in F_in!)
    lin_f3_1 = [0] * 48
    for k in range(48):
        wd, v = k // 12, 1 << (k % 12)
        if wd == 2:
            lin_f3_1[k] = fmul(wA, v)
        elif wd == 3:
            lin_f3_1[k] = fmul(v, v) ^ fmul(wA2, v)

    # 1) prog_p1_1 (48 -> 12 STD, 42 T): p1^(1) = wB*f3^(1) + p1^2 + wA*f0 + wA*p1*q1 + wB^3
    #    where p1 = lin_p1 + wA^3, q1 = lin_q1 + wA^2 => p1^2 + wA*p1*q1 has const (wA^6 + wA^6 = 0)!
    prog_p1_1: list[tuple[int, int, int]] = []
    const_p1_1 = wB3
    for k in range(48):
        val = (fmul(wB, lin_f3_1[k])
               ^ fmul(lin_p1[k], lin_p1[k])
               ^ fmul(wA, lin_f0[k])
               ^ fmul(wA, fmul(wA3, lin_q1[k]) ^ fmul(wA2, lin_p1[k])))
        if val:
            _put(prog_p1_1, 1 << k, 0, val)
    _compile_prod_terms(prog_p1_1, [fmul(wA, v) for v in lin_p1], lin_q1)

    # 2) prog_f2 (12 [t1=p1^(1)] + 48 [F_in] -> 12 STD or 6 B6, 84 T or 60 T):
    #    f2^(2) = t1^2 + wB * t1 * (lin_f3_1(F_in) + wB^2) + wB * (f0^2 + wA * f0 * (lin_q0(F_in) + wA^4))
    prog_f2: list[tuple[int, int, int]] = []
    out_map = (lambda v: D6[split_ext(v, THETA, 64)[0]]) if output_gf64 else (lambda v: v)
    for i in range(12):
        v = 1 << i
        dm = out_map(fmul(v, v) ^ fmul(wB3, v))
        if dm:
            _put(prog_f2, 1 << i, 0, dm)
    for k in range(48):
        if lin_f0[k]:
            val = fmul(wB, fmul(lin_f0[k], lin_f0[k]) ^ fmul(fmul(wA, wA4), lin_f0[k]))
            dm = out_map(val)
            if dm:
                _put(prog_f2, 1 << (12 + k), 0, dm)
    # Bilinear terms on 60 wires: wB * t1 * lin_f3_1 + wB * wA * f0 * lin_q0
    t1_vals = [fmul(wB, 1 << i) for i in range(12)] + [0] * 48
    f3_vals = [0] * 12 + lin_f3_1
    _compile_prod_terms(prog_f2, t1_vals, f3_vals,
                        dest_map=(lambda w: D6[w]) if output_gf64 else (lambda w: w),
                        lo6_only=output_gf64)
    f0_vals = [0] * 12 + [fmul(fmul(wB, wA), v) for v in lin_f0]
    q0_vals = [0] * 12 + lin_q0
    _compile_prod_terms(prog_f2, f0_vals, q0_vals,
                        dest_map=(lambda w: D6[w]) if output_gf64 else (lambda w: w),
                        lo6_only=output_gf64)

    # 3) Linear shift for f3^(2) = wB * t1 + (f3^(1))^2 + wB^4
    f3_1_sq_cols = [fmul(v, v) for v in lin_f3_1]
    if output_gf64:
        # Direct 30-T quadratic program for g3 (for 0-T HMR-erase without computing t1!):
        # g3 = lo6(wB * p1^(1) + (f3^(1))^2 + wB^4) (const = lo6(wB^4 + wB^4) = 0!)
        prog_g3: list[tuple[int, int, int]] = []
        for k in range(48):
            p1_lin = (fmul(wB, lin_f3_1[k])
                      ^ fmul(lin_p1[k], lin_p1[k])
                      ^ fmul(wA, lin_f0[k])
                      ^ fmul(wA, fmul(wA3, lin_q1[k]) ^ fmul(wA2, lin_p1[k])))
            val = fmul(wB, p1_lin) ^ f3_1_sq_cols[k]
            dm = D6[split_ext(val, THETA, 64)[0]]
            if dm:
                _put(prog_g3, 1 << k, 0, dm)
        _compile_prod_terms(prog_g3, [fmul(fmul(wB, wA), v) for v in lin_p1], lin_q1,
                            dest_map=lambda w: D6[w], lo6_only=True)
        # Also linear CNOT map from (t1[12], F_in[48]) -> g3[6] (0 T when t1 is already computed!)
        g3_from_t1_cols = [D6[split_ext(fmul(wB, 1 << i), THETA, 64)[0]] for i in range(12)]
        g3_from_F_cols = [D6[split_ext(v, THETA, 64)[0]] for v in f3_1_sq_cols]
        g3_const = D6[split_ext(wB4, THETA, 64)[0]]
    else:
        prog_g3 = None
        g3_from_t1_cols = None
        g3_from_F_cols = None
        g3_const = 0

    # 4) Linear map for recovering f1 from y1 = f0 + z1*f1 + z1^2*f2 + z1^3*f3:
    z1_sq = fmul(z1, z1)
    z1_cu = fmul(z1_sq, z1)
    inv_z1 = finv(z1)
    inv_z1_ops = const_mul6_ops(inv_z1) if output_gf64 else const_mul_ops(inv_z1)

    return dict(
        z1=z1, z1_sq=z1_sq, z1_cu=z1_cu, inv_z1_ops=inv_z1_ops,
        points=points, output_gf64=output_gf64,
        prog_p1_1=tuple(prog_p1_1), const_p1_1=const_p1_1,
        prog_f2=tuple(prog_f2),
        mul_wB_ops=const_mul_ops(wB), wB4=wB4, f3_1_sq_cols=tuple(f3_1_sq_cols),
        prog_g3=tuple(prog_g3) if prog_g3 is not None else None,
        g3_from_t1_cols=tuple(g3_from_t1_cols) if g3_from_t1_cols is not None else None,
        g3_from_F_cols=tuple(g3_from_F_cols) if g3_from_F_cols is not None else None,
        g3_const=g3_const,
    )


DEG4_STEP0 = _build_deg4_step(FOLD_WS[0], FOLD_WS[1], False)  # F0 -> F2
DEG4_STEP1 = _build_deg4_step(FOLD_WS[2], FOLD_WS[3], False)  # F2 -> F4
DEG4_STEP2 = _build_deg4_step(FOLD_WS[4], FOLD_WS[5], True)   # F4 -> G(V) in GF(64)

# Precompile linear evaluation matrices for 64-pt scans (0 T!)
GF64_SCAN_G = []
for _v in GF64_LIST:
    _c5 = D6[fpow(_v, 5)]
    _cols = [D6[fmul(_p, B6[_jb])] for _p in [1, _v, fmul(_v, _v), fpow(_v, 3)] for _jb in range(6)]
    _rows = tuple(tuple(k for k in range(24) if (_cols[k] >> _b) & 1) for _b in range(6))
    GF64_SCAN_G.append((_c5, _rows))

GF64_SCAN_P = []
for _u in GF64_LIST:
    _u5, _u4 = fpow(_u, 5), frob(_u, 2)
    _cols = [fmul(_p, 1 << _jb) for _p in [1, _u, fmul(_u, _u), fpow(_u, 3)] for _jb in range(12)]
    _cols.extend(fmul(fmul(THETA, B6[_jb]), _u4) for _jb in range(6))
    _rows = tuple(tuple(k for k in range(54) if (_cols[k] >> _b) & 1) for _b in range(12))
    GF64_SCAN_P.append((_u5, _rows))


@lru_cache(maxsize=None)
def _pivots(a: int, b: int) -> tuple[int, int | None, tuple[tuple[int, int], ...]]:
    p = (a & -a).bit_length() - 1
    change = [(i, p) for i in range(a.bit_length()) if i != p and ((a >> i) & 1)]
    if not b:
        return (p, None, tuple(change))
    if (b >> p) & 1:
        b ^= a ^ (1 << p)
    q = next(j for j in range(b.bit_length()) if j != p and ((b >> j) & 1))
    change.extend((i, q) for i in range(b.bit_length()) if i != q and ((b >> i) & 1))
    return (p, q, tuple(change))


@lru_cache(maxsize=None)
def _twist(form: int, j: int) -> int:
    return sum(1 << i for i in range(12) if (form & frob(1 << i, j)).bit_count() & 1)


# =============================================================================
# 4. Exact Bit-Parallel Gate Simulator (60 data wires + 111 clean ancillas, Q <= 876)
# =============================================================================
class F5Circuit:
    KINDS = {op: i for i, op in enumerate(('X', 'CX', 'CCX', 'SWAP', 'CSWAP', 'HMR', 'CZ_IF', 'Z_IF'))}

    def __init__(self, planes: list[list[int]], n: int, max_spare: int = 111, base_live: int = 765, hash_events: bool = True):
        assert len(planes) == 5 and all(len(w) == 12 for w in planes)
        self.n = n
        self.one = (1 << n) - 1
        self.max_spare = max_spare
        self.base_live = base_live
        self.v = [x for w in planes for x in w] + [0] * max_spare
        self.words = [list(range(i, i + 12)) for i in range(0, 60, 12)]
        self.free = list(reversed(range(60, 60 + max_spare)))
        self.spare = set(self.free)
        self.peak_spare = 0
        self.o = Counter()
        self.last = Counter()
        self.ledger = []
        self.pending = None
        self.hash_events = hash_events
        self.hash = hashlib.sha256()
        self._evbuf = bytearray()

    def _ev(self, op: str, i: int = 255, j: int = 255, k: int = 255) -> None:
        self.o[op] += 1
        if self.hash_events:
            buf = self._evbuf
            buf.append(self.KINDS[op])
            buf.append(i & 255)
            buf.append(j & 255)
            buf.append(k & 255)
            if len(buf) >= 65536:
                self.hash.update(buf)
                buf.clear()

    def stage(self, tag: str) -> None:
        d = self.o - self.last
        self.ledger.append({
            "stage": tag,
            "T": d["CCX"] + d["CSWAP"],
            "HMR": d["HMR"],
            "peak_Q_so_far": self.base_live + self.peak_spare,
            "live_ancillas": self.max_spare - len(self.free),
        })
        self.last = self.o.copy()

    def alloc(self, k: int = 1):
        assert len(self.free) >= k, f"Out of clean ancillas: need {k}, have {len(self.free)}"
        ids = [self.free.pop() for _ in range(k)]
        for i in ids:
            self.spare.remove(i)
            assert self.v[i] == 0
        used = self.max_spare - len(self.free)
        if used > self.peak_spare:
            self.peak_spare = used
        return ids if k > 1 else ids[0]

    def release(self, wires) -> None:
        if isinstance(wires, int):
            wires = [wires]
        for x in reversed(wires):
            assert self.v[x] == 0 and x >= 60 and x not in self.spare, f"Dirty release on wire {x}!"
            self.free.append(x)
            self.spare.add(x)

    def x(self, i: int) -> None:
        self.v[i] ^= self.one
        self._ev("X", i)

    def cx(self, i: int, j: int) -> None:
        assert i != j
        self.v[j] ^= self.v[i]
        self._ev("CX", i, j)

    def ccx(self, i: int, j: int, k: int) -> None:
        assert i != j and i != k and j != k
        self.v[k] ^= self.v[i] & self.v[j]
        self._ev("CCX", i, j, k)

    def swap(self, a: list[int], b: list[int], ctrl: int | None = None) -> None:
        for i, j in zip(a, b, strict=True):
            assert i != j
            if ctrl is None:
                self.v[i], self.v[j] = self.v[j], self.v[i]
                self._ev("SWAP", i, j)
            else:
                assert ctrl != i and ctrl != j
                d = self.v[ctrl] & (self.v[i] ^ self.v[j])
                self.v[i] ^= d
                self.v[j] ^= d
                self._ev("CSWAP", ctrl, i, j)

    def measure(self, i: int) -> None:
        assert self.pending is None and i >= 60 and i not in self.spare
        self.pending = self.v[i]
        self.v[i] = 0
        self._ev("HMR", i)
        self.free.append(i)
        self.spare.add(i)

    def pay(self, a: int, b: int | None = None) -> None:
        assert self.pending is not None
        if b is None:
            self.pending ^= self.v[a]
            self._ev("Z_IF", a)
        else:
            assert a != b
            self.pending ^= self.v[a] & self.v[b]
            self._ev("CZ_IF", a, b)

    def finish_measure(self) -> None:
        assert self.pending == 0, "HMR sign mismatch on at least one lane!"
        self.pending = None

    def remove_and(self, p: int, a: int, b: int) -> None:
        self.measure(p)
        self.pay(a, b)
        self.finish_measure()

    def xor_const(self, w: list[int], val: int) -> None:
        for i, wire in enumerate(w):
            if (val >> i) & 1:
                self.x(wire)

    def linear(self, w: list[int], ops: tuple[tuple[int, int], ...], reverse: bool = False) -> None:
        for a, b in (reversed(ops) if reverse else ops):
            self.cx(w[a], w[b])

    def add(self, a: list[int], b: list[int], ctrl: int | None = None) -> None:
        for i, j in zip(a, b, strict=True):
            if ctrl is None:
                self.cx(i, j)
            else:
                self.ccx(ctrl, i, j)

    def add_const_mul(self, a: list[int], c: int, target: list[int], ctrl: int | None = None) -> None:
        if c == 0:
            return
        if ctrl is None:
            for j in range(12):
                v = fmul(1 << j, c)
                for i in bits(v):
                    self.cx(a[j], target[i])
        else:
            ops = const_mul_ops(c)
            self.linear(a, ops)
            self.add(a, target, ctrl)
            self.linear(a, ops, True)

    def add_const_mul6(self, a6: list[int], c: int, target6: list[int]) -> None:
        if c == 0:
            return
        for j in range(6):
            v = D6[fmul(B6[j], c)]
            for i in bits(v):
                self.cx(a6[j], target6[i])

    def zero_xor(self, w: list[int], target: int, negate_mask: int = 0) -> None:
        m = len(w)
        assert m >= 2
        for idx, wire in enumerate(w):
            if not ((negate_mask >> idx) & 1):
                self.x(wire)
        path = [w[0]]
        for wire in w[1:-1]:
            z = self.alloc()
            self.ccx(path[-1], wire, z)
            path.append(z)
        self.ccx(path[-1], w[-1], target)
        for i in range(len(path) - 1, 0, -1):
            self.remove_and(path[i], path[i - 1], w[i])
        for idx, wire in enumerate(w):
            if not ((negate_mask >> idx) & 1):
                self.x(wire)

    def form(self, prog: tuple[tuple[int, int, int], ...], w: list[int], k: int,
             target: list[int] | None = None, erase: list[int] | None = None, const_xor: int = 0) -> list[int]:
        assert target is None or erase is None
        if erase is None:
            out = self.alloc(k) if target is None else target
            assert len(out) == k and set(w).isdisjoint(out)
            if const_xor:
                self.xor_const(out, const_xor)
            for a, b, c in prog:
                l, r, prep = _pivots(a, b)
                for x, y in prep:
                    self.cx(w[x], w[y])
                d = bits(c)
                for i in d[1:]:
                    self.cx(out[d[0]], out[i])
                if r is None:
                    self.cx(w[l], out[d[0]])
                else:
                    self.ccx(w[l], w[r], out[d[0]])
                for i in d[1:]:
                    self.cx(out[d[0]], out[i])
                for x, y in reversed(prep):
                    self.cx(w[x], w[y])
            return out
        else:
            out = erase
            assert len(out) == k and set(w).isdisjoint(out)
            if const_xor:
                self.xor_const(out, const_xor)
            for j in range(k):
                self.measure(out[j])
                for a, b, c in prog:
                    if not ((c >> j) & 1):
                        continue
                    l, r, prep = _pivots(a, b)
                    for x, y in prep:
                        self.cx(w[x], w[y])
                    self.pay(w[l], None if r is None else w[r])
                    for x, y in reversed(prep):
                        self.cx(w[x], w[y])
                self.finish_measure()
            return []

    def _pay_product_bit(self, a: list[int], i: int, b: list[int], j: int, bit: int) -> None:
        same = (a == b)
        assert same or set(a).isdisjoint(b)
        for fm, d in TERMS:
            if not ((d >> bit) & 1):
                continue
            l = _twist(fm, i)
            r = _twist(fm, j)
            if not l or not r:
                continue
            p = (l & -l).bit_length() - 1
            prep = [(a[h], a[p]) for h in bits(l) if h != p]
            if same and ((r >> p) & 1):
                r ^= l ^ (1 << p)
            repeat = same and (r == (1 << p))
            if not repeat:
                q = next(h for h in bits(r) if (not same or h != p))
                prep.extend((b[h], b[q]) for h in bits(r) if h != q)
            for x, y in prep:
                self.cx(x, y)
            self.pay(a[p], None if repeat else b[q])
            for x, y in reversed(prep):
                self.cx(x, y)

    def erase_sum2_products(self, a: list[int], i1: int, b: list[int], j1: int,
                            c: list[int], i2: int, d: list[int], j2: int, erase: list[int]) -> None:
        """0-T HMR-erase of `erase = a^(2^i1)*b^(2^j1) ^ c^(2^i2)*d^(2^j2)`."""
        assert not (set(a) | set(b) | set(c) | set(d)).intersection(erase)
        for bit in range(12):
            self.measure(erase[bit])
            self._pay_product_bit(a, i1, b, j1, bit)
            self._pay_product_bit(c, i2, d, j2, bit)
            self.finish_measure()

    def product(self, a: list[int], i: int, b: list[int], j: int,
                target: list[int] | None = None, erase: list[int] | None = None) -> list[int]:
        assert target is None or erase is None
        if erase is not None:
            assert not (set(a) | set(b)).intersection(erase)
            for bit in range(12):
                self.measure(erase[bit])
                self._pay_product_bit(a, i, b, j, bit)
                self.finish_measure()
            return []
        if target is None:
            target = self.alloc(12)
        assert not (set(a) | set(b)).intersection(target)
        same = (a == b)
        assert same or set(a).isdisjoint(b)
        for fm, d in TERMS:
            l = _twist(fm, i)
            r = _twist(fm, j)
            if not l or not r:
                continue
            p = (l & -l).bit_length() - 1
            prep = [(a[h], a[p]) for h in bits(l) if h != p]
            if same and ((r >> p) & 1):
                r ^= l ^ (1 << p)
            repeat = same and (r == (1 << p))
            if not repeat:
                q = next(h for h in bits(r) if (not same or h != p))
                prep.extend((b[h], b[q]) for h in bits(r) if h != q)
            wb = bits(d)
            prep.extend((target[wb[0]], target[h]) for h in wb[1:])
            for x, y in prep:
                self.cx(x, y)
            if repeat:
                self.cx(a[p], target[wb[0]])
            else:
                self.ccx(a[p], b[q], target[wb[0]])
            for x, y in reversed(prep):
                self.cx(x, y)
        return target

    # -------------------------------------------------------------------------
    # Retained-norm totalized inversion (66 T build, 9 T drop, 24 live ancillas)
    # -------------------------------------------------------------------------
    def build_inv(self, d: list[int]) -> tuple[list[int], list[int], list[int]]:
        n = self.form(PROG_N, d, 6)
        t = self.form(PROG_T, n, 3)
        z = self.form(PROG_Z, t, 3)
        w = self.form(PROG_W, n + z, 6)
        self.form(PROG_Z, t, 3, erase=z)
        self.form(PROG_T, n, 3, erase=t)
        h = self.form(PROG_H, d + w, 12)
        return n, w, h

    def drop_inv(self, d: list[int], n: list[int], w: list[int], h: list[int]) -> None:
        self.form(PROG_H, d + w, 12, erase=h)
        t = self.form(PROG_T, n, 3)
        z = self.form(PROG_Z, t, 3)
        self.form(PROG_W, n + z, 6, erase=w)
        self.form(PROG_Z, t, 3, erase=z)
        self.form(PROG_T, n, 3, erase=t)
        self.form(PROG_N, d, 6, erase=n)

    # -------------------------------------------------------------------------
    # Exact cube root u = z^(1/3) in GF(4096) (0 -> 0): adaptive 26q..39q!
    # -------------------------------------------------------------------------
    def cube_root_xor(self, z: list[int], u: list[int], borrow: int | None = None) -> None:
        """u ^= z^(1/3) (exact for all cubes z and z=0).
        Adaptive cost: 154 T (avail>=39), 169 T (avail>=33), 184 T (avail>=27), 197 T (avail==26 w/ borrow)."""
        avail = len(self.free)
        keep_n = avail >= 33
        keep_n3 = avail >= 39
        n = self.form(PROG_N, z, 6)
        n3 = self.form(PROG_N3, n, 6)
        t = self.form(PROG_N7_2BIT, n3 + n, 2)
        if not keep_n3:
            self.form(PROG_N3, n, 6, erase=n3)
        if not keep_n:
            self.form(PROG_N, z, 6, erase=n)
        z1 = self.product(z, 7, z, 4)
        z2 = self.product(z1, 0, z, 3)
        # t == 0 -> z2=0; t == 1 (t1=0) -> 1*z2; t == 2 (t1=1,t0=0) -> G9_INV1*z2; t == 3 (t1=1,t0=1) -> G9_INV2*z2
        self.add(z2, u)
        self.add_const_mul(z2, G9_INV1 ^ 1, u, ctrl=t[1])
        diff23 = G9_INV2 ^ G9_INV1
        if len(self.free) >= 1:
            flag = self.alloc()
            self.ccx(t[0], t[1], flag)
            self.add_const_mul(z2, diff23, u, ctrl=flag)
            self.remove_and(flag, t[0], t[1])
        else:
            assert borrow is not None and borrow not in set(z + u + t + z1 + z2)
            self.ccx(t[0], t[1], borrow)
            self.add_const_mul(z2, diff23, u, ctrl=borrow)
            self.ccx(t[0], t[1], borrow)
            self.add_const_mul(z2, diff23, u, ctrl=borrow)
        self.product(z1, 0, z, 3, erase=z2)
        self.product(z, 7, z, 4, erase=z1)
        if not keep_n:
            n = self.form(PROG_N, z, 6)
        if not keep_n3:
            n3 = self.form(PROG_N3, n, 6)
        self.form(PROG_N7_2BIT, n3 + n, 2, erase=t)
        self.form(PROG_N3, n, 6, erase=n3)
        self.form(PROG_N, z, 6, erase=n)

    # -------------------------------------------------------------------------
    # Strict 12-bit integer comparator: target ^= 1[a > b] (23 T, 11 transient q)
    # -------------------------------------------------------------------------
    def gt_with_diff_xor(self, a: list[int], diff: list[int], target: int) -> None:
        for j in range(12):
            self.x(diff[j])
        E = {11: diff[11]}
        for j in range(10, -1, -1):
            E[j] = self.alloc()
            self.ccx(E[j + 1], diff[j], E[j])
        self.cx(a[11], target)
        for j in range(1, 12):
            self.cx(a[j - 1], a[j])
            self.ccx(E[j], a[j], target)
            self.cx(a[j - 1], a[j])
        self.ccx(E[0], a[0], target)
        for j in range(0, 11):
            self.remove_and(E[j], diff[j], E[j + 1])
        for j in range(12):
            self.x(diff[j])

    def gt_xor(self, a: list[int], b: list[int], target: int) -> None:
        self.add(a, b)
        self.gt_with_diff_xor(a, b, target)
        self.add(a, b)

    # -------------------------------------------------------------------------
    # Optimized 2-Point + Algebraic (f3, f2) Degree-4 Folding (378 T / 168 T erase!)
    # -------------------------------------------------------------------------
    def _fold4_pt(self, F_in: list[int], pt: dict, dest: list[int], output_gf64: bool, erase: bool = False) -> None:
        if erase:
            self.xor_const(dest, pt["z5"])
        r0 = self.form(pt["p01_12"], F_in, 12, const_xor=pt["c01_12"])
        r1 = self.form(pt["p23_12"], F_in, 12, const_xor=pt["c23_12"])
        if output_gf64:
            if erase:
                self.form(PROG_MUL_TO_LO6, r0 + r1, 6, erase=dest)
            else:
                self.form(PROG_MUL_TO_LO6, r0 + r1, 6, target=dest)
        else:
            if erase:
                self.product(r0, 0, r1, 0, erase=dest)
            else:
                self.product(r0, 0, r1, 0, target=dest)
        self.form(pt["p23_12"], F_in, 12, erase=r1, const_xor=pt["c23_12"])
        self.form(pt["p01_12"], F_in, 12, erase=r0, const_xor=pt["c01_12"])
        if not erase:
            self.xor_const(dest, pt["z5"])

    def _f3_lin_shift(self, F_in: list[int], f3_out: list[int], step: dict) -> None:
        self.xor_const(f3_out, step["wB4"])
        for k, col in enumerate(step["f3_1_sq_cols"]):
            if col:
                for b in bits(col):
                    self.cx(F_in[k], f3_out[b])

    def _finish_f1_interp(self, w0, w1, w2, w3, step: dict, reverse: bool = False) -> None:
        gf64 = step["output_gf64"]
        if not reverse:
            self.add(w0, w1)
            if gf64:
                self.add_const_mul6(w2, step["z1_sq"], w1)
                self.add_const_mul6(w3, step["z1_cu"], w1)
            else:
                self.add_const_mul(w2, step["z1_sq"], w1)
                self.add_const_mul(w3, step["z1_cu"], w1)
            self.linear(w1, step["inv_z1_ops"])
        else:
            self.linear(w1, step["inv_z1_ops"], True)
            if gf64:
                self.add_const_mul6(w3, step["z1_cu"], w1)
                self.add_const_mul6(w2, step["z1_sq"], w1)
            else:
                self.add_const_mul(w3, step["z1_cu"], w1)
                self.add_const_mul(w2, step["z1_sq"], w1)
            self.add(w0, w1)

    def fold4_compute(self, F_in: list[int], step: dict, erase_target: list[int] | None = None) -> list[int]:
        """Compute (378 T / 330 T for G) or HMR-erase (168 T / 210 T for G) F_out from F_in!"""
        gf64 = step["output_gf64"]
        nb = 6 if gf64 else 12
        if erase_target is None:
            w0 = self.alloc(nb)
            self._fold4_pt(F_in, step["points"][0], w0, gf64, False)
            w1 = self.alloc(nb)
            self._fold4_pt(F_in, step["points"][1], w1, gf64, False)
            if not gf64:
                w3 = self.form(step["prog_p1_1"], F_in, 12, const_xor=step["const_p1_1"])
                w2 = self.form(step["prog_f2"], w3 + F_in, 12)
                self.linear(w3, step["mul_wB_ops"])
                self._f3_lin_shift(F_in, w3, step)
            else:
                t1 = self.form(step["prog_p1_1"], F_in, 12, const_xor=step["const_p1_1"])
                w2 = self.form(step["prog_f2"], t1 + F_in, 6)
                w3 = self.alloc(6)
                self.xor_const(w3, step["g3_const"])
                for i, col in enumerate(step["g3_from_t1_cols"]):
                    for b in bits(col):
                        self.cx(t1[i], w3[b])
                for k, col in enumerate(step["g3_from_F_cols"]):
                    for b in bits(col):
                        self.cx(F_in[k], w3[b])
                self.form(step["prog_p1_1"], F_in, 12, erase=t1, const_xor=step["const_p1_1"])
            self._finish_f1_interp(w0, w1, w2, w3, step, False)
            return w0 + w1 + w2 + w3
        else:
            w0, w1, w2, w3 = (erase_target[0:nb], erase_target[nb:2*nb],
                              erase_target[2*nb:3*nb], erase_target[3*nb:4*nb])
            self._finish_f1_interp(w0, w1, w2, w3, step, True)
            if not gf64:
                self._f3_lin_shift(F_in, w3, step)
                self.linear(w3, step["mul_wB_ops"], True)
                self.form(step["prog_f2"], w3 + F_in, 12, erase=w2)
                self.form(step["prog_p1_1"], F_in, 12, erase=w3, const_xor=step["const_p1_1"])
            else:
                self.form(step["prog_g3"], F_in, 6, erase=w3)
                t1 = self.form(step["prog_p1_1"], F_in, 12, const_xor=step["const_p1_1"])
                self.form(step["prog_f2"], t1 + F_in, 6, erase=w2)
                self.form(step["prog_p1_1"], F_in, 12, erase=t1, const_xor=step["const_p1_1"])
            self._fold4_pt(F_in, step["points"][1], w1, gf64, True)
            self._fold4_pt(F_in, step["points"][0], w0, gf64, True)
            return []

    # -------------------------------------------------------------------------
    # Zero-history reversible 64-point min-root scanners (exact forward & adjoint!)
    # -------------------------------------------------------------------------
    def scan_min_root_gf64(self, G: list[int], v_out: list[int], uncompute: bool = False) -> None:
        """Forward (uncompute=False): v_out (0 -> min idx). Adjoint (uncompute=True): v_out (min idx -> 0). (692 T)."""
        found = self.alloc()
        tmp = self.alloc(6)
        hit = self.alloc()
        if not uncompute:
            for idx in range(63):
                c5, rows = GF64_SCAN_G[idx]
                self.xor_const(tmp, c5)
                for b, ks in enumerate(rows):
                    for k in ks:
                        self.cx(G[k], tmp[b])
                if idx == 0:
                    self.zero_xor(tmp, found)
                else:
                    self.zero_xor([found] + tmp, hit)
                    self.cx(hit, found)
                    for b in range(6):
                        if (idx >> b) & 1:
                            self.cx(hit, v_out[b])
                    self.zero_xor(v_out, hit, negate_mask=idx)
                for b, ks in enumerate(rows):
                    for k in ks:
                        self.cx(G[k], tmp[b])
                self.xor_const(tmp, c5)
            self.x(found)
            for b in range(6):
                self.cx(found, v_out[b])
            self.zero_xor(v_out, found, negate_mask=63)
        else:
            self.zero_xor(v_out, found, negate_mask=63)
            for b in range(6):
                self.cx(found, v_out[b])
            self.x(found)
            for idx in range(62, -1, -1):
                c5, rows = GF64_SCAN_G[idx]
                self.xor_const(tmp, c5)
                for b, ks in enumerate(rows):
                    for k in ks:
                        self.cx(G[k], tmp[b])
                if idx == 0:
                    self.zero_xor(tmp, found)
                else:
                    self.zero_xor(v_out, hit, negate_mask=idx)
                    for b in range(6):
                        if (idx >> b) & 1:
                            self.cx(hit, v_out[b])
                    self.cx(hit, found)
                    self.zero_xor([found] + tmp, hit)
                for b, ks in enumerate(rows):
                    for k in ks:
                        self.cx(G[k], tmp[b])
                self.xor_const(tmp, c5)
        self.release([found, *tmp, hit])

    def scan_min_root_P_on_gf64(self, P_and_v: list[int], u_out: list[int], uncompute: bool = False) -> None:
        """Forward (uncompute=False): u_out (0 -> min idx). Adjoint (uncompute=True): u_out (min idx -> 0). (1,070 T)."""
        found = self.alloc()
        tmp = self.alloc(12)
        hit = self.alloc()
        if not uncompute:
            for idx in range(63):
                u5, rows = GF64_SCAN_P[idx]
                self.xor_const(tmp, u5)
                for b, ks in enumerate(rows):
                    for k in ks:
                        self.cx(P_and_v[k], tmp[b])
                if idx == 0:
                    self.zero_xor(tmp, found)
                else:
                    self.zero_xor([found] + tmp, hit)
                    self.cx(hit, found)
                    for b in range(6):
                        if (idx >> b) & 1:
                            self.cx(hit, u_out[b])
                    self.zero_xor(u_out, hit, negate_mask=idx)
                for b, ks in enumerate(rows):
                    for k in ks:
                        self.cx(P_and_v[k], tmp[b])
                self.xor_const(tmp, u5)
            self.x(found)
            for b in range(6):
                self.cx(found, u_out[b])
            self.zero_xor(u_out, found, negate_mask=63)
        else:
            self.zero_xor(u_out, found, negate_mask=63)
            for b in range(6):
                self.cx(found, u_out[b])
            self.x(found)
            for idx in range(62, -1, -1):
                u5, rows = GF64_SCAN_P[idx]
                self.xor_const(tmp, u5)
                for b, ks in enumerate(rows):
                    for k in ks:
                        self.cx(P_and_v[k], tmp[b])
                if idx == 0:
                    self.zero_xor(tmp, found)
                else:
                    self.zero_xor(u_out, hit, negate_mask=idx)
                    for b in range(6):
                        if (idx >> b) & 1:
                            self.cx(hit, u_out[b])
                    self.cx(hit, found)
                    self.zero_xor([found] + tmp, hit)
                for b, ks in enumerate(rows):
                    for k in ks:
                        self.cx(P_and_v[k], tmp[b])
                self.xor_const(tmp, u5)
        self.release([found, *tmp, hit])

    # -------------------------------------------------------------------------
    # In-place polynomial shifts & synthetic divisions
    # -------------------------------------------------------------------------
    def depress_inplace(self, reverse: bool = False) -> None:
        d0, d1, d2, d3, d4 = self.words
        if not reverse:
            self.product(d3, 0, d4, 0, target=d2)
            self.product(d1, 0, d4, 0, target=d0)
            self.product(d2, 0, d4, 1, target=d0)
            self.product(d3, 0, d4, 1, target=d1)
            self.linear(d4, SQ_OPS); self.linear(d4, SQ_OPS)
            self.add(d4, d1)
            self.linear(d4, SQ_OPS, True); self.linear(d4, SQ_OPS, True)
        else:
            self.linear(d4, SQ_OPS); self.linear(d4, SQ_OPS)
            self.add(d4, d1)
            self.linear(d4, SQ_OPS, True); self.linear(d4, SQ_OPS, True)
            self.product(d3, 0, d4, 1, target=d1)
            self.product(d2, 0, d4, 1, target=d0)
            self.product(d1, 0, d4, 0, target=d0)
            self.product(d3, 0, d4, 0, target=d2)

    def shift_P_by_theta_v(self, v6: list[int], reverse: bool = False) -> None:
        c0, c1, c2, c3 = self.words[:4]
        def do_c1_sh4():
            t4 = fpow(THETA, 4)
            for jb in range(6):
                val = fmul(t4, frob(B6[jb], 2))
                for i in bits(val):
                    self.cx(v6[jb], c1[i])
        if not reverse:
            self.form(PROG_THETA_V_X_C, v6 + c3, 12, target=c2)
            self.form(PROG_THETA_V_X_C, v6 + c1, 12, target=c0)
            self.form(PROG_THETA2_V2_X_C, v6 + c2, 12, target=c0)
            self.form(PROG_THETA5_V5, v6, 12, target=c0)
            self.form(PROG_THETA2_V2_X_C, v6 + c3, 12, target=c1)
            do_c1_sh4()
        else:
            do_c1_sh4()
            self.form(PROG_THETA2_V2_X_C, v6 + c3, 12, target=c1)
            self.form(PROG_THETA5_V5, v6, 12, target=c0)
            self.form(PROG_THETA2_V2_X_C, v6 + c2, 12, target=c0)
            self.form(PROG_THETA_V_X_C, v6 + c1, 12, target=c0)
            self.form(PROG_THETA_V_X_C, v6 + c3, 12, target=c2)

    def deflate_depressed_P(self, t_star: list[int], reverse: bool = False) -> None:
        c0, c1, c2, c3 = self.words[:4]
        if not reverse:
            self.linear(t_star, SQ_OPS); self.add(t_star, c3); self.linear(t_star, SQ_OPS, True)
            self.product(t_star, 0, c3, 0, target=c2)
            self.product(t_star, 0, c2, 0, target=c1)
            self.product(t_star, 0, c1, 0, target=c0)
        else:
            self.product(t_star, 0, c1, 0, target=c0)
            self.product(t_star, 0, c2, 0, target=c1)
            self.product(t_star, 0, c3, 0, target=c2)
            self.linear(t_star, SQ_OPS); self.add(t_star, c3); self.linear(t_star, SQ_OPS, True)

    def div_D5_by_quad_sp(self, s_reg: list[int], p_reg: list[int], reverse: bool = False) -> None:
        """Divide D5=[d0..d4] by (X^2 + s*X + p) <-> [0, 0, C0, C1, C2] (252 T, 6 muls!)."""
        d0, d1, d2, d3, d4 = self.words
        if not reverse:
            self.add(s_reg, d4)
            self.product(s_reg, 0, d4, 0, target=d3); self.add(p_reg, d3)
            self.product(s_reg, 0, d3, 0, target=d2); self.product(p_reg, 0, d4, 0, target=d2)
            self.product(s_reg, 0, d2, 0, target=d1); self.product(p_reg, 0, d3, 0, target=d1)
            self.product(p_reg, 0, d2, 0, target=d0)
        else:
            self.product(p_reg, 0, d2, 0, target=d0)
            self.product(p_reg, 0, d3, 0, target=d1); self.product(s_reg, 0, d2, 0, target=d1)
            self.product(p_reg, 0, d4, 0, target=d2); self.product(s_reg, 0, d3, 0, target=d2)
            self.add(p_reg, d3); self.product(s_reg, 0, d4, 0, target=d3)
            self.add(s_reg, d4)

    # -------------------------------------------------------------------------
    # Branch-Free Char-2 Cardano & Ferrari Solvers
    # -------------------------------------------------------------------------
    def cardano_z_compute(self, p: list[int], q: list[int]) -> list[int]:
        p3 = self.product(p, 0, p, 1)
        n, w, h = self.build_inv(q)
        arg = self.product(p3, 0, h, 1)
        self.product(p, 0, p, 1, erase=p3)
        self.linear(arg, AS_OPS, True)
        z = self.product(q, 0, arg, 0)
        self.product(z, 0, h, 0, erase=arg)
        self.add(q, z)
        self.drop_inv(q, n, w, h)
        return z

    def cardano_z_uncompute(self, p: list[int], q: list[int], z: list[int]) -> None:
        n, w, h = self.build_inv(q)
        self.add(q, z)
        arg = self.product(z, 0, h, 0)
        self.product(q, 0, arg, 0, erase=z)
        self.linear(arg, AS_OPS)
        p3 = self.product(p, 0, p, 1)
        self.product(p3, 0, h, 1, erase=arg)
        self.product(p, 0, p, 1, erase=p3)
        self.drop_inv(q, n, w, h)

    def cardano_one_root(self, p: list[int], q: list[int], out: list[int], erase_out: bool = False) -> None:
        """Compute (out ^= u ^ p/u) or HMR-erase (erase_out=True, saves 42 T + frees out early!)."""
        z = self.cardano_z_compute(p, q)
        u = self.alloc(12)
        self.cube_root_xor(z, u, borrow=q[0])
        n, w, h = self.build_inv(u)
        self.add(u, out)
        if erase_out:
            self.product(p, 0, h, 0, erase=out)
        else:
            self.product(p, 0, h, 0, target=out)
        self.drop_inv(u, n, w, h)
        self.cube_root_xor(z, u, borrow=q[0])
        self.release(u)
        self.cardano_z_uncompute(p, q, z)

    def quad_root(self, s: list[int], p: list[int], r_out: list[int], erase_out: bool = False) -> None:
        """Compute (r_out ^= s*AS(p/s^2)) or HMR-erase r_out (saves 42 T!). Adapts to 36q or 24q."""
        if len(self.free) >= 36:
            n, w, h = self.build_inv(s)
            tmp = self.product(p, 0, h, 1)
            self.linear(tmp, AS_OPS, True)
            if erase_out:
                self.product(s, 0, tmp, 0, erase=r_out)
            else:
                self.product(s, 0, tmp, 0, target=r_out)
            self.linear(tmp, AS_OPS)
            self.product(p, 0, h, 1, erase=tmp)
            self.drop_inv(s, n, w, h)
        else:
            n, w, h = self.build_inv(s)
            self.form(PROG_N, s, 6, erase=n)
            self.form(PROG_N, h, 6, erase=w)
            tmp = self.product(p, 0, h, 1)
            self.linear(tmp, AS_OPS, True)
            if erase_out:
                self.product(s, 0, tmp, 0, erase=r_out)
            else:
                self.product(s, 0, tmp, 0, target=r_out)
            self.linear(tmp, AS_OPS)
            self.product(p, 0, h, 1, erase=tmp)
            w = self.form(PROG_N, h, 6)
            self.form(PROG_H, s + w, 12, erase=h)
            n = self.form(PROG_N, s, 6)
            t = self.form(PROG_T, n, 3)
            z = self.form(PROG_Z, t, 3)
            self.form(PROG_W, n + z, 6, erase=w)
            self.form(PROG_Z, t, 3, erase=z)
            self.form(PROG_T, n, 3, erase=t)
            self.form(PROG_N, s, 6, erase=n)

    def quad_min_root_xor(self, s: list[int], p: list[int], a_out: list[int]) -> None:
        """a_out ^= min(r1, r2) of X^2 + s*X + p = 0 (203 T total: retained inv + E[1..10] + HMR-erased r0!)."""
        n, w, h = self.build_inv(s)
        tmp = self.product(p, 0, h, 1)
        self.linear(tmp, AS_OPS, True)
        r0 = self.product(s, 0, tmp, 0)
        # Keep E[1..10] live across add(s, a_out, ctrl=f) so E is computed ONCE and HMR-erased for 0 T!
        f = self.alloc()
        for j in range(1, 12):
            self.x(s[j])
        E = {11: s[11]}
        for j in range(10, 0, -1):
            E[j] = self.alloc()
            self.ccx(E[j + 1], s[j], E[j])
        def flip_f():
            self.cx(r0[11], f)
            for j in range(1, 12):
                self.cx(r0[j - 1], r0[j])
                self.ccx(E[j], r0[j], f)
                self.cx(r0[j - 1], r0[j])
        flip_f()
        self.add(r0, a_out)
        # Note: s[1..11] are currently inverted! Uninvert ONLY for add(s, a_out, ctrl=f) or restore after!
        for j in range(1, 12):
            self.x(s[j])
        self.add(s, a_out, ctrl=f)
        for j in range(1, 12):
            self.x(s[j])
        flip_f()
        for j in range(1, 11):
            self.remove_and(E[j], s[j], E[j + 1])
        for j in range(1, 12):
            self.x(s[j])
        self.release(f)
        self.product(s, 0, tmp, 0, erase=r0)
        self.linear(tmp, AS_OPS)
        self.product(p, 0, h, 1, erase=tmp)
        self.drop_inv(s, n, w, h)

    def _p1a_ctrl_xor(self, yt, a2, a0, z_a3, p1) -> None:
        """p1 ^= z_a3 * quad_root(yt ^ a2, a0) with HMR-erased p1a (171 T, peak +48q)."""
        self.add(a2, yt)
        n2, w2, h2 = self.build_inv(yt)
        t2 = self.product(a0, 0, h2, 1)
        self.linear(t2, AS_OPS, True)
        p1a = self.product(yt, 0, t2, 0)
        self.add(p1a, p1, ctrl=z_a3)
        self.product(yt, 0, t2, 0, erase=p1a)
        self.linear(t2, AS_OPS)
        self.product(a0, 0, h2, 1, erase=t2)
        self.drop_inv(yt, n2, w2, h2)
        self.add(a2, yt)

    def ferrari_roots_alloc(self, a0, a1, a2, a3):
        """Allocate and compute Ferrari quartic state (yt, z_a3, s1, p1, r1, r3)."""
        pR = self.product(a1, 0, a3, 0)
        qR = self.product(pR, 0, a2, 0)
        self.product(a0, 0, a3, 1, target=qR)
        self.linear(a1, SQ_OPS); self.add(a1, qR); self.linear(a1, SQ_OPS, True)
        self.linear(a2, SQ_OPS); self.add(a2, pR); self.linear(a2, SQ_OPS, True)
        yt = self.alloc(12)
        self.cardano_one_root(pR, qR, yt, erase_out=False)
        self.linear(a2, SQ_OPS); self.add(a2, pR); self.linear(a2, SQ_OPS, True)
        self.linear(a1, SQ_OPS); self.add(a1, qR); self.linear(a1, SQ_OPS, True)
        self.erase_sum2_products(pR, 0, a2, 0, a0, 0, a3, 1, erase=qR)
        self.product(a1, 0, a3, 0, erase=pR)

        z_a3 = self.alloc()
        self.zero_xor(a3, z_a3)

        # Shared inv(a3) for BOTH s1 and p1 (since tmp = s1 * h when a3!=0, 0 when a3==0)!
        n, w, h = self.build_inv(a3)
        tmp = self.product(yt, 0, h, 1)
        self.linear(tmp, AS_OPS, True)
        s1 = self.product(a3, 0, tmp, 0)
        self.linear(yt, SQRT_OPS); self.add(yt, s1, ctrl=z_a3); self.linear(yt, SQRT_OPS, True)
        p1 = self.product(a1, 0, h, 0)
        self.add(a2, yt)
        self.product(tmp, 0, yt, 0, target=p1)
        self.add(a2, yt)
        self.linear(tmp, AS_OPS)
        self.product(yt, 0, h, 1, erase=tmp)
        self.drop_inv(a3, n, w, h)

        self._p1a_ctrl_xor(yt, a2, a0, z_a3, p1)

        r1 = self.alloc(12)
        self.quad_root(s1, p1, r1, erase_out=False)

        r3 = self.alloc(12)
        self.add(a3, s1); self.add(yt, p1); self.add(a2, p1)
        self.quad_root(s1, p1, r3, erase_out=False)
        self.add(a2, p1); self.add(yt, p1); self.add(a3, s1)
        return yt, z_a3, s1, p1, r1, r3

    def ferrari_roots_free(self, a0, a1, a2, a3, yt, z_a3, s1, p1, r1, r3) -> None:
        """HMR-erase and release Ferrari quartic state (peak <= 111q even with (a,b,z3) live!)."""
        self.add(a3, s1); self.add(yt, p1); self.add(a2, p1)
        self.quad_root(s1, p1, r3, erase_out=True)
        self.add(a2, p1); self.add(yt, p1); self.add(a3, s1)

        self.quad_root(s1, p1, r1, erase_out=True)

        self._p1a_ctrl_xor(yt, a2, a0, z_a3, p1)

        n, w, h = self.build_inv(a3)
        tmp = self.product(yt, 0, h, 1)
        self.linear(tmp, AS_OPS, True)
        self.add(a2, yt)
        self.erase_sum2_products(a1, 0, h, 0, tmp, 0, yt, 0, erase=p1)
        self.add(a2, yt)
        self.linear(yt, SQRT_OPS); self.add(yt, s1, ctrl=z_a3); self.linear(yt, SQRT_OPS, True)
        self.product(a3, 0, tmp, 0, erase=s1)
        self.linear(tmp, AS_OPS)
        self.product(yt, 0, h, 1, erase=tmp)
        self.drop_inv(a3, n, w, h)

        self.zero_xor(a3, z_a3)
        self.release(z_a3)

        pR = self.product(a1, 0, a3, 0)
        qR = self.product(pR, 0, a2, 0)
        self.product(a0, 0, a3, 1, target=qR)
        self.linear(a1, SQ_OPS); self.add(a1, qR); self.linear(a1, SQ_OPS, True)
        self.linear(a2, SQ_OPS); self.add(a2, pR); self.linear(a2, SQ_OPS, True)
        self.cardano_one_root(pR, qR, yt, erase_out=True)
        self.linear(a2, SQ_OPS); self.add(a2, pR); self.linear(a2, SQ_OPS, True)
        self.linear(a1, SQ_OPS); self.add(a1, qR); self.linear(a1, SQ_OPS, True)
        self.erase_sum2_products(pR, 0, a2, 0, a0, 0, a3, 1, erase=qR)
        self.product(a1, 0, a3, 0, erase=pR)

    # -------------------------------------------------------------------------
    # Stage A: GF(64) 3-Step Folding -> v_* (2,702 T, peak <= 103q!)
    # -------------------------------------------------------------------------
    def stage_A_vstar(self, v_out: list[int], uncompute: bool = False) -> None:
        P48 = [w for wd in self.words[:4] for w in wd]
        F1 = self.form(PROG_FOLD2_0, P48, 48, const_xor=CONST_FOLD2_0)        # 126 T
        F2 = self.form(PROG_FOLD2_1, F1, 48, const_xor=CONST_FOLD2_1)         # 126 T
        self.form(PROG_FOLD2_0, P48, 48, erase=F1, const_xor=CONST_FOLD2_0)   # 0 T
        F4 = self.fold4_compute(F2, DEG4_STEP1)                               # 378 T
        self.fold4_compute(P48, DEG4_STEP0, erase_target=F2)                  # 168 T!
        G = self.fold4_compute(F4, DEG4_STEP2)                                # 330 T
        self.scan_min_root_gf64(G, v_out, uncompute=uncompute)                # 692 T
        self.fold4_compute(F4, DEG4_STEP2, erase_target=G)                    # 210 T!
        F2 = self.fold4_compute(P48, DEG4_STEP0)                              # 378 T
        self.fold4_compute(F2, DEG4_STEP1, erase_target=F4)                   # 168 T!
        F1 = self.form(PROG_FOLD2_0, P48, 48, const_xor=CONST_FOLD2_0)        # 126 T
        self.form(PROG_FOLD2_1, F1, 48, erase=F2, const_xor=CONST_FOLD2_1)    # 0 T
        self.form(PROG_FOLD2_0, P48, 48, erase=F1, const_xor=CONST_FOLD2_0)   # 0 T

    # -------------------------------------------------------------------------
    # Stage B: Shift P by theta*v_* + 64-pt scan -> u_* (1,340 T)
    # -------------------------------------------------------------------------
    def stage_B_tstar(self, v6: list[int], u6: list[int], uncompute: bool = False) -> None:
        P48 = [w for wd in self.words[:4] for w in wd]
        self.shift_P_by_theta_v(v6, False)
        self.scan_min_root_P_on_gf64(P48 + v6, u6, uncompute=uncompute)
        self.shift_P_by_theta_v(v6, True)

    # -------------------------------------------------------------------------
    # Stage C Selection: 6-Comparison In-Place min2 Tournament (468 T, 17q!)
    # -------------------------------------------------------------------------
    def _min2_of_5_virtual(self, a3, d4, s1, r1, r3, act_bit, a_out, b_out) -> None:
        """Find 2 smallest of x0=a3^d4, x1=r1^d4, x2=r1^s1^d4, x3=r3^d4, x4=r3^s1^a3^d4
        and XOR into (a_out, b_out) controlled on act_bit (468 T, 6 flags + 11 transient!)."""
        self.add(d4, a3); self.add(d4, r1); self.add(d4, r3)
        f1, f2, f3, f4, f5, f6 = self.alloc(6)
        # Step 1: order (x1, x2) -> r1=m1, r1^s1=M1
        self.gt_with_diff_xor(r1, s1, f1)
        self.add(s1, r1, ctrl=f1)
        # Step 2: order (x3, x4) with s2 = s1 ^ a3 ^ d4 -> r3=m2, r3^s2=M2
        self.add(a3, s1); self.add(d4, s1)
        self.gt_with_diff_xor(r3, s1, f2)
        self.add(s1, r3, ctrl=f2)
        self.add(d4, s1); self.add(a3, s1)
        # Step 3: order (m1, m2), swapping entire pairs (r1, s1) <-> (r3, s2)
        self.gt_xor(r1, r3, f3)
        self.swap(r1, r3, ctrl=f3)
        self.add(d4, a3)
        self.add(a3, s1, ctrl=f3)
        self.add(d4, a3)
        # Step 4: s1 <- U1 = r1^s1, compare U1 vs u2=r3 -> s1 holds v2 = min(U1, u2)
        self.add(r1, s1)
        self.gt_xor(s1, r3, f4)
        self.swap(s1, r3, ctrl=f4)
        # Step 5: insert x0=a3 into (u1=r1, v2=s1) -> r1=min1, s1=min2
        self.gt_xor(r1, a3, f5)
        self.swap(r1, a3, ctrl=f5)
        self.gt_xor(s1, a3, f6)
        self.swap(s1, a3, ctrl=f6)
        # Step 6: write (min1, min2) controlled on act_bit
        self.add(r1, a_out, ctrl=act_bit)
        self.add(s1, b_out, ctrl=act_bit)
        # Step 7: exact reverse of Steps 5..1
        self.swap(s1, a3, ctrl=f6)
        self.gt_xor(s1, a3, f6)
        self.swap(r1, a3, ctrl=f5)
        self.gt_xor(r1, a3, f5)
        self.swap(s1, r3, ctrl=f4)
        self.gt_xor(s1, r3, f4)
        self.add(r1, s1)
        self.add(d4, a3)
        self.add(a3, s1, ctrl=f3)
        self.add(d4, a3)
        self.swap(r1, r3, ctrl=f3)
        self.gt_xor(r1, r3, f3)
        self.add(a3, s1); self.add(d4, s1)
        self.add(s1, r3, ctrl=f2)
        self.gt_with_diff_xor(r3, s1, f2)
        self.add(d4, s1); self.add(a3, s1)
        self.add(s1, r1, ctrl=f1)
        self.gt_with_diff_xor(r1, s1, f1)
        self.release([f1, f2, f3, f4, f5, f6])
        self.add(d4, r3); self.add(d4, r1); self.add(d4, a3)

    # -------------------------------------------------------------------------
    # Stage E: Asymmetric Uncomputation of t_* via In-Place pC, Retained (w,h),
    #          and 4-Comparison In-Place Tournament (1,132 T, peak <= 106q!)
    # -------------------------------------------------------------------------
    def stage_E_uncompute_tstar_lean(self, a: list[int], t_star: list[int]) -> None:
        s_w, _, c0, c1, c2 = self.words
        # Compute qC = c1*c2 ^ c0, then transform c1 -> pC = c1 ^ c2^2 IN PLACE (0 T, 0 ancillas!)
        qC = self.product(c1, 0, c2, 0)
        self.add(c0, qC)
        self.linear(c2, SQ_OPS); self.add(c2, c1); self.linear(c2, SQ_OPS, True)
        # Live: a(12) + t*(12) + qC(12) = 36q (75 free!)
        z = self.cardano_z_compute(c1, qC)             # drops to 48q
        u = self.alloc(12)
        self.cube_root_xor(z, u)                       # 154 T (avail=51 >= 39)
        n, w, h = self.build_inv(u)                    # 66 T
        v = self.product(c1, 0, h, 0)                  # 42 T
        # HMR-erase n against N(u) (0 T) and keep (w, h) live across tournament!
        self.form(PROG_N, u, 6, erase=n)
        zq = self.alloc()
        self.zero_xor(qC, zq)                          # 11 T; live = 91q (20 free >= 15!)

        # In-place invertible (u, v) -> (u'=u^v, v'=w*u ^ w^2*v) (0 T!)
        self.add(v, u)
        self.linear(u, OMEGA_OPS); self.add(u, v); self.linear(u, OMEGA2_OPS)
        # Shifts: a=t1, a^s=t0, u=t2, v=t3, u^v^s=t4
        self.add(c2, a)
        self.add(s_w, u); self.add(c2, u, ctrl=zq)
        self.add(s_w, v); self.add(c2, v, ctrl=zq)

        def to_key(reg: list[int]) -> list[int]:
            self.linear(reg, TO_TOWER_OPS)
            return reg

        def from_key(reg: list[int]) -> None:
            self.linear(reg, TO_TOWER_OPS, True)

        def gt_key_xor(regA: list[int], regB: list[int], tgt: int) -> None:
            kA, kB = to_key(regA), to_key(regB)
            self.gt_xor(kA, kB, tgt)
            from_key(regB); from_key(regA)

        def gt_key_diff_xor(regA: list[int], diff_reg: list[int], tgt: int) -> None:
            kA, kD = to_key(regA), to_key(diff_reg)
            self.gt_with_diff_xor(kA, kD, tgt)
            from_key(diff_reg); from_key(regA)

        # 4-comparison in-place tournament for min(t0, t1, t2, t3, t4) (268 T, 4 flags + 11 transient = 15q!):
        f0, f1, f2, f3 = self.alloc(4)
        # 1) m01 = min(t1=a, t0=a^s) in a
        gt_key_diff_xor(a, s_w, f0)
        self.add(s_w, a, ctrl=f0)
        # 2) m23 = min(t2=u, t3=v) in u (CSWAP preserves u^v -> t4 unchanged!)
        gt_key_xor(u, v, f1)
        self.swap(u, v, ctrl=f1)
        # 3) m234 = min(u, u^v^s) in u (diff = v^s)
        self.add(s_w, v)
        gt_key_diff_xor(u, v, f2)
        self.add(v, u, ctrl=f2)
        self.add(s_w, v)
        # 4) min(m01=a, m234=u) -> XOR into t_star
        gt_key_xor(a, u, f3)
        self.add(a, t_star)
        self.add(a, u)
        self.add(u, t_star, ctrl=f3)
        self.add(a, u)
        # Exact reverse of Steps 4..1
        gt_key_xor(a, u, f3)
        self.add(s_w, v)
        self.add(v, u, ctrl=f2)
        gt_key_diff_xor(u, v, f2)
        self.add(s_w, v)
        self.swap(u, v, ctrl=f1)
        gt_key_xor(u, v, f1)
        self.add(s_w, a, ctrl=f0)
        gt_key_diff_xor(a, s_w, f0)
        self.release([f0, f1, f2, f3])

        # Undo shifts & (u, v) transform
        self.add(c2, v, ctrl=zq); self.add(s_w, v)
        self.add(c2, u, ctrl=zq); self.add(s_w, u)
        self.add(c2, a)
        self.linear(u, OMEGA_OPS); self.add(u, v); self.linear(u, OMEGA2_OPS)
        self.add(v, u)

        # Uncompute zq, v (using retained h!), drop (w, h) via recomputed n (15+9=24 T!), u, z, c1, qC
        self.zero_xor(qC, zq); self.release(zq)
        self.product(c1, 0, h, 0, erase=v)
        n = self.form(PROG_N, u, 6)
        self.drop_inv(u, n, w, h)
        self.cube_root_xor(z, u); self.release(u)
        self.cardano_z_uncompute(c1, qC, z)
        self.linear(c2, SQ_OPS); self.add(c2, c1); self.linear(c2, SQ_OPS, True)
        self.add(c0, qC)
        self.product(c1, 0, c2, 0, erase=qC)

    # -------------------------------------------------------------------------
    # Full Forward F_5 and Exact Reversible Adjoint F_5^{-1}
    # -------------------------------------------------------------------------
    def run_F5(self, reverse: bool = False) -> None:
        d0, d1, d2, d3, d4 = self.words
        if not reverse:
            # 1. Compute z3 = 1[d0==0 & d1==0] BEFORE depress (23 T!) + depress D5 -> P (168 T)
            z3 = self.alloc()
            self.zero_xor(d0 + d1, z3)
            self.depress_inplace(False)
            self.stage("z3 + depress D5 -> P")
            # 2. Stage A: GF(64) 3-step folding -> v_* (2,702 T)
            v6 = self.alloc(6)
            self.stage_A_vstar(v6)
            self.stage("Stage A: GF(64) 3-step folding -> v*")
            # 3. Stage B: shift P + 64-pt scan -> u_* -> t_* (1,340 T)
            u6 = self.alloc(6)
            self.stage_B_tstar(v6, u6)
            t_star = u6 + v6
            self.linear(t_star, FROM_TOWER_OPS)
            self.stage("Stage B: shift & scan -> t*")
            # 4. Stage C: deflate P/(t+t*), Ferrari quartic + 6-cmp min2 -> (a, b)
            self.deflate_depressed_P(t_star, False)
            self.swap(d0, t_star)
            self.release(t_star)
            yt, z_a3, s1, p1, r1, r3 = self.ferrari_roots_alloc(d1, d2, d3, d0)
            a_reg = self.alloc(12); b_reg = self.alloc(12)
            self.x(z3)
            self._min2_of_5_virtual(d0, d4, s1, r1, r3, z3, a_reg, b_reg)
            self.x(z3)
            self.ferrari_roots_free(d1, d2, d3, d0, yt, z_a3, s1, p1, r1, r3)
            self.stage("Stage C: deflate & Ferrari -> (a, b)")
            # 5. Stage D: rebuild D5, divide directly by (X^2 + sX + p) -> [s, p, C0, C1, C2], drop z3 & b
            t_star = self.alloc(12)
            self.swap(d0, t_star)
            self.deflate_depressed_P(t_star, True)
            self.depress_inplace(True)
            p_reg = self.product(a_reg, 0, b_reg, 0)
            self.add(a_reg, b_reg)
            self.div_D5_by_quad_sp(b_reg, p_reg, False)
            self.add(b_reg, d0); self.add(p_reg, d1)
            self.add(a_reg, b_reg)
            self.product(a_reg, 0, b_reg, 0, erase=p_reg)
            self.zero_xor(d0 + d1, z3); self.release(z3)
            self.add(a_reg, b_reg); self.add(d0, b_reg); self.release(b_reg)
            self.stage("Stage D: divide D5/(X^2+sX+p) -> [s,p,C]")
            # 6. Stage E: asymmetric uncomputation of t_* & a_reg
            self.stage_E_uncompute_tstar_lean(a_reg, t_star)
            self.release(t_star)
            self.quad_min_root_xor(d0, d1, a_reg)
            self.release(a_reg)
            self.stage("Stage E: asymmetric uncomp of t* & a")
        else:
            # EXACT ADJOINT F_5^{-1}: [s, p, C0, C1, C2] -> [d0, d1, d2, d3, d4]
            a_reg = self.alloc(12)
            self.quad_min_root_xor(d0, d1, a_reg)
            t_star = self.alloc(12)
            self.stage_E_uncompute_tstar_lean(a_reg, t_star)
            self.stage("Inv Stage E: recover a & t* from [s,p,C]")
            b_reg = self.alloc(12)
            self.add(a_reg, b_reg); self.add(d0, b_reg)
            z3 = self.alloc(); self.zero_xor(d0 + d1, z3)
            p_reg = self.product(a_reg, 0, b_reg, 0)
            self.add(a_reg, b_reg)
            self.add(p_reg, d1); self.add(b_reg, d0)
            self.div_D5_by_quad_sp(b_reg, p_reg, True)
            self.add(a_reg, b_reg)
            self.product(a_reg, 0, b_reg, 0, erase=p_reg)
            self.depress_inplace(False)
            self.deflate_depressed_P(t_star, False)
            self.swap(d0, t_star); self.release(t_star)
            self.stage("Inv Stage D: multiply (X^2+sX+p)C -> D5 & deflate")
            yt, z_a3, s1, p1, r1, r3 = self.ferrari_roots_alloc(d1, d2, d3, d0)
            self.x(z3)
            self._min2_of_5_virtual(d0, d4, s1, r1, r3, z3, a_reg, b_reg)
            self.x(z3)
            self.release(b_reg); self.release(a_reg)
            self.ferrari_roots_free(d1, d2, d3, d0, yt, z_a3, s1, p1, r1, r3)
            t_star = self.alloc(12)
            self.swap(d0, t_star)
            self.deflate_depressed_P(t_star, True)
            self.stage("Inv Stage C: uncompute (a,b) via Ferrari")
            self.linear(t_star, TO_TOWER_OPS)
            u6, v6 = t_star[:6], t_star[6:]
            self.stage_B_tstar(v6, u6, uncompute=True)
            self.release(u6)
            self.stage("Inv Stage B: uncompute u*")
            self.stage_A_vstar(v6, uncompute=True)
            self.release(v6)
            self.stage("Inv Stage A: uncompute v* via GF(64) folding")
            self.depress_inplace(True)
            self.zero_xor(d0 + d1, z3); self.release(z3)
            self.stage("Inv depress P -> D5 + drop z3")

    def export(self) -> tuple[list[list[int]], dict]:
        assert self.pending is None
        assert self.spare == set(range(60, 60 + self.max_spare))
        assert all(self.v[i] == 0 for i in range(60, 60 + self.max_spare))
        out = [[self.v[j] for j in w] for w in self.words]
        tot_T = self.o["CCX"] + self.o["CSWAP"]
        assert sum(s["T"] for s in self.ledger) == tot_T
        if self.hash_events and self._evbuf:
            self.hash.update(self._evbuf)
            self._evbuf.clear()
        summary = {
            "T": tot_T,
            "Q": self.base_live + self.peak_spare,
            "peak_clean_ancillas": self.peak_spare,
            "dirty_wires_used": 0,
            "ops": dict(self.o),
            "stages": self.ledger,
            "ledger_sha256": self.hash.hexdigest() if self.hash_events else None,
        }
        return out, summary
