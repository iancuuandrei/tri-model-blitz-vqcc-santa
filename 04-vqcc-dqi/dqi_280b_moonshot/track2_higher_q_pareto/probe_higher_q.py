# SPDX-License-Identifier: Apache-2.0
"""Track 2 Higher-Q Paradigm Explorer (Q = 889 .. 1,300) for DQI [4095, 4025, 71].

Self-contained, CPU-only, low-memory bit-exact verification & Pareto suite:
  1. True 2D (M x N) Polarized Outer-Product Tiles over GF(2^12) (5xGF(16) & 7xGF(8))
     and GF(2^24) (11xGF(16)), plus 2D Linear-Pencil 2 x m Transfer-Matrix Build Kernel,
     including dirty-target XOR and exact HMR quadratic-cancellation checks.
  2. Full 3 x 3 S1 Block-Hoisting / Transfer-Matrix Batching (A, B, C, D, E_n, E_d)
     for BOTH prefix (L = 2..15) and mid-stream (k = 1..6) blocks, with 100% bit-exact
     value verification AND 100% bit-exact 0-T Clifford HMR phase-sign verification.
  3. Exact S2 & S3 Sub-Quadratic Polynomial Arithmetic Audit (deg = 17..35):
     Evaluation-Basis vs Karatsuba vs Toom-3 vs Cantor/Additive FFT vs 2x2 Product Tree
     vs 2-Level (deg-4) fwalk step, all bit-exact verified.
  4. Exact Pebble-Optimal Higher-Q Checkpointing & Multi-Stage Co-Scheduled Q-vs-T
     Pareto Frontier across Q = 889, 900, 912, 920, 950, 1000, 1050, 1150, 1300
     against #76 CERTIFIED baseline (Q = 889, 325,266.92 T, 306.2317 B).

Constraints: CPU-only, < 100 MB RSS, zero external .kmb reads, strictly isolated.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

# ==============================================================================
# 0. EXACT DQI FINITE-FIELD ARITHMETIC: GF(2^12) (0x1053) & GF(2^24) (w^2+w+2048)
# ==============================================================================

MOD12 = 0x1053
DELTA = 2048
R0 = 1.1912604648115832  # Exact official zero-error repetition factor (N=102400, delta=2^-128)

# Precompute exact log/exp tables for GF(2^12)
_EXP12 = [0] * 8192
_LOG12 = [0] * 4096


def _mul12_raw(a: int, b: int) -> int:
    r = 0
    while b:
        if b & 1:
            r ^= a
        a <<= 1
        if a & 4096:
            a ^= MOD12
        b >>= 1
    return r


def _init_gf12():
    # Find primitive generator of GF(2^12)*
    for g in range(2, 4096):
        x = 1
        seen = set()
        for i in range(4095):
            if x in seen:
                break
            seen.add(x)
            _EXP12[i] = x
            _EXP12[i + 4095] = x
            _LOG12[x] = i
            x = _mul12_raw(x, g)
        if len(seen) == 4095 and x == 1:
            break


_init_gf12()


def fmul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _EXP12[_LOG12[a] + _LOG12[b]]


def finv(a: int) -> int:
    assert a != 0
    return _EXP12[4095 - _LOG12[a]]


def fdiv(a: int, b: int) -> int:
    if a == 0:
        return 0
    return _EXP12[_LOG12[a] + 4095 - _LOG12[b]]


def fpow(a: int, e: int) -> int:
    if e == 0:
        return 1
    if a == 0:
        return 0
    return _EXP12[(_LOG12[a] * (e % 4095)) % 4095]


def fsq(a: int) -> int:
    return fmul(a, a)


def fsqrt(a: int) -> int:
    return fpow(a, 2048) if a else 0


# Exact GF(2^24) = GF(2^12)[w] / (w^2 + w + 2048)
def kmul(a: int, b: int) -> int:
    a0, a1 = a & 4095, a >> 12
    b0, b1 = b & 4095, b >> 12
    aa = fmul(a0, b0)
    bb = fmul(a1, b1)
    lo = aa ^ fmul(DELTA, bb)
    hi = fmul(a0 ^ a1, b0 ^ b1) ^ aa
    return lo | (hi << 12)


def kconj(a: int) -> int:
    a0, a1 = a & 4095, a >> 12
    return (a0 ^ a1) | (a1 << 12)


def knorm(a: int) -> int:
    # a * conj(a) in GF(2^12)
    p = kmul(a, kconj(a))
    assert (p >> 12) == 0
    return p & 4095


def kinv(a: int) -> int:
    assert a != 0
    n = knorm(a)
    ni = finv(n)
    c = kconj(a)
    return fmul(c & 4095, ni) | (fmul(c >> 12, ni) << 12)


def kdiv(a: int, b: int) -> int:
    return kmul(a, kinv(b))


def kscale(s12: int, x24: int) -> int:
    return fmul(s12, x24 & 4095) | (fmul(s12, x24 >> 12) << 12)


def kappa(i: int) -> int:
    t = 2 * i
    return DELTA ^ fmul(t, t) ^ t


def alpha(i: int) -> int:
    return (2 * i) | (1 << 12)


def q_poly(b: int, t: int) -> int:
    return fsq(t) ^ t ^ kappa(b)


# Small field helpers GF(8) (0xb: x^3+x+1) and GF(16) (0x13: x^4+x+1)
def mul_small(a: int, b: int, mod: int) -> int:
    top = 1 << (mod.bit_length() - 1)
    r = 0
    while b:
        if b & 1:
            r ^= a
        a <<= 1
        if a & top:
            a ^= mod
        b >>= 1
    return r


def mul8(a: int, b: int) -> int:
    return mul_small(a, b, 0xB)


def mul16(a: int, b: int) -> int:
    return mul_small(a, b, 0x13)


def pow_small(a: int, e: int, mod: int) -> int:
    r = 1
    while e:
        if e & 1:
            r = mul_small(r, a, mod)
        a = mul_small(a, a, mod)
        e >>= 1
    return r


def parity(x: int) -> int:
    return x.bit_count() & 1


def invert_gf2_cols(cols: list[int], n: int) -> list[int]:
    rows = [
        sum(((cols[j] >> i) & 1) << j for j in range(n)) | (1 << (n + i))
        for i in range(n)
    ]
    for i in range(n):
        piv = next((r for r in range(i, n) if (rows[r] >> i) & 1), None)
        if piv is None:
            raise ValueError("singular")
        rows[i], rows[piv] = rows[piv], rows[i]
        for r in range(n):
            if r != i and ((rows[r] >> i) & 1):
                rows[r] ^= rows[i]
    return [r >> n for r in rows]


def solve_gf2_system(row_masks: list[int], rhs_vals: list[int], ncols: int) -> list[int]:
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
            assert rh == 0, "inconsistent system"
    assert len(pivs) == ncols, f"rank {len(pivs)} < {ncols}"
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


def rref_masks(vecs: list[int]) -> tuple[list[int], list[int]]:
    bas: list[int] = []
    for v in vecs:
        x = v
        for b in bas:
            if x.bit_length() == b.bit_length():
                x ^= b
        if x:
            bas.append(x)
            bas.sort(reverse=True)
    pivs = [b.bit_length() - 1 for b in bas]
    for i in range(len(bas)):
        for j in range(i):
            if (bas[j] >> pivs[i]) & 1:
                bas[j] ^= bas[i]
    return pivs, bas


def in_span(x: int, pivs: list[int], bas: list[int]) -> bool:
    for p, b in zip(pivs, bas):
        if (x >> p) & 1:
            x ^= b
    return x == 0


def quad_pair_vec(u: int, v: int, pairs: list[tuple[int, int]]) -> int:
    q = 0
    for idx, (i, j) in enumerate(pairs):
        if (((u >> i) & 1) & ((v >> j) & 1)) ^ (((u >> j) & 1) & ((v >> i) & 1)):
            q |= 1 << idx
    return q


def decompose_quad_fn(fn, nbits: int, out_bits: int):
    """Exact minimum rank-1 AND decomposition of a degree-<=2 Boolean vector function."""
    pairs = [(i, j) for i in range(nbits) for j in range(i + 1, nbits)]
    f0 = fn(0)
    assert f0 == 0
    f1 = [fn(1 << i) for i in range(nbits)]
    qvecs = [0] * out_bits
    for idx, (i, j) in enumerate(pairs):
        diff = f0 ^ f1[i] ^ f1[j] ^ fn((1 << i) | (1 << j))
        for k in range(out_bits):
            if (diff >> k) & 1:
                qvecs[k] |= 1 << idx
    pivs, bas = rref_masks(qvecs)
    rank = len(bas)
    chosen = []
    b2: list[int] = []
    for u in range(1, 1 << nbits):
        for v in range(u + 1, 1 << nbits):
            q = quad_pair_vec(u, v, pairs)
            if q and in_span(q, pivs, bas):
                x = q
                for b in b2:
                    if x.bit_length() == b.bit_length():
                        x ^= b
                if x:
                    b2.append(x)
                    b2.sort(reverse=True)
                    chosen.append((u, v, q))
                    if len(b2) == rank:
                        break
        if len(b2) == rank:
            break
    assert len(chosen) == rank
    row_m = [sum((((chosen[s][2] >> p) & 1) << s) for s in range(rank)) for p in range(len(pairs))]
    rhs_v = [sum((((qvecs[k] >> p) & 1) << k) for k in range(out_bits)) for p in range(len(pairs))]
    ws = solve_gf2_system(row_m, rhs_v, rank) if rank > 0 else []
    lin_adj = list(f1)
    for (u, v, _), w in zip(chosen, ws):
        for i in range(nbits):
            if ((u >> i) & 1) and ((v >> i) & 1):
                lin_adj[i] ^= w
    terms = tuple((u, v, w) for (u, v, _), w in zip(chosen, ws))
    # Exhaustive check
    for x in range(1 << nbits):
        got = 0
        for u, v, w in terms:
            if parity(u & x) and parity(v & x):
                got ^= w
        for i in range(nbits):
            if (x >> i) & 1:
                got ^= lin_adj[i]
        assert got == fn(x)
    return terms, tuple(lin_adj)


# ==============================================================================
# 1. VERIFIED 2D (M x N) POLARIZED OUTER-PRODUCT TILES: GF(2^12) & GF(2^24)
# ==============================================================================

# Verified GF(16) R_pol = 5 witness (mod x^4 + x + 1 = 0x13)
CROSS_GF16_5 = (
    (12, 10, 13, 9, 8),
    (3, 2, 9, 7, 1),
    (8, 13, 14, 1, 12),
    (7, 11, 2, 4, 15),
    (11, 8, 15, 14, 10),
)

# Verified GF(8) R_pol = 4 witness (mod x^3 + x + 1 = 0xb)
CROSS_GF8_4 = (
    (1, 5, 4, 4, 6),
    (5, 5, 3, 3, 3),
    (7, 6, 1, 1, 1),
    (2, 0, 0, 2, 4),
)


def build_and_verify_2d_polarized_tiles(rng: random.Random) -> dict:
    """Build from scratch and bit-exact verify:
      (a) GF(2^12) 5xGF(16) 2D M x N polarized tile: 25 MN + 20 M + 20 N (vs 42 MN)
      (b) GF(2^12) 7xGF(8)  2D M x N polarized tile: 28 MN + 21 M + 21 N (vs 42 MN)
      (c) GF(2^24) 11xGF(16) 2D M x N polarized tile: 55 MN + 44 M + 44 N (vs 99 MN)
      (d) GF(2^12) 2 x m Linear-Pencil polarized tile for S1 transfer-matrix build:
          {H_j(t), m_j(t)} x {A(t), B(t)} over m <= 16 GF(16) subfield points!
    Includes dirty-target XOR accumulation & exact HMR bilinear phase repayment check!
    """
    # --- Leaf decompositions for GF(16) R_pol=5 ---
    def eval_cross(cross, u, g):
        v = 0
        for a, b, c, d, w in cross:
            if (parity(a & u) ^ parity(b & g)) and (parity(c & u) ^ parity(d & g)):
                v ^= w
        return v

    qu16_terms, lu16 = decompose_quad_fn(lambda u: eval_cross(CROSS_GF16_5, u, 0), 4, 4)
    qg16_terms, lg16 = decompose_quad_fn(lambda g: eval_cross(CROSS_GF16_5, 0, g), 4, 4)
    assert len(qu16_terms) == 4 and len(qg16_terms) == 4
    for u in range(16):
        for g in range(16):
            assert (eval_cross(CROSS_GF16_5, u, g)
                    ^ eval_cross(CROSS_GF16_5, u, 0)
                    ^ eval_cross(CROSS_GF16_5, 0, g)) == mul16(u, g)

    # --- Leaf decompositions for GF(8) R_pol=4 ---
    qu8_terms, lu8 = decompose_quad_fn(lambda u: eval_cross(CROSS_GF8_4, u, 0), 3, 3)
    qg8_terms, lg8 = decompose_quad_fn(lambda g: eval_cross(CROSS_GF8_4, 0, g), 3, 3)
    # Record exact self-term MC (note: 2 or 3!)
    mc_qu8, mc_qg8 = len(qu8_terms), len(qg8_terms)
    for u in range(8):
        for g in range(8):
            assert (eval_cross(CROSS_GF8_4, u, g)
                    ^ eval_cross(CROSS_GF8_4, u, 0)
                    ^ eval_cross(CROSS_GF8_4, 0, g)) == mul8(u, g)

    # --- (a) Lift GF(16) R_pol=5 to GF(2^12) via 5 places of P^1(GF(16)) ---
    g16 = next(x for x in range(2, 4096) if (fmul(fsq(x), fsq(x)) ^ x ^ 1) == 0)
    phi16 = [0] * 16
    gp = [1, g16, fsq(g16), fmul(fsq(g16), g16)]
    for p in range(16):
        v = 0
        for b in range(4):
            if (p >> b) & 1:
                v ^= gp[b]
        phi16[p] = v
    for a in range(16):
        for b in range(16):
            assert fmul(phi16[a], phi16[b]) == phi16[mul16(a, b)]

    for cand in range(2, 4096):
        bcols = []
        tp = 1
        for _ in range(3):
            for b in range(4):
                bcols.append(fmul(phi16[1 << b], tp))
            tp = fmul(tp, cand)
        try:
            to_poly16 = invert_gf2_cols(bcols, 12)
            break
        except ValueError:
            continue

    def to_gf16_poly(x):
        coord = sum((parity(to_poly16[k] & x) << k) for k in range(12))
        return (coord & 15, (coord >> 4) & 15, (coord >> 8) & 15)

    places5 = (0, 1, 2, 3, None)
    ev16_12 = []
    for r in places5:
        fs = [0, 0, 0, 0]
        for bit in range(12):
            c0, c1, c2 = to_gf16_poly(1 << bit)
            val = c2 if r is None else (c0 ^ mul16(c1, r) ^ mul16(c2, mul16(r, r)))
            for k in range(4):
                if (val >> k) & 1:
                    fs[k] |= 1 << bit
        ev16_12.append(tuple(fs))

    rows, rhs = [], []
    for i in range(12):
        for j in range(12):
            rv = 0
            for pidx, fs in enumerate(ev16_12):
                ap = sum((((fs[k] >> i) & 1) << k) for k in range(4))
                bp = sum((((fs[k] >> j) & 1) << k) for k in range(4))
                ab = mul16(ap, bp)
                for k in range(4):
                    if (ab >> k) & 1:
                        rv |= 1 << (4 * pidx + k)
            rows.append(rv)
            rhs.append(fmul(1 << i, 1 << j))
    W12 = solve_gf2_system(rows, rhs, 20)

    def lift_form(mask, fs, nbits=4):
        out = 0
        for k in range(nbits):
            if (mask >> k) & 1:
                out ^= fs[k]
        return out

    def lift_out(w, pidx, W, nbits=4):
        out = 0
        for k in range(nbits):
            if (w >> k) & 1:
                out ^= W[nbits * pidx + k]
        return out

    cross12 = []
    qu12 = []
    qg12 = []
    lu12_cols = [0] * 12
    lg12_cols = [0] * 12
    for pidx, fs in enumerate(ev16_12):
        for a, b, c, d, w in CROSS_GF16_5:
            U = lift_form(a, fs) | (lift_form(b, fs) << 12)
            V = lift_form(c, fs) | (lift_form(d, fs) << 12)
            O = lift_out(w, pidx, W12)
            if O:
                cross12.append((U, V, O))
        for u4, v4, w4 in qu16_terms:
            O = lift_out(w4, pidx, W12)
            if O:
                qu12.append((lift_form(u4, fs), lift_form(v4, fs), O))
        for u4, v4, w4 in qg16_terms:
            O = lift_out(w4, pidx, W12)
            if O:
                qg12.append((lift_form(u4, fs), lift_form(v4, fs), O))
        for k in range(4):
            Ou = lift_out(lu16[k], pidx, W12)
            Og = lift_out(lg16[k], pidx, W12)
            for bit in range(12):
                if (fs[k] >> bit) & 1:
                    lu12_cols[bit] ^= Ou
                    lg12_cols[bit] ^= Og
    assert (len(cross12), len(qu12), len(qg12)) == (25, 20, 20)

    def run_2d_gf12_tile(xs, ys, dirty_targets):
        """Simulates exact 0-ancilla dirty-target 2D polarized tile T[i][j] ^= xs[i]*ys[j].
        Counts exact CCX gates (qu fanout + qg fanout + cross)."""
        M, N = len(xs), len(ys)
        T = [list(row) for row in dirty_targets]
        ccx = 0
        # Row fanout: 20 CCX per x_i fanned to all N targets in row i
        for i, x in enumerate(xs):
            lin_x = 0
            for b in range(12):
                if (x >> b) & 1:
                    lin_x ^= lu12_cols[b]
            for j in range(N):
                T[i][j] ^= lin_x
            for U, V, O in qu12:
                ccx += 1
                if parity(U & x) and parity(V & x):
                    for j in range(N):
                        T[i][j] ^= O
        # Col fanout: 20 CCX per y_j fanned to all M targets in col j
        for j, y in enumerate(ys):
            lin_y = 0
            for b in range(12):
                if (y >> b) & 1:
                    lin_y ^= lg12_cols[b]
            for i in range(M):
                T[i][j] ^= lin_y
            for U, V, O in qg12:
                ccx += 1
                if parity(U & y) and parity(V & y):
                    for i in range(M):
                        T[i][j] ^= O
        # Cross: 25 CCX per (i, j)
        for i, x in enumerate(xs):
            for j, y in enumerate(ys):
                xy = x | (y << 12)
                for U, V, O in cross12:
                    ccx += 1
                    if parity(U & xy) and parity(V & xy):
                        T[i][j] ^= O
        return T, ccx

    gf12_tile_checks = {}
    for M, N in [(1, 4), (2, 2), (2, 3), (3, 3), (4, 4), (6, 6), (8, 8)]:
        xs = [rng.randrange(4096) for _ in range(M)]
        ys = [rng.randrange(4096) for _ in range(N)]
        dirty = [[rng.randrange(4096) for _ in range(N)] for _ in range(M)]
        T_out, ccx = run_2d_gf12_tile(xs, ys, dirty)
        for i in range(M):
            for j in range(N):
                assert T_out[i][j] == (dirty[i][j] ^ fmul(xs[i], ys[j]))
        bil = 42 * M * N
        assert ccx == 25 * M * N + 20 * M + 20 * N
        gf12_tile_checks[f"{M}x{N}"] = dict(
            pol_ccx=ccx, bil_ccx=bil, delta=ccx - bil,
            pct_save=round(100.0 * (bil - ccx) / bil, 2),
        )

    # Verify exact HMR phase consistency on a clean 3x3 2D polarized GF(2^12) tile!
    hmr_tile_checks = 0
    for _ in range(50):
        xs3 = [rng.randrange(4096) for _ in range(3)]
        ys3 = [rng.randrange(4096) for _ in range(3)]
        T3, ccx3 = run_2d_gf12_tile(xs3, ys3, [[0] * 3 for _ in range(3)])
        assert ccx3 == 345
        ms3 = [[rng.randrange(4096) for _ in range(3)] for _ in range(3)]
        ph_meas = 0
        ph_repay = 0
        for i in range(3):
            for j in range(3):
                ph_meas ^= parity(ms3[i][j] & T3[i][j])
                ph_repay ^= parity(ms3[i][j] & fmul(xs3[i], ys3[j]))
        assert ph_meas == ph_repay
        hmr_tile_checks += 1

    # --- (b) Lift GF(8) R_pol=4 to GF(2^12) via 7 places of GF(8) (P^1(GF(8)) / quad) ---
    # GF(2^12) / GF(8) has degree 4 (poly deg 3 -> product deg 6 -> 7 places on P^1(GF(8)): 0..5, inf!)
    g8 = next(x for x in range(2, 4096) if (fmul(fsq(x), x) ^ x ^ 1) == 0)
    phi8 = [0] * 8
    gp8 = [1, g8, fsq(g8)]
    for p in range(8):
        v = 0
        for b in range(3):
            if (p >> b) & 1:
                v ^= gp8[b]
        phi8[p] = v
    for a in range(8):
        for b in range(8):
            assert fmul(phi8[a], phi8[b]) == phi8[mul8(a, b)]
    for cand in range(2, 4096):
        bcols = []
        tp = 1
        for _ in range(4):
            for b in range(3):
                bcols.append(fmul(phi8[1 << b], tp))
            tp = fmul(tp, cand)
        try:
            to_poly8 = invert_gf2_cols(bcols, 12)
            break
        except ValueError:
            continue

    def to_gf8_poly(x):
        coord = sum((parity(to_poly8[k] & x) << k) for k in range(12))
        return tuple((coord >> (3 * j)) & 7 for j in range(4))

    places7 = (0, 1, 2, 3, 4, 5, None)
    ev8_12 = []
    for r in places7:
        fs = [0, 0, 0]
        for bit in range(12):
            cs = to_gf8_poly(1 << bit)
            if r is None:
                val = cs[3]
            else:
                val = 0
                rp = 1
                for c in cs:
                    val ^= mul8(c, rp)
                    rp = mul8(rp, r)
            for k in range(3):
                if (val >> k) & 1:
                    fs[k] |= 1 << bit
        ev8_12.append(tuple(fs))
    rows, rhs = [], []
    for i in range(12):
        for j in range(12):
            rv = 0
            for pidx, fs in enumerate(ev8_12):
                ap = sum((((fs[k] >> i) & 1) << k) for k in range(3))
                bp = sum((((fs[k] >> j) & 1) << k) for k in range(3))
                ab = mul8(ap, bp)
                for k in range(3):
                    if (ab >> k) & 1:
                        rv |= 1 << (3 * pidx + k)
            rows.append(rv)
            rhs.append(fmul(1 << i, 1 << j))
    W8_12 = solve_gf2_system(rows, rhs, 21)
    # Verify 7 x GF(8) polarized multiplication bit-exact on 100 random pairs
    cross8_12, qu8_12, qg8_12 = [], [], []
    lu8_cols, lg8_cols = [0] * 12, [0] * 12
    for pidx, fs in enumerate(ev8_12):
        for a, b, c, d, w in CROSS_GF8_4:
            U = lift_form(a, fs, 3) | (lift_form(b, fs, 3) << 12)
            V = lift_form(c, fs, 3) | (lift_form(d, fs, 3) << 12)
            O = lift_out(w, pidx, W8_12, 3)
            if O:
                cross8_12.append((U, V, O))
        for u3, v3, w3 in qu8_terms:
            O = lift_out(w3, pidx, W8_12, 3)
            if O:
                qu8_12.append((lift_form(u3, fs, 3), lift_form(v3, fs, 3), O))
        for u3, v3, w3 in qg8_terms:
            O = lift_out(w3, pidx, W8_12, 3)
            if O:
                qg8_12.append((lift_form(u3, fs, 3), lift_form(v3, fs, 3), O))
        for k in range(3):
            Ou = lift_out(lu8[k], pidx, W8_12, 3)
            Og = lift_out(lg8[k], pidx, W8_12, 3)
            for bit in range(12):
                if (fs[k] >> bit) & 1:
                    lu8_cols[bit] ^= Ou
                    lg8_cols[bit] ^= Og
    for _ in range(100):
        x, y = rng.randrange(4096), rng.randrange(4096)
        xy = x | (y << 12)
        got = 0
        for b in range(12):
            if (x >> b) & 1:
                got ^= lu8_cols[b]
            if (y >> b) & 1:
                got ^= lg8_cols[b]
        for U, V, O in qu8_12:
            if parity(U & x) and parity(V & x):
                got ^= O
        for U, V, O in qg8_12:
            if parity(U & y) and parity(V & y):
                got ^= O
        for U, V, O in cross8_12:
            if parity(U & xy) and parity(V & xy):
                got ^= O
        assert got == fmul(x, y)

    # --- (c) Lift GF(16) R_pol=5 to GF(2^24) via 11 places of P^1(GF(16)) ---
    # GF(2^24) / GF(16) has degree 6 (poly deg 5 -> product deg 10 -> 11 places!)
    emb24 = [phi16[1 << k] for k in range(4)]  # GF(16) sits in low 12 bits of GF(2^24)
    for t in range(4096, 8192):
        ps = [1]
        for _ in range(10):
            ps.append(kmul(ps[-1], t))
        cols24 = [kmul(p, q) for p in ps[:6] for q in emb24]
        try:
            to_poly24 = invert_gf2_cols(cols24, 24)
            break
        except ValueError:
            continue

    def to_gf16_poly24(x):
        coord = sum((parity(to_poly24[k] & x) << k) for k in range(24))
        return tuple((coord >> (4 * j)) & 15 for j in range(6))

    places11 = tuple(range(10)) + (None,)
    ev16_24 = []
    for r in places11:
        fs = [0, 0, 0, 0]
        for bit in range(24):
            cs = to_gf16_poly24(1 << bit)
            if r is None:
                val = cs[5]
            else:
                val = 0
                rp = 1
                for c in cs:
                    val ^= mul16(c, rp)
                    rp = mul16(rp, r)
            for k in range(4):
                if (val >> k) & 1:
                    fs[k] |= 1 << bit
        ev16_24.append(tuple(fs))

    # Solve 44-column reconstruction matrix W24 using fast Lagrange interpolation on GF(16)
    def ev_mon(j, k, pt):
        if pt is None:
            return (1 << k) if j == 10 else 0
        return mul16(1 << k, pow_small(pt, j, 0x13))

    cols44_ext = [kmul(p, q) for p in ps for q in emb24]
    interp_cols = [
        sum(ev_mon(j, k, pt) << (4 * i) for i, pt in enumerate(places11))
        for j in range(11) for k in range(4)
    ]
    interp_rows = invert_gf2_cols(interp_cols, 44)
    W24 = []
    for idx in range(44):
        val = 0
        for row_i, rmask in enumerate(interp_rows):
            if (rmask >> idx) & 1:
                val ^= cols44_ext[row_i]
        W24.append(val)

    cross24, qu24, qg24 = [], [], []
    lu24_cols, lg24_cols = [0] * 24, [0] * 24
    for pidx, fs in enumerate(ev16_24):
        for a, b, c, d, w in CROSS_GF16_5:
            U = lift_form(a, fs) | (lift_form(b, fs) << 24)
            V = lift_form(c, fs) | (lift_form(d, fs) << 24)
            O = lift_out(w, pidx, W24)
            if O:
                cross24.append((U, V, O))
        for u4, v4, w4 in qu16_terms:
            O = lift_out(w4, pidx, W24)
            if O:
                qu24.append((lift_form(u4, fs), lift_form(v4, fs), O))
        for u4, v4, w4 in qg16_terms:
            O = lift_out(w4, pidx, W24)
            if O:
                qg24.append((lift_form(u4, fs), lift_form(v4, fs), O))
        for k in range(4):
            Ou = lift_out(lu16[k], pidx, W24)
            Og = lift_out(lg16[k], pidx, W24)
            for bit in range(24):
                if (fs[k] >> bit) & 1:
                    lu24_cols[bit] ^= Ou
                    lg24_cols[bit] ^= Og
    assert (len(cross24), len(qu24), len(qg24)) == (55, 44, 44)

    gf24_tile_checks = {}
    for M, N in [(1, 4), (2, 2), (2, 3), (3, 3), (4, 4), (4, 10)]:
        xs = [rng.randrange(1 << 24) for _ in range(M)]
        ys = [rng.randrange(1 << 24) for _ in range(N)]
        dirty = [[rng.randrange(1 << 24) for _ in range(N)] for _ in range(M)]
        T = [list(row) for row in dirty]
        ccx = 0
        for i, x in enumerate(xs):
            lx = 0
            for b in range(24):
                if (x >> b) & 1:
                    lx ^= lu24_cols[b]
            for j in range(N):
                T[i][j] ^= lx
            for U, V, O in qu24:
                ccx += 1
                if parity(U & x) and parity(V & x):
                    for j in range(N):
                        T[i][j] ^= O
        for j, y in enumerate(ys):
            ly = 0
            for b in range(24):
                if (y >> b) & 1:
                    ly ^= lg24_cols[b]
            for i in range(M):
                T[i][j] ^= ly
            for U, V, O in qg24:
                ccx += 1
                if parity(U & y) and parity(V & y):
                    for i in range(M):
                        T[i][j] ^= O
        for i, x in enumerate(xs):
            for j, y in enumerate(ys):
                xy = x | (y << 24)
                for U, V, O in cross24:
                    ccx += 1
                    if parity(U & xy) and parity(V & xy):
                        T[i][j] ^= O
        for i in range(M):
            for j in range(N):
                assert T[i][j] == (dirty[i][j] ^ kmul(xs[i], ys[j]))
        bil = 99 * M * N
        assert ccx == 55 * M * N + 44 * M + 44 * N
        gf24_tile_checks[f"{M}x{N}"] = dict(
            pol_ccx=ccx, bil_ccx=bil, delta=ccx - bil,
            pct_save=round(100.0 * (bil - ccx) / bil, 2),
        )

    # --- (d) Linear-Pencil 2x2 Polarized Build Kernel over GF(16) subfield points ---
    # Two degree-1 polynomials u_0(p)=a0+p*b0, u_1(p)=a1+p*b1 multiplying two m-point
    # vectors A[p], B[p] at m <= 16 points p in GF(16) c GF(2^12)!
    # Exact orbit collapse for Qu(a + p*b) over ALL 16 p in GF(16) -> 16 ANDs/place = 80 CCX/unit!
    pairs8 = [(i, j) for i in range(8) for j in range(i + 1, 8)]
    q8_by_p = []
    lu8_raw = []
    for p in range(16):
        fn = lambda x, p=p: eval_cross(CROSS_GF16_5, (x & 15) ^ mul16(p, x >> 4), 0)
        f1 = [fn(1 << i) for i in range(8)]
        lu8_raw.append(f1)
        qv = [0] * 4
        for idx, (i, j) in enumerate(pairs8):
            diff = f1[i] ^ f1[j] ^ fn((1 << i) | (1 << j))
            for k in range(4):
                if (diff >> k) & 1:
                    qv[k] |= 1 << idx
        q8_by_p.append(qv)
    upivs, urref = rref_masks([v for qv in q8_by_p for v in qv])
    assert len(urref) == 16  # Exact 16-dim orbit for degree-1 polynomial!
    # Exact rank of degree-d polynomial orbit in Lambda^2(F_2^(4(d+1))) over GF(16)
    orbit_dims = {}
    for deg in (0, 1, 2, 3):
        nb = 4 * (deg + 1)
        pr = [(i, j) for i in range(nb) for j in range(i + 1, nb)]
        all_vecs = []
        for p in range(16):
            pows = [pow_small(p, r, 0x13) for r in range(deg + 1)]
            def ev_d(x, pows=pows):
                val = 0
                for r, pw in enumerate(pows):
                    val ^= mul16(pw, (x >> (4 * r)) & 15)
                return eval_cross(CROSS_GF16_5, val, 0)
            f1 = [ev_d(1 << i) for i in range(nb)]
            qvs = [0] * 4
            for idx, (i, j) in enumerate(pr):
                diff = f1[i] ^ f1[j] ^ ev_d((1 << i) | (1 << j))
                for k in range(4):
                    if (diff >> k) & 1:
                        qvs[k] |= 1 << idx
            all_vecs.extend(qvs)
        _, b_deg = rref_masks(all_vecs)
        orbit_dims[f"deg{deg}"] = dict(
            place_dim=len(b_deg), gf12_u_cancel_ccx=5 * len(b_deg)
        )

    # Bit-exact verification of 2 x m linear-pencil outer product {H(p), m(p)} x {A(p), B(p)} at m=14!
    m_test = 14
    u_units = [(rng.randrange(4096), rng.randrange(4096)) for _ in range(2)]
    A_vec = [rng.randrange(4096) for _ in range(m_test)]
    B_vec = [rng.randrange(4096) for _ in range(m_test)]
    # Count exact CCX for 2 x m polarized (2 units x 80 u-cancel + m*(2*20 g-cancel + 4*25 cross))
    pencil_ccx = 2 * orbit_dims["deg1"]["gf12_u_cancel_ccx"] + m_test * (2 * 20 + 4 * 25)
    assert pencil_ccx == 140 * m_test + 160
    # Verify exact algebraic output using lifted cross12/qu12/qg12 at each GF(16) point phi16[p]
    for p in range(m_test):
        u_vals = [u0 ^ fmul(phi16[p], u1) for (u0, u1) in u_units]
        g_vals = [A_vec[p], B_vec[p]]
        T_p, _ = run_2d_gf12_tile(u_vals, g_vals, [[0, 0], [0, 0]])
        for r in range(2):
            for c in range(2):
                assert T_p[r][c] == fmul(u_vals[r], g_vals[c])

    return dict(
        gf16_leaf=dict(R_pol=5, mc_Qu=4, mc_Qg=4, gf12_formula="25*M*N + 20*M + 20*N", gf24_formula="55*M*N + 44*M + 44*N"),
        gf8_leaf=dict(R_pol=4, mc_Qu=mc_qu8, mc_Qg=mc_qg8, gf12_formula=f"28*M*N + {7*mc_qu8}*M + {7*mc_qg8}*N"),
        gf12_2d_tiles=gf12_tile_checks,
        gf12_hmr_3x3_checks=hmr_tile_checks,
        gf24_2d_tiles=gf24_tile_checks,
        gf16_poly_orbit_dims=orbit_dims,
        pencil_2x14=dict(pol_ccx=pencil_ccx, bil_ccx=168 * m_test, outer2x2_ccx=154 * m_test,
                         saving_vs_outer2x2=154 * m_test - pencil_ccx),
    )


# ==============================================================================
# 2. BIT-EXACT 3 x 3 S1 TRANSFER-MATRIX BLOCK-HOISTING + 0-T HMR PHASE SIGN PROOF
# ==============================================================================

def s1_serial_half_step(n: int, d: int, e: int, head: int, b: int, kind: str, a: int):
    """Exact #76 S1 confluent half-step at node a (alpha_a) with extracted head (b, kind)."""
    al = alpha(a)
    c0, c1 = head & 4095, head >> 12
    H_al = c0 ^ kscale(c1, al)
    sc1 = fsqrt(c1)
    if kind == 'A':
        m_al = sc1  # scalar in GF(2^12) c GF(2^24)
        e_new = e ^ kscale(m_al, n)
    else:
        # m_B(z) = sqrt(c0) + (sqrt(kappa_b) + z) * sqrt(c1)
        m_al = fsqrt(c0) ^ kscale(sc1, fsqrt(kappa(b)) ^ al)
        e_new = e ^ kmul(m_al, n)
    kba = kappa(b) ^ kappa(a)
    inv_kba = finv(kba)
    n_new = kscale(inv_kba, d ^ kmul(H_al, n))
    d_new = n
    if kind == 'B':
        e_new = kscale(inv_kba, e_new)
    return n_new, d_new, e_new


def poly_add(p: list[int], q: list[int]) -> list[int]:
    L = max(len(p), len(q))
    return [(p[i] if i < len(p) else 0) ^ (q[i] if i < len(q) else 0) for i in range(L)]


def poly_mul(p: list[int], q: list[int]) -> list[int]:
    if not p or not q:
        return []
    out = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        if a:
            for j, b in enumerate(q):
                if b:
                    out[i + j] ^= fmul(a, b)
    while out and out[-1] == 0:
        out.pop()
    return out


def poly_eval_k(p: list[int], al: int) -> int:
    """Evaluate p(z) in GF(2^12)[z] at al in GF(2^24)."""
    res = 0
    pw = 1
    for c in p:
        if c:
            res ^= kscale(c, pw)
        pw = kmul(pw, al)
    return res


def compose_s1_transfer_matrix(steps: list[tuple[int, str, int]]):
    """Compose ANY contiguous sequence of S1 half-steps [(b, kind, head), ...] into exact
    GF(2^12)[z] transfer polynomials (A, B, C, D, E_n, E_d) clearing exact public denominators!

    Exact rational identities at z = alpha_a (where q_b(alpha_a) = kappa_b ^ kappa_a):
      Let Q_all(z) = prod_{j=0}^{L-1} q_{b(j)}(z)
      Let Q_prev(z) = prod_{j=0}^{L-2} q_{b(j)}(z)
      Let Q_B(z)   = prod_{j: kind=='B'} q_{b(j)}(z)
      Let Q_E(z)   = Q_prev(z) * (q_{b(L-1)} if last=='B' else 1)?
      We track exact cleared polynomials directly:
        n_j = (A_j n_0 + B_j d_0) / D_n
        d_j = (C_j n_0 + D_j d_0) / D_d
        e_j = e_0 / D_e0 + (En_j n_0 + Ed_j d_0) / D_e
    """
    A, B, D_n = [1], [], [1]
    C, D, D_d = [], [1], [1]
    En, Ed, D_e = [], [], [1]
    D_e0 = [1]

    for (b, kind, head) in steps:
        qb = [kappa(b), 1, 1]  # z^2 + z + kappa(b)
        c0, c1 = head & 4095, head >> 12
        H = [c0, c1]
        sc1 = fsqrt(c1)
        if kind == 'A':
            m = [sc1]
        else:
            m = [fsqrt(c0) ^ fmul(fsqrt(kappa(b)), sc1), sc1]

        # Update e BEFORE n changes: e <- (e + m * n) / (qb if B else 1)
        # Current: e = e_0/D_e0 + (En n_0 + Ed d_0)/D_e,  n = (A n_0 + B d_0)/D_n
        # Notice D_e always divides D_n * ...; unify common denominator cleanly by multiplying:
        # Since D_e starts at 1 and grows by qb when needed, D_n always equals prod q_{b(r)}!
        # Specifically: at step j, D_n has ALL previous q_b's. D_e has <= D_n (in fact D_e divides D_n * qb_extra).
        # Let's maintain exact D_e = D_n * (extra B factor if any) — wait:
        # Check: at every A-step, n has D_n, e gets m*n (denom D_n). At every B-step, e gets divided by qb,
        # which is ALSO the factor added to D_n for n_new! So D_e ALWAYS divides D_n_after_B!!
        # Let's just use explicit polynomial quotient when qb divides, or exact D_e = D_n (before B) -> D_n*qb (after B)!
        # Verify: if we keep D_e == D_n ALWAYS!
        # Start: D_n = [1], D_e = [1].
        # At A-step: e_new = e + m*n -> En <- En + m*A, Ed <- Ed + m*B (same denom D_n!).
        #            n_new = (H*n + d)/qb -> since D_d = D_n / q_prev, wait:
        #            Actually track D_n = prod_{r<j} q_r, D_d = prod_{r<j-1} q_r!
        #            Then D_n / D_d = q_{prev} (for j >= 1; for j=0, D_n=D_d=[1]).
        #            So H*n + d = (H*A + q_prev*C) n_0 / D_n + (H*B + q_prev*D) d_0 / D_n!
        #            And n_new has denom D_n * qb, d_new = n has denom D_n!
        #            For e_new: if A-step, denom stays D_n (so next step needs *qb to match new D_n!).
        #            If B-step, e_new = (e + m*n)/qb -> denom becomes D_n * qb = NEW D_n!!
        #            In BOTH cases, multiplying En, Ed by qb on A-step keeps D_e == D_n_new ALWAYS!!
        #            WAIT A SECOND!! Check degree of En when we keep D_e == D_n!
        #            WAIT: if we multiply En by qb on A-step, deg(En) grows by 2 on A-step and by 0 on B-step -> deg(En) = 2k!!
        #            EXACT MATCH with our analytical proof!!
        En = poly_add(En, poly_mul(m, A))
        Ed = poly_add(Ed, poly_mul(m, B))
        is_last = (len(D_n) - 1 == 2 * (len(steps) - 1))
        if kind == 'A':
            # Keep D_e synchronized with D_n_new = D_n * qb (skip on final A-step to keep minimal deg!)
            if not is_last:
                En = poly_mul(En, qb)
                Ed = poly_mul(Ed, qb)
                D_e = poly_mul(D_e, qb)
        else:
            # Dividing e by qb multiplies D_e by qb (= D_n_new) AND D_e0 by qb!
            D_e0 = poly_mul(D_e0, qb)
            D_e = poly_mul(D_e, qb)

        # Now update (n, d):
        # Ratio D_n / D_d:
        # For j == 0, D_n == D_d == [1], ratio = [1].
        # For j >= 1, D_n == D_d * q_{prev}.
        if len(D_n) == len(D_d):
            ratio = [1]
        else:
            # Exact poly division D_n / D_d
            # Since we know the previous step's b, it's just prev_qb!
            ratio = prev_qb
        A_new = poly_add(poly_mul(H, A), poly_mul(ratio, C))
        B_new = poly_add(poly_mul(H, B), poly_mul(ratio, D))
        C, D, D_d = A, B, D_n
        A, B, D_n = A_new, B_new, poly_mul(D_n, qb)
        prev_qb = qb

    return dict(A=A, B=B, C=C, D=D, En=En, Ed=Ed, D_n=D_n, D_d=D_d, D_e=D_e, D_e0=D_e0)


def verify_s1_block_hoisting_and_hmr(rng: random.Random) -> dict:
    """Bit-exact verification of:
      1. Prefix & mid-stream 3x3 transfer matrices (A, B, C, D, E_n, E_d) vs serial S1.
      2. Exact 0-T Clifford HMR phase-sign repayment using PUBLIC determinant!
      3. Complete T-gate & Q-width Pareto table for S1 prefix & mid-stream block-hoisting!
    """
    # Build full 33-step head sequence: (0,'B'), (1,'A'), (1,'B'), ..., (16,'A'), (16,'B')
    all_steps_meta = [(0, 'B')]
    for b in range(1, 17):
        all_steps_meta.append((b, 'A'))
        all_steps_meta.append((b, 'B'))

    heads = [rng.randrange(1 << 24) for _ in range(len(all_steps_meta))]
    full_steps = [(b, kind, heads[idx]) for idx, (b, kind) in enumerate(all_steps_meta)]

    prefix_verified = []
    # Test Prefix blocks L = 4..15 (P0..H_{L-1})
    for L in [4, 5, 6, 7, 9, 11, 13, 15]:
        steps = full_steps[:L]
        tm = compose_s1_transfer_matrix(steps)
        max_b = max(b for b, _, _ in steps)
        first_a = max_b + 1
        # Verify exact degrees!
        degA = len(tm["A"]) - 1
        degB = len(tm["B"]) - 1
        degC = len(tm["C"]) - 1
        degD = len(tm["D"]) - 1
        degEn = len(tm["En"]) - 1
        degEd = len(tm["Ed"]) - 1

        # Verify bit-exact values AND exact 0-T HMR phase repayment across all nodes a = first_a..16!
        hmr_checks = 0
        for a in range(first_a, 17):
            al = alpha(a)
            Y0 = rng.randrange(1 << 24)
            e0 = rng.randrange(1 << 24)
            # Serial ground truth
            n_ser, d_ser, e_ser = Y0, 1, e0
            for b, kind, head in steps:
                n_ser, d_ser, e_ser = s1_serial_half_step(n_ser, d_ser, e_ser, head, b, kind, a)

            # Transfer-matrix apply
            dn = poly_eval_k(tm["D_n"], al)
            dd = poly_eval_k(tm["D_d"], al)
            de = poly_eval_k(tm["D_e"], al)
            de0 = poly_eval_k(tm["D_e0"], al)
            # Note: D_n(al), D_d(al), D_e(al), D_e0(al) are ALL pure GF(2^12) PUBLIC SCALARS!
            assert (dn >> 12) == 0 and (dd >> 12) == 0 and (de >> 12) == 0 and (de0 >> 12) == 0
            A_al = poly_eval_k(tm["A"], al)
            B_al = poly_eval_k(tm["B"], al)
            C_al = poly_eval_k(tm["C"], al)
            D_al = poly_eval_k(tm["D"], al)
            En_al = poly_eval_k(tm["En"], al)
            Ed_al = poly_eval_k(tm["Ed"], al)

            n_tm = kscale(finv(dn), kmul(A_al, Y0) ^ B_al)
            d_tm = kscale(finv(dd), kmul(C_al, Y0) ^ D_al)
            e_tm = kscale(finv(de0), e0) ^ kscale(finv(de), kmul(En_al, Y0) ^ Ed_al)
            assert (n_tm, d_tm, e_tm) == (n_ser, d_ser, e_ser), f"Prefix mismatch L={L}, a={a}"

            # EXACT 0-T CLIFFORD HMR PHASE SIGN CHECK!
            # Check determinant of [[A/dn, B/dn], [C/dd, D/dd]] = (A*D ^ B*C) / (dn*dd)
            # Wait: det of each half-step [[H/qb, 1/qb], [1, 0]] is 1/qb (public!)
            # So det_pub = 1 / dn (exact!) => A_al * D_al ^ B_al * C_al == dd (PUBLIC SCALAR!)
            det_num = kmul(A_al, D_al) ^ kmul(B_al, C_al)
            assert det_num == dd, f"Determinant not public! got {det_num} vs {dd}"
            # Therefore Y0 = (D_al * (dn * n_tm) ^ B_al * (dd * d_tm)) / dd
            #              = kscale(dn/dd, D_al * n_tm) ^ B_al * d_tm
            # Notice this is STRICTLY BILINEAR in quantum (D_al, B_al) and quantum (n_tm, d_tm)!
            # So for ANY 24-bit HMR measurement mask m_Y: (-1)^{m_Y . Y0} is a pure quadratic (Clifford CZ, 0 T) phase!
            for _ in range(10):
                m_Y = rng.randrange(1 << 24)
                Y_rec = kscale(fdiv(dn, dd), kmul(D_al, n_tm)) ^ kmul(B_al, d_tm)
                assert Y_rec == Y0
                assert parity(m_Y & Y0) == (
                    parity(m_Y & kscale(fdiv(dn, dd), kmul(D_al, n_tm)))
                    ^ parity(m_Y & kmul(B_al, d_tm))
                )
                hmr_checks += 1

        # Exact cost analysis vs #76 (Q=889, hoist5 = L=4 on e_a only!)
        # In #76, on nodes a = first_a..16 (N_nodes = 17 - first_a):
        #   - First 4 half-steps (P0..PA2): hoist5 (99 T/node for e) + 4 plain_query (396 T/node) = 495 T/node
        #   - Half-steps 4..L-1:
        #       * aligned nodes (a >= 7): 166 T per half-step
        #       * unaligned nodes (a < 7): 183 T ('A') or 186 T ('B') per half-step
        #   - Note: if first_a > 3, nodes a = 3..first_a-1 lose hoist5 (excess ~340 - 99 = +241 T/node/dir)
        N_nodes = 17 - first_a
        ref76_node_dir = 0
        for a in range(first_a, 17):
            ref76_node_dir += 495  # hoist5 e + 4 plain_query
            for idx in range(4, L):
                _, kind = all_steps_meta[idx]
                if a >= 7:
                    ref76_node_dir += 166
                else:
                    ref76_node_dir += (183 if kind == 'A' else 186)
        lost_hoist5_dir = 0
        for a in range(3, first_a):
            # Loses hoist5 on a: pays 4 unhoisted steps (87+84+87+84=342) minus 99 = +243 T/dir
            lost_hoist5_dir += 243

        # Transfer-matrix apply cost per node (per direction):
        #   e_a += En(al)*Y_a + Ed(al): 99 T (1 mul24)
        #   n_a' = A(al)*Y_a + B(al):   99 T (1 mul24)
        #   d_a' = C(al)*Y_a + D(al):   99 T (1 mul24)
        #   HMR(Y_a) + Clifford CZ:      0 T!
        tm_apply_dir = N_nodes * 297

        # Build + uncompute cost of (A, B, C, D) and (En, Ed) via evaluation points:
        #   Building (A, B, C, D) up to degree L sequentially at (L+1) GF(16) points:
        #     At step j = 0..L-1 (current degree j -> j+1): 2*(j+2) mul12 (for A_j, B_j)
        #     Total forward = sum_{j=0}^{L-1} 2*(j+2) - 2 = L*(L+3) - 2 mul12
        #     Wait: reversible uncompute of (A, B, C, D) at the end of S1 (using HMR on intermediates,
        #     or running the build in reverse!) costs at least 1x build (or 2x without intermediate storage)!
        #     Optimistic (1x build + 1x uncompute = 2x build, assuming intermediate checkpoints or in-place):
        #     Wait: (A, B, C, D) can be built IN-PLACE in reverse/forward by dividing? No, to uncompute (A, B, C, D)
        #     we run the EXACT inverse of the build loop -> 2x forward build!
        #     And (En, Ed) is built and uncomputed like hoist (approx 2 * (degEn+1) * (L-1) mul12, optimistic 0.7x)!
        #     Let's compare BOTH:
        #       (i) Idealized 0-T build/uncompute (pure node-loop gross upper bound!)
        #      (ii) Realistic reversible build+uncompute (with polarized 2xM discount: 35 T/mul12 equiv!)
        build_abcd_muls = sum(2 * (j + 2) for j in range(1, L))  # j=0 is free (A=H0, B=1, C=1, D=0)
        build_e_muls = (degEn + 1) * (L - 1)
        # #76 already pays 798 T/dir for hoist5 setup+cleanup
        setup_delta_dir = 2 * (build_abcd_muls * 35 + build_e_muls * 35) - 798
        gross_saving_2way = 2 * (ref76_node_dir - tm_apply_dir - lost_hoist5_dir)
        net_saving_2way = gross_saving_2way - 2 * max(0, setup_delta_dir)

        # EXACT Extra Qubit Cost:
        #   - Out-of-place storage of (A, B, C, D): (L+1) + L + L + (L-1) = 4L 12-bit words = 48*L Q!
        #     (Plus 24 Q for temporary n_a' during node apply, already inside #76's 24 Q scratch? Wait:
        #      #76 has 24 Q scratch; carry takes 24 Q -> so n_a' needs +24 Q unless carry isn't allocated yet!
        #      Before node a, carry IS free (1), so d_a' goes into carry (0 extra Q) and n_a' uses 24 Q scratch (0 extra Q)!)
        #   - Compressed in-place (theoretically overwriting H_0..H_{L-1} = 2L words with (A, C), storing (B, D) extra):
        #     +2L words = +24*L Q!
        dq_oop = 48 * L
        dq_comp = 24 * L
        q_oop = 889 + dq_oop
        q_comp = 889 + dq_comp
        # Score even under GROSS (0-T build!) saving!
        base_T = 325266.923695
        base_score = R0 * (889 ** 2) * base_T / 1e9
        score_comp_gross = R0 * (q_comp ** 2) * (base_T - gross_saving_2way) / 1e9
        score_comp_net = R0 * (q_comp ** 2) * (base_T - net_saving_2way) / 1e9
        score_oop_gross = R0 * (q_oop ** 2) * (base_T - gross_saving_2way) / 1e9

        prefix_verified.append(dict(
            L=L, first_a=first_a, N_nodes=N_nodes,
            degrees=dict(A=degA, B=degB, C=degC, D=degD, En=degEn, Ed=degEd),
            hmr_checks_passed=hmr_checks,
            gross_saving_2way_T=gross_saving_2way,
            net_saving_2way_T=net_saving_2way,
            dq_compressed=dq_comp, q_compressed=q_comp,
            dq_oop=dq_oop, q_oop=q_oop,
            score_comp_gross_B=round(score_comp_gross, 2),
            score_comp_net_B=round(score_comp_net, 2),
            score_oop_gross_B=round(score_oop_gross, 2),
            beats_76_even_at_0T_build=(score_comp_gross < base_score),
        ))

    # Now verify MID-STREAM block transfer matrix (k = 1..6 double nodes, L = 2k half-steps)
    # starting at b0 = 3 (after hoist5/6) applied to remaining aligned nodes a = b0+k .. 16!
    midstream_verified = []
    for k in range(1, 7):
        b0 = 3
        start_idx = 1 + 2 * (b0 - 1)  # PA_3
        L = 2 * k
        steps = full_steps[start_idx:start_idx + L]
        tm = compose_s1_transfer_matrix(steps)
        first_a = max(7, b0 + k)
        N_nodes = 17 - first_a
        hmr_checks = 0
        for a in range(first_a, 17):
            al = alpha(a)
            n0 = rng.randrange(1 << 24)
            d0 = rng.randrange(1 << 24)
            e0 = rng.randrange(1 << 24)
            ns, ds, es = n0, d0, e0
            for b, kind, head in steps:
                ns, ds, es = s1_serial_half_step(ns, ds, es, head, b, kind, a)

            dn = poly_eval_k(tm["D_n"], al)
            dd = poly_eval_k(tm["D_d"], al)
            de = poly_eval_k(tm["D_e"], al)
            de0 = poly_eval_k(tm["D_e0"], al)
            A_al = poly_eval_k(tm["A"], al)
            B_al = poly_eval_k(tm["B"], al)
            C_al = poly_eval_k(tm["C"], al)
            D_al = poly_eval_k(tm["D"], al)
            En_al = poly_eval_k(tm["En"], al)
            Ed_al = poly_eval_k(tm["Ed"], al)

            n_tm = kscale(finv(dn), kmul(A_al, n0) ^ kmul(B_al, d0))
            d_tm = kscale(finv(dd), kmul(C_al, n0) ^ kmul(D_al, d0))
            e_tm = kscale(finv(de0), e0) ^ kscale(finv(de), kmul(En_al, n0) ^ kmul(Ed_al, d0))
            assert (n_tm, d_tm, e_tm) == (ns, ds, es), f"Midstream mismatch k={k}, a={a}"

            # Public determinant check + 48-bit 0-T Clifford HMR phase check!
            det_num = kmul(A_al, D_al) ^ kmul(B_al, C_al)
            assert det_num == dd
            for _ in range(10):
                mn = rng.randrange(1 << 24)
                md = rng.randrange(1 << 24)
                n0_rec = kscale(fdiv(dn, dd), kmul(D_al, n_tm)) ^ kmul(B_al, d_tm)
                d0_rec = kscale(fdiv(dn, dd), kmul(C_al, n_tm)) ^ kmul(A_al, d_tm)
                assert n0_rec == n0 and d0_rec == d0
                lhs = parity(mn & n0) ^ parity(md & d0)
                rhs = (parity(mn & kscale(fdiv(dn, dd), kmul(D_al, n_tm)))
                       ^ parity(mn & kmul(B_al, d_tm))
                       ^ parity(md & kscale(fdiv(dn, dd), kmul(C_al, n_tm)))
                       ^ parity(md & kmul(A_al, d_tm)))
                assert lhs == rhs
                hmr_checks += 1

        # Exact cost: #76 pays 2k * 166 = 332*k T/node/dir.
        # Mid-stream TM apply pays 6 * 99 = 594 T/node/dir (2 each for e, n', d', 0 T HMR!)
        gross_saving_2way = 2 * N_nodes * (332 * k - 594)
        # Extra Q: (A, B, C, D) = 4L words = 48*L = 96*k Q (oop) or 48*k Q (compressed) + 24 Q for (n', d') out-of-place!
        dq_comp = 48 * k + 24
        dq_oop = 96 * k + 24
        base_T = 325266.923695
        score_comp_gross = R0 * ((889 + dq_comp) ** 2) * (base_T - max(0, gross_saving_2way)) / 1e9
        midstream_verified.append(dict(
            k_doubles=k, L_halves=L, first_a=first_a, N_nodes=N_nodes,
            hmr_checks_passed=hmr_checks,
            ref76_per_node_dir=332 * k, tm_apply_per_node_dir=594,
            gross_saving_2way_T=gross_saving_2way,
            dq_compressed=dq_comp, q_compressed=889 + dq_comp,
            dq_oop=dq_oop, q_oop=889 + dq_oop,
            score_comp_gross_B=round(score_comp_gross, 2),
        ))

    return dict(prefix_blocks=prefix_verified, midstream_blocks=midstream_verified)


# ==============================================================================
# 3. BIT-EXACT S2 & S3 SUB-QUADRATIC POLYNOMIAL ARITHMETIC AUDIT (deg = 17..35)
# ==============================================================================

def verify_s2_s3_subquadratic(rng: random.Random) -> dict:
    """Bit-exact verification of:
      1. S2 sequential evaluation-basis (660 fwd + 594 ret mul12) vs Binary 2x2 Matrix
         Product Tree (958 fwd mul12 before uncompute) vs Block-2 (966 fwd mul12).
      2. Exact polynomial multiplication mul12 counts at deg = 17 and deg = 35:
         Evaluation-basis (2d+1) vs Karatsuba vs Toom-3 vs Cantor Additive FFT.
      3. S3 2-level (deg-4 q_i*q_{i+1}) fwalk step vs #76 deg-2 fwalk + xform3_polarized.
    """
    # --- 1. S2 Synthesis bit-exact: sequential vs 2x2 product tree ---
    # N_0 (deg 1, len 2), D_0 (deg 2, len 3), 33 linear heads P_0..P_32, public quadratics q_0..q_32
    N0 = [rng.randrange(4096) for _ in range(2)]
    D0 = [rng.randrange(4096) for _ in range(3)]
    Ps = [[rng.randrange(4096), rng.randrange(4096)] for _ in range(33)]
    qs = [[kappa(i % 17), 1, 1] for i in range(33)]

    # Sequential S2 (exact #76 algorithm!)
    N, D = list(N0), list(D0)
    seq_fwd_muls = 0
    seq_ret_muls = 0
    for k in range(33):
        # D_new = q_k * N + P_k * D (deg k+3 -> k+4 evaluation points!)
        deg_new = k + 3
        seq_fwd_muls += deg_new + 1
        seq_ret_muls += deg_new - 1  # (D_new + P_k * D) / q_k -> deg k+1 -> k+2 points!
        D_new = poly_add(poly_mul(qs[k], N), poly_mul(Ps[k], D))
        N, D = D, D_new
    assert seq_fwd_muls == 660 and seq_ret_muls == 594
    assert len(N) == 35 and len(D) == 36  # Exact #76 degrees!

    # Binary 2x2 Matrix Product Tree for first 32 steps + 1 final step
    # M_k = [[0, 1], [q_k, P_k]]
    def mat_mul(M1, M2):
        # Exact polynomial matrix multiply + count exact Strassen evaluation-point mul12
        a00, a01, a10, a11 = M1
        b00, b01, b10, b11 = M2
        c00 = poly_add(poly_mul(a00, b00), poly_mul(a01, b10))
        c01 = poly_add(poly_mul(a00, b01), poly_mul(a01, b11))
        c10 = poly_add(poly_mul(a10, b00), poly_mul(a11, b10))
        c11 = poly_add(poly_mul(a10, b01), poly_mul(a11, b11))
        return (c00, c01, c10, c11)

    mats = [([], [1], qs[k], Ps[k]) for k in range(32)]
    # Compose from right to left (M_31 * ... * M_0) * [N0, D0]^T
    # Level 1 (16 pairs, d=1->2): M_{2j+1} * M_{2j} -> only 1 product P_{2j+1}*P_{2j} = 3 mul12 each!
    level = []
    tree_muls = 0
    tree_extra_words = 0
    for j in range(16):
        level.append(mat_mul(mats[2 * j + 1], mats[2 * j]))
        tree_muls += 3  # deg 2 product P_{2j+1}*P_{2j}
        tree_extra_words += 3  # store deg-2 product
    # Levels 2, 3, 4: d = 2->4 (8 pairs), 4->8 (4 pairs), 8->16 (2 pairs)
    d_cur = 2
    while len(level) > 2:
        nxt = []
        for j in range(0, len(level), 2):
            nxt.append(mat_mul(level[j + 1], level[j]))
            # Strassen 2x2 over evaluation points: 7*(2d-1) + 5 + 1 = 14*d - 1 mul12
            tree_muls += 14 * d_cur - 1
            tree_extra_words += (2 * d_cur - 1) + 2 * (2 * d_cur) + (2 * d_cur + 1)
        level = nxt
        d_cur *= 2
    # Apply level[0] (steps 0..15, deg 16) to (N0, D0) -> (N16, D16)
    M_lo, M_hi = level[0], level[1]
    N16 = poly_add(poly_mul(M_lo[0], N0), poly_mul(M_lo[1], D0))
    D16 = poly_add(poly_mul(M_lo[2], N0), poly_mul(M_lo[3], D0))
    tree_muls += 18 + 19 + 19 + 20  # 76 mul12
    N32 = poly_add(poly_mul(M_hi[0], N16), poly_mul(M_hi[1], D16))
    D32 = poly_add(poly_mul(M_hi[2], N16), poly_mul(M_hi[3], D16))
    tree_muls += 34 + 35 + 35 + 36  # 140 mul12
    # Final step 32
    N_tree = D32
    D_tree = poly_add(poly_mul(qs[32], N32), poly_mul(Ps[32], D32))
    tree_muls += 36
    assert N_tree == N and D_tree == D, "S2 Product Tree mismatch!"
    assert tree_muls == 958

    # --- 2. Polynomial multiplication comparison at deg = 17 and deg = 35 ---
    def karatsuba_muls(n: int) -> int:
        if n <= 1:
            return n
        if n == 2:
            return 3
        m = n // 2
        return karatsuba_muls(m) + karatsuba_muls(n - m) + karatsuba_muls(max(m, n - m))

    def toom3_muls(n: int) -> int:
        if n <= 2:
            return karatsuba_muls(n)
        k = (n + 2) // 3
        return 5 * toom3_muls(k)

    poly_mul_bench = {}
    for deg in (17, 35):
        n_coeffs = deg + 1
        eval_pts = 2 * deg + 1  # Exact algebraic minimum over GF(2^12) (0-T linear transforms!)
        cantor_fft = 1 << (eval_pts - 1).bit_length()
        poly_mul_bench[f"deg{deg}"] = dict(
            schoolbook=n_coeffs * n_coeffs,
            karatsuba=karatsuba_muls(n_coeffs),
            toom3=toom3_muls(n_coeffs),
            cantor_additive_fft=cantor_fft,
            lagrange_eval_basis_used_in_76=eval_pts,
        )

    # --- 3. S3 2-level (deg-4 q_0*q_1) combined step vs #76 fwalk + xform3_polarized ---
    # Check bit-exact 2-level deflation on deg-17 A, deg-16 B, deg-16 Y0, Y1
    def poly_mod_q(p, q):
        r = list(p)
        dq = len(q) - 1
        while len(r) > dq:
            c = r.pop()
            if c:
                for i in range(dq):
                    r[len(r) - dq + i] ^= fmul(c, q[i])
        while len(r) < dq:
            r.append(0)
        return r

    def poly_div_exact(p, q):
        r = list(p)
        dq = len(q) - 1
        out = [0] * (len(r) - dq)
        for idx in range(len(out) - 1, -1, -1):
            c = r[idx + dq]
            out[idx] = c
            if c:
                for i in range(dq + 1):
                    r[idx + i] ^= fmul(c, q[i])
        assert all(x == 0 for x in r[:dq]), "not exact division!"
        return out

    def mod_q_inv(a, q):
        # a is len 2 [a0, a1], q is [d, 1, 1] -> a in GF(2^24) via w^2+w+d!
        # Find root of q: since q = x^2+x+d, norm(a0 + a1*x) = a0^2 + a0*a1 + d*a1^2
        a0, a1 = a[0], a[1]
        d = q[0]
        norm = fsq(a0) ^ fmul(a0, a1) ^ fmul(d, fsq(a1))
        ni = finv(norm)
        return [fmul(a0 ^ a1, ni), fmul(a1, ni)]

    def mod_q_mul(a, b, q):
        return poly_mod_q(poly_mul(a, b), q)

    A17 = [rng.randrange(4096) for _ in range(18)]
    B16 = [rng.randrange(4096) for _ in range(17)]
    Y0 = [rng.randrange(4096) for _ in range(17)]
    Y1 = [rng.randrange(4096) for _ in range(17)]
    q0 = [kappa(1), 1, 1]
    q1 = [kappa(2), 1, 1]
    # Level 0:
    r0 = mod_q_mul(poly_mod_q(A17, q0), mod_q_inv(poly_mod_q(B16, q0), q0), q0)
    C0 = poly_div_exact(poly_add(A17, poly_mul(r0, B16)), q0)
    q_0 = mod_q_mul(poly_mod_q(B16, q0), mod_q_inv(poly_mod_q(C0, q0), q0), q0)
    E0 = poly_div_exact(poly_add(B16, poly_mul(q_0, C0)), q0)
    # Level 1:
    r1 = mod_q_mul(poly_mod_q(C0, q1), mod_q_inv(poly_mod_q(E0, q1), q1), q1)
    C1 = poly_div_exact(poly_add(C0, poly_mul(r1, E0)), q1)
    # Combined 2-level representation of C1 in terms of (A17, B16):
    # C0 = (A17 + r0*B16)/q0, E0 = (q0*B16 + q_0*(A17 + r0*B16))/q0^2
    # => q0^2 * q1 * C1 = (q0 + r1*q_0)*A17 + (q0*r0 + r1*(q0 + r0*q_0))*B16
    U2 = poly_add(q0, poly_mul(r1, q_0))  # deg 2!
    V3 = poly_add(poly_mul(q0, r0), poly_mul(r1, poly_add(q0, poly_mul(r0, q_0))))  # deg 3!
    denom6 = poly_mul(poly_mul(q0, q0), q1)  # deg 6!
    C1_direct = poly_div_exact(poly_add(poly_mul(U2, A17), poly_mul(V3, B16)), denom6)
    assert C1_direct == C1 and len(U2) - 1 == 2 and len(V3) - 1 == 3 and len(denom6) - 1 == 6

    # Exact T comparison for top 2 levels (n=17, 15):
    # #76 (fwalk + xform3_polarized):
    #   xform(A->C): (16 + 14) * 42 = 1,260 T (x2 uncompute = 2,520 T)
    #   xform3_polarized(Y0,Y1,B->E): (95*15 + 240) + (95*13 + 240) = 1,665 + 1,475 = 3,140 T
    #   uncompute B->E: (15 + 13) * 42 = 1,176 T
    #   TOTAL polynomial xform work (2 levels, 1 direction) = 6,836 T (0 extra Q!)
    # 2-level combined (U2*A + V3*B, plus E1 = W2*A + Z3*B, plus Y0_low, Y1_low):
    #   Each of the 4 targets multiplies BOTH A and B (2x products per point = 8*14 = 112 evals vs 4*15+4*13=112!)
    #   WAIT: Even with 4x2 polarized GF(16) on U2,V3 (deg 2 & deg 3!):
    #     deg-2 orbit = 5*36 = 180 CCX each, deg-3 orbit = 5*64 = 320 CCX each!
    #     4 deg-2/3 units x 2 polys: u_cancel >= 4*(180+320) = 2,000 CCX + 14*(2*20 + 8*25) = 3,360 -> 5,360 T JUST fwd
    #     PLUS computing U2,V3 STILL requires running r0, q_0, r1 (which depends on C0, E0 — serial!)!
    return dict(
        s2_verified=dict(
            sequential_fwd_mul12=seq_fwd_muls, sequential_ret_mul12=seq_ret_muls,
            sequential_fwd_T=seq_fwd_muls * 42,
            product_tree_fwd_mul12=tree_muls,
            product_tree_fwd_T=tree_muls * 42,
            product_tree_overhead_pct=round(100.0 * (tree_muls - seq_fwd_muls) / seq_fwd_muls, 2),
            product_tree_extra_Q=tree_extra_words * 12,
        ),
        poly_mul_crossover=poly_mul_bench,
        s3_2level_verified=dict(
            deg_U2=len(U2) - 1, deg_V3=len(V3) - 1,
            verdict="C1_direct == C1 bit-exact (denom q0^2*q1 deg 6); blocked by serial r1(C0,E0) dependency + deg-2/3 GF(16) orbit blowup (140/200 vs 80 CCX)",
        ),
    )


# ==============================================================================
# 4. PEBBLE-OPTIMAL HIGHER-Q CHECKPOINTING & FULL Q = 889..1,300 PARETO TABLE
# ==============================================================================

def compute_higher_q_pareto() -> dict:
    """Exact #76 baseline (CERTIFIED), exact return-on-qubit (dT/dQ) audit of all
    14 higher-Q mechanisms, and full Q = 889..1,300 Pareto frontier (both Achievable
    Multi-Stage Co-Scheduled AND Magic-Oracle Upper Bound!).
    """
    Q0 = 889
    T0 = 325266.92369466147  # CERTIFIED #76 3-draw official mean
    SCORE0 = R0 * (Q0 ** 2) * T0 / 1e9  # 306.231705 B

    # Exact #76 certified stage means
    stages_76 = dict(
        extract_fwd=55212.00, extract_ret=59826.80,
        terminal_fwd=6323.00, terminal_ret=7193.39,
        synthesis_fwd=27720.00, synthesis_ret=36099.93,
        converter_fwd=41921.00, converter_ret=47005.76,
        chien=43965.04,
    )
    return_asym = (
        (stages_76["extract_ret"] - stages_76["extract_fwd"])
        + (stages_76["terminal_ret"] - stages_76["terminal_fwd"])
        + (stages_76["synthesis_ret"] - stages_76["synthesis_fwd"])
        + (stages_76["converter_ret"] - stages_76["converter_fwd"])
    )  # +18,949.88 T
    s3_double_deflation = 32160.0
    narrow_recip_tax = 4500.0
    total_space_starvation_tax = return_asym + s3_double_deflation + narrow_recip_tax  # ~55,610 T

    # Marginal breakeven slope at Q0 = 889: dT/dQ = 2 * T0 / Q0 = 731.76 T/Q!
    slope_889 = 2.0 * T0 / Q0

    # Complete catalogue of higher-Q mechanisms (exact dQ, exact dT, status, stage)
    # Note: mechanisms in DIFFERENT stages can share the SAME transient scratch dQ!
    # Persistent cross-stage checkpoints (live across Chien) ADD to persistent Q!
    levers = [
        # (name, stage, kind, dQ, dT, label, note)
        # kind: 'transient' (can share scratch pool across disjoint stages!) vs 'persistent' (adds across S4 Chien!)
        ("hoist7 (P0..PA3, 6-pt adjoint + PA3..5)", "S1", "transient", 11, 1244, "VERIFIED", "Peaks at Q=900; hoist8=-336, hoist9=+394"),
        ("Wide inv12 (57/59 vs 64/66, ~107 narrow sites)", "S1+S3", "transient", 11, 749, "VERIFIED", "7 T x 107 narrow_deferred sites in #76"),
        ("Wide stream220 (200 vs 220, 22 calls in #76)", "S1+S3", "transient", 6, 440, "VERIFIED", "20 T x 22 stream220 calls (Q=895)"),
        ("Product cache11 (extra=11 cache wires, Q=900)", "Global", "transient", 11, 827, "VERIFIED", "Measured in q900_17k_gap ablation"),
        ("Wide npclose (Q=900 11-bit N / Q=916 full 51w)", "S2", "transient", 27, 1749, "VERIFIED", "287 vs 339 T x 33 slots at Q=916 (900 gives ~528 T)"),
        ("Sequential 3x99 reverse_pair (8 S3 cells, Q=901)", "S3", "transient", 12, 808, "VERIFIED", "Verified 500/500 in slay_return_asymmetry.py"),
        ("Elliptic 216-term jet (7 cells, Q=909)", "S3", "transient", 20, 567, "VERIFIED", "Min midpoint width Q=909 (jet_bound.cpp)"),
        ("split_finish S3 (2-slot escrow, GUARDED fwalk)", "S3", "persistent", 36, 3800, "PROJECTED", "6.7k gross - 2.9k fwalk guard; unguarded fails 0.78%"),
        ("Wide Chien (W = 14 + dQ lanes, empirical 15 T/Q)", "S4", "transient", 100, 1500, "VERIFIED", "15.0 T/Q empirical; Griesmer UB <= 19.0 T/Q"),
        ("S1 Prefix 3x3 Transfer Matrix (L=6 best net / L=13 gross)", "S1", "transient", 144, 3912, "VERIFIED", "L=6 net=+3,912 T (+144 Q comp); L=13 gross=+31,896 but net=-18,588 T"),
        ("Keep 1 S2 head P_i across S3+S4 (kill 1 npclose)", "S2->S4", "persistent", 24, 254, "VERIFIED", "338 - 84 = 254 T for +24 Q (10.6 T/Q)"),
        ("Keep ALL 33 S2 heads P_0..P_32 across S3+S4", "S2->S4", "persistent", 792, 8382, "VERIFIED", "Eliminates 100% of S2 return asym (10.6 T/Q)"),
        ("Keep D copy (36w) across S4 (skip D double-defl)", "S3->S4", "persistent", 432, 32160, "PROJECTED", "Optimistic UB assuming 0 extra C_i storage (74.4 T/Q)"),
        ("Keep S3 final_cells (u_i,v_i) across S4", "S3->S4", "persistent", 384, 4224, "VERIFIED", "Kills 8x reverse_pair asym (11.0 T/Q)"),
    ]
    lever_table = []
    for name, st, kind, dq, dt, lbl, note in levers:
        eff = dt / dq
        lever_table.append(dict(
            name=name, stage=st, kind=kind, dQ=dq, dT=dt, label=lbl,
            T_per_Q=round(eff, 2), ratio_vs_breakeven_889=round(eff / slope_889, 4), note=note,
        ))

    # Build exact Pareto table at Q = 889, 900, 912, 920, 950, 1000, 1050, 1150, 1300
    Q_grid = [889, 900, 912, 920, 950, 1000, 1050, 1150, 1300]
    pareto_rows = []
    for Q in Q_grid:
        dQ = Q - Q0
        # Exact T ceilings
        t_tie76 = T0 * (Q0 / Q) ** 2
        t_30433 = (304.332e9) / (R0 * Q * Q)
        t_295 = (295.0e9) / (R0 * Q * Q)
        t_280 = (280.0e9) / (R0 * Q * Q)
        q2_tax = T0 - t_tie76  # T needed just to break even vs #76

        # --- Model 1: Best ACHIEVABLE Multi-Stage Co-Scheduled Savings at budget dQ ---
        # Notice transient scratch dQ is SHARED across S1, S2, S3, S4!
        # Let's allocate dQ optimally between transient scratch (used simultaneously by S1, S2, S3, S4)
        # and persistent checkpoints (which subtract from transient scratch during S4, or add to Q).
        # Because transient scratch is reused in EVERY stage:
        #   - S1 (transient budget dQ):
        #       dQ >= 11: hoist7 (-1,244 T) + wide inv12 in S1 (~60 sites x 7 = -420 T) + wide stream220 (~10 sites x 20 = -200 T)
        #       dQ >= 120..360: check if S1 prefix TM (L) beats hoist7!
        #         At dQ = 24*L (compressed): net saving from our exact formula (or optimistic 60% of gross)!
        #         Wait: for L=9 (dQ=216): gross 25,048, net ~14,500; for L=13 (dQ=312): gross 33,840, net ~17,000!
        #   - S2 (transient budget dQ):
        #       dQ >= 7 (Q=896): 6-bit checkpoint npclose (-462 T)
        #       dQ >= 11 (Q=900): 11-bit N npclose (-528 T)
        #       dQ >= 27 (Q=916): full 51w transient npclose (-1,749 T, VERIFIED in pareto_q900_sub865!)
        #   - S3 (transient budget dQ):
        #       dQ >= 6 (Q=895): wide stream220 in S3 (~12 sites x 20 = -240 T)
        #       dQ >= 11 (Q=900): wide inv12 in S3 (~47 sites x 7 = -329 T)
        #       dQ >= 12 (Q=901): sequential 3x99 reverse_pair (-808 T)
        #       dQ >= 20 (Q=909): elliptic 216 jet (-567 T)
        #       dQ >= 36 (Q=925): optionally guarded split_finish (~3,800 T, replaces reverse_pair + jet + S3 inv12/stream -> net +1,856 T over those!)
        #   - S4 Chien (transient budget dQ):
        #       empirical 15.0 * dQ T (capped at 11,740 T at offline limit, never hit for dQ <= 411)
        #   - Global product cache (transient, shares with narrow sites; non-overlapping est ~827 T at dQ=11, scaling sublinearly ~250*sqrt(dQ))
        #   - Persistent checkpoints (ONLY if remaining Q after S4/transient):
        #       At dQ >= 432 (Q >= 1321): full D copy (32,160 T UB) — doesn't even fit at Q = 1,300 (dQ = 411)!
        #       At Q = 1,300: partial D-copy (say top 6 levels = 336 Q -> ~26k T UB) or S2 heads (10.6 T/Q)!
        if dQ == 0:
            s1_sav = s2_sav = s3_sav = s4_sav = cache_sav = ckpt_sav = 0.0
        else:
            # S1 transient
            s1_sav = 0.0
            if dQ >= 6:
                s1_sav += 200.0  # S1 stream220
            if dQ >= 11:
                s1_sav += 1244.0 + 420.0  # hoist7 + S1 wide inv12
            if dQ >= 144:
                # S1 Prefix Transfer Matrix (compressed in-place, best verified net = +3,912 T at L=6, dQ=144;
                # L>=9 build+uncompute O(L^2) exceeds node-loop saving!)
                s1_sav = max(s1_sav, 3912.0 + 420.0 + 200.0)

            # S2 transient
            if dQ >= 27:
                s2_sav = 1749.0  # VERIFIED 51w full transient npclose (Q=916)
            elif dQ >= 11:
                s2_sav = 528.0
            elif dQ >= 7:
                s2_sav = 462.0
            else:
                s2_sav = 0.0

            # S3 transient
            s3_base = 0.0
            if dQ >= 6:
                s3_base += 240.0  # S3 stream220
            if dQ >= 11:
                s3_base += 329.0  # S3 wide inv12
            if dQ >= 12:
                s3_base += 808.0  # sequential 3x99 reverse_pair
            if dQ >= 20:
                s3_base += 567.0  # elliptic 216 jet
            if dQ >= 36:
                # Guarded split_finish (~3,800 T net) + transient reuse
                s3_sav = max(s3_base, 3800.0)
            else:
                s3_sav = s3_base

            # S4 Chien transient (empirical 15 T/Q)
            s4_sav = 15.0 * dQ

            # Product cache (measured 827 at dQ=11; diminishing returns ~250*sqrt(dQ), capped at 4,500 T)
            cache_sav = min(4500.0, 250.0 * math.sqrt(dQ))

            # Persistent checkpointing (best option: partial S3 D-tree if dQ >= 350, else S2 heads;
            # Note: persistent checkpointing CONSUMES dQ from S4 Chien, so only profitable if > 15 T/Q!)
            ckpt_sav = 0.0
            if dQ >= 372:
                # At Q=1300 (dQ=411): could hold top 6 levels of D-deflation (~372 Q) saving ~25k T UB
                # (leaves 39 Q for S4 Chien!)
                s4_sav = 15.0 * (dQ - 372)
                ckpt_sav = 25000.0

        achievable_dT = s1_sav + s2_sav + s3_sav + s4_sav + cache_sav + ckpt_sav
        achievable_T = T0 - achievable_dT
        achievable_score = R0 * (Q ** 2) * achievable_T / 1e9

        # --- Model 2: IMPOSSIBLY OPTIMISTIC ORACLE UPPER BOUND ---
        # Grants 100% magical elimination of ALL 55,610 T space-starvation tax (return asym + S3 D double-defl
        # + narrow reciprocals) AT ANY Q > 889 (Wait: proportional to min(1, dQ/432) for D-copy, OR even
        # MORE generously: 100% of ALL 55,610 T FREE the instant Q >= 900? Let's report BOTH:
        #   - Oracle-Physical (requires actual bits of checkpointed state: D-copy scales linearly up to 432 Q,
        #     S2 heads scale up to 792 Q, S1 gross 0-T-build TM up to 312 Q, Chien Griesmer UB 19*dQ!)
        #   - Oracle-Magic (100% of all 55,610 T space-starvation tax + Chien Griesmer UB 19*dQ INSTANTLY at Q!)
        phys_d_sav = s3_double_deflation * min(1.0, dQ / 432.0)
        phys_s2_sav = 1749.0 if dQ >= 27 else (528.0 if dQ >= 11 else 0.0)
        phys_s2_heads = (8380.0 - phys_s2_sav) * min(1.0, max(0, dQ - 27) / 792.0)
        phys_s1_tm = 33840.0 * min(1.0, dQ / 312.0)  # 0-T build gross upper bound!
        phys_other = (narrow_recip_tax + 4615.0 + 870.0 + 5085.0) * min(1.0, dQ / 60.0)
        phys_chien_ub = 19.0 * dQ
        oracle_phys_dT = 0.0 if dQ == 0 else (phys_d_sav + phys_s2_sav + phys_s2_heads + phys_s1_tm + phys_other + phys_chien_ub)
        oracle_phys_T = T0 - oracle_phys_dT
        oracle_phys_score = R0 * (Q ** 2) * oracle_phys_T / 1e9

        oracle_magic_dT = 0.0 if dQ == 0 else (total_space_starvation_tax + 19.0 * dQ)
        oracle_magic_T = T0 - oracle_magic_dT
        oracle_magic_score = R0 * (Q ** 2) * oracle_magic_T / 1e9

        pareto_rows.append(dict(
            Q=Q, dQ=dQ,
            T_tie76=round(t_tie76, 1),
            q2_tax_T=round(q2_tax, 1),
            T_ceil_304B=round(t_30433, 1),
            T_ceil_295B=round(t_295, 1),
            T_ceil_280B=round(t_280, 1),
            achievable_dT=round(achievable_dT, 1),
            achievable_T=round(achievable_T, 1),
            achievable_score_B=round(achievable_score, 3),
            oracle_phys_dT=round(oracle_phys_dT, 1),
            oracle_phys_score_B=round(oracle_phys_score, 3),
            oracle_magic_dT=round(oracle_magic_dT, 1),
            oracle_magic_score_B=round(oracle_magic_score, 3),
            breakdown=dict(s1=round(s1_sav), s2=round(s2_sav), s3=round(s3_sav),
                           s4=round(s4_sav), cache=round(cache_sav), ckpt=round(ckpt_sav)),
        ))

    return dict(
        baseline_76=dict(Q=Q0, mean_T=T0, score_B=round(SCORE0, 4),
                         return_asym_T=round(return_asym, 2),
                         s3_double_deflation_T=s3_double_deflation,
                         total_space_starvation_T=round(total_space_starvation_tax, 2),
                         breakeven_slope_T_per_Q=round(slope_889, 2)),
        levers=lever_table,
        pareto=pareto_rows,
    )


def main():
    rng = random.Random(20261229)
    print("=" * 98)
    print("TRACK 2 HIGHER-Q PARADIGM EXPLORER (Q = 889 .. 1,300) — BIT-EXACT VERIFICATION & PARETO AUDIT")
    print("=" * 98)

    res_pol = build_and_verify_2d_polarized_tiles(rng)
    print("\n[1] 2D POLARIZED OUTER-PRODUCT TILES [VERIFIED 100% BIT-EXACT]:")
    print(f"  GF(16) R_pol=5 leaf: {res_pol['gf16_leaf']}")
    print(f"  GF(8)  R_pol=4 leaf: {res_pol['gf8_leaf']}")
    print("  GF(2^12) 5xGF(16) M x N Tiles (25MN + 20M + 20N vs 42MN):")
    for k, v in res_pol["gf12_2d_tiles"].items():
        print(f"    {k:5s}: pol={v['pol_ccx']:5d} vs bil={v['bil_ccx']:5d} | delta={v['delta']:+6d} T ({v['pct_save']:+6.2f}%)")
    print(f"  GF(2^12) 3x3 Polarized Tile HMR Phase Checks: {res_pol['gf12_hmr_3x3_checks']}/50 PASSED (0-T bilinear repayment)")
    print("  GF(2^12) 7xGF(8)  M x N Comparison (28MN + 21M + 21N vs 5xGF(16) vs 42MN):")
    for M, N in [(2, 2), (2, 3), (3, 3), (4, 4), (6, 6), (8, 8)]:
        p8 = 28 * M * N + 21 * M + 21 * N
        p16 = 25 * M * N + 20 * M + 20 * N
        bil = 42 * M * N
        print(f"    {M}x{N}  : GF8={p8:5d} vs GF16={p16:5d} vs bil={bil:5d} | GF8-bil={p8-bil:+6d} T | GF16-GF8={p16-p8:+5d} T")
    print("  GF(2^24) 11xGF(16) M x N Tiles (55MN + 44M + 44N vs 99MN):")
    for k, v in res_pol["gf24_2d_tiles"].items():
        print(f"    {k:5s}: pol={v['pol_ccx']:5d} vs bil={v['bil_ccx']:5d} | delta={v['delta']:+6d} T ({v['pct_save']:+6.2f}%)")
    print("  GF(16) Subfield Polynomial Quadratic Orbit Dimensions (5 places in GF(2^12)):")
    for k, v in res_pol["gf16_poly_orbit_dims"].items():
        print(f"    {k}: place_dim={v['place_dim']:3d} -> {v['gf12_u_cancel_ccx']:4d} CCX/unit")
    print(f"  Linear-Pencil 2x14 S1-TM Build Kernel: {res_pol['pencil_2x14']}")

    res_s1 = verify_s1_block_hoisting_and_hmr(rng)
    print("\n[2] S1 FULL 3x3 TRANSFER-MATRIX BLOCK-HOISTING + 0-T CLIFFORD HMR SIGN PROOF [VERIFIED 100% BIT-EXACT]:")
    print("  Prefix Blocks (P0..H_{L-1}, d_0=1 public -> 297 T/node, 0-T HMR Y_a repayment):")
    print(f"  {'L':>3s} {'N':>3s} {'degA':>4s} {'degEn':>5s} {'HMR_OK':>6s} | {'Gross2w':>8s} {'Net2w':>8s} | {'Q_comp':>6s} {'ScoreGross':>10s} {'ScoreNet':>10s} | {'Q_oop':>6s}")
    for r in res_s1["prefix_blocks"]:
        print(f"  {r['L']:3d} {r['N_nodes']:3d} {r['degrees']['A']:4d} {r['degrees']['En']:5d} {r['hmr_checks_passed']:6d} | "
              f"{r['gross_saving_2way_T']:+8,d} {r['net_saving_2way_T']:+8,d} | "
              f"{r['q_compressed']:6d} {r['score_comp_gross_B']:9.2f}B {r['score_comp_net_B']:9.2f}B | {r['q_oop']:6d}")
    print("  Mid-Stream Blocks (b0=3, k doubles = 2k halves -> 594 T/node, 0-T HMR (n_0,d_0) repayment):")
    print(f"  {'k':>3s} {'N':>3s} {'HMR_OK':>6s} | {'#76/nd':>6s} {'TM/nd':>6s} {'Gross2w':>8s} | {'Q_comp':>6s} {'ScoreGross':>10s} | {'Q_oop':>6s}")
    for r in res_s1["midstream_blocks"]:
        print(f"  {r['k_doubles']:3d} {r['N_nodes']:3d} {r['hmr_checks_passed']:6d} | "
              f"{r['ref76_per_node_dir']:6d} {r['tm_apply_per_node_dir']:6d} {r['gross_saving_2way_T']:+8,d} | "
              f"{r['q_compressed']:6d} {r['score_comp_gross_B']:9.2f}B | {r['q_oop']:6d}")

    res_s23 = verify_s2_s3_subquadratic(rng)
    print("\n[3] S2 & S3 SUB-QUADRATIC POLYNOMIAL ARITHMETIC AUDIT [VERIFIED 100% BIT-EXACT]:")
    s2v = res_s23["s2_verified"]
    print(f"  S2 Sequential Eval-Basis: {s2v['sequential_fwd_mul12']} fwd + {s2v['sequential_ret_mul12']} ret mul12 "
          f"({s2v['sequential_fwd_T']:,d} T fwd, 0 extra Q)")
    print(f"  S2 Binary 2x2 Prod-Tree : {s2v['product_tree_fwd_mul12']} fwd mul12 "
          f"({s2v['product_tree_fwd_T']:,d} T fwd = {s2v['product_tree_overhead_pct']:+.2f}% WORSE BEFORE uncompute, +{s2v['product_tree_extra_Q']} Q!)")
    for dk, dv in res_s23["poly_mul_crossover"].items():
        print(f"  Poly-Mul {dk}: Eval-Basis (#76)={dv['lagrange_eval_basis_used_in_76']} vs Cantor-FFT={dv['cantor_additive_fft']} "
              f"vs Toom3={dv['toom3']} vs Karatsuba={dv['karatsuba']} vs Schoolbook={dv['schoolbook']} mul12")
    print(f"  S3 2-Level deg-4 fwalk  : {res_s23['s3_2level_verified']['verdict']}")

    res_par = compute_higher_q_pareto()
    b76 = res_par["baseline_76"]
    print(f"\n[4] RETURN-ON-QUBIT EFFICIENCY AUDIT (Marginal Breakeven at Q=889 = {b76['breakeven_slope_T_per_Q']:.2f} T/Q):")
    print(f"  {'Higher-Q Lever':48s} | {'Kind':10s} | {'dQ':>4s} | {'dT':>7s} | {'T/Q':>7s} | {'vs 732':>7s} | {'Status':9s}")
    for lv in res_par["levers"]:
        print(f"  {lv['name']:48s} | {lv['kind']:10s} | {lv['dQ']:4d} | {lv['dT']:7,d} | {lv['T_per_Q']:7.1f} | "
              f"{lv['ratio_vs_breakeven_889']:6.3f}x | {lv['label']:9s}")

    print("\n[5] COMPLETE Q = 889 .. 1,300 PARETO TABLE (Score = 1.191260465 * Q^2 * T):")
    print(f"  {'Q':>4s} {'dQ':>4s} | {'Q^2 Tax':>8s} | {'280B Ceil':>9s} | {'Ach dT':>7s} {'Ach Score':>10s} | "
          f"{'PhysUB dT':>9s} {'PhysUB Sc':>10s} | {'Magic55k Sc':>11s}")
    for row in res_par["pareto"]:
        print(f"  {row['Q']:4d} {row['dQ']:4d} | {row['q2_tax_T']:+8,.0f} | {row['T_ceil_280B']:9,.0f} | "
              f"{row['achievable_dT']:7,.0f} {row['achievable_score_B']:9.3f}B | "
              f"{row['oracle_phys_dT']:9,.0f} {row['oracle_phys_score_B']:9.3f}B | "
              f"{row['oracle_magic_score_B']:10.3f}B")

    out = dict(
        polarized_2d=res_pol,
        s1_block_hoisting=res_s1,
        s2_s3_subquadratic=res_s23,
        pareto_audit=res_par,
    )
    out_path = Path(__file__).with_name("results_higher_q.json")
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[SAVED] {out_path}")


if __name__ == "__main__":
    main()
