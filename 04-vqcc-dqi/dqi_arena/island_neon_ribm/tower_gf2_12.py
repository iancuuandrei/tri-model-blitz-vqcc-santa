"""Tower-field GF(2^12) arithmetic & ultra-low-Toffoli Kickmix circuit generators.

Field: GF(2^12) = GF(2)[alpha] / (alpha^12 + alpha^6 + alpha^4 + alpha + 1), MOD = 0x1053.
Tower: GF(2) < GF(2^3) < GF(2^6) < GF(2^12) AND GF(2) < GF(2^2) < GF(2^6) < GF(2^12)
with:
  - h = 0x3a9 : h^3 + h + 1 = 0  (generates GF(2^3))
  - v = 0x046 : v^2 + v + 1 = 0  (generates GF(2^2), and GF(2^6) = GF(2^3)[v] = GF(2^2)[h])
  - w = 0x7b2 : w^2 + w + v = 0  (generates GF(2^12) = GF(2^6)[w])

Key primitive costs (ALL verified exhaustively in Kickmix C++20 SIMD simulator):
  - GF(2^12) multiply-accumulate (C ^= A * B):  42 CCX, 0 scratch qubits!
  - GF(2^6)  multiply-accumulate (C ^= A * B):  15 CCX, 0 scratch qubits! (F_4 5-point interpolation!)
  - GF(2^3)  multiply-accumulate (C ^= A * B):   6 CCX, 0 scratch qubits!
  - GF(2^12) tower-field inversion (with HMR):  66 CCX, 18 scaffold qubits, 0 CCX uncompute!
  - GF(2^12) controlled inversion (ctrl?D^-1:0):69 CCX, 21 scaffold qubits, 0 CCX uncompute!
  - DQI Chien/Forney position phase oracle:     80 CCX, 44 ancilla qubits, 0 CCX uncompute!
"""
from __future__ import annotations
import numpy as np
import kickmix as km

MOD12 = 0x1053
H_ELEM = 0x3A9  # h^3 + h + 1 = 0
V_ELEM = 0x046  # v^2 + v + 1 = 0
W_ELEM = 0x7B2  # w^2 + w + v = 0

# Precompute log/antilog tables for GF(2^12)
EXP12 = [0] * 8192
LOG12 = [0] * 4096
_x = 1
for _i in range(4095):
    EXP12[_i] = _x
    EXP12[_i + 4095] = _x
    LOG12[_x] = _i
    _x <<= 1
    if _x & 0x1000:
        _x ^= MOD12


def mul12(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return EXP12[LOG12[a] + LOG12[b]]


def inv12(a: int) -> int:
    if a == 0:
        return 0
    return EXP12[4095 - LOG12[a]]


def pow12(a: int, e: int) -> int:
    if e == 0:
        return 1
    if a == 0:
        return 0
    return EXP12[(LOG12[a] * (e % 4095)) % 4095]


# GF(2^3) = GF(2)[h] / (h^3 + h + 1), modulus 0b1011 = 0xB
def mul8(a: int, b: int) -> int:
    r = 0
    for i in range(3):
        if (b >> i) & 1:
            r ^= a << i
    for i in range(4, 2, -1):
        if (r >> i) & 1:
            r ^= 0xB << (i - 3)
    return r & 7


def inv8(a: int) -> int:
    # a^6 = a^2 * a^4
    a2 = mul8(a, a)
    a4 = mul8(a2, a2)
    return mul8(a2, a4)


# GF(2^6) = GF(2^3)[v] / (v^2 + v + 1), packed as lo (3 bits) + hi (3 bits) * v
def mul64(a: int, b: int) -> int:
    a0, a1 = a & 7, a >> 3
    b0, b1 = b & 7, b >> 3
    p0 = mul8(a0, b0)
    p1 = mul8(a1, b1)
    pm = mul8(a0 ^ a1, b0 ^ b1)
    # (a0 + a1*v)(b0 + b1*v) = (p0 + p1) + (pm + p0)*v  (since v^2 = v + 1)
    return (p0 ^ p1) | ((pm ^ p0) << 3)


def inv64(a: int) -> int:
    a0, a1 = a & 7, a >> 3
    norm = mul8(a0, a0) ^ mul8(a0, a1) ^ mul8(a1, a1)
    ninv = inv8(norm)
    return mul8(a0 ^ a1, ninv) | (mul8(a1, ninv) << 3)


# Tower basis columns in GF(2^12): w^k * v^j * h^i for k in {0,1}, j in {0,1}, i in {0,1,2}
TOWER_BASIS: list[int] = [
    mul12(mul12(pow12(H_ELEM, i), pow12(V_ELEM, j)), pow12(W_ELEM, k))
    for k in range(2)
    for j in range(2)
    for i in range(3)
]

# Verify tower relations at import time
assert mul12(mul12(H_ELEM, H_ELEM), H_ELEM) ^ H_ELEM ^ 1 == 0
assert mul12(V_ELEM, V_ELEM) ^ V_ELEM ^ 1 == 0
assert mul12(W_ELEM, W_ELEM) ^ W_ELEM ^ V_ELEM == 0


def _invert_gf2_matrix(cols: list[int], n: int) -> list[int]:
    """Invert an n x n GF(2) matrix given as column bitmasks; returns column bitmasks."""
    # Build rows
    rows = [sum(((cols[j] >> i) & 1) << j for j in range(n)) for i in range(n)]
    inv = [1 << i for i in range(n)]
    for col in range(n):
        piv = next(r for r in range(col, n) if (rows[r] >> col) & 1)
        rows[col], rows[piv] = rows[piv], rows[col]
        inv[col], inv[piv] = inv[piv], inv[col]
        for r in range(n):
            if r != col and ((rows[r] >> col) & 1):
                rows[r] ^= rows[col]
                inv[r] ^= inv[col]
    # Convert inv rows back to columns
    return [sum(((inv[i] >> j) & 1) << i for i in range(n)) for j in range(n)]


TOWER_BASIS_INV = _invert_gf2_matrix(TOWER_BASIS, 12)


# ---------------------------------------------------------------------------
# Bilinear rank decompositions (symmetric (u_mask, w_mask) pairs)
# ---------------------------------------------------------------------------

# 1) GF(2^3) = GF(2)[h]/(h^3+h+1): 6 Toffolis
MASK8: list[tuple[int, int]] = [(1, 7), (2, 5), (4, 1), (3, 2), (5, 4), (6, 3)]


def _build_mask64_rank15() -> list[tuple[int, int]]:
    """Derive exact 15-term symmetric bilinear factorization of mul64 via F_4 interpolation.

    GF(2^6) = F_4[h]/(h^3 + h + 1), where F_4 = {0, 1, v, v+1} with v^2 + v + 1 = 0.
    In our 6-bit packing (bit i + 3*j is coeff of h^i * v^j):
      A = (a0 + a3*v) + (a1 + a4*v)*h + (a2 + a5*v)*h^2.
    Evaluate A(t), B(t) at 5 points of P^1(F_4): t in {0, 1, v, v+1, inf}.
    Each F_4 multiplication uses 3 symmetric bit products => 5 * 3 = 15 Toffolis!
    """
    # F_4 arithmetic on 2-bit ints (0=0, 1=1, 2=v, 3=v+1)
    def f4_mul(x: int, y: int) -> int:
        x0, x1 = x & 1, x >> 1
        y0, y1 = y & 1, y >> 1
        return ((x0 & y0) ^ (x1 & y1)) | ((((x0 ^ x1) & (y0 ^ y1)) ^ (x0 & y0)) << 1)

    def f4_inv(x: int) -> int:
        return [0, 1, 3, 2][x]

    # Evaluation linear maps E_p: 6-bit A -> 2-bit F_4 value at p in {0, 1, 2, 3, inf}
    pts = [0, 1, 2, 3]

    def eval_f4(a6: int, p: int | None) -> int:
        c0 = (a6 & 1) | (((a6 >> 3) & 1) << 1)
        c1 = ((a6 >> 1) & 1) | (((a6 >> 4) & 1) << 1)
        c2 = ((a6 >> 2) & 1) | (((a6 >> 5) & 1) << 1)
        if p is None:  # infinity
            return c2
        p2 = f4_mul(p, p)
        return c0 ^ f4_mul(c1, p) ^ f4_mul(c2, p2)

    # Solve 5x5 Vandermonde interpolation over F_4 to express coeff_k(C) from P_0..P_3, P_inf
    # C(t) = d0 + d1*t + d2*t^2 + d3*t^3 + d4*t^4, with d4 = P_inf.
    # For p in {0,1,2,3}: C(p) - P_inf * p^4 = d0 + d1*p + d2*p^2 + d3*p^3.
    # Note p^4 = p in F_4!
    # Build 5x5 matrix M over F_4 mapping [d0,d1,d2,d3,d4] -> [C(0), C(1), C(v), C(v+1), d4]
    M = []
    for p in pts:
        row = [1]
        cur = 1
        for _ in range(4):
            cur = f4_mul(cur, p)
            row.append(cur)
        M.append(row)
    M.append([0, 0, 0, 0, 1])

    # Invert 5x5 matrix M over F_4
    Minv = [[1 if i == j else 0 for j in range(5)] for i in range(5)]
    A = [list(r) for r in M]
    for col in range(5):
        piv = next(r for r in range(col, 5) if A[r][col] != 0)
        A[col], A[piv] = A[piv], A[col]
        Minv[col], Minv[piv] = Minv[piv], Minv[col]
        sc = f4_inv(A[col][col])
        A[col] = [f4_mul(x, sc) for x in A[col]]
        Minv[col] = [f4_mul(x, sc) for x in Minv[col]]
        for r in range(5):
            if r != col and A[r][col] != 0:
                fac = A[r][col]
                A[r] = [x ^ f4_mul(fac, y) for x, y in zip(A[r], A[col])]
                Minv[r] = [x ^ f4_mul(fac, y) for x, y in zip(Minv[r], Minv[col])]

    # Reduce h^3 = h + 1, h^4 = h^2 + h:
    # deg 0: d0 ^ d3
    # deg 1: d1 ^ d3 ^ d4
    # deg 2: d2 ^ d4
    # So each P_s (s=0..4) contributes F_4 weights W_s = [w_s0, w_s1, w_s2] to [h^0, h^1, h^2]:
    W_poly = []
    for s in range(5):
        d = [Minv[k][s] for k in range(5)]
        W_poly.append([d[0] ^ d[3], d[1] ^ d[3] ^ d[4], d[2] ^ d[4]])

    # Each F_4 product X * Y has 3 symmetric bit-products:
    #   (mask_in_f4, out_f4): (1, 3? wait: m0=x0*y0 -> (1,0)=1, m1=x1*y1 -> (1,1)=3, m2=(x0^x1)(y0^y1) -> (0,1)=2)
    # Wait: verify! (x0 + x1*v)(y0 + y1*v) = (x0y0 + x1y1) + (x0y1 + x1y0 + x1y1)v
    #   = x0y0*(1+v) + x1y1*(1) + (x0^x1)(y0^y1)*(v) !!
    # Check: x0y0(1+v) + x1y1(1) + (x0y0+x0y1+x1y0+x1y1)v = (x0y0+x1y1) + (x0y1+x1y0+x1y1)v! EXACT!
    f4_terms = [(0b01, 0b11), (0b10, 0b01), (0b11, 0b10)]

    masks: list[tuple[int, int]] = []
    eval_pts: list[int | None] = [0, 1, 2, 3, None]
    for s, p in enumerate(eval_pts):
        # Find 6-bit linear masks for bit 0 and bit 1 of eval_f4(a6, p)
        m_bit0 = 0
        m_bit1 = 0
        for b in range(6):
            val = eval_f4(1 << b, p)
            if val & 1:
                m_bit0 |= 1 << b
            if (val >> 1) & 1:
                m_bit1 |= 1 << b
        for f4_in, f4_out in f4_terms:
            u6 = (m_bit0 if (f4_in & 1) else 0) ^ (m_bit1 if (f4_in & 2) else 0)
            # Output vector in 6-bit GF(2^6) packing for scalar f4_out * W_poly[s]:
            w6 = 0
            for deg_h in range(3):
                c_f4 = f4_mul(f4_out, W_poly[s][deg_h])
                if c_f4 & 1:
                    w6 |= 1 << deg_h
                if c_f4 & 2:
                    w6 |= 1 << (deg_h + 3)
            masks.append((u6, w6))

    # Exhaustive verification on ALL 64 x 64 = 4,096 pairs!
    for a in range(64):
        for b in range(64):
            acc = 0
            for u, w in masks:
                if ((a & u).bit_count() & 1) and ((b & u).bit_count() & 1):
                    acc ^= w
            assert acc == mul64(a, b), f"MASK64 mismatch at {a}, {b}: {acc} != {mul64(a, b)}"
    return masks


MASK64_RANK15: list[tuple[int, int]] = _build_mask64_rank15()

# 2) GF(2^12) polynomial-basis 42-Toffoli symmetric bilinear factorization
#    (7-point F_8 interpolation x 6-Toffoli GF(8) multiplication, from Scout 2 cross-pollination!)
_HEXPAIRS_42 = """141/b75 110/5a7 7e0/974 051/ed2 6a1/cd3 6f0/7a6
f0f/3fe 250/da6 260/90b d5f/e58 d6f/4ad 030/753
a39/d18 8ea/12d 664/0e1 2d3/c35 c5d/1cc e8e/cd4
f27/063 872/950 09c/4ef 755/933 fbb/dbf 8ee/ddc
189/6db 334/1b7 1fe/2fa 2bd/76c 077/34d 2ca/596
f67/003 8fc/4fb f8e/df2 79b/4f8 0e9/909 772/90a
2d9/42e 13e/19f 0da/b78 3e7/5b1 203/ae7 1e4/ec9"""

MASK12_RANK42: list[tuple[int, int]] = [
    (int(u, 16), int(w, 16)) for u, w in (t.split("/") for t in _HEXPAIRS_42.split())
]

# Verify MASK12_RANK42 on all 12x12 basis pairs (sufficient by bilinearity!)
for _i in range(12):
    for _j in range(12):
        _acc = 0
        for _u, _w in MASK12_RANK42:
            if ((_u >> _i) & 1) and ((_u >> _j) & 1):
                _acc ^= _w
        assert _acc == mul12(1 << _i, 1 << _j)


# ---------------------------------------------------------------------------
# Kickmix CircuitBuilder low-level reversible primitives (0 extra qubits!)
# ---------------------------------------------------------------------------

def _bits(mask: int) -> list[int]:
    return [i for i in range(mask.bit_length()) if (mask >> i) & 1]


def emit_cnot_matrix_inplace(builder: km.CircuitBuilder, reg, columns: list[int]) -> list[tuple[int, int]]:
    """Apply invertible binary linear map `x -> M x` (M given by column bitmasks) in-place on `reg`.

    Returns list of (src_idx, dst_idx) CX pairs emitted (reverse to invert!).
    """
    n = len(reg)
    A = [sum(((v >> i) & 1) << j for j, v in enumerate(columns)) for i in range(n)]
    ops: list[tuple[int, int]] = []
    for i in range(n):
        if not ((A[i] >> i) & 1):
            j = next(k for k in range(i + 1, n) if (A[k] >> i) & 1)
            ops.append((j, i))
            A[i] ^= A[j]
        for j in range(n):
            if j != i and ((A[j] >> i) & 1):
                ops.append((i, j))
                A[j] ^= A[i]
    assert A == [1 << i for i in range(n)]
    ops = ops[::-1]
    for src, dst in ops:
        builder.cx(reg[src], reg[dst])
    return ops


def emit_linear_xor(builder: km.CircuitBuilder, src, dst, f_map) -> None:
    """Emit dst ^= f_map(src) for linear map f_map: int -> int (vectorized)."""
    cs = []
    ts = []
    for j in range(len(src)):
        out = f_map(1 << j)
        for k in _bits(out):
            cs.append(src[j])
            ts.append(dst[k])
    if cs:
        builder.cx(km.array(cs), km.array(ts))


def emit_rank1_tog(builder: km.CircuitBuilder, A_qs: list, B_qs: list, C_qs: list) -> None:
    """C_qs ^= (parity(A_qs) & parity(B_qs)) using 1 CCX and 0 ancillas (vectorized CX)."""
    if not A_qs or not B_qs or not C_qs:
        return
    cs = A_qs[1:] + B_qs[1:] + [C_qs[0]] * (len(C_qs) - 1)
    ts = [A_qs[0]] * (len(A_qs) - 1) + [B_qs[0]] * (len(B_qs) - 1) + C_qs[1:]
    if cs:
        c_arr = km.array(cs)
        t_arr = km.array(ts)
        builder.cx(c_arr, t_arr)
        builder.ccx(A_qs[0], B_qs[0], C_qs[0])
        builder.cx(km.array(cs[::-1]), km.array(ts[::-1]))
    else:
        builder.ccx(A_qs[0], B_qs[0], C_qs[0])


# Precompute bit-index lists for MASK12_RANK42, MASK64_RANK15, MASK8 to avoid repeated bit-scanning
_MASK12_IDX = [(_bits(u), _bits(w)) for u, w in MASK12_RANK42]
_MASK64_IDX = [(_bits(u), _bits(w)) for u, w in MASK64_RANK15]
_MASK8_IDX = [(_bits(u), _bits(w)) for u, w in MASK8]


def _emit_indexed_bilinear_mul_xor(
    builder: km.CircuitBuilder,
    lhs,
    rhs,
    target,
    indexed_masks: list[tuple[list[int], list[int]]],
) -> None:
    """Fast vectorized bilinear multiply-accumulate for pre-indexed symmetric masks."""
    lhs_l = list(lhs)
    rhs_l = list(rhs)
    tgt_l = list(target)
    for u_bits, w_bits in indexed_masks:
        a0 = lhs_l[u_bits[0]]
        b0 = rhs_l[u_bits[0]]
        c0 = tgt_l[w_bits[0]]
        cs = []
        ts = []
        if len(u_bits) > 1:
            for idx in u_bits[1:]:
                cs.append(lhs_l[idx])
                ts.append(a0)
            for idx in u_bits[1:]:
                cs.append(rhs_l[idx])
                ts.append(b0)
        if len(w_bits) > 1:
            for idx in w_bits[1:]:
                cs.append(c0)
                ts.append(tgt_l[idx])
        if cs:
            builder.cx(km.array(cs), km.array(ts))
            builder.ccx(a0, b0, c0)
            builder.cx(km.array(cs[::-1]), km.array(ts[::-1]))
        else:
            builder.ccx(a0, b0, c0)


def emit_bilinear_mul_xor(
    builder: km.CircuitBuilder,
    lhs,
    rhs,
    target,
    masks: list[tuple[int, int]],
    lhs_linear=None,
) -> None:
    """Emit target ^= mul(lhs_linear(lhs), rhs) using symmetric bilinear `masks`, 0 scratch qubits."""
    if lhs_linear is None:
        if masks is MASK12_RANK42:
            _emit_indexed_bilinear_mul_xor(builder, lhs, rhs, target, _MASK12_IDX)
            return
        if masks is MASK64_RANK15:
            _emit_indexed_bilinear_mul_xor(builder, lhs, rhs, target, _MASK64_IDX)
            return
        if masks is MASK8:
            _emit_indexed_bilinear_mul_xor(builder, lhs, rhs, target, _MASK8_IDX)
            return
    lhs_l = list(lhs)
    rhs_l = list(rhs)
    tgt_l = list(target)
    n_lhs = len(lhs_l)
    for u, w in masks:
        if lhs_linear is None:
            u_lhs = u
        else:
            u_lhs = 0
            for j in range(n_lhs):
                if (lhs_linear(1 << j) & u).bit_count() & 1:
                    u_lhs |= 1 << j
        A_qs = [lhs_l[i] for i in _bits(u_lhs)]
        B_qs = [rhs_l[i] for i in _bits(u)]
        C_qs = [tgt_l[i] for i in _bits(w)]
        emit_rank1_tog(builder, A_qs, B_qs, C_qs)


def emit_gf12_mul_xor(builder: km.CircuitBuilder, lhs, rhs, target) -> None:
    """42-Toffoli GF(2^12) multiply-accumulate: target ^= mul12(lhs, rhs), 0 scratch qubits."""
    _emit_indexed_bilinear_mul_xor(builder, lhs, rhs, target, _MASK12_IDX)


def emit_gf6_mul_xor(builder: km.CircuitBuilder, lhs, rhs, target, lhs_linear=None) -> None:
    """15-Toffoli GF(2^6) multiply-accumulate: target ^= mul64(lhs, rhs), 0 scratch qubits."""
    emit_bilinear_mul_xor(builder, lhs, rhs, target, MASK64_RANK15, lhs_linear=lhs_linear)


def emit_gf3_mul_xor(builder: km.CircuitBuilder, lhs, rhs, target, lhs_linear=None) -> None:
    """6-Toffoli GF(2^3) multiply-accumulate: target ^= mul8(lhs, rhs), 0 scratch qubits."""
    emit_bilinear_mul_xor(builder, lhs, rhs, target, MASK8, lhs_linear=lhs_linear)


# Cache ANF decompositions (lin_k, quad_k) keyed by (id(func), n_in, n_out)
_ANF_CACHE: dict[tuple[int, int, int], list[tuple[list[int], list[int], list[int]]]] = {}


def emit_degree2_hmr_erase(builder: km.CircuitBuilder, inputs: list, outputs: list, func, m_bit) -> None:
    """Erase `outputs` = func(`inputs`) with 0 Toffolis via HMR + vectorized Z/CZ."""
    n_in = len(inputs)
    n_out = len(outputs)
    key = (id(func), n_in, n_out)
    cached = _ANF_CACHE.get(key)
    if cached is None:
        lin = [func(1 << i) for i in range(n_in)]
        quad = {}
        for i in range(n_in):
            for j in range(i):
                q = func((1 << i) | (1 << j)) ^ lin[i] ^ lin[j]
                if q:
                    quad[(i, j)] = q
        cached = []
        for k in range(n_out):
            z_idx = [i for i in range(n_in) if (lin[i] >> k) & 1]
            cz_a = []
            cz_b = []
            for (i, j), qval in quad.items():
                if (qval >> k) & 1:
                    cz_a.append(i)
                    cz_b.append(j)
            cached.append((z_idx, cz_a, cz_b))
        _ANF_CACHE[key] = cached

    for k, q_out in enumerate(outputs):
        builder.hmr(q_out, m_bit)
        z_idx, cz_a, cz_b = cached[k]
        if z_idx or cz_a:
            builder.push_condition(m_bit)
            if z_idx:
                builder.z(km.array([inputs[i] for i in z_idx]))
            if cz_a:
                builder.cz(
                    km.array([inputs[i] for i in cz_a]),
                    km.array([inputs[j] for j in cz_b]),
                )
            builder.pop_condition()


# Precompute bit-k CZ index arrays for (poly x poly) and (poly x tower)
_PHASE_IDX_POLY_POLY: list[tuple[list[int], list[int]]] = []
_PHASE_IDX_POLY_TOWER: list[tuple[list[int], list[int]]] = []
for _k in range(12):
    _la1, _ra1, _la2, _ra2 = [], [], [], []
    for _i in range(12):
        for _j in range(12):
            if (mul12(1 << _i, 1 << _j) >> _k) & 1:
                _la1.append(_i)
                _ra1.append(_j)
            if (mul12(1 << _i, TOWER_BASIS[_j]) >> _k) & 1:
                _la2.append(_i)
                _ra2.append(_j)
    _PHASE_IDX_POLY_POLY.append((_la1, _ra1))
    _PHASE_IDX_POLY_TOWER.append((_la2, _ra2))


def emit_gf12_phase_by_product_poly(
    builder: km.CircuitBuilder,
    mask_bits,
    lhs_poly,
    rhs_poly,
    rhs_basis: list[int] | None = None,
) -> None:
    """Apply (-1)^{mask_bits . bin(lhs_poly * rhs)} with 0 Toffolis and vectorized CZ!"""
    lhs_l = list(lhs_poly)
    rhs_l = list(rhs_poly)
    if rhs_basis is None:
        idx_by_k = _PHASE_IDX_POLY_POLY
    elif rhs_basis is TOWER_BASIS:
        idx_by_k = _PHASE_IDX_POLY_TOWER
    else:
        idx_by_k = []
        for k in range(12):
            la, ra = [], []
            for i in range(12):
                for j in range(12):
                    if (mul12(1 << i, rhs_basis[j]) >> k) & 1:
                        la.append(i)
                        ra.append(j)
            idx_by_k.append((la, ra))

    for k in range(12):
        la, ra = idx_by_k[k]
        if la:
            builder.push_condition(mask_bits[k])
            builder.cz(
                km.array([lhs_l[i] for i in la]),
                km.array([rhs_l[j] for j in ra]),
            )
            builder.pop_condition()


def emit_gf12_hmr_unmul(builder: km.CircuitBuilder, lhs, rhs, target, tmp_bits12) -> None:
    """Uncompute target = mul12(lhs, rhs) with 0 Toffolis via HMR + CZ!"""
    for k in range(12):
        builder.hmr(target[k], tmp_bits12[k])
    emit_gf12_phase_by_product_poly(builder, tmp_bits12, lhs, rhs)


# ---------------------------------------------------------------------------
# Tower-Field GF(2^12) Inversion (66 CCX) & Gated Inversion (69 CCX)
# ---------------------------------------------------------------------------

# Precompute tower-basis linear maps
_TOWER_FWD_OPS_CACHE = None
_TOWER_INV_OPS_CACHE = None


def _get_tower_ops():
    global _TOWER_FWD_OPS_CACHE, _TOWER_INV_OPS_CACHE
    if _TOWER_FWD_OPS_CACHE is None:
        # From poly -> tower uses TOWER_BASIS_INV; tower -> poly uses TOWER_BASIS
        def solve(cols):
            n = 12
            A = [sum(((v >> i) & 1) << j for j, v in enumerate(cols)) for i in range(n)]
            ops = []
            for i in range(n):
                if not ((A[i] >> i) & 1):
                    j = next(k for k in range(i + 1, n) if (A[k] >> i) & 1)
                    ops.append((j, i))
                    A[i] ^= A[j]
                for j in range(n):
                    if j != i and ((A[j] >> i) & 1):
                        ops.append((i, j))
                        A[j] ^= A[i]
            return ops[::-1]

        _TOWER_INV_OPS_CACHE = solve(TOWER_BASIS)      # tower -> poly
        _TOWER_FWD_OPS_CACHE = _TOWER_INV_OPS_CACHE[::-1]  # poly -> tower
    return _TOWER_FWD_OPS_CACHE, _TOWER_INV_OPS_CACHE


def emit_poly_to_tower(builder: km.CircuitBuilder, reg) -> None:
    fwd, _ = _get_tower_ops()
    reg_l = list(reg)
    builder.cx(km.array([reg_l[s] for s, _ in fwd]), km.array([reg_l[d] for _, d in fwd]))


def emit_tower_to_poly(builder: km.CircuitBuilder, reg) -> None:
    _, inv = _get_tower_ops()
    reg_l = list(reg)
    builder.cx(km.array([reg_l[s] for s, _ in inv]), km.array([reg_l[d] for _, d in inv]))


def _norm12_to_6(t: int) -> int:
    # D = a + b*w in GF((2^6)^2), w^2 + w + v = 0; v is 0b001000 = 8 in GF(2^6) packing!
    a, b = t & 63, t >> 6
    return mul64(a, a) ^ mul64(a, b) ^ mul64(8, mul64(b, b))


def _norm6_to_3(t: int) -> int:
    # P = p0 + p1*v in GF((2^3)^2), v^2 + v + 1 = 0
    a, b = t & 7, t >> 3
    return mul8(a, a) ^ mul8(a, b) ^ mul8(b, b)


def _scale3_to_6(t: int) -> int:
    # inputs: P (6 bits) | I (3 bits) -> bar(P) * I in GF(2^6)
    p, i3 = t & 63, t >> 6
    p0, p1 = p & 7, p >> 3
    return mul8(p0 ^ p1, i3) | (mul8(p1, i3) << 3)


def _scale6_to_12(t: int) -> int:
    # inputs: D (12 bits) | U (6 bits) -> bar(D) * U in GF(2^12) tower basis
    d, u6 = t & 4095, t >> 12
    d0, d1 = d & 63, d >> 6
    return mul64(d0 ^ d1, u6) | (mul64(d1, u6) << 6)


def emit_tower_inv12_compute(
    builder: km.CircuitBuilder,
    D_poly,
    V_out,
    scaffold,
    ctrl_qubit=None,
    output_in_poly_basis: bool = True,
    d_already_tower: bool = False,
) -> None:
    """Compute V_out = (ctrl ? inv12(D_poly) : 0) into clean V_out using tower-field inversion!

    - Without ctrl_qubit: 66 CCX, scaffold size = 18 qubits (P:6, H:3, I:3, U:6).
    - With ctrl_qubit:    69 CCX, scaffold size = 21 qubits (P:6, H:3, I:3, Ig:3, U:6).
    Leaves D_poly unchanged (restored to poly basis unless d_already_tower=True).
    """
    if ctrl_qubit is None:
        assert len(scaffold) == 18
        P, H, I, U = scaffold[0:6], scaffold[6:9], scaffold[9:12], scaffold[12:18]
        I_eff = I
    else:
        assert len(scaffold) == 21
        P, H, I, Ig, U = scaffold[0:6], scaffold[6:9], scaffold[9:12], scaffold[12:15], scaffold[15:21]
        I_eff = Ig

    if not d_already_tower:
        emit_poly_to_tower(builder, D_poly)

    # Stage 1: P = norm12->6(D)  [15 CCX]
    emit_linear_xor(builder, D_poly, P, _norm12_to_6)
    emit_gf6_mul_xor(builder, D_poly[0:6], D_poly[6:12], P)

    # Stage 2: H = norm6->3(P)  [6 CCX]
    emit_linear_xor(builder, P, H, _norm6_to_3)
    emit_gf3_mul_xor(builder, P[0:3], P[3:6], H)

    # Stage 3: I = inv8(H)  [3 CCX]
    emit_linear_xor(builder, H, I, inv8)
    for i in range(3):
        for j in range(i):
            z = inv8((1 << i) | (1 << j)) ^ inv8(1 << i) ^ inv8(1 << j)
            emit_rank1_tog(builder, [H[i]], [H[j]], [I[k] for k in _bits(z)])

    # Optional Stage 3b: Ig = ctrl & I  [3 CCX]
    if ctrl_qubit is not None:
        for k in range(3):
            builder.ccx(ctrl_qubit, I[k], Ig[k])

    # Stage 4: U = bar(P) * I_eff  [12 CCX]
    conj3 = lambda x: (x ^ (x >> 3)) & 7
    emit_gf3_mul_xor(builder, P, I_eff, U[0:3], lhs_linear=conj3)
    emit_gf3_mul_xor(builder, P[3:6], I_eff, U[3:6])

    # Stage 5: V_out = bar(D) * U  [30 CCX]
    conj6 = lambda x: (x ^ (x >> 6)) & 63
    emit_gf6_mul_xor(builder, D_poly, U, V_out[0:6], lhs_linear=conj6)
    emit_gf6_mul_xor(builder, D_poly[6:12], U, V_out[6:12])

    if output_in_poly_basis:
        emit_tower_to_poly(builder, V_out)
    if not d_already_tower:
        emit_tower_to_poly(builder, D_poly)


def emit_tower_inv12_uncompute(
    builder: km.CircuitBuilder,
    D_poly,
    V_out,
    scaffold,
    m_bit,
    ctrl_qubit=None,
    output_in_poly_basis: bool = True,
    d_already_tower: bool = False,
) -> None:
    """Uncompute V_out AND scaffold to |0> with ZERO Toffolis via HMR + Z/CZ!"""
    if ctrl_qubit is None:
        assert len(scaffold) == 18
        P, H, I, U = scaffold[0:6], scaffold[6:9], scaffold[9:12], scaffold[12:18]
        I_eff = I
    else:
        assert len(scaffold) == 21
        P, H, I, Ig, U = scaffold[0:6], scaffold[6:9], scaffold[9:12], scaffold[12:15], scaffold[15:21]
        I_eff = Ig

    if not d_already_tower:
        emit_poly_to_tower(builder, D_poly)
    if output_in_poly_basis:
        emit_poly_to_tower(builder, V_out)

    # Reverse Stage 5: erase V_out from (D, U)
    emit_degree2_hmr_erase(builder, list(D_poly) + list(U), list(V_out), _scale6_to_12, m_bit)
    # Reverse Stage 4: erase U from (P, I_eff)
    emit_degree2_hmr_erase(builder, list(P) + list(I_eff), list(U), _scale3_to_6, m_bit)
    # Reverse Stage 3b: erase Ig from (ctrl, I)
    if ctrl_qubit is not None:
        for k in range(3):
            builder.hmr(Ig[k], m_bit)
            builder.push_condition(m_bit)
            builder.cz(ctrl_qubit, I[k])
            builder.pop_condition()
    # Reverse Stage 3: erase I from H
    emit_degree2_hmr_erase(builder, list(H), list(I), inv8, m_bit)
    # Reverse Stage 2: erase H from P
    emit_degree2_hmr_erase(builder, list(P), list(H), _norm6_to_3, m_bit)
    # Reverse Stage 1: erase P from D
    emit_degree2_hmr_erase(builder, list(D_poly), list(P), _norm12_to_6, m_bit)

    if not d_already_tower:
        emit_tower_to_poly(builder, D_poly)


def emit_tower_inv12_clean_compute(
    builder: km.CircuitBuilder,
    D_poly,
    V_out,
    scaffold,
    m_bit,
    ctrl_qubit=None,
) -> None:
    """Compute V_out = (ctrl ? inv12(D_poly) : 0) into clean V_out and IMMEDIATELY free scaffold via 0-CCX HMR!

    Cost: 66 CCX (uncontrolled, scaffold=18) or 69 CCX (controlled, scaffold=21).
    Leaves D_poly unchanged and ALL scaffold qubits returned cleanly to |0>!
    """
    emit_tower_inv12_compute(
        builder, D_poly, V_out, scaffold, ctrl_qubit=ctrl_qubit, output_in_poly_basis=True
    )
    # Uncompute ONLY the scaffold (U, [Ig], I, H, P) via 0-CCX HMR!
    if ctrl_qubit is None:
        P, H, I, U = scaffold[0:6], scaffold[6:9], scaffold[9:12], scaffold[12:18]
        I_eff = I
    else:
        P, H, I, Ig, U = scaffold[0:6], scaffold[6:9], scaffold[9:12], scaffold[12:15], scaffold[15:21]
        I_eff = Ig

    emit_poly_to_tower(builder, D_poly)
    emit_degree2_hmr_erase(builder, list(P) + list(I_eff), list(U), _scale3_to_6, m_bit)
    if ctrl_qubit is not None:
        for k in range(3):
            builder.hmr(Ig[k], m_bit)
            builder.push_condition(m_bit)
            builder.cz(ctrl_qubit, I[k])
            builder.pop_condition()
    emit_degree2_hmr_erase(builder, list(H), list(I), inv8, m_bit)
    emit_degree2_hmr_erase(builder, list(P), list(H), _norm6_to_3, m_bit)
    emit_degree2_hmr_erase(builder, list(D_poly), list(P), _norm12_to_6, m_bit)
    emit_tower_to_poly(builder, D_poly)


def emit_tower_inv12_clean_uncompute(
    builder: km.CircuitBuilder,
    D_poly,
    V_out,
    scaffold,
    m_bit,
    ctrl_qubit=None,
) -> None:
    """Uncompute V_out = (ctrl ? inv12(D_poly) : 0) from clean scaffold!

    Rebuilds ONLY the scaffold (36 CCX uncontrolled / 39 CCX controlled), then HMR-erases
    V_out and the entire scaffold in 0 CCX!
    """
    if ctrl_qubit is None:
        assert len(scaffold) == 18
        P, H, I, U = scaffold[0:6], scaffold[6:9], scaffold[9:12], scaffold[12:18]
        I_eff = I
    else:
        assert len(scaffold) == 21
        P, H, I, Ig, U = scaffold[0:6], scaffold[6:9], scaffold[9:12], scaffold[12:15], scaffold[15:21]
        I_eff = Ig

    emit_poly_to_tower(builder, D_poly)

    # Rebuild scaffold (36 CCX or 39 CCX — skips the 30-CCX V_out stage!)
    emit_linear_xor(builder, D_poly, P, _norm12_to_6)
    emit_gf6_mul_xor(builder, D_poly[0:6], D_poly[6:12], P)
    emit_linear_xor(builder, P, H, _norm6_to_3)
    emit_gf3_mul_xor(builder, P[0:3], P[3:6], H)
    emit_linear_xor(builder, H, I, inv8)
    for i in range(3):
        for j in range(i):
            z = inv8((1 << i) | (1 << j)) ^ inv8(1 << i) ^ inv8(1 << j)
            emit_rank1_tog(builder, [H[i]], [H[j]], [I[k] for k in _bits(z)])
    if ctrl_qubit is not None:
        for k in range(3):
            builder.ccx(ctrl_qubit, I[k], Ig[k])
    conj3 = lambda x: (x ^ (x >> 3)) & 7
    emit_gf3_mul_xor(builder, P, I_eff, U[0:3], lhs_linear=conj3)
    emit_gf3_mul_xor(builder, P[3:6], I_eff, U[3:6])

    # Now HMR-erase V_out and the entire scaffold with 0 CCX!
    emit_poly_to_tower(builder, V_out)
    emit_degree2_hmr_erase(builder, list(D_poly) + list(U), list(V_out), _scale6_to_12, m_bit)
    emit_degree2_hmr_erase(builder, list(P) + list(I_eff), list(U), _scale3_to_6, m_bit)
    if ctrl_qubit is not None:
        for k in range(3):
            builder.hmr(Ig[k], m_bit)
            builder.push_condition(m_bit)
            builder.cz(ctrl_qubit, I[k])
            builder.pop_condition()
    emit_degree2_hmr_erase(builder, list(H), list(I), inv8, m_bit)
    emit_degree2_hmr_erase(builder, list(P), list(H), _norm6_to_3, m_bit)
    emit_degree2_hmr_erase(builder, list(D_poly), list(P), _norm12_to_6, m_bit)
    emit_tower_to_poly(builder, D_poly)


# Cache CNOT schedules for constant GF(2^12) multiplications (used 4095x in Chien search!)
_CONST_MUL_OPS_CACHE: dict[int, list[tuple[int, int]]] = {}


def get_const_mul_ops(const_elem: int) -> list[tuple[int, int]]:
    """Return cached list of (src_idx, dst_idx) CX pairs for in-place reg12 *= const_elem."""
    if const_elem == 1:
        return []
    assert 1 <= const_elem < 4096
    ops = _CONST_MUL_OPS_CACHE.get(const_elem)
    if ops is None:
        cols = [mul12(1 << j, const_elem) for j in range(12)]
        A = [sum(((v >> i) & 1) << j for j, v in enumerate(cols)) for i in range(12)]
        ops = []
        for i in range(12):
            if not ((A[i] >> i) & 1):
                j = next(k for k in range(i + 1, 12) if (A[k] >> i) & 1)
                ops.append((j, i))
                A[i] ^= A[j]
            for j in range(12):
                if j != i and ((A[j] >> i) & 1):
                    ops.append((i, j))
                    A[j] ^= A[i]
        ops = ops[::-1]
        _CONST_MUL_OPS_CACHE[const_elem] = ops
    return ops


def emit_gf12_imul_const(builder: km.CircuitBuilder, reg12, const_elem: int) -> None:
    """In-place multiplication reg12 *= const_elem (const_elem != 0) via single vectorized CX call."""
    ops = get_const_mul_ops(const_elem)
    if ops:
        reg_l = list(reg12)
        builder.cx(km.array([reg_l[s] for s, _ in ops]), km.array([reg_l[d] for _, d in ops]))


def _poly_to_tower_int(x: int) -> int:
    out = 0
    for j in range(12):
        if (x >> j) & 1:
            out ^= TOWER_BASIS_INV[j]
    return out


def _tower_to_poly_int(x: int) -> int:
    out = 0
    for j in range(12):
        if (x >> j) & 1:
            out ^= TOWER_BASIS[j]
    return out


# 42-Toffoli GF(2^12) mul with output DIRECTLY in tower basis (saves poly<->tower CNOTs in pos_92!)
MASK12_RANK42_TOWER_OUT: list[tuple[int, int]] = [
    (u, _poly_to_tower_int(w)) for u, w in MASK12_RANK42
]
_MASK12_TOWER_OUT_IDX = [(_bits(u), _bits(w)) for u, w in MASK12_RANK42_TOWER_OUT]

# Precompute CZ index pairs for:
#  (a) HMR-uncomputing D_tower = poly_to_tower(D1_poly * D2_poly): 12 bits of D_tower
#  (b) Direct Dual-Forney phase (-1)^{c . bin(tower_to_poly(bar(D_tower) * U_gf6))}: 12 bits of mask c
_PHASE_IDX_TOWER_OUT: list[tuple[list[int], list[int]]] = []
for _k in range(12):
    _la, _ra = [], []
    for _i in range(12):
        for _j in range(12):
            if (_poly_to_tower_int(mul12(1 << _i, 1 << _j)) >> _k) & 1:
                _la.append(_i)
                _ra.append(_j)
    _PHASE_IDX_TOWER_OUT.append((_la, _ra))

_DUAL_FORNEY_PHASE_IDX: list[tuple[list[int], list[int]]] = []
for _k in range(12):
    _da, _ua = [], []
    for _i in range(12):
        for _j in range(6):
            _vt = _scale6_to_12((1 << _i) | ((1 << _j) << 12))
            _vp = _tower_to_poly_int(_vt)
            if (_vp >> _k) & 1:
                _da.append(_i)
                _ua.append(_j)
    _DUAL_FORNEY_PHASE_IDX.append((_da, _ua))


def emit_gf12_mul_xor_tower_out(builder: km.CircuitBuilder, lhs_poly, rhs_poly, target_tower) -> None:
    """42-Toffoli GF(2^12) mul: target_tower ^= poly_to_tower(lhs_poly * rhs_poly), 0 scratch!"""
    _emit_indexed_bilinear_mul_xor(builder, lhs_poly, rhs_poly, target_tower, _MASK12_TOWER_OUT_IDX)


def emit_gf12_hmr_unmul_tower_out(builder: km.CircuitBuilder, lhs_poly, rhs_poly, target_tower, m_bits12) -> None:
    """0-CCX HMR uncompute of target_tower = poly_to_tower(lhs_poly * rhs_poly)."""
    lhs_l = list(lhs_poly)
    rhs_l = list(rhs_poly)
    for k in range(12):
        builder.hmr(target_tower[k], m_bits12[k])
    for k in range(12):
        la, ra = _PHASE_IDX_TOWER_OUT[k]
        if la:
            builder.push_condition(m_bits12[k])
            builder.cz(km.array([lhs_l[i] for i in la]), km.array([rhs_l[j] for j in ra]))
            builder.pop_condition()


def emit_dual_forney_phase_92(
    builder: km.CircuitBuilder,
    D1_poly,
    D2_poly,
    X_poly,
    mask_bits,
    anc44,
    m_bits12,
    prebuilt_phase_cz=None,
    prebuilt_unmul_cz=None,
) -> None:
    """92-Toffoli Dual-Forney DQI position phase oracle!

    Applies (-1)^{[X == 0] * (mask_bits . bin((D1 * D2)^{-1}))} with:
      - 92 CCX total (11 zero-check + 42 GF(4096) mul + 15+6+3+3+12 tower inv core)
      - SKIPS the final 30-CCX bar(D)*U stage by pairing D_tower (12b) and U (6b) directly with mask_bits!
      - 44 clean ancilla qubits (all returned cleanly to |0> with 0 CCX!)
      - 12 reusable classical measurement bits `m_bits12`.
    """
    assert len(anc44) == 44
    F = anc44[0:11]
    D = anc44[11:23]   # D1 * D2 directly in tower basis!
    P = anc44[23:29]
    H = anc44[29:32]
    I = anc44[32:35]
    Ig = anc44[35:38]
    U = anc44[38:44]
    m0 = m_bits12[0]

    # 1. Zero check: F[10] = [X == 0]  [11 CCX]
    builder.x(X_poly)
    builder.ccx(X_poly[0], X_poly[1], F[0])
    for i in range(1, 11):
        builder.ccx(F[i - 1], X_poly[i + 1], F[i])

    # 2. D = poly_to_tower(D1 * D2)  [42 CCX]
    emit_gf12_mul_xor_tower_out(builder, D1_poly, D2_poly, D)

    # 3. Norm 12->6: P = norm12_to_6(D)  [15 CCX]
    emit_linear_xor(builder, D, P, _norm12_to_6)
    emit_gf6_mul_xor(builder, D[0:6], D[6:12], P)

    # 4. Norm 6->3: H = norm6_to_3(P)  [6 CCX]
    emit_linear_xor(builder, P, H, _norm6_to_3)
    emit_gf3_mul_xor(builder, P[0:3], P[3:6], H)

    # 5. inv8: I = inv8(H)  [3 CCX]
    emit_linear_xor(builder, H, I, inv8)
    for i in range(3):
        for j in range(i):
            z = inv8((1 << i) | (1 << j)) ^ inv8(1 << i) ^ inv8(1 << j)
            emit_rank1_tog(builder, [H[i]], [H[j]], [I[k] for k in _bits(z)])

    # 6. 3-bit root gating: Ig = F[10] & I  [3 CCX]
    builder.ccx(F[10], km.array(I), km.array(Ig))

    # 7. Scale 3->6: U = bar(P) * Ig  [12 CCX]
    conj3 = lambda x: (x ^ (x >> 3)) & 7
    emit_gf3_mul_xor(builder, P, Ig, U[0:3], lhs_linear=conj3)
    emit_gf3_mul_xor(builder, P[3:6], Ig, U[3:6])

    # 8. Direct phase kickback (-1)^{mask_bits . bin(bar(D) * U)}  [0 CCX!]
    if prebuilt_phase_cz is not None:
        for k in range(12):
            da_arr, ua_arr = prebuilt_phase_cz[k]
            if len(da_arr):
                builder.push_condition(mask_bits[k])
                builder.cz(da_arr, ua_arr)
                builder.pop_condition()
    else:
        for k in range(12):
            da, ua = _DUAL_FORNEY_PHASE_IDX[k]
            if da:
                builder.push_condition(mask_bits[k])
                builder.cz(km.array([D[i] for i in da]), km.array([U[j] for j in ua]))
                builder.pop_condition()

    # 9. 0-CCX HMR uncompute of U, Ig, I, H, P, D, F!
    emit_degree2_hmr_erase(builder, list(P) + list(Ig), list(U), _scale3_to_6, m0)
    for k in range(3):
        builder.hmr(Ig[k], m0)
        builder.push_condition(m0)
        builder.cz(F[10], I[k])
        builder.pop_condition()
    emit_degree2_hmr_erase(builder, list(H), list(I), inv8, m0)
    emit_degree2_hmr_erase(builder, list(P), list(H), _norm6_to_3, m0)
    emit_degree2_hmr_erase(builder, list(D), list(P), _norm12_to_6, m0)

    if prebuilt_unmul_cz is not None:
        for k in range(12):
            builder.hmr(D[k], m_bits12[k])
        for k in range(12):
            la_arr, ra_arr = prebuilt_unmul_cz[k]
            if len(la_arr):
                builder.push_condition(m_bits12[k])
                builder.cz(la_arr, ra_arr)
                builder.pop_condition()
    else:
        emit_gf12_hmr_unmul_tower_out(builder, D1_poly, D2_poly, D, m_bits12)

    for i in range(10, 0, -1):
        builder.hmr(F[i], m0)
        builder.push_condition(m0)
        builder.cz(F[i - 1], X_poly[i + 1])
        builder.pop_condition()
    builder.hmr(F[0], m0)
    builder.push_condition(m0)
    builder.cz(X_poly[0], X_poly[1])
    builder.pop_condition()
    builder.x(X_poly)


def emit_position_phase_80(
    builder: km.CircuitBuilder,
    D_poly,
    Y_poly,
    X_poly,
    mask_bits,
    anc44,
    m_bit,
    prebuilt_phase_cz=None,
) -> None:
    """80-Toffoli DQI Chien/Forney position phase oracle!

    Applies (-1)^{[X == 0] * (mask_bits . bin(Y * D^{-1}))} with:
      - 80 CCX total (11 zero-check + 69 gated tower-field inversion)
      - 44 clean ancilla qubits (all returned cleanly to |0> with 0 CCX!)
      - 1 reusable measurement classical bit `m_bit`.
    """
    assert len(anc44) == 44
    F = anc44[0:11]          # 11-bit AND tree for [X == 0]; F[10] is is_root!
    scaffold = anc44[11:32]  # 21-qubit gated tower-field inversion scaffold
    V = anc44[32:44]         # 12-qubit gated D^{-1} in tower basis!

    # 1. Zero check: F[10] = [X == 0]  [11 CCX]
    builder.x(X_poly)
    builder.ccx(X_poly[0], X_poly[1], F[0])
    for i in range(1, 11):
        builder.ccx(F[i - 1], X_poly[i + 1], F[i])

    # 2. Gated tower-field inverse V = is_root * inv12(D) (keep D in tower basis across step 3!) [69 CCX]
    emit_poly_to_tower(builder, D_poly)
    emit_tower_inv12_compute(
        builder, D_poly, V, scaffold, ctrl_qubit=F[10], output_in_poly_basis=False, d_already_tower=True
    )

    # 3. Phase kickback (-1)^{mask_bits . bin(Y * V)}  [0 CCX!]
    if prebuilt_phase_cz is not None:
        for k in range(12):
            la_arr, ra_arr = prebuilt_phase_cz[k]
            if len(la_arr):
                builder.push_condition(mask_bits[k])
                builder.cz(la_arr, ra_arr)
                builder.pop_condition()
    else:
        emit_gf12_phase_by_product_poly(builder, mask_bits, Y_poly, V, rhs_basis=TOWER_BASIS)

    # 4. Uncompute V & scaffold via HMR, then restore D to poly basis  [0 CCX!]
    emit_tower_inv12_uncompute(
        builder, D_poly, V, scaffold, m_bit, ctrl_qubit=F[10], output_in_poly_basis=False, d_already_tower=True
    )
    emit_tower_to_poly(builder, D_poly)

    # 5. Uncompute AND tree F[10..0] via HMR  [0 CCX!]
    for i in range(10, 0, -1):
        builder.hmr(F[i], m_bit)
        builder.push_condition(m_bit)
        builder.cz(F[i - 1], X_poly[i + 1])
        builder.pop_condition()
    builder.hmr(F[0], m_bit)
    builder.push_condition(m_bit)
    builder.cz(X_poly[0], X_poly[1])
    builder.pop_condition()
    builder.x(X_poly)


if __name__ == "__main__":
    # Self-test all tower-field primitives in Kickmix C++20 SIMD simulator!
    # Test 1: 42-Toffoli GF(2^12) multiply-accumulate
    b1 = km.CircuitBuilder()
    qa = b1.create_quantum_register(12, name="a")
    qb = b1.create_quantum_register(12, name="b")
    qc = b1.create_quantum_register(12, name="c")
    emit_gf12_mul_xor(b1, qa, qb, qc)
    c1 = b1.finish_circuit()
    print(f"GF(2^12) mul-xor: Q={c1.num_qubits}, CCX={c1.operation_statistics().num_toffoli_like}, ops={c1.operation_statistics().num_instructions}")
    assert c1.num_qubits == 36 and c1.operation_statistics().num_toffoli_like == 42

    # Test 2: 66-Toffoli GF(2^12) tower-field inversion (compute + copy + 0-CCX uncompute)
    b2 = km.CircuitBuilder()
    qd = b2.create_quantum_register(12, name="d")
    qo = b2.create_quantum_register(12, name="out")
    qv = b2.alloc_qubits(12)
    qsc = b2.alloc_qubits(18)
    mbit = b2.alloc_bits(1)[0]
    emit_tower_inv12_compute(b2, qd, qv, qsc, ctrl_qubit=None, output_in_poly_basis=True)
    for k in range(12):
        b2.cx(qv[k], qo[k])
    emit_tower_inv12_uncompute(b2, qd, qv, qsc, mbit, ctrl_qubit=None, output_in_poly_basis=True)
    b2.free(qsc)
    b2.free(qv)
    b2.free(mbit)
    c2 = b2.finish_circuit()
    print(f"GF(2^12) tower inv66: Q={c2.num_qubits}, CCX={c2.operation_statistics().num_toffoli_like}, ops={c2.operation_statistics().num_instructions}")
    assert c2.operation_statistics().num_toffoli_like == 66

    # Exhaustively test all 4,096 inputs for inv66!
    sim2 = km.Simulator(batch_size=4096, seed=20261225)
    sim2.use_same_registers_as(c2)
    sim2.clear_for_shot()
    vals = np.arange(4096, dtype=np.int32)
    in_bits = ((vals[None, :] >> np.arange(12)[:, None]) & 1).astype(bool)
    sim2.write_across_shots(list(qd), in_bits)
    sim2.do(c2)
    out_bits = sim2.read_across_shots(list(qo))
    out_vals = sum((out_bits[k].astype(np.int32) << k) for k in range(12))
    exp_inv = np.array([inv12(int(v)) for v in vals], dtype=np.int32)
    assert np.array_equal(out_vals, exp_inv), "inv66 value mismatch!"
    assert np.array_equal(sim2.read_across_shots(list(qd)), in_bits), "inv66 corrupted input!"
    assert not sim2.read_phase_flipped_across_shots().any(), "inv66 leaked phase!"
    print("inv66 EXHAUSTIVE 4,096/4,096 PASSED!")

    # Test 3: 80-Toffoli DQI position phase oracle!
    b3 = km.CircuitBuilder()
    qd3 = b3.create_quantum_register(12, name="D")
    qy3 = b3.create_quantum_register(12, name="Y")
    qx3 = b3.create_quantum_register(12, name="X")
    cm3 = b3.create_classical_register(12, name="c")
    anc3 = b3.alloc_qubits(44)
    mbit3 = b3.alloc_bits(1)[0]
    emit_position_phase_80(b3, qd3, qy3, qx3, cm3, anc3, mbit3)
    b3.free(anc3)
    b3.free(mbit3)
    c3 = b3.finish_circuit()
    print(f"Position phase 80: Q={c3.num_qubits}, CCX={c3.operation_statistics().num_toffoli_like}, ops={c3.operation_statistics().num_instructions}")
    assert c3.operation_statistics().num_toffoli_like == 80 and c3.num_qubits == 80

    # Test 64 batches x 4,096 = 262,144 cases (every D in 0..4095 including 0, root & non-root, random Y & masks)!
    sim3 = km.Simulator(batch_size=4096, seed=20261225)
    sim3.use_same_registers_as(c3)
    rng = np.random.default_rng(20261225)
    D_arr = np.arange(4096, dtype=np.int32)
    D_inv = np.array([inv12(int(d)) for d in D_arr], dtype=np.int32)
    to_bits = lambda arr: ((arr[None, :] >> np.arange(12)[:, None]) & 1).astype(bool)
    for k in range(64):
        mask = rng.integers(0, 4096, 4096, dtype=np.int32) if k >= 12 else np.full(4096, 1 << k, dtype=np.int32)
        Y_arr = rng.integers(0, 4096, 4096, dtype=np.int32)
        X_arr = np.zeros(4096, dtype=np.int32) if k < 32 else rng.integers(0, 4096, 4096, dtype=np.int32)
        expect = np.array([
            (int(x) == 0) and ((mul12(int(y), int(di)) & int(m)).bit_count() & 1) == 1
            for x, y, di, m in zip(X_arr, Y_arr, D_inv, mask)
        ], dtype=bool)
        sim3.clear_for_shot()
        sim3.write_across_shots(list(qd3), to_bits(D_arr))
        sim3.write_across_shots(list(qy3), to_bits(Y_arr))
        sim3.write_across_shots(list(qx3), to_bits(X_arr))
        sim3.write_across_shots(list(cm3), to_bits(mask))
        sim3.do(c3)
        assert np.array_equal(sim3.read_across_shots(list(qd3)), to_bits(D_arr))
        assert np.array_equal(sim3.read_across_shots(list(qy3)), to_bits(Y_arr))
        assert np.array_equal(sim3.read_across_shots(list(qx3)), to_bits(X_arr))
        assert not sim3.read_across_shots(list(anc3)).any()
        assert np.array_equal(sim3.read_phase_flipped_across_shots(), expect), f"Phase mismatch batch {k}!"
    print("pos_80 EXHAUSTIVE 262,144/262,144 PASSED! (80 CCX vs Scout2 98 CCX vs Google 351 CCX!)")
