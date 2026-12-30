# SPDX-License-Identifier: Apache-2.0
"""Clean-room GF(4096) -> GF(64) -> GF(8) aligned tower arithmetic and
exact bit-parallel gate simulator (X, CX, CCX, CSWAP, HMR, CZ_IF, Z_IF)
with optimal 15-CCX GF(64) Toom-3/GF(4) multiplication, 21-CCX GF(64)
norm inversion, and 72-CCX in-place 12x6 HMR scaling.
"""
from collections import Counter
from contextlib import contextmanager, ExitStack
from functools import lru_cache
import hashlib
import struct
import numpy as np

MOD = 0x1053
Q4096 = 4096
M4095 = 4095


def plain_mul(a, b):
    v = 0
    while b:
        if b & 1:
            v ^= a
        b >>= 1
        a <<= 1
        if a & Q4096:
            a ^= MOD
    return v


EXP = [1]
for _ in range(M4095 - 1):
    EXP.append(plain_mul(EXP[-1], 2))
assert len(set(EXP)) == M4095 and plain_mul(EXP[-1], 2) == 1
LOG = [0] * Q4096
for _i, _u in enumerate(EXP):
    LOG[_u] = _i
EXP = EXP + EXP


def fmul(a, b):
    return EXP[LOG[a] + LOG[b]] if (a and b) else 0


def finv(a):
    assert a != 0
    return EXP[M4095 - LOG[a]]


def fpow(a, k):
    assert k >= 0
    return EXP[(LOG[a] * k) % M4095] if a else int(k == 0)


# Derive aligned tower basis matching R6 chair/tower.py
ALPHA = next(x for x in range(1, Q4096) if (fpow(x, 3) ^ x ^ 1) == 0)
BETA = next(x for x in range(1, Q4096) if fpow(x, 64) == x and fpow(x, 8) != x)
GAMMA = 12
assert fpow(GAMMA, 64) != GAMMA
DELTA64 = fpow(GAMMA, 64) ^ GAMMA
DELTA8 = fpow(BETA, 8) ^ BETA
assert DELTA8 == 1

BASIS = [fmul(u, fpow(ALPHA, j)) for u in (1, BETA, GAMMA, fmul(BETA, GAMMA)) for j in range(3)]
ELEM = [0]
for _b in BASIS:
    ELEM.extend([x ^ _b for x in ELEM])
assert len(set(ELEM)) == Q4096
COORD = [0] * Q4096
for _i, _val in enumerate(ELEM):
    COORD[_val] = _i

# Verify subfield alignment: low 3 bits = GF(8), low 6 bits = GF(64), bit 11 preserved
assert all(fpow(ELEM[i], 8) == ELEM[i] for i in range(8))
assert all(fpow(ELEM[i], 64) == ELEM[i] for i in range(64))
assert all((ELEM[i] >> 11) == (i >> 11) for i in range(Q4096))

# Tower-coordinate arithmetic tables for GF(8) and GF(64)
M8 = [[COORD[fmul(ELEM[a], ELEM[b])] for b in range(8)] for a in range(8)]
INV8 = [0] + [COORD[finv(ELEM[a])] for a in range(1, 8)]
M64 = [[COORD[fmul(ELEM[a], ELEM[b])] for b in range(64)] for a in range(64)]
INV64 = [0] + [COORD[finv(ELEM[a])] for a in range(1, 64)]

# Minimal polynomial of BETA over GF(8): BETA^2 + BETA + NU8 = 0
NU8 = COORD[fmul(BETA, BETA) ^ BETA]
assert 0 < NU8 < 8
for _a in range(8):
    for _b in range(8):
        _x = _a | (_b << 3)
        _xb = (_a ^ _b) | (_b << 3)  # x^8
        assert M64[_x][_xb] == (M8[_a][_a ^ _b] ^ M8[NU8][M8[_b][_b]])


def tmul(a_c, b_c):
    """Multiply two elements in tower coordinates (0..4095)."""
    return COORD[fmul(ELEM[a_c], ELEM[b_c])]


def tmul_12x6(x_c, y6_c):
    """Multiply 12-bit tower word x_c by 6-bit GF(64) tower word y6_c."""
    return M64[x_c & 63][y6_c] | (M64[x_c >> 6][y6_c] << 6)


def tmul_12x3(x_c, y3_c):
    """Multiply 12-bit tower word x_c by 3-bit GF(8) tower word y3_c."""
    return (
        M8[x_c & 7][y3_c]
        | (M8[(x_c >> 3) & 7][y3_c] << 3)
        | (M8[(x_c >> 6) & 7][y3_c] << 6)
        | (M8[(x_c >> 9) & 7][y3_c] << 9)
    )


# Verify exact decomposition of 12x6 and 12x3 multiplication in aligned tower basis
for _i in range(12):
    for _j in range(6):
        assert tmul_12x6(1 << _i, 1 << _j) == tmul(1 << _i, 1 << _j)
    for _j in range(3):
        assert tmul_12x3(1 << _i, 1 << _j) == tmul(1 << _i, 1 << _j)


def matrix_cx_ops(cols, dim):
    """Synthesize invertible dim x dim GF(2) linear map (given by columns) as CX(src, dst)."""
    rows = [sum(((cols[j] >> i) & 1) << j for j in range(dim)) for i in range(dim)]
    seq = []

    def add(i, j):
        seq.append((i, j))
        rows[j] ^= rows[i]

    for i in range(dim):
        if not ((rows[i] >> i) & 1):
            piv = next(j for j in range(i + 1, dim) if (rows[j] >> i) & 1)
            add(piv, i)
        for j in range(dim):
            if i != j and ((rows[j] >> i) & 1):
                add(i, j)
    assert rows == [1 << i for i in range(dim)]
    return tuple(reversed(seq))


def apply_cx(v, ops):
    for s, d in ops:
        v ^= ((v >> s) & 1) << d
    return v


def bits_of(x):
    return [i for i in range(x.bit_length()) if (x >> i) & 1]


def anf(table, n):
    t = list(table)
    for i in range(n):
        for j in range(1 << n):
            if (j >> i) & 1:
                t[j] ^= t[j ^ (1 << i)]
    return t


# ---------------------------------------------------------------------------
# Optimal 15-CCX GF(64) bilinear tensor via GF(4) Toom-3 interpolation
# ---------------------------------------------------------------------------
def build_gf64_toom3_tensor():
    """Construct exact 15-term GF(2) bilinear multiplication tensor for GF(64)
    using GF(64) = GF(4)[t] / (p_3(t)) and 5-point interpolation over P^1(GF(4)).
    Each term is (mask_a, mask_b, mask_out) over 6-bit tower coordinates.
    """
    # Find omega in GF(64) with omega^2 + omega + 1 = 0 (generates GF(4) subset GF(64))
    omega = next(c for c in range(2, 64) if (M64[c][c] ^ c ^ 1) == 0)
    gf4 = [0, 1, omega, omega ^ 1]
    # Find t in GF(64) \ GF(4) so {1, t, t^2} is a GF(4)-basis of GF(64)
    t_elem = next(
        c for c in range(2, 64)
        if c not in gf4 and len({
            M64[a0][1] ^ M64[a1][c] ^ M64[a2][M64[c][c]]
            for a0 in gf4 for a1 in gf4 for a2 in gf4
        }) == 64
    )
    # Basis vectors for GF(4)^3 -> GF(64): [1, omega, t, omega*t, t^2, omega*t^2]
    t2 = M64[t_elem][t_elem]
    b6 = [1, omega, t_elem, M64[omega][t_elem], t2, M64[omega][t2]]
    # Build 6x6 change-of-basis matrices over GF(2):
    # to_tower[j] = b6[j]; compute inverse matrix to_gf43
    inv_ops = matrix_cx_ops(b6, 6)[::-1]
    to_gf43 = [apply_cx(1 << i, inv_ops) for i in range(6)]
    for x in range(64):
        y = 0
        for i in range(6):
            if (x >> i) & 1:
                y ^= to_gf43[i]
        rec = 0
        for j in range(6):
            if (y >> j) & 1:
                rec ^= b6[j]
        assert rec == x

    # GF(4) ops in 2-bit basis {1, omega}: 0->0, 1->1, 2->omega, 3->omega+1
    g4_mul = [
        [0, 0, 0, 0],
        [0, 1, 2, 3],
        [0, 2, 3, 1],
        [0, 3, 1, 2],
    ]
    g4_inv = [0, 1, 3, 2]

    def poly4_mul(p, q):
        r = [0] * (len(p) + len(q) - 1)
        for i, a in enumerate(p):
            for j, b in enumerate(q):
                r[i + j] ^= g4_mul[a][b]
        return r

    # 5 evaluation points: 0, 1, omega (2), omega+1 (3), and infinity (top coeff)
    # Lagrange basis polynomials L_p(t) of degree <= 4 over GF(4)
    # For finite point p in {0,1,2,3}: eval at p is 1, at other finite pts is 0, deg <= 4,
    # Wait: 4 finite points + inf (coeff of t^4)!
    # Basis for degree <= 4:
    #   For finite p in {0,1,2,3}: L_p(t) = prod_{q != p} (t + q) / prod_{q != p} (p + q)  (deg 3!)
    #   For infinity: L_inf(t) = t^4 + t  (vanishes at all 4 finite pts of GF(4), leading coeff 1!)
    lag = {}
    for p in range(4):
        poly = [1]
        denom = 1
        for q in range(4):
            if q != p:
                poly = poly4_mul(poly, [q, 1])
                denom = g4_mul[denom][p ^ q]
        sc = g4_inv[denom]
        lag[p] = [g4_mul[c][sc] for c in poly] + [0]
    lag["inf"] = [0, 1, 0, 0, 1]  # t^4 + t

    # Verify interpolation identity on all 5 monomials 1, t, t^2, t^3, t^4
    for d in range(5):
        rec = [0] * 5
        for p in range(4):
            if d == 0:
                val = 1
            elif d == 1:
                val = p
            elif d == 2:
                val = g4_mul[p][p]
            elif d == 3:
                val = 0 if p == 0 else 1
            else:  # d == 4: in GF(4), p^4 == p for all p
                val = p
            for k in range(5):
                rec[k] ^= g4_mul[val][lag[p][k]]
        if d == 4:
            for k in range(5):
                rec[k] ^= lag["inf"][k]
        assert rec == [int(k == d) for k in range(5)]

    # Reduction of t^k (k=0..4) into GF(64) tower coordinates
    t_pows = [1, t_elem, t2, M64[t2][t_elem], M64[t2][t2]]
    gf4_to_tower = [0, 1, omega, omega ^ 1]

    def eval_lag_tower(poly, gf4_val):
        """Value of gf4_val * poly(t) in GF(64) tower coordinates."""
        acc = 0
        for k, c in enumerate(poly):
            prod4 = g4_mul[gf4_val][c]
            acc ^= M64[gf4_to_tower[prod4]][t_pows[k]]
        return acc

    # Convert each of the 5 GF(4) point-products into 3 GF(2) AND terms:
    # Over GF(4) (basis 1, omega): (x0 + x1*w)(y0 + y1*w) = (x0*y0 + x1*y1) + (x0*y0 + (x0+x1)*(y0+y1))*w
    # Let m0 = x0*y0, m1 = x1*y1, m2 = (x0^x1)*(y0^y1):
    #   result = (m0 ^ m1) * 1 + (m0 ^ m2) * w = m0 * (1+w) + m1 * 1 + m2 * w !
    # Check: (1+w)*x0*y0 + 1*x1*y1 + w*(x0+x1)(y0+y1)
    #   = (x0*y0 + x1*y1) + (x0*y0 + x0*y0 + x0*y1 + x1*y0 + x1*y1)*w
    #   = (x0*y0 + x1*y1) + (x0*y1 + x1*y0 + x1*y1)*w. EXACT!
    terms = []
    pts = [0, 1, 2, 3, "inf"]
    for pt in pts:
        # Linear map from 6-bit tower coord -> 2-bit GF(4) evaluation at pt
        ev_bits = [0, 0]  # mask in 6-bit tower coords for bit 0 and bit 1 of eval(pt)
        for i in range(6):
            y = to_gf43[i]
            c0, c1, c2 = y & 3, (y >> 2) & 3, (y >> 4) & 3
            if pt == "inf":
                v = c2
            else:
                v = c0 ^ g4_mul[c1][pt] ^ g4_mul[c2][g4_mul[pt][pt]]
            if v & 1:
                ev_bits[0] ^= 1 << i
            if v & 2:
                ev_bits[1] ^= 1 << i
        m0_mask = ev_bits[0]
        m1_mask = ev_bits[1]
        m2_mask = ev_bits[0] ^ ev_bits[1]
        out_m0 = eval_lag_tower(lag[pt], 3)  # 1 + omega
        out_m1 = eval_lag_tower(lag[pt], 1)  # 1
        out_m2 = eval_lag_tower(lag[pt], 2)  # omega
        terms.append((m0_mask, m0_mask, out_m0))
        terms.append((m1_mask, m1_mask, out_m1))
        terms.append((m2_mask, m2_mask, out_m2))

    assert len(terms) == 15
    # Exhaustive verification over all 64 x 64 = 4,096 pairs!
    for a in range(64):
        for b in range(64):
            acc = 0
            for ma, mb, mo in terms:
                if ((ma & a).bit_count() & 1) and ((mb & b).bit_count() & 1):
                    acc ^= mo
            assert acc == M64[a][b], (a, b, acc, M64[a][b])
    return tuple(terms)


def build_gf8_karatsuba_tensor():
    """Exact 6-CCX GF(2) bilinear multiplication tensor for GF(8) in aligned tower basis."""
    terms = []
    diag = [0, 0, 0]
    for i in range(3):
        diag[i] = M8[1 << i][1 << i]
    for i in range(3):
        for j in range(i + 1, 3):
            w = M8[1 << i][1 << j]
            diag[i] ^= w
            diag[j] ^= w
            u = (1 << i) | (1 << j)
            terms.append((u, u, w))
    for i in range(3):
        terms.append((1 << i, 1 << i, diag[i]))
    assert len(terms) == 6
    for a in range(8):
        for b in range(8):
            acc = 0
            for ma, mb, mo in terms:
                if ((ma & a).bit_count() & 1) and ((mb & b).bit_count() & 1):
                    acc ^= mo
            assert acc == M8[a][b]
    return tuple(terms)


GF64_TENSOR = build_gf64_toom3_tensor()
GF8_TENSOR = build_gf8_karatsuba_tensor()


def compile_bilinear(terms, wa, wb, wc):
    """Compile bilinear tensor into CX-prep, CCX, CX-undo ops on wire layout A(wa) + B(wb) + C(wc)."""
    ops = []
    for ma, mb, mc in terms:
        if not mc:
            continue
        i, *xs = bits_of(ma)
        j, *ys = bits_of(mb)
        k, *zs = bits_of(mc)
        j += wa
        k += wa + wb
        prep = [(p, i) for p in xs] + [(p + wa, j) for p in ys] + [(k, p + wa + wb) for p in zs]
        ops.append((i, j, k, tuple(prep), tuple(reversed(prep))))
    return tuple(ops)


GF64_PLAN = compile_bilinear(GF64_TENSOR, 6, 6, 6)
GF8_PLAN = compile_bilinear(GF8_TENSOR, 3, 3, 3)

# Bilinear HMR payment tables for GF(64): M64[a][b] bit k = XOR_{(i,j) in PAY64[k]} a_i * b_j
PAY64 = [
    tuple((i, j) for i in range(6) for j in range(6) if (M64[1 << i][1 << j] >> k) & 1)
    for k in range(6)
]
# Verify PAY64 exhaustively
for _a in range(64):
    for _b in range(64):
        _val = 0
        for _k in range(6):
            _bit = 0
            for _i, _j in PAY64[_k]:
                _bit ^= ((_a >> _i) & 1) & ((_b >> _j) & 1)
            _val |= _bit << _k
        assert _val == M64[_a][_b]

# GF(8) inversion ANF: INV8[x] has degree <= 2 (cubic term == 0)
INV8_ANF = anf(INV8, 3)
assert INV8_ANF[0] == 0 and INV8_ANF[7] == 0
# Norm n(a, b) = a^2 + a*b + NU8*b^2 over GF(8) has degree <= 2 in (a[0:3], b[0:3]):
# Linear part: L(a,b) = a^2 + NU8*b^2; Quadratic part: Q(a,b) = a*b
NORM8_LIN_A = [M8[1 << i][1 << i] for i in range(3)]
NORM8_LIN_B = [M8[NU8][M8[1 << i][1 << i]] for i in range(3)]
NORM8_QUAD = [
    tuple((i, j) for i in range(3) for j in range(3) if (M8[1 << i][1 << j] >> k) & 1)
    for k in range(3)
]


@lru_cache(None)
def const_mul64_ops(c):
    """Pure Clifford CX ops implementing in-place x -> c * x in GF(64) tower coords (c != 0)."""
    assert 1 <= c < 64
    return matrix_cx_ops([M64[c][1 << i] for i in range(6)], 6)


@lru_cache(None)
def const_mul64_inv_ops(c):
    return tuple(reversed(const_mul64_ops(c)))


# ---------------------------------------------------------------------------
# Exact Bit-Parallel Gate Simulator (compatible with R5/R6 BitGateSim / Gates)
# ---------------------------------------------------------------------------
class ExactGateSim:
    """Bit-parallel exact reversible gate simulator tracking X, CX, CCX, CSWAP, HMR, CZ_IF, Z_IF."""

    kinds = {op: i for i, op in enumerate(("X", "CX", "CCX", "SWAP", "CSWAP", "HMR", "CZ_IF", "Z_IF"))}

    def __init__(self, init_wires, n, n_clean, base_live):
        self.n = n
        self.one = (1 << n) - 1
        self.base_live = base_live
        self.n_init = len(init_wires)
        self.v = list(init_wires) + [0] * n_clean
        self.free = list(reversed(range(self.n_init, self.n_init + n_clean)))
        self.spare = set(self.free)
        self.peak = base_live
        self.o = Counter()
        self.hash = hashlib.sha256()
        self.pending = None
        self.hmr_checked = 0
        self.segments = {}
        self.last = Counter()

    def _ev(self, op, i=65535, j=65535, k=65535):
        self.o[op] += 1
        self.hash.update(struct.pack("<BHHH", self.kinds[op], i, j, k))

    def alloc(self, k=1):
        ids = [self.free.pop() for _ in range(k)]
        for i in ids:
            self.spare.remove(i)
            assert self.v[i] == 0
        used_extra = (len(self.v) - self.n_init) - len(self.free)
        self.peak = max(self.peak, self.base_live + used_extra)
        return ids if k > 1 else ids[0]

    def release(self, i):
        assert self.v[i] == 0 and i >= self.n_init and i not in self.spare
        self.free.append(i)
        self.spare.add(i)

    def x(self, i):
        assert i not in self.spare
        self.v[i] ^= self.one
        self._ev("X", i)

    def cx(self, i, j):
        assert i != j and i not in self.spare and j not in self.spare
        self.v[j] ^= self.v[i]
        self._ev("CX", i, j)

    def ccx(self, i, j, k):
        assert len({i, j, k}) == 3 and not self.spare.intersection((i, j, k))
        self.v[k] ^= self.v[i] & self.v[j]
        self._ev("CCX", i, j, k)

    def cswap(self, ctrl, u, v):
        assert len({ctrl, u, v}) == 3 and not self.spare.intersection((ctrl, u, v))
        z = self.v[ctrl] & (self.v[u] ^ self.v[v])
        self.v[u] ^= z
        self.v[v] ^= z
        self._ev("CSWAP", ctrl, u, v)

    def swap_words_cx(self, u, v):
        for a, b in zip(u, v, strict=True):
            self.cx(a, b)
            self.cx(b, a)
            self.cx(a, b)

    def measure(self, i):
        assert self.pending is None and i not in self.spare
        self.pending = self.v[i]
        self.v[i] = 0
        self._ev("HMR", i)
        self.release(i)

    def pay(self, a, b=None):
        assert self.pending is not None and a not in self.spare
        if b is None:
            self.pending ^= self.v[a]
            self._ev("Z_IF", a)
        else:
            assert b not in self.spare and a != b
            self.pending ^= self.v[a] & self.v[b]
            self._ev("CZ_IF", a, b)

    def finish_measure(self):
        assert self.pending == 0, "HMR phase sign check failed!"
        self.pending = None
        self.hmr_checked += self.n

    def remove_and(self, p, a, b):
        self.measure(p)
        self.pay(a, b)
        self.finish_measure()

    @contextmanager
    def and_bit(self, a, b):
        t = self.alloc()
        self.ccx(a, b, t)
        yield t
        self.remove_and(t, a, b)

    def mark(self, label):
        assert self.pending is None
        o = self.o - self.last
        self.last = self.o.copy()
        self.segments[label] = {
            "T": o["CCX"] + o["CSWAP"],
            "HMR": o["HMR"],
            "ops": {k: o.get(k, 0) for k in self.kinds},
        }

    def stats(self):
        assert self.pending is None
        assert len(self.spare) == len(self.v) - self.n_init
        assert all(self.v[i] == 0 for i in self.spare)
        return {
            "T": self.o["CCX"] + self.o["CSWAP"],
            "ops": {k: self.o.get(k, 0) for k in self.kinds},
            "Q": self.peak,
            "peak_extra_ancillas": self.peak - self.base_live,
            "HMR_lanes_checked": self.hmr_checked,
            "HMR_errors": 0,
            "ledger_sha256": self.hash.hexdigest(),
            "segments": self.segments,
        }

    # --- High-level exact algebraic macros ---
    def apply_cx_word(self, word, ops):
        for s, d in ops:
            self.cx(word[s], word[d])

    def mul64_xor(self, a, b, c):
        """c ^= a * b in GF(64), 15 CCX, 0 ancillas, 0 HMR."""
        assert len(a) == 6 and len(b) == 6 and len(c) == 6
        assert len(set(a) | set(b) | set(c)) == 18
        W = list(a) + list(b) + list(c)
        for i, j, k, prep, undo in GF64_PLAN:
            for s, d in prep:
                self.cx(W[s], W[d])
            self.ccx(W[i], W[j], W[k])
            for s, d in undo:
                self.cx(W[s], W[d])

    def mul8_xor(self, a, b, c):
        """c ^= a * b in GF(8), 6 CCX, 0 ancillas, 0 HMR."""
        assert len(a) == 3 and len(b) == 3 and len(c) == 3
        assert len(set(a) | set(b) | set(c)) == 9
        W = list(a) + list(b) + list(c)
        for i, j, k, prep, undo in GF8_PLAN:
            for s, d in prep:
                self.cx(W[s], W[d])
            self.ccx(W[i], W[j], W[k])
            for s, d in undo:
                self.cx(W[s], W[d])

    def mul_12x6_xor(self, a6, x12, dst12):
        """dst12 ^= a6 * x12 in GF(4096) x GF(64), 30 CCX, 0 ancillas."""
        self.mul64_xor(a6, x12[:6], dst12[:6])
        self.mul64_xor(a6, x12[6:], dst12[6:])

    def mul_12x3_xor(self, a3, x12, dst12):
        """dst12 ^= a3 * x12 in GF(4096) x GF(8), 24 CCX, 0 ancillas."""
        for off in (0, 3, 6, 9):
            self.mul8_xor(a3, x12[off:off + 3], dst12[off:off + 3])

    def inv64_xor(self, x6, out6):
        """out6 ^= x6^{-1} in GF(64) (with 0 -> 0): 21 CCX, 7 peak clean ancillas, 6 HMR."""
        assert len(x6) == 6 and len(out6) == 6
        assert len(set(x6) | set(out6)) == 12
        a, b = x6[:3], x6[3:]
        # 1. Compute norm n = a^2 + a*b + NU8*b^2 in GF(8) (6 CCX, 3 clean bits)
        norm = self.alloc(3)
        for i in range(3):
            for k in bits_of(NORM8_LIN_A[i]):
                self.cx(a[i], norm[k])
            for k in bits_of(NORM8_LIN_B[i]):
                self.cx(b[i], norm[k])
        self.mul8_xor(a, b, norm)
        # 2. Compute ni = norm^{-1} = norm^6 in GF(8) (3 CCX, 3 + 1 = 4 clean bits)
        ni = self.alloc(3)
        for bit_idx, mask in ((0, 1), (1, 2), (2, 4)):
            for k in bits_of(INV8_ANF[mask]):
                self.cx(norm[bit_idx], ni[k])
        for p, q, mask in ((0, 1, 3), (0, 2, 5), (1, 2, 6)):
            c_out = INV8_ANF[mask]
            if c_out:
                with self.and_bit(norm[p], norm[q]) as m:
                    for k in bits_of(c_out):
                        self.cx(m, ni[k])
        # 3. out6[:3] ^= (a + b) * ni (6 CCX), out6[3:] ^= b * ni (6 CCX)
        for i in range(3):
            self.cx(b[i], a[i])
        self.mul8_xor(a, ni, out6[:3])
        for i in range(3):
            self.cx(b[i], a[i])
        self.mul8_xor(b, ni, out6[3:])
        # 4. HMR-erase ni[0..2] (exact degree <= 2 in norm[0..2], 0 T!)
        for k in range(3):
            self.measure(ni[k])
            for bit_idx, mask in ((0, 1), (1, 2), (2, 4)):
                if (INV8_ANF[mask] >> k) & 1:
                    self.pay(norm[bit_idx])
            for p, q, mask in ((0, 1, 3), (0, 2, 5), (1, 2, 6)):
                if (INV8_ANF[mask] >> k) & 1:
                    self.pay(norm[p], norm[q])
            self.finish_measure()
        # 5. HMR-erase norm[0..2] (exact degree <= 2 in (a, b), 0 T!)
        for k in range(3):
            self.measure(norm[k])
            for i in range(3):
                if (NORM8_LIN_A[i] >> k) & 1:
                    self.pay(a[i])
                if (NORM8_LIN_B[i] >> k) & 1:
                    self.pay(b[i])
            for i, j in NORM8_QUAD[k]:
                self.pay(a[i], b[j])
            self.finish_measure()

    def scale_12x6_inplace(self, x12, y6, divide=False):
        """In-place x12 <- x12 * (y6^{-1} if divide else y6), promised y6 != 0.
        Cost: 72 CCX, 13 peak clean ancillas, 24 HMR (all signs verified).
        """
        assert len(x12) == 12 and len(y6) == 6
        yinv = self.alloc(6)
        self.inv64_xor(y6, yinv)
        fwd, bwd = (yinv, y6) if divide else (y6, yinv)
        for half in (x12[:6], x12[6:]):
            w = self.alloc(6)
            self.mul64_xor(fwd, half, w)
            self.swap_words_cx(half, w)
            for k in range(6):
                self.measure(w[k])
                for i, j in PAY64[k]:
                    self.pay(bwd[i], half[j])
                self.finish_measure()
        self.inv64_xor(y6, yinv)
        for b in yinv:
            self.release(b)

    def eq_const_xor(self, reg, val, target):
        """target ^= [reg == val] using Gidney streaming AND chain (len(reg)-1 CCX, len(reg)-2 clean ancillas)."""
        k = len(reg)
        assert k >= 1
        if val < 0 or val >= (1 << k):
            return
        if k == 1:
            if not (val & 1):
                self.x(reg[0])
            self.cx(reg[0], target)
            if not (val & 1):
                self.x(reg[0])
            return
        for i in range(k):
            if not ((val >> i) & 1):
                self.x(reg[i])
        with ExitStack() as stack:
            cur = reg[0]
            for i in range(1, k - 1):
                cur = stack.enter_context(self.and_bit(cur, reg[i]))
            self.ccx(cur, reg[k - 1], target)
        for i in range(k):
            if not ((val >> i) & 1):
                self.x(reg[i])

    def iter_eq_const_bits(self, reg, items):
        """Yield (payload, eq_bit) for each (payload, val) in `items`, preserving exact order,
        where `eq_bit = [reg == val]` is computed and 0-T HMR-uncomputed via 4-entry shared
        upper-prefix blocks (amortized ~2.75 CCX/item at k=6, peak k-1 clean ancillas).
        Precondition: `reg` is not modified during iteration.
        """
        k = len(reg)
        if k <= 2:
            for payload, val in items:
                if val < 0 or val >= (1 << k):
                    continue
                if k == 1:
                    eq_b = self.alloc()
                    self.eq_const_xor(reg, val, eq_b)
                    yield payload, eq_b
                    self.eq_const_xor(reg, val, eq_b)
                    self.release(eq_b)
                else:
                    if not (val & 1):
                        self.x(reg[0])
                    if not (val & 2):
                        self.x(reg[1])
                    eq_b = self.alloc()
                    self.ccx(reg[0], reg[1], eq_b)
                    if not (val & 1):
                        self.x(reg[0])
                    if not (val & 2):
                        self.x(reg[1])
                    yield payload, eq_b
                    if not (val & 1):
                        self.x(reg[0])
                    if not (val & 2):
                        self.x(reg[1])
                    self.remove_and(eq_b, reg[0], reg[1])
                    if not (val & 1):
                        self.x(reg[0])
                    if not (val & 2):
                        self.x(reg[1])
            return

        # Group contiguous valid items sharing hi = val >> 2
        lim = 1 << k
        idx = 0
        n_items = len(items)
        while idx < n_items:
            payload, val = items[idx]
            if val < 0 or val >= lim:
                idx += 1
                continue
            hi = val >> 2
            end = idx + 1
            while end < n_items and 0 <= items[end][1] < lim and (items[end][1] >> 2) == hi:
                end += 1
            # Compute hi_eq = [reg[2:] == hi] once for the entire contiguous block
            hi_bits = reg[2:]
            for b in range(len(hi_bits)):
                if not ((hi >> b) & 1):
                    self.x(hi_bits[b])
            with ExitStack() as hi_st:
                cur = hi_bits[0]
                for b in range(1, len(hi_bits)):
                    cur = hi_st.enter_context(self.and_bit(cur, hi_bits[b]))
                hi_eq = cur
                # Restore hi_bits before yielding so reg is completely untouched during yield!
                for b in range(len(hi_bits)):
                    if not ((hi >> b) & 1):
                        self.x(hi_bits[b])
                for pos in range(idx, end):
                    p_cur, v_cur = items[pos]
                    lo0, lo1 = v_cur & 1, (v_cur >> 1) & 1
                    if not lo0:
                        self.x(reg[0])
                    if not lo1:
                        self.x(reg[1])
                    t0 = self.alloc()
                    self.ccx(hi_eq, reg[0], t0)
                    eq_b = self.alloc()
                    self.ccx(t0, reg[1], eq_b)
                    if not lo0:
                        self.x(reg[0])
                    if not lo1:
                        self.x(reg[1])
                    yield p_cur, eq_b
                    if not lo0:
                        self.x(reg[0])
                    if not lo1:
                        self.x(reg[1])
                    self.remove_and(eq_b, t0, reg[1])
                    self.remove_and(t0, hi_eq, reg[0])
                    if not lo0:
                        self.x(reg[0])
                    if not lo1:
                        self.x(reg[1])
                # Re-invert hi_bits for hi_st HMR uncomputation
                for b in range(len(hi_bits)):
                    if not ((hi >> b) & 1):
                        self.x(hi_bits[b])
            for b in range(len(hi_bits)):
                if not ((hi >> b) & 1):
                    self.x(hi_bits[b])
            idx = end

    def ctrl_eq_const_xor(self, ctrl, reg, val, target):
        """target ^= ctrl & [reg == val] using len(reg) CCX and len(reg)-1 clean ancillas."""
        k = len(reg)
        for i in range(k):
            if not ((val >> i) & 1):
                self.x(reg[i])
        with ExitStack() as stack:
            cur = ctrl
            for i in range(k - 1):
                cur = stack.enter_context(self.and_bit(cur, reg[i]))
            self.ccx(cur, reg[k - 1], target)
        for i in range(k):
            if not ((val >> i) & 1):
                self.x(reg[i])

    def lt_const_xor(self, reg, bound, target):
        """target ^= [reg < bound] for unsigned k-bit reg via disjoint binary prefixes."""
        k = len(reg)
        if bound <= 0:
            return
        if bound >= (1 << k):
            self.x(target)
            return
        # Decompose [0, bound) into disjoint aligned intervals [x, x + 2^b)
        cur = 0
        while cur < bound:
            # Find largest b such that cur % 2^b == 0 and cur + 2^b <= bound
            b = 0
            while (cur & ((1 << (b + 1)) - 1)) == 0 and cur + (1 << (b + 1)) <= bound:
                b += 1
            # Test reg[b:k] == (cur >> b)
            self.eq_const_xor(reg[b:], cur >> b, target)
            cur += 1 << b

    def ctrl_inc(self, ctrl, reg, sub=False):
        """In-place reg <- reg + ctrl (mod 2^k), or reg - ctrl if sub=True.
        Uses k-1 CCX, k-1 clean ancillas, and 0-T HMR uncomputation via
        carry_{i+1} = carry_i & (~reg_new_i) = (carry_i & reg_new_i) ^ carry_i.
        """
        k = len(reg)
        if sub:
            for w in reg:
                self.x(w)
        carries = [ctrl]
        for i in range(k - 1):
            c_next = self.alloc()
            self.ccx(carries[-1], reg[i], c_next)
            carries.append(c_next)
        self.cx(carries[k - 1], reg[k - 1])
        for i in range(k - 2, -1, -1):
            self.cx(carries[i], reg[i])
            c_hi = carries.pop()
            self.measure(c_hi)
            self.pay(carries[i], reg[i])
            self.pay(carries[i])
            self.finish_measure()
        if sub:
            for w in reg:
                self.x(w)

    def or_bits_xor(self, bits, target):
        """target ^= OR(bits) = 1 ^ AND(~bits)."""
        self.x(target)
        self.eq_const_xor(bits, 0, target)


def pack_words(arr_u16, width):
    """Pack shape (n, m) uint16 array into list of m lists of `width` n-bit Python ints."""
    n, m = arr_u16.shape
    out = []
    for j in range(m):
        col = arr_u16[:, j]
        w = []
        for b in range(width):
            bits = ((col >> b) & 1).astype(np.uint8)
            packed = np.packbits(bits, bitorder="little").tobytes()
            w.append(int.from_bytes(packed, "little"))
        out.append(w)
    return out


def unpack_words(word_wires, n):
    """Unpack list of m lists of `width` n-bit ints back to shape (n, m) uint16."""
    m = len(word_wires)
    nbytes = (n + 7) // 8
    out = np.zeros((n, m), dtype=np.uint16)
    for j, w in enumerate(word_wires):
        col = out[:, j]
        for b, val in enumerate(w):
            buf = np.frombuffer(val.to_bytes(nbytes, "little"), dtype=np.uint8)
            col |= np.unpackbits(buf, bitorder="little")[:n].astype(np.uint16) << b
    return out
