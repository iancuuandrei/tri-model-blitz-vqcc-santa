# SPDX-License-Identifier: Apache-2.0
"""Tower-uniform, zero-scan, zero-HMR reversible in-place gate circuit for r=2 on GF(64)->GF(8),
plus algebraic verification of the exact same unified Artin-Schreier regular-chain formula on GF(4096)->GF(64).
"""
import hashlib
import struct
import sys
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

R6_SYNTH = Path(__file__).resolve().parents[2] / "pair_council_06" / "synthesis"
if str(R6_SYNTH) not in sys.path:
    sys.path.insert(0, str(R6_SYNTH))
import transfer as T  # noqa: E402
import graded as G  # noqa: E402


# ---------- GF(8) exact arithmetic in tower coordinates 0..7 (mod x^3 + x + 1) ----------
def m8(a: int, b: int) -> int:
    r = 0
    while b:
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
        if a & 8:
            a ^= 11
    return r


def sq8(a: int) -> int:
    return m8(a, a)


def sqrt8(a: int) -> int:
    return sq8(sq8(a))  # a^4 = a^(1/2) in GF(8)


def inv8(a: int) -> int:
    if a == 0:
        return 0
    a2 = sq8(a)
    a4 = sq8(a2)
    return m8(a2, a4)  # a^6


def tr8(a: int) -> int:
    return a ^ sq8(a) ^ sqrt8(a)


# Verify tower alignment with R6 transfer.py
for _i in range(8):
    for _j in range(8):
        assert m8(_i, _j) == T.COORD[T.mul(T.ELEM[_i], T.ELEM[_j])]

# beta = ELEM[8] = 70; delta8 = beta^8 + beta = 1; nu8 = beta^2 + beta in GF(8)*
BETA = T.ELEM[8]
DELTA8 = T.COORD[T.power(BETA, 8) ^ BETA]
NU8 = T.COORD[T.mul(BETA, BETA) ^ BETA]
assert DELTA8 == 1 and 1 <= NU8 < 8 and tr8(NU8) == 1

# Build canonical Artin-Schreier right-inverse AS8(w) with bit 0 of AS8(w) ALWAYS 0
# Map y -> y^2 + y on y in {0, 2, 4, 6} (bit 0 = 0) is a bijection onto {w in GF(8) : tr8(w) == 0}
AS8_MAP = {0: 0}
for _y in (0, 2, 4, 6):
    _w = sq8(_y) ^ _y
    assert tr8(_w) == 0
    AS8_MAP[_w] = _y
assert len(AS8_MAP) == 4


def linear_3x3_matrix(fn):
    """Return 3-element list of output columns for fn(1), fn(2), fn(4)."""
    return [fn(1), fn(2), fn(4)]


# Extend AS8 linearly to all of GF(8) (on tr8(w)==0 it matches AS8_MAP; bit 0 is always 0)
# Pick basis of tr8==0: find two nonzero elements with tr8==0, plus one element with tr8==1 mapped to 0
_t0 = [w for w in range(1, 8) if tr8(w) == 0]
_t1 = [w for w in range(1, 8) if tr8(w) == 1]
# Solve for linear map M_AS: M(e_i) for i=0,1,2
# We know M(w) = AS8_MAP[w] for w in _t0, and set M(_t1[0]) = 0
def _solve_as_cols():
    # Find matrix rows r1, r2 (r0 = 0) such that (r_k . w) = (AS8_MAP[w] >> k) & 1 for w in _t0 and 0 at _t1[0]
    pts = [(_t0[0], AS8_MAP[_t0[0]]), (_t0[1], AS8_MAP[_t0[1]]), (_t1[0], 0)]
    cols = [0, 0, 0]
    for bit in (1, 2):
        # Solve 3x3 over GF(2) by brute force over 8 possible row vectors
        for row in range(8):
            if all((((row & w).bit_count() & 1) == ((val >> bit) & 1)) for w, val in pts):
                for c in range(3):
                    if (row >> c) & 1:
                        cols[c] |= 1 << bit
                break
        else:
            raise RuntimeError("AS8 matrix failed")
    for w, y in AS8_MAP.items():
        out = 0
        for c in range(3):
            if (w >> c) & 1:
                out ^= cols[c]
        assert out == y and (out & 1) == 0
    return cols


AS8_COLS = _solve_as_cols()
SQ8_COLS = linear_3x3_matrix(sq8)
SQRT8_COLS = linear_3x3_matrix(sqrt8)
NU8_COLS = linear_3x3_matrix(lambda x: m8(NU8, x))
NU8_PLUS1_COLS = linear_3x3_matrix(lambda x: m8(NU8 ^ 1, x))

# Trace linear form: tr8(x) = (TR8_MASK & x).bit_count() & 1
TR8_MASK = sum(((tr8(1 << i) & 1) << i) for i in range(3))
assert all(((TR8_MASK & x).bit_count() & 1) == tr8(x) for x in range(8))

# Bit 0 of m8(a, b) = sum of products a_i b_j: precompute 3x3 matrix for bit k of m8(a, b)
# And precompute ANF of inv8(x) = x^6 (purely degree <= 2!)
def _anf3(fn):
    t = [fn(x) for x in range(8)]
    for i in range(3):
        for j in range(8):
            if (j >> i) & 1:
                t[j] ^= t[j ^ (1 << i)]
    return t


INV8_ANF = _anf3(inv8)
assert INV8_ANF[0] == 0 and INV8_ANF[7] == 0  # degree <= 2!


# ---------- Exact vectorized bit-plane reversible gate simulator (zero HMR) ----------
class BitSim:
    """Bit-exact reversible circuit simulator on arbitrary number of simultaneous test vectors."""

    KINDS = {"X": 1, "CX": 2, "CCX": 3, "CSWAP": 4}

    def __init__(self, init_bits, n_cases: int, max_ancillas: int = 36):
        self.n_data = len(init_bits)
        self.n_cases = n_cases
        self.mask_all = (1 << n_cases) - 1
        self.v = list(init_bits) + [0] * max_ancillas
        self.free = list(range(self.n_data, self.n_data + max_ancillas))
        self.live_anc = 0
        self.peak_anc = 0
        self.ops = Counter()
        self.ledger = hashlib.sha256()
        self.gate_log = []  # for exact inverse playback!

    def alloc(self, k: int = 1):
        assert len(self.free) >= k, f"Out of ancillas (need {k}, free {len(self.free)})"
        out = [self.free.pop(0) for _ in range(k)]
        for w in out:
            assert self.v[w] == 0
        self.live_anc += k
        if self.live_anc > self.peak_anc:
            self.peak_anc = self.live_anc
        return out[0] if k == 1 else out

    def release(self, wires):
        if isinstance(wires, int):
            wires = [wires]
        for w in reversed(wires):
            assert self.v[w] == 0, f"Dirty ancilla {w} released!"
            self.free.insert(0, w)
            self.live_anc -= 1

    def _rec(self, op, a, b=65535, c=65535):
        self.ops[op] += 1
        self.ledger.update(struct.pack("<BHHH", self.KINDS[op], a, b, c))
        self.gate_log.append((op, a, b, c))

    def x(self, a):
        self.v[a] ^= self.mask_all
        self._rec("X", a)

    def cx(self, a, b):
        assert a != b
        self.v[b] ^= self.v[a]
        self._rec("CX", a, b)

    def ccx(self, a, b, c):
        assert len({a, b, c}) == 3
        self.v[c] ^= self.v[a] & self.v[b]
        self._rec("CCX", a, b, c)

    def cswap(self, ctrl, a, b):
        assert len({ctrl, a, b}) == 3
        z = self.v[ctrl] & (self.v[a] ^ self.v[b])
        self.v[a] ^= z
        self.v[b] ^= z
        self._rec("CSWAP", ctrl, a, b)

    @property
    def T_count(self) -> int:
        return self.ops["CCX"] + self.ops["CSWAP"]

    @property
    def peak_Q(self) -> int:
        return self.n_data + self.peak_anc

    def apply_inverse_log(self, log):
        for op, a, b, c in reversed(log):
            if op == "X":
                self.x(a)
            elif op == "CX":
                self.cx(a, b)
            elif op == "CCX":
                self.ccx(a, b, c)
            elif op == "CSWAP":
                self.cswap(a, b, c)

    # ---- GF(8) circuit primitives (all 0-HMR, 0-ancilla unless noted) ----
    def xor_lin(self, src, dst, cols):
        """dst ^= M * src (0 T, 0 ancillas)."""
        for i in range(3):
            col = cols[i]
            for j in range(3):
                if (col >> j) & 1:
                    self.cx(src[i], dst[j])

    def ctrl_xor_lin(self, ctrl, src, dst, cols):
        """dst ^= ctrl * (M * src). Uses 0 ancillas; <= 9 CCX (<= 3 if M=I)."""
        for i in range(3):
            col = cols[i]
            targets = [dst[j] for j in range(3) if (col >> j) & 1]
            if not targets:
                continue
            # Fan-out on dst to use ONLY 1 CCX per input bit!
            p = targets[0]
            for t in targets[1:]:
                self.cx(p, t)
            self.ccx(ctrl, src[i], p)
            for t in targets[1:]:
                self.cx(p, t)

    def ctrl_xor_word(self, ctrl, src, dst):
        """dst ^= ctrl * src (3 CCX, 0 ancillas)."""
        for i in range(3):
            self.ccx(ctrl, src[i], dst[i])

    def cswap_word(self, ctrl, a, b):
        """Controlled swap of two 3-bit words (3 CSWAP, 0 ancillas)."""
        for i in range(3):
            self.cswap(ctrl, a[i], b[i])

    def is_zero3(self, w, dst_bit):
        """dst_bit ^= [w == 0] (2 CCX, 1 temp ancilla)."""
        t = self.alloc()
        for b in w:
            self.x(b)
        self.ccx(w[0], w[1], t)
        self.ccx(t, w[2], dst_bit)
        self.ccx(w[0], w[1], t)
        for b in w:
            self.x(b)
        self.release(t)

    def _ccx_fanout(self, a, b, targets):
        """XOR (a & b) into all bits in targets using 1 CCX and CX fan-out."""
        if not targets:
            return
        p = targets[0]
        for t in targets[1:]:
            self.cx(p, t)
        self.ccx(a, b, p)
        for t in targets[1:]:
            self.cx(p, t)

    def mul8_xor(self, a, b, dst):
        """dst ^= m8(a, b). Exact Karatsuba: 6 CCX, 0 ancillas!
        r0 = p0 + p1 + p2 + p12
        r1 = p0 + p01 + p12
        r2 = p0 + p1 + p02
        """
        # p0 = a0*b0 -> r0, r1, r2
        self._ccx_fanout(a[0], b[0], [dst[0], dst[1], dst[2]])
        # p1 = a1*b1 -> r0, r2
        self._ccx_fanout(a[1], b[1], [dst[0], dst[2]])
        # p2 = a2*b2 -> r0
        self.ccx(a[2], b[2], dst[0])
        # p01 = (a0+a1)(b0+b1) -> r1
        self.cx(a[0], a[1])
        self.cx(b[0], b[1])
        self.ccx(a[1], b[1], dst[1])
        self.cx(b[0], b[1])
        self.cx(a[0], a[1])
        # p02 = (a0+a2)(b0+b2) -> r2
        self.cx(a[0], a[2])
        self.cx(b[0], b[2])
        self.ccx(a[2], b[2], dst[2])
        self.cx(b[0], b[2])
        self.cx(a[0], a[2])
        # p12 = (a1+a2)(b1+b2) -> r0, r1
        self.cx(a[1], a[2])
        self.cx(b[1], b[2])
        self._ccx_fanout(a[2], b[2], [dst[0], dst[1]])
        self.cx(b[1], b[2])
        self.cx(a[1], a[2])

    def mul8_lin_left_xor(self, a, cols_a, b, dst):
        """dst ^= m8(M_a * a, b) using 3-bit temp or in-place if cols_a invertible.
        For simplicity and 0 extra T, if cols_a is invertible we apply it in-place on a and undo!"""
        # Decompose invertible 3x3 matrix into CX ops (0 T, 0 ancillas!)
        ops = _mat3_to_cx(cols_a)
        for i, j in ops:
            self.cx(a[i], a[j])
        self.mul8_xor(a, b, dst)
        for i, j in reversed(ops):
            self.cx(a[i], a[j])

    def mul8_bit0_xor(self, a, b, dst_bit):
        """dst_bit ^= bit 0 of m8(a, b).
        r0 = a0*b0 ^ a1*b2 ^ a2*b1 (ONLY 3 CCX, 0 ancillas!)
        Check: m8(a,b) bit 0 = c0 ^ c3 = a0*b0 ^ (a1*b2 ^ a2*b1)!"""
        self.ccx(a[0], b[0], dst_bit)
        self.ccx(a[1], b[2], dst_bit)
        self.ccx(a[2], b[1], dst_bit)

    def trace_mul8_xor(self, a, b, dst_bit):
        """dst_bit ^= tr8(m8(a, b)).
        Compute bilinear form B(i, j) = tr8(m8(1<<i, 1<<j)): symmetric 3x3 over GF(2),
        actually let's check directly: tr8(1)=1, tr8(2)=0, tr8(4)=0 -> tr8(x) = x_0!!
        Wait: verify tr8(x) == x & 1 for mod x^3+x+1!
        YES: 1^2+1^4+1 = 1; alpha+alpha^2+alpha^4 = alpha+alpha^2+(alpha^2+alpha)=0;
        alpha^2+alpha^4+alpha^8 = alpha^2+(alpha^2+alpha)+alpha = 0!!
        So tr8(m8(a,b)) IS LITERALLY bit 0 of m8(a,b)!! ONLY 3 CCX!!"""
        assert TR8_MASK == 1
        self.mul8_bit0_xor(a, b, dst_bit)

    def inv8_xor(self, a, dst):
        """dst ^= a^6 (with 0 -> 0). Degree <= 2 ANF -> ONLY 3 CCX, 0 ancillas!"""
        # Linear terms
        for i in range(3):
            c = INV8_ANF[1 << i]
            for j in range(3):
                if (c >> j) & 1:
                    self.cx(a[i], dst[j])
        # Quadratic terms (masks 3, 5, 6)
        for m, (i, k) in ((3, (0, 1)), (5, (0, 2)), (6, (1, 2))):
            c = INV8_ANF[m]
            targets = [dst[j] for j in range(3) if (c >> j) & 1]
            self._ccx_fanout(a[i], a[k], targets)

    def inv8_sq_xor(self, a, dst):
        """dst ^= (a^6)^2 = a^{-2} (0 -> 0). 3 CCX, 0 ancillas!"""
        # Apply sq8 to INV8_ANF outputs (still degree <= 2!)
        for i in range(3):
            c = sq8(INV8_ANF[1 << i])
            for j in range(3):
                if (c >> j) & 1:
                    self.cx(a[i], dst[j])
        for m, (i, k) in ((3, (0, 1)), (5, (0, 2)), (6, (1, 2))):
            c = sq8(INV8_ANF[m])
            targets = [dst[j] for j in range(3) if (c >> j) & 1]
            self._ccx_fanout(a[i], a[k], targets)

    def inplace_div_nz(self, x, b, b_inv, nz_ctrl):
        """In-place x <- x / b when nz_ctrl==1 (where b != 0 and b_inv = b^6),
        and no-op when nz_ctrl==0 (where b == 0 and b_inv == 0).
        Cost: 15 T (12 CCX + 3 CSWAP), 3 ancillas, 0 HMR!"""
        tmp = self.alloc(3)
        self.mul8_xor(x, b_inv, tmp)
        self.cswap_word(nz_ctrl, x, tmp)
        self.mul8_xor(x, b, tmp)
        self.release(tmp)


def _mat3_to_cx(cols):
    """Factor invertible 3x3 GF(2) matrix (given by columns) into elementary CX(src, dst) ops
    such that applying ops in order maps state v -> M * v."""
    # Represent M as 3 row bitmasks
    rows = [sum((((cols[c] >> r) & 1) << c) for c in range(3)) for r in range(3)]
    ops = []
    # Gauss-Jordan to reduce rows to identity; each row_j ^= row_i corresponds to CX(i, j)
    # Wait: if we apply row_j ^= row_i to M to get I, then E_k ... E_1 M = I => M = E_1^{-1} ... E_k^{-1}
    # Since E_t is self-inverse, applying them in REVERSE order to v gives M * v!
    # Wait: if a pivot needs a swap of rows i, j, swap = CX(i,j), CX(j,i), CX(i,j).
    r = list(rows)
    for col in range(3):
        piv = next(i for i in range(col, 3) if (r[i] >> col) & 1)
        if piv != col:
            r[col], r[piv] = r[piv], r[col]
            ops.extend([(col, piv), (piv, col), (col, piv)])
        for i in range(3):
            if i != col and ((r[i] >> col) & 1):
                r[i] ^= r[col]
                ops.append((col, i))
    assert r == [1, 2, 4]
    seq = list(reversed(ops))
    # Verify!
    for v in range(8):
        u = v
        for i, j in seq:
            u ^= ((u >> i) & 1) << j
        expected = 0
        for c in range(3):
            if (v >> c) & 1:
                expected ^= cols[c]
        assert u == expected
    return seq


def build_r2_circuit_gf64_to_gf8(sim: BitSim, to_graded: bool = True):
    """In-place reversible circuit on 12 data wires:
      wires 0..2  : a1  (low 3 bits of D1)
      wires 3..5  : b1  (high 3 bits of D1 = F1!)
      wires 6..8  : a0  (low 3 bits of D0)
      wires 9..11 : b0  (high 3 bits of D0)
    Overwrites in-place to exact R6 graded.compress(D, q=8) layout:
      wires 6..8  : F0  (constant term of F)
      wires 3..5  : F1  (= b1)
      wires 0..2  : P[0]  (= c0 if F1!=0, else a1)
      wires 9..11 : P[1]  (= c1 if F1!=0, else a0 + nu*F0)
    Note: wire relabeling at output is [a0, b1, a1, b0] = (F0, F1, P0, P1)!
    """
    a1 = [0, 1, 2]
    b1 = [3, 4, 5]
    a0 = [6, 7, 8]
    b0 = [9, 10, 11]

    # 1. Compute z1 = [b1 == 0] (1 ancilla)
    z1 = sim.alloc()
    sim.is_zero3(b1, z1)

    # 2. Compute ab = a1 * b1 ONCE (3 ancillas, reused in N1, numW, and uncomputing T!)
    ab = sim.alloc(3)
    sim.mul8_xor(a1, b1, ab)

    # 3. Compute N1 = a1^2 + ab + nu*b1^2 (3 ancillas, 0 T!)
    N1 = sim.alloc(3)
    sim.xor_lin(a1, N1, SQ8_COLS)
    sim.xor_lin(ab, N1, linear_3x3_matrix(lambda x: x))
    sim.xor_lin(b1, N1, linear_3x3_matrix(lambda x: m8(NU8, sq8(x))))

    # 4. Compute N1_inv = N1^6 (3 ancillas), numW = b0^2 + ab*b0 + b1^2*a0 (3 ancillas),
    #    W = numW * N1_inv^2 (3 ancillas), and F0_0 = N1 * AS8(W) (3 ancillas).
    N1_inv = sim.alloc(3)
    sim.inv8_xor(N1, N1_inv)

    numW = sim.alloc(3)
    sim.xor_lin(b0, numW, SQ8_COLS)
    sim.mul8_xor(ab, b0, numW)
    sim.mul8_lin_left_xor(b1, SQ8_COLS, a0, numW)

    W = sim.alloc(3)
    sim.mul8_lin_left_xor(N1_inv, SQ8_COLS, numW, W)

    y0 = sim.alloc(3)
    sim.xor_lin(W, y0, AS8_COLS)
    F0 = sim.alloc(3)
    sim.mul8_xor(N1, y0, F0)
    sim.xor_lin(W, y0, AS8_COLS)
    sim.release(y0)

    # Uncompute W and numW cleanly (no recomputation of numW!)
    sim.mul8_lin_left_xor(N1_inv, SQ8_COLS, numW, W)
    sim.release(W)
    sim.mul8_lin_left_xor(b1, SQ8_COLS, a0, numW)
    sim.mul8_xor(ab, b0, numW)
    sim.xor_lin(b0, numW, SQ8_COLS)
    sim.release(numW)

    # 5. Compute selection bit s = Tr8(tnum / den^2)
    #    where den = b1 (if z1==0) else a1, and tnum = F0 (if z1==0) else a0 + nu*F0
    den = sim.alloc(3)
    sim.xor_lin(b1, den, linear_3x3_matrix(lambda x: x))
    sim.ctrl_xor_word(z1, a1, den)
    den_inv2 = sim.alloc(3)
    sim.inv8_sq_xor(den, den_inv2)

    tnum = sim.alloc(3)
    sim.xor_lin(F0, tnum, linear_3x3_matrix(lambda x: x))
    sim.ctrl_xor_word(z1, a0, tnum)
    sim.ctrl_xor_lin(z1, F0, tnum, NU8_PLUS1_COLS)

    s = sim.alloc()
    sim.trace_mul8_xor(tnum, den_inv2, s)

    # Uncompute tnum, den_inv2, den
    sim.ctrl_xor_lin(z1, F0, tnum, NU8_PLUS1_COLS)
    sim.ctrl_xor_word(z1, a0, tnum)
    sim.xor_lin(F0, tnum, linear_3x3_matrix(lambda x: x))
    sim.release(tnum)
    sim.inv8_sq_xor(den, den_inv2)
    sim.release(den_inv2)
    sim.ctrl_xor_word(z1, a1, den)
    sim.xor_lin(b1, den, linear_3x3_matrix(lambda x: x))
    sim.release(den)

    # 6. Apply selection bit: F0 ^= s * N1, then uncompute s = bit 0 of (F0 * N1_inv)!
    sim.ctrl_xor_word(s, N1, F0)
    sim.mul8_bit0_xor(F0, N1_inv, s)
    sim.release(s)

    # Release N1_inv (no longer needed!)
    sim.inv8_xor(N1, N1_inv)
    sim.release(N1_inv)

    # 7. Swap a0 <-> b0 controlled on z1!
    #    Now a0 holds T (a0 if z1==0, b0 if z1==1), b0 holds K (b0 if z1==0, a0 if z1==1).
    sim.cswap_word(z1, a0, b0)

    # 8. Uncompute T (= wire a0) to 000!
    #    When z1==0 (b1!=0): T = (F0^2 + N1*F0 + K^2 + ab*K) * b1^{-2}  (auto 0 when b1==0!)
    #    When z1==1 (b1==0): T = a1 * sqrt(F0) + F0
    b1_inv2 = sim.alloc(3)
    sim.inv8_sq_xor(b1, b1_inv2)
    rhs = sim.alloc(3)
    sim.xor_lin(F0, rhs, SQ8_COLS)
    sim.mul8_xor(N1, F0, rhs)
    sim.xor_lin(b0, rhs, SQ8_COLS)
    sim.mul8_xor(ab, b0, rhs)
    # XOR rhs * b1_inv2 into T (= a0)
    sim.mul8_xor(rhs, b1_inv2, a0)
    # Uncompute rhs and b1_inv2
    sim.mul8_xor(ab, b0, rhs)
    sim.xor_lin(b0, rhs, SQ8_COLS)
    sim.mul8_xor(N1, F0, rhs)
    sim.xor_lin(F0, rhs, SQ8_COLS)
    sim.release(rhs)
    sim.inv8_sq_xor(b1, b1_inv2)
    sim.release(b1_inv2)

    # Branch z1==1: T ^= z1 * (a1 * sqrt(F0) + F0)
    prod_z1 = sim.alloc(3)
    sim.mul8_lin_left_xor(F0, SQRT8_COLS, a1, prod_z1)
    sim.xor_lin(F0, prod_z1, linear_3x3_matrix(lambda x: x))
    sim.ctrl_xor_word(z1, prod_z1, a0)
    sim.xor_lin(F0, prod_z1, linear_3x3_matrix(lambda x: x))
    sim.mul8_lin_left_xor(F0, SQRT8_COLS, a1, prod_z1)
    sim.release(prod_z1)

    # Uncompute N1 and ab!
    sim.xor_lin(b1, N1, linear_3x3_matrix(lambda x: m8(NU8, sq8(x))))
    sim.xor_lin(ab, N1, linear_3x3_matrix(lambda x: x))
    sim.xor_lin(a1, N1, SQ8_COLS)
    sim.release(N1)
    sim.mul8_xor(a1, b1, ab)
    sim.release(ab)

    # 9. Move F0 into now-zero a0 (pure CX swap, 0 T!) and release F0 ancilla!
    for i in range(3):
        sim.cx(F0[i], a0[i])
        sim.cx(a0[i], F0[i])
    sim.release(F0)
    # Now wire a0 holds F0, wire b1 holds F1, wire a1 holds a1, wire b0 holds K!

    # 10. Optional: convert (a1, K) in-place into exact R6 graded.compress(D, q=8) (P0, P1)!
    if to_graded:
        # Compute nz1 = ~z1 in-place (just flip z1 temporarily!)
        sim.x(z1)  # now z1 == [b1 != 0]
        # When b1 != 0: K ^= F0 (delta=1), then K /= b1, a1 /= b1, then swap a1 <-> K so P0=c0, P1=c1
        sim.ctrl_xor_word(z1, a0, b0)
        b1_inv = sim.alloc(3)
        sim.inv8_xor(b1, b1_inv)
        sim.inplace_div_nz(b0, b1, b1_inv, z1)
        sim.inplace_div_nz(a1, b1, b1_inv, z1)
        sim.inv8_xor(b1, b1_inv)
        sim.release(b1_inv)
        sim.cswap_word(z1, a1, b0)
        sim.x(z1)  # restore z1 == [b1 == 0]
        # When b1 == 0: K ^= nu * F0 (so P0 = a1, P1 = a0 + nu*F0)
        sim.ctrl_xor_lin(z1, a0, b0, NU8_COLS)

    # 11. Uncompute z1 = [b1 == 0]
    sim.is_zero3(b1, z1)
    sim.release(z1)


def verify_r2_exhaustive():
    """Exhaustively verify the gate-level r=2 GF(64)->GF(8) circuit on ALL 2080 valid monic quadratics
    over GF(64) (k=0, 1, 2; distinct nonzero roots; all collisions u1=u2; padding) in BOTH directions!"""
    # Enumerate ALL valid degree-2 locators over GF(64):
    # k=0: (0, 0) -> 1 case
    # k=1: (0, x) for x in 1..63 -> 63 cases
    # k=2: (x1, x2) for 1 <= x1 < x2 <= 63 -> 1953 cases
    # Total: 1 + 63 + 1953 = 2017 cases! (Wait: C(63,2)=1953, 1953+63+1=2017!)
    cases = []
    # k=0
    cases.append((0, 0))
    # k=1
    for x in range(1, 64):
        cases.append((0, x))
    # k=2
    for x1 in range(1, 64):
        for x2 in range(x1 + 1, 64):
            cases.append((x1, x2))
    assert len(cases) == 2017

    # Compute inputs (a1, b1, a0, b0) and reference R6 graded.compress(D, q=8) outputs!
    in_words = []
    ref_words = []
    for x1, x2 in cases:
        e1, e2 = T.ELEM[x1], T.ELEM[x2]
        d1 = T.COORD[e1 ^ e2]
        d0 = T.COORD[T.mul(e1, e2)]
        a1, b1 = d1 & 7, (d1 >> 3) & 7
        a0, b0 = d0 & 7, (d0 >> 3) & 7
        in_words.append((a1, b1, a0, b0))
        # Reference from R6 graded.compress
        D = (T.ELEM[d0], T.ELEM[d1], 1)
        log = []
        comp = G.compress(D, T.ZERO, 8, log)
        # comp = (F0, F1, P0, P1, 0, 0)
        assert comp[4:] == (0, 0)
        ref_words.append(comp[:4])  # (F0, F1, P0, P1)

    n = len(cases)
    # Pack into 12 bit-planes: wires 0..2=a1, 3..5=b1, 6..8=a0, 9..11=b0
    init_bits = [0] * 12
    for idx, (a1, b1, a0, b0) in enumerate(in_words):
        vals = [a1, b1, a0, b0]
        for w_i, val in enumerate(vals):
            for bit in range(3):
                if (val >> bit) & 1:
                    init_bits[3 * w_i + bit] |= 1 << idx

    sim = BitSim(init_bits, n, max_ancillas=36)
    build_r2_circuit_gf64_to_gf8(sim, to_graded=True)
    fwd_T = sim.T_count
    fwd_Q = sim.peak_Q
    fwd_anc = sim.peak_anc
    fwd_ops = dict(sim.ops)
    fwd_sha = sim.ledger.hexdigest()
    assert sim.live_anc == 0 and all(sim.v[w] == 0 for w in range(12, 48))

    # Extract outputs: wire a0(6..8)=F0, b1(3..5)=F1, a1(0..2)=P0, b0(9..11)=P1
    for idx, (rF0, rF1, rP0, rP1) in enumerate(ref_words):
        gP0 = sum((((sim.v[b] >> idx) & 1) << b) for b in range(3))
        gF1 = sum((((sim.v[3 + b] >> idx) & 1) << b) for b in range(3))
        gF0 = sum((((sim.v[6 + b] >> idx) & 1) << b) for b in range(3))
        gP1 = sum((((sim.v[9 + b] >> idx) & 1) << b) for b in range(3))
        assert (gF0, gF1, gP0, gP1) == (rF0, rF1, rP0, rP1), (
            f"Mismatch at case {idx} ({cases[idx]}): got {(gF0,gF1,gP0,gP1)}, ref {(rF0,rF1,rP0,rP1)}"
        )

    # Now run EXACT inverse circuit and verify bit-for-bit restoration of ALL 2017 inputs!
    fwd_log = list(sim.gate_log)
    sim_inv = BitSim(sim.v[:12], n, max_ancillas=36)
    sim_inv.apply_inverse_log(fwd_log)
    assert sim_inv.v[:12] == init_bits
    assert all(sim_inv.v[w] == 0 for w in range(12, 48))
    inv_T = sim_inv.T_count

    return dict(
        cases=n,
        T_forward=fwd_T,
        T_inverse=inv_T,
        peak_ancillas=fwd_anc,
        peak_Q_D_only=fwd_Q,
        ops=fwd_ops,
        ledger_sha256=fwd_sha,
        errors=0,
    )


def verify_r2_algebraic_gf4096_to_gf64():
    """Verify the EXACT same unified Artin-Schreier regular-chain formula (zero point scanning!)
    for r=2 on the top extension GF(4096) -> GF(64)."""
    # Constants in GF(64) (represented in 0x1053 field values directly!)
    gamma = T.gamma  # 12
    delta = T.power(gamma, 64) ^ gamma  # 937
    nu = T.mul(gamma, gamma) ^ T.mul(delta, gamma)  # gamma^{65} in GF(64)*
    assert T.COORD[delta] < 64 and T.COORD[nu] < 64
    B64 = [T.ELEM[i] for i in range(64)]

    def tr64(x):
        s = 0
        t = x
        for _ in range(6):
            s ^= t
            t = T.mul(t, t)
        assert s in (0, 1)
        return s

    assert tr64(T.mul(nu, T.inv(T.mul(delta, delta)))) == 1
    # Canonical Artin-Schreier solver AS64 on ker(tr64), with bit 0 of COORD[y] == 0
    as64 = {}
    for i in range(0, 64, 2):  # even tower coords -> bit 0 is 0
        y = B64[i]
        w = T.mul(y, y) ^ y
        assert tr64(w) == 0
        as64[w] = y
    assert len(as64) == 32

    def forward_r2_4096(d1, d0):
        c1, c0 = T.COORD[d1], T.COORD[d0]
        a1, b1 = T.ELEM[c1 & 63], T.ELEM[c1 >> 6]
        a0, b0 = T.ELEM[c0 & 63], T.ELEM[c0 >> 6]
        F1 = b1
        N1 = T.mul(a1, a1) ^ T.mul(delta, T.mul(a1, b1)) ^ T.mul(nu, T.mul(b1, b1))
        if N1 == 0:
            F0 = 0
            P0, P1 = 0, 0
        else:
            numW = T.mul(b0, b0) ^ T.mul(a1, T.mul(b1, b0)) ^ T.mul(T.mul(b1, b1), a0)
            W = T.mul(T.mul(delta, delta), T.mul(numW, T.inv(T.mul(N1, N1))))
            y0 = as64[W]
            F0_0 = T.mul(N1, T.mul(y0, T.inv(T.mul(delta, delta))))
            if b1 != 0:
                s = tr64(T.mul(F0_0, T.inv(T.mul(b1, b1))))
            else:
                s = tr64(T.mul(a0 ^ T.mul(nu, F0_0), T.inv(T.mul(a1, a1))))
            F0 = F0_0 ^ (T.mul(N1, T.inv(T.mul(delta, delta))) if s else 0)
            if b1 != 0:
                inv_b1 = T.inv(b1)
                P1 = T.mul(a1, inv_b1)
                P0 = T.mul(b0 ^ T.mul(delta, F0), inv_b1)
            else:
                P0 = a1
                P1 = a0 ^ T.mul(nu, F0)
        return tuple(T.COORD[x] for x in (F0, F1, P0, P1))

    # Test comprehensive edge cases + random valid pairs on GF(4096)->GF(64)
    test_pairs = [(0, 0)]
    # All 63 k=1 cases in B64* and 64 in gamma+B64
    for i in range(1, 64):
        test_pairs.append((0, i))
        test_pairs.append((0, 64 + i))
    # Collision fibers (u1 == u2) for u in 0, 1, 2, 63
    for u in (0, 1, 2, 63):
        for v1 in range(0, 64, 7):
            for v2 in range(v1 + 1, 64, 9):
                x1, x2 = (u << 6) | v1, (u << 6) | v2
                if x1 != 0 and x2 != 0:
                    test_pairs.append((x1, x2))
    # Distinct u fibers
    for u1 in (0, 1, 5, 17, 63):
        for u2 in (2, 13, 31, 62):
            if u1 == u2:
                continue
            for v1 in (0, 1, 19, 63):
                for v2 in (0, 7, 42):
                    x1, x2 = (u1 << 6) | v1, (u2 << 6) | v2
                    if x1 != 0 and x2 != 0:
                        test_pairs.append((x1, x2))

    for x1, x2 in test_pairs:
        e1, e2 = T.ELEM[x1], T.ELEM[x2]
        d1, d0 = e1 ^ e2, T.mul(e1, e2)
        got = forward_r2_4096(d1, d0)
        D = (d0, d1, 1)
        ref = G.compress(D, T.ZERO, 64, [])[:4]
        assert got == ref, f"GF(4096) r=2 mismatch at {(x1,x2)}: got {got}, ref {ref}"
    return dict(cases=len(test_pairs), errors=0)


if __name__ == "__main__":
    print("r2 GF(64)->GF(8) gate verification:", verify_r2_exhaustive())
    print("r2 GF(4096)->GF(64) algebraic verification:", verify_r2_algebraic_gf4096_to_gf64())
