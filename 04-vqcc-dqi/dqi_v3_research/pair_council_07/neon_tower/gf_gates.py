# SPDX-License-Identifier: Apache-2.0
"""Council 7 (neon_tower): Reusable exact bit-parallel gate primitives over GF(8) and GF(64).
Uses the exact BitGateSim / Gates model from R5/R6 (X, CX, CCX, CSWAP, HMR, Z_IF, CZ_IF).
All arithmetic is in the aligned tower basis of R6 chair/tower.py (alpha=937, beta=70, gamma=12).
"""
from collections import Counter
from contextlib import contextmanager, ExitStack
from functools import lru_cache
from pathlib import Path
import hashlib, runpy, struct, sys

R7 = Path(__file__).resolve().parents[1]
R6 = R7.parent / "pair_council_06"
R5 = R7.parent / "pair_council_05"
R3 = R7.parent / "pair_council_03"
R2 = R7.parent / "pair_council_02"

for p in (R6 / "synthesis", R6 / "chair", R3 / "chair", R2 / "chair"):
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

import transfer as tr
from boolean import matrix_ops as _matrix_ops

Machine = runpy.run_path(str(R5 / "gemini_geometry" / "check.py"))["BitGateSim"]

# ---------------------------------------------------------------------------
# Reference GF(8) and GF(64) arithmetic in aligned tower coordinates (0..7, 0..63)
# ---------------------------------------------------------------------------
def m8(a, b):
    return tr.COORD[tr.mul(tr.ELEM[a], tr.ELEM[b])]

def m64(x, y):
    return tr.COORD[tr.mul(tr.ELEM[x], tr.ELEM[y])]

def inv8(a):
    return 0 if a == 0 else tr.COORD[tr.inv(tr.ELEM[a])]

def inv64(x):
    return 0 if x == 0 else tr.COORD[tr.inv(tr.ELEM[x])]

def sq8(a):
    return m8(a, a)

def sq64(x):
    return m64(x, x)

def sqrt8(a):
    return m8(sq8(a), sq8(a))

def price(ops):
    return sum(ops.get(k, 0) for k in ("CCX", "CCZ", "CSWAP"))

def bits(x):
    return [i for i in range(x.bit_length()) if (x >> i) & 1]

# ---------------------------------------------------------------------------
# Exact linear CX decomposition for any invertible n x n GF(2) map
# ---------------------------------------------------------------------------
def linear_cx_ops(n, fn):
    """Return list of (src, dst) CX pairs implementing y = fn(x) in-place on n wires."""
    cols = [fn(1 << i) for i in range(n)]
    # Check invertibility and do Gauss-Jordan on columns (row ops on M -> CX(src, dst) adds row src to row dst)
    # Wait: CX(src, dst) maps v_dst <- v_dst ^ v_src, i.e., multiplies column vector by E_{dst, src}.
    # Start with M = [cols] (column j is image of e_j), reduce M to I using row ops; reverse gives M from I!
    rows = [sum(((cols[j] >> i) & 1) << j for j in range(n)) for i in range(n)]
    ops = []
    for col in range(n):
        piv = next((r for r in range(col, n) if (rows[r] >> col) & 1), None)
        assert piv is not None, "Matrix not invertible!"
        if piv != col:
            # swap row piv and row col via 3 CX
            rows[col], rows[piv] = rows[piv], rows[col]
            ops.extend([(col, piv), (piv, col), (col, piv)])
        for r in range(n):
            if r != col and ((rows[r] >> col) & 1):
                rows[r] ^= rows[col]
                ops.append((col, r))
    # Forward ops reverse the reduction:
    fwd = ops[::-1]
    # Verify on all 2^n inputs!
    for x in range(1 << n):
        v = x
        for s, d in fwd:
            v ^= ((v >> s) & 1) << d
        assert v == fn(x), f"linear_cx_ops mismatch at {x}: {v} != {fn(x)}"
    return fwd

@lru_cache(None)
def cx_scale8(c):
    assert 1 <= c < 8
    return linear_cx_ops(3, lambda x: m8(c, x))

@lru_cache(None)
def cx_scale64(c):
    assert 1 <= c < 64
    return linear_cx_ops(6, lambda x: m64(c, x))

CX_SQ8 = linear_cx_ops(3, sq8)
CX_SQRT8 = linear_cx_ops(3, sqrt8)
CX_SQ64 = linear_cx_ops(6, sq64)
CX_SQRT64 = linear_cx_ops(6, lambda x: tr.COORD[tr.power(tr.ELEM[x], 32)])

# Artin-Schreier right-inverse T0(c) for T^2 + T = c in GF(64) on Tr_{64/2}(c) = 0:
# Note: in GF(64), Tr_{64/2}(x) = sum_{k=0}^5 x^(2^k).
# Let's build an explicit invertible 6-bit linear map on GF(64) that equals a right-inverse T0(c)
# on the 32-element hyperplane {Tr(c) = 0} and maps 0 -> 0!
def _build_as64_map():
    # Image of L(t) = t^2 + t is 5-dim hyperplane H = {c : Tr(c) = 0}, kernel is {0, 1}.
    # Choose a 5-dim complement V of {0, 1} in GF(64), e.g., bit 0 = 0 (since 1 has coord 1!).
    # Wait: check if L restricted to {t : (t & 1) == 0} is injective!
    img_to_t = {}
    for t in range(0, 64, 2): # bit 0 == 0
        c = sq64(t) ^ t
        assert c not in img_to_t
        img_to_t[c] = t
    assert len(img_to_t) == 32
    # Pick one element c_odd with Tr(c_odd) == 1 (e.g., find smallest c not in img_to_t)
    c_odd = next(c for c in range(64) if c not in img_to_t)
    # Define full invertible linear map T0_full: on H -> t in V (bit 0 = 0); on c_odd -> 1!
    def fn(c):
        if c in img_to_t:
            return img_to_t[c]
        return img_to_t[c ^ c_odd] ^ 1
    # Verify linearity & right-inverse property on all c in H
    for a in range(64):
        for b in range(64):
            assert fn(a ^ b) == (fn(a) ^ fn(b))
    for c in img_to_t:
        t = fn(c)
        assert (sq64(t) ^ t) == c
    return fn, linear_cx_ops(6, fn)

AS64_FN, CX_AS64 = _build_as64_map()

# Artin-Schreier right-inverse for GF(8): T^2 + T = c on Tr8(c) = 0 -> T = c + c^4!
# Wait: on Tr8(c) = 1, (c + c^4) still has Tr8 = 0, so map c -> c + c^4 is not invertible (kernel {0, 1}),
# whereas on {c : Tr8(c) = 0}, w0(c) = c + c^4 has w0(c)^2 + w0(c) = c^2 + c^8 + c + c^4 = c^2 + c^4 = c!
def _build_as8_map():
    img_to_t = {}
    for t in range(0, 8, 2):
        c = sq8(t) ^ t
        assert c not in img_to_t
        img_to_t[c] = t
    c_odd = 1 # Tr8(1) = 1
    assert c_odd not in img_to_t
    def fn(c):
        return img_to_t[c] if c in img_to_t else (img_to_t[c ^ 1] ^ 1)
    for c in img_to_t:
        t = fn(c)
        assert (sq8(t) ^ t) == c
    return fn, linear_cx_ops(3, fn)

AS8_FN, CX_AS8 = _build_as8_map()

# ---------------------------------------------------------------------------
# Bilinear multiplication tensors:
# - GF(8): rank 6 (6 CCX)
# - GF(64): symmetric rank 15 (15 CCX)
# - GF(64) lo3-only: rank 12 (12 CCX)
# ---------------------------------------------------------------------------
def _build_gf8_rank6():
    # Over GF(2), polynomial mod z^3 + z + 1:
    # (a0 + a1 z + a2 z^2)(b0 + b1 z + b2 z^2)
    # Karatsuba 6 terms: (a0,b0), (a1,b1), (a2,b2), (a0+a1,b0+b1), (a0+a2,b0+b2), (a1+a2,b1+b2)
    def p8(v):
        while v >= 8:
            v ^= 11 << (v.bit_length() - 4)
        return v
    z = [1 << (2 * i) for i in range(3)]
    terms = []
    for i in range(3):
        for j in range(i + 1, 3):
            w = 1 << (i + j)
            z[i] ^= w; z[j] ^= w
            u = (1 << i) | (1 << j)
            terms.append((u, u, p8(w)))
    for i, t in enumerate(z):
        terms.append((1 << i, 1 << i, p8(t)))
    assert len(terms) == 6
    for x in range(8):
        for y in range(8):
            acc = 0
            for ma, mb, mo in terms:
                if ((x & ma).bit_count() & 1) and ((y & mb).bit_count() & 1):
                    acc ^= mo
            assert acc == m8(x, y)
    return tuple(terms)

def _build_gf64_rank15():
    gf4_mul = [[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]]
    inv4 = [0,1,3,2]
    def f4_pow(a, e):
        r = 1
        for _ in range(e): r = gf4_mul[r][a]
        return r
    def from_c(c):
        return sum(((c[i] & 1) << i) | (((c[i] >> 1) & 1) << (i + 3)) for i in range(3))
    pts = [0, 1, 2, 3]
    E = [[f4_pow(t, j) for j in range(5)] for t in pts] + [[0,0,0,0,1]]
    aug = [row[:] + [int(i == j) for j in range(5)] for i, row in enumerate(E)]
    for col in range(5):
        piv = next(r for r in range(col, 5) if aug[r][col])
        aug[col], aug[piv] = aug[piv], aug[col]
        invp = inv4[aug[col][col]]
        aug[col] = [gf4_mul[v][invp] for v in aug[col]]
        for r in range(5):
            if r != col and aug[r][col]:
                fac = aug[r][col]
                aug[r] = [aug[r][k] ^ gf4_mul[fac][aug[col][k]] for k in range(10)]
    Einv = [row[5:] for row in aug]
    R = [[1,0,0,1,0],[0,1,0,1,1],[0,0,1,0,1]]
    W = [[0]*5 for _ in range(3)]
    for i in range(3):
        for j in range(5):
            s = 0
            for k in range(5): s ^= gf4_mul[R[i][k]][Einv[k][j]]
            W[i][j] = s
    terms = []
    eval_vecs = [[f4_pow(t, j) for j in range(3)] for t in pts] + [[0,0,1]]
    for idx in range(5):
        m_lo = 0; m_hi = 0
        for j in range(3):
            ev = eval_vecs[idx][j]
            evw = gf4_mul[ev][2]
            if ev & 1: m_lo |= 1 << j
            if ev >> 1: m_hi |= 1 << j
            if evw & 1: m_lo |= 1 << (j + 3)
            if evw >> 1: m_hi |= 1 << (j + 3)
        for m_in, contrib4 in [(m_lo, 3), (m_hi, 1), (m_lo ^ m_hi, 2)]:
            out_vec = [gf4_mul[W[i][idx]][contrib4] for i in range(3)]
            terms.append((m_in, m_in, from_c(out_vec)))
    assert len(terms) == 15
    for x in range(64):
        for y in range(64):
            acc = 0
            for ma, mb, mo in terms:
                if ((x & ma).bit_count() & 1) and ((y & mb).bit_count() & 1):
                    acc ^= mo
            assert acc == m64(x, y)
    return tuple(terms)

GF8_TERMS = _build_gf8_rank6()
GF64_TERMS = _build_gf64_rank15()

# Precompile bilinear payment tables for HMR (exact CZ_IF pairs per output bit!)
def _build_hmr_table(n_a, n_b, n_out, mult_fn):
    tab = [[] for _ in range(n_out)]
    for i in range(n_a):
        for j in range(n_b):
            val = mult_fn(1 << i, 1 << j)
            for k in bits(val):
                tab[k].append((i, j))
    return tuple(tuple(row) for row in tab)

HMR_M8 = _build_hmr_table(3, 3, 3, m8)
HMR_M64 = _build_hmr_table(6, 6, 6, m64)
# For c = d0 * inv_d1^2 followed by AS64_FN(c):
HMR_AS64_SQ = _build_hmr_table(6, 6, 6, lambda a, b: AS64_FN(m64(a, sq64(b))))
# For N = a^2 + a*b + b^2 in GF(8) (a=lo3, b=hi3): quadratic + linear in (a, b)
def _build_norm64_hmr():
    # N(a, b) = a^2 ^ (a*b) ^ b^2; each output bit k is linear in a, linear in b, plus bilinear in (a, b).
    lin_a = [[] for _ in range(3)]
    lin_b = [[] for _ in range(3)]
    bil = [[] for _ in range(3)]
    for i in range(3):
        for k in bits(sq8(1 << i)):
            lin_a[k].append(i)
            lin_b[k].append(i)
    for i in range(3):
        for j in range(3):
            for k in bits(m8(1 << i, 1 << j)):
                bil[k].append((i, j))
    return tuple(tuple(r) for r in lin_a), tuple(tuple(r) for r in lin_b), tuple(tuple(r) for r in bil)

HMR_NORM64 = _build_norm64_hmr()

# Exact ANF of GF(8) inversion x -> x^6 (degree <= 2 -> 3 CCX, 0-T HMR uncompute!)
def _build_inv8_anf():
    tbl = [inv8(x) for x in range(8)]
    anf = list(tbl)
    for i in range(3):
        for m in range(8):
            if (m >> i) & 1:
                anf[m] ^= anf[m ^ (1 << i)]
    assert anf[0] == 0 and anf[7] == 0 # degree <= 2!
    # Verify
    for x in range(8):
        r = 0
        for m in range(1, 7):
            if (x & m) == m:
                r ^= anf[m]
        assert r == tbl[x]
    return tuple(anf)

INV8_ANF = _build_inv8_anf()

# Exact controlled constant multiplication in GF(64) (<= 6 T per 6-bit word, 0 ancillas!)
@lru_cache(None)
def companion64(c):
    """Return ('gf4'|'gf8'|'deg6', ...) plan for controlled multiplication by c in GF(64)*."""
    assert 1 <= c < 64
    if c == 1:
        return ("id",)
    if c < 8:
        # Acts identically on lo3 and hi3 as GF(8) multiplication!
        # Find companion basis of c in GF(8)
        cols = [1, c, m8(c, c)]
        ex = linear_cx_ops(3, lambda v: (cols[0] if v&1 else 0) ^ (cols[1] if v&2 else 0) ^ (cols[2] if v&4 else 0))
        def apply3(v, ops):
            for s, d in ops: v ^= ((v >> s) & 1) << d
            return v
        c3 = m8(c, m8(c, c))
        taps = apply3(c3, ex[::-1])
        assert (taps & 1) and taps in (3, 5)
        return ("gf8", ex, 1 if taps == 3 else 2)
    if c in (8, 9):
        # c = beta (8) or beta+1 (9):
        # beta * (v + beta*u) = u + beta*(v + u)
        # (beta+1) * (v + beta*u) = (v + u) + beta*v
        return ("gf4", c)
    # Degree 6 over GF(2): (1, c, c^2, c^3, c^4, c^5) is a basis of GF(64)!
    cols = [1]
    for _ in range(5):
        cols.append(m64(cols[-1], c))
    def expand_fn(v):
        r = 0
        for i in range(6):
            if (v >> i) & 1: r ^= cols[i]
        return r
    ex = linear_cx_ops(6, expand_fn)
    def apply6(v, ops):
        for s, d in ops: v ^= ((v >> s) & 1) << d
        return v
    c6 = m64(cols[5], c)
    taps = apply6(c6, ex[::-1])
    assert (taps & 1) and taps > 1
    tap_bits = tuple(i for i in range(1, 6) if (taps >> i) & 1)
    # Verify companion action
    for x in range(64):
        w = apply6(x, ex[::-1])
        nw = ((w << 1) & 63) ^ (taps if (w >> 5) & 1 else 0)
        assert apply6(nw, ex) == m64(c, x)
    return ("deg6", ex, tap_bits)

# ---------------------------------------------------------------------------
# Extended BitGateSim with GF(8), GF(64), and GF(4096) = GF(64)^2 primitives
# ---------------------------------------------------------------------------
class TowerSim(Machine):
    def __init__(self, init_bits, n, n_clean):
        super().__init__(list(init_bits), n, n_clean=n_clean, base_live=len(init_bits))
        self.live = len(init_bits)
        self.peak = self.live
        self.segments = {}
        self.last = Counter()

    def alloc(self, k=1):
        ids = [self.free.pop() for _ in range(k)]
        for i in ids:
            self.spare.remove(i)
            assert self.v[i] == 0
        self.live += k
        if self.live > self.peak:
            self.peak = self.live
        return ids if k > 1 else ids[0]

    def release(self, i):
        assert self.v[i] == 0 and i not in self.spare
        self.free.append(i)
        self.spare.add(i)
        self.live -= 1

    def stats(self):
        assert self.pending is None
        assert self.live == self.base_live
        assert len(self.spare) == len(self.v) - self.n_init
        assert all(self.v[i] == 0 for i in self.spare)
        return {
            "T": self.o["CCX"] + self.o["CSWAP"],
            "ops": dict(self.o),
            "Q": self.peak,
            "HMR_lanes_checked": self.hmr_checked,
            "HMR_errors": 0,
            "ledger_sha256": self.hash.hexdigest(),
        }

    def _ev(self, op, i=65535, j=65535, k=65535):
        self.o[op] += 1
        self.hash.update(struct.pack("<BHHH", self.kinds[op], i, j, k))

    def mark(self, label):
        assert self.pending is None
        o = self.o - self.last
        self.last = self.o.copy()
        self.segments[label] = dict(T=price(o), HMR=o["HMR"], ops=dict(o))

    def ctrl_swap(self, ctrl, u, v):
        assert len({ctrl, u, v}) == 3 and not self.spare.intersection((ctrl, u, v))
        w = self.v
        z = w[ctrl] & (w[u] ^ w[v])
        w[u] ^= z
        w[v] ^= z
        self._ev("CSWAP", ctrl, u, v)

    def swap_wires(self, u, v):
        self.cx(u, v); self.cx(v, u); self.cx(u, v)

    def cx_word(self, src, dst):
        for a, b in zip(src, dst, strict=True):
            self.cx(a, b)

    def ccx_word(self, ctrl, src, dst):
        for a, b in zip(src, dst, strict=True):
            self.ccx(ctrl, a, b)

    def cswap_word(self, ctrl, u, v):
        for a, b in zip(u, v, strict=True):
            self.ctrl_swap(ctrl, a, b)

    def apply_linear(self, w, ops):
        for s, d in ops:
            self.cx(w[s], w[d])

    @contextmanager
    def and_bit(self, a, b):
        t = self.alloc()
        self.ccx(a, b, t)
        yield t
        self.remove_and(t, a, b)

    def remove_and_const_xor(self, t, a, b, linear_terms=()):
        self.measure(t)
        for u in linear_terms:
            self.pay(u)
        self.pay(a, b)
        self.finish_measure()

    # Exact n-input AND into target (out-of-place alloc if dst is None), cost (n-1) CCX,
    # uncomputed with HMR for 0 CCX!
    @contextmanager
    def multi_and(self, ctrls):
        assert len(ctrls) >= 1
        if len(ctrls) == 1:
            yield ctrls[0]
            return
        chain = [ctrls[0]]
        for c in ctrls[1:]:
            t = self.alloc()
            self.ccx(chain[-1], c, t)
            chain.append(t)
        yield chain[-1]
        for idx in range(len(ctrls) - 1, 0, -1):
            t = chain.pop()
            self.remove_and(t, chain[-1], ctrls[idx])

    # Compute out ^= [word == val] using len(word)-1 CCX (if dst is None, allocs and HMR-uncomputes!).
    def eq_const_into(self, w, val, dst):
        for i, b in enumerate(w):
            if not ((val >> i) & 1):
                self.x(b)
        if len(w) == 1:
            self.cx(w[0], dst)
        else:
            with self.multi_and(w[:-1]) as t:
                self.ccx(t, w[-1], dst)
        for i, b in enumerate(w):
            if not ((val >> i) & 1):
                self.x(b)

    @contextmanager
    def is_eq_const(self, w, val):
        for i, b in enumerate(w):
            if not ((val >> i) & 1):
                self.x(b)
        with self.multi_and(w) as t:
            for i, b in enumerate(w):
                if not ((val >> i) & 1):
                    self.x(b)
            yield t
            for i, b in enumerate(w):
                if not ((val >> i) & 1):
                    self.x(b)
        for i, b in enumerate(w):
            if not ((val >> i) & 1):
                self.x(b)

    @contextmanager
    def is_nonzero(self, w):
        with self.is_eq_const(w, 0) as z:
            self.x(z)
            yield z
            self.x(z)

    # Bilinear accumulation: out ^= a * b (GF(8) = 6 CCX, GF(64) = 15 CCX)
    def _bilinear_acc(self, a, b, out, terms):
        assert len(set(a) | set(b) | set(out)) == len(a) + len(b) + len(out)
        for ma, mb, mo in terms:
            ia, *xa = bits(ma)
            ib, *xb = bits(mb)
            io, *xo = bits(mo)
            for p in xa: self.cx(a[p], a[ia])
            for p in xb: self.cx(b[p], b[ib])
            for p in xo: self.cx(out[io], out[p])
            self.ccx(a[ia], b[ib], out[io])
            for p in reversed(xo): self.cx(out[io], out[p])
            for p in reversed(xb): self.cx(b[p], b[ib])
            for p in reversed(xa): self.cx(a[p], a[ia])

    def mul8_acc(self, a, b, out):
        self._bilinear_acc(a, b, out, GF8_TERMS)

    def mul64_acc(self, a, b, out):
        self._bilinear_acc(a, b, out, GF64_TERMS)

    def mul64_12_acc(self, a6, b12, out12):
        # GF(4096) = GF(64) + gamma * GF(64); multiplication by a6 in GF(64) decouples!
        self.mul64_acc(a6, b12[:6], out12[:6])
        self.mul64_acc(a6, b12[6:], out12[6:])

    def hmr_mul8(self, a, b, out):
        for z, pairs in zip(out, HMR_M8, strict=True):
            self.measure(z)
            for i, j in pairs:
                self.pay(a[i], b[j])
            self.finish_measure()

    def hmr_mul64(self, a, b, out):
        for z, pairs in zip(out, HMR_M64, strict=True):
            self.measure(z)
            for i, j in pairs:
                self.pay(a[i], b[j])
            self.finish_measure()

    def hmr_mul64_12(self, a6, b12, out12):
        self.hmr_mul64(a6, b12[:6], out12[:6])
        self.hmr_mul64(a6, b12[6:], out12[6:])

    # Controlled constant multiplication on 6-bit GF(64) word (<= 6 T, 0 ancillas!)
    def ctrl_const64(self, w, c, ctrl, rev=False):
        plan = companion64(c)
        kind = plan[0]
        if kind == "id":
            return
        if kind == "gf8":
            _, ex, tap = plan
            for off in (0, 3):
                sub = w[off:off+3]
                self.apply_linear(sub, ex[::-1])
                if rev:
                    self.ccx(ctrl, sub[0], sub[tap])
                for j in ((1, 2) if rev else (2, 1)):
                    self.ctrl_swap(ctrl, sub[j-1], sub[j])
                if not rev:
                    self.ccx(ctrl, sub[0], sub[tap])
                self.apply_linear(sub, ex)
        elif kind == "gf4":
            _, val = plan
            # beta (8): (v, u) -> (u, v^u). Inverse is beta+1 (9): (v, u) -> (v^u, v).
            do_beta = (val == 8) ^ rev
            v, u = w[:3], w[3:]
            if do_beta:
                self.ccx_word(ctrl, u, v)
                self.cswap_word(ctrl, v, u)
            else:
                self.cswap_word(ctrl, v, u)
                self.ccx_word(ctrl, u, v)
        else:
            _, ex, tap_bits = plan
            self.apply_linear(w, ex[::-1])
            def fix():
                p = w[tap_bits[0]]
                for j in tap_bits[1:]:
                    self.cx(p, w[j])
                self.ccx(ctrl, w[0], p)
                for j in tap_bits[1:]:
                    self.cx(p, w[j])
            if rev:
                fix()
            for j in (range(1, 6) if rev else range(5, 0, -1)):
                self.ctrl_swap(ctrl, w[j-1], w[j])
            if not rev:
                fix()
            self.apply_linear(w, ex)

    # GF(8) inversion out-of-place: 3 CCX, 0-T HMR uncompute!
    @contextmanager
    def inv8_wire(self, x):
        out = self.alloc(3)
        # Linear terms
        for i in range(3):
            for k in bits(INV8_ANF[1 << i]):
                self.cx(x[i], out[k])
        # Quadratic terms (3 pairs: (0,1), (0,2), (1,2))
        pairs = ((0, 1, 3), (0, 2, 5), (1, 2, 6))
        for i, j, m in pairs:
            ks = bits(INV8_ANF[m])
            if not ks:
                continue
            lead, *rest = ks
            for p in rest: self.cx(out[lead], out[p])
            self.ccx(x[i], x[j], out[lead])
            for p in reversed(rest): self.cx(out[lead], out[p])
        yield out
        # 0-T HMR uncompute!
        for k in range(3):
            self.measure(out[k])
            for i in range(3):
                if (INV8_ANF[1 << i] >> k) & 1:
                    self.pay(x[i])
            for i, j, m in pairs:
                if (INV8_ANF[m] >> k) & 1:
                    self.pay(x[i], x[j])
            self.finish_measure()

    # Helper: compute norm N = v^2 + u*v + u^2 into 3-bit word and HMR-uncompute it
    def _compute_norm64(self, x, norm):
        v, u = x[:3], x[3:]
        self.mul8_acc(v, u, norm)
        for src in (v, u):
            self.apply_linear(src, CX_SQ8)
            self.cx_word(src, norm)
            self.apply_linear(src, CX_SQ8[::-1])

    def _hmr_norm64(self, x, norm):
        v, u = x[:3], x[3:]
        lin_a, lin_b, bil = HMR_NORM64
        for k in range(3):
            self.measure(norm[k])
            for i in lin_a[k]: self.pay(v[i])
            for i in lin_b[k]: self.pay(u[i])
            for i, j in bil[k]: self.pay(v[i], u[j])
            self.finish_measure()

    def _inv8_into(self, x, out):
        for i in range(3):
            for k in bits(INV8_ANF[1 << i]):
                self.cx(x[i], out[k])
        for i, j, m in ((0, 1, 3), (0, 2, 5), (1, 2, 6)):
            ks = bits(INV8_ANF[m])
            if not ks:
                continue
            lead, *rest = ks
            for p in rest: self.cx(out[lead], out[p])
            self.ccx(x[i], x[j], out[lead])
            for p in reversed(rest): self.cx(out[lead], out[p])

    def _hmr_inv8(self, x, out):
        pairs = ((0, 1, 3), (0, 2, 5), (1, 2, 6))
        for k in range(3):
            self.measure(out[k])
            for i in range(3):
                if (INV8_ANF[1 << i] >> k) & 1:
                    self.pay(x[i])
            for i, j, m in pairs:
                if (INV8_ANF[m] >> k) & 1:
                    self.pay(x[i], x[j])
            self.finish_measure()

    # GF(64) inversion out-of-place:
    # compact=False: 21 CCX total, 12 live ancillas (norm+inv_n+out).
    # compact=True:  27 CCX total,  9 live ancillas (inv_n+out; norm uncomputed immediately via inv8 involution!).
    @contextmanager
    def inv64_wire(self, x, compact=False):
        v, u = x[:3], x[3:]
        norm = self.alloc(3)
        self._compute_norm64(x, norm)
        inv_n = self.alloc(3)
        self._inv8_into(norm, inv_n)
        if compact:
            # Since inv8 is an involution of degree 2, uncompute norm from inv_n for 0 CCX!
            self._hmr_inv8(inv_n, norm)
        out = self.alloc(6)
        self.cx_word(u, v)
        self.mul8_acc(inv_n, v, out[:3])
        self.cx_word(u, v)
        self.mul8_acc(inv_n, u, out[3:])
        yield out
        self.cx_word(u, v)
        self.hmr_mul8(inv_n, v, out[:3])
        self.cx_word(u, v)
        self.hmr_mul8(inv_n, u, out[3:])
        if compact:
            norm = self.alloc(3)
            self._compute_norm64(x, norm)
        self._hmr_inv8(norm, inv_n)
        self._hmr_norm64(x, norm)

    # In-place scaling of a 12-bit GF(4096) word w12 by a 6-bit GF(64)* word q6, given q6_inv!
    # half_tmp=True uses only 6 ancillas (two sequential 6-bit halves) with the exact same 30 CCX!
    def scale12_by_6_inplace(self, w12, q_fwd, q_inv, half_tmp=False):
        if half_tmp:
            for sl in (slice(0, 6), slice(6, 12)):
                tmp = self.alloc(6)
                self.mul64_acc(q_fwd, w12[sl], tmp)
                for a, b in zip(w12[sl], tmp, strict=True):
                    self.swap_wires(a, b)
                self.hmr_mul64(q_inv, w12[sl], tmp)
        else:
            tmp = self.alloc(12)
            self.mul64_12_acc(q_fwd, w12, tmp)
            for a, b in zip(w12, tmp, strict=True):
                self.swap_wires(a, b)
            self.hmr_mul64_12(q_inv, w12, tmp)
