# SPDX-License-Identifier: Apache-2.0
"""Circuit-construction context: GF(2^b) words, products, MBU erasure, Toom helpers.

Conventions
-----------
* A *word* is a km.array of `deg` qubits holding a field element in the public
  (polynomial) basis of km.GF2Field(deg), little-endian.
* `mul(a, b, t)` XORs a*b into t (42 Toffolis for b = 12, zero ancillas).
* `unmul(a, b, t)` clears t, which must hold exactly a*b, with an X-basis
  measurement and classically controlled CZ corrections (zero Toffolis).
* `inv(x, out)` XORs 1/x into out (0 -> 0); calling it twice uncomputes.
* Polynomials are Python lists of words, index = power of the variable.
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import kickmix as km

from gf_engine import MoonshotGF2, compile_linear_inplace_ops, emit_linear_ops
from gfmodel import GF


class Ctx:
    def __init__(self, deg: int, builder: km.CircuitBuilder | None = None):
        self.deg = deg
        self.b = builder if builder is not None else km.CircuitBuilder()
        self.F = GF(deg)
        self.ar = MoonshotGF2(deg)
        self.field = km.GF2Field(deg)
        self._cmat: dict[int, list[tuple[int, int]]] = {}
        self._imul_ops: dict[int, list] = {}
        self._frob_ops: dict[int, list] = {}
        self._vinv: dict[tuple, tuple] = {}
        self.tags = True

    # ------------------------------------------------------------------ words
    def word(self):
        return self.b.alloc_qubits(self.deg)

    def words(self, n):
        return [self.word() for _ in range(n)]

    def free(self, w):
        self.b.free(w)

    def bits(self, n):
        return self.b.alloc_bits(n)

    @contextmanager
    def mark(self, name):
        if self.tags:
            with self.b.mark(name):
                yield
        else:
            yield

    # ------------------------------------------------------------ arithmetic
    def mul(self, a, b, t):
        self.ar.ixor_mul(self.b, a, b, t)

    def unmul(self, a, b, t):
        """Clear t == a*b by measurement-based uncomputation (0 Toffolis)."""
        m = self.b.alloc_bits(self.deg)
        for k in range(self.deg):
            self.b.hmr(t[k], m[k])
        self.b.gf2_phase_by_product(a, b, mask=m, field=self.field)
        self.b.free(m)

    def unmul_sum(self, t, terms, linear=()):
        """Clear t == sum(a*b for a,b in terms) + sum(c*x for c,x in linear)."""
        m = self.b.alloc_bits(self.deg)
        for k in range(self.deg):
            self.b.hmr(t[k], m[k])
        for a, b in terms:
            self.b.gf2_phase_by_product(a, b, mask=m, field=self.field)
        for c, x in linear:
            self.phase_linear(m, c, x)
        self.b.free(m)

    def phase_linear(self, m, c, x):
        """Apply (-1)^{<m, c*x>} for classical constant c (bits m are classical)."""
        # <m, c x> = sum_k m_k (c x)_k = sum_i x_i * (sum_k m_k M[k][i])
        M = self.cmat(c)
        rows = {}
        for (k, i) in M:
            rows.setdefault(i, []).append(k)
        for i, ks in rows.items():
            for k in ks:
                self.b.push_condition(m[k])
                self.b.z(x[i])
                self.b.pop_condition()

    def inv(self, x, out):
        self.ar.init_inv_clean(self.b, x, out)

    def cmat(self, c):
        """Sparse binary matrix of multiplication by constant c: list of (row k, col i)."""
        M = self._cmat.get(c)
        if M is None:
            M = []
            for i in range(self.deg):
                v = self.F.mul(c, 1 << i)
                for k in range(self.deg):
                    if (v >> k) & 1:
                        M.append((k, i))
            self._cmat[c] = M
        return M

    def cxor(self, c, src, dst):
        """dst ^= c * src (classical constant c)."""
        if c == 0:
            return
        if c == 1:
            self.b.cx(src, dst)
            return
        M = self.cmat(c)
        self.b.cx(km.array([src[i] for (k, i) in M]), km.array([dst[k] for (k, i) in M]))

    def cmul(self, c, reg):
        """reg *= c in place (c != 0), CNOT/SWAP only."""
        if c == 1:
            return
        self.b.gf2_imul(c, target=reg, field=self.field)

    def frob(self, reg, k=1, inverse=False):
        """reg <- reg^(2^k) in place (or its inverse)."""
        key = (k % self.deg) * (-1 if inverse else 1)
        ops = self._frob_ops.get(key)
        if ops is None:
            e = 1 << (k % self.deg)
            M = np.zeros((self.deg, self.deg), dtype=np.uint8)
            for i in range(self.deg):
                v = self.F.pow(1 << i, e)
                for r in range(self.deg):
                    M[r, i] = (v >> r) & 1
            if inverse:
                from gf_engine import gf2_inv_matrix
                M = gf2_inv_matrix(M)
            ops = compile_linear_inplace_ops(M)
            self._frob_ops[key] = ops
        emit_linear_ops(self.b, reg, ops)

    # ------------------------------------------------------------- predicates
    @contextmanager
    def is_zero(self, reg):
        """Yield a qubit equal to [reg == 0] (deg-1 Toffolis, MBU cleanup)."""
        flag, lad = self.ar.init_is_zero(self.b, reg)
        yield flag
        self.ar.del_is_zero(self.b, reg, lad)

    def cswap_words(self, ctrl, A, B):
        for a, c in zip(A, B):
            self.b.cswap(ctrl, a, c)

    # --------------------------------------------------------- Toom helpers
    def vinv(self, pts):
        key = tuple(pts)
        r = self._vinv.get(key)
        if r is None:
            F = self.F
            n = len(pts)
            # rows = points, cols = powers
            V = [[F.pow(p, c) if p else (1 if c == 0 else 0) for c in range(n)] for p in pts]
            # invert over GF
            aug = [row[:] + [1 if i == j else 0 for j in range(n)] for i, row in enumerate(V)]
            for col in range(n):
                piv = next(rr for rr in range(col, n) if aug[rr][col])
                aug[col], aug[piv] = aug[piv], aug[col]
                ip = F.inv(aug[col][col])
                aug[col] = [F.mul(ip, x) for x in aug[col]]
                for rr in range(n):
                    if rr != col and aug[rr][col]:
                        f = aug[rr][col]
                        aug[rr] = [x ^ F.mul(f, y) for x, y in zip(aug[rr], aug[col])]
            W = [row[n:] for row in aug]   # W[k][r]: coefficient k from value at point r
            r = W
            self._vinv[key] = r
        return r

    def points(self, n):
        F = self.F
        pts = [0] + [F.alpha(i) for i in range(n - 1)]
        assert len(set(pts)) == n, "field too small for Toom points"
        return pts

    @contextmanager
    def evaluated(self, P, pt):
        """Temporarily put P(pt) into P[0] (in place, CNOT only)."""
        if pt and len(P) > 1:
            p = 1
            for i in range(1, len(P)):
                p = self.F.mul(p, pt)
                if P[i] is not None:
                    self.cxor(p, P[i], P[0])
        yield P[0]
        if pt and len(P) > 1:
            p = 1
            for i in range(1, len(P)):
                p = self.F.mul(p, pt)
                if P[i] is not None:
                    self.cxor(p, P[i], P[0])

    def poly_mul_acc(self, A, B, D, npts=None):
        """D[k] ^= (A*B)[k] for k < len(D).  `npts` = bound on deg(A*B)+1 (default full).

        A and B must have nonzero-length word lists; entries may not alias D.
        Cost: npts multiplications, one scratch word.
        """
        la, lb = len(A), len(B)
        full = la + lb - 1
        if npts is None:
            npts = full
        if la == 1 or lb == 1 or la * lb <= npts:
            for i in range(la):
                for j in range(lb):
                    if i + j < len(D) and i + j < npts:
                        self.mul(A[i], B[j], D[i + j])
            return
        pts = self.points(npts)
        W = self.vinv(pts)
        prod = self.word()
        for r, pt in enumerate(pts):
            with self.evaluated(A, pt) as a, self.evaluated(B, pt) as bb:
                self.mul(a, bb, prod)
                for k in range(min(len(D), npts)):
                    if W[k][r]:
                        self.cxor(W[k][r], prod, D[k])
                self.unmul(a, bb, prod)
        self.free(prod)

    def middle_acc(self, U, w, C):
        """C[i] ^= sum_l U[l] * w[i+l]  for i < len(C).  w entries may be None (zero).

        Transposed Toom: len(U)+len(C)-1 multiplications, one scratch word.
        """
        n, r = len(U), len(C)
        npts = n + r - 1
        assert len(w) >= npts
        if n == 1 or r * n <= npts:
            for i in range(r):
                for l in range(n):
                    if w[i + l] is not None:
                        self.mul(U[l], w[i + l], C[i])
            return
        pts = self.points(npts)
        W = self.vinv(pts)         # W[k][pt] = (V^-1)[k][pt]
        prod = self.word()
        for ri, pt in enumerate(pts):
            # hat = sum_k W[k][ri] * w[k], computed in place into some w[k0] with W[k0][ri] != 0
            ks = [k for k in range(npts) if W[k][ri] and w[k] is not None]
            if not ks:
                continue
            k0 = ks[0]
            c0 = W[k0][ri]
            others = [k for k in ks if k != k0]
            self.cmul(c0, w[k0])
            for k in others:
                self.cxor(W[k][ri], w[k], w[k0])
            with self.evaluated(U, pt) as u:
                self.mul(u, w[k0], prod)
                p = 1
                for i in range(r):
                    if i == 0:
                        self.b.cx(prod, C[0])
                    else:
                        p = self.F.mul(p, pt) if pt else 0
                        if p:
                            self.cxor(p, prod, C[i])
                self.unmul(u, w[k0], prod)
            for k in others:
                self.cxor(W[k][ri], w[k], w[k0])
            self.cmul(self.F.inv(c0), w[k0])
        self.free(prod)

    def scale_inplace(self, x, c, c_inv):
        """x <- c*x in place, given registers c and c_inv = 1/c (1 multiplication)."""
        t = self.word()
        self.mul(c, x, t)
        # x == c_inv * t: clear it
        self.unmul(c_inv, t, x)
        for q0, q1 in zip(x, t):
            self.b.swap(q0, q1)
        self.free(t)
