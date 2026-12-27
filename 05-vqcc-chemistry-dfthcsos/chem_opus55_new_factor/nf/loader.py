# SPDX-License-Identifier: Apache-2.0
"""Full-XOR ANGLE_k loader compiler (written from scratch, Apache-2.0).

Circuit k realizes |a>|z> -> |a>|z XOR delta_k(a)> for EVERY target word z
(not only the sequentially reachable one), with clean workspace and no phase.

Construction ("bilinear high x low with paired products")
--------------------------------------------------------
Split the address a = h * 2^t + l (l = t low bits, h = high bits) and write
every output bit as its algebraic normal form in the low bits,

    f_o(h, l) = XOR_m  l^m * H_{m,o}(h),       m subset of the t low bits,

and every H_{m,o} in the monomial basis of the high bits on the valid,
down-closed range h in [0, M).  Then
* high-only terms (m = {}) are CNOTs from cached high monomials,
* low-only terms are CNOTs from cached low monomials,
* every other term is a product.  Two slots m, m' share one Toffoli:
      (A + l^m')(B + l^m) = A l^m + B l^m' + A B + l^(m|m'),
  the side terms A B (high-only) and l^(m|m') (low-only) are cancelled by
  free CNOTs.  For each slot pair the products are a GF(2) basis of the
  per-output vectors (H_{m,o}, H_{m',o}).
Every AND is uncomputed by measurement (HMR + classically conditioned CZ),
which costs no Toffoli.

Toffoli count = #low monomials(deg>=2) + #high monomials(deg>=2) + #products.
"""
from __future__ import annotations

from math import ceil

import numpy as np

SELECTION = "selection"


def word_register(j: int) -> str:
    return f"word_{j}"


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def batch_deltas(words: np.ndarray, J: int) -> np.ndarray:
    """(K, A, J) XOR-delta tables of the ANGLE_k family (zero padded)."""
    words = np.asarray(words, dtype=np.int64)
    A, T = words.shape
    K = max(1, ceil(T / J))
    pad = np.zeros((A, K * J), dtype=np.int64)
    pad[:, :T] = words
    b = pad.reshape(A, K, J).transpose(1, 0, 2)
    d = b.copy()
    d[1:] ^= b[:-1]
    return d


def output_bits(delta: np.ndarray, brot: int) -> np.ndarray:
    """(A, J*brot) bit matrix, output index o = j*brot + bit."""
    A, J = delta.shape
    out = np.zeros((A, J * brot), dtype=np.uint8)
    for j in range(J):
        for b in range(brot):
            out[:, j * brot + b] = (delta[:, j] >> b) & 1
    return out


def mobius_down(T: np.ndarray, nbits: int) -> np.ndarray:
    """GF(2) Moebius transform along axis 0 (index = bitmask), in place copy.

    Valid on any down-closed index range [0, M) padded with zeros to 2^nbits.
    """
    T = T.copy()
    size = T.shape[0]
    for k in range(nbits):
        bit = 1 << k
        for x in range(size):
            if x & bit:
                T[x] ^= T[x ^ bit]
    return T


# ---------------------------------------------------------------------------
# GF(2) helpers on uint8 bit matrices
# ---------------------------------------------------------------------------


def gf2_basis(V: np.ndarray):
    """Rows of V (r x n uint8). Returns (basis_rows_idx, comb) with
    V[i] = XOR_{j in comb[i]} V[basis_rows_idx[j]]."""
    r, n = V.shape
    piv_rows = []     # reduced rows
    piv_cols = []
    piv_comb = []     # each reduced row as combination (bitset over original basis indices)
    basis = []
    comb = []
    for i in range(r):
        v = V[i].copy()
        c = 0
        for pr, pc, pcomb in zip(piv_rows, piv_cols, piv_comb):
            if v[pc]:
                v ^= pr
                c ^= pcomb
        nz = np.flatnonzero(v)
        if len(nz) == 0:
            comb.append(c)
        else:
            j = len(basis)
            basis.append(i)
            piv_rows.append(v)
            piv_cols.append(int(nz[0]))
            piv_comb.append(c ^ (1 << j))
            comb.append(1 << j)
    # comb[i] is a bitmask over basis indices (V[i] = XOR basis rows)
    # Note: for dependent rows the reduction expresses V[i] via reduced rows,
    # whose combos are tracked in terms of basis indices.
    return basis, comb


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------


class LoaderPlan:
    def __init__(self, delta: np.ndarray, brot: int, t: int = 4, pairing=None):
        delta = np.asarray(delta, dtype=np.int64)
        self.A, self.J = delta.shape
        self.brot = brot
        self.n = max(1, (self.A - 1).bit_length())
        self.t = t = min(t, self.n)
        self.nh = self.n - t
        self.M = (self.A + (1 << t) - 1) >> t
        self.nout = self.J * brot
        bits = output_bits(delta, brot)                     # A x nout
        L = 1 << t
        F = np.zeros((self.M * L, self.nout), dtype=np.uint8)
        F[:self.A] = bits                                   # don't-cares = 0
        F = F.reshape(self.M, L, self.nout)
        G = mobius_down(F.transpose(1, 0, 2), t)            # (L, M, nout) low ANF
        Hpad = np.zeros((L, 1 << self.nh, self.nout), dtype=np.uint8)
        Hpad[:, :self.M] = G
        C = mobius_down(Hpad.transpose(1, 0, 2), self.nh)   # (2^nh, L, nout)
        self.C = C[:self.M].transpose(1, 0, 2).copy()       # (L, M, nout): coef of l^m h^S
        self._plan(pairing)

    def _plan(self, pairing):
        L = 1 << self.t
        M = self.M
        slots = list(range(1, L))
        if pairing is None:
            pairing = [(slots[i], slots[i + 1]) for i in range(0, len(slots) - 1, 2)]
            if len(slots) % 2:
                pairing.append((slots[-1], None))
        self.pairing = pairing
        # side terms per output
        self.high_side = self.C[0].T.copy()                 # (nout, M): m = {} slot incl. constant
        self.low_side = np.zeros((self.nout, L), dtype=np.uint8)
        for m in range(1, L):
            self.low_side[:, m] ^= self.C[m, 0, :]          # S = 0 (constant-in-h) parts
        self.products = []   # (m, A_coef(M) or None, m2, B_coef or None, outputs list)
        for (m, m2) in pairing:
            if m2 is None:
                V = self.C[m, :, :].T.copy()                # nout x M
                V[:, 0] = 0
                basis, comb = gf2_basis(V)
                for j, bi in enumerate(basis):
                    outs = [o for o in range(self.nout) if (comb[o] >> j) & 1]
                    self.products.append((m, V[bi].copy(), None, None, outs))
                continue
            Va = self.C[m].T.copy()
            Vb = self.C[m2].T.copy()
            Va[:, 0] = 0
            Vb[:, 0] = 0
            V = np.concatenate([Va, Vb], axis=1)
            basis, comb = gf2_basis(V)
            for j, bi in enumerate(basis):
                outs = [o for o in range(self.nout) if (comb[o] >> j) & 1]
                a, b = Va[bi].copy(), Vb[bi].copy()
                if not a.any():
                    self.products.append((m2, b, None, None, outs))
                elif not b.any():
                    self.products.append((m, a, None, None, outs))
                else:
                    self.products.append((m, a, m2, b, outs))
                    # side terms: A*B (high-only) and l^(m|m2) (low-only)
                    ab = self.high_product_coef(a, b)
                    for o in outs:
                        self.high_side[o] ^= ab
                        self.low_side[o, m | m2] ^= 1

    def high_values(self, coef: np.ndarray) -> np.ndarray:
        """Truth table on h in [0, M) of a monomial-coefficient vector."""
        nh = self.nh
        tab = np.zeros(1 << nh, dtype=np.uint8)
        tab[:self.M] = coef
        # inverse Moebius == Moebius over GF(2)
        return mobius_down(tab, nh)[:self.M]

    def high_product_coef(self, a, b):
        va, vb = self.high_values(a), self.high_values(b)
        tab = np.zeros(1 << self.nh, dtype=np.uint8)
        tab[:self.M] = va & vb
        return mobius_down(tab, self.nh)[:self.M]

    # cost model -------------------------------------------------------------
    def needed_high_monomials(self):
        need = np.zeros(self.M, dtype=bool)
        for (m, a, m2, b, outs) in self.products:
            need |= a.astype(bool)
            if b is not None:
                need |= b.astype(bool)
        need |= self.high_side.any(axis=0)
        # close downward along the top-bit chain used to build them
        S_all = np.flatnonzero(need)
        closed = set()
        for S in S_all:
            x = int(S)
            while bin(x).count("1") >= 2 and x not in closed:
                closed.add(x)
                x ^= 1 << (x.bit_length() - 1)
        return sorted(closed)

    def needed_low_monomials(self):
        L = 1 << self.t
        need = set()
        for (m, a, m2, b, outs) in self.products:
            need.add(m)
            if m2 is not None:
                need.add(m2)
        need |= set(int(m) for m in np.flatnonzero(self.low_side.any(axis=0)))
        closed = set()
        for m in need:
            x = m
            while bin(x).count("1") >= 2 and x not in closed:
                closed.add(x)
                x ^= 1 << (x.bit_length() - 1)
        return sorted(closed)

    def toffoli(self):
        return len(self.needed_low_monomials()) + len(self.needed_high_monomials()) + len(self.products)

    def work_qubits(self):
        return len(self.needed_low_monomials()) + len(self.needed_high_monomials()) + 3


# ---------------------------------------------------------------------------
# Emission (kickmix)
# ---------------------------------------------------------------------------


def emit(plan: LoaderPlan):
    import kickmix as km

    bld = km.CircuitBuilder()
    sel = bld.create_quantum_register(plan.n, SELECTION)
    words = [bld.create_quantum_register(plan.brot, word_register(j)) for j in range(plan.J)]
    outq = [words[o // plan.brot][o % plan.brot] for o in range(plan.nout)]
    t = plan.t
    low_wire = {}
    for k in range(t):
        low_wire[1 << k] = sel[k]
    high_bit = {}
    for k in range(plan.nh):
        high_bit[1 << k] = sel[t + k]
    low_list = plan.needed_low_monomials()
    high_list = plan.needed_high_monomials()
    lw = bld.alloc_qubits(len(low_list)) if low_list else []
    hw = bld.alloc_qubits(len(high_list)) if high_list else []
    created_low, created_high = [], []
    # low monomials (increasing popcount so parents exist)
    for i, m in enumerate(sorted(low_list, key=lambda x: (bin(x).count("1"), x))):
        top = 1 << (m.bit_length() - 1)
        parent = m ^ top
        q = lw[i]
        bld.init_and(low_wire[parent], low_wire[top], q)
        low_wire[m] = q
        created_low.append((low_wire[parent], low_wire[top], q))
    high_wire = dict(high_bit)
    for i, S in enumerate(sorted(high_list, key=lambda x: (bin(x).count("1"), x))):
        top = 1 << (S.bit_length() - 1)
        parent = S ^ top
        q = hw[i]
        bld.init_and(high_wire[parent], high_wire[top], q)
        high_wire[S] = q
        created_high.append((high_wire[parent], high_wire[top], q))
    acc1, acc2, tgt = bld.alloc_qubits(3)
    cur1 = np.zeros(plan.M, dtype=np.uint8)
    cur2 = np.zeros(plan.M, dtype=np.uint8)
    lowc1, lowc2 = 0, 0

    def set_acc(acc, cur, coef, lowm, lowcur):
        diff = np.flatnonzero(cur ^ coef)
        for S in diff:
            if S == 0:
                bld.x(acc)
            else:
                bld.cx(high_wire[int(S)], acc)
        if lowm != lowcur:
            if lowcur:
                bld.cx(low_wire[lowcur], acc)
            if lowm:
                bld.cx(low_wire[lowm], acc)
        return coef.copy(), lowm

    for (m, a, m2, b, outs) in plan.products:
        if m2 is None:
            # single product: a(h) * l^m
            cur1, lowc1 = set_acc(acc1, cur1, a, 0, lowc1)
            bld.init_and(acc1, low_wire[m], tgt)
            for o in outs:
                bld.cx(tgt, outq[o])
            bld.del_and(acc1, low_wire[m], tgt)
        else:
            cur1, lowc1 = set_acc(acc1, cur1, a, m2, lowc1)
            cur2, lowc2 = set_acc(acc2, cur2, b, m, lowc2)
            bld.init_and(acc1, acc2, tgt)
            for o in outs:
                bld.cx(tgt, outq[o])
            bld.del_and(acc1, acc2, tgt)
    # clear accumulators
    cur1, lowc1 = set_acc(acc1, cur1, np.zeros(plan.M, dtype=np.uint8), 0, lowc1)
    cur2, lowc2 = set_acc(acc2, cur2, np.zeros(plan.M, dtype=np.uint8), 0, lowc2)
    # direct high-only and low-only terms
    for o in range(plan.nout):
        for S in np.flatnonzero(plan.high_side[o]):
            if S == 0:
                bld.x(outq[o])
            else:
                bld.cx(high_wire[int(S)], outq[o])
        for m in np.flatnonzero(plan.low_side[o]):
            if m:
                bld.cx(low_wire[int(m)], outq[o])
    # uncompute monomials (reverse creation order)
    for c1, c2, q in reversed(created_high):
        bld.del_and(c1, c2, q)
    for c1, c2, q in reversed(created_low):
        bld.del_and(c1, c2, q)
    return bld.finish_circuit()


def compile_family(words: np.ndarray, brot: int, J: int, t: int = 4):
    plans = [LoaderPlan(d, brot, t=t) for d in batch_deltas(words, J)]
    return plans, [emit(p) for p in plans]
