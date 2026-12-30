# SPDX-License-Identifier: Apache-2.0
r"""Gate-level reversible in-place overwriting circuit for GF(64) -> GF(8) (h=6 <-> h=9)
at strict width Q <= 876 (at r=35: 840 data qubits + <= 36 clean ancillas).

Architecture (never co-stores full D and full F):
  - Named registers:
      P[0..r-1]  (6r bits)  : h=6 prefix (strictly read-only / untouched)
      L[0..r-1]  (6r bits)  : GF(64) locator D(Y) -> exact h=9 (u || d_local)
      N[0..r-1]  (12r bits) : GF(4096) numerator N(Y) -> exact h=9 n_local
      Anc[0..35] (36 bits)  : clean ancilla bank (all restored to |0> at boundary)
  - Phase I   (D-Peel, descending orientation):
      56 fixed-constant synthetic divisions c in GF(64)\GF(8) (ascending c=8..63)
      overwrite L_desc: D(Y) <-> (D_0(Y), c_{m_0}..c_{r-1}) in place using 6-bit
      counter S_cnt (peeled count s = r - m_0), erasing L_desc[d-1] cleanly to 0
      before writing tag c = (u || v).
  - Phase II  (Hybrid Monomial-Newton N-Lift, descending orientation):
      II.1: In-place Euclidean division of N_desc by D_0(Y) (3-bit coeffs -> 24 CCX/pair)
      II.2: 6-layer controlled cyclic rotation aligning R_N with D_0 and Q_N with c
      II.3: In-place descending Monomial -> Newton basis on Q_N
      II.4: In-place Hybrid Newton <-> Partial Fractions (N_0(Y), g_{m_0..r-1})
            using exact 4-step Horner-Lifting modular multiplication (Y+c_j) R mod D_0
            and 72-CCX HMR-verified 12x6 in-place scaling.
  - Phase IIIa (Dual-Segment Reversal Permutation + S_cnt Uncompute):
      Static full reversal (0 gates) + one 6-layer controlled cyclic rotation by S_cnt
      simultaneously reverses [0..m_0-1] and [m_0..r-1] from descending to ascending,
      then uncomputes S_cnt from popcount(u_i != 0).
  - Phase IIIb (u >= 1 Tower Merge -> Bit-for-Bit Exact R6 h=9 Contract):
      Aligned GF(8) newton8 -> mono8 -> labels8 guarded by u != 0, leaving u=0 untouched
      and converting u in {1..7} from sorted leaves to exact R6 h=9 local polynomials.
"""
from contextlib import contextmanager, ExitStack
from functools import lru_cache
from gf64_ops import (
    ExactGateSim, M8, INV8, M64, INV64,
    const_mul64_ops, const_mul64_inv_ops,
    bits_of, anf, matrix_cx_ops, apply_cx,
)


# ---------------------------------------------------------------------------
# Phase IIIb GF(8) tables (aligned tower basis, matching R6 chair/roll.py)
# ---------------------------------------------------------------------------
def _raised8(x, k):
    if x == 0:
        return 0
    t = 1
    for _ in range(k % 7):
        t = M8[t][x]
    return t


def _qzero8(q, x):
    acc = 0
    for c in q:
        acc = M8[acc][x] ^ c
    return acc == 0


def _build_change8():
    transforms = []
    seen = set()
    for mask in range(128):
        roots = [i + 1 for i in range(7) if (mask >> i) & 1]
        q = [1]
        for x in roots:
            q = [a ^ M8[b][x] for a, b in zip(q + [0], [0] + q)]
        inv = sum(1 << (x - 1) for x in range(1, 8) if _qzero8(q, x))
        assert inv == mask
        a = sum(y << (3 * i) for i, y in enumerate(reversed(roots)))
        b = sum(y << (3 * i) for i, y in enumerate(q[1:]))
        assert b not in seen
        seen.add(b)
        transforms.append(a ^ b)
    t = anf(transforms, 7)
    assert t[0] == 0
    return tuple(t)


CHANGE8 = _build_change8()
HITS8 = tuple(anf([0] + [1 << i for i in range(7)], 3))
INV8_ANF = tuple(anf(INV8, 3))
assert INV8_ANF[0] == 0 and INV8_ANF[7] == 0


@lru_cache(None)
def _cxscale8(k):
    return tuple((i, j) for i in range(3) for j in range(3) if (M8[k][1 << i] >> j) & 1)


@lru_cache(None)
def _companion8(c):
    assert 2 <= c < 8
    cols = [_raised8(c, i % 3) << (i // 3 * 3) for i in range(12)]
    ex = matrix_cx_ops(cols, 12)
    local = apply_cx(_raised8(c, 3), ex[::-1])
    assert local in (3, 5)
    for x in range(8):
        t = apply_cx(x, ex[::-1])
        w = ((t << 1) & 7) ^ (local if (t & 4) else 0)
        assert apply_cx(w, ex) == M8[c][x]
    return ex, (1 if local == 3 else 2)


def _ctrl_inv8(mask):
    return sum((((mask & INV8_ANF[i]).bit_count() & 1) << (i - 1)) for i in range(1, 7))


def _prod8_terms(inv):
    out = []
    for base in (0, 3, 6, 9):
        diag = [M8[1 << i][1 << i] for i in range(3)]
        for i in range(3):
            for j in range(i + 1, 3):
                w = M8[1 << i][1 << j]
                diag[i] ^= w
                diag[j] ^= w
                u = (1 << i) | (1 << j)
                out.append((_ctrl_inv8(u) if inv else u, u << base, w << base))
        for i, d in enumerate(diag):
            out.append((_ctrl_inv8(1 << i) if inv else (1 << i), 1 << (i + base), d << base))
    assert len(out) == 24
    return tuple(out)


def _short8_terms():
    out = []
    for base in (0, 3, 6, 9):
        # 2-bit x 3-bit convolution in GF(8)
        for a, b, w in [
            (1, 1, M8[1][1] ^ M8[1][2]),
            (2, 2, M8[2][2] ^ M8[1][2]),
            (3, 3, M8[1][2]),
            (1, 4, M8[1][4]),
            (2, 4, M8[2][4]),
        ]:
            out.append((a, b << base, w << base))
    return tuple(out)


def _compile8(coeff):
    ops = []
    for a, b, c in coeff:
        i, *xs = bits_of(a)
        j, *ys = bits_of(b)
        k, *zs = bits_of(c)
        j += 7
        k += 19
        prep = [(p, i) for p in xs] + [(p + 7, j) for p in ys] + [(k, p + 19) for p in zs]
        ops.append((i, j, k, tuple(prep), tuple(reversed(prep))))
    return tuple(ops)


def _pay8_table(inv):
    basis = INV8_ANF[1:7] if inv else (1, 2, 4)
    tab = [[] for _ in range(12)]
    for i, c in enumerate(basis):
        for j in range(12):
            prod = sum(M8[c][((1 << j) >> b) & 7] << b for b in (0, 3, 6, 9))
            for k in bits_of(prod):
                tab[k].append((i, j))
    return tuple(tuple(row) for row in tab)


PLANS8 = (_compile8(_prod8_terms(False)), _compile8(_prod8_terms(True)), _compile8(_short8_terms()))
PAYS8 = (_pay8_table(False), _pay8_table(True))


# ---------------------------------------------------------------------------
# Complete In-Place Reversible GF(64) -> GF(8) Circuit
# ---------------------------------------------------------------------------
class TowerPeelCircuit(ExactGateSim):
    """Gate-level reversible circuit for GF(64) -> GF(8) (h=6 <-> h=9) on an r-slot group.
    At r=35: 840 data qubits (P:210 + L:210 + N:420) + 36 clean ancillas => Q <= 876.
    """

    def __init__(self, init_L, init_N, n, r, n_clean=36):
        """init_L: list of r lists of 6 ints (ascending tower GF(64) locator D(Y))
           init_N: list of r lists of 12 ints (ascending tower GF(4096) numerator N(Y))
           P (6r bits) is strictly untouched so we account for it in base_live = 24*r.
        """
        assert len(init_L) == r and len(init_N) == r
        assert 1 <= r <= 35
        flat = [b for w in init_L for b in w] + [b for w in init_N for b in w]
        # Account for the 6*r untouched prefix wires P in base_live = 24*r (840 at r=35)!
        super().__init__(flat, n, n_clean=n_clean, base_live=24 * r)
        self.r = r
        self.s_bits = max(1, (r).bit_length())
        self.L = [list(range(6 * i, 6 * (i + 1))) for i in range(r)]
        off = 6 * r
        self.N = [list(range(off + 12 * i, off + 12 * (i + 1))) for i in range(r)]
        # Descending static views (0 gates!)
        self.Ld = list(reversed(self.L))
        self.Nd = list(reversed(self.N))

    def snapshot(self):
        return (
            [[self.v[b] for b in w] for w in self.L],
            [[self.v[b] for b in w] for w in self.N],
        )

    # --- Controlled permutation network (cyclic rotation) ---
    def perm_words(self, words, order, ctrl, rev=False):
        """Apply word permutation out[i] = in[order[i]] via cycle decomposition."""
        m = len(words)
        assert sorted(order) == list(range(m))
        visited = set()
        swaps = []
        for i in range(m):
            if i not in visited:
                j = i
                while order[j] != i:
                    visited.add(j)
                    swaps.append((j, order[j]))
                    j = order[j]
                visited.add(j)
        for a, b in (reversed(swaps) if rev else swaps):
            for wa, wb in zip(words[a], words[b], strict=True):
                self.cswap(ctrl, wa, wb)

    def cyclic_rotate_left_by_reg(self, words, reg, rev=False):
        """In-place cyclic LEFT-rotation of `words` by unsigned integer `reg` (mod len(words)).
        If rev=True, applies exact inverse (cyclic RIGHT-rotation by `reg`).
        """
        m = len(words)
        if m <= 1:
            return
        bits = range(len(reg) - 1, -1, -1) if rev else range(len(reg))
        for b in bits:
            shift = (1 << b) % m
            if shift == 0:
                continue
            order = [(i + shift) % m for i in range(m)]
            self.perm_words(words, order, reg[b], rev=rev)

    # --- Helper: controlled synthetic division of Ld by (Y + c), fixed constant c != 0 ---
    def _synth_div_Ld_const(self, S_cnt, c, ctrl_gate, rev=False):
        """Apply synthetic division Ld[i] ^= act_i * c * Ld[i-1] (and Ld[0] ^= act_0 * c)
        for active prefix i < r - s, gated by `ctrl_gate` (1-bit wire, or None for always-1).
        Uses shared 4-slot block prefix on S_cnt for O(2.75) CCX/slot transition tracking.
        """
        r = self.r
        fwd_ops = const_mul64_ops(c)
        inv_ops = const_mul64_inv_ops(c)
        c_bits = bits_of(c)
        act = self.alloc()
        if not rev:
            # At i=0: act = [s < r] = 1 ^ [s == r]; at i > 0: flip act when s == r - i
            self.x(act)
            items = [(i, r - i) for i in range(r)]
            for i, eq_b in self.iter_eq_const_bits(S_cnt, items):
                self.cx(eq_b, act)
                with ExitStack() as st:
                    g = act if ctrl_gate is None else st.enter_context(self.and_bit(act, ctrl_gate))
                    if i == 0:
                        for b in c_bits:
                            self.cx(g, self.Ld[0][b])
                    else:
                        self.apply_cx_word(self.Ld[i - 1], fwd_ops)
                        for b in range(6):
                            self.ccx(g, self.Ld[i - 1][b], self.Ld[i][b])
                        self.apply_cx_word(self.Ld[i - 1], inv_ops)
            self.eq_const_xor(S_cnt, 0, act)
            self.release(act)
        else:
            self.eq_const_xor(S_cnt, 0, act)
            items = [(i, r - i) for i in range(r - 1, -1, -1)]
            for i, eq_b in self.iter_eq_const_bits(S_cnt, items):
                with ExitStack() as st:
                    g = act if ctrl_gate is None else st.enter_context(self.and_bit(act, ctrl_gate))
                    if i == 0:
                        for b in c_bits:
                            self.cx(g, self.Ld[0][b])
                    else:
                        self.apply_cx_word(self.Ld[i - 1], fwd_ops)
                        for b in range(6):
                            self.ccx(g, self.Ld[i - 1][b], self.Ld[i][b])
                        self.apply_cx_word(self.Ld[i - 1], inv_ops)
                self.cx(eq_b, act)
            self.x(act)
            self.release(act)

    # -----------------------------------------------------------------------
    # PHASE I: In-Place Descending Horner-Lifting D-Peel (56 points c=8..63)
    # -----------------------------------------------------------------------
    def phase1_peel_D(self, S_cnt, rev=False):
        """Forward (rev=False): L_desc: D(Y) -> (D_0(Y), c_{m_0}..c_{r-1}) in descending c order,
        incrementing S_cnt from 0 to s = r - m_0.
        Inverse (rev=True): exact gate-level reversal restoring D(Y) and S_cnt=0.
        """
        r = self.r
        items_last = [(i, r - 1 - i) for i in range(r)]
        items_tag = [(i, r - i) for i in range(r)]
        c_list = list(range(63, 7, -1)) if rev else list(range(8, 64))
        for c in c_list:
            c_bits = bits_of(c)
            hit = self.alloc()
            if not rev:
                # 1. Synthetic division of active D_rem by (Y + c)
                self._synth_div_Ld_const(S_cnt, c, ctrl_gate=None, rev=False)
                # 2. hit ^= OR_{i=0..r-1} ([S_cnt == r-1-i] & [Ld[i] == 0])
                for i, is_last in self.iter_eq_const_bits(S_cnt, items_last):
                    self.ctrl_eq_const_xor(is_last, self.Ld[i], 0, hit)
                # 3. Undo synthetic division ONLY when hit == 0
                self.x(hit)
                self._synth_div_Ld_const(S_cnt, c, ctrl_gate=hit, rev=True)
                self.x(hit)
                # 4. Write tag c into clean zero slot Ld[r-1-s] when hit == 1
                for i, is_last in self.iter_eq_const_bits(S_cnt, items_last):
                    with self.and_bit(is_last, hit) as wr:
                        for b in c_bits:
                            self.cx(wr, self.Ld[i][b])
                # 5. Increment S_cnt += hit
                self.ctrl_inc(hit, S_cnt, sub=False)
                # 6. Uncompute hit from (S_cnt == r - i) & (Ld[i] == c)
                for i, is_tag in self.iter_eq_const_bits(S_cnt, items_tag):
                    self.ctrl_eq_const_xor(is_tag, self.Ld[i], c, hit)
            else:
                # Exact inverse: 6 -> 5 -> 4 -> 3 -> 2 -> 1
                for i, is_tag in self.iter_eq_const_bits(S_cnt, items_tag):
                    self.ctrl_eq_const_xor(is_tag, self.Ld[i], c, hit)
                self.ctrl_inc(hit, S_cnt, sub=True)
                for i, is_last in self.iter_eq_const_bits(S_cnt, items_last):
                    with self.and_bit(is_last, hit) as wr:
                        for b in c_bits:
                            self.cx(wr, self.Ld[i][b])
                self.x(hit)
                self._synth_div_Ld_const(S_cnt, c, ctrl_gate=hit, rev=False)
                self.x(hit)
                for i, is_last in self.iter_eq_const_bits(S_cnt, items_last):
                    self.ctrl_eq_const_xor(is_last, self.Ld[i], 0, hit)
                self._synth_div_Ld_const(S_cnt, c, ctrl_gate=None, rev=True)
            self.release(hit)
        self.mark("phase1_peel_D")

    # -----------------------------------------------------------------------
    # PHASE II: Hybrid Monomial-Newton Lifting on N (N_desc <-> (N_0, g))
    # -----------------------------------------------------------------------
    def _phase2_div_by_D0(self, S_cnt, rev=False):
        """Sub-step II.1: Euclidean division of Nd by D_0 (in descending order).
        Uses 1-bit running step flags k_ok=[k<s] and t_ok=[t<r-s] with block-shared prefixes!
        """
        r = self.r
        k_ok = self.alloc()
        t_ok = self.alloc()
        if not rev:
            # k runs 0..r-2: k_ok = [k < s] starts at [0 < s] = 1 ^ [s == 0], flips at s == k
            self.x(k_ok)
            k_items = [(k, k) for k in range(r - 1)]
            for k, eq_k in self.iter_eq_const_bits(S_cnt, k_items):
                self.cx(eq_k, k_ok)
                # t runs 0..r-2-k: t_ok = [t < r - s] starts at 1 ^ [s == r], flips at s == r - t
                self.x(t_ok)
                t_items = [(t, r - t) for t in range(r - 1 - k)]
                for t, eq_t in self.iter_eq_const_bits(S_cnt, t_items):
                    self.cx(eq_t, t_ok)
                    with self.and_bit(k_ok, t_ok) as en:
                        with ExitStack() as st:
                            a3 = [st.enter_context(self.and_bit(en, self.Ld[t][b])) for b in range(3)]
                            self.mul_12x3_xor(a3, self.Nd[k], self.Nd[k + 1 + t])
                # End of t loop (last t = r-2-k): t_ok == [r-2-k < r-s] == [s < k + 2]
                self.lt_const_xor(S_cnt, k + 2, t_ok)
            # End of k loop (last k = r-2): k_ok == [r-2 < s] == 1 ^ [s < r - 1]
            self.lt_const_xor(S_cnt, r - 1, k_ok)
            self.x(k_ok)
        else:
            # Exact reverse: k runs r-2 down to 0
            self.x(k_ok)
            self.lt_const_xor(S_cnt, r - 1, k_ok)
            k_items = [(k, k) for k in range(r - 2, -1, -1)]
            for k, eq_k in self.iter_eq_const_bits(S_cnt, k_items):
                self.lt_const_xor(S_cnt, k + 2, t_ok)
                t_items = [(t, r - t) for t in range(r - 2 - k, -1, -1)]
                for t, eq_t in self.iter_eq_const_bits(S_cnt, t_items):
                    with self.and_bit(k_ok, t_ok) as en:
                        with ExitStack() as st:
                            a3 = [st.enter_context(self.and_bit(en, self.Ld[t][b])) for b in range(3)]
                            self.mul_12x3_xor(a3, self.Nd[k], self.Nd[k + 1 + t])
                    self.cx(eq_t, t_ok)
                self.x(t_ok)
                self.cx(eq_k, k_ok)
            self.x(k_ok)
        self.release(t_ok)
        self.release(k_ok)

    def _phase2_monomial_to_newton(self, S_cnt, rev=False):
        """Sub-step II.3: Descending Monomial Q_N <-> Newton basis B_tilde on Nd[m_0..r-1].
        Uses 1-bit running flag i_ok = [i >= r - s] updated via block-shared prefix!
        """
        r = self.r
        i_ok = self.alloc()
        if not rev:
            for j in range(r - 1, 0, -1):
                # i runs 0..j-1: i_ok = [i >= r - s] starts at 0, flips to 1 when s == r - i!
                items = [(i, r - i) for i in range(j)]
                for i, eq_i in self.iter_eq_const_bits(S_cnt, items):
                    self.cx(eq_i, i_ok)
                    with ExitStack() as st:
                        c6 = [st.enter_context(self.and_bit(i_ok, self.Ld[j][b])) for b in range(6)]
                        self.mul_12x6_xor(c6, self.Nd[i], self.Nd[i + 1])
                # At end (last i = j-1): i_ok == [j-1 >= r - s] == 1 ^ [s < r - j + 1]
                self.lt_const_xor(S_cnt, r - j + 1, i_ok)
                self.x(i_ok)
        else:
            for j in range(1, r):
                self.x(i_ok)
                self.lt_const_xor(S_cnt, r - j + 1, i_ok)
                items = [(i, r - i) for i in range(j - 1, -1, -1)]
                for i, eq_i in self.iter_eq_const_bits(S_cnt, items):
                    with ExitStack() as st:
                        c6 = [st.enter_context(self.and_bit(i_ok, self.Ld[j][b])) for b in range(6)]
                        self.mul_12x6_xor(c6, self.Nd[i], self.Nd[i + 1])
                    self.cx(eq_i, i_ok)
        self.release(i_ok)

    def _synth_div_D0_by_var(self, S_cnt, j, en_R, rev=False):
        """In-place synthetic division of D_0 (Ld[0..m_0-1]) by (Y + Ld[j]), gated by en_R.
        Uses 1-bit running flag t_ok = [i < m_0] (flips when s == r - i) with block-shared prefix!
        """
        r = self.r
        assert j >= 1
        t_ok = self.alloc()
        if not rev:
            for b in range(6):
                self.ccx(en_R, self.Ld[j][b], self.Ld[0][b])
            if j > 1:
                # Start at i=1: t_ok = [0 < m_0] = 1 ^ [s == r]; at i, flip when s == r - i
                self.x(t_ok)
                self.eq_const_xor(S_cnt, r, t_ok)
                items = [(i, r - i) for i in range(1, j)]
                for i, eq_i in self.iter_eq_const_bits(S_cnt, items):
                    self.cx(eq_i, t_ok)
                    with self.and_bit(en_R, t_ok) as en:
                        with ExitStack() as st:
                            c6 = [st.enter_context(self.and_bit(en, self.Ld[j][b])) for b in range(6)]
                            self.mul64_xor(c6, self.Ld[i - 1], self.Ld[i])
                # End (last i = j-1): t_ok == [j-1 < r - s] == [s < r - j + 1]
                self.lt_const_xor(S_cnt, r - j + 1, t_ok)
        else:
            if j > 1:
                self.lt_const_xor(S_cnt, r - j + 1, t_ok)
                items = [(i, r - i) for i in range(j - 1, 0, -1)]
                for i, eq_i in self.iter_eq_const_bits(S_cnt, items):
                    with self.and_bit(en_R, t_ok) as en:
                        with ExitStack() as st:
                            c6 = [st.enter_context(self.and_bit(en, self.Ld[j][b])) for b in range(6)]
                            self.mul64_xor(c6, self.Ld[i - 1], self.Ld[i])
                    self.cx(eq_i, t_ok)
                self.eq_const_xor(S_cnt, r, t_ok)
                self.x(t_ok)
            for b in range(6):
                self.ccx(en_R, self.Ld[j][b], self.Ld[0][b])
        self.release(t_ok)

    def _rem_mul_linear_mod_D0(self, S_cnt, j, en_R, inv=False):
        """In-place multiplication (inv=False) or division (inv=True) of R(Y) in Nd[0..m_0-1]
        by (Y + Ld[j]) modulo D_0(Y) in Ld[0..m_0-1], gated by en_R = [m_0 > 0] & [j >= m_0].
        Exact 4-step Horner-Lifting factorization with 0 extra polynomial registers!
        """
        r = self.r
        assert j >= 1
        self._synth_div_D0_by_var(S_cnt, j, en_R, rev=False)

        def step_lift():
            if j <= 1:
                return
            t_ok = self.alloc()
            self.x(t_ok)
            self.eq_const_xor(S_cnt, r, t_ok)
            items = [(i, r - i) for i in range(1, j)]
            for i, eq_i in self.iter_eq_const_bits(S_cnt, items):
                self.cx(eq_i, t_ok)
                with self.and_bit(en_R, t_ok) as en:
                    with ExitStack() as st:
                        h6 = [st.enter_context(self.and_bit(en, self.Ld[i - 1][b])) for b in range(6)]
                        self.mul_12x6_xor(h6, self.Nd[0], self.Nd[i])
            self.lt_const_xor(S_cnt, r - j + 1, t_ok)
            self.release(t_ok)

        def step_scale(divide):
            Y_eff = self.alloc(6)
            self.x(Y_eff[0])
            self.cx(en_R, Y_eff[0])
            items = [(i, r - 1 - i) for i in range(j)]
            for i, is_end in self.iter_eq_const_bits(S_cnt, items):
                with self.and_bit(en_R, is_end) as sel:
                    for b in range(6):
                        self.ccx(sel, self.Ld[i][b], Y_eff[b])
            self.scale_12x6_inplace(self.Nd[0], Y_eff, divide=divide)
            for i, is_end in self.iter_eq_const_bits(S_cnt, items):
                with self.and_bit(en_R, is_end) as sel:
                    for b in range(6):
                        self.ccx(sel, self.Ld[i][b], Y_eff[b])
            self.cx(en_R, Y_eff[0])
            self.x(Y_eff[0])
            for b in Y_eff:
                self.release(b)

        def step_shift_left(rev_shift):
            if j <= 1:
                return
            t_ok = self.alloc()
            if not rev_shift:
                # i runs 0..j-2: active iff [i + 1 < r - s] = [s < r - 1 - i], starts at [s < r]
                self.x(t_ok)
                self.eq_const_xor(S_cnt, r, t_ok)
                items = [(i, r - 1 - i) for i in range(j - 1)]
                for i, eq_i in self.iter_eq_const_bits(S_cnt, items):
                    self.cx(eq_i, t_ok)
                    with self.and_bit(en_R, t_ok) as en:
                        for b in range(12):
                            self.cswap(en, self.Nd[i][b], self.Nd[i + 1][b])
                # End (last i = j-2): t_ok == [s < r - j + 1]
                self.lt_const_xor(S_cnt, r - j + 1, t_ok)
            else:
                self.lt_const_xor(S_cnt, r - j + 1, t_ok)
                items = [(i, r - 1 - i) for i in range(j - 2, -1, -1)]
                for i, eq_i in self.iter_eq_const_bits(S_cnt, items):
                    with self.and_bit(en_R, t_ok) as en:
                        for b in range(12):
                            self.cswap(en, self.Nd[i][b], self.Nd[i + 1][b])
                    self.cx(eq_i, t_ok)
                self.eq_const_xor(S_cnt, r, t_ok)
                self.x(t_ok)
            self.release(t_ok)

        def step_shear(rev_shear):
            if j <= 1:
                return
            t_ok = self.alloc()
            if not rev_shear:
                # i runs j-1 down to 1: t_ok = [i < m_0] = [s < r - i]
                self.lt_const_xor(S_cnt, r - j + 1, t_ok)
                items = [(i, r - i) for i in range(j - 1, 0, -1)]
                for i, eq_i in self.iter_eq_const_bits(S_cnt, items):
                    with self.and_bit(en_R, t_ok) as en:
                        with ExitStack() as st:
                            c6 = [st.enter_context(self.and_bit(en, self.Ld[j][b])) for b in range(6)]
                            self.mul_12x6_xor(c6, self.Nd[i - 1], self.Nd[i])
                    self.cx(eq_i, t_ok)
                self.eq_const_xor(S_cnt, r, t_ok)
                self.x(t_ok)
            else:
                self.x(t_ok)
                self.eq_const_xor(S_cnt, r, t_ok)
                items = [(i, r - i) for i in range(1, j)]
                for i, eq_i in self.iter_eq_const_bits(S_cnt, items):
                    self.cx(eq_i, t_ok)
                    with self.and_bit(en_R, t_ok) as en:
                        with ExitStack() as st:
                            c6 = [st.enter_context(self.and_bit(en, self.Ld[j][b])) for b in range(6)]
                            self.mul_12x6_xor(c6, self.Nd[i - 1], self.Nd[i])
                self.lt_const_xor(S_cnt, r - j + 1, t_ok)
            self.release(t_ok)

        if not inv:
            # Merge: lift -> scale(mul) -> shift_left -> shear
            step_lift()
            step_scale(divide=False)
            step_shift_left(rev_shift=False)
            step_shear(rev_shear=False)
        else:
            # Split (exact inverse): undo shear -> undo shift_left -> scale(div) -> undo lift
            step_shear(rev_shear=True)
            step_shift_left(rev_shift=True)
            step_scale(divide=True)
            step_lift()

        # Restore D_0(Y) in-place on Ld[0..m_0-1]
        self._synth_div_D0_by_var(S_cnt, j, en_R, rev=True)

    def _phase2_hybrid_newton(self, S_cnt, split=True):
        """Sub-step II.4: Hybrid Newton (R_N, beta_tilde) <-> Partial Fractions (N_0, g_{m_0..r-1}).
        split=True (forward h=6->h=9): j = 0 .. r-1.
        split=False (inverse h=9->h=6): j = r-1 .. 0.
        """
        r = self.r
        j_range = range(r) if split else range(r - 1, -1, -1)
        j_ok = self.alloc()
        m0_nz = self.alloc()
        # m0_nz = [m_0 > 0] = [s < r] = 1 ^ [s == r]
        self.x(m0_nz)
        self.eq_const_xor(S_cnt, r, m0_nz)
        for j in j_range:
            # j_ok = [j >= m_0] = 1 ^ [s < r - j]
            self.x(j_ok)
            self.lt_const_xor(S_cnt, r - j, j_ok)

            def do_newton_part(is_split):
                k_range = range(r - 1, j, -1) if is_split else range(j + 1, r)
                for k in k_range:
                    if not is_split:
                        for b in range(12):
                            self.ccx(j_ok, self.Nd[k][b], self.Nd[k - 1][b])
                    # Scale Nd[k] by (Ld[k] ^ Ld[j]) when j_ok == 1, else 1
                    Y_eff = self.alloc(6)
                    self.x(Y_eff[0])
                    self.cx(j_ok, Y_eff[0])
                    for b in range(6):
                        self.cx(self.Ld[j][b], self.Ld[k][b])
                        self.ccx(j_ok, self.Ld[k][b], Y_eff[b])
                        self.cx(self.Ld[j][b], self.Ld[k][b])
                    self.scale_12x6_inplace(self.Nd[k], Y_eff, divide=is_split)
                    for b in range(6):
                        self.cx(self.Ld[j][b], self.Ld[k][b])
                        self.ccx(j_ok, self.Ld[k][b], Y_eff[b])
                        self.cx(self.Ld[j][b], self.Ld[k][b])
                    self.cx(j_ok, Y_eff[0])
                    self.x(Y_eff[0])
                    for b in Y_eff:
                        self.release(b)
                    if is_split:
                        for b in range(12):
                            self.ccx(j_ok, self.Nd[k][b], self.Nd[k - 1][b])

            def do_boundary():
                if j == 0:
                    return
                with self.and_bit(m0_nz, j_ok) as en_R:
                    for b in range(12):
                        self.ccx(en_R, self.Nd[0][b], self.Nd[r - 1][b])

            def do_rem_part(is_split):
                if j == 0:
                    return
                with self.and_bit(m0_nz, j_ok) as en_R:
                    self._rem_mul_linear_mod_D0(S_cnt, j, en_R, inv=is_split)

            if split:
                do_rem_part(True)
                do_boundary()
                do_newton_part(True)
            else:
                do_newton_part(False)
                do_boundary()
                do_rem_part(False)

            self.lt_const_xor(S_cnt, r - j, j_ok)
            self.x(j_ok)
        self.eq_const_xor(S_cnt, r, m0_nz)
        self.x(m0_nz)
        self.release(m0_nz)
        self.release(j_ok)

    def phase2_lift_N(self, S_cnt, rev=False):
        if not rev:
            self._phase2_div_by_D0(S_cnt, rev=False)
            self.cyclic_rotate_left_by_reg(self.Nd, S_cnt, rev=False)
            self._phase2_monomial_to_newton(S_cnt, rev=False)
            self._phase2_hybrid_newton(S_cnt, split=True)
        else:
            self._phase2_hybrid_newton(S_cnt, split=False)
            self._phase2_monomial_to_newton(S_cnt, rev=True)
            self.cyclic_rotate_left_by_reg(self.Nd, S_cnt, rev=True)
            self._phase2_div_by_D0(S_cnt, rev=True)
        self.mark("phase2_lift_N")

    # -----------------------------------------------------------------------
    # PHASE IIIa: Simultaneous Dual-Segment Reversal + S_cnt Uncompute
    # -----------------------------------------------------------------------
    def phase3a_align_and_clear(self, S_cnt, rev=False):
        """Forward (rev=False):
          1. Static full reversal (Ld -> L, Nd -> N, 0 gates)
          2. Cyclic LEFT-rotation of L and N by S_cnt -> both [0..m_0-1] and [m_0..r-1]
             simultaneously become ascending!
          3. Uncompute S_cnt from popcount(L[i][3:6] != 0).
        Inverse (rev=True): exact reversal restoring S_cnt and descending alignment.
        """
        r = self.r
        if not rev:
            self.cyclic_rotate_left_by_reg(self.L, S_cnt, rev=False)
            self.cyclic_rotate_left_by_reg(self.N, S_cnt, rev=False)
            nz = self.alloc()
            for i in range(r):
                self.or_bits_xor(self.L[i][3:6], nz)
                self.ctrl_inc(nz, S_cnt, sub=True)
                self.or_bits_xor(self.L[i][3:6], nz)
            self.release(nz)
        else:
            nz = self.alloc()
            for i in range(r - 1, -1, -1):
                self.or_bits_xor(self.L[i][3:6], nz)
                self.ctrl_inc(nz, S_cnt, sub=False)
                self.or_bits_xor(self.L[i][3:6], nz)
            self.release(nz)
            self.cyclic_rotate_left_by_reg(self.N, S_cnt, rev=True)
            self.cyclic_rotate_left_by_reg(self.L, S_cnt, rev=True)
        self.mark("phase3a_align_clear")

    # -----------------------------------------------------------------------
    # PHASE IIIb: u >= 1 Tower Merge (exact R6 h=9 contract, roll.py style)
    # -----------------------------------------------------------------------
    def _bound_nz(self, i, old=None):
        """Compute/uncompute 1-bit flag: (L[i][3:6] == L[i+1][3:6]) & (L[i][3:6] != 0).
        Uses only 3-bit sub-prefix u (not 9-bit full prefix), strictly <= 5 CCX!
        """
        assert 0 <= i < self.r - 1
        a, b = self.L[i][3:6], self.L[i + 1][3:6]
        # Compute diff b <- a ^ b, then ~(a==0) & (b==0)
        for x, y in zip(a, b, strict=True):
            self.cx(x, y)
            self.x(y)
        with ExitStack() as st:
            t0 = st.enter_context(self.and_bit(b[0], b[1]))
            eq_ab = st.enter_context(self.and_bit(t0, b[2]))
            nz = self.alloc()
            self.or_bits_xor(a, nz)
            if old is None:
                f = self.alloc()
                self.ccx(eq_ab, nz, f)
            else:
                self.remove_and(old, eq_ab, nz)
                f = None
            self.or_bits_xor(a, nz)
            self.release(nz)
        for x, y in zip(a, b, strict=True):
            self.x(y)
            self.cx(x, y)
        return f

    def _end_nz(self, t, old=None):
        """Compute/uncompute 1-bit flag: (u[t] != 0) & ((t == r-1) | (u[t] != u[t+1]))."""
        a = self.L[t][3:6]
        if t == self.r - 1:
            if old is None:
                f = self.alloc()
                self.or_bits_xor(a, f)
                return f
            self.or_bits_xor(a, old)
            self.release(old)
            return None
        b = self.L[t + 1][3:6]
        for x, y in zip(a, b, strict=True):
            self.cx(x, y)
            self.x(y)
        with ExitStack() as st:
            t0 = st.enter_context(self.and_bit(b[0], b[1]))
            eq_ab = st.enter_context(self.and_bit(t0, b[2]))
            self.x(eq_ab)  # neq_ab
            nz = self.alloc()
            self.or_bits_xor(a, nz)
            if old is None:
                f = self.alloc()
                self.ccx(neq_ab := eq_ab, nz, f)
            else:
                self.remove_and(old, eq_ab, nz)
                f = None
            self.or_bits_xor(a, nz)
            self.release(nz)
            self.x(eq_ab)
        for x, y in zip(a, b, strict=True):
            self.x(y)
            self.cx(x, y)
        return f

    def _sweep_nz(self, split, from_right, limit):
        r = self.r
        points = list(range(1, r)) if from_right else list(range(r - 2, -1, -1))
        saved = {}
        for p in (reversed(points) if split else points):
            v = (
                list(range(p - 1, max(-1, p - 1 - limit), -1))
                if from_right
                else list(range(p, min(r - 1, p + limit)))
            )
            for old in list(saved):
                if old not in v:
                    self._bound_nz(old, saved.pop(old))
            for q in v:
                if q not in saved:
                    saved[q] = self._bound_nz(q)
            with ExitStack() as st:
                h = [saved[v[0]]]
                for q in v[1:]:
                    h.append(st.enter_context(self.and_bit(h[-1], saved[q])))
                idx = list(range(1, len(h) + 1))
                for d in (reversed(idx) if split else idx):
                    i, j = (p - d, p) if from_right else (p, p + d)
                    yield i, j, h[d - 1]
        for q in saved:
            self._bound_nz(q, saved[q])

    def _controlled_const8(self, w, c, ctrl, rev):
        ex, tap = _companion8(c)
        for i, j in ex[::-1]:
            self.cx(w[i], w[j])
        for k in (0, 3, 6, 9):
            def fix():
                self.ccx(ctrl, w[k], w[k + tap])
            if rev:
                fix()
            for j in ((1, 2) if rev else (2, 1)):
                self.cswap(ctrl, w[k + j - 1], w[k + j])
            if not rev:
                fix()
        for i, j in ex:
            self.cx(w[i], w[j])

    def _linear_prod8(self, ctrl, x, y, inv=False):
        W = list(ctrl) + [None] * (7 - len(ctrl)) + list(x) + list(y)
        plan = PLANS8[2 if len(ctrl) == 2 else int(inv)]
        for i, j, k, prep, undo in plan:
            for a, b in prep:
                self.cx(W[a], W[b])
            self.ccx(W[i], W[j], W[k])
            for a, b in undo:
                self.cx(W[a], W[b])

    def _paid_transfer8(self, i, d, split):
        x = self.N[i]
        y = self.alloc(12)
        with ExitStack() as st:
            w = {1: d[0], 2: d[1], 4: d[2]}
            for m in (3, 5, 6):
                low = m & -m
                w[m] = st.enter_context(self.and_bit(w[low], w[m ^ low]))
            mons = [w[k] for k in range(1, 7)]
            self._linear_prod8(mons if split else d, x, y, inv=split)
            self.swap_words_cx(x, y)
            u = d if split else mons
            for z, t in zip(y, PAYS8[int(not split)], strict=True):
                self.measure(z)
                for k, l in t:
                    self.pay(u[k], x[l])
                self.finish_measure()

    @contextmanager
    def _cond_bits8(self, i, j, e, delta=True):
        a, b = self.L[i][:3], self.L[j][:3]
        t = self.alloc(3)

        def tr():
            if delta:
                for z in range(3):
                    self.cx(b[z], a[z])
                self.x(a[0])

        tr()
        for z in range(3):
            self.ccx(e, a[z], t[z])
        tr()
        if delta:
            self.x(t[0])
        yield t
        if delta:
            self.x(t[0])
        tr()
        for z in range(3):
            self.remove_and(t[z], e, a[z])
        tr()

    def _add_scaled12(self, z, w, ctrl):
        for a, b in zip(z, w, strict=True):
            self.ccx(ctrl, a, b)

    def _lookup8(self, bits, targets, coeffs):
        n = len(bits)
        lim = len(targets)
        mask_lim = (1 << lim) - 1
        need = set()
        for m, c in enumerate(coeffs):
            if (c & mask_lim) == 0:
                continue
            u = m
            while u:
                need.add(u)
                u ^= 1 << (u.bit_length() - 1)

        def walk(mask, w, j):
            y = coeffs[mask] & mask_lim
            while y:
                bit = y & -y
                self.cx(w, targets[bit.bit_length() - 1])
                y ^= bit
            for i in range(j, n):
                s = mask | (1 << i)
                if s in need:
                    with self.and_bit(w, bits[i]) as a:
                        walk(s, a, i + 1)

        for i, b in enumerate(bits):
            if (1 << i) in need:
                walk(1 << i, b, i + 1)

    def _from_roots8(self, d, ctrl, out_bits):
        with ExitStack() as st:
            e = ctrl[0]
            for j, root in enumerate(d):
                if j:
                    e = st.enter_context(self.and_bit(e, ctrl[j]))
                with ExitStack() as tmp:
                    u = [tmp.enter_context(self.and_bit(e, b)) for b in root]
                    self._lookup8(u, out_bits, HITS8)

    def _from_coeffs8(self, d, ctrl, out_bits):
        k = len(d)
        h = [ctrl[0]]
        for j in range(1, k):
            t = self.alloc()
            self.ccx(h[-1], ctrl[j], t)
            h.append(t)
        z = [None] * k
        for j in range(k - 1, -1, -1):
            z[j] = self.alloc(3)
            for x, y in zip(d[j], z[j]):
                self.ccx(h[j], x, y)
            if j:
                self.remove_and(h.pop(), h[j - 1], ctrl[j])
        for x in range(1, 8):
            def form():
                for j, u in enumerate(z[1:], 1):
                    for i, m in _cxscale8(_raised8(x, -j)):
                        self.cx(u[i], z[0][m])
                for i in range(3):
                    if not ((x >> i) & 1):
                        self.x(z[0][i])
            form()
            with self.and_bit(z[0][0], z[0][1]) as t:
                self.ccx(t, z[0][2], out_bits[x - 1])
            form()
        with ExitStack() as st:
            e = ctrl[0]
            for j in range(k):
                if j:
                    e = st.enter_context(self.and_bit(e, ctrl[j]))
                for x, y in zip(d[j], z[j]):
                    self.remove_and(y, e, x)

    def _labels8_nz(self, split):
        """u >= 1 locator conversion (leaves <-> local h=9 polynomials) with peak <= 36 ancillas."""
        r = self.r
        eq = {}  # stores eq[i] = _bound_nz(i) for i in [t-6 .. t-1] (at most 6 bits during t!)
        for t in range(r):
            h0 = self._end_nz(t)
            k = min(t + 1, 7)
            d = [self.L[t - j][:3] for j in range(k)]
            h = [h0] + [eq[t - j] for j in range(1, k)]
            out_bits = self.alloc(7)
            first, last = (self._from_coeffs8, self._from_roots8) if split else (self._from_roots8, self._from_coeffs8)
            first(d, h, out_bits)
            self._lookup8(out_bits, [b for v in d for b in v], CHANGE8)
            last(d, h, out_bits)
            for y in out_bits:
                self.release(y)
            self._end_nz(t, h0)
            if t >= 6:
                self._bound_nz(t - 6, eq.pop(t - 6))
            if t < r - 1:
                eq[t] = self._bound_nz(t)
        for i in sorted(eq):
            self._bound_nz(i, eq[i])

    def _newton8_nz(self, split):
        c67 = M8[7][INV8[6]]
        for i, j, e in self._sweep_nz(split, True, 7):
            if not split:
                self._add_scaled12(self.N[i], self.N[i + 1], e)
            if j - i == 7:
                self._controlled_const8(self.N[i], 7, e, split)
            elif j - i == 6:
                if not split:
                    self._controlled_const8(self.N[i], 6, e, False)
                self.cx(self.L[i][0], self.L[j][0])
                with self.and_bit(e, self.L[j][0]) as bit:
                    self._controlled_const8(self.N[i], c67, bit, split)
                self.cx(self.L[i][0], self.L[j][0])
                if split:
                    self._controlled_const8(self.N[i], 6, e, True)
            else:
                with self._cond_bits8(i, j, e) as d:
                    self._paid_transfer8(i, d, split)
            if split:
                self._add_scaled12(self.N[i], self.N[i + 1], e)

    def _mono8_nz(self, split):
        for i, j, e in self._sweep_nz(split, False, 6):
            if j - i == 6:
                with self.and_bit(e, self.L[i][0]) as bit:
                    self._add_scaled12(self.N[j], self.N[j - 1], bit)
            else:
                with ExitStack() as st:
                    d = [st.enter_context(self.and_bit(e, u)) for u in self.L[i][:2 if j - i >= 4 else 3]]
                    self._linear_prod8(d, self.N[j], self.N[j - 1])

    def phase3b_tower_merge_nz(self, rev=False):
        """Forward (rev=False): merge u >= 1 sorted leaves -> exact R6 h=9 polynomials.
        Inverse (rev=True): split u >= 1 exact R6 h=9 polynomials -> sorted leaves.
        """
        if not rev:
            self._newton8_nz(split=False)
            self._mono8_nz(split=False)
            self._labels8_nz(split=False)
        else:
            self._labels8_nz(split=True)
            self._mono8_nz(split=True)
            self._newton8_nz(split=True)
        self.mark("phase3b_h9_merge_nz")

    # -----------------------------------------------------------------------
    # Top-level Forward (h=6 -> h=9) and Exact Inverse (h=9 -> h=6)
    # -----------------------------------------------------------------------
    def run_h6_to_h9(self, include_h9_merge=True):
        S_cnt = self.alloc(self.s_bits)
        self.phase1_peel_D(S_cnt, rev=False)
        self.phase2_lift_N(S_cnt, rev=False)
        self.phase3a_align_and_clear(S_cnt, rev=False)
        for b in S_cnt:
            self.release(b)
        if include_h9_merge:
            self.phase3b_tower_merge_nz(rev=False)
        return self.snapshot(), self.stats()

    def run_h9_to_h6(self, include_h9_merge=True):
        if include_h9_merge:
            self.phase3b_tower_merge_nz(rev=True)
        S_cnt = self.alloc(self.s_bits)
        self.phase3a_align_and_clear(S_cnt, rev=True)
        self.phase2_lift_N(S_cnt, rev=True)
        self.phase1_peel_D(S_cnt, rev=True)
        for b in S_cnt:
            self.release(b)
        return self.snapshot(), self.stats()
