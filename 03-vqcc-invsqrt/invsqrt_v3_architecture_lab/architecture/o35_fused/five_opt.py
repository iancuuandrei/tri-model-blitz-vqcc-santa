# SPDX-License-Identifier: Apache-2.0
"""Production Q35 zero-LUT fused FIVE module for Google VQCC InvSqrt (m=6, F1=5, F2=1, Q=35).

Computes the low half of P -> U with ZERO LUTs by fusing the folded square (nh=5) and an
algebraic 3.13M-verified cubic directly into narrow in-place Astra #69 carry-save rows:

  Input  (29 live + 6 clean = 35):
    - L[0..L_bits-1]  : P[0..L_bits-1] (updated in-place to L_out = (L + H(T)) mod 2^L_bits)
    - T[0..B-1]       : P[L_bits..19]  (untouched on exit, ready for o35_lift!)
    - v[0..5], k[0..2]: untouched
    - c.free          : >= 6 clean |0> wires

  Output (31..32 live + 3..4 clean = 35):
    - L[0..L_bits-1]  : L_out = (L + H(T)) mod 2^L_bits
    - carry[0..cb-1]  : ((L + H(T)) >> L_bits) mod 2^cb  (C mod 8 for cb=3, C mod 4 for cb=2)
    - T[0..B-1]       : unchanged
    - c.free          : (len_in - cb) clean |0> wires (3 for 7+3, 4 for 7+2 / 6+2)

Supported variants (all peak <= 35, exact on all 2^20 inputs P, residual_signs = 0):
  1. "j61_L7_h5_4q2and_Hge0_cap60"    [PRIMARY coordinator target, matches o35_curve H_*.npy]
       L=7, B=13, H in [0, 4064], C in [0, 32], phase=238.932 T, BUD=155.961 T
       Drop-in for o35_lift.build_lift_7_3 (80.0625 T) and build_lift_7_2 (88.3750 T).
  2. "j61_L7_h5_oct8_13and_Hge0_cap60" [ZERO-CAP L=7 H>=0 champion, -23.5 T cheaper in FIVE!]
       L=7, B=13, H in [0, 4064], C in [0, 32], phase=239.857 T, BUD=155.036 T
       Drop-in for o35_lift.build_lift_7_3 (80.0625 T) and build_lift_7_2 (88.3750 T).
  3. "j61_L7_h5_4q2and_nocap_ubm1"    [ZERO-CAP L=7 ub=-1, matches o35_curve H_*.npy]
       L=7, B=13, H in [-1, 4064], C in [-1, 32], phase=239.961 T, BUD=154.932 T
  4. "j61_L6_h5_4qP2_nocap_ubm1"      [Secondary L=6 EVEN-U reference, carry_bits=2 only]
       L=6, B=14, H in [-1, 4064], C in [-1, 64], phase=243.699 T, BUD=151.194 T
"""
import sys
from pathlib import Path
import numpy as np

_HERE = Path(__file__).resolve().parent
_ARCH = _HERE.parent
for _p in (
    _ARCH / "council58" / "engine",
    _ARCH / "council58" / "engine" / "vendor",
    _ARCH / "o35_lift",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import core
from core import NW, ONE
from logic import evaluate
from stream import splice
from tape_primitives import (
    CONST, wbit, mask_vars, apply_lin, pay_lin, _eval_pair,
    compute_prod, erase_prod, pay_prod, pay_prod3,
    compute_maj, erase_maj, pay_maj, xor_prod, clean_inc,
)


VARIANTS = {
    "j61_L7_h5_4q2and_Hge0_cap60": {
        "L": 7, "B": 13, "nh": 5, "H_min": 0, "H_max": 4064,
        "C_min": 0, "C_max": 32, "phase_T": 238.932325, "budget_P_to_U": 155.960532,
        "lift_compatible": True, "supported_carry_bits": (2, 3),
    },
    "j61_L7_h5_oct8_13and_Hge0_cap60": {
        "L": 7, "B": 13, "nh": 5, "H_min": 0, "H_max": 4064,
        "C_min": 0, "C_max": 32, "phase_T": 239.856594, "budget_P_to_U": 155.036263,
        "lift_compatible": True, "supported_carry_bits": (2, 3),
    },
    "j61_L7_h5_4q2and_nocap_ubm1": {
        "L": 7, "B": 13, "nh": 5, "H_min": -1, "H_max": 4064,
        "C_min": -1, "C_max": 32, "phase_T": 239.960659, "budget_P_to_U": 154.932198,
        "lift_compatible": False, "supported_carry_bits": (2, 3),
    },
    "j61_L6_h5_4qP2_nocap_ubm1": {
        "L": 6, "B": 14, "nh": 5, "H_min": -1, "H_max": 4064,
        "C_min": -1, "C_max": 64, "phase_T": 243.699000, "budget_P_to_U": 151.193857,
        "lift_compatible": False, "supported_carry_bits": (2,),
    },
}


# =============================================================================
# SELF-CONTAINED EXACT H(T) TABLE GENERATOR (NO EXTERNAL RUNTIME DEPENDENCY)
# =============================================================================
def _z_bits_np(T_vals, B):
    """Exact 1-indexed z[1..B] convention: z[1] = sign bit T[B-1], z[k] = ~T[B-k] for k >= 2."""
    T_u = T_vals.astype(np.int64) & ((1 << B) - 1)
    Z = [None] * (B + 1)
    Z[1] = (T_u >> (B - 1)) & 1
    for k in range(2, B + 1):
        Z[k] = 1 - ((T_u >> (B - k)) & 1)
    return Z


def _folded_square_partial_h_np(Z, B, shift_out, nh_keep, max_i=7):
    """Exact folded square integer formula (bit-identical to o35_curve/explore_sweet_spots.py)."""
    top_exp = 2 * B + 2 - shift_out
    const_exact = ((1 << B) - 1) ** 2 / float(1 << shift_out)
    int_sum = np.zeros_like(Z[1])
    h_terms = []
    dropped_mean = 0.0
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            sh = top_exp - i - j
            if i <= max_i and sh >= 0:
                int_sum += (Z[i] ^ Z[j]) << sh
            elif i <= max_i and sh == -1:
                h_terms.append((i, j))
            else:
                dropped_mean += 0.5 * (2.0 ** sh)
    kept_h = h_terms[:nh_keep]
    dropped_h = h_terms[nh_keep:]
    dropped_mean += 0.25 * len(dropped_h)
    half_sum = np.zeros_like(Z[1])
    for i, j in kept_h:
        half_sum += (Z[i] ^ Z[j])
    nh = len(kept_h)
    c0 = const_exact - dropped_mean + (0.25 if nh > 0 else 0.0)
    return int(round(c0)) - int_sum - (half_sum >> 1)


def get_h_table(variant="j61_L7_h5_4q2and_Hge0_cap60"):
    """Return exact int64 H(T) lookup table of length 2^B indexed by T + 2^(B-1)."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; choose from {sorted(VARIANTS)}")
    info = VARIANTS[variant]
    L, B, nh = info["L"], info["B"], info["nh"]
    half = 1 << (B - 1)
    T_vals = np.arange(-half, half, dtype=np.int64)
    Z = _z_bits_np(T_vals, B)
    z1 = Z[1]
    sgn = 1 - 2 * z1  # +1 for T >= 0 (s=0), -1 for T < 0 (s=1)
    m = [None] + [1 - (z1 ^ Z[k + 1]) for k in range(1, 9)]
    sq = _folded_square_partial_h_np(Z, B, 27 - 2 * L, nh, max_i=7)

    if variant in ("j61_L7_h5_4q2and_Hge0_cap60", "j61_L7_h5_4q2and_nocap_ubm1"):
        m1, m2, m3, m4, m5, m6, m7 = m[1], m[2], m[3], m[4], m[5], m[6], m[7]
        qv = 2 * m1 + m2
        p34 = m3 & m4
        p35 = m3 & m5
        mag = np.where(
            qv == 0, 0,
            np.where(
                qv == 1, 1 + 3 * m3 + m4 + m5 + p34,
                np.where(
                    qv == 2, 8 + 8 * m3 + 4 * m4 + 2 * m5 + m6 + 2 * p34 + p35,
                    27 + 17 * m3 + 8 * m4 + 4 * m5 + 2 * m6 + m7 + 2 * p34 + p35,
                ),
            ),
        )
        if variant == "j61_L7_h5_4q2and_Hge0_cap60":
            # Positive-side cap <= 60 (only active for T >= 0, i.e. z1 == 0):
            mag = np.where((z1 == 0) & (mag > 60), 60, mag)
            return (sq + sgn * mag + 1) >> 1
        return (sq + sgn * mag - 1) >> 1

    if variant == "j61_L7_h5_oct8_13and_Hge0_cap60":
        m1, m2, m3, m4, m5, m6, m7 = m[1], m[2], m[3], m[4], m[5], m[6], m[7]
        oct_idx = (m1 << 2) | (m2 << 1) | m3
        base8 = np.array([0, 0, 1, 4, 8, 16, 27, 44], dtype=np.int64)[oct_idx]
        q3 = m1 & m2
        q2 = m1 & (1 - m2)
        k2 = (1 - m1) & m2 & m3
        R = q3 * (8 * m4 + 4 * m5 + 2 * m6 + m7) + q2 * (4 * m4 + 2 * m5 + m6) + k2 * (2 * m4 + m5)
        mag = base8 + R
        # Note: max(mag) = 44 + 15 = 59 <= 60 automatically (ZERO cap needed!)
        return ((sq + sgn * mag + 1) & ~1) >> 1

    if variant == "j61_L6_h5_4qP2_nocap_ubm1":
        m1, m2, m3, m4, m5, m6 = m[1], m[2], m[3], m[4], m[5], m[6]
        qv = 2 * m1 + m2
        p34 = m3 & m4
        p35 = m3 & m5
        magP = np.where(
            qv == 0, 0,
            np.where(
                qv == 1, 1 + m3 + p34 + p35,
                np.where(
                    qv == 2, 4 + 4 * m3 + 2 * m4 + m5 + m6 + p34,
                    14 + 8 * m3 + 4 * m4 + 2 * m5 + m6 + p34 + p35,
                ),
            ),
        )
        return ((sq + 2 * sgn * magP - 1) & ~1) >> 1

    raise RuntimeError(f"Unhandled variant {variant!r}")


# =============================================================================
# LOW-LEVEL AFFINE-MASK QUADRATIC HELPERS (WIRE-AGNOSTIC, CAP-AGNOSTIC)
# =============================================================================
def _ac_mask(c, a0, b0, w):
    def _ac(x, y):
        if a0 & CONST: c.x(x)
        if b0 & CONST: c.x(y)
        c.and_compute(x, y, w)
        if b0 & CONST: c.x(y)
        if a0 & CONST: c.x(x)
    va0, vb0 = mask_vars(a0), mask_vars(b0)
    if not va0 and not vb0:
        if (a0 & CONST) and (b0 & CONST): c.x(w)
    elif not va0:
        if a0 & CONST: apply_lin(c, w, b0)
    elif not vb0:
        if b0 & CONST: apply_lin(c, w, a0)
    else:
        evaluate(c, list(range(c.cap)), va0, vb0, _ac)


def _quad_compute(c, terms, lin_mask=0, w=None):
    """Compute w = lin_mask ^ XOR_k (A_k & B_k) onto 1 clean wire. Fwd: len(terms) T, Rev: 0 T."""
    if w is None:
        w = c.alloc()[0]
    j = len(c.ops)
    bank = c.free[:]

    def _do_compute():
        if len(terms) > 0:
            _ac_mask(c, terms[0][0], terms[0][1], w)
            for ak, bk in terms[1:]:
                xor_prod(c, ak, bk, w)
        apply_lin(c, w, lin_mask)

    def _do_erase():
        mw = c.hmr(w)
        pay_lin(c, lin_mask, mw)
        for ak, bk in terms:
            pay_prod(c, ak, bk, mw)

    _do_compute()
    c.install(j, _do_erase, bank)
    return w


def _quad_erase(c, w, terms, lin_mask=0):
    """Erase w = lin_mask ^ XOR_k (A_k & B_k) via HMR + CZs. Fwd: 0 T, Rev: len(terms) T."""
    j = len(c.ops)
    bank = c.free[:]

    def _do_erase():
        mw = c.hmr(w)
        pay_lin(c, lin_mask, mw)
        for ak, bk in terms:
            pay_prod(c, ak, bk, mw)

    def _do_compute():
        if len(terms) > 0:
            _ac_mask(c, terms[0][0], terms[0][1], w)
            for ak, bk in terms[1:]:
                xor_prod(c, ak, bk, w)
        apply_lin(c, w, lin_mask)

    _do_erase()
    c.install(j, _do_compute, bank)
    c.free_([w])


# =============================================================================
# ASTRA #69 OVERFLOW MANAGERS: 2-CARRY (7+2, 6+2) AND 3-CARRY (7+3)
# =============================================================================
class _Astra2:
    """2-carry Astra #69 manager (c0, c1 -> 3 overflow keys = 8 proof scenarios).
    Uses single INV(mhi) wrapping both mlo_a branches for O(1) AST depth."""
    def __init__(self, c):
        self.mhi = c.bit()
        self.mlo_a = c.bit()
        self.mlo_b = c.bit()

    def game_add_c0(self, c, src, tgt, cin, debts, C):
        src = list(src) + [None] * (len(tgt) - len(src))
        bank = list(c.free)
        # mhi == 1, mlo_b == 1
        c.push_cond(self.mhi); c.push_cond(self.mlo_b)
        NW.game_add(c, src, tgt, cin, debts, C, top_phase=self.mlo_b, branch=False)
        c.pop_cond(); c.pop_cond()
        assert set(c.free) == set(bank); c.free = bank[:]
        # mhi == 1, mlo_b == 0
        c.ops.append(("INV", self.mlo_b))
        c.push_cond(self.mhi); c.push_cond(self.mlo_b)
        NW.game_add(c, src[:-1], tgt[:-1], cin, debts, C, last_debt=debts.get(len(tgt) - 2), branch=False)
        c.pop_cond(); c.pop_cond()
        c.ops.append(("INV", self.mlo_b))
        assert set(c.free) == set(bank); c.free = bank[:]
        # mhi == 0 (single INV pair around BOTH mlo_a branches!)
        c.ops.append(("INV", self.mhi))
        c.push_cond(self.mhi); c.push_cond(self.mlo_a)
        NW.game_add(c, src, tgt, cin, debts, C, top_phase=self.mlo_a, branch=False)
        c.pop_cond(); c.pop_cond()
        assert set(c.free) == set(bank); c.free = bank[:]
        c.ops.append(("INV", self.mlo_a))
        c.push_cond(self.mhi); c.push_cond(self.mlo_a)
        NW.game_add(c, src[:-1], tgt[:-1], cin, debts, C, last_debt=debts.get(len(tgt) - 2), branch=False)
        c.pop_cond(); c.pop_cond()
        c.ops.append(("INV", self.mlo_a))
        c.ops.append(("INV", self.mhi))
        assert set(c.free) == set(bank); c.free = bank[:]

    def add_row_c0(self, c, src, tgt, cin, is_last_c0=False):
        n = len(tgt)
        src = (list(src) + [None] * n)[:n]
        top = tgt[-1]
        j = len(c.ops)
        debts = NW.fwd(c, src, tgt, cin)

        def undo():
            if is_last_c0:
                c.ops.append(("HMR", top, self.mlo_b))
            c.free_([top])
            if src[-1] is not None:
                c.push_cond(self.mhi)
                if src[-1] == ONE: c.neg(self.mlo_b)
                else: c.z(src[-1], self.mlo_b)
                c.pop_cond()
                c.ops.append(("INV", self.mhi))
                c.push_cond(self.mhi)
                if src[-1] == ONE: c.neg(self.mlo_a)
                else: c.z(src[-1], self.mlo_a)
                c.pop_cond()
                c.ops.append(("INV", self.mhi))
            c.flip(tgt[:-1])
            self.game_add_c0(c, src[:-1], tgt, cin, debts, len(c.free))
            c.flip(tgt[:-1])
            c.reclaim([top])

        c.install(j, undo)
        f = c.ops[j:]
        c.rows.append([c.tags[-1][1], list(tgt), src, cin, len(c.free), len(c.free) + 1,
                       c.toffolis_exp(f), c.toffolis_exp(c.rev(f))])

    def add_row_full(self, c, src, tgt, cin, is_last_c1=False):
        n = len(tgt)
        src = (list(src) + [None] * n)[:n]
        top = tgt[-1]
        c0_w = tgt[-2]
        j = len(c.ops)
        debts = NW.fwd(c, src, tgt, cin)

        def undo():
            if is_last_c1:
                c.ops.append(("HMR", top, self.mhi))
            c.free_([top])
            if is_last_c1:
                c.ops.append(("INV", self.mhi))
                c.push_cond(self.mhi)
                c.cx(c0_w, top); c.cx(top, c0_w)
                c.pop_cond()
                c.ops.append(("INV", self.mhi))
                c.ops.append(("HMR", top, self.mlo_a))
            if src[-1] is not None:
                if src[-1] == ONE: c.neg(self.mhi)
                else: c.z(src[-1], self.mhi)
            bank = list(c.free)
            c.push_cond(self.mhi)
            c.flip(tgt[:-1])
            NW.game_add(c, src[:-1], tgt, cin, debts, len(c.free), top_phase=self.mhi, branch=False)
            c.flip(tgt[:-1])
            c.pop_cond()
            assert set(c.free) == set(bank); c.free = bank[:]
            c.ops.append(("INV", self.mhi))
            c.push_cond(self.mhi)
            c.free_([c0_w])
            if src[-2] is not None:
                if src[-2] == ONE: c.neg(self.mlo_a)
                else: c.z(src[-2], self.mlo_a)
            c.flip(tgt[:-2])
            NW.game_add(c, src[:-2], tgt[:-1], cin, debts, len(c.free),
                        top_phase=self.mlo_a, last_debt=debts.get(n - 2), branch=False)
            c.flip(tgt[:-2])
            c.reclaim([c0_w])
            c.pop_cond()
            c.ops.append(("INV", self.mhi))
            assert set(c.free) == set(bank); c.free = bank[:]
            c.reclaim([top])

        c.install(j, undo)
        f = c.ops[j:]
        c.rows.append([c.tags[-1][1], list(tgt), src, cin, len(c.free), len(c.free) + 2,
                       c.toffolis_exp(f), c.toffolis_exp(c.rev(f))])


def _hoist_hmr_credit(c, j_start, conds):
    """Hoist HMR and CREDIT outside active PUSH stack (valid since carry wires are |0> off-branch)."""
    out = []
    pops = [("POP",)] * len(conds)
    pushes = [("PUSH", b) for b in conds]
    for op in c.ops[j_start:]:
        if op[0] in ("HMR", "CREDIT"):
            out.extend(pops)
            out.append(op)
            out.extend(pushes)
        else:
            out.append(op)
    c.ops[j_start:] = out


class _Astra3:
    """Compact 3-carry Astra #69 manager (4 overflow keys = 16 proof scenarios).
    Unconditional HMR(c0) keeps early rows 2-branch (+0.75 T on row(3) vs _Astra3Opt)."""
    def __init__(self, c):
        self.m2 = c.bit()
        self.m1a = c.bit()
        self.m1b = c.bit()
        self.m0 = c.bit()

    def game_add_c0(self, c, src, tgt, cin, debts, C):
        src = list(src) + [None] * (len(tgt) - len(src))
        bank = list(c.free)
        c.push_cond(self.m0)
        NW.game_add(c, src, tgt, cin, debts, C, top_phase=self.m0, branch=False)
        c.pop_cond()
        assert set(c.free) == set(bank); c.free = bank[:]
        c.ops.append(("INV", self.m0))
        c.push_cond(self.m0)
        NW.game_add(c, src[:-1], tgt[:-1], cin, debts, C, last_debt=debts.get(len(tgt) - 2), branch=False)
        c.pop_cond()
        c.ops.append(("INV", self.m0))
        assert set(c.free) == set(bank); c.free = bank[:]

    def add_row_c0(self, c, src, tgt, cin, is_last_c0=False):
        n = len(tgt)
        src = (list(src) + [None] * n)[:n]
        top = tgt[-1]
        j = len(c.ops)
        debts = NW.fwd(c, src, tgt, cin)

        def undo():
            if is_last_c0:
                c.ops.append(("HMR", top, self.m0))
            c.free_([top])
            if src[-1] is not None:
                if src[-1] == ONE: c.neg(self.m0)
                else: c.z(src[-1], self.m0)
            c.flip(tgt[:-1])
            self.game_add_c0(c, src[:-1], tgt, cin, debts, len(c.free))
            c.flip(tgt[:-1])
            c.reclaim([top])

        c.install(j, undo)
        f = c.ops[j:]
        c.rows.append([c.tags[-1][1], list(tgt), src, cin, len(c.free), len(c.free) + 1,
                       c.toffolis_exp(f), c.toffolis_exp(c.rev(f))])

    def add_row_c1(self, c, src, tgt, cin, is_last_c1=False):
        n = len(tgt)
        src = (list(src) + [None] * n)[:n]
        top = tgt[-1]
        j = len(c.ops)
        debts = NW.fwd(c, src, tgt, cin)

        def undo():
            if is_last_c1:
                c.ops.append(("HMR", top, self.m1b))
            c.free_([top])
            if src[-1] is not None:
                c.push_cond(self.m2)
                if src[-1] == ONE: c.neg(self.m1b)
                else: c.z(src[-1], self.m1b)
                c.pop_cond()
                c.ops.append(("INV", self.m2))
                c.push_cond(self.m2)
                if src[-1] == ONE: c.neg(self.m1a)
                else: c.z(src[-1], self.m1a)
                c.pop_cond()
                c.ops.append(("INV", self.m2))
            c.flip(tgt[:-1])
            bank = list(c.free)
            C = len(c.free)
            c.push_cond(self.m2); c.push_cond(self.m1b)
            NW.game_add(c, src[:-1], tgt, cin, debts, C, top_phase=self.m1b, branch=False)
            c.pop_cond(); c.pop_cond()
            assert set(c.free) == set(bank); c.free = bank[:]
            c.ops.append(("INV", self.m1b))
            c.push_cond(self.m2); c.push_cond(self.m1b)
            NW.game_add(c, src[:-1], tgt[:-1], cin, debts, C, last_debt=debts.get(n - 2), branch=False)
            c.pop_cond(); c.pop_cond()
            c.ops.append(("INV", self.m1b))
            assert set(c.free) == set(bank); c.free = bank[:]
            c.ops.append(("INV", self.m2))
            c.push_cond(self.m2); c.push_cond(self.m1a)
            NW.game_add(c, src[:-1], tgt, cin, debts, C, top_phase=self.m1a, branch=False)
            c.pop_cond(); c.pop_cond()
            assert set(c.free) == set(bank); c.free = bank[:]
            c.ops.append(("INV", self.m1a))
            c.push_cond(self.m2); c.push_cond(self.m1a)
            NW.game_add(c, src[:-1], tgt[:-1], cin, debts, C, last_debt=debts.get(n - 2), branch=False)
            c.pop_cond(); c.pop_cond()
            c.ops.append(("INV", self.m1a))
            c.ops.append(("INV", self.m2))
            assert set(c.free) == set(bank); c.free = bank[:]
            c.flip(tgt[:-1])
            c.reclaim([top])

        c.install(j, undo)
        f = c.ops[j:]
        c.rows.append([c.tags[-1][1], list(tgt), src, cin, len(c.free), len(c.free) + 1,
                       c.toffolis_exp(f), c.toffolis_exp(c.rev(f))])

    def add_row_c2(self, c, src, tgt, cin, is_last_c2=False):
        n = len(tgt)
        src = (list(src) + [None] * n)[:n]
        top = tgt[-1]
        c1_w = tgt[-2]
        j = len(c.ops)
        debts = NW.fwd(c, src, tgt, cin)

        def undo():
            if is_last_c2:
                c.ops.append(("HMR", top, self.m2))
            c.free_([top])
            if is_last_c2:
                c.ops.append(("INV", self.m2))
                c.push_cond(self.m2)
                c.cx(c1_w, top); c.cx(top, c1_w)
                c.pop_cond()
                c.ops.append(("INV", self.m2))
                c.ops.append(("HMR", top, self.m1a))
            if src[-1] is not None:
                if src[-1] == ONE: c.neg(self.m2)
                else: c.z(src[-1], self.m2)
            bank = list(c.free)
            c.push_cond(self.m2)
            j_b1 = len(c.ops)
            c.flip(tgt[:-1])
            NW.game_add(c, src[:-1], tgt, cin, debts, len(c.free), top_phase=self.m2, branch=False)
            c.flip(tgt[:-1])
            _hoist_hmr_credit(c, j_b1, (self.m2,))
            c.pop_cond()
            assert set(c.free) == set(bank); c.free = bank[:]
            c.ops.append(("INV", self.m2))
            c.push_cond(self.m2)
            c.free_([c1_w])
            if src[-2] is not None:
                if src[-2] == ONE: c.neg(self.m1a)
                else: c.z(src[-2], self.m1a)
            c.flip(tgt[:-2])
            NW.game_add(c, src[:-2], tgt[:-1], cin, debts, len(c.free),
                        top_phase=self.m1a, last_debt=debts.get(n - 2), branch=False)
            c.flip(tgt[:-2])
            c.reclaim([c1_w])
            c.pop_cond()
            c.ops.append(("INV", self.m2))
            assert set(c.free) == set(bank); c.free = bank[:]
            c.reclaim([top])

        c.install(j, undo)
        f = c.ops[j:]
        c.rows.append([c.tags[-1][1], list(tgt), src, cin, len(c.free), len(c.free) + 2,
                       c.toffolis_exp(f), c.toffolis_exp(c.rev(f))])


class _Astra3Opt:
    """Strict-minimum-T 3-carry Astra #69 manager (5 overflow keys = 32 proof scenarios).
    Frees BOTH c1 and c0 on m1_eff == 0 inside 9-bit row(3), saving -0.75 T on all 7+3 circuits."""
    def __init__(self, c):
        self.m2 = c.bit()
        self.m1a = c.bit()
        self.m1b = c.bit()
        self.m0_early = c.bit()
        self.m0_late = c.bit()

    def _run_c0_pair(self, c, src, tgt, cin, debts, C, mb, outer, bank):
        for b in outer: c.push_cond(b)
        c.push_cond(mb)
        j_s = len(c.ops)
        NW.game_add(c, src, tgt, cin, debts, C, top_phase=mb, branch=False)
        _hoist_hmr_credit(c, j_s, outer + (mb,))
        c.pop_cond()
        for _ in outer: c.pop_cond()
        assert set(c.free) == set(bank); c.free = bank[:]
        c.ops.append(("INV", mb))
        for b in outer: c.push_cond(b)
        c.push_cond(mb)
        j_s = len(c.ops)
        NW.game_add(c, src[:-1], tgt[:-1], cin, debts, C, last_debt=debts.get(len(tgt) - 2), branch=False)
        _hoist_hmr_credit(c, j_s, outer + (mb,))
        c.pop_cond()
        for _ in outer: c.pop_cond()
        c.ops.append(("INV", mb))
        assert set(c.free) == set(bank); c.free = bank[:]

    def game_add_c0(self, c, src, tgt, cin, debts, C):
        src = list(src) + [None] * (len(tgt) - len(src))
        bank = list(c.free)
        self._run_c0_pair(c, src, tgt, cin, debts, C, self.m0_late, (self.m2, self.m1b), bank)
        c.ops.append(("INV", self.m1b))
        self._run_c0_pair(c, src, tgt, cin, debts, C, self.m0_early, (self.m2, self.m1b), bank)
        c.ops.append(("INV", self.m1b))
        c.ops.append(("INV", self.m2))
        self._run_c0_pair(c, src, tgt, cin, debts, C, self.m0_late, (self.m2, self.m1a), bank)
        c.ops.append(("INV", self.m1a))
        self._run_c0_pair(c, src, tgt, cin, debts, C, self.m0_early, (self.m2, self.m1a), bank)
        c.ops.append(("INV", self.m1a))
        c.ops.append(("INV", self.m2))

    def _pay_top_c0(self, c, s_top):
        if s_top is None:
            return
        def _z(mb, outer):
            for b in outer: c.push_cond(b)
            if s_top == ONE: c.neg(mb)
            else: c.z(s_top, mb)
            for _ in outer: c.pop_cond()
        _z(self.m0_late, (self.m2, self.m1b))
        c.ops.append(("INV", self.m1b)); _z(self.m0_early, (self.m2, self.m1b)); c.ops.append(("INV", self.m1b))
        c.ops.append(("INV", self.m2))
        _z(self.m0_late, (self.m2, self.m1a))
        c.ops.append(("INV", self.m1a)); _z(self.m0_early, (self.m2, self.m1a)); c.ops.append(("INV", self.m1a))
        c.ops.append(("INV", self.m2))

    def add_row_c0(self, c, src, tgt, cin, is_last_c0=False):
        n = len(tgt)
        src = (list(src) + [None] * n)[:n]
        top = tgt[-1]
        j = len(c.ops)
        debts = NW.fwd(c, src, tgt, cin)

        def undo():
            if is_last_c0:
                c.ops.append(("HMR", top, self.m0_late))
            c.free_([top])
            self._pay_top_c0(c, src[-1])
            c.flip(tgt[:-1])
            self.game_add_c0(c, src[:-1], tgt, cin, debts, len(c.free))
            c.flip(tgt[:-1])
            c.reclaim([top])

        c.install(j, undo)
        f = c.ops[j:]
        c.rows.append([c.tags[-1][1], list(tgt), src, cin, len(c.free), len(c.free) + 1,
                       c.toffolis_exp(f), c.toffolis_exp(c.rev(f))])

    def add_row_c1(self, c, src, tgt, cin, is_last_c1=False):
        n = len(tgt)
        src = (list(src) + [None] * n)[:n]
        top = tgt[-1]
        c0_w = tgt[-2]
        j = len(c.ops)
        debts = NW.fwd(c, src, tgt, cin)

        def undo():
            if is_last_c1:
                c.ops.append(("HMR", top, self.m1b))
            c.free_([top])
            if is_last_c1:
                c.ops.append(("INV", self.m1b))
                c.push_cond(self.m2); c.push_cond(self.m1b)
                c.cx(c0_w, top); c.cx(top, c0_w)
                c.pop_cond(); c.pop_cond()
                c.ops.append(("INV", self.m1b))
                c.ops.append(("INV", self.m2)); c.ops.append(("INV", self.m1a))
                c.push_cond(self.m2); c.push_cond(self.m1a)
                c.cx(c0_w, top); c.cx(top, c0_w)
                c.pop_cond(); c.pop_cond()
                c.ops.append(("INV", self.m1a)); c.ops.append(("INV", self.m2))
                c.ops.append(("HMR", top, self.m0_early))
            if src[-1] is not None:
                c.push_cond(self.m2)
                if src[-1] == ONE: c.neg(self.m1b)
                else: c.z(src[-1], self.m1b)
                c.pop_cond()
                c.ops.append(("INV", self.m2)); c.push_cond(self.m2)
                if src[-1] == ONE: c.neg(self.m1a)
                else: c.z(src[-1], self.m1a)
                c.pop_cond(); c.ops.append(("INV", self.m2))
            bank = list(c.free)
            # m2==1, m1b==1
            c.push_cond(self.m2); c.push_cond(self.m1b)
            j_s = len(c.ops)
            c.flip(tgt[:-1])
            NW.game_add(c, src[:-1], tgt, cin, debts, len(c.free), top_phase=self.m1b, branch=False)
            c.flip(tgt[:-1])
            _hoist_hmr_credit(c, j_s, (self.m2, self.m1b))
            c.pop_cond(); c.pop_cond()
            assert set(c.free) == set(bank); c.free = bank[:]
            # m2==1, m1b==0
            c.ops.append(("INV", self.m1b))
            c.push_cond(self.m2); c.push_cond(self.m1b)
            j_s = len(c.ops)
            c.free_([c0_w])
            if src[-2] is not None:
                if src[-2] == ONE: c.neg(self.m0_early)
                else: c.z(src[-2], self.m0_early)
            c.flip(tgt[:-2])
            NW.game_add(c, src[:-2], tgt[:-1], cin, debts, len(c.free),
                        top_phase=self.m0_early, last_debt=debts.get(n - 2), branch=False)
            c.flip(tgt[:-2])
            c.reclaim([c0_w])
            _hoist_hmr_credit(c, j_s, (self.m2, self.m1b))
            c.pop_cond(); c.pop_cond()
            c.ops.append(("INV", self.m1b))
            assert set(c.free) == set(bank); c.free = bank[:]
            # m2==0
            c.ops.append(("INV", self.m2))
            c.push_cond(self.m2); c.push_cond(self.m1a)
            j_s = len(c.ops)
            c.flip(tgt[:-1])
            NW.game_add(c, src[:-1], tgt, cin, debts, len(c.free), top_phase=self.m1a, branch=False)
            c.flip(tgt[:-1])
            _hoist_hmr_credit(c, j_s, (self.m2, self.m1a))
            c.pop_cond(); c.pop_cond()
            assert set(c.free) == set(bank); c.free = bank[:]
            c.ops.append(("INV", self.m1a))
            c.push_cond(self.m2); c.push_cond(self.m1a)
            j_s = len(c.ops)
            c.free_([c0_w])
            if src[-2] is not None:
                if src[-2] == ONE: c.neg(self.m0_early)
                else: c.z(src[-2], self.m0_early)
            c.flip(tgt[:-2])
            NW.game_add(c, src[:-2], tgt[:-1], cin, debts, len(c.free),
                        top_phase=self.m0_early, last_debt=debts.get(n - 2), branch=False)
            c.flip(tgt[:-2])
            c.reclaim([c0_w])
            _hoist_hmr_credit(c, j_s, (self.m2, self.m1a))
            c.pop_cond(); c.pop_cond()
            c.ops.append(("INV", self.m1a))
            c.ops.append(("INV", self.m2))
            assert set(c.free) == set(bank); c.free = bank[:]
            c.reclaim([top])

        c.install(j, undo)
        f = c.ops[j:]
        c.rows.append([c.tags[-1][1], list(tgt), src, cin, len(c.free), len(c.free) + 2,
                       c.toffolis_exp(f), c.toffolis_exp(c.rev(f))])

    def add_row_c2(self, c, src, tgt, cin, is_last_c2=False):
        n = len(tgt)
        src = (list(src) + [None] * n)[:n]
        top = tgt[-1]
        c1_w = tgt[-2]
        j = len(c.ops)
        debts = NW.fwd(c, src, tgt, cin)

        def undo():
            if is_last_c2:
                c.ops.append(("HMR", top, self.m2))
            c.free_([top])
            if is_last_c2:
                c.ops.append(("INV", self.m2))
                c.push_cond(self.m2)
                c.cx(c1_w, top); c.cx(top, c1_w)
                c.pop_cond()
                c.ops.append(("INV", self.m2))
                c.ops.append(("HMR", top, self.m1a))
            if src[-1] is not None:
                if src[-1] == ONE: c.neg(self.m2)
                else: c.z(src[-1], self.m2)
            bank = list(c.free)
            c.push_cond(self.m2)
            j_b1 = len(c.ops)
            c.flip(tgt[:-1])
            NW.game_add(c, src[:-1], tgt, cin, debts, len(c.free), top_phase=self.m2, branch=False)
            c.flip(tgt[:-1])
            _hoist_hmr_credit(c, j_b1, (self.m2,))
            c.pop_cond()
            assert set(c.free) == set(bank); c.free = bank[:]
            c.ops.append(("INV", self.m2))
            c.push_cond(self.m2)
            c.free_([c1_w])
            if src[-2] is not None:
                if src[-2] == ONE: c.neg(self.m1a)
                else: c.z(src[-2], self.m1a)
            c.flip(tgt[:-2])
            NW.game_add(c, src[:-2], tgt[:-1], cin, debts, len(c.free),
                        top_phase=self.m1a, last_debt=debts.get(n - 2), branch=False)
            c.flip(tgt[:-2])
            c.reclaim([c1_w])
            c.pop_cond()
            c.ops.append(("INV", self.m2))
            assert set(c.free) == set(bank); c.free = bank[:]
            c.reclaim([top])

        c.install(j, undo)
        f = c.ops[j:]
        c.rows.append([c.tags[-1][1], list(tgt), src, cin, len(c.free), len(c.free) + 2,
                       c.toffolis_exp(f), c.toffolis_exp(c.rev(f))])


# =============================================================================
# SHARED L=7 SQUARE TAIL (ROWS 5+6, 3, 2, 1 + TAIL_64_128 / TAIL_32_64_128)
# =============================================================================
def _emit_l7_late_stages(c, L_w, y, z, B_list, h_list, h012, first, second, s_sq1,
                         mns, carry_bits, add_c0, add_c1, add_c2,
                         row_src, untouch, tail_has_32ns=False):
    """Emit shared L=7 stages: row(5+6) [cin=B1], row(3) [cin=csq2], row(2) [cin=B0],
    row(1) [cin=csq1], and TAIL (+64*~s + 128*s, or +32*~s + 64*~s + 128*s if tail_has_32ns) + Clifford fixup.
    Note: swapping B1 into row(5+6) and csq1 into row(1) guarantees max(early) <= 255 on ALL 2^20 P for 0.00 T!"""
    # STAGE 4: row(5+6) (early 8-bit, is_last_c0=True!) with cin = B1
    w_B1_m = compute_maj(c, B_list[3], B_list[4], B_list[5])
    for q in (z[9], z[8], z[7], z[6]): c.cx(z[5], q)
    c.cx(z[7], z[6])
    k2_w = c.and_compute(z[8], z[6])
    k3_w = c.and_compute(z[7], k2_w)
    c.cx(z[6], z[8]); c.cx(z[7], z[6]); c.cx(k2_w, z[7]); c.cx(k3_w, z[6])
    add_c0([z[9], z[8], z[7], z[6]], y, w_B1_m, True)
    c.cx(k3_w, z[6]); c.cx(k2_w, z[7]); c.cx(z[7], z[6]); c.cx(z[6], z[8])
    c.and_erase(z[7], k2_w, k3_w); c.and_erase(z[8], z[6], k2_w)
    c.cx(z[7], z[6])
    for q in (z[6], z[7], z[8], z[9]): c.cx(z[5], q)
    erase_maj(c, B_list[3], B_list[4], B_list[5], w_B1_m)

    # STAGE 5: row(3) (9-bit! BEFORE c2!) with cin = w_csq2
    c1 = c.alloc()[0]
    y.append(c1)

    j_cc2 = len(c.ops)
    _a = compute_maj(c, h_list[0], h_list[1], h_list[2])
    _b = compute_maj(c, h012, h_list[3], h_list[4])
    w_csq2 = compute_maj(c, wbit(_a), wbit(_b), s_sq1)
    erase_maj(c, h012, h_list[3], h_list[4], _b)
    erase_maj(c, h_list[0], h_list[1], h_list[2], _a)
    bank_cc2 = c.free[:]

    def undo_cc2():
        mc2 = c.hmr(w_csq2); c.free_([w_csq2])
        ra = compute_maj(c, h_list[0], h_list[1], h_list[2], cond=mc2)
        rb = compute_maj(c, h012, h_list[3], h_list[4], cond=mc2)
        c.push_cond(mc2); pay_maj(c, wbit(ra), wbit(rb), s_sq1, mc2); c.pop_cond()
        erase_maj(c, h012, h_list[3], h_list[4], rb, cond=mc2)
        erase_maj(c, h_list[0], h_list[1], h_list[2], ra, cond=mc2)
        c.reclaim([w_csq2])

    c.install(j_cc2, undo_cc2, bank_cc2)

    src3, t3 = row_src(3, len(y))
    add_c1(src3, y, w_csq2, True)
    untouch(3, t3)

    j_ec2 = len(c.ops)
    bank_ec2 = c.free[:]
    mc2 = c.hmr(w_csq2); c.free_([w_csq2])
    ra = compute_maj(c, h_list[0], h_list[1], h_list[2], cond=mc2)
    rb = compute_maj(c, h012, h_list[3], h_list[4], cond=mc2)
    c.push_cond(mc2); pay_maj(c, wbit(ra), wbit(rb), s_sq1, mc2); c.pop_cond()
    erase_maj(c, h012, h_list[3], h_list[4], rb, cond=mc2)
    erase_maj(c, h_list[0], h_list[1], h_list[2], ra, cond=mc2)

    def undo_ec2():
        _ra = compute_maj(c, h_list[0], h_list[1], h_list[2])
        _rb = compute_maj(c, h012, h_list[3], h_list[4])
        compute_maj(c, wbit(_ra), wbit(_rb), s_sq1, out=w_csq2)
        erase_maj(c, h012, h_list[3], h_list[4], _rb)
        erase_maj(c, h_list[0], h_list[1], h_list[2], _ra)

    c.install(j_ec2, undo_ec2, bank_ec2)

    # STAGE 6: row(2) [cin=B0] & row(1) [cin=csq1]
    if carry_bits == 3:
        c2 = c.alloc()[0]
        y.append(c2)

    w_B0_m = compute_maj(c, B_list[0], B_list[1], B_list[2])
    src2, t2 = row_src(2, len(y))
    add_c2(src2, y, w_B0_m, False)
    untouch(2, t2)
    erase_maj(c, B_list[0], B_list[1], B_list[2], w_B0_m)

    w_csq1 = compute_prod(c, CONST ^ first, CONST ^ second)
    c.x(w_csq1)
    src1, t1 = row_src(1, len(y))
    add_c2(src1, y, w_csq1, True)
    untouch(1, t1)
    c.x(w_csq1)
    erase_prod(c, CONST ^ first, CONST ^ second, w_csq1)

    # STAGE 7: Tail (+64*~s + 128*s, or +32*~s + 64*~s + 128*s for nocap_ubm1) + Clifford fixup
    if tail_has_32ns:
        # Add 32*~s + 64*~s + 128*s to [L5, L6, c0, c1 (, c2)]:
        #   t = (~s) & (~L5); u_c7 = t & (~L6) -> ~u_c7 = s | L5 | L6 (exact carry into c0!)
        #   L6 ^= t; L5 ^= ~s!
        t_l5 = compute_prod(c, mns, CONST ^ wbit(L_w[5]))
        u_c7 = compute_prod(c, wbit(t_l5), CONST ^ wbit(L_w[6]))
        c.x(u_c7)
        clean_inc(c, y[7:], u_c7)
        c.x(u_c7)
        erase_prod(c, wbit(t_l5), CONST ^ wbit(L_w[6]), u_c7)
        c.cx(t_l5, L_w[6])
        erase_prod(c, mns, CONST ^ wbit(L_w[5]), t_l5)
        apply_lin(c, L_w[5], mns)
    else:
        u_c7 = compute_prod(c, mns, CONST ^ wbit(L_w[6]))
        c.x(u_c7)
        clean_inc(c, y[7:], u_c7)
        c.x(u_c7)
        erase_prod(c, mns, CONST ^ wbit(L_w[6]), u_c7)
        apply_lin(c, L_w[6], mns)

    c.flip(y)
    if carry_bits == 3:
        c.cx(y[8], y[9])
        c.x(y[8])
    else:
        c.x(y[8])


# =============================================================================
# L=7 BUILDER 1 & 3: j61_L7_h5_4q2and_{Hge0_cap60 | nocap_ubm1}
# =============================================================================
def _build_l7_4q2and(c, L_w, T_w, carry_bits, cap60, use_a3opt):
    L_w = list(L_w)
    T_w = list(T_w)
    assert len(L_w) == 7 and len(T_w) == 13 and carry_bits in (2, 3) and len(c.free) >= 6
    c.tag("FIVE")

    z = [None] + T_w[::-1]
    ms = wbit(z[1])
    mns = CONST ^ ms
    mm = [None] + [ms ^ wbit(z[k + 1]) for k in range(1, 13)]

    def at_m(i, j):
        return wbit(z[i]) ^ wbit(z[j]) ^ (CONST if i == 1 else 0)

    def row_src(i, width):
        src = []; touched = []
        for e in range(width):
            j = 14 - i - e
            if i < j <= 13:
                c.cx(z[i], z[j])
                if i == 1: c.x(z[j])
                src.append(z[j]); touched.append(z[j])
            else:
                src.append(None)
        return src, touched

    def untouch(i, touched):
        for w in reversed(touched):
            if i == 1: c.x(w)
            c.cx(z[i], w)

    B_list = [at_m(i, 15 - i) for i in range(2, 8)]
    h_list = [at_m(i, 16 - i) for i in range(3, 8)]
    first = B_list[0] ^ B_list[1] ^ B_list[2]
    second = B_list[3] ^ B_list[4] ^ B_list[5]
    h012 = h_list[0] ^ h_list[1] ^ h_list[2]
    s_sq1 = first ^ second ^ CONST

    if carry_bits == 3:
        mgr = _Astra3Opt(c) if use_a3opt else _Astra3(c)
        add_c0 = lambda src, tgt, cin, last: mgr.add_row_c0(c, src, tgt, cin, is_last_c0=last)
        add_c1 = lambda src, tgt, cin, last: mgr.add_row_c1(c, src, tgt, cin, is_last_c1=last)
        add_c2 = lambda src, tgt, cin, last: mgr.add_row_c2(c, src, tgt, cin, is_last_c2=last)
        game_c0 = lambda src, tgt, cin, debts, C: mgr.game_add_c0(c, src, tgt, cin, debts, C)
    else:
        mgr = _Astra2(c)
        add_c0 = lambda src, tgt, cin, last: mgr.add_row_c0(c, src, tgt, cin, is_last_c0=last)
        add_c1 = lambda src, tgt, cin, last: mgr.add_row_full(c, src, tgt, cin, is_last_c1=False)
        add_c2 = lambda src, tgt, cin, last: mgr.add_row_full(c, src, tgt, cin, is_last_c1=last)
        game_c0 = lambda src, tgt, cin, debts, C: mgr.game_add_c0(c, src, tgt, cin, debts, C)

    c.flip(L_w)
    c0 = c.alloc()[0]
    y = L_w + [c0]  # 8 bits, 5 free wires

    # STAGE 1: row_A stashed @3 (3.00 T fwd!)
    q3 = compute_prod(c, mm[1], mm[2])
    mq3 = wbit(q3)
    w_A1 = _quad_compute(c, [(mm[1], mm[5]), (mq3, mm[5] ^ mm[6])], lin_mask=mns)
    w_A2 = _quad_compute(c, [(mm[2], mm[3]), (mm[1], mm[4]), (mq3, mm[3] ^ mm[4] ^ mm[5])], lin_mask=mns)
    w_A3 = _quad_compute(c, [(mm[1], mm[3]), (mq3, mm[3] ^ mm[4])], lin_mask=mns)
    erase_prod(c, mm[1], mm[2], q3)

    stash_A = {3: c.bit(), 4: c.bit(), 5: c.bit(), 6: c.bit()}
    c.cx(z[6], z[8])
    jA = len(c.ops)
    srcA_full = [w_A1, w_A2, w_A3, None, None, None, None, None]
    debtsA = NW.fwd(c, srcA_full[:3] + [None], y[:3] + [c0], z[8])
    for pos, mb in stash_A.items():
        debtsA[pos] = mb

    def undoA():
        c.free_([c0])
        c.flip(y[:-1])
        game_c0(srcA_full[:-1], y, z[8], debtsA, len(c.free))
        c.flip(y[:-1])
        c.reclaim([c0])

    c.install(jA, undoA)
    fA = c.ops[jA:]
    c.rows.append(["FIVE", list(y[:3] + [c0]), srcA_full, z[8], len(c.free), len(c.free) + 1,
                   c.toffolis_exp(fA), c.toffolis_exp(c.rev(fA))])
    c.cx(z[6], z[8])

    q3 = compute_prod(c, mm[1], mm[2])
    mq3 = wbit(q3)
    _quad_erase(c, w_A3, [(mm[1], mm[3]), (mq3, mm[3] ^ mm[4])], lin_mask=mns)
    _quad_erase(c, w_A2, [(mm[2], mm[3]), (mm[1], mm[4]), (mq3, mm[3] ^ mm[4] ^ mm[5])], lin_mask=mns)
    _quad_erase(c, w_A1, [(mm[1], mm[5]), (mq3, mm[5] ^ mm[6])], lin_mask=mns)

    # STAGE 2: row_hi4 (y[1:8], absorbs h_A @3) + row_B (keeps q3, q33 live!)
    def compute_w4_with_q3():
        j = len(c.ops)
        _sm3 = compute_prod(c, ms, mm[3])
        w = compute_prod(c, mq3, mns ^ wbit(_sm3))
        apply_lin(c, w, mns)
        erase_prod(c, ms, mm[3], _sm3)
        bank = c.free[:]

        def undo():
            mw = c.hmr(w); c.free_([w])
            pay_lin(c, mns, mw)
            pay_prod(c, mq3, mns, mw)
            pay_prod3(c, mq3, ms, mm[3], mw)
            c.reclaim([w])

        c.install(j, undo, bank)
        return w

    def erase_w4_with_q3(w):
        j = len(c.ops)
        bank = c.free[:]
        mw = c.hmr(w); c.free_([w])
        pay_lin(c, mns, mw)
        pay_prod(c, mq3, mns, mw)
        pay_prod3(c, mq3, ms, mm[3], mw)

        def undo():
            _sm3 = compute_prod(c, ms, mm[3])
            _ac_mask(c, mq3, mns ^ wbit(_sm3), w)
            apply_lin(c, w, mns)
            erase_prod(c, ms, mm[3], _sm3)

        c.install(j, undo, bank)

    w4 = compute_w4_with_q3()
    bank_h4 = c.free[:]
    res_h4 = {3: stash_A[4], 4: stash_A[5], 5: stash_A[6]}
    j_h4 = len(c.ops); blk_h4 = len(c.blocks)
    hA = c.alloc()[0]
    c.swap(hA, c0)
    if cap60:
        src_h4_fwd = [None, None, hA, w4, -2, None, None]
        src_h4_rev = [None, None, None, w4, -2, None, None]
        cin_h4 = -1
    else:
        # 32*~s moved into TAIL so max(early) == 225 <= 255 on ALL 2^20 P! (ZERO splice needed!)
        src_h4_fwd = [None, None, hA, w4, None, None, None]
        src_h4_rev = [None, None, None, w4, None, None, None]
        cin_h4 = ONE
    debts_h4 = NW.fwd(c, src_h4_fwd, y[1:8], cin_h4, reserved=res_h4)
    c.ops.append(("HMR", hA, stash_A[3]))
    c.free_([hA])

    def undo_h4():
        c.free_([c0])
        c.flip(y[1:-1])
        game_c0(src_h4_rev[:-1], y[1:8], cin_h4, debts_h4, len(c.free))
        c.flip(y[1:-1])
        c.reclaim([c0])

    c.install(j_h4, undo_h4, bank_h4)
    if cap60:
        c.ops[j_h4 + 1 : -1] = splice(c, c.ops[j_h4 + 1 : -1], {-1, -2}, z[1], lambda q_id, t: c.x(t))
        c.blocks[blk_h4] = splice(c, c.blocks[blk_h4], {-1, -2}, z[1], lambda q_id, t: c.x(t))
    f_h4 = c.ops[j_h4:]
    c.rows.append(["FIVE", list(y[1:8]), src_h4_fwd, cin_h4, len(bank_h4) - 1, len(bank_h4) + 1,
                   c.toffolis_exp(f_h4), c.toffolis_exp(c.rev(f_h4))])

    erase_w4_with_q3(w4)
    q33 = compute_prod(c, mq3, mm[3])
    mq33 = wbit(q33)

    def compute_B1():
        j = len(c.ops)
        _p34 = compute_prod(c, mm[3], mm[4])
        w = c.alloc()[0]
        _ac_mask(c, mm[2] ^ mq3, mm[4], w)
        xor_prod(c, mm[1], wbit(_p34), w)
        apply_lin(c, w, mq3 ^ mq33 ^ mns)
        erase_prod(c, mm[3], mm[4], _p34)
        bank = c.free[:]

        def undo():
            mw = c.hmr(w); c.free_([w])
            pay_lin(c, mq3 ^ mq33 ^ mns, mw)
            pay_prod(c, mm[2] ^ mq3, mm[4], mw)
            pay_prod3(c, mm[1], mm[3], mm[4], mw)
            c.reclaim([w])

        c.install(j, undo, bank)
        return w

    def erase_B1(w):
        j = len(c.ops)
        bank = c.free[:]
        mw = c.hmr(w); c.free_([w])
        pay_lin(c, mq3 ^ mq33 ^ mns, mw)
        pay_prod(c, mm[2] ^ mq3, mm[4], mw)
        pay_prod3(c, mm[1], mm[3], mm[4], mw)

        def undo():
            _p34 = compute_prod(c, mm[3], mm[4])
            _ac_mask(c, mm[2] ^ mq3, mm[4], w)
            xor_prod(c, mm[1], wbit(_p34), w)
            apply_lin(c, w, mq3 ^ mq33 ^ mns)
            erase_prod(c, mm[3], mm[4], _p34)

        c.install(j, undo, bank)

    w_B1 = compute_B1()
    c.cx(q33, q3)
    apply_lin(c, q33, mns)
    c.x(z[2])
    if not cap60: c.x(z[1])
    add_c0([w_B1, q33, z[2], q3], y, z[1], False)
    if not cap60: c.x(z[1])
    c.x(z[2])
    apply_lin(c, q33, mns)
    c.cx(q33, q3)
    erase_B1(w_B1)

    # STAGE 3: ROW_4_and_tc (consumes live q3 & q33 directly for cap60 + A0 + B0 -> -5.00 T!)
    def _erase_A0_B0_pair_5free(w_A0, w_B0):
        mA = c.hmr(w_A0); mB = c.hmr(w_B0)
        c.free_([w_A0, w_B0])
        pay_lin(c, mns, mA)
        pay_prod(c, mm[2], mm[5], mA)
        pay_prod(c, mm[1], mm[6], mA)
        pay_prod3(c, mm[1], mm[2], mm[5] ^ mm[6] ^ mm[7], mA)
        pay_lin(c, mns, mB)
        pay_prod(c, mm[2], CONST ^ mm[3], mB)
        pay_prod3(c, mm[1], mm[3], mm[5], mB)
        _p14 = compute_prod(c, CONST ^ mm[1], mm[4], cond=mB)
        pay_prod3(c, wbit(_p14), mm[2], CONST ^ mm[3], mB)
        erase_prod(c, CONST ^ mm[1], mm[4], _p14, cond=mB)
        if cap60:
            t1 = compute_prod(c, mns, mm[1], cond=mA)
            t2 = compute_prod(c, wbit(t1), mm[2], cond=mA)
            t3 = compute_prod(c, wbit(t2), mm[3], cond=mA)
            t4 = compute_prod(c, wbit(t3), mm[4], cond=mA)
            t5 = compute_prod(c, wbit(t4), mm[5], cond=mA)
            pay_prod3(c, wbit(t5), mm[6], mm[7], mA)
            c.push_cond(mA); pay_prod(c, wbit(t5), mm[6], mB); c.pop_cond()
            erase_prod(c, wbit(t4), mm[5], t5, cond=mA)
            erase_prod(c, wbit(t3), mm[4], t4, cond=mA)
            erase_prod(c, wbit(t2), mm[3], t3, cond=mA)
            erase_prod(c, wbit(t1), mm[2], t2, cond=mA)
            erase_prod(c, mns, mm[1], t1, cond=mA)
            c.bit_store0(mB, mA)
            t1 = compute_prod(c, mns, mm[1], cond=mB)
            t2 = compute_prod(c, wbit(t1), mm[2], cond=mB)
            t3 = compute_prod(c, wbit(t2), mm[3], cond=mB)
            t4 = compute_prod(c, wbit(t3), mm[4], cond=mB)
            pay_prod3(c, wbit(t4), mm[5], mm[6], mB)
            erase_prod(c, wbit(t3), mm[4], t4, cond=mB)
            erase_prod(c, wbit(t2), mm[3], t3, cond=mB)
            erase_prod(c, wbit(t1), mm[2], t2, cond=mB)
            erase_prod(c, mns, mm[1], t1, cond=mB)

    def _recompute_A0_B0_from_5free(w_A0_tgt, w_B0_tgt):
        c.reclaim([w_B0_tgt])
        c.free.remove(w_A0_tgt); c.free.insert(0, w_A0_tgt)
        _q3 = compute_prod(c, mm[1], mm[2])
        _mq3 = wbit(_q3)
        if cap60:
            t2 = compute_prod(c, mns, _mq3)
            t3 = compute_prod(c, wbit(t2), mm[3])
            mt2 = c.hmr(t2); c.free_([t2])
            pay_prod(c, mns, _mq3, mt2)
            t4 = compute_prod(c, wbit(t3), mm[4])
            t5 = compute_prod(c, wbit(t4), mm[5])
            compute_prod(c, wbit(t5), mm[6], out=w_B0_tgt)
            erase_prod(c, wbit(t4), mm[5], t5)
            erase_prod(c, wbit(t3), mm[4], t4)
            mt3 = c.hmr(t3); c.free_([t3])
            pay_prod3(c, mns, _mq3, mm[3], mt3)
            c.reclaim([w_A0_tgt])
            compute_prod(c, wbit(w_B0_tgt), mm[7], out=w_A0_tgt)
        else:
            c.reclaim([w_A0_tgt])
        apply_lin(c, w_A0_tgt, mns)
        xor_prod(c, mm[2], mm[5], w_A0_tgt)
        xor_prod(c, mm[1], mm[6], w_A0_tgt)
        xor_prod(c, _mq3, mm[5] ^ mm[6] ^ mm[7], w_A0_tgt)
        apply_lin(c, w_B0_tgt, mns)
        _u = compute_prod(c, mm[2] ^ _mq3, mm[4])
        apply_lin(c, _u, mm[2])
        xor_prod(c, CONST ^ mm[3], wbit(_u), w_B0_tgt)
        apply_lin(c, _u, mm[2])
        erase_prod(c, mm[2] ^ _mq3, mm[4], _u)
        _p13 = compute_prod(c, mm[1], mm[3])
        xor_prod(c, wbit(_p13), mm[5], w_B0_tgt)
        erase_prod(c, mm[1], mm[3], _p13)
        erase_prod(c, mm[1], mm[2], _q3)

    j_ab = len(c.ops)
    if cap60:
        t4 = compute_prod(c, mns, mq33)
        t5 = compute_prod(c, wbit(t4), mm[4])
        mt4 = c.hmr(t4); c.free_([t4])
        pay_prod(c, mns, mq33, mt4)
        t6 = compute_prod(c, wbit(t5), mm[5])
        w_B0 = compute_prod(c, wbit(t6), mm[6])
        erase_prod(c, wbit(t5), mm[5], t6)
        mt5 = c.hmr(t5); c.free_([t5])
        pay_prod3(c, mns, mq33, mm[4], mt5)
        erase_prod(c, mq3, mm[3], q33)
        w_A0 = compute_prod(c, wbit(w_B0), mm[7])
    else:
        erase_prod(c, mq3, mm[3], q33)
        w_B0, w_A0 = c.alloc(2)
    apply_lin(c, w_A0, mns)
    xor_prod(c, mm[2], mm[5], w_A0)
    xor_prod(c, mm[1], mm[6], w_A0)
    xor_prod(c, mq3, mm[5] ^ mm[6] ^ mm[7], w_A0)
    apply_lin(c, w_B0, mns)
    _u = compute_prod(c, mm[2] ^ mq3, mm[4])
    apply_lin(c, _u, mm[2])
    xor_prod(c, CONST ^ mm[3], wbit(_u), w_B0)
    apply_lin(c, _u, mm[2])
    erase_prod(c, mm[2] ^ mq3, mm[4], _u)
    _p13 = compute_prod(c, mm[1], mm[3])
    xor_prod(c, wbit(_p13), mm[5], w_B0)
    erase_prod(c, mm[1], mm[3], _p13)
    erase_prod(c, mm[1], mm[2], q3)
    bank_ab = c.free[:]

    def undo_ab():
        _erase_A0_B0_pair_5free(w_A0, w_B0)
        c.reclaim([q3, q33])
        _ac_mask(c, mm[1], mm[2], q3)
        _ac_mask(c, mq3, mm[3], q33)

    c.install(j_ab, undo_ab, bank_ab)

    def _compute_tc(w_tc_tgt=None):
        _a = compute_maj(c, h_list[0], h_list[1], h_list[2])
        _b = compute_maj(c, h012, h_list[3], h_list[4])
        w_tc = compute_maj(c, wbit(_a) ^ wbit(_b) ^ s_sq1, wbit(w_A0), wbit(w_B0), out=w_tc_tgt)
        erase_maj(c, h012, h_list[3], h_list[4], _b)
        erase_maj(c, h_list[0], h_list[1], h_list[2], _a)
        return w_tc

    def _erase_tc(w_tc):
        mtc = c.hmr(w_tc); c.free_([w_tc])
        _a = compute_maj(c, h_list[0], h_list[1], h_list[2], cond=mtc)
        _b = compute_maj(c, h012, h_list[3], h_list[4], cond=mtc)
        c.push_cond(mtc); pay_maj(c, wbit(_a) ^ wbit(_b) ^ s_sq1, wbit(w_A0), wbit(w_B0), mtc); c.pop_cond()
        erase_maj(c, h012, h_list[3], h_list[4], _b, cond=mtc)
        erase_maj(c, h_list[0], h_list[1], h_list[2], _a, cond=mtc)

    j_ctc = len(c.ops)
    w_tc = _compute_tc()
    bank_ctc = c.free[:]
    c.install(j_ctc, lambda: (_erase_tc(w_tc), c.reclaim([w_tc])), bank_ctc)

    src4, t4 = row_src(4, len(y))
    add_c0(src4, y, w_tc, False)
    untouch(4, t4)

    j_etc = len(c.ops); bank_etc = c.free[:]
    _erase_tc(w_tc)
    c.install(j_etc, lambda: _compute_tc(w_tc_tgt=w_tc), bank_etc)

    j_eab = len(c.ops)
    _erase_A0_B0_pair_5free(w_A0, w_B0)
    c.install(j_eab, lambda: _recompute_A0_B0_from_5free(w_A0, w_B0))

    # STAGES 4..7: row(5+6) [B1], row(3) [csq2], row(2) [B0], row(1) [csq1], TAIL + fixup
    _emit_l7_late_stages(
        c, L_w, y, z, B_list, h_list, h012, first, second, s_sq1,
        mns, carry_bits, add_c0, add_c1, add_c2,
        row_src, untouch, tail_has_32ns=(not cap60),
    )
    return y[7:]


# =============================================================================
# L=7 BUILDER 2: j61_L7_h5_oct8_13and_Hge0_cap60 (ZERO-CAP H>=0 CHAMPION!)
# =============================================================================
def _build_l7_oct8(c, L_w, T_w, carry_bits, use_a3opt):
    L_w = list(L_w)
    T_w = list(T_w)
    assert len(L_w) == 7 and len(T_w) == 13 and carry_bits in (2, 3) and len(c.free) >= 6
    c.tag("FIVE")

    z = [None] + T_w[::-1]
    ms = wbit(z[1])
    mns = CONST ^ ms
    mm = [None] + [ms ^ wbit(z[k + 1]) for k in range(1, 13)]

    def at_m(i, j):
        return wbit(z[i]) ^ wbit(z[j]) ^ (CONST if i == 1 else 0)

    def row_src(i, width):
        src = []; touched = []
        for e in range(width):
            j = 14 - i - e
            if i < j <= 13:
                c.cx(z[i], z[j])
                if i == 1: c.x(z[j])
                src.append(z[j]); touched.append(z[j])
            else:
                src.append(None)
        return src, touched

    def untouch(i, touched):
        for w in reversed(touched):
            if i == 1: c.x(w)
            c.cx(z[i], w)

    B_list = [at_m(i, 15 - i) for i in range(2, 8)]
    h_list = [at_m(i, 16 - i) for i in range(3, 8)]
    first = B_list[0] ^ B_list[1] ^ B_list[2]
    second = B_list[3] ^ B_list[4] ^ B_list[5]
    h012 = h_list[0] ^ h_list[1] ^ h_list[2]
    s_sq1 = first ^ second ^ CONST

    if carry_bits == 3:
        mgr = _Astra3Opt(c) if use_a3opt else _Astra3(c)
        add_c0 = lambda src, tgt, cin, last: mgr.add_row_c0(c, src, tgt, cin, is_last_c0=last)
        add_c1 = lambda src, tgt, cin, last: mgr.add_row_c1(c, src, tgt, cin, is_last_c1=last)
        add_c2 = lambda src, tgt, cin, last: mgr.add_row_c2(c, src, tgt, cin, is_last_c2=last)
        game_c0 = lambda src, tgt, cin, debts, C: mgr.game_add_c0(c, src, tgt, cin, debts, C)
    else:
        mgr = _Astra2(c)
        add_c0 = lambda src, tgt, cin, last: mgr.add_row_c0(c, src, tgt, cin, is_last_c0=last)
        add_c1 = lambda src, tgt, cin, last: mgr.add_row_full(c, src, tgt, cin, is_last_c1=False)
        add_c2 = lambda src, tgt, cin, last: mgr.add_row_full(c, src, tgt, cin, is_last_c1=last)
        game_c0 = lambda src, tgt, cin, debts, C: mgr.game_add_c0(c, src, tgt, cin, debts, C)

    c.flip(L_w)
    c0 = c.alloc()[0]
    y = L_w + [c0]  # 8 bits, 5 free wires

    # STAGE 1: row_R stashed @5 (5.00 T fwd!)
    q3 = compute_prod(c, mm[1], mm[2])
    mq3 = wbit(q3)
    w_R3 = _quad_compute(c, [(mq3, mm[4])], lin_mask=mns)
    w_R2 = _quad_compute(c, [(mm[1], mm[4]), (mq3, mm[4] ^ mm[5])], lin_mask=mns)

    def compute_R1():
        j = len(c.ops)
        _k2 = compute_prod(c, mm[2] ^ mq3, mm[3])
        w = c.alloc()[0]
        _ac_mask(c, mm[1], mm[5], w)
        xor_prod(c, mq3, mm[5] ^ mm[6], w)
        xor_prod(c, wbit(_k2), mm[4], w)
        apply_lin(c, w, mns)
        erase_prod(c, mm[2] ^ mq3, mm[3], _k2)
        bank = c.free[:]

        def undo():
            mw = c.hmr(w); c.free_([w])
            pay_lin(c, mns, mw)
            pay_prod(c, mm[1], mm[5], mw)
            pay_prod(c, mq3, mm[5] ^ mm[6], mw)
            pay_prod3(c, mm[2] ^ mq3, mm[3], mm[4], mw)
            c.reclaim([w])

        c.install(j, undo, bank)
        return w

    def erase_R1(w):
        j = len(c.ops)
        bank = c.free[:]
        mw = c.hmr(w); c.free_([w])
        pay_lin(c, mns, mw)
        pay_prod(c, mm[1], mm[5], mw)
        pay_prod(c, mq3, mm[5] ^ mm[6], mw)
        pay_prod3(c, mm[2] ^ mq3, mm[3], mm[4], mw)

        def undo():
            _k2 = compute_prod(c, mm[2] ^ mq3, mm[3])
            _ac_mask(c, mm[1], mm[5], w)
            xor_prod(c, mq3, mm[5] ^ mm[6], w)
            xor_prod(c, wbit(_k2), mm[4], w)
            apply_lin(c, w, mns)
            erase_prod(c, mm[2] ^ mq3, mm[3], _k2)

        c.install(j, undo, bank)

    w_R1 = compute_R1()
    erase_prod(c, mm[1], mm[2], q3)

    stash_R = {5: c.bit(), 6: c.bit()}
    c.cx(z[6], z[8])
    jR = len(c.ops); blkR = len(c.blocks)
    srcR_full = [w_R1, w_R2, w_R3, -1, -2, None, None, None]
    debtsR = NW.fwd(c, srcR_full[:5] + [None], y[:5] + [c0], z[8])
    for pos, mb in stash_R.items():
        debtsR[pos] = mb

    def undoR():
        c.free_([c0]); c.flip(y[:-1])
        game_c0(srcR_full[:-1], y, z[8], debtsR, len(c.free))
        c.flip(y[:-1]); c.reclaim([c0])

    c.install(jR, undoR)
    c.ops[jR + 1 : -1] = splice(c, c.ops[jR + 1 : -1], {-1, -2}, z[1], lambda q_id, t: c.x(t))
    c.blocks[blkR] = splice(c, c.blocks[blkR], {-1, -2}, z[1], lambda q_id, t: c.x(t))
    fR = c.ops[jR:]
    c.rows.append(["FIVE", list(y[:5] + [c0]), srcR_full, z[8], len(c.free), len(c.free) + 1,
                   c.toffolis_exp(fR), c.toffolis_exp(c.rev(fR))])
    c.cx(z[6], z[8])

    q3 = compute_prod(c, mm[1], mm[2])
    mq3 = wbit(q3)
    erase_R1(w_R1)
    _quad_erase(c, w_R2, [(mm[1], mm[4]), (mq3, mm[4] ^ mm[5])], lin_mask=mns)
    _quad_erase(c, w_R3, [(mq3, mm[4])], lin_mask=mns)

    # STAGE 2: row_b8_hi (y[1:8], absorbs h_R @5) + row_b8_lo (keeps w_p23 -> w_B0c AND q3 -> w_R0!)
    w_b3 = compute_prod(c, mm[1], mm[2] ^ mm[3])
    w_q33 = compute_prod(c, mq3, mm[3])
    erase_prod(c, mm[1], mm[2], q3)

    apply_lin(c, w_b3, mns); apply_lin(c, w_q33, mns)
    c.x(z[1])
    bank_bhi = c.free[:]
    j_bhi = len(c.ops)
    hR = c.alloc()[0]
    c.swap(hR, c0)
    src_bhi_fwd = [None, None, w_b3, w_q33, hR, None, None]
    src_bhi_rev = [None, None, w_b3, w_q33, None, None, None]
    debts_bhi = NW.fwd(c, src_bhi_fwd, y[1:8], z[1], reserved={5: stash_R[6]})
    c.ops.append(("HMR", hR, stash_R[5]))
    c.free_([hR])

    def undo_bhi():
        c.free_([c0]); c.flip(y[1:-1])
        game_c0(src_bhi_rev[:-1], y[1:8], z[1], debts_bhi, len(c.free))
        c.flip(y[1:-1]); c.reclaim([c0])

    c.install(j_bhi, undo_bhi, bank_bhi)
    c.x(z[1])
    f_bhi = c.ops[j_bhi:]
    c.rows.append(["FIVE", list(y[1:8]), src_bhi_fwd, z[1], len(bank_bhi) - 1, len(bank_bhi) + 1,
                   c.toffolis_exp(f_bhi), c.toffolis_exp(c.rev(f_bhi))])

    apply_lin(c, w_q33, mns); apply_lin(c, w_b3, mns)
    erase_prod(c, mm[1], mm[2] ^ mm[3], w_b3)

    q3 = compute_prod(c, mm[1], mm[2]); mq3 = wbit(q3)
    erase_prod(c, mq3, mm[3], w_q33)

    w_p23 = compute_prod(c, mm[2], mm[3])

    j_b02 = len(c.ops)
    w_b0 = compute_prod(c, mq3, CONST ^ mm[3]); apply_lin(c, w_b0, mns)
    w_b2 = compute_prod(c, mm[1] ^ mq3, mm[3]); apply_lin(c, w_b2, mm[1] ^ mns)
    erase_prod(c, mm[1], mm[2], q3)
    bank_b02 = c.free[:]

    def undo_b02():
        m2_b = c.hmr(w_b2); c.free_([w_b2])
        pay_lin(c, mm[1] ^ mns, m2_b); pay_prod(c, mm[1], mm[3], m2_b); pay_prod3(c, mm[1], mm[2], mm[3], m2_b)
        m0_b = c.hmr(w_b0); c.free_([w_b0])
        pay_lin(c, mns, m0_b); pay_prod3(c, mm[1], mm[2], CONST ^ mm[3], m0_b)
        c.reclaim([q3]); _ac_mask(c, mm[1], mm[2], q3)
        c.reclaim([w_b0, w_b2])

    c.install(j_b02, undo_b02, bank_b02)

    apply_lin(c, w_p23, mns)
    add_c0([w_b0, w_p23, w_b2], y, z[1], False)
    # Transform w_p23 = (m2&m3)^~s in-place into w_B0c = (m2&~m3)^~s via 1 apply_lin(m2) (0.00 T!)
    apply_lin(c, w_p23, mm[2])
    w_B0c = w_p23

    # Recompute q3, erase w_b0, w_b2 for 0 T, and keep BOTH w_B0c and q3 live into ROW_4_and_tc!
    q3 = compute_prod(c, mm[1], mm[2]); mq3 = wbit(q3)
    apply_lin(c, w_b2, mm[1] ^ mns); erase_prod(c, mm[1] ^ mq3, mm[3], w_b2)
    apply_lin(c, w_b0, mns); erase_prod(c, mq3, CONST ^ mm[3], w_b0)

    # STAGE 3: ROW_4_and_tc (consumes live q3 & reuses live w_B0c!)
    def _erase_R0(w):
        mR = c.hmr(w); c.free_([w])
        pay_lin(c, mns, mR)
        pay_prod(c, mm[1], mm[6], mR)
        pay_prod3(c, mm[1], mm[2], mm[6] ^ mm[7], mR)
        _p15 = compute_prod(c, CONST ^ mm[1], mm[5], cond=mR)
        pay_prod3(c, wbit(_p15), mm[2], mm[3], mR)
        erase_prod(c, CONST ^ mm[1], mm[5], _p15, cond=mR)

    def _compute_R0_from_scratch(w_tgt):
        _q3 = compute_prod(c, mm[1], mm[2]); _mq3 = wbit(_q3)
        _k2 = compute_prod(c, mm[2] ^ _mq3, mm[3])
        _ac_mask(c, mm[1], mm[6], w_tgt)
        xor_prod(c, _mq3, mm[6] ^ mm[7], w_tgt)
        xor_prod(c, wbit(_k2), mm[5], w_tgt)
        apply_lin(c, w_tgt, mns)
        erase_prod(c, mm[2] ^ _mq3, mm[3], _k2)
        erase_prod(c, mm[1], mm[2], _q3)

    j_cr0 = len(c.ops)
    _k2 = compute_prod(c, mm[2] ^ mq3, mm[3])
    w_R0 = c.alloc()[0]
    _ac_mask(c, mm[1], mm[6], w_R0)
    xor_prod(c, mq3, mm[6] ^ mm[7], w_R0)
    xor_prod(c, wbit(_k2), mm[5], w_R0)
    apply_lin(c, w_R0, mns)
    erase_prod(c, mm[2] ^ mq3, mm[3], _k2)
    erase_prod(c, mm[1], mm[2], q3)
    bank_cr0 = c.free[:]

    def undo_cr0():
        _erase_R0(w_R0)
        c.reclaim([q3])
        _ac_mask(c, mm[1], mm[2], q3)

    c.install(j_cr0, undo_cr0, bank_cr0)

    def _compute_tc_oct(w_tc_tgt=None):
        _a = compute_maj(c, h_list[0], h_list[1], h_list[2])
        _b = compute_maj(c, h012, h_list[3], h_list[4])
        w_tc = compute_maj(c, wbit(_a) ^ wbit(_b) ^ s_sq1, wbit(w_R0), wbit(w_B0c), out=w_tc_tgt)
        erase_maj(c, h012, h_list[3], h_list[4], _b)
        erase_maj(c, h_list[0], h_list[1], h_list[2], _a)
        return w_tc

    def _erase_tc_oct(w_tc):
        mtc = c.hmr(w_tc); c.free_([w_tc])
        _a = compute_maj(c, h_list[0], h_list[1], h_list[2], cond=mtc)
        _b = compute_maj(c, h012, h_list[3], h_list[4], cond=mtc)
        c.push_cond(mtc); pay_maj(c, wbit(_a) ^ wbit(_b) ^ s_sq1, wbit(w_R0), wbit(w_B0c), mtc); c.pop_cond()
        erase_maj(c, h012, h_list[3], h_list[4], _b, cond=mtc)
        erase_maj(c, h_list[0], h_list[1], h_list[2], _a, cond=mtc)

    j_ctc = len(c.ops)
    w_tc = _compute_tc_oct()
    bank_ctc = c.free[:]
    c.install(j_ctc, lambda: (_erase_tc_oct(w_tc), c.reclaim([w_tc])), bank_ctc)

    src4, t4 = row_src(4, len(y))
    add_c0(src4, y, w_tc, False)
    untouch(4, t4)

    j_etc = len(c.ops); bank_etc = c.free[:]
    _erase_tc_oct(w_tc)
    c.install(j_etc, lambda: _compute_tc_oct(w_tc_tgt=w_tc), bank_etc)

    j_er0 = len(c.ops); bank_er0 = c.free[:]
    _erase_R0(w_R0)
    c.install(j_er0, lambda: _compute_R0_from_scratch(w_R0), bank_er0)

    apply_lin(c, w_B0c, mns)
    erase_prod(c, mm[2], CONST ^ mm[3], w_B0c)

    # STAGES 4..7: row(5+6) [B1], row(3) [csq2], row(2) [B0], row(1) [csq1], TAIL + fixup
    _emit_l7_late_stages(
        c, L_w, y, z, B_list, h_list, h012, first, second, s_sq1,
        mns, carry_bits, add_c0, add_c1, add_c2,
        row_src, untouch, tail_has_32ns=False,
    )
    return y[7:]


# =============================================================================
# L=6 REFERENCE BUILDER: j61_L6_h5_4qP2_nocap_ubm1 (EVEN-U, 6+2)
# =============================================================================
def _build_l6_4qP2(c, L_w, T_w):
    L_w = list(L_w)
    T_w = list(T_w)
    assert len(L_w) == 6 and len(T_w) == 14 and len(c.free) >= 6
    c.tag("FIVE")

    z = [None] + T_w[::-1]
    ms = wbit(z[1])
    mns = CONST ^ ms
    mm = [None] + [ms ^ wbit(z[k + 1]) for k in range(1, 8)]

    def at_m(i, j):
        return wbit(z[i]) ^ wbit(z[j]) ^ (CONST if i == 1 else 0)

    def row_src(i, width):
        src = []; touched = []
        for e in range(width):
            j = 14 - i - e
            if i < j <= 14:
                c.cx(z[i], z[j])
                if i == 1: c.x(z[j])
                src.append(z[j]); touched.append(z[j])
            else:
                src.append(None)
        return src, touched

    def untouch(i, touched):
        for w in reversed(touched):
            if i == 1: c.x(w)
            c.cx(z[i], w)

    mgr = _Astra2(c)
    B_list = [at_m(i, 15 - i) for i in range(1, 8)]
    h_list = [at_m(i, 16 - i) for i in range(2, 7)]
    first = B_list[0] ^ B_list[1] ^ B_list[2]
    second = B_list[3] ^ B_list[4] ^ B_list[5]
    odd = first ^ second ^ B_list[6]
    h012 = h_list[0] ^ h_list[1] ^ h_list[2]

    M_const = (8190 - 1 + 66) // 2
    ca = (-M_const) % 64

    c.flip(L_w)
    c0 = c.alloc()[0]
    y = L_w + [c0]  # 7 bits, 5 free

    # EARLY ROW 1: row_AP on y[1:] stashed @4
    q3 = compute_prod(c, mm[1], mm[2])
    mq3 = wbit(q3)
    w_A1 = _quad_compute(c, [(mm[1], mm[4]), (mq3, mm[4] ^ mm[5])], lin_mask=mns)
    w_A2 = _quad_compute(c, [(mm[1], mm[3]), (mq3, mm[3] ^ mm[4])], lin_mask=mns)

    apply_lin(c, q3, mns)
    stash_y1 = {3: c.bit(), 4: c.bit()}
    j1 = len(c.ops)
    src1 = [w_A1, w_A2, None, None, None, None]
    debts1 = NW.fwd(c, src1[:3] + [None], y[1:4] + [c0], q3)
    debts1[3] = stash_y1[3]; debts1[4] = stash_y1[4]

    def undo1():
        c.free_([c0]); c.flip(y[1:-1])
        mgr.game_add_c0(c, src1[:-1], y[1:], q3, debts1, len(c.free))
        c.flip(y[1:-1]); c.reclaim([c0])

    c.install(j1, undo1)
    f1 = c.ops[j1:]
    c.rows.append(["FIVE", list(y[1:4] + [c0]), src1, q3, len(c.free), len(c.free) + 1,
                   c.toffolis_exp(f1), c.toffolis_exp(c.rev(f1))])
    apply_lin(c, q3, mns)
    _quad_erase(c, w_A2, [(mm[1], mm[3]), (mq3, mm[3] ^ mm[4])], lin_mask=mns)
    _quad_erase(c, w_A1, [(mm[1], mm[4]), (mq3, mm[4] ^ mm[5])], lin_mask=mns)

    # EARLY ROW 2: row(6) absorbing h @4
    q33 = compute_prod(c, mq3, mm[3])
    apply_lin(c, q33, mns)
    c.cx(z[6], z[8]); c.cx(z[6], z[7])
    bank2 = c.free[:]
    j2 = len(c.ops); blk2 = len(c.blocks)
    h2 = c.alloc()[0]
    c.swap(h2, c0)
    src2_fwd = [z[8], -1, -2, q33, h2, None, None]
    src2_rev = [z[8], -1, -2, q33, None, None, None]
    debts2 = NW.fwd(c, src2_fwd, y, None, reserved={5: stash_y1[4]})
    c.ops.append(("HMR", h2, stash_y1[3])); c.free_([h2])

    def undo2():
        c.free_([c0]); c.flip(y[:-1])
        mgr.game_add_c0(c, src2_rev[:-1], y, None, debts2, len(c.free))
        c.flip(y[:-1]); c.reclaim([c0])

    c.install(j2, undo2, bank2)
    c.ops[j2 + 1 : -1] = splice(c, c.ops[j2 + 1 : -1], {-1, -2}, z[7],
                                lambda q_id, t: c.x(t) if q_id == -1 else None)
    c.blocks[blk2] = splice(c, c.blocks[blk2], {-1, -2}, z[7],
                            lambda q_id, t: c.x(t) if q_id == -1 else None)
    f2 = c.ops[j2:]
    c.rows.append(["FIVE", list(y), src2_fwd, None, len(bank2) - 1, len(bank2) + 1,
                   c.toffolis_exp(f2), c.toffolis_exp(c.rev(f2))])
    c.cx(z[6], z[7]); c.cx(z[6], z[8])
    apply_lin(c, q33, mns)
    erase_prod(c, mq3, mm[3], q33)

    # EARLY ROW 3: row_Bhi (is_last_c0=True)
    def _build_rp1(q3_w, w_tgt=None):
        _mq3 = wbit(q3_w)
        _t56 = compute_prod(c, mm[2], mm[5])
        xor_prod(c, mm[1] ^ _mq3, mm[6], _t56)
        _um3 = compute_prod(c, mm[2] ^ _mq3, mm[4] ^ mm[5])
        xor_prod(c, mm[4], wbit(_t56), _um3)
        mt = c.hmr(_t56); c.free_([_t56])
        pay_prod(c, mm[2], mm[5], mt)
        pay_prod(c, mm[1] ^ _mq3, mm[6], mt)
        if w_tgt is None:
            w = compute_prod(c, mm[3], wbit(_um3))
        else:
            w = w_tgt
            _ac_mask(c, mm[3], wbit(_um3), w)
        apply_lin(c, w, mns)
        mu = c.hmr(_um3); c.free_([_um3])
        pay_prod(c, mm[2] ^ _mq3, mm[4] ^ mm[5], mu)
        pay_prod3(c, mm[2], mm[4], mm[5], mu)
        pay_prod3(c, mm[1] ^ _mq3, mm[4], mm[6], mu)
        return w

    def _pay_prod_c2(mA, mB, c_outer, c_inner):
        def _do(x, y):
            c.push_cond(c_outer)
            c.cz(x, y, c_inner)
            c.pop_cond()
        _eval_pair(c, mA, mB, _do)

    def _erase_rp1(q3_w, w):
        _mq3 = wbit(q3_w)
        mw = c.hmr(w); c.free_([w])
        pay_lin(c, mns, mw)
        rt56 = compute_prod(c, mm[2], mm[5], cond=mw)
        _eval_pair(c, mm[1] ^ _mq3, mm[6], lambda x, y: (c.push_cond(mw), c.ccx(x, y, rt56), c.pop_cond()))
        rum3 = compute_prod(c, mm[2] ^ _mq3, mm[4] ^ mm[5], cond=mw)
        _eval_pair(c, mm[4], wbit(rt56), lambda x, y: (c.push_cond(mw), c.ccx(x, y, rum3), c.pop_cond()))
        pay_prod(c, mm[3], wbit(rum3), mw)
        mu = c.hmr(rum3); c.free_([rum3])
        _pay_prod_c2(mm[2] ^ _mq3, mm[4] ^ mm[5], mw, mu)
        _pay_prod_c2(mm[4], wbit(rt56), mw, mu)
        mt = c.hmr(rt56); c.free_([rt56])
        _pay_prod_c2(mm[2], mm[5], mw, mt)
        _pay_prod_c2(mm[1] ^ _mq3, mm[6], mw, mt)

    j_crp1 = len(c.ops)
    w_rp1 = _build_rp1(q3)
    bank_crp1 = c.free[:]
    c.install(j_crp1, lambda: (_erase_rp1(q3, w_rp1), c.reclaim([w_rp1])), bank_crp1)

    w_B0 = compute_maj(c, B_list[0], B_list[1], B_list[2])
    apply_lin(c, q3, mns); c.x(z[2])
    mgr.add_row_c0(c, [w_B0, w_rp1, z[2], q3], y, None, is_last_c0=True)
    c.x(z[2]); apply_lin(c, q3, mns)
    erase_maj(c, B_list[0], B_list[1], B_list[2], w_B0)

    j_erp1 = len(c.ops); bank_erp1 = c.free[:]
    _erase_rp1(q3, w_rp1)
    c.install(j_erp1, lambda: _build_rp1(q3, w_tgt=w_rp1), bank_erp1)

    # LATE ROWS: allocate c1 (8-bit y)
    c1 = c.alloc()[0]
    y.append(c1)

    w_A0 = _quad_compute(c, [(mm[2], mm[3]), (mm[1], mm[5]), (mq3, mm[3] ^ mm[5] ^ mm[6])], lin_mask=mns)
    src5, t5 = row_src(5, len(y))
    src5[5] = -1; src5[6] = -2
    j5 = len(c.ops); blk5 = len(c.blocks)
    mgr.add_row_full(c, src5, y, w_A0, is_last_c1=False)
    c.ops[j5 + 1 : -1] = splice(c, c.ops[j5 + 1 : -1], {-1, -2}, z[1],
                                lambda q_id, t: c.x(t) if q_id == -1 else None)
    c.blocks[blk5] = splice(c, c.blocks[blk5], {-1, -2}, z[1],
                            lambda q_id, t: c.x(t) if q_id == -1 else None)
    untouch(5, t5)
    _quad_erase(c, w_A0, [(mm[2], mm[3]), (mm[1], mm[5]), (mq3, mm[3] ^ mm[5] ^ mm[6])], lin_mask=mns)

    def _compute_rp0(q3_w):
        _mq3 = wbit(q3_w)
        j = len(c.ops)
        _p34 = compute_prod(c, mm[3], mm[4])
        _p3x = compute_prod(c, mm[3], mm[4] ^ mm[5])
        w = compute_prod(c, mm[2], wbit(_p3x))
        xor_prod(c, mm[1] ^ _mq3, wbit(_p34) ^ mm[6], w)
        apply_lin(c, w, mm[2] ^ _mq3 ^ mns)
        erase_prod(c, mm[3], mm[4] ^ mm[5], _p3x)
        erase_prod(c, mm[3], mm[4], _p34)
        bank = c.free[:]

        def undo():
            mw = c.hmr(w); c.free_([w])
            pay_lin(c, mm[2] ^ _mq3 ^ mns, mw)
            pay_prod(c, mm[1] ^ _mq3, mm[6], mw)
            pay_prod3(c, mm[2], mm[3], mm[4] ^ mm[5], mw)
            pay_prod3(c, mm[1] ^ _mq3, mm[3], mm[4], mw)
            c.reclaim([w])

        c.install(j, undo, bank)
        return w

    def _erase_rp0(q3_w, w):
        _mq3 = wbit(q3_w)
        j = len(c.ops); bank = c.free[:]
        mw = c.hmr(w); c.free_([w])
        pay_lin(c, mm[2] ^ _mq3 ^ mns, mw)
        pay_prod(c, mm[1] ^ _mq3, mm[6], mw)
        pay_prod3(c, mm[2], mm[3], mm[4] ^ mm[5], mw)
        pay_prod3(c, mm[1] ^ _mq3, mm[3], mm[4], mw)

        def undo():
            _p34 = compute_prod(c, mm[3], mm[4])
            _p3x = compute_prod(c, mm[3], mm[4] ^ mm[5])
            _ac_mask(c, mm[2], wbit(_p3x), w)
            xor_prod(c, mm[1] ^ _mq3, wbit(_p34) ^ mm[6], w)
            apply_lin(c, w, mm[2] ^ _mq3 ^ mns)
            erase_prod(c, mm[3], mm[4] ^ mm[5], _p3x)
            erase_prod(c, mm[3], mm[4], _p34)

        c.install(j, undo, bank)

    w_rp0 = _compute_rp0(q3)
    src4, t4 = row_src(4, len(y))
    mgr.add_row_full(c, src4, y, w_rp0, is_last_c1=False)
    untouch(4, t4)
    _erase_rp0(q3, w_rp0)
    erase_prod(c, mm[1], mm[2], q3)

    w_B1 = compute_maj(c, B_list[3], B_list[4], B_list[5])
    src3, t3 = row_src(3, len(y))
    mgr.add_row_full(c, src3, y, w_B1, is_last_c1=False)
    untouch(3, t3)
    erase_maj(c, B_list[3], B_list[4], B_list[5], w_B1)

    w_B2 = compute_maj(c, first, second, B_list[6])
    src2, t2 = row_src(2, len(y))
    mgr.add_row_full(c, src2, y, w_B2, is_last_c1=False)
    untouch(2, t2)
    erase_maj(c, first, second, B_list[6], w_B2)

    j_cth = len(c.ops)
    _a = compute_maj(c, h_list[0], h_list[1], h_list[2])
    _b = compute_maj(c, h012, h_list[3], h_list[4])
    w_th = compute_maj(c, wbit(_a), wbit(_b), odd)
    erase_maj(c, h012, h_list[3], h_list[4], _b)
    erase_maj(c, h_list[0], h_list[1], h_list[2], _a)
    bank_cth = c.free[:]

    def undo_cth():
        m = c.hmr(w_th); c.free_([w_th])
        ra = compute_maj(c, h_list[0], h_list[1], h_list[2], cond=m)
        rb = compute_maj(c, h012, h_list[3], h_list[4], cond=m)
        c.push_cond(m); pay_maj(c, wbit(ra), wbit(rb), odd, m); c.pop_cond()
        erase_maj(c, h012, h_list[3], h_list[4], rb, cond=m)
        erase_maj(c, h_list[0], h_list[1], h_list[2], ra, cond=m)
        c.reclaim([w_th])

    c.install(j_cth, undo_cth, bank_cth)

    src1, t1_w = row_src(1, len(y))
    mgr.add_row_full(c, src1, y, w_th, is_last_c1=True)
    untouch(1, t1_w)

    j_eth = len(c.ops); bank_eth = c.free[:]
    m = c.hmr(w_th); c.free_([w_th])
    ra = compute_maj(c, h_list[0], h_list[1], h_list[2], cond=m)
    rb = compute_maj(c, h012, h_list[3], h_list[4], cond=m)
    c.push_cond(m); pay_maj(c, wbit(ra), wbit(rb), odd, m); c.pop_cond()
    erase_maj(c, h012, h_list[3], h_list[4], rb, cond=m)
    erase_maj(c, h_list[0], h_list[1], h_list[2], ra, cond=m)

    def undo_eth():
        _a2 = compute_maj(c, h_list[0], h_list[1], h_list[2])
        _b2 = compute_maj(c, h012, h_list[3], h_list[4])
        _ac_mask(c, wbit(_a2) ^ odd, wbit(_b2) ^ odd, w_th)
        apply_lin(c, w_th, odd)
        erase_maj(c, h012, h_list[3], h_list[4], _b2)
        erase_maj(c, h_list[0], h_list[1], h_list[2], _a2)

    c.install(j_eth, undo_eth, bank_eth)

    c.flip(L_w)
    c.cx(c0, c1)
    k_add = ((M_const + ca) >> 6) & 3
    if k_add == 1:
        c.cx(c0, c1); c.x(c0)
    elif k_add == 2:
        c.x(c1)
    elif k_add == 3:
        c.x(c0); c.cx(c0, c1)
    return y[6:]


# =============================================================================
# PUBLIC WIRE-AGNOSTIC PRODUCTION API
# =============================================================================
def build_five(c, L, T, variant="j61_L7_h5_4q2and_Hge0_cap60", carry_bits=3, use_a3opt=True):
    """Build fused zero-LUT FIVE on `core.Tape` `c` (wire-agnostic, peak <= 35).

    Args:
        c:          core.Tape with len(c.free) >= 6.
        L:          list of 7 wire indices P[0..6] (or 6 for L=6 variant). Updated in-place to L_out.
        T:          list of 13 wire indices P[7..19] (or 14 for L=6 variant). Untouched on exit.
        variant:    curve key from VARIANTS (default "j61_L7_h5_4q2and_Hge0_cap60").
        carry_bits: 3 (carry = C mod 8, 3 clean wires left) or 2 (carry = C mod 4, 4 clean wires left).
        use_a3opt:  For carry_bits=3: True uses 5-key Astra3Opt (-0.75 T, default); False uses 4-key Astra3.

    Returns:
        carry: list of `carry_bits` newly allocated wire indices holding ((L + H(T)) >> len(L)) mod 2^carry_bits.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; choose from {sorted(VARIANTS)}")
    info = VARIANTS[variant]
    if carry_bits not in info["supported_carry_bits"]:
        raise ValueError(f"Variant {variant!r} supports carry_bits in {info['supported_carry_bits']}, got {carry_bits}")
    L = list(L)
    T = list(T)
    if len(L) != info["L"] or len(T) != info["B"]:
        raise ValueError(f"Variant {variant!r} requires len(L)={info['L']}, len(T)={info['B']}; got {len(L)}, {len(T)}")
    if len(set(L) | set(T)) != len(L) + len(T):
        raise ValueError("L and T wire lists must be disjoint and duplicate-free")
    if set(L + T) & set(c.free):
        raise ValueError("L/T wires overlap c.free")
    if len(c.free) < 6:
        raise ValueError(f"FIVE requires >= 6 clean wires in c.free, got {len(c.free)}")

    if variant == "j61_L7_h5_4q2and_Hge0_cap60":
        return _build_l7_4q2and(c, L, T, carry_bits=carry_bits, cap60=True, use_a3opt=use_a3opt)
    if variant == "j61_L7_h5_4q2and_nocap_ubm1":
        return _build_l7_4q2and(c, L, T, carry_bits=carry_bits, cap60=False, use_a3opt=use_a3opt)
    if variant == "j61_L7_h5_oct8_13and_Hge0_cap60":
        return _build_l7_oct8(c, L, T, carry_bits=carry_bits, use_a3opt=use_a3opt)
    if variant == "j61_L6_h5_4qP2_nocap_ubm1":
        return _build_l6_4qP2(c, L, T)
    raise RuntimeError(f"Unhandled variant {variant!r}")


def build_five_7_3(c, L, T, variant="j61_L7_h5_4q2and_Hge0_cap60", use_a3opt=True):
    """Convenience wrapper: L=7, 7+3 interface (returns [c0, c1, c2] = C mod 8, leaves 3 clean wires)."""
    return build_five(c, L, T, variant=variant, carry_bits=3, use_a3opt=use_a3opt)


def build_five_7_2(c, L, T, variant="j61_L7_h5_4q2and_Hge0_cap60"):
    """Convenience wrapper: L=7, 7+2 interface (returns [c0, c1] = C mod 4, leaves 4 clean wires)."""
    return build_five(c, L, T, variant=variant, carry_bits=2, use_a3opt=False)


def build_five_6_2(c, L, T, variant="j61_L6_h5_4qP2_nocap_ubm1"):
    """Convenience wrapper: L=6, 6+2 interface (returns [c0, c1] = C mod 4, leaves 4 clean wires)."""
    return build_five(c, L, T, variant=variant, carry_bits=2, use_a3opt=False)
