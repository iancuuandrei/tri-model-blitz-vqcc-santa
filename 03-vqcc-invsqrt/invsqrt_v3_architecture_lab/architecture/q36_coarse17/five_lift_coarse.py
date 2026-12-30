# SPDX-License-Identifier: Apache-2.0
"""Complete Q = 36, m = 7, L = 7 `FIVE + LIFT + RECOVER` module (`s15_m5_ex`) on Tape(36).

Exact algebraic architecture (`peak <= 36`, 7 free wires entry -> 6 free wires exit):
  1. `FIVE` (exact `L + hp_l7_s15_m5ex(T) mod 512` -> `L_out[0..6]` + `[c0, c1]`):
     - Stage 1 (`add_Q_u_to_L`): computes `Q_half = Q_rem >> 1` (4 wires) + `m_h` (1 wire, 4-AND SAT),
       adds `Q_u = Q_u3 + 17` (`Q_u3 in [0, 7]`) into `L[0..6] -> A_lo[0..7] = L[0..6] + [pad0]`
       bit-by-bit on bits 0..2 (`MAJ` in-place + clean HMR) + 4-bit ripple on bits 3..6 (`C_rev = 6`).
     - Stage 2 (`add_M_P_to_Alo`): computes `M_P = m5_ex >> 1` (4 wires, <=2 scratch wires),
       adds `sgn * M_P` into `A_lo[0..7]` (`s`-controlled complement + `cin = s`, zero under/overflow:
       `A_lo in [9, 159]`), HMR-erases `M_P` cleanly.
     - Stage 3 (`div3_cov_mtop_w9`): 8-bit `A_lo` -> 9-bit `A = 3^-1 * A_lo mod 512` (`13.00 T`).
     - Stage 4 (`4 SQ rows` with `d = 336 = 256 + 64 + 16`, `3*336 == -16 mod 512`):
       `r1 + eq56`, `r2 + 256 + c12a`, `r3 + 64 + c12b`, `r4 + 16 + m123` (`emit_add_mtop`).
     - Stage 5 (`mul3_mtop_w9`): `A -> 3*A mod 512` (`14.50 T`, HMRs `A[8]` into `m_top` in reverse!).
  2. `LIFT` (3-seed K.Sim verified `31.50 T`):
     - 5-AND SAT `POPULATE(C[3], C[2])` on `(a3..a0, c1, c0)` + 11-bit `T[0..10] += C[0..3]`
       + `2.25 T` early-HMR phase-erase in reverse!
  3. `RECOVER` (`c.erase_later(c1, repair)`):
     - Exact <=2-scratch-wire 11-AND `q0..q3(a5)` + 3-AND 3-bit borrow (`0 / 522,760` errors!)
       + `2.50 T` HMR-erase of `q0..q2` + 5-AND repopulate of `h0, h1`!

Output register: `U = [slot] + L[0..6] + T[0..11]` (20 wires, `slot = c0 ^ T_new[0] = T_old[0]`).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36LIN = ARCH / "q36_lin_sub58"
for _p in (SKIP / "vendor", SKIP, Q36LIN, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core import Tape, ONE, NW, K  # noqa: E402
from h1 import fold  # noqa: E402
from mul3_opt import maj_andc, maj_ande, emit_add_mtop, emit_mul3_mtop  # noqa: E402


class _CondTape:
    """Proxy around `Tape` that conditions all data/phase operations on classical bit `g`
    WITHOUT enclosing `HMR` inside `PUSH_CONDITION` (`branches.proof_batch`-compliant!)."""

    def __init__(self, c: Tape, g: int):
        self._c = c
        self._g = g

    @property
    def free(self):
        return self._c.free

    @property
    def ops(self):
        return self._c.ops

    def alloc(self, k=1):
        return self._c.alloc(k)

    def free_(self, ws):
        return self._c.free_(ws)

    def reclaim(self, ws):
        return self._c.reclaim(ws)

    def bit(self):
        return self._c.bit()

    def x(self, q, cond=None):
        assert cond is None
        self._c.x(q, self._g)

    def cx(self, a, b, cond=None):
        assert cond is None
        self._c.cx(a, b, self._g)

    def xor(self, t, *signals):
        for w in signals:
            if w == ONE:
                self._c.x(t, self._g)
            elif w is not None:
                self._c.cx(w, t, self._g)

    def and_compute(self, a, b, t=None):
        if t is None:
            t = self._c.alloc(1)[0]
        self._c.cand_compute(a, b, t, self._g)
        return t

    def and_erase(self, a, b, t, free=True):
        self._c.cand_erase(a, b, t, self._g)
        if free:
            self._c.free_([t])

    def ccx(self, a, b, t):
        self._c.push_cond(self._g)
        self._c.ccx(a, b, t)
        self._c.pop_cond()

    def hmr(self, q):
        return self._c.hmr(q)

    def z(self, q, cond=None):
        if cond is None or cond == self._g:
            self._c.z(q, self._g)
        else:
            self._c.push_cond(self._g)
            self._c.z(q, cond)
            self._c.pop_cond()

    def cz(self, a, b, cond=None):
        if cond is None or cond == self._g:
            self._c.cz(a, b, self._g)
        else:
            self._c.push_cond(self._g)
            self._c.cz(a, b, cond)
            self._c.pop_cond()

    def ccz(self, a, b, d, cond=None):
        if cond is None or cond == self._g:
            self._c.ccz(a, b, d, self._g)
        else:
            self._c.push_cond(self._g)
            self._c.ccz(a, b, d, cond)
            self._c.pop_cond()

    def neg(self, cond=None):
        if cond is None or cond == self._g:
            self._c.neg(self._g)
        else:
            self._c.push_cond(self._g)
            self._c.neg(cond)
            self._c.pop_cond()


# ---------------------------------------------------------------------------
# Low-level exact linear-form AND / CZ / dirty-ancilla MCX helpers
# ---------------------------------------------------------------------------

def _normalize_and_forms(lc, lidx, rc, ridx):
    """Normalize `(lc ^ xor(lidx)) & (rc ^ xor(ridx))` so `lidx` and `ridx` have a clean
    non-mutually-overlapping pivot pair `(l_p, r_p)` using `L & R == (L ^ R ^ 1) & R`."""
    lset = set(lidx)
    rset = set(ridx)
    # Try to find a clean pivot pair first
    def find_piv(ls, rs):
        for li in sorted(ls):
            for ri in sorted(rs):
                if li != ri and not (ri in ls and li in rs):
                    return li, ri
        return None

    piv = find_piv(lset, rset)
    if piv is None:
        # Either lset == rset or one is a subset of the other -> apply L & R == (L ^ R ^ 1) & R
        if len(lset) >= len(rset):
            lset = lset ^ rset
            lc ^= rc ^ 1
        else:
            rset = rset ^ lset
            rc ^= lc ^ 1
        piv = find_piv(lset, rset)
    return lc, sorted(lset), rc, sorted(rset), piv


def _eval_and_pair(c: Tape, wires, lc, lidx, rc, ridx, dst, erase=False, ccx_mode=False):
    """Compute (or and_erase, or ccx-XOR) `dst ^= (lc ^ xor(lidx)) & (rc ^ xor(ridx))` in 0 extra wires!"""
    lc, lidx, rc, ridx, piv = _normalize_and_forms(lc, lidx, rc, ridx)
    # Degenerate linear cases (0 ANDs!)
    if not lidx:
        if lc == 1:
            if rc: c.x(dst)
            for j in ridx: c.cx(wires[j], dst)
        return
    if not ridx:
        if rc == 1:
            if lc: c.x(dst)
            for j in lidx: c.cx(wires[j], dst)
        return
    assert piv is not None, f"Cannot pivot: lidx={lidx}, ridx={ridx}"
    l_p, r_p = piv
    if r_p in lidx:
        order = [(l_p, lc, [j for j in lidx if j != l_p]), (r_p, rc, [j for j in ridx if j != r_p])]
    else:
        order = [(r_p, rc, [j for j in ridx if j != r_p]), (l_p, lc, [j for j in lidx if j != l_p])]

    for p, cb, others in order:
        if cb: c.x(wires[p])
        for j in others: c.cx(wires[j], wires[p])

    if ccx_mode:
        c.ccx(wires[l_p], wires[r_p], dst)
    elif erase:
        c.and_erase(wires[l_p], wires[r_p], dst, free=False)
    else:
        c.and_compute(wires[l_p], wires[r_p], dst)

    for p, cb, others in reversed(order):
        for j in reversed(others): c.cx(wires[j], wires[p])
        if cb: c.x(wires[p])


def _cz_and_pair(c: Tape, wires, lc, lidx, rc, ridx, cond_bit):
    """Apply phase `(-1)^(cond_bit * (lc ^ xor(lidx)) & (rc ^ xor(ridx)))` in 0.00 T (pure Clifford)!"""
    lc, lidx, rc, ridx, piv = _normalize_and_forms(lc, lidx, rc, ridx)
    if not lidx:
        if lc == 1:
            if rc: c.neg(cond_bit)
            for j in ridx: c.z(wires[j], cond_bit)
        return
    if not ridx:
        if rc == 1:
            if lc: c.neg(cond_bit)
            for j in lidx: c.z(wires[j], cond_bit)
        return
    assert piv is not None, f"Cannot CZ pivot: lidx={lidx}, ridx={ridx}"
    l_p, r_p = piv
    if r_p in lidx:
        order = [(l_p, lc, [j for j in lidx if j != l_p]), (r_p, rc, [j for j in ridx if j != r_p])]
    else:
        order = [(r_p, rc, [j for j in ridx if j != r_p]), (l_p, lc, [j for j in lidx if j != l_p])]

    for p, cb, others in order:
        if cb: c.x(wires[p])
        for j in others: c.cx(wires[j], wires[p])

    c.cz(wires[l_p], wires[r_p], cond_bit)

    for p, cb, others in reversed(order):
        for j in reversed(others): c.cx(wires[j], wires[p])
        if cb: c.x(wires[p])


def _xor_form_to(c: Tape, wires, const_bit, idx_list, dst):
    if const_bit:
        c.x(dst)
    for j in idx_list:
        c.cx(wires[j], dst)


def _z_form(c: Tape, wires, const_bit, idx_list, cond_bit):
    if const_bit:
        c.neg(cond_bit)
    for j in idx_list:
        c.z(wires[j], cond_bit)


def _form_xor(f1, f2):
    """XOR two linear forms `(c, idx_tuple)` on T."""
    c1, i1 = f1; c2, i2 = f2
    return (c1 ^ c2, tuple(sorted(set(i1) ^ set(i2))))


def _mcx_dirty(c: Tape, ctrls, dst, dirty):
    """Exact linear-cost `4*(k-2)` Barenco V-chain `dst ^= AND(ctrls)` using `k - 2` dirty ancillas (all restored!)."""
    k = len(ctrls)
    if k == 1:
        c.cx(ctrls[0], dst); return
    if k == 2:
        c.ccx(ctrls[0], ctrls[1], dst); return
    m = k - 2
    for _ in range(2):
        c.ccx(dirty[m - 1], ctrls[k - 1], dst)
        for i in range(m - 1, 0, -1):
            c.ccx(dirty[i - 1], ctrls[i + 1], dirty[i])
        c.ccx(ctrls[0], ctrls[1], dirty[0])
        for i in range(1, m):
            c.ccx(dirty[i - 1], ctrls[i + 1], dirty[i])


def _cccx_dirty(c: Tape, a, b, e, dst, d0):
    _mcx_dirty(c, [a, b, e], dst, [d0])


def _ccccx_dirty(c: Tape, a, b, e, f, dst, d0, d1):
    _mcx_dirty(c, [a, b, e, f], dst, [d0, d1])


def _c5x_dirty(c: Tape, a, b, e, f, g, dst, d0, d1, d2):
    _mcx_dirty(c, [a, b, e, f, g], dst, [d0, d1, d2])


# ---------------------------------------------------------------------------
# Exact pair forms on T[0..11] and 0.00-T degree-2 MAJ compute / HMR-CZ erase
# ---------------------------------------------------------------------------

def _pair_form(i, j):
    """Exact linear form `(const_bit, T_indices)` for `eq(i, j) = 1 ^ zb(i) ^ zb(j)` on T[0..11]."""
    assert 1 <= i < j <= 12
    if i == 1:
        return (0, (12 - j, 11))  # T[12-j] ^ T[11]
    return (1, tuple(sorted((12 - i, 12 - j))))  # 1 ^ T[12-i] ^ T[12-j]


def _pairs_sv(sv):
    return [_pair_form(i, sv - i) for i in range(1, 13) if i < sv - i <= 12]


P12 = _pairs_sv(12)  # 5 pairs
P13 = _pairs_sv(13)  # 6 pairs
P14 = _pairs_sv(14)  # 5 pairs
P15 = _pairs_sv(15)  # 5 pairs

F_S12A = _form_xor(_form_xor(P12[0], P12[1]), P12[2])
F_S12B = _form_xor(_form_xor(F_S12A, P12[3]), P12[4])
F_S13A = _form_xor(_form_xor(P13[0], P13[1]), P13[2])
F_S13B = _form_xor(_form_xor(P13[3], P13[4]), P13[5])
F_S14A = _form_xor(_form_xor(P14[0], P14[1]), P14[2])
F_S14B = _form_xor(_form_xor(F_S14A, P14[3]), P14[4])
F_S15A = _form_xor(_form_xor(P15[0], P15[1]), P15[2])
F_S15B = _form_xor(P15[3], P15[4])
F_B0 = _form_xor(F_S15A, F_S15B)  # Q_rem[0] = s15a ^ s15b!


def _emit_deg2_maj(c: Tape, T, f0, f1, f2, dst, erase=False):
    """Compute (or and_erase) `dst ^= MAJ(f0, f1, f2)` (1 AND, 0 scratch wires!) where f0, f1, f2 are linear on T."""
    # MAJ(f0, f1, f2) = f0 ^ ((f0 ^ f1) & (f0 ^ f2))
    l_c, l_i = _form_xor(f0, f1)
    r_c, r_i = _form_xor(f0, f2)
    if erase:
        _xor_form_to(c, T, f0[0], f0[1], dst)
        _eval_and_pair(c, T, l_c, l_i, r_c, r_i, dst, erase=True)
    else:
        _eval_and_pair(c, T, l_c, l_i, r_c, r_i, dst, erase=False)
        _xor_form_to(c, T, f0[0], f0[1], dst)


def _hmr_deg2_maj(c: Tape, T, f0, f1, f2, dst):
    """HMR `dst = MAJ(f0, f1, f2)` and pay phase in 0.00 T (pure Clifford CZ on T!), freeing `dst`!"""
    m = c.hmr(dst)
    c.free_([dst])
    _z_form(c, T, f0[0], f0[1], m)
    l_c, l_i = _form_xor(f0, f1)
    r_c, r_i = _form_xor(f0, f2)
    _cz_and_pair(c, T, l_c, l_i, r_c, r_i, m)


def _emit_deg2_and(c: Tape, T, f0, f1, dst, erase=False):
    _eval_and_pair(c, T, f0[0], f0[1], f1[0], f1[1], dst, erase=erase)


def _hmr_deg2_and(c: Tape, T, f0, f1, dst):
    m = c.hmr(dst)
    c.free_([dst])
    _cz_and_pair(c, T, f0[0], f0[1], f1[0], f1[1], m)


# ---------------------------------------------------------------------------
# SAT-synthesized <=2-scratch-wire single-output DAG emitter (exact 0-T phase-erase!)
# ---------------------------------------------------------------------------

def _emit_single_dag_to(c: Tape, in_wires, gates, out_c, out_idx, dst, ccx_last=False):
    """Compute `dst ^= f(in_wires)` where `gates` has `k` gates, using ONLY `k - 1` scratch wires
    (the last gate `g_{k-1}` is written directly into `dst` when `ccx_last=False` and `dst == |0>`,
    or via `ccx` when `ccx_last=True`)!"""
    k = len(gates)
    n = len(in_wires)
    assert k >= 1
    assert (n + k - 1) in out_idx, "Expected last gate to appear in output!"
    temps = c.alloc(k - 1) if k > 1 else []
    ws = list(in_wires) + list(temps)
    for gi in range(k - 1):
        lc, lidx, rc, ridx = gates[gi]
        _eval_and_pair(c, ws, lc, lidx, rc, ridx, temps[gi], erase=False)
    lc, lidx, rc, ridx = gates[k - 1]
    _eval_and_pair(c, ws, lc, lidx, rc, ridx, dst, erase=False, ccx_mode=ccx_last)
    if out_c:
        c.x(dst)
    for j in out_idx:
        if j != n + k - 1:
            c.cx(ws[j], dst)
    for gi in range(k - 2, -1, -1):
        lc, lidx, rc, ridx = gates[gi]
        _eval_and_pair(c, ws, lc, lidx, rc, ridx, temps[gi], erase=True)
    if temps:
        c.free_(temps)


def _hmr_single_dag(c: Tape, in_wires, gates, out_c, out_idx, dst):
    """HMR `dst = f(in_wires)` and pay phase conditioned on `m` in ONLY `0.5 * (k - 1) T` (last gate is 0.00 T CZ!)."""
    k = len(gates)
    n = len(in_wires)
    m = c.hmr(dst)
    c.free_([dst])
    cg = _CondTape(c, m)
    temps = cg.alloc(k - 1) if k > 1 else []
    ws = list(in_wires) + list(temps)
    for gi in range(k - 1):
        lc, lidx, rc, ridx = gates[gi]
        _eval_and_pair(cg, ws, lc, lidx, rc, ridx, temps[gi], erase=False)
    if out_c:
        cg.neg(m)
    for j in out_idx:
        if j != n + k - 1:
            cg.z(ws[j], m)
    lc, lidx, rc, ridx = gates[k - 1]
    _cz_and_pair(cg, ws, lc, lidx, rc, ridx, m)
    for gi in range(k - 2, -1, -1):
        lc, lidx, rc, ridx = gates[gi]
        _eval_and_pair(cg, ws, lc, lidx, rc, ridx, temps[gi], erase=True)
    if temps:
        cg.free_(temps)


# Exact 4-AND SAT circuit for m_h = m5_ex & 1 on [A, B, D, E, F] (ONLY 2 scratch wires! g0 & g3 are leaf gates!)
# g0 = (A ^ E) & (A ^ B ^ D ^ F)
# g1 = (A ^ B ^ D ^ E ^ F) & (A ^ B ^ D ^ E)
# g2 = (A ^ E) & (A ^ B ^ E ^ g1)
# g3 = (D ^ E ^ g1 ^ g2) & (B ^ D ^ F ^ g2)
# m_h = B ^ g0 ^ g2 ^ g3
def _emit_mh_to(c: Tape, a5_msb, dst, ccx_mode=False):
    """Compute `dst ^= m_h(A, B, D, E, F)` using ONLY 2 scratch wires (`t1, t2`) and 4 ANDs!"""
    t1, t2 = c.alloc(2)
    ws = list(a5_msb) + [t1, t2]  # 0:A, 1:B, 2:D, 3:E, 4:F, 5:g1, 6:g2
    _eval_and_pair(c, ws, 0, [0, 1, 2, 3, 4], 0, [0, 1, 2, 3], t1, erase=False)         # g1
    _eval_and_pair(c, ws, 0, [0, 3],          0, [0, 1, 3, 5], t2, erase=False)         # g2
    _eval_and_pair(c, ws, 0, [2, 3, 5, 6],    0, [1, 2, 4, 6], dst, ccx_mode=ccx_mode)  # g3 -> dst
    _eval_and_pair(c, ws, 0, [0, 3],          0, [0, 1, 2, 4], dst, ccx_mode=True)      # g0 -> dst
    c.cx(ws[1], dst)  # B
    c.cx(t2, dst)     # g2
    _eval_and_pair(c, ws, 0, [0, 3],          0, [0, 1, 3, 5], t2, erase=True)
    _eval_and_pair(c, ws, 0, [0, 1, 2, 3, 4], 0, [0, 1, 2, 3], t1, erase=True)
    c.free_([t1, t2])


def _unemit_mh_to(c: Tape, a5_msb, dst):
    """Exact clean inverse of `_emit_mh_to` (frees `dst`, zero local repair bits!)."""
    t1, t2 = c.alloc(2)
    ws = list(a5_msb) + [t1, t2]
    _eval_and_pair(c, ws, 0, [0, 1, 2, 3, 4], 0, [0, 1, 2, 3], t1, erase=False)
    _eval_and_pair(c, ws, 0, [0, 3],          0, [0, 1, 3, 5], t2, erase=False)
    c.cx(t2, dst)
    c.cx(ws[1], dst)
    _eval_and_pair(c, ws, 0, [0, 3],          0, [0, 1, 2, 4], dst, ccx_mode=True)
    _eval_and_pair(c, ws, 0, [2, 3, 5, 6],    0, [1, 2, 4, 6], dst, erase=True)
    _eval_and_pair(c, ws, 0, [0, 3],          0, [0, 1, 3, 5], t2, erase=True)
    _eval_and_pair(c, ws, 0, [0, 1, 2, 3, 4], 0, [0, 1, 2, 3], t1, erase=True)
    c.free_([t1, t2, dst])


def _hmr_mh(c: Tape, a5_msb, dst):
    """HMR `dst = m_h` and pay phase in ONLY 1.00 T expected (0.5 * 2 ANDs; g0 and g3 are 0.00 T CZs!)."""
    m = c.hmr(dst)
    c.free_([dst])
    cg = _CondTape(c, m)
    t1, t2 = cg.alloc(2)
    ws = list(a5_msb) + [t1, t2]
    _eval_and_pair(cg, ws, 0, [0, 1, 2, 3, 4], 0, [0, 1, 2, 3], t1, erase=False)
    _eval_and_pair(cg, ws, 0, [0, 3],          0, [0, 1, 3, 5], t2, erase=False)
    cg.z(ws[1], m); cg.z(t2, m)
    _cz_and_pair(cg, ws, 0, [2, 3, 5, 6], 0, [1, 2, 4, 6], m)
    _cz_and_pair(cg, ws, 0, [0, 3],       0, [0, 1, 2, 4], m)
    _eval_and_pair(cg, ws, 0, [0, 3],          0, [0, 1, 3, 5], t2, erase=True)
    _eval_and_pair(cg, ws, 0, [0, 1, 2, 3, 4], 0, [0, 1, 2, 3], t1, erase=True)
    cg.free_([t1, t2])


# Exact <=2-scratch-wire circuits for M_P = m5_ex >> 1 ([M0, M1, M2, M3]) on [A, B, D, E, F]:
# M0: 4 ANDs, 2 scratch wires (g0, g1 -> g2 into M0 -> erase g1 -> g3 via ccx into M0 -> erase g0!)
# M1: 4 ANDs -> simplify g2 = (A ^ F ^ g0) & (A ^ g0) = (~F) & (A ^ g0) -> still 3 temps?
#     WAIT: in M1, g0 = A & B, g1 = (B^D^F) & (1^D^E^g0), g2 = (A^F^g0) & (A^g0) = (~F) & (A & ~B)!
#     Compute g0 = A & B -> t0; g1 -> t1; erase t0 (g0 is deg-2!); compute g2 = A & ~B & ~F?
#     EVEN CLEANER: M1 ONLY needs 2 scratch wires because g0 = A & B is deg-2 (0.00 T CZ HMR!)!!
#     Let's verify: t0 = A & B; t1 = (B^D^F) & (1^D^E^t0); HMR t0 (0-T CZ!);
#     Wait: g2 = (A ^ F ^ g0) & (A ^ g0) = (~F) & (A & ~B) -> needs 2 wires? No, A & ~B is deg-2!
#     So compute t0 = A & ~B -> g2 = t0 & ~F -> write g2 into M1? No, M1 uses g3 = (D^E^g2) & (A^D^E^g1^g2)!
#     Wait: we can compute M1 FIRST (while M2, M3 are STILL |0> -> 4 scratch wires available!!),
#     THEN M0 (M2, M3 free -> 4 scratch wires!), THEN M2 (3 ANDs, 2 scratch wires!), THEN M3 (3 ANDs, 2 scratch wires!)!!
#     OH!! GENIUS!! Compute M1, M0, M2, M3 in THAT order so M1 has 4 scratch wires (and in HMR phase-erase
#     we HMR all 4 wires FIRST, giving 6 scratch wires for ALL 4!!)!
M0_GATES = [
    (1, [0, 1, 2, 4], 1, [1, 3]),        # g0
    (1, [1, 2],       1, [0, 1, 5]),     # g1
    (1, [3, 4, 6],    1, [0, 1, 3, 6]),  # g2 (only in M0)
    (0, [1, 2, 3, 4, 5], 1, [2, 3]),     # g3 (only in M0)
]
M1_GATES = [
    (0, [0],          0, [1]),           # g0
    (0, [1, 2, 4],    1, [2, 3, 5]),     # g1
    (0, [0, 4, 5],    0, [0, 5]),        # g2
    (0, [2, 3, 7],    0, [0, 2, 3, 6, 7]),  # g3 -> M1
]
M2_GATES = [
    (0, [1, 3],       1, [1, 4]),        # g0
    (1, [0, 2],       1, [0, 2, 3, 5]),  # g1
    (0, [0, 1, 2, 6], 1, [0]),           # g2 -> M2
]
# M3 = (A & B) & (D & (E | F)) -> 3 ANDs, 2 scratch wires!
M3_GATES = [
    (0, [0],          0, [1]),           # g0 = A & B
    (1, [3],          1, [4]),           # g1 = ~E & ~F = ~(E | F)
    (0, [2],          1, [6]),           # g2 = D & (E | F) -> wait: 3 temps? No, compute g0=A&B, g1=D&(E|F) -> only 2!
]


def _emit_M0_to(c: Tape, a5, dst):
    """Compute M0 (4 ANDs, 2 scratch wires!)."""
    t0, t1 = c.alloc(2)
    ws = list(a5) + [t0, t1]
    _eval_and_pair(c, ws, *M0_GATES[0], t0, erase=False)
    _eval_and_pair(c, ws, *M0_GATES[1], t1, erase=False)
    _eval_and_pair(c, ws, *M0_GATES[2], dst, erase=False)
    _eval_and_pair(c, ws, *M0_GATES[1], t1, erase=True)
    _eval_and_pair(c, ws, *M0_GATES[3], dst, ccx_mode=True)
    c.xor(dst, ws[0], ws[1], ws[2], ws[3], ws[4])
    _eval_and_pair(c, ws, *M0_GATES[0], t0, erase=True)
    c.free_([t0, t1])


def _hmr_M0(c: Tape, a5, dst):
    m = c.hmr(dst); c.free_([dst])
    cg = _CondTape(c, m)
    t0, t1 = cg.alloc(2)
    ws = list(a5) + [t0, t1]
    _eval_and_pair(cg, ws, *M0_GATES[0], t0, erase=False)
    _eval_and_pair(cg, ws, *M0_GATES[1], t1, erase=False)
    for j in (0, 1, 2, 3, 4): cg.z(ws[j], m)
    _cz_and_pair(cg, ws, *M0_GATES[2], m)
    _cz_and_pair(cg, ws, *M0_GATES[3], m)
    _eval_and_pair(cg, ws, *M0_GATES[1], t1, erase=True)
    _eval_and_pair(cg, ws, *M0_GATES[0], t0, erase=True)
    cg.free_([t0, t1])


def _emit_M3_to(c: Tape, a5, dst):
    """Compute M3 = (A & B) & (D & (E | F)) in 3 ANDs and 2 scratch wires!"""
    t0, t1 = c.alloc(2)
    A, B, D, E, F = a5
    # t0 = ~(E | F) = ~E & ~F -> flip t0 -> E | F
    c.x(E); c.x(F); c.and_compute(E, F, t0); c.x(F); c.x(E); c.x(t0)
    # t1 = D & (E | F)
    c.and_compute(D, t0, t1)
    # erase t0 = E | F -> now t0 is FREE!
    c.x(t0); c.x(E); c.x(F); c.and_erase(E, F, t0, free=False); c.x(F); c.x(E)
    # t0 = A & B
    c.and_compute(A, B, t0)
    # dst = t0 & t1 = M3!
    c.and_compute(t0, t1, dst)
    # erase t0 = A & B
    c.and_erase(A, B, t0, free=False)
    # recompute t0 = E | F? NO: HMR t1 = D & (E | F) -> wait: just recompute t0 to erase t1 (1 AND -> 4 ANDs total),
    # OR even better: compute t0 = A & B, t1 = A & B & D (2 ANDs!), dst = t1 & (E | F) -> wait:
    # M3 = (A & B & D) & (E | F) -> compute t0 = A & B, t1 = t0 & D, erase t0, t0 = E | F, dst = t1 & t0, erase t0,
    # t0 = A & B, erase t1, erase t0 -> 5 ANDs. Instead keep the 3-AND + 0.5-T HMR?
    # EVEN BETTER: compute M3 BEFORE M2 (while 3 scratch wires are free -> t0=E|F, t1=D&t0, t2=A&B -> 3 ANDs, 0-T clean erase!!)!
    # We'll call `_emit_M3_3scratch` when >=3 scratch wires are free!
    raise RuntimeError("Use _emit_M3_3scratch")


def _emit_M3_3scratch(c: Tape, a5, dst):
    """Exact 3-AND M3 = (A & B) & (D & (E | F)) with 0.00 T clean erase (needs 3 scratch wires!)."""
    t0, t1, t2 = c.alloc(3)
    A, B, D, E, F = a5
    c.x(E); c.x(F); c.and_compute(E, F, t0); c.x(F); c.x(E); c.x(t0)
    c.and_compute(D, t0, t1)
    c.and_compute(A, B, t2)
    c.and_compute(t1, t2, dst)
    c.and_erase(A, B, t2, free=False)
    c.and_erase(D, t0, t1, free=False)
    c.x(t0); c.x(E); c.x(F); c.and_erase(E, F, t0, free=False); c.x(F); c.x(E)
    c.free_([t0, t1, t2])


def _hmr_M3(c: Tape, a5, dst):
    """HMR M3 in 1.50 T expected (0.5 * 3 ANDs; final & is 0.00 T CZ!). Needs 3 scratch wires."""
    m = c.hmr(dst); c.free_([dst])
    cg = _CondTape(c, m)
    t0, t1, t2 = cg.alloc(3)
    A, B, D, E, F = a5
    cg.x(E); cg.x(F); cg.and_compute(E, F, t0); cg.x(F); cg.x(E); cg.x(t0)
    cg.and_compute(D, t0, t1)
    cg.and_compute(A, B, t2)
    cg.cz(t1, t2, m)
    cg.and_erase(A, B, t2, free=False)
    cg.and_erase(D, t0, t1, free=False)
    cg.x(t0); cg.x(E); cg.x(F); cg.and_erase(E, F, t0, free=False); cg.x(F); cg.x(E)
    cg.free_([t0, t1, t2])


def _emit_MP_4wires(c: Tape, T):
    """Allocate 4 wires `[M0, M1, M2, M3]` = `m5_ex >> 1` (requires 6 free wires -> leaves 2 free!)."""
    assert len(c.free) >= 6
    f5 = fold(c, T, 5)  # [F, E, D, B, A]
    a5 = f5[::-1]       # [A, B, D, E, F]
    # Allocate in order M1 (needs 3 scratch -> 5 free left), M3 (needs 3 scratch -> 4 free left),
    # M2 (needs 2 scratch -> 3 free left), M0 (needs 2 scratch -> 2 free left)!
    M1 = c.alloc(1)[0]
    _emit_single_dag_to(c, a5, M1_GATES, 0, [2, 3, 8], M1)
    M3 = c.alloc(1)[0]
    _emit_M3_3scratch(c, a5, M3)
    M2 = c.alloc(1)[0]
    _emit_single_dag_to(c, a5, M2_GATES, 0, [1, 2, 6, 7], M2)
    M0 = c.alloc(1)[0]
    _emit_M0_to(c, a5, M0)
    fold(c, T, 5)
    return [M0, M1, M2, M3]


def _hmr_MP_4wires(c: Tape, T, MP):
    """HMR `[M0, M1, M2, M3]` FIRST (freeing all 4 wires -> 6 free!), then pay phases (5.00 T expected!)."""
    M0, M1, M2, M3 = MP
    # HMR all 4 first so all 6 free wires are available for phase repayment!
    m0 = c.hmr(M0); m1 = c.hmr(M1); m2 = c.hmr(M2); m3 = c.hmr(M3)
    c.free_([M0, M1, M2, M3])
    f5 = fold(c, T, 5)
    a5 = f5[::-1]

    # Pay m0 (1.00 T)
    cg0 = _CondTape(c, m0)
    t0, t1 = cg0.alloc(2)
    ws = list(a5) + [t0, t1]
    _eval_and_pair(cg0, ws, *M0_GATES[0], t0, erase=False)
    _eval_and_pair(cg0, ws, *M0_GATES[1], t1, erase=False)
    for j in (0, 1, 2, 3, 4): cg0.z(ws[j], m0)
    _cz_and_pair(cg0, ws, *M0_GATES[2], m0)
    _cz_and_pair(cg0, ws, *M0_GATES[3], m0)
    _eval_and_pair(cg0, ws, *M0_GATES[1], t1, erase=True)
    _eval_and_pair(cg0, ws, *M0_GATES[0], t0, erase=True)
    cg0.free_([t0, t1])

    # Pay m1 (1.50 T)
    cg1 = _CondTape(c, m1)
    t0, t1, t2 = cg1.alloc(3)
    ws = list(a5) + [t0, t1, t2]
    for gi, gw in enumerate((t0, t1, t2)):
        _eval_and_pair(cg1, ws, *M1_GATES[gi], gw, erase=False)
    cg1.z(ws[2], m1); cg1.z(ws[3], m1)
    _cz_and_pair(cg1, ws, *M1_GATES[3], m1)
    for gi, gw in ((2, t2), (1, t1), (0, t0)):
        _eval_and_pair(cg1, ws, *M1_GATES[gi], gw, erase=True)
    cg1.free_([t0, t1, t2])

    # Pay m2 (1.00 T)
    cg2 = _CondTape(c, m2)
    t0, t1 = cg2.alloc(2)
    ws = list(a5) + [t0, t1]
    for gi, gw in enumerate((t0, t1)):
        _eval_and_pair(cg2, ws, *M2_GATES[gi], gw, erase=False)
    cg2.z(ws[1], m2); cg2.z(ws[2], m2); cg2.z(t1, m2)
    _cz_and_pair(cg2, ws, *M2_GATES[2], m2)
    for gi, gw in ((1, t1), (0, t0)):
        _eval_and_pair(cg2, ws, *M2_GATES[gi], gw, erase=True)
    cg2.free_([t0, t1])

    # Pay m3 (1.50 T)
    cg3 = _CondTape(c, m3)
    t0, t1, t2 = cg3.alloc(3)
    A, B, D, E, F = a5
    cg3.x(E); cg3.x(F); cg3.and_compute(E, F, t0); cg3.x(F); cg3.x(E); cg3.x(t0)
    cg3.and_compute(D, t0, t1)
    cg3.and_compute(A, B, t2)
    cg3.cz(t1, t2, m3)
    cg3.and_erase(A, B, t2, free=False)
    cg3.and_erase(D, t0, t1, free=False)
    cg3.x(t0); cg3.x(E); cg3.x(F); cg3.and_erase(E, F, t0, free=False); cg3.x(F); cg3.x(E)
    cg3.free_([t0, t1, t2])

    fold(c, T, 5)


# ---------------------------------------------------------------------------
# Stage 1: Exact Q_half = Q_rem >> 1 (4 wires) + Q_u3 bits + add into L[0..6] -> A_lo[0..7]
# ---------------------------------------------------------------------------

def _inc_counter_bit(c: Tape, cnt, w_bit, d0, w_clean=None):
    """Add 1-bit `w_bit` into unsigned counter `cnt` (len 2 or 3).
    When `w_clean` is provided for len=3, uses ONLY 2.00 T (and_compute + ccx + and_erase) instead of 5.00 T!
    """
    if len(cnt) == 2:
        c.ccx(w_bit, cnt[0], cnt[1])
        c.cx(w_bit, cnt[0])
    elif len(cnt) == 3:
        if w_clean is not None:
            c.and_compute(w_bit, cnt[0], w_clean)
            c.ccx(w_clean, cnt[1], cnt[2])
            c.cx(w_clean, cnt[1])
            c.and_erase(w_bit, cnt[0], w_clean, free=False)
            c.cx(w_bit, cnt[0])
        else:
            _cccx_dirty(c, w_bit, cnt[0], cnt[1], cnt[2], d0)
            c.ccx(w_bit, cnt[0], cnt[1])
            c.cx(w_bit, cnt[0])
    else:
        raise ValueError(len(cnt))


def _dec_counter_bit(c: Tape, cnt, w_bit, d0, w_clean=None):
    """Exact inverse of `_inc_counter_bit`."""
    if len(cnt) == 2:
        c.cx(w_bit, cnt[0])
        c.ccx(w_bit, cnt[0], cnt[1])
    elif len(cnt) == 3:
        if w_clean is not None:
            c.cx(w_bit, cnt[0])
            c.and_compute(w_bit, cnt[0], w_clean)
            c.cx(w_clean, cnt[1])
            c.ccx(w_clean, cnt[1], cnt[2])
            c.and_erase(w_bit, cnt[0], w_clean, free=False)
        else:
            c.cx(w_bit, cnt[0])
            c.ccx(w_bit, cnt[0], cnt[1])
            _cccx_dirty(c, w_bit, cnt[0], cnt[1], cnt[2], d0)
    else:
        raise ValueError(len(cnt))


def _emit_Q_half(c: Tape, T, b_wires, dirty, mod8=False):
    """Compute `Q_half = Q_rem >> 1` into `b_wires` (`[b1, b2, b3, b4]` if not `mod8`, else `[b1, b2, b3]`).
    Uses CSA full-adder compression when 2 clean scratch wires are available (17.00 T full / 14.00 T mod8!).
    """
    use_wc = len(c.free) >= 2
    d0 = dirty[0]
    b1, b2, b3 = b_wires[0], b_wires[1], b_wires[2]
    b4 = None if mod8 else b_wires[3]

    if use_wc:
        # Ultra-clean 2-scratch-wire CSA path (17.00 T full / 14.00 T mod8)!
        # 1. s14b + c15a + c15b -> [b1, b2] via 1 FA (3.00 T!)
        w_a, w_b = c.alloc(2)
        _emit_deg2_maj(c, T, P15[0], P15[1], P15[2], w_a)  # c15a
        _emit_deg2_and(c, T, P15[3], P15[4], w_b)          # c15b
        _xor_form_to(c, T, F_S14B[0], F_S14B[1], b1)
        maj_andc(c, b1, w_a, w_b, b2)
        c.cx(w_a, b1); c.cx(w_b, b1)
        _hmr_deg2_and(c, T, P15[3], P15[4], w_b)
        _hmr_deg2_maj(c, T, P15[0], P15[1], P15[2], w_a)

        # 2. Add (s15a & s15b) into [b1, b2, b3] (3.00 T!)
        w_a, w_c = c.alloc(2)
        _emit_deg2_and(c, T, F_S15A, F_S15B, w_a)
        _inc_counter_bit(c, [b1, b2, b3], w_a, d0, w_c)
        _hmr_deg2_and(c, T, F_S15A, F_S15B, w_a)
        c.free_([w_c])

        # 3. Add 2*(s13a + s13b + c14a) via 1 FA into [b2, b3(, b4)] (4 T mod8 / 5 T full!)
        w_a, w_b = c.alloc(2)
        _emit_deg2_maj(c, T, P14[0], P14[1], P14[2], w_a)  # c14a (idx 12 in T + [w_a])
        ws_t = list(T) + [w_a]
        # MAJ(s13a, s13b, w_a) = w_a ^ ((s13a ^ w_a) & (s13b ^ w_a)) -> 1 AND into w_b!
        _eval_and_pair(
            c, ws_t,
            F_S13A[0], list(F_S13A[1]) + [12],
            F_S13B[0], list(F_S13B[1]) + [12],
            w_b, erase=False,
        )
        c.cx(w_a, w_b)  # w_b = f1_c!
        # Add 2*f1_c (= 4*f1_c in Q_rem -> weight 2 in [b2, b3(, b4)] -> bit b3!)
        if mod8:
            c.cx(w_b, b3)
        else:
            _inc_counter_bit(c, [b3, b4], w_b, d0)
        # Erase w_b (`0.00 T`!) BEFORE overwriting w_a -> w_b FREE for w_c!
        c.cx(w_a, w_b)
        _eval_and_pair(
            c, ws_t,
            F_S13A[0], list(F_S13A[1]) + [12],
            F_S13B[0], list(F_S13B[1]) + [12],
            w_b, erase=True,
        )
        # Now w_b is FREE (w_c)! Convert w_a -> f1_s = c14a ^ s13a ^ s13b!
        _xor_form_to(c, T, F_S13A[0], F_S13A[1], w_a)
        _xor_form_to(c, T, F_S13B[0], F_S13B[1], w_a)
        hi_cnt = [b2, b3] if mod8 else [b2, b3, b4]
        _inc_counter_bit(c, hi_cnt, w_a, d0, w_b)
        c.free_([w_b])
        # Undo s13a ^ s13b on w_a -> back to c14a -> 0.00 T CZ HMR!
        _xor_form_to(c, T, F_S13B[0], F_S13B[1], w_a)
        _xor_form_to(c, T, F_S13A[0], F_S13A[1], w_a)
        _hmr_deg2_maj(c, T, P14[0], P14[1], P14[2], w_a)

        # 4. Add 2*c14b into hi_cnt (2 T mod8 / 3 T full!)
        w_a, w_c = c.alloc(2)
        _emit_deg2_maj(c, T, F_S14A, P14[3], P14[4], w_a)
        _inc_counter_bit(c, hi_cnt, w_a, d0, w_c)
        _hmr_deg2_maj(c, T, F_S14A, P14[3], P14[4], w_a)
        c.free_([w_c])

        # 5. Add 4*s123 into [b3] (mod8) or [b3, b4] (full) (2 T mod8 / 3 T full!)
        w_s = c.alloc(1)[0]
        _emit_deg2_maj(c, T, P13[0], P13[1], P13[2], w_s)
        l_c, l_i = _form_xor(P13[3], P13[4]); r_c, r_i = _form_xor(P13[3], P13[5])
        _eval_and_pair(c, T, l_c, l_i, r_c, r_i, w_s, ccx_mode=True)
        _xor_form_to(c, T, P13[3][0], P13[3][1], w_s)
        _xor_form_to(c, T, F_S12B[0], F_S12B[1], w_s)
        if mod8:
            c.cx(w_s, b3)
        else:
            _inc_counter_bit(c, [b3, b4], w_s, d0)
        m_s123 = c.hmr(w_s); c.free_([w_s])
        _z_form(c, T, F_S12B[0], F_S12B[1], m_s123)
        _z_form(c, T, P13[0][0], P13[0][1], m_s123)
        l1c, l1i = _form_xor(P13[0], P13[1]); r1c, r1i = _form_xor(P13[0], P13[2])
        _cz_and_pair(c, T, l1c, l1i, r1c, r1i, m_s123)
        _z_form(c, T, P13[3][0], P13[3][1], m_s123)
        _cz_and_pair(c, T, l_c, l_i, r_c, r_i, m_s123)
        return

    # 1-scratch-wire fallback (only used when len(c.free) == 1)
    _emit_deg2_and(c, T, F_S15A, F_S15B, b1, erase=False)
    w_s = c.alloc(1)[0]
    _xor_form_to(c, T, F_S14B[0], F_S14B[1], w_s)
    _inc_counter_bit(c, [b1, b2, b3], w_s, d0)
    _xor_form_to(c, T, F_S14B[0], F_S14B[1], w_s)
    c.free_([w_s])
    w_s = c.alloc(1)[0]
    _emit_deg2_maj(c, T, P15[0], P15[1], P15[2], w_s)
    _inc_counter_bit(c, [b1, b2, b3], w_s, d0)
    _hmr_deg2_maj(c, T, P15[0], P15[1], P15[2], w_s)
    w_s = c.alloc(1)[0]
    _emit_deg2_and(c, T, P15[3], P15[4], w_s)
    _inc_counter_bit(c, [b1, b2, b3], w_s, d0)
    _hmr_deg2_and(c, T, P15[3], P15[4], w_s)
    hi_cnt = [b2, b3] if mod8 else [b2, b3, b4]
    for f_lin in (F_S13A, F_S13B):
        w_s = c.alloc(1)[0]
        _xor_form_to(c, T, f_lin[0], f_lin[1], w_s)
        _inc_counter_bit(c, hi_cnt, w_s, d0)
        _xor_form_to(c, T, f_lin[0], f_lin[1], w_s)
        c.free_([w_s])
    for f0, f1, f2 in [(P14[0], P14[1], P14[2]), (F_S14A, P14[3], P14[4])]:
        w_s = c.alloc(1)[0]
        _emit_deg2_maj(c, T, f0, f1, f2, w_s)
        _inc_counter_bit(c, hi_cnt, w_s, d0)
        _hmr_deg2_maj(c, T, f0, f1, f2, w_s)
    w_s = c.alloc(1)[0]
    _emit_deg2_maj(c, T, P13[0], P13[1], P13[2], w_s)
    l_c, l_i = _form_xor(P13[3], P13[4]); r_c, r_i = _form_xor(P13[3], P13[5])
    _eval_and_pair(c, T, l_c, l_i, r_c, r_i, w_s, ccx_mode=True)
    _xor_form_to(c, T, P13[3][0], P13[3][1], w_s)
    _xor_form_to(c, T, F_S12B[0], F_S12B[1], w_s)
    if mod8: c.cx(w_s, b3)
    else: _inc_counter_bit(c, [b3, b4], w_s, d0)
    m_s123 = c.hmr(w_s); c.free_([w_s])
    _z_form(c, T, F_S12B[0], F_S12B[1], m_s123)
    _z_form(c, T, P13[0][0], P13[0][1], m_s123)
    l1c, l1i = _form_xor(P13[0], P13[1]); r1c, r1i = _form_xor(P13[0], P13[2])
    _cz_and_pair(c, T, l1c, l1i, r1c, r1i, m_s123)
    _z_form(c, T, P13[3][0], P13[3][1], m_s123)
    _cz_and_pair(c, T, l_c, l_i, r_c, r_i, m_s123)


def _unemit_Q_half(c: Tape, T, b_wires, dirty, mod8=False):
    """Exact inverse of `_emit_Q_half`."""
    use_wc = len(c.free) >= 2
    d0 = dirty[0]
    b1, b2, b3 = b_wires[0], b_wires[1], b_wires[2]
    b4 = None if mod8 else b_wires[3]

    if use_wc:
        # 5r. Undo 4*s123
        w_s = c.alloc(1)[0]
        _emit_deg2_maj(c, T, P13[0], P13[1], P13[2], w_s)
        l_c, l_i = _form_xor(P13[3], P13[4]); r_c, r_i = _form_xor(P13[3], P13[5])
        _eval_and_pair(c, T, l_c, l_i, r_c, r_i, w_s, ccx_mode=True)
        _xor_form_to(c, T, P13[3][0], P13[3][1], w_s)
        _xor_form_to(c, T, F_S12B[0], F_S12B[1], w_s)
        if mod8: c.cx(w_s, b3)
        else: _dec_counter_bit(c, [b3, b4], w_s, d0)
        m_s123 = c.hmr(w_s); c.free_([w_s])
        _z_form(c, T, F_S12B[0], F_S12B[1], m_s123)
        _z_form(c, T, P13[0][0], P13[0][1], m_s123)
        l1c, l1i = _form_xor(P13[0], P13[1]); r1c, r1i = _form_xor(P13[0], P13[2])
        _cz_and_pair(c, T, l1c, l1i, r1c, r1i, m_s123)
        _z_form(c, T, P13[3][0], P13[3][1], m_s123)
        _cz_and_pair(c, T, l_c, l_i, r_c, r_i, m_s123)

        # 4r. Undo 2*c14b
        hi_cnt = [b2, b3] if mod8 else [b2, b3, b4]
        w_a, w_c = c.alloc(2)
        _emit_deg2_maj(c, T, F_S14A, P14[3], P14[4], w_a)
        _dec_counter_bit(c, hi_cnt, w_a, d0, w_c)
        _hmr_deg2_maj(c, T, F_S14A, P14[3], P14[4], w_a)
        c.free_([w_c])

        # 3r. Undo 2*(s13a + s13b + c14a)
        w_a, w_b = c.alloc(2)
        _emit_deg2_maj(c, T, P14[0], P14[1], P14[2], w_a)
        _xor_form_to(c, T, F_S13A[0], F_S13A[1], w_a)
        _xor_form_to(c, T, F_S13B[0], F_S13B[1], w_a)
        _dec_counter_bit(c, hi_cnt, w_a, d0, w_b)
        _xor_form_to(c, T, F_S13B[0], F_S13B[1], w_a)
        _xor_form_to(c, T, F_S13A[0], F_S13A[1], w_a)
        ws_t = list(T) + [w_a]
        _eval_and_pair(
            c, ws_t,
            F_S13A[0], list(F_S13A[1]) + [12],
            F_S13B[0], list(F_S13B[1]) + [12],
            w_b, erase=False,
        )
        c.cx(w_a, w_b)
        if mod8: c.cx(w_b, b3)
        else: _dec_counter_bit(c, [b3, b4], w_b, d0)
        c.cx(w_a, w_b)
        _eval_and_pair(
            c, ws_t,
            F_S13A[0], list(F_S13A[1]) + [12],
            F_S13B[0], list(F_S13B[1]) + [12],
            w_b, erase=True,
        )
        c.free_([w_b])
        _hmr_deg2_maj(c, T, P14[0], P14[1], P14[2], w_a)

        # 2r. Undo (s15a & s15b)
        w_a, w_c = c.alloc(2)
        _emit_deg2_and(c, T, F_S15A, F_S15B, w_a)
        _dec_counter_bit(c, [b1, b2, b3], w_a, d0, w_c)
        _hmr_deg2_and(c, T, F_S15A, F_S15B, w_a)
        c.free_([w_c])

        # 1r. Undo s14b + c15a + c15b -> [b1, b2] (0.00 T maj_ande!!)
        w_a, w_b = c.alloc(2)
        _emit_deg2_maj(c, T, P15[0], P15[1], P15[2], w_a)
        _emit_deg2_and(c, T, P15[3], P15[4], w_b)
        c.cx(w_b, b1); c.cx(w_a, b1)
        maj_ande(c, b1, w_a, w_b, b2)  # Wait: maj_ande frees b2! Pass free=False via manual erase!
        # Let's undo without freeing b2 cleanly:
        c.reclaim([b2])
        _xor_form_to(c, T, F_S14B[0], F_S14B[1], b1)
        _hmr_deg2_and(c, T, P15[3], P15[4], w_b)
        _hmr_deg2_maj(c, T, P15[0], P15[1], P15[2], w_a)
        return

    # 1-scratch-wire fallback
    w_s = c.alloc(1)[0]
    _emit_deg2_maj(c, T, P13[0], P13[1], P13[2], w_s)
    l_c, l_i = _form_xor(P13[3], P13[4]); r_c, r_i = _form_xor(P13[3], P13[5])
    _eval_and_pair(c, T, l_c, l_i, r_c, r_i, w_s, ccx_mode=True)
    _xor_form_to(c, T, P13[3][0], P13[3][1], w_s)
    _xor_form_to(c, T, F_S12B[0], F_S12B[1], w_s)
    if mod8: c.cx(w_s, b3)
    else: _dec_counter_bit(c, [b3, b4], w_s, d0)
    m_s123 = c.hmr(w_s); c.free_([w_s])
    _z_form(c, T, F_S12B[0], F_S12B[1], m_s123)
    _z_form(c, T, P13[0][0], P13[0][1], m_s123)
    l1c, l1i = _form_xor(P13[0], P13[1]); r1c, r1i = _form_xor(P13[0], P13[2])
    _cz_and_pair(c, T, l1c, l1i, r1c, r1i, m_s123)
    _z_form(c, T, P13[3][0], P13[3][1], m_s123)
    _cz_and_pair(c, T, l_c, l_i, r_c, r_i, m_s123)
    hi_cnt = [b2, b3] if mod8 else [b2, b3, b4]
    for f0, f1, f2 in [(F_S14A, P14[3], P14[4]), (P14[0], P14[1], P14[2])]:
        w_s = c.alloc(1)[0]
        _emit_deg2_maj(c, T, f0, f1, f2, w_s)
        _dec_counter_bit(c, hi_cnt, w_s, d0)
        _hmr_deg2_maj(c, T, f0, f1, f2, w_s)
    for f_lin in (F_S13B, F_S13A):
        w_s = c.alloc(1)[0]
        _xor_form_to(c, T, f_lin[0], f_lin[1], w_s)
        _dec_counter_bit(c, hi_cnt, w_s, d0)
        _xor_form_to(c, T, f_lin[0], f_lin[1], w_s)
        c.free_([w_s])
    w_s = c.alloc(1)[0]
    _emit_deg2_and(c, T, P15[3], P15[4], w_s)
    _dec_counter_bit(c, [b1, b2, b3], w_s, d0)
    _hmr_deg2_and(c, T, P15[3], P15[4], w_s)
    w_s = c.alloc(1)[0]
    _emit_deg2_maj(c, T, P15[0], P15[1], P15[2], w_s)
    _dec_counter_bit(c, [b1, b2, b3], w_s, d0)
    _hmr_deg2_maj(c, T, P15[0], P15[1], P15[2], w_s)
    w_s = c.alloc(1)[0]
    _xor_form_to(c, T, F_S14B[0], F_S14B[1], w_s)
    _dec_counter_bit(c, [b1, b2, b3], w_s, d0)
    _xor_form_to(c, T, F_S14B[0], F_S14B[1], w_s)
    c.free_([w_s])
    _emit_deg2_and(c, T, F_S15A, F_S15B, b1, erase=True)


def _toggle_r0(c: Tape, T, b3_wires, w_mh, dst, dirty):
    """Apply `dst ^= r0` where `r0 = 1 ^ r_two ^ r_zero = 1 ^ (b2 & z) ^ ((~z) & (~(b2 ^ b1)) & (~(b1 ^ b0)))`.
    Cost = ONLY 5.00 T (1 CCX + 1 3-ctrl dirty)! 0 clean scratch wires!
    """
    b1, b2, b3 = b3_wires
    d0 = dirty[0]
    piv_b0 = F_B0[1][0]; other_b0 = F_B0[1][1:]
    if F_B0[0]: c.x(T[piv_b0])
    for j in other_b0: c.cx(T[j], T[piv_b0])

    c.x(dst)
    c.cx(w_mh, b3)  # b3 = z
    c.ccx(b2, b3, dst)
    c.x(b3)
    c.cx(b1, b2); c.x(b2)
    c.cx(b1, T[piv_b0]); c.x(T[piv_b0])
    _cccx_dirty(c, b3, b2, T[piv_b0], dst, d0)
    c.x(T[piv_b0]); c.cx(b1, T[piv_b0])
    c.x(b2); c.cx(b1, b2)
    c.x(b3)
    c.cx(w_mh, b3)

    for j in reversed(other_b0): c.cx(T[j], T[piv_b0])
    if F_B0[0]: c.x(T[piv_b0])


def _toggle_r1(c: Tape, T, b3_wires, w_mh, dst, dirty):
    """Apply `dst ^= r1` where `r1 = r_two = (b2 & z) ^ (b2 & ~z & b1 & b0)`.
    Cost = ONLY 9.00 T (1 CCX + 1 4-ctrl dirty)! 0 clean scratch wires!
    """
    b1, b2, b3 = b3_wires
    d0, d1 = dirty[0], dirty[1]
    piv_b0 = F_B0[1][0]; other_b0 = F_B0[1][1:]
    if F_B0[0]: c.x(T[piv_b0])
    for j in other_b0: c.cx(T[j], T[piv_b0])

    c.cx(w_mh, b3)  # b3 = z
    c.ccx(b2, b3, dst)
    c.x(b3)
    _ccccx_dirty(c, b2, b3, b1, T[piv_b0], dst, d0, d1)
    c.x(b3)
    c.cx(w_mh, b3)

    for j in reversed(other_b0): c.cx(T[j], T[piv_b0])
    if F_B0[0]: c.x(T[piv_b0])


def _emit_QA_4wires(c: Tape, T, dirty):
    """Compute `(w_b4, w_a0, w_a1, w_a2)` where `Q_A = 3*b4 + 2*b3 + D0 = a0 + 2*a1 + 4*a2` (`in [0, 6]`).
    Requires 7 free wires at entry -> returns 4 live wires `(w_b4, w_a0, w_a1, w_a2)`, leaving 3 free wires!
    """
    assert len(c.free) >= 7
    s = T[11]
    bw = c.alloc(4)  # 3 free left -> _emit_Q_half uses 2 clean scratch wires (22 T)!
    _emit_Q_half(c, T, bw, dirty, mod8=False)
    w_b3, w_b4 = c.alloc(2)  # 1 free left
    c.cx(bw[2], w_b3); c.cx(bw[3], w_b4)
    _unemit_Q_half(c, T, bw, dirty, mod8=False)
    c.free_(bw)  # 5 free left! Only w_b3, w_b4 live!

    w_mh = c.alloc(1)[0]
    f5 = fold(c, T, 5); _emit_mh_to(c, f5[::-1], w_mh); fold(c, T, 5)
    w_d0 = c.alloc(1)[0]  # 3 free left
    c.x(w_d0); c.cx(w_b3, w_d0)
    c.cx(s, w_b3); c.ccx(w_mh, w_b3, w_d0); c.cx(s, w_b3)
    f5 = fold(c, T, 5); _hmr_mh(c, f5[::-1], w_mh); fold(c, T, 5)  # 4 free left!

    # Reversible in-place `(w_b4, w_b3, w_d0, 0) -> (w_b4, w_a0, w_a1, w_a2)` (3 ANDs!):
    c.ccx(w_b4, w_d0, w_b3)
    c.cx(w_b4, w_b3)  # w_b3 is now w_a1!
    c.cx(w_b4, w_d0)  # w_d0 is now w_a0!
    w_a2 = c.alloc(1)[0]  # 3 free left
    w_t = c.alloc(1)[0]   # 2 free left
    c.and_compute(w_d0, w_b3, w_t)
    c.x(w_t); c.and_compute(w_b4, w_t, w_a2); c.x(w_t)
    c.and_erase(w_d0, w_b3, w_t, free=False)
    c.free_([w_t])  # 3 free left!
    return (w_b4, w_d0, w_b3, w_a2)


def _hmr_QA_4wires(c: Tape, T, QA_4, dirty):
    """Undo `(w_b4, w_a0, w_a1, w_a2)` cleanly back to `(w_b3, w_b4)`, then HMR `(w_b3, w_b4)`
    using all >= 6 free wires (`0.75 * 44 = 33 T` expected, 2 clean scratch wires!)."""
    w_b4, w_a0, w_a1, w_a2 = QA_4
    s = T[11]
    # Undo w_a2 and convert (w_b4, w_a0, w_a1) -> (w_b4, w_b3, w_d0)
    w_t = c.alloc(1)[0]
    c.and_compute(w_a0, w_a1, w_t)
    c.x(w_t); c.and_erase(w_b4, w_t, w_a2); c.x(w_t)  # frees w_a2!
    c.and_erase(w_a0, w_a1, w_t, free=False)
    c.free_([w_t])
    c.cx(w_b4, w_a0)  # w_a0 -> w_d0
    c.cx(w_b4, w_a1)
    c.ccx(w_b4, w_a0, w_a1)  # w_a1 -> w_b3!
    w_d0, w_b3 = w_a0, w_a1

    # Erase w_d0 cleanly using w_mh (3 free wires left -> w_mh + 2 scratch fits!)
    w_mh = c.alloc(1)[0]
    f5 = fold(c, T, 5); _emit_mh_to(c, f5[::-1], w_mh); fold(c, T, 5)
    c.cx(s, w_b3); c.ccx(w_mh, w_b3, w_d0); c.cx(s, w_b3)
    c.cx(w_b3, w_d0); c.x(w_d0)
    c.free_([w_d0])
    f5 = fold(c, T, 5); _hmr_mh(c, f5[::-1], w_mh); fold(c, T, 5)

    # HMR w_b3, w_b4 -> ALL >= 6 free wires completely clean!
    m_b3 = c.hmr(w_b3); m_b4 = c.hmr(w_b4)
    c.free_([w_b3, w_b4])

    def pay_b34(cg, do3, do4):
        bw = cg.alloc(4)  # >= 2 free wires left -> clean 17 T _emit_Q_half!
        _emit_Q_half(cg, T, bw, dirty, mod8=False)
        if do3: cg.z(bw[2], m_b3)
        if do4: cg.z(bw[3], m_b4)
        _unemit_Q_half(cg, T, bw, dirty, mod8=False)
        cg.free_(bw)

    pay_b34(_CondTape(c, m_b3), True, True)
    c.bit_store0(m_b4, m_b3)
    pay_b34(_CondTape(c, m_b4), False, True)


def _emit_add_Qu_to_L(c: Tape, L, T, dirty):
    """Add `Q_u = 16 + Q_A + r_u` (`= Q_u3 + 17`) into `L[0..6] -> A_lo = L[0..6] + [pad0]`!
    Split cleanly into:
      - S1a (`L[0..6] + 16 + Q_A -> A_lo[0..7]`): 0 dirty MCXs, standard NW.fwd + NW.game_add(C=3)!
      - S1b (`A_lo[0..7] += r_u`, `r_u in {0,1,2}`): 2-bit bit0/bit1 + 6-bit NW.fwd(C=5)!
    Entry: 7 free wires. Exit: 6 free wires. Peak = 36!
    """
    assert len(L) == 7 and len(c.free) >= 7

    # ---- S1a: L[0..6] + 16 + Q_A -> A_lo[0..7] ----
    pos_a = len(c.ops)
    QA_4 = _emit_QA_4wires(c, T, dirty)  # 4 live, 3 free!
    _, a0, a1, a2 = QA_4
    pad0 = c.alloc(1)[0]  # 2 free left for NW.fwd!
    A_lo = list(L) + [pad0]
    src_a = [a0, a1, a2, None, ONE, None, None, None]
    debts_a = NW.fwd(c, src_a, A_lo, None)
    _hmr_QA_4wires(c, T, QA_4, dirty)  # 6 free!

    def undo_a():
        m_pad0 = c.hmr(pad0); c.free_([pad0])  # 7 free!
        QA_4r = _emit_QA_4wires(c, T, dirty)   # 3 free!
        _, a0r, a1r, a2r = QA_4r
        src_ar = [a0r, a1r, a2r, None, ONE, None, None, None]
        c.flip(L)
        NW.game_add(c, src_ar, A_lo, None, debts_a, len(c.free), top_phase=m_pad0)
        c.flip(L)
        _hmr_QA_4wires(c, T, QA_4r, dirty)  # 7 free!

    c.install(pos_a, undo_a)

    # ---- S1b: A_lo[0..7] += r_u (`r0 + 2*r1` in `{0, 1, 2}`) ----
    pos_b = len(c.ops)
    bw = c.alloc(3)  # 3 free left -> clean 16 T mod8 Q_half!
    _emit_Q_half(c, T, bw, dirty, mod8=True)
    w_mh = c.alloc(1)[0]  # 2 free left for _emit_mh_to!
    f5 = fold(c, T, 5); _emit_mh_to(c, f5[::-1], w_mh); fold(c, T, 5)

    # Bit 0: A_lo[0] + r0 -> c1 = A_lo[0] & r0
    w_r = c.alloc(1)[0]
    w_c1 = c.alloc(1)[0]
    _toggle_r0(c, T, bw, w_mh, w_r, dirty)
    c.and_compute(A_lo[0], w_r, w_c1)
    c.cx(w_r, A_lo[0])
    _toggle_r0(c, T, bw, w_mh, w_r, dirty)
    c.free_([w_r])  # w_c1 live, 1 free!

    # Bit 1: A_lo[1] + r1 + c1 -> in-place MAJ into w_c2!
    w_c2 = c.alloc(1)[0]
    _toggle_r1(c, T, bw, w_mh, w_c2, dirty)
    c.cx(w_c2, A_lo[1]); c.cx(w_c2, w_c1)
    c.ccx(A_lo[1], w_c1, w_c2)  # w_c2 = c2!
    _toggle_r1(c, T, bw, w_mh, w_c1, dirty)  # w_c1 = c1!
    c.cx(w_c1, A_lo[1])
    m1 = c.hmr(w_c1); c.free_([w_c1])  # w_c2 live, 1 free!

    # Uncompute bw (mod8) and w_mh -> ONLY w_c2 live (5 free!)
    _unemit_Q_half(c, T, bw, dirty, mod8=True)
    c.free_(bw)
    f5 = fold(c, T, 5); _hmr_mh(c, f5[::-1], w_mh); fold(c, T, 5)

    # Bits 2..7: A_lo[2..7] += w_c2 (5 free wires -> 0 ghosts in rev!)
    debts_b = NW.fwd(c, [None] * 6, A_lo[2:], w_c2)
    m2 = c.hmr(w_c2); c.free_([w_c2])

    def undo_b():
        bwr = c.alloc(3)
        _emit_Q_half(c, T, bwr, dirty, mod8=True)
        wmr = c.alloc(1)[0]
        f5r = fold(c, T, 5); _emit_mh_to(c, f5r[::-1], wmr); fold(c, T, 5)

        # Reverse Bit 0: restore A_lo[0], compute wc1 = A_lo[0] & r0, pay m1
        wr = c.alloc(1)[0]
        wc1 = c.alloc(1)[0]
        _toggle_r0(c, T, bwr, wmr, wr, dirty)
        c.cx(wr, A_lo[0])
        c.and_compute(A_lo[0], wr, wc1)
        c.z(wc1, m1)
        _toggle_r0(c, T, bwr, wmr, wr, dirty)
        c.free_([wr])

        # Reverse Bit 1: restore A_lo[1], compute wc2 = c2, pay m2
        wc2 = c.alloc(1)[0]
        c.cx(wc1, A_lo[1])
        _toggle_r1(c, T, bwr, wmr, wc2, dirty)
        c.cx(wc2, wc1)
        c.ccx(A_lo[1], wc1, wc2)
        c.z(wc2, m2)
        _toggle_r1(c, T, bwr, wmr, wc1, dirty)
        _toggle_r1(c, T, bwr, wmr, A_lo[1], dirty)

        # HMR wc1 (`A_lo[0] & r0`) and pay g1 (0.5 * 10 = 5 T!)
        g1 = c.hmr(wc1); c.free_([wc1])
        cg1 = _CondTape(c, g1)
        wt = cg1.alloc(1)[0]
        _toggle_r0(cg1, T, bwr, wmr, wt, dirty)
        cg1.cz(A_lo[0], wt, g1)
        _toggle_r0(cg1, T, bwr, wmr, wt, dirty)
        cg1.free_([wt])

        # Uncompute bwr, wmr -> ONLY wc2 live (5 free!)
        _unemit_Q_half(c, T, bwr, dirty, mod8=True)
        c.free_(bwr)
        f5u = fold(c, T, 5); _hmr_mh(c, f5u[::-1], wmr); fold(c, T, 5)

        # Reverse Bits 2..7 (`A_lo[2..7] += wc2` at C = 5 -> 5.00 T, 0 ghosts!)
        c.flip(A_lo[2:])
        NW.game_add(c, [None] * 6, A_lo[2:], wc2, debts_b, len(c.free))
        c.flip(A_lo[2:])

        # HMR wc2 (`MAJ(A_lo[1], r1, A_lo[0] & r0)`) and pay g2 (prob 1/2)!
        # MAJ(a, r1, c1) = (a & r1) ^ ((a ^ r1) & (A_lo[0] & r0))!
        g2 = c.hmr(wc2); c.free_([wc2])
        cg2 = _CondTape(c, g2)
        bw2 = cg2.alloc(3)
        _emit_Q_half(cg2, T, bw2, dirty, mod8=True)
        wm2 = cg2.alloc(1)[0]
        f52 = fold(cg2, T, 5); _emit_mh_to(cg2, f52[::-1], wm2); fold(cg2, T, 5)
        wt = cg2.alloc(1)[0]
        _toggle_r1(cg2, T, bw2, wm2, wt, dirty)
        cg2.cz(A_lo[1], wt, g2)
        cg2.cx(wt, A_lo[1])  # A_lo[1] = a ^ r1
        _toggle_r1(cg2, T, bw2, wm2, wt, dirty)  # wt = 0
        _toggle_r0(cg2, T, bw2, wm2, wt, dirty)  # wt = r0
        cg2.ccz(A_lo[1], A_lo[0], wt, cond=g2)   # (a ^ r1) & A_lo[0] & r0!
        _toggle_r0(cg2, T, bw2, wm2, wt, dirty)  # wt = 0
        _toggle_r1(cg2, T, bw2, wm2, A_lo[1], dirty)  # restore A_lo[1] = a!
        cg2.free_([wt])
        _unemit_Q_half(cg2, T, bw2, dirty, mod8=True)
        cg2.free_(bw2)
        f52u = fold(cg2, T, 5); _unemit_mh_to(cg2, f52u[::-1], wm2); fold(cg2, T, 5)

    c.install(pos_b, undo_b)
    return A_lo


# ---------------------------------------------------------------------------
# Stage 2: Add `sgn * M_P` into 8-bit `A_lo` (6 free wires!)
# ---------------------------------------------------------------------------

def _emit_Mlo_3wires(c: Tape, T):
    """Allocate 3 wires `[M0, M1, M2]` (`(m5_ex >> 1) & 7`), leaving 3 free wires (C = 3)!"""
    assert len(c.free) >= 6
    f5 = fold(c, T, 5)
    a5 = f5[::-1]
    M1 = c.alloc(1)[0]
    _emit_single_dag_to(c, a5, M1_GATES, 0, [2, 3, 8], M1)
    M2 = c.alloc(1)[0]
    _emit_single_dag_to(c, a5, M2_GATES, 0, [1, 2, 6, 7], M2)
    M0 = c.alloc(1)[0]
    _emit_M0_to(c, a5, M0)
    fold(c, T, 5)
    return [M0, M1, M2]


def _hmr_Mlo_3wires(c: Tape, T, Mlo):
    M0, M1, M2 = Mlo
    m0 = c.hmr(M0); m1 = c.hmr(M1); m2 = c.hmr(M2)
    c.free_([M0, M1, M2])
    f5 = fold(c, T, 5)
    a5 = f5[::-1]

    cg0 = _CondTape(c, m0)
    t0, t1 = cg0.alloc(2)
    ws = list(a5) + [t0, t1]
    _eval_and_pair(cg0, ws, *M0_GATES[0], t0, erase=False)
    _eval_and_pair(cg0, ws, *M0_GATES[1], t1, erase=False)
    for j in (0, 1, 2, 3, 4): cg0.z(ws[j], m0)
    _cz_and_pair(cg0, ws, *M0_GATES[2], m0)
    _cz_and_pair(cg0, ws, *M0_GATES[3], m0)
    _eval_and_pair(cg0, ws, *M0_GATES[1], t1, erase=True)
    _eval_and_pair(cg0, ws, *M0_GATES[0], t0, erase=True)
    cg0.free_([t0, t1])

    cg1 = _CondTape(c, m1)
    t0, t1, t2 = cg1.alloc(3)
    ws = list(a5) + [t0, t1, t2]
    for gi, gw in enumerate((t0, t1, t2)):
        _eval_and_pair(cg1, ws, *M1_GATES[gi], gw, erase=False)
    cg1.z(ws[2], m1); cg1.z(ws[3], m1)
    _cz_and_pair(cg1, ws, *M1_GATES[3], m1)
    for gi, gw in ((2, t2), (1, t1), (0, t0)):
        _eval_and_pair(cg1, ws, *M1_GATES[gi], gw, erase=True)
    cg1.free_([t0, t1, t2])

    cg2 = _CondTape(c, m2)
    t0, t1 = cg2.alloc(2)
    ws = list(a5) + [t0, t1]
    for gi, gw in enumerate((t0, t1)):
        _eval_and_pair(cg2, ws, *M2_GATES[gi], gw, erase=False)
    cg2.z(ws[1], m2); cg2.z(ws[2], m2); cg2.z(t1, m2)
    _cz_and_pair(cg2, ws, *M2_GATES[2], m2)
    for gi, gw in ((1, t1), (0, t0)):
        _eval_and_pair(cg2, ws, *M2_GATES[gi], gw, erase=True)
    cg2.free_([t0, t1])

    fold(c, T, 5)


def _emit_add_MP_to_Alo(c: Tape, A_lo, T):
    """In-place `A_lo[0..7] += sgn * M_P` (`M_P = M_lo + 8*M3` in `[0, 8]`).
    Split cleanly into M_lo (3 wires -> C = 3) + 8*M3 on A_lo[3..7] (1 wire -> C = 5). Peak = 36!
    """
    assert len(A_lo) == 8 and len(c.free) >= 6
    s = T[11]

    # Part 1: A_lo[0..7] += sgn * M_lo (3 wires -> C = 3!)
    pos1 = len(c.ops)
    Mlo = _emit_Mlo_3wires(c, T)
    src1 = list(Mlo) + [None] * 5
    for w in A_lo:
        c.cx(s, w)
    debts1 = NW.fwd(c, src1, A_lo, None)
    for w in A_lo:
        c.cx(s, w)
    _hmr_Mlo_3wires(c, T, Mlo)

    def undo1():
        Mlor = _emit_Mlo_3wires(c, T)
        src1r = list(Mlor) + [None] * 5
        for w in A_lo:
            c.cx(s, w)
        c.flip(A_lo)
        NW.game_add(c, src1r, A_lo, None, debts1, len(c.free))
        c.flip(A_lo)
        for w in A_lo:
            c.cx(s, w)
        _hmr_Mlo_3wires(c, T, Mlor)

    c.install(pos1, undo1)

    # Part 2: A_lo[3..7] += sgn * M3 (1 wire -> C = 5, 0 ghosts!)
    pos2 = len(c.ops)
    M3 = c.alloc(1)[0]
    f5 = fold(c, T, 5); _emit_M3_3scratch(c, f5[::-1], M3); fold(c, T, 5)
    hi_lo = A_lo[3:]  # 5 wires!
    src2 = [M3, None, None, None, None]
    for w in hi_lo:
        c.cx(s, w)
    debts2 = NW.fwd(c, src2, hi_lo, None)
    for w in hi_lo:
        c.cx(s, w)
    f5 = fold(c, T, 5); _hmr_M3(c, f5[::-1], M3); fold(c, T, 5)

    def undo2():
        M3r = c.alloc(1)[0]
        f5r = fold(c, T, 5); _emit_M3_3scratch(c, f5r[::-1], M3r); fold(c, T, 5)
        src2r = [M3r, None, None, None, None]
        for w in hi_lo:
            c.cx(s, w)
        c.flip(hi_lo)
        NW.game_add(c, src2r, hi_lo, None, debts2, len(c.free))
        c.flip(hi_lo)
        for w in hi_lo:
            c.cx(s, w)
        f5u = fold(c, T, 5); _hmr_M3(c, f5u[::-1], M3r); fold(c, T, 5)

    c.install(pos2, undo2)


# ---------------------------------------------------------------------------
# Stage 3: `DIV3_cov_mtop_w9` (8-bit A_lo -> 9-bit A = 3^-1 * A_lo mod 512, 13.00 T!)
# ---------------------------------------------------------------------------

def _emit_div3_cov_mtop_w9(c: Tape, A_lo, m_top):
    """Exact w = 9 DIV3_mtop on 8-bit `A_lo` + 1 zero pad wire -> 9-bit `A`!
    Forward: 7.00 T. Reverse (A[8] already HMR'd into m_top -> 6 free wires!): 6.00 T. Total = 13.00 T!
    """
    assert len(A_lo) == 8 and len(c.free) >= 6
    pos = len(c.ops)
    pad1 = c.alloc(1)[0]
    A = list(A_lo) + [pad1]
    w = 9
    c.cx(A[0], A[1])
    c_cur = c.and_compute(A[1], A[0])  # c2
    ms = {}
    for i in range(2, w - 1):
        c.xor(A[i], A[i - 1], c_cur)
        c_nxt = maj_andc(c, A[i], A[i - 1], c_cur)
        ms[i] = c.hmr(c_cur); c.free_([c_cur]); c_cur = c_nxt
    c.xor(A[w - 1], A[w - 2], c_cur)
    ms[w - 1] = c.hmr(c_cur); c.free_([c_cur])

    def undo():
        # Entry: A[8] already HMR'd into m_top and freed -> 6 free wires!
        cs = {}
        cs[2] = c.and_compute(A[1], A[0]); c.z(cs[2], ms[2])
        for i in range(2, w - 2):
            cs[i + 1] = maj_andc(c, A[i], A[i - 1], cs[i]); c.z(cs[i + 1], ms[i + 1])
        c.z(A[w - 2], m_top)
        for bit in (ms[w - 1], m_top):
            c.z(cs[w - 2], bit)
            c.cx(cs[w - 2], A[w - 2]); c.cx(cs[w - 2], A[w - 3])
            c.cz(A[w - 2], A[w - 3], bit)
            c.cx(cs[w - 2], A[w - 3]); c.cx(cs[w - 2], A[w - 2])
        c.xor(A[w - 2], A[w - 3], cs[w - 2])
        for i in range(w - 3, 1, -1):
            maj_ande(c, A[i], A[i - 1], cs[i], cs[i + 1])
            c.xor(A[i], A[i - 1], cs[i])
        c.and_erase(A[1], A[0], cs[2])
        c.cx(A[0], A[1])

    c.install(pos, undo, spares=c.free + [pad1])
    return A


# ---------------------------------------------------------------------------
# Stage 4: 4 SQ rows (`r1+eq56`, `r2+256+c12a`, `r3+64+c12b`, `r4+16+m123`)
# ---------------------------------------------------------------------------

def _emit_sq_rows_w9(c: Tape, A, T, m_top):
    """Add `S_int + c12a + c12b + m123 + 336` into 9-bit `A` via 4 `emit_add_mtop` rows!"""
    assert len(A) == 9 and len(T) == 12 and len(c.free) >= 5

    # Row 1: r1 (`T[2..10] ^ T[11]`, 9 bits) + cin = eq(5, 6) = 1 ^ T[6] ^ T[7]
    pos = len(c.ops)
    w_eq = c.alloc(1)[0]
    c.x(w_eq); c.cx(T[6], w_eq); c.cx(T[7], w_eq)
    for q in range(2, 11): c.cx(T[11], T[q])
    emit_add_mtop(c, [T[q] for q in range(2, 11)], A, w_eq, m_top, do_hmr_top=False)
    for q in range(2, 11): c.cx(T[11], T[q])
    c.cx(T[7], w_eq); c.cx(T[6], w_eq); c.x(w_eq)
    c.free_([w_eq])
    # Wait: `emit_add_mtop` installed its own block using `w_eq`! If we free `w_eq` outside `install`,
    # reverse would see `w_eq` NOT computed unless we wrap preparation inside a single `install`!
    # CRITICAL: Wrap each row's `cin` prep + `emit_add_mtop`? NO! `Tape` reverses blocks in LIFO order:
    #   Block 1: compute `w_eq` (undo: uncompute `w_eq`!)
    #   Block 2: `emit_add_mtop` (undo: reverse add while `w_eq` IS LIVE!)
    #   Block 3: uncompute `w_eq` (undo: recompute `w_eq`!)
    # Let's make sure the `c.free` state matches cleanly by writing one clean helper per row!
    c.ops = c.ops[:pos]

    def _emit_row_with_cin(prep_src, unprep_src, src_wires, comp_cin, uncomp_cin):
        # Wrap the entire row (prep cin + prep src + NW.fwd + unprep src + unprep cin) in ONE clean block!
        p0 = len(c.ops)
        w_cin = comp_cin()
        prep_src()
        src_p = (list(src_wires) + [None] * 9)[:9]
        debts = NW.fwd(c, src_p, A, w_cin)
        unprep_src()
        uncomp_cin(w_cin)

        def undo():
            wc = comp_cin()
            prep_src()
            if src_p[-1] is not None:
                if src_p[-1] == ONE: c.neg(m_top)
                else: c.z(src_p[-1], m_top)
            c.flip(A[:-1])
            bank = list(c.free)
            c.push_cond(m_top)
            NW.game_add(c, src_p[:-1], A, wc, debts, len(c.free), top_phase=m_top, branch=False)
            c.pop_cond()
            assert set(c.free) == set(bank); c.free = bank[:]
            c.ops.append(("INV", m_top))
            c.push_cond(m_top)
            NW.game_add(c, src_p[:-1], A[:-1], wc, debts, len(c.free), last_debt=debts.get(7), branch=False)
            c.pop_cond()
            c.ops.append(("INV", m_top))
            assert set(c.free) == set(bank); c.free = bank[:]
            c.flip(A[:-1])
            unprep_src()
            uncomp_cin(wc)

        c.install(p0, undo, spares=c.free + [A[-1]])

    # Row 1: r1 + eq56
    def comp_eq56():
        w = c.alloc(1)[0]; c.x(w); c.cx(T[6], w); c.cx(T[7], w); return w
    def uncomp_eq56(w):
        c.cx(T[7], w); c.cx(T[6], w); c.x(w); c.free_([w])
    def prep_r1():
        for q in range(2, 11): c.cx(T[11], T[q])
    _emit_row_with_cin(prep_r1, prep_r1, [T[q] for q in range(2, 11)], comp_eq56, uncomp_eq56)

    # Row 2: r2 + 256 (`bit 8 = ONE`) + c12a
    def comp_c12a():
        w = c.alloc(1)[0]; _emit_deg2_maj(c, T, P12[0], P12[1], P12[2], w); return w
    def uncomp_c12a(w):
        _hmr_deg2_maj(c, T, P12[0], P12[1], P12[2], w)
    def prep_r2():
        for q in range(3, 10): c.cx(T[10], T[q]); c.x(T[q])
    def unprep_r2():
        for q in range(3, 10): c.x(T[q]); c.cx(T[10], T[q])
    _emit_row_with_cin(prep_r2, unprep_r2, [T[q] for q in range(3, 10)] + [None, ONE], comp_c12a, uncomp_c12a)

    # Row 3: r3 + 64 (`bit 6 = ONE`) + c12b
    def comp_c12b():
        w = c.alloc(1)[0]; _emit_deg2_maj(c, T, F_S12A, P12[3], P12[4], w); return w
    def uncomp_c12b(w):
        _hmr_deg2_maj(c, T, F_S12A, P12[3], P12[4], w)
    def prep_r3():
        for q in range(4, 9): c.cx(T[9], T[q]); c.x(T[q])
    def unprep_r3():
        for q in range(4, 9): c.x(T[q]); c.cx(T[9], T[q])
    _emit_row_with_cin(prep_r3, unprep_r3, [T[q] for q in range(4, 9)] + [None, ONE, None, None], comp_c12b, uncomp_c12b)

    # Row 4: r4 + 16 (`bit 4 = ONE`) + m123 = MAJ(s12b, c13a, c13b)
    def comp_m123():
        w = c.alloc(1)[0]
        t0, t1, t2 = c.alloc(3)
        _emit_deg2_maj(c, T, P13[0], P13[1], P13[2], t0)  # c13a
        _emit_deg2_maj(c, T, P13[3], P13[4], P13[5], t1)  # c13b
        _xor_form_to(c, T, F_S12B[0], F_S12B[1], t2)      # s12b
        maj_andc(c, t2, t0, t1, w)
        _xor_form_to(c, T, F_S12B[0], F_S12B[1], t2); c.free_([t2])
        _hmr_deg2_maj(c, T, P13[3], P13[4], P13[5], t1)
        _hmr_deg2_maj(c, T, P13[0], P13[1], P13[2], t0)
        return w

    def uncomp_m123(w):
        # Pay m123 via HMR (only 1.00 T expected: 0.5 * 2 deg-2 ANDs + 0-T CZ for MAJ!)
        m = c.hmr(w); c.free_([w])
        cg = _CondTape(c, m)
        t0, t1, t2 = cg.alloc(3)
        _emit_deg2_maj(cg, T, P13[0], P13[1], P13[2], t0)
        _emit_deg2_maj(cg, T, P13[3], P13[4], P13[5], t1)
        _xor_form_to(cg, T, F_S12B[0], F_S12B[1], t2)
        cg.z(t1, m); cg.cx(t1, t2); cg.cx(t1, t0); cg.cz(t2, t0, m); cg.cx(t1, t0); cg.cx(t1, t2)
        _xor_form_to(cg, T, F_S12B[0], F_S12B[1], t2); cg.free_([t2])
        _hmr_deg2_maj(cg, T, P13[3], P13[4], P13[5], t1)
        _hmr_deg2_maj(cg, T, P13[0], P13[1], P13[2], t0)

    def prep_r4():
        for q in range(5, 8): c.cx(T[8], T[q]); c.x(T[q])
    def unprep_r4():
        for q in range(5, 8): c.x(T[q]); c.cx(T[8], T[q])
    _emit_row_with_cin(prep_r4, unprep_r4, [T[q] for q in range(5, 8)] + [None, ONE, None, None, None, None], comp_m123, uncomp_m123)


# ---------------------------------------------------------------------------
# L = 7 LIFT (5-AND SAT populate + 11-bit add + 2.25-T early-HMR phase repair)
# and L = 7 RECOVER (<=2-scratch 11-AND q3(a5) + 3-AND borrow + 5-AND repop)
# ---------------------------------------------------------------------------

POP_GATES = [
    (0, [0, 1, 2],             1, [2, 4]),
    (1, [0, 1, 4, 5],          1, [0, 1, 3, 4]),
    (1, [4, 6],                1, [0, 3, 7]),
    (0, [0, 1, 3, 4, 6, 7, 8], 1, [3, 4, 6, 7, 8]),
    (1, [1, 4],                0, [0, 2, 8]),
]


def _emit_l7_populate(c: Tape, a4_msb, c1, c0, h0_c2, h1_c3):
    g0, g1, g2 = c.alloc(3)
    ws = list(a4_msb) + [c1, c0, g0, g1, g2]
    for gi, gw in enumerate((g0, g1, g2)):
        _eval_and_pair(c, ws, *POP_GATES[gi], gw, erase=False)
    _eval_and_pair(c, ws, *POP_GATES[3], h1_c3, erase=False)
    _eval_and_pair(c, ws, *POP_GATES[4], h0_c2, erase=False)
    c.cx(h1_c3, h0_c2)
    c.xor(h1_c3, ONE, ws[3], ws[4], g0, g1, g2)
    c.xor(h0_c2, ONE, ws[2], ws[3], ws[4], g0, g1)
    for gi, gw in ((2, g2), (1, g1), (0, g0)):
        _eval_and_pair(c, ws, *POP_GATES[gi], gw, erase=True)
    c.free_([g0, g1, g2])


def _emit_l7_populate_phase(c: Tape, a4_msb, c1, c0, m_c2, m_c3):
    def pay_body(cg, has_c2, has_c3):
        g0, g1, g2 = cg.alloc(3)
        ws = list(a4_msb) + [c1, c0, g0, g1, g2]
        for gi, gw in enumerate((g0, g1, g2)):
            _eval_and_pair(cg, ws, *POP_GATES[gi], gw, erase=False)
        if has_c2:
            cg.neg(m_c2)
            for idx in (2, 3, 4, 6, 7): cg.z(ws[idx], m_c2)
            _cz_and_pair(cg, ws, *POP_GATES[3], m_c2)
            _cz_and_pair(cg, ws, *POP_GATES[4], m_c2)
        if has_c3:
            cg.neg(m_c3)
            for idx in (3, 4, 6, 7, 8): cg.z(ws[idx], m_c3)
            _cz_and_pair(cg, ws, *POP_GATES[3], m_c3)
        for gi, gw in ((2, g2), (1, g1), (0, g0)):
            _eval_and_pair(cg, ws, *POP_GATES[gi], gw, erase=True)
        cg.free_([g0, g1, g2])

    pay_body(_CondTape(c, m_c2), True, True)
    c.bit_store0(m_c3, m_c2)
    pay_body(_CondTape(c, m_c3), False, True)


# Verified 0 / 522,760-error <=2-scratch-wire L = 7 RECOVER(c1) circuits on [a4, a3, a2, a1, a0]:
REC_Q0 = ([(1, [0, 3, 4], 1, [0, 3]), (1, [2, 5], 0, [2, 3, 5])], 1, [3, 4, 6])
REC_Q1 = ([(1, [0, 1, 2, 3], 1, [0, 1, 2]), (1, [0, 1, 2, 3, 4, 5], 1, [0, 1, 2, 5]), (1, [0, 2, 4, 5], 1, [0, 3, 4, 6])], 0, [0, 5, 7])
REC_Q2 = ([(1, [4], 0, [0, 1, 2]), (0, [0, 1, 2, 3, 4, 5], 0, [0, 2, 3, 4]), (1, [0, 1, 2, 4, 5, 6], 1, [2, 5])], 0, [1, 3, 7])
REC_Q3 = ([(0, [1, 3], 0, [3]), (0, [2, 3, 4], 0, [0, 1, 4, 5]), (0, [0, 3, 5, 6], 1, [2, 3, 4, 6])], 0, [0, 3, 4, 7])


def _emit_l7_recover_c1(c: Tape, a5_msb, l5, l6, c0, c1_dst):
    """Compute `c1_dst = ((q3(a5) - (l5 + 2*l6 + 4*c0)) >> 3) & 1` using ONLY 5 temp wires (peak = 36)!"""
    assert len(c.free) >= 5
    # 1. Compute q0, q1, q2 into 3 wires (using <= 2 scratch wires -> 3 + 2 = 5 wires!) and q3 into c1_dst!
    q0 = c.alloc(1)[0]; _emit_single_dag_to(c, a5_msb, *REC_Q0, q0)
    q1 = c.alloc(1)[0]; _emit_single_dag_to(c, a5_msb, *REC_Q1, q1)
    q2 = c.alloc(1)[0]; _emit_single_dag_to(c, a5_msb, *REC_Q2, q2)
    _emit_single_dag_to(c, a5_msb, *REC_Q3, c1_dst)  # c1_dst starts |0> -> now holds q3!

    # 2. 3-bit borrow `b3 > q2:q1:q0` (b3 = l5 + 2*l6 + 4*c0), XOR borrow_out into c1_dst!
    # br1 = l5 & ~q0 (1 wire), br2 = MAJ(l6, ~q1, br1) (1 wire), c1_dst ^= MAJ(c0, ~q2, br2)!
    br1, br2 = c.alloc(2)  # 0 free left!
    c.x(q0); c.and_compute(l5, q0, br1); c.x(q0)
    c.x(q1); maj_andc(c, l6, q1, br1, br2); c.x(q1)
    # c1_dst ^= MAJ(c0, ~q2, br2) = br2 ^ ((c0 ^ br2) & (~q2 ^ br2))
    c.x(q2)
    c.cx(br2, c1_dst)
    c.cx(br2, c0); c.cx(br2, q2)
    c.ccx(c0, q2, c1_dst)
    c.cx(br2, q2); c.cx(br2, c0)
    c.x(q2)
    # Clean 0.00 T erase of br2 and br1!
    c.x(q1); maj_ande(c, l6, q1, br1, br2); c.x(q1)
    c.x(q0); c.and_erase(l5, q0, br1, free=False); c.x(q0)
    c.free_([br1])  # note maj_ande already freed br2!

    # 3. HMR-erase q0, q1, q2 (2.50 T expected!) -> back to 5 free wires!
    _hmr_single_dag(c, a5_msb, *REC_Q2, q2)
    _hmr_single_dag(c, a5_msb, *REC_Q1, q1)
    _hmr_single_dag(c, a5_msb, *REC_Q0, q0)


# ---------------------------------------------------------------------------
# Complete public entry point: `five_lift_l7(c, P, v)` -> `U` (20 wires)
# ---------------------------------------------------------------------------

def five_lift_l7(c: Tape, P, v):
    """Complete Q = 36, m = 7, L = 7 `FIVE + LIFT + RECOVER` (`s15_m5_ex`).
    Entry: `P` (19 wires: L[0..6] + T[0..11]), `v` (7 wires, untouched!), `len(c.free) == 7`.
    Exit : `U = [slot] + L[0..6] + T[0..11]` (20 wires, `slot = T_old[0]`), `len(c.free) == 6`.
    """
    assert len(P) == 19 and len(v) == 7 and len(c.free) == 7
    L = list(P[:7])
    T = list(P[7:])
    dirty = list(v[:5])

    # ---- FIVE ----
    c.tag("FIVE")
    A_lo = _emit_add_Qu_to_L(c, L, T, dirty)           # 7 -> 6 free (A_lo = L + [pad0])
    _emit_add_MP_to_Alo(c, A_lo, T)                    # 6 -> 6 free
    m_top = c.bit()
    A = _emit_div3_cov_mtop_w9(c, A_lo, m_top)         # 6 -> 5 free (A = L + [c0, c1])
    _emit_sq_rows_w9(c, A, T, m_top)                   # 5 -> 5 free
    emit_mul3_mtop(c, A, m_top, do_hmr_top=True)       # 5 -> 5 free (rev HMRs A[8] into m_top!)
    c0_w, c1_w = A[7], A[8]

    # ---- LIFT ----
    c.tag("LIFT")
    i_lift = len(c.ops)
    h0, h1 = c.alloc(2)  # 3 free left!
    f4 = fold(c, T, 4)
    _emit_l7_populate(c, f4[::-1], c1_w, c0_w, h0, h1)
    fold(c, T, 4)
    src_l = [c0_w, c1_w, h0, h1] + [None] * 7
    tgt_l = T[:11]
    debts_l = NW.fwd(c, src_l, tgt_l, None)

    def undo_lift():
        # Entry: RECOVER already recovered `c1_w` AND repopulated `h0, h1` (3 free wires!)
        c.flip(tgt_l)
        NW.game_add(c, src_l, tgt_l, None, debts_l, len(c.free))
        c.flip(tgt_l)
        m_h0_r = c.hmr(h0); m_h1_r = c.hmr(h1)
        c.free_([h0, h1])  # 5 free wires!
        f4e = fold(c, T, 4)
        _emit_l7_populate_phase(c, f4e[::-1], c1_w, c0_w, m_h0_r, m_h1_r)
        fold(c, T, 4)

    c.install(i_lift, undo_lift)

    # Forward HMR of h0, h1 (paid right after RECOVER repopulates h0, h1!)
    i_h = len(c.ops)
    m_h0_f = c.hmr(h0); m_h1_f = c.hmr(h1)
    def undo_h_phase():
        c.z(h0, m_h0_f); c.z(h1, m_h1_f)
    c.install(i_h, undo_h_phase)
    c.free_([h0, h1])  # 5 free wires!

    # Fold T_new[0] into slot so slot = c0 ^ T_new[0] = T_old[0]!
    slot = c0_w
    c.cx(T[0], slot)

    # ---- RECOVER ----
    c.tag("RECOVER")
    def repair():
        # Entry: c1_w is live (|0> ready to compute!), h0, h1 are in c.free (len(c.free) == 5)!
        # Temporarily restore c0 on slot via c.cx(T[0], slot)!
        c.cx(T[0], slot)
        f5r = fold(c, T, 5)
        _emit_l7_recover_c1(c, f5r[::-1], L[5], L[6], slot, c1_w)
        fold(c, T, 5)
        # Reclaim & repopulate h0, h1 (5.00 T) for undo_h_phase + undo_lift!
        c.reclaim([h0, h1])
        f4r = fold(c, T, 4)
        _emit_l7_populate(c, f4r[::-1], c1_w, slot, h0, h1)
        fold(c, T, 4)
        c.cx(T[0], slot)

    c.erase_later(c1_w, repair)
    assert len(c.free) == 6
    return [slot] + L + T


# ---------------------------------------------------------------------------
# Standalone 3-seed K.Sim self-test on Tape(36)
# ---------------------------------------------------------------------------

def self_test():
    from fit_champion_config import hp_l7_s15_m5ex
    hp = hp_l7_s15_m5ex()
    rng = np.random.default_rng(20261230)
    P_rand = rng.integers(-262144, 260615, size=2048, dtype=np.int64)
    # Include critical edge values of P (x=1,2,3,15,2^20 extremes, T=0, T=-2048, T=2035)
    P_edge = np.array(
        [-262144, -262143, -200000, -100656, -129, -128, -1, 0, 1, 127, 128, 151577, 260614, 260615],
        dtype=np.int64,
    )
    P_all = np.unique(np.concatenate([P_edge, P_rand]))
    To = P_all >> 7; hv = hp[To + 2048]; H = P_all + hv
    ok = (H >= -262144) & (H < 262144) & ((H ^ P_all) >= 0)
    P_all = P_all[ok]; To = To[ok]; H = H[ok]
    U_exp = (H << 1) | (To & 1)
    v_all = rng.integers(0, 128, size=len(P_all), dtype=np.int64)
    F_all = rng.integers(0, 8, size=len(P_all), dtype=np.int64)

    c = Tape(36)
    # 29 live: P(0..18), v(19..25), F(26..28) -> 7 free (29..35)!
    c.reclaim(range(22, 29))
    P_w = list(range(19)); v_w = list(range(19, 26)); F_w = list(range(26, 29))
    U_w = five_lift_l7(c, P_w, v_w)
    assert len(U_w) == 20 and len(c.free) == 6 and c.peak <= 36
    undo = c.rev(c.ops)
    print(f"Tape(36) built: peak={c.peak}, free_exit={len(c.free)}", flush=True)
    for nm, n_in, pk, ft, rt in c.summary():
        print(f"  {nm:10s}: in={n_in:2d} peak={pk:2d} fwd={ft:7.2f} rev={rt:7.2f} TOT={ft+rt:7.2f} T", flush=True)
    tot_t = sum(ft + rt for _, _, _, ft, rt in c.summary())
    print(f"  TOTAL FIVE+LIFT+RECOVER = {tot_t:.2f} T", flush=True)

    for sd in (11, 22, 33):
        sim = K.Sim(len(P_all), 36, seed=sd)
        sim.set_word(P_w, P_all & ((1 << 19) - 1))
        sim.set_word(v_w, v_all)
        sim.set_word(F_w, F_all)
        q0 = sim.q.copy()
        sim.run(c.ops)
        U_got = sim.get_word(U_w, True)
        assert np.array_equal(U_got, U_exp), f"Seed {sd} U mismatch! diffs={int(np.sum(U_got != U_exp))}"
        assert np.array_equal(sim.get_word(v_w, False), v_all), f"Seed {sd} v corrupted!"
        assert np.array_equal(sim.get_word(F_w, False), F_all), f"Seed {sd} F corrupted!"
        assert not sim.q[c.free].any(), f"Seed {sd} dirty free wires after fwd!"
        sim.run(undo)
        assert np.array_equal(sim.q, q0), f"Seed {sd} state not restored!"
        assert not sim.sign.any(), f"Seed {sd} residual signs = {int(sim.sign.sum())}!"
    print(f"VERIFIED five_lift_coarse (L=7, s15_m5_ex): peak={c.peak}, 3 seeds x {len(P_all)} PASS, 0 residual signs!", flush=True)


if __name__ == "__main__":
    self_test()
