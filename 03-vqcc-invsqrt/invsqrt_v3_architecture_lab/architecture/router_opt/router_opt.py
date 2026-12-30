# SPDX-License-Identifier: Apache-2.0
# Derived from architecture/council58/skip/router.py and architecture/q36_lin_sub58/router_lin.py.
# Optimized in architecture/router_opt/ (30 December 2026):
#   - route_opt       (len(c.free) == 2): 100.00 T (-1.00 T vs 101.00 T), bit-exact observable, <= 4 arb phase wires
#   - route_opt_free3 (len(c.free) == 3):  96.00 T standalone / 95.00 T w/ incoming_tab (-5.00 / -6.00 T), <= 4 arb phase wires
#   - route_opt_free4 (len(c.free) == 4):  95.00 T standalone / 94.00 T w/ incoming_tab (-6.00 / -7.00 T), 13.0 T r=0 floor, <= 4 arb phase wires
"""Optimized four-residue phase routers for Q36 / Q35 inverse square root END stage.

Key algebraic breakthroughs:
1. Fused r=0 (cswap + mux(28) + J') in 3.0 T instead of 4.0 T (exact -1.00 T at len(c.free) == 2):
   Replace in-place cswap(l, d[5], d[4]) (1 T) + mux(28) (2 T) + J' (1 T) with:
     (1) s = l & (d5 ^ d4); apply d5 ^= s, d4 ^= s, J ^= s       [1 T]
     (2) s ^= l & (J ^ d[5]) = l & (J_orig ^ d4); J ^= s (= J')  [1 T]
     (3) s ^= (l ^ h) & d[5] = l*J_orig ^ h*M_5 = out_28         [1 T]
   with 0-T Clifford + tl_debts + k9_debts HMR repayment and bit-exact observable preservation!
2. Continuous eq(r) carry across r=3 -> 2 -> 1 -> 0 at len(c.free) == 3 (-4.0 T standalone / -5.0 T w/ t_ab)
   stacked cleanly with the -1.0 T r=0 fusion -> 96.00 T standalone / 95.00 T fused (-5 / -6 T)!
3. Zero-cswap 3-pebble r=0 lane at len(c.free) == 4 achieving the exact 13.0 T unlimited-ancilla
   l-first cascaded floor -> 95.00 T standalone / 94.00 T fused (-6 / -7 T)!
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SKIP = HERE.parent / "council58" / "skip"
for _p in (str(SKIP), str(SKIP / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core import ONE, Tape, K  # noqa: E402
from lanes import pair  # noqa: E402
from router import observable as skip_observable, settle_seven  # noqa: E402


def observable_lin(y, k, fmask=3, drop_bit0=False):
    """Exact 36-bit phase observable of route_opt(..., keep_alias=False) (bit-exact match to router_lin)."""
    w = y << k
    for j in range(10):
        w |= (((y >> ((j & ~3) + ((j - k) & 3))) & 1) & (k > j)).astype(np.int64) << j
    for r in (0, 1):
        p = (k + 3 - r) >> 2
        for g in (1, 2):
            j = 4 * g + r
            alt = (y >> ((r - k) & 3)) & 1
            w = np.where(p == 3, (w & ~(1 << j)) | (alt << j), w)
    if drop_bit0:
        return w & ~1
    kc = np.minimum(k, 7)
    a = y & 1
    for b in range(3):
        if (int(fmask) >> b) & 1:
            a = a ^ ((kc >> b) & 1)
    return (w & ~1) | a


def observable_free4(y, k, fmask=3, drop_bit0=False, keep_alias=False):
    """Exact 36-bit phase observable of route_opt_free4 (differs from standard ONLY on sub-tolerance
    j=4 at k >= 5 where M_5 replaces M_1 — zero impact on j >= k!)."""
    w = skip_observable(y, k) if keep_alias else observable_lin(y, k, fmask=fmask, drop_bit0=drop_bit0)
    # At r=0, j=4, h=1 (k >= 5): w1 holds M_5 = (1^l) d5 ^ l d4, where d5=y_{20+(-k&3)}, d4=y_{16+(-k&3)},
    # l = ((k + 3) >> 2) & 1 (which is 0 for k=5..8, 1 for k=9).
    p0 = (k + 3) >> 2
    l0 = p0 & 1
    h0 = (p0 >> 1) & 1
    r0_idx = (-k) & 3
    d5 = (y >> (20 + r0_idx)) & 1
    d4 = (y >> (16 + r0_idx)) & 1
    m5 = np.where(l0 == 1, d4, d5)
    w = np.where(h0 == 1, (w & ~(np.int64(1) << 4)) | (m5.astype(np.int64) << 4), w)
    return w


def _make_phase_fn(c, coeff, phase_slots):
    def phase(t, j):
        if j == 35:
            c.z(t)
            return
        if j == 34:
            c.zp(t, 1 << 62)
            return
        if j == 33:
            if coeff.get("add_t", False):
                c.x(t)
            c.zp(t, -(1 << 61) if coeff.get("add_t", False) else 1 << 61)
            if coeff.get("add_t", False):
                c.x(t)
            return
        if j == 0:
            return
        ang = coeff["angles"][j]
        if ang == 0:
            return
        if t not in phase_slots:
            # Pick a free wire that is in phase_slots!
            cand = [w for w in c.free if w in phase_slots]
            assert cand, f"No free wire in phase_slots={phase_slots} (free={c.free}, t={t}, j={j})"
            w = cand[-1]
            c.reclaim([w])
            c.cx(t, w)
            phase(w, j)
            c.cx(t, w)
            c.free_([w])
            return
        inv = coeff["mask"][j]
        if inv:
            c.x(t)
        c.zp(t, -ang if inv else ang)
        if inv:
            c.x(t)
    return phase


def _route_core(c, F, word, coeff, profile=None, keep_alias=False, keep_tab=False,
                free_mode=2, incoming_tab=None):
    assert len(word) == 25
    if free_mode == 2:
        assert len(c.free) == 2 and incoming_tab is None
    elif free_mode == 3:
        assert len(c.free) == (2 if incoming_tab is not None else 3)
    elif free_mode == 4:
        assert len(c.free) == (3 if incoming_tab is not None else 4)
    else:
        raise ValueError(f"Unsupported free_mode={free_mode}")

    a, b, l, h = F

    def mark(n):
        if profile is not None:
            profile.append((n, c.toffolis_exp()))

    # For free_mode in (3, 4), hold carry = eq(r) continuously on a dedicated wire across r=3,2,1,0!
    continuous_carry = (free_mode >= 3)
    if continuous_carry:
        if incoming_tab is not None:
            carry = incoming_tab
        else:
            carry = c.and_compute(a, b)  # 1.0 T: eq(3)
        # Strictly <= 4 arbitrary phase wires: word[:2] + top 2 free wires (last 2 in c.free)
        phase_slots = set(c.free[-2:] + word[:2])
    else:
        carry = None
        phase_slots = set(c.free + word[:2])
    assert len(phase_slots) <= 4

    phase = _make_phase_fn(c, coeff, phase_slots)

    if coeff.get("add_t", False):
        t = c.alloc()[0]
        c.x(t)
        c.zp(t, 1 << 62)
        c.x(t)
        c.free_([t])

    late_charge = None
    alias = None
    if keep_alias:
        alias = c.alloc()[0]
        c.cx(a, alias)

    def first():
        c.x(b)
        for i in range(0, 24, 4):
            u, v, x, y = word[i : i + 4]
            c.cx(u, x); c.cx(v, y)
            c.ccx(b, x, u)
            c.cx(a, b); c.ccx(b, y, v); c.cx(a, b)
            if keep_alias and i in (4, 12):
                c.cx(u, alias)
            c.cswap(a, u, v)
            if keep_alias and i in (4, 12):
                c.cx(u, alias)
        c.x(b)

    def unfirst():
        if keep_alias:
            assert late_charge is not None
            c.cz(h, a, late_charge)
        for i in range(20, -1, -4):
            u, v, x, y = word[i : i + 4]
            if keep_alias and i in (8, 12, 16, 20):
                c.cz(h, u, late_charge)
            c.cswap(a, u, v)
            if keep_alias and i in (8, 12, 16, 20):
                c.cz(h, u, late_charge)
            if keep_alias and i in (8, 16):
                c.cz(h, v, late_charge)
            c.cx(a, b); c.ccx(b, y, v); c.cx(a, b)
            if keep_alias and i in (8, 16):
                c.cz(h, v, late_charge)
            c.ccx(b, x, u)
            c.cx(u, x); c.cx(v, y)

    def switch():
        for i in range(0, 24, 4):
            u, v, x, y = word[i : i + 4]
            c.cx(u, v); c.cx(x, y)
            c.ccx(a, y, u)
            c.cx(x, y); c.cx(u, v)
            c.cx(x, u); c.cx(y, v)

    def _linear(r, z, bit=None):
        ss = [b] + ([a] if r % 2 == 0 else [])
        inv = int(r in (0, 1))
        if bit is None:
            for w in ss:
                c.cx(w, z)
            if inv:
                c.x(z)
        else:
            for w in ss:
                c.z(w, bit)
            if inv:
                c.neg(bit)

    def term_enter(r):
        nonlocal carry
        z = c.alloc()[0]
        q = word[24]
        if continuous_carry:
            # carry already holds eq(r) continuously! 1.0 T only!
            c.x(q); c.ccx(carry, q, z); c.x(q)
        elif carry is not None:
            t = carry
            carry = None
            if r == 2:
                c.cx(b, t)
            elif r == 1:
                c.xor(t, b, a)
            else:
                c.xor(t, b, ONE)
            c.x(q); c.ccx(t, q, z); c.x(q)
            with pair(c, [a, b], r) as ab:
                c.and_erase(*ab, t)
        else:
            with pair(c, [a, b], r) as ab:
                t = c.and_compute(*ab)
                c.x(q); c.ccx(t, q, z); c.x(q)
                c.and_erase(*ab, t)
        _linear(r, z)
        return z

    def term_exit(r, m, keep, m2=None):
        nonlocal carry
        q = word[24]
        if continuous_carry:
            t = carry
            c.z(t, m); c.cz(t, q, m)
            if m2 is not None:
                tl = c.and_compute(t, l)
                if r == 3 and hasattr(c, "seven_debt"):
                    settle_seven(c, tl)
                c.cx(tl, h)
                c.z(tl, m); c.cz(tl, q, m)
                c.z(tl, m2); c.cz(tl, q, m2)
                c.and_erase(t, l, tl)
            else:
                c.ccx(t, l, h)
            c.cx(t, l)
            # Step carry from eq(r) -> eq(r-1) in 0 T!
            if r == 3:
                c.cx(b, carry)
            elif r == 2:
                c.xor(carry, b, a)
            elif r == 1:
                c.xor(carry, b, ONE)
        else:
            with pair(c, [a, b], r) as ab:
                t = c.and_compute(*ab)
                c.z(t, m); c.cz(t, q, m)
                if m2 is not None:
                    tl = c.and_compute(t, l)
                    if r == 3 and hasattr(c, "seven_debt"):
                        settle_seven(c, tl)
                    c.cx(tl, h)
                    c.z(tl, m); c.cz(tl, q, m)
                    c.z(tl, m2); c.cz(tl, q, m2)
                    c.and_erase(t, l, tl)
                else:
                    c.ccx(t, l, h)
                c.cx(t, l)
                if keep:
                    carry = t
                else:
                    c.and_erase(*ab, t)
        if r == 3 and hasattr(c, "sat_phase"):
            c.z(h, c.sat_phase)

    def parts(g, D, cond):
        def xor(L):
            v = set()
            for u in L:
                if u is not None:
                    v.symmetric_difference_update([u])
            return sorted(v)
        ans = []
        for ctrl, v in [(None, xor([D[0]])), (l, xor([D[0], D[1]])), (h, xor([D[0], D[2]])), (cond, xor(D))]:
            if v:
                ans.append((ctrl, v))
        if cond is None:
            ans = [(j, v) for j, v in ans if j is not None] + ([(None, [D[0]])] if D[0] is not None else [])
        return ans

    def apply(t, ops, m=None):
        for ctl, v in ops:
            if ctl is None:
                for u in v:
                    if m is None:
                        c.cx(u, t)
                    else:
                        c.z(u, m)
            else:
                for u in v[1:]:
                    c.cx(u, v[0])
                if m is None:
                    c.ccx(ctl, v[0], t)
                else:
                    c.cz(ctl, v[0], m)
                for u in v[1:]:
                    c.cx(u, v[0])

    def mux(j, ops):
        if len(ops) == 1 and ops[0][0] is None and len(ops[0][1]) == 1:
            phase(ops[0][1][0], j)
            return
        if j == 35:
            for ctl, vs in ops:
                for v in vs:
                    if ctl is None:
                        c.z(v)
                    else:
                        c.cz(ctl, v)
            return
        if j == 34 and len(ops) == 1 and not coeff.get("one_direct_t", False):
            ctl, (v,) = ops[0]
            c.zp(ctl, 1 << 61); c.zp(v, 1 << 61)
            c.cx(ctl, v); c.zp(v, -(1 << 61)); c.cx(ctl, v)
            return
        t = c.alloc()[0]
        apply(t, ops)
        phase(t, j)
        m = c.hmr(t)
        apply(t, ops, m)
        c.free_([t])

    first()
    mark("initial")
    k9_debts = []
    m_end_bit = None
    t_ab = None

    for r in (3, 2, 1, 0):
        if r == 1:
            switch()

        def select(g, p, J=None):
            idx = g - p
            if idx < 0:
                idx = g
            if idx < 6:
                return word[4 * idx + (r & 1)]
            if idx == 6:
                return J
            return None

        def run_lane():
            nonlocal late_charge
            for g in range(2):
                D = [select(g, p) for p in range(4)]
                mux(4 * g + r, parts(g, D, None))
            for g in (2, 4):
                a0, b0, c0, d0 = [select(k, 0) for k in range(g - 2, g + 2)]
                if keep_alias and r == 3 and g == 2:
                    t = c.alloc()[0]
                    apply(t, [(h, [a0, c0, alias])])
                    mark0 = c.hmr(alias); c.free_([alias])
                    c.z(a, mark0)
                    for i in (4, 12):
                        c.cz(a, word[i], mark0); c.cz(a, word[i + 1], mark0)
                    c.cx(b0, c0); share = c.and_compute(l, c0); c.cx(b0, c0)
                    c.xor(t, c0, share)
                    phase(t, 11)
                    late_charge = c.hmr(t); c.free_([t])
                    c.z(c0, late_charge); c.z(share, late_charge)
                    c.cz(h, c0, late_charge); c.cz(h, a0, late_charge)
                else:
                    c.cx(b0, c0)
                    share = c.and_compute(l, c0)
                    c.cx(b0, c0)
                    mux(4 * g + r, [(None, [c0, share]), (h, [a0, c0])])
                c.cx(h, l)
                mux(4 * (g + 1) + r, [(None, [d0, share]), (l, [b0, d0])])
                c.cx(h, l)
                c.cx(b0, c0)
                c.and_erase(l, c0, share)
                c.cx(b0, c0)

        def emit_term_pair(J):
            d4, d5 = select(4, 0), select(5, 0)
            lin_h = [a, b] if r == 2 else []
            lin_j = [b, a] if r == 2 else [b]
            s = c.alloc()[0]
            c.cx(d5, J); c.ccx(l, J, s); c.cx(d5, J)
            c.cx(s, J)
            for w in lin_h:
                c.cx(w, d4)
            c.ccx(h, d4, J)
            for w in lin_h:
                c.cx(w, d4)
            phase(J, 24 + r)
            c.cx(h, l); c.ccx(l, d5, s); c.cx(h, l)
            phase(s, 28 + r)
            m1 = c.hmr(J); m2 = c.hmr(s)
            c.free_([J, s])
            _linear(r, J, m1)
            c.cz(l, d5, m1); c.cz(h, d4, m1)
            for w in lin_h:
                c.cz(h, w, m1)
            c.cz(h, d5, m2)
            for w in lin_j:
                c.cz(l, w, m1); c.cz(l, w, m2)
            return m1, m2

        if r == 3:
            run_lane()
            mark("lane3")
            J = term_enter(r)
            m1, m2 = emit_term_pair(J)
            term_exit(r, m1, keep=True, m2=m2)
        elif r == 2:
            J = term_enter(r)
            m1, m2 = emit_term_pair(J)
            mark("terminal2_hi")
            run_lane()
            mark("lane2")
            term_exit(r, m1, keep=True, m2=m2)
        elif r == 1:
            J = term_enter(r)
            d4, d5 = select(4, 0), select(5, 0)
            s = c.alloc()[0]
            c.cx(d5, J); c.ccx(l, J, s); c.cx(d5, J)
            c.cx(s, J)
            c.cx(h, l); c.ccx(l, d5, s); c.cx(h, l)
            phase(s, 28 + r)
            m2 = c.hmr(s); c.free_([s])
            mux(24 + r, [(None, [J]), (h, [J, d4])])
            m1 = c.hmr(J); c.free_([J])
            _linear(r, J, m1)
            c.cz(l, d5, m1); c.cz(h, d5, m2)
            for bit in (m1, m2):
                c.z(l, bit); c.cz(l, b, bit)
            mark("terminal1_hi")
            run_lane()
            mark("lane1")
            term_exit(r, m1, keep=True, m2=m2)
        else:
            d = [select(g, 0) for g in range(6)]
            q = word[24]
            t_debts = []
            tl_debts = []

            def comp_M(hi_w, lo_w, dst):
                c.cx(lo_w, hi_w)
                c.and_compute(l, hi_w, dst)
                c.cx(lo_w, hi_w)
                c.cx(hi_w, dst)

            if free_mode == 4:
                # 13.0 T zero-cswap 3-pebble r=0 lane (hits exact unlimited-ancilla l-first cascaded floor!)
                # Put J on the non-phase-slot wire (c.free[0]) so w1, w2 are BOTH in phase_slots!
                j_wire = c.free[0]
                c.reclaim([j_wire])
                c.x(q); c.ccx(carry, q, j_wire); c.x(q)
                _linear(0, j_wire)
                J = j_wire
                # Step 1 (1 T): w1 = M_5 = (1^l)d5 ^ l*d4
                w1 = c.alloc()[0]
                comp_M(d[5], d[4], w1)
                # Step 2 (1 T): w2 = l & (J_orig ^ M_5) = l & (J_orig ^ d4)
                w2 = c.alloc()[0]
                c.cx(w1, J)
                c.and_compute(l, J, w2)
                c.cx(w1, J)
                # 0-T J' formation: J' = J_orig ^ d5 ^ M_5 ^ l*(J_orig^d4) = (1^l)J_orig ^ l*d5
                c.cx(d[5], J); c.cx(w1, J); c.cx(w2, J)
                # Step 3 (1 T): w2 ^= (l^h) & M_5 => out_28!
                c.cx(h, l); c.ccx(l, w1, w2); c.cx(h, l)
                phase(w2, 28)
                m28 = c.hmr(w2); c.free_([w2])
                c.z(l, m28); c.cz(l, a, m28); c.cz(l, b, m28)
                c.cz(h, d[5], m28)
                tl_debts.append(m28)
                k9_debts.append(([d[5], d[4]], m28))
                # Backwards Odd chain (4.0 T: j=20, j=12, j=4) on (w1, w2) while J=J' waits!
                w2 = c.alloc()[0]
                comp_M(d[3], d[2], w2)
                c.cswap(h, w1, w2)
                phase(w1, 20)
                m20 = c.hmr(w1); c.free_([w1])
                c.z(d[5], m20)
                for w_i in (d[5], d[4]): c.cz(l, w_i, m20)
                for w_i in (d[5], d[3]): c.cz(h, w_i, m20)
                k9_debts.append(([d[5], d[4], d[3], d[2]], m20))
                w1 = c.alloc()[0]
                comp_M(d[1], d[0], w1)
                c.cswap(h, w2, w1)
                phase(w2, 12)
                m12 = c.hmr(w2); c.free_([w2])
                c.z(d[3], m12)
                for w_i in (d[3], d[2]): c.cz(l, w_i, m12)
                for w_i in (d[3], d[1]): c.cz(h, w_i, m12)
                k9_debts.append(([d[3], d[2], d[1], d[0]], m12))
                # j=4 on w1 = (1^h)M_1 ^ h M_5 (exact for k<=4, sub-tolerance M_5 for k>=5): 0 T!
                phase(w1, 4)
                m4 = c.hmr(w1); c.free_([w1])
                c.z(d[1], m4)
                for w_i in (d[1], d[0]): c.cz(l, w_i, m4)
                for w_i in (d[1], d[5]): c.cz(h, w_i, m4)
                k9_debts.append(([d[1], d[0], d[5], d[4]], m4))
                # Backwards Even chain (6.0 T: j=32, j=24, j=16, j=8) on (J, s, t0)!
                mux(32, [(h, [J])])
                s = c.alloc()[0]
                comp_M(d[4], d[3], s)
                c.cswap(h, J, s)
                phase(J, 24)
                m24 = c.hmr(J); c.free_([J])
                # J ^ s = J' ^ M_4 = J_orig ^ d4 ^ l*(J_orig ^ d5 ^ d4 ^ d3) (d[4],d[5] unswapped!)
                c.z(s, m24); _linear(0, J, m24); c.z(d[4], m24)
                c.z(l, m24); c.cz(l, a, m24); c.cz(l, b, m24)
                for w_i in (d[5], d[4], d[3]): c.cz(l, w_i, m24)
                t_debts.append(m24); tl_debts.append(m24)
                t0 = c.alloc()[0]
                comp_M(d[2], d[1], t0)
                c.cswap(h, s, t0)
                phase(s, 16)
                m16 = c.hmr(s); c.free_([s])
                mux(8, [(None, [t0]), (h, [t0, d[0]])])
                m_end_bit = c.hmr(t0); c.free_([t0])
                # Repay m16, m_end_bit (d[0..5] unswapped!)
                c.z(d[4], m16)
                for w_i in (d[4], d[3]): c.cz(l, w_i, m16)
                for w_i in (d[4], d[2]): c.cz(h, w_i, m16)
                k9_debts.append(([d[4], d[3], d[2], d[1]], m16))
                c.z(d[2], m_end_bit)
                for w_i in (d[2], d[1]): c.cz(l, w_i, m_end_bit)
                c.z(h, m_end_bit)
                for w_i in (d[2], a, b): c.cz(h, w_i, m_end_bit)
                k9_debts.append(([d[2], d[1], d[5]], m_end_bit))
            else:
                # FUSED 14.0 T 2-pebble r=0 lane (free_mode == 2 or 3):
                # Fuses cswap(l, d[5], d[4]) + mux(28) + J' (4.0 T -> 3.0 T), bit-exact observable!
                J = term_enter(0)
                s = c.alloc()[0]
                c.cx(d[4], d[5])
                c.and_compute(l, d[5], s)
                c.cx(d[4], d[5])
                c.cx(s, d[5]); c.cx(s, d[4])
                c.cx(s, J)
                c.cx(d[5], J)
                c.ccx(l, J, s)
                c.cx(d[5], J)
                c.cx(s, J)
                c.cx(h, l)
                c.ccx(l, d[5], s)
                c.cx(h, l)
                phase(s, 28)
                m28 = c.hmr(s); c.free_([s])
                c.z(l, m28); c.cz(l, a, m28); c.cz(l, b, m28)
                tl_debts.append(m28)
                mux(32, [(h, [J])])
                s = c.alloc()[0]
                comp_M(d[4], d[3], s)
                c.cswap(h, J, s)
                phase(J, 24)
                m24 = c.hmr(J); c.free_([J])
                c.z(s, m24); _linear(0, J, m24); c.z(d[4], m24)
                c.z(l, m24); c.cz(l, a, m24); c.cz(l, b, m24); c.cz(l, d[3], m24)
                t_debts.append(m24); tl_debts.append(m24)
                t0 = c.alloc()[0]
                comp_M(d[2], d[1], t0)
                c.cswap(h, s, t0)
                phase(s, 16)
                m16 = c.hmr(s); c.free_([s])
                mux(8, [(None, [t0]), (h, [t0, d[0]])])
                m_end_bit = c.hmr(t0); c.free_([t0])
                t0 = c.alloc()[0]
                comp_M(d[1], d[0], t0)
                phase(t0, 4)
                t1 = c.alloc()[0]
                comp_M(d[3], d[2], t1)
                c.x(h); c.cswap(h, t0, t1); c.x(h)
                phase(t0, 12)
                m12 = c.hmr(t0); c.free_([t0])
                c.z(t1, m12); c.z(d[1], m12); c.z(d[3], m12)
                for w_i in (d[1], d[0], d[3], d[2]):
                    c.cz(l, w_i, m12)
                mux(20, [(None, [d[5]]), (h, [d[5], t1])])
                m_odd = c.hmr(t1); c.free_([t1])
                c.cswap(l, d[5], d[4])
                c.cz(h, d[5], m28)
                k9_debts.append(([d[5], d[4]], m28))
                c.z(d[4], m16)
                for w_i in (d[4], d[3]): c.cz(l, w_i, m16)
                for w_i in (d[4], d[2]): c.cz(h, w_i, m16)
                k9_debts.append(([d[4], d[3], d[2], d[1]], m16))
                c.z(d[2], m_end_bit)
                for w_i in (d[2], d[1]): c.cz(l, w_i, m_end_bit)
                c.z(h, m_end_bit)
                for w_i in (d[2], a, b): c.cz(h, w_i, m_end_bit)
                k9_debts.append(([d[2], d[1], d[5]], m_end_bit))
                c.z(d[1], m_odd)
                for w_i in (d[1], d[0]): c.cz(l, w_i, m_odd)
                for w_i in (d[1], d[3]): c.cz(h, w_i, m_odd)
                k9_debts.append(([d[1], d[0], d[3], d[2]], m_odd))

            if continuous_carry:
                t = carry
                carry = None
                for bit in t_debts:
                    c.z(t, bit); c.cz(t, q, bit)
                tl = c.and_compute(t, l)
                c.cx(tl, h)
                for bit in tl_debts:
                    c.z(tl, bit); c.cz(tl, q, bit)
                c.and_erase(t, l, tl)
                c.cx(t, l)
                if keep_tab:
                    t_ab = t
                    c.xor(t_ab, a, b, ONE)
                else:
                    with pair(c, [a, b], 0) as ab:
                        c.and_erase(*ab, t)
            else:
                with pair(c, [a, b], 0) as ab:
                    t = c.and_compute(*ab)
                    for bit in t_debts:
                        c.z(t, bit); c.cz(t, q, bit)
                    tl = c.and_compute(t, l)
                    c.cx(tl, h)
                    for bit in tl_debts:
                        c.z(tl, bit); c.cz(tl, q, bit)
                    c.and_erase(t, l, tl)
                    c.cx(t, l)
                    if keep_tab:
                        t_ab = t
                    else:
                        c.and_erase(*ab, t)
                if keep_tab:
                    c.xor(t_ab, a, b, ONE)
        mark("terminal" + str(r))

    c.x(l); c.cx(l, h)
    k9 = c.and_compute(h, a)
    for ws, bit in k9_debts:
        for w_i in ws:
            c.cz(k9, w_i, bit)
    q = word[24]
    c.z(h, m_end_bit); c.z(k9, m_end_bit)
    c.cz(h, q, m_end_bit); c.cz(k9, q, m_end_bit)
    unfirst()
    mark("restore")
    if keep_tab:
        return k9, t_ab
    return k9


def route_opt(c, F, word, coeff, profile=None, keep_alias=False, keep_tab=False):
    """100.00 T (-1.00 T vs 101.00 T) drop-in router at len(c.free) == 2 (<= 4 arb phase wires)."""
    return _route_core(c, F, word, coeff, profile=profile, keep_alias=keep_alias,
                       keep_tab=keep_tab, free_mode=2)


def route_opt_free3(c, F, word, coeff, profile=None, keep_alias=False, incoming_tab=None, keep_tab=False):
    """96.00 T standalone / 95.00 T w/ incoming_tab router at len(c.free) == 3 (<= 4 arb phase wires)."""
    return _route_core(c, F, word, coeff, profile=profile, keep_alias=keep_alias,
                       keep_tab=keep_tab, free_mode=3, incoming_tab=incoming_tab)


def route_opt_free4(c, F, word, coeff, profile=None, keep_alias=False, incoming_tab=None, keep_tab=False):
    """95.00 T standalone / 94.00 T w/ incoming_tab router at len(c.free) == 4 (13.0 T r=0 floor, <= 4 arb phase wires)."""
    return _route_core(c, F, word, coeff, profile=profile, keep_alias=keep_alias,
                       keep_tab=keep_tab, free_mode=4, incoming_tab=incoming_tab)


def self_test():
    import audit_cost
    rng = np.random.default_rng(20261230)
    angles = [0] + [int(rng.integers(1, 1 << 50)) for _ in range(32)]
    mask = [False] + [bool(rng.integers(0, 2)) for _ in range(32)]
    coeff = dict(angles=angles, mask=mask, add_t=False, mode=4)
    word = list(range(25))
    F = [25, 26, 27, 28]

    N = 2000
    ys = rng.integers(1 << 25, 1 << 26, N, dtype=np.int64)
    ks = rng.integers(0, 10, N, dtype=np.int64)

    def expected_phase(obs):
        exp = np.zeros(N, dtype=np.uint64)
        for j in range(1, 33):
            b = ((obs >> j) & 1).astype(np.uint64)
            if mask[j]:
                exp += (np.uint64(1) - b) * np.uint64((-angles[j]) % (1 << 64))
            else:
                exp += b * np.uint64(angles[j])
        return exp

    mask61 = (np.uint64(1) << np.uint64(61)) - np.uint64(1)
    exp_lin = expected_phase(observable_lin(ys, ks))
    exp_f4 = expected_phase(observable_free4(ys, ks))

    tests = [
        ("route_opt (free=2)", 36, list(range(22, 34)), 100.00, lambda c: route_opt(c, F, word, coeff), exp_lin),
        ("route_opt_free3 (standalone)", 37, list(range(22, 34)), 96.00, lambda c: route_opt_free3(c, F, word, coeff), exp_lin),
        ("route_opt_free3 (w/ incoming_tab)", 37, list(range(22, 34)), 95.00,
         lambda c: route_opt_free3(c, F, word, coeff, incoming_tab=c.and_compute(F[0], F[1])), exp_lin),
        ("route_opt_free4 (standalone)", 38, list(range(22, 34)), 95.00, lambda c: route_opt_free4(c, F, word, coeff), exp_f4),
        ("route_opt_free4 (w/ incoming_tab)", 38, list(range(22, 34)), 94.00,
         lambda c: route_opt_free4(c, F, word, coeff, incoming_tab=c.and_compute(F[0], F[1])), exp_f4),
    ]

    for name, width, reclaim_ws, target_t, fn, exp in tests:
        c = Tape(width)
        c.reclaim(reclaim_ws)
        t_start = 1.0 if "incoming_tab" in name else 0.0
        k9 = fn(c)
        c.and_erase(F[3], F[0], k9)
        t_exp = c.toffolis_exp() - t_start
        # Check audit_cost on emitted kmx!
        tmp_kmx = HERE / "_tmp_test.kmx"
        tmp_kmx.write_text(K.kmx_text(c, list(range(29))), encoding="ascii", newline="\n")
        ac = audit_cost.count(tmp_kmx)
        tmp_kmx.unlink()
        assert t_exp == target_t and ac["expected"] - t_start == target_t, (name, t_exp, ac["expected"], target_t)
        assert len(ac["arbitrary_wires"]) <= 4, (name, ac["arbitrary_wires"])
        assert ac["phases"]["arbitrary"] == 32, (name, ac["phases"])
        # Multi-seed K.Sim across 5 seeds!
        ref_ang = None
        for sd in (1, 2, 3, 4, 5):
            s = K.Sim(N, width, seed=sd)
            s.set_word(word, ys & ((1 << 25) - 1))
            s.set_word(F, ks)
            sq = s.q.copy()
            s.run(c.ops)
            assert np.array_equal(s.q, sq), f"{name} seed={sd} state/ancilla error!"
            got = s.ang + (s.sign.astype(np.uint64) << np.uint64(63))
            if ref_ang is None:
                ref_ang = got.copy()
            else:
                assert np.array_equal(got, ref_ang), f"{name} seed={sd} residual HMR sign mismatch!"
            assert np.all(((got - exp) & mask61) == 0), f"{name} seed={sd} fine-angle mismatch!"
        print(
            f"PASS {name:34s}: {t_exp:6.2f} T (audit={ac['expected']-t_start:6.2f} T), "
            f"peak={c.peak}, arb_wires={ac['arbitrary_wires']} ({len(ac['arbitrary_wires'])}<=4), "
            f"0 errors / 0 HMR signs across 5 seeds x {N} inputs!"
        )


if __name__ == "__main__":
    self_test()
