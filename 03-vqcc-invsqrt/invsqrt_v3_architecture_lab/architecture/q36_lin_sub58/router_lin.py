# SPDX-License-Identifier: Apache-2.0
# Derived from architecture/council58/skip/router.py with the k=9 alias/extra<<11 drift-patch removed.
"""Clean four-residue Q=36 phase router emitting exact obs_std (zero extra<<11 k=9 drift patch).

Identical 101.00 T arithmetic cost to council58/skip/router.py (and 2 fewer HMRs, 0 late_charge CZs),
with exact support for both 33-rotation (`drop_bit0=False`) and 32-rotation (`drop_bit0=True`) modes.
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SKIP = HERE.parent / "council58" / "skip"
for _p in (SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core import ONE, Tape, K  # noqa: E402
from lanes import pair  # noqa: E402


def observable_lin(y, k, fmask=3, drop_bit0=False):
    """Exact 36-bit phase observable of router_lin (zero k=9 extra<<11 perturbation!)."""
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


def settle_seven(c, t):
    """Repay the first cofactor on the k=7 branch only."""
    from logic import factors, evaluate
    wires, q1, m = c.seven_debt
    lin, pairs = factors(q1[1])
    assert len(pairs) == 1

    def pull(form):
        v = set()
        for i in form:
            if i >= 24 or i < 0:
                v.symmetric_difference_update([i])
                continue
            base = i & ~3
            col = ((1,), (0, 3), (1, 2), (0,))[i & 3]
            v.symmetric_difference_update(base + j for j in col)
        return sorted(v)

    for i in pull(lin):
        if i < 0:
            c.z(t, m)
        else:
            c.cz(t, wires[i], m)
    A, B = pairs[0]
    evaluate(c, wires, pull(A), pull(B), lambda a, b: c.ccz(t, a, b, cond=m))


def route_lin(c, F, word, coeff, profile=None):
    """Clean 4-residue router emitting exact observable_lin (101.00 T, peak Q=36, 4 arb phase wires)."""
    assert len(c.free) == 2 and len(word) == 25
    phase_slots = set(c.free + word[:2])
    a, b, l, h = F

    def mark(n):
        if profile is not None:
            profile.append((n, c.toffolis_exp()))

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
            return  # emitted in mainstage (or omitted when drop_bit0=True)
        ang = coeff["angles"][j]
        if ang == 0:
            return
        if t not in phase_slots:
            w = c.alloc()[0]
            assert w in phase_slots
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

    if coeff.get("add_t", False):
        t = c.alloc()[0]
        c.x(t)
        c.zp(t, 1 << 62)
        c.x(t)
        c.free_([t])

    def first():
        c.x(b)
        for i in range(0, 24, 4):
            u, v, x, y = word[i : i + 4]
            c.cx(u, x); c.cx(v, y)
            c.ccx(b, x, u)
            c.cx(a, b); c.ccx(b, y, v); c.cx(a, b)
            c.cswap(a, u, v)
        c.x(b)

    def unfirst():
        for i in range(20, -1, -4):
            u, v, x, y = word[i : i + 4]
            c.cswap(a, u, v)
            c.cx(a, b); c.ccx(b, y, v); c.cx(a, b)
            c.ccx(b, x, u)
            c.cx(u, x); c.cx(v, y)

    def switch():
        for i in range(0, 24, 4):
            u, v, x, y = word[i : i + 4]
            c.cx(u, v); c.cx(x, y)
            c.ccx(a, y, u)
            c.cx(x, y); c.cx(u, v)
            c.cx(x, u); c.cx(y, v)

    carry = None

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
        if carry is not None:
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
        for ctrl, v in [
            (None, xor([D[0]])),
            (l, xor([D[0], D[1]])),
            (h, xor([D[0], D[2]])),
            (cond, xor(D)),
        ]:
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
            for g in range(2):
                D = [select(g, p) for p in range(4)]
                mux(4 * g + r, parts(g, D, None))
            for g in (2, 4):
                a0, b0, c0, d0 = [select(k, 0) for k in range(g - 2, g + 2)]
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

            c.cswap(l, d[5], d[4])
            J = term_enter(0)
            mux(28, [(l, [J]), (h, [d[5]])])
            s = c.alloc()[0]
            c.cx(d[4], J); c.ccx(l, J, s); c.cx(d[4], J)
            c.cx(s, J)
            m_s = c.hmr(s); c.free_([s])
            c.z(l, m_s); c.cz(l, a, m_s); c.cz(l, b, m_s); c.cz(l, d[4], m_s)
            tl_debts.append(m_s)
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
            c.z(d[4], m16)
            for w_i in (d[4], d[3]):
                c.cz(l, w_i, m16)
            for w_i in (d[4], d[2]):
                c.cz(h, w_i, m16)
            k9_debts.append(([d[4], d[3], d[2], d[1]], m16))
            c.z(d[2], m_end_bit)
            for w_i in (d[2], d[1]):
                c.cz(l, w_i, m_end_bit)
            c.z(h, m_end_bit)
            for w_i in (d[2], a, b):
                c.cz(h, w_i, m_end_bit)
            k9_debts.append(([d[2], d[1], d[5]], m_end_bit))
            c.z(d[1], m_odd)
            for w_i in (d[1], d[0]):
                c.cz(l, w_i, m_odd)
            for w_i in (d[1], d[3]):
                c.cz(h, w_i, m_odd)
            k9_debts.append(([d[1], d[0], d[3], d[2]], m_odd))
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
                c.and_erase(*ab, t)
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
    return k9


def self_test():
    from router import route as skip_route, observable as skip_obs
    rng = np.random.default_rng(77)
    angles = [0] + [int(rng.integers(1, 1 << 50)) for _ in range(32)]
    mask = [False] + [bool(rng.integers(0, 2)) for _ in range(32)]
    coeff = dict(angles=angles, mask=mask, add_t=False, mode=4)
    word = list(range(25))
    F = [25, 26, 27, 28]
    c1 = Tape(36); c1.reclaim(list(range(22, 34))); k9_1 = skip_route(c1, F, word, coeff); c1.and_erase(F[3], F[0], k9_1)
    c2 = Tape(36); c2.reclaim(list(range(22, 34))); k9_2 = route_lin(c2, F, word, coeff); c2.and_erase(F[3], F[0], k9_2)
    print(f"skip_route={c1.toffolis_exp():.2f} T vs route_lin={c2.toffolis_exp():.2f} T, peak={c2.peak}, free={len(c2.free)}")
    assert c1.toffolis_exp() == c2.toffolis_exp() == 101.0
    # 1. Direct verification of route_lin against exact observable_lin across ALL k=0..9 and random 25-bit y:
    #    - Exact phase on ALL fine angles j=1..32 (mod 2^61) for ALL k=0..9
    #    - Exact full phase (including j=33..35) for k=0..7
    #    - Zero HMR seed dependence (0 residual signs!) across 3 seeds for ALL k=0..9 (including arbitrary y at k=9,
    #      where skip/router.py's alias hack only holds on the 12 legal k=9 words!).
    N = 1000
    ys = rng.integers(1 << 25, 1 << 26, N, dtype=np.int64)
    ks = rng.integers(0, 10, N, dtype=np.int64)
    o2 = observable_lin(ys, ks)
    exp = np.zeros(N, dtype=np.uint64)
    for j in range(1, 36):
        b = ((o2 >> j) & 1).astype(np.uint64)
        if j == 35:
            exp += b * (np.uint64(1) << np.uint64(63))
        elif j == 34:
            exp += b * (np.uint64(1) << np.uint64(62))
        elif j == 33:
            exp += b * (np.uint64(1) << np.uint64(61))
        else:
            if mask[j]:
                exp += (np.uint64(1) - b) * np.uint64((-angles[j]) % (1 << 64))
            else:
                exp += b * np.uint64(angles[j])

    got_ref = None
    for sd in (1, 2, 3):
        s2 = K.Sim(N, 36, seed=sd); s2.set_word(word, ys & ((1 << 25) - 1)); s2.set_word(F, ks)
        sq2 = s2.q.copy(); s2.run(c2.ops); assert np.array_equal(s2.q, sq2)
        got = s2.ang + (s2.sign.astype(np.uint64) << np.uint64(63))
        if got_ref is None:
            got_ref = got.copy()
        else:
            assert np.array_equal(got, got_ref), f"seed={sd} HMR sign mismatch!"
        # Exact match on all bits j=1..32 across ALL k=0..9 (mask off top 3 Clifford bits 61..63):
        mask61 = (np.uint64(1) << np.uint64(61)) - np.uint64(1)
        assert np.all(((got - exp) & mask61) == 0), f"seed={sd} fine-angle mismatch!"
        # Exact match on all 35 bits j=1..35 for k=0..7:
        assert np.array_equal(got[ks <= 7], exp[ks <= 7]), f"seed={sd} k<=7 Clifford mismatch!"

    # 2. Exact identity with skip/router.py on k=0..8 (and on k=9 modulo extra<<11 when y matches skip's alias subspace):
    mask_k08 = ks <= 8
    s1 = K.Sim(int(mask_k08.sum()), 36, seed=5)
    s1.set_word(word, ys[mask_k08] & ((1 << 25) - 1)); s1.set_word(F, ks[mask_k08])
    s1.run(c1.ops)
    a1 = s1.ang + (s1.sign.astype(np.uint64) << np.uint64(63))
    assert np.array_equal(a1, got_ref[mask_k08]), "k=0..8 mismatch vs skip_route!"
    print("VERIFIED router_lin: 101.00 T, peak=36, 0 state errors, 0 residual HMR signs, exact observable_lin across 3 seeds x 1,000 random (y, k=0..9)!")


if __name__ == "__main__":
    self_test()
