# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC inverse square root research release.
# Adapted for m=6, ordinary phase-11 routing and zero global bias, 29 December 2026.
# Extended in architecture/o35_end/ (30 December 2026): carry t_ab = a_post & b_post out of
# term_exit(0) across unfirst() into close() to save 0.50 T in guarded class uncomputation.
"""Four residues of k, streamed in pairs with the original parity lines retained."""
from core import *
from lanes import pair, step


def route(c, F, word, coeff, profile=None, keep_tab=False):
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
            if coeff["add_t"]:
                c.x(t)
            c.zp(t, -(1 << 61) if coeff["add_t"] else 1 << 61)
            if coeff["add_t"]:
                c.x(t)
            return
        if j == 0:
            return  # already emitted before recode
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

    if coeff["add_t"]:
        t = c.alloc()[0]
        c.x(t)
        c.zp(t, 1 << 62)
        c.x(t)
        c.free_([t])

    def first():
        c.x(b)
        for i in range(0, 24, 4):
            u, v, x, y = word[i : i + 4]
            c.cx(u, x)
            c.cx(v, y)
            c.ccx(b, x, u)
            c.cx(a, b)
            c.ccx(b, y, v)
            c.cx(a, b)
            c.cswap(a, u, v)
        c.x(b)

    def unfirst():
        for i in range(20, -1, -4):
            u, v, x, y = word[i : i + 4]
            c.cswap(a, u, v)
            c.cx(a, b)
            c.ccx(b, y, v)
            c.cx(a, b)
            c.ccx(b, x, u)
            c.cx(u, x)
            c.cx(v, y)

    def switch():
        for i in range(0, 24, 4):
            u, v, x, y = word[i : i + 4]
            c.cx(u, v)
            c.cx(x, y)
            c.ccx(a, y, u)
            c.cx(x, y)
            c.cx(u, v)
            c.cx(x, u)
            c.cx(y, v)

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
            c.x(q)
            c.ccx(t, q, z)
            c.x(q)
            with pair(c, [a, b], r) as ab:
                c.and_erase(*ab, t)
        else:
            with pair(c, [a, b], r) as ab:
                t = c.and_compute(*ab)
                c.x(q)
                c.ccx(t, q, z)
                c.x(q)
                c.and_erase(*ab, t)
        _linear(r, z)
        return z

    def term_exit(r, m, keep, m2=None):
        nonlocal carry
        q = word[24]
        with pair(c, [a, b], r) as ab:
            t = c.and_compute(*ab)
            c.z(t, m)
            c.cz(t, q, m)
            if m2 is not None:
                tl = c.and_compute(t, l)
                if r == 3 and hasattr(c, "seven_debt"):
                    settle_seven(c, tl)
                c.cx(tl, h)
                c.z(tl, m)
                c.cz(tl, q, m)
                c.z(tl, m2)
                c.cz(tl, q, m2)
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
            ans = [(j, v) for j, v in ans if j is not None] + (
                [(None, [D[0]])] if D[0] is not None else []
            )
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
            c.zp(ctl, 1 << 61)
            c.zp(v, 1 << 61)
            c.cx(ctl, v)
            c.zp(v, -(1 << 61))
            c.cx(ctl, v)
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
            c.cx(d5, J)
            c.ccx(l, J, s)
            c.cx(d5, J)
            c.cx(s, J)
            for w in lin_h:
                c.cx(w, d4)
            c.ccx(h, d4, J)
            for w in lin_h:
                c.cx(w, d4)
            phase(J, 24 + r)
            c.cx(h, l)
            c.ccx(l, d5, s)
            c.cx(h, l)
            phase(s, 28 + r)
            m1 = c.hmr(J)
            m2 = c.hmr(s)
            c.free_([J, s])
            _linear(r, J, m1)
            c.cz(l, d5, m1)
            c.cz(h, d4, m1)
            for w in lin_h:
                c.cz(h, w, m1)
            c.cz(h, d5, m2)
            for w in lin_j:
                c.cz(l, w, m1)
                c.cz(l, w, m2)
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
            c.cx(d5, J)
            c.ccx(l, J, s)
            c.cx(d5, J)
            c.cx(s, J)
            c.cx(h, l)
            c.ccx(l, d5, s)
            c.cx(h, l)
            phase(s, 28 + r)
            m2 = c.hmr(s)
            c.free_([s])
            mux(24 + r, [(None, [J]), (h, [J, d4])])
            m1 = c.hmr(J)
            c.free_([J])
            _linear(r, J, m1)
            c.cz(l, d5, m1)
            c.cz(h, d5, m2)
            for bit in (m1, m2):
                c.z(l, bit)
                c.cz(l, b, bit)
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
            c.cx(d[4], J)
            c.ccx(l, J, s)
            c.cx(d[4], J)
            c.cx(s, J)
            m_s = c.hmr(s)
            c.free_([s])
            c.z(l, m_s)
            c.cz(l, a, m_s)
            c.cz(l, b, m_s)
            c.cz(l, d[4], m_s)
            tl_debts.append(m_s)
            mux(32, [(h, [J])])
            s = c.alloc()[0]
            comp_M(d[4], d[3], s)
            c.cswap(h, J, s)
            phase(J, 24)
            m24 = c.hmr(J)
            c.free_([J])
            c.z(s, m24)
            _linear(0, J, m24)
            c.z(d[4], m24)
            c.z(l, m24)
            c.cz(l, a, m24)
            c.cz(l, b, m24)
            c.cz(l, d[3], m24)
            t_debts.append(m24)
            tl_debts.append(m24)
            t0 = c.alloc()[0]
            comp_M(d[2], d[1], t0)
            c.cswap(h, s, t0)
            phase(s, 16)
            m16 = c.hmr(s)
            c.free_([s])
            mux(8, [(None, [t0]), (h, [t0, d[0]])])
            m_end_bit = c.hmr(t0)
            c.free_([t0])
            t0 = c.alloc()[0]
            comp_M(d[1], d[0], t0)
            phase(t0, 4)
            t1 = c.alloc()[0]
            comp_M(d[3], d[2], t1)
            c.x(h)
            c.cswap(h, t0, t1)
            c.x(h)
            phase(t0, 12)
            m12 = c.hmr(t0)
            c.free_([t0])
            c.z(t1, m12)
            c.z(d[1], m12)
            c.z(d[3], m12)
            for w_i in (d[1], d[0], d[3], d[2]):
                c.cz(l, w_i, m12)
            mux(20, [(None, [d[5]]), (h, [d[5], t1])])
            m_odd = c.hmr(t1)
            c.free_([t1])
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
                    c.z(t, bit)
                    c.cz(t, q, bit)
                tl = c.and_compute(t, l)
                c.cx(tl, h)
                for bit in tl_debts:
                    c.z(tl, bit)
                    c.cz(tl, q, bit)
                c.and_erase(t, l, tl)
                c.cx(t, l)
                if keep_tab:
                    t_ab = t
                else:
                    c.and_erase(*ab, t)
            if keep_tab:
                # t_ab holds ~a & ~b = 1 ^ a ^ b ^ (a & b); convert to a_post & b_post in 0 T.
                c.xor(t_ab, a, b, ONE)
        mark("terminal" + str(r))

    c.x(l)
    c.cx(l, h)
    k9 = c.and_compute(h, a)
    for ws, bit in k9_debts:
        for w_i in ws:
            c.cz(k9, w_i, bit)
    q = word[24]
    c.z(h, m_end_bit)
    c.z(k9, m_end_bit)
    c.cz(h, q, m_end_bit)
    c.cz(k9, q, m_end_bit)
    unfirst()
    mark("restore")
    if keep_tab:
        return k9, t_ab
    return k9


def settle_seven(c, t):
    """Repay the first cofactor on the k=7 branch only.
    At k=7 the first permutation is (u,v,x,y) -> (y,u,x+u,y+v).
    Pull both factors back through that permutation and use a guarded CCZ.
    """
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
