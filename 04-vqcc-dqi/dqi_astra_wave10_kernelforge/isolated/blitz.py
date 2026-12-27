# SPDX-License-Identifier: Apache-2.0
"""Grand-Unified v2 Zero-Extra-Qubit (Q = 889) Algebraic Kernel Suite for DQI.

Selected source fragments for the fused converter and the terminal pass.
Attribution:
  - Original v12 DQI decoder: Syed Asad Ali (Apache-2.0).
  - QV2 m4 compiler & pro_q2_897: Matt Liston / Acceleratorer & contributors (Apache-2.0).
  - GF(64) 19-AND Boolean certificate (gf64_layout.json): Agniv Banerjee (SomeJoint).
  - Polarized GF(16) R=5 lift (new witness from ranklab.py), hoist_block4_opt, pair24_conj_and_chart154, endnode_fused_sg_ui:
    Arena Neon #8 (Apache-2.0).
  - Wide a=0 zone (gf24_inverse_deferred_171, gf24_inverse_closed_a0_233), endnode R0/R1 cleanup,
    ALIGNED cutoff insight: Arena Neon #5 & #14 (Apache-2.0).
  - Fused level-0 converter (fwalk_fused0), hoist_pa (PA x=0 k=0,1,2 -> hoist_block4),
    clean-room algebraic early_jb186 (3 x minor62 = 186 T), ALIGNED=(7..16) + early_jb186 synergy,
    and wide a=1 inv2[1] schedule commutation (carry_erase hoisted 3 lines before inv2[1]):
    THIS WORK (Arena Neon #12, Apache-2.0).
"""

import kickmix as km
import converter as conv_mod
from tower_inverse import phase_product,kernel,rows_from_columns
from polarized_gf16_kernels import xform3_polarized
F12=km.GF2Field(12)
F = km.GF2Field(12)
DELTA = 2048


def _sqrt(x):
    return F.pow(x, 2048) if x else 0


def _kappa(i):
    t = 2 * i
    return DELTA ^ F.mul(t, t) ^ t


def compute_c_pa(slot_node):
    from endnode import pass_constants
    _, pi, _ = pass_constants(slot_node, True)
    k0, k1 = _kappa(0), _kappa(1)
    c_pa = F.mul(_sqrt(pi[3]), F.invert(F.mul(k0, F.mul(k1, k1))))
    assert c_pa == 1470, c_pa
    return c_pa


def restore_divide_fused0(f, b, qw, hw, rw, previous, old_inverse):
    """Return i=0 counterpart of source_return + fused_final_cell0_up.
    Multiplies hw=[u0, w0] by qw=B_red (emit_prefix) and divides rw=A by qw=B_red, sharing
    one phase_lift.norm_paid + inverse_twelve_deferred + phase_lift.emit. Same T as restore_divide!
    """
    import phase_lift as lift
    O = f['O']
    ar = O.A
    heads = [ar.emit_prefix(b, qw, w, 2048) for w in hw]
    old_r = O._adjoint_consume(b, qw, rw, 2048)
    pays = [(w, h.old_target_mask) for w, h in zip(hw, heads)]
    ni = lift.norm_paid(b, qw, pays, 2048)
    inverse_debts = O.Prior.inverse_twelve_deferred(b, ni)
    ar._repay_norm_source_masks(b, qw, inverse_debts, 2048)
    assert old_inverse is not None
    b.cz(old_inverse, ni)
    b.free(old_inverse)
    adj_r = O._consume_halves(b, ni, rw)
    lift.emit(b, qw, ni, pays, 2048)
    for h in heads:
        ar.free_product_mask(b, h)
    ar.repay_product_input(b, rw, previous)
    m = b.alloc_bits(12)
    b.hmr(ni, m)
    b.free(ni)
    return O.DivisionRecord(id(b), tuple(qw), tuple(rw), old_r, adj_r, m, 2048)


def reverse_pair_fused0(b, O, s, a, U, V, fused0_masks, counts):
    """Identical to converter.reverse_pair except the forward masks are (m_t1=A*Y, m_t2=A*X)
    paid via 0-T phase_product(a, V, m_t1) and phase_product(a, U, m_t2) in native_place!
    """
    from tower_inverse import init_norm, erase_norm
    A = O.A
    assert b.num_allocated_qubits <= 865
    tensor = A.tensor24(2048)
    p = b.alloc_qubits(24)
    A.product(b, s, V, p, 2048)
    A.product(b, a, U, p, 2048)
    b.swap(V, p)
    prior = b.alloc_bits(24)
    b.hmr(p, prior)
    b.free(p)
    old_u = O._adjoint_consume(b, s, U, 2048)
    conv_mod.sq(b, s)
    old_v = O._adjoint_consume(b, s, V, 2048)
    conv_mod.sq(b, s, True)
    inv = O._inverse_norm(b, s, 2048)
    mu = O._consume_halves(b, inv, U)
    conv_mod.sq(b, inv)
    mv = O._consume_halves(b, inv, V)
    conv_mod.sq(b, inv, True)
    im = b.alloc_bits(12)
    b.hmr(inv, im)
    b.free(inv)
    phase_product(b, s, V, prior, tensor)
    phase_product(b, a, U, prior, tensor)
    b.free(prior)
    phase_product(b, s, U, old_u, tensor)
    b.free(old_u)
    conv_mod.sq(b, s)
    phase_product(b, s, V, old_v, tensor)
    conv_mod.sq(b, s, True)
    b.free(old_v)
    n = init_norm(b, s[:12], s[12:], 2048)
    O.Phase12.phase_inverse_twelve_polynomial(b, n, im)
    b.free(im)
    for word, masks in ((U, mu), (V, mv)):
        if word is V:
            conv_mod.sq(b, n)
        for half, m in zip((word[:12], word[12:]), masks):
            phase_product(b, n, half, m, kernel(12))
            b.free(m)
        if word is V:
            conv_mod.sq(b, n, True)
    erase_norm(b, s[:12], s[12:], n, 2048)
    b.free(n)
    # Pay forward fused0 masks: m_t1 = A*Y (V is now Y), m_t2 = A*X (U is now X), all in native_place!
    m_t1, m_t2 = fused0_masks
    phase_product(b, a, V, m_t1, tensor)
    b.free(m_t1)
    phase_product(b, a, U, m_t2, tensor)
    b.free(m_t2)
    counts['shared_terminal_fused0'] += 1



def install_fused(f, counts):
    # C1 + C2: Unified fwalk with BOTH xform3_polarized (i=0,1,2,3 -> m=15,13,11,9) AND fused_level0 (i=0)!
    ctx = {'q_top': None, 'H_top': None, 'fused0_masks': None}
    orig_border = f['_border']

    def border_capture(b, A, H, Q, U, S):
        ctx['q_top'] = Q
        ctx['H_top'] = H
        return orig_border(b, A, H, Q, U, S)

    f['_border'] = border_capture

    def fwalk_unified(b, A, B, Y, n0, reverse, prior, frames=()):
        n = len(A) - 1
        if n == 1:
            return {'leaf': f['centre_fused'](b, B, Y, frames, reverse, prior['leaf'] if reverse else None)}
        i = (n0 - n) // 2
        size = (n0 - 1) // 2
        fused0 = (i == 0) and (reverse or ctx['q_top'] is not None)
        d = f['places'][i].d
        ca = f['chart'](n + 1, d)
        cb = f['chart'](n, d)
        cc = f['chart'](n - 1, d)
        f['transform'](b, A, ca)
        f['transform'](b, B, cb)
        if not reverse:
            for row in Y:
                f['transform'](b, row, cb)
        r, c = A[:2], A[2:]
        q, e = B[:2], B[2:]
        h = [row[:2] for row in Y]
        low = [row[2:] for row in Y]
        rw, qw = f['flat'](r), f['flat'](q)
        hw = [f['flat'](p) for p in h]

        f['native_place'](b, [q, r, *h], d)
        if reverse:
            if fused0:
                previous, old_inverse = prior['post_r']
                R = restore_divide_fused0(f, b, qw, hw, rw, previous, old_inverse)
                counts['fwalk_level0_return_fused'] += 1
            else:
                R, = f['restore_divide'](b, qw, list(zip(hw, prior['up'])), [rw])
                f['O'].A.repay_product_input(b, rw, prior['post_r'])
        else:
            R = f['O'].divide_deferred(b, qw, rw)
        f['native_place'](b, [q, r, *h], d)

        f['xform'](b, c, r, B, d, False)
        f['transform'](b, c, f['ev'](n - 1), True)
        f['transform'](b, c, cc)
        cw = f['flat'](c[:2])

        f['native_place'](b, [c[:2], q, *h], d)
        if reverse:
            Q = f['source_reentry'](b, cw, qw, prior['post_q'])
        else:
            Q, *lower = f['multi_div'](b, cw, [qw, *hw])
        f['native_place'](b, [c[:2], q, *h], d)

        if reverse:
            f['direct_cross'](b, c, q, Y, i, size, True)
            f['xform'](b, e, q, c, d, False)
            f['transform'](b, e, f['ev'](n - 2), True)
        else:
            if n - 2 >= 9:
                xform3_polarized(b, [*low, e], [*h, q], c, d, False, f)
                for tail in (*low, e):
                    f['transform'](b, tail, f['ev'](n - 2), True)
            else:
                for tail, head in zip(low, h):
                    f['xform'](b, tail, head, c, d, False)
                    f['transform'](b, tail, f['ev'](n - 2), True)
                f['xform'](b, e, q, c, d, False)
                f['transform'](b, e, f['ev'](n - 2), True)

        f['transform'](b, c, cc, True)
        child = fwalk_unified(b, c, e, low, n0, reverse, prior['child'] if reverse else None, (*frames, (r, q, h, d)))
        f['transform'](b, c, cc)

        if reverse:
            if n - 2 >= 9:
                for tail in (*low, e):
                    f['transform'](b, tail, f['ev'](n - 2))
                xform3_polarized(b, [*low, e], [*h, q], c, d, True, f)
            else:
                f['transform'](b, e, f['ev'](n - 2))
                f['xform'](b, e, q, c, d, True)
                for tail, head in zip(low, h):
                    f['transform'](b, tail, f['ev'](n - 2))
                    f['xform'](b, tail, head, c, d, True)
        else:
            f['transform'](b, e, f['ev'](n - 2))
            f['xform'](b, e, q, c, d, True)
            f['direct_cross'](b, c, q, Y, i, size, False)

        f['native_place'](b, [c[:2], q, *h], d)
        if reverse:
            f['CE'].restore_multi(f['O'], b, cw, [(qw, Q), *zip(hw, prior['lower'])], [], [])
        else:
            post_q = f['source_return'](b, cw, qw, Q)
        f['native_place'](b, [c[:2], q, *h], d)

        f['transform'](b, c, cc, True)
        f['transform'](b, c, f['ev'](n - 1))
        f['xform'](b, c, r, B, d, True)

        if reverse:
            f['native_place'](b, [q, r, *h], d)
            f['O'].restore_with_shared_norm(b, qw, rw, R)
            f['native_place'](b, [q, r, *h], d)
            for row in Y:
                f['transform'](b, row, cb, True)
        elif fused0:
            q_top, H_top = ctx['q_top'], ctx['H_top']
            theta = f['hroot'](0)
            c0, c1 = f['trace_row'](0, size)[0]
            c1_adj = c1 ^ f['M'].mul(c0, f['shift_to_native'](d))
            f['add_pair'](b, h[1], h[0], theta)
            f['native_place'](b, [q, r, *h], d)

            t = b.alloc_qubits(24)
            tp = [t[:12], t[12:]]
            f['O'].A.product(b, rw, hw[1], t, 2048)
            f['axpy'](b, t[:12], H_top, c0)
            f['axpy'](b, t[12:], H_top, c1_adj)
            f['xor_product'](b, q_top, t[:12], hw[1][:12])
            f['xor_product'](b, q_top, t[12:], hw[1][12:])
            f['native_place'](b, [tp, h[1]], d)
            f['add_pair'](b, tp, h[1], theta)
            f['native_place'](b, [tp, h[1]], d)
            m_t1 = b.alloc_bits(24)
            b.hmr(t, m_t1)
            b.free(t)

            t = b.alloc_qubits(24)
            tp = [t[:12], t[12:]]
            f['O'].A.product(b, rw, hw[0], t, 2048)
            b.cx(t, hw[1])
            f['xor_product'](b, q_top, t[:12], hw[0][:12])
            f['xor_product'](b, q_top, t[12:], hw[0][12:])
            f['native_place'](b, [tp, h[0]], d)
            f['add_pair'](b, tp, h[0], theta)
            f['native_place'](b, [tp, h[0]], d)
            m_t2 = b.alloc_bits(24)
            b.hmr(t, m_t2)
            b.free(t)

            post_r = f['source_return'](b, qw, rw, R)
            f['native_place'](b, [q, r, *h], d)
            f['add_pair'](b, h[1], h[0], theta)
            ctx['q_top'] = None
            ctx['H_top'] = None
            ctx['fused0_masks'] = (m_t1, m_t2)
            up = None
            counts['fwalk_level0_fwd_fused'] += 1
        else:
            f['native_place'](b, [q, r, *h], d)
            post_r, up = f['source_to_payloads'](b, qw, rw, R, hw)
            f['native_place'](b, [q, r, *h], d)

        f['transform'](b, B, cb, True)
        f['transform'](b, A, ca, True)
        return {} if reverse else dict(child=child, up=up, post_q=post_q, post_r=post_r, lower=lower)

    f['fwalk'] = fwalk_unified

    def final_cells_fused0(b, A, Be, U, W, H, reverse, recs=None):
        size = (len(U) - 1) // 2
        if not reverse:
            assert ctx['fused0_masks'] is not None
            created = {0: ctx['fused0_masks']}
            ctx['fused0_masks'] = None
            for i in range(1, size):
                m = f['places'][i]
                J = f['chart'](len(A), m.d)
                f['transform'](b, A, J)
                f['transform'](b, Be, J)
                a, be = A[:2], Be[:2]
                u = U[2 * i:2 * i + 2]
                v = W[2 * i:2 * i + 2]
                theta = f['hroot'](i)
                f['top_trace'](b, a, v, H, i, size)
                f['add_pair'](b, a, be, theta)
                f['add_pair'](b, v, u, theta)
                f['native_place'](b, [a, be, u, v], m.d)
                aw, sw, uw, vw = f['flat'](a), f['flat'](be), f['flat'](u), f['flat'](v)
                if 'jet_prefix' in f:
                    created[i] = f['jet_prefix'](b, sw, aw, uw, vw)
                else:
                    recV = f['O'].A.emit_prefix(b, sw, vw, 2048)
                    f['O'].A.product(b, aw, uw, vw, 2048)
                    recU = f['O'].A.emit_prefix(b, sw, uw, 2048)
                    created[i] = (recV, recU)
                f['native_place'](b, [a, be, u, v], m.d)
                f['add_pair'](b, v, u, theta)
                f['add_pair'](b, a, be, theta)
                f['transform'](b, Be, J, True)
                f['transform'](b, A, J, True)
            return created
        for i in reversed(range(size)):
            m = f['places'][i]
            J = f['chart'](len(A), m.d)
            f['transform'](b, A, J)
            f['transform'](b, Be, J)
            a, be = A[:2], Be[:2]
            u = U[2 * i:2 * i + 2]
            w = W[2 * i:2 * i + 2]
            theta = f['hroot'](i)
            f['add_pair'](b, a, be, theta)
            f['add_pair'](b, w, u, theta)
            f['native_place'](b, [a, be, u, w], m.d)
            flat = f['flat']
            if i == 0:
                reverse_pair_fused0(b, f['O'], flat(be), flat(a), flat(u), flat(w), recs[0], counts)
            else:
                conv_mod.reverse_pair(b, f['O'], flat(be), flat(a), flat(u), flat(w), recs[i], counts)
            f['native_place'](b, [a, be, u, w], m.d)
            f['add_pair'](b, w, u, theta)
            f['add_pair'](b, a, be, theta)
            f['top_trace'](b, a, w, H, i, size)
            f['transform'](b, Be, J, True)
            f['transform'](b, A, J, True)
        return {}

    f['final_cells'] = final_cells_fused0


# ==============================================================================
# E1: HOIST_BLOCK4_OPT (-168 T) + HOIST_PA (-168 T) FUSED (-336 T, PEAK 888 Q!)
# ==============================================================================

def install_hoist_block4_opt_and_pa(V7, CE, inst, counts):
    """Fuse hoist_block4_opt (live-T + deg-2 HMR m'_inf, -168 T) with hoist_pa (PA x=0 k=0,1,2, -168 T)."""
    import endnode as EN
    c_pa = compute_c_pa(CE.SLOT_NODE)
    R_pa_c = rows_from_columns([F12.mul(c_pa, 1 << j) for j in range(12)])
    R_pa_ci = rows_from_columns([F12.mul(F12.invert(c_pa), 1 << j) for j in range(12)])

    # 1. Patch SeqEnd.PA to skip k = 0, 1, 2 e-terms
    def pa_forward(self, b, heads, n, d, e):
        skip = 3 if self.at_zero else 0
        for k, head in enumerate(heads):
            hh, mh = self.halves(head)
            if k >= skip:
                fwd, inv = self.rows[k]
                EN.lin(b, head, fwd)
                EN.xor_product(b, mh, n, e)
                EN.lin(b, head, inv)
            EN.xor_product(b, hh, n, d)
            if self.kap[k] != 1:
                EN.lin(b, d, self.kr[k][0])
            n, d = d, n
        return n, d, e

    def pa_reverse(self, b, heads, n, d, e):
        skip = 3 if self.at_zero else 0
        for k in reversed(range(len(heads))):
            head = heads[k]
            n, d = d, n
            if self.kap[k] != 1:
                EN.lin(b, d, self.kr[k][1])
            hh, mh = self.halves(head)
            EN.xor_product(b, hh, n, d)
            if k >= skip:
                fwd, inv = self.rows[k]
                EN.lin(b, head, fwd)
                EN.xor_product(b, mh, n, e)
                EN.lin(b, head, inv)
        return n, d, e

    EN.Pass.forward = pa_forward
    EN.Pass.reverse = pa_reverse

    ext = inst['ext']
    ext._pa_raw = None

    orig_prefix = V7.emit_key_prefix
    orig_closing = V7.emit_key_closing

    def wrapped_prefix(builder, syndromes, *args, **kwargs):
        ext._pa_raw = (syndromes[66], syndromes[67])
        try:
            return orig_prefix(builder, syndromes, *args, **kwargs)
        finally:
            ext._pa_raw = None

    def wrapped_closing(builder, record, *args, **kwargs):
        syn = record['syndromes']
        ext._pa_raw = (syn[66], syn[67])
        try:
            return orig_closing(builder, record, *args, **kwargs)
        finally:
            ext._pa_raw = None

    V7.emit_key_prefix = wrapped_prefix
    V7.emit_key_closing = wrapped_closing

    # 2. Unified hoist_block4_opt + hoist_pa
    def hoist_block4_unified(self, words, carry, reverse):
        assert self._pa_raw is not None
        F = CE.F
        _kappa, _sqrt = CE._kappa, CE._sqrt
        HOIST_NODES = CE.HOIST_NODES
        b = self.b
        p0w, p1w = words[0][:12], words[0][12:]
        a0w, a1w = words[1][:12], words[1][12:]
        b0w, b1w = words[2][:12], words[2][12:]
        k0, k1 = _kappa(0), _kappa(1)
        sk0, sk1 = _sqrt(k0), _sqrt(k1)
        q = lambda i, p: F.mul(p, p) ^ p ^ _kappa(i)
        cf = {a: self._hb4_coeffs(a) for a in HOIST_NODES}

        def viewB(p, on):
            if on:
                self.sqrt12(b0w); self.sqrt12(b1w); self.add_scaled(b, b1w, b0w, sk1 ^ p)
            else:
                self.add_scaled(b, b1w, b0w, sk1 ^ p); self.sq12(b1w); self.sq12(b0w)

        def viewA(p):
            self.add_scaled(b, a1w, a0w, p)

        def viewP(p):
            self.add_scaled(b, p1w, p0w, p)

        def s1_into(target, c):
            self.sqrt12(a1w); self.add_scaled(b, a1w, target, c); self.sq12(a1w)

        def make_T(p):
            self.xp(b, b0w, a0w, T); s1_into(T, q(1, p))

        def drop_T(p):
            s1_into(T, q(1, p)); self.erase_product(b, b0w, a0w, T)

        def lin_V(p, target):
            self.add_scaled(b, b0w, target, q(0, p))
            self.sqrt12(p0w); self.sqrt12(p1w); self.add_scaled(b, p1w, p0w, sk0 ^ p)
            self.add_scaled(b, p0w, target, q(1, p))
            self.add_scaled(b, p1w, p0w, sk0 ^ p); self.sq12(p1w); self.sq12(p0w)

        def shareB(p):
            for a in HOIST_NODES:
                e = words[2 * a]; c = cf[a][p]
                self.add_scaled(b, T, e[:12], c & 4095); self.add_scaled(b, T, e[12:], c >> 12)

        def make_Tinf():
            self.sqrt12(b1w); self.xp(b, b1w, a1w, T); self.sq12(b1w); s1_into(T, 1)

        def drop_Tinf():
            s1_into(T, 1); self.sqrt12(b1w); self.erase_product(b, b1w, a1w, T); self.sq12(b1w)

        def lin_Vinf(target):
            self.sqrt12(p1w); b.cx(p1w, target); self.sq12(p1w)
            self.sqrt12(b1w); b.cx(b1w, target); self.sq12(b1w)

        cs = F.mul(k1, sk0)
        R_cs = rows_from_columns([F.mul(cs, 1 << j) for j in range(12)])
        R_csi = rows_from_columns([F.mul(F.invert(cs), 1 << j) for j in range(12)])

        def inplace0(forward):
            if forward:
                self.sqrt12(p1w); self.lin(b, p1w, R_cs)
                self.sqrt12(p0w); self.add_scaled(b, p0w, p1w, k1); self.sq12(p0w)
                self.add_scaled(b, b0w, p1w, k0)
                self.xp(b, T, p0w, p1w)
            else:
                self.xp(b, T, p0w, p1w)
                self.add_scaled(b, b0w, p1w, k0)
                self.sqrt12(p0w); self.add_scaled(b, p0w, p1w, k1); self.sq12(p0w)
                self.lin(b, p1w, R_csi); self.sq12(p1w)

        def mix_rows(c1, c2, inverse):
            m00, m01, m10, m11 = c1 & 4095, c2 & 4095, c1 >> 12, c2 >> 12
            if inverse:
                di = F.invert(F.mul(m00, m11) ^ F.mul(m01, m10))
                m00, m01, m10, m11 = F.mul(m11, di), F.mul(m01, di), F.mul(m10, di), F.mul(m00, di)
            return rows_from_columns([F.mul(m00, 1 << j) | (F.mul(m10, 1 << j) << 12) for j in range(12)] +
                                     [F.mul(m01, 1 << j) | (F.mul(m11, 1 << j) << 12) for j in range(12)])

        def scale_rows(s):
            return rows_from_columns([F.mul(s, 1 << j) for j in range(12)])

        inv6 = F.invert(6)
        c_m0, c_m1, c_m2 = F.mul(3, inv6), F.mul(2, inv6), inv6
        k12 = kernel(12)

        def pay_m3(coeff):
            self.lin(b, T, scale_rows(coeff))
            phase_product(b, T, p1w, m3, k12)
            self.lin(b, T, scale_rows(F.invert(coeff)))

        b.x(carry[0])
        V = {1: carry[:12], 2: carry[12:]}
        Wk = b.alloc_qubits(24); V3, T = Wk[:12], Wk[12:]
        for p in (1, 2):
            viewB(p, True); viewA(p)
            make_T(p); shareB(p)
            lin_V(p, V[p])
            viewP(p); self.xp(b, T, p0w, V[p]); viewP(p)
            drop_T(p)
            viewA(p); viewB(p, False)
        make_Tinf(); lin_Vinf(V3); self.xp(b, T, p1w, V3); drop_Tinf()
        # Step 3: p = 0 in place, KEEP T = m'_0 and viewB(0) live, AND apply hoist_pa!
        viewB(0, True); make_T(0); shareB(0); inplace0(True)
        if getattr(self, '_pa_raw', None) is not None:
            _s66, _s67 = self._pa_raw
            self.add_scaled(b, T, _s67, c_pa)
            self.lin(b, _s66, R_pa_c)
            self.xp(b, p1w, _s66, _s67)
            self.lin(b, _s66, R_pa_ci)
            counts['hoist_pa_x0'] += 1
        # Step 4: 15 K products (T and words[1..2] untouched!)
        for a in HOIST_NODES:
            Y, e = words[2 * a - 1], words[2 * a]; c = cf[a]
            self.lin(b, carry, mix_rows(c[1], c[2], False))
            for src, cc in ((p1w, c[0]), (V3, c['inf'])):
                self.add_scaled(b, src, carry[:12], cc & 4095); self.add_scaled(b, src, carry[12:], cc >> 12)
            self.A.product(b, carry, Y, e)
            for src, cc in ((p1w, c[0]), (V3, c['inf'])):
                self.add_scaled(b, src, carry[:12], cc & 4095); self.add_scaled(b, src, carry[12:], cc >> 12)
            self.lin(b, carry, mix_rows(c[1], c[2], True))
        # Step 5: undo p = 0 using STILL-LIVE T = m'_0 (-42 T!)
        inplace0(False)
        # Step 6: erase V3 via HMR + deg-2 identity (-42 T!)
        b.cx(b1w, V3)
        self.sqrt12(p1w); b.cx(p1w, V3); self.sq12(p1w)
        m3 = b.alloc_bits(12); b.hmr(V3, m3)
        pay_m3(c_m0)
        drop_T(0); viewB(0, False)
        for p, cp in ((2, c_m2), (1, c_m1)):
            viewB(p, True); viewA(p)
            make_T(p); lin_V(p, V[p])
            viewP(p); self.erase_product(b, T, p0w, V[p]); viewP(p)
            pay_m3(cp)
            drop_T(p)
            viewA(p); viewB(p, False)
        b.free(m3)
        b.free(Wk)
        b.x(carry[0])
        counts['hoist_block4_opt'] += 1

    CE.Ext.hoist_block4 = hoist_block4_unified


# ==============================================================================
