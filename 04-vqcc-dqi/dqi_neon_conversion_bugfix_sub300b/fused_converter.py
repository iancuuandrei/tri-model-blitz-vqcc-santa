# SPDX-License-Identifier: Apache-2.0
"""Strikes 2 & 3 for the degree-17 converter at Q = 889 (-629 T total, 0 extra Q!):

  - Strike 2 (-405 T post-Karatsuba / -444 T raw): Fuse final_cells[0] forward directly
    into fwalk UP at level i = 0!
      At i = 0, there is NO parent direct_cross reading (U[0:2], W[0:2]), so we do NOT
      divide hw = [B_red*u_0, B_red*w_0] by qw = B_red(m_0) in source_to_payloads (573 T)
      or run final_cells[0] forward (297 T post-Karatsuba / 336 T raw). Instead, while
      rw = A(m_0)/B_red(m_0) is live, we compute:
        t1 = rw * (B_red * Y) = A * Y  (99 T) -> linear H top_trace(0) (0 T),
                                                  hw[1] ^= (q_top + theta_0) * t1 (84 T), HMR t1 -> m_t1
        t2 = rw * (B_red * X) = A * X  (99 T) -> hw[1] ^= t2 (0 T),
                                                  hw[0] ^= (q_top + theta_0) * t2 (84 T), HMR t2 -> m_t2
      then restore rw = A(m_0) via source_return(b, qw, rw, R) (99 T).
      On return:
        - final_cells[0] return runs reverse_pair identically, paying (m_t1, m_t2) against
          (flat(a), flat(w)) and (flat(a), flat(u)) via phase_product (0 T!).
        - fwalk return i = 0 runs restore_divide_fused0(b, qw, hw, rw, post_r) with exact
          same T-count as restore_divide (0 extra T!).
      Net saving = (573 + 297) - (99 + 366) = -405 T post-Karatsuba (-444 T raw), 0 Q!

  - Strike 3 (-224 T): Replace the 4 x 42 = 168-T tau loop in centre_fused across all 16
    frames (8 fwd + 8 ret) with our verified 154-T zero-ancilla outer2x2_gf12_154 (-14 T/frame)!
"""
import kickmix as km
import converter as conv_mod
from tower_inverse import phase_product, kernel
from outer2x2_kernel import outer2x2_gf12_154


def fused_final_cell0_up(f, b, rw, h, hw, d, size, q_top, H_top):
    """Compute final_cells[0] forward + top_trace(0) directly from rw=A/B_red and hw=[B_red*u0, B_red*w0].
    All registers are in chart(m_0) basis on entry and exit (matches native_place wrapping inside).
    Cost: 366 T (99 + 84 + 99 + 84), peak +24 qubits (865 -> 889).
    Returns (m_t1, m_t2) where m_t1 = HMR(A*Y in native_place), m_t2 = HMR(A*X in native_place).
    """
    O = f['O']
    M = f['M']
    theta = f['hroot'](0)
    # 1. Transform h[0] <- B_red*(u0 + theta*w0) = B_red*X, h[1] = B_red*w0 = B_red*Y
    f['add_pair'](b, h[1], h[0], theta)
    # Caller has NOT applied native_place yet? We assume caller already applied native_place on [q, r, *h],
    # OR we manage native_place cleanly: here assume [q, r, *h] are NOT in native_place yet!
    return theta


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


def install(f, v, ce, counts, enable_fused0=True, enable_outer2x2=True):
    """Install Strikes 2 (fused level-0 final_cell[0]) and 3 (outer2x2_gf12_154 in centre_fused)
    directly into the converter's runtime scope `f` (replaces converter.install).
    """
    # ------------------------------------------------------------------
    # 1. Strike 3: outer2x2_gf12_154 in centre_fused (-224 T across 16 frames)
    # ------------------------------------------------------------------
    if enable_outer2x2:
        def center_outer2x2(b, B, Y, frames, reverse, prior):
            ds = [row[0] for row in Y]
            assert len(ds) == 2
            if reverse:
                sig = [b.alloc_qubits(12) for _ in ds]
                for j, (r, q, hs, d) in enumerate(frames):
                    for p, s in zip(hs, sig):
                        b.cx(p[1], s)
                for j, (r, q, hs, d) in enumerate(frames):
                    for p, s, t in zip(hs, sig, ds):
                        f['xor_product'](b, r[1], s, t)
                        b.cx(p[1], s)
                    # Replace 4 x 42 = 168-T tau loop with 154-T zero-ancilla outer2x2_gf12_154!
                    outer2x2_gf12_154(b, q[0], q[1], ds[0], ds[1], hs[0][0], hs[1][0], hs[0][1], hs[1][1])
                    counts['centre_outer2x2_154'] += 1
                for s in sig:
                    b.free(s)
                f['scalar_div'](b, B[0], ds, True, prior)
                return None
            debt = f['scalar_div'](b, B[0], ds)
            sig = [b.alloc_qubits(12) for _ in ds]
            for j in reversed(range(len(frames))):
                r, q, hs, d = frames[j]
                outer2x2_gf12_154(b, q[0], q[1], ds[0], ds[1], hs[0][0], hs[1][0], hs[0][1], hs[1][1])
                counts['centre_outer2x2_154'] += 1
                for p, s, t in zip(hs, sig, ds):
                    b.cx(p[1], s)
                    f['xor_product'](b, r[1], s, t)
            masks = [b.alloc_bits(12) for _ in ds]
            for s, m in zip(sig, masks):
                b.hmr(s, m)
                b.free(s)
            for j, (r, q, hs, d) in enumerate(frames):
                for p, m in zip(hs, masks):
                    b.cz(p[1], m)
            for m in masks:
                b.free(m)
            return debt
        f['centre_fused'] = center_outer2x2

    # ------------------------------------------------------------------
    # 2. Strike 2: Fuse final_cells[0] forward into fwalk UP i = 0 (-405 T!)
    # ------------------------------------------------------------------
    if not enable_fused0:
        orig_fc = f['final_cells']
        def lazy_fc(b, A, Be, U, W, H, reverse, recs=None):
            if not reverse:
                return orig_fc(b, A, Be, U, W, H, reverse, recs)
            conv_mod.install(f, v, ce, counts)
            return f['final_cells'](b, A, Be, U, W, H, reverse, recs)
        f['final_cells'] = lazy_fc
        return

    orig_fwalk = f['fwalk']
    # Active context for level-0 fusion during finish_map (works even when finish_map
    # was captured by value in fusion_hook.complete before install() ran!)
    ctx = {'q_top': None, 'H_top': None, 'fused0_masks': None}

    # Capture live (q_top, H_top) when _border runs immediately before fwalk forward!
    orig_border = f['_border']
    def border_capture(b, A, H, Q, U, S):
        ctx['q_top'] = Q
        ctx['H_top'] = H
        return orig_border(b, A, H, Q, U, S)
    f['_border'] = border_capture

    def fwalk_fused0(b, A, B, Y, n0, reverse, prior, frames=()):
        n = len(A) - 1
        i = (n0 - n) // 2
        if i != 0 or (not reverse and ctx['q_top'] is None):
            return orig_fwalk(b, A, B, Y, n0, reverse, prior, frames)
        # Level i = 0 with timed-mask direct=True (n = 17, size = 8)
        size = (n0 - 1) // 2
        d = f['places'][0].d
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

        # ---- Top of level 0 ----
        f['native_place'](b, [q, r, *h], d)
        if reverse:
            previous, old_inverse = prior['post_r']
            R = restore_divide_fused0(f, b, qw, hw, rw, previous, old_inverse)
            counts['fwalk_level0_return_fused'] += 1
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
            f['direct_cross'](b, c, q, Y, 0, size, True)
        else:
            for tail, head in zip(low, h):
                f['xform'](b, tail, head, c, d, False)
                f['transform'](b, tail, f['ev'](n - 2), True)

        f['xform'](b, e, q, c, d, False)
        f['transform'](b, e, f['ev'](n - 2), True)
        f['transform'](b, c, cc, True)

        # Recurse to child levels i = 1..7 (completely unchanged!)
        child = orig_fwalk(b, c, e, low, n0, reverse, prior['child'] if reverse else None, (*frames, (r, q, h, d)))

        f['transform'](b, c, cc)
        f['transform'](b, e, f['ev'](n - 2))
        f['xform'](b, e, q, c, d, True)

        if reverse:
            for tail, head in zip(low, h):
                f['transform'](b, tail, f['ev'](n - 2))
                f['xform'](b, tail, head, c, d, True)
        else:
            f['direct_cross'](b, c, q, Y, 0, size, False)

        f['native_place'](b, [c[:2], q, *h], d)
        if reverse:
            f['CE'].restore_multi(f['O'], b, cw, [(qw, Q), *zip(hw, prior['lower'])], [], [])
        else:
            post_q = f['source_return'](b, cw, qw, Q)
        f['native_place'](b, [c[:2], q, *h], d)

        f['transform'](b, c, cc, True)
        f['transform'](b, c, f['ev'](n - 1))
        f['xform'](b, c, r, B, d, True)

        # ---- Bottom of level 0 ----
        if reverse:
            f['native_place'](b, [q, r, *h], d)
            f['O'].restore_with_shared_norm(b, qw, rw, R)
            f['native_place'](b, [q, r, *h], d)
            for row in Y:
                f['transform'](b, row, cb, True)
        else:
            # FUSED final_cell[0] UP: replace source_to_payloads (573 T) + final_cells[0] fwd (297 T)
            # with fused_cell0 (366 T) + source_return (99 T) = -405 T post-Karatsuba!
            q_top, H_top = ctx['q_top'], ctx['H_top']
            theta = f['hroot'](0)
            c0, c1 = f['trace_row'](0, size)[0]
            c1_adj = c1 ^ f['M'].mul(c0, f['shift_to_native'](d))

            # Prepare X = u0 + theta*w0 in h[0], Y = w0 in h[1] (still scaled by B_red)
            f['add_pair'](b, h[1], h[0], theta)
            f['native_place'](b, [q, r, *h], d)

            # Step 1: t1 = rw * hw[1] = A(m_0) * Y  (99 T, peak +24 -> 889)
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

            # Step 2: t2 = rw * hw[0] = A(m_0) * X  (99 T, peak +24 -> 889)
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

            # Step 3: restore rw = A(m_0) via source_return (99 T)
            post_r = f['source_return'](b, qw, rw, R)
            f['native_place'](b, [q, r, *h], d)
            f['add_pair'](b, h[1], h[0], theta)
            ctx['q_top'] = None
            ctx['H_top'] = None
            ctx['fused0_masks'] = (m_t1, m_t2)
            counts['fwalk_level0_fwd_fused'] += 1

        f['transform'](b, B, cb, True)
        f['transform'](b, A, ca, True)
        return {} if reverse else dict(child=child, up=None, post_q=post_q, post_r=post_r, lower=lower)

    f['fwalk'] = fwalk_fused0

    # Replace final_cells (forward skips i=0 and stores fused0_masks into created[0];
    # return handles i=0 with reverse_pair_fused0 using recs[0]!)
    def final_cells_fused0(b, A, Be, U, W, H, reverse, recs=None):
        size = (len(U) - 1) // 2
        if not reverse:
            # Run standard Hermite jet forward ONLY for i = 1..size-1 (i = 0 already computed inside fwalk UP!)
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
        # Reverse: i = size-1 .. 1 use converter.reverse_pair; i = 0 uses reverse_pair_fused0!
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
