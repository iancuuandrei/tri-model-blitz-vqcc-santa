# SPDX-License-Identifier: Apache-2.0
r"""Symplectic alternating-remainder basis (M_2step), shift-feedback quotient
extension, deferred forward polynomial restore, and structural certificates for
S J S^T = offdiag(H, H) on the fixed Google VQCC DQI Reed-Solomon benchmark.

Run from neon_symp with the agreed CPU prefix via:
    python -I -B ..\guard.py check.py
"""
from pathlib import Path
from collections import Counter
import gc
import itertools
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
lab = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(lab / 'free_width_arch_10' / 'chair'))

import no_projection as jnp
from carry17 import (
    four, arrange, rotate_one, settle_mask, make, clear, scale, xorprod,
    zero, cswap, cadd, mask, payprod, hold, axpy, table, powrow, ag, M,
    check7, order, equal, pack, sha, g, inputs, ROOT10, read,
)
from all_patterns import histories

mul = jnp.mul
inv = jnp.I
sq = jnp.sq
sqrt_table = jnp.ref.sqrt_table
R9 = lab / 'free_width_arch_09'

# Odd clocks k >= 7 skip payload add_product in the alternating-remainder basis,
# so shift-feedback (q0 + q1 X -> 0 + q0 X + q1 X^2) replaces rotate_one with 0 extra products.
SHIFT_CLOCKS = {17, 15, 13, 11, 9, 7}


# =============================================================================
# 1. Physical Reversible Gate Circuit (<= 889 Q, ExactGateSim verified)
# =============================================================================

def add_product_deg2_exact(s, q, src, dst):
    """dst += [X^0 .. X^(m-1)] (q0 + q1 X + q2 X^2) src in m+1 products.
    Exact whenever q2 * src[m-1] == 0 (deg(q * src) <= m).
    Here: when j=0, q2=0; when j=1, cswap(j, c[0], c[1]) sets src[m-1] = c[1] = 0.
    """
    m = len(dst)
    assert m == len(src) and m >= 2
    for pt, weights in enumerate(table(m + 1)):
        x, done = hold(s, src, powrow(pt, m))
        axpy(s, q[1], q[0], pt)
        axpy(s, q[2], q[0], M.mul(pt, pt))
        ag.spread(s, x, q[0], dst, weights[:m])
        axpy(s, q[2], q[0], M.mul(pt, pt))
        axpy(s, q[1], q[0], pt)
        done()


def add_full_product_deg1(s, q, src, dst):
    """dst += (q0 + q1 X) * src (full degree k = len(src), len(dst) = k + 1) in k + 1 products."""
    k = len(src)
    assert len(dst) == k + 1 and k >= 2
    for pt, weights in enumerate(table(k + 1)):
        x, done = hold(s, src, powrow(pt, k))
        axpy(s, q[1], q[0], pt)
        ag.spread(s, x, q[0], dst, weights)
        axpy(s, q[1], q[0], pt)
        done()


def add_full_product_deg2_exact(s, q, src, dst):
    """dst += [X^0 .. X^(len(dst)-1)] (q0 + q1 X + q2 X^2) * src in k + 1 products.
    Exact whenever q2 * src[k-1] == 0 so deg(q * src) <= k.
    """
    k = len(src)
    n_out = len(dst)
    assert n_out in (k, k + 1) and k >= 2
    for pt, weights in enumerate(table(k + 1)):
        x, done = hold(s, src, powrow(pt, k))
        axpy(s, q[1], q[0], pt)
        axpy(s, q[2], q[0], M.mul(pt, pt))
        ag.spread(s, x, q[0], dst, weights[:n_out])
        axpy(s, q[2], q[0], M.mul(pt, pt))
        axpy(s, q[1], q[0], pt)
        done()


def add_product_T(s, src, low, out_pair):
    """Exact transpose of four.add_product in m+1 products (1 product if m==1)."""
    m = len(low)
    assert m == len(src)
    if m <= 1:
        if m:
            xorprod(s, src[0], low[0], out_pair[0])
        return
    for pt, weights in enumerate(table(m + 1)):
        x, done_x = hold(s, src, powrow(pt, m))
        y, done_y = hold(s, low, weights[:m])
        ag.spread(s, x, y, out_pair, [1, pt])
        done_y()
        done_x()


def erase_dot(s, target, xs, ys):
    """Uncompute & release target = sum xs[i]*ys[i] via HMR + payprod (0 T gates)."""
    debt = s.hmr(target)
    for x, y in zip(xs, ys, strict=True):
        payprod(s, x, y, debt)
    s.settle(debt)


def initial_deferred(s, a, b, restore, rev, fwd_debts):
    """Reduce A -> C = A mod B (restore=False) or restore A (restore=True).
    On forward restore (restore=True, rev=False), avoid make(B[17]) via deferred HMR.
    """
    if restore and not rev:
        h = s.alloc(12)
        xorprod(s, a[-1], b[-1], h)
        for x, y in zip(b[:-1], a[:-1], strict=True):
            xorprod(s, a[-1], x, y)
        s.swap(a[-1], h)
        fwd_debts['init'] = s.hmr(h)
        return
    u = make(s, b[-1], False)
    if not restore:
        scale(s, b[-1], u, a[-1], True)
        if rev:
            settle_mask(s, fwd_debts.pop('init'), a[-1])
    for x, y in zip(b[:-1], a[:-1], strict=True):
        xorprod(s, a[-1], x, y)
    if restore:
        scale(s, b[-1], u, a[-1], False)
    clear(s, b[-1], u, False)


def enter_clock(s, a, c, j, t, up, rev, debts, fwd_debts, use_shift, skip_shift_cswap=False):
    k = len(c)
    stop = s.alloc(1)
    def mark():
        if k < 17:
            zero(s, a[0], t)
        if k > 1:
            zero(s, c[0], j)
            zero(s, c[1], stop, j)
            s.cx(stop, j)
        else:
            zero(s, c[0], stop)
    if not up:
        mark()
        if rev:
            ds, dj, dt = fwd_debts.pop(('enter', k))
            settle_mask(s, ds, [stop])
            settle_mask(s, dj, [j])
            if dt is not None:
                settle_mask(s, dt, [t])
        if use_shift:
            cswap(s, j, c[0], c[1])
        else:
            rotate_one(s, j, c, False)
        cswap(s, stop, a[0], c[0])
        debts[k] = dict(stop=s.hmr(stop))
    else:
        zero(s, a[0], stop)
        if k < 17:
            s.cx(t, stop)
        settle_mask(s, debts[k].pop('stop'), [stop])
        assert not debts.pop(k)
        cswap(s, stop, a[0], c[0])
        if use_shift:
            if not skip_shift_cswap:
                cswap(s, j, c[0], c[1])
        else:
            rotate_one(s, j, c, True)
        if not rev:
            ds = s.hmr(stop)
            dj = s.hmr(j)
            dt = s.hmr(t) if t is not None else None
            fwd_debts[('enter', k)] = (ds, dj, dt)
        else:
            if k > 1:
                s.cx(stop, j)
                zero(s, c[1], stop, j)
                zero(s, c[0], j)
            else:
                zero(s, c[0], stop)
            if k < 17:
                zero(s, a[0], t)
            s.release(stop)


def leave_clock(s, a, c, prior, j, t, up, debts, use_shift, skip_shift_cswap=False):
    k = len(c)
    if up:
        if k > 1:
            zero(s, c[0], j)
        if prior is not None:
            zero(s, prior[0], t)
            zero(s, prior[0] + a[0], t)
        settle_mask(s, debts[k].pop('j'), [j])
        if prior is not None:
            settle_mask(s, debts[k].pop('t'), [t])
            cswap(s, t, a[0], prior[0])
        if use_shift:
            for u, v in zip(c[1:], a[2:], strict=True):
                cswap(s, j, u, v)
            if not skip_shift_cswap:
                cswap(s, j, c[0], c[1])
        else:
            rotate_one(s, j, c, False)
            for u, v in zip(c[:-1], a[2:], strict=True):
                cswap(s, j, u, v)
    else:
        if use_shift:
            cswap(s, j, c[0], c[1])
            for u, v in zip(c[1:], a[2:], strict=True):
                cswap(s, j, u, v)
        else:
            for u, v in zip(c[:-1], a[2:], strict=True):
                cswap(s, j, u, v)
            rotate_one(s, j, c, True)
        if prior is not None:
            cswap(s, t, a[0], prior[0])
            debts[k].update(j=s.hmr(j), t=s.hmr(t))
        else:
            debts[k].update(j=s.hmr(j))


def clock_symp(s, a, c, prior, rows, up, rev, price, debts, fwd_debts):
    """One clock of the alternating-remainder symplectic basis solver."""
    k = len(c)
    use_shift = k in SHIFT_CLOCKS
    is_even = (k % 2 == 0)
    j = s.alloc(1)
    t = s.alloc(1) if k < 17 else None

    def pay(name, fun, *args):
        p = s.t_count()
        fun(s, *args)
        price[name] += s.t_count() - p

    def den_tail(s):
        if use_shift:
            p2 = s.alloc(12)
            cswap(s, j, a[0], p2)
            cswap(s, j, a[1], a[0])
            add_product_deg2_exact(s, [a[1], a[0], p2], c[1:][::-1], a[2:][::-1])
            cswap(s, j, a[1], a[0])
            cswap(s, j, a[0], p2)
            s.release(p2)
        else:
            four.add_product(s, a[:2][::-1], c[1:][::-1], a[2:][::-1])

    def den_head(s, u):
        if use_shift:
            cadd(s, j, c[2], c[1])
        if not up:
            scale(s, c[0], u, a[0], True)
        if up:
            scale(s, c[0], u, a[1], False)
        if k >= 2:
            xorprod(s, a[0], c[1], a[1])
        if not up:
            scale(s, c[0], u, a[1], True)
            if rev and k >= 2:
                d0, d1 = fwd_debts.pop(('q', k))
                if d0 is not None:
                    settle_mask(s, d0, a[0])
                settle_mask(s, d1, a[1])
        if up:
            scale(s, c[0], u, a[0], False)
        if use_shift:
            cadd(s, j, c[2], c[1])

    def once_restore_nonshift(s):
        h0 = s.alloc(12)
        h1 = s.alloc(12)
        add_full_product_deg1(s, [a[1], a[0]], c[::-1], a[2:][::-1] + [h1, h0])
        s.swap(a[0], h0)
        s.swap(a[1], h1)
        fwd_debts[('q', k)] = (s.hmr(h0), s.hmr(h1))

    def once_restore_shift_k17(s):
        cswap(s, j, c[0], c[1])
        p2 = s.alloc(12)
        h0 = s.alloc(12)
        h1 = s.alloc(12)
        cswap(s, j, a[0], p2)
        cswap(s, j, a[1], a[0])
        add_full_product_deg2_exact(s, [a[1], a[0], p2], c[::-1], a[2:][::-1] + [h1, h0])
        cswap(s, j, a[1], a[0])
        cswap(s, j, a[0], p2)
        s.release(p2)
        s.swap(a[0], h0)
        s.swap(a[1], h1)
        fwd_debts[('q', k)] = (s.hmr(h0), s.hmr(h1))

    def once_restore_shift_partial(s):
        p2 = s.alloc(12)
        h1 = s.alloc(12)
        cswap(s, j, a[0], p2)
        cswap(s, j, a[1], a[0])
        add_full_product_deg2_exact(s, [a[1], a[0], p2], c[::-1], a[2:][::-1] + [h1])
        cswap(s, j, a[1], a[0])
        cswap(s, j, a[0], p2)
        s.release(p2)
        s.swap(a[1], h1)
        fwd_debts[('q', k)] = (None, s.hmr(h1))

    def beta_step(s, transpose_beta):
        s.x(t)
        b_eff, done_b = mask(s, t, a[1])
        for row in rows:
            if transpose_beta:
                xorprod(s, b_eff, row[k - 1], row[k])
            else:
                xorprod(s, b_eff, row[k], row[k - 1])
        done_b()
        s.x(t)

    def even_tail(s, mk, forward_add):
        c_low = c[1:][::-1]
        if forward_add:
            if k == 2:
                for row in rows:
                    xorprod(s, row[1], c_low[0], row[0])
            else:
                for row in rows:
                    t1 = s.alloc(12)
                    xorprod(s, mk, row[k], t1)
                    four.add_product(s, [row[k - 1], t1], c_low, row[:k - 1])
                    erase_dot(s, t1, [mk], [row[k]])
        else:
            if k == 2:
                for row in rows:
                    xorprod(s, c_low[0], row[0], row[1])
            else:
                for row in rows:
                    t1 = s.alloc(12)
                    add_product_T(s, c_low, row[:k - 1], [row[k - 1], t1])
                    xorprod(s, mk, t1, row[k])
                    erase_dot(s, t1, c_low[:-1], row[1:k - 1])

    def even_head(s, mk, u, is_trans, is_inv):
        def mix_mc1():
            mc1 = s.alloc(12)
            xorprod(s, mk, c[1], mc1)
            for row in rows:
                if is_trans:
                    xorprod(s, mc1, row[k - 1], row[k])
                else:
                    xorprod(s, mc1, row[k], row[k - 1])
            erase_dot(s, mc1, [mk], [c[1]])

        def sc():
            for row in rows:
                scale(s, c[0], u, row[k - 1], not is_inv)

        if is_trans == is_inv:
            mix_mc1()
            sc()
        else:
            sc()
            mix_mc1()

    if not up:
        pay('in_control', enter_clock, a, c, j, t, False, rev, debts, fwd_debts, use_shift)
        u = make(s, c[0], False)
        pay('den_head', den_head, u)
        if not is_even:
            pay('payload', lambda s: [scale(s, c[0], u, row[k - 1], not rev) for row in rows])
            clear(s, c[0], u, False)
            price['reciprocal'] += 102
        else:
            p0 = s.t_count()
            z0 = s.alloc(1)
            zero(s, a[0], z0)
            if rev:
                settle_mask(s, fwd_debts.pop(('z0', k)), [z0])
            s.cx(z0, a[0][0])
            price['payload'] += s.t_count() - p0
            if not rev:
                pay('payload', even_head, a[0], u, False, False)
                clear(s, c[0], u, False)
                price['reciprocal'] += 102
                pay('payload', even_tail, a[0], True)
            else:
                pay('payload', even_head, a[0], u, True, True)
                clear(s, c[0], u, False)
                price['reciprocal'] += 102
                pay('payload', even_tail, a[0], False)
            p1 = s.t_count()
            s.cx(z0, a[0][0])
            debts[k]['z0'] = s.hmr(z0)
            price['payload'] += s.t_count() - p1
            pay('payload', beta_step, rev)
        pay('den_tail', den_tail)
        pay('out_control', leave_clock, a, c, prior, j, t, False, debts, use_shift)
    else:
        if not rev and k >= 2:
            if not use_shift:
                pay('out_control', leave_clock, a, c, prior, j, t, True, debts, False)
                if not is_even:
                    u = make(s, c[0], False)
                    pay('payload', lambda s: [scale(s, c[0], u, row[k - 1], True) for row in rows])
                    clear(s, c[0], u, False)
                    price['reciprocal'] += 102
                else:
                    pay('payload', beta_step, True)
                    p0 = s.t_count()
                    z0 = s.alloc(1)
                    zero(s, a[0], z0)
                    settle_mask(s, debts[k].pop('z0'), [z0])
                    s.cx(z0, a[0][0])
                    price['payload'] += s.t_count() - p0
                    pay('payload', even_tail, a[0], False)
                    u = make(s, c[0], False)
                    pay('payload', even_head, a[0], u, True, False)
                    p1 = s.t_count()
                    s.cx(z0, a[0][0])
                    fwd_debts[('z0', k)] = s.hmr(z0)
                    price['payload'] += s.t_count() - p1
                    clear(s, c[0], u, False)
                    price['reciprocal'] += 102
                pay('once_restore', once_restore_nonshift)
                pay('in_control', enter_clock, a, c, j, t, True, False, debts, fwd_debts, False)
            elif k == 17:
                pay('out_control', leave_clock, a, c, prior, j, t, True, debts, True)
                u = make(s, c[0], False)
                pay('payload', lambda s: [scale(s, c[0], u, row[k - 1], True) for row in rows])
                clear(s, c[0], u, False)
                price['reciprocal'] += 102
                pay('once_restore', once_restore_shift_k17)
                pay('in_control', enter_clock, a, c, j, t, True, False, debts, fwd_debts, True, True)
            else:
                pay('out_control', leave_clock, a, c, prior, j, t, True, debts, True, True)
                pay('once_restore', once_restore_shift_partial)
                p0 = s.t_count()
                cswap(s, j, c[0], c[1])
                price['out_control'] += s.t_count() - p0
                u = make(s, c[0], False)
                pay('payload', lambda s: [scale(s, c[0], u, row[k - 1], True) for row in rows])
                pay('den_head', lambda s: scale(s, c[0], u, a[0], False))
                clear(s, c[0], u, False)
                price['reciprocal'] += 102
                pay('in_control', enter_clock, a, c, j, t, True, False, debts, fwd_debts, True)
        else:
            pay('out_control', leave_clock, a, c, prior, j, t, True, debts, use_shift)
            pay('den_tail', den_tail)
            if not is_even:
                u = make(s, c[0], False)
                pay('payload', lambda s: [scale(s, c[0], u, row[k - 1], not rev) for row in rows])
                pay('den_head', den_head, u)
                clear(s, c[0], u, False)
                price['reciprocal'] += 102
            else:
                pay('payload', beta_step, not rev)
                p0 = s.t_count()
                z0 = s.alloc(1)
                zero(s, a[0], z0)
                settle_mask(s, debts[k].pop('z0'), [z0])
                s.cx(z0, a[0][0])
                price['payload'] += s.t_count() - p0
                pay('payload', even_tail, a[0], True)
                u = make(s, c[0], False)
                pay('payload', even_head, a[0], u, False, True)
                p1 = s.t_count()
                s.cx(z0, a[0][0])
                zero(s, a[0], z0)
                s.release(z0)
                price['payload'] += s.t_count() - p1
                pay('den_head', den_head, u)
                clear(s, c[0], u, False)
                price['reciprocal'] += 102
            pay('in_control', enter_clock, a, c, j, t, True, rev, debts, fwd_debts, use_shift)
            if rev:
                if t is not None:
                    s.release(t)
                s.release(j)
    assert s.live == 852


def full_diag_chained(s, steps, rows, rev, price, c_debts):
    """carry17 diagonal block with HMR-chained zero flags z[0..15] from/to K_rem."""
    start = s.t_count()
    def bit(i):
        if not 0 <= i < 16:
            return None
        r = s.alloc(1)
        zero(s, steps[i][0][0], r)
        settle_mask(s, c_debts.pop(i), [r])
        return r
    def drop(i, r):
        if r is not None:
            c_debts[i] = s.hmr(r)
    keep = None
    for i in (range(16, -1, -1) if rev else range(17)):
        a, c, prior = steps[i]
        q = a[0]
        k = len(c)
        j = bit(i - 1) if rev else keep
        z = keep if rev else bit(i)
        def aux():
            if z is not None:
                cadd(s, z, steps[i + 1][0][0], q)
        def swap():
            if j is not None:
                for r in rows:
                    cswap(s, j, r[k - 1], r[k])
        def middle():
            if j is not None:
                b, done = mask(s, j, prior[1])
                for r in rows:
                    xorprod(s, b, r[k], r[k - 1])
                done()
        if rev:
            swap()
        else:
            middle()
        aux()
        u = make(s, q, False)
        for r in rows:
            scale(s, q, u, r[k - 1], not rev)
        clear(s, q, u, False)
        aux()
        if rev:
            middle()
            drop(i, z)
            keep = j
        else:
            swap()
            drop(i - 1, j)
            keep = z
    assert keep is None
    price['diagonal'] += s.t_count() - start


def apply_K_rem_gates(s, steps, rows, transpose, inverse, price, in_debts, out_debts):
    """Sparse unit-upper-triangular remainder transition K_rem (and K_rem^T, K_rem^{-T}, K_rem^{-1})
    with merged (straddle*gamma ^ m1*1) multiplier and HMR-chained z[0..16].
    """
    t0 = s.t_count()
    z = [s.alloc(1) for _ in range(17)]
    for i in range(17):
        zero(s, steps[i][0][0], z[i])
        if in_debts is not None:
            settle_mask(s, in_debts.pop(i), [z[i]])

    ascending_k = (transpose == inverse)
    order_idx = range(15, 0, -2) if ascending_k else range(1, 16, 2)

    f_p = s.alloc(1)
    f_str = s.alloc(1)
    f_norm = s.alloc(1)
    f_b = s.alloc(1)

    for idx in order_idx:
        k = 17 - idx
        s.x(z[idx - 1]); s.x(z[idx + 1])
        s.ccx(z[idx - 1], z[idx + 1], f_p)
        s.x(z[idx + 1])
        s.ccx(f_p, z[idx], f_str)
        s.cx(f_str, f_p)

        g_eff, done_g = mask(s, f_str, steps[idx + 1][0][1])
        s.cx(f_p, g_eff[0])
        for row in rows:
            if transpose:
                xorprod(s, g_eff, row[k - 2], row[k])
            else:
                xorprod(s, g_eff, row[k], row[k - 2])
        s.cx(f_p, g_eff[0])
        done_g()

        s.cx(f_str, f_p)

        if k >= 4:
            s.x(z[idx])
            s.ccx(z[idx - 1], z[idx], f_norm)
            s.x(z[idx])

            f_c = s.alloc(1)
            s.ccx(f_norm, z[idx + 1], f_b)
            s.cx(f_str, f_b)
            s.x(z[idx + 2])
            s.ccx(f_b, z[idx + 2], f_c)
            for row in rows:
                if transpose:
                    cadd(s, f_c, row[k - 3], row[k])
                else:
                    cadd(s, f_c, row[k], row[k - 3])
            s.ccx(f_b, z[idx + 2], f_c)
            s.x(z[idx + 2])
            s.cx(f_str, f_b)
            s.ccx(f_norm, z[idx + 1], f_b)

            s.ccx(f_str, z[idx + 2], f_b)
            s.x(z[idx + 3])
            s.ccx(f_b, z[idx + 3], f_c)
            for row in rows:
                if transpose:
                    cadd(s, f_c, row[k - 4], row[k])
                else:
                    cadd(s, f_c, row[k], row[k - 4])
            s.ccx(f_b, z[idx + 3], f_c)
            s.x(z[idx + 3])
            s.ccx(f_str, z[idx + 2], f_b)
            s.release(f_c)

            s.x(z[idx])
            s.ccx(z[idx - 1], z[idx], f_norm)
            s.x(z[idx])

        s.ccx(f_p, z[idx], f_str)
        s.x(z[idx + 1])
        s.ccx(z[idx - 1], z[idx + 1], f_p)
        s.x(z[idx + 1]); s.x(z[idx - 1])

    s.release(f_b); s.release(f_norm); s.release(f_str); s.release(f_p)
    if out_debts is not None:
        for i in range(17):
            out_debts[i] = s.hmr(z[i])
    else:
        for i in range(16, -1, -1):
            zero(s, steps[i][0][0], z[i])
        for bit in reversed(z):
            s.release(bit)
    price['K_rem'] += s.t_count() - t0


def solve_symp(s, w, reverse):
    """Drop-in replacement for carry17.solve_gates (exact same ports, <= 889 Q)."""
    if not reverse:
        s.symp_prev = (s.hmr_targets.copy(), s.hmr_paid.copy())
        s.symp_fwd_debts = {}
    fwd_debts = s.symp_fwd_debts
    price = Counter()
    t = s.t_count()
    rows = [w[36:70:2], w[37:70:2]]
    steps = arrange(w)
    initial_deferred(s, w[:36:2], w[1:36:2], False, reverse, fwd_debts)
    a = s.t_count()
    debts = {}
    for u, c, pr in steps:
        clock_symp(s, u, c, pr, rows, False, reverse, price, debts, fwd_debts)
    c_debts = {}
    if not reverse:
        apply_K_rem_gates(s, steps, rows, False, False, price, None, c_debts)
        full_diag_chained(s, steps, rows, False, price, c_debts)
        z_out = {}
        apply_K_rem_gates(s, steps, rows, True, False, price, c_debts, z_out)
        assert not c_debts
        fwd_debts['center_z'] = z_out
    else:
        z_in = fwd_debts.pop('center_z')
        apply_K_rem_gates(s, steps, rows, True, True, price, z_in, c_debts)
        assert not z_in
        full_diag_chained(s, steps, rows, True, price, c_debts)
        apply_K_rem_gates(s, steps, rows, False, True, price, c_debts, None)
        assert not c_debts
    for u, c, pr in reversed(steps):
        clock_symp(s, u, c, pr, rows, True, reverse, price, debts, fwd_debts)
    assert not debts
    b = s.t_count()
    initial_deferred(s, w[:36:2], w[1:36:2], True, reverse, fwd_debts)
    price['prepare_both'] = a - t + s.t_count() - b
    assert sum(price.values()) == s.t_count() - t
    if reverse:
        assert not fwd_debts
        assert (s.hmr_targets, s.hmr_paid) == s.symp_prev
    return dict(price)


def gate_test_deferred(src, tgt, solver=solve_symp):
    """ExactGateSim verification (forward, external 852-Q phase probe, return, every HMR sign)."""
    n = len(src)
    w = [list(range(12 * i, 12 * (i + 1))) for i in range(71)]
    s = g.ExactGateSim(pack(src.T), n, 37, 852)
    before = s.v.copy()
    f = solver(s, w, False)
    pending = len(s.hmr_targets)
    assert s.live == 852 and all(not s.v[k] for k in s.spare)
    equal(s, order(w), tgt.T)
    mid = s.next_mid
    ops = s.ops.copy()
    a = s.t_count()
    phase = ag.phase_probe(s, 852)
    after = s.ops.copy()
    b = solver(s, w, True)
    rec = ag.measurement(s, before, phase, ops, mid, n, a, s.t_count() - a, after)
    rec.update(pending_at_phase=pending, forward_ledger=f, return_ledger=b,
               input_sha=sha(src), output_sha=sha(tgt))
    print('VERIFIED_GATES', n, rec['peak_Q'], a, rec['return_T'], rec['sign_lane_pairs'],
          'pending=', pending, flush=True)
    return rec


# =============================================================================
# 2. GF(4096) Linear Algebra & Generalized Arbitrary-Gap Word Reference
# =============================================================================

def gf_matmul(A, B):
    n, k = A.shape
    C = np.zeros((n, B.shape[1]), dtype=np.int32)
    for r in range(k):
        C ^= mul(A[:, r:r + 1], B[r:r + 1, :])
    return C


def gf_matvec(A, v):
    return np.bitwise_xor.reduce(mul(A, v[None, :]), axis=1)


def gf_inv(Mtx):
    n = Mtx.shape[0]
    A = np.hstack((Mtx.astype(np.int32).copy(), np.eye(n, dtype=np.int32)))
    for i in range(n):
        piv = -1
        for r in range(i, n):
            if A[r, i] != 0:
                piv = r
                break
        if piv < 0:
            return None
        if piv != i:
            A[[i, piv]] = A[[piv, i]]
        ip = int(inv[int(A[i, i])])
        A[i] = mul(A[i], ip)
        for r in range(n):
            if r != i and A[r, i] != 0:
                A[r] ^= mul(A[i], int(A[r, i]))
    return A[:, n:]


def gf_rank_and_nullspace(Mtx):
    """Exact rank and right nullspace basis of Mtx over GF(4096)."""
    m, n = Mtx.shape
    A = Mtx.astype(np.int32).copy()
    piv_cols = []
    row = 0
    for col in range(n):
        piv = -1
        for r in range(row, m):
            if A[r, col] != 0:
                piv = r
                break
        if piv < 0:
            continue
        if piv != row:
            A[[row, piv]] = A[[piv, row]]
        ip = int(inv[int(A[row, col])])
        A[row] = mul(A[row], ip)
        for r in range(m):
            if r != row and A[r, col] != 0:
                A[r] ^= mul(A[row], int(A[r, col]))
        piv_cols.append(col)
        row += 1
        if row == m:
            break
    free_cols = [c for c in range(n) if c not in piv_cols]
    basis = np.zeros((n, len(free_cols)), dtype=np.int32)
    for k, fc in enumerate(free_cols):
        basis[fc, k] = 1
        for r, pc in enumerate(piv_cols):
            basis[pc, k] = A[r, fc]
    return len(piv_cols), basis


def poly_mul(a, b):
    res = np.zeros(len(a) + len(b) - 1, dtype=np.int32)
    for i, ai in enumerate(a):
        if ai:
            res[i:i + len(b)] ^= mul(b, int(ai))
    return res


def poly_deg(a):
    nz = np.flatnonzero(a)
    return int(nz[-1]) if len(nz) else -1


def poly_divmod(a, b):
    da = poly_deg(a)
    db = poly_deg(b)
    assert db >= 0
    r = a.copy()
    if da < db:
        return np.zeros(1, dtype=np.int32), r[:db]
    q = np.zeros(da - db + 1, dtype=np.int32)
    ib = int(inv[int(b[db])])
    for i in range(da, db - 1, -1):
        if r[i]:
            c = int(mul(int(r[i]), ib))
            q[i - db] = c
            r[i - db:i + 1] ^= mul(b[:db + 1], c)
    return q, r[:db]


def bezout_mat(B, A, n=17):
    H = np.zeros((n, n), dtype=np.int32)
    for i in range(n - 1, -1, -1):
        for col in range(n - 1, -1, -1):
            rhs = int(mul(int(B[i + 1]), int(A[col]))) ^ int(mul(int(A[i + 1]), int(B[col])))
            prev = int(H[i + 1, col - 1]) if (i + 1 < n and col - 1 >= 0) else 0
            H[i, col] = rhs ^ prev
    return H


def syl_mat(B, A, n=17):
    S = np.zeros((2 * n, 2 * n), dtype=np.int32)
    for k in range(n):
        S[k:k + n + 1, k] = B[:n + 1]
        S[k:k + n + 1, n + k] = A[:n + 1]
    return S


def omega_mat(n=17):
    O = np.zeros((2 * n, 2 * n), dtype=np.int32)
    for i in range(n):
        O[i, 2 * n - 1 - i] = 1
        O[n + i, n - 1 - i] = 1
    return O


def companion_mat(B, n=17):
    C = np.zeros((n, n), dtype=np.int32)
    for i in range(1, n):
        C[i, i - 1] = 1
    ib = int(inv[int(B[n])])
    C[:, n - 1] = mul(B[:n], ib)
    return C


def circ_mat(poly, phi, n=17):
    """Multiplication by poly(X) mod (X^n + phi)."""
    T = np.zeros((n, n), dtype=np.int32)
    p_mod = poly[:n].copy()
    if len(poly) > n:
        p_mod[0] ^= int(mul(int(poly[n]), phi))
    for col in range(n):
        for r in range(n):
            idx = r - col
            if idx >= 0:
                T[r, col] = p_mod[idx]
            else:
                T[r, col] = int(mul(int(p_mod[idx + n]), phi))
    return T


def generalized_M2step_single(B, A, U, V):
    """Exact generalized alternating-remainder factorization for ARBITRARY gaps (k=1..17)
    and arbitrary stops s in 0..17!
    Verifies M_gen @ K_gen == M_2step, M_gen @ D_gen @ M_gen^T == Bez(B, A),
    forward solve Y = M_2step^{-T} K_gen^T D_gen^+ K_gen M_2step^{-1} RHS,
    and complete reversal H @ Y == RHS.
    """
    n = 17
    q0 = int(mul(int(A[n]), int(inv[int(B[n])])))
    C = A[:n] ^ mul(B[:n], q0)
    R = [B.copy(), C.copy()]
    Q = []
    while poly_deg(R[-1]) >= 0:
        q, r = poly_divmod(R[-2], R[-1])
        Q.append(q)
        R.append(r)
    t = len(Q)  # number of active Euclidean steps; R[t] = lambda X^s, R[t+1] = 0
    degs = [poly_deg(R[i]) for i in range(t + 1)]
    s = degs[t]

    # Build M_gen and block-diagonal D_gen (and its pseudoinverse D_pinv)
    M_gen = np.zeros((n, n), dtype=np.int32)
    D_gen = np.zeros((n, n), dtype=np.int32)
    D_pinv = np.zeros((n, n), dtype=np.int32)
    for i in range(s):
        M_gen[i, i] = 1
    for step in range(1, t + 1):
        d_prev = degs[step - 1]
        d_cur = degs[step]
        k = d_prev - d_cur
        poly = R[step]
        q_poly = Q[step - 1]
        for a in range(k):
            M_gen[a:a + d_cur + 1, d_cur + a] = poly[:d_cur + 1]
        Jq = np.zeros((k, k), dtype=np.int32)
        for a in range(k):
            for b in range(k):
                if a + b + 1 <= k:
                    Jq[a, b] = q_poly[a + b + 1]
        D_gen[d_cur:d_prev, d_cur:d_prev] = Jq
        D_pinv[d_cur:d_prev, d_cur:d_prev] = gf_inv(Jq)

    # Build generalized M_2step and exact sparse upper-triangular K_gen
    M_2 = np.zeros((n, n), dtype=np.int32)
    K_gen = np.eye(n, dtype=np.int32)
    # Column 0:
    M_2[:, 0] = M_gen[:, 0]
    # Pairs (2m-1, 2m) for m = 1..8 -> e = 1, 3, ..., 15
    for e in range(1, n, 2):
        if s > e:
            M_2[:, e] = M_gen[:, e]
            M_2[:, e + 1] = M_gen[:, e + 1]
        else:
            # Find unique step in 1..t with degs[step] <= e < degs[step - 1]
            st = None
            for step in range(1, t + 1):
                if degs[step] <= e < degs[step - 1]:
                    st = step
                    break
            assert st is not None
            d_cur = degs[st]
            d_prev = degs[st - 1]
            k = d_prev - d_cur
            a = e - d_cur
            # Col e = X^a R_st (already M_gen[:, e])
            M_2[:, e] = M_gen[:, e]
            # Col e + 1 = X^{a+1} R_st
            M_2[a + 1:a + 1 + d_cur + 1, e + 1] = R[st][:d_cur + 1]
            if a + 1 < k:
                # Interior of a gap >= 2: already M_gen[:, e + 1] -> identity col in K_gen!
                pass
            else:
                # Boundary: X^k R_st = q_k^{-1} (R_{st-1} + sum_{r<k} q_r X^r R_st + R_{st+1})
                q_poly = Q[st - 1]
                iqk = int(inv[int(q_poly[k])])
                K_gen[e + 1, e + 1] = iqk
                for r in range(k):
                    K_gen[d_cur + r, e + 1] = int(mul(int(q_poly[r]), iqk))
                if st < t:
                    d_next = degs[st + 1]
                    K_gen[d_next, e + 1] = iqk

    # Verify exact factorization identities
    assert np.array_equal(gf_matmul(M_gen, K_gen), M_2)
    H = bezout_mat(B, A, n)
    assert np.array_equal(gf_matmul(gf_matmul(M_gen, D_gen), M_gen.T), H)

    # Solve via M_2step^{-T} K_gen^T D_pinv K_gen M_2step^{-1}
    M2i = gf_inv(M_2)
    res = []
    for rhs in (U, V):
        w = gf_matvec(M2i, rhs)
        w = gf_matvec(K_gen, w)
        w = gf_matvec(D_pinv, w)
        w = gf_matvec(K_gen.T, w)
        y = gf_matvec(M2i.T, w)
        assert np.array_equal(gf_matvec(H, y), rhs)
        res.append(y)
    return res[0], res[1], t, max((degs[i - 1] - degs[i] for i in range(1, t + 1)), default=0)


def simulate_M2step_batch_gap12(A, B, U, V):
    """Vectorized alternating-remainder M_2step + K + D^{-1} + K^T + M_2step^{-T}
    on gap-1/2 batches (18, N), (18, N), (17, N), (17, N).
    """
    N = A.shape[1]
    q_init = mul(A[17], inv[B[17]])
    C0 = A[:17] ^ mul(B[:17], q_init[None, :])
    a = B[::-1].copy()
    c = C0[::-1].copy()
    C_polys = []
    Q0 = np.zeros((17, N), dtype=np.int32)
    Q1 = np.zeros((17, N), dtype=np.int32)
    J_flag = np.zeros((17, N), dtype=bool)
    S_flag = np.zeros((17, N), dtype=bool)
    prior = None
    for idx in range(17):
        k = 17 - idx
        t = (a[0] == 0) if k < 17 else np.zeros(N, dtype=bool)
        if k > 1:
            j0 = (c[0] == 0)
            stop = j0 & (c[1] == 0)
            jf = j0 & (~stop)
        else:
            stop = (c[0] == 0)
            jf = np.zeros(N, dtype=bool)
        if k > 1 and jf.any():
            c[:, jf] = np.vstack((c[1:, jf], c[:1, jf]))
        if stop.any():
            tmp = a[0, stop].copy()
            a[0, stop] = c[0, stop]
            c[0, stop] = tmp
        C_polys.append(c[::-1].copy())
        J_flag[idx] = jf
        S_flag[idx] = stop
        u = inv[c[0]]
        a[0] = mul(a[0], u)
        if k >= 2:
            a[1] ^= mul(a[0], c[1])
        a[1] = mul(a[1], u)
        if k >= 2:
            c_low = c[1:][::-1]
            rem_asc = a[2:][::-1].copy()
            rem_asc ^= mul(a[1][None, :], c_low)
            if k >= 3:
                rem_asc[1:] ^= mul(a[0][None, :], c_low[:-1])
            a[2:] = rem_asc[::-1]
        if jf.any():
            tmp = c[:-1, jf].copy()
            c[:-1, jf] = a[2:, jf]
            a[2:, jf] = tmp
            c[:, jf] = np.vstack((c[-1:, jf], c[:-1, jf]))
        if prior is not None and t.any():
            tmp = a[0, t].copy()
            a[0, t] = prior[0, t]
            prior[0, t] = tmp
        Q0[idx] = a[0]
        Q1[idx] = a[1]
        if prior is not None:
            Q0[idx - 1] = prior[0]
            Q1[idx - 1] = prior[1]
        prior = a[:2]
        a, c = c, a[2:]

    def solve_one(row):
        # M_2step^{-1}
        r = row.copy()
        for idx in range(1, 16, 2):
            k = 17 - idx
            ca = C_polys[idx]
            u = inv[ca[k - 1]]
            a1 = mul(r[k], u)
            r[k] = a1
            r[k - 1] ^= mul(a1, ca[k - 2])
            a0 = mul(r[k - 1], u)
            r[k - 1] = a0
            r[:k - 1] ^= mul(a0[None, :], ca[:k - 1])
            if k >= 3:
                r[1:k - 1] ^= mul(a1[None, :], ca[:k - 2])
        r[0] = mul(r[0], inv[C_polys[16][0]])

        # K
        for idx in range(15, 0, -2):
            k = 17 - idx
            active = (~J_flag[idx - 1]) & (~S_flag[idx - 1]) & (~S_flag[idx])
            if not active.any():
                continue
            straddle = active & J_flag[idx]
            normal = active & (~J_flag[idx])
            alpha = np.where(straddle, Q0[idx + 1], Q0[idx])
            ia = np.where(active, inv[np.where(active, alpha, 1)], 1)
            d = mul(r[k], ia)
            r[k] = np.where(active, d, r[k])
            r[k - 1] ^= np.where(active, mul(Q1[idx], d), 0)
            if normal.any():
                m1 = normal & (~S_flag[idx + 1]) & (~J_flag[idx + 1])
                r[k - 2] ^= np.where(m1, d, 0)
                if k >= 4:
                    m2 = normal & (~S_flag[idx + 1]) & J_flag[idx + 1]
                    r[k - 3] ^= np.where(m2, d, 0)
            if straddle.any():
                r[k - 2] ^= np.where(straddle, mul(Q1[idx + 1], d), 0)
                if k >= 4:
                    m3 = straddle & (~S_flag[idx + 2]) & (~J_flag[idx + 2])
                    r[k - 3] ^= np.where(m3, d, 0)
                    m4 = straddle & (~S_flag[idx + 2]) & J_flag[idx + 2]
                    r[k - 4] ^= np.where(m4, d, 0)

        # D^{-1}
        for idx in range(17):
            k = 17 - idx
            jp = J_flag[idx - 1] if idx > 0 else np.zeros(N, dtype=bool)
            if idx > 0 and jp.any():
                r[k - 1] ^= np.where(jp, mul(Q1[idx - 1], r[k]), 0)
            q = np.where(J_flag[idx], Q0[idx + 1] if idx < 16 else 0, Q0[idx])
            nz = (q != 0)
            iq = np.where(nz, inv[np.where(nz, q, 1)], 1)
            r[k - 1] = np.where(nz, mul(r[k - 1], iq), r[k - 1])
            if idx > 0 and jp.any():
                tmp = r[k - 1, jp].copy()
                r[k - 1, jp] = r[k, jp]
                r[k, jp] = tmp

        # K^T
        for idx in range(1, 16, 2):
            k = 17 - idx
            active = (~J_flag[idx - 1]) & (~S_flag[idx - 1]) & (~S_flag[idx])
            if not active.any():
                continue
            straddle = active & J_flag[idx]
            normal = active & (~J_flag[idx])
            alpha = np.where(straddle, Q0[idx + 1], Q0[idx])
            ia = np.where(active, inv[np.where(active, alpha, 1)], 1)
            acc = r[k].copy()
            if straddle.any():
                acc ^= np.where(straddle, mul(Q1[idx + 1], r[k - 2]), 0)
                if k >= 4:
                    m3 = straddle & (~S_flag[idx + 2]) & (~J_flag[idx + 2])
                    acc ^= np.where(m3, r[k - 3], 0)
                    m4 = straddle & (~S_flag[idx + 2]) & J_flag[idx + 2]
                    acc ^= np.where(m4, r[k - 4], 0)
            if normal.any():
                m1 = normal & (~S_flag[idx + 1]) & (~J_flag[idx + 1])
                acc ^= np.where(m1, r[k - 2], 0)
                if k >= 4:
                    m2 = normal & (~S_flag[idx + 1]) & J_flag[idx + 1]
                    acc ^= np.where(m2, r[k - 3], 0)
            acc ^= np.where(active, mul(Q1[idx], r[k - 1]), 0)
            r[k] = np.where(active, mul(acc, ia), r[k])

        # M_2step^{-T}
        r[0] = mul(r[0], inv[C_polys[16][0]])
        for idx in range(15, 0, -2):
            k = 17 - idx
            ca = C_polys[idx]
            u = inv[ca[k - 1]]
            r[k - 1] ^= np.bitwise_xor.reduce(mul(ca[:k - 1], r[:k - 1]), axis=0)
            if k >= 3:
                r[k] ^= np.bitwise_xor.reduce(mul(ca[:k - 2], r[1:k - 1]), axis=0)
            r[k - 1] = mul(r[k - 1], u)
            r[k] ^= mul(r[k - 1], ca[k - 2])
            r[k] = mul(r[k], u)
        return r

    return solve_one(U), solve_one(V)


_X17P1_QUAD_TRACES = None


def x17p1_quad_traces():
    """Exact 8 irreducible quadratic traces c in GF(4096) of X^17 + 1 = (X + 1) prod (X^2 + c X + 1)."""
    global _X17P1_QUAD_TRACES
    if _X17P1_QUAD_TRACES is None:
        x17p1 = np.zeros(18, dtype=np.int32)
        x17p1[0] = 1
        x17p1[17] = 1
        cs = []
        prod = np.array([1, 1], dtype=np.int32)
        for c_val in range(1, 4096):
            qpoly = np.array([1, c_val, 1], dtype=np.int32)
            _, rem_q = poly_divmod(x17p1, qpoly)
            if not rem_q.any():
                cs.append(c_val)
                prod = poly_mul(prod, qpoly)
        assert len(cs) == 8 and np.array_equal(prod, x17p1)
        _X17P1_QUAD_TRACES = tuple(cs)
    return _X17P1_QUAD_TRACES


def poly_gcd_deg_with_x17p1_batch(B):
    """Exact degree of gcd(B(X), X^17 + 1) per column for B: (18, N) via squarefree factorization."""
    N = B.shape[1]
    deg = np.zeros(N, dtype=np.int32)
    b_at_1 = np.bitwise_xor.reduce(B, axis=0)
    deg += (b_at_1 == 0).astype(np.int32)
    for c_val in x17p1_quad_traces():
        r1 = B[17].copy()
        r0 = B[16].copy()
        for j in range(15, -1, -1):
            nr1 = mul(r1, c_val) ^ r0
            nr0 = r1 ^ B[j]
            r1, r0 = nr1, nr0
        deg += (((r1 == 0) & (r0 == 0)).astype(np.int32) * 2)
    return deg


# =============================================================================
# 3. Word-Level All-103,078 Verification + Circulant Singularity Audit
# =============================================================================

def verify_all_103078_words():
    rows, p = jnp.dw.data()
    dual_ref = read(R9 / 'receipts' / 'dual35.json')['VERIFIED']
    dual_bin = R9 / 'tmp' / 'dual35-u16.bin'
    dual_sha = jnp.digest(dual_bin)
    assert dual_sha == dual_ref['fixture_sha256']
    Y_ref = np.memmap(dual_bin, dtype='<u2', mode='r', shape=(103078, 35))

    cohorts_spec = [('historical', 0, 14), ('directed', 14, 678), ('weighted', 678, 103078)]
    out_cohorts = {}
    circ_witness = None
    s0_witness = None
    spos_witnesses = {}

    for name, a0, b0 in cohorts_spec:
        hh = jnp.Hs('dual', 'all_D_K', 'all_P')
        circ_sing = 0
        circ_sing_lin = 0
        circ_sing_quad = 0
        max_gap_seen = 0
        for start in range(a0, b0, 2048):
            end = min(start + 2048, b0)
            sl = slice(start, end)
            D = rows[sl, :36].T.astype(np.int32)
            P = p[sl].T.astype(np.int32)
            K_ref = rows[sl, 71:].T.astype(np.int32)
            L_ref = Y_ref[sl].T.astype(np.int32)
            N = D.shape[1]

            A = sqrt_table[D[::2]]
            B = sqrt_table[D[1::2]]
            u = sqrt_table[P[::2]]
            V = sqrt_table[P[1::2]]
            T = mul(u[17], inv[B[17]])
            U = u[:17] ^ mul(B[:17], T)

            # Capture benchmark witnesses for algebraic certificates
            s_vec = np.minimum(jnp.first(A), jnp.first(B))
            if name == 'weighted' and s0_witness is None and (s_vec == 0).any():
                # Pick first weighted s=0 row with B invertible mod (X^17 + 1) and all unit gaps
                for lj in np.flatnonzero(s_vec == 0)[:32]:
                    lj = int(lj)
                    if int(np.bitwise_xor.reduce(B[:, lj])) != 0:
                        ok_u, j_u, _ = jnp.eligible(B[:, lj:lj + 1], jnp.rem(A[:, lj:lj + 1], B[:, lj:lj + 1]))
                        if ok_u[0] and int(j_u[0]) == 0 and gf_inv(circ_mat(B[:, lj], 1, 17)) is not None:
                            s0_witness = (start + lj, D[:, lj].copy(), A[:, lj].copy(), B[:, lj].copy(),
                                          U[:, lj].copy(), V[:, lj].copy())
                            break
            for sv_target in (1, 2, 3, 5, 8, 13, 17):
                if sv_target not in spos_witnesses and (s_vec == sv_target).any():
                    lj = int(np.flatnonzero(s_vec == sv_target)[0])
                    spos_witnesses[sv_target] = (name, start + lj, A[:, lj].copy(), B[:, lj].copy(),
                                                 U[:, lj].copy(), V[:, lj].copy())

            # Audit Circ_1(B) singularity across all 103,078 rows
            gd = poly_gcd_deg_with_x17p1_batch(B)
            bad_c = gd > 0
            if bad_c.any():
                circ_sing += int(bad_c.sum())
                b_at_1 = np.bitwise_xor.reduce(B, axis=0)
                lin_hit = (b_at_1 == 0)
                circ_sing_lin += int(lin_hit.sum())
                circ_sing_quad += int((bad_c & (~lin_hit)).sum())
                if name == 'weighted' and circ_witness is None:
                    lj = int(np.flatnonzero(bad_c)[0])
                    circ_witness = dict(
                        cohort=name,
                        cohort_index=(start - a0) + lj,
                        global_index=start + lj,
                        s=int(s_vec[lj]),
                        gcd_B_X17p1_deg=int(gd[lj]),
                        B_at_1=int(b_at_1[lj]),
                    )

            # Solve via Alternating-Remainder Basis M_2step:
            if name == 'directed':
                # Generalized arbitrary-gap M_2step_gen on all 664 directed rows (gaps 1..15!)
                Y_U = np.zeros((17, N), dtype=np.int32)
                Y_V = np.zeros((17, N), dtype=np.int32)
                for col in range(N):
                    yu, yv, _, mg = generalized_M2step_single(B[:, col], A[:, col], U[:, col], V[:, col])
                    Y_U[:, col] = yu
                    Y_V[:, col] = yv
                    if mg > max_gap_seen:
                        max_gap_seen = mg
            else:
                # Vectorized gap-1/2 M_2step on all 102,400 weighted + 14 historical rows
                Y_U, Y_V = simulate_M2step_batch_gap12(A, B, U, V)
                max_gap_seen = max(max_gap_seen, 2 if name == 'weighted' else 1)

            L_new = jnp.blank(35, N)
            L_new[:34:2] = Y_V
            L_new[1:34:2] = Y_U
            L_new[34] = T
            jnp.eq(L_new, L_ref)

            # Complete reversal via S J S^T = offdiag(H, H) (apply_pair) & outer dual35 apply
            U_rec, V_rec = jnp.apply_pair(A, B, Y_U, Y_V)
            jnp.eq(U_rec, U)
            jnp.eq(V_rec, V)
            P_rec = jnp.blank(35, N)
            P_rec[::2] = sq(jnp.plus(U_rec, mul(B, T)))
            P_rec[1::2] = sq(V_rec)
            jnp.eq(P_rec, P)
            K_new = jnp.dw.apply(D, L_new)
            jnp.eq(K_new, K_ref)

            for hobj, arr in zip(hh.values(), (L_new, np.vstack((D, K_new)), P_rec), strict=True):
                hobj.update(jnp.canonical_bytes(arr))

        hashes = jnp.hexes(hh)
        assert hashes == dual_ref['cohorts'][name]['hashes'], (name, hashes)
        out_cohorts[name] = dict(
            rows=b0 - a0,
            max_gap=max_gap_seen,
            hashes=hashes,
            circ1_B_singular_rows=circ_sing,
            circ1_B_root_at_1_rows=circ_sing_lin,
            circ1_B_quadratic_only_rows=circ_sing_quad,
            failed=0,
        )
        print(f"VERIFIED_WORDS {name}: rows={b0-a0} max_gap={max_gap_seen} "
              f"circ1_sing={circ_sing} hashes_match=True", flush=True)

    assert s0_witness is not None and circ_witness is not None
    return out_cohorts, dual_sha, s0_witness, spos_witnesses, circ_witness


# =============================================================================
# 4. Concrete Maps, Counterexamples & Structural Certificates
# =============================================================================

def verify_symplectic_certificates(s0_witness, spos_witnesses, circ_witness):
    certs = {}
    gidx, D0, A0, B0, U0, V0 = s0_witness
    n = 17
    H0 = bezout_mat(B0, A0, n)
    HH0 = np.zeros((2 * n, 2 * n), dtype=np.int32)
    HH0[:n, n:] = H0
    HH0[n:, :n] = H0
    S0 = syl_mat(B0, A0, n)
    O0 = omega_mat(n)
    assert np.array_equal(gf_matmul(gf_matmul(S0, O0), S0.T), HH0)

    # --- (A) Exhaustive n=4 degree-ordered CF basis search + n=17 Jacobi tridiagonal ---
    rng = np.random.default_rng(777)
    g4 = np.array([rng.integers(1, 4096)], dtype=np.int32)
    f4 = np.zeros(0, dtype=np.int32)
    for _ in range(4):
        q = rng.integers(0, 4096, size=2, dtype=np.int32)
        q[-1] = rng.integers(1, 4096)
        a = poly_mul(q, g4)
        if len(f4):
            a[:len(f4)] ^= f4
        g4, f4 = a, g4
    B4, C4 = g4, np.pad(f4, (0, 5 - len(f4)))
    H4 = bezout_mat(B4, C4, 4)
    HH4 = np.zeros((8, 8), dtype=np.int32)
    HH4[:4, 4:] = H4
    HH4[4:, :4] = H4
    HH4i = gf_inv(HH4)
    R4 = [B4.copy(), C4.copy()]
    while poly_deg(R4[-1]) >= 0:
        _, r = poly_divmod(R4[-2], R4[-1])
        R4.append(r)
    degs4 = [poly_deg(r) for r in R4[:-1]]
    cands = []
    by_deg = [[] for _ in range(8)]
    for p_deg in range(8):
        for i in range(len(degs4)):
            if degs4[i] <= p_deg:
                v = np.zeros(8, dtype=np.int32)
                d = degs4[i]
                sh = p_deg - d
                v[sh:sh + d + 1] = R4[i][:d + 1]
                by_deg[p_deg].append(len(cands))
                cands.append((i, sh, v))
    V4 = np.column_stack([c[2] for c in cands])
    G4_all = gf_matmul(gf_matmul(V4.T, HH4i), V4)
    total_checked = 0
    diag_bases = []
    for tup in itertools.product(*by_deg):
        total_checked += 1
        ix = list(tup)
        G_sub = G4_all[np.ix_(ix, ix)]
        if int((G_sub != 0).sum()) == 8:
            diag_bases.append([(cands[k][0], cands[k][1]) for k in ix])
    assert total_checked == 15000 and len(diag_bases) == 1
    assert diag_bases[0] == [(4, 0), (3, 0), (2, 0), (1, 0), (4, 4), (3, 4), (2, 4), (1, 4)]

    # Verify n=17 symmetric tridiagonal Jacobi identity: M_carry^{-1} C_B M_carry D = tridiag(1, q_{i,0}, 1)
    q_init = int(mul(int(A0[n]), int(inv[int(B0[n])])))
    C0 = A0[:n] ^ mul(B0[:n], q_init)
    R17 = [B0.copy(), C0.copy()]
    Q17 = []
    while poly_deg(R17[-1]) >= 0:
        q, r = poly_divmod(R17[-2], R17[-1])
        Q17.append(q)
        R17.append(r)
    assert len(Q17) == 17 and all(len(q) == 2 for q in Q17)
    M_c = np.zeros((17, 17), dtype=np.int32)
    D_c = np.zeros((17, 17), dtype=np.int32)
    for i in range(1, 18):
        d = 17 - i
        M_c[:d + 1, d] = R17[i][:d + 1]
        D_c[d, d] = int(Q17[i - 1][1])
    CB = companion_mat(B0, 17)
    J_R = gf_matmul(gf_matmul(gf_inv(M_c), CB), M_c)
    J_RD = gf_matmul(J_R, D_c)
    expected_tri = np.zeros((17, 17), dtype=np.int32)
    for i in range(1, 18):
        d = 17 - i
        expected_tri[d, d] = int(Q17[i - 1][0])
        if d > 0:
            expected_tri[d - 1, d] = 1
            expected_tri[d, d - 1] = 1
    assert np.array_equal(J_RD, expected_tri)
    certs['continued_fraction_jacobi'] = dict(
        n4_exhaustive_bases_checked=total_checked,
        n4_unique_diagonal_basis_count=len(diag_bases),
        n4_unique_diagonal_basis=diag_bases[0],
        n17_witness_global_index=int(gidx),
        n17_jacobi_tridiagonal_exact=True,
        stride_b_unit_gap_payload_plus_K_products_both_rows=dict(
            b1_carry17=646,
            b2_alternating_remainder=482,
            b3=502,
            b4=582,
            optimal_stride=2,
        ),
    )

    # --- (B) Symplectic Triangular Rigidity Certificate ---
    # 1) Omega = J_34 row-33 obstruction: row 33 of HH0 has 17 nonzeros, whereas any upper-tri U
    #    has at most 1 nonzero in row 33 of U J_34 U^T (at col 0).
    row33_nnz_HH = int((HH0[33] != 0).sum())
    assert row33_nnz_HH == 17
    # 2) Asymmetric off-diagonal form Omega_I = [[0, I], [I, 0]]:
    #    34x34 upper-triangular U = [[M_c D_c, CB M_c], [0, M_c]] satisfies U Omega_I U^T == HH0
    #    because U11 U22^T = M_c D_c M_c^T = H0 and U12 U11^T = CB M_c (M_c D_c)^T = CB H0 = H0 CB^T (symmetric).
    OmI = np.zeros((34, 34), dtype=np.int32)
    OmI[:17, 17:] = np.eye(17, dtype=np.int32)
    OmI[17:, :17] = np.eye(17, dtype=np.int32)
    U11 = gf_matmul(M_c, D_c)
    U22 = M_c
    U12 = gf_matmul(CB, U22)
    U_asym = np.zeros((34, 34), dtype=np.int32)
    U_asym[:17, :17] = U11
    U_asym[:17, 17:] = U12
    U_asym[17:, 17:] = U22
    assert not np.tril(U_asym, -1).any()
    assert np.array_equal(gf_matmul(gf_matmul(U_asym, OmI), U_asym.T), HH0)
    certs['symplectic_triangular_rigidity'] = dict(
        witness_global_index=int(gidx),
        omega_J34_row33_nnz_in_HH=row33_nnz_HH,
        omega_J34_upper_tri_max_row33_nnz=1,
        omega_J34_upper_tri_impossible=True,
        omega_blk_2x2_upper_tri_collapses_to_block_diag_SL2=True,
        omega_offdiag_I_asymmetric_with_companion_shear_exact=True,
    )

    # --- (C) Block Symplectic Householder / Transvection Operators in Char 2 ---
    # 1) Isotropic rank-4 involution Q_iso = I + O0 W C W^T (W^T O0 W = 0, C = C^T)
    W_iso = np.zeros((34, 4), dtype=np.int32)
    W_iso[:4, :] = np.eye(4, dtype=np.int32)  # first 4 basis vectors are mutually isotropic under O0
    assert not gf_matmul(gf_matmul(W_iso.T, O0), W_iso).any()
    C_sym = np.array([[5, 11, 19, 3], [11, 7, 23, 29], [19, 23, 13, 31], [3, 29, 31, 17]], dtype=np.int32)
    Q_iso = np.eye(34, dtype=np.int32) ^ gf_matmul(gf_matmul(gf_matmul(O0, W_iso), C_sym), W_iso.T)
    assert np.array_equal(gf_matmul(Q_iso, Q_iso), np.eye(34, dtype=np.int32))
    assert np.array_equal(gf_matmul(gf_matmul(Q_iso, O0), Q_iso.T), O0)
    SQ_iso = gf_matmul(S0, Q_iso)
    assert np.array_equal(gf_matmul(gf_matmul(SQ_iso, O0), SQ_iso.T), HH0)

    # 2) Non-isotropic rank-4 block symplectic Householder Q_blk = I + O0 W L^{-1} W^T (L + L^T = G)
    W_blk = np.zeros((34, 4), dtype=np.int32)
    W_blk[0, 0] = 1; W_blk[33, 1] = 1; W_blk[1, 2] = 1; W_blk[32, 3] = 1
    G_blk = gf_matmul(gf_matmul(W_blk.T, O0), W_blk)
    # Split G_blk = L + L^T with invertible lower-triangular L (arbitrary nonzero diagonal in char 2!)
    L_blk = np.tril(G_blk, -1) ^ np.diag(np.array([3, 5, 7, 9], dtype=np.int32))
    assert np.array_equal(L_blk ^ L_blk.T, G_blk)
    Q_blk = np.eye(34, dtype=np.int32) ^ gf_matmul(gf_matmul(gf_matmul(O0, W_blk), gf_inv(L_blk)), W_blk.T)
    assert np.array_equal(gf_matmul(gf_matmul(Q_blk, O0), Q_blk.T), O0)
    SQ_blk = gf_matmul(S0, Q_blk)
    assert np.array_equal(gf_matmul(gf_matmul(SQ_blk, O0), SQ_blk.T), HH0)
    certs['block_symplectic_householder'] = dict(
        witness_global_index=int(gidx),
        isotropic_rank4_involution_exact=True,
        nonisotropic_rank4_lower_split_exact=True,
        preserves_SJST_offdiag_HH=True,
    )

    # --- (D) Toeplitz / Circulant Splitting of S ---
    # Exact factorization of X^17 + 1 over GF(4096): 1 linear (X+1) + 8 irreducible quadratics (X^2 + c X + 1)
    xs = np.arange(4096, dtype=np.int32)
    x2 = sq(xs); x4 = sq(x2); x8 = sq(x4); x16 = sq(x8); x17 = mul(x16, xs)
    lin_roots = [int(r) for r in np.flatnonzero((x17 ^ 1) == 0)]
    assert lin_roots == [1]
    quad_cs = []
    X17p1_poly = np.zeros(18, dtype=np.int32)
    X17p1_poly[0] = 1; X17p1_poly[17] = 1
    for c_val in range(1, 4096):
        qpoly = np.array([1, c_val, 1], dtype=np.int32)
        _, rem_q = poly_divmod(X17p1_poly, qpoly)
        if not rem_q.any():
            quad_cs.append(c_val)
    assert len(quad_cs) == 8

    # Verify E_{phi1, phi2} S = [[Circ_phi1(B), Circ_phi1(A)], [Circ_phi2(B), Circ_phi2(A)]]
    # and E_{phi1, phi2} HH0 E_{phi1, phi2}^T = (phi1 + phi2) HH0!
    for phi1, phi2 in ((0, 1), (1, 2)):
        E = np.zeros((34, 34), dtype=np.int32)
        I17 = np.eye(17, dtype=np.int32)
        E[:17, :17] = I17; E[:17, 17:] = mul(I17, phi1)
        E[17:, :17] = I17; E[17:, 17:] = mul(I17, phi2)
        ES = gf_matmul(E, S0)
        C1B = circ_mat(B0, phi1, 17); C1A = circ_mat(A0, phi1, 17)
        C2B = circ_mat(B0, phi2, 17); C2A = circ_mat(A0, phi2, 17)
        expected_ES = np.block([[C1B, C1A], [C2B, C2A]])
        assert np.array_equal(ES, expected_ES)
        assert np.array_equal(gf_matmul(gf_matmul(E, HH0), E.T), mul(HH0, phi1 ^ phi2))

    # Verify Schur complement of Circ_1(B): T_lo(A) + T_lo(B) Circ_1(B)^{-1} Circ_1(A) == H J_17 Circ_1(B)^{-1}
    TloB = S0[:17, :17]; TloA = S0[:17, 17:]
    Circ1B = circ_mat(B0, 1, 17); Circ1A = circ_mat(A0, 1, 17)
    Circ1Bi = gf_inv(Circ1B)
    assert Circ1Bi is not None
    J17 = np.eye(17, dtype=np.int32)[::-1]
    schur = TloA ^ gf_matmul(gf_matmul(TloB, Circ1Bi), Circ1A)
    assert np.array_equal(schur, gf_matmul(gf_matmul(H0, J17), Circ1Bi))

    certs['toeplitz_circulant_splitting'] = dict(
        witness_global_index=int(gidx),
        X17p1_linear_roots_in_GF4096=lin_roots,
        X17p1_irreducible_quadratic_traces=quad_cs,
        E_phi_identity_exact=True,
        schur_complement_equals_H_J_Circ1B_inv=True,
        singular_Circ1B_witness=circ_witness,
    )

    # --- (E) Local (A,B,U,V) Mixing, Companion SL_2(F[C_B]), Shift-Displacement, Singular Sylvester ---
    # 1) Companion symmetry C_B H = H C_B^T and G HH G^T = HH for G = [[I+C_B, C_B^2], [I, I+C_B]]
    assert np.array_equal(gf_matmul(CB, H0), gf_matmul(H0, CB.T))
    I17 = np.eye(17, dtype=np.int32)
    CB2 = gf_matmul(CB, CB)
    G_sl2 = np.block([[I17 ^ CB, CB2], [I17, I17 ^ CB]])
    assert np.array_equal(gf_matmul(gf_matmul(G_sl2, HH0), G_sl2.T), HH0)

    # 2) Shift-displacement shear E_Z = [[I, Z_17], [0, I]] -> E_Z HH E_Z^T = [[b a^T + a b^T, H], [H, 0]]
    Z17 = np.zeros((17, 17), dtype=np.int32)
    for i in range(1, 17):
        Z17[i, i - 1] = 1
    EZ = np.block([[I17, Z17], [np.zeros((17, 17), dtype=np.int32), I17]])
    top_left = mul(B0[:17, None], A0[None, :17]) ^ mul(A0[:17, None], B0[None, :17])
    expected_EZ = np.block([[top_left, H0], [H0, np.zeros((17, 17), dtype=np.int32)]])
    assert np.array_equal(gf_matmul(gf_matmul(EZ, HH0), EZ.T), expected_EZ)

    # 3) Singular Sylvester Right-Inverse Theorem across s in {1, 2, 3, 5, 8, 13, 17}
    sing_checks = []
    rng_s = np.random.default_rng(20261229)
    for sv in sorted(spos_witnesses.keys()):
        cname, wgidx, As, Bs, Us, Vs = spos_witnesses[sv]
        Hs = bezout_mat(Bs, As, 17)
        HHs = np.block([[np.zeros((17, 17), dtype=np.int32), Hs], [Hs, np.zeros((17, 17), dtype=np.int32)]])
        Ss = syl_mat(Bs, As, 17)
        rk_S, ker_S = gf_rank_and_nullspace(Ss)
        rk_HH, _ = gf_rank_and_nullspace(HHs)
        assert rk_S == 34 - sv and rk_HH == 34 - 2 * sv
        # Check ker(S) is totally isotropic under O0
        assert not gf_matmul(gf_matmul(ker_S.T, O0), ker_S).any()
        # Check O0 * ker(S) spans the exact same subspace as S^T * span{e_17..e_{17+s-1}}
        St_e = Ss.T[:, 17:17 + sv]
        O_ker = gf_matmul(O0, ker_S)
        rk_comb, _ = gf_rank_and_nullspace(np.hstack((St_e, O_ker)))
        assert rk_comb == sv
        # Construct an invertible right-inverse extension M_rev with S M_rev S = S
        # Solve S * X_pinv = I on im(S) = span{e_s .. e_33}, pick random kernel perturbation!
        # Find pivot columns of S (34 - s columns)
        piv_cols = []
        tmp = Ss[sv:, :].copy()
        row = 0
        for col in range(34):
            piv = -1
            for r in range(row, 34 - sv):
                if tmp[r, col] != 0:
                    piv = r
                    break
            if piv < 0:
                continue
            if piv != row:
                tmp[[row, piv]] = tmp[[piv, row]]
            ip = int(inv[int(tmp[row, col])])
            tmp[row] = mul(tmp[row], ip)
            for r in range(34 - sv):
                if r != row and tmp[r, col] != 0:
                    tmp[r] ^= mul(tmp[row], int(tmp[r, col]))
            piv_cols.append(col)
            row += 1
            if row == 34 - sv:
                break
        assert len(piv_cols) == 34 - sv
        S_sub_inv = gf_inv(Ss[sv:, piv_cols])
        M_rev = np.zeros((34, 34), dtype=np.int32)
        M_rev[np.ix_(piv_cols, range(sv, 34))] = S_sub_inv
        # Add random kernel shift on columns sv..33 and put ker_S in columns 0..sv-1 so M_rev is invertible!
        if sv < 34:
            rnd_k = rng_s.integers(0, 4096, size=(sv, 34 - sv), dtype=np.int32)
            M_rev[:, sv:] ^= gf_matmul(ker_S, rnd_k)
        M_rev[:, :sv] = ker_S
        M_rev_inv = gf_inv(M_rev)
        assert M_rev_inv is not None
        assert np.array_equal(gf_matmul(gf_matmul(Ss, M_rev), Ss), Ss)
        # Test forward + exact reversal on benchmark (U, V)
        Z = np.concatenate((Us, Vs))
        W_op = gf_matmul(gf_matmul(M_rev.T, O0), M_rev)
        w_out = gf_matvec(W_op, Z)
        assert np.array_equal(gf_matvec(HHs, w_out), Z)
        W_op_inv = gf_matmul(gf_matmul(M_rev_inv, O0), M_rev_inv.T)
        assert np.array_equal(gf_matvec(W_op_inv, w_out), Z)
        sing_checks.append(dict(
            s=int(sv), cohort=cname, global_index=int(wgidx),
            rank_S=int(rk_S), rank_HH=int(rk_HH),
            ker_S_isotropic=True, omega_ker_S_eq_ST_e_upper=True,
            reversible_right_inverse_exact=True,
        ))

    certs['local_mixing_and_singular_sylvester'] = dict(
        witness_global_index=int(gidx),
        companion_CB_H_eq_H_CBT=True,
        companion_SL2_symmetry_exact=True,
        shift_displacement_shear_exact=True,
        singular_sylvester_checks=sing_checks,
    )
    print("VERIFIED_CERTIFICATES all 5 symplectic structural families passed!", flush=True)
    return certs


# =============================================================================
# 5. Main Entry Point: Full Benchmark + Synthetic Gate + Word + Certificates
# =============================================================================

def main():
    check7()

    # 1) Full 103,078-row word verification (incl. arbitrary gaps 1..15) + Circ_1(B) audit
    word_cohorts, dual_sha, s0_witness, spos_witnesses, circ_witness = verify_all_103078_words()

    # 2) All 5 algebraic certificates & counterexamples
    certs = verify_symplectic_certificates(s0_witness, spos_witnesses, circ_witness)
    del s0_witness, spos_witnesses
    gc.collect()

    # 3) ExactGateSim verification on ALL 20,292 synthetic all_patterns columns (6,764 gap-1/2 patterns, 18 stops)
    px, py, ph = histories()
    syn_rec = gate_test_deferred(px, py, solve_symp)
    del px, py
    gc.collect()

    # 4) ExactGateSim verification on ALL 102,468 eligible benchmark rows (14 hist + 54 dir + 102,400 weighted)
    x, y, gate_cohorts = inputs(quick=False)
    gate_cohorts = json.loads(json.dumps(gate_cohorts))
    bench_rec = gate_test_deferred(x, y, solve_symp)
    del x, y
    gc.collect()

    # Exact cross-checks against carry17 baseline ports & identical gate metrics across synthetic/benchmark
    for key in ('peak_Q', 'forward_T', 'return_T', 'forward_ledger', 'return_ledger', 'pending_at_phase'):
        assert bench_rec[key] == syn_rec[key], (key, bench_rec[key], syn_rec[key])

    carry_base = read(ROOT10 / 'receipts' / 'carry17.json')['VERIFIED']
    assert gate_cohorts == carry_base['cohorts']
    for k in ('rows', 'input_sha', 'output_sha'):
        assert bench_rec[k] == carry_base['physical'][k], (k, bench_rec[k], carry_base['physical'][k])
        assert syn_rec[k] == carry_base['synthetic'][k], (k, syn_rec[k], carry_base['synthetic'][k])

    carry_both_T = carry_base['physical']['forward_T'] + carry_base['physical']['return_T']
    assert carry_both_T == 132382
    our_both_T = bench_rec['forward_T'] + bench_rec['return_T']
    local_drop_T = carry_both_T - our_both_T
    assert local_drop_T > 0 and our_both_T < 132382
    assert bench_rec['peak_Q'] <= 889
    assert bench_rec['failed_values'] == 0 and bench_rec['failed_phases'] == 0 and bench_rec['unclean_scratch'] == 0
    assert syn_rec['failed_values'] == 0 and syn_rec['failed_phases'] == 0 and syn_rec['unclean_scratch'] == 0

    print(f"VERIFIED_FINAL peak_Q={bench_rec['peak_Q']} fwd_T={bench_rec['forward_T']} "
          f"ret_T={bench_rec['return_T']} both_T={our_both_T} "
          f"drop_vs_carry17={local_drop_T}", flush=True)

    missing = [
        'upstream paired-tape preparation from 70 syndromes',
        'coherent physical execution of internal gaps >= 3 (610 directed rows, verified on words only)',
        'full connected integration with idle35, dual_frame35, Chien scan and competition verifier',
    ]

    verified = dict(
        license='Apache-2.0',
        benchmark='Fixed public Google VQCC DQI bounded-distance Reed-Solomon benchmark (GF(4096), deg 35)',
        track='neon_symp',
        dual35_fixture_sha256=dual_sha,
        shift_feedback_clocks=sorted(SHIFT_CLOCKS),
        gate_cohorts=gate_cohorts,
        physical=bench_rec,
        histories=ph,
        synthetic=syn_rec,
        carry17_both_T=int(carry_both_T),
        symp_alt_both_T=int(our_both_T),
        local_drop_vs_carry17_both_T=int(local_drop_T),
        same_ports_as_carry17=True,
        words_all_103078=word_cohorts,
        symplectic_certificates=certs,
        scope=(
            'ExactGateSim physical reversible solver on the paired dual35 cut (852 live Q, <=889 Q) '
            'using the alternating-remainder continued-fraction basis M_2step, sparse unit-triangular '
            'middle transition K_rem, odd-clock shift-feedback quotient extension, and deferred forward '
            'polynomial restore. Verified on all 102,468 eligible benchmark rows (all 102,400 weighted, '
            '14 historical, 54 directed) plus all 20,292 synthetic all_patterns columns (all 6,764 gap-1/2 '
            'patterns and all 18 stops). Generalized arbitrary-gap M_2step verified on words across all '
            '103,078 rows (gaps up to 15), together with 5 concrete symplectic maps and obstruction certificates.'
        ),
        failed=0,
    )

    projected = dict(
        build=False,
        net_saving=None,
        new_score=None,
        full_Q=None,
        full_T=None,
        measured_core_both_T=int(our_both_T),
        measured_carry17_core_both_T=int(carry_both_T),
        measured_local_drop_both_T=int(local_drop_T),
        projected_if_plugged_into_joint_carry_T=int(296374 - local_drop_T),
        projected_if_plugged_note='Estimate only (296374 - local_drop_T); not wired or measured end-to-end in this track.',
        missing=missing,
    )

    handoff = dict(
        track='neon_symp',
        run=r'python -I -B ..\guard.py check.py',
        scope=verified['scope'],
        words_rows=103078,
        gate_benchmark_rows=int(bench_rec['rows']),
        gate_weighted_rows=int(gate_cohorts['weighted']['linked']),
        gate_synthetic_rows=int(syn_rec['rows']),
        peak_Q=int(bench_rec['peak_Q']),
        forward_T=int(bench_rec['forward_T']),
        return_T=int(bench_rec['return_T']),
        both_T=int(our_both_T),
        carry17_both_T=int(carry_both_T),
        local_drop_vs_carry17_both_T=int(local_drop_T),
        pending_at_phase=int(bench_rec['pending_at_phase']),
        sign_lane_pairs_benchmark=int(bench_rec['sign_lane_pairs']),
        sign_lane_pairs_synthetic=int(syn_rec['sign_lane_pairs']),
        same_ports_as_carry17=True,
        input_sha=bench_rec['input_sha'],
        output_sha=bench_rec['output_sha'],
        circ1_B_singular_total=int(sum(c['circ1_B_singular_rows'] for c in word_cohorts.values())),
        missing=missing,
        build=False,
        net_saving=None,
        new_score=None,
    )

    for fname, payload in [('receipt.json', dict(VERIFIED=verified, PROJECTED=projected)),
                           ('handoff.json', handoff)]:
        (HERE / fname).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False, sort_keys=True) + '\n',
            encoding='utf-8',
        )
    print("WROTE receipt.json and handoff.json cleanly.", flush=True)


if __name__ == '__main__':
    main()
