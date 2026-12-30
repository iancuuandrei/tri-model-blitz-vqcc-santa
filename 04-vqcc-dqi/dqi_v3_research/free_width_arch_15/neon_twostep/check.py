# SPDX-License-Identifier: Apache-2.0
r"""Simultaneous determinant-Q^2 / Q^(2e) blocks, sharp Q^k-lattice obstruction,
Pure-Tent boundary fusion, and reduced-overhead exact reversible gate solvers
for nonzero pivots divisible by Q = X^2 + X + 2048.

Stand-alone DQI research artifact in free_width_arch_15/neon_twostep.
Run from neon_twostep with the assigned CPU prefix via:
    python -I -B ..\guard.py check.py
"""
from pathlib import Path
from collections import Counter
from functools import cache
import hashlib
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
R15 = HERE.parent
LAB = R15.parent
R9 = LAB / 'free_width_arch_09'
R11 = LAB / 'free_width_arch_11'
R12 = LAB / 'free_width_arch_12'
sys.path.insert(0, str(R12 / 'chair'))

import deferred as defd
import quadratic as quad
from deferred import (
    ag, axpy, add, blank, cadd, canonical_bytes, check7, clear, cross, cswap,
    digest, dw, eq, equal, first, g, groups, hexes, hold, Hs, I, linear_ops,
    M, make, mask, mp, mul, mulTerms, order, pack, payprod, pop, powrow, pt,
    read, ref, rem, reverse_raw, scale, sha, xorprod, zero,
)
from marker import mark, param
from exceptional import lift

D_CONST = 2048  # Q(X) = X^2 + X + 2048 (Tr(2048) = 1 in GF(4096))


# ===========================================================================
# 1. Pure-algebra theory: simultaneous det=Q^(2e) blocks & Q^k-lattice minima
# ===========================================================================

def poly_trim(p):
    p = np.asarray(p, dtype=np.int32).copy()
    nz = np.flatnonzero(p)
    return p[:int(nz[-1]) + 1] if len(nz) else np.zeros(0, dtype=np.int32)


def poly_deg(p):
    nz = np.flatnonzero(p)
    return int(nz[-1]) if len(nz) else -1


def poly_add(a, b):
    n = max(len(a), len(b))
    out = np.zeros(n, dtype=np.int32)
    out[:len(a)] ^= a
    out[:len(b)] ^= b
    return poly_trim(out)


def poly_mul(a, b):
    a, b = poly_trim(a), poly_trim(b)
    if len(a) == 0 or len(b) == 0:
        return np.zeros(0, dtype=np.int32)
    out = np.zeros(len(a) + len(b) - 1, dtype=np.int32)
    for i, c in enumerate(a):
        if c:
            out[i:i + len(b)] ^= mul(int(c), b)
    return poly_trim(out)


def poly_divmod(a, b):
    a = poly_trim(a)
    b = poly_trim(b)
    assert len(b) > 0
    db = len(b) - 1
    if len(a) < len(b):
        return np.zeros(0, dtype=np.int32), a
    r = a.copy()
    q = np.zeros(len(a) - db, dtype=np.int32)
    ib = int(I[int(b[-1])])
    for i in range(len(a) - 1, db - 1, -1):
        c = int(r[i])
        if c:
            f = M.mul(c, ib)
            q[i - db] = f
            r[i - db:i + 1] ^= mul(f, b)
    return poly_trim(q), poly_trim(r)


@cache
def q_poly_pow(k):
    p = np.array([1], dtype=np.int32)
    q = np.array([D_CONST, 1, 1], dtype=np.int32)
    for _ in range(k):
        p = poly_mul(p, q)
    return p


def poly_inv_mod_qk(a, k):
    """Exact inverse of a modulo Q^k in GF(4096)[X] via extended Euclid."""
    mod = q_poly_pow(k)
    r0, r1 = mod, poly_divmod(a, mod)[1]
    t0, t1 = np.zeros(0, dtype=np.int32), np.array([1], dtype=np.int32)
    while len(r1):
        q, r2 = poly_divmod(r0, r1)
        r0, r1 = r1, r2
        t0, t1 = t1, poly_add(t0, poly_mul(q, t1))
    assert len(r0) == 1 and r0[0] != 0
    inv_c = int(I[int(r0[0])])
    res = poly_divmod(mul(inv_c, t0), mod)[1]
    chk = poly_divmod(poly_mul(a, res), mod)[1]
    assert poly_deg(chk) == 0 and int(chk[0]) == 1
    return res


def q_valuation(p):
    """Return (e, p / Q^e) for nonzero polynomial p."""
    p = poly_trim(p)
    assert len(p) > 0
    q = q_poly_pow(1)
    e = 0
    while True:
        quo, r = poly_divmod(p, q)
        if len(r) == 0:
            p = quo
            e += 1
        else:
            return e, p


def weighted_deg(u, v):
    """Weighted degree w(u, v) = max(deg(u) + 1, deg(v)) matching balanced T."""
    du = poly_deg(u)
    dv = poly_deg(v)
    return max(du + 1 if du >= 0 else -10**6, dv if dv >= 0 else -10**6)


def weighted_lead(u, v, w):
    """Leading vector in GF(4096)^2 at weighted degree w."""
    lu = int(u[w - 1]) if (w - 1 >= 0 and w - 1 < len(u)) else 0
    lv = int(v[w]) if (w >= 0 and w < len(v)) else 0
    return lu, lv


def lattice_minima_Lk(b_poly, c_poly, k):
    """Independently compute the exact w-reduced Popov/Mahler basis and
    successive minima (mu_1, mu_2) of the lattice
        L_k = {(u, v) in F[X]^2 : B u + C v == 0 (mod Q^k)}
    under w(u, v) = max(deg u + 1, deg v).
    """
    qk = q_poly_pow(k)
    q1 = q_poly_pow(1)
    _, rc = poly_divmod(c_poly, q1)
    _, rb = poly_divmod(b_poly, q1)
    assert len(rc) > 0 or len(rb) > 0, 'gcd(B, C, Q) != 1'
    if len(rc) > 0:
        inv_c = poly_inv_mod_qk(c_poly, k)
        ratio = poly_divmod(poly_mul(b_poly, inv_c), qk)[1]
        v1 = (np.array([1], dtype=np.int32), ratio)
        v2 = (np.zeros(0, dtype=np.int32), qk.copy())
    else:
        inv_b = poly_inv_mod_qk(b_poly, k)
        ratio = poly_divmod(poly_mul(c_poly, inv_b), qk)[1]
        v1 = (ratio, np.array([1], dtype=np.int32))
        v2 = (qk.copy(), np.zeros(0, dtype=np.int32))

    for _ in range(4 * k + 20):
        w1 = weighted_deg(*v1)
        w2 = weighted_deg(*v2)
        if w1 > w2:
            v1, v2 = v2, v1
            w1, w2 = w2, w1
        l1 = weighted_lead(*v1, w1)
        l2 = weighted_lead(*v2, w2)
        det_l = M.mul(l1[0], l2[1]) ^ M.mul(l1[1], l2[0])
        if det_l != 0:
            break
        c_sc = M.mul(l2[0], int(I[l1[0]])) if l1[0] else M.mul(l2[1], int(I[l1[1]]))
        shift = w2 - w1
        u_sub = np.pad(mul(c_sc, v1[0]), (shift, 0)) if len(v1[0]) else np.zeros(0, dtype=np.int32)
        w_sub = np.pad(mul(c_sc, v1[1]), (shift, 0)) if len(v1[1]) else np.zeros(0, dtype=np.int32)
        v2 = (poly_add(v2[0], u_sub), poly_add(v2[1], w_sub))
        assert weighted_deg(*v2) < w2

    mu1, mu2 = weighted_deg(*v1), weighted_deg(*v2)
    assert mu1 <= mu2 and mu1 + mu2 == 2 * k + 1, (mu1, mu2, k)
    det_p = poly_add(poly_mul(v1[0], v2[1]), poly_mul(v1[1], v2[0]))
    q_det, r_det = poly_divmod(det_p, qk)
    assert len(r_det) == 0 and len(q_det) == 1 and q_det[0] != 0
    for u, v in (v1, v2):
        res = poly_add(poly_mul(b_poly, u), poly_mul(c_poly, v))
        assert len(poly_divmod(res, qk)[1]) == 0
    return mu1, mu2, v1, v2


def word_tent_block(b_poly, c_poly, f_poly, m):
    """Exact simultaneous determinant-Q^(2e) block at clock m when Q^e || C_m
    (C_m != 0, Q nmid B_m, deg B_m <= m, deg C_m <= m-1, deg F_m <= 2m-2).
    Constructs T_{2e} = [[Q^e, 0], [beta_e, Q^e]] directly and verifies balanced
    outputs, exact factorization, and exact RHS reduction.
    """
    e, c_hat = q_valuation(c_poly)
    assert e >= 1 and 2 * e <= m - 1
    qe = q_poly_pow(e)
    q2e = q_poly_pow(2 * e)
    assert poly_deg(b_poly) <= m and poly_deg(c_poly) <= m - 1 and poly_deg(f_poly) <= 2 * m - 2

    inv_chat = poly_inv_mod_qk(c_hat, e)
    beta_e = poly_divmod(poly_mul(b_poly, inv_chat), qe)[1]
    assert poly_deg(beta_e) <= 2 * e - 1

    col1 = poly_add(poly_mul(b_poly, qe), poly_mul(c_poly, beta_e))
    b_next, r1 = poly_divmod(col1, q2e)
    assert len(r1) == 0 and poly_deg(b_next) <= m - 2 * e
    col2 = poly_mul(c_poly, qe)
    c_next, r2 = poly_divmod(col2, q2e)
    assert len(r2) == 0 and np.array_equal(c_next, c_hat) and poly_deg(c_next) <= m - 2 * e - 1

    inv_b = poly_inv_mod_qk(b_poly, e)
    gamma_x = poly_divmod(poly_mul(f_poly, inv_b), qe)[1]
    f_mid, rf1 = poly_divmod(poly_add(f_poly, poly_mul(b_poly, gamma_x)), qe)
    assert len(rf1) == 0 and poly_deg(f_mid) <= 2 * m - 2 - 2 * e
    gamma_z = poly_divmod(poly_mul(f_mid, inv_chat), qe)[1]
    f_next, rf2 = poly_divmod(poly_add(f_mid, poly_mul(c_hat, gamma_z)), qe)
    assert len(rf2) == 0 and poly_deg(f_next) <= 2 * (m - 2 * e) - 2

    b_seq = poly_trim(b_poly)
    beta_digits = []
    q1 = q_poly_pow(1)
    inv_c1 = poly_inv_mod_qk(c_hat, 1)
    for _ in range(e):
        bj = poly_divmod(poly_mul(b_seq, inv_c1), q1)[1]
        beta_digits.append(bj)
        b_seq, rj = poly_divmod(poly_add(b_seq, poly_mul(bj, c_hat)), q1)
        assert len(rj) == 0
    assert np.array_equal(b_seq, b_next)
    beta_rebuilt = np.zeros(0, dtype=np.int32)
    for j, bj in enumerate(beta_digits):
        beta_rebuilt = poly_add(beta_rebuilt, poly_mul(bj, q_poly_pow(j)))
    assert np.array_equal(beta_rebuilt, beta_e)

    return dict(
        e=e, m_out=m - 2 * e, b_next=b_next, c_next=c_next, f_next=f_next,
        beta_e=beta_e, gamma_x=gamma_x, gamma_z=gamma_z,
    )


def trace_q_descent_monomial(b17, c17):
    """Exact Q-adic descent trace verifying Pure-Tent & No-Adjacent-Recovery-to-Bad."""
    b = poly_trim(b17)
    c = poly_trim(c17)
    q1 = q_poly_pow(1)
    r = 0
    stop_m = 0
    bad_clocks = []
    noflip_clocks = []
    r_by_clock = {}
    states = {}
    prev_nf = False
    for m in range(17, 0, -1):
        r_by_clock[m] = r
        states[m] = (b.copy(), c.copy(), r)
        assert poly_deg(b) <= m + r and poly_deg(c) <= m - 1 - r
        _, rc = poly_divmod(c, q1)
        if len(rc) == 0:
            if len(c) == 0:
                assert r == 0 and stop_m == 0 and not prev_nf
                stop_m = m
                c = np.array([int(b[-1])], dtype=np.int32)
                if m == 1:
                    break
                inv_c = poly_inv_mod_qk(c, 1)
                alpha = poly_divmod(poly_mul(b, inv_c), q1)[1]
                b_next, rem_q = poly_divmod(poly_add(b, poly_mul(alpha, c)), q1)
                assert len(rem_q) == 0
                b, c = c, b_next
                prev_nf = False
            else:
                assert not prev_nf, f'No-Adjacent-Recovery-to-Bad violated at m={m}'
                assert m >= 3
                bad_clocks.append(m)
                c, rem_q = poly_divmod(c, q1)
                assert len(rem_q) == 0
                r += 1
                prev_nf = False
        else:
            if m == 1:
                assert r == 0
                break
            inv_c = poly_inv_mod_qk(c, 1)
            alpha = poly_divmod(poly_mul(b, inv_c), q1)[1]
            b_next, rem_q = poly_divmod(poly_add(b, poly_mul(alpha, c)), q1)
            assert len(rem_q) == 0
            if r > 0:
                noflip_clocks.append(m)
                b = b_next
                r -= 1
                prev_nf = True
            else:
                b, c = c, b_next
                prev_nf = False

    tents = []
    m = 17
    bad_set = set(bad_clocks)
    nf_set = set(noflip_clocks)
    while m >= 2:
        if m in bad_set:
            assert r_by_clock[m] == 0
            e = 0
            while (m - e) in bad_set:
                assert (m - e) not in nf_set
                e += 1
            for j in range(e):
                assert (m - e - j) in nf_set and (m - e - j) not in bad_set
            tents.append((m, e))
            m -= 2 * e
            if m >= 2:
                assert m not in bad_set and m not in nf_set
        else:
            assert m not in nf_set
            m -= 1

    return dict(
        bad_clocks=bad_clocks,
        noflip_clocks=noflip_clocks,
        tents=tents,
        max_r=max(r_by_clock.values()),
        stop_m=stop_m,
        r_by_clock=r_by_clock,
        states=states,
    )
# ===========================================================================
# 2. Gate primitives (clean-room, 1-CCX HMR and_bit, deferred-HMR stop_detect)
# ===========================================================================

def r_cap(m, e_max=8):
    return min(e_max, 17 - m, m - 1)


def r_bad_cap(m, e_max=8):
    if e_max <= 1 or m < 3:
        return 0
    return min(e_max - 1, 17 - m, m - 3)


def cswap1(s, ctrl, a, b):
    s.cx(a, b)
    s.ccx(ctrl, b, a)
    s.cx(a, b)


def cswap_words(s, ctrl, xs, ys):
    for a, b in zip(xs, ys, strict=True):
        cswap(s, ctrl, a, b)


def and_bit_hmr(s, a, b, inv_a=False, inv_b=False):
    """Allocate 1 ancilla = (a^inv_a) & (b^inv_b) with 1 CCX (HMR uncompute)."""
    t = s.alloc(1)
    if inv_a:
        s.x(a)
    if inv_b:
        s.x(b)
    s.ccx(a, b, t)
    if inv_b:
        s.x(b)
    if inv_a:
        s.x(a)

    def close():
        mk = s.hmr([t])
        if inv_a:
            s.x(a)
        if inv_b:
            s.x(b)
        s.pay_cz(mk[0], a, b)
        if inv_b:
            s.x(b)
        if inv_a:
            s.x(a)
        s.settle(mk)

    return t, close


def unary_inc(s, ctrl, u, limit):
    if limit <= 0:
        return
    for k in range(limit - 1, 0, -1):
        cswap1(s, ctrl, u[k], u[k - 1])
    s.cx(ctrl, u[0])


def unary_dec(s, ctrl, u, limit):
    if limit <= 0:
        return
    s.cx(ctrl, u[0])
    for k in range(0, limit - 1):
        cswap1(s, ctrl, u[k], u[k + 1])


@cache
def scaled_mul_tensor(coeff):
    if coeff == 1:
        return mulTerms[12]
    return tuple((l, r, M.mul(k, coeff)) for l, r, k in mulTerms[12])


@cache
def qtail_slice_plan(f_len, lo, hi):
    """Exact bilinear plan for (digit * P[lo:hi]) // Q in Q-basis."""
    assert 1 <= lo < hi
    w = hi - lo
    if lo == 1:
        return 0, w, quad.plans('tail', w)
    if lo % 2 == 0:
        out_off = lo - 2
        out_len = w + 1
        src_m = mp.change('grid', w, True, True)
        out_q = mp.matrix('grid', w + 1)
        deg_p = w - 1
    else:
        out_off = lo - 3
        out_len = w + 2
        src_m = mp.change('grid', w + 1, True, True)[:, 1:]
        out_q = mp.matrix('grid', w + 2)
        deg_p = w
    assert out_off >= 0 and out_off + out_len <= f_len
    if lo % 2 == 1 and w == 1:
        a = mp.eye(2)
        b = np.ones((2, 1), dtype=np.int32)
        p = np.column_stack((out_q[:, 1], out_q[:, 2]))
    else:
        pts = deg_p + 2
        v = np.array([powrow(i, pts) for i in range(pts)], dtype=np.int32)
        a = v[:, :2]
        b = mp.mm(v[:, :deg_p + 1], src_m)
        p = mp.mm(out_q, mp.mat_inv(v))
    q2m = mp.change('grid', hi, True, True)
    full_out_q = mp.matrix('grid', f_len)
    for i in range(2):
        prod_m = np.zeros((hi + 1, w), dtype=np.int32)
        prod_m[i:i + hi, :] = q2m[:, lo:hi]
        quot_m = mp.Qsplit(prod_m)[2:]
        quot_pad = np.zeros((f_len, w), dtype=np.int32)
        quot_pad[:len(quot_m), :] = quot_m
        want = mp.mm(full_out_q, quot_pad)
        assert not want[:out_off].any() and not want[out_off + out_len:].any()
        eq(mp.mm(p, mul(a[:, i:i + 1], b)), want[out_off:out_off + out_len])
    return out_off, out_len, [
        (tuple(map(int, u)), tuple(map(int, v)), tuple(map(int, t)))
        for u, v, t in zip(a, b, p.T, strict=True)
    ]


@cache
def tap_blocks(p, e_max=8):
    m = p + 9
    N_max = (10 - p) + r_cap(m - 1, e_max)
    x = np.vstack((mp.zeros(2 * p - 2, N_max), mp.eye(N_max)))
    t = mp.eye(N_max)
    t[0] = mp.split_power(x, p)
    t[1] = mp.split_power(np.vstack((mp.zeros(1, N_max), x)), p)
    return t[:2, :2].copy(), t[:2, 2:].copy()


@cache
def factor_2x2(p, up, rev):
    A, _ = tap_blocks(p, 8)
    mat = mp.mat_inv(A) if rev else A.copy()
    if up != rev:
        mat = mat.T.copy()
    a = mat.copy()
    ops = []
    for i in range(2):
        k = i + int(np.flatnonzero(a[i:, i])[0])
        if i != k:
            a[[i, k]] = a[[k, i]]
            ops.append(('swap', i, k, 0))
        v = int(a[i, i])
        assert v
        if v != 1:
            a[i] = mul(a[i], I[v])
            ops.append(('scale', i, i, v))
        for k in range(2):
            if k != i and a[k, i]:
                v = int(a[k, i])
                a[k] ^= mul(a[i], v)
                ops.append(('add', i, k, v))
    eq(a, mp.eye(2))
    return ops[::-1]


def apply_2x2(s, p, w2, up, rev):
    for op, i, k, v in factor_2x2(p, up, rev):
        if op == 'swap':
            s.swap(w2[i], w2[k])
        elif op == 'scale':
            s.apply_linear(w2[i], linear_ops(v))
        else:
            axpy(s, w2[i], w2[k], v)


def g_axpy_pair(s, ctrl, src, dst_d, dst_1, scalar_d):
    if ctrl is None:
        if dst_d is not None:
            axpy(s, src, dst_d, scalar_d)
        if dst_1 is not None:
            add(s, src, dst_1)
        return
    v, done = mask(s, ctrl, src)
    if dst_d is not None:
        axpy(s, v, dst_d, scalar_d)
    if dst_1 is not None:
        add(s, v, dst_1)
    done()


def g_axpy_pair_T(s, ctrl, src_d, src_1, dst, scalar_d):
    if ctrl is None:
        if src_d is not None:
            axpy(s, src_d, dst, scalar_d)
        if src_1 is not None:
            add(s, src_1, dst)
        return
    tmp = s.alloc(12)
    if src_d is not None:
        axpy(s, src_d, tmp, scalar_d)
    if src_1 is not None:
        add(s, src_1, tmp)
    cadd(s, ctrl, tmp, dst)
    if src_1 is not None:
        add(s, src_1, tmp)
    if src_d is not None:
        axpy(s, src_d, tmp, scalar_d)
    s.release(tmp)


def rotate_right2(s, w, inverse=False):
    n = len(w)
    if n <= 2:
        return
    if not inverse:
        for i in range(n - 2, 0, -1):
            s.swap(w[i], w[i - 1])
        for i in range(n - 1, 1, -1):
            s.swap(w[i], w[i - 1])
    else:
        for i in range(1, n - 1):
            s.swap(w[i + 1], w[i])
        for i in range(0, n - 2):
            s.swap(w[i + 1], w[i])


def detect_and_stop_deferred(s, m, b_slot, c_slot, flag, bad_bit, u0_bit, skip_ctrl,
                             up, rev, book):
    """4-visit deferred-HMR stop/bad detector at clock m in 3..17.
    Uses No-Adjacent-Recovery-to-Bad: skip_ctrl==1 gates remz and stop to 0.
    """
    if m <= 2:
        mark(s, m, b_slot[-1], b_slot[0], c_slot[0], c_slot[1] if m == 2 else [], flag, up)
        return

    ordinal = 2 * int(rev) + int(up)
    c_tail = c_slot[2:]
    need_chunk = len(c_tail) > 3

    def tilt():
        axpy(s, b_slot[-1], c_slot[0], 1 ^ M.mul(2, param(m)))
        axpy(s, b_slot[0], c_slot[0], 2)

    def do_step_A(remz):
        if skip_ctrl is None:
            zero(s, c_slot[0] + c_slot[1], remz)
        else:
            s.x(skip_ctrl)
            zero(s, c_slot[0] + c_slot[1], remz, skip_ctrl)
            s.x(skip_ctrl)

    def do_step_B(remz, stop, mode):
        if u0_bit is None:
            g_bit, close_g = remz, lambda: None
        else:
            g_bit, close_g = and_bit_hmr(s, remz, u0_bit, inv_a=False, inv_b=True)

        if not need_chunk:
            zero(s, sum(c_tail, []), stop, g_bit)
            close_g()
            return

        chunks = [sum(c_tail[i:i + 2], []) for i in range(0, len(c_tail), 2)]
        bits = [s.alloc(1) for _ in chunks]
        if mode == 'visit0':
            for ch, b in zip(chunks, bits):
                zero(s, ch, b)
            for b in bits:
                s.x(b)
            zero(s, bits, stop, g_bit)
            for b in bits:
                s.x(b)
            book['chunks_0'] = [s.hmr([b])[0] for b in bits]
        elif mode == 'visit2':
            d0 = book.pop('chunks_0')
            for ch, b, m0 in zip(chunks, bits, d0):
                zero(s, ch, b)
                s.pay_z(m0, b)
            s.settle(d0)
            for b in bits:
                s.x(b)
            zero(s, bits, stop, g_bit)
            for b in bits:
                s.x(b)
            book['chunks_2'] = [s.hmr([b])[0] for b in bits]
        else:
            assert mode == 'visit3'
            d2 = book.pop('chunks_2')
            for ch, b, m2 in zip(chunks, bits, d2):
                zero(s, ch, b)
                s.pay_z(m2, b)
            s.settle(d2)
            for b in bits:
                s.x(b)
            zero(s, bits, stop, g_bit)
            for b in bits:
                s.x(b)
            for ch, b in reversed(list(zip(chunks, bits))):
                zero(s, ch, b)
            for b in reversed(bits):
                s.release(b)
        close_g()

    if ordinal == 0:
        remz = s.alloc(1)
        stop = s.alloc(1)
        do_step_A(remz)
        do_step_B(remz, stop, 'visit0')
        s.cx(remz, bad_bit)
        s.cx(stop, bad_bit)
        s.cx(bad_bit, remz)
        s.cx(stop, remz)
        s.release(remz)
        s.cx(stop, flag)
        cadd(s, stop, b_slot[-1], c_slot[0])
        tilt()
        zero(s, c_slot[0], stop, flag)
        tilt()
        s.release(stop)
    elif ordinal == 1:
        stop = s.alloc(1)
        tilt()
        zero(s, c_slot[0], stop, flag)
        tilt()
        cadd(s, stop, b_slot[-1], c_slot[0])
        s.cx(stop, flag)
        remz = s.alloc(1)
        s.cx(bad_bit, remz)
        s.cx(stop, remz)
        s.cx(remz, bad_bit)
        s.cx(stop, bad_bit)
        book['remz_1'] = s.hmr([remz])[0]
        book['stop_1'] = s.hmr([stop])[0]
    elif ordinal == 2:
        remz = s.alloc(1)
        stop = s.alloc(1)
        do_step_A(remz)
        r1 = book.pop('remz_1')
        s.pay_z(r1, remz)
        s.settle([r1])
        do_step_B(remz, stop, 'visit2')
        s1 = book.pop('stop_1')
        s.pay_z(s1, stop)
        s.settle([s1])
        s.cx(remz, bad_bit)
        s.cx(stop, bad_bit)
        s.cx(bad_bit, remz)
        s.cx(stop, remz)
        s.release(remz)
        s.cx(stop, flag)
        cadd(s, stop, b_slot[-1], c_slot[0])
        tilt()
        zero(s, c_slot[0], stop, flag)
        tilt()
        s.release(stop)
    else:
        assert ordinal == 3
        stop = s.alloc(1)
        tilt()
        zero(s, c_slot[0], stop, flag)
        tilt()
        cadd(s, stop, b_slot[-1], c_slot[0])
        s.cx(stop, flag)
        remz = s.alloc(1)
        s.cx(bad_bit, remz)
        s.cx(stop, remz)
        s.cx(remz, bad_bit)
        s.cx(stop, bad_bit)
        do_step_B(remz, stop, 'visit3')
        s.release(stop)
        do_step_A(remz)
        s.release(remz)
        assert not book


def common_pure_tent(s, m, b_slot, c_slot, f_slot, bad_bit, nf_bit, u,
                     trans, e_max, target_q):
    """Fixed-geometry denominator + RHS tail update at clock m in 2..17."""
    R = r_cap(m, e_max)
    split = max(1, m - R)
    free_q = max(14, target_q - s.live)
    max_w = max(1, min(8, free_q // 13))

    def mask_c_word(idx):
        k = m - 1 - idx
        if k == 0:
            s.x(nf_bit)
            w_m, done_m = mask(s, nf_bit, c_slot[idx])
            s.x(nf_bit)
            return w_m, (done_m, None, nf_bit)
        off_b, close_off = and_bit_hmr(s, nf_bit, u[k])
        s.x(off_b)
        w_m, done_m = mask(s, off_b, c_slot[idx])
        s.x(off_b)
        return w_m, (done_m, close_off, off_b)

    def unmask_list(items):
        for done_m, close_off, bit in reversed(items):
            s.x(bit)
            done_m()
            s.x(bit)
            if close_off is not None:
                close_off()

    if m - split <= max_w:
        hi0 = m
    else:
        cand = split + max_w
        hi0 = cand if cand % 2 == 0 else cand - 1
        hi0 = max(split + 1, hi0)

    c_pref = list(c_slot[:hi0])
    unm0 = []
    for idx in range(split, hi0):
        w_m, rec = mask_c_word(idx)
        c_pref[idx] = w_m
        unm0.append(rec)

    quad.common(s, b_slot, c_pref, f_slot, trans)
    unmask_list(unm0)

    lo = hi0
    while lo < m:
        if m - lo <= max_w:
            hi = m
        else:
            step = max_w if max_w % 2 == 0 else max_w - 1
            hi = lo + max(2, step)
        chunk_w = []
        unm = []
        for idx in range(lo, hi):
            w_m, rec = mask_c_word(idx)
            chunk_w.append(w_m)
            unm.append(rec)
        out_off, out_len, plan = qtail_slice_plan(m - 1, lo, hi)
        b_dst = b_slot[2 + out_off:2 + out_off + out_len]
        f_dst = f_slot[2 + out_off:2 + out_off + out_len]
        for u_vec, v_vec, t_vec in plan:
            b_val, end_b = hold(s, chunk_w, v_vec)
            a_val, restore_a = hold(s, b_slot[:2], u_vec)
            ag.spread(s, b_val, a_val, b_dst, t_vec)
            restore_a()
            if trans:
                q_val, end_q = hold(s, f_dst, t_vec)
                ag.spread(s, b_val, q_val, f_slot[:2], u_vec)
            else:
                q_val, end_q = hold(s, f_slot[:2], u_vec)
                ag.spread(s, b_val, q_val, f_dst, t_vec)
            end_q()
            end_b()
        unmask_list(unm)
        lo = hi

    if m >= 3:
        Rb = r_bad_cap(m, e_max)
        h = 1 + Rb
        off_j = 0
        while off_j < h:
            if h - off_j <= max_w:
                end_j = h
            else:
                cand = off_j + max_w
                end_j = cand if (m + cand) % 2 == 0 else cand - 1
                end_j = max(off_j + 1, end_j)
            hi_words = []
            hi_clean = []
            for j in range(off_j, end_j):
                if j == 0:
                    w0, done0 = mask(s, bad_bit, b_slot[m])
                    hi_words.append(w0)
                    hi_clean.append((done0, None))
                else:
                    k = j - 1
                    act, close_act = and_bit_hmr(s, bad_bit, u[k])
                    wk, donek = mask(s, act, b_slot[m - 1 - k])
                    hi_words.append(wk)
                    hi_clean.append((donek, close_act))
            out_off, out_len, plan = qtail_slice_plan(2 * m - 3, m + off_j, m + end_j)
            dest = f_slot[2 + out_off:2 + out_off + out_len]
            for u_vec, v_vec, t_vec in plan:
                b_val, end_b = hold(s, hi_words, v_vec)
                if trans:
                    q_val, end_q = hold(s, dest, t_vec)
                    ag.spread(s, b_val, q_val, f_slot[:2], u_vec)
                else:
                    q_val, end_q = hold(s, f_slot[:2], u_vec)
                    ag.spread(s, b_val, q_val, dest, t_vec)
                end_q()
                end_b()
            for donek, close_act in reversed(hi_clean):
                donek()
                if close_act is not None:
                    close_act()
            off_j = end_j


def masked_x_conv_hmr(s, m, tag, q_wire, V_prev, dst, nf_bit, nf_u, L_R, R_nf,
                      trans, target_q):
    """Bilinear convolution with delta + 1 cadd/word + HMR payment on trans=True."""
    start_idx = 0 if tag == 'full' else 1
    if nf_bit is None:
        quad.update(s, tag, q_wire, V_prev[start_idx:], dst, trans)
        return
    src_list = list(V_prev[start_idx:])
    if not src_list:
        return
    first_masked_v = max(start_idx, L_R - R_nf)
    split_pos = max(0, first_masked_v - start_idx)
    n_src = len(src_list)

    free_q = max(14, target_q - s.live)
    max_w = max(1, min(8, free_q // 12))

    def ctrl_off_bit(v_idx):
        if v_idx == L_R:
            return nf_bit
        k = L_R - 1 - v_idx
        return nf_u[k]

    hi0 = min(n_src, split_pos + max_w)

    if not trans:
        pref_w = list(src_list[:hi0])
        clean0 = []
        for pos in range(split_pos, hi0):
            bit = ctrl_off_bit(start_idx + pos)
            s.x(bit)
            w_m, done_m = mask(s, bit, V_prev[start_idx + pos])
            s.x(bit)
            pref_w[pos] = w_m
            clean0.append((done_m, bit))
        if tag == 'full':
            quad.update(s, 'full', q_wire, pref_w, dst[:hi0 + 1], False)
        else:
            quad.update(s, 'high', q_wire, pref_w, dst[:hi0], False)
        for done_m, bit in reversed(clean0):
            s.x(bit)
            done_m()
            s.x(bit)

        for lo in range(hi0, n_src, max_w):
            hi = min(n_src, lo + max_w)
            sub_dst = dst[lo:hi + 1] if tag == 'full' else dst[lo - 1:hi]
            chunk_w = []
            clean = []
            for pos in range(lo, hi):
                bit = ctrl_off_bit(start_idx + pos)
                s.x(bit)
                w_m, done_m = mask(s, bit, V_prev[start_idx + pos])
                s.x(bit)
                chunk_w.append(w_m)
                clean.append((done_m, bit))
            quad.update(s, 'full', q_wire, chunk_w, sub_dst, False)
            for done_m, bit in reversed(clean):
                s.x(bit)
                done_m()
                s.x(bit)
        return

    def run_delta_chunk(sub_tag, unmasked_tgt, masked_targets, ctrl_bits, sub_dst):
        k_unm = len(unmasked_tgt)
        k_msk = len(masked_targets)
        delta = [s.alloc(12) for _ in range(k_msk)]
        tgt = list(unmasked_tgt) + delta
        quad.update(s, sub_tag, q_wire, tgt, sub_dst, True)
        for wd, dst_w, bit in zip(delta, masked_targets, ctrl_bits):
            s.x(bit)
            cadd(s, bit, wd, dst_w)
            s.x(bit)
        marks = [s.hmr(wd) for wd in delta]
        for u_vec, v_vec, t_vec in quad.plans(sub_tag, k_unm + k_msk):
            if not any(v_vec[k_unm + r_i] for r_i in range(k_msk)):
                continue
            x_val, close_x = hold(s, q_wire, u_vec)
            y_val, close_y = hold(s, sub_dst, t_vec)
            for r_i, mk in enumerate(marks):
                coeff = v_vec[k_unm + r_i]
                if coeff:
                    s.pay_bipartite_hmr(x_val, y_val, mk, scaled_mul_tensor(coeff))
            close_y()
            close_x()
        for mk in marks:
            s.settle(mk)

    sub_dst0 = dst[:hi0 + 1] if tag == 'full' else dst[:hi0]
    ctrl0 = [ctrl_off_bit(start_idx + pos) for pos in range(split_pos, hi0)]
    run_delta_chunk(tag, src_list[:split_pos], src_list[split_pos:hi0], ctrl0, sub_dst0)

    for lo in range(hi0, n_src, max_w):
        hi = min(n_src, lo + max_w)
        sub_dst = dst[lo:hi + 1] if tag == 'full' else dst[lo - 1:hi]
        ctrls = [ctrl_off_bit(start_idx + pos) for pos in range(lo, hi)]
        run_delta_chunk('full', [], src_list[lo:hi], ctrls, sub_dst)
def middle_pure_tent(s, G, tape, bad, noflip, rev, e_max, target_q):
    """Fixed-geometry 17-word central fold with merged adjacent boundary swaps,
    lazy unary u, shared nf_u / bad_u controls, and delta+HMR transpose.
    """
    r = []
    v = [0]
    layers = []
    taps = []
    for m in range(2, 18):
        R_prev, V_prev = list(r), list(v)
        if m <= 9:
            V_next = R_prev + [2 * m - 3, 2 * m - 2]
            R_next = list(V_prev)
        else:
            V_next = list(R_prev)
            taps.extend(V_prev[:2])
            R_next = list(V_prev[2:])
        layers.append((m, R_prev, V_prev, R_next, V_next))
        r, v = R_next, V_next
    taps.extend(v)
    assert not r and len(v) == 1 and sorted(taps) == list(range(17))

    u = []

    for up in (False, True):
        if up:
            assert len(u) == 0
            for i, j in enumerate(taps):
                s.swap(G[j], G[i + 17])

        seq = list(reversed(layers)) if up else layers
        for m, Rp_idx, Vp_idx, Rn_idx, Vn_idx in seq:
            R_prev = [G[i] for i in Rp_idx]
            V_prev = [G[i] for i in Vp_idx]
            V_next = [G[i] for i in Vn_idx]
            bad_b = bad.get(m)
            nf_b = noflip.get(m)
            prev_bad = bad.get(m - 1)
            L_R = len(R_prev)
            Rp = r_cap(m - 1, e_max)
            R_nf = 0 if nf_b is None else max(0, r_cap(m, e_max) - 1)

            def merged_boundary_swap():
                if L_R == 0:
                    return
                if prev_bad is not None and nf_b is not None:
                    sw = s.alloc(1)
                    s.cx(prev_bad, sw)
                    s.cx(nf_b, sw)
                    cswap_words(s, sw, R_prev, V_prev[:L_R])
                    s.cx(nf_b, sw)
                    s.cx(prev_bad, sw)
                    s.release(sw)
                elif nf_b is not None:
                    cswap_words(s, nf_b, R_prev, V_prev[:L_R])
                elif prev_bad is not None:
                    cswap_words(s, prev_bad, R_prev, V_prev[:L_R])

            def step_u_up():
                if e_max <= 1:
                    return
                lim_in = r_cap(m - 1, e_max)
                lim_out = r_cap(m, e_max)
                lim = max(lim_in, lim_out)
                while len(u) < lim:
                    u.append(s.alloc(1))
                if nf_b is not None:
                    unary_inc(s, nf_b, u, lim_out)
                if bad_b is not None:
                    unary_dec(s, bad_b, u, r_bad_cap(m, e_max) + 1)
                while len(u) > lim_out:
                    s.release(u.pop())

            def step_u_down():
                if e_max <= 1:
                    return
                lim_in = r_cap(m - 1, e_max)
                lim_out = r_cap(m, e_max)
                lim = max(lim_in, lim_out)
                while len(u) < lim:
                    u.append(s.alloc(1))
                if bad_b is not None:
                    unary_inc(s, bad_b, u, r_bad_cap(m, e_max) + 1)
                if nf_b is not None:
                    unary_dec(s, nf_b, u, lim_out)
                while len(u) > lim_in:
                    s.release(u.pop())

            def get_bad_u(k, nf_u):
                """Return (bit, close_fn) for bad[m] & u[k] with 0 CCX."""
                if k == 0:
                    return bad_b, lambda: None
                if k >= R_nf:
                    return u[k], lambda: None
                bk = s.alloc(1)
                s.cx(u[k], bk)
                s.cx(nf_u[k], bk)
                def _cl(bk=bk, uk=u[k], nfk=nf_u[k]):
                    s.cx(nfk, bk)
                    s.cx(uk, bk)
                    s.release(bk)
                return bk, _cl

            def make_shared_controls():
                nf_u = {}
                cleanups = []
                if e_max <= 1:
                    return nf_u, lambda: None
                for k in range(min(Rp, R_nf)):
                    if k == 0:
                        b0 = s.alloc(1)
                        s.cx(u[0], b0)
                        if bad_b is not None:
                            s.cx(bad_b, b0)
                        nf_u[0] = b0
                        def _c0(b0=b0, bb=bad_b, u0=u[0]):
                            if bb is not None:
                                s.cx(bb, b0)
                            s.cx(u0, b0)
                            s.release(b0)
                        cleanups.append(_c0)
                    else:
                        nfk, close_nfk = and_bit_hmr(s, nf_b, u[k])
                        nf_u[k] = nfk
                        cleanups.append(close_nfk)

                def close_all():
                    for fn in reversed(cleanups):
                        fn()
                return nf_u, close_all

            def do_inner_join(nf_u, is_up):
                A = list(V_next) + [V_prev[L_R]] + [V_prev[L_R - 1 - k] for k in range(R_nf)]
                M_steps = L_R + 1 + R_nf

                def run_step(j, trans):
                    if j < L_R - Rp:
                        if trans:
                            g_axpy_pair_T(s, None, A[j], A[j + 1], A[j + 2], D_CONST)
                        else:
                            g_axpy_pair(s, None, A[j + 2], A[j], A[j + 1], D_CONST)
                    elif j < L_R:
                        k = L_R - 1 - j
                        off, close_off = get_bad_u(k, nf_u)
                        s.x(off)
                        if trans:
                            g_axpy_pair_T(s, off, A[j], A[j + 1], A[j + 2], D_CONST)
                        else:
                            g_axpy_pair(s, off, A[j + 2], A[j], A[j + 1], D_CONST)
                        s.x(off)
                        close_off()
                    elif j == L_R:
                        if trans:
                            g_axpy_pair_T(s, nf_b, A[j], A[j + 1], A[j + 2], D_CONST)
                        else:
                            g_axpy_pair(s, nf_b, A[j + 2], A[j], A[j + 1], D_CONST)
                    else:
                        k = j - (L_R + 1)
                        act = nf_u[k]
                        if trans:
                            g_axpy_pair_T(s, act, A[j], A[j + 1], A[j + 2], D_CONST)
                        else:
                            g_axpy_pair(s, act, A[j + 2], A[j], A[j + 1], D_CONST)

                if not is_up:
                    rotate_right2(s, V_next, inverse=False)
                    for j in range(M_steps):
                        run_step(j, trans=rev)
                else:
                    for j in range(M_steps - 1, -1, -1):
                        run_step(j, trans=not rev)
                    rotate_right2(s, V_next, inverse=True)

            def do_outer_trim(nf_u, is_up):
                if nf_b is not None:
                    A = list(R_prev) + [V_prev[L_R]] + [V_prev[L_R - 1 - k] for k in range(R_nf)]
                else:
                    A = list(R_prev)
                M_len = len(A)
                if M_len <= 1:
                    return

                def run_idx(idx, trans):
                    dst_d = A[idx - 2] if idx >= 2 else None
                    dst_1 = A[idx - 1]
                    close_c = lambda: None
                    if idx < L_R - Rp:
                        ctrl, flip = None, False
                    elif idx < L_R:
                        k = L_R - 1 - idx
                        ctrl, close_c = get_bad_u(k, nf_u)
                        flip = True
                    elif idx == L_R:
                        ctrl, flip = nf_b, False
                    else:
                        k = idx - (L_R + 1)
                        ctrl, flip = nf_u[k], False
                    if flip:
                        s.x(ctrl)
                    if trans:
                        g_axpy_pair_T(s, ctrl, dst_d, dst_1, A[idx], D_CONST)
                    else:
                        g_axpy_pair(s, ctrl, A[idx], dst_d, dst_1, D_CONST)
                    if flip:
                        s.x(ctrl)
                    close_c()

                if not is_up:
                    for idx in range(1, M_len):
                        run_idx(idx, trans=rev)
                else:
                    for idx in range(M_len - 1, 0, -1):
                        run_idx(idx, trans=not rev)

            def do_outer_tap(nf_u, is_up):
                p = m - 9
                L_V = 10 - p
                _, B_mat = tap_blocks(p, e_max)
                t0, t1 = V_prev[0], V_prev[1]

                def apply_offdiag(trans):
                    def couple(ctrl, word, col_idx):
                        c0 = int(B_mat[0, col_idx])
                        c1 = int(B_mat[1, col_idx])
                        if not (c0 or c1):
                            return
                        if not trans:
                            if ctrl is None:
                                if c0:
                                    axpy(s, word, t0, c0)
                                if c1:
                                    axpy(s, word, t1, c1)
                            else:
                                v_m, done_m = mask(s, ctrl, word)
                                if c0:
                                    axpy(s, v_m, t0, c0)
                                if c1:
                                    axpy(s, v_m, t1, c1)
                                done_m()
                        else:
                            if ctrl is None:
                                if c0:
                                    axpy(s, t0, word, c0)
                                if c1:
                                    axpy(s, t1, word, c1)
                            else:
                                tmp = s.alloc(12)
                                if c0:
                                    axpy(s, t0, tmp, c0)
                                if c1:
                                    axpy(s, t1, tmp, c1)
                                cadd(s, ctrl, tmp, word)
                                if c1:
                                    axpy(s, t1, tmp, c1)
                                if c0:
                                    axpy(s, t0, tmp, c0)
                                s.release(tmp)

                    for j in range(2, L_V):
                        if nf_b is not None and j == L_R:
                            s.x(nf_b)
                            couple(nf_b, V_prev[j], j - 2)
                            s.x(nf_b)
                        elif nf_b is not None and L_R - R_nf <= j < L_R:
                            k = L_R - 1 - j
                            off = nf_u[k]
                            s.x(off)
                            couple(off, V_prev[j], j - 2)
                            s.x(off)
                        else:
                            couple(None, V_prev[j], j - 2)

                    for k in range(Rp):
                        bk, close_bk = get_bad_u(k, nf_u)
                        couple(bk, R_prev[L_R - 1 - k], L_V + k - 2)
                        close_bk()

                if not is_up:
                    apply_2x2(s, p, [t0, t1], up=False, rev=rev)
                    apply_offdiag(trans=rev)
                else:
                    apply_offdiag(trans=not rev)
                    apply_2x2(s, p, [t0, t1], up=True, rev=rev)

            if not up:
                merged_boundary_swap()
                nf_u, close_sh = make_shared_controls()
                if m <= 9:
                    do_inner_join(nf_u, is_up=False)
                    masked_x_conv_hmr(s, m, 'full', tape[m], V_prev, V_next,
                                      nf_b, nf_u, L_R, R_nf, trans=rev, target_q=target_q)
                else:
                    do_outer_trim(nf_u, is_up=False)
                    masked_x_conv_hmr(s, m, 'high', tape[m], V_prev, V_next,
                                      nf_b, nf_u, L_R, R_nf, trans=rev, target_q=target_q)
                    do_outer_tap(nf_u, is_up=False)
                close_sh()
                step_u_up()
            else:
                step_u_down()
                nf_u, close_sh = make_shared_controls()
                if m <= 9:
                    masked_x_conv_hmr(s, m, 'full', tape[m], V_prev, V_next,
                                      nf_b, nf_u, L_R, R_nf, trans=not rev, target_q=target_q)
                    do_inner_join(nf_u, is_up=True)
                else:
                    do_outer_tap(nf_u, is_up=True)
                    masked_x_conv_hmr(s, m, 'high', tape[m], V_prev, V_next,
                                      nf_b, nf_u, L_R, R_nf, trans=not rev, target_q=target_q)
                    do_outer_trim(nf_u, is_up=True)
                close_sh()
                merged_boundary_swap()
    assert len(u) == 0


def make_pure_tent_solver(e_max=8, target_q=926, *, edge=quad.top):
    """Drop-in exact reversible gate solver solve(s, w, reverse) handling all
    15 clocks m=17..3 up to tent multiplicity e_max in 1..8.
    """
    assert 1 <= e_max <= 8

    def solve(s, w, reverse):
        if not reverse:
            s.by_place = {m: {} for m in range(2, 18)}
            s.stop_book = {m: {} for m in range(3, 18)}
            s.initial_signs = frozenset(s.hmr_targets)
        old = s.hmr_targets.copy(), s.hmr_paid.copy()
        start = s.t_count()
        price = Counter()

        def task(name, fn, *args):
            t = s.t_count()
            fn(s, *args)
            price[name] += s.t_count() - t

        A = w[:36:2]
        B = w[1:36:2]
        U = w[36:70:2]
        V = w[37:70:2]
        W = U + V

        def swap_uv():
            for u_w, v_w in zip(U, V):
                s.swap(u_w, v_w)

        if reverse:
            swap_uv()
        task('endpoint', edge, A, B, W, False, reverse)
        for z in (B, A[:-1]):
            quad.linear(s, 'grid', z, False, False)
        quad.linear(s, 'grid', W[:-1], False, reverse)

        steps = {}
        G = [None] * 33 + [W[-1]]
        tape = {}
        b, c, f = B, A[:-1], W[:-1]
        for m in range(17, 0, -1):
            steps[m] = b, c, f
            if m > 1:
                G[2 * m - 3:2 * m - 1] = f[:2]
                tape[m] = b[:2]
                b, c, f = c, b[2:], f[2:]
            else:
                G[0] = f[0]
        assert set(sum(G, [])) == set(sum(W, []))

        flag = s.alloc(1)
        bad = {}
        noflip = {}
        u = []

        def do_digits(m, b_s, c_s, f_s, up):
            need_z12 = (2 <= m <= min(9, e_max + 1))
            if need_z12:
                z_ctrl = bad[3] if e_max == 1 else u[m - 2]
                t0 = s.t_count()
                z12 = s.alloc(12)
                cswap(s, z_ctrl, c_s[1], z12)
                price['routing'] += s.t_count() - t0
                task('digits', cross, c_s[:2], b_s[:2], f_s[:2], up, reverse, m, s.by_place[m])
                t0 = s.t_count()
                cswap(s, z_ctrl, c_s[1], z12)
                s.release(z12)
                price['routing'] += s.t_count() - t0
            else:
                task('digits', cross, c_s[:2], b_s[:2], f_s[:2], up, reverse, m, s.by_place[m])

        def do_merged_swap(m, b_s, c_s):
            t0 = s.t_count()
            if m >= 16:
                cswap_words(s, bad[m], b_s[:m], c_s[:m])
            else:
                prev_nf = bad[m + 2] if e_max == 1 else noflip[m + 1]
                sw = s.alloc(1)
                s.cx(prev_nf, sw)
                s.cx(bad[m], sw)
                cswap_words(s, sw, b_s[:m], c_s[:m])
                s.cx(bad[m], sw)
                s.cx(prev_nf, sw)
                s.release(sw)
            price['routing'] += s.t_count() - t0

        # DOWN (m = 17 .. 1)
        for m in range(17, 0, -1):
            b_s, c_s, f_s = steps[m]
            if m == 2:
                t0 = s.t_count()
                nf3 = bad[4] if e_max == 1 else noflip[3]
                cswap_words(s, nf3, b_s[:2], c_s[:2])
                price['routing'] += s.t_count() - t0
                task('stop_detect', detect_and_stop_deferred, m, b_s, c_s, flag,
                     None, None, None, False, reverse, None)
                nf2 = bad[3] if e_max == 1 else u[0]
                do_digits(m, b_s, c_s, f_s, up=False)
                task('tails', common_pure_tent, m, b_s, c_s, f_s, None, nf2, u,
                     reverse, e_max, target_q)
                t0 = s.t_count()
                cswap_words(s, nf2, b_s[2:3], c_s[:1])
                price['routing'] += s.t_count() - t0
                if e_max >= 2:
                    noflip[2] = u.pop()
                continue
            if m == 1:
                task('stop_detect', detect_and_stop_deferred, m, b_s, c_s, flag,
                     None, None, None, False, reverse, None)
                t0 = s.t_count()
                u1 = make(s, c_s[0], False)
                scale(s, c_s[0], u1, f_s[0], not reverse)
                clear(s, c_s[0], u1, False)
                price['scalar'] += s.t_count() - t0
                continue

            bad[m] = s.alloc(1)
            if e_max == 1:
                if m == 17:
                    task('stop_detect', detect_and_stop_deferred, m, b_s, c_s, flag,
                         bad[m], None, None, False, reverse, s.stop_book[m])
                elif m == 16:
                    task('stop_detect', detect_and_stop_deferred, m, b_s, c_s, flag,
                         bad[m], None, bad[17], False, reverse, s.stop_book[m])
                else:
                    sk = s.alloc(1)
                    s.cx(bad[m + 2], sk)
                    s.cx(bad[m + 1], sk)
                    task('stop_detect', detect_and_stop_deferred, m, b_s, c_s, flag,
                         bad[m], None, sk, False, reverse, s.stop_book[m])
                    s.cx(bad[m + 1], sk)
                    s.cx(bad[m + 2], sk)
                    s.release(sk)
                nf_m = None if m == 17 else bad[m + 1]
            else:
                prev_nf = noflip.get(m + 1) if m <= 15 else None
                u0_b = u[0] if len(u) else None
                task('stop_detect', detect_and_stop_deferred, m, b_s, c_s, flag,
                     bad[m], u0_b, prev_nf, False, reverse, s.stop_book[m])
                if m <= 16:
                    t0 = s.t_count()
                    noflip[m] = s.alloc(1)
                    s.x(bad[m])
                    s.ccx(u[0], bad[m], noflip[m])
                    s.x(bad[m])
                    price['control_u'] += s.t_count() - t0
                nf_m = noflip.get(m)

            do_merged_swap(m, b_s, c_s)
            do_digits(m, b_s, c_s, f_s, up=False)
            task('tails', common_pure_tent, m, b_s, c_s, f_s, bad[m], nf_m, u,
                 reverse, e_max, target_q)

            if e_max >= 2:
                t0 = s.t_count()
                lim_in = r_cap(m, e_max)
                lim_out = r_cap(m - 1, e_max)
                lim = max(lim_in, lim_out)
                while len(u) < lim:
                    u.append(s.alloc(1))
                unary_inc(s, bad[m], u, r_bad_cap(m, e_max) + 1)
                if nf_m is not None:
                    unary_dec(s, nf_m, u, lim_in)
                while len(u) > lim_out:
                    s.release(u.pop())
                price['control_u'] += s.t_count() - t0

        assert len(u) == 0

        # FOLD
        nf_for_mid = ({m: bad[m + 1] for m in range(2, 17)} if e_max == 1 else noflip)
        task('fold', middle_pure_tent, G, tape, bad, nf_for_mid, reverse, e_max, target_q)

        # UP (m = 1 .. 17)
        for m in range(1, 18):
            b_s, c_s, f_s = steps[m]
            if m == 1:
                t0 = s.t_count()
                u1 = make(s, c_s[0], False)
                scale(s, c_s[0], u1, f_s[0], not reverse)
                clear(s, c_s[0], u1, False)
                price['scalar'] += s.t_count() - t0
                task('stop_detect', detect_and_stop_deferred, m, b_s, c_s, flag,
                     None, None, None, True, reverse, None)
                continue
            if m == 2:
                if e_max >= 2:
                    u.append(noflip.pop(2))
                nf2 = bad[3] if e_max == 1 else u[0]
                t0 = s.t_count()
                cswap_words(s, nf2, b_s[2:3], c_s[:1])
                price['routing'] += s.t_count() - t0
                task('tails', common_pure_tent, m, b_s, c_s, f_s, None, nf2, u,
                     not reverse, e_max, target_q)
                do_digits(m, b_s, c_s, f_s, up=True)
                task('stop_detect', detect_and_stop_deferred, m, b_s, c_s, flag,
                     None, None, None, True, reverse, None)
                t0 = s.t_count()
                nf3 = bad[4] if e_max == 1 else noflip[3]
                cswap_words(s, nf3, b_s[:2], c_s[:2])
                price['routing'] += s.t_count() - t0
                continue

            nf_m = (None if m == 17 else bad[m + 1]) if e_max == 1 else noflip.get(m)
            if e_max >= 2:
                t0 = s.t_count()
                lim_in = r_cap(m, e_max)
                lim_out = r_cap(m - 1, e_max)
                lim = max(lim_in, lim_out)
                while len(u) < lim:
                    u.append(s.alloc(1))
                if nf_m is not None:
                    unary_inc(s, nf_m, u, lim_in)
                unary_dec(s, bad[m], u, r_bad_cap(m, e_max) + 1)
                while len(u) > lim_in:
                    s.release(u.pop())
                price['control_u'] += s.t_count() - t0

            task('tails', common_pure_tent, m, b_s, c_s, f_s, bad[m], nf_m, u,
                 not reverse, e_max, target_q)
            do_digits(m, b_s, c_s, f_s, up=True)
            do_merged_swap(m, b_s, c_s)

            if e_max == 1:
                if m == 17:
                    task('stop_detect', detect_and_stop_deferred, m, b_s, c_s, flag,
                         bad[m], None, None, True, reverse, s.stop_book[m])
                elif m == 16:
                    task('stop_detect', detect_and_stop_deferred, m, b_s, c_s, flag,
                         bad[m], None, bad[17], True, reverse, s.stop_book[m])
                else:
                    sk = s.alloc(1)
                    s.cx(bad[m + 2], sk)
                    s.cx(bad[m + 1], sk)
                    task('stop_detect', detect_and_stop_deferred, m, b_s, c_s, flag,
                         bad[m], None, sk, True, reverse, s.stop_book[m])
                    s.cx(bad[m + 1], sk)
                    s.cx(bad[m + 2], sk)
                    s.release(sk)
            else:
                if m <= 16:
                    t0 = s.t_count()
                    s.x(bad[m])
                    s.ccx(u[0], bad[m], noflip[m])
                    s.x(bad[m])
                    s.release(noflip.pop(m))
                    price['control_u'] += s.t_count() - t0
                prev_nf = noflip.get(m + 1) if m <= 15 else None
                u0_b = u[0] if len(u) else None
                task('stop_detect', detect_and_stop_deferred, m, b_s, c_s, flag,
                     bad[m], u0_b, prev_nf, True, reverse, s.stop_book[m])
            s.release(bad.pop(m))

        assert not bad and not noflip and not u
        s.release(flag)

        for z in (B, A[:-1]):
            quad.linear(s, 'grid', z, True, True)
        quad.linear(s, 'grid', W[:-1], True, reverse)
        task('endpoint', edge, A, B, W, True, reverse)
        if not reverse:
            swap_uv()
        assert s.live == 852
        if not reverse:
            assert all(all(dst[k] == v for k, v in src.items())
                       for src, dst in zip(old, (s.hmr_targets, s.hmr_paid)))
        else:
            assert not any(s.by_place.values())
            assert not any(s.stop_book.values())
            assert set(s.hmr_targets) == set(s.hmr_paid) == s.initial_signs
            del s.by_place, s.stop_book, s.initial_signs
        assert sum(price.values()) == s.t_count() - start
        return dict(price)

    return solve


solve_gates_full = make_pure_tent_solver(e_max=8, target_q=938)
solve_gates_full_narrow = make_pure_tent_solver(e_max=8, target_q=920)
solve_gates_e1 = make_pure_tent_solver(e_max=1, target_q=904)
# ===========================================================================
# 3. Test suites: 8 old negative supports + structured multi-clock/multi-e
# ===========================================================================

def q_factor_pow35(x):
    """Public factor q(x)^35 in GF(4096) where q(x) = x^2 + x + 2048."""
    v = M.mul(x, x) ^ x ^ D_CONST
    out = 1
    e = 35
    while e:
        if e & 1:
            out = M.mul(out, v)
        v = M.mul(v, v)
        e >>= 1
    return out


def load_8_negative_supports():
    """Load all 8 old negative supports (1 constructed + 7 sampled from R12)
    and build all 2,768 core columns independently from roots & errors.
    """
    docs = [read(R12 / 'receipts' / (k + '.json'))['VERIFIED']
            for k in ('exceptional', 'second_support')]
    rows = [docs[0]['directed']['chosen_place']]
    for group in docs:
        rows.extend(group['support_holdout']['examples'])
    bad_rec = read(R12 / 'receipts' / 'negative.json')['VERIFIED']['cases']
    assert len(rows) == len(bad_rec) == 8

    inputs, targets, meta = [], [], []
    for k, (row, zrec) in enumerate(zip(rows, bad_rec)):
        x = np.array(row['roots'], np.int32)
        m_hit = int(row['first_nonunit_m'])
        w = len(x)
        assert m_hit == zrec['m'] and w == zrec['weight']
        n = 1 + 12 * w
        base = mul(np.arange(1, w + 1, dtype=np.int32), I[x])
        ee = np.repeat(base[:, None], n, axis=1)
        directions = np.array([3] + [1 << i for i in range(1, 12)], np.int32)
        for i in range(w):
            ee[i, 1 + 12 * i:13 + 12 * i] ^= mul(base[i], directions)
        assert ee.all()

        d_monic = lift(x[:, None])[:, 0]
        d = np.repeat(d_monic[:, None], n, axis=1)
        p = blank(35, n)
        for i, rx in enumerate(x):
            others = np.delete(x, i)
            qx = lift(others[:, None])[1:, 0]
            t = mul(M.mul(int(rx), q_factor_pow35(int(rx))), ee[i])
            p ^= mul(qx[:, None], t)

        xv = ref.sqrt_table[d]
        a, b = xv[::2], xv[1::2]
        zv = ref.sqrt_table[p]
        t_top = mul(zv[-1], I[b[-1]])
        zv[-1] = t_top
        zv[:34:2] ^= mul(t_top, b[:-1])
        payload = np.vstack((zv[:34:2], zv[1:34:2]))
        aa, bb, y, st, hist = mp.solve(a, b, payload)
        eq(aa, a)
        eq(bb, b)
        eq(st, first(d) // 2)
        assert all(rec[2][0] == m_hit for rec in hist)
        L = blank(35, n)
        L[:34:2] = y[:17]
        L[1:34:2] = y[17:]
        L[-1] = t_top
        K = dw.apply(d, L)
        pp, ll = reverse_raw(d, K)
        eq(pp, p)
        eq(ll, L)
        for i, rx in enumerate(x):
            val = np.zeros(n, dtype=np.int32)
            for c_row in K[::-1]:
                val = mul(val, int(rx)) ^ c_row
            eq(val, mul(M.mul(int(rx), q_factor_pow35(int(rx))), ee[i]))
        inputs.append(np.vstack((xv, zv)).T.astype(np.uint16))
        targets.append(np.vstack((xv, L)).T.astype(np.uint16))
        c17 = rem(a[:, 0:1], b[:, 0:1])[:, 0]
        meta.append(dict(
            case=k, weight=w, first_nonunit_m=m_hit, rows=n,
            b17=b[:, 0].copy(), c17=c17.copy(),
        ))
    return np.vstack(inputs), np.vstack(targets), meta


def build_pair_hitting_clock(target_m, rng, stop_s=0):
    assert 3 <= target_m <= 17 and stop_s <= target_m - 3
    for _ in range(300):
        b_bar = rng.integers(0, 4096, size=target_m - stop_s + 1, dtype=np.int32)
        b_bar[-1] = int(rng.integers(1, 4096))
        p_bar = rng.integers(0, 4096, size=target_m - 3 - stop_s + 1, dtype=np.int32)
        if not p_bar.any():
            p_bar[0] = 1
        c_bar = mp.Qmul(p_bar.reshape(-1, 1))[:, 0]
        if not mp.Qsplit(b_bar.reshape(-1, 1))[:2].any():
            continue
        b_cur = np.pad(b_bar, (stop_s, 0))
        c_cur = np.pad(c_bar, (stop_s, 0))
        ok = True
        for m in range(target_m, 17):
            if not mp.Qsplit(b_cur.reshape(-1, 1))[:2].any():
                ok = False
                break
            alpha0 = int(rng.integers(0, 4096))
            alpha1 = int(rng.integers(1, 4096))
            qc = mp.Qmul(c_cur.reshape(-1, 1))[:, 0]
            ab = np.zeros(len(b_cur) + 1, dtype=np.int32)
            ab[:-1] ^= mul(alpha0, b_cur)
            ab[1:] ^= mul(alpha1, b_cur)
            b_next = qc ^ ab
            if len(b_next) != m + 2 or b_next[-1] == 0:
                ok = False
                break
            c_cur, b_cur = b_cur, b_next
        if not ok or len(b_cur) != 18 or b_cur[17] == 0:
            continue
        gb, gc = b_cur.copy(), c_cur.copy()
        while gc.any():
            dc = int(np.flatnonzero(gc)[-1])
            gb, gc = gc[:dc + 1], rem(gb[:, None], gc[:dc + 1, None])[:, 0]
        dg = int(np.flatnonzero(gb)[-1])
        if dg != stop_s or gb[:stop_s].any():
            continue
        tau = int(rng.integers(0, 4096))
        a_cur = np.pad(c_cur, (0, 1)) ^ mul(tau, b_cur)
        return a_cur, b_cur
    raise RuntimeError(f'Failed constructing clock {target_m}, stop {stop_s}')


def build_multi_tent_pair(tents_hi_to_lo, rng):
    bad_set = set()
    nf_set = set()
    for m0, e in tents_hi_to_lo:
        for j in range(e):
            bad_set.add(m0 - j)
            nf_set.add(m0 - e - j)
    r = 0
    traj = {}
    for m in range(17, 1, -1):
        is_b = m in bad_set
        is_n = m in nf_set
        assert not (is_b and is_n)
        r_next = r + 1 if is_b else (r - 1 if is_n else 0)
        traj[m] = (is_b, is_n, r, r_next)
        r = r_next
    assert r == 0

    for _ in range(400):
        b_cur = np.array([int(rng.integers(1, 4096)), int(rng.integers(1, 4096))], dtype=np.int32)
        c_cur = np.array([int(rng.integers(1, 4096))], dtype=np.int32)
        ok = True
        for m in range(2, 18):
            is_b, is_n, r_in, _ = traj[m]
            if is_b:
                c_next = mp.Qmul(c_cur.reshape(-1, 1))[:, 0]
                b_next = b_cur.copy()
                if not mp.Qsplit(b_next.reshape(-1, 1))[:2].any():
                    ok = False
                    break
            elif is_n:
                if not mp.Qsplit(c_cur.reshape(-1, 1))[:2].any():
                    ok = False
                    break
                a0 = int(rng.integers(0, 4096))
                a1 = int(rng.integers(1, 4096))
                qb = mp.Qmul(b_cur.reshape(-1, 1))[:, 0]
                ac = np.zeros(len(c_cur) + 1, dtype=np.int32)
                ac[:-1] ^= mul(a0, c_cur)
                ac[1:] ^= mul(a1, c_cur)
                n = max(len(qb), len(ac))
                b_next = np.pad(qb, (0, n - len(qb))) ^ np.pad(ac, (0, n - len(ac)))
                c_next = c_cur.copy()
            else:
                if not mp.Qsplit(b_cur.reshape(-1, 1))[:2].any():
                    ok = False
                    break
                a0 = int(rng.integers(0, 4096))
                a1 = int(rng.integers(1, 4096))
                qc = mp.Qmul(c_cur.reshape(-1, 1))[:, 0]
                ab = np.zeros(len(b_cur) + 1, dtype=np.int32)
                ab[:-1] ^= mul(a0, b_cur)
                ab[1:] ^= mul(a1, b_cur)
                n = max(len(qc), len(ab))
                b_next = np.pad(qc, (0, n - len(qc))) ^ np.pad(ab, (0, n - len(ab)))
                c_next = b_cur.copy()
            if len(b_next) != m + 1 + r_in or b_next[-1] == 0:
                ok = False
                break
            b_cur, c_cur = b_next, c_next
        if not ok or len(b_cur) != 18 or b_cur[17] == 0:
            continue
        tr = trace_q_descent_monomial(b_cur, c_cur)
        if tr['tents'] != list(tents_hi_to_lo):
            continue
        gb, gc = b_cur.copy(), c_cur.copy()
        while gc.any():
            dc = int(np.flatnonzero(gc)[-1])
            gb, gc = gc[:dc + 1], rem(gb[:, None], gc[:dc + 1, None])[:, 0]
        if int(np.flatnonzero(gb)[-1]) != 0:
            continue
        tau = int(rng.integers(0, 4096))
        a_cur = np.pad(c_cur, (0, 1)) ^ mul(tau, b_cur)
        return a_cur, b_cur
    raise RuntimeError(f'Failed constructing multi-tent {tents_hi_to_lo}')


def word_solve_marker(a, b, payload):
    """Exact word-level solver matching marker.py's c[0] ^= b[-1] stop lift."""
    # Homogeneous single-pair batch (all columns share identical (a, b))
    width = b.shape[1]
    tape = {}
    g_arr = mp.zeros(34, width)
    saved = np.zeros(width, dtype=np.int32)
    f = mp.const('top', mp.const('pack', payload, False, False), False, False)
    sc = I[b[17]]
    tau = mul(a[17], sc)
    c = a[:17] ^ mul(tau, b[:17])
    g_arr[-1] = mul(f[-1], sc)
    f = f[:-1] ^ mp.lin(mp.TOP, mul(g_arr[-1], b[:17]))
    bb = mp.const('grid', b, False, False)
    cc = mp.const('grid', c, False, False)
    ff = mp.const('grid', f, False, False)
    st = Counter()
    for m in range(17, 0, -1):
        remzero = ~np.any(mp.qdigit(cc), axis=0)
        exc = remzero & cc.any(axis=0)
        bad_f = bool(exc.all())
        assert not (exc.any() and not bad_f)
        stop = remzero & ~exc
        saved[stop] ^= m
        cc[0, stop] ^= bb[-1, stop]  # exact marker.py lift!
        if m == 1:
            g_arr[0] = mul(ff[0], I[cc[0]])
            break
        if bad_f:
            bb, cc = cc, bb
        u_d, v_d = len(cc) - 1, len(bb) - 1
        cd = mp.qdigit(cc)
        ic = mp.reciprocal(cd)
        alpha = mp.ext(ic, bb[:2])
        gamma = mp.ext(ic, ff[:2], False)
        mp.tails(alpha, gamma, cc, bb[2:], ff[2:], bad_f, False, st)
        g_arr[2 * m - 3:2 * m - 1] = gamma
        flip = u_d > v_d - 2
        tape[m] = alpha, bad_f, flip
        bb, cc = (cc, bb[2:]) if flip else (bb[2:], cc)
        ff = ff[2:]
    g_arr, _ = mp.turn(g_arr, tape, False, st)
    ff = mul(g_arr[:1], I[cc[0]])
    cc[0, saved == 1] ^= bb[-1, saved == 1]
    saved[saved == 1] ^= 1
    for m in range(2, 18):
        alpha, bad_f, flip = tape.pop(m)
        cc, r_arr = (bb, cc) if flip else (cc, bb)
        gamma = g_arr[2 * m - 3:2 * m - 1]
        cd = mp.qdigit(cc)
        mp.tails(alpha, gamma, cc, r_arr, ff, bad_f, True, st)
        d_dig = mp.ext(cd, alpha)
        ic = mp.reciprocal(cd)
        t_dig = mp.ext(ic, gamma, True)
        bb = np.vstack((d_dig, r_arr))
        ff = np.vstack((t_dig, ff))
        if bad_f:
            bb, cc = cc, bb
        cc[0, saved == m] ^= bb[-1, saved == m]
        saved[saved == m] ^= m
    ff = mp.const('grid', ff, True, False)
    h = mul(g_arr[-1] ^ np.bitwise_xor.reduce(mul(b[:17], mp.lin(mp.TOP_TRANS, ff)), axis=0), I[b[17]])
    return mp.const('pack', mp.const('top', np.vstack((ff, h)), True, False), True, False)


def build_structured_exceptional_suite():
    rng = np.random.default_rng(20261229)
    pairs = []
    specs = []

    for m in range(17, 2, -1):
        a, b = build_pair_hitting_clock(m, rng, stop_s=0)
        pairs.append((a, b))
        specs.append(dict(kind='single_clock', m=m, e_max=1))

    b_x17 = np.zeros(18, dtype=np.int32)
    b_x17[17] = 1
    for e in range(1, 9):
        qe = q_poly_pow(e)
        max_s = 16 - 2 * e
        s_list = list(range(0, max_s + 1)) if max_s < 8 else [0, 1, 2, max_s // 2, max_s - 2, max_s - 1, max_s]
        for s_sh in s_list:
            c = np.zeros(17, dtype=np.int32)
            c[s_sh:s_sh + len(qe)] = qe
            tau = int(rng.integers(1, 4096))
            a = np.pad(c, (0, 1)) ^ mul(tau, b_x17)
            pairs.append((a, b_x17.copy()))
            specs.append(dict(kind='monomial_Qe', e=e, stop_s=s_sh, e_max=e))

    for tents in [
        [(17, 1), (13, 1), (9, 1), (5, 1)],
        [(16, 1), (12, 1), (8, 1), (4, 1)],
        [(17, 2), (10, 2)],
        [(17, 3), (8, 3)],
        [(15, 2), (7, 1)],
    ]:
        a, b = build_multi_tent_pair(tents, rng)
        pairs.append((a, b))
        specs.append(dict(kind='multi_tent', tents=tents, e_max=max(e for _, e in tents)))

    for m, s_sh in [(17, 14), (17, 7), (15, 5), (12, 4), (9, 3), (6, 1)]:
        a, b = build_pair_hitting_clock(m, rng, stop_s=s_sh)
        pairs.append((a, b))
        specs.append(dict(kind='bad_plus_stop', m=m, stop_s=s_sh, e_max=1))

    for _ in range(4):
        p15 = rng.integers(0, 4096, size=16, dtype=np.int32)
        p15[-1] = int(rng.integers(1, 4096))
        b = mp.Qmul(p15.reshape(-1, 1))[:, 0]
        c = rng.integers(0, 4096, size=17, dtype=np.int32)
        while not mp.Qsplit(c.reshape(-1, 1))[:2].any():
            c[0] ^= 1
        a = np.pad(c, (0, 1)) ^ mul(int(rng.integers(0, 4096)), b)
        pairs.append((a, b))
        specs.append(dict(kind='regular_Q_div_B', e_max=0))

    cols_per = 16
    xs, ys, col_emax = [], [], []
    for (a, b), sp in zip(pairs, specs):
        c17 = rem(a[:, None], b[:, None])[:, 0]
        tr = trace_q_descent_monomial(b, c17)
        sp['observed_tents'] = tr['tents']
        sp['observed_max_r'] = tr['max_r']
        sp['observed_stop'] = tr['stop_m']
        for m_tent, e_tent in tr['tents']:
            bm_t, cm_t, rm_t = tr['states'][m_tent]
            assert rm_t == 0
            fm_t = rng.integers(0, 4096, size=2 * m_tent - 1, dtype=np.int32)
            blk_t = word_tent_block(bm_t, cm_t, fm_t, m_tent)
            assert blk_t['e'] == e_tent and blk_t['m_out'] == m_tent - 2 * e_tent
            b_exit, c_exit, r_exit = tr['states'][m_tent - 2 * e_tent]
            assert r_exit == 0
            assert np.array_equal(blk_t['b_next'], b_exit)
            assert np.array_equal(blk_t['c_next'], c_exit)
        s_stop = tr['stop_m']
        pay = rng.integers(0, 4096, size=(34, cols_per), dtype=np.int32)
        if s_stop > 0:
            x_free = rng.integers(0, 4096, size=(17, cols_per), dtype=np.int32)
            z_free = rng.integers(0, 4096, size=(17, cols_per), dtype=np.int32)
            F = np.zeros((34, cols_per), dtype=np.int32)
            for i in range(18):
                if b[i]:
                    F[i:i + 17] ^= mul(int(b[i]), x_free)
            for i in range(17):
                if c17[i]:
                    F[i:i + 17] ^= mul(int(c17[i]), z_free)
            pay = mp.const('pack', F, True, True)
        A_m = np.repeat(a[:, None], cols_per, axis=1)
        B_m = np.repeat(b[:, None], cols_per, axis=1)
        aa, bb, y_mp, st, _ = mp.solve(A_m, B_m, pay)
        eq(aa, A_m)
        eq(bb, B_m)
        assert int(st[0]) == s_stop
        # Normalize (a, b) by b[-1] for marker-lift check, OR compute exact
        # marker.py lift (c[0] ^= b[-1]): note scaling (a, b) -> (a/b17, b/b17)
        # gives monic b[-1]=1 where mp.solve's c[0]^=1 == marker.py's c[0]^=b[-1],
        # and scaling the solution y by 1/b17^2? Check directly with word_solve_marker!
        y = word_solve_marker(A_m, B_m, pay)
        if s_stop == 0:
            eq(y, y_mp)
        else:
            eq(y[s_stop:17], y_mp[s_stop:17])
            eq(y[17 + s_stop:], y_mp[17 + s_stop:])
        T_vec = rng.integers(0, 4096, size=(1, cols_per), dtype=np.int32)
        xv = np.empty((36, cols_per), dtype=np.int32)
        xv[0::2] = A_m
        xv[1::2] = B_m
        zv = np.empty((35, cols_per), dtype=np.int32)
        zv[:34:2] = pay[:17]
        zv[1:34:2] = pay[17:]
        zv[34] = T_vec[0]
        Lv = np.empty((35, cols_per), dtype=np.int32)
        Lv[:34:2] = y[:17]
        Lv[1:34:2] = y[17:]
        Lv[34] = T_vec[0]
        xs.append(np.vstack((xv, zv)).T.astype(np.uint16))
        ys.append(np.vstack((xv, Lv)).T.astype(np.uint16))
        col_emax.extend([tr['max_r']] * cols_per)

    return np.vstack(xs), np.vstack(ys), specs, np.array(col_emax, dtype=np.int32)


def verify_theory_and_falsifications(neg8_meta):
    rng = np.random.default_rng(151515)
    neg8_results = []
    odd_pass, odd_fail, even_pass, even_fail = [], [], [], []
    for item in neg8_meta:
        m_hit = item['first_nonunit_m']
        tr = trace_q_descent_monomial(item['b17'], item['c17'])
        assert tr['tents'] == [(m_hit, 1)], (item['case'], tr['tents'])
        bm, cm, rm = tr['states'][m_hit]
        assert rm == 0
        fm = rng.integers(0, 4096, size=2 * m_hit - 1, dtype=np.int32)
        blk = word_tent_block(bm, cm, fm, m_hit)
        assert blk['e'] == 1 and blk['m_out'] == m_hit - 2
        mu_k1 = lattice_minima_Lk(bm, cm, 1)[:2]
        mu_k2 = lattice_minima_Lk(bm, cm, 2)[:2]
        assert mu_k1 == (0, 3) and mu_k2 == (2, 3)

        if m_hit % 2 == 1:
            odd_pass.append(item['case'])
            odd_status = dict(aligned=True, block=[m_hit, m_hit - 1],
                              r_exit=0, minima=list(mu_k2), balanced_exists=True)
            if m_hit < 17:
                b_up, c_up, r_up = tr['states'][m_hit + 1]
                assert r_up == 0
                mu_ev = lattice_minima_Lk(b_up, c_up, 2)[:2]
                assert mu_ev == (1, 4)
                even_fail.append(item['case'])
                even_status = dict(aligned=False, block=[m_hit + 1, m_hit],
                                   r_exit=1, minima=list(mu_ev), balanced_exists=False)
            else:
                even_fail.append(item['case'])
                even_status = dict(aligned=False, block=[17],
                                   r_exit=1, minima=list(mu_k1), balanced_exists=False)
        else:
            b_up, c_up, r_up = tr['states'][m_hit + 1]
            assert r_up == 0
            mu_od = lattice_minima_Lk(b_up, c_up, 2)[:2]
            assert mu_od == (1, 4)
            odd_fail.append(item['case'])
            odd_status = dict(aligned=False, block=[m_hit + 1, m_hit],
                              r_exit=1, minima=list(mu_od), balanced_exists=False)
            even_pass.append(item['case'])
            even_status = dict(aligned=True, block=[m_hit, m_hit - 1],
                               r_exit=0, minima=list(mu_k2), balanced_exists=True)

        neg8_results.append(dict(
            case=item['case'], weight=item['weight'], m=m_hit,
            single_step_minima=list(mu_k1), aligned_twostep_minima=list(mu_k2),
            static_odd_pair=odd_status, static_even_pair=even_status,
        ))

    assert len(odd_pass) == 4 and len(odd_fail) == 4
    assert len(even_pass) == 4 and len(even_fail) == 4

    b_x17 = np.zeros(18, dtype=np.int32)
    b_x17[17] = 1
    mult_table = []
    for e in range(1, 9):
        c_qe = q_poly_pow(e)
        f17 = rng.integers(0, 4096, size=33, dtype=np.int32)
        blk = word_tent_block(b_x17, c_qe, f17, 17)
        assert blk['e'] == e and blk['m_out'] == 17 - 2 * e
        k_checks = {}
        for k in range(1, 2 * e + 1):
            r_exp = k if k <= e else 2 * e - k
            mu1, mu2 = lattice_minima_Lk(b_x17, c_qe, k)[:2]
            assert (mu1, mu2) == (k - r_exp, k + 1 + r_exp)
            k_checks[str(k)] = dict(r_after_k=r_exp, mu1=mu1, mu2=mu2,
                                    balanced_exists=(r_exp == 0))
        mult_table.append(dict(
            multiplicity_e=e, min_balanced_block_k=2 * e,
            k_2_minima=[k_checks['2']['mu1'], k_checks['2']['mu2']],
            k_2_balanced=k_checks['2']['balanced_exists'],
            k_2e_minima=[k_checks[str(2 * e)]['mu1'], k_checks[str(2 * e)]['mu2']],
            k_2e_balanced=k_checks[str(2 * e)]['balanced_exists'],
        ))

    boundary_witnesses = []
    for mj in range(2, 17):
        a_w, b_w = build_pair_hitting_clock(mj + 1, rng, stop_s=0)
        c_w = rem(a_w[:, None], b_w[:, None])[:, 0]
        tr = trace_q_descent_monomial(b_w, c_w)
        assert tr['r_by_clock'][mj] == 1
        k_top = 17 - mj
        mu1, mu2 = lattice_minima_Lk(b_w, c_w, k_top)[:2]
        assert (mu1, mu2) == (k_top - 1, k_top + 2)
        boundary_witnesses.append(dict(
            boundary_m=mj, straddle_clock=mj + 1, r_at_boundary=1,
            top_block_k=k_top, minima=[mu1, mu2], balanced_exists=False,
        ))

    return dict(
        neg8_lattice_and_static_pairs=neg8_results,
        static_odd_pairs_passed_of_8=len(odd_pass),
        static_odd_pairs_falsified_of_8=len(odd_fail),
        static_even_pairs_passed_of_8=len(even_pass),
        static_even_pairs_falsified_of_8=len(even_fail),
        longer_multiplicities_e1_to_e8=mult_table,
        all_15_interior_boundaries_obstructed=len(boundary_witnesses) == 15,
        boundary_witnesses=boundary_witnesses,
    )


def run_gate_batch(src, tgt, solver, cap):
    n = len(src)
    w = [list(range(12 * i, 12 * (i + 1))) for i in range(71)]
    s = g.ExactGateSim(pack(src.T), n, cap - 852, 852)
    before = s.v.copy()
    f_led = solver(s, w, False)
    assert s.live == 852 and not any(s.v[i] for i in s.spare)
    equal(s, order(w), tgt.T)
    mid = s.next_mid
    ops = s.ops.copy()
    a = s.t_count()
    pending = len(s.hmr_targets)
    phase = ag.phase_probe(s, 852)
    after = s.ops.copy()
    b_led = solver(s, w, True)
    s.check_clean()
    assert s.v == before and s.phase == phase and s.live == 852
    assert s.hmr_checked_lanes == s.next_mid * n and not s.hmr_targets
    ret_ops = {k: int(s.ops[k] - after[k]) for k in s.ops if s.ops[k] - after[k]}
    return dict(
        rows=n,
        forward_T=int(a),
        return_T=int(s.t_count() - a),
        peak_Q=int(s.peak),
        HMR_forward=int(mid),
        HMR_return=int(s.next_mid - mid),
        sign_lane_pairs=int(s.hmr_checked_lanes),
        forward_ops={k: int(v) for k, v in ops.items()},
        return_ops=ret_ops,
        failed_values=0,
        failed_phases=0,
        unclean_scratch=0,
        forward_ledger=f_led,
        return_ledger=b_led,
        input_sha=sha(src),
        output_sha=sha(tgt),
        pending_at_phase=int(pending),
    )


def run_gate_falsification_e_overflow(src, tgt, solver, cap):
    n = len(src)
    w = [list(range(12 * i, 12 * (i + 1))) for i in range(71)]
    s = g.ExactGateSim(pack(src.T), n, cap - 852, 852)
    try:
        solver(s, w, False)
        out_ok = True
        try:
            equal(s, order(w), tgt.T)
        except AssertionError:
            out_ok = False
        unclean = sum(1 for i in s.spare if s.v[i])
        return dict(falsified=True, rows=n, forward_output_match=out_ok,
                    unclean_spare_bits=unclean, exception=None)
    except AssertionError as exc:
        return dict(falsified=True, rows=n, forward_output_match=False,
                    unclean_spare_bits=None, exception=type(exc).__name__)


def run_reference_sliced(solver, cap, quick=False):
    data, P = dw.data()
    cohorts = {}
    start = 0
    agg = None
    in_h = hashlib.sha256()
    out_h = hashlib.sha256()
    total_rows = 0
    total_signs = 0
    buf_x, buf_y = [], []
    buf_n = 0

    def flush_buf():
        nonlocal agg, total_rows, total_signs, buf_x, buf_y, buf_n
        if not buf_n:
            return
        xb = np.vstack(buf_x)
        yb = np.vstack(buf_y)
        in_h.update(xb.tobytes())
        out_h.update(yb.tobytes())
        r = run_gate_batch(xb, yb, solver, cap)
        total_rows += r['rows']
        total_signs += r['sign_lane_pairs']
        if agg is None:
            agg = r
        else:
            for k in ('peak_Q', 'forward_T', 'return_T', 'HMR_forward', 'HMR_return',
                      'forward_ledger', 'return_ledger', 'forward_ops', 'return_ops',
                      'pending_at_phase'):
                assert agg[k] == r[k], (k, agg[k], r[k])
        buf_x, buf_y, buf_n = [], [], 0

    for name, length in (('historical', 14), ('directed', 664), ('weighted', 102400)):
        take = 512 if quick and name == 'weighted' else length
        stat = Counter()
        hh = Hs('D_K', 'canonical')
        for pos in range(start, start + take, 2048):
            sl = slice(pos, min(pos + 2048, start + take))
            d = data[sl, :36].T.astype(np.int32)
            p = P[sl].T.astype(np.int32)
            x, y, K = quad.word_core(d, p)
            x16 = x.T.astype(np.uint16)
            y16 = y.T.astype(np.uint16)
            buf_x.append(x16)
            buf_y.append(y16)
            buf_n += len(x16)
            old_k = data[sl, 71:].T.astype(np.int32)
            for h_ord, idx in groups(first(d)):
                eq(rem(K[:, idx] ^ old_k[:, idx], d[h_ord:, idx]),
                   blank(35 - h_ord, len(d[0, idx])))
            stat['changed_K'] += pop((K != old_k).any(axis=0))
            stat['rows'] += len(x16)
            for key, rep in [('D_K', K), ('canonical', old_k)]:
                hh[key].update(canonical_bytes(np.vstack((d, rep))))
            if buf_n >= 26000:
                flush_buf()
        start += length
        cohorts[name] = dict(counts=dict(stat), hashes=hexes(hh), failed=0)
    flush_buf()

    agg = dict(agg)
    agg['rows'] = total_rows
    agg['sign_lane_pairs'] = total_signs
    agg['input_sha'] = in_h.hexdigest()
    agg['output_sha'] = out_h.hexdigest()
    return cohorts, agg


def write_json(name, obj):
    (HERE / name).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
        encoding='utf-8',
    )


def main():
    check7()
    quick = '--fast' in sys.argv

    neg8_x, neg8_y, neg8_meta = load_8_negative_supports()
    suite_x, suite_y, suite_specs, suite_emax = build_structured_exceptional_suite()
    print('BUILD suites neg8=', len(neg8_x), 'structured=', len(suite_x),
          'pairs=', len(suite_specs), flush=True)

    theory = verify_theory_and_falsifications(neg8_meta)
    print('VERIFIED theory: odd_pass/fail=',
          theory['static_odd_pairs_passed_of_8'], theory['static_odd_pairs_falsified_of_8'],
          'boundaries_obstructed=', theory['all_15_interior_boundaries_obstructed'], flush=True)

    full_neg8 = run_gate_batch(neg8_x, neg8_y, solve_gates_full, 950)
    print('VERIFIED gates_full neg8 (2768 cols): peak_Q=', full_neg8['peak_Q'],
          'fwd_T=', full_neg8['forward_T'], 'ret_T=', full_neg8['return_T'],
          'both_T=', full_neg8['forward_T'] + full_neg8['return_T'],
          'fwd_ledger=', full_neg8['forward_ledger'],
          'ret_ledger=', full_neg8['return_ledger'], flush=True)
    full_suite = run_gate_batch(suite_x, suite_y, solve_gates_full, 950)
    for k in ('peak_Q', 'forward_T', 'return_T', 'forward_ledger', 'return_ledger'):
        assert full_neg8[k] == full_suite[k]
    print('VERIFIED gates_full (e<=8): peak_Q=', full_suite['peak_Q'],
          'fwd_T=', full_suite['forward_T'], 'ret_T=', full_suite['return_T'],
          'both_T=', full_suite['forward_T'] + full_suite['return_T'],
          'fwd_ledger=', full_suite['forward_ledger'],
          'ret_ledger=', full_suite['return_ledger'], flush=True)

    e1_mask = suite_emax <= 1
    e2_mask = suite_emax == 2
    e1_neg8 = run_gate_batch(neg8_x, neg8_y, solve_gates_e1, 930)
    e1_suite = run_gate_batch(suite_x[e1_mask], suite_y[e1_mask], solve_gates_e1, 930)
    for k in ('peak_Q', 'forward_T', 'return_T', 'forward_ledger', 'return_ledger'):
        assert e1_neg8[k] == e1_suite[k]
    e1_falsified_e2 = run_gate_falsification_e_overflow(
        suite_x[e2_mask][:16], suite_y[e2_mask][:16], solve_gates_e1, 930
    )
    assert e1_falsified_e2['falsified'] and not e1_falsified_e2['forward_output_match']
    print('VERIFIED gates_e1 (sliding det=Q^2, e<=1): peak_Q=', e1_suite['peak_Q'],
          'fwd_T=', e1_suite['forward_T'], 'ret_T=', e1_suite['return_T'],
          'both_T=', e1_suite['forward_T'] + e1_suite['return_T'],
          'fwd_ledger=', e1_suite['forward_ledger'],
          'falsified_at_e2=', e1_falsified_e2, flush=True)

    pareto = []
    for em in (1, 2, 3, 4, 8):
        cap_q = 904 if em == 1 else (920 if em == 2 else (932 if em <= 4 else 938))
        if em == 1:
            res, fals = e1_suite, e1_falsified_e2
        elif em == 8:
            res, fals = full_suite, None
        else:
            sv = make_pure_tent_solver(em, target_q=cap_q)
            ok_m = suite_emax <= em
            res = run_gate_batch(suite_x[ok_m], suite_y[ok_m], sv, cap_q + 26)
            ov_m = suite_emax == (em + 1)
            fals = run_gate_falsification_e_overflow(suite_x[ov_m][:16], suite_y[ov_m][:16], sv, cap_q + 26)
            assert fals['falsified'] and not fals['forward_output_match']
        pareto.append(dict(
            e_max=em,
            verified_rows=res['rows'],
            peak_Q=res['peak_Q'],
            forward_T=res['forward_T'],
            return_T=res['return_T'],
            both_T=res['forward_T'] + res['return_T'],
            overhead_vs_deferred_T=res['forward_T'] + res['return_T'] - 104476,
            saving_vs_neon_regular_T=184836 - (res['forward_T'] + res['return_T']),
            forward_ledger=res['forward_ledger'],
            return_ledger=res['return_ledger'],
            falsified_at_e_plus_1=fals,
        ))
        print(f'PARETO e_max={em}: Q={res["peak_Q"]} both_T={res["forward_T"]+res["return_T"]}', flush=True)

    narrow_suite = run_gate_batch(suite_x, suite_y, solve_gates_full_narrow, 930)
    print(f'PARETO e_max=8 (narrow): Q={narrow_suite["peak_Q"]} both_T={narrow_suite["forward_T"]+narrow_suite["return_T"]}', flush=True)

    clocks_cov = sorted({m0 - j for sp in suite_specs for m0, e0 in sp['observed_tents'] for j in range(e0)})
    mults_cov = sorted({sp['observed_max_r'] for sp in suite_specs})
    assert clocks_cov == list(range(3, 18)) and mults_cov == list(range(0, 9))
    suite_coverage = dict(
        total_pairs=len(suite_specs),
        total_columns=len(suite_x),
        clocks_covered=clocks_cov,
        multiplicities_covered=mults_cov,
        all_tents_verified_by_word_tent_block=True,
    )

    ref_cohorts, full_ref = run_reference_sliced(solve_gates_full, full_suite['peak_Q'], quick=quick)
    _, e1_ref = run_reference_sliced(solve_gates_e1, e1_suite['peak_Q'], quick=quick)
    for k in ('peak_Q', 'forward_T', 'return_T', 'forward_ledger', 'return_ledger'):
        assert full_ref[k] == full_suite[k]
        assert e1_ref[k] == e1_suite[k]

    def_rec = read(R12 / 'receipts' / 'deferred.json')['VERIFIED']
    nr_rec = read(R12 / 'neon_regular' / 'receipt.json')['VERIFIED']
    if not quick:
        assert ref_cohorts == def_rec['cohorts']
        assert full_ref['input_sha'] == def_rec['physical']['input_sha']
        assert full_ref['output_sha'] == def_rec['physical']['output_sha']
        assert e1_ref['input_sha'] == def_rec['physical']['input_sha']
        assert e1_ref['output_sha'] == def_rec['physical']['output_sha']

    print('VERIFIED reference_full:', full_ref['rows'], 'Q=', full_ref['peak_Q'],
          'both_T=', full_ref['forward_T'] + full_ref['return_T'],
          'signs=', full_ref['sign_lane_pairs'], flush=True)
    print('VERIFIED reference_e1:', e1_ref['rows'], 'Q=', e1_ref['peak_Q'],
          'both_T=', e1_ref['forward_T'] + e1_ref['return_T'],
          'signs=', e1_ref['sign_lane_pairs'], flush=True)

    if quick:
        return

    full_both = full_ref['forward_T'] + full_ref['return_T']
    e1_both = e1_ref['forward_T'] + e1_ref['return_T']
    def_both = def_rec['physical']['forward_T'] + def_rec['physical']['return_T']
    nr_both = nr_rec['reference_gates']['forward_T'] + nr_rec['reference_gates']['return_T']

    verified = dict(
        scope='Simultaneous det=Q^2 / Q^(2e) block theory, sharp Q^k-lattice obstruction, Pure-Tent boundary fusion, and exact reversible gate solvers (both full e=1..8 and sliding det=Q^2 e<=1) on the 71-word DQI quadratic-place core.',
        spdx='Apache-2.0',
        script_sha256=digest(HERE / 'check.py'),
        baselines=dict(
            deferred_incomplete=dict(
                forward_T=def_rec['physical']['forward_T'],
                return_T=def_rec['physical']['return_T'],
                both_T=def_both,
                peak_Q=def_rec['physical']['peak_Q'],
                forward_ledger=def_rec['physical']['forward_ledger'],
                return_ledger=def_rec['physical']['return_ledger'],
            ),
            neon_regular_complete=dict(
                forward_T=nr_rec['reference_gates']['forward_T'],
                return_T=nr_rec['reference_gates']['return_T'],
                both_T=nr_both,
                peak_Q=nr_rec['reference_gates']['peak_Q'],
                forward_ledger=nr_rec['reference_gates']['forward_ledger'],
                return_ledger=nr_rec['reference_gates']['return_ledger'],
            ),
        ),
        algebraic_theory_and_falsification=theory,
        structured_suite_coverage=suite_coverage,
        pareto_by_multiplicity_cap=pareto,
        complete_solver_e8_narrow_920Q=dict(
            domain='All 15 clocks m=17..3, all multiplicities e=1..8 (narrow width target_q=920)',
            structured_suite_gates=narrow_suite,
            both_T=narrow_suite['forward_T'] + narrow_suite['return_T'],
            saving_vs_neon_regular_T=nr_both - (narrow_suite['forward_T'] + narrow_suite['return_T']),
            peak_Q_delta_vs_neon_regular=narrow_suite['peak_Q'] - nr_rec['reference_gates']['peak_Q'],
        ),
        complete_solver_e8=dict(
            domain='All 15 clocks m=17..3, all multiplicities e=1..8, all authentic stops C=0, zero oracle input, zero free routing',
            neg8_gates=full_neg8,
            structured_suite_gates=full_suite,
            reference_cohorts=ref_cohorts,
            reference_gates=full_ref,
            vs_deferred=dict(
                both_T_delta=full_both - def_both,
                peak_Q_delta=full_ref['peak_Q'] - def_rec['physical']['peak_Q'],
            ),
            vs_neon_regular=dict(
                both_T_delta=full_both - nr_both,
                peak_Q_delta=full_ref['peak_Q'] - nr_rec['reference_gates']['peak_Q'],
            ),
        ),
        sliding_twostep_solver_e1=dict(
            domain='All 15 clocks m=17..3 with multiplicity e<=1 (all 8 old negative supports + all 103078 reference inputs); explicitly falsified at e=2',
            neg8_gates=e1_neg8,
            structured_suite_e1_gates=e1_suite,
            reference_gates=e1_ref,
            falsification_at_e2=e1_falsified_e2,
            vs_deferred=dict(
                both_T_delta=e1_both - def_both,
                peak_Q_delta=e1_ref['peak_Q'] - def_rec['physical']['peak_Q'],
            ),
            vs_neon_regular=dict(
                both_T_delta=e1_both - nr_both,
                peak_Q_delta=e1_ref['peak_Q'] - nr_rec['reference_gates']['peak_Q'],
            ),
        ),
        word_level_vs_gate_level=dict(
            word_level_only=['algebraic_theory_and_falsification'],
            gate_level_exact=['pareto_by_multiplicity_cap', 'complete_solver_e8', 'sliding_twostep_solver_e1'],
        ),
        failed_values=0,
        failed_phases=0,
        unclean_scratch=0,
    )

    missing = [
        'direct conversion of all 35 digits from the 70 original moments',
        'coherent jump handling during extraction',
        'global full-circuit integration and qualification',
    ]
    projected = dict(
        build=False,
        net_saving=None,
        new_score=None,
        full_T=None,
        full_Q=None,
        missing=missing,
    )
    handoff = dict(
        spdx='Apache-2.0',
        owner='neon_twostep',
        build=False,
        net_saving=None,
        status='VERIFIED_GATES_AND_SHARP_OBSTRUCTION',
        report='REPORT.md',
        program='check.py',
        receipt='receipt.json',
        reference_rows=full_ref['rows'],
        neg8_rows=full_neg8['rows'],
        structured_exceptional_rows=full_suite['rows'],
        complete_e8=dict(
            forward_T=full_ref['forward_T'],
            return_T=full_ref['return_T'],
            both_T=full_both,
            peak_Q=full_ref['peak_Q'],
            saving_vs_neon_regular_T=nr_both - full_both,
            overhead_vs_deferred_T=full_both - def_both,
            peak_Q_delta_vs_neon_regular=full_ref['peak_Q'] - nr_rec['reference_gates']['peak_Q'],
        ),
        sliding_twostep_e1=dict(
            forward_T=e1_ref['forward_T'],
            return_T=e1_ref['return_T'],
            both_T=e1_both,
            peak_Q=e1_ref['peak_Q'],
            saving_vs_neon_regular_T=nr_both - e1_both,
            overhead_vs_deferred_T=e1_both - def_both,
            falsified_at_e2=True,
        ),
        interface=dict(
            complete_drop_in='solve_gates_full(s, w, reverse)',
            complete_narrow_drop_in='solve_gates_full_narrow(s, w, reverse)',
            sliding_e1_drop_in='solve_gates_e1(s, w, reverse)',
            parameterized_factory='make_pure_tent_solver(e_max, target_q)',
            word_tent_block='word_tent_block(b_poly, c_poly, f_poly, m)',
            lattice_obstruction='lattice_minima_Lk(b_poly, c_poly, k)',
        ),
        failed=0,
        missing=missing,
    )
    write_json('receipt.json', dict(VERIFIED=verified, PROJECTED=projected))
    write_json('handoff.json', handoff)
    print('WROTE receipt.json and handoff.json cleanly.', flush=True)


if __name__ == '__main__':
    main()
