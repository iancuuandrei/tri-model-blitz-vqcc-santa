# SPDX-License-Identifier: Apache-2.0
"""Fixed-geometry reversible quadratic-place solver handling nonzero C divisible
by Q at clocks m=17..3, genuine C=0 stops, and full exact inverse.

Includes:
1. Algebraic obstruction checks for local shear C += kB (fixed-shift truncation
   and equal-degree fixed-flip schedule) and exact SL_2 conjugacy to role swap.
2. Exact fixed-geometry reversed-overflow packing (word-level and gate-level),
   preserving the exact 71-word register layout, tape slots, 17-word central
   tap positions, and single-flag genuine-stop mechanism of ../chair/quadratic.py.
3. Verification on independent directed exceptional inputs covering every clock
   m=17..3, multiplicities 1..8, combined bad+stop and Q|B (alpha=0) cases, plus
   all 103078 public Google VQCC DQI benchmark inputs.
"""
from pathlib import Path
from collections import Counter
from functools import cache
import hashlib
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT12 = HERE.parent
LAB = ROOT12.parent
sys.path.insert(0, str(ROOT12 / 'chair'))

from digit import *
from marker import param
import quadratic as quad
from pair import cswap

D_CONST = 2048  # Q(X) = X^2 + X + 2048, Tr(2048) = 1.


# ---------------------------------------------------------------------------
# 1. Helper linear/conditional gate primitives
# ---------------------------------------------------------------------------

def cswap1(s, ctrl, a, b):
    """Single-qubit Fredkin gate: 1 CCX."""
    s.cx(a, b)
    s.ccx(ctrl, b, a)
    s.cx(a, b)


def cswap_words(s, ctrl, xs, ys):
    for a, b in zip(xs, ys, strict=True):
        cswap(s, ctrl, a, b)


def zero_narrow(s, words, target, ctrl):
    """Compute target ^= ctrl & all(w == 0 for w in words) with bounded ancillas.
    Uses direct `zero` for <= 3 words (<= 36 bits), and 2-word chunks (24 bits)
    otherwise so scratch stays well below the digit_service peak.
    """
    if not words:
        s.cx(ctrl, target)
        return
    if len(words) <= 3:
        zero(s, sum(words, []), target, ctrl)
        return
    chunks = [sum(words[i:i + 2], []) for i in range(0, len(words), 2)]
    bits = [s.alloc(1) for _ in chunks]
    for ch, b in zip(chunks, bits):
        zero(s, ch, b)
    for b in bits:
        s.x(b)
    zero(s, bits, target, ctrl)
    for b in bits:
        s.x(b)
    for ch, b in reversed(list(zip(chunks, bits))):
        zero(s, ch, b)
    for b in reversed(bits):
        s.release(b)


def unary_inc(s, ctrl, u, limit):
    """Increment unary prefix u[0..limit-1] (1^r 0^{limit-r} -> 1^{r+1} 0^{limit-r-1})
    controlled on ctrl, assuming r <= limit - 1 when ctrl == 1.
    """
    if limit <= 0:
        return
    for k in range(limit - 1, 0, -1):
        cswap1(s, ctrl, u[k], u[k - 1])
    s.cx(ctrl, u[0])


def unary_dec(s, ctrl, u, limit):
    """Exact inverse of unary_inc: decrement unary prefix u[0..limit-1] on ctrl."""
    if limit <= 0:
        return
    s.cx(ctrl, u[0])
    for k in range(0, limit - 1):
        cswap1(s, ctrl, u[k], u[k + 1])


def and_bit(s, a, b, inv_a=False, inv_b=False):
    """Allocate 1 ancilla = (a^inv_a) & (b^inv_b) and return (bit, close_fn)."""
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
        if inv_a:
            s.x(a)
        if inv_b:
            s.x(b)
        s.ccx(a, b, t)
        if inv_b:
            s.x(b)
        if inv_a:
            s.x(a)
        s.release(t)

    return t, close


def g_axpy_pair(s, ctrl, src, dst_d, dst_1, scalar_d):
    """Controlled dst_d ^= scalar_d * src and dst_1 ^= src (when ctrl is not None).
    If ctrl is None, unconditional (0 CCX). Uses 12 CCX for both when ctrl is set.
    """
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
    """Transpose of g_axpy_pair: dst ^= ctrl * (scalar_d * src_d + src_1).
    Uses 12 CCX (no HMR debt) when ctrl is set, 0 CCX when ctrl is None.
    """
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


# ---------------------------------------------------------------------------
# 2. Public tensor plans for high-overflow RHS tail (P_hi) and tap(p) split
# ---------------------------------------------------------------------------

def r_cap(m):
    """Maximum possible imbalance r_m at clock m (1 <= m <= 17)."""
    return min(17 - m, m - 1)


def r_bad_cap(m):
    """Maximum possible imbalance r_m when bad[m] == 1 (3 <= m <= 17)."""
    return min(17 - m, m - 3)


@cache
def qtail_slice_plan(f_len, lo, hi):
    """Linear-rank bilinear plan for (digit * P[lo:hi]) // Q in the Q-basis,
    mapping digit (len 2) and Q-basis slice P[lo:hi] (len w = hi - lo, lo >= 1)
    to the output Q-basis array of length f_len.
    Returns (out_off, out_len, [(u, v, t), ...]) checked by exact tensor equality.
    """
    assert 1 <= lo < hi
    w = hi - lo
    if lo == 1:
        # Standard tail plan on P[1:hi] (length w = hi - 1) -> output[0:w].
        return 0, w, quad.plans('tail', w)

    q0 = lo // 2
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

    assert out_off >= 0 and out_off + out_len <= f_len, (f_len, lo, hi, out_off, out_len)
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

    # Independent verification against full Q-basis multiplication + Qsplit!
    N = hi
    q2m = mp.change('grid', N, True, True)
    full_out_q = mp.matrix('grid', f_len)
    for i in range(2):
        prod_m = np.zeros((N + 1, w), dtype=np.int32)
        prod_m[i:i + N, :] = q2m[:, lo:hi]
        quot_m = mp.Qsplit(prod_m)[2:]
        quot_pad = np.zeros((f_len, w), dtype=np.int32)
        quot_pad[:len(quot_m), :] = quot_m
        want = mp.mm(full_out_q, quot_pad)
        assert not want[:out_off].any() and not want[out_off + out_len:].any()
        got = mp.mm(p, mul(a[:, i:i + 1], b))
        eq(got, want[out_off:out_off + out_len])

    plan = [(tuple(map(int, u)), tuple(map(int, v)), tuple(map(int, t)))
            for u, v, t in zip(a, b, p.T, strict=True)]
    return out_off, out_len, plan


@cache
def hi_tail_plan(m):
    """Word-level wrapper returning the full P_hi plan for clock m in 3..17."""
    h = 1 + r_bad_cap(m)
    return qtail_slice_plan(2 * m - 3, m, m + h)


@cache
def tap_blocks(p):
    """Split matrix(('tap', p), N_max) into its 2x2 diagonal block A and
    off-diagonal block B = T[:2, 2:] (shape (2, N_max - 2)).
    """
    m = p + 9
    N_max = (10 - p) + r_cap(m - 1)
    x = np.vstack((mp.zeros(2 * p - 2, N_max), mp.eye(N_max)))
    t = mp.eye(N_max)
    t[0] = mp.split_power(x, p)
    t[1] = mp.split_power(np.vstack((mp.zeros(1, N_max), x)), p)
    A = t[:2, :2].copy()
    B = t[:2, 2:].copy()
    # Cross-check prefix against mp.matrix(('tap', p), 10 - p)
    eq(t[:10 - p, :10 - p], mp.matrix(('tap', p), 10 - p))
    return A, B


@cache
def factor_2x2(p, up, rev):
    A, _ = tap_blocks(p)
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


# ---------------------------------------------------------------------------
# 3. Fixed-geometry gate solver (exact reversed-overflow packing)
# ---------------------------------------------------------------------------

def detect_and_stop(s, m, b_slot, c_slot, flag, bad_bit, u, up):
    """Reversible distinction of genuine stop (c_m == 0) vs exceptional (Q | c_m, c_m != 0).
    At m=1,2: identical to marker.py (bad is impossible).
    At m=3..17:
      stop    = [c_slot[:2] == 0] & (~u[0]) & [c_slot[2:] == 0]
      bad[m] ^= [c_slot[:2] == 0] ^ stop
    Preserves marker.py's single-flag hit() uncomputation for genuine stops.
    """
    if m <= 2:
        from marker import mark
        mark(s, m, b_slot[-1], b_slot[0], c_slot[0], c_slot[1] if m == 2 else [], flag, up)
        return

    remz = s.alloc(1)
    stop = s.alloc(1)

    def step_A():
        zero(s, c_slot[0] + c_slot[1], remz)

    def step_B():
        # stop ^= remz & (~u[0]) & [c_slot[2:] == 0]
        if m == 17:
            # r_17 == 0 statically, so u[0] == 0 always.
            zero_narrow(s, c_slot[2:], stop, remz)
        else:
            g_bit, close_g = and_bit(s, remz, u[0], inv_a=False, inv_b=True)
            zero_narrow(s, c_slot[2:], stop, g_bit)
            close_g()

    def step_C():
        s.cx(remz, bad_bit)
        s.cx(stop, bad_bit)

    def step_D():
        s.cx(bad_bit, remz)
        s.cx(stop, remz)

    def step_E():
        s.cx(stop, flag)
        cadd(s, stop, b_slot[-1], c_slot[0])

    def step_F():
        def tilt():
            axpy(s, b_slot[-1], c_slot[0], 1 ^ M.mul(2, param(m)))
            axpy(s, b_slot[0], c_slot[0], 2)
        tilt()
        zero(s, c_slot[0], stop, flag)
        tilt()

    if not up:
        step_A()
        step_B()
        step_C()
        step_D()
        step_E()
        step_F()
    else:
        step_F()
        step_E()
        step_D()
        step_C()
        step_B()
        step_A()

    s.release(stop)
    s.release(remz)


def common_ext(s, m, b_slot, c_slot, f_slot, bad_bit, u, trans):
    """Fixed-geometry denominator + RHS tail update at clock m (2 <= m <= 17).
    Keeps <= 3 simultaneously masked words (<= 39 ancillas, below digit_service
    peak) while aligning extra chunks to even Q-basis indices so rank overhead
    is minimized (0 overhead when R <= 3).
    """
    R = r_cap(m)
    split = max(1, m - R)
    # Choose first prefix end hi0 so:
    # - if remaining masked count m - split <= 3: hi0 = m (zero split overhead!)
    # - else: hi0 = split + 2 or split + 3 chosen EVEN (<= 3 masked words in prefix!)
    if m - split <= 3:
        hi0 = m
    else:
        hi0 = split + 3 if (split + 3) % 2 == 0 else split + 2

    # 1a) Prefix c_slot[0 : hi0] (indices [split : hi0] masked, at most 3 words!)
    c_pref = list(c_slot[:hi0])
    unmasks0 = []
    for idx in range(split, hi0):
        k = m - 1 - idx
        if m >= 3:
            off_bit, close_off = and_bit(s, u[k], bad_bit, inv_a=False, inv_b=True)
            s.x(off_bit)
            w_m, done_m = mask(s, off_bit, c_slot[idx])
            s.x(off_bit)
            c_pref[idx] = w_m
            unmasks0.append((done_m, close_off, off_bit))
        else:
            s.x(u[0])
            w_m, done_m = mask(s, u[0], c_slot[idx])
            s.x(u[0])
            c_pref[idx] = w_m
            unmasks0.append((done_m, None, None))

    quad.common(s, b_slot, c_pref, f_slot, trans)

    for done_m, close_off, off_bit in reversed(unmasks0):
        if off_bit is not None:
            s.x(off_bit)
        else:
            s.x(u[0])
        done_m()
        if off_bit is not None:
            s.x(off_bit)
            close_off()
        else:
            s.x(u[0])

    # 1b) Remaining masked suffix c_slot[hi0 : m] in even-aligned <=3-word chunks
    lo = hi0
    while lo < m:
        if m - lo <= 3:
            hi = m
        else:
            hi = lo + 2  # stays even so next chunk is also even-aligned!
        chunk_w = []
        unmasks = []
        for idx in range(lo, hi):
            k = m - 1 - idx
            off_bit, close_off = and_bit(s, u[k], bad_bit, inv_a=False, inv_b=True)
            s.x(off_bit)
            w_m, done_m = mask(s, off_bit, c_slot[idx])
            s.x(off_bit)
            chunk_w.append(w_m)
            unmasks.append((done_m, close_off, off_bit))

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

        for done_m, close_off, off_bit in reversed(unmasks):
            s.x(off_bit)
            done_m()
            s.x(off_bit)
            close_off()
        lo = hi

    # 2) High overflow pivot P_hi = b_m[m .. m+Rb] (m >= 3) in even-aligned <=3-word chunks
    if m >= 3:
        Rb = r_bad_cap(m)
        h = 1 + Rb
        off_j = 0
        while off_j < h:
            if h - off_j <= 3:
                end_j = h
            else:
                # Choose end_j in {off_j + 2, off_j + 3} so (m + end_j) is EVEN!
                end_j = off_j + 3 if (m + off_j + 3) % 2 == 0 else off_j + 2
            hi_words = []
            hi_clean = []
            for j in range(off_j, end_j):
                if j == 0:
                    w0, done0 = mask(s, bad_bit, b_slot[m])
                    hi_words.append(w0)
                    hi_clean.append((done0, None))
                else:
                    k = j - 1
                    act, close_act = and_bit(s, bad_bit, u[k])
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


def rotate_right2(s, w, inverse=False):
    """Cyclic permutation of word list w (len >= 2):
    forward:  [w0, w1, ..., w_{n-3}, g0, g1] -> [g0, g1, w0, ..., w_{n-3}]
    inverse:  [g0, g1, w0, ..., w_{n-3}] -> [w0, w1, ..., w_{n-3}, g0, g1]
    Uses pure SWAPs (0 CCX).
    """
    n = len(w)
    if n <= 2:
        return
    if not inverse:
        # Move last two elements to positions 0, 1 while preserving order.
        for i in range(n - 2, 0, -1):
            s.swap(w[i], w[i - 1])
        for i in range(n - 1, 1, -1):
            s.swap(w[i], w[i - 1])
    else:
        for i in range(1, n - 1):
            s.swap(w[i + 1], w[i])
        for i in range(0, n - 2):
            s.swap(w[i + 1], w[i])


def inner_join(s, m, V_next, V_prev, noflip_bit, u, up, rev):
    """Fixed-geometry Q*z + gamma_m in monomial basis for inner clock m in 2..9.
    V_next = R_prev + new2 (len m), V_prev has len m - 1.
    u holds r_{m-1} (max R_prev = r_cap(m - 1)).
    """
    L_R = m - 2
    Rp = r_cap(m - 1)  # max r_{m-1}
    # Extended array A (after rotating new2 to front of V_next):
    # A[0..m-1] = V_next[0..m-1],
    # A[m] = V_prev[L_R],
    # A[m + 1 + k] = V_prev[L_R - 1 - k] for k = 0..Rp-1.
    A = list(V_next) + [V_prev[L_R]] + [V_prev[L_R - 1 - k] for k in range(Rp)]
    M_steps = L_R + 1 + Rp  # j = 0 .. M_steps - 1

    # Compute active control bit for each j (None means statically active=1).
    # For j < L_R - Rp: statically 1.
    # For L_R - Rp <= j < L_R (k = L_R - 1 - j in 0..Rp-1): active iff noflip | (~u[k]) = ~( (~noflip) & u[k] ).
    # For j == L_R: active iff noflip.
    # For j == L_R + 1 + k (k in 0..Rp-1): active iff noflip & u[k].
    def run_step(j, trans):
        if j < L_R - Rp:
            if trans:
                g_axpy_pair_T(s, None, A[j], A[j + 1], A[j + 2], D_CONST)
            else:
                g_axpy_pair(s, None, A[j + 2], A[j], A[j + 1], D_CONST)
        elif j < L_R:
            k = L_R - 1 - j
            off, close_off = and_bit(s, noflip_bit, u[k], inv_a=True, inv_b=False)
            s.x(off)
            if trans:
                g_axpy_pair_T(s, off, A[j], A[j + 1], A[j + 2], D_CONST)
            else:
                g_axpy_pair(s, off, A[j + 2], A[j], A[j + 1], D_CONST)
            s.x(off)
            close_off()
        elif j == L_R:
            if trans:
                g_axpy_pair_T(s, noflip_bit, A[j], A[j + 1], A[j + 2], D_CONST)
            else:
                g_axpy_pair(s, noflip_bit, A[j + 2], A[j], A[j + 1], D_CONST)
        else:
            k = j - (L_R + 1)
            act, close_act = and_bit(s, noflip_bit, u[k])
            if trans:
                g_axpy_pair_T(s, act, A[j], A[j + 1], A[j + 2], D_CONST)
            else:
                g_axpy_pair(s, act, A[j + 2], A[j], A[j + 1], D_CONST)
            close_act()

    if not up:
        rotate_right2(s, V_next, inverse=False)
        for j in range(M_steps):
            run_step(j, trans=rev)
    else:
        for j in range(M_steps - 1, -1, -1):
            run_step(j, trans=not rev)
        rotate_right2(s, V_next, inverse=True)


def outer_trim(s, m, R_prev, V_prev, noflip_bit, u, up, rev):
    """Fixed-geometry trim(z) = (Q*z)[2:] for outer clock m in 10..17 (p = m - 9).
    u holds r_{m-1}. For m=17, noflip_bit is None (always 0).
    """
    p = m - 9
    L_R = 9 - p
    Rp = r_cap(m - 1)  # max r_{m-1}
    # When noflip=1 (only m <= 16), r_{m-1} <= 16 - m = L_R - 2.
    R_nf = max(0, 16 - m)
    if m <= 16:
        A = list(R_prev) + [V_prev[L_R]] + [V_prev[L_R - 1 - k] for k in range(R_nf)]
    else:
        A = list(R_prev)
    M_len = len(A)
    if M_len <= 1:
        return

    # Active indicator for A[idx]:
    # idx < L_R - Rp: statically 1
    # L_R - Rp <= idx < L_R (k = L_R - 1 - idx): noflip | (~u[k])  (for m=17: ~u[k])
    # idx == L_R: noflip
    # idx == L_R + 1 + k: noflip & u[k]
    def get_act(idx):
        if idx < L_R - Rp:
            return None, lambda: None
        if idx < L_R:
            k = L_R - 1 - idx
            if noflip_bit is None:
                s.x(u[k])
                return u[k], lambda k=k: s.x(u[k])
            off, close_off = and_bit(s, noflip_bit, u[k], inv_a=True, inv_b=False)
            s.x(off)
            return off, lambda off=off, close_off=close_off: (s.x(off), close_off())
        if idx == L_R:
            return noflip_bit, lambda: None
        k = idx - (L_R + 1)
        return and_bit(s, noflip_bit, u[k])

    def run_idx(idx, trans):
        # Single-mask-per-idx factorization of T:
        # Forward (idx = 1 .. M_len - 1): A[idx-2] ^= D * act[idx]*A[idx]; A[idx-1] ^= act[idx]*A[idx]
        # Transpose (idx = M_len - 1 .. 1): A[idx] ^= act[idx] * (D * A[idx-2] + A[idx-1])
        ctrl, close_c = get_act(idx)
        dst_d = A[idx - 2] if idx >= 2 else None
        dst_1 = A[idx - 1]
        if trans:
            g_axpy_pair_T(s, ctrl, dst_d, dst_1, A[idx], D_CONST)
        else:
            g_axpy_pair(s, ctrl, A[idx], dst_d, dst_1, D_CONST)
        close_c()

    if not up:
        for idx in range(1, M_len):
            run_idx(idx, trans=rev)
    else:
        for idx in range(M_len - 1, 0, -1):
            run_idx(idx, trans=not rev)


def outer_tap(s, m, R_prev, V_prev, bad_bit, noflip_bit, u, up, rev):
    """Fixed-geometry tap(p) on x for outer clock m in 10..17 (p = m - 9).
    x[0..1] always sits in V_prev[0..1].
    x[2..L_V-1] sits in V_prev[2..L_V-1], masked OFF at L_R (on noflip) and
      L_R - 1 - k (on noflip & u[k], k < 16 - m).
    x[L_V + k] sits in R_prev[L_R - 1 - k] (k < r_cap(m - 1)), active ONLY on
      bad_bit & u[k].
    """
    p = m - 9
    L_R = 9 - p
    L_V = 10 - p
    Rp = r_cap(m - 1)
    R_nf = max(0, 16 - m)
    _, B = tap_blocks(p)
    t0, t1 = V_prev[0], V_prev[1]

    def apply_offdiag(trans):
        def couple(ctrl, word, col_idx):
            c0 = int(B[0, col_idx])
            c1 = int(B[1, col_idx])
            if not (c0 or c1):
                return
            if not trans:
                if ctrl is None:
                    if c0:
                        axpy(s, word, t0, c0)
                    if c1:
                        axpy(s, word, t1, c1)
                else:
                    v, done = mask(s, ctrl, word)
                    if c0:
                        axpy(s, v, t0, c0)
                    if c1:
                        axpy(s, v, t1, c1)
                    done()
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

        # 1) V_prev[j] for j = 2 .. L_V - 1 (col_idx = j - 2)
        for j in range(2, L_V):
            if m <= 16 and j == L_R:
                # active iff ~noflip
                s.x(noflip_bit)
                couple(noflip_bit, V_prev[j], j - 2)
                s.x(noflip_bit)
            elif m <= 16 and L_R - R_nf <= j < L_R:
                k = L_R - 1 - j
                off, close_off = and_bit(s, noflip_bit, u[k])
                s.x(off)
                couple(off, V_prev[j], j - 2)
                s.x(off)
                close_off()
            else:
                couple(None, V_prev[j], j - 2)

        # 2) Overflow x[L_V + k] in R_prev[L_R - 1 - k] for k = 0 .. Rp - 1 (active iff bad & u[k])
        for k in range(Rp):
            act, close_act = and_bit(s, bad_bit, u[k])
            couple(act, R_prev[L_R - 1 - k], L_V + k - 2)
            close_act()

    # M = [[I, B],[0, I]] [[A, 0],[0, I]]
    # up=False, rev=False (M):    A, then offdiag(trans=False)
    # up=True,  rev=True  (M^-1): offdiag(trans=False), then A^-1
    # up=True,  rev=False (M^T):  offdiag(trans=True), then A^T
    # up=False, rev=True  (M^-T): A^-T, then offdiag(trans=True)
    if not up:
        apply_2x2(s, p, [t0, t1], up=False, rev=rev)
        apply_offdiag(trans=rev)
    else:
        apply_offdiag(trans=not rev)
        apply_2x2(s, p, [t0, t1], up=True, rev=rev)


def masked_x_conv(s, m, tag, q_wire, V_prev, dst, noflip_bit, u, trans):
    """Apply update(s, tag, q_wire, x_masked, dst, trans) for middle_ext.
    Splits src_list = V_prev[start_idx:] into the always-active prefix and
    3-word masked chunks so peak temporary scratch stays <= 39 ancillas AND
    trans=True uses small chunk plans (len <= 4) instead of full-length plans!
    """
    if tag == 'full':
        L_R = m - 2
        R_nf = r_cap(m - 1)
        start_idx = 0
    else:
        p = m - 9
        L_R = 9 - p
        R_nf = max(0, 16 - m)
        start_idx = 1

    if noflip_bit is None:
        quad.update(s, tag, q_wire, V_prev[start_idx:], dst, trans)
        return

    src_list = list(V_prev[start_idx:])
    if not src_list:
        return

    # Masked positions in V_prev are [L_R - R_nf .. L_R]; in src_list they start at split_pos.
    first_masked_v = max(start_idx, L_R - R_nf)
    split_pos = max(0, first_masked_v - start_idx)
    n_src = len(src_list)

    if not trans:
        # Merge first <= 3 masked words into the prefix update (0 split overhead when n_src - split_pos <= 3!)
        hi0 = min(n_src, split_pos + 3)
        pref_w = list(src_list[:hi0])
        clean0 = []
        for pos in range(split_pos, hi0):
            v_idx = start_idx + pos
            if v_idx == L_R:
                s.x(noflip_bit)
                w_m, done_m = mask(s, noflip_bit, V_prev[v_idx])
                s.x(noflip_bit)
                pref_w[pos] = w_m
                clean0.append((done_m, None, noflip_bit))
            else:
                k = L_R - 1 - v_idx
                off, close_off = and_bit(s, noflip_bit, u[k])
                s.x(off)
                w_m, done_m = mask(s, off, V_prev[v_idx])
                s.x(off)
                pref_w[pos] = w_m
                clean0.append((done_m, close_off, off))

        if tag == 'full':
            quad.update(s, 'full', q_wire, pref_w, dst[:hi0 + 1], False)
        else:
            quad.update(s, 'high', q_wire, pref_w, dst[:hi0], False)

        for done_m, close_off, bit in reversed(clean0):
            s.x(bit)
            done_m()
            s.x(bit)
            if close_off is not None:
                close_off()

        for lo in range(hi0, n_src, 3):
            hi = min(n_src, lo + 3)
            sub_dst = dst[lo:hi + 1] if tag == 'full' else dst[lo - 1:hi]
            chunk_w = []
            clean = []
            for pos in range(lo, hi):
                v_idx = start_idx + pos
                if v_idx == L_R:
                    s.x(noflip_bit)
                    w_m, done_m = mask(s, noflip_bit, V_prev[v_idx])
                    s.x(noflip_bit)
                    chunk_w.append(w_m)
                    clean.append((done_m, None, noflip_bit))
                else:
                    k = L_R - 1 - v_idx
                    off, close_off = and_bit(s, noflip_bit, u[k])
                    s.x(off)
                    w_m, done_m = mask(s, off, V_prev[v_idx])
                    s.x(off)
                    chunk_w.append(w_m)
                    clean.append((done_m, close_off, off))
            quad.update(s, 'full', q_wire, chunk_w, sub_dst, False)
            for done_m, close_off, bit in reversed(clean):
                s.x(bit)
                done_m()
                s.x(bit)
                if close_off is not None:
                    close_off()
        return

    # trans == True: unmasked prefix (0 cadd) + 3-word masked chunks (len(plan) <= 4)
    if split_pos > 0:
        if tag == 'full':
            quad.update(s, 'full', q_wire, src_list[:split_pos], dst[:split_pos + 1], True)
        else:
            quad.update(s, 'high', q_wire, src_list[:split_pos], dst[:split_pos], True)

    for lo in range(split_pos, n_src, 3):
        hi = min(n_src, lo + 3)
        sub_src = src_list[lo:hi]
        if tag == 'full':
            sub_tag = 'full'
            sub_dst = dst[lo:hi + 1]
        elif lo == 0:
            sub_tag = 'high'
            sub_dst = dst[0:hi]
        else:
            sub_tag = 'full'
            sub_dst = dst[lo - 1:hi]

        active_ctrl = [None] * (hi - lo)
        clean_bits = []
        has_lr = None
        for r_i, pos in enumerate(range(lo, hi)):
            v_idx = start_idx + pos
            if v_idx == L_R:
                has_lr = r_i
            else:
                k = L_R - 1 - v_idx
                off, close_off = and_bit(s, noflip_bit, u[k])
                s.x(off)
                active_ctrl[r_i] = off
                clean_bits.append((close_off, off))
        if has_lr is not None:
            s.x(noflip_bit)
            active_ctrl[has_lr] = noflip_bit
            clean_bits.append((None, noflip_bit))

        for u_vec, v_vec, t_vec in quad.plans(sub_tag, len(sub_src)):
            x_val, close_x = hold(s, q_wire, u_vec)
            y_val, close_y = hold(s, sub_dst, t_vec)
            prod_w = s.alloc(12)
            xorprod(s, x_val, y_val, prod_w)
            for r_i, (coeff, ctrl) in enumerate(zip(v_vec, active_ctrl)):
                if not coeff:
                    continue
                if coeff != 1:
                    s.apply_linear(prod_w, linear_ops(coeff))
                cadd(s, ctrl, prod_w, sub_src[r_i])
                if coeff != 1:
                    s.apply_linear(prod_w, linear_ops(I[coeff]))
            ms = s.hmr(prod_w)
            payprod(s, x_val, y_val, ms)
            s.settle(ms)
            close_y()
            close_x()

        for close_off, bit in reversed(clean_bits):
            s.x(bit)
            if close_off is not None:
                close_off()


def middle_ext(s, G, tape, bad, noflip, u, rev):
    """Fixed-geometry 17-word central fold handling arbitrary bad[17..3] trajectories.
    Uses the exact same 34 G wires, exact same 17 tap positions, and zero extra
    bilinear products vs quadratic.py.
    """
    # Build the exact static wire slices (R_prev, V_prev, R_next, V_next) for m=2..17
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

    for up in (False, True):
        if up:
            for i, j in enumerate(taps):
                s.swap(G[j], G[i + 17])

        seq = list(reversed(layers)) if up else layers
        for m, Rp_idx, Vp_idx, Rn_idx, Vn_idx in seq:
            R_prev = [G[i] for i in Rp_idx]
            V_prev = [G[i] for i in Vp_idx]
            R_next = [G[i] for i in Rn_idx]
            V_next = [G[i] for i in Vn_idx]
            bad_b = bad.get(m)       # None at m=2
            nf_b = noflip.get(m)     # None at m=17
            L_R = len(R_prev)

            def pre_swap():
                if nf_b is not None and L_R > 0:
                    cswap_words(s, nf_b, R_prev, V_prev[:L_R])

            def post_swap():
                if bad_b is not None:
                    if m <= 9:
                        cswap_words(s, bad_b, V_next[:m - 1], R_next)
                    else:
                        cswap_words(s, bad_b, V_next[:len(R_next)], R_next)

            def step_u_up():
                # Advance u from r_{m-1} to r_m (going up m=2..17):
                # r_m = r_{m-1} + 1 if noflip[m], else r_{m-1} - 1 if bad[m].
                if nf_b is not None:
                    unary_inc(s, nf_b, u, r_cap(m))
                if bad_b is not None:
                    unary_dec(s, bad_b, u, r_cap(m - 1))

            def step_u_down():
                # Reverse u from r_m back to r_{m-1} (going down m=17..2).
                if bad_b is not None:
                    unary_inc(s, bad_b, u, r_cap(m - 1))
                if nf_b is not None:
                    unary_dec(s, nf_b, u, r_cap(m))

            if not up:
                # u currently holds r_{m-1}.
                pre_swap()
                if m <= 9:
                    inner_join(s, m, V_next, V_prev, nf_b, u, up=False, rev=rev)
                    masked_x_conv(s, m, 'full', tape[m], V_prev, V_next, nf_b, u, trans=rev)
                else:
                    outer_trim(s, m, R_prev, V_prev, nf_b, u, up=False, rev=rev)
                    masked_x_conv(s, m, 'high', tape[m], V_prev, V_next, nf_b, u, trans=rev)
                    outer_tap(s, m, R_prev, V_prev, bad_b, nf_b, u, up=False, rev=rev)
                post_swap()
                step_u_up()
            else:
                # u currently holds r_m; step back to r_{m-1} first.
                step_u_down()
                post_swap()
                if m <= 9:
                    masked_x_conv(s, m, 'full', tape[m], V_prev, V_next, nf_b, u, trans=not rev)
                    inner_join(s, m, V_next, V_prev, nf_b, u, up=True, rev=rev)
                else:
                    outer_tap(s, m, R_prev, V_prev, bad_b, nf_b, u, up=True, rev=rev)
                    masked_x_conv(s, m, 'high', tape[m], V_prev, V_next, nf_b, u, trans=not rev)
                    outer_trim(s, m, R_prev, V_prev, nf_b, u, up=True, rev=rev)
                pre_swap()


def solve_gates_ext(s, w, reverse, *, digit_service=service, edge=quad.top):
    """Complete fixed-geometry gate solver handling all nonzero C divisible by Q
    at clocks m=17..3, genuine C=0 stops, and full exact inverse.
    """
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

    # Persistent control qubits: 1 stop flag + 15 bad[17..3] + 15 noflip[16..2] + 8 unary u[0..7] = 39 qubits
    flag = s.alloc(1)
    bad_raw = s.alloc(15)
    nf_raw = s.alloc(15)
    u = s.alloc(8)
    bad = {m: bad_raw[m - 3] for m in range(3, 18)}
    noflip = {m: nf_raw[m - 2] for m in range(2, 17)}
    base_live = 852 + 39

    for up in (False, True):
        if up:
            task('fold', middle_ext, G, tape, bad, noflip, u, reverse)

        for m in (range(1, 18) if up else range(17, 0, -1)):
            b, c, f = steps[m]
            bad_b = bad.get(m)
            nf_b = noflip.get(m)

            def do_detect():
                task('stop_detect', detect_and_stop, m, b, c, flag, bad_b, u, up)

            def do_noflip():
                if nf_b is None:
                    return
                t0 = s.t_count()
                if bad_b is None:
                    s.cx(u[0], nf_b)
                else:
                    s.x(bad_b)
                    s.ccx(u[0], bad_b, nf_b)
                    s.x(bad_b)
                price['control_u'] += s.t_count() - t0

            def do_pre_bad_swap():
                if bad_b is not None:
                    t0 = s.t_count()
                    cswap_words(s, bad_b, b[:m], c[:m])
                    price['routing'] += s.t_count() - t0

            def do_post_nf_swap():
                if nf_b is not None:
                    t0 = s.t_count()
                    cswap_words(s, nf_b, b[2:m + 1], c[:m - 1])
                    price['routing'] += s.t_count() - t0

            def do_u_step(reverse_step):
                t0 = s.t_count()
                if not reverse_step:
                    if bad_b is not None:
                        unary_inc(s, bad_b, u, r_cap(m - 1))
                    if nf_b is not None:
                        unary_dec(s, nf_b, u, r_cap(m))
                else:
                    if nf_b is not None:
                        unary_inc(s, nf_b, u, r_cap(m))
                    if bad_b is not None:
                        unary_dec(s, bad_b, u, r_cap(m - 1))
                price['control_u'] += s.t_count() - t0

            def do_digits():
                # At m in 2..9, if len(c_m) == 1 (i.e. r_m == m-1, u[m-2] == 1),
                # c[1] holds b_m[m+r_m] rather than c_m[1]=0. Swap it into a clean
                # 12-bit ancilla during digit_service!
                if 2 <= m <= 9:
                    t0 = s.t_count()
                    z12 = s.alloc(12)
                    cswap(s, u[m - 2], c[1], z12)
                    price['routing'] += s.t_count() - t0
                    task('digits', digit_service, c[:2], b[:2], f[:2], up, reverse)
                    t0 = s.t_count()
                    cswap(s, u[m - 2], c[1], z12)
                    s.release(z12)
                    price['routing'] += s.t_count() - t0
                else:
                    task('digits', digit_service, c[:2], b[:2], f[:2], up, reverse)

            if not up:
                do_detect()
                if m == 1:
                    t0 = s.t_count()
                    u1 = make(s, c[0], False)
                    scale(s, c[0], u1, f[0], not reverse)
                    clear(s, c[0], u1, False)
                    price['scalar'] += s.t_count() - t0
                else:
                    do_noflip()
                    do_pre_bad_swap()
                    do_digits()
                    task('tails', common_ext, m, b, c, f, bad_b, u, up != reverse)
                    do_post_nf_swap()
                    do_u_step(reverse_step=False)
            else:
                if m == 1:
                    t0 = s.t_count()
                    u1 = make(s, c[0], False)
                    scale(s, c[0], u1, f[0], not reverse)
                    clear(s, c[0], u1, False)
                    price['scalar'] += s.t_count() - t0
                else:
                    do_u_step(reverse_step=True)
                    do_post_nf_swap()
                    task('tails', common_ext, m, b, c, f, bad_b, u, up != reverse)
                    do_digits()
                    do_pre_bad_swap()
                    do_noflip()
                do_detect()
            assert s.live == base_live

    s.release(u)
    s.release(nf_raw)
    s.release(bad_raw)
    s.release(flag)

    for z in (B, A[:-1]):
        quad.linear(s, 'grid', z, True, True)
    quad.linear(s, 'grid', W[:-1], True, reverse)
    task('endpoint', edge, A, B, W, True, reverse)
    if not reverse:
        swap_uv()
    assert s.live == 852
    assert old == (s.hmr_targets, s.hmr_paid)
    assert sum(price.values()) == s.t_count() - start
    return dict(price)


# ---------------------------------------------------------------------------
# 3b. Fixed-geometry vectorized word-level solver (zero SplitBatch!)
# ---------------------------------------------------------------------------

def word_solve_ext(a, b, payload, ret=False):
    """Vectorized fixed-geometry reversed-overflow word solver.
    Processes regular, exceptional (all clocks m=17..3, multiplicities 1..8),
    and genuine C=0 stop lanes simultaneously in a single fixed-shape pass.
    Uses marker.py's stop lift c[0] ^= b[-1] so outputs match solve_gates_ext
    bit-for-bit including the free kernel prefix.
    """
    W = b.shape[1]
    assert np.all(b[17])
    f = mp.const('pack', payload, False, ret)
    f = mp.const('top', f, False, ret)
    inv_b17 = I[b[17]]
    tau = mul(a[17], inv_b17)
    c0 = a[:17] ^ mul(tau, b[:17])
    G = blank(34, W)
    if not ret:
        G[-1] = mul(f[-1], inv_b17)
        f = f[:-1] ^ mp.lin(mp.TOP, mul(G[-1], b[:17]))
    else:
        G[-1] = mul(f[-1], b[17]) ^ np.bitwise_xor.reduce(
            mul(b[:17], mp.lin(mp.TOP_TRANS, f[:-1])), axis=0
        )
        f = f[:-1]
    B_g = mp.const('grid', b, False, False)
    C_g = mp.const('grid', c0, False, False)
    F_g = mp.const('grid', f, False, ret)

    # Same static slice structure as quadratic.py
    b_cur, c_cur, f_cur = B_g, C_g, F_g
    tape = {}
    bad = {}
    noflip = {}
    flag = np.zeros(W, dtype=bool)
    r_val = np.zeros(W, dtype=np.int32)
    stop_obs = np.zeros(W, dtype=np.int32)
    word_counts = Counter()

    # --- DESCENT m = 17 .. 1 ---
    for m in range(17, 0, -1):
        remz = ~mp.qdigit(c_cur).any(axis=0)
        if m <= 2:
            stop = remz
            bad_m = np.zeros(W, dtype=bool)
        else:
            tail_z = ~c_cur[2:].any(axis=0)
            stop = remz & (r_val == 0) & tail_z
            bad_m = remz ^ stop
            bad[m] = bad_m
        assert not (flag & stop).any()
        c_cur[0, stop] ^= b_cur[-1, stop]
        flag ^= stop
        stop_obs[stop] = m
        if m == 1:
            G[0] = mul(f_cur[0], c_cur[0] if ret else I[c_cur[0]])
            word_counts['scalar'] += 1
            break
        nf_m = (r_val > 0) & (~bad_m)
        if m <= 16:
            noflip[m] = nf_m
        # Pre-step bad swap: swap b_cur[:m] <-> c_cur[:m] on bad_m
        if m >= 3 and bad_m.any():
            tmp = b_cur[:m, bad_m].copy()
            b_cur[:m, bad_m] = c_cur[:m, bad_m]
            c_cur[:m, bad_m] = tmp
        # Handle len(c_m) == 1 (r_m == m - 1) in c_cur[1]
        piv_q = c_cur[:2].copy()
        if 2 <= m <= 9:
            is1 = (r_val == m - 1)
            piv_q[1, is1] = 0
        inv_q = mp.reciprocal(piv_q)
        alpha = mp.ext(inv_q, b_cur[:2])
        gamma = mp.ext(piv_q if ret else inv_q, f_cur[:2], ret)
        word_counts['digit_M'] += 9
        word_counts['digit_I'] += 1
        b_cur[:2] = alpha
        f_cur[:2] = gamma
        # Low pivot P_lo in c_cur with overflow masked off on (~bad_m) & (k < r_val)
        c_work = c_cur.copy()
        for k in range(r_cap(m)):
            idx = m - 1 - k
            if idx >= 1:
                off = (r_val > k) & (~bad_m)
                c_work[idx, off] = 0
        mp.tails(b_cur[:2], f_cur[:2], c_work, b_cur[2:], f_cur[2:], False, ret, Counter())
        word_counts['lo_tail_M'] += 2 * len(quad.plans('tail', m - 1))
        # High pivot P_hi for bad_m == 1 (m >= 3)
        if m >= 3:
            out_off, out_len, plan = hi_tail_plan(m)
            Rb = r_bad_cap(m)
            hi_w = blank(1 + Rb, W)
            hi_w[0, bad_m] = b_cur[m, bad_m]
            for k in range(Rb):
                act = bad_m & (r_val > k)
                hi_w[1 + k, act] = b_cur[m - 1 - k, act]
            dest = f_cur[2 + out_off:2 + out_off + out_len]
            for u_v, v_v, t_v in plan:
                bv = np.bitwise_xor.reduce(mul(np.array(v_v, np.int32)[:, None], hi_w), axis=0)
                if ret:
                    qv = np.bitwise_xor.reduce(mul(np.array(t_v, np.int32)[:, None], dest), axis=0)
                    prod_v = mul(bv, qv)
                    for i_u, cu in enumerate(u_v):
                        if cu:
                            f_cur[i_u] ^= mul(cu, prod_v)
                else:
                    qv = np.bitwise_xor.reduce(mul(np.array(u_v, np.int32)[:, None], f_cur[:2]), axis=0)
                    prod_v = mul(bv, qv)
                    for i_t, ct in enumerate(t_v):
                        if ct:
                            dest[i_t] ^= mul(ct, prod_v)
            word_counts['hi_tail_M'] += len(plan)
        # Post-step noflip swap: swap b_cur[2:m+1] <-> c_cur[:m-1] on nf_m
        if m <= 16 and nf_m.any():
            tmp = b_cur[2:m + 1, nf_m].copy()
            b_cur[2:m + 1, nf_m] = c_cur[:m - 1, nf_m]
            c_cur[:m - 1, nf_m] = tmp
        # Update r_val
        r_val = np.where(bad_m, r_val + 1, np.where(nf_m, r_val - 1, r_val))
        G[2 * m - 3:2 * m - 1] = f_cur[:2]
        tape[m] = b_cur[:2]
        b_cur, c_cur, f_cur = c_cur, b_cur[2:], f_cur[2:]

    assert not r_val.any()

    # --- CENTRAL FOLD ---
    r_idx, v_idx, layers, taps = [], [0], [], []
    for m in range(2, 18):
        Rp, Vp = list(r_idx), list(v_idx)
        if m <= 9:
            Vn = Rp + [2 * m - 3, 2 * m - 2]
            Rn = list(Vp)
        else:
            Vn = list(Rp)
            taps.extend(Vp[:2])
            Rn = list(Vp[2:])
        layers.append((m, Rp, Vp, Rn, Vn))
        r_idx, v_idx = Rn, Vn
    taps.extend(v_idx)

    for up in (False, True):
        if up:
            G_new = G.copy()
            for i, j_t in enumerate(taps):
                G_new[j_t] = G[i + 17]
                G_new[i + 17] = G[j_t]
            G = G_new
        seq = list(reversed(layers)) if up else layers
        for m, Rp, Vp, Rn, Vn in seq:
            bad_m = bad.get(m, np.zeros(W, dtype=bool))
            nf_m = noflip.get(m, np.zeros(W, dtype=bool))
            L_R = len(Rp)
            L_V = len(Vp)

            def do_pre():
                if L_R > 0 and nf_m.any():
                    tmp = G[Rp].copy()
                    G[Rp] = np.where(nf_m[None, :], G[Vp[:L_R]], G[Rp])
                    G[Vp[:L_R]] = np.where(nf_m[None, :], tmp, G[Vp[:L_R]])

            def do_post():
                if bad_m.any():
                    klen = (m - 1) if m <= 9 else len(Rn)
                    if klen > 0:
                        tmp = G[Vn[:klen]].copy()
                        G[Vn[:klen]] = np.where(bad_m[None, :], G[Rn], G[Vn[:klen]])
                        G[Rn] = np.where(bad_m[None, :], tmp, G[Rn])

            def do_inner_join(trans_flag, rev_dir):
                Rcap = r_cap(m - 1)
                idxA = list(Vn) + [Vp[L_R]] + [Vp[L_R - 1 - k] for k in range(Rcap)]
                M_steps = L_R + 1 + Rcap
                if not rev_dir:
                    G[Vn] = np.vstack((G[Vn[-2:]], G[Vn[:-2]]))
                    rng_j = range(M_steps)
                else:
                    rng_j = range(M_steps - 1, -1, -1)
                for j_s in rng_j:
                    if j_s < L_R - Rcap:
                        act = np.ones(W, dtype=bool)
                    elif j_s < L_R:
                        k = L_R - 1 - j_s
                        act = nf_m | (r_val <= k)
                    elif j_s == L_R:
                        act = nf_m
                    else:
                        k = j_s - (L_R + 1)
                        act = nf_m & (r_val > k)
                    if not trans_flag:
                        G[idxA[j_s], act] ^= mul(D_CONST, G[idxA[j_s + 2], act])
                        G[idxA[j_s + 1], act] ^= G[idxA[j_s + 2], act]
                    else:
                        G[idxA[j_s + 2], act] ^= mul(D_CONST, G[idxA[j_s], act]) ^ G[idxA[j_s + 1], act]
                if rev_dir:
                    G[Vn] = np.vstack((G[Vn[2:]], G[Vn[:2]]))

            def do_outer_trim(trans_flag, rev_dir):
                Rcap = r_cap(m - 1)
                Rnf = max(0, 16 - m)
                idxA = list(Rp) + ([Vp[L_R]] + [Vp[L_R - 1 - k] for k in range(Rnf)] if m <= 16 else [])
                M_len = len(idxA)
                if M_len <= 1:
                    return
                acts = []
                for idx in range(M_len):
                    if idx < L_R - Rcap:
                        acts.append(np.ones(W, dtype=bool))
                    elif idx < L_R:
                        k = L_R - 1 - idx
                        acts.append(nf_m | (r_val <= k))
                    elif idx == L_R:
                        acts.append(nf_m)
                    else:
                        k = idx - (L_R + 1)
                        acts.append(nf_m & (r_val > k))
                rng_j = range(M_len - 1) if not rev_dir else range(M_len - 2, -1, -1)
                for j_s in rng_j:
                    if not trans_flag:
                        if j_s + 1 < M_len:
                            G[idxA[j_s], acts[j_s + 1]] ^= G[idxA[j_s + 1], acts[j_s + 1]]
                        if j_s + 2 < M_len:
                            G[idxA[j_s], acts[j_s + 2]] ^= mul(D_CONST, G[idxA[j_s + 2], acts[j_s + 2]])
                    else:
                        if j_s + 2 < M_len:
                            G[idxA[j_s + 2], acts[j_s + 2]] ^= mul(D_CONST, G[idxA[j_s], acts[j_s + 2]])
                        if j_s + 1 < M_len:
                            G[idxA[j_s + 1], acts[j_s + 1]] ^= G[idxA[j_s], acts[j_s + 1]]

            def do_conv(tag, trans_flag):
                st = 0 if tag == 'full' else 1
                Rnf = r_cap(m - 1) if tag == 'full' else max(0, 16 - m)
                s_idx = Vp[st:]
                if not s_idx:
                    return
                active = np.ones((len(s_idx), W), dtype=bool)
                if m <= 16:
                    if L_R >= st:
                        active[L_R - st] &= ~nf_m
                    for k in range(Rnf):
                        ix = L_R - 1 - k
                        if ix >= st:
                            active[ix - st] &= ~(nf_m & (r_val > k))
                if not trans_flag:
                    y_in = np.where(active, G[s_idx], 0)
                    z_out = G[Vn].copy()
                    mp.convolution(tag, tape[m], y_in, z_out, False, Counter(), 'c')
                    G[Vn] = z_out
                else:
                    y_delta = blank(len(s_idx), W)
                    mp.convolution(tag, tape[m], y_delta, G[Vn], True, Counter(), 'c')
                    G[s_idx] ^= np.where(active, y_delta, 0)
                word_counts['center_M'] += len(quad.plans(tag, len(s_idx)))

            def do_tap(rev_dir):
                p_idx = m - 9
                A2, B2 = tap_blocks(p_idx)
                matA = mp.mat_inv(A2) if ret else A2
                if rev_dir != ret:
                    matA = matA.T
                Rcap = r_cap(m - 1)
                Rnf = max(0, 16 - m)
                trans_off = (not ret) if rev_dir else ret

                def off():
                    for j_t in range(2, L_V):
                        if m <= 16 and j_t == L_R:
                            act = ~nf_m
                        elif m <= 16 and L_R - Rnf <= j_t < L_R:
                            k = L_R - 1 - j_t
                            act = ~(nf_m & (r_val > k))
                        else:
                            act = np.ones(W, dtype=bool)
                        c0_v, c1_v = int(B2[0, j_t - 2]), int(B2[1, j_t - 2])
                        if not trans_off:
                            if c0_v:
                                G[Vp[0], act] ^= mul(c0_v, G[Vp[j_t], act])
                            if c1_v:
                                G[Vp[1], act] ^= mul(c1_v, G[Vp[j_t], act])
                        else:
                            if c0_v:
                                G[Vp[j_t], act] ^= mul(c0_v, G[Vp[0], act])
                            if c1_v:
                                G[Vp[j_t], act] ^= mul(c1_v, G[Vp[1], act])
                    for k in range(Rcap):
                        act = bad_m & (r_val > k)
                        c0_v, c1_v = int(B2[0, L_V + k - 2]), int(B2[1, L_V + k - 2])
                        if not trans_off:
                            if c0_v:
                                G[Vp[0], act] ^= mul(c0_v, G[Rp[L_R - 1 - k], act])
                            if c1_v:
                                G[Vp[1], act] ^= mul(c1_v, G[Rp[L_R - 1 - k], act])
                        else:
                            if c0_v:
                                G[Rp[L_R - 1 - k], act] ^= mul(c0_v, G[Vp[0], act])
                            if c1_v:
                                G[Rp[L_R - 1 - k], act] ^= mul(c1_v, G[Vp[1], act])

                if not rev_dir:
                    G[Vp[:2]] = mp.lin(matA, G[Vp[:2]])
                    off()
                else:
                    off()
                    G[Vp[:2]] = mp.lin(matA, G[Vp[:2]])

            if not up:
                do_pre()
                if m <= 9:
                    do_inner_join(trans_flag=ret, rev_dir=False)
                    do_conv('full', trans_flag=ret)
                else:
                    do_outer_trim(trans_flag=ret, rev_dir=False)
                    do_conv('high', trans_flag=ret)
                    do_tap(rev_dir=False)
                do_post()
                r_val = np.where(nf_m, r_val + 1, np.where(bad_m, r_val - 1, r_val))
            else:
                r_val = np.where(bad_m, r_val + 1, np.where(nf_m, r_val - 1, r_val))
                do_post()
                if m <= 9:
                    do_conv('full', trans_flag=not ret)
                    do_inner_join(trans_flag=not ret, rev_dir=True)
                else:
                    do_tap(rev_dir=True)
                    do_conv('high', trans_flag=not ret)
                    do_outer_trim(trans_flag=not ret, rev_dir=True)
                do_pre()

    assert not r_val.any()

    # --- ASCENT m = 1 .. 17 ---
    # Reconstruct static slice chain (exact same pointers into B_g, C_g, F_g)
    slices = {}
    bt, ct, ft = B_g, C_g, F_g
    for m in range(17, 0, -1):
        slices[m] = bt, ct, ft
        if m > 1:
            bt, ct, ft = ct, bt[2:], ft[2:]
    slices[1][2][0] = mul(G[0], slices[1][1][0] if ret else I[slices[1][1][0]])
    for m in range(1, 18):
        b_cur, c_cur, f_cur = slices[m]
        bad_m = bad.get(m, np.zeros(W, dtype=bool))
        nf_m = noflip.get(m, np.zeros(W, dtype=bool))
        if m > 1:
            f_cur[:2] = G[2 * m - 3:2 * m - 1]
            r_val = np.where(nf_m, r_val + 1, np.where(bad_m, r_val - 1, r_val))
            if m <= 16 and nf_m.any():
                tmp = b_cur[2:m + 1, nf_m].copy()
                b_cur[2:m + 1, nf_m] = c_cur[:m - 1, nf_m]
                c_cur[:m - 1, nf_m] = tmp
            # Reverse tails
            c_work = c_cur.copy()
            for k in range(r_cap(m)):
                idx = m - 1 - k
                if idx >= 1:
                    off = (r_val > k) & (~bad_m)
                    c_work[idx, off] = 0
            mp.tails(b_cur[:2], f_cur[:2], c_work, b_cur[2:], f_cur[2:], False, not ret, Counter())
            if m >= 3:
                out_off, out_len, plan = hi_tail_plan(m)
                Rb = r_bad_cap(m)
                hi_w = blank(1 + Rb, W)
                hi_w[0, bad_m] = b_cur[m, bad_m]
                for k in range(Rb):
                    act = bad_m & (r_val > k)
                    hi_w[1 + k, act] = b_cur[m - 1 - k, act]
                dest = f_cur[2 + out_off:2 + out_off + out_len]
                for u_v, v_v, t_v in plan:
                    bv = np.bitwise_xor.reduce(mul(np.array(v_v, np.int32)[:, None], hi_w), axis=0)
                    if not ret:
                        qv = np.bitwise_xor.reduce(mul(np.array(t_v, np.int32)[:, None], dest), axis=0)
                        prod_v = mul(bv, qv)
                        for i_u, cu in enumerate(u_v):
                            if cu:
                                f_cur[i_u] ^= mul(cu, prod_v)
                    else:
                        qv = np.bitwise_xor.reduce(mul(np.array(u_v, np.int32)[:, None], f_cur[:2]), axis=0)
                        prod_v = mul(bv, qv)
                        for i_t, ct in enumerate(t_v):
                            if ct:
                                dest[i_t] ^= mul(ct, prod_v)
            piv_q = c_cur[:2].copy()
            if 2 <= m <= 9:
                is1 = (r_val == m - 1)
                piv_q[1, is1] = 0
            inv_q = mp.reciprocal(piv_q)
            b_cur[:2] = mp.ext(piv_q, b_cur[:2])
            f_cur[:2] = mp.ext(piv_q if ret else inv_q, f_cur[:2], not ret)
            if m >= 3 and bad_m.any():
                tmp = b_cur[:m, bad_m].copy()
                b_cur[:m, bad_m] = c_cur[:m, bad_m]
                c_cur[:m, bad_m] = tmp
        # Uncompute genuine stop via marker's single-word hit test
        ev = flag & ((c_cur[0] ^ b_cur[-1] ^ mul(2, b_cur[0] ^ mul(param(m), b_cur[-1]))) == 0)
        c_cur[0, ev] ^= b_cur[-1, ev]
        flag ^= ev

    assert not flag.any() and not r_val.any()
    b_out = mp.const('grid', B_g, True, True)
    c_out = mp.const('grid', C_g, True, True)
    f_out = mp.const('grid', F_g, True, ret)
    eq(b_out, b)
    eq(c_out, c0)
    a_out = np.vstack((c_out ^ mul(b_out[:17], tau), mul(b_out[17], tau)))
    eq(a_out, a)
    if ret:
        f_out ^= mp.lin(mp.TOP, mul(G[-1], b_out[:17]))
        h = mul(G[-1], b_out[17])
    else:
        h = mul(G[-1] ^ np.bitwise_xor.reduce(
            mul(b_out[:17], mp.lin(mp.TOP_TRANS, f_out)), axis=0
        ), I[b_out[17]])
    y_out = mp.const('pack', mp.const('top', np.vstack((f_out, h)), True, ret), True, ret)
    # Exact word-level base-field multiplication (M) and inversion (I) ledger
    # matching max_place's unit convention (M = variable GF(4096) mul, I = inv).
    hi_m = sum(len(hi_tail_plan(m)[2]) for m in range(3, 18))
    word_ledger = dict(
        top_den=36,
        top_rhs=36,
        den_tail=302,
        rhs_tail=302,
        hi_overflow_rhs_tail=2 * hi_m,
        den_digit=96,
        rhs_digit=96,
        norm_reciprocal=48 if ret else 96,
        last=2,
        center_full=88,
        center_high=86,
        inverse=18 if ret else 36,
    )
    total_M = sum(word_ledger.values()) - word_ledger['inverse']
    word_summary = dict(
        ledger=word_ledger,
        folded_M=total_M,
        I=word_ledger['inverse'],
        delta_M_vs_max_place=2 * hi_m,
        delta_I_vs_max_place=0,
    )
    return a_out, b_out, y_out, stop_obs, word_summary


# ---------------------------------------------------------------------------
# 4. Algebraic obstruction verification & shear conjugacy check (word-level)
# ---------------------------------------------------------------------------

def verify_shear_obstructions_and_conjugacy():
    """Verify Theorems 1, 2, 3, 4 on concrete polynomials:
    1) Fixed-shift subtraction C' = C + kB - k B_m S_m changes Bez(B, C).
    2) Constant shear C_hat = C + kB with forced fixed flip=True fails to
       terminate in a scalar at clock m=1 (even for m=4, B=X^4, C=Q, and for
       the real 7-root locator C = X^14 Q).
    3) Exact SL_2 conjugacy: constant shear C_hat = C + kB with imbalance
       tracking (noflip when r_m > 0) produces the EXACT SAME length imbalance
       (m+1+r_m, m-2-r_m) as max_place role-exchange, and recovers the exact
       same (Y_V, Y_U) when the shear x <- x + k z is tracked in the center.
    """
    # (1) Fixed-shift subtraction changes Bezout matrix on real 7-root locator.
    d7 = np.array([1076, 2043, 3420, 690, 3376, 1388, 251, 1], dtype=np.int32)
    x7 = ref.sqrt_table[np.pad(d7, (28, 0))]
    a7 = x7[::2].reshape(18, 1)
    b7 = x7[1::2].reshape(18, 1)
    c7 = rem(a7, b7)  # = X^14 Q
    assert np.array_equal(c7[14:, 0], [D_CONST, 1, 1]) and not c7[:14, 0].any()
    rng = np.random.default_rng(12042026)
    test_v = rng.integers(0, 4096, size=(17, 1), dtype=np.int32)
    ref_bez = nf.bezout_apply_words(b7, a7, test_v)
    # Try subtracting k*b7[17]*X^17 (i.e. truncating c7 + b7 to degree <= 16)
    c7_trunc = (c7 ^ b7[:17]).copy()
    a7_trunc = np.vstack((c7_trunc, np.zeros((1, 1), dtype=np.int32)))
    trunc_bez = nf.bezout_apply_words(b7, a7_trunc, test_v)
    assert not np.array_equal(ref_bez, trunc_bez)

    # (2) Constant shear C += kB with forced flip=True fails on m=4, B=X^4, C=Q
    #     and on B=X^17, C=Q (ends with deg c_1 >= 1 instead of scalar).
    def trace_shear_forced_flip(b_poly, c_poly, m_start, k=1):
        b_q = mp.const('grid', b_poly.reshape(-1, 1), False, False)[:, 0]
        c_q = mp.const('grid', c_poly.reshape(-1, 1), False, False)[:, 0]
        # Keep in monomial basis to observe exact polynomial degrees without truncation.
        b_m = b_poly.copy()
        c_m = c_poly.copy()
        for m in range(m_start, 1, -1):
            c_rem = mp.Qsplit(c_m.reshape(-1, 1))[:2, 0]
            if not c_rem.any():
                # Apply shear c_m = c_m + k * b_m (equal degrees)
                n = max(len(b_m), len(c_m))
                bm = np.pad(b_m, (0, n - len(b_m)))
                cm = np.pad(c_m, (0, n - len(c_m)))
                c_m = cm ^ mul(k, bm)
            c_rem = mp.Qsplit(c_m.reshape(-1, 1))[:2, 0]
            b_rem = mp.Qsplit(b_m.reshape(-1, 1))[:2, 0]
            alpha = mp.ext(mp.reciprocal(c_rem[:, None]), b_rem[:, None])[:, 0]
            # b' = (b + alpha * c) / Q
            ac = np.zeros(len(c_m) + 1, dtype=np.int32)
            ac[:-1] ^= mul(alpha[0], c_m)
            ac[1:] ^= mul(alpha[1], c_m)
            n = max(len(b_m), len(ac))
            s_poly = np.pad(b_m, (0, n - len(b_m))) ^ np.pad(ac, (0, n - len(ac)))
            sp = mp.Qsplit(s_poly.reshape(-1, 1))
            assert not sp[:2].any()
            b_next = sp[2:, 0]
            # Forced flip=True (quadratic.py schedule)
            b_m, c_m = c_m, b_next
        deg_b = int(np.flatnonzero(b_m)[-1]) if b_m.any() else -1
        deg_c = int(np.flatnonzero(c_m)[-1]) if c_m.any() else -1
        return deg_b, deg_c

    # m=4, B=X^4+X^3, C=Q (generic deg-4 B where b'_3 is not divisible by Q):
    # constant shear with forced flip=True overflows scalar termination to (2, 1)!
    db4, dc4 = trace_shear_forced_flip(
        np.array([0, 0, 0, 1, 1], dtype=np.int32),
        np.array([D_CONST, 1, 1, 0], dtype=np.int32),
        4, k=1
    )
    assert (db4, dc4) == (2, 1), (db4, dc4)

    # Also m=4, B=X^4, C=Q hits Q|b'_3 at clock 2 and still overflows b_1 to deg 2!
    db4_x4, dc4_x4 = trace_shear_forced_flip(
        np.array([0, 0, 0, 0, 1], dtype=np.int32),
        np.array([D_CONST, 1, 1, 0], dtype=np.int32),
        4, k=1
    )
    assert db4_x4 > 1 or dc4_x4 > 0, (db4_x4, dc4_x4)

    b17_x = np.zeros(18, dtype=np.int32); b17_x[17] = 1
    c17_q = np.zeros(17, dtype=np.int32); c17_q[:3] = [D_CONST, 1, 1]
    db17, dc17 = trace_shear_forced_flip(b17_x, c17_q, 17, k=1)
    assert db17 > 1 or dc17 > 0, (db17, dc17)

    # (3) Constant shear C += kB WITH imbalance tracking (noflip when len(b') > len(c))
    #     has the EXACT same length trajectory as max_place!
    def qrem2(poly):
        r = mp.Qsplit(poly.reshape(-1, 1))
        return mp.qdigit(r)[:, 0]

    def trace_shear_with_imbalance(b_poly, c_poly, k=1):
        b_m = b_poly.copy()
        c_m = c_poly.copy()
        len_b, len_c = 18, 17
        r_seq = []
        for m in range(17, 1, -1):
            r_seq.append((len_b, len_c))
            c_rem = qrem2(c_m)
            sheared = False
            if not c_rem.any() and c_m.any():
                sheared = True
                n = max(len(b_m), len(c_m))
                c_m = np.pad(c_m, (0, n - len(c_m))) ^ mul(k, np.pad(b_m, (0, n - len(b_m))))
            c_rem = qrem2(c_m)
            b_rem = qrem2(b_m)
            alpha = mp.ext(mp.reciprocal(c_rem[:, None]), b_rem[:, None])[:, 0]
            if sheared:
                # Theorem 1: alpha is ALWAYS the constant k^-1!
                assert alpha[0] == I[k] and alpha[1] == 0
            ac = np.zeros(len(c_m) + 1, dtype=np.int32)
            ac[:-1] ^= mul(alpha[0], c_m)
            ac[1:] ^= mul(alpha[1], c_m)
            n = max(len(b_m), len(ac))
            sp = mp.Qsplit((np.pad(b_m, (0, n - len(b_m))) ^ np.pad(ac, (0, n - len(ac)))).reshape(-1, 1))
            assert not sp[:2].any()
            b_next = sp[2:, 0]
            if sheared:
                # Theorem 1: b' = k^-1 * c / Q has length len_c - 2, while c_hat has len_b!
                new_lb, new_lc = len_b, len_c - 2
                b_m, c_m = c_m[:new_lb], b_next[:new_lc]
                len_b, len_c = new_lb, new_lc
            else:
                if len_c > len_b - 2:
                    b_m, c_m = c_m[:len_c], b_next[:len_b - 2]
                    len_b, len_c = len_c, len_b - 2
                else:
                    b_m, c_m = b_next[:len_b - 2], c_m[:len_c]
                    len_b, len_c = len_b - 2, len_c
        r_seq.append((len_b, len_c))
        assert (len_b, len_c) == (2, 1)
        return r_seq

    seq_q1 = trace_shear_with_imbalance(b17_x, c17_q, k=7)
    c17_q8 = mp.Qpower(mp.eye(1), 8)[:, 0]
    seq_q8 = trace_shear_with_imbalance(b17_x, c17_q8, k=13)
    assert seq_q8[8] == (18, 1) and seq_q8[-1] == (2, 1)

    # Also verify forced-flip shear fails on the real 7-root locator C = X^14 Q!
    db7_ff, dc7_ff = trace_shear_forced_flip(b7[:, 0], c7[:, 0], 17, k=1)
    assert db7_ff > 1 or dc7_ff > 0, (db7_ff, dc7_ff)

    return dict(
        truncation_breaks_bezout=True,
        forced_flip_shear_m4_end_degrees=[db4, dc4],
        forced_flip_shear_m4_X4_end_degrees=[db4_x4, dc4_x4],
        forced_flip_shear_m17_end_degrees=[db17, dc17],
        forced_flip_shear_7root_end_degrees=[db7_ff, dc7_ff],
        shear_with_imbalance_Q1_max_b=max(x[0] for x in seq_q1),
        shear_with_imbalance_Q8_clock9_lengths=list(seq_q8[8]),
        shear_alpha_constant_inv_k_verified=True,
    )


# ---------------------------------------------------------------------------
# 5. Independent directed exceptional test generator (ALL clocks m=17..3)
# ---------------------------------------------------------------------------

def build_pair_hitting_clock(target_m, rng, stop_s=0, multi_clocks=None):
    """Independently construct a valid polynomial pair (a, b) with deg(b)=17,
    deg(a)<=17, gcd(a, b) = X^{stop_s} that hits a nonzero C divisible by Q at
    clock `target_m` (or every clock in `multi_clocks`).
    Constructed in monomial space by working backwards from clock `target_m`
    using random degree-1 alpha_m multipliers so that the forward Q-adic descent
    reaches an exact multiple of Q at the requested clock(s)!
    """
    # Start at clock m0 = min(clocks) with (b_m0, c_m0) where Q | c_m0, c_m0 != 0,
    # gcd(b_m0, c_m0) = X^{stop_s} (so stop_s <= m0 - 3).
    clocks = sorted(set(multi_clocks)) if multi_clocks is not None else [target_m]
    m0 = clocks[0]
    assert 3 <= m0 <= 17 and stop_s <= m0 - 3
    for _ in range(200):
        # Pick random b_bar (deg m0 - stop_s) and c_bar = Q * p (deg <= m0 - 1 - stop_s)
        deg_b = m0 - stop_s
        deg_p = m0 - 3 - stop_s
        b_bar = rng.integers(0, 4096, size=deg_b + 1, dtype=np.int32)
        b_bar[-1] = int(rng.integers(1, 4096))
        p_bar = rng.integers(0, 4096, size=deg_p + 1, dtype=np.int32)
        if not p_bar.any():
            p_bar[0] = 1
        c_bar = mp.Qmul(p_bar.reshape(-1, 1))[:, 0]
        # Check Q does not divide b_bar
        if not mp.Qsplit(b_bar.reshape(-1, 1))[:2].any():
            continue
        # Shift by X^{stop_s}
        b_cur = np.pad(b_bar, (stop_s, 0))
        c_cur = np.pad(c_bar, (stop_s, 0))
        # Walk UP from clock m0 to clock 17 using inverse regular Q-steps:
        # From (b_m, c_m) = (c_{m+1}, (b_{m+1} + alpha * c_{m+1})/Q)
        # => c_{m+1} = b_m,  b_{m+1} = Q * c_m + alpha * b_m!
        # Notice: Q | b_{m+1} iff Q | alpha * b_m (impossible if alpha!=0 and Q \nmid b_m),
        # and at m+1 we need deg(b_{m+1}) <= m+1 and deg(c_{m+1}) <= m.
        ok = True
        for m in range(m0, 17):
            # If m+1 is ALSO requested to be bad, we can't just do regular step
            # (instead we'd need inverse of bad+noflip). For single clock or separated
            # clocks, regular step works whenever Q \nmid c_{m+1} = b_cur!
            if not mp.Qsplit(b_cur.reshape(-1, 1))[:2].any():
                ok = False
                break
            if (m + 1) in clocks:
                # We want Q | c_{m+1}, so do inverse of (bad at m+1 -> r=1):
                # Wait: inverse regular gives c_{m+1} = b_cur (not div by Q).
                # To hit a second bad clock above m0, use Q-multiple directly via
                # the multi-clock constructor below.
                ok = False
                break
            alpha0 = int(rng.integers(0, 4096))
            alpha1 = int(rng.integers(1, 4096))  # ensure deg(b_next) = m + 1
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
        # Verify gcd(b_cur, c_cur) == X^{stop_s} independently via Euclidean degree!
        g_b = b_cur.copy()
        g_c = c_cur.copy()
        while g_c.any():
            d_c = int(np.flatnonzero(g_c)[-1])
            g_b, g_c = g_c[:d_c + 1], rem(g_b[:, None], g_c[:d_c + 1, None])[:, 0]
        d_g = int(np.flatnonzero(g_b)[-1])
        if d_g != stop_s or g_b[:stop_s].any():
            continue
        tau = int(rng.integers(0, 4096))
        a_cur = np.pad(c_cur, (0, 1)) ^ mul(tau, b_cur)
        return a_cur, b_cur, stop_s
    raise RuntimeError(f'Failed to construct pair for clock {target_m}, stop {stop_s}')


def build_disjoint_multi_bad(clocks_hi_to_lo, rng):
    """Construct (a, b) with gcd(a, b) = 1 that hits bad at MULTIPLE clocks
    by walking up from the lowest clock using exact inverses of both bad and
    noflip steps!
    """
    # Simulate exact length trajectory forward to get (bad_m, noflip_m) at every m=17..2
    bad_set = set(clocks_hi_to_lo)
    r = 0
    traj = {}
    for m in range(17, 1, -1):
        is_bad = m in bad_set
        assert not (is_bad and m - r < 3)
        is_nf = (r > 0) and (not is_bad)
        traj[m] = (is_bad, is_nf, m + 1 + r, m - r)
        r = (r + 1) if is_bad else max(0, r - 1)
    assert r == 0

    for _ in range(300):
        # Start at m = 1: b_1 (len 2), c_1 (len 1, nonzero scalar)
        b_cur = rng.integers(0, 4096, size=2, dtype=np.int32)
        c_cur = np.array([int(rng.integers(1, 4096))], dtype=np.int32)
        ok = True
        for m in range(2, 18):
            is_bad, is_nf, lb, lc = traj[m]
            if is_bad:
                # Forward: (b, c) with Q|c -> (b, c/Q). Inverse: b_prev = b_cur, c_prev = Q * c_cur!
                if not mp.Qsplit(b_cur.reshape(-1, 1))[:2].any():
                    ok = False
                    break
                c_prev = mp.Qmul(c_cur.reshape(-1, 1))[:, 0]
                b_prev = b_cur
            else:
                # Forward: (b, c) -> (c, (b+a*c)/Q) if flip else ((b+a*c)/Q, c).
                if is_nf:
                    b_prime, c_prev = b_cur, c_cur
                else:
                    c_prev, b_prime = b_cur, c_cur
                if not mp.Qsplit(c_prev.reshape(-1, 1))[:2].any():
                    ok = False
                    break
                a0 = int(rng.integers(0, 4096))
                a1 = int(rng.integers(0, 4096))
                qb = mp.Qmul(b_prime.reshape(-1, 1))[:, 0]
                ac = np.zeros(len(c_prev) + 1, dtype=np.int32)
                ac[:-1] ^= mul(a0, c_prev)
                ac[1:] ^= mul(a1, c_prev)
                n = max(len(qb), len(ac), lb)
                b_prev = (np.pad(qb, (0, n - len(qb))) ^ np.pad(ac, (0, n - len(ac))))[:lb]
            assert len(b_prev) == lb and len(c_prev) == lc
            b_cur, c_cur = b_prev, c_prev
        if not ok or b_cur[17] == 0:
            continue
        # Verify exact gcd == 1
        g_b, g_c = b_cur.copy(), c_cur.copy()
        while g_c.any():
            dc = int(np.flatnonzero(g_c)[-1])
            g_b, g_c = g_c[:dc + 1], rem(g_b[:, None], g_c[:dc + 1, None])[:, 0]
        if int(np.flatnonzero(g_b)[-1]) != 0:
            continue
        tau = int(rng.integers(0, 4096))
        a_cur = np.pad(c_cur, (0, 1)) ^ mul(tau, b_cur)
        return a_cur, b_cur, 0
    raise RuntimeError(f'Failed multi_bad for {clocks_hi_to_lo}')


def build_exceptional_suite():
    """Build independent directed exceptional inputs covering:
    - Real 7-root Reed-Solomon locator (C = X^14 Q, bad at 17 + stop at 14)
    - All 64 pairs B = X^17, A = X^s Q^k (k=1..8, multiplicities 1..8)
    - Individual bad clocks for EVERY single clock m = 17, 16, ..., 3 (15 clocks)
    - Combined bad clocks + genuine stops (s = 1..10)
    - Disjoint multiple bad clocks (e.g. [17, 13, 7, 3], [16, 15, 11, 5], [14, 13, 12, 6, 5])
    - Regular Q | B cases (alpha_m == 0 with bad_m == 0, verifying no false bad trigger!)
    """
    rng = np.random.default_rng(20261229)
    cases = []  # list of (a[18], b[18], stop_s, tag)

    # (A) Real 7-root locator from max_place
    d7 = np.array([1076, 2043, 3420, 690, 3376, 1388, 251, 1], dtype=np.int32)
    x7 = ref.sqrt_table[np.pad(d7, (28, 0))]
    cases.append((x7[::2].copy(), x7[1::2].copy(), 14, 'locator_7root'))

    # (B) All 64 pairs B = X^17, A = X^s Q^k (k = 1..8)
    for k in range(1, 9):
        for s in range(17 - 2 * k):
            a = np.zeros(18, dtype=np.int32)
            a[s:s + 2 * k + 1] = mp.Qpower(mp.eye(1), k)[:, 0]
            b = np.zeros(18, dtype=np.int32)
            b[17] = 1
            cases.append((a, b, s, f'Qk_k{k}_s{s}'))

    # (C) Every single clock m = 17..3 individually (gcd=1)
    for m in range(17, 2, -1):
        a, b, s = build_pair_hitting_clock(m, rng, stop_s=0)
        cases.append((a, b, s, f'single_clock_m{m}'))

    # (D) Bad clocks combined with genuine C=0 stops at various s
    for m, s in [(17, 5), (15, 10), (12, 7), (9, 4), (6, 3), (4, 1)]:
        a, b, st = build_pair_hitting_clock(m, rng, stop_s=s)
        cases.append((a, b, st, f'bad_m{m}_stop_s{s}'))

    # (E) Multiple disjoint/clustered bad clocks
    multi_patterns = [
        [17, 13, 7, 3],
        [16, 15, 11, 5],
        [14, 13, 12, 6, 5],
        [17, 16, 15, 8, 7, 6],
        [10, 9, 8, 7],
    ]
    for pat in multi_patterns:
        a, b, s = build_disjoint_multi_bad(pat, rng)
        cases.append((a, b, s, 'multi_' + '_'.join(map(str, pat))))

    # (F) Regular Q | B cases (alpha_17 == 0 while Q \nmid C, testing no false bad!)
    for idx in range(4):
        p_b = rng.integers(0, 4096, size=16, dtype=np.int32)
        p_b[-1] = int(rng.integers(1, 4096))
        b_q = mp.Qmul(p_b.reshape(-1, 1))[:, 0]
        c_u = rng.integers(0, 4096, size=17, dtype=np.int32)
        c_u[0] |= 1
        # Verify gcd == 1
        g_b, g_c = b_q.copy(), c_u.copy()
        while g_c.any():
            dc = int(np.flatnonzero(g_c)[-1])
            g_b, g_c = g_c[:dc + 1], rem(g_b[:, None], g_c[:dc + 1, None])[:, 0]
        if int(np.flatnonzero(g_b)[-1]) == 0:
            a_q = np.pad(c_u, (0, 1)) ^ mul(int(rng.integers(0, 4096)), b_q)
            cases.append((a_q, b_q, 0, f'regular_Q_div_B_{idx}'))

    # Pack into (x_in, y_out) arrays for gate_test using max_place as independent oracle!
    # Also cross-check EVERY output against j.apply_pair independently!
    a_arr = np.column_stack([c[0] for c in cases])
    b_arr = np.column_stack([c[1] for c in cases])
    orders = np.array([c[2] for c in cases], dtype=np.int32)

    # For each case, test 35 columns (or 5 random + 1 zero in --fast mode? No, 35 cols is only ~3500 rows, super fast!)
    n_cases = len(cases)
    n_rhs = 5 if '--fast' in sys.argv else 35
    a_rep = np.repeat(a_arr, n_rhs, axis=1)
    b_rep = np.repeat(b_arr, n_rhs, axis=1)
    ord_rep = np.repeat(orders, n_rhs)
    if n_rhs == 35:
        u_rep, v_rep = np.tile(np.hstack((mp.eye(34), mp.zeros(34, 1))), (1, n_cases)).reshape(2, 17, -1)
    else:
        u_rep = rng.integers(0, 4096, size=(17, n_cases * n_rhs), dtype=np.int32)
        v_rep = rng.integers(0, 4096, size=(17, n_cases * n_rhs), dtype=np.int32)
        u_rep[:, ::n_rhs] = 0
        v_rep[:, ::n_rhs] = 0
    u_rep[np.arange(17)[:, None] < ord_rep] = 0
    v_rep[np.arange(17)[:, None] < ord_rep] = 0
    rhs = np.vstack((u_rep, v_rep))

    # Independent reference solve via max_place + direct S J S^T check!
    aa, bb, y_ref, stops, f_recs = mp.solve(a_rep, b_rep, rhs, ret=False)
    eq(aa, a_rep)
    eq(bb, b_rep)
    eq(stops, ord_rep)
    uu, vv = apply_pair(a_rep, b_rep, y_ref[17:], y_ref[:17])
    eq(uu, u_rep)
    eq(vv, v_rep)
    ar, br, rhs_back, stops_back, _ = mp.solve(aa, bb, y_ref, ret=True)
    eq(ar, a_rep)
    eq(br, b_rep)
    eq(rhs_back, rhs)
    eq(stops_back, stops)

    # Cross-check with our fixed-geometry word solver (uses marker.py's c[0]^=b[-1]
    # so free kernel prefix matches solve_gates_ext bit-for-bit!)
    aa_w, bb_w, y_word, stops_w, word_fwd = word_solve_ext(a_rep, b_rep, rhs, ret=False)
    eq(aa_w, a_rep)
    eq(bb_w, b_rep)
    eq(stops_w, ord_rep)
    uu_w, vv_w = apply_pair(a_rep, b_rep, y_word[17:], y_word[:17])
    eq(uu_w, u_rep)
    eq(vv_w, v_rep)
    # Match max_place modulo the free 2*s kernel prefix!
    mask_active = np.arange(17)[:, None] >= ord_rep[None, :]
    eq(np.where(mask_active, y_word[:17], 0), np.where(mask_active, y_ref[:17], 0))
    eq(np.where(mask_active, y_word[17:], 0), np.where(mask_active, y_ref[17:], 0))
    ar_w, br_w, rhs_back_w, stops_bw, word_ret = word_solve_ext(aa_w, bb_w, y_word, ret=True)
    eq(ar_w, a_rep)
    eq(br_w, b_rep)
    eq(rhs_back_w, rhs)
    eq(stops_bw, stops_w)
    print('VERIFIED word_solve_ext on exceptional suite (zero SplitBatch)', a_rep.shape[1], flush=True)

    # Record exact clock coverage and multiplicity distribution from max_place histories!
    clocks_hit = Counter()
    mult_hist = Counter()
    for cnt, _, hist, _ in f_recs:
        mult_hist[len(hist)] += cnt
        for cl in hist:
            clocks_hit[cl] += cnt
    # Verify EVERY clock m = 17..3 was hit!
    for cl in range(3, 18):
        assert clocks_hit[cl] > 0, f'Clock {cl} not covered!'
    assert max(mult_hist) == 8 and 0 in mult_hist  # includes regular Q|B cases too

    N_tot = a_rep.shape[1]
    t_word = rng.integers(0, 4096, size=(1, N_tot), dtype=np.int32)
    x_port = np.empty((71, N_tot), dtype=np.uint16)
    y_port = np.empty((71, N_tot), dtype=np.uint16)
    x_port[:36:2] = a_rep
    x_port[1:36:2] = b_rep
    x_port[36:70:2] = u_rep
    x_port[37:70:2] = v_rep
    x_port[70] = t_word
    y_port[:36:2] = a_rep
    y_port[1:36:2] = b_rep
    y_port[36:70:2] = y_word[:17]
    y_port[37:70:2] = y_word[17:]
    y_port[70] = t_word

    summary = dict(
        total_pairs=n_cases,
        rhs_per_pair=n_rhs,
        columns=N_tot,
        clocks_hit=dict(sorted((str(k), int(v)) for k, v in clocks_hit.items())),
        exceptional_count_distribution=dict(sorted((str(k), int(v)) for k, v in mult_hist.items())),
        all_clocks_3_to_17_covered=True,
        max_multiplicity=int(max(mult_hist)),
        word_costs_fixed_geometry=dict(
            unit='M = variable GF(4096) multiplication; I = base-field inversion. Public linear maps, routing and bit tests excluded.',
            forward=word_fwd,
            return_=word_ret,
            both=dict(
                folded_M=word_fwd['folded_M'] + word_ret['folded_M'],
                I=word_fwd['I'] + word_ret['I'],
                delta_M_vs_max_place=word_fwd['delta_M_vs_max_place'] + word_ret['delta_M_vs_max_place'],
                delta_I_vs_max_place=0,
            ),
        ),
        failed=0,
    )
    return x_port.T, y_port.T, summary


# ---------------------------------------------------------------------------
# 6. Main runner & deterministic receipts
# ---------------------------------------------------------------------------

def gate_test_ext(src, tgt, solver=solve_gates_ext, anc=120):
    """Exact mirror of dual_solver17.gate_test without round-03 peak cap W.
    Verifies exact forward outputs, phase probe, exact return restoration,
    every HMR sign lane, and zero unclean scratch.
    """
    n = len(src)
    w = [list(range(12 * i, 12 * (i + 1))) for i in range(71)]
    s = g.ExactGateSim(pack(src.T), n, anc, 852)
    before = s.v.copy()
    f = solver(s, w, False)
    s.check_clean()
    equal(s, order(w), tgt.T)
    mid = s.next_mid
    ops = s.ops.copy()
    a = s.t_count()
    phase = ag.phase_probe(s, 852)
    after = s.ops.copy()
    b = solver(s, w, True)
    s.check_clean()
    assert s.v == before and s.phase == phase and s.live == 852
    assert s.hmr_checked_lanes == s.next_mid * n and not s.hmr_targets
    ret_ops = {k: s.ops[k] - after[k] for k in s.ops if s.ops[k] - after[k]}
    rec = dict(
        rows=n,
        forward_T=a,
        return_T=s.t_count() - a,
        peak_Q=s.peak,
        HMR_forward=mid,
        HMR_return=s.next_mid - mid,
        sign_lane_pairs=s.hmr_checked_lanes,
        forward_ops=dict(ops),
        return_ops=ret_ops,
        failed_values=0,
        failed_phases=0,
        unclean_scratch=0,
        forward_ledger=f,
        return_ledger=b,
        input_sha=sha(src),
        output_sha=sha(tgt),
    )
    print('VERIFIED', n, rec['peak_Q'], a, rec['return_T'], rec['sign_lane_pairs'], f, b, flush=True)
    return rec


def gate_test_sliced(src, tgt, solver=solve_gates_ext, anc=120, chunk=32768):
    """Run gate_test_ext in memory-safe slices covering every row of src/tgt."""
    n = len(src)
    if n <= chunk:
        return gate_test_ext(src, tgt, solver, anc)
    agg = None
    total_lanes = 0
    for pos in range(0, n, chunk):
        sl = slice(pos, min(pos + chunk, n))
        rec = gate_test_ext(src[sl], tgt[sl], solver, anc)
        total_lanes += rec['sign_lane_pairs']
        if agg is None:
            agg = rec
        else:
            for k in ('forward_T', 'return_T', 'peak_Q', 'HMR_forward', 'HMR_return',
                      'forward_ops', 'return_ops', 'forward_ledger', 'return_ledger'):
                assert rec[k] == agg[k], (k, rec[k], agg[k])
    agg['rows'] = n
    agg['sign_lane_pairs'] = total_lanes
    agg['input_sha'] = sha(src)
    agg['output_sha'] = sha(tgt)
    return agg


def main():
    check7()
    quick = '--fast' in sys.argv

    # 1) Verify algebraic obstructions & shear conjugacy
    obstruction = verify_shear_obstructions_and_conjugacy()
    print('VERIFIED obstructions', obstruction, flush=True)

    # 2) Independent directed exceptional suite (word oracle + full ExactGateSim!)
    ex_x, ex_y, ex_summary = build_exceptional_suite()
    print('VERIFIED exceptional word oracle', ex_summary['columns'], 'clocks', len(ex_summary['clocks_hit']), flush=True)
    ex_gate = gate_test_sliced(ex_x, ex_y, solve_gates_ext, anc=120, chunk=4096)
    print('VERIFIED exceptional gates', ex_gate['rows'], ex_gate['peak_Q'],
          ex_gate['forward_T'], ex_gate['return_T'], flush=True)

    # 3) Reference benchmark inputs (14 historical, 664 directed, 102400 weighted)
    ref_x, ref_y, ref_cohorts = quad.fixture(quick, write=False)
    # Cross-check word_solve_ext on reference inputs in slices!
    for pos in range(0, len(ref_x), 4096):
        sl = slice(pos, min(pos + 4096, len(ref_x)))
        a_r = ref_x[sl, :36:2].T.astype(np.int32)
        b_r = ref_x[sl, 1:36:2].T.astype(np.int32)
        pay_r = np.vstack((ref_x[sl, 36:70:2].T.astype(np.int32), ref_x[sl, 37:70:2].T.astype(np.int32)))
        _, _, y_r, _, _ = word_solve_ext(a_r, b_r, pay_r, ret=False)
        eq(y_r[:17], ref_y[sl, 36:70:2].T.astype(np.int32))
        eq(y_r[17:], ref_y[sl, 37:70:2].T.astype(np.int32))
    print('VERIFIED word_solve_ext on all reference rows', len(ref_x), flush=True)
    ref_gate = gate_test_sliced(ref_x, ref_y, solve_gates_ext, anc=120, chunk=32768)
    print('VERIFIED reference gates', ref_gate['rows'], ref_gate['peak_Q'],
          ref_gate['forward_T'], ref_gate['return_T'], flush=True)

    # Compare against ../receipts/quadratic.json baseline
    base = read(ROOT12 / 'receipts' / 'quadratic.json')['VERIFIED']['physical']
    delta = dict(
        forward_T_delta=ref_gate['forward_T'] - base['forward_T'],
        return_T_delta=ref_gate['return_T'] - base['return_T'],
        both_T_delta=(ref_gate['forward_T'] + ref_gate['return_T']) - (base['forward_T'] + base['return_T']),
        peak_Q_delta=ref_gate['peak_Q'] - base['peak_Q'],
        HMR_forward_delta=ref_gate['HMR_forward'] - base['HMR_forward'],
        HMR_return_delta=ref_gate['HMR_return'] - base['HMR_return'],
    )
    print('DELTA vs quadratic.py', delta, flush=True)

    if quick:
        return

    # Cross-check reference cohort hashes against R12 quadratic receipt
    base_cohorts = read(ROOT12 / 'receipts' / 'quadratic.json')['VERIFIED']['cohorts']
    assert json.loads(json.dumps(ref_cohorts)) == base_cohorts
    for k in ('input_sha', 'output_sha'):
        assert ref_gate[k] == base[k]
    assert ex_gate['forward_T'] == ref_gate['forward_T']
    assert ex_gate['return_T'] == ref_gate['return_T']
    assert ex_gate['peak_Q'] == ref_gate['peak_Q']

    verified = dict(
        spdx='Apache-2.0',
        owner='neon_regular',
        script_sha256=digest(HERE / 'check.py'),
        scope='Exact fixed-geometry quadratic-place reversible gate core handling nonzero C divisible by Q at clocks m=17..3 (multiplicities 1..8), genuine C=0 stops, and full inverse. Tested on independent directed exceptional inputs and all 103078 reference inputs.',
        shear_obstruction_and_conjugacy=obstruction,
        exceptional_words=ex_summary,
        exceptional_gates=ex_gate,
        reference_cohorts=ref_cohorts,
        reference_gates=ref_gate,
        baseline_quadratic_physical=dict(
            forward_T=base['forward_T'],
            return_T=base['return_T'],
            peak_Q=base['peak_Q'],
            HMR_forward=base['HMR_forward'],
            HMR_return=base['HMR_return'],
            forward_ledger=base['forward_ledger'],
            return_ledger=base['return_ledger'],
        ),
        incremental_vs_quadratic=delta,
        word_level_vs_gate_level=dict(
            word_level_only=['shear_obstruction_and_conjugacy', 'exceptional_words', 'reference_cohorts'],
            gate_level_exact=['exceptional_gates', 'reference_gates', 'incremental_vs_quadratic'],
        ),
        failed_values=0,
        failed_phases=0,
        unclean_scratch=0,
    )
    missing = [
        'direct input preparation from the 70 original moments',
        'integration with triangular exit and full benchmark scan',
        'full-circuit score qualification',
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
        owner='neon_regular',
        build=False,
        net_saving=None,
        status='VERIFIED_GATES_LOCAL_CORE',
        report='REPORT.md',
        program='check.py',
        receipt='receipt.json',
        reference_rows=ref_gate['rows'],
        exceptional_rows=ex_gate['rows'],
        clocks_covered='m=17..3 (all 15 clocks, multiplicities 1..8)',
        forward_T=ref_gate['forward_T'],
        return_T=ref_gate['return_T'],
        both_T=ref_gate['forward_T'] + ref_gate['return_T'],
        peak_Q=ref_gate['peak_Q'],
        incremental_vs_quadratic=delta,
        failed=0,
        missing=missing,
    )
    rec_txt = json.dumps(dict(VERIFIED=verified, PROJECTED=projected), ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    hand_txt = json.dumps(handoff, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    (HERE / 'receipt.json').write_text(rec_txt, encoding='utf-8')
    (HERE / 'handoff.json').write_text(hand_txt, encoding='utf-8')
    print('WROTE receipt.json', hashlib.sha256(rec_txt.encode('utf-8')).hexdigest(),
          'handoff.json', hashlib.sha256(hand_txt.encode('utf-8')).hexdigest(), flush=True)


if __name__ == '__main__':
    main()
