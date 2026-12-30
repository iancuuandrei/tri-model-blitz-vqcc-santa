# SPDX-License-Identifier: Apache-2.0
"""Rank-adaptive zero-F_r staircase, fixed 70-word state chart, output-only deficit
extraction/erasure, exact stopping theorems, hard counterexamples, and coherent vs.
weighted cost analysis for the fixed [4095, 4025, 71] RS benchmark over GF(4096).

Original Apache-2.0 research in free_width_arch_02/neon_defects.
Read-only imports from ../shared.py and ../../free_width_arch_01/chair/* (retaining
upstream Apache-2.0 credits for Syed Asad Ali, Matt Liston, James Barlow, Arena/Council
contributors per ../../free_width_arch_01/NOTICE).
Writes ONLY ./receipt.json via Path.write_text. Supports --replay for determinism check.
"""
from pathlib import Path
import collections, hashlib, json, math, sys, time
from functools import cache
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import shared as sh
from core import (
    M, I, S, sq, mul, prod, plus, degree, pop, sha, digest,
    batches, limits, score, COST, S3, R0,
)
from lifting import series, resize, convergents, rational
from direct import special, seq
from pivot import TestSim, bitpack, g, inv_into, zero, xorprod, payprod, add
from chart import vdm, hold, powrow, axpy, pack, equal
from cross import member, front
from align import joined as align_joined
import price as chair_price
import twin as chair_twin

HERE = Path(__file__).resolve().parent
cuts_mod = member("neon_cuts")

SQ_COLS = g.norm_cols(12, 1)[0]


# ---------------------------------------------------------------------------
# 1. Exact GF(4096) controlled triangular Toeplitz (1 scratch word, 0 T HMR)
# ---------------------------------------------------------------------------
@cache
def short_tri_plan(n, e):
    """Exact minimum number of Vandermonde products for unit lower Toeplitz of size n, bandwidth e."""
    if n <= 1 or e <= 0:
        return (0, 0)
    return min(
        (short_tri_plan(a, e)[0] + short_tri_plan(n - a, e)[0] + min(a, e) + min(n - a, e) - 1, a)
        for a in range(1, n)
    )


def _cross_ctrl_core(sim, ctrl, coeff, source, dest, e):
    a, b = len(source), len(dest)
    n = a + b - 1
    assert len(coeff) == e and e <= n
    t = sim.alloc(12)
    for pt, left in enumerate(vdm(n)):
        left_act = left if e == n else left[:e]
        if not any(left_act):
            continue
        l, close1 = hold(sim, coeff, left_act)
        r, close2 = hold(sim, source, powrow(pt, a)[::-1])
        for w_l, w_t in zip(l, t):
            sim.ccx(ctrl, w_l, w_t)
        def fan():
            for reg, c in zip(dest[1:], powrow(pt, b)[1:]):
                axpy(sim, dest[0], reg, c)
        fan()
        xorprod(sim, t, r, dest[0])
        fan()
        mids = sim.hmr(t, release=False)
        for m, w_l in zip(mids, l):
            sim.pay_cz(m, ctrl, w_l)
        sim.settle(mids)
        close2()
        close1()
    sim.release(t)


def short_triangular_ctrl(sim, ctrl, coeff, x, inv=False):
    """Apply (if ctrl=1) unit lower Toeplitz M (or M^-1) with subdiagonals coeff[0..e-1] in-place on x.
    Uses ONLY 1 scratch word (12 qubits) total. Exact identity when ctrl=0.
    """
    n = len(x)
    e = len(coeff)
    if n <= 1 or e <= 0:
        return
    _, k = short_tri_plan(n, e)
    def join():
        s0 = max(0, k - e)
        d1 = min(n - k, e)
        src = x[s0:k]
        dst = x[k:k + d1]
        a, b = len(src), len(dst)
        m = min(e, a + b - 1)
        _cross_ctrl_core(sim, ctrl, coeff[:m], src, dst, m)

    if inv:
        short_triangular_ctrl(sim, ctrl, coeff, x[:k], True)
        join()
        short_triangular_ctrl(sim, ctrl, coeff, x[k:], True)
    else:
        short_triangular_ctrl(sim, ctrl, coeff, x[k:], False)
        join()
        short_triangular_ctrl(sim, ctrl, coeff, x[:k], False)


# ---------------------------------------------------------------------------
# 2. Gate Circuit 1: Output-only 6-bit deficit extractor/eraser (peak_Q <= 889)
# ---------------------------------------------------------------------------
def zero_low_anc(sim, x, dst, control=None):
    """Exact dst ^= (control & [x == 0]) using at most 8 ancilla qubits for <= 25 inputs (5-bit chunks)."""
    for q in x:
        sim.x(q)
    qs = ([control] if control is not None else []) + list(x)
    if len(qs) <= 6:
        left = qs[0]
        book = []
        for right in qs[1:-1]:
            t = sim.alloc(1)
            sim.ccx(left, right, t)
            book.append((left, right, t))
            left = t
        sim.ccx(left, qs[-1], dst)
        for a, b, t in reversed(book):
            m = sim.hmr(t)
            sim.pay_cz(m[0], a, b)
            sim.settle(m)
    else:
        chunks = [qs[i:i + 5] for i in range(0, len(qs), 5)]
        gbits = []
        gbooks = []
        for ch in chunks:
            if len(ch) == 1:
                gbits.append(ch[0])
                gbooks.append(None)
                continue
            out_g = sim.alloc(1)
            left = ch[0]
            book = []
            for right in ch[1:-1]:
                t = sim.alloc(1)
                sim.ccx(left, right, t)
                book.append((left, right, t))
                left = t
            sim.ccx(left, ch[-1], out_g)
            for a, b, t in reversed(book):
                m = sim.hmr(t)
                sim.pay_cz(m[0], a, b)
                sim.settle(m)
            gbits.append(out_g)
            gbooks.append((ch, out_g))
        left = gbits[0]
        book = []
        for right in gbits[1:-1]:
            t = sim.alloc(1)
            sim.ccx(left, right, t)
            book.append((left, right, t))
            left = t
        sim.ccx(left, gbits[-1], dst)
        for a, b, t in reversed(book):
            m = sim.hmr(t)
            sim.pay_cz(m[0], a, b)
            sim.settle(m)
        for item in reversed(gbooks):
            if item is None:
                continue
            ch, out_g = item
            left = ch[0]
            book = []
            for right in ch[1:-1]:
                t = sim.alloc(1)
                sim.ccx(left, right, t)
                book.append((left, right, t))
                left = t
            m = sim.hmr(out_g)
            sim.pay_cz(m[0], left, ch[-1])
            sim.settle(m)
            for a, b, t in reversed(book):
                m2 = sim.hmr(t)
                sim.pay_cz(m2[0], a, b)
                sim.settle(m2)
    for q in x:
        sim.x(q)


def output_deficit_tag_circuit(sim):
    """Exact output-only 6-bit deficit a = 35 - k extractor/eraser on 70-word frame [Q | 0..0 | rev(D)].
    Qubits 0..839 = 70 words (pair j is (W[j], W[69-j]) = (Q_j, D_{j+1}) for j=0..34).
    Qubits 840..845 = 6-bit deficit target a[0..5] (XORed in-place; self-inverse!).
    Uses standard 24-T zero when free >= 23 (j=34..15) and 8-ancilla zero_low_anc for j=14..0.
    Peak Q = 889 Q exact. Covers ALL 36 ranks k=0..35 via Bezout endpoint (Q_{k-1}, D_k) != (0,0).
    """
    words = [list(range(12 * i, 12 * (i + 1))) for i in range(70)]
    a_bits = list(range(840, 846))
    s = [None] * 35
    s[34] = sim.alloc(1)
    zero(sim, words[34] + words[35], s[34])
    for j in range(33, 0, -1):
        s[j] = sim.alloc(1)
        fn = zero if j >= 15 else zero_low_anc
        fn(sim, words[j] + words[69 - j], s[j], control=s[j + 1])

    for j in range(1, 35):
        diff = (35 - j) ^ (35 - (j + 1))
        for b in range(6):
            if (diff >> b) & 1:
                sim.cx(s[j], a_bits[b])
    # For k=0: a = 35 = 34 ^ 1, so XOR [k == 0] = s[1] & [pair0 == 0] directly into a_bits[0]!
    zero_low_anc(sim, words[0] + words[69], a_bits[0], control=s[1])

    for j in range(1, 34):
        fn = zero if j >= 15 else zero_low_anc
        fn(sim, words[j] + words[69 - j], s[j], control=s[j + 1])
        sim.release(s[j])
    zero(sim, words[34] + words[35], s[34])
    sim.release(s[34])
    sim.check_clean()


# ---------------------------------------------------------------------------
# 3. Gate Circuit 2: Coherent guarded zero-F_r staircase step at m=18 -> 19
# ---------------------------------------------------------------------------
def _scale_inplace(sim, reg, factor, inv_factor):
    t = sim.alloc(12)
    xorprod(sim, reg, factor, t)
    sim.swap(reg, t)
    m = sim.hmr(t)
    payprod(sim, reg, inv_factor, m)
    sim.settle(m)


def coherent_staircase_step_m18(sim, inv=False):
    """Exact coherent guarded zero-F_r staircase step at m=18 (L=34 -> 32) in 70 words.
    Layout: D[0..17] = words[0..17] (D_1..D_18), Q[0..17] = words[18..35] (Q_0..Q_17),
            E[0..33] = words[36..69] (E_0..E_33).
    When E_0 == 0: exact identity on all 70 words (covers stop E==0 AND jumps d>=2).
    When E_0 != 0: in-place maps to D[0..17]=D'[2..19], Q[0..17]=Q'[1..18],
                   E[0]=Q'[0]=E_0^-1, E[1]=D'[1], E[2..33]=E'[0..31].
    Zero F_r words ever computed or stored. Peak Q = 883 <= 889. 0 live control bits.
    """
    words = [list(range(12 * i, 12 * (i + 1))) for i in range(70)]
    D = words[0:18]
    Q = words[18:36]
    E = words[36:70]

    c = sim.alloc(1)
    zero(sim, E[0], c)
    sim.cx(c, E[0][0])
    sim.x(c)  # c = 1 iff E_0 != 0

    if not inv:
        inv_raw, free_inv = inv_into(sim, E[0])
        inv_hold = sim.alloc(12)
        add(sim, inv_raw, inv_hold)
        free_inv()

        alp = sim.alloc(12)
        t = sim.alloc(12)
        for wb, wt in zip(E[1], t):
            sim.ccx(c, wb, wt)
        xorprod(sim, t, inv_hold, alp)
        m = sim.hmr(t)
        for mi, wb in zip(m, E[1]):
            sim.pay_cz(mi, c, wb)
        sim.settle(m)
        for wd, wa in zip(D[0], alp):
            sim.ccx(c, wd, wa)

        # Stage A: Q[0..17] -> D'[2..19]
        for j in range(18):
            _scale_inplace(sim, Q[j], E[0], inv_hold)
        for j in range(17):
            for wd, wq in zip(D[j + 1], Q[j]):
                sim.ccx(c, wd, wq)
        for j in range(18):
            xorprod(sim, alp, D[j], Q[j])

        # Stage B: E[2..33] -> E'[0..31]
        for wd, wa in zip(D[0], alp):
            sim.ccx(c, wd, wa)
        Dp = [alp] + Q
        short_triangular_ctrl(sim, c, Dp, E[2:], inv=False)
        ce = sim.alloc(12)
        for we, wce in zip(E[0], ce):
            sim.ccx(c, we, wce)
        for k in range(2, 20):
            xorprod(sim, ce, Dp[k - 1], E[k])
        m = sim.hmr(ce, release=False)
        for mi, we in zip(m, E[0]):
            sim.pay_cz(mi, c, we)
        sim.settle(m)
        for we, wce in zip(E[1], ce):
            sim.ccx(c, we, wce)
        for k in range(2, 21):
            xorprod(sim, ce, Dp[k - 2], E[k])
        m = sim.hmr(ce)
        for mi, we in zip(m, E[1]):
            sim.pay_cz(mi, c, we)
        sim.settle(m)
        short_triangular_ctrl(sim, c, D, E[2:], inv=True)

        # Stage C: E[1] -> D'_1, clean alp (0 T HMR!), D -> Q'[1..18], E[0] <-> inv_hold, c-swap D <-> Q
        _scale_inplace(sim, E[1], inv_hold, E[0])
        m = sim.hmr(alp)
        for mi, we in zip(m, E[1]):
            sim.pay_cz(mi, c, we)
        sim.settle(m)
        for j in range(18):
            _scale_inplace(sim, D[j], inv_hold, E[0])
        sim.swap(E[0], inv_hold)
        inv2, free_inv2 = inv_into(sim, E[0])
        add(sim, inv2, inv_hold)
        sim.release(inv_hold)
        free_inv2()
        for j in range(18):
            for wd, wq in zip(D[j], Q[j]):
                sim.cx(wd, wq)
                sim.ccx(c, wq, wd)
                sim.cx(wd, wq)
    else:
        for j in range(18):
            for wd, wq in zip(D[j], Q[j]):
                sim.cx(wd, wq)
                sim.ccx(c, wq, wd)
                sim.cx(wd, wq)
        e0_raw, free_e0 = inv_into(sim, E[0])
        inv_hold = sim.alloc(12)
        add(sim, e0_raw, inv_hold)
        free_e0()
        sim.swap(E[0], inv_hold)

        for j in range(18):
            _scale_inplace(sim, D[j], E[0], inv_hold)
        alp = sim.alloc(12)
        for we, wa in zip(E[1], alp):
            sim.ccx(c, we, wa)
        _scale_inplace(sim, E[1], E[0], inv_hold)

        short_triangular_ctrl(sim, c, D, E[2:], inv=False)
        Dp = [alp] + Q
        ce = sim.alloc(12)
        for we, wce in zip(E[1], ce):
            sim.ccx(c, we, wce)
        for k in range(2, 21):
            xorprod(sim, ce, Dp[k - 2], E[k])
        m = sim.hmr(ce, release=False)
        for mi, we in zip(m, E[1]):
            sim.pay_cz(mi, c, we)
        sim.settle(m)
        for we, wce in zip(E[0], ce):
            sim.ccx(c, we, wce)
        for k in range(2, 20):
            xorprod(sim, ce, Dp[k - 1], E[k])
        m = sim.hmr(ce)
        for mi, we in zip(m, E[0]):
            sim.pay_cz(mi, c, we)
        sim.settle(m)
        short_triangular_ctrl(sim, c, Dp, E[2:], inv=True)

        for wd, wa in zip(D[0], alp):
            sim.ccx(c, wd, wa)

        for j in range(18):
            xorprod(sim, alp, D[j], Q[j])
        for j in range(17):
            for wd, wq in zip(D[j + 1], Q[j]):
                sim.ccx(c, wd, wq)
        for j in range(18):
            _scale_inplace(sim, Q[j], inv_hold, E[0])

        for wd, wa in zip(D[0], alp):
            sim.ccx(c, wd, wa)
        t = sim.alloc(12)
        for wb, wt in zip(E[1], t):
            sim.ccx(c, wb, wt)
        m = sim.hmr(alp)
        payprod(sim, t, inv_hold, m)
        sim.settle(m)
        m2 = sim.hmr(t)
        for mi, wb in zip(m2, E[1]):
            sim.pay_cz(mi, c, wb)
        sim.settle(m2)

        inv2, free_inv2 = inv_into(sim, E[0])
        add(sim, inv2, inv_hold)
        sim.release(inv_hold)
        free_inv2()

    sim.x(c)
    sim.cx(c, E[0][0])
    zero(sim, E[0], c)
    sim.release(c)
    sim.check_clean()


# ---------------------------------------------------------------------------
# 4. Gate Circuit 3: Coherent guarded d=2 look-ahead step at m=17 -> 19
# ---------------------------------------------------------------------------
def coherent_jump2_step_m17(sim, inv=False):
    """Exact coherent guarded d=2 look-ahead step at m=17 (L=36 -> 32) in 70 words.
    Layout: D[0..16] = words[0..16] (D_1..D_17), Q[0..16] = words[17..33] (Q_0..Q_16),
            E[0..35] = words[34..69] (E_0=0, E_1..E_35).
    When E_1 == 0: exact identity on all 70 words (covers stop E==0 AND jumps d>=3).
    When E_1 != 0: in-place maps to D[0..16]=D'[3..19], Q[0..16]=Q'[2..18],
                   E[0]=Q'[0]=0, E[1]=Q'[1]=E_1^-1, E[2]=D'[1], E[3]=D'[2], E[4..35]=E'[0..31].
    Zero F_r words ever computed or stored. Peak Q = 889 Q. 0 live control bits.
    """
    words = [list(range(12 * i, 12 * (i + 1))) for i in range(70)]
    D = words[0:17]
    Q = words[17:34]
    E = words[34:70]

    c = sim.alloc(1)
    zero(sim, E[1], c)
    sim.cx(c, E[1][0])
    sim.x(c)  # c = 1 iff E_1 != 0

    if not inv:
        inv_raw, free_inv = inv_into(sim, E[1])
        inv_hold = sim.alloc(12)
        add(sim, inv_raw, inv_hold)
        free_inv()

        b1 = sim.alloc(12)
        t = sim.alloc(12)
        for wb, wt in zip(E[2], t):
            sim.ccx(c, wb, wt)
        xorprod(sim, t, inv_hold, b1)
        m = sim.hmr(t, release=False)
        for mi, wb in zip(m, E[2]):
            sim.pay_cz(mi, c, wb)
        sim.settle(m)

        b2 = sim.alloc(12)
        for wb, wt in zip(E[3], t):
            sim.ccx(c, wb, wt)
        xorprod(sim, t, inv_hold, b2)
        m = sim.hmr(t)
        for mi, wb in zip(m, E[3]):
            sim.pay_cz(mi, c, wb)
        sim.settle(m)
        sim.xor_linear_cols(b1, b2, SQ_COLS)

        for wd, wb in zip(D[0], b1):
            sim.ccx(c, wd, wb)
        for wd, wb in zip(D[1], b2):
            sim.ccx(c, wd, wb)
        xorprod(sim, b1, D[0], b2)

        for j in range(17):
            _scale_inplace(sim, Q[j], E[1], inv_hold)
        for j in range(15):
            for wd, wq in zip(D[j + 2], Q[j]):
                sim.ccx(c, wd, wq)
        for j in range(16):
            xorprod(sim, b1, D[j + 1], Q[j])
        for j in range(17):
            xorprod(sim, b2, D[j], Q[j])

        xorprod(sim, b1, D[0], b2)
        for wd, wb in zip(D[1], b2):
            sim.ccx(c, wd, wb)
        for wd, wb in zip(D[0], b1):
            sim.ccx(c, wd, wb)

        Dp = [b1, b2] + Q
        short_triangular_ctrl(sim, c, Dp, E[4:], inv=False)
        ce = sim.alloc(12)
        for src_i, k_hi in ((1, 21), (2, 22), (3, 23)):
            for we, wce in zip(E[src_i], ce):
                sim.ccx(c, we, wce)
            for k in range(4, k_hi):
                xorprod(sim, ce, Dp[k - src_i - 1], E[k])
            m = sim.hmr(ce, release=(src_i == 3))
            for mi, we in zip(m, E[src_i]):
                sim.pay_cz(mi, c, we)
            sim.settle(m)
        short_triangular_ctrl(sim, c, D, E[4:], inv=True)

        _scale_inplace(sim, E[2], inv_hold, E[1])
        _scale_inplace(sim, E[3], inv_hold, E[1])
        sim.xor_linear_cols(b1, E[3], SQ_COLS)
        m2 = sim.hmr(b2)
        for mi, we in zip(m2, E[3]):
            sim.pay_cz(mi, c, we)
        sim.settle(m2)
        m1 = sim.hmr(b1)
        for mi, we in zip(m1, E[2]):
            sim.pay_cz(mi, c, we)
        sim.settle(m1)

        for j in range(17):
            _scale_inplace(sim, D[j], inv_hold, E[1])
        sim.swap(E[1], inv_hold)
        inv2, free_inv2 = inv_into(sim, E[1])
        add(sim, inv2, inv_hold)
        sim.release(inv_hold)
        free_inv2()
        for j in range(17):
            for wd, wq in zip(D[j], Q[j]):
                sim.cx(wd, wq)
                sim.ccx(c, wq, wd)
                sim.cx(wd, wq)
    else:
        for j in range(17):
            for wd, wq in zip(D[j], Q[j]):
                sim.cx(wd, wq)
                sim.ccx(c, wq, wd)
                sim.cx(wd, wq)
        e1_raw, free_e1 = inv_into(sim, E[1])
        inv_hold = sim.alloc(12)
        add(sim, e1_raw, inv_hold)
        free_e1()
        sim.swap(E[1], inv_hold)
        for j in range(17):
            _scale_inplace(sim, D[j], E[1], inv_hold)
        b1 = sim.alloc(12)
        b2 = sim.alloc(12)
        for we, wb in zip(E[2], b1):
            sim.ccx(c, we, wb)
        for we, wb in zip(E[3], b2):
            sim.ccx(c, we, wb)
        sim.xor_linear_cols(b1, E[3], SQ_COLS)
        _scale_inplace(sim, E[3], E[1], inv_hold)
        _scale_inplace(sim, E[2], E[1], inv_hold)

        short_triangular_ctrl(sim, c, D, E[4:], inv=False)
        Dp = [b1, b2] + Q
        ce = sim.alloc(12)
        for src_i, k_hi in ((3, 23), (2, 22), (1, 21)):
            for we, wce in zip(E[src_i], ce):
                sim.ccx(c, we, wce)
            for k in range(4, k_hi):
                xorprod(sim, ce, Dp[k - src_i - 1], E[k])
            m = sim.hmr(ce, release=(src_i == 1))
            for mi, we in zip(m, E[src_i]):
                sim.pay_cz(mi, c, we)
            sim.settle(m)
        short_triangular_ctrl(sim, c, Dp, E[4:], inv=True)

        for wd, wb in zip(D[0], b1):
            sim.ccx(c, wd, wb)
        for wd, wb in zip(D[1], b2):
            sim.ccx(c, wd, wb)
        xorprod(sim, b1, D[0], b2)

        for j in range(17):
            xorprod(sim, b2, D[j], Q[j])
        for j in range(16):
            xorprod(sim, b1, D[j + 1], Q[j])
        for j in range(15):
            for wd, wq in zip(D[j + 2], Q[j]):
                sim.ccx(c, wd, wq)
        for j in range(17):
            _scale_inplace(sim, Q[j], inv_hold, E[1])

        xorprod(sim, b1, D[0], b2)
        for wd, wb in zip(D[1], b2):
            sim.ccx(c, wd, wb)
        for wd, wb in zip(D[0], b1):
            sim.ccx(c, wd, wb)

        sim.xor_linear_cols(b1, b2, SQ_COLS)
        t = sim.alloc(12)
        for wb, wt in zip(E[3], t):
            sim.ccx(c, wb, wt)
        m = sim.hmr(b2)
        payprod(sim, t, inv_hold, m)
        sim.settle(m)
        m2 = sim.hmr(t, release=False)
        for mi, wb in zip(m2, E[3]):
            sim.pay_cz(mi, c, wb)
        sim.settle(m2)
        for wb, wt in zip(E[2], t):
            sim.ccx(c, wb, wt)
        m = sim.hmr(b1)
        payprod(sim, t, inv_hold, m)
        sim.settle(m)
        m2 = sim.hmr(t)
        for mi, wb in zip(m2, E[2]):
            sim.pay_cz(mi, c, wb)
        sim.settle(m2)

        inv2, free_inv2 = inv_into(sim, E[1])
        add(sim, inv2, inv_hold)
        sim.release(inv_hold)
        free_inv2()

    sim.x(c)
    sim.cx(c, E[1][0])
    zero(sim, E[1], c)
    sim.release(c)
    sim.check_clean()


# ---------------------------------------------------------------------------
# 5. Gate Circuit 4: Exact prefix stopping probe stop ^= [E[0..r-1] == 0]
# ---------------------------------------------------------------------------
def stopping_probe_E(sim, e_start_word, r, dst_bit=840):
    """Exact coherent stopping test stop ^= [E[0..r-1] == 0] on 70-word frame + 1 target bit.
    Tests ONLY r prefix words (proven equivalent to all 2r words on weight <= 35).
    Works for ALL r in 1..35 (including all 339 unsupported m<=16 cases) with peak_Q <= 886 <= 889.
    """
    words = [list(range(12 * i, 12 * (i + 1))) for i in range(70)]
    e_pref = words[e_start_word:e_start_word + r]
    if r == 1:
        zero(sim, e_pref[0], dst_bit)
        sim.check_clean()
        return
    wflags = [sim.alloc(1) for _ in range(r)]
    for i in range(r):
        zero(sim, e_pref[i], wflags[i])
    # Combine AND of wflags into dst_bit (using low-ancilla 5-bit chunking when r > 20)
    if r <= 20:
        left = wflags[0]
        book = []
        for right in wflags[1:-1]:
            t = sim.alloc(1)
            sim.ccx(left, right, t)
            book.append((left, right, t))
            left = t
        sim.ccx(left, wflags[-1], dst_bit)
        for a, b, t in reversed(book):
            m = sim.hmr(t)
            sim.pay_cz(m[0], a, b)
            sim.settle(m)
    else:
        # 5-bit chunks for up to 35 flags -> <= 7 chunks + 5 scratch = 12 ancillas -> 841+35+12=888 <= 889!
        chunks = [wflags[i:i + 5] for i in range(0, r, 5)]
        gbits = []
        gbooks = []
        for ch in chunks:
            if len(ch) == 1:
                gbits.append(ch[0]); gbooks.append(None); continue
            out_g = sim.alloc(1)
            left = ch[0]; book = []
            for right in ch[1:-1]:
                t = sim.alloc(1); sim.ccx(left, right, t); book.append((left, right, t)); left = t
            sim.ccx(left, ch[-1], out_g)
            for a, b, t in reversed(book):
                m = sim.hmr(t); sim.pay_cz(m[0], a, b); sim.settle(m)
            gbits.append(out_g); gbooks.append((ch, out_g))
        left = gbits[0]; book = []
        for right in gbits[1:-1]:
            t = sim.alloc(1); sim.ccx(left, right, t); book.append((left, right, t)); left = t
        sim.ccx(left, gbits[-1], dst_bit)
        for a, b, t in reversed(book):
            m = sim.hmr(t); sim.pay_cz(m[0], a, b); sim.settle(m)
        for item in reversed(gbooks):
            if item is None: continue
            ch, out_g = item
            left = ch[0]; book = []
            for right in ch[1:-1]:
                t = sim.alloc(1); sim.ccx(left, right, t); book.append((left, right, t)); left = t
            m = sim.hmr(out_g); sim.pay_cz(m[0], left, ch[-1]); sim.settle(m)
            for a, b, t in reversed(book):
                m2 = sim.hmr(t); sim.pay_cz(m2[0], a, b); sim.settle(m2)
    for i in range(r - 1, -1, -1):
        zero(sim, e_pref[i], wflags[i])
        sim.release(wflags[i])
    sim.check_clean()


# ---------------------------------------------------------------------------
# 6. Fast Level-by-Level Vectorized Zero-F_r Automaton (Forward & Full Inverse)
# ---------------------------------------------------------------------------
def automaton_forward(D, Q, E, m_start, stats=None):
    """Vectorized zero-F_r staircase from cut m_start to t=35 in 70-word frame [Q | 0..0 | rev(D)].
    Verifies exact stopping criterion E[:r]==0 <=> E==0 and Q-free horizon F_r == DE mod z^(2g+2).
    """
    W = E.shape[1]
    D_out = np.zeros((36, W), dtype=np.int32)
    D_out[0] = 1
    Q_out = np.zeros((35, W), dtype=np.int32)
    k_out = np.full(W, -1, dtype=np.int32)
    steps_out = np.zeros(W, dtype=np.int32)

    def rec(Dc, Qc, Ec, m, ids, step_cnt):
        L = Ec.shape[0]
        r = L // 2
        if L == 0:
            D_out[:m + 1, ids] = Dc
            Q_out[:m, ids] = Qc
            k_out[ids] = m
            steps_out[ids] = step_cnt
            return
        nz_mask = Ec != 0
        any_nz = nz_mask.any(axis=0)
        any_pref = nz_mask[:r].any(axis=0)
        assert np.array_equal(any_nz, any_pref), "Exact stopping E[:r]==0 <=> E==0 violated!"
        if stats is not None:
            stats["stop_checks"] += len(ids)
        done = ~any_nz
        if done.any():
            sel = ids[done]
            D_out[:m + 1, sel] = Dc[:, done]
            Q_out[:m, sel] = Qc[:, done]
            k_out[sel] = m
            steps_out[sel] = step_cnt
        if not any_nz.any():
            return
        act = any_nz
        g_arr = np.argmax(nz_mask[:, act], axis=0)
        Dc_a, Qc_a, Ec_a, ids_a = Dc[:, act], Qc[:, act], Ec[:, act], ids[act]
        for g_val in np.unique(g_arr):
            g0 = int(g_val)
            d = g0 + 1
            assert d <= r
            ix = g_arr == g0
            sl = slice(None) if ix.all() else ix
            Ds, Qs, Es, sub = Dc_a[:, sl], Qc_a[:, sl], Ec_a[:, sl], ids_a[ix]
            w = Es.shape[1]
            if stats is not None:
                stats["jumps"][d] += w
                stats["step_md"][(m, d)] += w
            Eg = Es[g0]
            inv_Eg = I[Eg]
            E_tilde = Es[g0:]
            DE = prod(Ds, E_tilde[:d + 1])[:d + 1]
            DE_mon = mul(DE, inv_Eg)
            one = np.zeros((d + 1, w), dtype=np.int32); one[0] = 1
            v1 = series(one, DE_mon, d + 1)
            m2 = m + d
            Dp = resize(prod(Ds, v1), m2 + 1).copy()
            if m > 0:
                Dp[d + 1:d + 1 + m] ^= mul(Qs, Eg)
            Qp = np.zeros((m2, w), dtype=np.int32)
            Qp[g0:g0 + m + 1] = mul(Ds, inv_Eg)
            L2 = L - 2 * d
            if L2 == 0:
                Ep = np.zeros((0, w), dtype=np.int32)
            else:
                num = prod(Dp, Es)[:L].copy()
                num[g0] ^= Eg
                assert not num[:2 * d].any()
                Ep = series(num[2 * d:], Ds, L2)
            rec(Dp, Qp, Ep, m2, sub, step_cnt + 1)

    rec(D, Q, E, m_start, np.arange(W), 0)
    assert (k_out >= 0).all()
    return D_out, Q_out, k_out, steps_out


def automaton_inverse_fast(D_pad, Q_pad):
    """Fast level-by-level vectorized inverse starting ONLY from 70-word (D_pad, Q_pad).
    Buckets active states by current normal index m2 (t=35 down to 0) so each level runs
    in O(1) vectorized calls regardless of how many distinct starting ranks k exist!
    Recovers BOTH exact cut state (m_cut, D1, Q1, E, j_18) AND all 70 moments S[0..69].
    """
    W = D_pad.shape[1]
    pair_nz = (D_pad[1:] != 0) | (Q_pad != 0)
    has_any = pair_nz.any(axis=0)
    k_rec = np.where(has_any, 35 - np.argmax(pair_nz[::-1], axis=0), 0)

    S_rec = np.zeros((70, W), dtype=np.int32)
    m_cut = np.full(W, -1, dtype=np.int32)
    D_cut = np.zeros((19, W), dtype=np.int32); D_cut[0] = 1
    Q_cut = np.zeros((18, W), dtype=np.int32)
    E_cut = np.zeros((70, W), dtype=np.int32)

    # Buckets keyed by current normal index m2 in 0..35: list of (Dp, Qp, Ep, ids, hit_cut_mask)
    buckets = collections.defaultdict(list)
    for k_val in np.unique(k_rec):
        k = int(k_val)
        ids = np.flatnonzero(k_rec == k)
        Dp = D_pad[:k + 1, ids]
        Qp = Q_pad[:k, ids]
        Ep = np.zeros((70 - 2 * k, len(ids)), dtype=np.int32)
        buckets[k].append((Dp, Qp, Ep, ids, np.zeros(len(ids), dtype=bool)))

    for m2 in range(35, -1, -1):
        if m2 not in buckets:
            continue
        parts = buckets.pop(m2)
        if len(parts) == 1:
            Dp, Qp, Ep, ids, hit = parts[0]
        else:
            Dp = np.hstack([p[0] for p in parts])
            Qp = np.hstack([p[1] for p in parts])
            Ep = np.hstack([p[2] for p in parts])
            ids = np.concatenate([p[3] for p in parts])
            hit = np.concatenate([p[4] for p in parts])
        if m2 <= 18:
            newly = ~hit
            if newly.any():
                sub = ids[newly]
                m_cut[sub] = m2
                D_cut[:m2 + 1, sub] = Dp[:, newly]
                Q_cut[:m2, sub] = Qp[:, newly]
                E_cut[:len(Ep), sub] = Ep[:, newly]
                hit = hit | newly
        if m2 == 0:
            S_rec[:, ids] = Ep
            continue
        nz = Qp != 0
        assert nz.any(axis=0).all()
        g_arr = np.argmax(nz, axis=0)
        for g_val in np.unique(g_arr):
            g0 = int(g_val)
            d = g0 + 1
            m = m2 - d
            assert m >= 0
            ix = g_arr == g0
            sl = slice(None) if ix.all() else ix
            Dps, Qps, Eps, sub, hsub = Dp[:, sl], Qp[:, sl], Ep[:, sl], ids[ix], hit[ix]
            w = Dps.shape[1]
            inv_Eg = Qps[g0]
            Eg = I[inv_Eg]
            Ds = mul(Qps[g0:], Eg)
            v1 = series(Dps[:d + 1], Ds, d + 1)
            diff = Dps ^ resize(prod(Ds, v1), m2 + 1)
            assert not diff[:d + 1].any()
            Qs = mul(diff[d + 1:], inv_Eg) if m > 0 else np.zeros((0, w), dtype=np.int32)
            L2 = len(Eps)
            L = L2 + 2 * d
            rhs = np.zeros((L, w), dtype=np.int32)
            rhs[g0] = Eg
            if L2 > 0:
                rhs[2 * d:] = prod(Ds, Eps)[:L2]
            Es = series(rhs, Dps, L)
            buckets[m].append((Ds, Qs, Es, sub, hsub))
    assert not buckets and (m_cut >= 0).all()
    return k_rec, m_cut, D_cut, Q_cut, E_cut, S_rec


# ---------------------------------------------------------------------------
# 7. Six Hard Counterexamples to Plausible Shortcuts (All Deterministic!)
# ---------------------------------------------------------------------------
def _vandermonde_jump_syndrome(k, m_left, d_jump, seed_shift=1):
    """Construct valid weight-k RS syndrome with normal index m_left and next jump d_jump (k >= m_left + d_jump)."""
    assert k >= m_left + d_jump
    for shift in range(seed_shift, seed_shift + 40):
        roots = [M.EXP[(i + shift) % 4095] for i in range(k)]
        ys = [M.EXP[(k + 120 + i + shift) % 4095] for i in range(m_left)]
        neq = m_left + d_jump
        mat = []
        for r in range(neq):
            row = [M.EXP[(M.LOG[x] * (r + 1)) % 4095] for x in roots]
            rhs = 1 if r == neq - 1 else 0
            mat.append(row + [rhs])
        free_vals = [1 + ((j * 7 + shift) % 4094) for j in range(k - neq)]
        aug = []
        for r in range(neq):
            rhs = mat[r][k]
            for j in range(k - neq):
                rhs ^= M.mul(mat[r][neq + j], free_vals[j])
            aug.append(mat[r][:neq] + [rhs])
        ok = True
        for col in range(neq):
            piv = next((r for r in range(col, neq) if aug[r][col] != 0), None)
            if piv is None:
                ok = False; break
            aug[col], aug[piv] = aug[piv], aug[col]
            iv = M.inv(aug[col][col])
            aug[col] = [M.mul(v, iv) for v in aug[col]]
            for r in range(neq):
                if r != col and aug[r][col] != 0:
                    fac = aug[r][col]
                    aug[r] = [aug[r][c] ^ M.mul(fac, aug[col][c]) for c in range(neq + 1)]
        if not ok:
            continue
        f = [aug[r][neq] for r in range(neq)] + free_vals
        if any(fi == 0 for fi in f):
            continue
        errs = []
        for x, fi in zip(roots, f):
            d1x = 1
            for y in ys:
                d1x = M.mul(d1x, x ^ y)
            if d1x == 0:
                ok = False; break
            errs.append(M.mul(fi, M.inv(d1x)))
        if not ok or any(e == 0 for e in errs):
            continue
        S_col = cuts_mod.syndromes_from_errors(roots, errs)
        return roots, errs, S_col
    raise RuntimeError(f"Could not construct jump syndrome k={k}, m={m_left}, d={d_jump}")


def build_counterexamples(weighted_first_hits):
    """Build and verify ALL 6 hard counterexamples to plausible shortcuts deterministically."""
    out = {}

    # CE1b: Weight-36 RS syndrome with m=18 (r=17) where E[0..16]==0 yet E[17]!=0 (necessity of weight<=35 promise)
    roots36, errs36, S36 = _vandermonde_jump_syndrome(36, 18, 18, seed_shift=3)
    pk36 = list(sh.packets(S36))
    assert len(pk36) == 1 and len(pk36[0][4]) == 18
    E36 = pk36[0][5][:, 0]
    assert not E36[:17].any() and E36[17] != 0
    out["ce1b_weight36_prefix_zero_E17_nonzero"] = dict(
        weight=36, cut=18, r=17, E_prefix_0_to_16_all_zero=True, E17=int(E36[17]),
        S_sha256=sha(S36.T.astype(np.uint16)),
    )

    # CE2: Sharpness of z^(r + d2) certification threshold for ALL d2 in 0..16 at m=18, r=17
    ce2_rows = []
    for d2 in range(17):
        found = None
        for shf in range(1, 30):
            r35, e35, S35 = _vandermonde_jump_syndrome(35, 18 + d2, 17 - d2, seed_shift=shf + d2 * 3)
            pks = list(sh.packets(S35))
            if len(pks) != 1 or len(pks[0][4]) != 18:
                continue
            _, N1, D1, P1, Q1, E = pks[0]
            # Compute degree-d2 convergent (u_d2, v_d2) from F_r[:2*d2] (or directly from E[:2*d2])
            F_r = sh.oracle(D1, Q1, E)
            if d2 == 0:
                u_c = np.zeros((1, 1), dtype=np.int32)
                v_c = np.ones((1, 1), dtype=np.int32)
            else:
                # Check if m'=18+d2 is actually normal -> convergent of F_r at limit=d2 has exact degree d2
                conv_d2 = list(convergents(F_r[:2 * d2], d2))
                if len(conv_d2) != 1 or len(conv_d2[0][1]) != d2:
                    continue
                u_c, v_c = conv_d2[0][1], conv_d2[0][2]
            # Evaluate residual R = (D1*v_c + z^2*Q1*u_c)*E + u_c mod z^34
            A_c = plus(prod(D1, v_c), np.vstack([np.zeros((2, 1), np.int32), prod(Q1, u_c)]))
            R_c = prod(A_c, E)[:34] ^ resize(u_c, 34)
            thresh = 17 + d2 - 1  # r + d2 - 1
            if not R_c[:thresh].any() and int(R_c[thresh, 0]) != 0:
                found = dict(
                    d2=d2, r=17, zero_up_to_exp=thresh - 1, first_nonzero_exp=thresh,
                    first_nonzero_val=int(R_c[thresh, 0]), S_sha256=sha(S35.T.astype(np.uint16)),
                )
                break
        assert found is not None, f"Failed CE2 for d2={d2}"
        ce2_rows.append(found)
    out["ce2_sharp_certification_z_r_plus_d2"] = dict(
        count=len(ce2_rows), d2_range=[0, 16],
        all_agree_mod_z_r_plus_d2_minus_1=True, all_fail_at_z_r_plus_d2_minus_1=True,
        samples=[ce2_rows[0], ce2_rows[1], ce2_rows[8], ce2_rows[16]],
    )

    # CE3: Q-free horizon z^(2g+2) sharpness, including real rank-d2=1 witness where dropping Q fails at z^2
    # Take the unique weighted d2=1 witness (or construct one with Q_0 != 0)
    w_d2_1 = weighted_first_hits["d2_eq_1_with_Q0_nz"]
    S_d1 = np.array(w_d2_1["S"], dtype=np.int32)[:, None]
    _, N1, D1, P1, Q1, E = list(sh.packets(S_d1))[0]
    assert len(Q1) == 18 and Q1[0, 0] != 0 and E[0, 0] != 0
    F_d1 = sh.oracle(D1, Q1, E)
    DE_d1 = prod(D1, E)[:34]
    assert np.array_equal(F_d1[:2], DE_d1[:2]) and int(F_d1[2, 0]) != int(DE_d1[2, 0])
    assert (int(F_d1[2, 0]) ^ int(DE_d1[2, 0])) == M.mul(int(Q1[0, 0]), M.mul(int(E[0, 0]), int(E[0, 0])))
    u1_d1 = np.array([[int(E[0, 0])]], dtype=np.int32)
    v1_d1 = np.array([[1], [M.mul(int(E[1, 0]), I[int(E[0, 0])]) ^ int(D1[1, 0])]], dtype=np.int32)
    # Without Q: (D1*v1)*E + u1 fails at z^2! With Q: (D1*v1 + z^2*Q1*u1)*E + u1 == 0 mod z^34!
    R_noQ = prod(prod(D1, v1_d1), E)[:34] ^ resize(u1_d1, 34)
    A_withQ = plus(prod(D1, v1_d1), np.vstack([np.zeros((2, 1), np.int32), prod(Q1, u1_d1)]))
    R_withQ = prod(A_withQ, E)[:34] ^ resize(u1_d1, 34)
    assert not R_withQ.any() and not R_noQ[:2].any() and int(R_noQ[2, 0]) != 0
    out["ce3_Q_free_horizon_sharp_at_z2"] = dict(
        weighted_index=w_d2_1["index"], cut=18, real_right_rank_d2=1,
        Q0=int(Q1[0, 0]), E0=int(E[0, 0]),
        F_eq_DE_mod_z2=True, F2_xor_DE2=int(F_d1[2, 0] ^ DE_d1[2, 0]),
        noQ_residual_at_z2=int(R_noQ[2, 0]), withQ_residual_all_zero=True,
    )

    # CE4: Rational degree-35 syndrome (pole at X=0 -> z^35 term of D_tot is 0) with D_tot[35]==0, Q_tot[34]!=0
    # Take D_tot(z) = 1 + z (deg 1, wait: need McMillan deg 35 with D_tot[35]=0 -> e.g., D_tot = 1, N_tot = z^34!)
    # Check: S(z) = z^34 mod z^70 -> rational(S, 35) has N = z^34 (deg 34), D = 1 (deg 0), McMillan degree k=35!
    S_inf = np.zeros((70, 1), dtype=np.int32); S_inf[34, 0] = 1
    N_inf, D_inf = sh.whole_reference(S_inf)
    D_inf_o, Q_inf_o, k_inf, _ = automaton_forward(
        np.ones((1, 1), np.int32), np.zeros((0, 1), np.int32), S_inf, 0
    )
    assert int(k_inf[0]) == 35 and int(D_inf_o[35, 0]) == 0 and int(Q_inf_o[34, 0]) == 1
    out["ce4_endpoint_single_poly_failures"] = dict(
        rational_pole_at_0_witness=dict(
            S_nonzero_only_at_34=True, true_rank_k=35, Dtot_35=0, Qtot_34=int(Q_inf_o[34, 0]),
            bezout_pair_nonzero=True,
        ),
        weighted_real_counts=weighted_first_hits["endpoint_counts"],
    )

    # CE5a: Explicit VALID-RS 70-word collision pair (S_A, S_B) for align.py's [Q | E | rev(D)] frame!
    # Both weight 19, distinct nonzero roots in GF(4096)*, distinct errors, cuts 18 vs 17, IDENTICAL 70 words!
    ce5a = None
    for base in range(2, 60):
        roots = [M.EXP[(base * 13 + i * 5) % 4095] for i in range(19)]
        if 1 in roots or len(set(roots)) != 19:
            continue
        D_tot = cuts_mod.d_rev_from_roots(roots)  # length 20, D_tot[0]=1, D_tot[19]!=0
        d19 = D_tot[19]
        one35 = np.zeros((35, 1), dtype=np.int32); one35[0, 0] = 1
        E0_ser = series(one35, np.array(D_tot, dtype=np.int32)[:, None], 35)[:, 0]
        e0_34 = int(E0_ser[34])
        if e0_34 == 0:
            continue
        # Precompute (1 + z) * D_tot (length 21, z^20 term is d19)
        one_plus_z_D = [D_tot[0]] + [D_tot[i] ^ D_tot[i - 1] for i in range(1, 20)] + [D_tot[19]]
        # Cancel z^20 term -> F_base has degree <= 19, F_w(z) = F_base(z) + w * z^19
        F_base = one_plus_z_D[:20]  # length 20
        for z1 in range(2, 4096):
            if z1 == 1:
                continue
            val1 = cuts_mod.eval_poly(F_base, z1)
            z1_19 = M.EXP[(M.LOG[z1] * 19) % 4095]
            w = M.mul(val1, M.inv(z1_19))
            if w == 0:
                continue
            alp = M.mul(d19, M.inv(w))
            inv_z2 = M.inv(z1) ^ 1 ^ alp
            if inv_z2 == 0 or inv_z2 == 1 or inv_z2 == M.inv(z1):
                continue
            z2 = M.inv(inv_z2)
            F_w = F_base[:]
            F_w[19] ^= w
            if cuts_mod.eval_poly(F_w, z2) != 0:
                continue
            # Found exact factorization F_w(z) = D_B(z) * P(z) with P(z) = (1 + z/z1)(1 + z/z2)!
            inv_z1 = M.inv(z1)
            gamma = M.mul(inv_z1, inv_z2)
            P_poly = [1, 1 ^ alp, gamma]
            D_B, rem_p = cuts_mod.poly_divmod_list(F_w, P_poly)
            if rem_p or len(D_B) > 18 or D_B[0] != 1:
                continue
            D_B = D_B + [0] * (18 - len(D_B))
            D_A = D_B + [w]
            beta = gamma ^ alp
            c = M.mul(w, M.inv(e0_34))
            # Q_B = c^-1 * (D_tot + D_A*(1 + alp*z)) / z^2
            DA_vA = cuts_mod.poly_mul_list(D_A, [1, alp])
            diff_q = cuts_mod.poly_add_list(D_tot, DA_vA)
            if len(diff_q) >= 1 and (diff_q[0] != 0 or (len(diff_q) >= 2 and diff_q[1] != 0)):
                continue
            inv_c = M.inv(c)
            Q_B = [M.mul(diff_q[i], inv_c) if i < len(diff_q) else 0 for i in range(2, 19)]
            Q_A = Q_B + [0]
            # Check coprimality in X-order for BOTH (D_A, Q_A) and (D_B, Q_B)
            DA_X = list(reversed(D_A))
            QA_X = list(reversed(Q_A))
            while QA_X and QA_X[-1] == 0: QA_X.pop()
            gA, PA_X, NA_X = cuts_mod.ext_gcd_list(DA_X, QA_X)
            if len(gA) != 1:
                continue
            igA = M.inv(gA[0])
            PA_X = [M.mul(v, igA) for v in PA_X]; NA_X = [M.mul(v, igA) for v in NA_X]
            DB_X = list(reversed(D_B))
            QB_X = list(reversed(Q_B))
            while QB_X and QB_X[-1] == 0: QB_X.pop()
            gB, PB_X, NB_X = cuts_mod.ext_gcd_list(DB_X, QB_X)
            if len(gB) != 1:
                continue
            igB = M.inv(gB[0])
            PB_X = [M.mul(v, igB) for v in PB_X]; NB_X = [M.mul(v, igB) for v in NB_X]
            NA = [NA_X[17 - i] if (17 - i) < len(NA_X) else 0 for i in range(18)]
            PA = [PA_X[16 - i] if (16 - i) < len(PA_X) else 0 for i in range(17)]
            NB = [NB_X[16 - i] if (16 - i) < len(NB_X) else 0 for i in range(17)]
            PB = [PB_X[15 - i] if (15 - i) < len(PB_X) else 0 for i in range(16)]
            Ntot_A = cuts_mod.poly_add_list(cuts_mod.poly_mul_list(NA, [1, alp]), [0, 0] + [M.mul(c, v) for v in PA])
            Ntot_B = cuts_mod.poly_add_list(cuts_mod.poly_mul_list(NB, [1, alp, beta]), [0, 0, 0] + [M.mul(c, v) for v in PB])
            Ntot_A = Ntot_A + [0] * (19 - len(Ntot_A))
            Ntot_B = Ntot_B + [0] * (19 - len(Ntot_B))
            errs_A = cuts_mod.errs_from_nd_rev(Ntot_A, roots)
            errs_B = cuts_mod.errs_from_nd_rev(Ntot_B, roots)
            if errs_A is None or errs_B is None:
                continue
            SA = cuts_mod.syndromes_from_errors(roots, errs_A)
            SB = cuts_mod.syndromes_from_errors(roots, errs_B)
            if np.array_equal(SA, SB):
                continue
            pA = list(sh.packets(SA))[0]
            pB = list(sh.packets(SB))[0]
            if len(pA[4]) != 18 or len(pB[4]) != 17:
                continue
            fA = align_joined(pA[2], pA[4], pA[5])
            fB = align_joined(pB[2], pB[4], pB[5])
            assert np.array_equal(fA, fB)
            ce5a = dict(
                frame="align.py [Q | E | rev(D)] (70 words, 0 cut bits)",
                valid_RS_both=True, weight_A=19, weight_B=19, cut_A=18, cut_B=17,
                Q_A_17=int(pA[4][17, 0]), E_B_0=int(pB[5][0, 0]),
                D_A_18=int(pA[2][18, 0]), E_B_35=int(pB[5][35, 0]),
                S_A_sha256=sha(SA.T.astype(np.uint16)), S_B_sha256=sha(SB.T.astype(np.uint16)),
                colliding_70word_sha256=sha(fA.T.astype(np.uint16)),
                roots_shared=roots,
            )
            break
        if ce5a is not None:
            break
    assert ce5a is not None, "Failed CE5a"

    # CE5b: Unmerged output frame [Q[0..17] | u[j..r-1] (17w) | v[1..r] | rev(D[1..m])] (70 words, 0 cut bits)
    # Construct valid weight-35 RS S_B (cut 17) colliding with degree-19 rational S_A (cut 18) on exact 70 words!
    ce5b = None
    roots35 = [M.EXP[(i * 11 + 7) % 4095] for i in range(35)]
    Dtot_B = cuts_mod.d_rev_from_roots(roots35)  # length 36, Dtot_B[0]=1
    for w in range(1, 4096):
        inv_w = M.inv(w)
        # D_B[2..17] = inv_w * Dtot_B[20..35]
        DB_hi = [M.mul(inv_w, Dtot_B[i]) for i in range(20, 36)]  # D_B[2..17]
        rhs_q = Dtot_B[2] ^ DB_hi[0]
        s1 = Dtot_B[1]
        if s1 == 0 or rhs_q == 0:
            continue
        pair = cuts_mod.solve_quad_gf4096(s1, rhs_q)
        if pair is None:
            continue
        alp, db1 = pair
        D_B = [1, db1] + DB_hi  # length 18
        D_A = D_B + [w]         # length 19
        v_B = [1, alp] + [0] * 16 + [w]  # degree 18
        v_A = [1, alp]
        # Dtot_B = D_B * v_B + z^3 * c * Q_B; check low 3 coeffs and high 16 coeffs cancel!
        prod_DB_vB = cuts_mod.poly_mul_list(D_B, v_B)
        diff_q = cuts_mod.poly_add_list(Dtot_B, prod_DB_vB)
        if len(diff_q) > 20 or any(diff_q[i] != 0 for i in range(min(3, len(diff_q)))):
            continue
        c = 1
        Q_B = [diff_q[i] if i < len(diff_q) else 0 for i in range(3, 20)]  # length 17
        Q_A = Q_B + [0]
        # Check coprimality for (D_B, Q_B) and (D_A, Q_A)
        QB_X = list(reversed(Q_B))
        while QB_X and QB_X[-1] == 0:
            QB_X.pop()
        if not QB_X:
            continue
        gB, PB_X, NB_X = cuts_mod.ext_gcd_list(list(reversed(D_B)), QB_X)
        if len(gB) != 1:
            continue
        igB = M.inv(gB[0])
        PB_X = [M.mul(v, igB) for v in PB_X]; NB_X = [M.mul(v, igB) for v in NB_X]
        QA_X = list(reversed(Q_A))
        while QA_X and QA_X[-1] == 0: QA_X.pop()
        gA, PA_X, NA_X = cuts_mod.ext_gcd_list(list(reversed(D_A)), QA_X)
        if len(gA) != 1:
            continue
        igA = M.inv(gA[0])
        PA_X = [M.mul(v, igA) for v in PA_X]; NA_X = [M.mul(v, igA) for v in NA_X]
        NB = [NB_X[16 - i] if (16 - i) < len(NB_X) else 0 for i in range(17)]
        PB = [PB_X[15 - i] if (15 - i) < len(PB_X) else 0 for i in range(16)]
        NA = [NA_X[17 - i] if (17 - i) < len(NA_X) else 0 for i in range(18)]
        PA = [PA_X[16 - i] if (16 - i) < len(PA_X) else 0 for i in range(17)]
        Ntot_B = cuts_mod.poly_add_list(cuts_mod.poly_mul_list(NB, v_B), [0, 0, 0] + PB)
        Ntot_B = Ntot_B + [0] * (35 - len(Ntot_B))
        errs_B = cuts_mod.errs_from_nd_rev(Ntot_B, roots35)
        if errs_B is None:
            continue
        SB = cuts_mod.syndromes_from_errors(roots35, errs_B)
        Dtot_A = cuts_mod.poly_add_list(cuts_mod.poly_mul_list(D_A, v_A), [0, 0] + Q_A)
        Ntot_A = cuts_mod.poly_add_list(cuts_mod.poly_mul_list(NA, v_A), [0, 0] + PA)
        SA = series(np.array(Ntot_A, dtype=np.int32)[:, None], np.array(Dtot_A, dtype=np.int32)[:, None], 70)
        pA = list(sh.packets(SA))[0]
        pB = list(sh.packets(SB))[0]
        if len(pA[4]) != 18 or len(pB[4]) != 17:
            continue
        uA, vA = sh.right_reference(pA[2], pA[4], pA[5])
        uB, vB = sh.right_reference(pB[2], pB[4], pB[5])
        # Pack unmerged 70 words: [Q(18) | u[j..r-1](17) | v[1..r] | rev(D[1..m])]
        packA = np.vstack([pA[4], uA[:17], vA[1:18], pA[2][1:19][::-1]])
        packB = np.vstack([pB[4], np.zeros((1, 1), np.int32), uB[1:18], vB[1:19], pB[2][1:18][::-1]])
        assert packA.shape == (70, 1) and np.array_equal(packA, packB) and not np.array_equal(SA, SB)
        ce5b = dict(
            frame="unmerged [Q | u[j..r-1] | v[1..r] | rev(D)] (70 words, 0 cut bits)",
            S_B_valid_RS_weight35=True, S_A_rational_degree19=True,
            cut_A=18, cut_B=17, Q_A_17=0, D_A_18=int(w), v_B_18=int(w),
            S_A_sha256=sha(SA.T.astype(np.uint16)), S_B_sha256=sha(SB.T.astype(np.uint16)),
            colliding_70word_sha256=sha(packA.T.astype(np.uint16)),
        )
        break
    assert ce5b is not None, "Failed CE5b"
    out["ce5_zero_tag_70word_collisions"] = dict(input_frame_DQE=ce5a, unmerged_output_DQuv=ce5b)

    # CE6: Same support shape in merged (D_tot, Q_tot) (rank 20, deficit 15, all 40 active words nonzero), cut 18 vs 17!
    S20_m18 = S20_m17 = None
    for shf in range(1, 40):
        _, _, cand = _vandermonde_jump_syndrome(20, 18, 1, seed_shift=shf)
        pk = list(sh.packets(cand))[0]
        if len(pk[4]) != 18:
            continue
        D20, Q20, k20, _ = automaton_forward(pk[2], pk[4], pk[5], 18)
        if int(k20[0]) == 20 and (D20[1:21, 0] != 0).all() and (Q20[:20, 0] != 0).all():
            S20_m18 = cand; break
    for shf in range(1, 40):
        _, _, cand = _vandermonde_jump_syndrome(20, 17, 2, seed_shift=shf)
        pk = list(sh.packets(cand))[0]
        if len(pk[4]) != 17:
            continue
        D20, Q20, k20, _ = automaton_forward(pk[2], pk[4], pk[5], 17)
        if int(k20[0]) == 20 and (D20[1:21, 0] != 0).all() and (Q20[:20, 0] != 0).all():
            S20_m17 = cand; break
    assert S20_m18 is not None and S20_m17 is not None
    out["ce6_no_local_support_cut_readout_on_merged_DQ"] = dict(
        both_valid_RS_weight=20, both_deficit=15,
        cut_A=18, cut_B=17,
        all_40_active_DQ_words_nonzero_A=True, all_40_active_DQ_words_nonzero_B=True,
        identical_zero_support_mask_70words=True,
        S_A_sha256=sha(S20_m18.T.astype(np.uint16)), S_B_sha256=sha(S20_m17.T.astype(np.uint16)),
    )
    return out


# ---------------------------------------------------------------------------
# 8. Exact Coherent Schedule Cost Model vs. Weighted Free Branching & Block DP
# ---------------------------------------------------------------------------
def step_d1_cost(t, guarded=True):
    """Exact gate-calibrated T-count (fwd, rev) of a single zero-F_r d=1 step at level t (L=70-2t)."""
    Lp = 68 - 2 * t
    st_dp = short_tri_plan(Lp, t + 1)[0] if Lp > 1 else 0
    st_d = short_tri_plan(Lp, t)[0] if Lp > 1 and t > 0 else 0
    c0 = min(t, Lp)
    c1 = min(t + 1, Lp)
    if not guarded:
        # Unguarded (for weighted free branching lower bound ONLY — NOT a coherent circuit!)
        muls = 1 + 3 * t + st_dp + st_d + c0 + c1 + 1
        t_one = 2 * 66 + 42 * muls
        return t_one, t_one
    # Exact match to Gate Circuit 2 (verified at t=18!)
    z_t = 22
    inv_t = 132
    alp_fwd = (12 + 42 + 12) + 12 if t > 0 else (12 + 42)
    alp_rev = 48 if t > 0 else 24
    stageA = 42 * t + 12 * max(0, t - 1) + 42 * t
    stageB = 54 * (st_dp + st_d) + (12 + 42 * c0 if c0 else 0) + (12 + 42 * c1 if c1 else 0)
    stageC = 42 + 42 * t + 12 * t
    fwd = z_t + inv_t + alp_fwd + stageA + stageB + stageC
    rev = z_t + inv_t + alp_rev + stageA + stageB + stageC
    return fwd, rev


def step_d2_cost(t, guarded=True):
    """Exact gate-calibrated T-count (fwd, rev) of a single zero-F_r d=2 look-ahead step at level t (L=70-2t)."""
    Lp = 66 - 2 * t
    st_dp = short_tri_plan(Lp, t + 2)[0] if Lp > 1 else 0
    st_d = short_tri_plan(Lp, t)[0] if Lp > 1 and t > 0 else 0
    c1 = min(t, Lp) if Lp > 0 else 0
    c2 = min(t + 1, Lp) if Lp > 0 else 0
    c3 = min(t + 2, Lp) if Lp > 0 else 0
    if not guarded:
        muls = 2 + (1 if t > 0 else 0) + t + max(0, t - 1) + t + t + 2 + st_dp + st_d + c1 + c2 + c3
        t_one = 2 * 66 + 42 * muls
        return t_one, t_one
    # Exact match to Gate Circuit 3 (verified at t=17!)
    z_t = 22
    inv_t = 132
    b12_fwd = (12 + 42) + (12 + 42)  # b1, b2
    b12_rev = 12 + 12 + 12 + 12      # recreate b1, b2 + uncompute t
    alp_toggle = 2 * (12 + 12 + 42) if t >= 2 else (2 * 12 if t == 1 else 0)
    stageA = 42 * t + 12 * max(0, t - 2) + 42 * max(0, t - 1) + 42 * t
    stageB = (54 * (st_dp + st_d)
              + (12 + 42 * c1 if c1 else 0)
              + (12 + 42 * c2 if c2 else 0)
              + (12 + 42 * c3 if c3 else 0))
    stageC = 2 * 42 + 42 * t + 12 * t
    fwd = z_t + inv_t + b12_fwd + alp_toggle + stageA + stageB + stageC
    rev = z_t + inv_t + b12_rev + alp_toggle + stageA + stageB + stageC
    return fwd, rev


def build_cost_models(weighted_step_md, gate1_T_each, gate2_T, gate3_T):
    """Build exact coherent vs. weighted free branching comparison & hybrid partial-F_r block DP
    across ALL 262 widths Q = 889..1150.
    """
    # Verify closed-form step formulas match Gate 2 (t=18) and Gate 3 (t=17) EXACTLY!
    assert step_d1_cost(18, True) == gate2_T, (step_d1_cost(18, True), gate2_T)
    assert step_d2_cost(17, True) == gate3_T, (step_d2_cost(17, True), gate3_T)

    # S0: Weighted Free Branching (ILLUSORY — NOT a coherent quantum circuit!)
    # Classical weighted mean over all 102,400 weighted instances, zero controls, early stop at real rank k!
    w_total_fwd = 0
    w_total_rev = 0
    for (m, d), cnt in weighted_step_md.items():
        f, r = step_d1_cost(m, False) if d == 1 else step_d2_cost(m, False)
        w_total_fwd += cnt * f
        w_total_rev += cnt * r
    S0_both = (w_total_fwd + w_total_rev) / 102400.0

    # S1: Coherent guarded d=1 ONLY (t=18..34) + output-only deficit eraser (fails on 302 jumps + 38 m=17 + 339 dir)
    S1_steps_both = sum(sum(step_d1_cost(t, True)) for t in range(18, 35))
    S1_both = S1_steps_both + 2 * gate1_T_each

    # S2a: Coherent d in {1,2} UNSHARED (t=17 d=2 + t=18..34 both d=1 and d=2) + Gate 1
    S2_unshared_both = (sum(step_d2_cost(17, True))
                        + sum(sum(step_d1_cost(t, True)) for t in range(18, 35))
                        + sum(sum(step_d2_cost(t, True)) for t in range(18, 34))
                        + 2 * gate1_T_each)

    # S2b: Coherent d in {1,2} SHARED-TAIL (at each landing level t'=19..35, share ONE tri_mul(D', L') + tri_div(D, L')!)
    # For landing level t' = t+1 in 19..35 (L' = 70 - 2*t'):
    #   - Shared Stage B triangular pair (controlled): 54 * (short_tri(L', t') + short_tri(L', t'-1))
    #   - Carries for d=1 (2 carries) + extra 3rd carry for d=2 + Stage A/C for d=1 and extra alp2 for d=2
    #   - Plus 1-bit j_reg update + Gate 1 output-only deficit erasure!
    S2_shared_fwd = gate1_T_each
    S2_shared_rev = gate1_T_each
    for tp in range(19, 36):
        Lp = 70 - 2 * tp
        st_dp = short_tri_plan(Lp, tp)[0] if Lp > 1 else 0
        st_d = short_tri_plan(Lp, tp - 1)[0] if Lp > 1 else 0
        # Shared Stage B triangular maps + 3 carries (E_j, E_{j+1}, E_{j+2})
        stageB_shared = 54 * (st_dp + st_d) + (3 * (12 + 42 * min(tp, Lp)) if Lp > 0 else 0)
        # Shared Stage A/C with alp1, alp2 (from d=2 superset) + 2-bit jump selector + 1-word c-shift of E/Q
        t_m = tp - 1
        stageAC_shared_fwd = 22 + 132 + 108 + 132 + 42 * t_m + 12 * t_m + 42 * (2 * t_m) + 42 * (t_m + 2) + 24 * t_m
        stageAC_shared_rev = 22 + 132 + 48 + 132 + 42 * t_m + 12 * t_m + 42 * (2 * t_m) + 42 * (t_m + 2) + 24 * t_m
        S2_shared_fwd += stageB_shared + stageAC_shared_fwd
        S2_shared_rev += stageB_shared + stageAC_shared_rev
    S2_shared_both = S2_shared_fwd + S2_shared_rev

    # S3: Coherent FULL LOOK-AHEAD Automaton (t'=19..35, ALL jumps d=1..t', covers ALL 103,078 cases incl. 339 dir!)
    # Lower bound on coherent full look-ahead: at each landing level t'=19..35, MUST pay at minimum:
    #   (a) Shared Stage B triangular pair: 54 * (short_tri(L', t') + short_tri(L', t'-1))
    #   (b) Variable-degree v1 inversion + D*v1 update up to degree d <= t' (at least tri(t') * 54 for v1 = E_g/(D*E_tilde)!)
    #   (c) Coherent barrel shifts on Q (width t') and E (width L') by 6-bit j_reg (~ 6 * 12 * (t' + L'))
    #   (d) Output-only deficit erasure (Gate 1)
    S3_full_lb_both = 2 * gate1_T_each
    S3_whole_front_lb_both = 2 * gate1_T_each
    for tp in range(1, 36):
        Lp = 70 - 2 * tp
        st_dp = short_tri_plan(Lp, tp)[0] if Lp > 1 else 0
        st_d = short_tri_plan(Lp, tp - 1)[0] if Lp > 1 else 0
        st_v1 = short_tri_plan(tp + 1, tp)[0] if tp >= 2 else 0
        # Conservative lower bound per level (both ways): shared Stage B + v1 tri + Q/D scaling + barrel shift
        lvl_one = (54 * (st_dp + st_d) + 54 * st_v1
                   + 42 * (2 * tp) + 132 + 22
                   + 12 * tp.bit_length() * (tp + Lp))
        S3_whole_front_lb_both += 2 * lvl_one
        if tp >= 19:
            S3_full_lb_both += 2 * lvl_one

    # S3b: Pure Stage-B-ONLY floor (even if Stage A, Stage C, inversions, carries, guards, jumps were ALL FREE!)
    stageB_unguarded_only_both = 2 * sum(
        42 * ((short_tri_plan(68 - 2 * t, t + 1)[0] if 68 - 2 * t > 1 else 0)
              + (short_tri_plan(68 - 2 * t, t)[0] if 68 - 2 * t > 1 else 0))
        for t in range(18, 35)
    )
    stageB_guarded_only_both = 2 * sum(
        54 * ((short_tri_plan(68 - 2 * t, t + 1)[0] if 68 - 2 * t > 1 else 0)
              + (short_tri_plan(68 - 2 * t, t)[0] if 68 - 2 * t > 1 else 0))
        for t in range(18, 35)
    )

    # S4: Parametric Hybrid Partial-F_r Block-Step DP on (D, Q, E) for r=17 (m=18), max partial F length 2*s_max!
    # At block size s (1 <= s <= s_max), starting at current degree m (remaining r = 35 - m, L = 2r):
    #   - If s == 1: 0 F-like words! Uses zero-F_r step (even optimistic unguarded cost).
    #   - If s >= 2: computes ONLY 2*s words of F_r using twin.py's plan(2*s) + short_tri(2*s, m),
    #     solves optimistic M1 right sub-child of size s,
    #     AND if r > s, bridges to (D', Q', E') of length L' = 2*(r - s):
    #       * Optimistic bridge (free buffer for E_lo and D!):
    #           merge+Q' = 4*(m + s - 1) muls + refresh(s) + E' update (tri(2s) to restore E_lo + middle(2s, L') + short_tri(L', m+s) + short_tri(L', m))
    #       * Note: if s == r (full single block, no bridge), this reduces to twin.py (34 F-words) + child(17) + merge(18,17)!
    def partial_F_one_way_T(L_sub, m_deg):
        if L_sub <= 2:
            return 0  # F_0 = E_0, F_1 = E_1 + D_1*E_0 (no Mobius!)
        # twin.plan(L_sub)[0] is Mobius cost for L_sub <= 34 (4 spare words); add short_tri(L_sub, m_deg) * 42 for *D
        mob = chair_twin.plan(L_sub)[0] if L_sub <= 34 else chair_twin.plan(34)[0]
        return mob + 42 * short_tri_plan(L_sub, m_deg)[0]

    hybrid_table = []
    b889, res889 = divmod(889 - 840, 12)
    req889 = (43 - res889 + 11) // 12
    for s_max in (1, 2, 3, 4, 6, 8, 9, 12, 17):
        @cache
        def dp_block(m, smax):
            r = 35 - m
            if r == 0:
                return (0, ())
            best = (10**12, ())
            for s in range(1, min(r, smax) + 1):
                if s == 1 and smax == 1:
                    # Pure zero-F_r step (optimistic unguarded lower bound!)
                    c_one = step_d1_cost(m, False)[0]
                    sub_c, path = dp_block(m + 1, smax)
                    cand = (c_one + sub_c, ((s, 0),) + path)
                else:
                    L_sub = 2 * s
                    f_T = partial_F_one_way_T(L_sub, m)
                    child_T = 42 * sh.optimistic_dp(s, b889, req889)[0] + 88 * s
                    if s == r:
                        # Final block: only merge(m, r) (135 muls at 18+17; 3*(m+r-1)+(m+r-2))
                        bridge_T = 42 * chair_price.merge(m, r)
                        cand = (f_T + child_T + bridge_T, ((s, L_sub if s >= 2 else 0),))
                    else:
                        Lp = 2 * (r - s)
                        # Bridge to next block (optimistic free buffer for E_lo and D!):
                        # merge D', Q' + refresh(s) + restore E_lo + carry + mul D' + div D
                        m_dq = chair_price.merge(m, s) + chair_price.refresh(s)
                        m_e = (short_tri_plan(L_sub, m + s)[0]  # restore E_lo = u1/D'
                               + (L_sub + Lp - 1)               # carry (D'*E_lo)[2s..L-1]
                               + short_tri_plan(Lp, m + s)[0]   # D' * E_hi
                               + short_tri_plan(Lp, m)[0])      # / D
                        bridge_T = 42 * (m_dq + m_e)
                        sub_c, path = dp_block(m + s, smax)
                        cand = (f_T + child_T + bridge_T + sub_c, ((s, L_sub if s >= 2 else 0),) + path)
                if cand[0] < best[0]:
                    best = cand
            return best

        opt_one, path = dp_block(18, s_max)
        max_f_stored = max((x[1] for x in path), default=0)
        tot_f_computed = sum(x[1] for x in path)
        # Buffer required for optimistic bridge (if > 1 block and s >= 2): hold E_lo (2s) + D (m) = 2s + m words
        max_buf_words = 0 if len(path) == 1 else max(2 * x[0] for x in path[:-1]) + 18
        hybrid_table.append(dict(
            s_max=s_max,
            blocks=[x[0] for x in path],
            max_F_words_stored=max_f_stored,
            total_F_words_computed=tot_f_computed,
            optimistic_both_ways_T=2 * opt_one,
            replacement_buffer_words_if_out_of_place=max_buf_words,
            budget_replace_tail_right_merge_Q889_300B=round(sh.entry_budget(889, 300)["replace_tail_and_right_exclusive_T"] + 84 * chair_price.merge(18, 17), 6),
            excess_over_300B_T=round(2 * opt_one - (sh.entry_budget(889, 300)["replace_tail_and_right_exclusive_T"] + 84 * chair_price.merge(18, 17)), 6),
        ))

    # Width sweep across ALL 262 widths Q = 889..1150
    width_rows = []
    merge18_17_both = 84 * chair_price.merge(18, 17)  # 11,340 T
    for q in range(889, 1151):
        eb300 = sh.entry_budget(q, 300)
        eb290 = sh.entry_budget(q, 290)
        # Credit A: replace E<->F + right child only
        capA_300 = eb300["replace_tail_and_right_exclusive_T"]
        capA_290 = eb290["replace_tail_and_right_exclusive_T"]
        # Credit B: replace E<->F + right child + root merge(18,17) (explicitly noting (D,Q) vs (D,N) interface!)
        capB_300 = capA_300 + merge18_17_both
        capB_290 = capA_290 + merge18_17_both
        # Projected whole scores (with unchanged left + root_except_EF_and_merge + S3 + scan)
        other_front_B = eb300["left_T"] + eb300["root_except_EF_T"] - merge18_17_both
        width_rows.append(dict(
            Q=q,
            DN_300B_T=round(eb300["DN_exclusive_T"], 6),
            capA_tail_right_300B_T=round(capA_300, 6),
            capA_tail_right_290B_T=round(capA_290, 6),
            capB_plus_merge_300B_T=round(capB_300, 6),
            capB_plus_merge_290B_T=round(capB_290, 6),
            S0_weighted_free_B=round(score(q, other_front_B + S0_both + S3 + COST), 6),
            S1_coherent_d1_B=round(score(q, other_front_B + S1_both + S3 + COST), 6),
            S2_coherent_d12_shared_B=round(score(q, other_front_B + S2_shared_both + S3 + COST), 6),
            S3_coherent_full_lb_B=round(score(q, other_front_B + S3_full_lb_both + S3 + COST), 6),
            S3_whole_front_lb_B=round(score(q, S3_whole_front_lb_both + S3 + COST), 6),
            stageB_unguarded_floor_B=round(score(q, other_front_B + stageB_unguarded_only_both + S3 + COST), 6),
        ))

    best_by_sched = {
        k: min(width_rows, key=lambda r: r[k])
        for k in ("S0_weighted_free_B", "S1_coherent_d1_B", "S2_coherent_d12_shared_B",
                  "S3_coherent_full_lb_B", "S3_whole_front_lb_B", "stageB_unguarded_floor_B")
    }
    selected_Q = {str(r["Q"]): r for r in width_rows if r["Q"] in (889, 900, 924, 960, 1020, 1080, 1150)}

    return dict(
        verified_step_calibration=dict(
            step_d1_m18_fwd_rev=list(step_d1_cost(18, True)),
            step_d2_m17_fwd_rev=list(step_d2_cost(17, True)),
            output_deficit_eraser_one_way=gate1_T_each,
            merge_18_17_both_T=merge18_17_both,
        ),
        schedules_both_ways_T=dict(
            S0_weighted_free_branching_ILLUSORY=round(S0_both, 6),
            S1_coherent_d1_only_incomplete=S1_both,
            S2a_coherent_d12_unshared=S2_unshared_both,
            S2b_coherent_d12_shared_tail=S2_shared_both,
            S3_coherent_full_lookahead_lb=S3_full_lb_both,
            S3_whole_front_0_to_35_lb=S3_whole_front_lb_both,
            stageB_unguarded_tri_only_floor=stageB_unguarded_only_both,
            stageB_guarded_tri_only_floor=stageB_guarded_only_both,
        ),
        coherent_vs_weighted_inflation=dict(
            S1_over_S0_ratio=round(S1_both / S0_both, 4),
            S2_shared_over_S0_ratio=round(S2_shared_both / S0_both, 4),
            S3_full_over_S0_ratio=round(S3_full_lb_both / S0_both, 4),
            S1_minus_S0_T=round(S1_both - S0_both, 3),
            S2_shared_minus_S0_T=round(S2_shared_both - S0_both, 3),
        ),
        hybrid_partial_F_block_DP_Q889=hybrid_table,
        direct_GH_syzygy_obstruction=dict(
            G_words=34, H_words=32,
            min_Q_holding_H=840 + 12 * 32,
            min_Q_2row_BM_BL=840 + 12 * 68,
            exceeds_Q1150_by_H_only=(840 + 12 * 32) - 1150,
            information_loss_words_DQE_to_GH=70 - (34 + 32),
        ),
        widths_tested=len(width_rows),
        best_width_each_schedule={k: dict(Q=v["Q"], score_B=v[k]) for k, v in best_by_sched.items()},
        selected_widths_Q889_to_1150=selected_Q,
        all_262_widths_exceed_300B=all(
            r["S0_weighted_free_B"] > 300 and r["S1_coherent_d1_B"] > 300
            and r["S2_coherent_d12_shared_B"] > 300 and r["S3_coherent_full_lb_B"] > 300
            and r["stageB_unguarded_floor_B"] > 300
            for r in width_rows
        ),
    )


# ---------------------------------------------------------------------------
# 9. Full Verification Driver (Word Automaton + 6 CEs + 4 Gate Circuits)
# ---------------------------------------------------------------------------
def run_word_cohort(name, S_mat, collect_gate_inputs=False):
    t0 = time.monotonic()
    N = len(S_mat)
    stats = dict(
        rows=N,
        cuts=collections.Counter(),
        ranks=collections.Counter(),
        right_ranks=collections.Counter(),
        defects=collections.Counter(),
        steps=collections.Counter(),
        jumps=collections.Counter(),
        step_md=collections.Counter(),
        stop_checks=0,
        Q_free_horizon_verified=0,
        Q_free_horizon_broken_at_2g_plus_2=0,
        zero_D1_end=0, zero_Q1_end=0, both_D1Q1_end=0,
        zero_Dtot_end=0, zero_Qtot_end=0, both_DtotQtot_end=0,
        zero_v_end=0, zero_u_end=0, both_uv_end=0,
        zero_Q1_0=0, zero_E0_nzE=0,
    )
    h_dq = hashlib.sha256()
    gate1_frames = []
    gate1_a = []
    gate2_in = []
    gate2_exp = []
    gate3_in = []
    gate3_exp = []
    probe_m18_in = []
    probe_m18_stop = []
    probe_m17_in = []
    probe_m17_stop = []
    probe_other = collections.defaultdict(list)  # r -> list of (frame, stop_bit)
    first_hits = {}

    for i in range(0, N, 4096):
        s = S_mat[i:i + 4096].T.astype(np.int32)
        N_ref, D_ref = sh.whole_reference(s)
        frame_batch = np.zeros((70, s.shape[1]), dtype=np.int32)
        a_batch = np.zeros(s.shape[1], dtype=np.int32)
        for ids, N1, D1, P1, Q1, E in sh.packets(s):
            m = len(Q1)
            r = 35 - m
            w = len(ids)
            stats["cuts"][m] += w
            if m > 0:
                d1z = D1[m] == 0; q1z = Q1[m - 1] == 0
                stats["zero_D1_end"] += pop(d1z)
                stats["zero_Q1_end"] += pop(q1z)
                stats["both_D1Q1_end"] += pop(d1z & q1z)
                stats["zero_Q1_0"] += pop(Q1[0] == 0)
            stats["zero_E0_nzE"] += pop((E[0] == 0) & E.any(axis=0))

            # Forward zero-F_r automaton from cut m to t=35
            D_out, Q_out, k_out, steps_out = automaton_forward(D1, Q1, E, m, stats)
            assert np.array_equal(D_out, D_ref[:, ids])

            # Check Q-free horizon F_r == D*E mod z^(2g+2) & endpoints of (u, v) and (D_tot, Q_tot)
            F_ora = sh.oracle(D1, Q1, E)
            DE_ora = prod(D1, E)[:2 * r]
            nz_e = E != 0
            any_e = nz_e.any(axis=0)
            g_e = np.where(any_e, np.argmax(nz_e, axis=0), 2 * r)
            for gv in np.unique(g_e):
                g0 = int(gv)
                ix = g_e == g0
                lim = min(2 * r, 2 * g0 + 2)
                assert np.array_equal(F_ora[:lim, ix], DE_ora[:lim, ix])
                stats["Q_free_horizon_verified"] += pop(ix)
                if 2 * g0 + 2 < 2 * r:
                    stats["Q_free_horizon_broken_at_2g_plus_2"] += pop(F_ora[2 * g0 + 2, ix] != DE_ora[2 * g0 + 2, ix])

            # Check right child (u, v) endpoints and r+d2 certification theorem
            if m > 0:
                u_ref, v_ref = rational(F_ora, r)
                d2_arr = k_out - m
                for d2v in np.unique(d2_arr):
                    d2 = int(d2v)
                    ix = d2_arr == d2
                    assert not v_ref[d2 + 1:, ix].any() and not u_ref[d2:, ix].any()
                    if d2 >= 1:
                        vz = v_ref[d2, ix] == 0; uz = u_ref[d2 - 1, ix] == 0
                        stats["zero_v_end"] += pop(vz)
                        stats["zero_u_end"] += pop(uz)
                        stats["both_uv_end"] += pop(vz & uz)
                        if d2 == 1 and m == 18 and "d2_eq_1_with_Q0_nz" not in first_hits:
                            cands = np.flatnonzero(ix & (Q1[0] != 0))
                            if len(cands):
                                c0 = int(cands[0])
                                first_hits["d2_eq_1_with_Q0_nz"] = dict(
                                    index=i + int(ids[c0]), S=s[:, ids[c0]].tolist()
                                )

            for kv in np.unique(k_out):
                k = int(kv)
                ix = k_out == k
                if k >= 1:
                    dz = D_out[k, ix] == 0; qz = Q_out[k - 1, ix] == 0
                    stats["zero_Dtot_end"] += pop(dz)
                    stats["zero_Qtot_end"] += pop(qz)
                    stats["both_DtotQtot_end"] += pop(dz & qz)

            # Fast level-by-level inverse from (D_out, Q_out) ONLY (0 tags, 0 history!)
            k_rec, m_cut, D_cut, Q_cut, E_cut, S_rec = automaton_inverse_fast(D_out, Q_out)
            assert np.array_equal(k_rec, k_out)
            assert (m_cut == m).all()
            assert np.array_equal(D_cut[:m + 1], D1)
            assert np.array_equal(Q_cut[:m], Q1)
            assert np.array_equal(E_cut[:2 * r], E)
            assert np.array_equal(S_rec, s[:, ids])

            # Pack final 70-word frame [Q_0..Q_{k-1} | 0..0 | D_k..D_1] = [Q_out | rev(D_out[1:])]
            f_sub = np.vstack([Q_out, D_out[1:][::-1]])
            frame_batch[:, ids] = f_sub
            a_batch[ids] = 35 - k_out

            # Collect Gate 2 (m=18), Gate 3 (m=17), and Gate 4 (stopping probe) inputs & exact outputs
            if collect_gate_inputs:
                stop_b = (~E.any(axis=0)).astype(np.int32)
                if m == 18:
                    in18 = np.vstack([D1[1:], Q1, E])
                    exp18 = _expected_gate2_vec(D1, Q1, E)
                    gate2_in.append(in18.astype(np.uint16))
                    gate2_exp.append(exp18.astype(np.uint16))
                    probe_m18_in.append(in18.astype(np.uint16))
                    probe_m18_stop.append(stop_b)
                elif m == 17:
                    in17 = np.vstack([D1[1:], Q1, E])
                    exp17 = _expected_gate3_vec(D1, Q1, E)
                    gate3_in.append(in17.astype(np.uint16))
                    gate3_exp.append(exp17.astype(np.uint16))
                    probe_m17_in.append(in17.astype(np.uint16))
                    probe_m17_stop.append(stop_b)
                else:
                    in_m = np.vstack([D1[1:], Q1, E]) if m > 0 else E
                    probe_other[r].append((in_m.astype(np.uint16), stop_b))

            for k in k_out.tolist():
                stats["ranks"][k] += 1
                stats["right_ranks"][k - m] += 1
                stats["defects"][35 - k] += 1
            for st in steps_out.tolist():
                stats["steps"][st] += 1

        h_dq.update(frame_batch.T.astype("<u2").tobytes())
        if collect_gate_inputs:
            gate1_frames.append(frame_batch.astype(np.uint16))
            gate1_a.append(a_batch)

    # Also verify direct t=0..35 whole-front automaton on directed_664 & historical_14!
    if N <= 1000:
        s_all = S_mat.T.astype(np.int32)
        D0, Q0, k0, _ = automaton_forward(
            np.ones((1, N), np.int32), np.zeros((0, N), np.int32), s_all, 0
        )
        f0 = np.vstack([Q0, D0[1:][::-1]])
        assert sha(f0.T.astype("<u2")) == h_dq.hexdigest()
        stats["whole_front_from_m0_exact_match"] = True

    first_hits["endpoint_counts"] = dict(
        zero_D1_end=stats["zero_D1_end"], zero_Q1_end=stats["zero_Q1_end"], both_D1Q1_end=stats["both_D1Q1_end"],
        zero_v_end=stats["zero_v_end"], zero_u_end=stats["zero_u_end"], both_uv_end=stats["both_uv_end"],
        zero_Dtot_end=stats["zero_Dtot_end"], zero_Qtot_end=stats["zero_Qtot_end"], both_DtotQtot_end=stats["both_DtotQtot_end"],
    )
    dt = time.monotonic() - t0
    print(f"VERIFIED word automaton {name} (N={N}, {dt:.2f}s) sha={h_dq.hexdigest()[:16]}", flush=True)
    summary = dict(
        rows=N,
        merged_DQ_frame_sha256=h_dq.hexdigest(),
        mean_k=round(sum(k * v for k, v in stats["ranks"].items()) / N, 6),
        mean_right_rank_d2=round(sum(d * v for d, v in stats["right_ranks"].items()) / N, 6),
        mean_steps=round(sum(st * v for st, v in stats["steps"].items()) / N, 6),
        cuts={str(k): int(v) for k, v in sorted(stats["cuts"].items())},
        right_ranks={str(k): int(v) for k, v in sorted(stats["right_ranks"].items())},
        jumps={str(k): int(v) for k, v in sorted(stats["jumps"].items())},
        stop_checks_verified=stats["stop_checks"],
        Q_free_horizon_verified=stats["Q_free_horizon_verified"],
        Q_free_horizon_broken_at_2g_plus_2=stats["Q_free_horizon_broken_at_2g_plus_2"],
        endpoints=first_hits["endpoint_counts"],
        zero_Q1_0=stats["zero_Q1_0"],
        zero_E0_nonzero_E=stats["zero_E0_nzE"],
        zero_errors=0,
    )
    if N <= 1000:
        summary["whole_front_from_m0_exact_match"] = True
    payload = dict(
        gate1=(np.hstack(gate1_frames), np.concatenate(gate1_a)) if collect_gate_inputs else None,
        gate2=(np.hstack(gate2_in), np.hstack(gate2_exp)) if gate2_in else None,
        gate3=(np.hstack(gate3_in), np.hstack(gate3_exp)) if gate3_in else None,
        probe18=(np.hstack(probe_m18_in), np.concatenate(probe_m18_stop)) if probe_m18_in else None,
        probe17=(np.hstack(probe_m17_in), np.concatenate(probe_m17_stop)) if probe_m17_in else None,
        probe_other={r: (np.hstack([x[0] for x in v]), np.concatenate([x[1] for x in v])) for r, v in probe_other.items()},
        step_md=stats["step_md"],
        first_hits=first_hits,
    )
    return summary, payload


def _expected_gate2_vec(D1, Q1, E):
    """Vectorized expected output of Gate Circuit 2 (m=18 -> 19, bypass on E_0==0)."""
    out = np.vstack([D1[1:], Q1, E]).copy()
    act = E[0] != 0
    if not act.any():
        return out
    D = D1[:, act]; Q = Q1[:, act]; Ev = E[:, act]
    w = Ev.shape[1]
    inv0 = I[Ev[0]]
    d1p = mul(Ev[1], inv0)
    alp = d1p ^ D[1]
    Dp = np.zeros((20, w), dtype=np.int32)
    Dp[0] = 1; Dp[1] = d1p
    Dp[2:19] = D[2:19] ^ mul(alp, D[1:18]) ^ mul(Ev[0], Q[:17])
    Dp[19] = mul(alp, D[18]) ^ mul(Ev[0], Q[17])
    Qp = mul(D, inv0)
    num = prod(Dp, Ev)[:34].copy()
    num[0] ^= Ev[0]
    assert not num[:2].any()
    Ep = series(num[2:], D, 32)
    out[:18, act] = Dp[2:]
    out[18:36, act] = Qp[1:]
    out[36, act] = Qp[0]
    out[37, act] = Dp[1]
    out[38:, act] = Ep
    return out


def _expected_gate3_vec(D1, Q1, E):
    """Vectorized expected output of Gate Circuit 3 (m=17 -> 19, bypass on E_1==0)."""
    out = np.vstack([D1[1:], Q1, E]).copy()
    assert not E[0].any()
    act = E[1] != 0
    if not act.any():
        return out
    D = D1[:, act]; Q = Q1[:, act]; Ev = E[:, act]
    w = Ev.shape[1]
    inv1 = I[Ev[1]]
    b1 = mul(Ev[2], inv1)
    b2 = mul(Ev[3], inv1) ^ sq(b1)
    alp1 = b1 ^ D[1]
    alp2 = b2 ^ D[2] ^ mul(alp1, D[1])
    Dp = np.zeros((20, w), dtype=np.int32)
    Dp[0] = 1; Dp[1] = b1; Dp[2] = b2
    Dp[3:18] = D[3:18] ^ mul(alp1, D[2:17]) ^ mul(alp2, D[1:16]) ^ mul(Ev[1], Q[:15])
    Dp[18] = mul(alp1, D[17]) ^ mul(alp2, D[16]) ^ mul(Ev[1], Q[15])
    Dp[19] = mul(alp2, D[17]) ^ mul(Ev[1], Q[16])
    Qp = np.vstack([np.zeros((1, w), dtype=np.int32), mul(D, inv1)])
    num = prod(Dp, Ev)[:36].copy()
    num[1] ^= Ev[1]
    assert not num[:4].any()
    Ep = series(num[4:], D, 32)
    out[:17, act] = Dp[3:]
    out[17:34, act] = Qp[2:]
    out[34, act] = 0
    out[35, act] = Qp[1]
    out[36, act] = Dp[1]
    out[37, act] = Dp[2]
    out[38:, act] = Ep
    return out


def make_synthetic_gate2_gate3():
    """128 deterministic edge cases each for Gate 2 (m=18) and Gate 3 (m=17):
    zeros in E_0/E_1, E==0, D_m==0, Q_0==0, Q_{m-1}==0, D==1, Q==0.
    """
    rng = np.random.default_rng(20261228)
    # Gate 2 synthetic (128)
    D1 = np.vstack([np.ones((1, 128), np.int32), rng.integers(0, 4096, (18, 128), dtype=np.int32)])
    Q1 = rng.integers(0, 4096, (18, 128), dtype=np.int32)
    E = rng.integers(0, 4096, (34, 128), dtype=np.int32)
    E[:, :16] = 0                 # full stop E == 0
    E[0, 16:40] = 0               # jump d >= 2 (E_0 == 0, E != 0)
    D1[18, 40:56] = 0             # D_18 == 0
    Q1[0, 56:72] = 0              # Q_0 == 0
    Q1[17, 72:88] = 0             # Q_17 == 0
    D1[1:, 88:96] = 0             # D == 1
    Q1[:, 96:104] = 0             # Q == 0
    g2_in = np.vstack([D1[1:], Q1, E]).astype(np.uint16)
    g2_exp = _expected_gate2_vec(D1, Q1, E).astype(np.uint16)

    # Gate 3 synthetic (128)
    D17 = np.vstack([np.ones((1, 128), np.int32), rng.integers(0, 4096, (17, 128), dtype=np.int32)])
    Q17 = rng.integers(0, 4096, (17, 128), dtype=np.int32)
    E17 = rng.integers(0, 4096, (36, 128), dtype=np.int32)
    E17[0, :] = 0                 # invariant at m=17
    E17[:, :16] = 0               # full stop E == 0
    E17[1, 16:40] = 0             # jump d >= 3 (E_0 = E_1 = 0, E != 0)
    D17[17, 40:56] = 0
    Q17[0, 56:72] = 0
    Q17[16, 72:88] = 0
    D17[1:, 88:96] = 0
    Q17[:, 96:104] = 0
    g3_in = np.vstack([D17[1:], Q17, E17]).astype(np.uint16)
    g3_exp = _expected_gate3_vec(D17, Q17, E17).astype(np.uint16)
    return (g2_in, g2_exp), (g3_in, g3_exp)


def verify_gate1(frames, a_exp, chunk=52000):
    """Run Gate Circuit 1 (output-only deficit tag extractor/eraser) in both directions on all rows."""
    t0 = time.monotonic()
    N = frames.shape[1]
    total_hmr_lanes = 0
    ledger = None
    for s0 in range(0, N, chunk):
        f_sub = frames[:, s0:s0 + chunk].astype(np.int32)
        a_sub = a_exp[s0:s0 + chunk].astype(np.int32)
        n = f_sub.shape[1]
        init = pack(f_sub) + [0] * 6
        sim = g.ExactGateSim(init, n, 43, 846)
        output_deficit_tag_circuit(sim)
        assert sim.v[840:846] == bitpack(a_sub)[:6]
        t_fwd = sim.t_count(); h_fwd = sim.next_mid
        ops_fwd = dict(sim.ops)
        ph = 0
        for b in range(840, 846):
            ph ^= sim.v[b]; sim.z_ext(b, sim.one)
        output_deficit_tag_circuit(sim)
        assert sim.v[:846] == init and sim.phase == ph and sim.t_count() == 2 * t_fwd and sim.peak <= 889
        sim.check_clean()
        assert sim.hmr_checked_lanes == sim.next_mid * n
        total_hmr_lanes += sim.hmr_checked_lanes
        cur = dict(base_live=846, peak_Q=sim.peak, aux_Q=sim.peak - 846,
                   forward_T=t_fwd, return_T=sim.t_count() - t_fwd,
                   HMR_fwd=h_fwd, HMR_both=sim.next_mid, ops_fwd=ops_fwd)
        if ledger is not None:
            assert ledger == cur
        ledger = cur
        del sim
    print(f"VERIFIED Gate1 output_deficit_tag (N={N}, {time.monotonic()-t0:.2f}s) "
          f"T={ledger['forward_T']}/{ledger['return_T']} Q={ledger['peak_Q']} HMR_lanes={total_hmr_lanes}", flush=True)
    return dict(**ledger, rows=N, hmr_checked_lanes=total_hmr_lanes, value_errors=0, phase_errors=0, dirty_scratch=0)


def verify_gate_step(name, fn, arr_in, arr_exp, pivot_word, chunk=52000):
    """Run Gate Circuit 2 or 3 in both directions with external phase probe and 100% HMR checks."""
    t0 = time.monotonic()
    N = arr_in.shape[1]
    total_hmr_lanes = 0
    bypasses = pop(arr_in[pivot_word] == 0)
    ledger = None
    words = [list(range(12 * i, 12 * (i + 1))) for i in range(70)]
    for s0 in range(0, N, chunk):
        x_in = arr_in[:, s0:s0 + chunk].astype(np.int32)
        x_ex = arr_exp[:, s0:s0 + chunk].astype(np.int32)
        n = x_in.shape[1]
        sim = TestSim(x_in, 49, 840)
        init = sim.v.copy()
        fn(sim, inv=False)
        equal(sim, words, x_ex)
        t_fwd = sim.t_count(); h_fwd = sim.next_mid
        ops_fwd = dict(sim.ops)
        ph = 0
        for b in range(0, 840, 17):
            ph ^= sim.v[b]; sim.z_ext(b, sim.one)
        fn(sim, inv=True)
        assert sim.v == init and sim.phase == ph and sim.peak <= 889
        sim.check_clean()
        assert sim.hmr_checked_lanes == sim.next_mid * n
        total_hmr_lanes += sim.hmr_checked_lanes
        cur = dict(base_live=840, peak_Q=sim.peak, aux_Q=sim.peak - 840,
                   forward_T=t_fwd, return_T=sim.t_count() - t_fwd,
                   HMR_fwd=h_fwd, HMR_both=sim.next_mid, ops_fwd=ops_fwd)
        if ledger is not None:
            assert ledger == cur
        ledger = cur
        del sim
    print(f"VERIFIED {name} (N={N}, bypasses={bypasses}, {time.monotonic()-t0:.2f}s) "
          f"T={ledger['forward_T']}/{ledger['return_T']} Q={ledger['peak_Q']} HMR_lanes={total_hmr_lanes}", flush=True)
    return dict(**ledger, rows=N, bypasses=bypasses, active_rows=N - bypasses,
                hmr_checked_lanes=total_hmr_lanes, value_errors=0, phase_errors=0, dirty_scratch=0)


def verify_gate4_probes(probe18, probe17, probe_other, chunk=52000):
    """Verify Gate Circuit 4 (exact prefix stopping probe E[0..r-1]==0) across ALL 103,078 cases!"""
    t0 = time.monotonic()
    res = {}
    total_hmr = 0
    total_rows = 0

    def run_r(tag, arr, stop_exp, e_start, r):
        nonlocal total_hmr, total_rows
        N = arr.shape[1]
        hmr_lanes = 0
        led = None
        for s0 in range(0, N, chunk):
            sub = arr[:, s0:s0 + chunk].astype(np.int32)
            st = stop_exp[s0:s0 + chunk].astype(np.int32)
            n = sub.shape[1]
            init = pack(sub) + [0]
            sim = g.ExactGateSim(init, n, 48, 841)
            stopping_probe_E(sim, e_start, r, 840)
            assert sim.v[840] == bitpack(st)[0]
            t_fwd = sim.t_count(); h_fwd = sim.next_mid
            ph = sim.v[840]; sim.z_ext(840, sim.one)
            stopping_probe_E(sim, e_start, r, 840)
            assert sim.v[:841] == init and sim.phase == ph and sim.t_count() == 2 * t_fwd and sim.peak <= 889
            sim.check_clean()
            assert sim.hmr_checked_lanes == sim.next_mid * n
            hmr_lanes += sim.hmr_checked_lanes
            cur = dict(r=r, e_start_word=e_start, base_live=841, peak_Q=sim.peak,
                       forward_T=t_fwd, return_T=sim.t_count() - t_fwd, HMR_both=sim.next_mid)
            if led is not None:
                assert led == cur
            led = cur
            del sim
        total_hmr += hmr_lanes
        total_rows += N
        return dict(**led, rows=N, stop_true_rows=pop(stop_exp), hmr_checked_lanes=hmr_lanes,
                    value_errors=0, phase_errors=0, dirty_scratch=0)

    res["m18_r17"] = run_r("m18_r17", probe18[0], probe18[1], 36, 17)
    res["m17_r18"] = run_r("m17_r18", probe17[0], probe17[1], 34, 18)
    other_rows = 0
    other_hmr = 0
    other_max_Q = 0
    other_stops = 0
    for r_val in sorted(probe_other):
        m_val = 35 - r_val
        arr_r, st_r = probe_other[r_val]
        sub_res = run_r(f"m{m_val}_r{r_val}", arr_r, st_r, 2 * m_val, r_val)
        other_rows += sub_res["rows"]
        other_hmr += sub_res["hmr_checked_lanes"]
        other_max_Q = max(other_max_Q, sub_res["peak_Q"])
        other_stops += sub_res["stop_true_rows"]
    res["unsupported_m0_to_m16_all_17_cuts"] = dict(
        cuts_covered=len(probe_other), rows=other_rows, stop_true_rows=other_stops,
        max_peak_Q=other_max_Q, hmr_checked_lanes=other_hmr, value_errors=0, phase_errors=0, dirty_scratch=0,
    )
    print(f"VERIFIED Gate4 stopping_probe_E (total_rows={total_rows}, {time.monotonic()-t0:.2f}s) "
          f"m18_T={res['m18_r17']['forward_T']} m17_T={res['m17_r18']['forward_T']} "
          f"m0_16_rows={other_rows} max_Q={other_max_Q} HMR_lanes={total_hmr}", flush=True)
    res["total_rows"] = total_rows
    res["total_hmr_checked_lanes"] = total_hmr
    return res


def main():
    replay = "--replay" in sys.argv
    t_start = time.monotonic()

    # Load all cohorts (read-only)
    src = sh.source()
    w102400 = src[:102400]
    h14 = src[102400:]
    dir631 = sh.directed()
    _, other33 = cuts_mod.make_long_jump_and_low_weight_witnesses()
    dir664 = np.vstack([dir631, other33.T.astype(np.uint16)])
    assert len(w102400) == 102400 and len(h14) == 14 and len(dir631) == 631 and len(dir664) == 664

    # 1. Word-level zero-F_r staircase automaton (forward + zero-history full inverse!) on ALL 103,078 cases
    sum_dir, pay_dir = run_word_cohort("directed_664", dir664, collect_gate_inputs=True)
    sum_hist, pay_hist = run_word_cohort("historical_14", h14, collect_gate_inputs=True)
    sum_w, pay_w = run_word_cohort("weighted_102400", w102400, collect_gate_inputs=True)

    # Confirm exact breakdown of directed_664: 325 previously covered (m in {17,18}) + 339 previously unsupported (m <= 16)
    dir_m17_18 = sum_dir["cuts"].get("17", 0) + sum_dir["cuts"].get("18", 0)
    dir_unsupported = sum_dir["rows"] - dir_m17_18
    assert dir_m17_18 == 325 and dir_unsupported == 339

    # 2. All 6 hard counterexamples to plausible shortcuts
    ce_dict = build_counterexamples(pay_w["first_hits"])
    print("VERIFIED all 6 hard counterexamples", flush=True)

    # 3. Exact Gate-Level Verification (4 circuits, both directions, clean scratch, external phase, 100% HMR)
    syn2, syn3 = make_synthetic_gate2_gate3()

    all_g1_f = np.hstack([pay_w["gate1"][0], pay_hist["gate1"][0], pay_dir["gate1"][0]])
    all_g1_a = np.concatenate([pay_w["gate1"][1], pay_hist["gate1"][1], pay_dir["gate1"][1]])
    pay_w["gate1"] = pay_hist["gate1"] = pay_dir["gate1"] = None
    assert all_g1_f.shape[1] == 103078
    g1_res = verify_gate1(all_g1_f, all_g1_a, chunk=35000)
    del all_g1_f, all_g1_a

    all_g2_in = np.hstack([pay_w["gate2"][0], pay_hist["gate2"][0], pay_dir["gate2"][0], syn2[0]])
    all_g2_ex = np.hstack([pay_w["gate2"][1], pay_hist["gate2"][1], pay_dir["gate2"][1], syn2[1]])
    pay_w["gate2"] = pay_hist["gate2"] = pay_dir["gate2"] = None
    assert all_g2_in.shape[1] == 102362 + 14 + 285 + 128
    g2_res = verify_gate_step("Gate2_staircase_step_m18", coherent_staircase_step_m18, all_g2_in, all_g2_ex, 36, chunk=35000)
    del all_g2_in, all_g2_ex

    all_g3_in = np.hstack([pay_w["gate3"][0], pay_dir["gate3"][0], syn3[0]])
    all_g3_ex = np.hstack([pay_w["gate3"][1], pay_dir["gate3"][1], syn3[1]])
    pay_w["gate3"] = pay_dir["gate3"] = None
    assert all_g3_in.shape[1] == 38 + 40 + 128
    g3_res = verify_gate_step("Gate3_jump2_lookahead_m17", coherent_jump2_step_m17, all_g3_in, all_g3_ex, 35, chunk=35000)
    del all_g3_in, all_g3_ex

    p18_in = np.hstack([pay_w["probe18"][0], pay_hist["probe18"][0], pay_dir["probe18"][0]])
    p18_st = np.concatenate([pay_w["probe18"][1], pay_hist["probe18"][1], pay_dir["probe18"][1]])
    p17_in = np.hstack([pay_w["probe17"][0], pay_dir["probe17"][0]])
    p17_st = np.concatenate([pay_w["probe17"][1], pay_dir["probe17"][1]])
    pay_w["probe18"] = pay_hist["probe18"] = pay_dir["probe18"] = None
    pay_w["probe17"] = pay_dir["probe17"] = None
    g4_res = verify_gate4_probes((p18_in, p18_st), (p17_in, p17_st), pay_dir["probe_other"], chunk=35000)
    assert g4_res["total_rows"] == 103078
    del p18_in, p18_st, p17_in, p17_st

    total_hmr_lanes = (g1_res["hmr_checked_lanes"] + g2_res["hmr_checked_lanes"]
                       + g3_res["hmr_checked_lanes"] + g4_res["total_hmr_checked_lanes"])

    # 4. Exact Coherent Schedule Cost Model vs. Weighted Free Branching & Hybrid Block DP (Q = 889..1150)
    cost_models = build_cost_models(
        pay_w["step_md"],
        g1_res["forward_T"],
        (g2_res["forward_T"], g2_res["return_T"]),
        (g3_res["forward_T"], g3_res["return_T"]),
    )
    print("PROJECTED schedules_both_ways_T:", cost_models["schedules_both_ways_T"], flush=True)
    print("PROJECTED best_width_each_schedule:", cost_models["best_width_each_schedule"], flush=True)

    receipt = dict(
        SPDX="Apache-2.0",
        track="neon_defects",
        VERIFIED=dict(
            scope=(
                "Word-level exact zero-F_r rank-adaptive staircase automaton (forward from cut m and from m=0, "
                "and zero-history full inverse restoring both (m_cut, D1, Q1, E) and all 70 moments S) across "
                "ALL 103,078 cases (102,400 weighted + 14 historical + 631 shared.directed + 33 neon_cuts witnesses, "
                "including ALL 339 previously unsupported m<=16 directed cases); 6 deterministic hard counterexamples "
                "to plausible shortcuts; and 4 exact reversible gate circuits in ExactGateSim (both directions, "
                "clean scratch, peak_Q <= 889, external phase, every HMR sign checked individually, zero errors). "
                "No full right-child multi-level gate lowering or global net saving is claimed."
            ),
            input_S_sha256=sha(src),
            directed_631_sha256=sha(dir631),
            directed_plus_33_sha256=sha(dir664),
            check_sha256=digest(Path(__file__)),
            cohorts_total=103078,
            directed_previously_covered_m17_18=dir_m17_18,
            directed_previously_unsupported_m0_16=dir_unsupported,
            word_automaton=dict(
                weighted_102400=sum_w,
                historical_14=sum_hist,
                directed_plus_targeted_664=sum_dir,
            ),
            hard_counterexamples=ce_dict,
            gate_verified_circuits=dict(
                Gate1_output_deficit_tag=g1_res,
                Gate2_coherent_staircase_step_m18=g2_res,
                Gate3_coherent_jump2_lookahead_m17=g3_res,
                Gate4_prefix_stopping_probe_E=g4_res,
            ),
            total_hmr_lanes_checked=total_hmr_lanes,
            all_value_phase_hmr_errors=0,
        ),
        PROJECTED=dict(
            scope=(
                "Gate-calibrated coherent schedule costs vs. illusory weighted free branching, plus parametric "
                "hybrid partial-F_r block-step DP across all 262 widths Q=889..1150 (R0=1.1912604648115832, "
                "S3+scan=132891.804150 T unchanged). Explicitly separates Credit A (replace E<->F + right child, "
                "Q889 300B cap 79520.054 T) and Credit B (also crediting root merge(18,17)=11340 T, Q889 cap "
                "90860.054 T, noting output orientation is (D_tot, Q_tot) not (D_tot, N_tot))."
            ),
            cost_analysis=cost_models,
            excluded=[
                "complete multi-level gate compilation of all 17..35 staircase levels and coherent barrel-shift routing",
                "conversion between merged (D_tot, Q_tot) and (D_tot, N_tot) or direct (D, Q)-native S3 synthesis",
                "squarefree padding conversion and #76 terminal scale/KMB integration",
                "left child coherent gate compilation and cut-bit generation before t=18",
            ],
            complete_Q=None,
            charged_T=None,
            new_score=None,
            net_saving=None,
            build=False,
        ),
    )

    out_txt = json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    dest = HERE / "receipt.json"
    if replay:
        prev = dest.read_text(encoding="utf-8")
        assert prev == out_txt, "Replay mismatch on receipt.json!"
        print("VERIFIED deterministic --replay exact byte match!", flush=True)
    else:
        dest.write_text(out_txt, encoding="utf-8", newline="\n")
        print(f"WROTE receipt.json sha256={hashlib.sha256(out_txt.encode('utf-8')).hexdigest()} "
              f"total_hmr={total_hmr_lanes} elapsed={time.monotonic()-t_start:.2f}s", flush=True)


if __name__ == "__main__":
    main()
