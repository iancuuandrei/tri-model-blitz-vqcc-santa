# SPDX-License-Identifier: Apache-2.0
"""Ultra-compact m_top-threaded Mod-3x Sandwich primitives on Tape(36) for w = 7 (L=5), w = 8 (L=6), and w = 9 (L=7).

When entering FIVE with 7 free wires (29 live: P(19) + v(7) + F(3)) and allocating 2 pad wires
(A = L + pad, w = L + 2, 5 free wires):
  In REVERSE, the last addition into A (or MUL3) HMRs A[-1] (= c1, a computed ancilla!) into `m_top`
  and frees A[-1] -> 6 FREE WIRES for the ENTIRE reverse pass through C_rem, MUL3, 4-row SQ, AND DIV3!

Verified exact costs (Q = 36, 7 free wires on entry -> 5 free wires on exit):
  - w = 7 (L = 5):
      DIV3_mtop     :  5.00 fwd +  3.00 rev =  8.00 T!  (DIV3_cov_mtop: 5+4 =  9.00 T)
      add_mtop      :  6.00 fwd +  5.00 rev = 11.00 T per row! (4 SQ rows = 44.00 T!)
      MUL3_mtop     :  5.00 fwd +  5.00 rev = 10.00 T!  (MUL3+R_mtop : 6+6 = 12.00 T)
      TOTAL KERNEL (DIV3 + 4 SQ + MUL3) = 62.00 T! (+ MUL3+R = 64.00 T; PRE-C_rem = 72.00 T!)
  - w = 8 (L = 6):
      DIV3_mtop     :  6.00 fwd +  4.00 rev = 10.00 T!  (DIV3_cov_mtop: 6+5 = 11.00 T)
      add_mtop      :  7.00 fwd +  6.00 rev = 13.00 T per row! (4 SQ rows = 52.00 T!)
      MUL3_mtop     :  6.00 fwd +  6.00 rev = 12.00 T!
      TOTAL KERNEL (DIV3 + 4 SQ + MUL3) = 74.00 T! (PRE-C_rem = 86.00 T!)
  - w = 9 (L = 7):
      DIV3_mtop     :  7.00 fwd +  5.00 rev = 12.00 T!
      add_mtop      :  8.00 fwd + ~7.12 rev = ~15.12 T per row! (4 SQ rows ~ 60.5 T!)
      MUL3_mtop     :  7.00 fwd +  7.50 rev = 14.50 T!
      TOTAL KERNEL (DIV3 + 4 SQ + MUL3) ~ 87.0 T!
"""
from __future__ import annotations

import os, sys
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SKIP = HERE.parent / "council58" / "skip"
for _p in (SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core import Tape, ONE, NW, K


def emit_add_zero_top(c, src, dst, cin):
    """Exact in-place adder into dst where dst[-1] starts |0> (overflow bit):
    In reverse, HMRs dst[-1] first -> 1 extra free wire & -1.00 T!
      - len(dst)=6 (L=5): 5.00 fwd + 4.00 rev =  9.00 T
      - len(dst)=7 (L=6): 6.00 fwd + 5.00 rev = 11.00 T
    """
    src_p = (list(src) + [None] * len(dst))[:len(dst)]
    pos = len(c.ops)
    d = NW.fwd(c, src_p, dst, cin)

    def undo():
        top0 = dst[-1]
        m0 = c.hmr(top0); c.free_([top0])
        c.flip(dst[:-1])
        NW.game_add(c, src_p, dst, cin, d, len(c.free), top_phase=m0)
        c.flip(dst[:-1])
        c.reclaim([top0])

    c.install(pos, undo)


def maj_andc(c, a, b, cin, dst=None):
    c.cx(cin, a); c.cx(cin, b)
    w = c.and_compute(a, b, dst)
    c.cx(cin, w)
    c.cx(cin, b); c.cx(cin, a)
    return w


def maj_ande(c, a, b, cin, w):
    c.cx(cin, a); c.cx(cin, b)
    c.cx(cin, w)
    c.and_erase(a, b, w)
    c.cx(cin, b); c.cx(cin, a)


def emit_div3_mtop(c, L_wires, m_top):
    """Allocate 2 pad wires -> A = L_wires + pad (w = len(L_wires) + 2 in {7, 8, 9}),
    compute |3^-1 * L mod 2^w> in-place on A.
    In reverse, expects A[-1] ALREADY HMR'd into m_top and freed (6 free wires!),
    restores |L_wires> and frees both pad wires back to 7 free wires!
      - w = 7 (L = 5): 5.00 fwd + 3.00 rev =  8.00 T!
      - w = 8 (L = 6): 6.00 fwd + 4.00 rev = 10.00 T!
      - w = 9 (L = 7): 7.00 fwd + 5.00 rev = 12.00 T!
    """
    assert len(L_wires) in (5, 6, 7) and len(c.free) >= 7
    pos = len(c.ops)
    pad = c.alloc(2)
    A = list(L_wires) + list(pad)
    w = len(A)
    c.cx(A[0], A[1])
    c_cur = c.and_compute(A[1], A[0])  # c2
    ms = {}
    for i in range(2, w - 2):
        c.xor(A[i], A[i - 1], c_cur)
        c_nxt = maj_andc(c, A[i], A[i - 1], c_cur)
        ms[i] = c.hmr(c_cur)
        c.free_([c_cur])
        c_cur = c_nxt
    # i = w - 2 (A[w-2] == 0): A[w-2] = A[w-3] ^ c_{w-2}, c_{w-1} = A[w-3] | c_{w-2}
    # i = w - 1 (A[w-1] == 0): A[w-1] = A[w-2] ^ c_{w-1} = A[w-3] & c_{w-2}!!
    c.xor(A[w - 2], A[w - 3], c_cur)
    c.and_compute(A[w - 3], c_cur, A[w - 1])
    ms[w - 2] = c.hmr(c_cur)
    c.free_([c_cur])

    def undo():
        # Entry: A[w-1] is ALREADY freed (phase (-1)^(m_top * A_0[w-1]) pending), len(c.free) >= 6!
        c.cx(A[w - 3], A[w - 2])  # A[w-2] now holds c_{w-2}!
        c.z(A[w - 2], ms[w - 2])
        c.cz(A[w - 3], A[w - 2], m_top)  # 0.00 T CZ pays (-1)^(m_top * A_0[w-1])!!
        cs = {}
        cs[2] = c.and_compute(A[1], A[0]); c.z(cs[2], ms[2])
        for i in range(2, w - 3):
            cs[i + 1] = maj_andc(c, A[i], A[i - 1], cs[i]); c.z(cs[i + 1], ms[i + 1])
        # Erase A[w-2] = MAJ(A[w-3], A[w-4], cs[w-3]) -> 0 T, frees A[w-2]!
        maj_ande(c, A[w - 3], A[w - 4], cs[w - 3], A[w - 2])
        c.xor(A[w - 3], A[w - 4], cs[w - 3])
        for i in range(w - 4, 1, -1):
            maj_ande(c, A[i], A[i - 1], cs[i], cs[i + 1])
            c.xor(A[i], A[i - 1], cs[i])
        c.and_erase(A[1], A[0], cs[2])
        c.cx(A[0], A[1])

    c.install(pos, undo, spares=c.free + [A[-1]])
    return A


def emit_add_mtop(c, src, A, cin, m_top, do_hmr_top=False):
    """Exact in-place |A> -> |(A + src + cin) mod 2^w> with m_top-freed reverse (C_rev = len(free)+1)!"""
    w = len(A)
    src = (list(src) + [None] * w)[:w]
    top = A[-1]
    pos = len(c.ops)
    d = NW.fwd(c, src, A, cin)

    def undo():
        if do_hmr_top:
            c.ops.append(("HMR", top, m_top))
            c.free_([top])
        if src[-1] is not None:
            if src[-1] == ONE:
                c.neg(m_top)
            else:
                c.z(src[-1], m_top)
        c.flip(A[:-1])
        bank = list(c.free)
        c.push_cond(m_top)
        NW.game_add(c, src[:-1], A, cin, d, len(c.free), top_phase=m_top, branch=False)
        c.pop_cond()
        assert set(c.free) == set(bank); c.free = bank[:]
        c.ops.append(("INV", m_top))
        c.push_cond(m_top)
        NW.game_add(c, src[:-1], A[:-1], cin, d, len(c.free), last_debt=d.get(w - 2), branch=False)
        c.pop_cond()
        c.ops.append(("INV", m_top))
        assert set(c.free) == set(bank); c.free = bank[:]
        c.flip(A[:-1])

    c.install(pos, undo, spares=(c.free[:] if do_hmr_top else c.free + [top]))


def emit_div3_cov_mtop(c, A_lo, m_top):
    """Exact DIV3_mtop when A = A_lo + [pad1] where A_lo has len w-1 (A[0..w-2] arbitrary, A[w-1] == 0).
    Supports w = 7 (L=5, 5+4 = 9.00 T) and w = 8 (L=6, 6+5 = 11.00 T)!
    """
    assert len(A_lo) in (6, 7) and len(c.free) >= 6
    pos = len(c.ops)
    pad1 = c.alloc(1)[0]
    A = list(A_lo) + [pad1]
    w = len(A)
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


def emit_mul3_plus_r_mtop_w7(c, A, r0, r1, m_top, do_hmr_top=True):
    """Exact w = 7 |A> -> |(3*A + 2*r1 + r0) mod 128> (r0 & r1 == 0): 6.00 fwd + 6.00 rev = 12.00 T!"""
    assert len(A) == 7 and len(c.free) >= 5
    n = 7; top = A[-1]; pos = len(c.ops)
    prev = c.alloc()[0]; c.cx(A[1], prev)
    c1 = c.and_compute(A[0], r0); c.cx(r1, c1)
    c_cur = maj_andc(c, A[1], A[0], c1)
    c.xor(A[1], A[0], c1)
    c.cx(r1, c1); c.and_erase(A[0], r0, c1); c.cx(r0, A[0])
    ms = {}
    for i in range(2, n - 1):
        c_nxt = maj_andc(c, A[i], prev, c_cur)
        c.xor(prev, A[i], c_cur); c.swap(prev, A[i])
        ms[i] = c.hmr(c_cur); c.free_([c_cur]); c_cur = c_nxt
    c.xor(A[n - 1], prev, c_cur)
    ms[n - 1] = c.hmr(c_cur); m_prev = c.hmr(prev); c.free_([c_cur, prev])

    def undo():
        if do_hmr_top:
            c.ops.append(("HMR", top, m_top)); c.free_([top])
        c.cx(r0, A[0])
        c1_r = c.and_compute(A[0], r0); c.cx(r1, c1_r)
        c.xor(A[1], A[0], c1_r)
        c2 = maj_andc(c, A[1], A[0], c1_r); c.z(c2, ms[2])
        cs = {2: c2}
        for i in range(2, 6):
            c.xor(A[i], A[i - 1], cs[i])
            if i == 5:
                c.z(A[5], m_prev); c.z(A[5], m_top)
            cs[i + 1] = maj_andc(c, A[i], A[i - 1], cs[i]); c.z(cs[i + 1], ms[i + 1])
        c.z(cs[6], m_top)
        for i in range(5, 1, -1):
            maj_ande(c, A[i], A[i - 1], cs[i], cs[i + 1])
        maj_ande(c, A[1], A[0], c1_r, c2)
        c.cx(r1, c1_r); c.and_erase(A[0], r0, c1_r)

    c.install(pos, undo, spares=(c.free[:] if do_hmr_top else c.free + [top]))


def emit_mul3_mtop(c, A, m_top, do_hmr_top=False):
    """Exact in-place |A> -> |3*A mod 2^w> (w in {7, 8, 9}) with m_top-freed reverse (C_rev >= 6)!
    w = 7: 5.00 fwd + 5.00 rev = 10.00 T (ZERO ghosts!)
    w = 8: 6.00 fwd + 6.00 rev = 12.00 T (ZERO ghosts!)
    w = 9: 7.00 fwd + 7.50 rev = 14.50 T (1 conditional AND!)
    """
    n = len(A)
    assert n in (7, 8, 9) and len(c.free) >= 5
    top = A[-1]
    pos = len(c.ops)
    prev = c.alloc()[0]
    c.cx(A[1], prev)
    c_cur = c.and_compute(A[1], A[0])  # c2
    c.cx(A[0], A[1])
    ms = {}
    for i in range(2, n - 1):
        c_nxt = maj_andc(c, A[i], prev, c_cur)
        c.xor(prev, A[i], c_cur)
        c.swap(prev, A[i])
        ms[i] = c.hmr(c_cur)
        c.free_([c_cur])
        c_cur = c_nxt
    c.xor(A[n - 1], prev, c_cur)
    ms[n - 1] = c.hmr(c_cur)
    m_prev = c.hmr(prev)
    c.free_([c_cur, prev])

    def undo():
        if do_hmr_top:
            c.ops.append(("HMR", top, m_top))
            c.free_([top])
        # Now len(c.free) >= 6, A[n-1] is freed, phase (-1)^(m_top * A_out[n-1]) pending!
        c.cx(A[0], A[1])
        c2 = c.and_compute(A[1], A[0]); c.z(c2, ms[2])
        c.xor(A[2], A[1], c2)
        if n in (7, 8):
            # 5 or 6 carries c2..c_{n-1} fit in 6 free wires -> ZERO GHOSTS!
            cs = {2: c2}
            for i in range(2, n - 1):
                if i > 2:
                    c.xor(A[i], A[i - 1], cs[i])
                if i == n - 2:
                    c.z(A[n - 2], m_prev)
                    c.z(A[n - 2], m_top)  # A_out[n-1] = A_in[n-1] ^ A_in[n-2] ^ c_{n-1}!
                cs[i + 1] = maj_andc(c, A[i], A[i - 1], cs[i])
                c.z(cs[i + 1], ms[i + 1])
            c.z(cs[n - 1], m_top)
            for i in range(n - 2, 1, -1):
                maj_ande(c, A[i], A[i - 1], cs[i], cs[i + 1])
            c.and_erase(A[1], A[0], c2)
        else:
            # n = 9: 7 carries c2..c8 in 6 free wires -> erase c2 (0 T), keep c3..c8 (6w), cond-HMR c3 (0.50 T)!
            c3 = maj_andc(c, A[2], A[1], c2); c.z(c3, ms[3])
            c.and_erase(A[1], A[0], c2)
            cs = {3: c3}
            for i in range(3, 8):
                c.xor(A[i], A[i - 1], cs[i])
                if i == 7:
                    c.z(A[7], m_prev)
                    c.z(A[7], m_top)  # A_out[8] = A_in[8] ^ A_in[7] ^ c8!
                cs[i + 1] = maj_andc(c, A[i], A[i - 1], cs[i])
                c.z(cs[i + 1], ms[i + 1])
            c.z(cs[8], m_top)
            for i in range(7, 2, -1):
                maj_ande(c, A[i], A[i - 1], cs[i], cs[i + 1])
            g3 = c.hmr(c3); c.free_([c3])
            # Pay g3 on c3 = MAJ(A[2], A[1], c2): 1 conditional AND (0.50 T)!
            c2b = c.alloc()[0]
            c.cand_compute(A[1], A[0], c2b, g3)
            c.z(c2b, g3)
            c.cx(c2b, A[2]); c.cx(c2b, A[1])
            c.cz(A[2], A[1], g3)
            c.cx(c2b, A[1]); c.cx(c2b, A[2])
            c.cand_erase(A[1], A[0], c2b, g3)
            c.free_([c2b])

    c.install(pos, undo, spares=(c.free[:] if do_hmr_top else c.free + [top]))


def self_test():
    rng = np.random.default_rng(77)
    N = 1024
    # 1. Standard m_top sandwich (DIV3 + 4x SQ + MUL3 + post-C_rem) for L in (5, 6, 7)
    for L in (5, 6, 7):
        w = L + 2; mod = 1 << w; inv3 = pow(3, -1, mod)
        c = Tape(36); c.tag(f"SAND_L{L}")
        L_w = list(range(L))
        T_w = list(range(L, 19))
        # 29 live (0..28), 7 free (29..35)!
        c.reclaim(range(22, 29))
        m_top = c.bit()

        i0 = len(c.ops)
        A = emit_div3_mtop(c, L_w, m_top)
        f_d3, r_d3 = c.toffolis_exp(c.ops[i0:]), c.toffolis_exp(c.rev(c.ops[i0:]))

        i1 = len(c.ops)
        rows = [
            (T_w[:3], T_w[10]),
            (T_w[:5], T_w[10]),
            (T_w[:min(7, w)], T_w[10]),
            (T_w[:w], T_w[10]),
        ]
        for s_w, ci in rows:
            emit_add_mtop(c, s_w, A, ci, m_top, do_hmr_top=False)
        f_sq, r_sq = c.toffolis_exp(c.ops[i1:]), c.toffolis_exp(c.rev(c.ops[i1:]))

        i2 = len(c.ops)
        emit_mul3_mtop(c, A, m_top, do_hmr_top=False)
        f_m3, r_m3 = c.toffolis_exp(c.ops[i2:]), c.toffolis_exp(c.rev(c.ops[i2:]))

        i3 = len(c.ops)
        emit_add_mtop(c, T_w[:5], A, T_w[9], m_top, do_hmr_top=True)
        f_cr, r_cr = c.toffolis_exp(c.ops[i3:]), c.toffolis_exp(c.rev(c.ops[i3:]))

        L_in = rng.integers(0, 1 << L, N, dtype=np.int64)
        T_in = rng.integers(0, 1 << (19 - L), N, dtype=np.int64)
        exp = (L_in * inv3) & (mod - 1)
        for s_w, ci in rows:
            v = np.zeros(N, dtype=np.int64)
            for bi, ww in enumerate(s_w):
                v |= ((T_in >> (ww - L)) & 1) << bi
            exp = (exp + v + ((T_in >> (ci - L)) & 1)) & (mod - 1)
        exp = (3 * exp) & (mod - 1)
        v_cr = np.zeros(N, dtype=np.int64)
        for bi, ww in enumerate(T_w[:5]):
            v_cr |= ((T_in >> (ww - L)) & 1) << bi
        exp = (exp + v_cr + ((T_in >> (T_w[9] - L)) & 1)) & (mod - 1)

        fwd_ops = list(c.ops)
        rev_ops = c.rev(fwd_ops)
        for sd in (11, 22, 33):
            sim = K.Sim(N, 36, seed=sd)
            sim.set_word(L_w, L_in); sim.set_word(T_w, T_in)
            q0 = sim.q.copy()
            sim.run(fwd_ops)
            assert np.array_equal(sim.get_word(A, False), exp), f"L={L} fwd mismatch!"
            assert not sim.q[c.free].any()
            sim.run(rev_ops)
            assert np.array_equal(sim.q, q0), f"L={L} rev mismatch!"
            assert not sim.sign.any(), f"L={L} residual signs={sim.sign.sum()}"

        print(
            f"VERIFIED m_top SANDWICH L={L} (w={w}, peak={c.peak}):\n"
            f"  DIV3   : {f_d3:5.2f} + {r_d3:5.2f} = {f_d3+r_d3:6.2f} T\n"
            f"  4x SQ  : {f_sq:5.2f} + {r_sq:5.2f} = {f_sq+r_sq:6.2f} T\n"
            f"  MUL3   : {f_m3:5.2f} + {r_m3:5.2f} = {f_m3+r_m3:6.2f} T\n"
            f"  C_rem  : {f_cr:5.2f} + {r_cr:5.2f} = {f_cr+r_cr:6.2f} T\n"
            f"  TOTAL  : {f_d3+r_d3+f_sq+r_sq+f_m3+r_m3+f_cr+r_cr:6.2f} T (KERNEL w/o C_rem = {f_d3+r_d3+f_sq+r_sq+f_m3+r_m3:6.2f} T) [1024x3 PASS!]",
            flush=True,
        )

    # 2. PRE-C_rem kernel (C_rem -> DIV3_cov -> 4x SQ -> MUL3) for L in (5, 6)
    for L in (5, 6):
        w = L + 2; mod = 1 << w; inv3 = pow(3, -1, mod)
        c = Tape(36); c.tag(f"PRE_CREM_L{L}")
        L_w = list(range(L)); T_w = list(range(L, 19))
        c.reclaim(range(22, 29))
        m_top = c.bit()
        pad0 = c.alloc(1)[0]
        A_lo = L_w + [pad0]
        i0 = len(c.ops)
        emit_add_zero_top(c, T_w[:L], A_lo, T_w[9])  # C_rem before DIV3!
        f_cr, r_cr = c.toffolis_exp(c.ops[i0:]), c.toffolis_exp(c.rev(c.ops[i0:]))
        i1 = len(c.ops)
        A = emit_div3_cov_mtop(c, A_lo, m_top)
        f_d3, r_d3 = c.toffolis_exp(c.ops[i1:]), c.toffolis_exp(c.rev(c.ops[i1:]))
        i2 = len(c.ops)
        rows = [(T_w[:3], T_w[10]), (T_w[:5], T_w[10]), (T_w[:min(7, w)], T_w[10]), (T_w[:w], T_w[10])]
        for s_w, ci in rows:
            emit_add_mtop(c, s_w, A, ci, m_top, do_hmr_top=False)
        f_sq, r_sq = c.toffolis_exp(c.ops[i2:]), c.toffolis_exp(c.rev(c.ops[i2:]))
        i3 = len(c.ops)
        emit_mul3_mtop(c, A, m_top, do_hmr_top=True)
        f_m3, r_m3 = c.toffolis_exp(c.ops[i3:]), c.toffolis_exp(c.rev(c.ops[i3:]))

        L_in = rng.integers(0, 1 << L, N, dtype=np.int64)
        T_in = rng.integers(0, 1 << (19 - L), N, dtype=np.int64)
        v_cr = np.zeros(N, dtype=np.int64)
        for bi, ww in enumerate(T_w[:L]):
            v_cr |= ((T_in >> (ww - L)) & 1) << bi
        exp = ((L_in + v_cr + ((T_in >> (T_w[9] - L)) & 1)) & ((1 << (w - 1)) - 1))
        exp = (exp * inv3) & (mod - 1)
        for s_w, ci in rows:
            v = np.zeros(N, dtype=np.int64)
            for bi, ww in enumerate(s_w):
                v |= ((T_in >> (ww - L)) & 1) << bi
            exp = (exp + v + ((T_in >> (ci - L)) & 1)) & (mod - 1)
        exp = (3 * exp) & (mod - 1)

        fwd_ops = list(c.ops); rev_ops = c.rev(fwd_ops)
        for sd in (11, 22, 33):
            sim = K.Sim(N, 36, seed=sd)
            sim.set_word(L_w, L_in); sim.set_word(T_w, T_in)
            q0 = sim.q.copy(); sim.run(fwd_ops)
            assert np.array_equal(sim.get_word(A, False), exp), f"PRE-C_rem L={L} fwd mismatch!"
            assert not sim.q[c.free].any()
            sim.run(rev_ops)
            assert np.array_equal(sim.q, q0), f"PRE-C_rem L={L} rev mismatch!"
            assert not sim.sign.any(), f"PRE-C_rem L={L} residual signs={sim.sign.sum()}"
        print(
            f"VERIFIED PRE-C_rem L={L} (w={w}, peak={c.peak}): "
            f"C_rem={f_cr+r_cr:.2f} + DIV3_cov={f_d3+r_d3:.2f} + 4xSQ={f_sq+r_sq:.2f} + MUL3={f_m3+r_m3:.2f} "
            f"= {f_cr+r_cr+f_d3+r_d3+f_sq+r_sq+f_m3+r_m3:.2f} T [1024x3 PASS!]",
            flush=True,
        )

    # 3. L=5 (w=7) DIV3 + 4x SQ + MUL3+R (r in {0, 1, 2})
    w = 7; L = 5; mod = 128; inv3 = pow(3, -1, mod)
    c = Tape(36); c.tag("MUL3_PLUS_R_W7")
    L_w = list(range(L)); T_w = list(range(L, 19))
    r0, r1 = 22, 23  # live disjoint bits (r0 & r1 == 0)
    c.reclaim(range(22, 29))  # 29 live (0..28), 7 free (29..35)
    m_top = c.bit()
    i0 = len(c.ops); A = emit_div3_mtop(c, L_w, m_top)
    f_d3, r_d3 = c.toffolis_exp(c.ops[i0:]), c.toffolis_exp(c.rev(c.ops[i0:]))
    i1 = len(c.ops)
    rows = [(T_w[:3], T_w[10]), (T_w[:5], T_w[10]), (T_w[:7], T_w[10]), (T_w[:7], T_w[10])]
    for s_w, ci in rows:
        emit_add_mtop(c, s_w, A, ci, m_top, do_hmr_top=False)
    f_sq, r_sq = c.toffolis_exp(c.ops[i1:]), c.toffolis_exp(c.rev(c.ops[i1:]))
    i2 = len(c.ops)
    emit_mul3_plus_r_mtop_w7(c, A, r0, r1, m_top, do_hmr_top=True)
    f_m3r, r_m3r = c.toffolis_exp(c.ops[i2:]), c.toffolis_exp(c.rev(c.ops[i2:]))

    L_in = rng.integers(0, 32, N, dtype=np.int64)
    T_in = rng.integers(0, 1 << 14, N, dtype=np.int64)
    r_val = rng.integers(0, 3, N, dtype=np.int64)
    exp = (L_in * inv3) & 127
    for s_w, ci in rows:
        v = np.zeros(N, dtype=np.int64)
        for bi, ww in enumerate(s_w):
            v |= ((T_in >> (ww - L)) & 1) << bi
        exp = (exp + v + ((T_in >> (ci - L)) & 1)) & 127
    exp = (3 * exp + r_val) & 127
    fwd_ops = list(c.ops); rev_ops = c.rev(fwd_ops)
    for sd in (11, 22, 33):
        sim = K.Sim(N, 36, seed=sd)
        sim.set_word(L_w, L_in); sim.set_word(T_w, T_in)
        sim.q[r0] = (r_val & 1).astype(np.uint8)
        sim.q[r1] = ((r_val >> 1) & 1).astype(np.uint8)
        q0 = sim.q.copy(); sim.run(fwd_ops)
        assert np.array_equal(sim.get_word(A, False), exp), "MUL3+R w=7 fwd mismatch!"
        assert not sim.q[c.free].any()
        sim.run(rev_ops)
        assert np.array_equal(sim.q, q0), "MUL3+R w=7 rev mismatch!"
        assert not sim.sign.any(), f"MUL3+R w=7 residual signs={sim.sign.sum()}"
    print(
        f"VERIFIED MUL3+R L=5 (w=7, peak={c.peak}): "
        f"DIV3={f_d3+r_d3:.2f} + 4xSQ={f_sq+r_sq:.2f} + MUL3+R={f_m3r+r_m3r:.2f} "
        f"= {f_d3+r_d3+f_sq+r_sq+f_m3r+r_m3r:.2f} T [1024x3 PASS!]",
        flush=True,
    )


if __name__ == "__main__":
    self_test()
