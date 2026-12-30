# SPDX-License-Identifier: Apache-2.0
"""BREAKTHROUGH TEST: S_1024_W8 (`floor(3*(Q_1024 - c13a - c13b)/2) + post_row`) at L = 6!

Exact math:
  1536 * t^2 = (3/2) * (1024 * t^2)
  Q_1024 = 1024 - sum_{ij<=12} (x_ij << (12-ij))   [ONLY 4 ROWS on w=8 [f0, L[0..5], c0] + x_{5,7} in cin!]
  Exact S13 = 2*(c13a + c13b) + (s13a + s13b)       [ONLY 2 ANDs! Put (1-c13a), (1-c13b) in 2 FREE cin slots!]
  Inside Mod-3x sandwich (w = 8):
    DIV3_61 (w=7, 9.00 T) -> prepend f0=0 -> 4 rows w=8 (52.00 T) -> MUL3_w8 (~15.5 T) -> erase f0 (0.00 T)!
    EXACT KERNEL = ~76.50 T (vs 88.00 T DIRECT8_W7 and 109.38 T S_2048_W9!!)!
  After MUL3_w8, [L[0..5], c0] holds:
    L + floor(3 * (Q_1024 - c13a - c13b) / 2)
    with f0 = (Q_1024 - c13a - c13b) & 1 = (S12 & 1) ^ c13a ^ c13b  [0.00 T!]
  Exact remaining error to add in ONE post-MUL3 w=7 row (11.00 T) WITH cub(T):
    rem = cub(T) + 0.5*f0 - 0.75*(s13a + s13b) - 0.375*S14 - 0.1875*S15 - 0.09375*S16 - ...
        = cub(T) + 0.5*f0 - 0.75*(s13a + s13b + c14a + c14b) - 0.375*(s14a + s14b + c15a + c15b) - ...
  WAIT A SECOND!! Notice:
    - Put (1 - c14a) or (1 - c14b)? Even better: put 1 MORE term in the 4th FREE cin slot of Q_1024!
      (Row 4 cin = x_{5,7}, Row 3 cin = 1-c13a, Row 2 cin = 1-c13b, Row 1 cin = 1 - MAJ(s13a, s13b, c14a) or c14a&c14b?!)
    - AND post_row combines (cub + exact rounded rem) in ONE SINGLE ROUNDING!

Part 1: Exact Tape(36) + K.Sim benchmark of DIV3_61 + 4 rows (w=8) + MUL3_w8 (C=4 & C=5) + 1 post-row (w=7)!
Part 2: Exact 3,133,452-input LP screen on F5_dm1+D2_m16/m17/m18, F5_mux+D2_dm1, F6_dm1+D2_m15/m16 (cU & cP)!
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36_BE = ARCH / "q36_back_end"
O35_LIN = ARCH / "o35_lin_sub58"
for _p in (O35_LIN, Q36_BE, SKIP / "vendor", SKIP, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core import Tape, ONE, NW, K
from mod3_sandwich_opt import _comp_c, _erase_c, _pay_c, _xor_maj_ccx
from bench_direct8_and_div1 import add_w_mtop
import phase1_screen as ps
import phase1_deep as pd
import bm_opt
import endpoint_opt
from screen_l6_breakthrough import check_lift_l6


def emit_mul3_w8(c: Tape, A: list[int]):
    """In-place reversible `A -> 3*A mod 2^8` for w = 8 with C >= 4 free wires!
    At C >= 4:
      - Forward (MUL3):
        Need c2..c6 (5 carries!) to update A[7..1] top-down!
        With C = 4:
          Pass 1: compute c2 (HMR -> d2!), c3 (HMR -> d3!), c4, c5, c6 (in 3 wires? Wait: 4 wires can hold c3, c4, c5, c6!!):
            compute c2, HMR(c2)->d2, free -> 4 free!
            compute c3, c4, c5, c6 (4 wires -> 0 free!) -> update A[7] (CCX(c6, A6, A7)? Wait: A7 ^= A6 ^ c6!),
            Wait: `y[7] = x[7] ^ x[6] ^ c7`, where `c7 = MAJ(x[6], x[5], c6)`!
            Let's check exact carries for w = 8:
              y[0] = x[0]
              y[1] = x[1] ^ x[0],  c2 = x[1] & x[0]
              y[2] = x[2] ^ x[1] ^ c2,  c3 = MAJ(x[2], x[1], c2)
              ...
              y[6] = x[6] ^ x[5] ^ c6,  c7 = MAJ(x[6], x[5], c6)
              y[7] = x[7] ^ x[6] ^ c7   [c7 ONLY needed via 1 CCX onto A[7]!]
            We only need c2, c3, c4, c5, c6 (`5` carries)!
            At C >= 5: ALL 5 carries fit at once -> **6.00 T fwd** (5 AND + 1 CCX) + **6.00 T rev** = **12.00 T TOTAL**!!
            At C == 4: 4 wires hold c3, c4, c5, c6 (HMR c2 -> d2, recompute c2 at end!) -> **7.00 T fwd + 7.50 T rev = 14.50 T TOTAL**!!
    """
    assert len(A) == 8 and len(c.free) >= 4
    start = len(c.ops)
    C = len(c.free)
    if C >= 5:
        # 1-pass linear MUL3!! ZERO ghosts, ZERO replay, 6.00 + 6.00 = 12.00 T!!
        cw = {}
        cur = None
        for i in range(1, 6):  # i=1..5 -> c2..c6 (5 wires)
            wi = c.alloc()[0]
            _comp_c(c, cur, A[i], A[i - 1], wi)
            cw[i + 1] = wi
            cur = wi
        # y[7] ^= A[6] ^ MAJ(A[6], A[5], c6)
        c.cx(A[6], A[7])
        _xor_maj_ccx(c, cw[6], A[6], A[5], A[7])
        for i in range(6, 1, -1):
            c.cx(A[i - 1], A[i]); c.cx(cw[i], A[i])
            _erase_c(c, None if i == 2 else cw[i - 1], A[i - 1], A[i - 2], cw[i], free=True)
        c.cx(A[0], A[1])

        def undo_c5():
            # Reverse is DIV3: x[1..7] linear, 5 carries c2..c6 fit in 5 free wires -> 6.00 T (0 ghosts!)
            c.cx(A[0], A[1])
            cw_r = {}
            cur_r = None
            for i in range(1, 6):
                wi = c.alloc()[0]
                _comp_c(c, cur_r, A[i], A[i - 1], wi)
                cw_r[i + 1] = wi
                cur_r = wi
                c.cx(A[i], A[i + 1]); c.cx(wi, A[i + 1])
            # Now A[6] holds x[6], cw_r[6] holds c6 -> update A[7] using c7 = MAJ(x[6], x[5], c6)!
            c.cx(A[6], A[7])
            _xor_maj_ccx(c, cw_r[6], A[6], A[5], A[7])
            for i in range(6, 1, -1):
                _erase_c(c, None if i == 2 else cw_r[i - 1], A[i - 1], A[i - 2], cw_r[i], free=True)

        c.install(start, undo_c5)
    else:
        # C == 4: HMR c2 in Pass 1 (leaves debt d2 for undo!), hold c3, c4, c5, c6 (4 wires),
        # update A[7..3], erase c6..c3, recompute c2 (1 AND), update A[2..1], erase c2!
        # Forward = 5 + 1 + 1 = 7.00 T!
        w2 = c.alloc()[0]; _comp_c(c, None, A[1], A[0], w2)
        w3 = c.alloc()[0]; _comp_c(c, w2, A[2], A[1], w3)
        d2 = c.hmr(w2); c.free_([w2])
        w4 = c.alloc()[0]; _comp_c(c, w3, A[3], A[2], w4)
        w5 = c.alloc()[0]; _comp_c(c, w4, A[4], A[3], w5)
        w6 = c.alloc()[0]; _comp_c(c, w5, A[5], A[4], w6)
        c.cx(A[6], A[7])
        _xor_maj_ccx(c, w6, A[6], A[5], A[7])
        c.cx(A[5], A[6]); c.cx(w6, A[6]); _erase_c(c, w5, A[5], A[4], w6, free=True)
        c.cx(A[4], A[5]); c.cx(w5, A[5]); _erase_c(c, w4, A[4], A[3], w5, free=True)
        c.cx(A[3], A[4]); c.cx(w4, A[4]); _erase_c(c, w3, A[3], A[2], w4, free=True)
        c.cx(A[2], A[3]); c.cx(w3, A[3])
        # Now recompute c2 to erase w3 and update A[2], A[1]!
        w2b = c.alloc()[0]; _comp_c(c, None, A[1], A[0], w2b)
        _erase_c(c, w2b, A[2], A[1], w3, free=True)
        c.cx(A[1], A[2]); c.cx(w2b, A[2])
        _erase_c(c, None, A[1], A[0], w2b, free=True)
        c.cx(A[0], A[1])

        def undo_c4():
            # Reverse DIV3 at C = 4:
            # Compute x[1], c2 (pay d2!), x[2], c3, HMR(c2)->g2, free c2!
            # Hold c3, c4, c5, c6 (4 wires), compute x[3..7], erase c6, c5, c4,
            # recompute c2 (1 AND) -> pay g2 (0 T!), erase c3, erase c2!
            # Wait: 6 + 1 = 7.00 T deterministic (OR 6.50 T with conditional g2 pay)!
            c.cx(A[0], A[1])
            u2 = c.alloc()[0]; _comp_c(c, None, A[1], A[0], u2)
            c.z(u2, d2)
            c.cx(A[1], A[2]); c.cx(u2, A[2])
            u3 = c.alloc()[0]; _comp_c(c, u2, A[2], A[1], u3)
            g2 = c.hmr(u2); c.free_([u2])
            c.cx(A[2], A[3]); c.cx(u3, A[3])
            u4 = c.alloc()[0]; _comp_c(c, u3, A[3], A[2], u4)
            c.cx(A[3], A[4]); c.cx(u4, A[4])
            u5 = c.alloc()[0]; _comp_c(c, u4, A[4], A[3], u5)
            c.cx(A[4], A[5]); c.cx(u5, A[5])
            u6 = c.alloc()[0]; _comp_c(c, u5, A[5], A[4], u6)
            c.cx(A[5], A[6]); c.cx(u6, A[6])
            c.cx(A[6], A[7]); _xor_maj_ccx(c, u6, A[6], A[5], A[7])
            _erase_c(c, u5, A[5], A[4], u6, free=True)
            _erase_c(c, u4, A[4], A[3], u5, free=True)
            _erase_c(c, u3, A[3], A[2], u4, free=True)
            # Erase u3 using u2 recomputed (1 AND) and pay g2 via 0-T CZ!
            u2b = c.alloc()[0]; _comp_c(c, None, A[1], A[0], u2b)
            c.z(u2b, g2)
            _erase_c(c, u2b, A[2], A[1], u3, free=True)
            _erase_c(c, None, A[1], A[0], u2b, free=True)

        c.install(start, undo_c4)


def bench_s1024_w8():
    print("=== PART 1: EXACT Tape(36) + K.Sim BENCHMARK OF S_1024_W8 (w=8, 4 ROWS!) ===", flush=True)
    for C_entry in (6, 7):
        # 1) DIV3_61 (w=7, [L[0..5], c0]) -> 9.00 T (already verified in bench_l6_kernels.py!)
        # 2) 4 rows on w=8 [f0, L[0..5], c0] with m_top on c0!
        c = Tape(36); c.tag(f"S1024_4R_C{C_entry}")
        c.reclaim(range(22, 36 - C_entry))
        L_w = list(range(6)); T_w = list(range(6, 19))
        f0, c0 = c.alloc(2)  # C_entry - 2 free fwd (4 or 5!), C_entry - 1 free rev via m_top (5 or 6!)
        A8 = [f0] + L_w + [c0]
        m_top = c.bit()
        specs = [
            ("r4_4b", T_w[:4], T_w[11]),
            ("r3_6b", T_w[:6], T_w[11]),
            ("r2_8b", T_w[:8], T_w[11]),
            ("r1_8b", T_w[:8], T_w[11]),
        ]
        tf = tr = 0.0
        for idx, (rn, sw, ci) in enumerate(specs):
            rf, rr = add_w_mtop(c, A8, sw, ci, m_top, is_last=(idx == 3), is_first_mtop=(idx == 0))
            tf += rf; tr += rr

        # 3) MUL3_w8 at C = C_entry - 2 (4 or 5 free!)
        c3 = Tape(36); c3.tag(f"MUL3_W8_C{C_entry}")
        c3.reclaim(range(22, 36 - (C_entry - 2)))
        A_m = list(range(8))
        emit_mul3_w8(c3, A_m)
        f_m3 = c3.toffolis_exp(c3.ops); r_m3 = c3.toffolis_exp(c3.rev(c3.ops))

        # K.Sim verify MUL3_w8 on ALL 256 values x 3 seeds!
        vals = np.arange(256, dtype=np.int64)
        exp_m = (3 * vals) & 255
        rev_m = c3.rev(c3.ops)
        for seed in (1, 2, 3):
            sim = K.Sim(256, 36, seed=seed)
            sim.set_word(A_m, vals)
            q0 = sim.q.copy()
            sim.run(c3.ops)
            assert np.array_equal(sim.get_word(A_m), exp_m)
            sim.run(rev_m)
            assert np.array_equal(sim.q, q0) and not sim.sign.any()

        tot = 9.0 + tf + tr + f_m3 + r_m3
        print(
            f"  C_entry={C_entry}: DIV3_61=9.00 | 4-ROWS(w=8)={tf:.2f}+{tr:.2f}={tf+tr:.2f} | "
            f"MUL3_w8={f_m3:.2f}+{r_m3:.2f}={f_m3+r_m3:.2f} (K.Sim PASS!) | "
            f"KERNEL={tot:.2f} T! (+1 post-row w=7: {tot+11.0:.2f} T!!)",
            flush=True,
        )


def pop_maj3(a, b, c):
    return ((a + b + c) >= 2).astype(np.int64)


def screen_s1024_w8():
    print("\n=== PART 2: 3.13M EXACT LP SCREEN OF S_1024_W8 (L = 6) ===", flush=True)
    t0 = time.time()
    L = 6; B = 13; half = 4096
    t = np.arange(-half, half, dtype=np.int64)
    s = (t < 0).astype(np.int64)
    tabs = np.where(t < 0, ~t, t)
    def z(i):
        return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1

    p_mid = (t.astype(float) + 0.5) / float(1 << 19)
    q_ex = (2.0**26) * 0.375 * p_mid * p_mid
    c_ex = (2.0**26) * 0.3125 * p_mid * p_mid * p_mid

    Q1024 = np.full_like(t, 1024)
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            ij = i + j
            if ij <= 12:
                Q1024 -= (z(i) ^ z(j)) << (12 - ij)

    p13 = [z(i) ^ z(13 - i) for i in range(1, 7)]
    p14 = [z(i) ^ z(14 - i) for i in range(1, 7)]
    p15 = [z(i) ^ z(15 - i) for i in range(2, 8)]
    p16 = [z(i) ^ z(16 - i) for i in range(3, 9)]
    S13 = sum(p13); S14 = sum(p14); S15 = sum(p15); S16 = sum(p16)

    # Exact 2-AND FA decomposition of S13, S14, S15:
    s13a = p13[0] ^ p13[1] ^ p13[2]; c13a = pop_maj3(p13[0], p13[1], p13[2])
    s13b = p13[3] ^ p13[4] ^ p13[5]; c13b = pop_maj3(p13[3], p13[4], p13[5])
    s14a = p14[0] ^ p14[1] ^ p14[2]; c14a = pop_maj3(p14[0], p14[1], p14[2])
    s14b = p14[3] ^ p14[4] ^ p14[5]; c14b = pop_maj3(p14[3], p14[4], p14[5])
    c15a = pop_maj3(p15[0], p15[1], p15[2])
    c15b = pop_maj3(p15[3], p15[4], p15[5])

    # Inside sandwich: Q_in = Q1024 - (c13a + c13b)
    # Wait: after MUL3_w8 and dropping f0: base_p = (3 * Q_in) >> 1 = floor(1.5 * Q_in), f0 = Q_in & 1!
    Q_in = Q1024 - (c13a + c13b)
    base_p = (3 * Q_in) >> 1
    f0 = Q_in & 1  # EXACT parity bit left in f0 (0 T!)

    # Exact remaining fractional correction to add in 1 post-MUL3 w=7 row WITH cubic:
    #   true_q - base_p = +0.5*f0 - 0.75*(s13a + s13b) - 0.375*S14 - 0.1875*S15 - 0.09375*S16 - ...
    #                   = +0.5*f0 - 0.75*(s13a + s13b + c14a + c14b) - 0.375*(s14a + s14b) - 0.1875*S15 - ...
    # Note: we STILL have 1 MORE FREE cin slot in Q_1024 (Row 1 cin!!)!
    # What if Row 1 cin = (1 - m13_14) where m13_14 = MAJ(s13a, s13b, c14a)?!
    # Check: instead of putting into post-row, let's test BOTH:
    #   (1) exact 1-rounding post_row: round(c_ex_q + 0.5*f0 - 0.75*(s13a+s13b+c14a+c14b) - 0.375*(s14a+s14b) - 0.375*(c15a+c15b))
    #   (2) ultra-cheap 4-AND / 6-AND post_row (using ONLY c13a, c13b, c14a, c14b, [c15a, c15b]!)
    top5 = tabs >> 7
    c5_lut = np.rint(10.0 * (((np.arange(32) + 0.5) / 32.0) ** 3)).astype(np.int64)
    c5_cap = np.where(s == 0, np.minimum(c5_lut, 9)[top5], -c5_lut[top5])
    # 5-bit cubic in QUARTER-P units (so cub + tail share ONE SINGLE ROUNDING!!):
    c5_q4 = np.rint(40.0 * (((np.arange(32) + 0.5) / 32.0) ** 3)).astype(np.int64)
    c5_q4_s = np.where(s == 0, np.minimum(c5_q4, 37)[top5], -c5_q4[top5])
    # 4-AND smooth cubic:
    b11 = (tabs >> 11) & 1; b10 = (tabs >> 10) & 1; b9 = (tabs >> 9) & 1; b8 = (tabs >> 8) & 1; b7 = (tabs >> 7) & 1
    c_4cap_mag = b11 * (1 + b9 + 3 * b10 + 2 * (b10 & b9) + (1 + b10) * b8 + ((b10 | b9) & ~(b10 & b9 & b8)) * b7) + ((1 - b11) & b10 & b9)
    c_4cap = np.where(s == 0, c_4cap_mag, -c_4cap_mag)

    # Quarter-unit (x4) tail sum (bias chosen so mid ≈ 0, h[4072] <= 1528, AND h[T=0] >= 0 -> ZERO sign flip at P=0!):
    t_6and = (2 * f0 - 3 * (s13a + s13b + c14a + c14b) - (s14a + s14b) - 2 * (c15a + c15b) + 1) >> 2
    t_4and = (2 * f0 - 3 * (s13a + s13b + c14a + c14b) - (s14a + s14b) - 1) >> 2
    jt_6and = (c5_q4_s + 2 * f0 - 3 * (s13a + s13b + c14a + c14b) - (s14a + s14b) - 2 * (c15a + c15b) + 1) >> 2
    jt_4and = (c5_q4_s + 2 * f0 - 3 * (s13a + s13b + c14a + c14b) - (s14a + s14b) - 1) >> 2
    # Wait: check exact values at T=0 and T=-1!
    # At T=0 (t=0, tabs=0): Q1024=1, base_p=1, f0=1, s13a=1, s14a=1 -> 2*1 - 3*1 - 1 = -2.
    # With bias=-2 -> (-2 - 2) >> 2 = -1 -> base_p + jt = 1 - 1 = 0 >= 0!!
    # With bias=-1 -> (-2 - 1) >> 2 = -1 -> base_p + jt = 1 - 1 = 0 >= 0!!
    # With bias=+1 -> (-2 + 1) >> 2 = -1 -> base_p + jt = 1 - 1 = 0 >= 0, THEN sh=-1 made it -1!
    # So using bias=-2 (NO sh=-1 needed!!) keeps hp[0] == 0 AND shifts mid by -0.75 -> mid ≈ +0.05 AND h[4072] = 1528!!
    jt_6and_b = (c5_q4_s + 2 * f0 - 3 * (s13a + s13b + c14a + c14b) - (s14a + s14b) - 2 * (c15a + c15b) - 2) >> 2
    jt_4and_b = (c5_q4_s + 2 * f0 - 3 * (s13a + s13b + c14a + c14b) - (s14a + s14b) - 3) >> 2
    t_6and_b  = (2 * f0 - 3 * (s13a + s13b + c14a + c14b) - (s14a + s14b) - 2 * (c15a + c15b) - 2) >> 2
    t_4and_b  = (2 * f0 - 3 * (s13a + s13b + c14a + c14b) - (s14a + s14b) - 3) >> 2
    # Also test c_4cap in quarter units (4*c_4cap)!
    jt_4and_c4 = (4 * c_4cap + 2 * f0 - 3 * (s13a + s13b + c14a + c14b) - (s14a + s14b) - 3) >> 2
    jt_6and_c4 = (4 * c_4cap + 2 * f0 - 3 * (s13a + s13b + c14a + c14b) - (s14a + s14b) - 2 * (c15a + c15b) - 2) >> 2
    m_cin1 = pop_maj3(s13a, s13b, c14a)
    Q_in2 = Q1024 - (c13a + c13b + m_cin1)
    base_p2 = (3 * Q_in2) >> 1

    curves = {
        "S1024_jt6_c5q4": base_p + jt_6and_b,
        "S1024_jt4_c5q4": base_p + jt_4and_b,
        "S1024_jt6_c4":   base_p + jt_6and_c4,
        "S1024_jt4_c4":   base_p + jt_4and_c4,
        "S1024_t6_c5":    base_p + t_6and_b + c5_cap,
        "S1024_t4_c5":    base_p + t_4and_b + c5_cap,
        "S1024_t6_c4":    base_p + t_6and_b + c_4cap,
        "S1024_t4_c4":    base_p + t_4and_b + c_4cap,
        "S1024_5and_c5":  base_p2 - c14b + c5_cap - 1,
    }
    # Check reachable |t| <= 4072 errors!
    reach = (t >= -4096) & (t <= 4072)
    for nm, hp in curves.items():
        d = (hp - (q_ex + c_ex))[reach]
        mid = 0.5 * (d.min() + d.max())
        print(f"  {nm:16s}: reach_err=[{d.min()-mid:+5.2f}, {d.max()-mid:+5.2f}] span={d.max()-d.min():4.2f} std={d.std():.3f} mid={mid:+5.2f} h[4072]={hp[4072+4096]}", flush=True)

    target, tol = ps.load_ref()
    x = np.arange(1, ps.MAX_X + 1, dtype=np.int64)
    off = ps.offset(x)
    k, n, q, d, delta = ps.norm_root_m7(x)
    code_k = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    u_id = (2.0**27) * (4.0 * d / np.sqrt(n.astype(float)) - 1.0)
    mask7 = (k <= 7)

    fronts = [
        ("F5_dm1+D2_m16", 5, "dm1", 16, 485.5),
        ("F5_dm1+D2_m17", 5, "dm1", 17, 487.5),
        ("F5_dm1+D2_m18", 5, "dm1", 18, 489.5),
        ("F5_mux+D2_dm1", 5, "mux", 0,  493.5),
        ("F6_dm1+D2_m15", 6, "dm1", 15, 501.5),
        ("F6_dm1+D2_m16", 6, "dm1", 16, 503.5),
    ]
    fdata = {}
    for fn, F1, m1, mu2, fcost in fronts:
        D, w1 = pd.div1_lin_tuned(q, delta, 18, F1, m1, "1ms")
        assert not w1
        m2 = "dm1" if mu2 == 0 else "mux"
        P, w2 = pd.div2_lin_tuned(q, D, 19, 18, 1, m2, "1ms", mu2)
        assert not w2
        fdata[fn] = (P, fcost)

    res_all = []
    for nm, hp0 in curves.items():
        print(f"\n--- {nm} ---", flush=True)
        for fn, (P_raw, fcost) in fdata.items():
            for fk_mode in ("cP", "cU"):
                P = (P_raw ^ code_k) if fk_mode == "cP" else P_raw
                T = P >> 6; T0 = T & 1
                H0 = P + hp0[T + 4096]
                U0 = (2 * H0 + T0) ^ (code_k if fk_mode == "cU" else 0)
                e7 = (U0 - u_id)[mask7]
                sp7 = float(e7.max() - e7.min())
                if sp7 > 16.0:
                    continue
                mid7 = 0.5 * float(e7.max() + e7.min())
                sh = int(round(-mid7 / 2.0))
                if int(H0.max()) + sh > 262143: sh = 262143 - int(H0.max())
                if int(H0.min()) + sh < -262144: sh = -262144 - int(H0.min())
                # Also ensure no sign flip at P >= 0 (keep hp[T>=0] >= 0 when P=0):
                for sh_try in (sh, 0, sh + 1, sh - 1):
                    hp = hp0 + sh_try
                    H = P + hp[T + 4096]
                    if int(H.max()) <= 262143 and int(H.min()) >= -262144 and int(np.sum((H ^ P) < 0)) == 0:
                        sh = sh_try
                        break
                else:
                    continue
                U = (2 * H + T0) ^ (code_k if fk_mode == "cU" else 0)
                y0, _ = bm_opt.adjusted(q, U, k)
                if int(np.sum((y0 < (1 << 25)) | (y0 >= (1 << 26)))): continue
                w0 = endpoint_opt.observable(y0, k)
                m33, ch33, _ = ps.solve_lp_exact(w0, off, target, tol, 33)
                y1, _ = bm_opt.adjusted(q, U ^ 1, k)
                w1 = endpoint_opt.observable(y1, k)
                e0 = ((w0.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
                e1 = ((w1.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
                med = int(np.median(e0))
                wb = np.where(np.abs(e1 - med) < np.abs(e0 - med), w1, w0)
                mr33, chr33, _ = ps.solve_lp_exact(wb, off, target, tol, 33)
                if m33 > 0 or mr33 > 0:
                    props = check_lift_l6(hp)
                    print(
                        f"  [{fn:13s} {fcost:5.1f}T {fk_mode}] WIN! sh={sh:+d} sp7={sp7:5.2f} | "
                        f"33={m33/1e6:+6.1f}M({ch33:6.2f}T) R33={mr33/1e6:+6.1f}M({chr33:6.2f}T) | {props}",
                        flush=True,
                    )
                    res_all.append(dict(
                        name=nm, front=fn, fcost=fcost, fk_mode=fk_mode, sh=sh, sp7=round(sp7, 3),
                        m33=int(m33), ch33=round(ch33, 4), mr33=int(mr33), chr33=round(chr33, 4), props=props,
                    ))

    (HERE / "s1024_w8_results.json").write_text(json.dumps(res_all, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    bench_s1024_w8()
    screen_s1024_w8()
