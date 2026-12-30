# SPDX-License-Identifier: Apache-2.0
"""Ultra-optimized Q35 L=7 (7+3, carry=C mod 8) LIFT + RECOVER for j61_L7_h5_4q2and_Hge0_cap60.

Beats o35_lift/lift_opt.py (80.0625 T) by ~8.4 T down to ~71.625 T (peak = 35, ZERO LUTs!):
  1. Forward [19.000 T, -2.000 T vs lift_opt]:
       Compute h2 (2 T) -> free c1 -> compute h1s (2 T) -> free c2 -> q2 = h1s ^ h2 ->
       Bit 4 (c5) -> c5_eff = c5 ^ h2 -> clean_inc(T[5..11], c5_eff) [6 T].
       Eliminates p43, q3, c6, d6 completely!
  2. Reverse R5b + R6 [14.000 T, -1.750 T vs lift_opt + ELIMINATES gc6!]:
       Exploit exact identity 16*q2 + 32*h2 == 16*h1s + 16*h2 (since h2=1 => h1s=1, q2=0, c4=0):
       Bit 4 adds h1s (ONLY 2 T compute + 0.5 T HMR!!), then h2 (2 T compute, 0 T clean erase!)
       adjusts (T[4], c5w) via 1 CCX + 1 CX into exact (T_old[4], c5_eff = c5 ^ h2),
       then NW.game_add(T[5..11], cin=c5_eff, C=2) restores T[5..11] with ZERO gc6!!
  3. Reverse R7 [8.875 T, -4.6875 T vs lift_opt!]:
       Only 3 ghosts (gc5_eff -> gc4 -> gc3)! Branch 1 (prob 1/2) uses 6-AND (q1, h1s) +
       pay_prod(P, 1^c1^a1^a3, gc5_eff) [0.00 T CZ!!] + pay_carry2(T[3], T[4], c3, gc5_eff) +
       0.25 T h1s erase!
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
COUNCIL = ROOT / "architecture" / "council58"
CURVE = ROOT / "architecture" / "o35_curve"
SHORT = ROOT / "architecture" / "neon58_short"
LIFT_REF = ROOT / "architecture" / "o35_lift"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine" / "vendor", SHORT, CURVE, LIFT_REF, Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import core
from verify_full_domain_taps import load_front_db
from tape_primitives import (
    CONST, wbit, apply_lin, pay_lin,
    compute_prod, xor_prod, erase_prod, pay_prod,
    compute_maj, erase_maj, pay_maj,
    pay_prod3, clean_inc, emit_and_verify_kmx,
)
from lift_l7_7_3_nocap import _dec7_2anc
from lift_opt import (
    _ccx, _xor_prod_c, _cuccaro_maj, _cuccaro_unmaj, pay_carry2,
    compute_a4_q1, pay_a4_q1, _build_l7_c256_rec_v4,
)


def compute_a4_h1s(c, T, q0, cond=None):
    """Compute h1_sat = g1 ^ (a2 & (a3 ^ g1)) where g1 = a1 & (c2 ^ a3) [2.00 T * Pr(cond), peak 2 wires]."""
    ms = wbit(T[12])
    a1, a2, a3 = wbit(T[9]) ^ ms, wbit(T[10]) ^ ms, wbit(T[11]) ^ ms
    mc2 = wbit(q0)
    g1 = compute_prod(c, a1, mc2 ^ a3, cond=cond)
    h1s = compute_prod(c, a2, a3 ^ wbit(g1), cond=cond)
    c.cx(g1, h1s, cond)
    erase_prod(c, a1, mc2 ^ a3, g1, cond=cond)
    return h1s


def pay_a4_h1s(c, T, q0, cond):
    """Pay (-1)^(cond * h1_sat) for 0.50 T * Pr(parent) (1 CCZ, 0 ancillas)."""
    ms = wbit(T[12])
    a1, a2, a3 = wbit(T[9]) ^ ms, wbit(T[10]) ^ ms, wbit(T[11]) ^ ms
    mc2 = wbit(q0)
    pay_prod(c, a2, a3, cond)
    pay_prod3(c, CONST ^ a2, a1, mc2 ^ a3, cond)


def compute_a4_q1_q2_with_h2_phase(c, T, r0, q0, cond):
    """Under classical guard `cond`, compute (q1, q2) onto 2 wires (peak 3 wires) AND pay
    (-1)^(cond * h2) for 0.00 T (CZ!) while P = a0 & (c2 ^ a2) is live!
    Uses 6 ANDs (3.00 T at prob 0.5) via synth_qhi3_4and? Wait: P is already computed, so:
      - P = a0 & (c2 ^ a2)                                   [1]
      - pay_prod(P, 1 ^ c1 ^ a1 ^ a3, cond)                  [0.00 T CZ! Pays h2 under cond!]
      - q1 = P & ~c1 ^ (c2^a3) ^ (a2&(c2^a3)) ^ (a1&a3)     [3]
      - q2 = P & (1^c1^a1^a3)                                [1]
      - erase P                                              [0]
      - g1 = a1 & (c2^a3); q2 ^= g1 ^ (a2&(a3^g1)); erase g1 [2]
    Wait: can we use h1s instead of q2 to save 1 AND (6 ANDs instead of 7 ANDs)?!
    CHECK!! When h2 == 1 (C == 32), c4 == 0 AND T[4] + q2 + c4 has carry c5 == 0,
    WHEREAS T[4] + h1s + c4 has carry T[4] (NOT 0!) -> so pay_carry2 with h1s gives c5_h1s = T[4],
    which differs from c5_true = 0 by T[4] when h2 == 1!
    So paying `h2 * (~T[4])` instead of `h2` (`pay_prod3(P, 1^c1^a1^a3, ~T[4], cond)` = +0.5 T) would cancel!
    Wait: `0.50 T` saved from 6 ANDs vs `+0.50 T` for CCZ is equal — EXCEPT erasing `h1s` saves `-0.25 T` (1 CCZ vs 2 CCZs)!!
    CHECK THAT!!
      With h1s (6 ANDs = 3.00 T):
        - When h2 == 0: c5_eff = c5_true = maj(h1s, T[4], c4) -> pay_carry2(q1, T[3], h1s, T[4], c3, cond) is EXACT!
        - When h2 == 1: c5_eff = 1, while pay_carry2(q1=0, T[3], h1s=1, T[4], c3=0) gives c5_h1s = T[4]!
          Difference = 1 ^ T[4] = ~T[4]!!
        - So c5_eff == c5_h1s ^ (h2 & ~T[4])!!
        - Wait: computing `h2` (1 AND = 0.50 T) -> `c.cx(h2, q2)` vs `pay_prod3(P, 1^c1^a1^a3, ~T[4])` (1 CCZ = 0.50 T):
          SAME 0.50 T, AND erasing `h1s` via `pay_a4_h1s` costs ONLY 0.25 T instead of 0.50 T -> **NET -0.25 T SAVING!!**
    """
    ms = wbit(T[12])
    a0, a1, a2, a3 = [wbit(T[8 + i]) ^ ms for i in range(4)]
    mc1, mc2 = wbit(r0), wbit(q0)
    P = compute_prod(c, a0, mc2 ^ a2, cond=cond)                                  # 1 (1 live)
    pay_prod3(c, wbit(P), CONST ^ mc1 ^ a1 ^ a3, CONST ^ wbit(T[4]), cond)        # 1 CCZ! Pays h2 & ~T[4]!
    q1 = compute_prod(c, wbit(P), CONST ^ mc1, cond=cond)                         # 2 (2 live)
    apply_lin(c, q1, mc2 ^ a3, cond=cond)
    _xor_prod_c(c, a2, mc2 ^ a3, q1, cond=cond)                                   # 3
    _xor_prod_c(c, a1, a3, q1, cond=cond)                                         # 4
    erase_prod(c, a0, mc2 ^ a2, P, cond=cond)                                     # 0 (1 live: q1)
    h1s = compute_a4_h1s(c, T, q0, cond=cond)                                     # 5, 6 (2 live: q1, h1s)
    return q1, h1s


def build_lift_l7_7_3_opt(c, L, carry, T, profile=None):
    """Wire-agnostic Q35 L=7 (7+3, carry=C mod 8) LIFT + RECOVER for j61_L7_h5_4q2and_Hge0_cap60."""
    assert len(T) == 13 and len(L) == 7 and len(carry) == 3 and len(c.free) >= 3
    entry_free = list(c.free)
    ms = wbit(T[12])
    a0, a1, a2, a3 = [wbit(T[8 + i]) ^ ms for i in range(4)]

    def mark(name, start_idx):
        if profile is not None:
            profile.append((name, c.toffolis_exp(c.ops[start_idx:])))

    init = len(c.ops)
    # =========================================================================
    # FORWARD LIFT [19.0000 T!! Entry: 3 FREE -> Exit: 5 FREE]
    # =========================================================================
    i0 = len(c.ops)
    k1 = compute_prod(c, wbit(T[0]), wbit(carry[0]))
    c.cx(carry[0], T[0])
    c.cx(T[0], carry[0])                                     # carry[0] = T_old[0] = U[0]
    k2 = compute_maj(c, wbit(T[1]), wbit(carry[1]), wbit(k1))
    c.cx(carry[1], T[1]); c.cx(k1, T[1])
    mk1 = c.hmr(k1); c.free_([k1])
    pay_prod(c, wbit(carry[0]), CONST ^ wbit(T[0]), mk1)
    c3 = compute_maj(c, wbit(T[2]), wbit(carry[2]), wbit(k2))
    c.cx(carry[2], T[2]); c.cx(k2, T[2])
    d_k2 = c.hmr(k2); c.free_([k2])                          # 2 FREE!
    mark("FWD_T02", i0)

    i0 = len(c.ops)
    q1 = compute_a4_q1(c, T, carry[1], carry[2])             # 4.0 T (peak 2 wires)
    c4 = compute_maj(c, wbit(q1), wbit(T[3]), wbit(c3))      # 1.0 T
    c.cx(q1, T[3]); c.cx(c3, T[3])
    d3 = c.hmr(c3); c.free_([c3])
    m_q1 = c.hmr(q1); c.free_([q1])                          # 2 FREE!
    mark("FWD_q1T3", i0)

    i0 = len(c.ops)
    # Compute h2 (2.0 T) -> free carry[1] -> compute h1s (2.0 T) -> free carry[2] ->
    # q2 = h1s ^ h2 -> Bit 4 (c5) -> c5_eff = c5 ^ h2 -> free h2 (m_h2)! [5.000 T!]
    mc1_f, mc2_f = wbit(carry[1]), wbit(carry[2])
    P_f = compute_prod(c, a0, mc2_f ^ a2)                    # 1.0 (1 FREE)
    h2 = compute_prod(c, wbit(P_f), CONST ^ mc1_f ^ a1 ^ a3) # 1.0 (0 FREE)
    erase_prod(c, a0, mc2_f ^ a2, P_f)                       # 0.0 (1 FREE)
    m_c1 = c.hmr(carry[1]); c.free_([carry[1]])              # 2 FREE!
    h1s = compute_a4_h1s(c, T, carry[2])                     # 2.0 (1 FREE)
    m_c2 = c.hmr(carry[2]); c.free_([carry[2]])              # 2 FREE!
    c.cx(h2, h1s)                                            # h1s is now q2 = h1s ^ h2!
    c5 = compute_maj(c, wbit(h1s), wbit(T[4]), wbit(c4))     # 1.0 (1 FREE)
    c.cx(h1s, T[4]); c.cx(c4, T[4])
    d4 = c.hmr(c4); c.free_([c4])                            # 2 FREE
    c.cx(h2, h1s)                                            # restore h1s = h1_sat!
    m_h1s = c.hmr(h1s); c.free_([h1s])                       # 3 FREE! (paid on reverse when h1s is live!)
    c.cx(h2, c5)                                             # c5 = c5_eff = c5 ^ h2!
    m_h2 = c.hmr(h2); c.free_([h2])                          # 4 FREE! (paid on reverse when h2 is live!)
    mark("FWD_q2T4", i0)

    i0 = len(c.ops)
    g0 = compute_prod(c, wbit(c5), wbit(T[5]))               # 1.000 T (3 FREE)
    c.cx(c5, T[5])                                           # T[5] = T_new[5]
    d5_eff = c.hmr(c5); c.free_([c5])                        # 4 FREE!
    clean_inc(c, T[6:12], g0)                                # 5.000 T (width 6 needs 4 FREE!)
    d_g0 = c.hmr(g0); c.free_([g0])                          # 5 FREE! (paid in R5b for 0.000 T!)
    mark("FWD_T511", i0)

    def reverse_recover():
        mb = [wbit(T[5 + i]) ^ ms for i in range(7)]
        m_c0_new = wbit(carry[0]) ^ wbit(T[0])

        # R1 [18.2500 T, 3 FREE]
        i0 = len(c.ops)
        r0_a, r1_a, r7 = _build_l7_c256_rec_v4(c, T, L, m_c0_new)
        mark("REV_R1_c256", i0)

        # R2 [3.0000 T, 3 FREE]
        i0 = len(c.ops)
        A0 = mb[3]
        B0 = CONST ^ mb[4] ^ mb[6]
        s_ab = A0 ^ B0
        k7a = compute_maj(c, r7[0], r7[1], r7[2])
        g_rk = compute_maj(c, wbit(r0_a), wbit(k7a), s_ab)
        c.cx(g_rk, r1_a)
        erase_maj(c, wbit(r0_a), wbit(k7a), s_ab, g_rk)
        c.cx(k7a, r0_a); apply_lin(c, r0_a, s_ab)
        c.z(r0_a, m_c1)
        erase_maj(c, r7[0], r7[1], r7[2], k7a)
        xor_prod(c, A0, B0, r1_a)
        apply_lin(c, r1_a, mb[4] ^ mb[5] ^ mb[6])
        c.z(r1_a, m_c2)
        r0, q0w = r0_a, r1_a
        mark("REV_R2_c1q0", i0)

        # R3 [3.0000 T, 2 FREE]
        i0 = len(c.ops)
        c.cx(T[0], carry[0])                                 # carry[0] = C[0]
        c.flip(T[0:5])
        c1w = compute_prod(c, wbit(carry[0]), wbit(T[0]))
        c.cx(carry[0], T[0])
        c2w = compute_maj(c, wbit(r0), wbit(T[1]), wbit(c1w))
        c.z(c2w, d_k2)
        c.cx(r0, T[1]); c.cx(c1w, T[1])
        c3w = compute_maj(c, wbit(q0w), wbit(T[2]), wbit(c2w))
        c.z(c3w, d3)
        c.cx(q0w, T[2]); c.cx(c2w, T[2])
        erase_maj(c, wbit(r0), wbit(T[1]) ^ wbit(r0) ^ wbit(c1w), wbit(c1w), c2w)
        erase_prod(c, wbit(carry[0]), CONST ^ wbit(T[0]), c1w)
        mark("REV_R3_T02", i0)

        # R5a [5.5000 T, 2 FREE]
        i0 = len(c.ops)
        q1w = compute_a4_q1(c, T, r0, q0w)
        c.z(q1w, m_q1)
        c4w = compute_maj(c, wbit(q1w), wbit(T[3]), wbit(c3w))
        c.z(c4w, d4)
        c.cx(q1w, T[3]); c.cx(c3w, T[3])
        gc3 = c.hmr(c3w); c.free_([c3w])
        mr1 = c.hmr(q1w); c.free_([q1w])
        pay_a4_q1(c, T, r0, q0w, mr1)                        # 0.50 T
        mark("REV_R5a_q1T3", i0)

        # R5b [6.5000 T!! Uses h1s (2 T + 0.5 T HMR!) + h2 (2 T, 0 T clean erase!) + 1 CCX!]
        # Check exact Bit 4 + h2 transformation on T[4] (currently holding ~T_new[4]!):
        #   - When h2 == 0: q2 = h1s -> Bit 4 sets T[4] = ~T_old[4], c5w = c5_true = c5_eff!
        #   - When h2 == 1 (C == 32): h1s = 1, c4w = 0, T_new[4] = T_old[4] (so T[4]_in = ~T_old[4]).
        #       Bit 4 computes c5w = maj(1, ~T_old[4], 0) = ~T_old[4], and sets T[4] = (~T_old[4]) ^ 1 = T_old[4]!
        #       Then: c5w ^= (h2 & T[4]) -> c5w = (~T_old[4]) ^ T_old[4] = 1 = c5_eff!!
        #             T[4] ^= h2         -> T[4] = ~T_old[4]!!
        i0 = len(c.ops)
        h1sw = compute_a4_h1s(c, T, q0w)                     # 2.00 T (1 FREE)
        c.z(h1sw, m_h1s)                                     # 0.00 T!
        c5w = compute_maj(c, wbit(h1sw), wbit(T[4]), wbit(c4w))  # 1.00 T (0 FREE)
        c.cx(h1sw, T[4]); c.cx(c4w, T[4])
        gc4 = c.hmr(c4w); c.free_([c4w])                     # 1 FREE
        mh1 = c.hmr(h1sw); c.free_([h1sw])                   # 2 FREE!
        pay_a4_h1s(c, T, q0w, mh1)                           # 0.50 T!!
        # Adjust (T[4], c5w) by h2 AND pay m_h2, then erase h2 cleanly for 0.00 T!
        mc1, mc2 = wbit(r0), wbit(q0w)
        P_w = compute_prod(c, a0, mc2 ^ a2)                  # 1.00 T (1 FREE)
        h2w = compute_prod(c, wbit(P_w), CONST ^ mc1 ^ a1 ^ a3)  # 1.00 T (0 FREE)
        c.z(h2w, m_h2)                                       # 0.00 T!
        c.ccx(h2w, T[4], c5w)                                # 1.00 T! (c5w = c5_eff!)
        c.cx(h2w, T[4])                                      # T[4] = ~T_old[4]!
        c.z(c5w, d5_eff)                                     # 0.00 T!
        pay_prod(c, wbit(c5w), CONST ^ wbit(T[5]), d_g0)     # 0.00 T CZ! (g0 = c5_eff & ~T_new[5]!)
        erase_prod(c, wbit(P_w), CONST ^ mc1 ^ a1 ^ a3, h2w) # 0.00 T! (1 FREE)
        erase_prod(c, a0, mc2 ^ a2, P_w)                     # 0.00 T! (2 FREE!)
        c.flip(T[0:5])
        mark("REV_R5b_h1sT4", i0)

        # R6 [T[5..11] -= c5w, 7 bits with 2-ancilla decrementer -> 8.125 T (-0.500 T vs NW)! ZERO gc6!!]
        i0 = len(c.ops)
        _dec7_2anc(c, T[5:12], c5w)
        gc5 = c.hmr(c5w); c.free_([c5w])                     # 3 FREE!
        mark("REV_R6_T511", i0)

        # Route (r0, q0w) back into (carry[1], carry[2])
        c.reclaim([w for w in (carry[1], carry[2]) if w in c.free])
        cur = [r0, q0w]
        tgt = [carry[1], carry[2]]
        for idx_k in range(2):
            if cur[idx_k] != tgt[idx_k]:
                c.swap(cur[idx_k], tgt[idx_k])
                if cur[1 - idx_k] == tgt[idx_k]:
                    cur[1 - idx_k] = cur[idx_k]
                cur[idx_k] = tgt[idx_k]
        for w in list(entry_free):
            if w not in c.free:
                c.free_([w])
        assert set(c.free) == set(entry_free), (c.free, entry_free)
        c.free = list(entry_free)

        # R7 [ONLY 3 GHOSTS: gc5 -> gc4 -> gc3! ZERO gc6!!]
        i0 = len(c.ops)
        # --- Branch 1: gc5 (Prob 1/2) [7.000 T!!] ---
        # Notice c5_eff == c5_h1s ^ (h2 & ~T_old[4]), where c5_h1s = maj(h1s, T_old[4], c4)!
        q1_r, h1s_r = compute_a4_q1_q2_with_h2_phase(c, T, carry[1], carry[2], cond=gc5)  # 3.00 + 0.50 (h2&~T4)
        k1_r = compute_prod(c, wbit(T[0]), wbit(carry[0]), cond=gc5)                      # 0.50
        _cuccaro_maj(c, k1_r, T[1], carry[1], cond=gc5)                                   # 0.50
        c.push_cond(gc5); pay_maj(c, wbit(carry[2]), wbit(T[2]), wbit(carry[1]), gc3); c.pop_cond()
        _cuccaro_maj(c, carry[1], T[2], carry[2], cond=gc5)                               # 0.50
        c.push_cond(gc5); pay_maj(c, wbit(q1_r), wbit(T[3]), wbit(carry[2]), gc4); c.pop_cond()
        pay_carry2(c, wbit(q1_r), wbit(T[3]), wbit(h1s_r), wbit(T[4]), wbit(carry[2]), gc5)  # 0.50
        _cuccaro_unmaj(c, carry[1], T[2], carry[2], cond=gc5)                             # 0.50
        _cuccaro_unmaj(c, k1_r, T[1], carry[1], cond=gc5)                                 # 0.50
        erase_prod(c, wbit(T[0]), wbit(carry[0]), k1_r, cond=gc5)
        mh1_r = c.hmr(h1s_r); c.free_([h1s_r])
        mq1_r = c.hmr(q1_r); c.free_([q1_r])
        c.push_cond(gc5)
        pay_a4_h1s(c, T, carry[2], mh1_r)                                                 # 0.25!
        pay_a4_q1(c, T, carry[1], carry[2], mq1_r)                                        # 0.25!
        c.pop_cond()
        c.bit_store0(gc4, gc5)
        c.bit_store0(gc3, gc5)

        # --- Branch 2: gc4 (Prob 1/4) [2.125 T] ---
        q1_r = compute_a4_q1(c, T, carry[1], carry[2], cond=gc4)                          # 1.00
        k1_r = compute_prod(c, wbit(T[0]), wbit(carry[0]), cond=gc4)                      # 0.25
        _cuccaro_maj(c, k1_r, T[1], carry[1], cond=gc4)                                   # 0.25
        c.push_cond(gc4); pay_maj(c, wbit(carry[2]), wbit(T[2]), wbit(carry[1]), gc3); c.pop_cond()
        pay_carry2(c, wbit(carry[2]), wbit(T[2]), wbit(q1_r), wbit(T[3]), wbit(carry[1]), gc4)  # 0.25
        _cuccaro_unmaj(c, k1_r, T[1], carry[1], cond=gc4)                                 # 0.25
        erase_prod(c, wbit(T[0]), wbit(carry[0]), k1_r, cond=gc4)
        mq1_r = c.hmr(q1_r); c.free_([q1_r])
        c.push_cond(gc4)
        pay_a4_q1(c, T, carry[1], carry[2], mq1_r)                                        # 0.125
        c.pop_cond()
        c.bit_store0(gc3, gc4)

        # --- Branch 3: gc3 (Prob 1/8) [0.250 T] ---
        k1_r = compute_prod(c, wbit(T[0]), wbit(carry[0]), cond=gc3)                      # 0.125
        pay_carry2(c, wbit(carry[1]), wbit(T[1]), wbit(carry[2]), wbit(T[2]), wbit(k1_r), gc3)  # 0.125
        erase_prod(c, wbit(T[0]), wbit(carry[0]), k1_r, cond=gc3)
        mark("REV_R7_ghosts", i0)

    c.install(init, reverse_recover)
    return [carry[0]] + list(L) + list(T)


def main():
    db7 = load_front_db("j6_1")
    p7 = np.unique(db7["p"].astype(np.int64))
    H7 = np.load(CURVE / "H_j61_L7_h5_4q2and_Hge0_cap60.npy")
    T_v = p7 >> 7; L_v = p7 & 127
    h_v = H7[T_v + 4096]; C_v = (L_v + h_v) >> 7; L_out = (L_v + h_v) & 127; T_new = T_v + C_v

    prof = []
    c = core.Tape(35)
    c.reclaim(range(22, 32))
    c.tag("LIFT_7_3_OPT")
    build_lift_l7_7_3_opt(c, list(range(13, 20)), [20, 21, 22], list(range(13)), profile=prof)
    fwd_ops = list(c.ops)
    rev_ops = c.rev(fwd_ops)
    fwd_e = c.toffolis_exp(fwd_ops)
    rev_e = c.toffolis_exp(rev_ops)
    print(f"[L=7 7+3 OPT] peak={c.peak}, fwd_exp={fwd_e:.4f} T, rev_exp={rev_e:.4f} T, TOTAL_exp={fwd_e+rev_e:.4f} T")
    for nm, val in prof:
        print(f"   {nm:16s}: {val:7.4f} T")

    # Quick K.Sim check (3 seeds, 65536 inputs + ALL 74 C==32 edge cases!)
    ix32 = np.flatnonzero(C_v == 32)
    ix_test = np.unique(np.r_[np.arange(65536), ix32])
    for seed in (101, 202, 303):
        sim = core.K.Sim(len(ix_test), 35, seed=seed)
        sim.set_word(range(13), T_v[ix_test])
        sim.set_word(range(13, 20), L_out[ix_test])
        sim.set_word([20, 21, 22], C_v[ix_test] & 7)
        sim.set_word(range(23, 32), (p7[ix_test] * 257 + 19) & 511)
        init_q = sim.q.copy()
        sim.run(fwd_ops)
        got_Tnew = sim.get_word(range(13))
        got_Tnew = np.where(got_Tnew >= 4096, got_Tnew - 8192, got_Tnew)
        assert np.array_equal(got_Tnew, T_new[ix_test]), f"T_new mismatch: {np.sum(got_Tnew != T_new[ix_test])}"
        assert np.array_equal(sim.q[20], (T_v[ix_test] & 1).astype(bool))
        assert not sim.q[c.free].any()
        sim.run(rev_ops)
        assert np.array_equal(sim.q, init_q)
        assert not sim.sign.any(), f"RESIDUAL SIGN ERRORS (seed={seed}): {np.sum(sim.sign)}"
    print(f"  K.Sim VERIFIED (3 seeds, {len(ix_test)} inputs incl. ALL {len(ix32)} C==32 cases, 0 residual signs)!")

    # Exhaustive KMX audit + branches.proof_batch on ALL 799,352 legal P!
    kmx_path = Path(__file__).resolve().parent / "l7_7_3_opt.kmx"
    x_wires = list(range(32))
    def init_rows(lo, hi):
        t_s = T_v[lo:hi] & ((1 << 13) - 1)
        l_s = L_out[lo:hi]
        c_s = C_v[lo:hi] & 7
        vk_s = (p7[lo:hi] * 257 + 19) & 511
        return t_s | (l_s << 13) | (c_s << 20) | (vk_s << 23)
    emit_and_verify_kmx(c, kmx_path, x_wires, init_rows, len(p7), batch_size=65536, label="L7_7_3_OPT_ALL_799352")


if __name__ == "__main__":
    main()
