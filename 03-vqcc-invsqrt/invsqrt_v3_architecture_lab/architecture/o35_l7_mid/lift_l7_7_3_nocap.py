# SPDX-License-Identifier: Apache-2.0
"""Ultra-optimized Q35 L=7 (7+3, carry=C mod 8) LIFT + RECOVER for C in [-1, 32] curves
(works identically on BOTH K10_ex_nh5_off119 AND j61_L7_h5_4q2and_nocap_ubm1!).

Key breakthroughs:
  1. Uses exact 2-AND BOTH-SIDES formula h1s_nc = h1s ^ is_neg = g1_nc ^ (a2 & (a3 ^ g1_nc))
     where g1_nc = (a1 ^ c2) & (c2 ^ a3) — SAME 2.00 T / 0.50 T HMR as Hge0_cap60!!
  2. Uses exact 2-AND BOTH-SIDES formula is_neg = (~a3) & (~a2) & c2 (0 errors on BOTH T_old and T_new!)
     and c5_eff = c5 ^ h2_pos ^ is_neg (handles BOTH C==32 AND C==-1 with ZERO sign extension!).
  3. Custom 2-ancilla 7-bit decrementer in R6 (8.125 T vs NW.game_add's 8.625 T, -0.500 T!).
  4. Total expected cost: ~77.0 T (peak = 35, 3 clean -> 5 clean, ZERO LUTs!).
"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COUNCIL = ROOT / "architecture" / "council58"
CURVE = ROOT / "architecture" / "o35_curve"
SHORT = ROOT / "architecture" / "neon58_short"
LIFT_REF = ROOT / "architecture" / "o35_lift"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine" / "vendor", SHORT, CURVE, LIFT_REF):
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
from lift_opt import (
    _xor_prod_c, _cuccaro_maj, _cuccaro_unmaj, pay_carry2,
    compute_a4_q1, pay_a4_q1, _build_l7_c256_rec_v4,
)


def compute_a4_h1s_nc(c, T, q0, cond=None):
    """Compute h1s_nc = h1s ^ is_neg = g1 ^ (a2 & (a3 ^ g1)), g1 = (a1^c2) & (c2^a3) [2.00 T * Pr(cond)]."""
    ms = wbit(T[12])
    a1, a2, a3 = wbit(T[9]) ^ ms, wbit(T[10]) ^ ms, wbit(T[11]) ^ ms
    mc2 = wbit(q0)
    g1 = compute_prod(c, a1 ^ mc2, mc2 ^ a3, cond=cond)
    h1s = compute_prod(c, a2, a3 ^ wbit(g1), cond=cond)
    c.cx(g1, h1s, cond)
    erase_prod(c, a1 ^ mc2, mc2 ^ a3, g1, cond=cond)
    return h1s


def pay_a4_h1s_nc(c, T, q0, cond):
    """Pay (-1)^(cond * h1s_nc) for 0.50 T * Pr(parent) (1 CCZ, 0 ancillas)."""
    ms = wbit(T[12])
    a1, a2, a3 = wbit(T[9]) ^ ms, wbit(T[10]) ^ ms, wbit(T[11]) ^ ms
    mc2 = wbit(q0)
    pay_prod(c, a2, a3, cond)
    pay_prod3(c, CONST ^ a2, a1 ^ mc2, mc2 ^ a3, cond)


def compute_a4_q1_h1s_nc_with_h2_phase(c, T, r0, q0, cond):
    """Under classical guard `cond`, compute (q1, h1s_nc) onto 2 wires (peak 3 wires) AND pay:
      (-1)^(cond * (h2_pos & ~T[4]))  [0.50 T CCZ via P = a0&(c2^a2)!]
      (-1)^(cond * is_neg)            [0.50 T CCZ: is_neg = (~a3)&(~a2)&c2!]
    Verify exact c5_eff = c5_h1s_nc ^ (h2_pos & ~T[4]) ^ is_neg:
      - Normal (h2_pos=0, is_neg=0): q2 = h1s_nc -> c5_h1s_nc == c5_true == c5_eff!
      - C == 32 (h2_pos=1, is_neg=0): q2 = 0, h1s_nc = 1, c4 = 0 -> c5_h1s_nc = T[4], c5_eff = 1 -> diff = ~T[4]!
      - C == -1 (h2_pos=0, is_neg=1): q2 = 1 = h1s_nc -> c5_h1s_nc = c5_true = 1, c5_eff = 0 -> diff = 1 = is_neg!
    """
    ms = wbit(T[12])
    a0, a1, a2, a3 = [wbit(T[8 + i]) ^ ms for i in range(4)]
    mc1, mc2 = wbit(r0), wbit(q0)
    pay_prod3(c, CONST ^ a3, CONST ^ a2, mc2, cond)                               # 0.50 T * Pr(cond)! Pays is_neg!
    P = compute_prod(c, a0, mc2 ^ a2, cond=cond)                                  # 1
    pay_prod3(c, wbit(P), CONST ^ mc1 ^ a1 ^ a3, CONST ^ wbit(T[4]), cond)        # 0.50 T * Pr(cond)! Pays h2_pos&~T4!
    q1 = compute_prod(c, wbit(P), CONST ^ mc1, cond=cond)                         # 2
    apply_lin(c, q1, mc2 ^ a3, cond=cond)
    _xor_prod_c(c, a2, mc2 ^ a3, q1, cond=cond)                                   # 3
    _xor_prod_c(c, a1, a3, q1, cond=cond)                                         # 4
    erase_prod(c, a0, mc2 ^ a2, P, cond=cond)                                     # 0
    h1s = compute_a4_h1s_nc(c, T, q0, cond=cond)                                  # 5, 6
    return q1, h1s


def _dec7_2anc(c, regs, cin):
    """Decrement 7-bit register `regs[0..6]` by 1-bit `cin` using ONLY 2 clean wires [8.125 T vs NW 8.625 T!].
    Regs enter as T_new[5..11], exit as T_old[5..11] = T_new[5..11] - cin (mod 128)."""
    assert len(regs) == 7 and len(c.free) >= 2
    # x_j = ~T_new[5+j]. After flipping regs[j] ^= p_j, when p_j=1 we had T_new[5+j]=0 so T_old[5+j]=1!
    # Thus p_k = cin & T_old[5] & ... & T_old[5+k-1] == cin & x_0 & ... & x_{k-1}!!
    u = compute_prod(c, wbit(cin), CONST ^ wbit(regs[0]))    # p1 = cin & ~T_new[5] (1.0 T, 1 free)
    c.cx(cin, regs[0])                                       # regs[0] = T_old[5]
    v = compute_prod(c, wbit(u), CONST ^ wbit(regs[1]))      # p2 = p1 & ~T_new[6] (1.0 T, 0 free)
    c.cx(u, regs[1])                                         # regs[1] = T_old[6]
    m1 = c.hmr(u); c.free_([u])
    pay_prod(c, wbit(cin), wbit(regs[0]), m1)                # 0.000 T CZ!! (1 free!)
    u = compute_prod(c, wbit(v), CONST ^ wbit(regs[2]))      # p3 = p2 & ~T_new[7] (1.0 T, 0 free)
    c.cx(v, regs[2])                                         # regs[2] = T_old[7]
    m2 = c.hmr(v); c.free_([v])                              # 1 free! (paid below with m3, m4!)
    v = compute_prod(c, wbit(u), CONST ^ wbit(regs[3]))      # p4 = p3 & ~T_new[8] (1.0 T, 0 free)
    c.cx(u, regs[3])                                         # regs[3] = T_old[8]
    m3 = c.hmr(u); c.free_([u])                              # 1 free!
    u = compute_prod(c, wbit(v), CONST ^ wbit(regs[4]))      # p5 = p4 & ~T_new[9] (1.0 T, 0 free)
    c.x(regs[5])
    c.ccx(u, regs[5], regs[6])                               # regs[6] ^= p5 & ~T_new[10] (1.0 T!)
    c.x(regs[5])
    c.cx(u, regs[5])                                         # regs[5] = T_old[10]
    erase_prod(c, wbit(v), CONST ^ wbit(regs[4]), u)         # 0.000 T!! (regs[4] still T_new[9]! 1 free!)
    c.cx(v, regs[4])                                         # regs[4] = T_old[9]
    m4 = c.hmr(v); c.free_([v])                              # 2 FREE WIRES!!
    # Pay m4 (prob 1/2), m3 (prob 1/4), m2 (prob 1/8) together! [1.500 + 0.500 + 0.125 = 2.125 T!]
    # Branch m4 (prob 1/2):
    t1 = compute_prod(c, wbit(cin), wbit(regs[0]), cond=m4)  # 0.50
    c.push_cond(m4); pay_prod(c, wbit(t1), wbit(regs[1]), m2); c.pop_cond()  # 0.00 CZ!
    t2 = compute_prod(c, wbit(t1), wbit(regs[1]), cond=m4)   # 0.50
    c.push_cond(m4)
    pay_prod(c, wbit(t2), wbit(regs[2]), m3)                 # 0.00 CZ!
    pay_prod3(c, wbit(t2), wbit(regs[2]), wbit(regs[3]), m4) # 0.50 CCZ!
    c.pop_cond()
    erase_prod(c, wbit(t1), wbit(regs[1]), t2, cond=m4)
    erase_prod(c, wbit(cin), wbit(regs[0]), t1, cond=m4)
    c.bit_store0(m3, m4)
    c.bit_store0(m2, m4)
    # Branch m3 (prob 1/4):
    t1 = compute_prod(c, wbit(cin), wbit(regs[0]), cond=m3)  # 0.25
    c.push_cond(m3)
    pay_prod(c, wbit(t1), wbit(regs[1]), m2)                 # 0.00 CZ!
    pay_prod3(c, wbit(t1), wbit(regs[1]), wbit(regs[2]), m3) # 0.25 CCZ!
    c.pop_cond()
    erase_prod(c, wbit(cin), wbit(regs[0]), t1, cond=m3)
    c.bit_store0(m2, m3)
    # Branch m2 (prob 1/8):
    pay_prod3(c, wbit(cin), wbit(regs[0]), wbit(regs[1]), m2)  # 0.125 CCZ!


def build_lift_l7_7_3_nocap(c, L, carry, T, profile=None):
    """Wire-agnostic Q35 L=7 (7+3, carry=C mod 8) LIFT + RECOVER for C in [-1, 32] curves."""
    assert len(T) == 13 and len(L) == 7 and len(carry) == 3 and len(c.free) >= 3
    entry_free = list(c.free)
    ms = wbit(T[12])
    a0, a1, a2, a3 = [wbit(T[8 + i]) ^ ms for i in range(4)]

    def mark(name, start_idx):
        if profile is not None:
            profile.append((name, c.toffolis_exp(c.ops[start_idx:])))

    init = len(c.ops)
    # =========================================================================
    # FORWARD LIFT [21.0000 T! Entry: 3 FREE -> Exit: 5 FREE]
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
    d_k2 = c.hmr(k2); c.free_([k2])                          # 2 FREE
    mark("FWD_T02", i0)

    i0 = len(c.ops)
    q1 = compute_a4_q1(c, T, carry[1], carry[2])             # 4.0 T
    c4 = compute_maj(c, wbit(q1), wbit(T[3]), wbit(c3))      # 1.0 T
    c.cx(q1, T[3]); c.cx(c3, T[3])
    d3 = c.hmr(c3); c.free_([c3])
    m_q1 = c.hmr(q1); c.free_([q1])                          # 2 FREE
    mark("FWD_q1T3", i0)

    i0 = len(c.ops)
    # Compute h2_pos (2 T) -> free c1 -> compute h1s_nc (2 T) -> compute is_neg (2 T) -> free c2 ->
    # q2 = h1s_nc ^ h2_pos -> Bit 4 (c5) -> c5_eff = c5 ^ h2_pos ^ is_neg -> free h1s_nc, h2_pos, is_neg!
    mc1_f, mc2_f = wbit(carry[1]), wbit(carry[2])
    P_f = compute_prod(c, a0, mc2_f ^ a2)                    # 1.0 (1 FREE)
    h2 = compute_prod(c, wbit(P_f), CONST ^ mc1_f ^ a1 ^ a3) # 1.0 (0 FREE)
    erase_prod(c, a0, mc2_f ^ a2, P_f)                       # 0.0 (1 FREE)
    m_c1 = c.hmr(carry[1]); c.free_([carry[1]])              # 2 FREE!
    h1s = compute_a4_h1s_nc(c, T, carry[2])                  # 2.0 (1 FREE; live: c4, h2, h1s)
    # Bit 4: q2 = h1s_nc ^ h2_pos!
    c.cx(h2, h1s)                                            # h1s is now q2!
    c5 = compute_maj(c, wbit(h1s), wbit(T[4]), wbit(c4))     # 1.0 (0 FREE; live: c4, h2, h1s, c5)
    c.cx(h1s, T[4]); c.cx(c4, T[4])
    d4 = c.hmr(c4); c.free_([c4])                            # 1 FREE
    c.cx(h2, h1s)                                            # restore h1s = h1s_nc!
    m_h1s = c.hmr(h1s); c.free_([h1s])                       # 2 FREE!
    c.cx(h2, c5)                                             # c5 ^= h2_pos
    m_h2 = c.hmr(h2); c.free_([h2])                          # 3 FREE!
    # Now compute is_neg = (~a3) & (~a2) & c2 and XOR into c5! (2.0 T, 0 T erase!)
    gn = compute_prod(c, CONST ^ a3, CONST ^ a2)             # 1.0 (2 FREE)
    xor_prod(c, wbit(gn), mc2_f, c5)                         # 1.0 (c5 = c5_eff = c5 ^ h2_pos ^ is_neg!!)
    erase_prod(c, CONST ^ a3, CONST ^ a2, gn)                # 0.0 (3 FREE)
    m_c2 = c.hmr(carry[2]); c.free_([carry[2]])              # 4 FREE!!
    mark("FWD_q2T4", i0)

    i0 = len(c.ops)
    g0 = compute_prod(c, wbit(c5), wbit(T[5]))               # 1.0 (3 FREE)
    c.cx(c5, T[5])                                           # T[5] = T_new[5]
    d5_eff = c.hmr(c5); c.free_([c5])                        # 4 FREE!
    clean_inc(c, T[6:12], g0)                                # 5.0 (width 6 needs 4 FREE!)
    d_g0 = c.hmr(g0); c.free_([g0])                          # 5 FREE!!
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
        c.cx(T[0], carry[0])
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
        pay_a4_q1(c, T, r0, q0w, mr1)
        mark("REV_R5a_q1T3", i0)

        # R5b [8.5000 T: h1s_nc (2.5) + Bit 4 (1.0) + h2_pos (3.0) + is_neg (2.0)!]
        # Notice: at C==-1, h1s_nc == q2 == 1 -> Bit 4 ALREADY computes T_old[4] and c5w=1,
        # so we ONLY need c5w ^= is_neg (xor_prod, ZERO CCX on T[4]!) to get c5_eff!
        i0 = len(c.ops)
        h1sw = compute_a4_h1s_nc(c, T, q0w)                  # 2.00 (1 FREE)
        c.z(h1sw, m_h1s)                                     # 0.00
        c5w = compute_maj(c, wbit(h1sw), wbit(T[4]), wbit(c4w))  # 1.00 (0 FREE)
        c.cx(h1sw, T[4]); c.cx(c4w, T[4])
        gc4 = c.hmr(c4w); c.free_([c4w])                     # 1 FREE
        mh1 = c.hmr(h1sw); c.free_([h1sw])                   # 2 FREE!
        pay_a4_h1s_nc(c, T, q0w, mh1)                        # 0.50!
        mc1, mc2 = wbit(r0), wbit(q0w)
        P_w = compute_prod(c, a0, mc2 ^ a2)                  # 1.00 (1 FREE)
        h2w = compute_prod(c, wbit(P_w), CONST ^ mc1 ^ a1 ^ a3)  # 1.00 (0 FREE)
        c.z(h2w, m_h2)                                       # 0.00
        c.ccx(h2w, T[4], c5w)                                # 1.00
        c.cx(h2w, T[4])                                      # T[4] = ~T_old[4]
        erase_prod(c, wbit(P_w), CONST ^ mc1 ^ a1 ^ a3, h2w) # 0.00 (1 FREE)
        erase_prod(c, a0, mc2 ^ a2, P_w)                     # 0.00 (2 FREE!)
        # Now XOR is_neg = (~a3) & (~a2) & mc2 into c5w! (2.00 T, 0 T erase!)
        gn_w = compute_prod(c, CONST ^ a3, CONST ^ a2)       # 1.00 (1 FREE)
        xor_prod(c, wbit(gn_w), mc2, c5w)                    # 1.00 (c5w == c5_eff!!)
        erase_prod(c, CONST ^ a3, CONST ^ a2, gn_w)          # 0.00 (2 FREE!)
        c.z(c5w, d5_eff)                                     # 0.00
        pay_prod(c, wbit(c5w), CONST ^ wbit(T[5]), d_g0)     # 0.00 CZ!
        c.flip(T[0:5])
        mark("REV_R5b_h1sT4", i0)

        # R6 [T[5..11] -= c5w using our 2-ancilla 7-bit decrementer -> 8.125 T! (-0.500 T vs NW!)]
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

        # R7 [ONLY 3 GHOSTS: gc5 -> gc4 -> gc3! 9.875 T!]
        i0 = len(c.ops)
        q1_r, h1s_r = compute_a4_q1_h1s_nc_with_h2_phase(c, T, carry[1], carry[2], cond=gc5)
        k1_r = compute_prod(c, wbit(T[0]), wbit(carry[0]), cond=gc5)
        _cuccaro_maj(c, k1_r, T[1], carry[1], cond=gc5)
        c.push_cond(gc5); pay_maj(c, wbit(carry[2]), wbit(T[2]), wbit(carry[1]), gc3); c.pop_cond()
        _cuccaro_maj(c, carry[1], T[2], carry[2], cond=gc5)
        c.push_cond(gc5); pay_maj(c, wbit(q1_r), wbit(T[3]), wbit(carry[2]), gc4); c.pop_cond()
        pay_carry2(c, wbit(q1_r), wbit(T[3]), wbit(h1s_r), wbit(T[4]), wbit(carry[2]), gc5)
        _cuccaro_unmaj(c, carry[1], T[2], carry[2], cond=gc5)
        _cuccaro_unmaj(c, k1_r, T[1], carry[1], cond=gc5)
        erase_prod(c, wbit(T[0]), wbit(carry[0]), k1_r, cond=gc5)
        mh1_r = c.hmr(h1s_r); c.free_([h1s_r])
        mq1_r = c.hmr(q1_r); c.free_([q1_r])
        c.push_cond(gc5)
        pay_a4_h1s_nc(c, T, carry[2], mh1_r)
        pay_a4_q1(c, T, carry[1], carry[2], mq1_r)
        c.pop_cond()
        c.bit_store0(gc4, gc5)
        c.bit_store0(gc3, gc5)

        q1_r = compute_a4_q1(c, T, carry[1], carry[2], cond=gc4)
        k1_r = compute_prod(c, wbit(T[0]), wbit(carry[0]), cond=gc4)
        _cuccaro_maj(c, k1_r, T[1], carry[1], cond=gc4)
        c.push_cond(gc4); pay_maj(c, wbit(carry[2]), wbit(T[2]), wbit(carry[1]), gc3); c.pop_cond()
        pay_carry2(c, wbit(carry[2]), wbit(T[2]), wbit(q1_r), wbit(T[3]), wbit(carry[1]), gc4)
        _cuccaro_unmaj(c, k1_r, T[1], carry[1], cond=gc4)
        erase_prod(c, wbit(T[0]), wbit(carry[0]), k1_r, cond=gc4)
        mq1_r = c.hmr(q1_r); c.free_([q1_r])
        c.push_cond(gc4)
        pay_a4_q1(c, T, carry[1], carry[2], mq1_r)
        c.pop_cond()
        c.bit_store0(gc3, gc4)

        k1_r = compute_prod(c, wbit(T[0]), wbit(carry[0]), cond=gc3)
        pay_carry2(c, wbit(carry[1]), wbit(T[1]), wbit(carry[2]), wbit(T[2]), wbit(k1_r), gc3)
        erase_prod(c, wbit(T[0]), wbit(carry[0]), k1_r, cond=gc3)
        mark("REV_R7_ghosts", i0)

    c.install(init, reverse_recover)
    return [carry[0]] + list(L) + list(T)


def main():
    db7 = load_front_db("j6_1")
    p7 = np.unique(db7["p"].astype(np.int64))
    T_v = p7 >> 7; L_v = p7 & 127

    prof = []
    c = core.Tape(35)
    c.reclaim(range(22, 32))
    c.tag("LIFT_7_3_NOCAP")
    build_lift_l7_7_3_nocap(c, list(range(13, 20)), [20, 21, 22], list(range(13)), profile=prof)
    fwd_ops = list(c.ops)
    rev_ops = c.rev(fwd_ops)
    fwd_e = c.toffolis_exp(fwd_ops)
    rev_e = c.toffolis_exp(rev_ops)
    print(f"[L=7 7+3 NOCAP] peak={c.peak}, fwd_exp={fwd_e:.4f} T, rev_exp={rev_e:.4f} T, TOTAL_exp={fwd_e+rev_e:.4f} T")
    for nm, val in prof:
        print(f"   {nm:16s}: {val:7.4f} T")

    for label, h_path in [
        ("K10_ex_nh5_off119", HERE / "H_K10_ex_nh5_off119.npy"),
        ("4q2and_nocap_ubm1", CURVE / "H_j61_L7_h5_4q2and_nocap_ubm1.npy"),
    ]:
        H = np.load(h_path)
        h_v = H[T_v + 4096]; C_v = (L_v + h_v) >> 7; L_out = (L_v + h_v) & 127; T_new = T_v + C_v
        ix_edge = np.r_[np.flatnonzero(C_v == -1), np.flatnonzero(C_v == 32)]
        ix_test = np.unique(np.r_[np.arange(65536), ix_edge])
        for seed in (101, 202, 303):
            sim = core.K.Sim(len(ix_test), 35, seed=seed)
            sim.set_word(range(13), T_v[ix_test])
            sim.set_word(range(13, 20), L_out[ix_test])
            sim.set_word([20, 21, 22], C_v[ix_test] & 7)
            sim.set_word(range(23, 32), (p7[ix_test] * 257 + 19) & 511)
            init_q = sim.q.copy()
            sim.run(fwd_ops)
            got_Tn = sim.get_word(range(13))
            got_Tn = np.where(got_Tn >= 4096, got_Tn - 8192, got_Tn)
            assert np.array_equal(got_Tn, T_new[ix_test]), f"{label} T_new mismatch!"
            assert np.array_equal(sim.q[20], (T_v[ix_test] & 1).astype(bool))
            assert not sim.q[c.free].any()
            sim.run(rev_ops)
            assert np.array_equal(sim.q, init_q) and not sim.sign.any(), f"{label} sign err!"
        print(f"  [{label}] K.Sim VERIFIED (3 seeds, {len(ix_test)} Ps incl. {int(np.sum(C_v==-1))} C==-1 & {int(np.sum(C_v==32))} C==32)!")
        kmx_path = HERE / f"l7_7_3_nocap_{label}.kmx"
        x_wires = list(range(32))
        def init_rows(lo, hi, _L=L_out, _C=C_v):
            t_s = T_v[lo:hi] & ((1 << 13) - 1)
            l_s = _L[lo:hi]
            c_s = _C[lo:hi] & 7
            vk_s = (p7[lo:hi] * 257 + 19) & 511
            return t_s | (l_s << 13) | (c_s << 20) | (vk_s << 23)
        emit_and_verify_kmx(c, kmx_path, x_wires, init_rows, len(p7), batch_size=65536, label=f"LIFT_NOCAP_{label}")


if __name__ == "__main__":
    main()
