# SPDX-License-Identifier: Apache-2.0
"""Ultra-optimized Q35 L=7 (7+2) LIFT + RECOVER (v3) for j61_L7_h5_4q2and_Hge0_cap60 (BUD = 155.96 T)!

Breakthroughs in v3 (slashing v2's 105.250 T down to ~91 T!):
  1. Pure q_hi (ZERO k2 folding in Forward, Reverse R4, and Reverse R7!).
  2. Exact BOTH-SIDES degree-3 A4 identities (verified 0 errors on all 799,352 legal P, T_old & T_new):
       - h2 == a0 & (c2^a2) & (1^c1^a1^a3)  [3-way product!]
       - q1 (h0_true) == (c2^a3) ^ (a2&(c2^a3)) ^ (a1&a3) ^ (a0 & (c2^a2) & ~c1)   [4.00 T, peak 2 wires, 0.50 T HMR!]
       - q2 (h1_true) == g1 ^ (a2&(a3^g1)) ^ (a0 & (c2^a2) & (1^c1^a1^a3))         [4.00 T, peak 2 wires, 1.00 T HMR!]
  3. R2 recovers ONLY (r0=C[1], q0=C[2]) in 3.00 T (down from 11.50 T in v2!), leaving 3 FREE wires!
  4. R3 + Bit 2 runs folded.py-style (c1, c2, c3 -> and_erase(c2), and_erase(c1) = 3.00 T, ZERO gc1/gc2/gk2!).
  5. R5a pays mr1 IMMEDIATELY via 0.50 T CCZ while q0, r0 are live (ZERO mr1 ghost left for R7!).
  6. R7 builds (q0, q1, q2) via u0,u1 + hiA5 (11.50 T) and erases ALL THREE via A4-CCZ + pay_u0_only (3.50 T!!).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COUNCIL = ROOT / "council58"
CURVE = ROOT / "o35_curve"
SHORT = ROOT / "neon58_short"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(COUNCIL / "engine" / "vendor"))
sys.path.insert(0, str(SHORT))
sys.path.insert(0, str(CURVE))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import core
from verify_full_domain_taps import load_front_db
from tape_primitives import (
    CONST, wbit, apply_lin, pay_lin,
    compute_prod, xor_prod, erase_prod, pay_prod,
    compute_maj, erase_maj, pay_maj,
    pay_prod3, clean_inc, emit_and_verify_kmx,
)
from build_l7_7_2_v2 import (
    _cuccaro_maj, _cuccaro_unmaj,
    build_l7_c128_fwd_cond, pay_u0_only_cond, build_l7_c256_rec_v3,
)


def compute_l7_q1_a4(c, T, r0, q0):
    """Compute q1 = C[3] onto a new wire (peak 2 wires, 4.00 T, BOTH-SIDES INVARIANT, NO s!)."""
    ms = wbit(T[12])
    a0, a1, a2, a3 = [wbit(T[8 + i]) ^ ms for i in range(4)]
    mc1, mc2 = wbit(r0), wbit(q0)
    q1 = compute_prod(c, a2, mc2 ^ a3)                       # 1.0 (1 live)
    apply_lin(c, q1, mc2 ^ a3)
    xor_prod(c, a1, a3, q1)                                  # 1.0
    t = compute_prod(c, a0, CONST ^ mc1)                     # 1.0 (2 live)
    xor_prod(c, wbit(t), mc2 ^ a2, q1)                       # 1.0
    erase_prod(c, a0, CONST ^ mc1, t)                        # 0.0 (1 live: q1)
    return q1


def pay_l7_q1_a4(c, T, r0, q0, cond):
    """Pay (-1)^(cond * q1) for 0.50 T (1 CCZ, 0 ancillas, BOTH-SIDES INVARIANT!)."""
    ms = wbit(T[12])
    a0, a1, a2, a3 = [wbit(T[8 + i]) ^ ms for i in range(4)]
    mc1, mc2 = wbit(r0), wbit(q0)
    pay_lin(c, mc2 ^ a3, cond)
    pay_prod(c, a2, mc2 ^ a3, cond)
    pay_prod(c, a1, a3, cond)
    pay_prod3(c, a0, mc2 ^ a2, CONST ^ mc1, cond)


def compute_l7_q2_a4(c, T, r0, q0):
    """Compute q2 = C[4] onto a new wire (peak 2 wires, 4.00 T, BOTH-SIDES INVARIANT, NO s!)."""
    ms = wbit(T[12])
    a0, a1, a2, a3 = [wbit(T[8 + i]) ^ ms for i in range(4)]
    mc1, mc2 = wbit(r0), wbit(q0)
    g1 = compute_prod(c, a1, mc2 ^ a3)                       # 1.0 (1 live)
    q2 = compute_prod(c, a2, a3 ^ wbit(g1))                  # 1.0 (2 live)
    c.cx(g1, q2)                                             # q2 = h1_sat
    erase_prod(c, a1, mc2 ^ a3, g1)                          # 0.0 (1 live: q2)
    P = compute_prod(c, a0, mc2 ^ a2)                        # 1.0 (2 live)
    xor_prod(c, wbit(P), CONST ^ mc1 ^ a1 ^ a3, q2)          # 1.0 (q2 = h1_true!)
    erase_prod(c, a0, mc2 ^ a2, P)                           # 0.0 (1 live: q2)
    return q2


def pay_l7_q2_a4(c, T, r0, q0, cond):
    """Pay (-1)^(cond * q2) for 1.00 T (2 CCZs, 0 ancillas, BOTH-SIDES INVARIANT!)."""
    ms = wbit(T[12])
    a0, a1, a2, a3 = [wbit(T[8 + i]) ^ ms for i in range(4)]
    mc1, mc2 = wbit(r0), wbit(q0)
    pay_prod(c, a2, a3, cond)
    pay_prod3(c, CONST ^ a2, a1, mc2 ^ a3, cond)
    pay_prod3(c, a0, mc2 ^ a2, CONST ^ mc1 ^ a1 ^ a3, cond)


def build_lift_l7_7_2_v3(c, L, carry, T, profile=None):
    """Wire-agnostic Q35 L=7 (7+2, carry=C mod 4) LIFT + RECOVER (v3) for j61_L7_h5_4q2and_Hge0_cap60."""
    assert len(T) == 13 and len(L) == 7 and len(carry) == 2 and len(c.free) >= 4
    entry_free = list(c.free)
    ms = wbit(T[12])
    ma = [wbit(T[7 + i]) ^ ms for i in range(5)]

    def mark(name, start_idx):
        if profile is not None:
            profile.append((name, c.toffolis_exp(c.ops[start_idx:])))

    init = len(c.ops)
    # --- FORWARD LIFT (23.500 T! Pure q_hi, ZERO k2 folding!) ---
    i0 = len(c.ops)
    u0, u1 = build_l7_c128_fwd_cond(c, T, wbit(carry[0]), wbit(carry[1]))
    mark("FWD_c128", i0)

    i0 = len(c.ops)
    k1 = compute_prod(c, wbit(T[0]), wbit(carry[0]))
    c.cx(carry[0], T[0])
    c.cx(T[0], carry[0])                                     # carry[0] = T_old[0] = U[0]
    k2 = compute_maj(c, wbit(T[1]), wbit(carry[1]), wbit(k1))
    c.cx(carry[1], T[1]); c.cx(k1, T[1])
    mk1 = c.hmr(k1); c.free_([k1])
    pay_prod(c, wbit(carry[0]), CONST ^ wbit(T[0]), mk1)     # 0.00 T!
    m_c1 = c.hmr(carry[1]); c.free_([carry[1]])              # 2 FREE!
    mark("FWD_T01", i0)

    i0 = len(c.ops)
    k1_hi = compute_maj(c, wbit(u0), ma[2], ma[3] ^ ma[4])
    q2 = compute_maj(c, wbit(u1), CONST ^ ma[4], wbit(k1_hi))
    apply_lin(c, u0, ma[2] ^ ma[3] ^ ma[4])                  # u0 -> q0
    c.cx(k1_hi, u1); apply_lin(c, u1, CONST ^ ma[4])         # u1 -> q1
    erase_maj(c, wbit(u0) ^ ma[2] ^ ma[3] ^ ma[4], ma[2], ma[3] ^ ma[4], k1_hi)
    q0, q1 = u0, u1
    mark("FWD_hiA5", i0)

    i0 = len(c.ops)
    # Bit 2: c3 = maj(q0, T[2], k2)
    c3 = compute_maj(c, wbit(q0), wbit(T[2]), wbit(k2))
    c.cx(q0, T[2]); c.cx(k2, T[2])
    d_k2 = c.hmr(k2); c.free_([k2])
    m_q0 = c.hmr(q0); c.free_([q0])                          # 2 FREE!
    # Bit 3: c4 = maj(q1, T[3], c3)
    c4 = compute_maj(c, wbit(q1), wbit(T[3]), wbit(c3))
    c.cx(q1, T[3]); c.cx(c3, T[3])
    d3 = c.hmr(c3); c.free_([c3])
    m_q1 = c.hmr(q1); c.free_([q1])                          # 3 FREE!
    # Finish q2 = q2_pre ^ (~a4) ^ p43, sharing p43 with q3!
    p43 = compute_prod(c, ma[4], ma[3])
    c.cx(p43, q2); apply_lin(c, q2, CONST ^ ma[4])
    # Bit 4: c5 = maj(q2, T[4], c4)
    c5 = compute_maj(c, wbit(q2), wbit(T[4]), wbit(c4))
    c.cx(q2, T[4]); c.cx(c4, T[4])
    d4 = c.hmr(c4); c.free_([c4])
    # Bit 5: q3 = p43 & ~q2, c6 = (q3 ^ c5) & T[5]
    q3 = compute_prod(c, wbit(p43), CONST ^ wbit(q2))
    c6 = compute_prod(c, wbit(q3) ^ wbit(c5), wbit(T[5]))
    c.cx(q3, T[5]); c.cx(c5, T[5])
    d5 = c.hmr(c5); c.free_([c5])
    erase_prod(c, wbit(p43), CONST ^ wbit(q2), q3)
    erase_prod(c, ma[4], ma[3], p43)
    m_q2 = c.hmr(q2); c.free_([q2])                          # 4 FREE!
    mark("FWD_T25", i0)

    i0 = len(c.ops)
    clean_inc(c, T[6:12], c6)
    d6 = c.hmr(c6); c.free_([c6])                            # 5 FREE!
    mark("FWD_T611", i0)

    def reverse_recover():
        mb = [wbit(T[5 + i]) ^ ms for i in range(7)]
        m_c0_new = wbit(carry[0]) ^ wbit(T[0])

        # R1. Partial c_into_256_rec -> (r0_a, r1_a), 3 FREE! [18.75 T]
        i0 = len(c.ops)
        r0_a, r1_a, r7 = build_l7_c256_rec_v3(c, T, L, m_c0_new)
        mark("REV_R1_c256", i0)

        # R2. Extract ONLY r0 (= C[1]) and q0 (= C[2])! [3.00 T, 3 FREE!]
        i0 = len(c.ops)
        A0 = mb[3]
        B0 = CONST ^ mb[4] ^ mb[6]
        s_ab = A0 ^ B0
        k7a = compute_maj(c, r7[0], r7[1], r7[2])            # 1.0
        g_rk = compute_maj(c, wbit(r0_a), wbit(k7a), s_ab)   # 1.0
        c.cx(g_rk, r1_a)
        erase_maj(c, wbit(r0_a), wbit(k7a), s_ab, g_rk)      # 0.0
        c.cx(k7a, r0_a); apply_lin(c, r0_a, s_ab)            # r0_a = C[1]
        c.z(r0_a, m_c1)
        erase_maj(c, r7[0], r7[1], r7[2], k7a)               # 0.0 (3 FREE!)
        xor_prod(c, A0, B0, r1_a)                            # 1.0
        apply_lin(c, r1_a, mb[4] ^ mb[5] ^ mb[6])            # r1_a = q0 = C[2]!!
        c.z(r1_a, m_q0)
        r0, q0w = r0_a, r1_a
        mark("REV_R2_c1q0", i0)

        # R3 + Bit 2. folded.py-style zero-ghost T[0..2] -> c3w! [3.00 T, 2 FREE!]
        i0 = len(c.ops)
        c.cx(T[0], carry[0])                                 # carry[0] = C[0]
        c.flip(T[0:6])
        c1w = compute_prod(c, wbit(carry[0]), wbit(T[0]))    # 1.0
        c.cx(carry[0], T[0])                                 # T[0] = ~T_old[0]
        c2w = compute_maj(c, wbit(r0), wbit(T[1]), wbit(c1w))  # 1.0
        c.z(c2w, d_k2)
        c.cx(r0, T[1]); c.cx(c1w, T[1])                      # T[1] = ~T_old[1]
        c3w = compute_maj(c, wbit(q0w), wbit(T[2]), wbit(c2w))  # 1.0
        c.z(c3w, d3)
        c.cx(q0w, T[2]); c.cx(c2w, T[2])                     # T[2] = ~T_old[2]
        # Erase c2w and c1w cleanly for 0.00 T! (T[1] currently holds ~T_old[1] = ~T_new[1] ^ r0 ^ c1w)
        erase_maj(c, wbit(r0), wbit(T[1]) ^ wbit(r0) ^ wbit(c1w), wbit(c1w), c2w)
        erase_prod(c, wbit(carry[0]), CONST ^ wbit(T[0]), c1w)
        mark("REV_R3_T02", i0)

        # R5a. Compute q1 via A4 (4.0 T) -> Bit 3 (1.0 T) -> pay mr1 IMMEDIATELY (0.5 T)! [5.50 T, 2 FREE!]
        i0 = len(c.ops)
        q1w = compute_l7_q1_a4(c, T, r0, q0w)                # 4.0 (4 live, 1 FREE)
        c.z(q1w, m_q1)
        c4w = compute_maj(c, wbit(q1w), wbit(T[3]), wbit(c3w))  # 1.0 (5 live)
        c.z(c4w, d4)
        c.cx(q1w, T[3]); c.cx(c3w, T[3])                     # T[3] = ~T_old[3]
        gc3 = c.hmr(c3w); c.free_([c3w])                     # 1 FREE
        mr1 = c.hmr(q1w); c.free_([q1w])                     # 2 FREE!
        pay_l7_q1_a4(c, T, r0, q0w, mr1)                     # 0.50 T!! ZERO mr1 ghost for R7!!
        mark("REV_R5a_q1T3", i0)

        # R5b. Compute q2 via A4 (4.0 T) -> free q0w -> Bit 4 + Bit 5! [8.50 T, 3 FREE!]
        i0 = len(c.ops)
        q2w = compute_l7_q2_a4(c, T, r0, q0w)                # 4.0 (4 live, 1 FREE)
        c.z(q2w, m_q2)
        mr0 = c.hmr(q0w); c.free_([q0w])                     # 2 FREE!
        c5w = compute_maj(c, wbit(q2w), wbit(T[4]), wbit(c4w))  # 1.0
        c.z(c5w, d5)
        c.cx(q2w, T[4]); c.cx(c4w, T[4])                     # T[4] = ~T_old[4]
        gc4 = c.hmr(c4w); c.free_([c4w])                     # 2 FREE!
        p43w = compute_prod(c, ma[4], ma[3])                 # 1.0
        q3w = compute_prod(c, wbit(p43w), CONST ^ wbit(q2w)) # 1.0
        gp43 = c.hmr(p43w); c.free_([p43w])                  # 0.0
        pay_prod(c, ma[4], ma[3], gp43)
        c6w = compute_prod(c, wbit(q3w) ^ wbit(c5w), wbit(T[5]))  # 1.0
        c.z(c6w, d6)
        c.cx(q3w, T[5]); c.cx(c5w, T[5])                     # T[5] = ~T_old[5]
        gq3 = c.hmr(q3w); c.free_([q3w])                     # 0.5
        pay_prod3(c, ma[4], ma[3], CONST ^ wbit(q2w), gq3)
        gc5 = c.hmr(c5w); c.free_([c5w])                     # 2 FREE!
        mr2 = c.hmr(q2w); c.free_([q2w])                     # 3 FREE!
        c.flip(T[2:6])
        c.flip(T[0:2])
        mark("REV_R5b_q2T45", i0)

        # R6. Restore T[6..11] -= c6w [5.50 T] -> 4 FREE!
        i0 = len(c.ops)
        c.flip(T[6:12])
        core.NW.game_add(c, [None] * 6, T[6:12], c6w, {}, len(c.free))
        c.flip(T[6:12])
        gc6 = c.hmr(c6w); c.free_([c6w])
        mark("REV_R6_T611", i0)

        if r0 != carry[1]:
            c.reclaim([carry[1]])
            c.cx(r0, carry[1])
            c.cx(carry[1], r0)
            c.free_([r0])
        assert set(c.free) == set(entry_free), (c.free, entry_free)
        c.free = list(entry_free)

        # R7. Pay the 6 remaining local ghosts (mr0, mr2, gc3, gc4, gc5, gc6) on T_old!
        #     1. Build pure (q0_r, q1_r, q2_r) via u0,u1 + hiA5 [11.50 T, 1 FREE!]
        #     2. Compute k2_r onto f0 via dirty L[0] [5.00 T] -> pay gc3, MAJ T[2..4] -> pay gc4, gc5, gc6 -> UNMAJ -> gk2 [0.50 T]!
        #     3. Erase (q2_r, q1_r, q0_r) via A4-CCZ + pay_u0_only [1.0 + 0.5 + 2.0 = 3.50 T!!]!
        i0 = len(c.ops)
        u0_r, u1_r = build_l7_c128_fwd_cond(c, T, wbit(carry[0]), wbit(carry[1]), cond=None)  # 8.50
        k1_hi = compute_maj(c, wbit(u0_r), ma[2], ma[3] ^ ma[4])                              # 1.00
        q2_r = compute_maj(c, wbit(u1_r), CONST ^ ma[4], wbit(k1_hi))                         # 1.00
        apply_lin(c, u0_r, ma[2] ^ ma[3] ^ ma[4])
        c.cx(k1_hi, u1_r); apply_lin(c, u1_r, CONST ^ ma[4])
        erase_maj(c, wbit(u0_r) ^ ma[2] ^ ma[3] ^ ma[4], ma[2], ma[3] ^ ma[4], k1_hi)
        xor_prod(c, ma[4], ma[3], q2_r); apply_lin(c, q2_r, CONST ^ ma[4])                    # 1.00
        q0_r, q1_r = u0_r, u1_r
        # Pay mr0 and mr2 (0.00 T!):
        c.z(q0_r, mr0)
        c.z(q2_r, mr2)

        # Compute k2_r onto the 1 FREE wire using dirty d = L[0] [5.00 T]:
        d = L[0]
        k2_r = compute_prod(c, wbit(carry[1]), wbit(T[1]))                                    # 1.00
        xor_prod(c, wbit(carry[0]), wbit(T[0]), d)                                            # 1.00
        xor_prod(c, wbit(carry[1]) ^ wbit(T[1]), wbit(d), k2_r)                               # 1.00
        xor_prod(c, wbit(carry[0]), wbit(T[0]), d)                                            # 1.00
        xor_prod(c, wbit(carry[1]) ^ wbit(T[1]), wbit(d), k2_r)                               # 1.00
        # Pay gc3 (0.00 T!):
        pay_maj(c, wbit(q0_r), wbit(T[2]), wbit(k2_r), gc3)
        # Cuccaro MAJ Bit 2 -> q0_r = c3! Pay gc4 (0.00 T!):
        _cuccaro_maj(c, k2_r, T[2], q0_r)                                                     # 1.00
        pay_maj(c, wbit(q1_r), wbit(T[3]), wbit(q0_r), gc4)
        # Cuccaro MAJ Bit 3 -> q1_r = c4! Pay gc5 (0.00 T!):
        _cuccaro_maj(c, q0_r, T[3], q1_r)                                                     # 1.00
        pay_maj(c, wbit(q2_r), wbit(T[4]), wbit(q1_r), gc5)
        # Cuccaro MAJ Bit 4 (ONLY under gc6, prob 0.50 -> 1.00 T!):
        _cuccaro_maj(c, q1_r, T[4], q2_r, cond=gc6)                                           # 0.50
        c.cz(q2_r, T[5], gc6)                                                                 # 0.00
        _cuccaro_unmaj(c, q1_r, T[4], q2_r, cond=gc6)                                         # 0.50
        # Unwind UNMAJ Bit 3 & Bit 2 -> restores q1_r, q0_r, k2_r!
        _cuccaro_unmaj(c, q0_r, T[3], q1_r)                                                   # 1.00
        _cuccaro_unmaj(c, k2_r, T[2], q0_r)                                                   # 1.00
        # Erase k2_r for 0.50 T (frees 1 wire -> NOW pay q3 & T[5] under gc6 for 1.00 T!):
        gk2_r = c.hmr(k2_r); c.free_([k2_r])
        pay_lin(c, wbit(carry[1]), gk2_r)
        pay_prod(c, wbit(T[1]) ^ wbit(carry[1]), wbit(carry[1]), gk2_r)
        pay_prod3(c, wbit(T[1]) ^ wbit(carry[1]), wbit(carry[0]), wbit(T[0]), gk2_r)          # 0.50
        p43_r = compute_prod(c, ma[4], ma[3], cond=gc6)                                       # 0.50
        pay_prod3(c, wbit(p43_r), CONST ^ wbit(q2_r), wbit(T[5]), gc6)                        # 0.50
        erase_prod(c, ma[4], ma[3], p43_r, cond=gc6)                                          # 0.00

        # Erase (q2_r, q1_r, q0_r) via A4-CCZ + pay_u0_only [1.0 + 0.5 + 2.0 = 3.50 T!!]!
        mq2 = c.hmr(q2_r); c.free_([q2_r])
        pay_l7_q2_a4(c, T, carry[1], q0_r, mq2)                                               # 1.00
        mq1 = c.hmr(q1_r); c.free_([q1_r])
        pay_l7_q1_a4(c, T, carry[1], q0_r, mq1)                                               # 0.50
        mq0 = c.hmr(q0_r); c.free_([q0_r])
        pay_lin(c, ma[2] ^ ma[3] ^ ma[4], mq0)
        pay_u0_only_cond(c, T, wbit(carry[0]), wbit(carry[1]), mq0)                           # 2.00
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
    c.reclaim(range(22, 31))
    c.tag("LIFT_7_2_v3")
    build_lift_l7_7_2_v3(c, list(range(13, 20)), [20, 21], list(range(13)), profile=prof)
    fwd_ops = list(c.ops)
    rev_ops = c.rev(fwd_ops)
    fwd_e = c.toffolis_exp(fwd_ops)
    rev_e = c.toffolis_exp(rev_ops)
    print(f"[L=7 7+2 v3] peak={c.peak}, fwd_exp={fwd_e:.3f} T, rev_exp={rev_e:.3f} T, TOTAL_exp={fwd_e+rev_e:.3f} T")
    for nm, val in prof:
        print(f"   {nm:16s}: {val:6.3f} T")

    sl = slice(0, 65536)
    for seed in (303, 404):
        sim = core.K.Sim(len(p7[sl]), 35, seed=seed)
        sim.set_word(range(13), T_v[sl])
        sim.set_word(range(13, 20), L_out[sl])
        sim.set_word([20, 21], C_v[sl] & 3)
        sim.set_word(range(22, 31), (p7[sl] * 257 + 19) & 511)
        init_q = sim.q.copy()
        sim.run(fwd_ops)
        got_Tnew = sim.get_word(range(13))
        got_Tnew = np.where(got_Tnew >= 4096, got_Tnew - 8192, got_Tnew)
        assert np.array_equal(got_Tnew, T_new[sl]), f"T_new mismatch: {np.sum(got_Tnew != T_new[sl])}"
        assert np.array_equal(sim.q[20], (T_v[sl] & 1).astype(bool))
        assert not sim.q[c.free].any()
        sim.run(rev_ops)
        assert np.array_equal(sim.q, init_q)
        assert not sim.sign.any(), f"RESIDUAL SIGN ERRORS (seed={seed}): {np.sum(sim.sign)}"
    print("  K.Sim VERIFIED (2 seeds, 65536 inputs, 0 residual signs)!")

    kmx_path = Path(__file__).resolve().parent / "l7_7_2_v3.kmx"
    x_wires = list(range(31))
    def init_rows(lo, hi):
        t_s = T_v[lo:hi] & ((1 << 13) - 1)
        l_s = L_out[lo:hi]
        c_s = C_v[lo:hi] & 3
        vk_s = (p7[lo:hi] * 257 + 19) & 511
        return t_s | (l_s << 13) | (c_s << 20) | (vk_s << 22)
    emit_and_verify_kmx(c, kmx_path, x_wires, init_rows, 65536, batch_size=65536, label="L7_7_2_v3")


if __name__ == "__main__":
    main()
