# SPDX-License-Identifier: Apache-2.0
"""Ultra-optimized Q35 L=7 (7+3, carry=C mod 8) LIFT + RECOVER for j61_L7_h5_4q2and_Hge0_cap60!

Entry (32 live + 3 clean = 35):
  T[0..12] = T_old, L[0..6] = L_out, carry[0..2] = C[0..2], vk[0..8] untouched, 3 clean wires.
Exit (30 live + 5 clean = 35):
  carry[0] = U[0] = T_old[0], carry[1..2] freed to |0>, T[0..12] = T_new = T_old + C, 5 clean wires!

Target audited cost: 21.000 T FWD + 59.5625 T REV = 80.5625 T TOTAL (peak = 35, ZERO LUTs)!
  - Forward uses exact degree-3 BOTH-SIDES A4 formulas for q1, q2, q3 (ZERO A5/c_into_128!).
  - Reverse keeps BOTH r0 = C[1] and q0 = C[2] alive to the end (restored directly into carry[1..2]),
    pays mr1 (0.50 T) and mr2 (1.00 T) inline in R5a/R5b, and runs a 4-branch highest-active-ghost
    switch (gc6 -> gc5 -> gc4 -> gc3) with shared-P (q1, q2) + pay2 in R7 (ONLY 13.5625 T!!).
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
    _xor_prod_c, _cuccaro_maj, _cuccaro_unmaj,
    build_l7_c256_rec_v3,
)
from build_l7_7_2_v3 import (
    compute_l7_q1_a4, pay_l7_q1_a4,
    compute_l7_q2_a4, pay_l7_q2_a4,
)
from build_l7_7_2_v4 import pay_carry2


def compute_l7_q1_q2_a4_joint(c, T, r0, q0, cond=None, pay_q3_T5=None):
    """Compute BOTH (q1, q2) onto 2 clean wires using peak 3 clean wires [7.00 T uncond, 3.50 T at prob=0.5]!
    Shares P = a0 & (c2 ^ a2) between q1, q2, AND optional pay_q3_T5 (= (T[5], guard_bit))!
    """
    ms = wbit(T[12])
    a0, a1, a2, a3 = [wbit(T[8 + i]) ^ ms for i in range(4)]
    mc1, mc2 = wbit(r0), wbit(q0)
    P = compute_prod(c, a0, mc2 ^ a2, cond=cond)                                 # 1 (1 live)
    if pay_q3_T5 is not None:
        t5_w, g_q3 = pay_q3_T5
        pay_prod3(c, wbit(P), CONST ^ mc1 ^ a1 ^ a3, wbit(t5_w), g_q3)           # 1 CCZ (shared P!)
    q1 = compute_prod(c, wbit(P), CONST ^ mc1, cond=cond)                        # 1 (2 live)
    apply_lin(c, q1, mc2 ^ a3, cond=cond)
    _xor_prod_c(c, a2, mc2 ^ a3, q1, cond=cond)                                  # 1
    _xor_prod_c(c, a1, a3, q1, cond=cond)                                        # 1
    q2 = compute_prod(c, wbit(P), CONST ^ mc1 ^ a1 ^ a3, cond=cond)              # 1 (3 live)
    erase_prod(c, a0, mc2 ^ a2, P, cond=cond)                                    # 0 (2 live: q1, q2)
    g1 = compute_prod(c, a1, mc2 ^ a3, cond=cond)                                # 1 (3 live)
    _xor_prod_c(c, a2, a3 ^ wbit(g1), q2, cond=cond)                             # 1
    c.cx(g1, q2, cond)
    erase_prod(c, a1, mc2 ^ a3, g1, cond=cond)                                   # 0 (2 live: q1, q2)
    return q1, q2


def compute_l7_q1_a4_cond(c, T, r0, q0, cond=None):
    """Conditioned version of compute_l7_q1_a4 (4.00 T * Pr(cond), peak 2 wires)."""
    ms = wbit(T[12])
    a0, a1, a2, a3 = [wbit(T[8 + i]) ^ ms for i in range(4)]
    mc1, mc2 = wbit(r0), wbit(q0)
    q1 = compute_prod(c, a2, mc2 ^ a3, cond=cond)
    apply_lin(c, q1, mc2 ^ a3, cond=cond)
    _xor_prod_c(c, a1, a3, q1, cond=cond)
    t = compute_prod(c, a0, CONST ^ mc1, cond=cond)
    _xor_prod_c(c, wbit(t), mc2 ^ a2, q1, cond=cond)
    erase_prod(c, a0, CONST ^ mc1, t, cond=cond)
    return q1


def build_lift_l7_7_3(c, L, carry, T, profile=None):
    """Wire-agnostic Q35 L=7 (7+3, carry=C mod 8) LIFT + RECOVER for j61_L7_h5_4q2and_Hge0_cap60."""
    assert len(T) == 13 and len(L) == 7 and len(carry) == 3 and len(c.free) >= 3
    entry_free = list(c.free)
    ms = wbit(T[12])
    ma = [wbit(T[7 + i]) ^ ms for i in range(5)]
    a0, a1, a2, a3 = [wbit(T[8 + i]) ^ ms for i in range(4)]

    def mark(name, start_idx):
        if profile is not None:
            profile.append((name, c.toffolis_exp(c.ops[start_idx:])))

    init = len(c.ops)
    # --- FORWARD LIFT (21.000 T!! Entry: 3 FREE -> Exit: 5 FREE!) ---
    i0 = len(c.ops)
    # Bits 0, 1, 2: T[0..2] += carry[0..2] -> c3 [3.000 T, 2 FREE!]
    k1 = compute_prod(c, wbit(T[0]), wbit(carry[0]))
    c.cx(carry[0], T[0])
    c.cx(T[0], carry[0])                                     # carry[0] = T_old[0] = U[0]
    k2 = compute_maj(c, wbit(T[1]), wbit(carry[1]), wbit(k1))
    c.cx(carry[1], T[1]); c.cx(k1, T[1])
    mk1 = c.hmr(k1); c.free_([k1])
    pay_prod(c, wbit(carry[0]), CONST ^ wbit(T[0]), mk1)     # 0.00 T! (2 FREE)
    c3 = compute_maj(c, wbit(T[2]), wbit(carry[2]), wbit(k2))
    c.cx(carry[2], T[2]); c.cx(k2, T[2])
    d_k2 = c.hmr(k2); c.free_([k2])                          # 2 FREE!
    mark("FWD_T02", i0)

    i0 = len(c.ops)
    # Bit 3: q1 via A4 (4.0 T) -> c4 (1.0 T) -> free c3, q1 [5.000 T, 2 FREE!]
    q1 = compute_l7_q1_a4(c, T, carry[1], carry[2])
    c4 = compute_maj(c, wbit(q1), wbit(T[3]), wbit(c3))
    c.cx(q1, T[3]); c.cx(c3, T[3])
    d3 = c.hmr(c3); c.free_([c3])
    m_q1 = c.hmr(q1); c.free_([q1])                          # 2 FREE!
    mark("FWD_q1T3", i0)

    i0 = len(c.ops)
    # Bit 4 & Bit 5: q2 via A4 (4.0 T) -> free carry[1], carry[2] -> c5, p43, q3, c6 [8.000 T, 4 FREE!]
    q2 = compute_l7_q2_a4(c, T, carry[1], carry[2])
    m_c1 = c.hmr(carry[1]); c.free_([carry[1]])
    m_c2 = c.hmr(carry[2]); c.free_([carry[2]])              # 3 FREE!
    c5 = compute_maj(c, wbit(q2), wbit(T[4]), wbit(c4))
    c.cx(q2, T[4]); c.cx(c4, T[4])
    d4 = c.hmr(c4); c.free_([c4])                            # 3 FREE!
    p43 = compute_prod(c, ma[4], ma[3])
    q3 = compute_prod(c, wbit(p43), CONST ^ wbit(q2))
    c6 = compute_prod(c, wbit(q3) ^ wbit(c5), wbit(T[5]))
    c.cx(q3, T[5]); c.cx(c5, T[5])
    d5 = c.hmr(c5); c.free_([c5])
    erase_prod(c, wbit(p43), CONST ^ wbit(q2), q3)
    erase_prod(c, ma[4], ma[3], p43)
    m_q2 = c.hmr(q2); c.free_([q2])                          # 4 FREE!
    mark("FWD_q2T45", i0)

    i0 = len(c.ops)
    clean_inc(c, T[6:12], c6)
    d6 = c.hmr(c6); c.free_([c6])                            # 5 FREE!
    mark("FWD_T611", i0)

    def reverse_recover():
        mb = [wbit(T[5 + i]) ^ ms for i in range(7)]
        m_c0_new = wbit(carry[0]) ^ wbit(T[0])

        # R1. Partial c_into_256_rec -> (r0_a, r1_a) [18.750 T, 3 FREE!]
        i0 = len(c.ops)
        r0_a, r1_a, r7 = build_l7_c256_rec_v3(c, T, L, m_c0_new)
        mark("REV_R1_c256", i0)

        # R2. Extract r0 (= C[1]) and q0w (= C[2]) -> BOTH stay alive to restore carry[1..2]! [3.000 T, 3 FREE!]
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

        # R3. Bits 0, 1, 2 -> c3w, erase c2w, c1w cleanly [3.000 T, 2 FREE!]
        i0 = len(c.ops)
        c.cx(T[0], carry[0])                                 # carry[0] = C[0]
        c.flip(T[0:6])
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

        # R5a. Compute q1w via A4 (4.0 T) -> Bit 3 (1.0 T) -> pay mr1 immediately (0.5 T)! [5.500 T, 2 FREE!]
        i0 = len(c.ops)
        q1w = compute_l7_q1_a4(c, T, r0, q0w)
        c.z(q1w, m_q1)
        c4w = compute_maj(c, wbit(q1w), wbit(T[3]), wbit(c3w))
        c.z(c4w, d4)
        c.cx(q1w, T[3]); c.cx(c3w, T[3])
        gc3 = c.hmr(c3w); c.free_([c3w])
        mr1 = c.hmr(q1w); c.free_([q1w])
        pay_l7_q1_a4(c, T, r0, q0w, mr1)                     # 0.50 T! ZERO mr1 ghost!
        mark("REV_R5a_q1T3", i0)

        # R5b. Compute q2w via A4 (4.0 T) -> Bit 4 (1.0 T) -> pay mr2 immediately (1.0 T) -> q3 = h2 -> Bit 5 [9.500 T, 2 FREE!]
        i0 = len(c.ops)
        q2w = compute_l7_q2_a4(c, T, r0, q0w)
        c.z(q2w, m_q2)
        c5w = compute_maj(c, wbit(q2w), wbit(T[4]), wbit(c4w))
        c.z(c5w, d5)
        c.cx(q2w, T[4]); c.cx(c4w, T[4])
        gc4 = c.hmr(c4w); c.free_([c4w])                     # 1 FREE
        mr2 = c.hmr(q2w); c.free_([q2w])                     # 2 FREE!
        pay_l7_q2_a4(c, T, r0, q0w, mr2)                     # 1.00 T! ZERO mr2 ghost!
        # Compute q3 = h2 = a0 & (q0w ^ a2) & (1 ^ r0 ^ a1 ^ a3) -> c6w!
        mc1, mc2 = wbit(r0), wbit(q0w)
        P_w = compute_prod(c, a0, mc2 ^ a2)                  # 1.0
        q3w = compute_prod(c, wbit(P_w), CONST ^ mc1 ^ a1 ^ a3)  # 1.0
        erase_prod(c, a0, mc2 ^ a2, P_w)                     # 0.0 (1 FREE!)
        c6w = compute_prod(c, wbit(q3w) ^ wbit(c5w), wbit(T[5]))  # 1.0
        c.z(c6w, d6)
        c.cx(q3w, T[5]); c.cx(c5w, T[5])
        gq3 = c.hmr(q3w); c.free_([q3w])
        pay_prod3(c, a0, mc2 ^ a2, CONST ^ mc1 ^ a1 ^ a3, gq3)    # 0.50!
        gc5 = c.hmr(c5w); c.free_([c5w])                     # 2 FREE!
        c.flip(T[0:6])
        mark("REV_R5b_q2T45", i0)

        # R6. Restore T[6..11] -= c6w [C=2: 6.250 T] -> 3 FREE!
        i0 = len(c.ops)
        c.flip(T[6:12])
        core.NW.game_add(c, [None] * 6, T[6:12], c6w, {}, len(c.free))
        c.flip(T[6:12])
        gc6 = c.hmr(c6w); c.free_([c6w])                     # 3 FREE!
        mark("REV_R6_T611", i0)

        # Route (r0, q0w) back into (carry[1], carry[2]) cleanly!
        # Since r0, q0w may overlap carry[1..2], route using swaps in the 5-wire pool {r0, q0w} U c.free!
        c.reclaim([w for w in (carry[1], carry[2]) if w in c.free])
        cur = [r0, q0w]
        tgt = [carry[1], carry[2]]
        for idx_k in range(2):
            if cur[idx_k] != tgt[idx_k]:
                c.swap(cur[idx_k], tgt[idx_k])
                if cur[1 - idx_k] == tgt[idx_k]:
                    cur[1 - idx_k] = cur[idx_k]
                cur[idx_k] = tgt[idx_k]
        # Free everything in entry_free that was reclaimed:
        for w in list(entry_free):
            if w not in c.free:
                c.free_([w])
        assert set(c.free) == set(entry_free), (c.free, entry_free)
        c.free = list(entry_free)

        # R7. Pay ONLY (gc6, gc5, gc4, gc3) on T_old with carry[1..2] LIVE & 3 FREE wires [13.5625 T!!]!
        i0 = len(c.ops)
        # --- Branch 1: gc6 (Prob 1/2) [8.750 T] ---
        q1_r, q2_r = compute_l7_q1_q2_a4_joint(c, T, carry[1], carry[2], cond=gc6, pay_q3_T5=(T[5], gc6))  # 3.50 + 0.50
        k1_r = compute_prod(c, wbit(T[0]), wbit(carry[0]), cond=gc6)                          # 0.50
        _cuccaro_maj(c, k1_r, T[1], carry[1], cond=gc6)                                       # 0.50
        c.push_cond(gc6)
        pay_maj(c, wbit(carry[2]), wbit(T[2]), wbit(carry[1]), gc3)
        c.pop_cond()
        _cuccaro_maj(c, carry[1], T[2], carry[2], cond=gc6)                                   # 0.50
        c.push_cond(gc6)
        pay_maj(c, wbit(q1_r), wbit(T[3]), wbit(carry[2]), gc4)
        c.pop_cond()
        _cuccaro_maj(c, carry[2], T[3], q1_r, cond=gc6)                                       # 0.50
        c.push_cond(gc6)
        pay_maj(c, wbit(q2_r), wbit(T[4]), wbit(q1_r), gc5)
        c.pop_cond()
        pay_prod(c, wbit(q1_r), wbit(T[5]), gc6)
        pay_prod3(c, wbit(q2_r) ^ wbit(q1_r), wbit(T[4]) ^ wbit(q1_r), wbit(T[5]), gc6)       # 0.50
        _cuccaro_unmaj(c, carry[2], T[3], q1_r, cond=gc6)                                     # 0.50
        _cuccaro_unmaj(c, carry[1], T[2], carry[2], cond=gc6)                                 # 0.50
        _cuccaro_unmaj(c, k1_r, T[1], carry[1], cond=gc6)                                     # 0.50
        erase_prod(c, wbit(T[0]), wbit(carry[0]), k1_r, cond=gc6)
        mq2 = c.hmr(q2_r); c.free_([q2_r])
        mq1 = c.hmr(q1_r); c.free_([q1_r])
        c.push_cond(gc6)
        pay_l7_q2_a4(c, T, carry[1], carry[2], mq2)                                           # 0.50
        pay_l7_q1_a4(c, T, carry[1], carry[2], mq1)                                           # 0.25
        c.pop_cond()
        c.bit_store0(gc5, gc6)
        c.bit_store0(gc4, gc6)
        c.bit_store0(gc3, gc6)

        # --- Branch 2: gc5 (Prob 1/4) [3.625 T] ---
        q1_r, q2_r = compute_l7_q1_q2_a4_joint(c, T, carry[1], carry[2], cond=gc5)            # 1.75
        k1_r = compute_prod(c, wbit(T[0]), wbit(carry[0]), cond=gc5)                          # 0.25
        _cuccaro_maj(c, k1_r, T[1], carry[1], cond=gc5)                                       # 0.25
        c.push_cond(gc5)
        pay_maj(c, wbit(carry[2]), wbit(T[2]), wbit(carry[1]), gc3)
        c.pop_cond()
        _cuccaro_maj(c, carry[1], T[2], carry[2], cond=gc5)                                   # 0.25
        c.push_cond(gc5)
        pay_maj(c, wbit(q1_r), wbit(T[3]), wbit(carry[2]), gc4)
        c.pop_cond()
        pay_carry2(c, wbit(q1_r), wbit(T[3]), wbit(q2_r), wbit(T[4]), wbit(carry[2]), gc5)    # 0.25
        _cuccaro_unmaj(c, carry[1], T[2], carry[2], cond=gc5)                                 # 0.25
        _cuccaro_unmaj(c, k1_r, T[1], carry[1], cond=gc5)                                     # 0.25
        erase_prod(c, wbit(T[0]), wbit(carry[0]), k1_r, cond=gc5)
        mq2 = c.hmr(q2_r); c.free_([q2_r])
        mq1 = c.hmr(q1_r); c.free_([q1_r])
        c.push_cond(gc5)
        pay_l7_q2_a4(c, T, carry[1], carry[2], mq2)                                           # 0.25
        pay_l7_q1_a4(c, T, carry[1], carry[2], mq1)                                           # 0.125
        c.pop_cond()
        c.bit_store0(gc4, gc5)
        c.bit_store0(gc3, gc5)

        # --- Branch 3: gc4 (Prob 1/8) [1.0625 T] ---
        q1_r = compute_l7_q1_a4_cond(c, T, carry[1], carry[2], cond=gc4)                      # 0.50
        k1_r = compute_prod(c, wbit(T[0]), wbit(carry[0]), cond=gc4)                          # 0.125
        _cuccaro_maj(c, k1_r, T[1], carry[1], cond=gc4)                                       # 0.125
        c.push_cond(gc4)
        pay_maj(c, wbit(carry[2]), wbit(T[2]), wbit(carry[1]), gc3)
        c.pop_cond()
        pay_carry2(c, wbit(carry[2]), wbit(T[2]), wbit(q1_r), wbit(T[3]), wbit(carry[1]), gc4)  # 0.125
        _cuccaro_unmaj(c, k1_r, T[1], carry[1], cond=gc4)                                     # 0.125
        erase_prod(c, wbit(T[0]), wbit(carry[0]), k1_r, cond=gc4)
        mq1 = c.hmr(q1_r); c.free_([q1_r])
        c.push_cond(gc4)
        pay_l7_q1_a4(c, T, carry[1], carry[2], mq1)                                           # 0.0625
        c.pop_cond()
        c.bit_store0(gc3, gc4)

        # --- Branch 4: gc3 (Prob 1/16) [0.125 T] ---
        k1_r = compute_prod(c, wbit(T[0]), wbit(carry[0]), cond=gc3)                          # 0.0625
        pay_carry2(c, wbit(carry[1]), wbit(T[1]), wbit(carry[2]), wbit(T[2]), wbit(k1_r), gc3)  # 0.0625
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
    # Wires: T=[0..12], L=[13..19], carry=[20,21,22], vk=[23..31], free=[32,33,34] (3 clean in -> 5 clean out!)
    c.reclaim(range(22, 32))
    c.tag("LIFT_7_3")
    build_lift_l7_7_3(c, list(range(13, 20)), [20, 21, 22], list(range(13)), profile=prof)
    fwd_ops = list(c.ops)
    rev_ops = c.rev(fwd_ops)
    fwd_e = c.toffolis_exp(fwd_ops)
    rev_e = c.toffolis_exp(rev_ops)
    print(f"[L=7 7+3] peak={c.peak}, fwd_exp={fwd_e:.4f} T, rev_exp={rev_e:.4f} T, TOTAL_exp={fwd_e+rev_e:.4f} T")
    for nm, val in prof:
        print(f"   {nm:16s}: {val:7.4f} T")

    sl = slice(0, 65536)
    for seed in (303, 404, 505):
        sim = core.K.Sim(len(p7[sl]), 35, seed=seed)
        sim.set_word(range(13), T_v[sl])
        sim.set_word(range(13, 20), L_out[sl])
        sim.set_word([20, 21, 22], C_v[sl] & 7)
        sim.set_word(range(23, 32), (p7[sl] * 257 + 19) & 511)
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
    print("  K.Sim VERIFIED (3 seeds, 65536 inputs, 0 residual signs)!")

    kmx_path = Path(__file__).resolve().parent / "l7_7_3.kmx"
    x_wires = list(range(32))
    def init_rows(lo, hi):
        t_s = T_v[lo:hi] & ((1 << 13) - 1)
        l_s = L_out[lo:hi]
        c_s = C_v[lo:hi] & 7
        vk_s = (p7[lo:hi] * 257 + 19) & 511
        return t_s | (l_s << 13) | (c_s << 20) | (vk_s << 23)
    emit_and_verify_kmx(c, kmx_path, x_wires, init_rows, 65536, batch_size=65536, label="L7_7_3")


if __name__ == "__main__":
    main()
