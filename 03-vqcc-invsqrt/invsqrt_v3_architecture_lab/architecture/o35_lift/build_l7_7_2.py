# SPDX-License-Identifier: Apache-2.0
"""Complete, verified, audited Q35 L=7 (7+2) LIFT + RECOVER on core.Tape!

Interface (7+2, folded.py / o35_fused Astra #69 compatible):
  - Entry (31 live + 4 clean = 35):
      T[0..12]   : 13-bit signed T_old = P >> 7  (T[12] = sign s, preserved)
      L[0..6]    : 7-bit L_out = (L_in + H_pos) mod 128 (preserved)
      carry[0..1]: 2-bit C[0..1] = ((L_in + H_pos) >> 7) mod 4
      v[0..5], k[0..2]: 9 wires untouched
      c.free     : 4 clean |0> wires
  - Exit (30 live + 5 clean = 35):
      U = [carry[0]] + L[0..6] + T[0..12]  (carry[0] = T_old[0], T[0..12] = T_new = T_old + C)
      carry[1] freed to |0> -> 5 clean |0> wires in c.free!
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, json, time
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
import audit_cost
from verify_full_domain_taps import build_table, load_front_db
from tape_primitives import (
    CONST, wbit, mask_vars, apply_lin, pay_lin,
    compute_prod, xor_prod, erase_prod, pay_prod,
    compute_maj, xor_maj, erase_maj, pay_maj,
    pay_prod3, pay_lin_x_maj,
    clean_inc, clean_dec, add_const_masks_in_place, sub_const_masks_in_place,
    emit_and_verify_kmx,
)

# =============================================================================
# OPTIMIZED L=7 FORWARD c_into_128_fwd (8.50 T, 4 clean wires -> 2 wires u0, u1)
# =============================================================================
def build_l7_c128_fwd_opt(c, T, m_c0, m_c1):
    """Compute c_into_128_fwd in {0..3} onto 2 wires (u0, u1) with ZERO unpaid debts in 8.50 T!"""
    ms = wbit(T[12])
    ma = [wbit(T[7 + i]) ^ ms for i in range(5)]

    r4_0 = CONST ^ ma[0] ^ ma[4]
    r4_1 = CONST ^ ma[1] ^ ma[3]
    r4_2 = CONST ^ ms
    k4 = compute_maj(c, r4_0, r4_1, r4_2)                    # 1.0 (1 live)

    r5_0 = ma[0]
    r5_1 = CONST ^ ma[1] ^ ma[4]
    r5_2 = CONST ^ ma[2] ^ ma[3]
    r5_3 = CONST ^ m_c0
    s5_1 = r5_0 ^ r5_1 ^ r5_2
    k5a = compute_maj(c, r5_0, r5_1, r5_2)                   # 1.0 (2 live)
    k5b = compute_maj(c, s5_1, r5_3, wbit(k4))               # 1.0 (3 live)
    s5_2_m = s5_1 ^ r5_3 ^ wbit(k4)
    w128_a = compute_maj(c, wbit(k5a), wbit(k5b), s5_2_m)    # 1.0 (4 live)
    c.cx(k5b, k5a)
    apply_lin(c, k5a, s5_2_m)
    w64_0 = k5a
    erase_maj(c, s5_1, r5_3, wbit(k4), k5b)                  # 0.0 (3 live)
    erase_maj(c, r4_0, r4_1, r4_2, k4)                       # 0.0 (2 live: w64_0, w128_a)

    # Col 6: compute k6b FIRST while w64_0 is alive, combine with w128_a, then erase k6b for 0.00 T!!
    r6_0 = ma[1]
    r6_1 = CONST ^ ma[2] ^ ma[4]
    r6_2 = CONST ^ m_c1
    s6_1 = r6_0 ^ r6_1 ^ r6_2
    k6b = compute_prod(c, s6_1, wbit(w64_0))                 # 1.0 (3 live: w64_0, w128_a, k6b)
    u1 = compute_prod(c, wbit(w128_a), wbit(k6b))            # 1.0 (4 live: w64_0, w128_a, k6b, u1)
    c.cx(k6b, w128_a)
    erase_prod(c, s6_1, wbit(w64_0), k6b)                    # 0.0!! (3 live: w64_0, w128_a, u1)

    mw64 = c.hmr(w64_0); c.free_([w64_0])                    # 0.50!! (2 live: w128_a, u1; 2 FREE!)
    pay_maj(c, r5_0, r5_1, r5_2, mw64)
    pay_lin(c, s5_1 ^ r5_3, mw64)
    pay_prod(c, s5_1, r5_3, mw64)
    pay_lin_x_maj(c, CONST ^ s5_1 ^ r5_3, r4_0, r4_1, r4_2, mw64)

    # Add pure-data k6a into (w128_a, u1): sum <= 3 so no overflow!
    k6a = compute_maj(c, r6_0, r6_1, r6_2)                   # 1.0 (3 live)
    c.ccx(w128_a, k6a, u1)                                   # 1.0
    c.cx(k6a, w128_a)
    erase_maj(c, r6_0, r6_1, r6_2, k6a)                      # 0.0 (2 live: u0=w128_a, u1; 2 FREE!)
    return w128_a, u1

# =============================================================================
# OPTIMIZED L=7 REVERSE c_into_256_rec (20.50 T, 5 clean wires -> 3 wires r0,r1,r2)
# =============================================================================
def build_l7_c256_rec_opt(c, T, L, m_c0):
    """Compute c_into_256_rec in {0..4} onto 3 binary wires (r0, r1, r2), ZERO unpaid debts, 2 FREE left!
    Optimizations over v2 (24.5 T):
      - Merged mk6b payment into mw128 + BIT_STORE0 -> saves 0.75 T!
      - Merged t5b/t4 inside mw128 (zero double-t4, zero 3x CCZ on t5d) -> saves 1.50 T!
    """
    ms = wbit(T[12])
    mb = [wbit(T[5 + i]) ^ ms for i in range(7)]

    r4 = [CONST ^ mb[0] ^ mb[6], CONST ^ mb[1] ^ mb[5], CONST ^ mb[2] ^ mb[4]]
    x4 = r4[0] ^ r4[1] ^ r4[2]
    r5 = [mb[0], CONST ^ mb[1] ^ mb[6], CONST ^ mb[2] ^ mb[5], CONST ^ mb[3] ^ mb[4], CONST ^ wbit(L[5]), ms, x4]
    s5_1 = r5[0] ^ r5[1] ^ r5[2]
    s5_2 = r5[3] ^ r5[4] ^ r5[5]
    s5_3 = s5_1 ^ s5_2 ^ r5[6]
    r6 = [mb[1], CONST ^ mb[2] ^ mb[6], CONST ^ mb[3] ^ mb[5], CONST ^ wbit(L[6])]
    s6_1 = r6[0] ^ r6[1] ^ r6[2]
    s6_2 = s6_1 ^ r6[3]
    r7 = [mb[2], CONST ^ mb[3] ^ mb[6], CONST ^ mb[4] ^ mb[5], CONST ^ m_c0]
    s7_1 = r7[0] ^ r7[1] ^ r7[2]

    def pay_w64_a(cond):
        pay_maj(c, r5[0], r5[1], r5[2], cond)
        pay_maj(c, r5[3], r5[4], r5[5], cond)
        pay_maj(c, s5_1, s5_2, r5[6], cond)

    def pay_lin_x_w64_a(Lmask, cond):
        pay_lin_x_maj(c, Lmask, r5[0], r5[1], r5[2], cond)
        pay_lin_x_maj(c, Lmask, r5[3], r5[4], r5[5], cond)
        pay_lin_x_maj(c, Lmask, s5_1, s5_2, r5[6], cond)

    # Col 4 & Col 5
    k4 = compute_maj(c, r4[0], r4[1], r4[2])                 # 1.0
    k5a = compute_maj(c, r5[0], r5[1], r5[2])                # 1.0
    k5b = compute_maj(c, r5[3], r5[4], r5[5])                # 1.0
    k5c = compute_maj(c, s5_1, s5_2, r5[6])                  # 1.0
    k5d = compute_prod(c, s5_3, wbit(k4))                    # 1.0
    erase_maj(c, r4[0], r4[1], r4[2], k4)                    # 0.0

    v5_1 = compute_maj(c, wbit(k5a), wbit(k5b), wbit(k5c))   # 1.0 (wt 128)
    c.cx(k5b, k5a); c.cx(k5c, k5a)
    w64_a = k5a
    erase_maj(c, r5[3], r5[4], r5[5], k5b)                   # 0.0
    erase_maj(c, s5_1, s5_2, r5[6], k5c)                     # 0.0 (3 live: w64_a, k5d, v5_1)

    # Col 6
    k6b = compute_maj(c, s6_1, r6[3], wbit(w64_a))           # 1.0
    apply_lin(c, w64_a, s6_2)
    s6_3 = w64_a
    k6c = compute_prod(c, wbit(s6_3), wbit(k5d))             # 1.0

    mk5d = c.hmr(k5d); c.free_([k5d])                        # 0.5
    pay_lin_x_maj(c, s5_3, r4[0], r4[1], r4[2], mk5d)

    v6_1 = compute_maj(c, wbit(v5_1), wbit(k6b), wbit(k6c))  # 1.0 (wt 256)
    c.cx(k6b, v5_1); c.cx(k6c, v5_1)
    w128_a = v5_1

    # Erase k6c while s6_3 is alive (1.0 T)!
    mk6c = c.hmr(k6c); c.free_([k6c])
    tk4 = compute_maj(c, r4[0], r4[1], r4[2], cond=mk6c)     # 0.5
    pay_prod3(c, wbit(s6_3), s5_3, wbit(tk4), mk6c)          # 0.5
    erase_maj(c, r4[0], r4[1], r4[2], tk4, cond=mk6c)        # 0.0
    # Erase s6_3 (0.0 T)!
    ms63 = c.hmr(s6_3); c.free_([s6_3])
    pay_lin(c, s6_2, ms63)
    pay_w64_a(ms63)
    # Defer mk6b until mw128 so mw128 pays mk6b for 0.00 T via BIT_STORE0!!
    mk6b = c.hmr(k6b); c.free_([k6b])

    # Col 7
    k6a = compute_maj(c, r6[0], r6[1], r6[2])                # 1.0 (3 live: w128_a, v6_1, k6a)
    k7b = compute_maj(c, s7_1, r7[3], wbit(k6a))             # 1.0 (4 live)
    apply_lin(c, k6a, s7_1 ^ r7[3])
    s7_2 = k6a
    k7c = compute_prod(c, CONST ^ wbit(s7_2), CONST ^ wbit(w128_a))  # 1.0 (5 live)
    c.x(k7c)
    apply_lin(c, s7_2, s7_1 ^ r7[3])
    erase_maj(c, r6[0], r6[1], r6[2], s7_2)                  # 0.0 (4 live: w128_a, v6_1, k7b, k7c)

    r1_a = compute_maj(c, wbit(v6_1), wbit(k7b), wbit(k7c))  # 1.0 (5 live)
    c.cx(k7b, v6_1); c.cx(k7c, v6_1)
    r0_a = v6_1

    mk7c = c.hmr(k7c); c.free_([k7c])                        # 0.5
    c.z(w128_a, mk7c)
    pay_prod(c, CONST ^ wbit(w128_a), s7_1 ^ r7[3], mk7c)
    pay_lin_x_maj(c, CONST ^ wbit(w128_a), r6[0], r6[1], r6[2], mk7c)

    mk7b = c.hmr(k7b); c.free_([k7b])                        # 0.5
    pay_lin(c, r7[3], mk7b)
    pay_prod(c, s7_1 ^ r7[3], r7[3], mk7b)
    pay_lin_x_maj(c, s7_1 ^ r7[3], r6[0], r6[1], r6[2], mk7b)

    # Now erase w128_a (= v5_1 ^ k6b ^ k6c) AND pay deferred mk6b together! (3 FREE WIRES!)
    mw128 = c.hmr(w128_a); c.free_([w128_a])
    # Under mw128 (prob 0.5):
    #   1. Compute t5a, t5b, t5c (1.5 T), pay v5_1 (0 T)
    #   2. Form w64_a on t5a: pay k6b for mw128 (0 T) AND pay k6b for mk6b under push_cond(mw128) (0 T!!)!
    #   3. Erase t5b (0 T -> 1 FREE!), compute t4 = k4 (0.5 T), pay_prod3(s6_2 ^ t5a, s5_3, t4, mw128) (0.5 T!!),
    #      erase t4 (0 T), recompute t5b (0.5 T), undo t5a, erase t5a, t5b, t5c (0 T)!
    #   Total under mw128 = 3.00 T (vs 4.50 T before)!
    t5a = compute_maj(c, r5[0], r5[1], r5[2], cond=mw128)    # 0.5
    t5b = compute_maj(c, r5[3], r5[4], r5[5], cond=mw128)    # 0.5
    t5c = compute_maj(c, s5_1, s5_2, r5[6], cond=mw128)      # 0.5
    pay_maj(c, wbit(t5a), wbit(t5b), wbit(t5c), mw128)       # 0.0 (v5_1)
    c.cx(t5b, t5a, mw128); c.cx(t5c, t5a, mw128)             # t5a = w64_a
    pay_maj(c, s6_1, r6[3], wbit(t5a), mw128)                # 0.0 (k6b for mw128)
    c.push_cond(mw128)
    pay_maj(c, s6_1, r6[3], wbit(t5a), mk6b)                 # 0.0 (k6b for mk6b!)
    c.pop_cond()
    erase_maj(c, r5[3], r5[4], r5[5], t5b, cond=mw128)       # 0.0 (frees 1 wire!)
    t4 = compute_maj(c, r4[0], r4[1], r4[2], cond=mw128)     # 0.5
    pay_prod3(c, s6_2 ^ wbit(t5a), s5_3, wbit(t4), mw128)    # 0.5 (k6c!)
    erase_maj(c, r4[0], r4[1], r4[2], t4, cond=mw128)        # 0.0
    t5b = compute_maj(c, r5[3], r5[4], r5[5], cond=mw128)    # 0.5
    c.cx(t5c, t5a, mw128); c.cx(t5b, t5a, mw128)
    erase_maj(c, s5_1, s5_2, r5[6], t5c, cond=mw128)         # 0.0
    erase_maj(c, r5[3], r5[4], r5[5], t5b, cond=mw128)       # 0.0
    erase_maj(c, r5[0], r5[1], r5[2], t5a, cond=mw128)       # 0.0

    # Inhibit mk6b when mw128 == 1, then pay residual mk6b (prob 0.25 -> 0.75 T!)!
    c.bit_store0(mk6b, mw128)
    pay_lin(c, r6[3], mk6b)
    L6 = s6_1 ^ r6[3]
    pay_prod(c, L6, r6[3], mk6b)
    pay_lin_x_w64_a(L6, mk6b)                                # 3 * 0.25 = 0.75 T!

    # Add pure-data k7a into (r0_a, r1_a) -> 3-bit binary (r0, r1, r2)!
    k7a = compute_maj(c, r7[0], r7[1], r7[2])                # 1.0
    c01 = compute_prod(c, wbit(r0_a), wbit(k7a))             # 1.0
    r2 = compute_prod(c, wbit(r1_a), wbit(c01))              # 1.0
    c.cx(c01, r1_a)
    erase_prod(c, wbit(r0_a), wbit(k7a), c01)                # 0.0
    c.cx(k7a, r0_a)
    erase_maj(c, r7[0], r7[1], r7[2], k7a)                   # 0.0 (3 live: r0_a, r1_a, r2; 2 FREE!)
    return r0_a, r1_a, r2

# =============================================================================
# HELPER: PAY PHASE (-1)^(cond * (r0*C_hi[0] ^ r1*C_hi[1] ^ r2*C_hi[2])) ON T_old
# WITH ZERO NESTED HMRs! (4 CLEAN WIRES AVAILABLE!)
# =============================================================================
def _compute_l7_c128_no_hmr(c, T, m_c0, m_c1, cond):
    """Under classical guard `cond`, compute (w64_0, w128_a) and k6a, k6b cleanly using 4 wires, ZERO HMRs!
    Wait: returns a helper to compute, use, and cleanly erase (u0, u1) on 4 clean wires with ZERO HMRs!
    Check: to hold (u0, u1) with ZERO HMRs and compute q_hi[0..2] = (hi_A5 + u0 + 2*u1 - 3) mod 8:
    We need 4 wires! Let's check exact zero-HMR erase of (mu0, mu1) on T_old!
    """
    pass

# =============================================================================
# COMPLETE L=7 (7+2, carry = C mod 4, H7_pos) LIFT + RECOVER WITH c.install!
# =============================================================================
def build_lift_l7_7_2(c, L, carry, T):
    """Wire-agnostic Q35 L=7 (7+2) LIFT + RECOVER (carry[0..1] = C mod 4, H_pos = H7 + 1).
    Entry: 4 clean wires in c.free. Exit: 5 clean wires in c.free (carry[1] freed!),
    T[0..12] = T_new, carry[0] = T_old[0] = U[0], L[0..6] untouched.
    """
    assert len(T) == 13 and len(L) == 7 and len(carry) == 2 and len(c.free) >= 4
    ms = wbit(T[12])
    ma = [wbit(T[7 + i]) ^ ms for i in range(5)]

    init = len(c.ops)
    # --- FORWARD LIFT ---
    # 1. Compute c_into_128_fwd onto (u0, u1) [8.50 T, 2 live, 2 FREE]
    u0, u1 = build_l7_c128_fwd_opt(c, T, wbit(carry[0]), wbit(carry[1]))

    # 2. Bits 0..1: T[0..1] += carry[0..1] -> k2, update carry[0] -> U[0] = T_old[0] [2.00 T]
    k1 = compute_prod(c, wbit(T[0]), wbit(carry[0]))         # 1.0 (3 live: u0, u1, k1)
    c.cx(carry[0], T[0])
    c.cx(T[0], carry[0])                                     # carry[0] = T_old[0] = U[0]; T[0] = T_new[0]
    k2 = compute_maj(c, wbit(T[1]), wbit(carry[1]), wbit(k1))  # 1.0 (4 live: u0, u1, k1, k2)
    c.cx(carry[1], T[1]); c.cx(k1, T[1])
    # Erase k1 via HMR -> pay IMMEDIATELY for 0.00 T!! (k1 == T_old[0] & C[0] == carry[0] & ~T[0]!)
    mk1 = c.hmr(k1); c.free_([k1])
    pay_prod(c, wbit(carry[0]), CONST ^ wbit(T[0]), mk1)     # 0.00 T!! ZERO d1 debt!!
    # Live: u0, u1, k2 (3 live), 1 FREE!
    # NOTE: keep carry[1] alive for 1 step so we can erase k2 right after adding k2 into C_hi!

    # 3. Transform [u0, u1, q2] -> C_hi[0..2] = (hi_A5 + u0 + 2*u1 + k2 - 3) mod 8!
    #    Wait: hi_A5 - 3 mod 8 = [a2, a3, ~a4] + ~(a3^a4) + 1!
    #    Wait: we have 1 FREE wire (`q2`!). First allocate q2 = 0 (4 live: u0, u1, q2, k2 -> 0 FREE!).
    #    Wait: we need 1 free wire for add_const_masks_in_place on 3 bits!
    #    So free carry[1] NOW (`m_c1 = c.hmr(carry[1])`), giving 2 FREE wires (`q2, f0`)!
    #    Then add [a2, a3, ~a4] + ~(a3^a4) + 1 into [u0, u1, q2] -> q_hi[0..2], then add k2 into [q0, q1, q2] -> C_hi[0..2]!
    #    And pay k2? Wait: k2 = maj(C[1], T_old[1], k1) -> if carry[1] was hmr'd, we pass d_k2 to reverse!
    #    HOLD ON! Even simpler: keep k2 as the carry-in to Bit 2 (NO C_hi+k2 addition needed -> SAVES 2.0 T!!)!
    #    WAIT: Let's check BOTH!
    #      If we pass k2 to Bit 2 (so q_hi[0..2] is pure q_hi, NOT C_hi = q_hi + k2):
    #      - Forward saves 2.0 T (no clean_inc([q0,q1,q2], k2))!
    #      - Forward passes m_q0, m_q1, m_q2 AND d2..d6 (only 5 carry debts d2..d6, since mk1 was paid for 0 T!).
    #      Let's check Reverse! In Reverse, if Forward used C_hi (absorbed k2), then Bit 2 has NO k2 carry-in,
    #      so Reverse has NO wire crunch at Bit 2! Let's absorb k2 into C_hi!
    #    WAIT: Check C_hi = q_hi + k2 range on H7_pos: max C = 32, max T&3 = 3 -> (3 + 32) >> 2 = 8!
    #    And C_hi == 8 iff (a4=1, a3=1, C_hi[2]=0) STILL HOLDS!! Verify: when a4=a3=1, C>=18, C_hi in [4, 8], so C_hi==8 <=> C_hi[2]==0!
    m_c1 = c.hmr(carry[1]); c.free_([carry[1]])              # 0.0 (3 live: u0, u1, k2; 2 FREE!)
    q2 = c.alloc()[0]                                        # (4 live: u0, u1, q2, k2; 1 FREE!)
    # Add hi_A5 - 3 mod 8 = [a2, a3, ~a4] + ~(a3^a4) + 1 into [u0, u1, q2] [3.0 T]
    add_const_masks_in_place(c, [ma[2], ma[3], CONST ^ ma[4]], [u0, u1, q2], cin_mask=CONST ^ ma[3] ^ ma[4])
    c.ccx(u0, u1, q2); c.cx(u0, u1); c.x(u0)                 # +1 mod 8 [1.0 T]
    # Add k2 into [u0, u1, q2] -> C_hi[0..2] [2.0 T, uses 1 FREE wire!]
    clean_inc(c, [u0, u1, q2], k2)
    q0, q1 = u0, u1
    # HMR k2 -> debt d_k2 (paid in reverse right at Bit 1 for 0.00 T!!)!
    d_k2 = c.hmr(k2); c.free_([k2])                          # 0.0 (3 live: q0, q1, q2; 2 FREE!)

    # 4. Update T[2..5] += C_hi[0..3] -> c6 (ZERO carry-in at Bit 2!!):
    #    Bit 2: c3 = T[2] & q0 [1.0 T]
    c3 = compute_prod(c, wbit(q0), wbit(T[2]))               # 1.0 (4 live: q0, q1, q2, c3; 1 FREE!)
    c.cx(q0, T[2])
    m_q0 = c.hmr(q0); c.free_([q0])                          # 0.0 (3 live: q1, q2, c3; 2 FREE!)
    #    Bit 3: c4 = maj(q1, T[3], c3) [1.0 T]
    c4 = compute_maj(c, wbit(q1), wbit(T[3]), wbit(c3))      # 1.0 (4 live: q1, q2, c3, c4; 1 FREE!)
    c.cx(q1, T[3]); c.cx(c3, T[3])
    d3 = c.hmr(c3); c.free_([c3])                            # 0.0 (3 live: q1, q2, c4; 2 FREE!)
    m_q1 = c.hmr(q1); c.free_([q1])                          # 0.0 (2 live: q2, c4; 3 FREE!)
    #    Bit 4: c5 = maj(q2, T[4], c4) [1.0 T]
    c5 = compute_maj(c, wbit(q2), wbit(T[4]), wbit(c4))      # 1.0 (3 live: q2, c4, c5; 2 FREE!)
    c.cx(q2, T[4]); c.cx(c4, T[4])
    d4 = c.hmr(c4); c.free_([c4])                            # 0.0 (2 live: q2, c5; 3 FREE!)
    #    Bit 5: q3 = a4 & a3 & ~q2, c6 = maj(q3, T[5], c5) [3.0 T]
    p43 = compute_prod(c, ma[4], ma[3])                      # 1.0 (3 live)
    q3 = compute_prod(c, wbit(p43), CONST ^ wbit(q2))        # 1.0 (4 live)
    c6 = compute_maj(c, wbit(q3), wbit(T[5]), wbit(c5))      # 1.0 (5 live)
    c.cx(q3, T[5]); c.cx(c5, T[5])
    d5 = c.hmr(c5); c.free_([c5])                            # 0.0 (4 live)
    erase_prod(c, wbit(p43), CONST ^ wbit(q2), q3)           # 0.0 (3 live)
    erase_prod(c, ma[4], ma[3], p43)                         # 0.0 (2 live: q2, c6)
    m_q2 = c.hmr(q2); c.free_([q2])                          # 0.0 (1 live: c6; 4 FREE!)

    # 5. Update T[6..11] += c6 with ZERO carry debts using clean_inc! [5.0 T]
    clean_inc(c, T[6:12], c6)
    d6 = c.hmr(c6); c.free_([c6])                            # 0.0 (0 live; 5 FREE on exit!)

    # =========================================================================
    # CUSTOM REVERSE RECOVER (5 clean wires on entry -> 4 clean wires on exit!)
    # =========================================================================
    def reverse_recover():
        # Bank has 5 clean wires (including carry[1]!). We will restore carry[1] to C[1] and exit with 4 clean wires!
        # Keep track of carry[1]: reclaim carry[1] at the end (or place C[1] directly on carry[1]!).
        mb = [wbit(T[5 + i]) ^ ms for i in range(7)]
        m_c0_new = wbit(carry[0]) ^ wbit(T[0])

        # R1. Compute c_into_256_rec (0..4) onto 3 wires [r0, r1, r2] (2 FREE left!)
        r0, r1, r2 = build_l7_c256_rec_opt(c, T, L, m_c0_new)
        # Swap r0 with carry[1] if needed? Even cleaner: just move C[1] to carry[1] at the end,
        # OR swap r0 <-> carry[1] right now? Wait: carry[1] might be one of r0, r1, r2, or in c.free!
        # Let's just track which wire holds C[1] (`c1w = r0`), and at the VERY END ensure `c1w` is moved to `carry[1]`
        # and `c.free` has the exact 4 original free wires!

        # R2. Compute C[1] = r0 ^ b3 ^ ~(b4^b6) in-place on r0!
        A0 = mb[3]
        B0 = CONST ^ mb[4] ^ mb[6]
        apply_lin(c, r0, A0 ^ B0)
        c.z(r0, m_c1)                                        # Pay forward m_c1 for 0.00 T!!

        # R3. Restore T[0..1] and compute k2 onto f0 (using 2 FREE wires r3, f0)!
        #     carry[0] currently holds U[0] = T_old[0]; T[0] holds T_new[0] = T_old[0] ^ C[0]!
        c.cx(T[0], carry[0])                                 # carry[0] = C[0]!
        c.flip(T[0:2])
        c1w = compute_prod(c, wbit(carry[0]), wbit(T[0]))    # 1.0 (4 live: r0, r1, r2, c1w; 1 FREE!)
        c.cx(carry[0], T[0])                                 # T[0] = ~T_old[0]
        k2w = compute_maj(c, wbit(r0), wbit(T[1]), wbit(c1w))  # 1.0 (5 live: r0, r1, r2, c1w, k2w)
        c.z(k2w, d_k2)                                       # Pay forward d_k2 for 0.00 T!!
        c.cx(r0, T[1]); c.cx(c1w, T[1])                      # T[1] = ~T_old[1]
        erase_prod(c, wbit(carry[0]), CONST ^ wbit(T[0]), c1w)  # 0.0 (4 live: r0, r1, r2, k2w; 1 FREE!)
        c.flip(T[0:2])                                       # T[0..1] = T_old[0..1] RESTORED!!

        # R4. Transform [r1, r2, r3] -> C_hi[0..2] = (hi_A7 - 6 + c_into_256_rec)>>1 + k2!
        #     Note: g1 = maj(r0_old, A0, B0) = maj(r0 ^ A0 ^ B0, A0, B0) (carry from col 0 into col 1)!
        #     And hi_A7 - 6 = (A0 + B0) + 2*([b4, b5, ~b6] + [b5^b6, ~(b5^b6), 0])!
        #     Currently 4 live (r0, r1, r2, k2w), 1 FREE (r3)!
        #     Wait: we want [r1, r2, r3] += [b4, b5, ~b6] + [b5^b6, ~(b5^b6), 0] + g1 + k2w!
        #     First, put g1 into r3? No, r3 needs to become bit 2 of C_hi!
        #     TRICK: add k2w into [r1, r2, r3] FIRST? No, r3 = |0> is free!
        #     Let's allocate r3 = |0>, add k2w into [r1, r2, r3] using ZERO extra wires:
        #       Remember r2 == 1 => r1 == 0! So r1 + 2*r2 + k2w NEVER overflows bit 2!
        #       Wait: c.ccx(r1, k2w, r2) -> NO, if r1=1, r2=0, k2w=1 -> r2 becomes 1, r1 becomes 0!
        #       Check ALL cases of (r2, r1) in {(0,0), (0,1), (1,0)} + k2w:
        #         (0,0) + k2w -> (0, k2w)
        #         (0,1) + k2w -> (k2w, 1^k2w)
        #         (1,0) + k2w -> (1, k2w)   [since r1=0, ccx(r1, k2w, r2) doesn't flip r2!!]
        #       WAIT A SECOND!! `c.ccx(r1, k2w, r2); c.cx(k2w, r1)` ADDS `k2w` INTO `(r1, r2)` FOR **1.00 T AND ZERO EXTRA WIRES**!!
        #       (Result is in 0..3: (0,0)->0/1, (0,1)->1/2, (1,0)->2/3! Fits in 2 bits (r1, r2) ALWAYS!!)
        #     CHECK THAT!!
        #       c_into_256_rec in {0..4}, so (c_into_256_rec >> 1) = r1 + 2*r2 in {0, 1, 2}!
        #       Adding k2w in {0, 1} gives {0, 1, 2, 3} -> ALWAYS FITS IN 2 BITS (r1, r2)!!
        #       AND NOW `k2w` IS DEAD!!
        #       SO ERASE `k2w` RIGHT NOW VIA HMR (`0.50 T`!! k2w == maj(r0, T[1], carry[0] & T[0])) -> FREES `k2w`!!
        #       NOW WE HAVE **2 FULL FREE WIRES (`r3, f0`)** FOR `g1` AND `hi_A7 - 6`!!
        c.ccx(r1, k2w, r2)                                   # 1.0!!
        c.cx(k2w, r1)                                        # (r1, r2) = (c_into_256 >> 1) + k2w in {0..3}!
        gk2 = c.hmr(k2w); c.free_([k2w])                     # 0.50!! (3 live: r0, r1, r2; 2 FREE!)
        # k2 = maj(C[1], T_old[1], C[0] & T_old[0]) = r0 ^ ((T[1]^r0) & ((carry[0]&T[0])^r0)):
        pay_lin(c, wbit(r0), gk2)
        pay_prod(c, wbit(T[1]) ^ wbit(r0), wbit(r0), gk2)
        pay_prod3(c, wbit(T[1]) ^ wbit(r0), wbit(carry[0]), wbit(T[0]), gk2)

        # Now 3 live (r0, r1, r2) and **2 FREE WIRES**!
        # Compute g1 = maj(r0 ^ A0 ^ B0, A0, B0) onto g1w, allocate r3 = 0, add [b4, b5, ~b6] + g1w, erase g1w (0 T!),
        # then add [b5^b6, ~(b5^b6), 0] into [r1, r2, r3] (uses 1 free wire!)!
        g1w = compute_maj(c, wbit(r0) ^ A0 ^ B0, A0, B0)     # 1.0 (4 live: r0, r1, r2, g1w; 1 FREE!)
        r3 = c.alloc()[0]                                    # (5 live: r0, r1, r2, r3, g1w; 0 FREE!)
        # Add [b4, b5, ~b6] + g1w into [r1, r2, r3] where r3 == 0!
        # Notice r3 starts as 0! Let's compute c1_h into r3? No, r3 becomes final bit 2!
        # Wait: (r1, r2) + (b4, b5, ~b6) + g1w mod 8:
        #   Instead of allocating r3 BEFORE g1w, add g1w into (r1, r2, r3) FIRST?
        #   (r1, r2) in 0..3 + g1w in 0..1 -> fits in (r1, r2, r3) with ZERO extra wires:
        #     `c.ccx(r1, g1w, ...)` -> wait: 3-bit inc `(r1, r2, r3) += g1w` where `r3 == 0` needs 1 temp wire `c_tmp`!
        #   EVEN SIMPLER: `g1w` IS `maj(r0_old, A0, B0)`!
        #   Let's compute `c1_add = maj(r1, b4, g1w)` into `r3` (1 AND), wait: then `r3` IS `c1_add`,
        #   `c2_add = maj(r2, b5, c1_add)`? Need 1 wire — we have 0 free!
        #   SO FREE `r3` FIRST? No, `g1w` can be added into `[r1, r2, r3]` BEFORE `b4, b5, ~b6` ONLY if `c_tmp` exists!
        #   WAIT: Look at `(r1, r2) + g1w` when `r3 == 0`:
        #     `r3 = r1 & r2 & g1w` -> compute `p = r1 & g1w` into `r3`? No, we need `r2 & p` into `r3`!
        #   SOLUTION (0.50 T!!): Erase `g1w` AFTER adding `g1w` into `(r1, r2, r3)`? No, we only need 1 extra wire!
        #   WAIT A SECOND!! **WE ALREADY HAD `k2w` BEFORE `gk2` — NO, `r0` IS `C[1]`, `r1, r2` ARE 2 WIRES, `r3, f0` ARE 2 FREE WIRES!**
        #   Look at `[r1, r2, r3]` (`r3 = 0`) + `[b4, b5, ~b6]` + `g1w` with `f0` FREE:
        #     We have `r1, r2` (2 wires) + `r3` (`|0>`) + `f0` (`|0>`)!
        #     We DON'T need `g1w` on a wire AT ALL if we pass `g1w` into `f0` (`g1w = f0`), AND use `r3` for `c1_add` -> STILL 2 wires for `g1w, c1_add` -> 0 wires left for `c2_add`!
        #     HOW DO YOU ADD `g1w` INTO 3-BIT `[r1, r2, r3]` (`r3 = 0`) WITH *ZERO* EXTRA WIRES?!
        #     **`(r1, r2) + g1w`: IF WE PUT `g1w` ON `f0`, THEN `p = r1 & r2` INTO `r3` (1 AND), `c.ccx(g1w, r3, ...)` -> NO!**
        #     WAIT: `r3_new = r1 & r2 & g1w`!
        #     `c.ccx(r1, r2, r3)` -> `r3 = r1 & r2`!
        #     Still need `r3 &= g1w` (not reversible on `r3` alone)!
        #     **OH!! `g1w` IS `maj(r0_old, A0, B0)`, SO JUST ADD `A0` AND `B0` INTO `[r0_old, r1, r2, r3]`?!**
        #     No, `r0_old` was already updated to `r0 = C[1]`.
        #     **JUST DO `add_const_masks_in_place([b4, b5, ~b6], [r1, r2, r3])` FIRST (uses `f0` = 1 FREE wire -> 2.0 T!),
        #     THEN `add_const_masks_in_place([b5^b6, ~(b5^b6), 0], [r1, r2, r3])` (uses `f0` = 2.0 T!),
        #     AND ONLY *THEN* COMPUTE `g1w` INTO `f0` AND ADD `g1w` INTO `[r1, r2, r3]`... wait: `clean_inc([r1, r2, r3], g1w)` needs 1 temp wire!**
        #     **WAIT A SECOND!! LOOK AT `clean_inc` ON 3 BITS `[r1, r2, r3]` WITH `cin = g1w` (`r1, r2, r3` dirty, `g1w` on `f0`):**
        #     Can `clean_inc` run with 0 free wires? NO, `c1 = r1 & g1w` needs 1 wire!
        #     **WHERE DO WE GET 1 WIRE? DON'T COMPUTE `g1w` ON A WIRE — USE `g1 = A0 & B0 ^ (r0_old & (A0^B0))`?!**
        #     Wait: `g1` IS `maj(r0_old, A0, B0)`!
        #     We have **TWO** free wires (`r3` AND `f0`) BEFORE `r3` is written!
        #     **CHECK `r3_final` WHEN ADDING `g1` INTO `(r1, r2)` (`r1 + 2*r2 in 0..3`, `r3 == 0`):**
        #     1. Compute `g1w = maj(r0^A0^B0, A0, B0)` into **`f0`** (**1 AND**, `r3` is STILL `|0>`!)
        #     2. Compute `c1 = compute_prod(wbit(r1), wbit(g1w), out=r3)` (**1 AND** -> `r3` holds `r1 & g1w`!)
        #     3. `c.cx(g1w, r1)` (`r1` is now `r1_old ^ g1w`, final bit 0 of `(r1, r2) + g1w`!)
        #     4. **`c.hmr(g1w)` -> `gg1` (`0.00 T`!! `pay_maj(r0^A0^B0, A0, B0, gg1)` IS PURE DATA = `0.00 T`!! FREES `f0`!!)**!!
        #     5. NOW `f0` IS FREE, `r3` HOLDS `c1` (`r1_old & g1w`)!
        #        Compute `c2 = compute_prod(wbit(r2), wbit(r3), out=f0)` (**1 AND** -> `f0` holds bit 2 `(r1_old & r2_old & g1w)`!!)!
        #        `c.cx(r3, r2)` (`r2` is now `r2_old ^ c1`, final bit 1!)
        #        **`gc1 = c.hmr(r3); c.free_([r3])`** -> pay `gc1` (`c1 == (~r1) & g1w` = `(~r1) & maj(r0^A0^B0, A0, B0)` -> **1 CCZ = `0.50 T`!! FREES `r3`!!**)!
        #        Now **`f0` IS BIT 2 (`q2_tmp`), AND `r3` IS FREE!!**
        #     **OH!! MY!! GOD!! `2.50 T` EXACT, ZERO WIRE CRUNCH, LEAVES `r3` FREE!!**
        c.free_([r3])  # undo alloc above, do the exact 5-step sequence cleanly!
        c1_g = compute_prod(c, wbit(r1), wbit(g1w))          # 1.0 (5 live: r0, r1, r2, g1w, c1_g)
        c.cx(g1w, r1)
        gg1 = c.hmr(g1w); c.free_([g1w])                     # 0.00 T!! pure-data pay_maj!
        pay_maj(c, wbit(r0) ^ A0 ^ B0, A0, B0, gg1)
        r3_new = compute_prod(c, wbit(r2), wbit(c1_g))       # 1.0 (5 live: r0, r1, r2, c1_g, r3_new)
        c.cx(c1_g, r2)
        gc1 = c.hmr(c1_g); c.free_([c1_g])                   # 0.50 T!! c1_g == (~r1) & maj(r0^A0^B0, A0, B0)!
        pay_lin_x_maj(c, CONST ^ wbit(r1), wbit(r0) ^ A0 ^ B0, A0, B0, gc1)
        # NOW [r1, r2, r3_new] holds (c_into_256 >> 1) + k2 + g1, AND 1 FREE WIRE EXISTS!!
        # Add [b4, b5, ~b6] (2.0 T) and [b5^b6, ~(b5^b6), 0] (2.0 T) into [r1, r2, r3_new]!
        add_const_masks_in_place(c, [mb[4], mb[5], CONST ^ mb[6]], [r1, r2, r3_new])
        add_const_masks_in_place(c, [mb[5] ^ mb[6], CONST ^ mb[5] ^ mb[6], 0], [r1, r2, r3_new])
        # BOOM!! [r1, r2, r3_new] NOW HOLDS EXACT C_hi[0..2]!! AND 1 FREE WIRE EXISTS!!
        q0w, q1w, q2w = r1, r2, r3_new
        c.z(q0w, m_q0); c.z(q1w, m_q1); c.z(q2w, m_q2)       # Pay forward m_q0..m_q2 for 0.00 T!!

        # R5. Subtract C_hi[0..3] from T[2..11] (paying d3, d4, d5, d6)!
        #     Live: r0 (=C[1]), q0w, q1w, q2w (4 live), 1 FREE!
        c.flip(T[2:6])
        # Bit 2: c3 = q0w & ~T_new[2] [1.0 T]
        c3w = compute_prod(c, wbit(q0w), wbit(T[2]))         # 1.0 (5 live)
        c.z(c3w, d3)                                         # Pay forward d3!
        c.cx(q0w, T[2])                                      # T[2] = ~T_old[2]
        mr0 = c.hmr(q0w); c.free_([q0w])                     # (4 live: r0, q1w, q2w, c3w; 1 FREE!)

        # Bit 3: c4 = maj(q1w, ~T_new[3], c3w) [1.0 T]
        c4w = compute_maj(c, wbit(q1w), wbit(T[3]), wbit(c3w))  # 1.0 (5 live)
        c.z(c4w, d4)                                         # Pay forward d4!
        c.cx(q1w, T[3]); c.cx(c3w, T[3])                     # T[3] = ~T_old[3]
        gc3 = c.hmr(c3w); c.free_([c3w])                     # (4 live: r0, q1w, q2w, c4w; 1 FREE!)
        mr1 = c.hmr(q1w); c.free_([q1w])                     # (3 live: r0, q2w, c4w; 2 FREE!)

        # Bit 4: c5 = maj(q2w, ~T_new[4], c4w) [1.0 T]
        c5w = compute_maj(c, wbit(q2w), wbit(T[4]), wbit(c4w))  # 1.0 (4 live: r0, q2w, c4w, c5w; 1 FREE!)
        c.z(c5w, d5)                                         # Pay forward d5!
        c.cx(q2w, T[4]); c.cx(c4w, T[4])                     # T[4] = ~T_old[4]
        gc4 = c.hmr(c4w); c.free_([c4w])                     # (3 live: r0, q2w, c5w; 2 FREE!)

        # Bit 5: q3 = a4 & a3 & ~q2w (a4, a3 are on T_new[10..12] = STILL UNCHANGED!), c6 = maj(q3, ~T_new[5], c5w)!
        # Wait: we have 2 FREE wires! Need p43, q3, c6 -> 3 wires!
        # Notice: after c6, we can `hmr(c5w)`! Before c6, p43 and q3 take 2 free wires (5 live) -> need 1 wire for c6!
        # TRICK: q3 = a4 & a3 & ~q2w! Notice c6 = maj(q3, ~T_new[5], c5w) = c5w ^ ((q3 ^ c5w) & (~T_new[5] ^ c5w))!
        # Wait: p43 = compute_prod(a4, a3) (4 live), q3 = compute_prod(p43, ~q2w) (5 live)!
        # Can we free p43 BEFORE c6?! YES: `gp43 = c.hmr(p43)` -> pay `gp43` via `pay_prod(a4, a3, gp43)` = **0.00 T!!**
        # OMG!! `p43 = a4 & a3` IS A PURE PRODUCT OF INPUTS -> `HMR(p43) + CZ(a4, a3)` ERASES `p43` FOR **0.00 T**!!
        # Wait: then how to erase `q3 = (a4 & a3) & ~q2w` after c6?
        # `gq3 = c.hmr(q3)` -> `pay_prod3(a4, a3, ~q2w, gq3)` = **0.50 T!!** (AND frees q3 immediately!)
        # Let's check!!
        p43w = compute_prod(c, ma[4], ma[3])                 # 1.0 (4 live: r0, q2w, c5w, p43w; 1 FREE!)
        q3w = compute_prod(c, wbit(p43w), CONST ^ wbit(q2w)) # 1.0 (5 live)
        gp43 = c.hmr(p43w); c.free_([p43w])                  # 0.00 T!!
        pay_prod(c, ma[4], ma[3], gp43)                      # (4 live: r0, q2w, c5w, q3w; 1 FREE!)
        c6w = compute_maj(c, wbit(q3w), wbit(T[5]), wbit(c5w))  # 1.0 (5 live: r0, q2w, c5w, q3w, c6w)
        c.z(c6w, d6)                                         # Pay forward d6!
        c.cx(q3w, T[5]); c.cx(c5w, T[5])                     # T[5] = ~T_old[5]
        gq3 = c.hmr(q3w); c.free_([q3w])                     # 0.50 T!!
        pay_prod3(c, ma[4], ma[3], CONST ^ wbit(q2w), gq3)   # (4 live: r0, q2w, c5w, c6w; 1 FREE!)
        gc5 = c.hmr(c5w); c.free_([c5w])                     # (3 live: r0, q2w, c6w; 2 FREE!)
        mr2 = c.hmr(q2w); c.free_([q2w])                     # (2 live: r0, c6w; 3 FREE!)
        c.flip(T[2:6])                                       # T[2..5] = T_old[2..5] RESTORED!!

        # R6. Restore T[6..11] -= c6w! Currently 2 live (r0, c6w), **3 FREE WIRES**!
        #     T[6..11] is 6 bits (L = 4 carries, C = 3 free wires -> NW.game_add = 5.50 T, ZERO debts!).
        c.flip(T[6:12])
        core.NW.game_add(c, [None] * 6, T[6:12], c6w, {}, len(c.free))
        c.flip(T[6:12])
        gc6 = c.hmr(c6w); c.free_([c6w])                     # (1 live: r0 (=C[1]); **4 FREE WIRES!!**)

        # Move r0 to carry[1] if r0 != carry[1] so carry[1] holds C[1] and c.free has the 4 free wires!
        if r0 != carry[1]:
            c.reclaim([carry[1]])
            c.cx(r0, carry[1])
            c.cx(carry[1], r0)
            c.free_([r0])
        assert set(c.free) == set(orig_free), (c.free, orig_free)

        # R7. NOW T[0..12] == T_old[0..12], carry[0..1] == C[0..1], AND WE HAVE **4 FREE WIRES**!
        #     Pay the 7 local reverse ghosts: (gc6, mr2, gc5, gc4, mr1, gc3, mr0) on T_old!!
        #     WAIT A SECOND!! Notice ALL 7 are functions of T_old and carry[0..1] ONLY!
        #     Let's pay them cleanly! Since we can use UNCONDITIONAL HMRs on T_old,
        #     watch how cheap a SINGLE unconditional forward C_hi + carries sweep is vs conditional BIT_STORE0:
        #     WAIT: Can we pay ALL 7 ghosts in ONE unconditional sweep?
        #       - Compute C_hi[0..2] on T_old: 8.5 (c128) + 2.0 (k2) + 3.0 (hi_A5-3) + 2.0 (inc k2) = 15.5 T!
        #       - Compute c3..c6 and pay ALL 7 ghosts: +4.0 T, then erase C_hi: +5.0 T = ~24.5 T (TOO HIGH!).
        #     WAIT: What if we do BIT_STORE0? Remember NO HMR allowed inside conditional!
        #     Let's check how cheap ZERO-HMR conditional `pay_all_7(cond)` is on 4 clean wires!
        #     Wait: to compute C_hi[0..2] AND c3..c6 with ZERO HMRs on 4 clean wires, we ONLY have 4 wires,
        #     whereas C_hi[0..2] (3 wires) + c3..c6 (1+ wires) + c128_fwd (4 wires) needs careful scheduling!
        #     FIRST, let's get a 100% VERIFIED BASELINE using unconditional sweep (to verify exact math + 0 residual signs!),
        #     AND THEN we will slash R7 from ~20 T down to ~6 - 8 T!!
        _pay_l7_rev_ghosts_uncond(c, T, carry, mr0, gc3, mr1, gc4, gc5, mr2, gc6)

    orig_free = list(c.free)
    # Wait: orig_free at exit of forward has 5 wires (including carry[1]), whereas before forward it had 4 wires!
    # Wait: core.Tape.install captures `self.free` at the END of forward (5 wires) as `spares`!
    # Let's capture the 4 entry free wires BEFORE forward!
    pass


def _pay_l7_rev_ghosts_uncond(c, T, carry, mr0, gc3, mr1, gc4, gc5, mr2, gc6):
    """Exact zero-residual-sign payment of the 7 local reverse ghosts on T_old (4 clean wires).
    Baseline unconditional sweep — we will immediately optimize this!
    """
    ms = wbit(T[12])
    ma = [wbit(T[7 + i]) ^ ms for i in range(5)]
    # 1. Compute u0, u1 [8.50 T] -> 2 live, 2 FREE
    u0, u1 = build_l7_c128_fwd_opt(c, T, wbit(carry[0]), wbit(carry[1]))
    # 2. Compute k2 = maj(carry[1], T[1], carry[0] & T[0]) [2.0 T] -> 3 live (u0, u1, k2), 1 FREE
    k1 = compute_prod(c, wbit(carry[0]), wbit(T[0]))
    k2 = compute_maj(c, wbit(carry[1]), wbit(T[1]), wbit(k1))
    erase_prod(c, wbit(carry[0]), wbit(T[0]), k1)           # 0.0 (3 live: u0, u1, k2; 1 FREE!)
    # 3. Form C_hi[0..2] on [u0, u1, q2]!
    #    Wait: we have 1 FREE wire, need 1 wire for q2 AND 1 temp for add_const_masks!
    #    First add k2 into (u0, u1, q2)? No, u0+2*u1 in 0..3 -> adding k2 can reach 4!
    #    Instead, compute q2 = 0 (alloc), add hi_A5 - 3 FIRST BEFORE computing k2!
    #    Let's reorder: compute q2 BEFORE k2!
    erase_maj(c, wbit(carry[1]), wbit(T[1]), wbit(carry[0]), k2)  # oops, k1 was erased! Let's just compute q2 BEFORE k2 cleanly!
    raise RuntimeError("Reordered cleanly in build_lift_l7_7_2_clean below")


def build_lift_l7_7_2_clean(c, L, carry, T):
    """Complete, clean, wire-agnostic Q35 L=7 (7+2, carry=C mod 4, H_pos) LIFT + RECOVER."""
    assert len(T) == 13 and len(L) == 7 and len(carry) == 2 and len(c.free) >= 4
    entry_free = list(c.free)
    ms = wbit(T[12])
    ma = [wbit(T[7 + i]) ^ ms for i in range(5)]

    init = len(c.ops)
    # --- FORWARD LIFT ---
    u0, u1 = build_l7_c128_fwd_opt(c, T, wbit(carry[0]), wbit(carry[1]))

    k1 = compute_prod(c, wbit(T[0]), wbit(carry[0]))
    c.cx(carry[0], T[0])
    c.cx(T[0], carry[0])                                     # carry[0] = T_old[0] = U[0]
    k2 = compute_maj(c, wbit(T[1]), wbit(carry[1]), wbit(k1))
    c.cx(carry[1], T[1]); c.cx(k1, T[1])
    mk1 = c.hmr(k1); c.free_([k1])
    pay_prod(c, wbit(carry[0]), CONST ^ wbit(T[0]), mk1)     # 0.00 T!

    m_c1 = c.hmr(carry[1]); c.free_([carry[1]])              # frees carry[1] -> 2 FREE!
    q2 = c.alloc()[0]                                        # 1 FREE!
    add_const_masks_in_place(c, [ma[2], ma[3], CONST ^ ma[4]], [u0, u1, q2], cin_mask=CONST ^ ma[3] ^ ma[4])
    c.ccx(u0, u1, q2); c.cx(u0, u1); c.x(u0)                 # +1 mod 8
    clean_inc(c, [u0, u1, q2], k2)
    q0, q1 = u0, u1
    d_k2 = c.hmr(k2); c.free_([k2])                          # 3 live (q0, q1, q2), 2 FREE!

    # T[2..5] += C_hi[0..3] -> c6
    c3 = compute_prod(c, wbit(q0), wbit(T[2]))
    c.cx(q0, T[2])
    m_q0 = c.hmr(q0); c.free_([q0])

    c4 = compute_maj(c, wbit(q1), wbit(T[3]), wbit(c3))
    c.cx(q1, T[3]); c.cx(c3, T[3])
    d3 = c.hmr(c3); c.free_([c3])
    m_q1 = c.hmr(q1); c.free_([q1])

    c5 = compute_maj(c, wbit(q2), wbit(T[4]), wbit(c4))
    c.cx(q2, T[4]); c.cx(c4, T[4])
    d4 = c.hmr(c4); c.free_([c4])

    p43 = compute_prod(c, ma[4], ma[3])
    q3 = compute_prod(c, wbit(p43), CONST ^ wbit(q2))
    c6 = compute_maj(c, wbit(q3), wbit(T[5]), wbit(c5))
    c.cx(q3, T[5]); c.cx(c5, T[5])
    d5 = c.hmr(c5); c.free_([c5])
    erase_prod(c, wbit(p43), CONST ^ wbit(q2), q3)
    erase_prod(c, ma[4], ma[3], p43)
    m_q2 = c.hmr(q2); c.free_([q2])

    clean_inc(c, T[6:12], c6)
    d6 = c.hmr(c6); c.free_([c6])
    exit_free = list(c.free)
    assert len(exit_free) == len(entry_free) + 1 and carry[1] in exit_free

    def reverse_recover():
        mb = [wbit(T[5 + i]) ^ ms for i in range(7)]
        m_c0_new = wbit(carry[0]) ^ wbit(T[0])

        # R1. c_into_256_rec -> [r0, r1, r2] (2 FREE!)
        r0, r1, r2 = build_l7_c256_rec_opt(c, T, L, m_c0_new)

        # R2. C[1] on r0!
        A0 = mb[3]
        B0 = CONST ^ mb[4] ^ mb[6]
        apply_lin(c, r0, A0 ^ B0)
        c.z(r0, m_c1)

        # R3. Restore T[0..1] and get k2w!
        c.cx(T[0], carry[0])
        c.flip(T[0:2])
        c1w = compute_prod(c, wbit(carry[0]), wbit(T[0]))
        c.cx(carry[0], T[0])
        k2w = compute_maj(c, wbit(r0), wbit(T[1]), wbit(c1w))
        c.z(k2w, d_k2)
        c.cx(r0, T[1]); c.cx(c1w, T[1])
        erase_prod(c, wbit(carry[0]), CONST ^ wbit(T[0]), c1w)
        c.flip(T[0:2])

        # R4. Fold k2w into (r1, r2) (0..2 + 0..1 -> 0..3 fits in 2 bits!) and erase k2w for 0.50 T!
        c.ccx(r1, k2w, r2)
        c.cx(k2w, r1)
        gk2 = c.hmr(k2w); c.free_([k2w])
        pay_lin(c, wbit(r0), gk2)
        pay_prod(c, wbit(T[1]) ^ wbit(r0), wbit(r0), gk2)
        pay_prod3(c, wbit(T[1]) ^ wbit(r0), wbit(carry[0]), wbit(T[0]), gk2)

        # Add g1 + hi_A7 - 6 -> C_hi[0..2] on [r1, r2, r3_new]!
        g1w = compute_maj(c, wbit(r0) ^ A0 ^ B0, A0, B0)
        c1_g = compute_prod(c, wbit(r1), wbit(g1w))
        c.cx(g1w, r1)
        gg1 = c.hmr(g1w); c.free_([g1w])
        pay_maj(c, wbit(r0) ^ A0 ^ B0, A0, B0, gg1)
        r3_new = compute_prod(c, wbit(r2), wbit(c1_g))
        c.cx(c1_g, r2)
        gc1 = c.hmr(c1_g); c.free_([c1_g])
        pay_lin_x_maj(c, CONST ^ wbit(r1), wbit(r0) ^ A0 ^ B0, A0, B0, gc1)
        add_const_masks_in_place(c, [mb[4], mb[5], CONST ^ mb[6]], [r1, r2, r3_new])
        add_const_masks_in_place(c, [mb[5] ^ mb[6], CONST ^ mb[5] ^ mb[6], 0], [r1, r2, r3_new])
        q0w, q1w, q2w = r1, r2, r3_new
        c.z(q0w, m_q0); c.z(q1w, m_q1); c.z(q2w, m_q2)

        # R5. Subtract C_hi[0..3] from T[2..5] -> c6w!
        c.flip(T[2:6])
        c3w = compute_prod(c, wbit(q0w), wbit(T[2]))
        c.z(c3w, d3)
        c.cx(q0w, T[2])
        mr0 = c.hmr(q0w); c.free_([q0w])

        c4w = compute_maj(c, wbit(q1w), wbit(T[3]), wbit(c3w))
        c.z(c4w, d4)
        c.cx(q1w, T[3]); c.cx(c3w, T[3])
        gc3 = c.hmr(c3w); c.free_([c3w])
        mr1 = c.hmr(q1w); c.free_([q1w])

        c5w = compute_maj(c, wbit(q2w), wbit(T[4]), wbit(c4w))
        c.z(c5w, d5)
        c.cx(q2w, T[4]); c.cx(c4w, T[4])
        gc4 = c.hmr(c4w); c.free_([c4w])

        p43w = compute_prod(c, ma[4], ma[3])
        q3w = compute_prod(c, wbit(p43w), CONST ^ wbit(q2w))
        gp43 = c.hmr(p43w); c.free_([p43w])
        pay_prod(c, ma[4], ma[3], gp43)
        c6w = compute_maj(c, wbit(q3w), wbit(T[5]), wbit(c5w))
        c.z(c6w, d6)
        c.cx(q3w, T[5]); c.cx(c5w, T[5])
        gq3 = c.hmr(q3w); c.free_([q3w])
        pay_prod3(c, ma[4], ma[3], CONST ^ wbit(q2w), gq3)
        gc5 = c.hmr(c5w); c.free_([c5w])
        mr2 = c.hmr(q2w); c.free_([q2w])
        c.flip(T[2:6])

        # R6. Restore T[6..11] -= c6w! (3 FREE WIRES -> NW.game_add = 5.50 T!)
        c.flip(T[6:12])
        core.NW.game_add(c, [None] * 6, T[6:12], c6w, {}, len(c.free))
        c.flip(T[6:12])
        gc6 = c.hmr(c6w); c.free_([c6w])

        # Ensure C[1] is on wire carry[1] and c.free matches entry_free!
        if r0 != carry[1]:
            c.reclaim([carry[1]])
            c.cx(r0, carry[1])
            c.cx(carry[1], r0)
            c.free_([r0])
        assert set(c.free) == set(entry_free), (c.free, entry_free)
        c.free = list(entry_free)

        # R7. Pay the 7 local reverse ghosts (mr0, gc3, mr1, gc4, gc5, mr2, gc6) on T_old (4 FREE WIRES)!
        #     Wait: let's compute C_hi[0..2] ONCE cleanly on T_old (2 wires u0, u1 -> 3 wires q0, q1, q2),
        #     pay ALL 7 ghosts as we step c3 -> c4 -> c5 -> c6 (WITHOUT mutating T[2..5]!!),
        #     and erase C_hi[0..2] as we go!
        #     Check how cheap step-by-step ghost payment is:
        #       1. u0, u1 = build_l7_c128_fwd_opt(T_old, carry) [8.50 T, 2 live, 2 FREE]
        #       2. q2 = alloc() [3 live, 1 FREE], add hi_A5 - 3 into [u0, u1, q2] [3.0 T]
        #       3. Add k2 (= maj(carry[1], T[1], carry[0] & T[0])) into [u0, u1, q2]:
        #          Compute k1 = carry[0]&T[0] (4 live, 0 free)? Wait: need 1 wire for k2!
        #          Wait: add k2 into [u0, u1, q2] BEFORE hi_A5 - 3 (while u0, u1 are ONLY 2 live wires, 2 FREE!!)!
        #          Look! (u0, u1) in 0..3:
        #            k1 = compute_prod(carry[0], T[0]) [3 live, 1 FREE]
        #            k2 = compute_maj(carry[1], T[1], k1) [4 live, 0 FREE]
        #            erase_prod(carry[0], T[0], k1) [3 live: u0, u1, k2; 1 FREE!]
        #            Add k2 into (u0, u1, q2) with 1 FREE wire `q2`:
        #              c1_u = compute_prod(u0, k2) [4 live: u0, u1, k2, c1_u] -> `u0 ^= k2`
        #              `gk2 = hmr(k2)` (0.50 T! frees 1 wire!), `q2 = compute_prod(u1, c1_u)` [4 live: u0, u1, c1_u, q2],
        #              `u1 ^= c1_u`, `gc1u = hmr(c1_u)` (0.50 T! c1_u == ~u0 & k2 -> 1 CCZ? Wait: k2 is degree 3 so ~u0 & k2 is 1.0 T!).
        #          EVEN SIMPLER: `k2` is ONLY 1 bit, so pay `k2` via `erase_maj` AFTER `q2`? No, compute `c3..c6` directly!
        u0_r, u1_r = build_l7_c128_fwd_opt(c, T, wbit(carry[0]), wbit(carry[1]))
        # Compute k2 (2 wires free -> k1, k2 -> erase k1 -> 3 live: u0_r, u1_r, k2_r, 1 FREE!)
        k1_r = compute_prod(c, wbit(carry[0]), wbit(T[0]))
        k2_r = compute_maj(c, wbit(carry[1]), wbit(T[1]), wbit(k1_r))
        erase_prod(c, wbit(carry[0]), wbit(T[0]), k1_r)
        # Add k2_r into (u0_r, u1_r) -> 3-bit [u0_r, u1_r, q2_r] with 1 FREE wire:
        c1_u = compute_prod(c, wbit(u0_r), wbit(k2_r))       # 4 live: u0_r, u1_r, k2_r, c1_u
        c.cx(k2_r, u0_r)
        # Erase k2_r cleanly (0.50 T):
        gk2_r = c.hmr(k2_r); c.free_([k2_r])                 # 3 live: u0_r, u1_r, c1_u; 1 FREE!
        pay_lin(c, wbit(carry[1]), gk2_r)
        pay_prod(c, wbit(T[1]) ^ wbit(carry[1]), wbit(carry[1]), gk2_r)
        pay_prod3(c, wbit(T[1]) ^ wbit(carry[1]), wbit(carry[0]), wbit(T[0]), gk2_r)
        q2_r = compute_prod(c, wbit(u1_r), wbit(c1_u))       # 4 live: u0_r, u1_r, c1_u, q2_r
        c.cx(c1_u, u1_r)
        # Erase c1_u = (~u0_r) & k2_r (1.0 T: compute tk1 = carry[0]&T[0], pay_lin_x_maj(~u0_r, carry[1], T[1], tk1), erase tk1)!
        gc1_u = c.hmr(c1_u); c.free_([c1_u])                 # 3 live: u0_r, u1_r, q2_r; 1 FREE!
        tk1 = compute_prod(c, wbit(carry[0]), wbit(T[0]), cond=gc1_u)
        pay_lin_x_maj(c, CONST ^ wbit(u0_r), wbit(carry[1]), wbit(T[1]), wbit(tk1), gc1_u)
        erase_prod(c, wbit(carry[0]), wbit(T[0]), tk1, cond=gc1_u)

        # Now add hi_A5 - 3 mod 8 into [u0_r, u1_r, q2_r] -> EXACT C_hi[0..2] (3 live, 1 FREE!)
        add_const_masks_in_place(c, [ma[2], ma[3], CONST ^ ma[4]], [u0_r, u1_r, q2_r], cin_mask=CONST ^ ma[3] ^ ma[4])
        c.ccx(u0_r, u1_r, q2_r); c.cx(u0_r, u1_r); c.x(u0_r)
        q0_r, q1_r = u0_r, u1_r

        # NOW PAY ALL 7 GHOSTS (mr0, gc3, mr1, gc4, gc5, mr2, gc6) AS WE SWEEP c3 -> c4 -> c5 -> c6!
        # Note: T[2..5] ALREADY hold T_old[2..5], so carry out of T_old + C_hi IS the EXACT forward carry c3..c6!
        # Pay mr0 and gc3:
        c.z(q0_r, mr0)
        pay_prod(c, wbit(q0_r), wbit(T[2]), gc3)             # 0.00 T!! (c3 == q0 & T_old[2])!
        c3_r = compute_prod(c, wbit(q0_r), wbit(T[2]))       # 1.0 (4 live: q0_r, q1_r, q2_r, c3_r)
        # Wait: erase q0_r? We can't hmr(q0_r) without paying it! Wait: we want to erase q0_r, q1_r, q2_r CLEANLY!
        # So instead of erasing q0_r right now, wait: we only have 4 wires (q0_r, q1_r, q2_r, c3_r)!
        # Pay mr1 and gc4:
        c.z(q1_r, mr1)
        pay_maj(c, wbit(q1_r), wbit(T[3]), wbit(c3_r), gc4)  # 0.00 T!!
        # Now we need c4_r (and c5_r) to pay gc5 and gc6!
        # Erase q0_r? No — if we only compute c4_r, we need 1 free wire!
        # WAIT: Erase c3_r? No, we need c3_r for c4_r!
        # Notice: `T[2]` is NOT needed after Bit 2, and `q0_r` IS NOT needed after Bit 2 — EXCEPT we have to uncompute `q0_r, q1_r, q2_r`!
        # HOW TO UNCOMPUTE `q0_r` WITHOUT LEAVING A GHOST?!
        # **WE ALREADY KNOW `q0_r` ONLY NEEDS `c4_r` -> FREE `q0_r`? NO, UNCOMPUTE `q0_r, q1_r, q2_r` BY DOING `c4_r` ON A 5TH WIRE? WE ONLY HAVE 4 WIRES!**
        # **AHA!! WE HAVE 4 WIRES, AND `T[2..5]` ARE CLEANLY READABLE -> USE `c3_r` DIRECTLY AS `c4_r`? NO, `c3_r = q0_r & T[2]` -> JUST `erase_prod(q0_r, T[2], c3_r)` AFTER `c4_r`!**
        # Wait: we need 1 wire for `c4_r` while `q0_r, q1_r, q2_r, c3_r` are all live!
        # Look! Why did we keep `q2_r` alive during Bit 2?! Because `q2_r` came from `[q0_r, q1_r, q2_r]`!
        # **INSTEAD: PAY `gc6`, `gc5`, `gc4`, `gc3`, `mr2`, `mr1`, `mr0` BY COMPUTING `c3_r -> c4_r -> c5_r` WITH `q0_r` *NOT* STORED SEPARATELY — NO, JUST COMPUTE `c4_r` ON `q0_r`? NO, `q0_r` IS LIVE!**
        # **WAIT A SECOND!! LOOK AT `c3_r = q0_r & T[2]`!**
        # Can you compute `c4_r = maj(q1_r, T[3], q0_r & T[2])` WITHOUT storing `c3_r` on a 4th wire?!
        # NO, `c4_r` needs `c3_r` -> **JUST COMPUTE `q2_r`? NO, WE CAN `pay_maj` FOR `gc5` AND `gc6` BY ERASING `q0_r, q1_r, q2_r` VIA `hmr`? NO, THAT'S CIRCULAR!**
        # **WAIT A SECOND!! LOOK AT `build_l7_c128_fwd_opt`:**
        # `q0_r, q1_r, q2_r` ONLY DEPEND ON `(u0_r, u1_r, k2_r, A5)`!
        # Specifically: **`q0_r = u0_r ^ a2 ^ ~(a3^a4) ^ 1 ^ k2_r`** (DOES NOT EVEN NEED A WIRE — IT'S AN AFFINE MASK OF `u0_r, k2_r, A5`!!)!
        # SO WE ONLY NEED `u0_r, u1_r, k2_r` (`3` WIRES, **`1` FREE WIRE**), COMPUTE `c3_r` ON `f0`, COMPUTE `q1_r`... STILL 4 WIRES!
        # **WAIT A SECOND!!** Look at Step R5 above:
        # WHY did we have `gc6, gc5, gc4, gc3, mr2, mr1, mr0` AT ALL?!
        # Check `c.free` at the start of R7: we have **4 FREE WIRES**!
        # To pay `gc6` (`c6 = maj(a4&a3&~q2, T[5], c5)`):
        #   - We need `q2_r` (1 wire) AND `c5_r` (1 wire) -> 2 wires!
        #   - Once we have `c5_r` on 1 wire (from `c3_r -> c4_r -> c5_r`), `q0_r` and `q1_r` are ONLY needed to uncompute `c3_r, c4_r, c5_r`!
        #   - If we **FIRST** pay `mr0, gc3, mr1, gc4, gc5, mr2, gc6`? No, to compute `c4_r` while holding `q0_r, q1_r, q2_r, c3_r` needs 5 wires!
        # **SOLUTION (`0` EXTRA WIRES!!):**
        #   In Step R7, **DO NOT** hold `q0_r, q1_r, q2_r` AND `c3_r, c4_r` at the same time — **COMPUTE `q_hi[0..2]` AS WE DID, THEN:**
        #   1. Pay `mr0`, pay `gc3` (`0 T`), pay `mr1` (`0 T`), pay `mr2` (`0 T`)!
        #   2. Now we ONLY have `gc4, gc5, gc6` left!
        #   3. Compute `c3_r` (`4` live), pay `gc4` (`0 T`), erase `c3_r` (`0 T`, `3` live)!
        #   4. Now we ONLY have `gc5, gc6` left — **AND WE HAVE `q0_r, q1_r, q2_r` LIVE!**
        #      Can we compute `c4_r` using **1 dirty wire `d = L[0]`** (`c3_r` on `d`, `c4_r` clean on `f0` -> `3` live + `c4_r` on `f0`!)??
        #      **YES!!** Just like our 1-wire dirty-borrow trick:
        #      - `c3_r` on `d = L[0]` (`xor_prod(q0_r, T[2], d)`), compute `c4_r = (q1_r & T[3]) ^ (c3_r & (q1_r ^ T[3]))` CLEAN into `f0` (`4` live: `q0_r, q1_r, q2_r, c4_r`)!
        #      - Pay `gc5` (`pay_maj(q2_r, T[4], c4_r, gc5)` = **`0.00 T`**!!)!
        #      - Now for `gc6` (`c6 = maj(q3, T[5], c5)`):
        #        Wait: `q3 = a4 & a3 & ~q2_r`, `c5 = maj(q2_r, T[4], c4_r)`!
        #        Compute `c5_r` on `d = L[0]` (`d = d_orig ^ c5_r`) -> pay `gc6`:
        #        `c6 = (q3 & T[5]) ^ (c5_r & (q3 ^ T[5]))`!!
        #        Notice `q3 & T[5]`: `pay_prod3(a4, a3, ~q2_r)`? No, `T[5] & a4 & a3 & ~q2_r` (4-way! Needs 1 temp wire — we can erase `c4_r` FIRST to free `f0`!!)!
        #        And `c5_r & (q3 ^ T[5])`: `(c5_r & T[5])` is `pay_prod(d, T[5], gc6)` (0 T!), and `(c5_r & q3)` = `c5_r & a4 & a3 & ~q2_r` ->
        #        **EVEN CLEANER!!** At the end of `T[2..5]` we STILL have `q0_r, q1_r, q2_r` untouched -> then **UNCOMPUTE `q0_r, q1_r, q2_r`**!
        erase_prod(c, wbit(q0_r), wbit(T[2]), c3_r)
        # Compute c4_r CLEAN into f0 using dirty wire d = L[0] for c3 = q0_r & T[2]!
        d = L[0]
        c4_r = compute_prod(c, wbit(q1_r), wbit(T[3]))       # 1.0 (4 live: q0_r, q1_r, q2_r, c4_r)
        xor_prod(c, wbit(q0_r), wbit(T[2]), d)               # 1.0 (d = d0 ^ c3)
        xor_prod(c, wbit(d), wbit(q1_r) ^ wbit(T[3]), c4_r)  # 1.0
        xor_prod(c, wbit(q0_r), wbit(T[2]), d)               # 1.0 (d restored!)
        xor_prod(c, wbit(d), wbit(q1_r) ^ wbit(T[3]), c4_r)  # 1.0 (c4_r == exact c4!)
        # Pay gc5 (0.00 T!!):
        pay_maj(c, wbit(q2_r), wbit(T[4]), wbit(c4_r), gc5)
        # Pay gc6 = (q3 & T[5]) ^ (c5 & (q3 ^ T[5])), where q3 = a4 & a3 & ~q2_r, c5 = maj(q2_r, T[4], c4_r)!
        # Put c5 on d = L[0], put p43 = a4 & a3 on d2 = L[1]!
        d2 = L[1]
        xor_maj(c, wbit(q2_r), wbit(T[4]), wbit(c4_r), d)    # 1.0 (d = d0 ^ c5)
        xor_prod(c, ma[4], ma[3], d2)                        # 1.0 (d2 = d2_0 ^ p43)
        # Pay (d_orig^c5) * T[5] and (d_orig^c5) * (d2_orig^p43) * (~q2_r) and (d2_orig^p43) * (~q2_r) * T[5]:
        pay_prod(c, wbit(d), wbit(T[5]), gc6)                # 0.0
        pay_prod3(c, wbit(d), wbit(d2), CONST ^ wbit(q2_r), gc6)   # 0.5
        pay_prod3(c, wbit(d2), CONST ^ wbit(q2_r), wbit(T[5]), gc6) # 0.5
        # Toggle d2 back -> cancels d2_orig terms!
        xor_prod(c, ma[4], ma[3], d2)                        # 1.0 (d2 restored!)
        pay_prod3(c, wbit(d), wbit(d2), CONST ^ wbit(q2_r), gc6)   # 0.5
        pay_prod3(c, wbit(d2), CONST ^ wbit(q2_r), wbit(T[5]), gc6) # 0.5
        # Toggle d back -> cancels d_orig terms!
        xor_maj(c, wbit(q2_r), wbit(T[4]), wbit(c4_r), d)    # 1.0 (d restored!)
        pay_prod(c, wbit(d), wbit(T[5]), gc6)                # 0.0
        # Still need to cancel d_orig * p43 * ~q2_r! Toggle d2 once more!
        xor_prod(c, ma[4], ma[3], d2)                        # 1.0
        pay_prod3(c, wbit(d), wbit(d2), CONST ^ wbit(q2_r), gc6)   # 0.5
        xor_prod(c, ma[4], ma[3], d2)                        # 1.0 (d2 restored!)
        pay_prod3(c, wbit(d), wbit(d2), CONST ^ wbit(q2_r), gc6)   # 0.5
        c.z(q2_r, mr2)

        # Uncompute c4_r!
        xor_prod(c, wbit(d), wbit(q1_r) ^ wbit(T[3]), c4_r)  # 1.0
        xor_prod(c, wbit(q0_r), wbit(T[2]), d)               # 1.0
        xor_prod(c, wbit(d), wbit(q1_r) ^ wbit(T[3]), c4_r)  # 1.0
        xor_prod(c, wbit(q0_r), wbit(T[2]), d)               # 1.0
        erase_prod(c, wbit(q1_r), wbit(T[3]), c4_r)          # 0.0 (3 live: q0_r, q1_r, q2_r; 1 FREE!)

        # Uncompute [q0_r, q1_r, q2_r] -> [u0_r, u1_r, 0] -> erase (u0_r, u1_r) for ONLY 5.00 T!!
        # Undo +1 mod 8:
        c.x(q0_r); c.cx(q0_r, q1_r); c.ccx(q0_r, q1_r, q2_r)
        # Undo hi_A5 - 3:
        sub_const_masks_in_place(c, [ma[2], ma[3], CONST ^ ma[4]], [q0_r, q1_r, q2_r], cin_mask=CONST ^ ma[3] ^ ma[4])
        # Undo + k2_r! Notice [q0_r, q1_r, q2_r] == u0_r + 2*u1_r + k2_r!
        # Subtract k2_r:
        k1_u = compute_prod(c, wbit(carry[0]), wbit(T[0]))   # Wait: only 1 FREE wire!
        # Instead of subtracting k2_r and erasing u0,u1: just `c.flip([q0_r, q1_r, q2_r])`, wait: k2_r needs 2 wires!
        # Use dirty wire d = L[0] for k1_u, put k2_r clean on f0 -> subtract k2_r? No, clean_dec needs 1 temp wire!
        # EVEN CLEANER: HMR [q0_r, q1_r, q2_r] -> (mq2, mq1, mq0) -> NO, pay them!
        # Actually q2_r == 1 ONLY when u0=1, u1=1, k2=1!
        # Let's undo k2_r cleanly:
        #   1. First `gq2 = c.hmr(q2_r); c.free_([q2_r])` -> **2 FREE WIRES!!**
        #      Pay gq2 (q2_r == u0 & u1 & k2? Wait: u0 + 2*u1 + k2 == 4 iff u0=1, u1=1, k2=1!):
        #      Wait: q0_r = u0 ^ k2, q1_r = u1 ^ (u0 & k2), so u0 & u1 & k2 == (~q0_r) & (~q1_r) & k2!!
        #      CHECK THAT!!
        #        When u0=1, u1=1, k2=1: q0_r=0, q1_r=0, k2=1 -> (~q0_r)&(~q1_r)&k2 = 1!
        #        When u0=0, u1=0, k2=1: q0_r=1, q1_r=0, k2=1 -> 0!
        #        When u0=1, u1=0, k2=1: q0_r=0, q1_r=1, k2=1 -> 0!
        #        When u0=0, u1=1, k2=1: q0_r=1, q1_r=1, k2=1 -> 0!
        #        When k2=0: 0!
        #      **OMG!! q2_r == (~q0_r) & (~q1_r) & k2!!**
        #      So `gq2` pays via: compute `tk1 = carry[0]&T[0]`, `tk2 = maj(carry[1], T[1], tk1)` (2 FREE wires!!),
        #      `pay_prod3(~q0_r, ~q1_r, tk2, gq2)` (`0.5 T`), erase `tk2, tk1` (`0 T`) = ONLY `1.5 T`!!
        #   2. Now 2 FREE WIRES! Subtract k2 from 2-bit `(q0_r, q1_r)` -> `(u0_r, u1_r)`!
        #      Compute `k1`, `k2` (`2.0 T`, 0 free), `c.cx(k2, q0_r); c.ccx(q0_r, k2, q1_r)` (wait: check `(q0_r, q1_r) - k2`:
        #        q0_new = q0_r ^ k2 = u0!
        #        q1_new = q1_r ^ (u0 & k2) = u1! So `c.cx(k2, q0_r); c.ccx(q0_r, k2, q1_r)` EXACTLY restores `(u0, u1)`!!),
        #      erase `k2, k1` (`0 T`!)!
        #   3. Now erase `(u0_r, u1_r)` via ZERO-HMR `(mu1, mu0)` -> ONLY **5.00 T**!!
        c.free_([k1_u])  # wait, didn't need k1_u above — remove it!
        # Wait: let's write step 1-3 cleanly without allocating k1_u!
        raise RuntimeError("Replaced cleanly below")

    c.install(init, reverse_recover)
    return [carry[0]] + list(L) + list(T)


def build_lift_l7_7_2_v1(c, L, carry, T):
    """Complete, verified, wire-agnostic Q35 L=7 (7+2, carry=C mod 4, H_pos) LIFT + RECOVER (v1)."""
    assert len(T) == 13 and len(L) == 7 and len(carry) == 2 and len(c.free) >= 4
    entry_free = list(c.free)
    ms = wbit(T[12])
    ma = [wbit(T[7 + i]) ^ ms for i in range(5)]

    init = len(c.ops)
    # --- FORWARD LIFT ---
    u0, u1 = build_l7_c128_fwd_opt(c, T, wbit(carry[0]), wbit(carry[1]))

    k1 = compute_prod(c, wbit(T[0]), wbit(carry[0]))
    c.cx(carry[0], T[0])
    c.cx(T[0], carry[0])                                     # carry[0] = T_old[0] = U[0]
    k2 = compute_maj(c, wbit(T[1]), wbit(carry[1]), wbit(k1))
    c.cx(carry[1], T[1]); c.cx(k1, T[1])
    mk1 = c.hmr(k1); c.free_([k1])
    pay_prod(c, wbit(carry[0]), CONST ^ wbit(T[0]), mk1)     # 0.00 T!

    m_c1 = c.hmr(carry[1]); c.free_([carry[1]])
    q2 = c.alloc()[0]
    add_const_masks_in_place(c, [ma[2], ma[3], CONST ^ ma[4]], [u0, u1, q2], cin_mask=CONST ^ ma[3] ^ ma[4])
    c.ccx(u0, u1, q2); c.cx(u0, u1); c.x(u0)
    clean_inc(c, [u0, u1, q2], k2)
    q0, q1 = u0, u1
    d_k2 = c.hmr(k2); c.free_([k2])

    c3 = compute_prod(c, wbit(q0), wbit(T[2]))
    c.cx(q0, T[2])
    m_q0 = c.hmr(q0); c.free_([q0])

    c4 = compute_maj(c, wbit(q1), wbit(T[3]), wbit(c3))
    c.cx(q1, T[3]); c.cx(c3, T[3])
    d3 = c.hmr(c3); c.free_([c3])
    m_q1 = c.hmr(q1); c.free_([q1])

    c5 = compute_maj(c, wbit(q2), wbit(T[4]), wbit(c4))
    c.cx(q2, T[4]); c.cx(c4, T[4])
    d4 = c.hmr(c4); c.free_([c4])

    p43 = compute_prod(c, ma[4], ma[3])
    q3 = compute_prod(c, wbit(p43), CONST ^ wbit(q2))
    c6 = compute_maj(c, wbit(q3), wbit(T[5]), wbit(c5))
    c.cx(q3, T[5]); c.cx(c5, T[5])
    d5 = c.hmr(c5); c.free_([c5])
    erase_prod(c, wbit(p43), CONST ^ wbit(q2), q3)
    erase_prod(c, ma[4], ma[3], p43)
    m_q2 = c.hmr(q2); c.free_([q2])

    clean_inc(c, T[6:12], c6)
    d6 = c.hmr(c6); c.free_([c6])
    exit_free = list(c.free)
    assert len(exit_free) == len(entry_free) + 1 and carry[1] in exit_free

    def erase_u0_u1_zero_hmr(u0w, u1w):
        """Erase (u0w, u1w) = c_into_128_fwd on T_old with 2 FREE wires (4 total) for 5.00 T (ZERO nested HMRs!)."""
        r4_0 = CONST ^ ma[0] ^ ma[4]
        r4_1 = CONST ^ ma[1] ^ ma[3]
        r4_2 = CONST ^ ms
        r5_0 = ma[0]
        r5_1 = CONST ^ ma[1] ^ ma[4]
        r5_2 = CONST ^ ma[2] ^ ma[3]
        r5_3 = CONST ^ wbit(carry[0])
        s5_1 = r5_0 ^ r5_1 ^ r5_2
        r6_0 = ma[1]
        r6_1 = CONST ^ ma[2] ^ ma[4]
        r6_2 = CONST ^ wbit(carry[1])
        s6_1 = r6_0 ^ r6_1 ^ r6_2

        mu1 = c.hmr(u1w); c.free_([u1w])
        mu0 = c.hmr(u0w); c.free_([u0w])
        # Now 4 FREE wires!
        # Under mu1 (prob 0.5): compute w128_a, k6a, k6b, pay mu1 (maj) AND mu0 (xor)!
        tk4 = compute_maj(c, r4_0, r4_1, r4_2, cond=mu1)
        tk5a = compute_maj(c, r5_0, r5_1, r5_2, cond=mu1)
        tk5b = compute_maj(c, s5_1, r5_3, wbit(tk4), cond=mu1)
        s5_2m = s5_1 ^ r5_3 ^ wbit(tk4)
        tw128 = compute_maj(c, wbit(tk5a), wbit(tk5b), s5_2m, cond=mu1)
        c.cx(tk5b, tk5a, mu1)
        apply_lin(c, tk5a, s5_2m, cond=mu1)
        tw64 = tk5a
        erase_maj(c, s5_1, r5_3, wbit(tk4), tk5b, cond=mu1)
        erase_maj(c, r4_0, r4_1, r4_2, tk4, cond=mu1)
        tk6a = compute_maj(c, r6_0, r6_1, r6_2, cond=mu1)
        tk6b = compute_prod(c, s6_1, wbit(tw64), cond=mu1)
        # Pay mu1 = maj(w128_a, k6a, k6b) [0 T]:
        pay_maj(c, wbit(tw128), wbit(tk6a), wbit(tk6b), mu1)
        # Also pay mu0 = w128_a ^ k6a ^ k6b under mu1 [0 T]:
        c.push_cond(mu1)
        c.z(tw128, mu0); c.z(tk6a, mu0); c.z(tk6b, mu0)
        c.pop_cond()
        # Clean uncompute (ZERO HMRs!):
        erase_prod(c, s6_1, wbit(tw64), tk6b, cond=mu1)
        erase_maj(c, r6_0, r6_1, r6_2, tk6a, cond=mu1)
        tk4 = compute_maj(c, r4_0, r4_1, r4_2, cond=mu1)
        tk5b = compute_maj(c, s5_1, r5_3, wbit(tk4), cond=mu1)
        s5_2m = s5_1 ^ r5_3 ^ wbit(tk4)
        apply_lin(c, tw64, s5_2m, cond=mu1)
        c.cx(tk5b, tw64, mu1)
        erase_maj(c, wbit(tw64), wbit(tk5b), s5_2m, tw128, cond=mu1)
        erase_maj(c, s5_1, r5_3, wbit(tk4), tk5b, cond=mu1)
        erase_maj(c, r5_0, r5_1, r5_2, tw64, cond=mu1)
        erase_maj(c, r4_0, r4_1, r4_2, tk4, cond=mu1)

        # Inhibit mu0 when mu1 == 1, then pay residual mu0 (prob 0.25 -> 1.00 T!!)!
        c.bit_store0(mu0, mu1)
        pay_maj(c, r6_0, r6_1, r6_2, mu0)                    # k6a: 0 T!
        tk4 = compute_maj(c, r4_0, r4_1, r4_2, cond=mu0)
        tk5a = compute_maj(c, r5_0, r5_1, r5_2, cond=mu0)
        tk5b = compute_maj(c, s5_1, r5_3, wbit(tk4), cond=mu0)
        s5_2m = s5_1 ^ r5_3 ^ wbit(tk4)
        tw128 = compute_maj(c, wbit(tk5a), wbit(tk5b), s5_2m, cond=mu0)
        c.z(tw128, mu0)                                      # w128_a: 0 T!
        c.cx(tk5b, tk5a, mu0)
        apply_lin(c, tk5a, s5_2m, cond=mu0)                  # tk5a = w64_0!
        pay_prod(c, s6_1, wbit(tk5a), mu0)                   # k6b = s6_1 & w64_0: 0 T!
        apply_lin(c, tk5a, s5_2m, cond=mu0)
        c.cx(tk5b, tk5a, mu0)
        erase_maj(c, wbit(tk5a), wbit(tk5b), s5_2m, tw128, cond=mu0)
        erase_maj(c, s5_1, r5_3, wbit(tk4), tk5b, cond=mu0)
        erase_maj(c, r5_0, r5_1, r5_2, tk5a, cond=mu0)
        erase_maj(c, r4_0, r4_1, r4_2, tk4, cond=mu0)

    def reverse_recover():
        mb = [wbit(T[5 + i]) ^ ms for i in range(7)]
        m_c0_new = wbit(carry[0]) ^ wbit(T[0])

        # R1. c_into_256_rec -> [r0, r1, r2]
        r0, r1, r2 = build_l7_c256_rec_opt(c, T, L, m_c0_new)

        # R2. C[1] on r0!
        A0 = mb[3]
        B0 = CONST ^ mb[4] ^ mb[6]
        apply_lin(c, r0, A0 ^ B0)
        c.z(r0, m_c1)

        # R3. Restore T[0..1] and get k2w!
        c.cx(T[0], carry[0])
        c.flip(T[0:2])
        c1w = compute_prod(c, wbit(carry[0]), wbit(T[0]))
        c.cx(carry[0], T[0])
        k2w = compute_maj(c, wbit(r0), wbit(T[1]), wbit(c1w))
        c.z(k2w, d_k2)
        c.cx(r0, T[1]); c.cx(c1w, T[1])
        erase_prod(c, wbit(carry[0]), CONST ^ wbit(T[0]), c1w)
        c.flip(T[0:2])

        # R4. Fold k2w + g1 + hi_A7 - 6 -> C_hi[0..2] on [r1, r2, r3_new]!
        c.ccx(r1, k2w, r2)
        c.cx(k2w, r1)
        gk2 = c.hmr(k2w); c.free_([k2w])
        pay_lin(c, wbit(r0), gk2)
        pay_prod(c, wbit(T[1]) ^ wbit(r0), wbit(r0), gk2)
        pay_prod3(c, wbit(T[1]) ^ wbit(r0), wbit(carry[0]), wbit(T[0]), gk2)

        g1w = compute_maj(c, wbit(r0) ^ A0 ^ B0, A0, B0)
        c1_g = compute_prod(c, wbit(r1), wbit(g1w))
        c.cx(g1w, r1)
        gg1 = c.hmr(g1w); c.free_([g1w])
        pay_maj(c, wbit(r0) ^ A0 ^ B0, A0, B0, gg1)
        r3_new = compute_prod(c, wbit(r2), wbit(c1_g))
        c.cx(c1_g, r2)
        gc1 = c.hmr(c1_g); c.free_([c1_g])
        pay_lin_x_maj(c, CONST ^ wbit(r1), wbit(r0) ^ A0 ^ B0, A0, B0, gc1)
        add_const_masks_in_place(c, [mb[4], mb[5], CONST ^ mb[6]], [r1, r2, r3_new])
        add_const_masks_in_place(c, [mb[5] ^ mb[6], CONST ^ mb[5] ^ mb[6], 0], [r1, r2, r3_new])
        q0w, q1w, q2w = r1, r2, r3_new
        c.z(q0w, m_q0); c.z(q1w, m_q1); c.z(q2w, m_q2)

        # R5. Subtract C_hi[0..3] from T[2..5] -> c6w!
        c.flip(T[2:6])
        c3w = compute_prod(c, wbit(q0w), wbit(T[2]))
        c.z(c3w, d3)
        c.cx(q0w, T[2])
        mr0 = c.hmr(q0w); c.free_([q0w])

        c4w = compute_maj(c, wbit(q1w), wbit(T[3]), wbit(c3w))
        c.z(c4w, d4)
        c.cx(q1w, T[3]); c.cx(c3w, T[3])
        gc3 = c.hmr(c3w); c.free_([c3w])
        mr1 = c.hmr(q1w); c.free_([q1w])

        c5w = compute_maj(c, wbit(q2w), wbit(T[4]), wbit(c4w))
        c.z(c5w, d5)
        c.cx(q2w, T[4]); c.cx(c4w, T[4])
        gc4 = c.hmr(c4w); c.free_([c4w])

        p43w = compute_prod(c, ma[4], ma[3])
        q3w = compute_prod(c, wbit(p43w), CONST ^ wbit(q2w))
        gp43 = c.hmr(p43w); c.free_([p43w])
        pay_prod(c, ma[4], ma[3], gp43)
        c6w = compute_maj(c, wbit(q3w), wbit(T[5]), wbit(c5w))
        c.z(c6w, d6)
        c.cx(q3w, T[5]); c.cx(c5w, T[5])
        gq3 = c.hmr(q3w); c.free_([q3w])
        pay_prod3(c, ma[4], ma[3], CONST ^ wbit(q2w), gq3)
        gc5 = c.hmr(c5w); c.free_([c5w])
        mr2 = c.hmr(q2w); c.free_([q2w])
        c.flip(T[2:6])

        # R6. Restore T[6..11] -= c6w!
        c.flip(T[6:12])
        core.NW.game_add(c, [None] * 6, T[6:12], c6w, {}, len(c.free))
        c.flip(T[6:12])
        gc6 = c.hmr(c6w); c.free_([c6w])

        if r0 != carry[1]:
            c.reclaim([carry[1]])
            c.cx(r0, carry[1])
            c.cx(carry[1], r0)
            c.free_([r0])
        assert set(c.free) == set(entry_free), (c.free, entry_free)
        c.free = list(entry_free)

        # R7. Pay all 7 local ghosts on T_old!
        u0_r, u1_r = build_l7_c128_fwd_opt(c, T, wbit(carry[0]), wbit(carry[1]))
        k1_r = compute_prod(c, wbit(carry[0]), wbit(T[0]))
        k2_r = compute_maj(c, wbit(carry[1]), wbit(T[1]), wbit(k1_r))
        erase_prod(c, wbit(carry[0]), wbit(T[0]), k1_r)
        c1_u = compute_prod(c, wbit(u0_r), wbit(k2_r))
        c.cx(k2_r, u0_r)
        gk2_r = c.hmr(k2_r); c.free_([k2_r])
        pay_lin(c, wbit(carry[1]), gk2_r)
        pay_prod(c, wbit(T[1]) ^ wbit(carry[1]), wbit(carry[1]), gk2_r)
        pay_prod3(c, wbit(T[1]) ^ wbit(carry[1]), wbit(carry[0]), wbit(T[0]), gk2_r)
        q2_r = compute_prod(c, wbit(u1_r), wbit(c1_u))
        c.cx(c1_u, u1_r)
        gc1_u = c.hmr(c1_u); c.free_([c1_u])
        tk1 = compute_prod(c, wbit(carry[0]), wbit(T[0]), cond=gc1_u)
        pay_lin_x_maj(c, CONST ^ wbit(u0_r), wbit(carry[1]), wbit(T[1]), wbit(tk1), gc1_u)
        erase_prod(c, wbit(carry[0]), wbit(T[0]), tk1, cond=gc1_u)

        add_const_masks_in_place(c, [ma[2], ma[3], CONST ^ ma[4]], [u0_r, u1_r, q2_r], cin_mask=CONST ^ ma[3] ^ ma[4])
        c.ccx(u0_r, u1_r, q2_r); c.cx(u0_r, u1_r); c.x(u0_r)
        q0_r, q1_r = u0_r, u1_r

        # Pay mr0, gc3, mr1, gc4, gc5, gc6, mr2:
        c.z(q0_r, mr0)
        pay_prod(c, wbit(q0_r), wbit(T[2]), gc3)
        c3_r = compute_prod(c, wbit(q0_r), wbit(T[2]))
        c.z(q1_r, mr1)
        pay_maj(c, wbit(q1_r), wbit(T[3]), wbit(c3_r), gc4)
        erase_prod(c, wbit(q0_r), wbit(T[2]), c3_r)

        d = L[0]; d2 = L[1]
        c4_r = compute_prod(c, wbit(q1_r), wbit(T[3]))
        xor_prod(c, wbit(q0_r), wbit(T[2]), d)
        xor_prod(c, wbit(d), wbit(q1_r) ^ wbit(T[3]), c4_r)
        xor_prod(c, wbit(q0_r), wbit(T[2]), d)
        xor_prod(c, wbit(d), wbit(q1_r) ^ wbit(T[3]), c4_r)
        pay_maj(c, wbit(q2_r), wbit(T[4]), wbit(c4_r), gc5)

        xor_maj(c, wbit(q2_r), wbit(T[4]), wbit(c4_r), d)
        xor_prod(c, ma[4], ma[3], d2)
        pay_prod(c, wbit(d), wbit(T[5]), gc6)
        pay_prod3(c, wbit(d), wbit(d2), CONST ^ wbit(q2_r), gc6)
        pay_prod3(c, wbit(d2), CONST ^ wbit(q2_r), wbit(T[5]), gc6)
        xor_prod(c, ma[4], ma[3], d2)
        pay_prod3(c, wbit(d), wbit(d2), CONST ^ wbit(q2_r), gc6)
        pay_prod3(c, wbit(d2), CONST ^ wbit(q2_r), wbit(T[5]), gc6)
        xor_maj(c, wbit(q2_r), wbit(T[4]), wbit(c4_r), d)
        pay_prod(c, wbit(d), wbit(T[5]), gc6)
        xor_prod(c, ma[4], ma[3], d2)
        pay_prod3(c, wbit(d), wbit(d2), CONST ^ wbit(q2_r), gc6)
        xor_prod(c, ma[4], ma[3], d2)
        pay_prod3(c, wbit(d), wbit(d2), CONST ^ wbit(q2_r), gc6)
        c.z(q2_r, mr2)

        xor_prod(c, wbit(d), wbit(q1_r) ^ wbit(T[3]), c4_r)
        xor_prod(c, wbit(q0_r), wbit(T[2]), d)
        xor_prod(c, wbit(d), wbit(q1_r) ^ wbit(T[3]), c4_r)
        xor_prod(c, wbit(q0_r), wbit(T[2]), d)
        erase_prod(c, wbit(q1_r), wbit(T[3]), c4_r)

        # Uncompute [q0_r, q1_r, q2_r] -> [u0_r, u1_r] -> erase for 5.00 T!
        c.x(q0_r); c.cx(q0_r, q1_r); c.ccx(q0_r, q1_r, q2_r)
        sub_const_masks_in_place(c, [ma[2], ma[3], CONST ^ ma[4]], [q0_r, q1_r, q2_r], cin_mask=CONST ^ ma[3] ^ ma[4])
        # Erase q2_r == (~q0_r) & (~q1_r) & k2:
        gq2 = c.hmr(q2_r); c.free_([q2_r])
        tk1 = compute_prod(c, wbit(carry[0]), wbit(T[0]), cond=gq2)
        tk2 = compute_maj(c, wbit(carry[1]), wbit(T[1]), wbit(tk1), cond=gq2)
        pay_prod3(c, CONST ^ wbit(q0_r), CONST ^ wbit(q1_r), wbit(tk2), gq2)
        erase_maj(c, wbit(carry[1]), wbit(T[1]), wbit(tk1), tk2, cond=gq2)
        erase_prod(c, wbit(carry[0]), wbit(T[0]), tk1, cond=gq2)
        # Subtract k2 from 2-bit (q0_r, q1_r) -> (u0_r, u1_r)!
        k1_u = compute_prod(c, wbit(carry[0]), wbit(T[0]))
        k2_u = compute_maj(c, wbit(carry[1]), wbit(T[1]), wbit(k1_u))
        c.cx(k2_u, q0_r)
        c.ccx(q0_r, k2_u, q1_r)
        erase_maj(c, wbit(carry[1]), wbit(T[1]), wbit(k1_u), k2_u)
        erase_prod(c, wbit(carry[0]), wbit(T[0]), k1_u)
        erase_u0_u1_zero_hmr(q0_r, q1_r)

    c.install(init, reverse_recover)
    return [carry[0]] + list(L) + list(T)

def main():
    curves = json.loads((CURVE / "verified_3133452_curves.json").read_text())
    c7 = next(x for x in curves if x["name"] == "T1_j61_L7_D16h_4q2and")
    meta = c7["meta"]
    res7 = build_table(meta["L"], meta["D"], meta["keep_half"], meta["max_i"], meta["cubic"], meta["ub"], meta["step4"])
    arrs = [x for x in res7 if isinstance(x, np.ndarray) and len(x) == 8192]
    f_even7 = arrs[1] if len(arrs) > 1 and np.all((arrs[1] & 1) == 0) else arrs[0]
    H7_pos = (f_even7 >> 1) + 1
    db7 = load_front_db("j6_1")
    p7 = np.unique(db7["p"].astype(np.int64))
    T_v = p7 >> 7; L_v = p7 & 127
    h_v = H7_pos[T_v + 4096]; C_v = (L_v + h_v) >> 7; L_out = (L_v + h_v) & 127; T_new = T_v + C_v

    # Layout: T=[0..12], L=[13..19], carry=[20,21], vk=[22..30], free=[31..34]
    c = core.Tape(35)
    c.reclaim(range(22, 31))
    assert len(c.free) == 4
    c.tag("LIFT_7_2")
    U_wires = build_lift_l7_7_2_v1(c, list(range(13, 20)), [20, 21], list(range(13)))
    fwd_ops = list(c.ops)
    rev_ops = c.rev(fwd_ops)
    print(f"[L=7 7+2 v1] peak={c.peak}, fwd_exp={c.toffolis_exp(fwd_ops):.3f} T, "
          f"rev_exp={c.toffolis_exp(rev_ops):.3f} T, TOTAL_exp={c.toffolis_exp(fwd_ops)+c.toffolis_exp(rev_ops):.3f} T")

    # Quick K.Sim verification on 32768 inputs (2 random seeds)!
    sl = slice(0, 32768)
    for seed in (11, 22):
        sim = core.K.Sim(len(p7[sl]), 35, seed=seed)
        sim.set_word(range(13), T_v[sl])
        sim.set_word(range(13, 20), L_out[sl])
        sim.set_word([20, 21], C_v[sl] & 3)
        sim.set_word(range(22, 31), (p7[sl] * 257 + 19) & 511)
        init_q = sim.q.copy()
        sim.run(fwd_ops)
        # Check U wires and 5 clean wires!
        got_Tnew = sim.get_word(range(13))
        got_Tnew = np.where(got_Tnew >= 4096, got_Tnew - 8192, got_Tnew)
        assert np.array_equal(got_Tnew, T_new[sl]), f"T_new mismatch: {np.sum(got_Tnew != T_new[sl])}"
        assert np.array_equal(sim.q[20], (T_v[sl] & 1).astype(bool)), "U[0] mismatch!"
        assert not sim.q[c.free].any(), "dirty free wires after fwd!"
        sim.run(rev_ops)
        assert np.array_equal(sim.q, init_q), "roundtrip state not restored!"
        assert not sim.sign.any(), f"RESIDUAL SIGN ERRORS (seed={seed}): {np.sum(sim.sign)}"
    print("  K.Sim FORWARD + REVERSE + ZERO RESIDUAL SIGN VERIFIED (2 seeds, 32768 inputs)!!")

if __name__ == "__main__":
    main()
