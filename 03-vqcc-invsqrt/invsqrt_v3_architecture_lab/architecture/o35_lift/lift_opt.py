# SPDX-License-Identifier: Apache-2.0
"""Production Q35 zero-LUT LIFT + RECOVER module for Google VQCC InvSqrt.

Exports wire-agnostic Tape builders (peak <= 35, zero LUTs, all HMR signs paid):
  1. build_lift_7_3(c, L, carry, T, profile=None)  [80.0625 T: 21.0000 fwd + 59.0625 rev]
       Curve: j61_L7_h5_4q2and_Hge0_cap60 (L=7, B=13, H in [0, 4064], C in [0, 32], 0 sign flips)
       Entry (32 live + 3 clean = 35): T[0..12]=T_old, L[0..6]=L_out, carry[0..2]=C[0..2]
       Exit  (30 live + 5 clean = 35): carry[0]=U[0]=T_old[0], carry[1..2] freed, T[0..12]=T_new
       Returns U = [carry[0]] + list(L) + list(T) (21 bits).

  2. build_lift_7_2(c, L, carry, T, profile=None)  [88.3750 T: 23.5000 fwd + 64.8750 rev]
       Curve: j61_L7_h5_4q2and_Hge0_cap60 (L=7, B=13, H in [0, 4064], C in [0, 32], 0 sign flips)
       Entry (31 live + 4 clean = 35): T[0..12]=T_old, L[0..6]=L_out, carry[0..1]=C[0..1]
       Exit  (30 live + 5 clean = 35): carry[0]=U[0]=T_old[0], carry[1] freed, T[0..12]=T_new
       Returns U = [carry[0]] + list(L) + list(T) (21 bits).

  3. build_lift_6_2(c, L, carry, T, profile=None)  [153.15625 T: 34.5000 fwd + 118.65625 rev]
       Curves: UNIVERSAL — exact on BOTH council58/p0.npy (799,753 legal P) AND
               j61_L6_h6_4q2and_Hge0_cap60 (799,352 legal P) (L=6, B=14, H in [0, 4064], q in [0, 64])
       Entry (31 live + 4 clean = 35): T[0..13]=T_old, L[0..5]=L_out, carry[0..1]=q[0..1]
       Exit  (30 live + 5 clean = 35): carry[0]=U[0]=T_old[0], carry[1] freed, T[0..13]=T_new
       Returns U = [carry[0]] + list(L) + list(T) (21 bits).
"""
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ARCH = _HERE.parent
for _p in (_ARCH / "council58" / "engine", _ARCH / "council58" / "engine" / "vendor", _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import core
from tape_primitives import (
    CONST, wbit, apply_lin, pay_lin,
    compute_prod, xor_prod, erase_prod, pay_prod,
    compute_maj, xor_maj, erase_maj, pay_maj,
    pay_prod3, pay_lin_x_maj, clean_inc,
)


# =============================================================================
# SHARED LOW-LEVEL CONDITIONABLE PRIMITIVES
# =============================================================================
def _ccx(c, a, b, t, cond=None):
    if cond is None:
        c.ccx(a, b, t)
    else:
        c.push_cond(cond)
        c.ccx(a, b, t)
        c.pop_cond()


def _xor_prod_c(c, mA, mB, target, cond=None):
    if cond is None:
        xor_prod(c, mA, mB, target)
    else:
        c.push_cond(cond)
        xor_prod(c, mA, mB, target)
        c.pop_cond()


def _cuccaro_maj(c, cin, b, a, cond=None):
    """In-place Cuccaro MAJ(cin, b, a): b ^= a, cin ^= a, a ^= (b & cin) -> a holds maj(cin, b, a)."""
    c.cx(a, b, cond)
    c.cx(a, cin, cond)
    _ccx(c, b, cin, a, cond)


def _cuccaro_unmaj(c, cin, b, a, cond=None):
    """Exact inverse of _cuccaro_maj (restores cin, b, a cleanly without modifying b!)."""
    _ccx(c, b, cin, a, cond)
    c.cx(a, cin, cond)
    c.cx(a, b, cond)


def pay_carry2(c, a_prev, b_prev, a_cur, b_cur, c_prev, cond):
    """Pay (-1)^(cond * c_{cur+1}) given c_{prev} = c_{cur-1} via 1 cubic CCZ (0 ancillas):
       c_{cur+1} = maj(a_cur, b_cur, c_prev) ^ ((a_prev ^ c_prev) & (b_prev ^ c_prev) & (a_cur ^ b_cur)).
    """
    pay_maj(c, a_cur, b_cur, c_prev, cond)
    pay_prod3(c, a_prev ^ c_prev, b_prev ^ c_prev, a_cur ^ b_cur, cond)


# =============================================================================
# UNIVERSAL BOTH-SIDES DEGREE-3 A4 FORMULAS (0 ERRORS ON L=7 AND L=6!)
#   L=7: T_sub = T[0..12] (A4 = M>>8 = T[8..11]^T[12]), (r0, q0) = (C[1], C[2]) -> (C[3], C[4], C[5])
#   L=6: T_sub = T[1..13] (A4 = M>>9 = T[9..12]^T[13]), (r0, q0) = (q[2], q[3]) -> (q[4], q[5], q[6])
# =============================================================================
def compute_a4_q1(c, T_sub, r0, q0, cond=None):
    """Compute q1 = (c2^a3) ^ (a2&(c2^a3)) ^ (a1&a3) ^ (a0&(c2^a2)&~c1) [4.00 T * Pr(cond), peak 2 wires]."""
    ms = wbit(T_sub[12])
    a0, a1, a2, a3 = [wbit(T_sub[8 + i]) ^ ms for i in range(4)]
    mc1, mc2 = wbit(r0), wbit(q0)
    q1 = compute_prod(c, a2, mc2 ^ a3, cond=cond)
    apply_lin(c, q1, mc2 ^ a3, cond=cond)
    _xor_prod_c(c, a1, a3, q1, cond=cond)
    t = compute_prod(c, a0, CONST ^ mc1, cond=cond)
    _xor_prod_c(c, wbit(t), mc2 ^ a2, q1, cond=cond)
    erase_prod(c, a0, CONST ^ mc1, t, cond=cond)
    return q1


def pay_a4_q1(c, T_sub, r0, q0, cond):
    """Pay (-1)^(cond * q1) for 0.50 T * Pr(parent) (1 CCZ, 0 ancillas)."""
    ms = wbit(T_sub[12])
    a0, a1, a2, a3 = [wbit(T_sub[8 + i]) ^ ms for i in range(4)]
    mc1, mc2 = wbit(r0), wbit(q0)
    pay_lin(c, mc2 ^ a3, cond)
    pay_prod(c, a2, mc2 ^ a3, cond)
    pay_prod(c, a1, a3, cond)
    pay_prod3(c, a0, mc2 ^ a2, CONST ^ mc1, cond)


def compute_a4_q2(c, T_sub, r0, q0):
    """Compute q2 = g1 ^ (a2&(a3^g1)) ^ (a0&(c2^a2)&(1^c1^a1^a3)) [4.00 T, peak 2 wires]."""
    ms = wbit(T_sub[12])
    a0, a1, a2, a3 = [wbit(T_sub[8 + i]) ^ ms for i in range(4)]
    mc1, mc2 = wbit(r0), wbit(q0)
    g1 = compute_prod(c, a1, mc2 ^ a3)
    q2 = compute_prod(c, a2, a3 ^ wbit(g1))
    c.cx(g1, q2)
    erase_prod(c, a1, mc2 ^ a3, g1)
    P = compute_prod(c, a0, mc2 ^ a2)
    xor_prod(c, wbit(P), CONST ^ mc1 ^ a1 ^ a3, q2)
    erase_prod(c, a0, mc2 ^ a2, P)
    return q2


def pay_a4_q2(c, T_sub, r0, q0, cond):
    """Pay (-1)^(cond * q2) for 1.00 T * Pr(parent) (2 CCZs, 0 ancillas)."""
    ms = wbit(T_sub[12])
    a0, a1, a2, a3 = [wbit(T_sub[8 + i]) ^ ms for i in range(4)]
    mc1, mc2 = wbit(r0), wbit(q0)
    pay_prod(c, a2, a3, cond)
    pay_prod3(c, CONST ^ a2, a1, mc2 ^ a3, cond)
    pay_prod3(c, a0, mc2 ^ a2, CONST ^ mc1 ^ a1 ^ a3, cond)


def compute_a4_q1_q2_joint(c, T_sub, r0, q0, cond=None, pay_q3_T5=None):
    """Compute BOTH (q1, q2) onto 2 clean wires using peak 3 clean wires [7.00 T * Pr(cond)].
    Shares P = a0 & (c2 ^ a2) between q1, q2, AND optional pay_q3_T5 = (T[5], guard_bit).
    """
    ms = wbit(T_sub[12])
    a0, a1, a2, a3 = [wbit(T_sub[8 + i]) ^ ms for i in range(4)]
    mc1, mc2 = wbit(r0), wbit(q0)
    P = compute_prod(c, a0, mc2 ^ a2, cond=cond)
    if pay_q3_T5 is not None:
        t5_w, g_q3 = pay_q3_T5
        pay_prod3(c, wbit(P), CONST ^ mc1 ^ a1 ^ a3, wbit(t5_w), g_q3)
    q1 = compute_prod(c, wbit(P), CONST ^ mc1, cond=cond)
    apply_lin(c, q1, mc2 ^ a3, cond=cond)
    _xor_prod_c(c, a2, mc2 ^ a3, q1, cond=cond)
    _xor_prod_c(c, a1, a3, q1, cond=cond)
    q2 = compute_prod(c, wbit(P), CONST ^ mc1 ^ a1 ^ a3, cond=cond)
    erase_prod(c, a0, mc2 ^ a2, P, cond=cond)
    g1 = compute_prod(c, a1, mc2 ^ a3, cond=cond)
    _xor_prod_c(c, a2, a3 ^ wbit(g1), q2, cond=cond)
    c.cx(g1, q2, cond)
    erase_prod(c, a1, mc2 ^ a3, g1, cond=cond)
    return q1, q2


# =============================================================================
# L=7 BUILDING BLOCKS (j61_L7_h5_4q2and_Hge0_cap60)
# =============================================================================
def _build_l7_c128_fwd(c, T, m_c0, m_c1, cond=None):
    """Compute c_into_128_fwd in {0..3} onto (u0, u1) [8.5000 T uncond, peak 4 clean wires]."""
    ms = wbit(T[12])
    ma = [wbit(T[7 + i]) ^ ms for i in range(5)]

    r4_0, r4_1, r4_2 = CONST ^ ma[0] ^ ma[4], CONST ^ ma[1] ^ ma[3], CONST ^ ms
    k4 = compute_maj(c, r4_0, r4_1, r4_2, cond=cond)

    r5_0, r5_1, r5_2, r5_3 = ma[0], CONST ^ ma[1] ^ ma[4], CONST ^ ma[2] ^ ma[3], CONST ^ m_c0
    s5_1 = r5_0 ^ r5_1 ^ r5_2
    k5a = compute_maj(c, r5_0, r5_1, r5_2, cond=cond)
    k5b = compute_maj(c, s5_1, r5_3, wbit(k4), cond=cond)
    s5_2_m = s5_1 ^ r5_3 ^ wbit(k4)
    w128_a = compute_maj(c, wbit(k5a), wbit(k5b), s5_2_m, cond=cond)
    c.cx(k5b, k5a, cond)
    apply_lin(c, k5a, s5_2_m, cond=cond)
    w64_0 = k5a
    erase_maj(c, s5_1, r5_3, wbit(k4), k5b, cond=cond)
    erase_maj(c, r4_0, r4_1, r4_2, k4, cond=cond)

    r6_0, r6_1, r6_2 = ma[1], CONST ^ ma[2] ^ ma[4], CONST ^ m_c1
    s6_1 = r6_0 ^ r6_1 ^ r6_2
    k6b = compute_prod(c, s6_1, wbit(w64_0), cond=cond)
    u1 = compute_prod(c, wbit(w128_a), wbit(k6b), cond=cond)
    c.cx(k6b, w128_a, cond)
    erase_prod(c, s6_1, wbit(w64_0), k6b, cond=cond)

    mw64 = c.hmr(w64_0); c.free_([w64_0])
    if cond is not None:
        c.push_cond(cond)
    pay_maj(c, r5_0, r5_1, r5_2, mw64)
    pay_lin(c, s5_1 ^ r5_3, mw64)
    pay_prod(c, s5_1, r5_3, mw64)
    pay_lin_x_maj(c, CONST ^ s5_1 ^ r5_3, r4_0, r4_1, r4_2, mw64)
    if cond is not None:
        c.pop_cond()

    k6a = compute_maj(c, r6_0, r6_1, r6_2, cond=cond)
    _ccx(c, w128_a, k6a, u1, cond=cond)
    c.cx(k6a, w128_a, cond)
    erase_maj(c, r6_0, r6_1, r6_2, k6a, cond=cond)
    return w128_a, u1


def _pay_l7_u0_only(c, T, m_c0, m_c1, cond):
    """Pay (-1)^(cond * u0) on T_old using 4 clean wires, ZERO HMRs [4 * Pr(cond) = 2.0000 T at prob=0.5]."""
    ms = wbit(T[12])
    ma = [wbit(T[7 + i]) ^ ms for i in range(5)]
    r4_0, r4_1, r4_2 = CONST ^ ma[0] ^ ma[4], CONST ^ ma[1] ^ ma[3], CONST ^ ms
    r5_0, r5_1, r5_2, r5_3 = ma[0], CONST ^ ma[1] ^ ma[4], CONST ^ ma[2] ^ ma[3], CONST ^ m_c0
    s5_1 = r5_0 ^ r5_1 ^ r5_2
    r6_0, r6_1, r6_2 = ma[1], CONST ^ ma[2] ^ ma[4], CONST ^ m_c1
    s6_1 = r6_0 ^ r6_1 ^ r6_2

    pay_maj(c, r6_0, r6_1, r6_2, cond)
    tk4 = compute_maj(c, r4_0, r4_1, r4_2, cond=cond)
    tk5a = compute_maj(c, r5_0, r5_1, r5_2, cond=cond)
    tk5b = compute_maj(c, s5_1, r5_3, wbit(tk4), cond=cond)
    s5_2m = s5_1 ^ r5_3 ^ wbit(tk4)
    tw128 = compute_maj(c, wbit(tk5a), wbit(tk5b), s5_2m, cond=cond)
    c.z(tw128, cond)
    c.cx(tk5b, tk5a, cond)
    apply_lin(c, tk5a, s5_2m, cond=cond)
    pay_prod(c, s6_1, wbit(tk5a), cond)
    apply_lin(c, tk5a, s5_2m, cond=cond)
    c.cx(tk5b, tk5a, cond)
    erase_maj(c, wbit(tk5a), wbit(tk5b), s5_2m, tw128, cond=cond)
    erase_maj(c, s5_1, r5_3, wbit(tk4), tk5b, cond=cond)
    erase_maj(c, r5_0, r5_1, r5_2, tk5a, cond=cond)
    erase_maj(c, r4_0, r4_1, r4_2, tk4, cond=cond)


def _build_l7_c256_rec_v4(c, T, L, m_c0):
    """5-clean-wire L=7 Reverse R1 (A7_new, lbits=2, +32*s, rem256=144) [18.2500 T!!].
    Uses BIT_STORE0(mk5d, mk6c) (-0.25 T), BIT_STORE0(mk7b, mk7c) (-0.25 T),
    BIT_STORE0(mk6b, mw128), and unconditional HMR of t5a inside mw128 (-0.50 T).
    Returns (r0_a, r1_a, r7) leaving 3 FREE wires!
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

    # Col 4 & 5 [6.000 T]
    k4 = compute_maj(c, r4[0], r4[1], r4[2])
    k5a = compute_maj(c, r5[0], r5[1], r5[2])
    k5b = compute_maj(c, r5[3], r5[4], r5[5])
    k5c = compute_maj(c, s5_1, s5_2, r5[6])
    k5d = compute_prod(c, s5_3, wbit(k4))
    erase_maj(c, r4[0], r4[1], r4[2], k4)

    v5_1 = compute_maj(c, wbit(k5a), wbit(k5b), wbit(k5c))
    c.cx(k5b, k5a); c.cx(k5c, k5a)
    w64_a = k5a
    erase_maj(c, r5[3], r5[4], r5[5], k5b)
    erase_maj(c, s5_1, s5_2, r5[6], k5c)

    # Col 6 [4.250 T: defer mk5d into mk6c via BIT_STORE0 -> -0.25 T!]
    k6b = compute_maj(c, s6_1, r6[3], wbit(w64_a))
    apply_lin(c, w64_a, s6_2)
    s6_3 = w64_a
    k6c = compute_prod(c, wbit(s6_3), wbit(k5d))
    mk5d = c.hmr(k5d); c.free_([k5d])                                         # deferred into mk6c!

    v6_1 = compute_maj(c, wbit(v5_1), wbit(k6b), wbit(k6c))
    c.cx(k6b, v5_1); c.cx(k6c, v5_1)
    w128_a = v5_1

    mk6c = c.hmr(k6c); c.free_([k6c])
    tk4 = compute_maj(c, r4[0], r4[1], r4[2], cond=mk6c)                      # 0.50
    pay_prod3(c, wbit(s6_3), s5_3, wbit(tk4), mk6c)                           # 0.50
    c.push_cond(mk6c)
    pay_prod(c, s5_3, wbit(tk4), mk5d)                                        # 0.00!
    c.pop_cond()
    erase_maj(c, r4[0], r4[1], r4[2], tk4, cond=mk6c)
    c.bit_store0(mk5d, mk6c)                                                  # mk5d prob = 1/4!
    pay_lin_x_maj(c, s5_3, r4[0], r4[1], r4[2], mk5d)                         # 0.25

    ms63 = c.hmr(s6_3); c.free_([s6_3])
    pay_lin(c, s6_2, ms63)
    pay_w64_a(ms63)
    mk6b = c.hmr(k6b); c.free_([k6b])

    # Col 7 [4.750 T: share tk6a between mk7c and mk7b via BIT_STORE0 -> -0.25 T!]
    k6a = compute_maj(c, r6[0], r6[1], r6[2])
    k7b = compute_maj(c, s7_1, r7[3], wbit(k6a))
    apply_lin(c, k6a, s7_1 ^ r7[3])
    s7_2 = k6a
    k7c = compute_prod(c, CONST ^ wbit(s7_2), CONST ^ wbit(w128_a))
    c.x(k7c)
    apply_lin(c, s7_2, s7_1 ^ r7[3])
    erase_maj(c, r6[0], r6[1], r6[2], s7_2)

    r1_a = compute_maj(c, wbit(v6_1), wbit(k7b), wbit(k7c))
    c.cx(k7b, v6_1); c.cx(k7c, v6_1)
    r0_a = v6_1

    mk7c = c.hmr(k7c); c.free_([k7c])
    mk7b = c.hmr(k7b); c.free_([k7b])
    c.z(w128_a, mk7c)
    tk6a = compute_maj(c, r6[0], r6[1], r6[2], cond=mk7c)                     # 0.50
    pay_prod(c, CONST ^ wbit(w128_a), s7_1 ^ r7[3] ^ wbit(tk6a), mk7c)        # 0.00!
    c.push_cond(mk7c)
    pay_maj(c, s7_1, r7[3], wbit(tk6a), mk7b)                                 # 0.00!
    c.pop_cond()
    erase_maj(c, r6[0], r6[1], r6[2], tk6a, cond=mk7c)
    c.bit_store0(mk7b, mk7c)                                                  # mk7b prob = 1/4!
    pay_lin(c, r7[3], mk7b)
    pay_prod(c, s7_1 ^ r7[3], r7[3], mk7b)
    pay_lin_x_maj(c, s7_1 ^ r7[3], r6[0], r6[1], r6[2], mk7b)                 # 0.25

    # Erase w128_a + deferred mk6b [3.250 T!]
    mw128 = c.hmr(w128_a); c.free_([w128_a])
    t5a = compute_maj(c, r5[0], r5[1], r5[2], cond=mw128)
    t5b = compute_maj(c, r5[3], r5[4], r5[5], cond=mw128)
    t5c = compute_maj(c, s5_1, s5_2, r5[6], cond=mw128)
    pay_maj(c, wbit(t5a), wbit(t5b), wbit(t5c), mw128)
    c.cx(t5b, t5a, mw128); c.cx(t5c, t5a, mw128)
    pay_maj(c, s6_1, r6[3], wbit(t5a), mw128)
    c.push_cond(mw128)
    pay_maj(c, s6_1, r6[3], wbit(t5a), mk6b)
    c.pop_cond()
    erase_maj(c, r5[3], r5[4], r5[5], t5b, cond=mw128)
    t4 = compute_maj(c, r4[0], r4[1], r4[2], cond=mw128)
    pay_prod3(c, s6_2 ^ wbit(t5a), s5_3, wbit(t4), mw128)
    erase_maj(c, r4[0], r4[1], r4[2], t4, cond=mw128)
    c.cx(t5c, t5a, mw128)
    erase_maj(c, s5_1, s5_2, r5[6], t5c, cond=mw128)
    mt5a = c.hmr(t5a); c.free_([t5a])
    c.push_cond(mw128)
    pay_maj(c, r5[0], r5[1], r5[2], mt5a)
    pay_maj(c, r5[3], r5[4], r5[5], mt5a)
    c.pop_cond()

    c.bit_store0(mk6b, mw128)
    pay_lin(c, r6[3], mk6b)
    L6 = s6_1 ^ r6[3]
    pay_prod(c, L6, r6[3], mk6b)
    pay_lin_x_w64_a(L6, mk6b)

    return r0_a, r1_a, r7


# =============================================================================
# PUBLIC BUILDER 1: L=7 (7+2, carry=C mod 4) -> 88.3750 T (23.5000 + 64.8750)
# =============================================================================
def build_lift_7_2(c, L, carry, T, profile=None):
    """Wire-agnostic Q35 L=7 (7+2, carry=C mod 4) LIFT + RECOVER for j61_L7_h5_4q2and_Hge0_cap60."""
    assert len(T) == 13 and len(L) == 7 and len(carry) == 2 and len(c.free) >= 4
    entry_free = list(c.free)
    ms = wbit(T[12])
    ma = [wbit(T[7 + i]) ^ ms for i in range(5)]

    def mark(name, start_idx):
        if profile is not None:
            profile.append((name, c.toffolis_exp(c.ops[start_idx:])))

    init = len(c.ops)
    # --- FORWARD LIFT (23.5000 T) ---
    i0 = len(c.ops)
    u0, u1 = _build_l7_c128_fwd(c, T, wbit(carry[0]), wbit(carry[1]))
    mark("FWD_c128", i0)

    i0 = len(c.ops)
    k1 = compute_prod(c, wbit(T[0]), wbit(carry[0]))
    c.cx(carry[0], T[0])
    c.cx(T[0], carry[0])                                     # carry[0] = T_old[0] = U[0]
    k2 = compute_maj(c, wbit(T[1]), wbit(carry[1]), wbit(k1))
    c.cx(carry[1], T[1]); c.cx(k1, T[1])
    mk1 = c.hmr(k1); c.free_([k1])
    pay_prod(c, wbit(carry[0]), CONST ^ wbit(T[0]), mk1)
    m_c1 = c.hmr(carry[1]); c.free_([carry[1]])
    mark("FWD_T01", i0)

    i0 = len(c.ops)
    k1_hi = compute_maj(c, wbit(u0), ma[2], ma[3] ^ ma[4])
    q2 = compute_maj(c, wbit(u1), CONST ^ ma[4], wbit(k1_hi))
    apply_lin(c, u0, ma[2] ^ ma[3] ^ ma[4])
    c.cx(k1_hi, u1); apply_lin(c, u1, CONST ^ ma[4])
    erase_maj(c, wbit(u0) ^ ma[2] ^ ma[3] ^ ma[4], ma[2], ma[3] ^ ma[4], k1_hi)
    q0, q1 = u0, u1
    mark("FWD_hiA5", i0)

    i0 = len(c.ops)
    c3 = compute_maj(c, wbit(q0), wbit(T[2]), wbit(k2))
    c.cx(q0, T[2]); c.cx(k2, T[2])
    d_k2 = c.hmr(k2); c.free_([k2])
    m_q0 = c.hmr(q0); c.free_([q0])
    c4 = compute_maj(c, wbit(q1), wbit(T[3]), wbit(c3))
    c.cx(q1, T[3]); c.cx(c3, T[3])
    d3 = c.hmr(c3); c.free_([c3])
    m_q1 = c.hmr(q1); c.free_([q1])
    p43 = compute_prod(c, ma[4], ma[3])
    c.cx(p43, q2); apply_lin(c, q2, CONST ^ ma[4])
    c5 = compute_maj(c, wbit(q2), wbit(T[4]), wbit(c4))
    c.cx(q2, T[4]); c.cx(c4, T[4])
    d4 = c.hmr(c4); c.free_([c4])
    q3 = compute_prod(c, wbit(p43), CONST ^ wbit(q2))
    c6 = compute_prod(c, wbit(q3) ^ wbit(c5), wbit(T[5]))
    c.cx(q3, T[5]); c.cx(c5, T[5])
    d5 = c.hmr(c5); c.free_([c5])
    erase_prod(c, wbit(p43), CONST ^ wbit(q2), q3)
    erase_prod(c, ma[4], ma[3], p43)
    m_q2 = c.hmr(q2); c.free_([q2])
    mark("FWD_T25", i0)

    i0 = len(c.ops)
    clean_inc(c, T[6:12], c6)
    d6 = c.hmr(c6); c.free_([c6])
    mark("FWD_T611", i0)

    def reverse_recover():
        mb = [wbit(T[5 + i]) ^ ms for i in range(7)]
        m_c0_new = wbit(carry[0]) ^ wbit(T[0])

        # R1 [18.2500 T]
        i0 = len(c.ops)
        r0_a, r1_a, r7 = _build_l7_c256_rec_v4(c, T, L, m_c0_new)
        mark("REV_R1_c256", i0)

        # R2 [3.0000 T]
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
        c.z(r1_a, m_q0)
        r0, q0w = r0_a, r1_a
        mark("REV_R2_c1q0", i0)

        # R3 [3.0000 T]
        i0 = len(c.ops)
        c.cx(T[0], carry[0])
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

        # R5a [5.0000 T]
        i0 = len(c.ops)
        q1w = compute_a4_q1(c, T, r0, q0w)
        c.z(q1w, m_q1)
        c4w = compute_maj(c, wbit(q1w), wbit(T[3]), wbit(c3w))
        c.z(c4w, d4)
        c.cx(q1w, T[3]); c.cx(c3w, T[3])
        gc3 = c.hmr(c3w); c.free_([c3w])
        mr1 = c.hmr(q1w); c.free_([q1w])
        mark("REV_R5a_q1T3", i0)

        # R5b [8.5000 T]
        i0 = len(c.ops)
        q2w = compute_a4_q2(c, T, r0, q0w)
        c.z(q2w, m_q2)
        mr0 = c.hmr(q0w); c.free_([q0w])
        c5w = compute_maj(c, wbit(q2w), wbit(T[4]), wbit(c4w))
        c.z(c5w, d5)
        c.cx(q2w, T[4]); c.cx(c4w, T[4])
        gc4 = c.hmr(c4w); c.free_([c4w])
        p43w = compute_prod(c, ma[4], ma[3])
        q3w = compute_prod(c, wbit(p43w), CONST ^ wbit(q2w))
        gp43 = c.hmr(p43w); c.free_([p43w])
        pay_prod(c, ma[4], ma[3], gp43)
        c6w = compute_prod(c, wbit(q3w) ^ wbit(c5w), wbit(T[5]))
        c.z(c6w, d6)
        c.cx(q3w, T[5]); c.cx(c5w, T[5])
        gq3 = c.hmr(q3w); c.free_([q3w])
        pay_prod3(c, ma[4], ma[3], CONST ^ wbit(q2w), gq3)
        gc5 = c.hmr(c5w); c.free_([c5w])
        mr2 = c.hmr(q2w); c.free_([q2w])
        c.flip(T[0:6])
        mark("REV_R5b_q2T45", i0)

        # R6 [5.5000 T]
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

        # R7 [21.6250 T]
        i0 = len(c.ops)
        u0_r, u1_r = _build_l7_c128_fwd(c, T, wbit(carry[0]), wbit(carry[1]))
        k1_hi = compute_maj(c, wbit(u0_r), ma[2], ma[3] ^ ma[4])
        q2_r = compute_maj(c, wbit(u1_r), CONST ^ ma[4], wbit(k1_hi))
        apply_lin(c, u0_r, ma[2] ^ ma[3] ^ ma[4])
        c.cx(k1_hi, u1_r); apply_lin(c, u1_r, CONST ^ ma[4])
        erase_maj(c, wbit(u0_r) ^ ma[2] ^ ma[3] ^ ma[4], ma[2], ma[3] ^ ma[4], k1_hi)
        p43_r = compute_prod(c, ma[4], ma[3])
        c.cx(p43_r, q2_r); apply_lin(c, q2_r, CONST ^ ma[4])
        q0_r, q1_r = u0_r, u1_r
        c.z(q0_r, mr0)
        c.z(q1_r, mr1)
        c.z(q2_r, mr2)
        pay_prod3(c, wbit(p43_r), CONST ^ wbit(q2_r), wbit(T[5]), gc6)
        erase_prod(c, ma[4], ma[3], p43_r)

        # Branch 1: gc6 (1/2)
        k1_r = compute_prod(c, wbit(T[0]), wbit(carry[0]), cond=gc6)
        _cuccaro_maj(c, k1_r, T[1], carry[1], cond=gc6)
        c.push_cond(gc6); pay_maj(c, wbit(q0_r), wbit(T[2]), wbit(carry[1]), gc3); c.pop_cond()
        _cuccaro_maj(c, carry[1], T[2], q0_r, cond=gc6)
        c.push_cond(gc6); pay_maj(c, wbit(q1_r), wbit(T[3]), wbit(q0_r), gc4); c.pop_cond()
        _cuccaro_maj(c, q0_r, T[3], q1_r, cond=gc6)
        c.push_cond(gc6); pay_maj(c, wbit(q2_r), wbit(T[4]), wbit(q1_r), gc5); c.pop_cond()
        pay_prod(c, wbit(q1_r), wbit(T[5]), gc6)
        pay_prod3(c, wbit(q2_r) ^ wbit(q1_r), wbit(T[4]) ^ wbit(q1_r), wbit(T[5]), gc6)
        _cuccaro_unmaj(c, q0_r, T[3], q1_r, cond=gc6)
        _cuccaro_unmaj(c, carry[1], T[2], q0_r, cond=gc6)
        _cuccaro_unmaj(c, k1_r, T[1], carry[1], cond=gc6)
        erase_prod(c, wbit(T[0]), wbit(carry[0]), k1_r, cond=gc6)
        c.bit_store0(gc5, gc6); c.bit_store0(gc4, gc6); c.bit_store0(gc3, gc6)

        # Branch 2: gc5 (1/4)
        k1_r = compute_prod(c, wbit(T[0]), wbit(carry[0]), cond=gc5)
        _cuccaro_maj(c, k1_r, T[1], carry[1], cond=gc5)
        c.push_cond(gc5); pay_maj(c, wbit(q0_r), wbit(T[2]), wbit(carry[1]), gc3); c.pop_cond()
        _cuccaro_maj(c, carry[1], T[2], q0_r, cond=gc5)
        c.push_cond(gc5); pay_maj(c, wbit(q1_r), wbit(T[3]), wbit(q0_r), gc4); c.pop_cond()
        pay_carry2(c, wbit(q1_r), wbit(T[3]), wbit(q2_r), wbit(T[4]), wbit(q0_r), gc5)
        _cuccaro_unmaj(c, carry[1], T[2], q0_r, cond=gc5)
        _cuccaro_unmaj(c, k1_r, T[1], carry[1], cond=gc5)
        erase_prod(c, wbit(T[0]), wbit(carry[0]), k1_r, cond=gc5)
        c.bit_store0(gc4, gc5); c.bit_store0(gc3, gc5)

        # Branch 3: gc4 (1/8)
        k1_r = compute_prod(c, wbit(T[0]), wbit(carry[0]), cond=gc4)
        _cuccaro_maj(c, k1_r, T[1], carry[1], cond=gc4)
        c.push_cond(gc4); pay_maj(c, wbit(q0_r), wbit(T[2]), wbit(carry[1]), gc3); c.pop_cond()
        pay_carry2(c, wbit(q0_r), wbit(T[2]), wbit(q1_r), wbit(T[3]), wbit(carry[1]), gc4)
        _cuccaro_unmaj(c, k1_r, T[1], carry[1], cond=gc4)
        erase_prod(c, wbit(T[0]), wbit(carry[0]), k1_r, cond=gc4)
        c.bit_store0(gc3, gc4)

        # Branch 4: gc3 (1/16)
        k1_r = compute_prod(c, wbit(T[0]), wbit(carry[0]), cond=gc3)
        pay_carry2(c, wbit(carry[1]), wbit(T[1]), wbit(q0_r), wbit(T[2]), wbit(k1_r), gc3)
        erase_prod(c, wbit(T[0]), wbit(carry[0]), k1_r, cond=gc3)

        # Erase (q2_r, q1_r, q0_r) [3.5000 T]
        mq2 = c.hmr(q2_r); c.free_([q2_r])
        pay_a4_q2(c, T, carry[1], q0_r, mq2)
        mq1 = c.hmr(q1_r); c.free_([q1_r])
        pay_a4_q1(c, T, carry[1], q0_r, mq1)
        mq0 = c.hmr(q0_r); c.free_([q0_r])
        pay_lin(c, ma[2] ^ ma[3] ^ ma[4], mq0)
        _pay_l7_u0_only(c, T, wbit(carry[0]), wbit(carry[1]), mq0)
        mark("REV_R7_ghosts", i0)

    c.install(init, reverse_recover)
    return [carry[0]] + list(L) + list(T)


# =============================================================================
# PUBLIC BUILDER 2: L=7 (7+3, carry=C mod 8) -> 80.0625 T (21.0000 + 59.0625)
# =============================================================================
def build_lift_7_3(c, L, carry, T, profile=None):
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
    # --- FORWARD LIFT (21.0000 T) ---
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
    d_k2 = c.hmr(k2); c.free_([k2])
    mark("FWD_T02", i0)

    i0 = len(c.ops)
    q1 = compute_a4_q1(c, T, carry[1], carry[2])
    c4 = compute_maj(c, wbit(q1), wbit(T[3]), wbit(c3))
    c.cx(q1, T[3]); c.cx(c3, T[3])
    d3 = c.hmr(c3); c.free_([c3])
    m_q1 = c.hmr(q1); c.free_([q1])
    mark("FWD_q1T3", i0)

    i0 = len(c.ops)
    q2 = compute_a4_q2(c, T, carry[1], carry[2])
    m_c1 = c.hmr(carry[1]); c.free_([carry[1]])
    m_c2 = c.hmr(carry[2]); c.free_([carry[2]])
    c5 = compute_maj(c, wbit(q2), wbit(T[4]), wbit(c4))
    c.cx(q2, T[4]); c.cx(c4, T[4])
    d4 = c.hmr(c4); c.free_([c4])
    p43 = compute_prod(c, ma[4], ma[3])
    q3 = compute_prod(c, wbit(p43), CONST ^ wbit(q2))
    c6 = compute_prod(c, wbit(q3) ^ wbit(c5), wbit(T[5]))
    c.cx(q3, T[5]); c.cx(c5, T[5])
    d5 = c.hmr(c5); c.free_([c5])
    erase_prod(c, wbit(p43), CONST ^ wbit(q2), q3)
    erase_prod(c, ma[4], ma[3], p43)
    m_q2 = c.hmr(q2); c.free_([q2])
    mark("FWD_q2T45", i0)

    i0 = len(c.ops)
    clean_inc(c, T[6:12], c6)
    d6 = c.hmr(c6); c.free_([c6])
    mark("FWD_T611", i0)

    def reverse_recover():
        mb = [wbit(T[5 + i]) ^ ms for i in range(7)]
        m_c0_new = wbit(carry[0]) ^ wbit(T[0])

        # R1 [18.2500 T]
        i0 = len(c.ops)
        r0_a, r1_a, r7 = _build_l7_c256_rec_v4(c, T, L, m_c0_new)
        mark("REV_R1_c256", i0)

        # R2 [3.0000 T]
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

        # R3 [3.0000 T]
        i0 = len(c.ops)
        c.cx(T[0], carry[0])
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

        # R5a [5.5000 T]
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

        # R5b [9.5000 T]
        i0 = len(c.ops)
        q2w = compute_a4_q2(c, T, r0, q0w)
        c.z(q2w, m_q2)
        c5w = compute_maj(c, wbit(q2w), wbit(T[4]), wbit(c4w))
        c.z(c5w, d5)
        c.cx(q2w, T[4]); c.cx(c4w, T[4])
        gc4 = c.hmr(c4w); c.free_([c4w])
        mr2 = c.hmr(q2w); c.free_([q2w])
        pay_a4_q2(c, T, r0, q0w, mr2)
        mc1, mc2 = wbit(r0), wbit(q0w)
        P_w = compute_prod(c, a0, mc2 ^ a2)
        q3w = compute_prod(c, wbit(P_w), CONST ^ mc1 ^ a1 ^ a3)
        erase_prod(c, a0, mc2 ^ a2, P_w)
        c6w = compute_prod(c, wbit(q3w) ^ wbit(c5w), wbit(T[5]))
        c.z(c6w, d6)
        c.cx(q3w, T[5]); c.cx(c5w, T[5])
        gq3 = c.hmr(q3w); c.free_([q3w])
        pay_prod3(c, a0, mc2 ^ a2, CONST ^ mc1 ^ a1 ^ a3, gq3)
        gc5 = c.hmr(c5w); c.free_([c5w])
        c.flip(T[0:6])
        mark("REV_R5b_q2T45", i0)

        # R6 [6.2500 T]
        i0 = len(c.ops)
        c.flip(T[6:12])
        core.NW.game_add(c, [None] * 6, T[6:12], c6w, {}, len(c.free))
        c.flip(T[6:12])
        gc6 = c.hmr(c6w); c.free_([c6w])
        mark("REV_R6_T611", i0)

        # Route (r0, q0w) -> (carry[1], carry[2]) cleanly (wire-agnostic!)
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

        # R7 [13.5625 T]
        i0 = len(c.ops)
        # Branch 1: gc6 (1/2)
        q1_r, q2_r = compute_a4_q1_q2_joint(c, T, carry[1], carry[2], cond=gc6, pay_q3_T5=(T[5], gc6))
        k1_r = compute_prod(c, wbit(T[0]), wbit(carry[0]), cond=gc6)
        _cuccaro_maj(c, k1_r, T[1], carry[1], cond=gc6)
        c.push_cond(gc6); pay_maj(c, wbit(carry[2]), wbit(T[2]), wbit(carry[1]), gc3); c.pop_cond()
        _cuccaro_maj(c, carry[1], T[2], carry[2], cond=gc6)
        c.push_cond(gc6); pay_maj(c, wbit(q1_r), wbit(T[3]), wbit(carry[2]), gc4); c.pop_cond()
        _cuccaro_maj(c, carry[2], T[3], q1_r, cond=gc6)
        c.push_cond(gc6); pay_maj(c, wbit(q2_r), wbit(T[4]), wbit(q1_r), gc5); c.pop_cond()
        pay_prod(c, wbit(q1_r), wbit(T[5]), gc6)
        pay_prod3(c, wbit(q2_r) ^ wbit(q1_r), wbit(T[4]) ^ wbit(q1_r), wbit(T[5]), gc6)
        _cuccaro_unmaj(c, carry[2], T[3], q1_r, cond=gc6)
        _cuccaro_unmaj(c, carry[1], T[2], carry[2], cond=gc6)
        _cuccaro_unmaj(c, k1_r, T[1], carry[1], cond=gc6)
        erase_prod(c, wbit(T[0]), wbit(carry[0]), k1_r, cond=gc6)
        mq2 = c.hmr(q2_r); c.free_([q2_r])
        mq1 = c.hmr(q1_r); c.free_([q1_r])
        c.push_cond(gc6)
        pay_a4_q2(c, T, carry[1], carry[2], mq2)
        pay_a4_q1(c, T, carry[1], carry[2], mq1)
        c.pop_cond()
        c.bit_store0(gc5, gc6); c.bit_store0(gc4, gc6); c.bit_store0(gc3, gc6)

        # Branch 2: gc5 (1/4)
        q1_r, q2_r = compute_a4_q1_q2_joint(c, T, carry[1], carry[2], cond=gc5)
        k1_r = compute_prod(c, wbit(T[0]), wbit(carry[0]), cond=gc5)
        _cuccaro_maj(c, k1_r, T[1], carry[1], cond=gc5)
        c.push_cond(gc5); pay_maj(c, wbit(carry[2]), wbit(T[2]), wbit(carry[1]), gc3); c.pop_cond()
        _cuccaro_maj(c, carry[1], T[2], carry[2], cond=gc5)
        c.push_cond(gc5); pay_maj(c, wbit(q1_r), wbit(T[3]), wbit(carry[2]), gc4); c.pop_cond()
        pay_carry2(c, wbit(q1_r), wbit(T[3]), wbit(q2_r), wbit(T[4]), wbit(carry[2]), gc5)
        _cuccaro_unmaj(c, carry[1], T[2], carry[2], cond=gc5)
        _cuccaro_unmaj(c, k1_r, T[1], carry[1], cond=gc5)
        erase_prod(c, wbit(T[0]), wbit(carry[0]), k1_r, cond=gc5)
        mq2 = c.hmr(q2_r); c.free_([q2_r])
        mq1 = c.hmr(q1_r); c.free_([q1_r])
        c.push_cond(gc5)
        pay_a4_q2(c, T, carry[1], carry[2], mq2)
        pay_a4_q1(c, T, carry[1], carry[2], mq1)
        c.pop_cond()
        c.bit_store0(gc4, gc5); c.bit_store0(gc3, gc5)

        # Branch 3: gc4 (1/8)
        q1_r = compute_a4_q1(c, T, carry[1], carry[2], cond=gc4)
        k1_r = compute_prod(c, wbit(T[0]), wbit(carry[0]), cond=gc4)
        _cuccaro_maj(c, k1_r, T[1], carry[1], cond=gc4)
        c.push_cond(gc4); pay_maj(c, wbit(carry[2]), wbit(T[2]), wbit(carry[1]), gc3); c.pop_cond()
        pay_carry2(c, wbit(carry[2]), wbit(T[2]), wbit(q1_r), wbit(T[3]), wbit(carry[1]), gc4)
        _cuccaro_unmaj(c, k1_r, T[1], carry[1], cond=gc4)
        erase_prod(c, wbit(T[0]), wbit(carry[0]), k1_r, cond=gc4)
        mq1 = c.hmr(q1_r); c.free_([q1_r])
        c.push_cond(gc4); pay_a4_q1(c, T, carry[1], carry[2], mq1); c.pop_cond()
        c.bit_store0(gc3, gc4)

        # Branch 4: gc3 (1/16)
        k1_r = compute_prod(c, wbit(T[0]), wbit(carry[0]), cond=gc3)
        pay_carry2(c, wbit(carry[1]), wbit(T[1]), wbit(carry[2]), wbit(T[2]), wbit(k1_r), gc3)
        erase_prod(c, wbit(T[0]), wbit(carry[0]), k1_r, cond=gc3)
        mark("REV_R7_ghosts", i0)

    c.install(init, reverse_recover)
    return [carry[0]] + list(L) + list(T)


# =============================================================================
# L=6 BUILDING BLOCKS (UNIVERSAL: council58/p0.npy AND j61_L6_h6_4q2and_Hge0_cap60)
# =============================================================================
def _l6_a7_cols(T, m_c0, m_c1):
    ms = wbit(T[13])
    b = [wbit(T[6 + i]) ^ ms for i in range(7)]
    r5 = [CONST ^ b[0] ^ b[6], CONST ^ b[1] ^ b[5], CONST ^ b[2] ^ b[4]]
    r6 = [b[0], CONST ^ b[1] ^ b[6], CONST ^ b[2] ^ b[5]]
    s6_1 = r6[0] ^ r6[1] ^ r6[2]
    r7 = [b[1], CONST ^ b[2] ^ b[6], CONST ^ b[3] ^ b[5], CONST ^ m_c0]
    s7_1 = r7[0] ^ r7[1] ^ r7[2]
    r8 = [b[2], CONST ^ b[3] ^ b[6], CONST ^ b[4] ^ b[5], CONST ^ m_c1]
    s8_1 = r8[0] ^ r8[1] ^ r8[2]
    return b, r5, r6, s6_1, r7, s7_1, r8, s8_1


def _build_l6_c512_partial(c, T, m_c0, m_c1):
    b, r5, r6, s6_1, r7, s7_1, r8, s8_1 = _l6_a7_cols(T, m_c0, m_c1)

    k5 = compute_maj(c, r5[0], r5[1], r5[2])
    k6b = compute_prod(c, CONST ^ s6_1, CONST ^ wbit(k5))
    c.x(k6b)
    mk5 = c.hmr(k5); c.free_([k5])
    pay_maj(c, r5[0], r5[1], r5[2], mk5)

    k6a = compute_maj(c, r6[0], r6[1], r6[2])
    k7b = compute_maj(c, s7_1, r7[3], wbit(k6a))
    apply_lin(c, k6a, s7_1 ^ r7[3])
    k7c = compute_prod(c, wbit(k6a), wbit(k6b))
    ms72 = c.hmr(k6a); c.free_([k6a])
    pay_lin(c, s7_1 ^ r7[3], ms72); pay_maj(c, r6[0], r6[1], r6[2], ms72)
    mk6b = c.hmr(k6b); c.free_([k6b])
    pay_lin(c, s6_1, mk6b)
    pay_lin_x_maj(c, CONST ^ s6_1, r5[0], r5[1], r5[2], mk6b)

    k7a = compute_maj(c, r7[0], r7[1], r7[2])
    w512_a = compute_maj(c, wbit(k7a), wbit(k7b), wbit(k7c))
    c.cx(k7b, k7a); c.cx(k7c, k7a)
    w256_0 = k7a
    mk7b = c.hmr(k7b); c.free_([k7b])
    pay_lin(c, r7[3], mk7b); pay_prod(c, s7_1 ^ r7[3], r7[3], mk7b)
    pay_lin_x_maj(c, s7_1 ^ r7[3], r6[0], r6[1], r6[2], mk7b)
    mk7c = c.hmr(k7c); c.free_([k7c])

    k8b = compute_maj(c, s8_1, r8[3], wbit(w256_0))
    apply_lin(c, w256_0, s8_1 ^ r8[3])
    s8_2 = w256_0
    u1_a = compute_maj(c, wbit(w512_a), wbit(k8b), wbit(s8_2))
    c.cx(k8b, w512_a); c.cx(s8_2, w512_a)
    u0_a = w512_a
    erase_maj(c, s8_1, r8[3], wbit(s8_2) ^ s8_1 ^ r8[3], k8b)

    ms82 = c.hmr(s8_2); c.free_([s8_2])
    pay_lin(c, s8_1 ^ r8[3], ms82)
    pay_maj(c, r7[0], r7[1], r7[2], ms82)
    pay_lin(c, r7[3], ms82); pay_prod(c, s7_1 ^ r7[3], r7[3], ms82)
    pay_lin_x_maj(c, s7_1 ^ r7[3], r6[0], r6[1], r6[2], ms82)
    tk6a = compute_maj(c, r6[0], r6[1], r6[2], cond=ms82)
    tk5 = compute_maj(c, r5[0], r5[1], r5[2], cond=ms82)
    m_s72 = s7_1 ^ r7[3] ^ wbit(tk6a)
    pay_prod(c, m_s72, s6_1, ms82)
    pay_prod3(c, m_s72, CONST ^ s6_1, wbit(tk5), ms82)
    c.push_cond(ms82)
    pay_prod(c, m_s72, s6_1, mk7c)
    pay_prod3(c, m_s72, CONST ^ s6_1, wbit(tk5), mk7c)
    c.pop_cond()
    erase_maj(c, r5[0], r5[1], r5[2], tk5, cond=ms82)
    erase_maj(c, r6[0], r6[1], r6[2], tk6a, cond=ms82)

    c.bit_store0(mk7c, ms82)
    tk6a = compute_maj(c, r6[0], r6[1], r6[2], cond=mk7c)
    tk5 = compute_maj(c, r5[0], r5[1], r5[2], cond=mk7c)
    m_s72 = s7_1 ^ r7[3] ^ wbit(tk6a)
    pay_prod(c, m_s72, s6_1, mk7c)
    pay_prod3(c, m_s72, CONST ^ s6_1, wbit(tk5), mk7c)
    erase_maj(c, r5[0], r5[1], r5[2], tk5, cond=mk7c)
    erase_maj(c, r6[0], r6[1], r6[2], tk6a, cond=mk7c)
    return u0_a, u1_a, r8


def _erase_l6_u1a_u0a_on_told(c, T, m_c0, m_c1, mu1a, mu0a):
    b, r5, r6, s6_1, r7, s7_1, r8, s8_1 = _l6_a7_cols(T, m_c0, m_c1)

    def _pay_block(guard, pay_u1_bit, pay_u0_bit):
        tk5 = compute_maj(c, r5[0], r5[1], r5[2], cond=guard)
        tk6b = compute_prod(c, CONST ^ s6_1, CONST ^ wbit(tk5), cond=guard)
        c.x(tk6b, guard)
        mk5 = c.hmr(tk5); c.free_([tk5])
        c.push_cond(guard); pay_maj(c, r5[0], r5[1], r5[2], mk5); c.pop_cond()

        tk6a = compute_maj(c, r6[0], r6[1], r6[2], cond=guard)
        tk7b = compute_maj(c, s7_1, r7[3], wbit(tk6a), cond=guard)
        apply_lin(c, tk6a, s7_1 ^ r7[3], cond=guard)
        tk7c = compute_prod(c, wbit(tk6a), wbit(tk6b), cond=guard)
        ms72 = c.hmr(tk6a); c.free_([tk6a])
        c.push_cond(guard)
        pay_lin(c, s7_1 ^ r7[3], ms72); pay_maj(c, r6[0], r6[1], r6[2], ms72)
        c.pop_cond()
        mk6b = c.hmr(tk6b); c.free_([tk6b])
        c.push_cond(guard)
        pay_lin(c, s6_1, mk6b)
        pay_lin_x_maj(c, CONST ^ s6_1, r5[0], r5[1], r5[2], mk6b)
        c.pop_cond()

        tk7a = compute_maj(c, r7[0], r7[1], r7[2], cond=guard)
        tw512 = compute_maj(c, wbit(tk7a), wbit(tk7b), wbit(tk7c), cond=guard)
        c.cx(tk7b, tk7a, guard); c.cx(tk7c, tk7a, guard)
        tw256 = tk7a
        mk7b = c.hmr(tk7b); c.free_([tk7b])
        c.push_cond(guard)
        pay_lin(c, r7[3], mk7b); pay_prod(c, s7_1 ^ r7[3], r7[3], mk7b)
        pay_lin_x_maj(c, s7_1 ^ r7[3], r6[0], r6[1], r6[2], mk7b)
        c.pop_cond()
        mk7c = c.hmr(tk7c); c.free_([tk7c])

        tk8b = compute_maj(c, s8_1, r8[3], wbit(tw256), cond=guard)
        apply_lin(c, tw256, s8_1 ^ r8[3], cond=guard)
        if pay_u1_bit is not None:
            pay_maj(c, wbit(tw512), wbit(tk8b), wbit(tw256), pay_u1_bit)
        if pay_u0_bit is not None:
            c.push_cond(guard)
            c.z(tw512, pay_u0_bit); c.z(tk8b, pay_u0_bit); c.z(tw256, pay_u0_bit)
            c.pop_cond()
        erase_maj(c, s8_1, r8[3], wbit(tw256) ^ s8_1 ^ r8[3], tk8b, cond=guard)

        mw512 = c.hmr(tw512); c.free_([tw512])
        ms82 = c.hmr(tw256); c.free_([tw256])
        c.push_cond(guard)
        pay_lin(c, s8_1 ^ r8[3], ms82); pay_maj(c, r7[0], r7[1], r7[2], ms82)
        pay_lin(c, r7[3], ms82); pay_prod(c, s7_1 ^ r7[3], r7[3], ms82)
        pay_lin_x_maj(c, s7_1 ^ r7[3], r6[0], r6[1], r6[2], ms82)
        c.pop_cond()
        tk6a = compute_maj(c, r6[0], r6[1], r6[2], cond=guard)
        tk5 = compute_maj(c, r5[0], r5[1], r5[2], cond=guard)
        m_s72 = s7_1 ^ r7[3] ^ wbit(tk6a)
        c.push_cond(guard)
        pay_prod(c, m_s72, s6_1, ms82)
        pay_prod3(c, m_s72, CONST ^ s6_1, wbit(tk5), ms82)
        pay_prod(c, m_s72, s6_1, mk7c)
        pay_prod3(c, m_s72, CONST ^ s6_1, wbit(tk5), mk7c)
        c.pop_cond()
        tk6b = compute_prod(c, CONST ^ s6_1, CONST ^ wbit(tk5), cond=guard)
        c.x(tk6b, guard)
        erase_maj(c, r5[0], r5[1], r5[2], tk5, cond=guard)
        tk7b = compute_maj(c, s7_1, r7[3], wbit(tk6a), cond=guard)
        apply_lin(c, tk6a, s7_1 ^ r7[3], cond=guard)
        tk7c = compute_prod(c, wbit(tk6a), wbit(tk6b), cond=guard)
        c.push_cond(guard)
        pay_prod(c, wbit(tk7b), wbit(tk7c), mw512)
        pay_lin_x_maj(c, wbit(tk7b) ^ wbit(tk7c), r7[0], r7[1], r7[2], mw512)
        c.pop_cond()
        erase_prod(c, wbit(tk6a), wbit(tk6b), tk7c, cond=guard)
        apply_lin(c, tk6a, s7_1 ^ r7[3], cond=guard)
        erase_maj(c, s7_1, r7[3], wbit(tk6a), tk7b, cond=guard)
        mk6b2 = c.hmr(tk6b); c.free_([tk6b])
        c.push_cond(guard)
        pay_lin(c, s6_1, mk6b2)
        pay_lin_x_maj(c, CONST ^ s6_1, r5[0], r5[1], r5[2], mk6b2)
        c.pop_cond()
        erase_maj(c, r6[0], r6[1], r6[2], tk6a, cond=guard)

    _pay_block(mu1a, mu1a, mu0a)
    c.bit_store0(mu0a, mu1a)
    _pay_block(mu0a, None, mu0a)


def _build_l6_c128_rec_partial(c, T, L, m_c0):
    ms = wbit(T[13])
    mb = [wbit(T[5 + i]) ^ ms for i in range(8)]

    r3 = [
        CONST ^ mb[0] ^ mb[7], CONST ^ mb[1] ^ mb[6], CONST ^ mb[2] ^ mb[5], CONST ^ mb[3] ^ mb[4],
        CONST ^ wbit(L[3]), mb[6] ^ ms ^ CONST, ms,
    ]
    s3_1 = r3[0] ^ r3[1] ^ r3[2]
    s3_2 = r3[3] ^ r3[4] ^ r3[5]
    r4 = [
        mb[0], CONST ^ mb[1] ^ mb[7], CONST ^ mb[2] ^ mb[6], CONST ^ mb[3] ^ mb[5],
        CONST ^ wbit(L[4]), mb[7] ^ ms ^ CONST, ms,
    ]
    s4_1 = r4[0] ^ r4[1] ^ r4[2]
    s4_2 = r4[3] ^ r4[4] ^ r4[5]
    s4_3 = s4_1 ^ s4_2 ^ r4[6]
    r5 = [mb[1], CONST ^ mb[2] ^ mb[7], CONST ^ mb[3] ^ mb[6], CONST ^ mb[4] ^ mb[5], CONST ^ wbit(L[5])]
    s5_1 = r5[0] ^ r5[1] ^ r5[2]
    s5_2 = s5_1 ^ r5[3] ^ r5[4]
    r6 = [mb[2], CONST ^ mb[3] ^ mb[7], CONST ^ mb[4] ^ mb[6], CONST ^ m_c0]
    s6_1 = r6[0] ^ r6[1] ^ r6[2]

    def pay_v3_0(cond):
        pay_maj(c, r3[0], r3[1], r3[2], cond)
        pay_maj(c, r3[3], r3[4], r3[5], cond)
        pay_maj(c, s3_1, s3_2, r3[6], cond)

    def pay_lin_x_v3_0(Lmask, cond):
        pay_lin_x_maj(c, Lmask, r3[0], r3[1], r3[2], cond)
        pay_lin_x_maj(c, Lmask, r3[3], r3[4], r3[5], cond)
        pay_lin_x_maj(c, Lmask, s3_1, s3_2, r3[6], cond)

    k3a = compute_maj(c, r3[0], r3[1], r3[2])
    k3b = compute_maj(c, r3[3], r3[4], r3[5])
    k3c = compute_maj(c, s3_1, s3_2, r3[6])
    v3_1 = compute_maj(c, wbit(k3a), wbit(k3b), wbit(k3c))
    c.cx(k3b, k3a); c.cx(k3c, k3a)
    v3_0 = k3a
    erase_maj(c, r3[3], r3[4], r3[5], k3b)
    erase_maj(c, s3_1, s3_2, r3[6], k3c)

    k4d = compute_prod(c, CONST ^ s4_3, CONST ^ wbit(v3_0))
    c.x(k4d)
    mv30 = c.hmr(v3_0); c.free_([v3_0])
    pay_v3_0(mv30)
    k4a = compute_maj(c, r4[0], r4[1], r4[2])
    v4_1 = compute_maj(c, wbit(v3_1), wbit(k4d), wbit(k4a))
    c.cx(k4d, v3_1); c.cx(k4a, v3_1)
    w32_a = v3_1
    erase_maj(c, r4[0], r4[1], r4[2], k4a)
    mk4d = c.hmr(k4d); c.free_([k4d])
    pay_lin(c, s4_3, mk4d)
    pay_lin_x_v3_0(CONST ^ s4_3, mk4d)

    k4b = compute_maj(c, r4[3], r4[4], r4[5])
    k4c = compute_maj(c, s4_1, s4_2, r4[6])
    v4_2 = compute_maj(c, wbit(w32_a), wbit(k4b), wbit(k4c))
    c.cx(k4b, w32_a); c.cx(k4c, w32_a)
    erase_maj(c, r4[3], r4[4], r4[5], k4b)
    erase_maj(c, s4_1, s4_2, r4[6], k4c)

    k5c = compute_prod(c, s5_2, wbit(w32_a))
    v5_1 = compute_maj(c, wbit(v4_1), wbit(v4_2), wbit(k5c))
    c.cx(v4_2, v4_1); c.cx(k5c, v4_1)
    w64_a = v4_1
    erase_prod(c, s5_2, wbit(w32_a), k5c)
    mv42 = c.hmr(v4_2); c.free_([v4_2])
    tk4b = compute_maj(c, r4[3], r4[4], r4[5], cond=mv42)
    tk4c = compute_maj(c, s4_1, s4_2, r4[6], cond=mv42)
    c.z(tk4b, mv42); c.z(tk4c, mv42); c.cz(tk4b, tk4c, mv42)
    c.cx(tk4b, tk4c, mv42); c.cz(w32_a, tk4c, mv42); c.cx(tk4b, tk4c, mv42)
    erase_maj(c, s4_1, s4_2, r4[6], tk4c, cond=mv42)
    erase_maj(c, r4[3], r4[4], r4[5], tk4b, cond=mv42)

    mw32 = c.hmr(w32_a); c.free_([w32_a])
    pay_maj(c, r4[0], r4[1], r4[2], mw32)
    pay_maj(c, r4[3], r4[4], r4[5], mw32)
    pay_maj(c, s4_1, s4_2, r4[6], mw32)
    pay_lin(c, s4_3, mw32)
    pay_lin_x_v3_0(CONST ^ s4_3, mw32)
    tk3a = compute_maj(c, r3[0], r3[1], r3[2], cond=mw32)
    tk3b = compute_maj(c, r3[3], r3[4], r3[5], cond=mw32)
    tk3c = compute_maj(c, s3_1, s3_2, r3[6], cond=mw32)
    pay_maj(c, wbit(tk3a), wbit(tk3b), wbit(tk3c), mw32)
    erase_maj(c, s3_1, s3_2, r3[6], tk3c, cond=mw32)
    erase_maj(c, r3[3], r3[4], r3[5], tk3b, cond=mw32)
    erase_maj(c, r3[0], r3[1], r3[2], tk3a, cond=mw32)

    k5a = compute_maj(c, r5[0], r5[1], r5[2])
    k5b = compute_maj(c, s5_1, r5[3], r5[4])
    v5_2 = compute_maj(c, wbit(w64_a), wbit(k5a), wbit(k5b))
    c.cx(k5a, w64_a); c.cx(k5b, w64_a)
    erase_maj(c, r5[0], r5[1], r5[2], k5a)
    erase_maj(c, s5_1, r5[3], r5[4], k5b)

    k6b = compute_maj(c, s6_1, r6[3], wbit(w64_a))
    r1_a = compute_maj(c, wbit(v5_1), wbit(v5_2), wbit(k6b))
    c.cx(v5_2, v5_1); c.cx(k6b, v5_1)
    r0_a = v5_1
    erase_maj(c, s6_1, r6[3], wbit(w64_a), k6b)

    mv52 = c.hmr(v5_2); c.free_([v5_2])
    tk5a = compute_maj(c, r5[0], r5[1], r5[2], cond=mv52)
    tk5b = compute_maj(c, s5_1, r5[3], r5[4], cond=mv52)
    c.z(tk5a, mv52); c.z(tk5b, mv52); c.cz(tk5a, tk5b, mv52)
    c.cx(tk5a, tk5b, mv52); c.cz(w64_a, tk5b, mv52); c.cx(tk5a, tk5b, mv52)
    erase_maj(c, s5_1, r5[3], r5[4], tk5b, cond=mv52)
    erase_maj(c, r5[0], r5[1], r5[2], tk5a, cond=mv52)

    mw64 = c.hmr(w64_a); c.free_([w64_a])
    pay_maj(c, r5[0], r5[1], r5[2], mw64)
    pay_maj(c, s5_1, r5[3], r5[4], mw64)
    tk4a = compute_maj(c, r4[0], r4[1], r4[2], cond=mw64)
    tk4b = compute_maj(c, r4[3], r4[4], r4[5], cond=mw64)
    tk4c = compute_maj(c, s4_1, s4_2, r4[6], cond=mw64)
    pay_maj(c, wbit(tk4a), wbit(tk4b), wbit(tk4c), mw64)
    c.cx(tk4b, tk4a, mw64); c.cx(tk4c, tk4a, mw64)
    erase_maj(c, s4_1, s4_2, r4[6], tk4c, cond=mw64)
    erase_maj(c, r4[3], r4[4], r4[5], tk4b, cond=mw64)
    tv30 = compute_maj(c, r3[0], r3[1], r3[2], cond=mw64)
    c.push_cond(mw64)
    xor_maj(c, r3[3], r3[4], r3[5], tv30)
    xor_maj(c, s3_1, s3_2, r3[6], tv30)
    c.pop_cond()
    tk4d = compute_prod(c, CONST ^ s4_3, CONST ^ wbit(tv30), cond=mw64)
    c.x(tk4d, mw64)
    mtv30 = c.hmr(tv30); c.free_([tv30])
    c.push_cond(mw64); pay_v3_0(mtv30); c.pop_cond()
    c.cz(tk4a, tk4d, mw64)
    pay_prod(c, s5_2, wbit(tk4a) ^ wbit(tk4d), mw64)
    c.cx(tk4d, tk4a, mw64)
    mtk4d = c.hmr(tk4d); c.free_([tk4d])
    c.push_cond(mw64)
    pay_lin(c, s4_3, mtk4d); pay_lin_x_v3_0(CONST ^ s4_3, mtk4d)
    c.pop_cond()
    m_w = wbit(tk4a) ^ s5_2
    tk3a = compute_maj(c, r3[0], r3[1], r3[2], cond=mw64)
    tk3b = compute_maj(c, r3[3], r3[4], r3[5], cond=mw64)
    pay_prod3(c, m_w, wbit(tk3a), wbit(tk3b), mw64)
    c.cx(tk3a, tk3b, mw64)
    erase_maj(c, r3[0], r3[1], r3[2], tk3a, cond=mw64)
    tk3c = compute_maj(c, s3_1, s3_2, r3[6], cond=mw64)
    pay_prod3(c, m_w, wbit(tk3b), wbit(tk3c), mw64)
    mtk4a = c.hmr(tk4a); c.free_([tk4a])
    c.push_cond(mw64)
    pay_maj(c, r4[0], r4[1], r4[2], mtk4a)
    pay_maj(c, r4[3], r4[4], r4[5], mtk4a)
    pay_maj(c, s4_1, s4_2, r4[6], mtk4a)
    pay_lin(c, s4_3, mtk4a)
    pay_lin_x_v3_0(CONST ^ s4_3, mtk4a)
    c.pop_cond()
    mtk3b = c.hmr(tk3b); c.free_([tk3b])
    c.push_cond(mw64)
    pay_maj(c, r3[0], r3[1], r3[2], mtk3b); pay_maj(c, r3[3], r3[4], r3[5], mtk3b)
    c.pop_cond()
    erase_maj(c, s3_1, s3_2, r3[6], tk3c, cond=mw64)
    return r0_a, r1_a, r6


def _xor_l6_q2_a4(c, T, q0, q1, target):
    ms = wbit(T[13])
    a0, a1, a2, a3 = [wbit(T[9 + i]) ^ ms for i in range(4)]
    mc1, mc2 = wbit(q0), wbit(q1)
    apply_lin(c, target, mc2 ^ a3)
    xor_prod(c, a2, mc2 ^ a3, target)
    xor_prod(c, a1, a3, target)
    t = compute_prod(c, a0, CONST ^ mc1)
    xor_prod(c, wbit(t), mc2 ^ a2, target)
    erase_prod(c, a0, CONST ^ mc1, t)


def _compute_l6_q2_a4_dirty(c, T, q0, q1, dirty_w, cond=None):
    ms = wbit(T[13])
    a0, a1, a2, a3 = [wbit(T[9 + i]) ^ ms for i in range(4)]
    mc1, mc2 = wbit(q0), wbit(q1)
    q2 = compute_prod(c, a2, mc2 ^ a3, cond=cond)
    apply_lin(c, q2, mc2 ^ a3, cond=cond)
    _xor_prod_c(c, a1, a3, q2, cond=cond)
    _xor_prod_c(c, a0, CONST ^ mc1, dirty_w, cond=cond)
    _xor_prod_c(c, wbit(dirty_w), mc2 ^ a2, q2, cond=cond)
    _xor_prod_c(c, a0, CONST ^ mc1, dirty_w, cond=cond)
    _xor_prod_c(c, wbit(dirty_w), mc2 ^ a2, q2, cond=cond)
    return q2


def _pay_w_x_l6_q3_dirty(c, T, q0, q1, mW, dirty_w, cond):
    ms = wbit(T[13])
    a0, a1, a2, a3 = [wbit(T[9 + i]) ^ ms for i in range(4)]
    mc1, mc2 = wbit(q0), wbit(q1)
    pay_prod3(c, mW, a2, a3, cond)
    _xor_prod_c(c, CONST ^ a2, a1, dirty_w, cond=cond)
    pay_prod3(c, mW, wbit(dirty_w), mc2 ^ a3, cond)
    _xor_prod_c(c, CONST ^ a2, a1, dirty_w, cond=cond)
    pay_prod3(c, mW, wbit(dirty_w), mc2 ^ a3, cond)
    _xor_prod_c(c, a0, mc2 ^ a2, dirty_w, cond=cond)
    pay_prod3(c, mW, wbit(dirty_w), CONST ^ mc1 ^ a1 ^ a3, cond)
    _xor_prod_c(c, a0, mc2 ^ a2, dirty_w, cond=cond)
    pay_prod3(c, mW, wbit(dirty_w), CONST ^ mc1 ^ a1 ^ a3, cond)


# =============================================================================
# PUBLIC BUILDER 3: L=6 (6+2, carry=q mod 4) -> 153.15625 T (34.5000 + 118.65625)
# =============================================================================
def build_lift_6_2(c, L, carry, T, profile=None):
    """Wire-agnostic Q35 L=6 (6+2, carry=q mod 4) LIFT + RECOVER (exact on BOTH p0.npy & j61_L6_h6!)."""
    assert len(T) == 14 and len(L) == 6 and len(carry) == 2 and len(c.free) >= 4
    entry_free = list(c.free)
    ms = wbit(T[13])
    mb7 = [wbit(T[6 + i]) ^ ms for i in range(7)]
    T_sub = T[1:]

    def mark(name, start_idx):
        if profile is not None:
            profile.append((name, c.toffolis_exp(c.ops[start_idx:])))

    init = len(c.ops)
    # --- FORWARD LIFT (34.5000 T) ---
    i0 = len(c.ops)
    u0_a, u1_a, r8 = _build_l6_c512_partial(c, T, wbit(carry[0]), wbit(carry[1]))
    mark("FWD_c512", i0)

    i0 = len(c.ops)
    k1 = compute_prod(c, wbit(T[0]), wbit(carry[0]))
    c.cx(carry[0], T[0])
    c.cx(T[0], carry[0])                                     # carry[0] = T_old[0] = U[0]
    k2 = compute_maj(c, wbit(T[1]), wbit(carry[1]), wbit(k1))
    c.cx(carry[1], T[1]); c.cx(k1, T[1])
    mk1 = c.hmr(k1); c.free_([k1])
    pay_prod(c, wbit(carry[0]), CONST ^ wbit(T[0]), mk1)
    m_c1 = c.hmr(carry[1]); c.free_([carry[1]])
    mark("FWD_T01", i0)

    i0 = len(c.ops)
    k8a = compute_maj(c, r8[0], r8[1], r8[2])
    t_c = compute_prod(c, wbit(u0_a), wbit(k8a))
    c.cx(k8a, u0_a)
    u0 = u0_a
    erase_maj(c, r8[0], r8[1], r8[2], k8a)
    u2 = compute_prod(c, wbit(u1_a), wbit(t_c))
    c.cx(t_c, u1_a)
    u1 = u1_a
    mtc = c.hmr(t_c); c.free_([t_c])
    pay_lin_x_maj(c, CONST ^ wbit(u0), r8[0], r8[1], r8[2], mtc)
    mark("FWD_u2", i0)

    i0 = len(c.ops)
    m_q0_off = mb7[3] ^ CONST ^ mb7[4] ^ mb7[6]
    c3 = compute_maj(c, wbit(u0) ^ m_q0_off, wbit(T[2]), wbit(k2))
    apply_lin(c, T[2], wbit(u0) ^ m_q0_off ^ wbit(k2))
    d_k2 = c.hmr(k2); c.free_([k2])
    h1 = compute_maj(c, wbit(u0), mb7[3], CONST ^ mb7[4] ^ mb7[6])
    xor_prod(c, wbit(u1), wbit(h1), u2)
    c.cx(h1, u1)
    erase_maj(c, wbit(u0), mb7[3], CONST ^ mb7[4] ^ mb7[6], h1)
    apply_lin(c, u0, m_q0_off)
    m_q0 = c.hmr(u0); c.free_([u0])

    h2 = compute_maj(c, wbit(u1), mb7[4], mb7[5] ^ mb7[6])
    apply_lin(c, u1, mb7[4] ^ mb7[5] ^ mb7[6])
    c4 = compute_maj(c, wbit(u1), wbit(T[3]), wbit(c3))
    c.cx(u1, T[3]); c.cx(c3, T[3])
    d3 = c.hmr(c3); c.free_([c3])
    q3 = compute_maj(c, wbit(u2), wbit(h2), CONST ^ mb7[6])
    c.cx(h2, u2); apply_lin(c, u2, CONST ^ mb7[6])
    erase_maj(c, wbit(u1) ^ mb7[4] ^ mb7[5] ^ mb7[6], mb7[4], mb7[5] ^ mb7[6], h2)
    m_q1 = c.hmr(u1); c.free_([u1])
    q2 = u2

    c5 = compute_maj(c, wbit(q2), wbit(T[4]), wbit(c4))
    c.cx(q2, T[4]); c.cx(c4, T[4])
    d4 = c.hmr(c4); c.free_([c4])
    m_q2 = c.hmr(q2); c.free_([q2])

    p65 = compute_prod(c, mb7[6], mb7[5])
    c.cx(p65, q3); apply_lin(c, q3, CONST ^ mb7[6])
    c6 = compute_maj(c, wbit(q3), wbit(T[5]), wbit(c5))
    c.cx(q3, T[5]); c.cx(c5, T[5])
    d5 = c.hmr(c5); c.free_([c5])
    c7 = compute_prod(c, wbit(c6), wbit(T[6]))
    xor_prod(c, wbit(p65), CONST ^ wbit(q3), T[6])
    c.cx(c6, T[6])
    d6 = c.hmr(c6); c.free_([c6])
    erase_prod(c, mb7[6], mb7[5], p65)
    m_q3 = c.hmr(q3); c.free_([q3])
    mark("FWD_hiT26", i0)

    i0 = len(c.ops)
    clean_inc(c, T[7:13], c7)
    d7 = c.hmr(c7); c.free_([c7])
    mark("FWD_T712", i0)

    def reverse_recover():
        mb8 = [wbit(T[5 + i]) ^ ms for i in range(8)]
        m_c0_new = wbit(carry[0]) ^ wbit(T[0])

        # R1 [31.0000 T]
        i0 = len(c.ops)
        r0_a, r1_a, r6 = _build_l6_c128_rec_partial(c, T, L, m_c0_new)
        mark("REV_R1_c128", i0)

        # R2 [6.0000 T]
        i0 = len(c.ops)
        A0, B0, C0 = mb8[3], CONST ^ mb8[4] ^ mb8[7], CONST ^ mb8[5] ^ mb8[6]
        s0 = A0 ^ B0 ^ C0
        k6a = compute_maj(c, r6[0], r6[1], r6[2])
        g_rk = compute_maj(c, wbit(r0_a), wbit(k6a), s0)
        c.cx(k6a, r0_a); apply_lin(c, r0_a, s0 ^ CONST)
        c.z(r0_a, m_c1)
        w2_a = compute_maj(c, wbit(r1_a), wbit(g_rk), CONST ^ wbit(r0_a))
        c.cx(g_rk, r1_a); apply_lin(c, r1_a, CONST ^ wbit(r0_a))
        erase_maj(c, wbit(r0_a) ^ wbit(k6a) ^ s0 ^ CONST, wbit(k6a), s0, g_rk)
        erase_maj(c, r6[0], r6[1], r6[2], k6a)
        p0 = compute_maj(c, A0, B0, C0)
        m_b57 = CONST ^ mb8[5] ^ mb8[7]
        w2_b = compute_maj(c, wbit(p0), mb8[4], m_b57)
        c.cx(w2_b, w2_a)
        erase_maj(c, wbit(p0), mb8[4], m_b57, w2_b)
        apply_lin(c, p0, mb8[4] ^ m_b57)
        xor_prod(c, wbit(r1_a), wbit(p0), w2_a)
        c.cx(p0, r1_a)
        c.z(r1_a, m_q0)
        apply_lin(c, p0, mb8[4] ^ m_b57)
        erase_maj(c, A0, B0, C0, p0)
        apply_lin(c, w2_a, mb8[5] ^ mb8[6] ^ mb8[7])
        c.z(w2_a, m_q1)
        r0, q0w, q1w = r0_a, r1_a, w2_a
        mark("REV_R2_q123", i0)

        # R3 [4.0000 T]
        i0 = len(c.ops)
        c.cx(T[0], carry[0])
        c.flip(T[0:6])
        c1w = compute_prod(c, wbit(carry[0]), wbit(T[0]))
        c.cx(carry[0], T[0])
        c2w = compute_maj(c, wbit(r0), wbit(T[1]), wbit(c1w))
        c.z(c2w, d_k2)
        c.cx(r0, T[1]); c.cx(c1w, T[1])
        erase_prod(c, wbit(carry[0]), CONST ^ wbit(T[0]), c1w)
        c3w = compute_maj(c, wbit(q0w), wbit(T[2]), wbit(c2w))
        c.z(c3w, d3)
        c.cx(q0w, T[2]); c.cx(c2w, T[2])
        gc2 = c.hmr(c2w); c.free_([c2w])
        c4w = compute_maj(c, wbit(q1w), wbit(T[3]), wbit(c3w))
        c.z(c4w, d4)
        c.cx(q1w, T[3]); c.cx(c3w, T[3])
        gc3 = c.hmr(c3w); c.free_([c3w])
        mark("REV_R3_T03", i0)

        # R5a [11.0000 T]
        i0 = len(c.ops)
        q2w = _compute_l6_q2_a4_dirty(c, T, q0w, q1w, L[0])
        c.z(q2w, m_q2)
        _cuccaro_maj(c, c4w, T[4], q2w)
        c.z(q2w, d5)
        c.cx(c4w, T[4])
        gc4 = c.hmr(c4w); c.free_([c4w])
        c5w = q2w
        _xor_l6_q2_a4(c, T, q0w, q1w, T[4])
        mark("REV_R5a_q2T4", i0)

        # R5b [12.0000 T]
        i0 = len(c.ops)
        a0_6, a1_6, a2_6, a3_6 = [wbit(T[9 + i]) ^ ms for i in range(4)]
        mq0_6, mq1_6 = wbit(q0w), wbit(q1w)
        q3w = compute_prod(c, a2_6, a3_6)
        xor_prod(c, CONST ^ a2_6, a1_6, L[0])
        xor_prod(c, wbit(L[0]), mq1_6 ^ a3_6, q3w)
        xor_prod(c, CONST ^ a2_6, a1_6, L[0])
        xor_prod(c, wbit(L[0]), mq1_6 ^ a3_6, q3w)
        xor_prod(c, a0_6, mq1_6 ^ a2_6, L[0])
        xor_prod(c, wbit(L[0]), CONST ^ mq0_6 ^ a1_6 ^ a3_6, q3w)
        xor_prod(c, a0_6, mq1_6 ^ a2_6, L[0])
        xor_prod(c, wbit(L[0]), CONST ^ mq0_6 ^ a1_6 ^ a3_6, q3w)
        c.z(q3w, m_q3)
        mr0 = c.hmr(q0w); c.free_([q0w])
        mr1 = c.hmr(q1w); c.free_([q1w])
        c6w = compute_maj(c, wbit(q3w), wbit(T[5]), wbit(c5w))
        c.z(c6w, d6)
        c.cx(q3w, T[5]); c.cx(c5w, T[5])
        gc5 = c.hmr(c5w); c.free_([c5w])
        p65w = compute_prod(c, mb7[6], mb7[5])
        xor_prod(c, wbit(p65w), CONST ^ wbit(q3w), T[6])
        erase_prod(c, mb7[6], mb7[5], p65w)
        mr3 = c.hmr(q3w); c.free_([q3w])
        c.flip(T[0:6])
        mark("REV_R5b_q3T56", i0)

        # R6 [7.0000 T]
        i0 = len(c.ops)
        c.flip(T[6:13])
        core.NW.game_add(c, [None] * 7, T[6:13], c6w, {1: d7}, len(c.free))
        c.flip(T[6:13])
        gc6 = c.hmr(c6w); c.free_([c6w])
        mark("REV_R6_T612", i0)

        if r0 != carry[1]:
            c.reclaim([carry[1]])
            c.cx(r0, carry[1])
            c.cx(carry[1], r0)
            c.free_([r0])
        assert set(c.free) == set(entry_free), (c.free, entry_free)
        c.free = list(entry_free)

        # R7 [47.65625 T]
        i0 = len(c.ops)
        u0_a_r, u1_a_r, r8_r = _build_l6_c512_partial(c, T, wbit(carry[0]), wbit(carry[1]))
        k8a_r = compute_maj(c, r8_r[0], r8_r[1], r8_r[2])
        t_c_r = compute_prod(c, wbit(u0_a_r), wbit(k8a_r))
        c.cx(k8a_r, u0_a_r)
        erase_maj(c, r8_r[0], r8_r[1], r8_r[2], k8a_r)
        c.cx(t_c_r, u1_a_r)
        mtc_r = c.hmr(t_c_r); c.free_([t_c_r])
        pay_lin_x_maj(c, CONST ^ wbit(u0_a_r), r8_r[0], r8_r[1], r8_r[2], mtc_r)
        h1_r = compute_maj(c, wbit(u0_a_r), mb7[3], CONST ^ mb7[4] ^ mb7[6])
        c.cx(h1_r, u1_a_r)
        erase_maj(c, wbit(u0_a_r), mb7[3], CONST ^ mb7[4] ^ mb7[6], h1_r)
        apply_lin(c, u0_a_r, mb7[3] ^ CONST ^ mb7[4] ^ mb7[6])
        apply_lin(c, u1_a_r, mb7[4] ^ mb7[5] ^ mb7[6])
        q0_r, q1_r = u0_a_r, u1_a_r

        c.z(q0_r, mr0)
        c.z(q1_r, mr1)
        pay_a4_q2(c, T_sub, q0_r, q1_r, mr3)
        pay_a4_q1(c, T_sub, q0_r, q1_r, gc4)

        # Branch 1: gc6 (1/2)
        k1_r = compute_prod(c, wbit(T[0]), wbit(carry[0]), cond=gc6)
        _cuccaro_maj(c, k1_r, T[1], carry[1], cond=gc6)
        c.push_cond(gc6)
        c.z(carry[1], gc2)
        pay_maj(c, wbit(q0_r), wbit(T[2]), wbit(carry[1]), gc3)
        c.pop_cond()
        _cuccaro_maj(c, carry[1], T[2], q0_r, cond=gc6)
        c.push_cond(gc6); pay_maj(c, wbit(q1_r), wbit(T[3]), wbit(q0_r), gc4); c.pop_cond()
        c4_r = compute_maj(c, wbit(q1_r), wbit(T[3]), wbit(q0_r), cond=gc6)
        _cuccaro_unmaj(c, carry[1], T[2], q0_r, cond=gc6)
        _cuccaro_unmaj(c, k1_r, T[1], carry[1], cond=gc6)
        erase_prod(c, wbit(T[0]), wbit(carry[0]), k1_r, cond=gc6)
        q2_r = _compute_l6_q2_a4_dirty(c, T, q0_r, q1_r, L[0], cond=gc6)
        c.push_cond(gc6); pay_maj(c, wbit(q2_r), wbit(T[4]), wbit(c4_r), gc5); c.pop_cond()
        _cuccaro_maj(c, c4_r, T[4], q2_r, cond=gc6)
        c.cz(q2_r, T[5], gc6)
        _pay_w_x_l6_q3_dirty(c, T, q0_r, q1_r, wbit(q2_r) ^ wbit(T[5]), L[0], gc6)
        _cuccaro_unmaj(c, c4_r, T[4], q2_r, cond=gc6)
        mq2 = c.hmr(q2_r); c.free_([q2_r])
        c.push_cond(gc6); pay_a4_q1(c, T_sub, q0_r, q1_r, mq2); c.pop_cond()
        mc4 = c.hmr(c4_r); c.free_([c4_r])
        k1_r = compute_prod(c, wbit(T[0]), wbit(carry[0]), cond=gc6)
        _cuccaro_maj(c, k1_r, T[1], carry[1], cond=gc6)
        c.push_cond(gc6)
        pay_carry2(c, wbit(q0_r), wbit(T[2]), wbit(q1_r), wbit(T[3]), wbit(carry[1]), mc4)
        c.pop_cond()
        _cuccaro_unmaj(c, k1_r, T[1], carry[1], cond=gc6)
        erase_prod(c, wbit(T[0]), wbit(carry[0]), k1_r, cond=gc6)
        c.bit_store0(gc5, gc6); c.bit_store0(gc4, gc6); c.bit_store0(gc3, gc6); c.bit_store0(gc2, gc6)

        # Branch 2: gc5 (1/4)
        q2_r = compute_a4_q1(c, T_sub, q0_r, q1_r, cond=gc5)
        k1_r = compute_prod(c, wbit(T[0]), wbit(carry[0]), cond=gc5)
        _cuccaro_maj(c, k1_r, T[1], carry[1], cond=gc5)
        c.push_cond(gc5)
        c.z(carry[1], gc2)
        pay_maj(c, wbit(q0_r), wbit(T[2]), wbit(carry[1]), gc3)
        c.pop_cond()
        _cuccaro_maj(c, carry[1], T[2], q0_r, cond=gc5)
        c.push_cond(gc5); pay_maj(c, wbit(q1_r), wbit(T[3]), wbit(q0_r), gc4); c.pop_cond()
        pay_carry2(c, wbit(q1_r), wbit(T[3]), wbit(q2_r), wbit(T[4]), wbit(q0_r), gc5)
        _cuccaro_unmaj(c, carry[1], T[2], q0_r, cond=gc5)
        _cuccaro_unmaj(c, k1_r, T[1], carry[1], cond=gc5)
        erase_prod(c, wbit(T[0]), wbit(carry[0]), k1_r, cond=gc5)
        mq2 = c.hmr(q2_r); c.free_([q2_r])
        c.push_cond(gc5); pay_a4_q1(c, T_sub, q0_r, q1_r, mq2); c.pop_cond()
        c.bit_store0(gc4, gc5); c.bit_store0(gc3, gc5); c.bit_store0(gc2, gc5)

        # Branch 3: gc4 (1/8)
        k1_r = compute_prod(c, wbit(T[0]), wbit(carry[0]), cond=gc4)
        _cuccaro_maj(c, k1_r, T[1], carry[1], cond=gc4)
        c.push_cond(gc4)
        c.z(carry[1], gc2)
        pay_maj(c, wbit(q0_r), wbit(T[2]), wbit(carry[1]), gc3)
        c.pop_cond()
        pay_carry2(c, wbit(q0_r), wbit(T[2]), wbit(q1_r), wbit(T[3]), wbit(carry[1]), gc4)
        _cuccaro_unmaj(c, k1_r, T[1], carry[1], cond=gc4)
        erase_prod(c, wbit(T[0]), wbit(carry[0]), k1_r, cond=gc4)
        c.bit_store0(gc3, gc4); c.bit_store0(gc2, gc4)

        # Branch 4: gc3 (1/16)
        k1_r = compute_prod(c, wbit(T[0]), wbit(carry[0]), cond=gc3)
        c.push_cond(gc3); pay_maj(c, wbit(carry[1]), wbit(T[1]), wbit(k1_r), gc2); c.pop_cond()
        pay_carry2(c, wbit(carry[1]), wbit(T[1]), wbit(q0_r), wbit(T[2]), wbit(k1_r), gc3)
        erase_prod(c, wbit(T[0]), wbit(carry[0]), k1_r, cond=gc3)
        c.bit_store0(gc2, gc3)

        # Branch 5: gc2 (1/32)
        pay_prod(c, wbit(carry[1]), wbit(T[1]), gc2)
        pay_prod3(c, wbit(carry[1]) ^ wbit(T[1]), wbit(T[0]), wbit(carry[0]), gc2)

        # Erase (q1_r, q0_r)
        apply_lin(c, q1_r, mb7[4] ^ mb7[5] ^ mb7[6])
        apply_lin(c, q0_r, mb7[3] ^ CONST ^ mb7[4] ^ mb7[6])
        mu1a = c.hmr(q1_r); c.free_([q1_r])
        pay_maj(c, wbit(q0_r), mb7[3], CONST ^ mb7[4] ^ mb7[6], mu1a)
        pay_lin_x_maj(c, CONST ^ wbit(q0_r), r8_r[0], r8_r[1], r8_r[2], mu1a)
        mu0a = c.hmr(q0_r); c.free_([q0_r])
        pay_maj(c, r8_r[0], r8_r[1], r8_r[2], mu0a)
        _erase_l6_u1a_u0a_on_told(c, T, wbit(carry[0]), wbit(carry[1]), mu1a, mu0a)
        mark("REV_R7_ghosts", i0)

    c.install(init, reverse_recover)
    return [carry[0]] + list(L) + list(T)
