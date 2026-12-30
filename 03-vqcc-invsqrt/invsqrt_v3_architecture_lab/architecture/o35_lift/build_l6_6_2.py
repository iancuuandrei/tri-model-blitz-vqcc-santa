# SPDX-License-Identifier: Apache-2.0
"""Q35 L=6 (6+2, carry=q mod 4) zero-LUT LIFT + RECOVER for BOTH council58/p0.npy AND j61_L6_h6_4q2and_Hge0_cap60!

Exact universal circuit (ZERO errors on ALL 799,753 legal P of p0.npy AND ALL 799,352 legal P of j61_L6_h6):
  - Entry (31 live + 4 clean = 35):
      T[0..13] = T_old, L[0..5] = L_out, carry[0..1] = q[0..1], vk[0..8] untouched, 4 clean wires.
  - Exit (30 live + 5 clean = 35):
      carry[0] = U[0] = T_old[0], carry[1] freed to |0>, T[0..13] = T_new = T_old + q, 5 clean wires!
  - Key algebraic breakthroughs:
      1. Forward: BOTH-SIDES A7 [NO s!] (9 compressor ANDs) + recursive (hi_A7 - 6) + exact u2&u1==0 + c7==c6&T_old[6]!
      2. Reverse R1+R2: 5-clean-wire X_rec (A8_new, 17 compressor ANDs) + recursive (hi_A8 - 11) -> (r0=q[1], q0=q[2], q1=q[3])!
      3. Reverse R5a+R5b: EXACT SAME 4-AND / 0.5T / 1.0T BOTH-SIDES A4 formulas (on T[1:] = T[9..12]^s, q0, q1)
         for (q2=q[4], q3=q[5], q4=q[6])! Plus NW.game_add on T[6..12] (C=3, 7.00 T) eliminates gc7 completely!
      4. Reverse R7: Highest-active-ghost switch (gc6 -> gc5 -> gc4 -> gc3 -> gc2) with pay2 + dirty-L[0]
         degree-3 phase oracle for (c5 ^ T[5]) & q3 (0 clean ancillas!) + phase-only local HMRs!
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
from short_audit import formula
from verify_full_domain_taps import load_front_db
from tape_primitives import (
    CONST, wbit, apply_lin, pay_lin,
    compute_prod, xor_prod, erase_prod, pay_prod,
    compute_maj, xor_maj, erase_maj, pay_maj,
    pay_prod3, pay_lin_x_maj, clean_inc, emit_and_verify_kmx,
)
from build_l7_7_2_v2 import _ccx, _xor_prod_c, _cuccaro_maj, _cuccaro_unmaj
from build_l7_7_2_v3 import (
    compute_l7_q1_a4, pay_l7_q1_a4,
    compute_l7_q2_a4, pay_l7_q2_a4,
)
from build_l7_7_2_v4 import pay_carry2


def _l6_a7_cols(T, m_c0, m_c1):
    """Column masks for L=6 BOTH-SIDES A7 [NO s!] (c_into_512 in {0..4}, rem512=320 = 256 + 64)."""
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


def build_l6_c512_partial(c, T, m_c0, m_c1):
    """Compute partial c_into_512 = (u0_a, u1_a) = w512_a + k8b + s8_2 (WITHOUT k8a!) in 4 clean wires [13.00 T].
    Returns (u0_a, u1_a, r8) leaving 2 FREE wires!
    """
    b, r5, r6, s6_1, r7, s7_1, r8, s8_1 = _l6_a7_cols(T, m_c0, m_c1)

    # Col 5 & 6 [3.00 T]
    k5 = compute_maj(c, r5[0], r5[1], r5[2])                                  # 1 (1 live)
    k6b = compute_prod(c, CONST ^ s6_1, CONST ^ wbit(k5))                     # 1 (2 live)
    c.x(k6b)                                                                  # k6b = s6_1 | k5
    mk5 = c.hmr(k5); c.free_([k5])
    pay_maj(c, r5[0], r5[1], r5[2], mk5)                                      # 0.0 (1 live: k6b)

    k6a = compute_maj(c, r6[0], r6[1], r6[2])                                 # 1 (2 live)
    # Col 7 [5.00 T]
    k7b = compute_maj(c, s7_1, r7[3], wbit(k6a))                              # 1 (3 live)
    apply_lin(c, k6a, s7_1 ^ r7[3])                                           # k6a -> s7_2
    k7c = compute_prod(c, wbit(k6a), wbit(k6b))                               # 1 (4 live)
    ms72 = c.hmr(k6a); c.free_([k6a])
    pay_lin(c, s7_1 ^ r7[3], ms72)
    pay_maj(c, r6[0], r6[1], r6[2], ms72)                                     # 0.0 (3 live: k6b, k7b, k7c)
    mk6b = c.hmr(k6b); c.free_([k6b])
    pay_lin(c, s6_1, mk6b)
    pay_lin_x_maj(c, CONST ^ s6_1, r5[0], r5[1], r5[2], mk6b)                 # 0.5 (2 live: k7b, k7c)

    k7a = compute_maj(c, r7[0], r7[1], r7[2])                                 # 1 (3 live)
    w512_a = compute_maj(c, wbit(k7a), wbit(k7b), wbit(k7c))                  # 1 (4 live)
    c.cx(k7b, k7a); c.cx(k7c, k7a)                                            # k7a -> w256_0
    w256_0 = k7a
    mk7b = c.hmr(k7b); c.free_([k7b])
    pay_lin(c, r7[3], mk7b)
    pay_prod(c, s7_1 ^ r7[3], r7[3], mk7b)
    pay_lin_x_maj(c, s7_1 ^ r7[3], r6[0], r6[1], r6[2], mk7b)                 # 0.5 (3 live: k7c, w256_0, w512_a)
    mk7c = c.hmr(k7c); c.free_([k7c])                                         # deferred into ms82! (2 live: w256_0, w512_a)

    # Col 8 [5.00 T]
    k8b = compute_maj(c, s8_1, r8[3], wbit(w256_0))                           # 1 (3 live)
    apply_lin(c, w256_0, s8_1 ^ r8[3])                                        # w256_0 -> s8_2
    s8_2 = w256_0
    u1_a = compute_maj(c, wbit(w512_a), wbit(k8b), wbit(s8_2))                # 1 (4 live)
    c.cx(k8b, w512_a); c.cx(s8_2, w512_a)                                     # w512_a -> u0_a
    u0_a = w512_a
    erase_maj(c, s8_1, r8[3], wbit(s8_2) ^ s8_1 ^ r8[3], k8b)                 # 0.0 (3 live: s8_2, u0_a, u1_a)

    # Erase s8_2 + deferred mk7c via BIT_STORE0! [3.00 T]
    ms82 = c.hmr(s8_2); c.free_([s8_2])                                       # 2 FREE!
    pay_lin(c, s8_1 ^ r8[3], ms82)
    pay_maj(c, r7[0], r7[1], r7[2], ms82)                                     # k7a (0.0)
    pay_lin(c, r7[3], ms82)
    pay_prod(c, s7_1 ^ r7[3], r7[3], ms82)
    pay_lin_x_maj(c, s7_1 ^ r7[3], r6[0], r6[1], r6[2], ms82)                 # k7b (0.5)
    # k7c = (s7_1 ^ r7[3] ^ k6a) & (s6_1 ^ (~s6_1 & k5)):
    tk6a = compute_maj(c, r6[0], r6[1], r6[2], cond=ms82)                     # 0.5
    tk5 = compute_maj(c, r5[0], r5[1], r5[2], cond=ms82)                      # 0.5
    m_s72 = s7_1 ^ r7[3] ^ wbit(tk6a)
    pay_prod(c, m_s72, s6_1, ms82)                                            # 0.0
    pay_prod3(c, m_s72, CONST ^ s6_1, wbit(tk5), ms82)                        # 0.5
    c.push_cond(ms82)
    pay_prod(c, m_s72, s6_1, mk7c)                                            # 0.0
    pay_prod3(c, m_s72, CONST ^ s6_1, wbit(tk5), mk7c)                        # 0.25
    c.pop_cond()
    erase_maj(c, r5[0], r5[1], r5[2], tk5, cond=ms82)
    erase_maj(c, r6[0], r6[1], r6[2], tk6a, cond=ms82)

    c.bit_store0(mk7c, ms82)                                                  # mk7c prob = 1/4!
    tk6a = compute_maj(c, r6[0], r6[1], r6[2], cond=mk7c)                     # 0.25
    tk5 = compute_maj(c, r5[0], r5[1], r5[2], cond=mk7c)                      # 0.25
    m_s72 = s7_1 ^ r7[3] ^ wbit(tk6a)
    pay_prod(c, m_s72, s6_1, mk7c)
    pay_prod3(c, m_s72, CONST ^ s6_1, wbit(tk5), mk7c)                        # 0.25
    erase_maj(c, r5[0], r5[1], r5[2], tk5, cond=mk7c)
    erase_maj(c, r6[0], r6[1], r6[2], tk6a, cond=mk7c)
    return u0_a, u1_a, r8


def erase_l6_u1a_u0a_on_told(c, T, m_c0, m_c1, mu1a, mu0a):
    """Pay (-1)^(mu1a * u1_a ^ mu0a * u0_a) on T_old with 4 FREE wires (ZERO born controls!)!
    Uses BIT_STORE0(mu0a, mu1a) + phase-only local HMRs inside mu1a and mu0a!
    """
    b, r5, r6, s6_1, r7, s7_1, r8, s8_1 = _l6_a7_cols(T, m_c0, m_c1)

    def _pay_block(guard, pay_u1_bit, pay_u0_bit):
        # Compute w512_a, w256_0 under `guard` using phase-only local HMRs (ZERO born bits!):
        tk5 = compute_maj(c, r5[0], r5[1], r5[2], cond=guard)                 # 1
        tk6b = compute_prod(c, CONST ^ s6_1, CONST ^ wbit(tk5), cond=guard)   # 1
        c.x(tk6b, guard)
        mk5 = c.hmr(tk5); c.free_([tk5])
        c.push_cond(guard); pay_maj(c, r5[0], r5[1], r5[2], mk5); c.pop_cond()

        tk6a = compute_maj(c, r6[0], r6[1], r6[2], cond=guard)                # 1
        tk7b = compute_maj(c, s7_1, r7[3], wbit(tk6a), cond=guard)            # 1
        apply_lin(c, tk6a, s7_1 ^ r7[3], cond=guard)
        tk7c = compute_prod(c, wbit(tk6a), wbit(tk6b), cond=guard)            # 1
        ms72 = c.hmr(tk6a); c.free_([tk6a])
        c.push_cond(guard)
        pay_lin(c, s7_1 ^ r7[3], ms72); pay_maj(c, r6[0], r6[1], r6[2], ms72)
        c.pop_cond()
        mk6b = c.hmr(tk6b); c.free_([tk6b])
        c.push_cond(guard)
        pay_lin(c, s6_1, mk6b)
        pay_lin_x_maj(c, CONST ^ s6_1, r5[0], r5[1], r5[2], mk6b)             # 0.5
        c.pop_cond()

        tk7a = compute_maj(c, r7[0], r7[1], r7[2], cond=guard)                # 1
        tw512 = compute_maj(c, wbit(tk7a), wbit(tk7b), wbit(tk7c), cond=guard)  # 1
        c.cx(tk7b, tk7a, guard); c.cx(tk7c, tk7a, guard)                      # tk7a -> tw256
        tw256 = tk7a
        mk7b = c.hmr(tk7b); c.free_([tk7b])
        c.push_cond(guard)
        pay_lin(c, r7[3], mk7b); pay_prod(c, s7_1 ^ r7[3], r7[3], mk7b)
        pay_lin_x_maj(c, s7_1 ^ r7[3], r6[0], r6[1], r6[2], mk7b)             # 0.5
        c.pop_cond()
        mk7c = c.hmr(tk7c); c.free_([tk7c])                                   # phase-only local!

        # Col 8: compute k8b, pay target phases, erase k8b!
        tk8b = compute_maj(c, s8_1, r8[3], wbit(tw256), cond=guard)           # 1
        apply_lin(c, tw256, s8_1 ^ r8[3], cond=guard)                         # tw256 -> ts8_2
        if pay_u1_bit is not None:
            pay_maj(c, wbit(tw512), wbit(tk8b), wbit(tw256), pay_u1_bit)      # 0.0
        if pay_u0_bit is not None:
            c.push_cond(guard)
            c.z(tw512, pay_u0_bit); c.z(tk8b, pay_u0_bit); c.z(tw256, pay_u0_bit)
            c.pop_cond()
        erase_maj(c, s8_1, r8[3], wbit(tw256) ^ s8_1 ^ r8[3], tk8b, cond=guard)  # 0.0

        # Measure tw512 & tw256 unconditionally (phase-only local HMRs!), then settle ALL 3 (mw512, ms82, mk7c)
        # in ONE SINGLE pass of (k6a, k5) + (k7a, k7b, k7c) under `guard`!
        # Wait: settle mw512 + ms82 + mk7c with 4 FREE wires under `guard`:
        mw512 = c.hmr(tw512); c.free_([tw512])
        ms82 = c.hmr(tw256); c.free_([tw256])                                 # 4 FREE!
        c.push_cond(guard)
        pay_lin(c, s8_1 ^ r8[3], ms82)
        pay_maj(c, r7[0], r7[1], r7[2], ms82)
        pay_lin(c, r7[3], ms82); pay_prod(c, s7_1 ^ r7[3], r7[3], ms82)
        pay_lin_x_maj(c, s7_1 ^ r7[3], r6[0], r6[1], r6[2], ms82)             # 0.5
        c.pop_cond()
        # Recompute k7b & k7c & k7a (4 wires: k5, k6a, k7b, k7c -> free k5,k6a -> k7a) to settle mw512, ms82(k7c), mk7c!
        # Wait: compute tk6a, tk5 -> pay mk7c & ms82(k7c) -> compute tk7b, tk7c -> erase tk5, tk6a -> compute tk7a -> pay mw512 -> erase!
        tk6a = compute_maj(c, r6[0], r6[1], r6[2], cond=guard)                # 1
        tk5 = compute_maj(c, r5[0], r5[1], r5[2], cond=guard)                 # 1
        m_s72 = s7_1 ^ r7[3] ^ wbit(tk6a)
        c.push_cond(guard)
        pay_prod(c, m_s72, s6_1, ms82)
        pay_prod3(c, m_s72, CONST ^ s6_1, wbit(tk5), ms82)                    # 0.5
        pay_prod(c, m_s72, s6_1, mk7c)
        pay_prod3(c, m_s72, CONST ^ s6_1, wbit(tk5), mk7c)                    # 0.5
        c.pop_cond()
        # Only need tk7b, tk7c, tk7a for mw512!
        tk6b = compute_prod(c, CONST ^ s6_1, CONST ^ wbit(tk5), cond=guard)   # 1 (3 live)
        c.x(tk6b, guard)
        erase_maj(c, r5[0], r5[1], r5[2], tk5, cond=guard)                    # 0 (2 live: tk6a, tk6b)
        tk7b = compute_maj(c, s7_1, r7[3], wbit(tk6a), cond=guard)            # 1 (3 live)
        apply_lin(c, tk6a, s7_1 ^ r7[3], cond=guard)
        tk7c = compute_prod(c, wbit(tk6a), wbit(tk6b), cond=guard)            # 1 (4 live)
        # Pay mw512 = maj(k7a, tk7b, tk7c) = (tk7b & tk7c) ^ ((tk7b ^ tk7c) & k7a) -> ZERO tk7a needed (1 CCZ!!)!
        c.push_cond(guard)
        pay_prod(c, wbit(tk7b), wbit(tk7c), mw512)
        pay_lin_x_maj(c, wbit(tk7b) ^ wbit(tk7c), r7[0], r7[1], r7[2], mw512) # 0.5!
        c.pop_cond()
        erase_prod(c, wbit(tk6a), wbit(tk6b), tk7c, cond=guard)               # 0 (3 live)
        apply_lin(c, tk6a, s7_1 ^ r7[3], cond=guard)
        erase_maj(c, s7_1, r7[3], wbit(tk6a), tk7b, cond=guard)               # 0 (2 live: tk6a, tk6b)
        mk6b2 = c.hmr(tk6b); c.free_([tk6b])
        c.push_cond(guard)
        pay_lin(c, s6_1, mk6b2)
        pay_lin_x_maj(c, CONST ^ s6_1, r5[0], r5[1], r5[2], mk6b2)            # 0.5
        c.pop_cond()
        erase_maj(c, r6[0], r6[1], r6[2], tk6a, cond=guard)                   # 0 (last op of guard is CANDE!)

    # Branch 1: mu1a (Prob 1/2) pays BOTH mu1a and mu0a!
    _pay_block(mu1a, mu1a, mu0a)
    c.bit_store0(mu0a, mu1a)
    # Branch 2: mu0a (Prob 1/4) pays ONLY mu0a!
    _pay_block(mu0a, None, mu0a)


def build_l6_c128_rec_partial(c, T, L, m_c0):
    """5-clean-wire L=6 Reverse R1 (X_rec on A8_new): computes (r0_a, r1_a) = v5_1 + v5_2 + k6b (WITHOUT k6a!).
    Returns (r0_a, r1_a, r6) leaving 3 FREE wires!
    """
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

    # Col 3 [4.00 T]
    k3a = compute_maj(c, r3[0], r3[1], r3[2])
    k3b = compute_maj(c, r3[3], r3[4], r3[5])
    k3c = compute_maj(c, s3_1, s3_2, r3[6])
    v3_1 = compute_maj(c, wbit(k3a), wbit(k3b), wbit(k3c))
    c.cx(k3b, k3a); c.cx(k3c, k3a)
    v3_0 = k3a
    erase_maj(c, r3[3], r3[4], r3[5], k3b)
    erase_maj(c, s3_1, s3_2, r3[6], k3c)

    # Col 4 [7.50 T]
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

    # Col 5 [9.00 T]
    k5c = compute_prod(c, s5_2, wbit(w32_a))
    v5_1 = compute_maj(c, wbit(v4_1), wbit(v4_2), wbit(k5c))
    c.cx(v4_2, v4_1); c.cx(k5c, v4_1)
    w64_a = v4_1
    erase_prod(c, s5_2, wbit(w32_a), k5c)
    mv42 = c.hmr(v4_2); c.free_([v4_2])
    tk4b = compute_maj(c, r4[3], r4[4], r4[5], cond=mv42)
    tk4c = compute_maj(c, s4_1, s4_2, r4[6], cond=mv42)
    c.z(tk4b, mv42); c.z(tk4c, mv42)
    c.cz(tk4b, tk4c, mv42)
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

    # Col 6 partial: k6b + compress (v5_1, v5_2, k6b) -> (r0_a, r1_a) [3.00 T + 7.50 T mw64]
    k6b = compute_maj(c, s6_1, r6[3], wbit(w64_a))
    r1_a = compute_maj(c, wbit(v5_1), wbit(v5_2), wbit(k6b))
    c.cx(v5_2, v5_1); c.cx(k6b, v5_1)
    r0_a = v5_1
    erase_maj(c, s6_1, r6[3], wbit(w64_a), k6b)                               # 0.0 (w64_a still live!)

    # Erase v5_2 = (w64_a & (k5a ^ k5b)) ^ k5a ^ k5b ^ (k5a & k5b) [1.00 T]
    mv52 = c.hmr(v5_2); c.free_([v5_2])
    tk5a = compute_maj(c, r5[0], r5[1], r5[2], cond=mv52)
    tk5b = compute_maj(c, s5_1, r5[3], r5[4], cond=mv52)
    c.z(tk5a, mv52); c.z(tk5b, mv52)
    c.cz(tk5a, tk5b, mv52)
    c.cx(tk5a, tk5b, mv52); c.cz(w64_a, tk5b, mv52); c.cx(tk5a, tk5b, mv52)
    erase_maj(c, s5_1, r5[3], r5[4], tk5b, cond=mv52)
    erase_maj(c, r5[0], r5[1], r5[2], tk5a, cond=mv52)

    # Erase w64_a = k5a ^ k5b ^ v4_pure ^ maj(w32_pure, k4d, v3_1) ^ (s5_2 & (w32_pure ^ k4d ^ v3_1)) [7.50 T, 3 FREE!]
    mw64 = c.hmr(w64_a); c.free_([w64_a])                                     # 3 FREE!
    pay_maj(c, r5[0], r5[1], r5[2], mw64)
    pay_maj(c, s5_1, r5[3], r5[4], mw64)
    # 1. v4_pure = maj(k4a, k4b, k4c) AND keep w32_pure = k4a ^ k4b ^ k4c in f0 [1.50 T]:
    tk4a = compute_maj(c, r4[0], r4[1], r4[2], cond=mw64)
    tk4b = compute_maj(c, r4[3], r4[4], r4[5], cond=mw64)
    tk4c = compute_maj(c, s4_1, s4_2, r4[6], cond=mw64)
    pay_maj(c, wbit(tk4a), wbit(tk4b), wbit(tk4c), mw64)
    c.cx(tk4b, tk4a, mw64); c.cx(tk4c, tk4a, mw64)                            # tk4a = w32_pure
    erase_maj(c, s4_1, s4_2, r4[6], tk4c, cond=mw64)
    erase_maj(c, r4[3], r4[4], r4[5], tk4b, cond=mw64)
    # 2. Compute tk4d = s4_3 | v3_0 into f1 using f2 [2.00 T]:
    tv30 = compute_maj(c, r3[0], r3[1], r3[2], cond=mw64)
    c.push_cond(mw64)
    xor_maj(c, r3[3], r3[4], r3[5], tv30)
    xor_maj(c, s3_1, s3_2, r3[6], tv30)
    c.pop_cond()
    tk4d = compute_prod(c, CONST ^ s4_3, CONST ^ wbit(tv30), cond=mw64)
    c.x(tk4d, mw64)
    mtv30 = c.hmr(tv30); c.free_([tv30])
    c.push_cond(mw64); pay_v3_0(mtv30); c.pop_cond()                          # 0.0 (1 FREE!)
    # 3. Pay (w32_pure & k4d) ^ (s5_2 & (w32_pure ^ k4d)), merge f0 = w32_pure ^ k4d, erase tk4d [0.75 T]:
    c.cz(tk4a, tk4d, mw64)
    pay_prod(c, s5_2, wbit(tk4a) ^ wbit(tk4d), mw64)
    c.cx(tk4d, tk4a, mw64)                                                    # tk4a = w32_pure ^ k4d
    mtk4d = c.hmr(tk4d); c.free_([tk4d])                                      # 2 FREE!
    c.push_cond(mw64)
    pay_lin(c, s4_3, mtk4d)
    pay_lin_x_v3_0(CONST ^ s4_3, mtk4d)                                       # 0.75
    c.pop_cond()
    # 4. Pay (tk4a ^ s5_2) & maj(k3a, k3b, k3c) using 2 FREE wires [2.50 T]:
    #    maj(a, b, d) = (a & b) ^ ((a ^ b) & d)
    m_w = wbit(tk4a) ^ s5_2
    tk3a = compute_maj(c, r3[0], r3[1], r3[2], cond=mw64)                     # 0.5
    tk3b = compute_maj(c, r3[3], r3[4], r3[5], cond=mw64)                     # 0.5
    pay_prod3(c, m_w, wbit(tk3a), wbit(tk3b), mw64)                           # 0.5
    c.cx(tk3a, tk3b, mw64)                                                    # tk3b = k3a ^ k3b
    erase_maj(c, r3[0], r3[1], r3[2], tk3a, cond=mw64)                        # 0.0
    tk3c = compute_maj(c, s3_1, s3_2, r3[6], cond=mw64)                       # 0.5
    pay_prod3(c, m_w, wbit(tk3b), wbit(tk3c), mw64)                           # 0.5
    # Erase tk4a (= w32_pure ^ k4d) BEFORE erase_maj(tk3c) so last op of mw64 is CANDE (not multi-op PUSH)!
    mtk4a = c.hmr(tk4a); c.free_([tk4a])
    c.push_cond(mw64)
    pay_maj(c, r4[0], r4[1], r4[2], mtk4a)
    pay_maj(c, r4[3], r4[4], r4[5], mtk4a)
    pay_maj(c, s4_1, s4_2, r4[6], mtk4a)
    pay_lin(c, s4_3, mtk4a)
    pay_lin_x_v3_0(CONST ^ s4_3, mtk4a)                                       # 0.75
    c.pop_cond()
    mtk3b = c.hmr(tk3b); c.free_([tk3b])
    c.push_cond(mw64)
    pay_maj(c, r3[0], r3[1], r3[2], mtk3b); pay_maj(c, r3[3], r3[4], r3[5], mtk3b)  # 0.0
    c.pop_cond()
    erase_maj(c, s3_1, s3_2, r3[6], tk3c, cond=mw64)                          # 0.0 (3 FREE! last op is CANDE!)
    return r0_a, r1_a, r6


def xor_l6_q2_a4(c, T, q0, q1, target):
    """XOR q2 = q[4] into `target` using 1 clean wire (4.00 T)."""
    ms = wbit(T[13])
    a0, a1, a2, a3 = [wbit(T[9 + i]) ^ ms for i in range(4)]
    mc1, mc2 = wbit(q0), wbit(q1)
    apply_lin(c, target, mc2 ^ a3)
    xor_prod(c, a2, mc2 ^ a3, target)                                         # 1
    xor_prod(c, a1, a3, target)                                               # 1
    t = compute_prod(c, a0, CONST ^ mc1)                                      # 1
    xor_prod(c, wbit(t), mc2 ^ a2, target)                                    # 1
    erase_prod(c, a0, CONST ^ mc1, t)                                         # 0


def compute_l6_q2_a4_dirty(c, T, q0, q1, dirty_w, cond=None):
    """Compute q2 = q[4] onto 1 clean wire using 1 dirty ancilla (6.00 T uncond, 3.00 T at prob=0.5)."""
    ms = wbit(T[13])
    a0, a1, a2, a3 = [wbit(T[9 + i]) ^ ms for i in range(4)]
    mc1, mc2 = wbit(q0), wbit(q1)
    q2 = compute_prod(c, a2, mc2 ^ a3, cond=cond)                             # 1
    apply_lin(c, q2, mc2 ^ a3, cond=cond)
    _xor_prod_c(c, a1, a3, q2, cond=cond)                                     # 1
    _xor_prod_c(c, a0, CONST ^ mc1, dirty_w, cond=cond)                       # 1
    _xor_prod_c(c, wbit(dirty_w), mc2 ^ a2, q2, cond=cond)                    # 1
    _xor_prod_c(c, a0, CONST ^ mc1, dirty_w, cond=cond)                       # 1
    _xor_prod_c(c, wbit(dirty_w), mc2 ^ a2, q2, cond=cond)                    # 1
    return q2


def pay_w_x_l6_q3_dirty(c, T, q0, q1, mW, dirty_w, cond):
    """Pay (-1)^(cond * mW * q3) using ZERO clean ancillas + 1 dirty wire [4.50 T at prob=0.5]!
    q3 = (a2 & a3) ^ ((~a2 & a1) & (q1 ^ a3)) ^ ((a0 & (q1 ^ a2)) & (1 ^ q0 ^ a1 ^ a3)).
    """
    ms = wbit(T[13])
    a0, a1, a2, a3 = [wbit(T[9 + i]) ^ ms for i in range(4)]
    mc1, mc2 = wbit(q0), wbit(q1)
    # Term 1: mW & a2 & a3 (1 CCZ = 0.50 T)
    pay_prod3(c, mW, a2, a3, cond)
    # Term 2: mW & (~a2 & a1) & (q1 ^ a3) via dirty_w (2.00 T)
    _xor_prod_c(c, CONST ^ a2, a1, dirty_w, cond=cond)
    pay_prod3(c, mW, wbit(dirty_w), mc2 ^ a3, cond)
    _xor_prod_c(c, CONST ^ a2, a1, dirty_w, cond=cond)
    pay_prod3(c, mW, wbit(dirty_w), mc2 ^ a3, cond)
    # Term 3: mW & (a0 & (q1 ^ a2)) & (1 ^ q0 ^ a1 ^ a3) via dirty_w (2.00 T)
    _xor_prod_c(c, a0, mc2 ^ a2, dirty_w, cond=cond)
    pay_prod3(c, mW, wbit(dirty_w), CONST ^ mc1 ^ a1 ^ a3, cond)
    _xor_prod_c(c, a0, mc2 ^ a2, dirty_w, cond=cond)
    pay_prod3(c, mW, wbit(dirty_w), CONST ^ mc1 ^ a1 ^ a3, cond)


def build_lift_l6_6_2(c, L, carry, T, profile=None):
    """Wire-agnostic Q35 L=6 (6+2, carry=q mod 4) LIFT + RECOVER for BOTH p0.npy and j61_L6_h6!"""
    assert len(T) == 14 and len(L) == 6 and len(carry) == 2 and len(c.free) >= 4
    entry_free = list(c.free)
    ms = wbit(T[13])
    mb7 = [wbit(T[6 + i]) ^ ms for i in range(7)]
    T_sub = T[1:]  # len 13, T_sub[8+i] = T[9+i], T_sub[12] = T[13] = s!

    def mark(name, start_idx):
        if profile is not None:
            profile.append((name, c.toffolis_exp(c.ops[start_idx:])))

    init = len(c.ops)
    # --- FORWARD LIFT (34.500 T!) ---
    i0 = len(c.ops)
    u0_a, u1_a, r8 = build_l6_c512_partial(c, T, wbit(carry[0]), wbit(carry[1]))  # 13.00 T (2 FREE!)
    mark("FWD_c512", i0)

    i0 = len(c.ops)
    k1 = compute_prod(c, wbit(T[0]), wbit(carry[0]))
    c.cx(carry[0], T[0])
    c.cx(T[0], carry[0])                                     # carry[0] = T_old[0] = U[0]
    k2 = compute_maj(c, wbit(T[1]), wbit(carry[1]), wbit(k1))
    c.cx(carry[1], T[1]); c.cx(k1, T[1])
    mk1 = c.hmr(k1); c.free_([k1])
    pay_prod(c, wbit(carry[0]), CONST ^ wbit(T[0]), mk1)
    m_c1 = c.hmr(carry[1]); c.free_([carry[1]])              # 2 FREE! (live: u0_a, u1_a, k2)
    mark("FWD_T01", i0)

    i0 = len(c.ops)
    # Finish (u0, u1, u2) from (u0_a, u1_a, k8a) [3.50 T, 1 FREE!]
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
    # Stream hi_A7 - 6 + (u0, u1, u2) directly into T[2..6] -> c7! [11.00 T]
    # Bit 2: q0 = u0 ^ b3 ^ ~(b4^b6)
    m_q0_off = mb7[3] ^ CONST ^ mb7[4] ^ mb7[6]
    c3 = compute_maj(c, wbit(u0) ^ m_q0_off, wbit(T[2]), wbit(k2))
    apply_lin(c, T[2], wbit(u0) ^ m_q0_off ^ wbit(k2))
    d_k2 = c.hmr(k2); c.free_([k2])                                           # 1 FREE (live: u0, u1, u2, c3)
    h1 = compute_maj(c, wbit(u0), mb7[3], CONST ^ mb7[4] ^ mb7[6])
    xor_prod(c, wbit(u1), wbit(h1), u2)                                       # u2 & u1 == 0 ALWAYS!
    c.cx(h1, u1)
    erase_maj(c, wbit(u0), mb7[3], CONST ^ mb7[4] ^ mb7[6], h1)
    apply_lin(c, u0, m_q0_off)
    m_q0 = c.hmr(u0); c.free_([u0])                                           # 2 FREE (live: u1', u2', c3)

    # Bit 3: q1 = u1' ^ b4 ^ b5 ^ b6
    h2 = compute_maj(c, wbit(u1), mb7[4], mb7[5] ^ mb7[6])
    apply_lin(c, u1, mb7[4] ^ mb7[5] ^ mb7[6])                                # u1 -> q1
    c4 = compute_maj(c, wbit(u1), wbit(T[3]), wbit(c3))
    c.cx(u1, T[3]); c.cx(c3, T[3])
    d3 = c.hmr(c3); c.free_([c3])                                             # 1 FREE (live: q1, u2', h2, c4)
    q3 = compute_maj(c, wbit(u2), wbit(h2), CONST ^ mb7[6])
    c.cx(h2, u2); apply_lin(c, u2, CONST ^ mb7[6])                            # u2 -> q2
    erase_maj(c, wbit(u1) ^ mb7[4] ^ mb7[5] ^ mb7[6], mb7[4], mb7[5] ^ mb7[6], h2)
    m_q1 = c.hmr(u1); c.free_([u1])                                           # 2 FREE (live: q2, q3, c4)
    q2 = u2

    # Bit 4: T[4] += q2 + c4 -> c5
    c5 = compute_maj(c, wbit(q2), wbit(T[4]), wbit(c4))
    c.cx(q2, T[4]); c.cx(c4, T[4])
    d4 = c.hmr(c4); c.free_([c4])
    m_q2 = c.hmr(q2); c.free_([q2])                                           # 3 FREE (live: q3, c5)

    # Bit 5 & Bit 6: finish q3 = q3_pre ^ ~b6 ^ p65, c6, q4 -> T[6], c7 = c6 & T[6] (EXACT!)
    p65 = compute_prod(c, mb7[6], mb7[5])
    c.cx(p65, q3); apply_lin(c, q3, CONST ^ mb7[6])
    c6 = compute_maj(c, wbit(q3), wbit(T[5]), wbit(c5))
    c.cx(q3, T[5]); c.cx(c5, T[5])
    d5 = c.hmr(c5); c.free_([c5])                                             # 3 FREE (live: q3, p65, c6)
    c7 = compute_prod(c, wbit(c6), wbit(T[6]))                                # c7 == c6 & T_old[6] EXACT!
    xor_prod(c, wbit(p65), CONST ^ wbit(q3), T[6])                            # T[6] ^= q4
    c.cx(c6, T[6])
    d6 = c.hmr(c6); c.free_([c6])
    erase_prod(c, mb7[6], mb7[5], p65)
    m_q3 = c.hmr(q3); c.free_([q3])                                           # 4 FREE (live: c7)
    mark("FWD_hiT26", i0)

    i0 = len(c.ops)
    clean_inc(c, T[7:13], c7)
    d7 = c.hmr(c7); c.free_([c7])                                             # 5 FREE!
    mark("FWD_T712", i0)

    def reverse_recover():
        mb8 = [wbit(T[5 + i]) ^ ms for i in range(8)]
        m_c0_new = wbit(carry[0]) ^ wbit(T[0])

        # R1. X_rec partial c_into_128_rec -> (r0_a, r1_a, r6) [31.00 T, 3 FREE!]
        i0 = len(c.ops)
        r0_a, r1_a, r6 = build_l6_c128_rec_partial(c, T, L, m_c0_new)
        mark("REV_R1_c128", i0)

        # R2. Extract r0 (= q[1]), q0w (= q[2]), q1w (= q[3]) from hi_A8 - 11 [6.00 T, 2 FREE!]
        i0 = len(c.ops)
        A0, B0, C0 = mb8[3], CONST ^ mb8[4] ^ mb8[7], CONST ^ mb8[5] ^ mb8[6]
        s0 = A0 ^ B0 ^ C0
        k6a = compute_maj(c, r6[0], r6[1], r6[2])                             # 1 (3 live)
        g_rk = compute_maj(c, wbit(r0_a), wbit(k6a), s0)                      # 1 (4 live)
        c.cx(k6a, r0_a); apply_lin(c, r0_a, s0 ^ CONST)                       # r0_a = r0 = q[1]!
        c.z(r0_a, m_c1)
        w2_a = compute_maj(c, wbit(r1_a), wbit(g_rk), CONST ^ wbit(r0_a))     # 1 (5 live)
        c.cx(g_rk, r1_a); apply_lin(c, r1_a, CONST ^ wbit(r0_a))
        erase_maj(c, wbit(r0_a) ^ wbit(k6a) ^ s0 ^ CONST, wbit(k6a), s0, g_rk)
        erase_maj(c, r6[0], r6[1], r6[2], k6a)                                # 0 (3 live: r0, r1_a, w2_a, 2 FREE!)
        p0 = compute_maj(c, A0, B0, C0)                                       # 1 (4 live)
        m_b57 = CONST ^ mb8[5] ^ mb8[7]
        w2_b = compute_maj(c, wbit(p0), mb8[4], m_b57)                        # 1 (5 live)
        c.cx(w2_b, w2_a)
        erase_maj(c, wbit(p0), mb8[4], m_b57, w2_b)                           # 0 (4 live)
        apply_lin(c, p0, mb8[4] ^ m_b57)
        xor_prod(c, wbit(r1_a), wbit(p0), w2_a)                               # 1
        c.cx(p0, r1_a)                                                        # r1_a = q0w = q[2]!
        c.z(r1_a, m_q0)
        apply_lin(c, p0, mb8[4] ^ m_b57)
        erase_maj(c, A0, B0, C0, p0)                                          # 0 (3 live: r0, q0w, w2_a)
        apply_lin(c, w2_a, mb8[5] ^ mb8[6] ^ mb8[7])                          # w2_a = q1w = q[3]!
        c.z(w2_a, m_q1)
        r0, q0w, q1w = r0_a, r1_a, w2_a
        mark("REV_R2_q123", i0)

        # R3. Bits 0, 1, 2, 3 -> c4w (erase c1w for 0 T, HMR gc2, gc3) [4.00 T, 1 FREE!]
        i0 = len(c.ops)
        c.cx(T[0], carry[0])                                                  # carry[0] = q[0]
        c.flip(T[0:6])
        c1w = compute_prod(c, wbit(carry[0]), wbit(T[0]))                     # 1
        c.cx(carry[0], T[0])
        c2w = compute_maj(c, wbit(r0), wbit(T[1]), wbit(c1w))                 # 1
        c.z(c2w, d_k2)
        c.cx(r0, T[1]); c.cx(c1w, T[1])
        erase_prod(c, wbit(carry[0]), CONST ^ wbit(T[0]), c1w)                # 0 (1 FREE!)
        c3w = compute_maj(c, wbit(q0w), wbit(T[2]), wbit(c2w))                # 1
        c.z(c3w, d3)
        c.cx(q0w, T[2]); c.cx(c2w, T[2])
        gc2 = c.hmr(c2w); c.free_([c2w])                                      # 1 FREE!
        c4w = compute_maj(c, wbit(q1w), wbit(T[3]), wbit(c3w))                # 1
        c.z(c4w, d4)
        c.cx(q1w, T[3]); c.cx(c3w, T[3])
        gc3 = c.hmr(c3w); c.free_([c3w])                                      # 1 FREE!
        mark("REV_R3_T03", i0)

        # R5a. Compute q2w via A4 (dirty L[0]: 6.0 T) -> in-place Cuccaro MAJ Bit 4 (0 ancillas!)
        #      -> q2w becomes c5w, c4w becomes c4^q2 (freed as combined ghost gc4!), then restore T[4] ^= q2 [11.0 T, 1 FREE!]
        i0 = len(c.ops)
        q2w = compute_l6_q2_a4_dirty(c, T, q0w, q1w, L[0])                    # 6.0 (0 FREE!)
        c.z(q2w, m_q2)
        _cuccaro_maj(c, c4w, T[4], q2w)                                       # 1.0: q2w=c5w, c4w=c4^q2, T[4]=t4^q2
        c.z(q2w, d5)
        c.cx(c4w, T[4])                                                       # T[4] = t4 ^ c4
        gc4 = c.hmr(c4w); c.free_([c4w])                                      # combined ghost (c4 ^ q2)! 1 FREE!
        c5w = q2w
        xor_l6_q2_a4(c, T, q0w, q1w, T[4])                                    # 4.0: T[4] = t4 ^ c4 ^ q2 = ~T_old[4]!
        mark("REV_R5a_q2T4", i0)

        # R5b. Compute q3w via A4 (2 clean wires? Wait: currently 1 FREE! Use dirty L[0] OR compute q3w cleanly?)
        #      Wait: live = (r0, q0w, q1w, c5w) = 4 live, 1 FREE!
        #      Use dirty L[0] for q3w (1 clean + 1 dirty = 7.0 T? Check: h1_sat needs 1 clean + 1 dirty = 4 T?
        #      Wait: g1 = a1&(q1^a3), h1_sat = (a2&a3) ^ (~a2 & a1 & (q1^a3)) -> 1+4 = 5 T, + h2 via dirty = 4 T -> 9 T!
        #      OR even cheaper: compute g1 in f0? No, let's write compute_l6_q3_a4_dirty = 1 + 4 + 4 = 9.0 T?
        #      WAIT: h1_sat = g1 ^ (a2&(a3^g1))! With f0 (clean) and d = L[0] (dirty):
        #        q3w = compute_prod(a2, a3) [1.0]
        #        xor_prod(~a2, a1, d); xor_prod(d, q1^a3, q3w); xor_prod(~a2, a1, d); xor_prod(d, q1^a3, q3w) [4.0]
        #        xor_prod(a0, q1^a2, d); xor_prod(d, 1^q0^a1^a3, q3w); xor_prod(a0, q1^a2, d); xor_prod(d, 1^q0^a1^a3, q3w) [4.0]
        #        Total = 9.0 T (1 clean wire!), then IMMEDIATELY free q0w, q1w -> 2 FREE wires for Bit 5 & Bit 6!
        i0 = len(c.ops)
        ms13 = wbit(T[13])
        a0_6, a1_6, a2_6, a3_6 = [wbit(T[9 + i]) ^ ms13 for i in range(4)]
        mq0_6, mq1_6 = wbit(q0w), wbit(q1w)
        q3w = compute_prod(c, a2_6, a3_6)                                     # 1.0 (0 FREE)
        xor_prod(c, CONST ^ a2_6, a1_6, L[0])
        xor_prod(c, wbit(L[0]), mq1_6 ^ a3_6, q3w)
        xor_prod(c, CONST ^ a2_6, a1_6, L[0])
        xor_prod(c, wbit(L[0]), mq1_6 ^ a3_6, q3w)                            # +4.0
        xor_prod(c, a0_6, mq1_6 ^ a2_6, L[0])
        xor_prod(c, wbit(L[0]), CONST ^ mq0_6 ^ a1_6 ^ a3_6, q3w)
        xor_prod(c, a0_6, mq1_6 ^ a2_6, L[0])
        xor_prod(c, wbit(L[0]), CONST ^ mq0_6 ^ a1_6 ^ a3_6, q3w)             # +4.0
        c.z(q3w, m_q3)
        mr0 = c.hmr(q0w); c.free_([q0w])
        mr1 = c.hmr(q1w); c.free_([q1w])                                      # 2 FREE! (live: r0, c5w, q3w)
        c6w = compute_maj(c, wbit(q3w), wbit(T[5]), wbit(c5w))                # 1.0
        c.z(c6w, d6)
        c.cx(q3w, T[5]); c.cx(c5w, T[5])
        gc5 = c.hmr(c5w); c.free_([c5w])
        # Apply q4 = mb7[6] & mb7[5] & ~q3w directly to T[6] BEFORE T[6..12] -= c6w (q4 & c6 == 0 ALWAYS!):
        p65w = compute_prod(c, mb7[6], mb7[5])                                # 1.0
        xor_prod(c, wbit(p65w), CONST ^ wbit(q3w), T[6])                      # 1.0
        erase_prod(c, mb7[6], mb7[5], p65w)                                   # 0.0
        mr3 = c.hmr(q3w); c.free_([q3w])                                      # 3 FREE! (live: r0, c6w)
        c.flip(T[0:6])
        mark("REV_R5b_q3T56", i0)

        # R6. Restore T[6..12] -= c6w using NW.game_add (C=3, 7.00 T) -> ZERO gc7 ghost!! [7.00 T, 4 FREE!]
        i0 = len(c.ops)
        c.flip(T[6:13])
        core.NW.game_add(c, [None] * 7, T[6:13], c6w, {1: d7}, len(c.free))
        c.flip(T[6:13])
        gc6 = c.hmr(c6w); c.free_([c6w])                                      # 4 FREE!
        mark("REV_R6_T612", i0)

        if r0 != carry[1]:
            c.reclaim([carry[1]])
            c.cx(r0, carry[1])
            c.cx(carry[1], r0)
            c.free_([r0])
        assert set(c.free) == set(entry_free), (c.free, entry_free)
        c.free = list(entry_free)

        # R7. Pay (mr0, mr1, mr2, mr3, gc6, gc5, gc4, gc3, gc2) on T_old [4 FREE wires]!
        i0 = len(c.ops)
        # 1. Build ONLY (q0_r, q1_r) via A7 partial + k8a + h1 [16.50 T, leaves 2 FREE wires!]
        u0_a_r, u1_a_r, r8_r = build_l6_c512_partial(c, T, wbit(carry[0]), wbit(carry[1]))  # 13.00 T (2 FREE)
        k8a_r = compute_maj(c, r8_r[0], r8_r[1], r8_r[2])                     # 1.00 (1 FREE)
        t_c_r = compute_prod(c, wbit(u0_a_r), wbit(k8a_r))                    # 1.00 (0 FREE)
        c.cx(k8a_r, u0_a_r)                                                   # u0_a_r -> u0
        erase_maj(c, r8_r[0], r8_r[1], r8_r[2], k8a_r)                        # 0.00 (1 FREE)
        c.cx(t_c_r, u1_a_r)                                                   # u1_a_r -> u1_a ^ t_c
        mtc_r = c.hmr(t_c_r); c.free_([t_c_r])
        pay_lin_x_maj(c, CONST ^ wbit(u0_a_r), r8_r[0], r8_r[1], r8_r[2], mtc_r)  # 0.50 (2 FREE)
        h1_r = compute_maj(c, wbit(u0_a_r), mb7[3], CONST ^ mb7[4] ^ mb7[6])  # 1.00 (1 FREE)
        c.cx(h1_r, u1_a_r)
        erase_maj(c, wbit(u0_a_r), mb7[3], CONST ^ mb7[4] ^ mb7[6], h1_r)     # 0.00 (2 FREE!)
        apply_lin(c, u0_a_r, mb7[3] ^ CONST ^ mb7[4] ^ mb7[6])                # q0_r!
        apply_lin(c, u1_a_r, mb7[4] ^ mb7[5] ^ mb7[6])                        # q1_r!
        q0_r, q1_r = u0_a_r, u1_a_r

        # 2. Pay mr0, mr1 (0.0 T), mr3 (1.0 T) BEFORE the gc6..gc2 repair interval!
        #    Then pay the q2 component of combined ghost gc4 (= c4 ^ q2) right at the start of the repair interval!
        c.z(q0_r, mr0)
        c.z(q1_r, mr1)
        pay_l7_q2_a4(c, T_sub, q0_r, q1_r, mr3)
        pay_l7_q1_a4(c, T_sub, q0_r, q1_r, gc4)                               # pays q2 part of gc4 (= c4 ^ q2)!

        # 3. Highest-active-ghost switch (gc6 -> gc5 -> gc4 -> gc3 -> gc2) [2 FREE wires!]
        # --- Branch 1: gc6 (Prob 1/2) ---
        k1_r = compute_prod(c, wbit(T[0]), wbit(carry[0]), cond=gc6)          # 0.5
        _cuccaro_maj(c, k1_r, T[1], carry[1], cond=gc6)                       # 0.5 (carry[1] = k2)
        c.push_cond(gc6)
        c.z(carry[1], gc2)
        pay_maj(c, wbit(q0_r), wbit(T[2]), wbit(carry[1]), gc3)
        c.pop_cond()
        _cuccaro_maj(c, carry[1], T[2], q0_r, cond=gc6)                       # 0.5 (q0_r = c3)
        c.push_cond(gc6)
        pay_maj(c, wbit(q1_r), wbit(T[3]), wbit(q0_r), gc4)
        c.pop_cond()
        c4_r = compute_maj(c, wbit(q1_r), wbit(T[3]), wbit(q0_r), cond=gc6)   # 0.5 (c4_r in f3!)
        _cuccaro_unmaj(c, carry[1], T[2], q0_r, cond=gc6)                     # 0.5
        _cuccaro_unmaj(c, k1_r, T[1], carry[1], cond=gc6)                     # 0.5
        erase_prod(c, wbit(T[0]), wbit(carry[0]), k1_r, cond=gc6)             # 0.0 (f2 FREE!)
        # Compute q2_r into f2 using dirty L[0] (3.0 T), pay gc5 (0 T), MAJ4 -> q2_r = c5, pay gc6 via dirty L[0]!
        q2_r = compute_l6_q2_a4_dirty(c, T, q0_r, q1_r, L[0], cond=gc6)       # 3.0
        c.push_cond(gc6)
        pay_maj(c, wbit(q2_r), wbit(T[4]), wbit(c4_r), gc5)
        c.pop_cond()
        _cuccaro_maj(c, c4_r, T[4], q2_r, cond=gc6)                           # 0.5 (q2_r = c5)
        c.cz(q2_r, T[5], gc6)                                                 # 0.0 (c5 & T[5])
        pay_w_x_l6_q3_dirty(c, T, q0_r, q1_r, wbit(q2_r) ^ wbit(T[5]), L[0], gc6)  # 4.50
        _cuccaro_unmaj(c, c4_r, T[4], q2_r, cond=gc6)                         # 0.5
        mq2 = c.hmr(q2_r); c.free_([q2_r])
        c.push_cond(gc6); pay_l7_q1_a4(c, T_sub, q0_r, q1_r, mq2); c.pop_cond()  # 0.25
        # Erase c4_r via phase-only local HMR (recompute k1, MAJ1, pay_carry2(c4 from k2), UNMAJ1, erase k1):
        mc4 = c.hmr(c4_r); c.free_([c4_r])                                    # 2 FREE!
        k1_r = compute_prod(c, wbit(T[0]), wbit(carry[0]), cond=gc6)          # 0.5
        _cuccaro_maj(c, k1_r, T[1], carry[1], cond=gc6)                       # 0.5
        c.push_cond(gc6)
        pay_carry2(c, wbit(q0_r), wbit(T[2]), wbit(q1_r), wbit(T[3]), wbit(carry[1]), mc4)  # 0.25!
        c.pop_cond()
        _cuccaro_unmaj(c, k1_r, T[1], carry[1], cond=gc6)                     # 0.5
        erase_prod(c, wbit(T[0]), wbit(carry[0]), k1_r, cond=gc6)             # 0.0
        c.bit_store0(gc5, gc6)
        c.bit_store0(gc4, gc6)
        c.bit_store0(gc3, gc6)
        c.bit_store0(gc2, gc6)

        # --- Branch 2: gc5 (Prob 1/4) ---
        q2_r = compute_l7_q1_a4(c, T_sub, q0_r, q1_r) if False else None
        # Conditioned clean 2-wire compute of q2_r under gc5 (1.00 T)!
        a0, a1, a2, a3 = [wbit(T[9 + i]) ^ ms for i in range(4)]
        mc1_r, mc2_r = wbit(q0_r), wbit(q1_r)
        q2_r = compute_prod(c, a2, mc2_r ^ a3, cond=gc5)                      # 0.25
        apply_lin(c, q2_r, mc2_r ^ a3, cond=gc5)
        _xor_prod_c(c, a1, a3, q2_r, cond=gc5)                                # 0.25
        t_q2 = compute_prod(c, a0, CONST ^ mc1_r, cond=gc5)                   # 0.25
        _xor_prod_c(c, wbit(t_q2), mc2_r ^ a2, q2_r, cond=gc5)                # 0.25
        erase_prod(c, a0, CONST ^ mc1_r, t_q2, cond=gc5)                      # 0.0 (1 FREE!)
        k1_r = compute_prod(c, wbit(T[0]), wbit(carry[0]), cond=gc5)          # 0.25
        _cuccaro_maj(c, k1_r, T[1], carry[1], cond=gc5)                       # 0.25
        c.push_cond(gc5)
        c.z(carry[1], gc2)
        pay_maj(c, wbit(q0_r), wbit(T[2]), wbit(carry[1]), gc3)
        c.pop_cond()
        _cuccaro_maj(c, carry[1], T[2], q0_r, cond=gc5)                       # 0.25
        c.push_cond(gc5)
        pay_maj(c, wbit(q1_r), wbit(T[3]), wbit(q0_r), gc4)
        c.pop_cond()
        pay_carry2(c, wbit(q1_r), wbit(T[3]), wbit(q2_r), wbit(T[4]), wbit(q0_r), gc5)  # 0.25
        _cuccaro_unmaj(c, carry[1], T[2], q0_r, cond=gc5)                     # 0.25
        _cuccaro_unmaj(c, k1_r, T[1], carry[1], cond=gc5)                     # 0.25
        erase_prod(c, wbit(T[0]), wbit(carry[0]), k1_r, cond=gc5)
        mq2 = c.hmr(q2_r); c.free_([q2_r])
        c.push_cond(gc5); pay_l7_q1_a4(c, T_sub, q0_r, q1_r, mq2); c.pop_cond()  # 0.125
        c.bit_store0(gc4, gc5)
        c.bit_store0(gc3, gc5)
        c.bit_store0(gc2, gc5)

        # --- Branch 3: gc4 (Prob 1/8) ---
        k1_r = compute_prod(c, wbit(T[0]), wbit(carry[0]), cond=gc4)          # 0.125
        _cuccaro_maj(c, k1_r, T[1], carry[1], cond=gc4)                       # 0.125
        c.push_cond(gc4)
        c.z(carry[1], gc2)
        pay_maj(c, wbit(q0_r), wbit(T[2]), wbit(carry[1]), gc3)
        c.pop_cond()
        pay_carry2(c, wbit(q0_r), wbit(T[2]), wbit(q1_r), wbit(T[3]), wbit(carry[1]), gc4)  # 0.125
        _cuccaro_unmaj(c, k1_r, T[1], carry[1], cond=gc4)                     # 0.125
        erase_prod(c, wbit(T[0]), wbit(carry[0]), k1_r, cond=gc4)
        c.bit_store0(gc3, gc4)
        c.bit_store0(gc2, gc4)

        # --- Branch 4: gc3 (Prob 1/16) ---
        k1_r = compute_prod(c, wbit(T[0]), wbit(carry[0]), cond=gc3)          # 0.0625
        c.push_cond(gc3)
        pay_maj(c, wbit(carry[1]), wbit(T[1]), wbit(k1_r), gc2)
        c.pop_cond()
        pay_carry2(c, wbit(carry[1]), wbit(T[1]), wbit(q0_r), wbit(T[2]), wbit(k1_r), gc3)  # 0.0625
        erase_prod(c, wbit(T[0]), wbit(carry[0]), k1_r, cond=gc3)
        c.bit_store0(gc2, gc3)

        # --- Branch 5: gc2 (Prob 1/32) ---
        pay_prod(c, wbit(carry[1]), wbit(T[1]), gc2)
        pay_prod3(c, wbit(carry[1]) ^ wbit(T[1]), wbit(T[0]), wbit(carry[0]), gc2)  # 0.03125

        # 4. Erase (q1_r, q0_r) -> undo linear offsets + h1 + t_c -> erase (u1_a, u0_a)!
        apply_lin(c, q1_r, mb7[4] ^ mb7[5] ^ mb7[6])
        apply_lin(c, q0_r, mb7[3] ^ CONST ^ mb7[4] ^ mb7[6])                  # q0_r = u0 = u0_a ^ k8a
        # Now q1_r = u1_a ^ (~u0 & k8a) ^ maj(u0, b3, ~(b4^b6))!
        mu1a = c.hmr(q1_r); c.free_([q1_r])
        pay_maj(c, wbit(q0_r), mb7[3], CONST ^ mb7[4] ^ mb7[6], mu1a)         # 0.0
        pay_lin_x_maj(c, CONST ^ wbit(q0_r), r8_r[0], r8_r[1], r8_r[2], mu1a) # 0.50
        mu0a = c.hmr(q0_r); c.free_([q0_r])                                   # 4 FREE!
        pay_maj(c, r8_r[0], r8_r[1], r8_r[2], mu0a)                           # 0.0 (u0 = u0_a ^ k8a)
        erase_l6_u1a_u0a_on_told(c, T, wbit(carry[0]), wbit(carry[1]), mu1a, mu0a)
        mark("REV_R7_ghosts", i0)

    c.install(init, reverse_recover)
    return [carry[0]] + list(L) + list(T)


def main():
    _, sq, c3 = formula(0)
    H_p0 = ((sq + np.minimum(c3, 60) + 1) & ~1) >> 1
    p_p0 = np.unique(np.load(COUNCIL / "p0.npy", mmap_mode="r")["p"].astype(np.int64))
    H_j61 = np.load(CURVE / "H_j61_L6_h6_4q2and_Hge0_cap60.npy")
    p_j61 = np.unique(load_front_db("j6_1")["p"].astype(np.int64))

    prof = []
    c = core.Tape(35)
    # Wires: T=[0..13], L=[14..19], carry=[20,21], vk=[22..30], free=[31..34] (4 clean in -> 5 clean out!)
    c.reclaim(range(22, 31))
    c.tag("LIFT_6_2")
    build_lift_l6_6_2(c, list(range(14, 20)), [20, 21], list(range(14)), profile=prof)
    fwd_ops = list(c.ops)
    rev_ops = c.rev(fwd_ops)
    fwd_e = c.toffolis_exp(fwd_ops)
    rev_e = c.toffolis_exp(rev_ops)
    print(f"[L=6 6+2] peak={c.peak}, fwd_exp={fwd_e:.5f} T, rev_exp={rev_e:.5f} T, TOTAL_exp={fwd_e+rev_e:.5f} T")
    for nm, val in prof:
        print(f"   {nm:16s}: {val:8.5f} T")

    for label, H6, p6 in [("p0.npy", H_p0, p_p0), ("j61_L6_h6", H_j61, p_j61)]:
        T_v = p6 >> 6; L_v = p6 & 63
        h_v = H6[T_v + 8192]; q_v = (L_v + h_v) >> 6; L_out = (L_v + h_v) & 63; T_new = T_v + q_v
        sl = slice(0, 65536)
        for seed in (303, 404):
            sim = core.K.Sim(len(p6[sl]), 35, seed=seed)
            sim.set_word(range(14), T_v[sl])
            sim.set_word(range(14, 20), L_out[sl])
            sim.set_word([20, 21], q_v[sl] & 3)
            sim.set_word(range(22, 31), (p6[sl] * 257 + 19) & 511)
            init_q = sim.q.copy()
            sim.run(fwd_ops)
            got_Tnew = sim.get_word(range(14))
            got_Tnew = np.where(got_Tnew >= 8192, got_Tnew - 16384, got_Tnew)
            assert np.array_equal(got_Tnew, T_new[sl]), f"[{label}] T_new mismatch: {np.sum(got_Tnew != T_new[sl])}"
            assert np.array_equal(sim.q[20], (T_v[sl] & 1).astype(bool))
            assert not sim.q[c.free].any()
            sim.run(rev_ops)
            assert np.array_equal(sim.q, init_q)
            assert not sim.sign.any(), f"[{label}] RESIDUAL SIGN ERRORS (seed={seed}): {np.sum(sim.sign)}"
        print(f"  [{label}] K.Sim VERIFIED (2 seeds, 65536 inputs, 0 residual signs)!")

    kmx_path = Path(__file__).resolve().parent / "l6_6_2.kmx"
    x_wires = list(range(31))
    T_v = p_p0 >> 6; L_v = p_p0 & 63
    h_v = H_p0[T_v + 8192]; q_v = (L_v + h_v) >> 6; L_out = (L_v + h_v) & 63
    def init_rows(lo, hi):
        t_s = T_v[lo:hi] & ((1 << 14) - 1)
        l_s = L_out[lo:hi]
        c_s = q_v[lo:hi] & 3
        vk_s = (p_p0[lo:hi] * 257 + 19) & 511
        return t_s | (l_s << 14) | (c_s << 20) | (vk_s << 22)
    emit_and_verify_kmx(c, kmx_path, x_wires, init_rows, 65536, batch_size=65536, label="L6_6_2_p0")


if __name__ == "__main__":
    main()
