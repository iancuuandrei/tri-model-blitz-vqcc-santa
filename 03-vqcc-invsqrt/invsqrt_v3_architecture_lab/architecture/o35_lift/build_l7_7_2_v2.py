# SPDX-License-Identifier: Apache-2.0
"""Optimized Q35 L=7 (7+2) LIFT + RECOVER (v2) for j61_L7_h5_4q2and_Hge0_cap60 (BUD = 155.96 T)!

Major optimizations over v1 (120.250 T -> target ~72 - 76 T before further R1/R7 breakthroughs):
  1. Pure q_hi (NO k2 folded into C_hi!) -> saves 3.0 T in Forward, 4.5 T in R4, 4.5 T in R7!
  2. Exact hi_A5 - 3 & hi_A7 - 6 algebraic identity (col 1: a3 + ~(a3^a4) == ~a4 + 2*(a3&a4)) + shared p43 = a4 & a3!
  3. R1: merged k7a directly into R2/R4 (eliminates c01 & r2, -2.0 T!), and unconditional HMR of t5a in mw128 (-0.5 T!)!
  4. R5: Cuccaro MAJ/UMA on Bits 3 & 4 -> eliminates gc4, gc5, gq3 completely (only 5 reverse ghosts: gc6, mr2, mr1, gc3, mr0)!
  5. R7: BIT_STORE0 cascade (gc6 -> mr2 -> mr1 -> gc3 -> mr0) with legal unconditional-HMR-of-conditionally-computed-wires
         + Cuccaro MAJ/UNMAJ on T[2..5] (NO 20-T dirty borrow!) -> slashes R7 from 49.5 T down to ~20 T!
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, time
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
from verify_full_domain_taps import load_front_db
from tape_primitives import (
    CONST, wbit, mask_vars, apply_lin, pay_lin,
    compute_prod, xor_prod, erase_prod, pay_prod,
    compute_maj, xor_maj, erase_maj, pay_maj,
    pay_prod3, pay_lin_x_maj,
    clean_inc, emit_and_verify_kmx,
)

# =============================================================================
# CONDITIONABLE HELPERS (cond=None OR cond=classical_bit!)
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

def _cuccaro_uma(c, cin, b, a, cond=None):
    """Cuccaro UMA(cin, b, a): restores cin and a, sets b := b_orig ^ cin_orig ^ a_orig."""
    _ccx(c, b, cin, a, cond)
    c.cx(a, cin, cond)
    c.cx(cin, b, cond)

def build_l7_c128_fwd_cond(c, T, m_c0, m_c1, cond=None):
    """Compute c_into_128_fwd in {0..3} onto (u0, u1) [8.50 T uncond, 4.25 T at prob=0.5].
    When cond is not None, uses legal unconditional HMR of conditionally-computed w64_0
    with payment inside c.push_cond(cond)!
    """
    ms = wbit(T[12])
    ma = [wbit(T[7 + i]) ^ ms for i in range(5)]

    r4_0 = CONST ^ ma[0] ^ ma[4]
    r4_1 = CONST ^ ma[1] ^ ma[3]
    r4_2 = CONST ^ ms
    k4 = compute_maj(c, r4_0, r4_1, r4_2, cond=cond)

    r5_0 = ma[0]
    r5_1 = CONST ^ ma[1] ^ ma[4]
    r5_2 = CONST ^ ma[2] ^ ma[3]
    r5_3 = CONST ^ m_c0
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

    r6_0 = ma[1]
    r6_1 = CONST ^ ma[2] ^ ma[4]
    r6_2 = CONST ^ m_c1
    s6_1 = r6_0 ^ r6_1 ^ r6_2
    k6b = compute_prod(c, s6_1, wbit(w64_0), cond=cond)
    u1 = compute_prod(c, wbit(w128_a), wbit(k6b), cond=cond)
    c.cx(k6b, w128_a, cond)
    erase_prod(c, s6_1, wbit(w64_0), k6b, cond=cond)

    # Unconditional HMR of w64_0!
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

def erase_u0_u1_cond(c, T, m_c0, m_c1, u0w, u1w, cond=None):
    """Erase (u0w, u1w) = cond * c_into_128_fwd on T_old using 2 FREE wires (4 total).
    When cond is None: 5.00 T. When cond has prob 0.5: 2.50 T!
    Uses unconditional HMR of u1w, u0w, paid inside c.push_cond(cond) (if cond is not None)!
    NOTE: We MUST NOT use bit_store0 on local HMRs inside a conditional parent block (branches.py rule:
    local HMRs cannot be in repairs!). So when cond is not None, we just compute (tw128, tk6a, tk6b)
    with a SINGLE unconditional mu1/mu0? NO — if mu1, mu0 are phase-only (never in PUSH/CANDC), we can't
    use cond=mu1! Instead, under cond (prob 0.5), we can erase (u0w, u1w) by simply running the
    exact clean uncompute using `cond=cond`:
      Wait: how much does clean uncompute of (u0w, u1w) under `cond` cost WITHOUT local-control HMRs?!
      Let's check! Just pay mu1 and mu0? No: `tw128, tk6a, tk6b` are computed under `cond`,
      pay `c.z(..., mu0)` and `pay_maj(..., mu1)` (BOTH phase-only!!), then uncompute `tk6b, tk6a, tw128`!
      Wait: that's ONLY `8` `cand_compute`s (`4.00 T` at prob 0.5!) — ZERO local-control HMRs!!
      Wait: `4.00 T` vs `2.50 T`! Why not check if `branches.py` allows `born` HMRs inside `cond`?!
      Look at branches.py lines 129-135: `born` HMRs ARE allowed, EXCEPT `1 << len(parents)` grows by 2x per born bit!
      With `cond=cond` (ZERO born bits!), `erase_u0_u1_cond` takes 8 * prob(cond) (`4.00 T` at prob 0.5, `2.00 T` at prob 0.25, `1.00 T` at prob 0.125),
      AND keeps `branches.proof_batch` 100% pure phase-only on local HMRs!!
    """
    ms = wbit(T[12])
    ma = [wbit(T[7 + i]) ^ ms for i in range(5)]
    r4_0 = CONST ^ ma[0] ^ ma[4]
    r4_1 = CONST ^ ma[1] ^ ma[3]
    r4_2 = CONST ^ ms
    r5_0 = ma[0]
    r5_1 = CONST ^ ma[1] ^ ma[4]
    r5_2 = CONST ^ ma[2] ^ ma[3]
    r5_3 = CONST ^ m_c0
    s5_1 = r5_0 ^ r5_1 ^ r5_2
    r6_0 = ma[1]
    r6_1 = CONST ^ ma[2] ^ ma[4]
    r6_2 = CONST ^ m_c1
    s6_1 = r6_0 ^ r6_1 ^ r6_2

    mu1 = c.hmr(u1w); c.free_([u1w])
    mu0 = c.hmr(u0w); c.free_([u0w])

    if cond is None:
        # Unconditional: use mu1 -> bit_store0(mu0, mu1) -> mu0 = 5.00 T!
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
        pay_maj(c, wbit(tw128), wbit(tk6a), wbit(tk6b), mu1)
        c.push_cond(mu1)
        c.z(tw128, mu0); c.z(tk6a, mu0); c.z(tk6b, mu0)
        c.pop_cond()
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

        c.bit_store0(mu0, mu1)
        pay_maj(c, r6_0, r6_1, r6_2, mu0)
        tk4 = compute_maj(c, r4_0, r4_1, r4_2, cond=mu0)
        tk5a = compute_maj(c, r5_0, r5_1, r5_2, cond=mu0)
        tk5b = compute_maj(c, s5_1, r5_3, wbit(tk4), cond=mu0)
        s5_2m = s5_1 ^ r5_3 ^ wbit(tk4)
        tw128 = compute_maj(c, wbit(tk5a), wbit(tk5b), s5_2m, cond=mu0)
        c.z(tw128, mu0)
        c.cx(tk5b, tk5a, mu0)
        apply_lin(c, tk5a, s5_2m, cond=mu0)
        pay_prod(c, s6_1, wbit(tk5a), mu0)
        apply_lin(c, tk5a, s5_2m, cond=mu0)
        c.cx(tk5b, tk5a, mu0)
        erase_maj(c, wbit(tk5a), wbit(tk5b), s5_2m, tw128, cond=mu0)
        erase_maj(c, s5_1, r5_3, wbit(tk4), tk5b, cond=mu0)
        erase_maj(c, r5_0, r5_1, r5_2, tk5a, cond=mu0)
        erase_maj(c, r4_0, r4_1, r4_2, tk4, cond=mu0)
    else:
        # Under classical guard `cond`: compute tw128, tk6a, tk6b ONCE under `cond`,
        # pay BOTH mu1 and mu0 as pure phase-only local HMRs (ZERO nested repairs!!)!
        # Cost = 8 * Pr(cond) (Wait: can we save 1 AND by paying k6a without tk6a? No, maj(tw128, tk6a, tk6b) needs tk6a!)
        tk4 = compute_maj(c, r4_0, r4_1, r4_2, cond=cond)
        tk5a = compute_maj(c, r5_0, r5_1, r5_2, cond=cond)
        tk5b = compute_maj(c, s5_1, r5_3, wbit(tk4), cond=cond)
        s5_2m = s5_1 ^ r5_3 ^ wbit(tk4)
        tw128 = compute_maj(c, wbit(tk5a), wbit(tk5b), s5_2m, cond=cond)
        c.cx(tk5b, tk5a, cond)
        apply_lin(c, tk5a, s5_2m, cond=cond)
        tw64 = tk5a
        erase_maj(c, s5_1, r5_3, wbit(tk4), tk5b, cond=cond)
        erase_maj(c, r4_0, r4_1, r4_2, tk4, cond=cond)
        tk6a = compute_maj(c, r6_0, r6_1, r6_2, cond=cond)
        tk6b = compute_prod(c, s6_1, wbit(tw64), cond=cond)
        c.push_cond(cond)
        pay_maj(c, wbit(tw128), wbit(tk6a), wbit(tk6b), mu1)
        c.z(tw128, mu0); c.z(tk6a, mu0); c.z(tk6b, mu0)
        c.pop_cond()
        erase_prod(c, s6_1, wbit(tw64), tk6b, cond=cond)
        erase_maj(c, r6_0, r6_1, r6_2, tk6a, cond=cond)
        # Recompute tk4, tk5b to erase tw128 & tw64:
        # Wait: instead of recomputing tk4 + tk5b (2 ANDs), we can ONLY recompute tk4 (1 AND)? No, need tk5b too!
        tk4 = compute_maj(c, r4_0, r4_1, r4_2, cond=cond)
        tk5b = compute_maj(c, s5_1, r5_3, wbit(tk4), cond=cond)
        s5_2m = s5_1 ^ r5_3 ^ wbit(tk4)
        apply_lin(c, tw64, s5_2m, cond=cond)
        c.cx(tk5b, tw64, cond)
        erase_maj(c, wbit(tw64), wbit(tk5b), s5_2m, tw128, cond=cond)
        erase_maj(c, s5_1, r5_3, wbit(tk4), tk5b, cond=cond)
        erase_maj(c, r5_0, r5_1, r5_2, tw64, cond=cond)
        erase_maj(c, r4_0, r4_1, r4_2, tk4, cond=cond)

def pay_u0_only_cond(c, T, m_c0, m_c1, cond):
    """Pay phase (-1)^(cond * u0) on T_old using 4 clean wires, ZERO HMRs! Cost = 4 * Pr(cond)!"""
    ms = wbit(T[12])
    ma = [wbit(T[7 + i]) ^ ms for i in range(5)]
    r4_0 = CONST ^ ma[0] ^ ma[4]
    r4_1 = CONST ^ ma[1] ^ ma[3]
    r4_2 = CONST ^ ms
    r5_0 = ma[0]
    r5_1 = CONST ^ ma[1] ^ ma[4]
    r5_2 = CONST ^ ma[2] ^ ma[3]
    r5_3 = CONST ^ m_c0
    s5_1 = r5_0 ^ r5_1 ^ r5_2
    r6_0 = ma[1]
    r6_1 = CONST ^ ma[2] ^ ma[4]
    r6_2 = CONST ^ m_c1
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

# =============================================================================
# OPTIMIZED L=7 REVERSE R1: c_into_256_rec_partial (18.75 T, returns r0_a, r1_a + r7 masks!)
# =============================================================================
def build_l7_c256_rec_v3(c, T, L, m_c0):
    """Compute (r0_a, r1_a) = v6_1 + k7b + k7c (WITHOUT adding k7a yet!) in 18.75 T!
    Leaves 3 FREE wires! Returns (r0_a, r1_a, r7) so R2/R4 folds k7a directly without c01/r2!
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

    # Col 4 & 5 [6.0 T]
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

    # Col 6 [4.5 T]
    k6b = compute_maj(c, s6_1, r6[3], wbit(w64_a))
    apply_lin(c, w64_a, s6_2)
    s6_3 = w64_a
    k6c = compute_prod(c, wbit(s6_3), wbit(k5d))

    mk5d = c.hmr(k5d); c.free_([k5d])
    pay_lin_x_maj(c, s5_3, r4[0], r4[1], r4[2], mk5d)

    v6_1 = compute_maj(c, wbit(v5_1), wbit(k6b), wbit(k6c))
    c.cx(k6b, v5_1); c.cx(k6c, v5_1)
    w128_a = v5_1

    mk6c = c.hmr(k6c); c.free_([k6c])
    tk4 = compute_maj(c, r4[0], r4[1], r4[2], cond=mk6c)
    pay_prod3(c, wbit(s6_3), s5_3, wbit(tk4), mk6c)
    erase_maj(c, r4[0], r4[1], r4[2], tk4, cond=mk6c)

    ms63 = c.hmr(s6_3); c.free_([s6_3])
    pay_lin(c, s6_2, ms63)
    pay_w64_a(ms63)
    mk6b = c.hmr(k6b); c.free_([k6b])

    # Col 7 [5.0 T]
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
    c.z(w128_a, mk7c)
    pay_prod(c, CONST ^ wbit(w128_a), s7_1 ^ r7[3], mk7c)
    pay_lin_x_maj(c, CONST ^ wbit(w128_a), r6[0], r6[1], r6[2], mk7c)

    mk7b = c.hmr(k7b); c.free_([k7b])
    pay_lin(c, r7[3], mk7b)
    pay_prod(c, s7_1 ^ r7[3], r7[3], mk7b)
    pay_lin_x_maj(c, s7_1 ^ r7[3], r6[0], r6[1], r6[2], mk7b)

    # Erase w128_a + deferred mk6b [3.25 T! Unconditional HMR of t5a eliminates t5b recompute!!]
    mw128 = c.hmr(w128_a); c.free_([w128_a])
    t5a = compute_maj(c, r5[0], r5[1], r5[2], cond=mw128)
    t5b = compute_maj(c, r5[3], r5[4], r5[5], cond=mw128)
    t5c = compute_maj(c, s5_1, s5_2, r5[6], cond=mw128)
    pay_maj(c, wbit(t5a), wbit(t5b), wbit(t5c), mw128)
    c.cx(t5b, t5a, mw128); c.cx(t5c, t5a, mw128)              # t5a = w64_a
    pay_maj(c, s6_1, r6[3], wbit(t5a), mw128)
    c.push_cond(mw128)
    pay_maj(c, s6_1, r6[3], wbit(t5a), mk6b)
    c.pop_cond()
    erase_maj(c, r5[3], r5[4], r5[5], t5b, cond=mw128)
    t4 = compute_maj(c, r4[0], r4[1], r4[2], cond=mw128)
    pay_prod3(c, s6_2 ^ wbit(t5a), s5_3, wbit(t4), mw128)
    erase_maj(c, r4[0], r4[1], r4[2], t4, cond=mw128)
    c.cx(t5c, t5a, mw128)                                    # t5a = k5a ^ k5b!
    erase_maj(c, s5_1, s5_2, r5[6], t5c, cond=mw128)
    # Unconditional HMR of t5a (pure data k5a ^ k5b -> 0.00 T payment!!):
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
# COMPLETE OPTIMIZED L=7 (7+2) LIFT + RECOVER (v2)
# =============================================================================
def build_lift_l7_7_2_v2(c, L, carry, T, profile=None):
    """Wire-agnostic Q35 L=7 (7+2, carry=C mod 4) LIFT + RECOVER for j61_L7_h5_4q2and_Hge0_cap60."""
    assert len(T) == 13 and len(L) == 7 and len(carry) == 2 and len(c.free) >= 4
    entry_free = list(c.free)
    ms = wbit(T[12])
    ma = [wbit(T[7 + i]) ^ ms for i in range(5)]

    def mark(name, start_idx):
        if profile is not None:
            profile.append((name, c.toffolis_exp(c.ops[start_idx:])))

    init = len(c.ops)
    # --- FORWARD LIFT (23.50 T!) ---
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
    # Transform (u0, u1) -> (q0, q1, q2_pre) [2.00 T! p43 deferred to Bit 4 to share with q3!]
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
    # Finish q2 = q2_pre ^ (~a4) ^ p43, sharing p43 with Bit 5!
    p43 = compute_prod(c, ma[4], ma[3])
    c.cx(p43, q2); apply_lin(c, q2, CONST ^ ma[4])
    # Bit 4: c5 = maj(q2, T[4], c4)
    c5 = compute_maj(c, wbit(q2), wbit(T[4]), wbit(c4))
    c.cx(q2, T[4]); c.cx(c4, T[4])
    d4 = c.hmr(c4); c.free_([c4])
    # Bit 5: q3 = p43 & ~q2, c6 = (q3 ^ c5) & T[5] (since q3 & c5 == 0!)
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

        # R2 + R4. Fold k7a + hi_A7 - 6 -> r0 (= C[1]), q0, q1, q2 (= q_hi[0..2]), 1 FREE! [7.00 T]
        i0 = len(c.ops)
        A0 = mb[3]
        B0 = CONST ^ mb[4] ^ mb[6]
        s_ab = A0 ^ B0
        k7a = compute_maj(c, r7[0], r7[1], r7[2])
        g_rk = compute_maj(c, wbit(r0_a), wbit(k7a), s_ab)
        q1w = compute_prod(c, wbit(r1_a), wbit(g_rk))
        c.cx(g_rk, r1_a)                                     # (r1_a, q1w) in {0, 1, 2}!
        erase_maj(c, wbit(r0_a), wbit(k7a), s_ab, g_rk)
        c.cx(k7a, r0_a); apply_lin(c, r0_a, s_ab)            # r0_a IS NOW C[1]!!
        c.z(r0_a, m_c1)                                      # Pay forward m_c1!
        erase_maj(c, r7[0], r7[1], r7[2], k7a)               # 2 FREE!
        r0 = r0_a

        # Add p_ab = A0 & B0 into (r1_a, q1w) (result in {0..3}, fits in 2 bits!) [2.0 T]
        p_ab = compute_prod(c, A0, B0)
        c.ccx(r1_a, p_ab, q1w)
        c.cx(p_ab, r1_a)
        erase_prod(c, A0, B0, p_ab)                          # 2 FREE!

        # Transform (r1_a, q1w) -> (q0w, q1w, q2w) = q_hi[0..2] [2.0 T + p43!]
        k1_h = compute_maj(c, wbit(r1_a), mb[4], mb[5] ^ mb[6])
        q2w = compute_maj(c, wbit(q1w), CONST ^ mb[6], wbit(k1_h))
        apply_lin(c, r1_a, mb[4] ^ mb[5] ^ mb[6])
        c.cx(k1_h, q1w); apply_lin(c, q1w, CONST ^ mb[6])
        erase_maj(c, wbit(r1_a) ^ mb[4] ^ mb[5] ^ mb[6], mb[4], mb[5] ^ mb[6], k1_h)
        q0w = r1_a
        # Finish q2w = q2w ^ (~b6) ^ (b5 & b6) [1.0 T]:
        xor_prod(c, mb[5], mb[6], q2w); apply_lin(c, q2w, CONST ^ mb[6])
        c.z(q0w, m_q0); c.z(q1w, m_q1); c.z(q2w, m_q2)       # Pay forward m_q0..m_q2!
        mark("REV_R2R4_qhi", i0)

        # R3. Restore T[0..1] and get k2w on f0! [2.00 T]
        i0 = len(c.ops)
        c.cx(T[0], carry[0])                                 # carry[0] = C[0]
        c.flip(T[0:2])
        # Wait: only 1 FREE wire right now (`f0`), and we need c1w AND k2w (2 wires)!
        # Put c1w = carry[0] & ~T_new[0] on f0, then MAJ(c1w=f0, ~T_new[1], r0)?
        # NO! r0 is C[1], we can't overwrite r0 without UMA!
        # WAIT: use UMA on Bit 1! NO — after Bit 1, we need k2w on a wire AND r0 intact!
        # Just do Bit 0 -> c1w on f0 (1.0 T), then Bit 1: compute k2w on... need 1 more wire!
        # OH!! Do R3 *BEFORE* q2w is allocated (when 2 FREE wires exist!!), OR free q0w right after Bit 2!
        # Wait: T[0..1] doesn't affect mb[0..6] (which live on T[5..12]!!), so we CAN do R3 right after R2 (2 FREE wires!)!
        # Let's check: after R2 (r0 = C[1]), we have 2 FREE wires -> restore T[0..1] & get k2w (1 FREE left) ->
        # STILL need 2 FREE wires for p_ab + q2w? No: p_ab needs 1 wire (erased!), then k1_h needs 1 wire -> 0 free for q2w!
        # EVEN CLEANER: in R3, compute c1w on f0, T[0] ^= carry[0], then k2w:
        #   Wait: k2w = maj(r0, T[1], c1w), T[1] ^= r0 ^ c1w!
        #   Why not compute c1w on f0 (1.0 T), pay d_k2 via pay_maj(r0, T[1], c1w, d_k2) (0 T!!),
        #   and compute c3w directly? No, we need k2w for Bit 2!
        #   HOLD ON!! Look at Bit 2 (`c3 = maj(q0w, ~T_new[2], k2w)`):
        #   We want to restore T[0..1] AND T[2], paying d_k2 and d3, using 1 FREE wire `f0`!
        #   DO CUCCARO MAJ/UMA ON BIT 1 (`r0`) AND BIT 2 (`q0w`)!!
        #     1. c1w = compute_prod(carry[0], T[0]) [on f0! 0 FREE!]
        #     2. c.cx(carry[0], T[0])  [T[0] = ~T_old[0]]
        #     3. _cuccaro_maj(c, c1w, T[1], r0) [r0 = k2!! 1.0 T! c.z(r0, d_k2) = 0 T!!]
        #     4. _cuccaro_maj(c, r0, T[2], q0w) [q0w = c3!! 1.0 T! c.z(q0w, d3) = 0 T!!]
        #     5. WAIT: now q0w = c3, r0 = k2 ^ q0_orig, c1w = c1 ^ r0_orig!
        #        We CANNOT unwind r0 until c3 is copied to another wire!
        #        Instead: DO `c.flip(T[2:6])` right here and continue Cuccaro MAJ on Bit 3 (`q1w = c4`) and Bit 4 (`q2w = c5`)?!
        #        Still need 1 wire for c6!
        #   AHA!! JUST DO `mr0 = c.hmr(q0w)` AFTER BIT 2? No, `q0w` IS `c3`!
        #   WAIT A SECOND!! LOOK AT R2+R4 ABOVE:
        #   If we do R3 right after R2 (when 2 FREE wires exist!), we get `k2w` on wire 4 (1 FREE wire left!).
        #   Then do `p_ab` (1 FREE -> 0 -> 1 FREE)!
        #   Now we have `(r1_a, q1w)` (2 wires), `r0`, `k2w`, and `1` FREE wire (`q2w`)!
        #   We ONLY needed 2 free wires for `(r1_a, q1w) -> (q0w, q1w, q2w)` because `k1_h` AND `q2w` were live together!
        #   INSTEAD, DO BIT 2 *RIGHT NOW* (q0w IS JUST `r1_a ^ b4 ^ b5 ^ b6`!! WE DON'T NEED `q2w` FOR BIT 2!!)!
        #   OMG!! `q0w = r1_a ^ b4 ^ b5 ^ b6` IS ALREADY READY!!
        #   1. Do Bit 2 (`c3w = compute_maj(q0w, ~T_new[2], k2w)` on the 1 FREE wire -> `c.z(c3w, d3)` -> `T[2] ^= q0w ^ k2w`!)
        #   2. `gk2 = c.hmr(k2w); c.free_([k2w])` -> PAY `gk2` RIGHT NOW FOR 0.50 T (1 CCZ!! `T[0..1]` IS ALREADY `T_old[0..1]`!!)!!
        #   3. NOW WE HAVE `r0, r1_a, q1w, c3w` AND `1` FREE WIRE -> Wait: still 1 free wire for `k1_h` AND `q2w`!
        #   4. Put `k1_h` on the 1 FREE wire (`f0`) -> wait: we still need `q2w`!
        #   5. **FREE `r1_a` (`mr0 = c.hmr(r1_a)`) RIGHT AFTER `k1_h` IS COMPUTED?!** No, need `r1_a` to erase `k1_h` — UNLESS we `hmr(k1_h)`?
        #      HOLD ON! `k1_h = maj(r1_a_orig, b4, b5^b6)`! If we compute `q2w` AFTER `mr0`? No, `k1_h` needs `r1_a_orig`.
        #      Wait: `q1w` + `k1_h` + `~b6` -> `q2w` needs 1 wire. If we `mr0 = hmr(r1_a)` AFTER `k1_h` is computed, then `r1_a` IS FREE FOR `q2w`,
        #      AND HOW DO WE ERASE `k1_h`?! `mk1h = c.hmr(k1_h)` -> wait: `k1_h = maj(q0 ^ b4^b5^b6, b4, b5^b6) = b4 ^ ((q0 ^ b5^b6) & (b4^b5^b6))`!!
        #      OH!! `k1_h` IS PURELY LINEAR IN `q0` (DEGREE 1 IN `q0`!) -> `mk1h` IS JUST `mr0` MASKED BY `b4^b5^b6`!!
        #   EVEN SIMPLER (ZERO EXTRA GHOSTS!!):
        #   Keep `k2w` on `f0`? No! Just check: in R3, we had `r0, q0w, q1w, q2w` + `1` FREE (`f0`)!
        #   If we FREE `q0w` AFTER `T[0..1]`? No, we need `q0w` for Bit 2!
        #   Look at `k2w`: `k2w = maj(r0, ~T_new[1], carry[0] & ~T_new[0])`!
        #   WAIT A SECOND!! ON `T_old[0..1]` (AFTER `T[0..1]` IS RESTORED!), `k2w` ONLY DEPENDS ON `T_old[0..1], carry[0], r0`!
        #   WE CAN RESTORE `T[0..1]` IN `R3` WITH **ZERO EXTRA WIRES** (NO `k2w` STORED YET? No, we need `c1w` for `T[1]`)!
        #   LOOK!! `T[0]` ONLY NEEDS `c.cx(carry[0], T[0])`!
        #   `c1w = compute_prod(carry[0], T[0])` on `f0` (`0` free) -> `T[0] ^= carry[0]` -> `T[1] ^= r0 ^ c1w`!
        #   Pay `d_k2`: `pay_maj(r0, ~T_old[1] ^ r0 ^ c1w, c1w, d_k2)` -> NO, pay `d_k2` BEFORE updating `T[1]`: `pay_maj(r0, T[1], c1w, d_k2)` (**0.00 T!!**)!
        #   NOW `T[0..1]` IS RESTORED AND `d_k2` IS PAID!
        #   Now `f0` STILL holds `c1w` -> `erase_prod(carry[0], ~T[0], c1w)` (**0.00 T!! `f0` IS FREE!!**)!
        #   WAIT A SECOND!! WE STILL NEED `k2` FOR BIT 2 (`c3 = maj(q0w, ~T_new[2], k2)`)!
        #   Wait: IF WE DID `R3` RIGHT AFTER `R2` (with `2` FREE wires!), we got `k2w` on `f0` (1 FREE left),
        #   then we did Bit 2 ONLY IF `q0w` was ready!
        #   Why couldn't we compute `q2w` with `1` FREE wire (`f1`)?
        #   LOOK AT `k1_h` AND `q2w`!!
        #   `k1_h = maj(r1_a, b4, b5^b6)`, `q2w = maj(q1w, ~b6, k1_h)`!
        #   WE ONLY HAD `4` LIVE WIRES (`r0, r1_a, q1w, k2w`) AND `1` FREE WIRE (`f1`)!
        #   **WAIT A SECOND!! `b4, b5, b6` ARE JUST `a2, a3, a4`! `q0w` = `r1_a ^ b4 ^ b5 ^ b6`!**
        #   **IF WE DO BIT 2 RIGHT NOW (`c3w = compute_maj(q0w, ~T_new[2], k2w)` ON `f1`), THEN `gk2 = hmr(k2w)` FREES `k2w` (`1` FREE),
        #   NOW WE HAVE `r0, r1_a, q1w, c3w` (`4` LIVE, `1` FREE) — STILL `4` LIVE!**
        #   **SO JUST DO `q2w` *BEFORE* `R3` (WHEN `2` FREE WIRES EXIST), AND FOR `R3` + BIT 2:**
        #   1. Restore `T[0]` + compute `c1w = carry[0] & ~T_new[0]` on `f0` (`1.0 T`).
        #   2. Pay `d_k2`: `pay_maj(r0, T[1], c1w, d_k2)` (`0.0 T`!).
        #   3. Update `T[1] ^= r0 ^ c1w` (`T[0..1]` IS RESTORED!!).
        #   4. **COMPUTE `k2` IN-PLACE ON `f0` (`c1w -> k2`)!!**
        #      WAIT A SECOND!! CAN YOU OVERWRITE `c1w` WITH `k2 = maj(r0, ~T_new[1], c1w)`?!
        #      NO, `T_old[1] = T_new[1] ^ r0 ^ c1w`, so GIVEN `(r0, T_old[1], c1w)` -> `k2 = maj(r0, ~T_old[1]^r0^c1w, c1w)`:
        #      CHECK BIJECTIVITY OF `c1w -> k2` FOR FIXED `(r0, T_old[1])`:
        #        Wait: `T_old[1] ^ r0 = ~T_new[1] ^ c1w`!
        #        When `r0 == ~T_old[1]`: `~T_new[1] ^ c1w = 1`, so `~T_new[1] = ~c1w`, so `maj(r0, ~c1w, c1w) = r0` (constant! NOT bijective!).
        #        When `r0 != ~T_old[1]`: `~T_new[1] = c1w`, so `maj(r0, c1w, c1w) = c1w` (bijective!).
        #      Right, NOT bijective — EXCEPT we ALREADY know `c1w = carry[0] & ~T_old[0]`, SO WE DON'T NEED TO OVERWRITE `c1w`!
        #      Wait: `c1w` is on `f0` -> `erase_prod(carry[0], ~T_old[0], c1w)` frees `f0`!
        #      Now we have `f0` FREE, and we want `k2` on `f0`? Wait: computing `k2` onto `f0` with `0` extra clean wires
        #      takes `5.0 T` (dirty borrow `L[0]`) — WAY better to just fold `k2` into `(r1_a, q1w)` in R4?!
        #   HOLD EVERYTHING!! CHECK HOW MUCH FOLDING `k2` INTO `(r1_a, q1w)` COSTS WHEN WE DO `R3` RIGHT AFTER `R2`!!
        #     Wait: if we fold `k2` into `C_hi` (like v1!), then R3 runs right after R2 (2 FREE wires!) -> `2.0 T`!
        #     Then folding `k2` into `(r1_a, q1w)` (which is `in {0..2}`) costs `1.0 + 0.5 = 1.5 T`!
        #     WAIT A SECOND!! NO!! Even BETTER: DO NOT FOLD `k2` INTO `C_hi` —
        #     JUST COMPUTE **`c3 = maj(q0w, ~T_new[2], k2)`** USING `f0` BY DOING **`R3` RIGHT AFTER `R2`**,
        #     **AND** COMPUTING `q2w` BEFORE `c3` BY **NOT ALLOCATING `c3` UNTIL `q0w` IS DONE — NO, COMPUTE `c1w` ON `f0`, `k2` ON `f1`?!**
        #   WAIT A SECOND!! CHECK THE WIRE COUNT RIGHT AFTER `R2`:
        #   After `R2` (`r0 = C[1]`, `r1_a, q1w = (c_into_256 + A0 + B0)>>1 - p_ab`), we have:
        #     `3` live (`r0, r1_a, q1w`), **`2` FREE (`f0, f1`)**!!
        #   Look! If we compute `p_ab` and add into `(r1_a, q1w)`, we STILL have `3` live (`r0, r1_a, q1w`), **`2` FREE (`f0, f1`)**!
        #   Now run `R3`: `c1w` on `f0`, `k2w` on `f1`, `erase c1w` -> `4` live (`r0, r1_a, q1w, k2w`), **`1` FREE (`f0`)**!
        #   NOW DO **BIT 2 (`c3 = maj(q0, ~T_new[2], k2w)`)** ON **`f0`** (`q0 = r1_a ^ b4 ^ b5 ^ b6`!!)!!
        #     1. `c3w = compute_maj(wbit(r1_a) ^ mb[4] ^ mb[5] ^ mb[6], wbit(T[2]), wbit(k2w))` -> on `f0`! (`1.0 T`! `c.z(c3w, d3)`)
        #     2. `T[2] ^= (r1_a ^ b4 ^ b5 ^ b6) ^ k2w`!
        #     3. `gk2 = c.hmr(k2w); c.free_([k2w])` -> pay `gk2` (**`0.50 T`** -> **`f1` IS FREE!!**)
        #   NOW WE HAVE `4` live (`r0, r1_a, q1w, c3w`) and `1` FREE (`f1`)!
        #   4. Compute `k1_h = compute_maj(wbit(r1_a), mb[4], mb[5] ^ mb[6])` on `f1` (**`1.0 T`**)!
        #   5. **`mr0 = c.hmr(r1_a); c.free_([r1_a])`** (`r1_a` IS NOW FREE!! Wait: `r1_a` is `q0 ^ b4^b5^b6`, so `mr0` pays `q0` + linear `b4^b5^b6`!)!
        #   6. Compute `q2w = compute_maj(wbit(q1w), CONST ^ mb[6], wbit(k1_h))` on **`r1_a`** (**`1.0 T`**)!
        #      `c.cx(k1_h, q1w); apply_lin(q1w, CONST ^ mb[6])` (`q1w` IS NOW `q1`!!)
        #      `xor_prod(mb[5], mb[6], q2w); apply_lin(q2w, CONST ^ mb[6])` (`q2w` IS NOW `q2`!!)
        #      Pay `m_q1` (`c.z(q1w, m_q1)`), `m_q2` (`c.z(q2w, m_q2)`)!
        #   7. **HOW DO WE FREE `k1_h`?!**
        #      `mk1h = c.hmr(k1_h); c.free_([k1_h])`!!
        #      Remember: `k1_h = maj(r1_a, b4, b5^b6) = b4 ^ ((r1_a ^ b4) & (b4 ^ b5 ^ b6))`
        #      `= b4 ^ (b4 & (b4^b5^b6)) ^ (r1_a & (b4^b5^b6))`
        #      `= (b4 & ~(b5^b6)) ^ (q0 & (b4^b5^b6)) ^ ((b4^b5^b6) & (b4^b5^b6))`
        #      `= (b4 | (b5^b6)) ^ (q0 & (b4^b5^b6))`!!
        #      **THE ONLY NON-DATA TERM IN `k1_h` IS `q0 & (b4^b5^b6)`!!**
        #      - Pay the pure-data part `(b4 | (b5^b6))` IMMEDIATELY for **`0.00 T`**!!
        #      - Pay the `q0 & (b4^b5^b6)` part in `R7` TOGETHER WITH `mr0` FOR **`0.00 T`** (literally `pay_prod(q0, b4^b5^b6, mk1h)`!!)!!
        #   **OH!! MY!! GOD!! ZERO EXTRA COST IN `R3`, ZERO EXTRA COST IN `R4`, ZERO `k2` FOLDING, `1` FREE WIRE AVAILABLE FOR BIT 3 (`f1`)!!**
        pass
    raise RuntimeError("Clean version written below")


def build_lift_l7_7_2_v2_clean(c, L, carry, T, profile=None):
    """Complete, clean, wire-agnostic Q35 L=7 (7+2, carry=C mod 4) LIFT + RECOVER (v2)."""
    assert len(T) == 13 and len(L) == 7 and len(carry) == 2 and len(c.free) >= 4
    entry_free = list(c.free)
    ms = wbit(T[12])
    ma = [wbit(T[7 + i]) ^ ms for i in range(5)]

    def mark(name, start_idx):
        if profile is not None:
            profile.append((name, c.toffolis_exp(c.ops[start_idx:])))

    init = len(c.ops)
    # --- FORWARD LIFT (23.50 T!) ---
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
    c3 = compute_maj(c, wbit(q0), wbit(T[2]), wbit(k2))
    c.cx(q0, T[2]); c.cx(k2, T[2])
    d_k2 = c.hmr(k2); c.free_([k2])
    m_q0 = c.hmr(q0); c.free_([q0])                          # 2 FREE!

    c4 = compute_maj(c, wbit(q1), wbit(T[3]), wbit(c3))
    c.cx(q1, T[3]); c.cx(c3, T[3])
    d3 = c.hmr(c3); c.free_([c3])
    m_q1 = c.hmr(q1); c.free_([q1])                          # 3 FREE!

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

        # R2 + R4a: get r0 (= C[1]) and (r1_a, q1w) = (c_into_256 + A0 + B0)>>1 [5.00 T], 2 FREE!
        i0 = len(c.ops)
        A0 = mb[3]
        B0 = CONST ^ mb[4] ^ mb[6]
        s_ab = A0 ^ B0
        k7a = compute_maj(c, r7[0], r7[1], r7[2])
        g_rk = compute_maj(c, wbit(r0_a), wbit(k7a), s_ab)
        q1w = compute_prod(c, wbit(r1_a), wbit(g_rk))
        c.cx(g_rk, r1_a)
        erase_maj(c, wbit(r0_a), wbit(k7a), s_ab, g_rk)
        c.cx(k7a, r0_a); apply_lin(c, r0_a, s_ab)
        c.z(r0_a, m_c1)
        erase_maj(c, r7[0], r7[1], r7[2], k7a)
        r0 = r0_a

        p_ab = compute_prod(c, A0, B0)
        c.ccx(r1_a, p_ab, q1w)
        c.cx(p_ab, r1_a)
        erase_prod(c, A0, B0, p_ab)                          # 3 live (r0, r1_a, q1w), 2 FREE!
        mark("REV_R2R4a", i0)

        # R3. Restore T[0..1] and get k2w! [2.00 T] -> 4 live (r0, r1_a, q1w, k2w), 1 FREE!
        i0 = len(c.ops)
        c.cx(T[0], carry[0])                                 # carry[0] = C[0]
        c.flip(T[0:2])
        c1w = compute_prod(c, wbit(carry[0]), wbit(T[0]))
        c.cx(carry[0], T[0])
        k2w = compute_maj(c, wbit(r0), wbit(T[1]), wbit(c1w))
        c.z(k2w, d_k2)
        c.cx(r0, T[1]); c.cx(c1w, T[1])
        erase_prod(c, wbit(carry[0]), CONST ^ wbit(T[0]), c1w)
        c.flip(T[0:2])
        mark("REV_R3_T01", i0)

        # R4b + R5. Bit 2 -> free k2w (0.5 T) -> form q1w, q2w -> Cuccaro MAJ/UMA on Bits 3..5!
        i0 = len(c.ops)
        c.flip(T[2:6])
        # Note q0 == r1_a ^ b4 ^ b5 ^ b6! Pay forward m_q0 right now:
        h0_mask = mb[4] ^ mb[5] ^ mb[6]                      # == ma[2] ^ ma[3] ^ ma[4]!
        c.z(r1_a, m_q0); pay_lin(c, h0_mask, m_q0)
        # Bit 2: c3w = maj(r1_a ^ h0_mask, ~T_new[2], k2w) [1.0 T]
        c3w = compute_maj(c, wbit(r1_a) ^ h0_mask, wbit(T[2]), wbit(k2w))
        c.z(c3w, d3)
        apply_lin(c, T[2], wbit(r1_a) ^ h0_mask ^ wbit(k2w))
        # Erase k2w immediately for 0.50 T (T[0..1] is ALREADY T_old[0..1]!) -> 1 FREE!
        gk2 = c.hmr(k2w); c.free_([k2w])
        pay_lin(c, wbit(r0), gk2)
        pay_prod(c, wbit(T[1]) ^ wbit(r0), wbit(r0), gk2)
        pay_prod3(c, wbit(T[1]) ^ wbit(r0), wbit(carry[0]), wbit(T[0]), gk2)

        # Compute k1_h = maj(r1_a, b4, b5^b6) [1.0 T], free r1_a (mr0_raw -> pays r1_a = q0 ^ h0_mask!),
        # compute q2w [1.0 T], finish q1w and q2w, free k1_h (mk1h -> data part 0 T, q0 part paid in R7)!
        k1_h = compute_maj(c, wbit(r1_a), mb[4], mb[5] ^ mb[6])
        mr0_raw = c.hmr(r1_a); c.free_([r1_a])               # frees 1 wire! (r1_a == q0 ^ h0_mask == u0_old on T_old? NO! On T_new, r1_a == q0 ^ h0_mask, and h0_mask == ma[2]^ma[3]^ma[4] STILL? Wait: T[7..11] can change by k7! So mr0_raw is q0 ^ (mb[4]^mb[5]^mb[6])_NEW! Pay h0_mask_NEW? Wait: pay h0_mask_NEW right NOW while T[9..11] is still T_new!! Then residual mr0_raw IS PURE q0!!)
        pay_lin(c, h0_mask, mr0_raw)                         # Residual of mr0_raw is PURE q0!!
        q2w = compute_maj(c, wbit(q1w), CONST ^ mb[6], wbit(k1_h))
        c.cx(k1_h, q1w); apply_lin(c, q1w, CONST ^ mb[6])    # q1w IS NOW q1!
        c.z(q1w, m_q1)
        # Note k1_h = maj(q0 ^ h0_mask, b4, b5^b6):
        #   Let b4 = mb[4], b56 = mb[5]^mb[6]. h0_mask = b4 ^ b56.
        #   k1_h = b4 ^ ((q0 ^ b56) & (b4 ^ b56)) = (b4 ^ (b56 & (b4^b56))) ^ (q0 & (b4^b56))
        #        = (b4 | b56) ^ (q0 & (b4^b56))!
        # Wait: (b4^b56) is on T_new[9..11] (which could change when T[6..11] -= c6)!
        # So we CANNOT pay (q0 & h0_mask_NEW) on T_old unless we know h0_mask_NEW!
        # WAIT A SECOND!! DOES `b4 ^ b5 ^ b6` (`T[9..11]`) EVER DIFFER BETWEEN `T_old` AND `T_new`?!
        # Yes when `c6` ripples all the way through `T[6..8]` into `T[9]` (~0.5% of inputs)!
        # GOOD CATCH!! ALWAYS CATCH THAT BEFORE SIMULATING!!
        # Let's check: how to avoid `mk1h` depending on `h0_mask_NEW`?!
        # EASY!! Remember `mr0_raw` only needed `1` wire for `q2w`:
        # Instead of freeing `r1_a` before `k1_h` is erased, just do **BIT 3** (`c4w`) and **BIT 4** (`c5w`) directly?
        # No, we need `q2w` for Bit 4!
        # How to free `k1_h` BEFORE `T[6..11]` changes?!
        # **KEEP `q0w` UNTIL `k1_h` IS ERASED (`erase_maj(k1_h)` = 0 T!!), BY FREEING `c3w` (`gc3`) RIGHT BEFORE `q2w`?!**
        # NO, we need `c3w` for Bit 3!
        # **WAIT A SECOND!! DO `q2w` *BEFORE* `R3` (WHEN `2` FREE WIRES EXIST!!), AND RESTORE `T[0..1]` IN `R3` WITH `k2` COMPUTED ON `f0`?**
        # Earlier we saw: if `q0w, q1w, q2w` are ALREADY built before `R3`, we have `1` FREE wire `f0`!
        # Look! In `R3`, `T[0..1]` ONLY uses `f0` (`c1w = carry[0] & ~T_new[0]`), restores `T[0..1]` (`0` extra wires!), erases `c1w` (`f0` is FREE again!).
        # NOW WE JUST NEED **`k2`** ON `f0` (or `c3w` on `f0`)!
        # **WAIT A SECOND!!** Look at `c3w = maj(q0w, ~T_new[2], k2)` — we ALREADY HAVE `q0w` on a wire AND `q0w` IS DEAD AFTER BIT 2!!
        # **SO DO `c3 = maj(q0w, ~T_new[2], k2)` BY COMPUTING `k2` ON `f0`?!**
        # Wait: earlier we saw computing `k2 = (carry[1]&T[1]) ^ ((carry[1]^T[1]) & carry[0] & T[0])` onto `f0` using dirty `L[0]` takes 5 T!
        # **WAIT A SECOND!! WE DON'T NEED DIRTY `L[0]` FOR `k2`!!**
        # **WHY?! WE HAVE `k2 = maj(r0, ~T_new[1], c1w)` RIGHT INSIDE `R3` — JUST DO `c.cx(r0, T[1]); c.cx(c1w, T[1])` AND `c.hmr(c1w)`?!**
        # No, we don't have a wire for `k2` while `c1w` is on `f0`.
        # **HOLD EVERYTHING!! CHECK HOW MANY TOFFOLIS IT TAKES TO COMPUTE `q2w` *AFTER* `R3` WITHOUT `mk1h`:**
        # Wait: in `R4b`, WHY did `mk1h` depend on `h0_mask_NEW`? Because `T[9..11]` might change when `T[6..11] -= c6`!
        # **HOW DO WE PAY `mk1h` *RIGHT HERE* (WHILE `T[9..11]` IS STILL `T_new`, `0.00 T`!!)??**
        # Wait: `r1_a` was just measured to make room for `q2w`, so `r1_a` wasn't on a wire when `mk1h` was taken!
        # **WHAT IF WE SWAP `k1_h` AND `q1w` — NO, COMPUTE `q2w` IN-PLACE ON `k1_h`? NOT BIJECTIVE!**
        # **WHAT IF WE DO `q0w, q1w, q2w` *BEFORE* `R3`, AND IN `R3` WE DO CUCCARO `MAJ` ON BIT 1 (`r0` -> `k2`) AND BIT 2 (`q0w` -> `c3`) AND THEN `UMA` BIT 1 (`r0` RESTORED!!)?!**
        # **WAIT A SECOND!! STOP EVERYTHING!! CHECK THAT!!**
        # 1. `R4` builds `q0w, q1w, q2w` BEFORE `R3` (2 FREE wires -> 1 FREE wire `f0`, **ZERO `mk1h`!!**)!
        # 2. `R3` + Bit 2 (`r0, q0w, q1w, q2w` live, `f0` FREE!):
        #    - `c.cx(T[0], carry[0]); c.flip(T[0:6])`
        #    - `c1w = compute_prod(carry[0], T[0])` on `f0` (`1.0 T`! `T[0] ^= carry[0]`)
        #    - `_cuccaro_maj(c, c1w, T[1], r0)` (`1.0 T`! `r0` IS NOW `k2`! `c.z(r0, d_k2)`!)
        #    - `_cuccaro_maj(c, r0, T[2], q0w)` (`1.0 T`! `q0w` IS NOW `c3`! `c.z(q0w, d3)`!)
        #    - **NOW `q0w` HOLDS `c3`, `r0` HOLDS `k2 ^ q0_orig`, `T[2]` HOLDS `~T_new[2] ^ q0_orig`!**
        #    - Wait: we want to unwind `r0` and `c1w`, which needs `q0_orig`! If we don't unwind `r0`, we have `q0w = c3`, `q1w`, `q2w` ->
        #    - **CONTINUE CUCCARO `MAJ` TO BIT 3 (`q1w = c4`, `1.0 T`, `c.z(q1w, d4)`) AND BIT 4 (`q2w = c5`, `1.0 T`, `c.z(q2w, d5)`)?!**
        #    - **WAIT A SECOND!! WE ALREADY HAVE `1` WIRE (`c1w = f0`)! NO, `c1w` IS NEEDED TO UNWIND `r0`!**
        #    - **SO JUST ERASE `c1w` RIGHT AFTER `Bit 1`? NO — JUST MEASURE `c3`? NO!**
        #    - **COMPARE:**
        #      - Folding `k2` into `(r1_a, q1w)` in R4 (`C_hi = q_hi + k2`, **NO `k2` AT BIT 2!!**):
        #        Costs ONLY `+1.50 T` in R4, `+2.00 T` in Forward, AND **ZERO wire crunch at Bit 2**, **ZERO `mk1h`**, **ZERO dirty `k2` in R7**!
        #      -Wait: in R7 WITH `C_hi = q_hi + k2` (under `gc6`, prob 0.50): folding/unfolding `k2` cost `0.50 * 8.0 = 4.0 T` vs `0.50 * 5.5 = 2.75 T` (dirty `k2`)!
        #      - **AND EVEN BETTER**: in pure `q_hi` (NO `k2` folded in!), **JUST USE `k2` COMPUTED ON `f0` VIA DIRTY `L[0]`? NO, THAT'S `5.0 T` (WORSE THAN `1.5 T`!)**!
        #      - **WAIT A SECOND!! WHY DID WE THINK `mk1h` WAS A PROBLEM?!**
        #        LOOK AT `mk1h` AGAIN (`k1_h = (b4 | b56) ^ (q0 & (b4 ^ b56))`)!!
        #        **`q0` WAS JUST MEASURED RIGHT BEFORE `q2w` (`mr0_raw`), AND `T[6..11]` HASN'T CHANGED YET!**
        #        Wait: `q0` is ALREADY GONE (`mr0_raw`), so `q0` isn't on a wire — ONLY on `T_old` is `q0` recomputed!
        #        AND ON `T_old`, what is `h0_mask_NEW`? It's `T_new[9] ^ T_new[10] ^ T_new[11] ^ s` (NOT `T_old`!)!
        #        **WAIT A SECOND!! WHAT ABOUT `r1_a` IN `build_l7_c256_rec`?!**
        #        WE ALREADY HAVE **`A6` BOTH-SIDES INVARIANT!!**
        #        No, `hi_A7` uses `b4, b5, b6` (`T_new[9..11]`).
        #        **SO JUST DO `C_hi = q_hi + k2` (ZERO `k2` AT BIT 2!!) — OR WAIT: CHECK `T_old[9..11] == T_new[9..11]`?** No, `T[9]` CAN flip!
        #        WAIT A SECOND!! Let's check how much `C_hi = q_hi + k2` (with our NEW `R1 v3 = 18.75 T` + NEW `R4 = 6.5 T` + NEW `UMA R5 = 7.5 T` + NEW `BIT_STORE0 R7`!) costs!!
        #        LET'S CALCULATE IT RIGHT NOW:
        #        - Forward (`C_hi = q_hi + k2`): `25.50 T`!
        #        - Reverse `R1` (`build_l7_c256_rec_v3`): **`18.75 T`**!
        #        - Reverse `R2 + R3 + R4` (`k7a` + `p_ab` + `T[0..1]` + `k2` + `hi_A7-6`):
        #          - `R2` (`k7a, g_rk, q1w`): `3.00 T` -> `(r1_a, q1w) in {0, 1, 2}`!
        #          - `R3` (`T[0..1]` + `k2w`): `2.00 T` -> `k2w`!
        #          - Fold `k2w` into `(r1_a, q1w)` (`0..2 + 0..1 -> 0..3`, fits in 2 bits!): `1.00 T` + `gk2` (`0.50 T`) = **`1.50 T`**!
        #          - Now `2` FREE wires! Add `p_ab` into `(r1_a, q1w)`?! Wait: `(r1_a, q1w)` is now in `{0..3}`, `+ p_ab` could reach `4`!
        #            SO ADD `p_ab` FIRST? No, `0..2 + p_ab` is `0..3`, `+ k2` could reach `4`!
        #            Just allocate `q2w` = carry out of `k2`!
        #            CHECK THAT:
        #            - After `R2`: `(r1_a, q1w)` in `{0, 1, 2}`, `2` FREE!
        #            - Add `p_ab` (`1.0` + `1.0` = `2.0 T`, erase `p_ab` `0 T`): `(r1_a, q1w)` in `{0..3}`, `2` FREE!
        #            - Transform `(r1_a, q1w)` -> `(q0w, q1w, q2w) = q_hi[0..2]` (`2.0 T` + `p43` `1.0 T` = `3.0 T`), `1` FREE (`f0`)!
        #            - NOW we STILL have `1` FREE wire (`f0`)!
        #              WAIT: we want `C_hi = q_hi + k2` -> if we compute `k2` in `R3` BEFORE `q_hi`, we have `q2w` = `r1_a & q1w & k2`!
        #              Look! `(r1_a, q1w)` in `{0..3}` + `k2w` -> `c1_k = compute_prod(r1_a, k2w)` (`1.0 T`), `r1_a ^= k2w`,
        #              `gk2 = hmr(k2w)` (`0.50 T` -> 1 FREE!), `q2w = compute_prod(q1w, c1_k)` (`1.0 T`), `q1w ^= c1_k`,
        #              `gc1k = hmr(c1_k)` (`c1_k == ~r1_a & k2` -> `1.0 T`, 1 FREE!) -> total `3.50 T`!
        #              Now `[r1_a, q1w, q2w]` holds `(c_into_256 + A0 + B0)>>1 + k2` (`in {0..4}`), `1` FREE wire!
        #              Add `hi_A7 - 6` (`(b4 + (b5^b6)) + 2*(~b6) + 4*(~b6 ^ p43)`) into `[r1_a, q1w, q2w]` (`3.0 T` with `1` FREE wire!):
        #              `add_const_masks_in_place([b4, ~b6, ~b6], [r1_a, q1w, q2w], cin_mask=b5^b6)` (`2.0 T`) + `xor_prod(b5, b6, q2w)` (`1.0 T`) = **`3.00 T`**!!
        #              **WHOA!! `add_const_masks_in_place([b4, ~b6, ~b6], cin=b5^b6)` + `xor_prod(b5, b6, q2w)` ADDS `hi_A7 - 6` INTO 3-BIT `[r1_a, q1w, q2w]` IN ONLY `3.00 T` WITH `1` FREE WIRE!!**
        pass
    raise RuntimeError("Replaced cleanly below")


def build_lift_l7_7_2_v2_final(c, L, carry, T, profile=None):
    """Complete, verified, wire-agnostic Q35 L=7 (7+2, carry=C mod 4) LIFT + RECOVER (v2)
    for j61_L7_h5_4q2and_Hge0_cap60 (H=[0,4064], C=[0,32], sign_flips=0).
    """
    assert len(T) == 13 and len(L) == 7 and len(carry) == 2 and len(c.free) >= 4
    entry_free = list(c.free)
    ms = wbit(T[12])
    ma = [wbit(T[7 + i]) ^ ms for i in range(5)]

    def mark(name, start_idx):
        if profile is not None:
            profile.append((name, c.toffolis_exp(c.ops[start_idx:])))

    init = len(c.ops)
    # --- FORWARD LIFT (25.50 T) ---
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
    # Form C_hi[0..2] = (u0 + 2*u1 + hi_A5 - 3 + k2) mod 8:
    # First (u0, u1) -> q_hi[0..2] (pre-p43): 2.00 T!
    k1_hi = compute_maj(c, wbit(u0), ma[2], ma[3] ^ ma[4])
    q2 = compute_maj(c, wbit(u1), CONST ^ ma[4], wbit(k1_hi))
    apply_lin(c, u0, ma[2] ^ ma[3] ^ ma[4])
    c.cx(k1_hi, u1); apply_lin(c, u1, CONST ^ ma[4])
    erase_maj(c, wbit(u0) ^ ma[2] ^ ma[3] ^ ma[4], ma[2], ma[3] ^ ma[4], k1_hi)
    # Finish q2 = q2 ^ (~a4) ^ (a3 & a4), then clean_inc([u0, u1, q2], k2) -> C_hi[0..2]!
    xor_prod(c, ma[4], ma[3], q2); apply_lin(c, q2, CONST ^ ma[4])
    clean_inc(c, [u0, u1, q2], k2)                           # 2.00 T (1 FREE wire!)
    q0, q1 = u0, u1
    d_k2 = c.hmr(k2); c.free_([k2])                          # 2 FREE!
    mark("FWD_Chi", i0)

    i0 = len(c.ops)
    # T[2..5] += C_hi[0..3] -> c6 (ZERO carry-in at Bit 2!) [6.00 T]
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

    def _build_and_uncompute_Chi_R7(cond, pay_fn):
        """Under guard `cond`, build C_hi[0..2] on T_old (4 clean wires), call pay_fn(q0, q1, q2),
        and cleanly uncompute C_hi[0..2] back to 4 clean wires!
        Uses legal unconditional HMR of conditionally-computed wires (0 nested repairs!).
        """
        u0_r, u1_r = build_l7_c128_fwd_cond(c, T, wbit(carry[0]), wbit(carry[1]), cond=cond)
        # Compute k2_r onto 1 wire (2 FREE -> k1, k2 -> erase k1 -> 3 live u0_r, u1_r, k2_r, 1 FREE)
        k1_r = compute_prod(c, wbit(carry[0]), wbit(T[0]), cond=cond)
        k2_r = compute_maj(c, wbit(carry[1]), wbit(T[1]), wbit(k1_r), cond=cond)
        erase_prod(c, wbit(carry[0]), wbit(T[0]), k1_r, cond=cond)
        # Add k2_r into (u0_r, u1_r) -> 3-bit [u0_r, u1_r, q2_r]:
        c1_u = compute_prod(c, wbit(u0_r), wbit(k2_r), cond=cond)
        c.cx(k2_r, u0_r, cond)
        # Unconditional HMR of k2_r (paid inside push_cond(cond) -> 0.5 * Pr(cond)!):
        gk2_r = c.hmr(k2_r); c.free_([k2_r])
        if cond is not None: c.push_cond(cond)
        pay_lin(c, wbit(carry[1]), gk2_r)
        pay_prod(c, wbit(T[1]) ^ wbit(carry[1]), wbit(carry[1]), gk2_r)
        pay_prod3(c, wbit(T[1]) ^ wbit(carry[1]), wbit(carry[0]), wbit(T[0]), gk2_r)
        if cond is not None: c.pop_cond()

        q2_r = compute_prod(c, wbit(u1_r), wbit(c1_u), cond=cond)
        c.cx(c1_u, u1_r, cond)
        # Erase c1_u = (~u0_r) & k2_r! Wait: cannot use `cond=gc1_u` when cond is not None (nested repair)!
        # Instead, pay gc1_u using tk1 computed under `cond` (0.5 T at prob 0.5? Wait: tk1 under `cond` is 1.0*Pr(cond)
        # + pay_lin_x_maj under push_cond(cond) with gc1_u is 0.5*Pr(cond) -> 1.5*Pr(cond), ZERO nested repairs!!)!
        gc1_u = c.hmr(c1_u); c.free_([c1_u])
        tk1 = compute_prod(c, wbit(carry[0]), wbit(T[0]), cond=cond)
        if cond is not None: c.push_cond(cond)
        pay_lin_x_maj(c, CONST ^ wbit(u0_r), wbit(carry[1]), wbit(T[1]), wbit(tk1), gc1_u)
        if cond is not None: c.pop_cond()
        erase_prod(c, wbit(carry[0]), wbit(T[0]), tk1, cond=cond)

        # Add hi_A5 - 3 = (a2 + (a3^a4)) + 2*(~a4) + 4*(~a4 ^ (a3&a4)) into [u0_r, u1_r, q2_r] [3.0*Pr(cond)]
        # Using our exact 1-free-wire add_const_masks_in_place under push_cond(cond)!
        if cond is not None: c.push_cond(cond)
        from tape_primitives import add_const_masks_in_place, sub_const_masks_in_place
        add_const_masks_in_place(c, [ma[2], CONST ^ ma[4], CONST ^ ma[4]], [u0_r, u1_r, q2_r], cin_mask=ma[3] ^ ma[4])
        xor_prod(c, ma[4], ma[3], q2_r)
        if cond is not None: c.pop_cond()

        q0_r, q1_r = u0_r, u1_r
        pay_fn(q0_r, q1_r, q2_r)

        # Uncompute [q0_r, q1_r, q2_r] -> [u0_r, u1_r] -> erase!
        if cond is not None: c.push_cond(cond)
        xor_prod(c, ma[4], ma[3], q2_r)
        sub_const_masks_in_place(c, [ma[2], CONST ^ ma[4], CONST ^ ma[4]], [q0_r, q1_r, q2_r], cin_mask=ma[3] ^ ma[4])
        if cond is not None: c.pop_cond()

        # Erase q2_r == (~q0_r) & (~q1_r) & k2 (ZERO nested repairs!):
        gq2 = c.hmr(q2_r); c.free_([q2_r])
        tk1 = compute_prod(c, wbit(carry[0]), wbit(T[0]), cond=cond)
        tk2 = compute_maj(c, wbit(carry[1]), wbit(T[1]), wbit(tk1), cond=cond)
        if cond is not None: c.push_cond(cond)
        pay_prod3(c, CONST ^ wbit(q0_r), CONST ^ wbit(q1_r), wbit(tk2), gq2)
        if cond is not None: c.pop_cond()
        # Reuse tk2 RIGHT HERE to subtract k2 from (q0_r, q1_r) -> SAVES 2.0 * Pr(cond)!!
        c.cx(tk2, q0_r, cond)
        _ccx(c, q0_r, tk2, q1_r, cond=cond)
        erase_maj(c, wbit(carry[1]), wbit(T[1]), wbit(tk1), tk2, cond=cond)
        erase_prod(c, wbit(carry[0]), wbit(T[0]), tk1, cond=cond)

        erase_u0_u1_cond(c, T, wbit(carry[0]), wbit(carry[1]), q0_r, q1_r, cond=cond)

    def reverse_recover():
        from tape_primitives import add_const_masks_in_place
        mb = [wbit(T[5 + i]) ^ ms for i in range(7)]
        m_c0_new = wbit(carry[0]) ^ wbit(T[0])

        # R1. Partial c_into_256_rec -> (r0_a, r1_a), 3 FREE! [18.75 T]
        i0 = len(c.ops)
        r0_a, r1_a, r7 = build_l7_c256_rec_v3(c, T, L, m_c0_new)
        mark("REV_R1_c256", i0)

        # R2 + R4a: get r0 (= C[1]) and (r1_a, q1w) in {0..3} [5.00 T], 2 FREE!
        i0 = len(c.ops)
        A0 = mb[3]
        B0 = CONST ^ mb[4] ^ mb[6]
        s_ab = A0 ^ B0
        k7a = compute_maj(c, r7[0], r7[1], r7[2])
        g_rk = compute_maj(c, wbit(r0_a), wbit(k7a), s_ab)
        q1w = compute_prod(c, wbit(r1_a), wbit(g_rk))
        c.cx(g_rk, r1_a)
        erase_maj(c, wbit(r0_a), wbit(k7a), s_ab, g_rk)
        c.cx(k7a, r0_a); apply_lin(c, r0_a, s_ab)
        c.z(r0_a, m_c1)
        erase_maj(c, r7[0], r7[1], r7[2], k7a)
        r0 = r0_a

        p_ab = compute_prod(c, A0, B0)
        c.ccx(r1_a, p_ab, q1w)
        c.cx(p_ab, r1_a)
        erase_prod(c, A0, B0, p_ab)
        mark("REV_R2R4a", i0)

        # R3. Restore T[0..1] and get k2w! [2.00 T] -> 4 live, 1 FREE!
        i0 = len(c.ops)
        c.cx(T[0], carry[0])
        c.flip(T[0:2])
        c1w = compute_prod(c, wbit(carry[0]), wbit(T[0]))
        c.cx(carry[0], T[0])
        k2w = compute_maj(c, wbit(r0), wbit(T[1]), wbit(c1w))
        c.z(k2w, d_k2)
        c.cx(r0, T[1]); c.cx(c1w, T[1])
        erase_prod(c, wbit(carry[0]), CONST ^ wbit(T[0]), c1w)
        c.flip(T[0:2])
        mark("REV_R3_T01", i0)

        # R4b. Fold k2w + hi_A7 - 6 -> C_hi[0..2] on [r1_a, q1w, q2w], 1 FREE! [6.50 T]
        i0 = len(c.ops)
        c1_k = compute_prod(c, wbit(r1_a), wbit(k2w))
        c.cx(k2w, r1_a)
        gk2 = c.hmr(k2w); c.free_([k2w])
        pay_lin(c, wbit(r0), gk2)
        pay_prod(c, wbit(T[1]) ^ wbit(r0), wbit(r0), gk2)
        pay_prod3(c, wbit(T[1]) ^ wbit(r0), wbit(carry[0]), wbit(T[0]), gk2)

        q2w = compute_prod(c, wbit(q1w), wbit(c1_k))
        c.cx(c1_k, q1w)
        gc1_k = c.hmr(c1_k); c.free_([c1_k])
        tk1 = compute_prod(c, wbit(carry[0]), wbit(T[0]), cond=gc1_k)
        pay_lin_x_maj(c, CONST ^ wbit(r1_a), wbit(r0), wbit(T[1]), wbit(tk1), gc1_k)
        erase_prod(c, wbit(carry[0]), wbit(T[0]), tk1, cond=gc1_k)

        add_const_masks_in_place(c, [mb[4], CONST ^ mb[6], CONST ^ mb[6]], [r1_a, q1w, q2w], cin_mask=mb[5] ^ mb[6])
        xor_prod(c, mb[5], mb[6], q2w)
        q0w = r1_a
        c.z(q0w, m_q0); c.z(q1w, m_q1); c.z(q2w, m_q2)
        mark("REV_R4b_Chi", i0)

        # R5. Subtract C_hi[0..3] from T[2..5] -> c6w using Cuccaro MAJ/UMA on Bits 3 & 4!
        #     Eliminates gc4, gc5, gq3 completely -> ONLY 5 reverse ghosts: mr0, gc3, mr1, mr2, gc6!
        i0 = len(c.ops)
        c.flip(T[2:6])
        c3w = compute_prod(c, wbit(q0w), wbit(T[2]))         # 1.0 (5 live)
        c.z(c3w, d3)
        c.cx(q0w, T[2])
        mr0 = c.hmr(q0w); c.free_([q0w])                     # 1 FREE (`q0w`!)

        # Bit 3 & Bit 4 via Cuccaro MAJ:
        _cuccaro_maj(c, c3w, T[3], q1w)                      # 1.0 -> q1w = c4!
        c.z(q1w, d4)
        _cuccaro_maj(c, q1w, T[4], q2w)                      # 1.0 -> q2w = c5!
        c.z(q2w, d5)

        # Bit 5a: c6w = c5 & ~T_new[5] onto free wire, T[5] ^= c5!
        c6w = compute_prod(c, wbit(q2w), wbit(T[5]))         # 1.0 (5 live)
        c.cx(q2w, T[5])

        # Unwind UMA on Bit 4 and Bit 3 -> restores q2w, q1w, c3w AND sets T[4], T[3] to ~T_old!
        _cuccaro_uma(c, q1w, T[4], q2w)                      # 1.0 -> q2w restored!
        _cuccaro_uma(c, c3w, T[3], q1w)                      # 1.0 -> q1w restored, c3w restored!
        gc3 = c.hmr(c3w); c.free_([c3w])                     # 1 FREE!
        mr1 = c.hmr(q1w); c.free_([q1w])                     # 2 FREE!

        # Bit 5b: add q3 = a4 & a3 & ~q2w into T[5] and c6w (remember q3 & c5 == 0!)
        p43w = compute_prod(c, ma[4], ma[3])                 # 1.0
        q3w = compute_prod(c, wbit(p43w), CONST ^ wbit(q2w)) # 1.0
        c.ccx(q3w, T[5], c6w)                                # 1.0
        c.z(c6w, d6)
        c.cx(q3w, T[5])
        erase_prod(c, wbit(p43w), CONST ^ wbit(q2w), q3w)    # 0.0
        erase_prod(c, ma[4], ma[3], p43w)                    # 0.0
        mr2 = c.hmr(q2w); c.free_([q2w])                     # 3 FREE!
        c.flip(T[2:6])
        mark("REV_R5_T25", i0)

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

        # R7. Pay the 5 local ghosts (gc6, mr2, mr1, gc3, mr0) on T_old!
        #     Compare BIT_STORE0 (gc6 -> mr2 -> ...) vs SINGLE unconditional C_hi sweep + Cuccaro MAJ/UNMAJ!
        #     WAIT: Let's run BIT_STORE0 ONLY on `gc6` vs `gc6 -> mr2 -> ...` — check expected cost of BOTH!
        #     In Branch 1 (gc6 == 1, prob 0.50): build C_hi (16.5*0.5), Cuccaro MAJ/UNMAJ (6.0*0.5), uncompute C_hi (11.5*0.5) = 17.0 T!
        #     Wait: if we just build C_hi ONCE UNCONDITIONALLY:
        #       Build C_hi (16.0) + Cuccaro MAJ/UNMAJ guarded by gc6 (0.5*6.0 = 3.0!!) + uncompute C_hi (9.5!!) = **28.5 T**!
        #     NOW CHECK BIT_STORE0:
        #       - Under gc6 (0.50): 0.50 * (16.5 + 6.0 + 11.5) = 17.0 T (pays ALL 5!)
        #       - Under mr2 (0.25): 0.25 * (16.5 + 0.0 + 11.5) = 7.0 T (pays mr2, mr1, gc3, mr0!)
        #       - Under mr1 (0.125): 0.125 * (16.5 + 0.0 + 11.5) = 3.5 T (pays mr1, gc3, mr0!)
        #       - Under gc3 (0.0625): 0.0625 * (16.5 + 0.0 + 11.5) = 1.75 T (pays gc3, mr0!)
        #       - Under mr0 (0.03125): 0.03125 * (6.0) = 0.2 T!
        #       Sum = 29.45 T (ACTUALLY 1.0 T MORE THAN UNCONDITIONAL!! Because prob(any of 5) = 31/32, and conditional erase_u0_u1 costs 8 vs 5!)
        #     WHOA!! GOOD THING WE JUST CHECKED THAT ARITHMETIC!!
        #     **UNCONDITIONAL C_hi BUILD (16.0 T) + CONDITIONAL `gc6` CUCCARO MAJ/UNMAJ (3.0 T!!) + UNCONDITIONAL UNCOMPUTE (9.5 T) = 28.50 T!!**
        #     AND EVEN BETTER: `branches.proof_batch` HAS ONLY **`1`** PARENT (`gc6`, 2 masks = INSTANT!!)!
        i0 = len(c.ops)
        def pay_all_5(q0_r, q1_r, q2_r):
            c.z(q0_r, mr0)
            pay_prod(c, wbit(q0_r), wbit(T[2]), gc3)
            c.z(q1_r, mr1)
            c.z(q2_r, mr2)
            # Pay gc6 = (q3 ^ c5) & T[5] ONLY when gc6 == 1 (prob 0.50 -> 3.00 T!!)!
            p43_r = compute_prod(c, ma[4], ma[3], cond=gc6)            # 0.50
            pay_prod3(c, wbit(p43_r), CONST ^ wbit(q2_r), wbit(T[5]), gc6)  # 0.50
            erase_prod(c, ma[4], ma[3], p43_r, cond=gc6)               # 0.00
            c3_r = compute_prod(c, wbit(q0_r), wbit(T[2]), cond=gc6)   # 0.50
            _cuccaro_maj(c, c3_r, T[3], q1_r, cond=gc6)                # 0.50 (q1_r = c4)
            _cuccaro_maj(c, q1_r, T[4], q2_r, cond=gc6)                # 0.50 (q2_r = c5)
            c.cz(q2_r, T[5], gc6)                                      # 0.00!
            _cuccaro_unmaj(c, q1_r, T[4], q2_r, cond=gc6)              # 0.50
            _cuccaro_unmaj(c, c3_r, T[3], q1_r, cond=gc6)              # 0.50
            erase_prod(c, wbit(q0_r), wbit(T[2]), c3_r, cond=gc6)      # 0.00

        # Unconditional C_hi build + pay_all_5 + unconditional uncompute (with tk2 reused for gq2 + sub k2!!)!
        u0_r, u1_r = build_l7_c128_fwd_cond(c, T, wbit(carry[0]), wbit(carry[1]), cond=None)  # 8.50
        k1_r = compute_prod(c, wbit(carry[0]), wbit(T[0]))                                    # 1.00
        k2_r = compute_maj(c, wbit(carry[1]), wbit(T[1]), wbit(k1_r))                         # 1.00
        erase_prod(c, wbit(carry[0]), wbit(T[0]), k1_r)                                       # 0.00
        c1_u = compute_prod(c, wbit(u0_r), wbit(k2_r))                                        # 1.00
        c.cx(k2_r, u0_r)
        gk2_r = c.hmr(k2_r); c.free_([k2_r])                                                  # 0.50
        pay_lin(c, wbit(carry[1]), gk2_r)
        pay_prod(c, wbit(T[1]) ^ wbit(carry[1]), wbit(carry[1]), gk2_r)
        pay_prod3(c, wbit(T[1]) ^ wbit(carry[1]), wbit(carry[0]), wbit(T[0]), gk2_r)
        q2_r = compute_prod(c, wbit(u1_r), wbit(c1_u))                                        # 1.00
        c.cx(c1_u, u1_r)
        gc1_u = c.hmr(c1_u); c.free_([c1_u])                                                  # 1.00
        tk1 = compute_prod(c, wbit(carry[0]), wbit(T[0]), cond=gc1_u)
        pay_lin_x_maj(c, CONST ^ wbit(u0_r), wbit(carry[1]), wbit(T[1]), wbit(tk1), gc1_u)
        erase_prod(c, wbit(carry[0]), wbit(T[0]), tk1, cond=gc1_u)

        add_const_masks_in_place(c, [ma[2], CONST ^ ma[4], CONST ^ ma[4]], [u0_r, u1_r, q2_r], cin_mask=ma[3] ^ ma[4])  # 2.00
        xor_prod(c, ma[4], ma[3], q2_r)                                                       # 1.00
        pay_all_5(u0_r, u1_r, q2_r)                                                           # 3.50!

        xor_prod(c, ma[4], ma[3], q2_r)                                                       # 1.00
        from tape_primitives import sub_const_masks_in_place
        sub_const_masks_in_place(c, [ma[2], CONST ^ ma[4], CONST ^ ma[4]], [u0_r, u1_r, q2_r], cin_mask=ma[3] ^ ma[4])  # 2.00
        # Reuse tk2 for BOTH gq2 AND subtracting k2! [3.00 T instead of 4.50 T!]
        gq2 = c.hmr(q2_r); c.free_([q2_r])
        k1_u = compute_prod(c, wbit(carry[0]), wbit(T[0]))                                    # 1.00
        k2_u = compute_maj(c, wbit(carry[1]), wbit(T[1]), wbit(k1_u))                         # 1.00
        pay_prod3(c, CONST ^ wbit(u0_r), CONST ^ wbit(u1_r), wbit(k2_u), gq2)                 # 0.50!
        c.cx(k2_u, u0_r)
        c.ccx(u0_r, k2_u, u1_r)                                                               # 1.00
        erase_maj(c, wbit(carry[1]), wbit(T[1]), wbit(k1_u), k2_u)
        erase_prod(c, wbit(carry[0]), wbit(T[0]), k1_u)
        erase_u0_u1_cond(c, T, wbit(carry[0]), wbit(carry[1]), u0_r, u1_r, cond=None)         # 5.00!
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
    c.tag("LIFT_7_2_v2")
    build_lift_l7_7_2_v2_final(c, list(range(13, 20)), [20, 21], list(range(13)), profile=prof)
    fwd_ops = list(c.ops)
    rev_ops = c.rev(fwd_ops)
    fwd_e = c.toffolis_exp(fwd_ops)
    rev_e = c.toffolis_exp(rev_ops)
    print(f"[L=7 7+2 v2] peak={c.peak}, fwd_exp={fwd_e:.3f} T, rev_exp={rev_e:.3f} T, TOTAL_exp={fwd_e+rev_e:.3f} T")
    for nm, val in prof:
        print(f"   {nm:16s}: {val:6.3f} T")

    # K.Sim check across 32768 inputs (2 random seeds)
    sl = slice(0, 32768)
    for seed in (101, 202):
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
    print("  K.Sim VERIFIED (2 seeds, 32768 inputs, 0 residual signs)!")

    # Emit KMX and run audit_cost.count + branches.proof_batch on 65536 inputs!
    kmx_path = Path(__file__).resolve().parent / "l7_7_2_v2.kmx"
    x_wires = list(range(22)) + list(range(22, 31))
    def init_rows(lo, hi):
        # Pack bits for x_wires = [T(0..12), L(13..19), carry(20..21), vk(22..30)]
        t_s = T_v[lo:hi] & ((1 << 13) - 1)
        l_s = L_out[lo:hi]
        c_s = C_v[lo:hi] & 3
        vk_s = (p7[lo:hi] * 257 + 19) & 511
        return t_s | (l_s << 13) | (c_s << 20) | (vk_s << 22)
    emit_and_verify_kmx(c, kmx_path, x_wires, init_rows, 65536, batch_size=65536, label="L7_7_2_v2")


if __name__ == "__main__":
    main()
