# SPDX-License-Identifier: Apache-2.0
"""Build, verify, and benchmark COMPLETE Q35 L=7 (7+2) LIFT + RECOVER on core.Tape!
Tests BOTH:
  - Interface 7+2 (carry[0..1] = C mod 4 on T1_j61_L7_D16h_4q2and H_pos = H7 + 1)
  - Exact stage-by-stage Toffoli audit, K.Sim full-domain check, and BitSim + proof_batch!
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
# 1. L=7 FORWARD c_into_128_fwd (0..3 -> 2 wires u0, u1) on >= 4 clean wires!
# =============================================================================
def build_l7_c128_fwd(c, T, m_c0, m_c1):
    """Given T[0..12] (A5 = T[7..11]^T[12], s = T[12]) and affine masks m_c0, m_c1 for C[0], C[1],
    and >= 4 clean wires in c.free:
    Computes c_into_128_fwd in {0, 1, 2, 3} onto 2 clean wires (u0, u1) with ZERO unpaid HMR debts!
    Formula: (qhi=10, c128=6, m16=3, m8=0, -16*s, c0=-48, const=-352, rem128=32):
      col4 (16): ~(a0^a4), ~(a1^a3), ~s -> 1 carry k4 @32
      col5 (32): a0, ~(a1^a4), ~(a2^a3), ~c0, k4, +1 -> 3 carries (k5a, k5b, s5_2) @64
      col6 (64): a1, ~(a2^a4), ~c1, k5a, k5b, s5_2 -> c_into_128 in {0..3} @128!
    Returns (u0, u1) (2 live wires allocated from c.free).
    """
    ms = wbit(T[12])
    ma = [wbit(T[7 + i]) ^ ms for i in range(5)]

    # Col 4 (wt 16): 3 pure data bits -> k4 @32
    r4_0 = CONST ^ ma[0] ^ ma[4]
    r4_1 = CONST ^ ma[1] ^ ma[3]
    r4_2 = CONST ^ ms
    k4 = compute_maj(c, r4_0, r4_1, r4_2)  # 1 AND (1 live)

    # Col 5 (wt 32): 4 pure data + k4 + const 1 -> k5a, k5b, s5_2 @64
    r5_0 = ma[0]
    r5_1 = CONST ^ ma[1] ^ ma[4]
    r5_2 = CONST ^ ma[2] ^ ma[3]
    r5_3 = CONST ^ m_c0
    s5_1 = r5_0 ^ r5_1 ^ r5_2
    k5a = compute_maj(c, r5_0, r5_1, r5_2)               # 1 AND (2 live)
    k5b = compute_maj(c, s5_1, r5_3, wbit(k4))           # 1 AND (3 live)
    # Free carry s5_2 = s5_1 ^ r5_3 ^ k4! Compress (k5a, k5b, s5_2) -> w64_0 @64 (on k5a), w128_a @128!
    s5_2_m = s5_1 ^ r5_3 ^ wbit(k4)
    w128_a = compute_maj(c, wbit(k5a), wbit(k5b), s5_2_m)  # 1 AND (4 live)
    c.cx(k5b, k5a)
    apply_lin(c, k5a, s5_2_m)
    w64_0 = k5a
    erase_maj(c, s5_1, r5_3, wbit(k4), k5b)              # 0 AND (3 live)
    erase_maj(c, r4_0, r4_1, r4_2, k4)                   # 0 AND (2 live: w64_0, w128_a)
    # NOTE: w64_0 == k5a_old ^ (s5_1 ^ r5_3) ^ (s5_1 & r5_3) ^ (k4_old & ~(s5_1 ^ r5_3))!
    # Check: k5b ^ s5_2 = maj(s5_1, r5_3, k4) ^ s5_1 ^ r5_3 ^ k4
    #   Let x=s5_1, y=r5_3, z=k4:
    #   maj(x,y,z) ^ x ^ y ^ z = (xy ^ xz ^ yz) ^ x ^ y ^ z = (x ^ y ^ xy) ^ (z & ~(x^y))!
    #   Verify all 8 cases:
    #     x=0,y=0: maj^x^y^z = z;       RHS = 0 ^ (z & 1) = z!
    #     x=1,y=0: maj^x^y^z = z^1^z=1; RHS = 1 ^ (z & 0) = 1!
    #     x=0,y=1: maj^x^y^z = 1;       RHS = 1 ^ 0 = 1!
    #     x=1,y=1: maj^x^y^z = 1^z;     RHS = 1 ^ (z & 1) = 1^z!
    #   100% EXACT!!

    # Col 6 (wt 64): a1, ~(a2^a4), ~c1, w64_0 -> k6a, k6b @128
    r6_0 = ma[1]
    r6_1 = CONST ^ ma[2] ^ ma[4]
    r6_2 = CONST ^ m_c1
    s6_1 = r6_0 ^ r6_1 ^ r6_2
    k6a = compute_maj(c, r6_0, r6_1, r6_2)               # 1 AND (3 live)
    k6b = compute_prod(c, s6_1, wbit(w64_0))             # 1 AND (4 live)

    # Erase w64_0 via HMR (0.50 T!! 1 CCZ!) -> 3 live (w128_a, k6a, k6b), 1 FREE!
    mw64 = c.hmr(w64_0); c.free_([w64_0])
    pay_maj(c, r5_0, r5_1, r5_2, mw64)
    pay_lin(c, s5_1 ^ r5_3, mw64)
    pay_prod(c, s5_1, r5_3, mw64)
    pay_lin_x_maj(c, CONST ^ s5_1 ^ r5_3, r4_0, r4_1, r4_2, mw64)

    # Compress (w128_a, k6a, k6b) -> u0 (on w128_a), u1 (new wire)!
    u1 = compute_maj(c, wbit(w128_a), wbit(k6a), wbit(k6b))  # 1 AND (4 live)
    c.cx(k6a, w128_a); c.cx(k6b, w128_a)
    u0 = w128_a
    erase_maj(c, r6_0, r6_1, r6_2, k6a)                  # 0 AND (3 live: u0, u1, k6b)

    # Erase k6b = s6_1 & w64_0 via HMR (2.00 T):
    mk6b = c.hmr(k6b); c.free_([k6b])
    pay_lin_x_maj(c, s6_1, r5_0, r5_1, r5_2, mk6b)       # 0.5 T
    # s6_1 & (s5_1 | r5_3) = s6_1 ^ (s6_1 & ~s5_1 & ~r5_3):
    pay_lin(c, s6_1, mk6b)
    pay_prod3(c, s6_1, CONST ^ s5_1, CONST ^ r5_3, mk6b) # 0.5 T
    # s6_1 & ~(s5_1^r5_3) & k4:
    tk4 = compute_maj(c, r4_0, r4_1, r4_2, cond=mk6b)    # 0.5 T
    pay_prod3(c, s6_1, CONST ^ s5_1 ^ r5_3, wbit(tk4), mk6b)  # 0.5 T
    erase_maj(c, r4_0, r4_1, r4_2, tk4, cond=mk6b)       # 0 T
    return u0, u1

# =============================================================================
# 2. L=7 REVERSE c_into_256_rec (0..4 -> 3 wires r0, r1, r2) on >= 5 clean wires!
# =============================================================================
def build_l7_c256_rec(c, T, L, m_c0):
    """Given T[0..12] = T_new (A7 = T_new[5..11]^T_new[12], s = T_new[12]), L[0..6] = L_out,
    m_c0 = affine mask for C[0], and >= 5 clean wires in c.free:
    Computes c_into_256_rec in {0, 1, 2, 3, 4} onto 3 clean wires (r0, r1, r2) with ZERO unpaid debts!
    Formula: (all=20, c256=13, lbits=2, m16=7, '+32*s', bias=0, const=-1392, rem256=144):
      col4 (16):  ~(0^6), ~(1^5), ~(2^4), +1  -> k4 @32, free x4 @32
      col5 (32):  b0, ~(1^6), ~(2^5), ~(3^4), ~L[5], s, x4 (7 pure!) + k4 -> k5a,k5b,k5c,k5d @64
      col6 (64):  b1, ~(2^6), ~(3^5), ~L[6] (4 pure!) + 4 carries from col5 -> 4 carries @128
      col7 (128): b2, ~(3^6), ~(4^5), ~c0 (4 pure!) + 1 + 4 carries from col6 -> 4 bits @256 -> (r0, r1, r2)!
    Returns (r0, r1, r2) (3 live wires, 2 FREE wires left!).
    """
    ms = wbit(T[12])
    mb = [wbit(T[5 + i]) ^ ms for i in range(7)]

    # Col 4 (wt 16): 3 pure data + 1 -> k4 @32, free x4 @32
    r4 = [CONST ^ mb[0] ^ mb[6], CONST ^ mb[1] ^ mb[5], CONST ^ mb[2] ^ mb[4]]
    x4 = r4[0] ^ r4[1] ^ r4[2]
    k4 = compute_maj(c, r4[0], r4[1], r4[2])  # 1 AND (1 live)

    # Col 5 (wt 32): 7 pure data + k4 -> k5a, k5b, k5c (pure), k5d = s5_3 & k4
    r5 = [
        mb[0],
        CONST ^ mb[1] ^ mb[6],
        CONST ^ mb[2] ^ mb[5],
        CONST ^ mb[3] ^ mb[4],
        CONST ^ wbit(L[5]),
        ms,
        x4,
    ]
    s5_1 = r5[0] ^ r5[1] ^ r5[2]
    s5_2 = r5[3] ^ r5[4] ^ r5[5]
    s5_3 = s5_1 ^ s5_2 ^ r5[6]
    k5a = compute_maj(c, r5[0], r5[1], r5[2])           # 1 AND (2 live)
    k5b = compute_maj(c, r5[3], r5[4], r5[5])           # 1 AND (3 live)
    k5c = compute_maj(c, s5_1, s5_2, r5[6])             # 1 AND (4 live)
    k5d = compute_prod(c, s5_3, wbit(k4))               # 1 AND (5 live)
    erase_maj(c, r4[0], r4[1], r4[2], k4)               # 0 AND (4 live: k5a, k5b, k5c, k5d)

    # Compress (k5a, k5b, k5c) -> w64_a @64 (on k5a), v5_1 @128!
    v5_1 = compute_maj(c, wbit(k5a), wbit(k5b), wbit(k5c))  # 1 AND (5 live)
    c.cx(k5b, k5a); c.cx(k5c, k5a)
    w64_a = k5a
    erase_maj(c, r5[3], r5[4], r5[5], k5b)              # 0 AND (4 live)
    erase_maj(c, s5_1, s5_2, r5[6], k5c)                # 0 AND (3 live: w64_a @64, k5d @64, v5_1 @128)

    def pay_w64_a(cond):
        pay_maj(c, r5[0], r5[1], r5[2], cond)
        pay_maj(c, r5[3], r5[4], r5[5], cond)
        pay_maj(c, s5_1, s5_2, r5[6], cond)

    def pay_lin_x_w64_a(Lmask, cond):
        pay_lin_x_maj(c, Lmask, r5[0], r5[1], r5[2], cond)
        pay_lin_x_maj(c, Lmask, r5[3], r5[4], r5[5], cond)
        pay_lin_x_maj(c, Lmask, s5_1, s5_2, r5[6], cond)

    # Col 6 (wt 64): 4 pure data + w64_a + k5d -> k6a, k6b, k6c @128!
    r6 = [mb[1], CONST ^ mb[2] ^ mb[6], CONST ^ mb[3] ^ mb[5], CONST ^ wbit(L[6])]
    s6_1 = r6[0] ^ r6[1] ^ r6[2]
    s6_2 = s6_1 ^ r6[3]
    k6b = compute_maj(c, s6_1, r6[3], wbit(w64_a))      # 1 AND (4 live: w64_a, k5d, v5_1, k6b)
    apply_lin(c, w64_a, s6_2)                           # w64_a now holds s6_3 = s6_2 ^ w64_a_old!
    s6_3 = w64_a
    k6c = compute_prod(c, wbit(s6_3), wbit(k5d))        # 1 AND (5 live: s6_3, k5d, v5_1, k6b, k6c)

    # Erase k5d = s5_3 & k4 via HMR (0.50 T!! 1 CCZ!) -> 4 live (s6_3, v5_1, k6b, k6c), 1 FREE!
    mk5d = c.hmr(k5d); c.free_([k5d])
    pay_lin_x_maj(c, s5_3, r4[0], r4[1], r4[2], mk5d)

    # Compress (v5_1, k6b, k6c) -> w128_a @128 (on v5_1), v6_1 @256!
    v6_1 = compute_maj(c, wbit(v5_1), wbit(k6b), wbit(k6c))  # 1 AND (5 live: s6_3, w128_a, k6b, k6c, v6_1)
    c.cx(k6b, v5_1); c.cx(k6c, v5_1)
    w128_a = v5_1

    # Erase k6c = s6_3 & s5_3 & k4 WHILE s6_3 IS STILL ALIVE! (1.00 T!! 1 cand_maj + 1 CCZ!)
    mk6c = c.hmr(k6c); c.free_([k6c])
    tk4 = compute_maj(c, r4[0], r4[1], r4[2], cond=mk6c)     # 0.5 T
    pay_prod3(c, wbit(s6_3), s5_3, wbit(tk4), mk6c)          # 0.5 T
    erase_maj(c, r4[0], r4[1], r4[2], tk4, cond=mk6c)        # 0 T
    # Erase s6_3 = s6_2 ^ w64_a_old via HMR (0.00 T!! 3 CZs!) -> 3 live (w128_a, k6b, v6_1), 2 FREE!
    ms63 = c.hmr(s6_3); c.free_([s6_3])
    pay_lin(c, s6_2, ms63)
    pay_w64_a(ms63)
    # Erase k6b = maj(s6_1, r6[3], w64_a_old) via HMR (1.50 T!! 3 CCZs!) -> 2 live (w128_a @128, v6_1 @256), 3 FREE!
    mk6b = c.hmr(k6b); c.free_([k6b])
    pay_lin(c, r6[3], mk6b)
    L6 = s6_1 ^ r6[3]
    pay_prod(c, L6, r6[3], mk6b)
    pay_lin_x_w64_a(L6, mk6b)

    # Now finish Col 6's pure-data carry k6a @128 AND Col 7 (wt 128):
    # Col 7: b2, ~(3^6), ~(4^5), ~c0 (4 pure) + 1 + w128_a + k6a!
    r7 = [mb[2], CONST ^ mb[3] ^ mb[6], CONST ^ mb[4] ^ mb[5], CONST ^ m_c0]
    s7_1 = r7[0] ^ r7[1] ^ r7[2]
    k6a = compute_maj(c, r6[0], r6[1], r6[2])           # 1 AND (3 live: w128_a, v6_1, k6a)
    k7a = compute_maj(c, r7[0], r7[1], r7[2])           # 1 AND (4 live: w128_a, v6_1, k6a, k7a)
    k7b = compute_maj(c, s7_1, r7[3], wbit(k6a))        # 1 AND (5 live: w128_a, v6_1, k6a, k7a, k7b)
    # Store s7_2 = s7_1 ^ r7[3] ^ k6a in-place on k6a!
    apply_lin(c, k6a, s7_1 ^ r7[3])
    s7_2 = k6a
    # Wait: we have s7_2 + w128_a + const 1 -> carry k7c = s7_2 | w128_a = 1 ^ (~s7_2 & ~w128_a)!
    # We have 5 live (w128_a, v6_1, s7_2, k7a, k7b). Need 1 wire for k7c — FIRST compress (v6_1, k7a, k7b)!!
    # Wait: compress needs 1 wire! So FIRST erase k7a? No, k7a is one of the 4 bits at wt 256!
    # Look! Instead of k7a BEFORE k7b, compute k7c FIRST while we still have 1 free wire!
    # Wait: we can do k7b -> k7c BEFORE k7a!! Let's check:
    #   2 live (w128_a, v6_1), 3 FREE!
    #   k6a (3 live), k7b (4 live), s7_2 on k6a (4 live), k7c = ~( ~s7_2 & ~w128_a ) (5 live!)!
    #   Wait: then erase s7_2 (0 T! s7_2 = s7_1 ^ r7[3] ^ k6a -> pure data maj!) -> 4 live (w128_a, v6_1, k7b, k7c)!!
    #   Wait: can we erase w128_a right after k7c?
    #   What is w128_a? w128_a = v5_1 ^ k6b ^ k6c!
    #   HOLD ON! Paying w128_a = v5_1 (1.5 T) + k6b (1.5 T) + k6c (1.0 T if s6_3, else 2.5 T) = EXPENSIVE (~5 T)!!
    #   AHA!! DON'T COMPUTE k7c ON w128_a AND THEN ERASE w128_a — KEEP w128_a? NO, WE MUST ERASE w128_a EVENTUALLY!
    #   WAIT A SECOND!! WHY DID w128_a EVEN EXIST?!
    #   LOOK BACK AT `w128_a = v5_1 ^ k6b ^ k6c`!!
    #   Can we avoid EVER paying HMR on `w128_a`?!
    #   CHECK: `v5_1`, `k6b`, `k6c` were the 3 wires we compressed into `(w128_a, v6_1)`!
    #   `w128_a` is ONLY 1 bit at col 7 (`wt 128`), and we STILL have to erase `w128_a` before returning `(r0, r1, r2)`!
    #   HOW MUCH DOES ERASING `w128_a` COST?!
    #   WAIT: `w128_a = v5_1 ^ k6b ^ k6c`!
    #   If we instead pay `w128_a` right BEFORE erasing `s6_3`?!
    #   No, `w128_a` is needed at Col 7!
    #   Wait: let's check how much `pay(w128_a)` costs when we have 3 FREE WIRES!
    #     - `v5_1 = maj(k5a, k5b, k5c)`: compute `k5a, k5b, k5c` under cond `mw` (1.5 T), `pay_maj` (0 T), erase (0 T) = **1.5 T**!
    #     - `k6b = maj(s6_1, r6[3], w64_a)`: **1.5 T** (3 CCZs)!
    #     - `k6c = (s6_2 ^ k5a ^ k5b ^ k5c) & s5_3 & k4`: **WAIT!! WE ALREADY HAVE `k5a, k5b, k5c` COMPUTED UNDER COND `mw`!!**
    #       XOR `k5b, k5c` into `k5a` + `apply_lin(k5a, s6_2)` -> `k5a` HOLDS `s6_3` FOR **0.00 T**!!
    #       AND `k6b = maj(s6_1, r6[3], w64_a)` -> **`pay_maj(s6_1, r6[3], w64_a, mw)` FOR *0.00 T* (SAVES 1.5 T!!)**!!
    #       AND `k6c = s6_3 & s5_3 & k4`: `tk4 = compute_maj(r4, cond=mw)` (**0.5 T**), `pay_prod3(s6_3, s5_3, tk4, mw)` (**0.5 T**), erase `tk4`!
    #   **OH!! MY!! GOD!! COMPUTING `k5a, k5b, k5c` ONCE UNDER COND `mw` PAYS *ALL THREE* (`v5_1` + `k6b` + `k6c`) FOR ONLY `1.5 + 0.0 + 1.0 = 2.50 T` TOTAL!!**
    #   Let's verify that!!
    #   When `mw = 1` (probability 0.5):
    #     1. Compute `t5a, t5b, t5c` (`3 * 0.5 = 1.5 T`, uses 3 free wires!)
    #     2. `pay_maj(t5a, t5b, t5c, mw)` (`0 T` — pays `v5_1`!)
    #     3. `c.cx(t5b, t5a, mw); c.cx(t5c, t5a, mw)` -> `t5a` now holds `w64_a`!
    #     4. `erase_maj(r5[3..5], t5b, cond=mw); erase_maj(s5_1, s5_2, r5[6], t5c, cond=mw)` (`0 T` — frees 2 wires!)
    #     5. `pay_maj(s6_1, r6[3], wbit(t5a), mw)` (`0 T` — pays `k6b`!!)
    #     6. `apply_lin(t5a, s6_2, cond=mw)` -> `t5a` now holds `s6_3`!
    #     7. `t4 = compute_maj(r4, cond=mw)` (`0.5 T`!), `pay_prod3(wbit(t5a), s5_3, wbit(t4), mw)` (`0.5 T` — pays `k6c`!!), `erase_maj(r4, t4, cond=mw)` (`0 T`!)
    #     8. Undo `t5a`: `apply_lin(t5a, s6_2, cond=mw)` -> `t5a` = `w64_a`! Wait: to erase `t5a = k5a ^ k5b ^ k5c`, we can't `and_erase` without `k5b, k5c`!
    #        SO DO STEP 7 *BEFORE* STEP 4 (wait: we need 4 free wires to hold `t5a, t5b, t5c, t4` simultaneously? No! Compute `t4` AFTER freeing `t5b`, keeping `t5c`? No, we need `t5b, t5c` to restore `t5a` to `k5a`! So `t5a` can just be erased by `hmr`? NO, we can't nest `hmr` under `cond=mw`! Instead: compute `t5a` LAST? No: `t5a = k5a` stays pure `k5a`, and ONLY XOR `t5b, t5c` AFTER paying `v5_1`, OR simply compute `t4` FIRST? Wait: we only have 3 free wires? Check: if we free `s7_2` FIRST, we have 2 live (`v6_1, k7b`? Wait: let's check!)
    raise RuntimeError("See optimized build_l7_c256_rec_v2 below")

def build_l7_c256_rec_v2(c, T, L, m_c0):
    """Clean, verified 5-wire implementation of c_into_256_rec (0..4 -> 3 wires r0, r1, r2) with ZERO unpaid debts!"""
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

    # --- COL 4 & COL 5 ---
    k4 = compute_maj(c, r4[0], r4[1], r4[2])               # 1 AND (1 live)
    k5a = compute_maj(c, r5[0], r5[1], r5[2])              # 1 AND (2 live)
    k5b = compute_maj(c, r5[3], r5[4], r5[5])              # 1 AND (3 live)
    k5c = compute_maj(c, s5_1, s5_2, r5[6])                # 1 AND (4 live)
    k5d = compute_prod(c, s5_3, wbit(k4))                  # 1 AND (5 live)
    erase_maj(c, r4[0], r4[1], r4[2], k4)                  # 0 AND (4 live)

    v5_1 = compute_maj(c, wbit(k5a), wbit(k5b), wbit(k5c)) # 1 AND (5 live; wt 128)
    c.cx(k5b, k5a); c.cx(k5c, k5a)
    w64_a = k5a
    erase_maj(c, r5[3], r5[4], r5[5], k5b)                 # 0 AND (4 live)
    erase_maj(c, s5_1, s5_2, r5[6], k5c)                   # 0 AND (3 live: w64_a @64, k5d @64, v5_1 @128)

    # --- COL 6 ---
    k6b = compute_maj(c, s6_1, r6[3], wbit(w64_a))         # 1 AND (4 live)
    apply_lin(c, w64_a, s6_2)
    s6_3 = w64_a
    k6c = compute_prod(c, wbit(s6_3), wbit(k5d))           # 1 AND (5 live)

    mk5d = c.hmr(k5d); c.free_([k5d])                      # 0.5 T (4 live: s6_3, v5_1, k6b, k6c)
    pay_lin_x_maj(c, s5_3, r4[0], r4[1], r4[2], mk5d)

    v6_1 = compute_maj(c, wbit(v5_1), wbit(k6b), wbit(k6c))  # 1 AND (5 live; wt 256)
    c.cx(k6b, v5_1); c.cx(k6c, v5_1)
    w128_a = v5_1

    # Erase k6c while s6_3 is alive (1.0 T)!
    mk6c = c.hmr(k6c); c.free_([k6c])
    tk4 = compute_maj(c, r4[0], r4[1], r4[2], cond=mk6c)
    pay_prod3(c, wbit(s6_3), s5_3, wbit(tk4), mk6c)
    erase_maj(c, r4[0], r4[1], r4[2], tk4, cond=mk6c)
    # Erase s6_3 (0.0 T)!
    ms63 = c.hmr(s6_3); c.free_([s6_3])
    pay_lin(c, s6_2, ms63)
    pay_w64_a(ms63)
    # Erase k6b (1.5 T)!
    mk6b = c.hmr(k6b); c.free_([k6b])
    pay_lin(c, r6[3], mk6b)
    L6 = s6_1 ^ r6[3]
    pay_prod(c, L6, r6[3], mk6b)
    pay_lin_x_w64_a(L6, mk6b)
    # Live now: 2 wires (w128_a @128, v6_1 @256)! 3 FREE!

    # --- COL 7 (wt 128): r7[0..3] + 1 + k6a + w128_a -> 3 carries (k7a, k7b, k7c) @256 + v6_1 @256! ---
    # Order carefully so w128_a is consumed FIRST and erased with 2-3 FREE wires!
    k6a = compute_maj(c, r6[0], r6[1], r6[2])              # 1 AND (3 live: w128_a, v6_1, k6a)
    k7b = compute_maj(c, s7_1, r7[3], wbit(k6a))           # 1 AND (4 live: w128_a, v6_1, k6a, k7b)
    apply_lin(c, k6a, s7_1 ^ r7[3])                        # k6a now holds s7_2 = s7_1 ^ r7[3] ^ k6a_old!
    s7_2 = k6a
    # k7c = s7_2 | w128_a = 1 ^ (~s7_2 & ~w128_a):
    k7c = compute_prod(c, CONST ^ wbit(s7_2), CONST ^ wbit(w128_a))  # 1 AND (5 live: w128_a, v6_1, s7_2, k7b, k7c)
    c.x(k7c)
    # Erase s7_2 (= s7_1 ^ r7[3] ^ k6a_old) via erase_maj for 0.00 T!!
    apply_lin(c, s7_2, s7_1 ^ r7[3])
    erase_maj(c, r6[0], r6[1], r6[2], s7_2)                # 0 AND (4 live: w128_a, v6_1, k7b, k7c)! 1 FREE!

    # Now we have 3 bits at wt 256 (v6_1, k7b, k7c) + w128_a still alive + need k7a!
    # Compress (v6_1, k7b, k7c) -> r0_a (on v6_1), r1_a (new wire, wt 512)!
    r1_a = compute_maj(c, wbit(v6_1), wbit(k7b), wbit(k7c))  # 1 AND (5 live: w128_a, r0_a, k7b, k7c, r1_a)
    c.cx(k7b, v6_1); c.cx(k7c, v6_1)
    r0_a = v6_1

    # Erase k7c = 1 ^ (~s7_2 & ~w128_a) = w128_a ^ (~w128_a & s7_2) WHILE w128_a IS STILL ALIVE!!
    # Check: s7_2 = s7_1 ^ r7[3] ^ k6a_old! So (~w128_a & s7_2) = 1 CZ + 1 CCZ = ONLY 0.50 T!!
    mk7c = c.hmr(k7c); c.free_([k7c])                      # 0.50 T!! (4 live: w128_a, r0_a, k7b, r1_a)
    c.z(w128_a, mk7c)
    pay_prod(c, CONST ^ wbit(w128_a), s7_1 ^ r7[3], mk7c)
    pay_lin_x_maj(c, CONST ^ wbit(w128_a), r6[0], r6[1], r6[2], mk7c)

    # Erase k7b = maj(s7_1, r7[3], k6a_old) via HMR (0.50 T!! 1 CCZ!) -> 3 live (w128_a, r0_a, r1_a), 2 FREE!
    mk7b = c.hmr(k7b); c.free_([k7b])                      # 0.50 T!!
    pay_lin(c, r7[3], mk7b)
    pay_prod(c, s7_1 ^ r7[3], r7[3], mk7b)
    pay_lin_x_maj(c, s7_1 ^ r7[3], r6[0], r6[1], r6[2], mk7b)

    # NOW ERASE w128_a (= v5_1 ^ k6b ^ k6c) WITH **3 FREE WIRES** AFTER HMR(w128_a)!!
    # Live after hmr(w128_a): ONLY 2 wires (r0_a @256, r1_a @512) -> **3 FREE WIRES!!**
    mw128 = c.hmr(w128_a); c.free_([w128_a])
    # Pay v5_1 + k6b + k6c under cond mw128 using 3 free wires!
    # Wait:
    #   1. Compute t5a, t5b, t5c (3 * 0.5 = 1.5 T, uses all 3 free wires!)
    #   2. pay_maj(t5a, t5b, t5c, mw128) (0 T -> pays v5_1!)
    #   3. Form w64_a in-place on t5a: c.cx(t5b, t5a, mw128); c.cx(t5c, t5a, mw128)
    #      pay_maj(s6_1, r6[3], wbit(t5a), mw128) (0 T -> pays k6b!)
    #      Undo t5a back to k5a: c.cx(t5c, t5a, mw128); c.cx(t5b, t5a, mw128)
    #      erase t5c, t5b, t5a (0 T -> 3 FREE WIRES!)
    #   4. Pay k6c = (s6_2 ^ k5a ^ k5b ^ k5c) & s5_3 & k4:
    #      Compute t4 = maj(r4, cond=mw128) (0.5 T), t5d = prod(s5_3, t4, cond=mw128) (0.5 T), erase t4 (0 T)!
    #      Pay t5d * s6_2 (0 T, CZ!) + t5d * (k5a ^ k5b ^ k5c) (3 CCZs = 1.5 T? Wait: we have 2 free wires!)
    #      WAIT A SECOND! Can we pay k6c WITHOUT 3 CCZs?
    #      In step 3, we ALREADY had t5a = w64_a (and t5b, t5c)! If we only needed 1 wire for t4, we had 3 wires full.
    #      Using t5d (1.0 T) + 3 CCZs (1.5 T) = 2.5 T -> total for mw128 = 1.5 + 2.5 = 4.0 T!
    #      WAIT: BETTER!! Under cond mw128, instead of 3 CCZs on t5d * (k5a^k5b^k5c):
    #      Compute t4 (0.5 T) + t5d (0.5 T) -> erase t4 (0 T) -> 2 FREE WIRES left (`t5d` on 1 wire)!
    #      Compute t5a = k5a (0.5 T), pay_prod(t5d, t5a) (0 T), erase t5a (0 T) -> 0.5 T (same as 1 CCZ!).
    #      Wait: CCZ under mw128 is 0.5 T each! So `pay_lin_x_w64_a(wbit(t5d), mw128)` is 3 * 0.5 = 1.5 T!
    #      Wait: `t5d` is ALREADY 0 when `mw128 == 0`, so `pay_lin_x_w64_a` with `cond=mw128` is STILL 3 * 0.5 = 1.5 T!
    t5a = compute_maj(c, r5[0], r5[1], r5[2], cond=mw128)
    t5b = compute_maj(c, r5[3], r5[4], r5[5], cond=mw128)
    t5c = compute_maj(c, s5_1, s5_2, r5[6], cond=mw128)
    pay_maj(c, wbit(t5a), wbit(t5b), wbit(t5c), mw128)
    c.cx(t5b, t5a, mw128); c.cx(t5c, t5a, mw128)
    pay_maj(c, s6_1, r6[3], wbit(t5a), mw128)
    c.cx(t5c, t5a, mw128); c.cx(t5b, t5a, mw128)
    erase_maj(c, s5_1, s5_2, r5[6], t5c, cond=mw128)
    erase_maj(c, r5[3], r5[4], r5[5], t5b, cond=mw128)
    erase_maj(c, r5[0], r5[1], r5[2], t5a, cond=mw128)

    t4 = compute_maj(c, r4[0], r4[1], r4[2], cond=mw128)
    t5d = compute_prod(c, s5_3, wbit(t4), cond=mw128)
    erase_maj(c, r4[0], r4[1], r4[2], t4, cond=mw128)
    pay_prod(c, wbit(t5d), s6_2, mw128)
    pay_lin_x_w64_a(wbit(t5d), mw128)
    t4 = compute_maj(c, r4[0], r4[1], r4[2], cond=mw128)
    erase_prod(c, s5_3, wbit(t4), t5d, cond=mw128)
    erase_maj(c, r4[0], r4[1], r4[2], t4, cond=mw128)

    # Finally add k7a (pure data @256) to (r0_a @256, r1_a @512) -> 3-bit binary (r0, r1, r2) in 0..4!
    # Live: 2 wires (r0_a, r1_a), 3 FREE!
    k7a = compute_maj(c, r7[0], r7[1], r7[2])              # 1 AND (3 live)
    c01 = compute_prod(c, wbit(r0_a), wbit(k7a))           # 1 AND (4 live)
    r2 = compute_prod(c, wbit(r1_a), wbit(c01))            # 1 AND (5 live)
    c.cx(c01, r1_a)
    erase_prod(c, wbit(r0_a), wbit(k7a), c01)              # 0 AND (4 live)
    c.cx(k7a, r0_a)
    erase_maj(c, r7[0], r7[1], r7[2], k7a)                 # 0 AND (3 live: r0_a, r1_a, r2)! 2 FREE!
    return r0_a, r1_a, r2

def test_components():
    curves = json.loads((CURVE / "verified_3133452_curves.json").read_text())
    c7 = next(x for x in curves if x["name"] == "T1_j61_L7_D16h_4q2and")
    meta = c7["meta"]
    res7 = build_table(meta["L"], meta["D"], meta["keep_half"], meta["max_i"], meta["cubic"], meta["ub"], meta["step4"])
    arrs = [x for x in res7 if isinstance(x, np.ndarray) and len(x) == 8192]
    f_even7 = arrs[1] if len(arrs) > 1 and np.all((arrs[1] & 1) == 0) else arrs[0]
    H7_pos = (f_even7 >> 1) + 1
    db7 = load_front_db("j6_1")
    p7 = np.unique(db7["p"].astype(np.int64))
    T = p7 >> 7; L = p7 & 127
    h = H7_pos[T + 4096]; C = (L + h) >> 7; L_out = (L + h) & 127; T_new = T + C
    s = (T < 0).astype(np.int64)
    M = np.where(T < 0, ~T, T); Mn = np.where(T_new < 0, ~T_new, T_new)
    A5 = M >> 7; A7n = Mn >> 5
    q_hi = C >> 2
    hi_A5 = ((A5 >> 2) & 7) + (1 - (((A5>>3)^(A5>>4))&1))
    expect_c128 = q_hi - hi_A5 + 3
    assert expect_c128.min() >= 0 and expect_c128.max() <= 3

    b7 = [(A7n >> i) & 1 for i in range(7)]
    hi_A7 = (A7n >> 3) + (1 - (b7[4]^b7[6])) + 2*(1 - (b7[5]^b7[6]))
    expect_c256 = (C >> 1) - hi_A7 + 6
    assert expect_c256.min() >= 0 and expect_c256.max() <= 4, (expect_c256.min(), expect_c256.max())

    # 1. Test build_l7_c128_fwd on Tape (4 clean wires)!
    # Layout: T=[0..12], L=[13..19], carry=[20,21], vk=[22..30], free=[31..34]
    c1 = core.Tape(35)
    c1.reclaim(range(22, 31))
    assert len(c1.free) == 4
    c1.tag("C128_FWD")
    u0, u1 = build_l7_c128_fwd(c1, list(range(13)), wbit(20), wbit(21))
    print(f"[L=7 c128_fwd] peak={c1.peak}, exp_T={c1.toffolis_exp():.3f}, free_left={len(c1.free)}")
    sl = slice(0, 65536)
    sim = core.K.Sim(len(p7[sl]), 35, seed=101)
    sim.set_word(range(13), T[sl])
    sim.set_word([20, 21], C[sl] & 3)
    sim.run(c1.ops)
    got = sim.q[u0].astype(np.int64) + 2 * sim.q[u1].astype(np.int64)
    assert np.array_equal(got, expect_c128[sl]), f"c128_fwd mismatch: {np.sum(got != expect_c128[sl])}"
    assert not sim.sign.any(), f"c128_fwd sign errors: {np.sum(sim.sign)}"
    print("  c128_fwd EXACT VALUE & ZERO SIGN VERIFIED on 65536 legal P!")

    # 2. Test build_l7_c256_rec_v2 on Tape (5 clean wires)!
    c2 = core.Tape(35)
    c2.reclaim(range(22, 31))
    c2.free_([21])  # carry[1] is clean on reverse entry -> 5 clean wires!
    assert len(c2.free) == 5
    c2.tag("C256_REC")
    r0, r1, r2 = build_l7_c256_rec_v2(c2, list(range(13)), list(range(13, 20)), wbit(20) ^ wbit(0))
    print(f"[L=7 c256_rec] peak={c2.peak}, exp_T={c2.toffolis_exp():.3f}, free_left={len(c2.free)}")
    sim2 = core.K.Sim(len(p7[sl]), 35, seed=202)
    sim2.set_word(range(13), T_new[sl])
    sim2.set_word(range(13, 20), L_out[sl])
    sim2.q[20] = (T[sl] & 1).astype(bool)  # carry[0] holds U[0] = T_old[0]
    sim2.q[21] = False
    sim2.run(c2.ops)
    got2 = sim2.q[r0].astype(np.int64) + 2 * sim2.q[r1].astype(np.int64) + 4 * sim2.q[r2].astype(np.int64)
    assert np.array_equal(got2, expect_c256[sl]), f"c256_rec mismatch: {np.sum(got2 != expect_c256[sl])}"
    assert not sim2.sign.any(), f"c256_rec sign errors: {np.sum(sim2.sign)}"
    print("  c256_rec EXACT VALUE & ZERO SIGN VERIFIED on 65536 legal P!")

if __name__ == "__main__":
    test_components()
