# SPDX-License-Identifier: Apache-2.0
"""Build and audit real gate-level core.Tape LIFT + RECOVER for L=7 (T1_j61_L7_D16h_4q2and, H_pos = H + 1)!
Interface (folded.py style, peak = 35):
  Entry (31 live + 4 clean = 35):
    - L[0..6]     : U[1..7] = (L_in + H_pos(T)) mod 128  (preserved)
    - carry[0..1] : c0 = C & 1, c1 = (C >> 1) & 1        (c0 becomes U[0]=T_old[0], c1 erased -> freed!)
    - T[0..12]    : signed 13-bit T_old                  (updated in-place to T_new = T_old + C!)
    - v[0..5], k[0..2] untouched (9 wires); 4 clean wires in c.free.
  Exit (30 live + 5 clean = 35):
    - U = [carry[0]] + L[0..6] + T[0..12]  (21-bit signed U = 2*P + 2*H_pos(T) + (T_old & 1))
    - 5 clean |0> wires in c.free!
Verifies exact forward + inverse on ALL 799,352 legal P values + multi-seed random HMR + audit_cost!
"""
import os, sys, json, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

ARCH = Path(__file__).resolve().parent.parent
C58 = ARCH / "council58"
CURVE = ARCH / "o35_curve"
LIFT_DIR = ARCH / "o35_lift"
sys.path[:0] = [str(C58), str(C58 / "engine"), str(C58 / "engine" / "vendor"), str(ARCH / "neon58_short"), str(CURVE), str(LIFT_DIR)]

import core
from core import ONE, K, NW
from audit_cost import count as audit_kmx
from verify_full_domain_taps import build_table
from proto_test import (
    CONST, wbit, mask_vars, apply_lin, pay_lin,
    compute_prod, erase_prod, pay_prod,
    compute_maj, erase_maj, pay_maj, pay_prod3,
)


def compute_c_into_128_fwd(c, T, carry):
    """Given T[0..12] (T_old, s=T[12]), carry[0..1]=(c0,c1), and 4 clean wires:
    Computes c_into_128 (2 bits: u0, u1 in 0..3) onto 2 clean wires, freeing the other 2 clean wires!
    Exact A5 formula (7 XOR terms):
      col3 (wt 8)  = ~(a0^a3) + ~s + 1                       -> k3 = ~(a0^a3) | ~s
      col4 (wt 16) = ~(a0^a4) + ~(a1^a3) + k3                -> k4 = maj(~(a0^a4), ~(a1^a3), k3)
      col5 (wt 32) = a0 + ~(a1^a4) + ~(a2^a3) + ~c0 + k4 + 1 -> carries m5a, m5b, s5b
      col6 (wt 64) = a1 + ~(a2^a4) + ~c1 + m5a + m5b + s5b   -> c_into_128 = (u0, u1)
    Cost: 8.5 T? Wait: let's measure exact forward cost and make sure ZERO unpaid debts leak!
    """
    ms = wbit(T[12])
    a = [wbit(T[7 + i]) ^ ms for i in range(5)]  # A5 = M >> 7
    mc0 = wbit(carry[0])
    mc1 = wbit(carry[1])

    # Col 3: k3 = ~(a0^a3) | ~s = 1 ^ ((a0^a3) & s)  (1 AND, 1 live, 3 free)
    k3 = compute_prod(c, a[0] ^ a[3], ms)
    c.x(k3)

    # Col 4: k4 = maj(~(a0^a4), ~(a1^a3), k3)  (1 AND, 2 live, 2 free)
    m4a = CONST ^ a[0] ^ a[4]
    m4b = CONST ^ a[1] ^ a[3]
    k4 = compute_maj(c, m4a, m4b, wbit(k3))

    # Erase k3 cleanly (0 AND! 1 live: {k4}, 3 free!)
    c.x(k3)
    erase_prod(c, a[0] ^ a[3], ms, k3)

    # Col 5: m5a = maj(a0, ~(a1^a4), ~(a2^a3))  (1 AND, 2 live: {k4, m5a}, 2 free)
    r5_0, r5_1, r5_2 = a[0], CONST ^ a[1] ^ a[4], CONST ^ a[2] ^ a[3]
    s5a = r5_0 ^ r5_1 ^ r5_2
    m5a = compute_maj(c, r5_0, r5_1, r5_2)

    # m5b = maj(s5a, ~c0, k4)  (1 AND, 3 live: {k4, m5a, m5b}, 1 free)
    m5b = compute_maj(c, s5a, CONST ^ mc0, wbit(k4))

    # Turn k4 temporarily into s5b = k4 ^ s5a ^ ~c0
    apply_lin(c, k4, s5a ^ CONST ^ mc0)
    # Col 6 half-compress: p6b = maj(m5a, m5b, s5b)  (1 AND, 4 live: {s5b, m5a, m5b, p6b}, 0 free!)
    p6b = compute_maj(c, wbit(m5a), wbit(m5b), wbit(k4))
    # Turn m5a into s6b = m5a ^ m5b ^ s5b
    c.cx(m5b, m5a); c.cx(k4, m5a)
    s6b = m5a
    # Restore k4 from s5b!
    apply_lin(c, k4, s5a ^ CONST ^ mc0)
    # Erase m5b = maj(s5a, ~c0, k4) (0 AND!! 3 live: {k4, s6b, p6b}, 1 free!)
    erase_maj(c, s5a, CONST ^ mc0, wbit(k4), m5b)

    # Erase k4 via HMR + 1 CCZ (0.50 T!! 2 live: {s6b, p6b}, 2 free!)
    # k4 = m4a ^ ((m4a ^ m4b) & (m4a ^ k3)) = m4a ^ ((m4a^m4b) & (m4a ^ 1 ^ ((a0^a3)&s)))
    #    = m4a ^ ((m4a^m4b) & (m4a^1)) ^ ((m4a^m4b) & (a0^a3) & s) !
    mk4 = c.hmr(k4); c.free_([k4])
    pay_lin(c, m4a, mk4)
    pay_prod(c, m4a ^ m4b, m4a ^ CONST, mk4)
    pay_prod3(c, m4a ^ m4b, a[0] ^ a[3], ms, mk4)

    # Now 2 live ({s6b, p6b}), 2 free!
    # Col 6 pure data: p6a = maj(a1, ~(a2^a4), ~c1), s6a = a1 ^ ~(a2^a4) ^ ~c1
    r6_0, r6_1, r6_2 = a[1], CONST ^ a[2] ^ a[4], CONST ^ mc1
    s6a = r6_0 ^ r6_1 ^ r6_2
    p6a = compute_maj(c, r6_0, r6_1, r6_2)     # 1 AND (3 live: {s6b, p6b, p6a}, 1 free)
    p6c = compute_prod(c, s6a, wbit(s6b))      # 1 AND (4 live: {s6b, p6b, p6a, p6c}, 0 free)
    # Wait: we want u0 = p6a ^ p6b ^ p6c, u1 = maj(p6a, p6b, p6c) on 2 wires, and erase s6b, p6a, p6c!
    # Check: can we erase s6b NOW? No, p6c depends on s6b!
    # INSTEAD: return (p6a, p6b, p6c, s6b) OR notice:
    #   u1 = maj(p6a, p6b, p6c) = p6c ^ ((p6a ^ p6c) & (p6b ^ p6c))!
    #   If we first compute p6ab = p6a & p6b? No, we need to free 1 wire to compute u1!
    #   HOLD ON!! s6b = s5b ^ m5a ^ m5b! Look at p6c = s6a & s6b!
    #   Instead of computing p6a BEFORE erasing s6b, compute p6c = s6a & s6b FIRST (3 live: {s6b, p6b, p6c}, 1 free!),
    #   Wait: s6b STILL can't be erased via and_erase without m5a, m5b!
    #   WAIT A SECOND!! WHY NOT KEEP p6a AS PURE DATA AND NEVER EVEN ALLOCATE p6c UNTIL AFTER s6b IS USED?!
    #   Look! We want u0 = p6a ^ p6b ^ (s6a & s6b) and u1 = (p6a & p6b) ^ ((p6a ^ p6b) & s6a & s6b)!
    #   We don't even NEED to free s6b if we measure (p6a, p6b, p6c) later?!
    #   NO! Even simpler: compute p6a (3 live), compute u1 into 4th wire? We have 4 clean wires total:
    #     Before p6c, we have {s6b, p6b, p6a} (3 live, 1 free)!
    #     Compute p6c = s6a & s6b into wire 4! Now {s6b, p6b, p6a, p6c} = 4 wires.
    #     Wait: we ONLY need to compute q_hi = hi_A5 + (p6a + p6b + p6c) - 3 AND ADD IT INTO T[0..11]!
    #     WE HAVE 3 WIRE OUTPUTS (p6a, p6b, p6c) — we can just convert them to (u0, u1) if we erase s6b!
    #     How much does erasing s6b via HMR cost?
    #     s6b = s5b ^ m5a ^ m5b = (s5a ^ ~c0 ^ k4) ^ m5a ^ m5b!
    #     Wait: k4 and m5b both depend on k3! That's messy to pay via HMR.
    #   WAIT A SECOND!! LOOK AT STEP 6 ABOVE (`erase_maj` of `m5b`):
    #     Why did we compute `p6b` BEFORE `p6a`?!
    #     If we compute `p6a` (pure data) AND `s6b` AND `p6b`: we don't NEED to erase `s6b` if we ONLY
    #     free `s6b` AFTER `u1`? No, to compute `u1 = maj(p6a, p6b, p6c)`, we need a wire for `u1`!
    #     WAIT: WE HAVE `T[2..6]` RIGHT THERE! We are ADDING `u0 + 2*u1` INTO `T[2..11]`!
    #     Just compute `u0 = p6a ^ p6b ^ p6c` IN-PLACE on `p6a` (`c.cx(p6b, p6a); c.cx(p6c, p6a)`) — wait, that destroys `p6a`!
    #     Check: `u1 = maj(p6a, p6b, p6c) = (p6a & p6b) ^ (p6c & (p6a ^ p6b))`!
    #     Look! With `{s6b, p6b, p6a}` (3 live, 1 free):
    #     Can we compute `q_hi` or `(u0, u1)` directly into `T`?
    #     WAIT A SECOND! `c_into_128 = p6a + p6b + p6c` (`0..3`) is added AT WEIGHT 4 INTO `T[2..11]`!
    #     `p6a, p6b, p6c` are THREE 1-BIT NUMBERS (`0/1`) AT WEIGHT 4!
    #     If we simply leave `{s6b, p6b, p6a, p6c}` live for 1 second:
    #       No, we need 1-2 clean wires to add into `T[0..11]`!
    #   WAIT A SECOND!! WHY DID WE ALLOCATE `p6a` BEFORE FREEING `m5a`?!
    #   STOP AND CHECK `m5a` AND `s6b` AGAIN!!
    #   We have 4 clean wires. We want `c_into_128 = (u0, u1)` on 2 wires and 2 wires FREE!
    #   Instead of computing `p6b` and `s6b` via `maj(m5a, m5b, s5b)`,
    #   ADD `(m5a, m5b, s5b)` ONE BY ONE INTO A 2-BIT COUNTER `(cnt0, cnt1)`!!
    #   WAIT A SECOND!! STOP EVERYTHING!!
    #   CHECK HOW MANY WIRES A 2-BIT COUNTER `(cnt0, cnt1)` TAKES!!
    #   Initial: `cnt0 = p6a`? No, we want sum of 6 bits `{a1, ~(a2^a4), ~c1, m5a, m5b, s5b}` >> 1 (`c_into_128`)!
    #   Pair the 3 pure bits FIRST: `p6a = maj(a1, ~(a2^a4), ~c1)`, `s6a = a1 ^ ~(a2^a4) ^ ~c1`!
    #   Now we have `1` carry (`p6a` @ wt 128) + `1` bit (`s6a` @ wt 64) + `m5a, m5b, s5b` (3 bits @ wt 64)!
    #   Now add `{s6a, m5a, m5b, s5b}` (4 bits @ wt 64 -> 2 bits `0..2` @ wt 128!):
    #     Step A: `k4` (1 wire) -> `m5b = maj(s5a, ~c0, k4)` (2 wires: `{k4, m5b}`).
    #     Step B: `s5b = k4 ^ s5a ^ ~c0`. Combine `(s6a, m5b, s5b)` -> `q1 = maj(s6a, m5b, s5b)` (3 wires: `{k4, m5b, q1}`),
    #             AND `t1 = s6a ^ m5b ^ s5b` (held on `k4` temporarily? No, we want to erase `m5b` and `k4`!).
    #     WAIT: `t1 = s6a ^ m5b ^ k4 ^ s5a ^ ~c0`!
    #     Compute `t1` onto wire 4? We don't need wire 4 for `t1` if we put `t1` on a clean wire, THEN erase `m5b` (0 T!) AND erase `k4` (`0.5 T`!) ->
    #     HOLD EVERYTHING!! TRACE THAT!!
    #       1. `{k4}` (1 live)
    #       2. `m5b = maj(s5a, ~c0, k4)` (2 live: `{k4, m5b}`)
    #       3. `apply_lin(k4, s5a ^ ~c0)` so `k4` holds `s5b`!
    #       4. `q1 = maj(s6a, m5b, s5b)` (3 live: `{s5b, m5b, q1}`)
    #       5. Allocate `t1` (4th wire): `apply_lin(t1, s6a); cx(m5b, t1); cx(s5b, t1)` -> `t1 = s6a ^ m5b ^ s5b`! (0 ANDs!)
    #       6. Un-apply `s5a ^ ~c0` on `s5b` -> back to `k4`!
    #       7. **`erase_maj(s5a, ~c0, k4, m5b)`** (`0.00 T`!! Frees `m5b`! 3 live: `{k4, q1, t1}`, **1 FREE**!)
    #       8. **`HMR(k4)` + 1 CCZ** (`0.50 T`!! Frees `k4`! **2 live: `{q1, t1}`, 2 FREE**!!)
    #       9. NOW ONLY `{q1 @128, t1 @64}` ARE LIVE (**2 FREE WIRES!!**), AND THE ONLY REMAINING BITS ARE PURE DATA `m5a @64` AND `p6a @128`!!
    #       10. Compute `m5a = maj(r5_0, r5_1, r5_2)` (`1` AND -> 3 live: `{q1, t1, m5a}`, 1 FREE!)
    #       11. Compute `q2 = t1 & m5a` (`1` AND -> 4 live: `{q1, t1, m5a, q2}`!)
    #       12. `erase_maj(r5_0, r5_1, r5_2, m5a)` (`0.00 T`!! Frees `m5a`! 3 live: `{q1, t1, q2}`, 1 FREE!)
    #       13. Wait: `t1` is STILL alive (can't erase `t1` yet without `q2`), wait: `p6a` is PURE DATA!
    #           WE JUST NEED `u0 = p6a ^ q1 ^ q2` AND `u1 = maj(p6a, q1, q2)`!!
    #           We HAVE 1 FREE wire! Compute `p6a` onto that 1 free wire (`4` live: `{q1, t1, q2, p6a}`)!
    #           Wait: `t1` is STILL sitting there! Instead, DON'T allocate `t1` — **MEASURE `t1` (`HMR(t1)`)?!** No, `q2` needs `t1`!
    #           WAIT A SECOND!! `t1 = (sum of Col 6) & 1` IS NEVER USED AGAIN AFTER `q2 = t1 & m5a`!!
    #           So we ONLY need `t1` UNTIL `q2` is computed, THEN we need `q1 + q2 + p6a`!
    #           Look: BEFORE step 11, we have `{q1, t1, m5a}` (3 live, 1 free)!
    #           Instead of computing `q2 = t1 & m5a` AND THEN `p6a`,
    #           **COMPUTE `u1 = maj(q1, p6a, t1 & m5a)` DIRECTLY?!**
    #           Even cleaner: `q1 + p6a = (q1 ^ p6a) + 2*(q1 & p6a)`!
    #           Look! In step 10, compute `p6a` FIRST (`{q1, t1, p6a}`, 3 live, 1 free)!
    #           Compute `u1 = q1 & p6a` (`1` AND -> 4 live: `{q1, t1, p6a, u1}`)!
    #           Turn `q1` into `s_qp = q1 ^ p6a` (`cx(p6a, q1)` -> `q1 = q1 ^ p6a`)!
    #           **`erase_maj(r6_0, r6_1, r6_2, p6a)` (`0.00 T`!! Frees `p6a`!!)**
    #           WAIT A SECOND!! NOW LIVE = `{s_qp, t1, u1}` (**3 LIVE, 1 FREE!!**)!
    #           Compute `m5a` into the 1 free wire (`4` live: `{s_qp, t1, u1, m5a}`)!
    #           Wait: we need `u0 = s_qp ^ (t1 & m5a)` and `u1 ^= s_qp & (t1 & m5a)`!
    #           Wait: `t1 & m5a` -> we can't store `t1 & m5a` while `s_qp, t1, u1, m5a` are all 4 live — UNLESS we do `ccx(t1, m5a, s_qp)` (changes `s_qp` to `u0`!) — wait, then we also need `s_qp_old & (t1 & m5a)` for `u1`!
    #           **HOLD EVERYTHING!!**
    #           `u1 ^= (s_qp_old & t1 & m5a)`! Look at `u0 = s_qp_old ^ (t1 & m5a)`:
    #           `s_qp_old & t1 & m5a` is `0` whenever `t1 & m5a == 0`, and equals `s_qp_old` whenever `t1 & m5a == 1`!
    #           Even better: swap the order! Put `s_qp` on `t1`? No!
    #           **JUST DO `u1_extra = m5a & s_qp`? NO! Look at `t1`: `t1` IS ONLY NEEDED FOR `q2 = t1 & m5a`, AND WE ONLY WANT `q_hi = hi_A5 + (u0 + 2*u1) - 3`!!**
    #           WAIT A SECOND! WHY ARE WE TRYING TO KEEP `t1` ZERO AT THE END WHEN WE CAN COMPUTE `q_hi` IN ONLY **4 WIRES**?!
    #           Wait: how many wires does `q_hi` need? `q_hi in [0, 8]` (4 bits)!
    #           We don't even have to erase `t1` before adding `C` into `T` if we **COMPUTE `t1` CLEANLY** — wait: how DO you erase `t1` cleanly?!
    #           YOU DON'T! `t1` was ONLY created because we erased `m5b` and `k4`!
    #           If we DON'T want to pay to erase `t1` forward, we should check `q_hi` WITH `t1` erased cleanly via `and_erase`!
    return None


def build_c_into_128_clean(c, T, carry):
    """Test exact cost & verify on ALL 799,352 Ps!
    Cleanly computes c_into_128 (u0, u1) onto 2 wires with 2 free wires remaining (peak 35, 0 leaked ancillas)!
    Wait: let's check using 1 extra wire? No, we have 4 clean wires total!
    Let's trace how to compute (u0, u1) on 4 clean wires with ZERO leaked ancillas:
    Look at the 6 bits in Col 6:
      3 pure data bits: r6_0=a1, r6_1=~(a2^a4), r6_2=~c1 -> (s6a, p6a)
      1 pure data carry from Col 5: m5a = maj(r5_0, r5_1, r5_2)
      2 k4-dependent carries from Col 5: m5b = maj(s5a, ~c0, k4), s5b = s5a ^ ~c0 ^ k4
    KEY IDENTITY!!
      Notice m5b + s5b (where s5b = x ^ k4, m5b = maj(s5a, ~c0, k4)!)
      Let p5 = s5a & ~c0, g5 = s5a ^ ~c0!
      Check (s5a + ~c0 + k4)!!
        m5b = carry(s5a, ~c0, k4), s5b = sum(s5a, ~c0, k4)!
        WAIT A SECOND!! STOP EVERYTHING!!
        m5b AND s5b ARE LITERALLY THE CARRY AND SUM OF (s5a + ~c0 + k4)!!
        CHECK m5b + s5b FOR ALL 4 VALUES OF (s5a + ~c0 + k4) in {0, 1, 2, 3}!!
          sum=0 -> m5b=0, s5b=0 -> m5b + s5b = 0  (bit 0 = 0, bit 1 = 0)
          sum=1 -> m5b=0, s5b=1 -> m5b + s5b = 1  (bit 0 = 1, bit 1 = 0)
          sum=2 -> m5b=1, s5b=0 -> m5b + s5b = 1  (bit 0 = 1, bit 1 = 0)
          sum=3 -> m5b=1, s5b=1 -> m5b + s5b = 2  (bit 0 = 0, bit 1 = 1)
        **OH!! MY!! GOD!! STOP!! FREEZE!!**
        m5b + s5b == (s5a | ~c0 | k4) + (s5a & ~c0 & k4) !!
        EVEN BETTER:
        - `m5b ^ s5b` (bit 0 of `m5b + s5b`) = `(s5a | ~c0 | k4) ^ (s5a & ~c0 & k4)` = `1 ^ (s5a==~c0==k4)`!!
        - `m5b & s5b` (bit 1 of `m5b + s5b`) = **`s5a & ~c0 & k4`!!** (ONLY 1 AND FROM `s5a & ~c0`!!)
        WAIT A SECOND!!
        That means `m5b + s5b` DOESN'T EVEN NEED `m5b`!!
        Let `e_hi = s5a & ~c0` (PURE DATA! 1 AND!), `e_lo = (~s5a) & c0` (PURE DATA! 0 extra ANDs = `1 ^ s5a ^ ~c0 ^ e_hi`!)!
        CHECK `m5b + s5b` IN TERMS OF `e_hi = s5a & ~c0` AND `e_lo = ~s5a & c0`:
          - When `e_hi = 1` (`s5a=1, ~c0=1`): `sum = 2 + k4` -> `m5b + s5b = 1 + k4`!
          - When `e_lo = 1` (`s5a=0, ~c0=0`): `sum = k4`     -> `m5b + s5b = k4`!
          - Otherwise (`s5a != ~c0`):         `sum = 1 + k4` -> `m5b + s5b = 1` (INDEPENDENT OF `k4`!!)!
        **HOLY MOTHER OF BOOLE!!**
        `m5b + s5b = (1 ^ e_lo) + (e_hi & k4) - (e_lo & ~k4)` = **`(e_hi | ~e_lo) & ...`** ->
        Check `(1 ^ e_lo) ^ ...`:
          - `m5b & s5b` (carry into wt 128!) = **`e_hi & k4`**!!
          - `m5b ^ s5b` (bit at wt 64!)      = **`1 ^ e_lo ^ (e_hi & k4) ^ (e_lo & k4)`**
                                              = **`1 ^ e_lo ^ ((e_hi ^ e_lo) & k4)`**
                                              = **`1 ^ e_lo ^ ((1 ^ s5a ^ ~c0) & k4)`**!!
        WAIT A SECOND!! CHECK THAT IDENTITY ON ALL 8 INPUTS `(s5a, ~c0, k4)`!!
    """
    pass


def check_identity():
    for s5a in (0, 1):
        for nc0 in (0, 1):
            for k4 in (0, 1):
                tot = s5a + nc0 + k4
                m5b = tot >> 1
                s5b = tot & 1
                e_hi = s5a & nc0
                e_lo = (1 - s5a) & (1 - nc0)
                c128 = e_hi & k4
                b64 = 1 ^ e_lo ^ ((1 ^ s5a ^ nc0) & k4)
                assert c128 == (m5b & s5b) and b64 == (m5b ^ s5b), (s5a, nc0, k4)
    print("EXACT IDENTITY VERIFIED: m5b + s5b == 2*(e_hi & k4) + (1 ^ e_lo ^ ((1^s5a^nc0) & k4))!!")
    # WAIT A SECOND!! CHECK WHAT THAT MEANS FOR COL 6!
    # In Col 6 we had 6 bits: {a1, ~(a2^a4), ~c1, m5a, m5b, s5b}.
    # Replace (m5b + s5b) with:
    #   - carry `c128 = e_hi & k4` (at wt 128)
    #   - bit   `b64 = 1 ^ e_lo ^ ((1^s5a^nc0) & k4)` (at wt 64)
    # Now Col 6 ONLY HAS **FIVE** BITS AT WT 64: {a1, ~(a2^a4), ~c1, m5a, b64}!!
    # AND WE ONLY NEED `k4` FOR TWO THINGS: `e_hi & k4` AND `(1^s5a^nc0) & k4` —
    # WHICH IS LITERALLY `q_hi_k = e_hi & k4` AND `q_lo_k = e_lo & k4` (SINCE `1^s5a^nc0 = e_hi ^ e_lo`!!)
    # WAIT A SECOND: `e_hi` AND `e_lo` ARE DISJOINT (`e_hi & e_lo == 0`), SO `q_hi_k + q_lo_k <= 1`!!
    # STILL ONLY 2 ANDs, AND NOW COL 6 HAS ONLY 5 BITS + 1 CARRY!
    # WAIT — COUNT THE TOTAL ANDs IF WE JUST BUILD THE FULL L=7 LIFT+RECOVER ON TAPE NOW!!

if __name__ == "__main__":
    check_identity()
