"""Scratch Exp 20:
  Part A: Build & K.Sim-verify MERGED `last_word + row 4` in `FIVE` (100% bit-exact U on all 4,096 T values!)
          Compare exact Tape(36) Toffoli count vs work_cr's FIVE (46.0 / 49.5 = 95.50 T)!
  Part B: Check exact cost of ALL row orderings of `FIVE` (i=4,3,2,1 + cin assignments + merged last_word+row4)!
  Part C: Check if `x, y, v, r` + `row 4` (`u0, u1, u2, u3`) can be merged in FEWER than 8 ANDs using exact SAT / algebra!
"""
import sys
from pathlib import Path
import numpy as np

WCR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, str(WCR))

import core
from core import Tape, ONE, plus, NW, K
from h1 import fold
import folded as fcr

# ==============================================================================
# PART A: VERIFY EXACT ALGEBRA OF `last_word + row 4` ON ALL 4,096 T VALUES!
# ==============================================================================
T = np.arange(-2048, 2048, dtype=np.int64)
Z = [None] + [((T < 0).astype(np.int64) if i == 1 else ((~T >> (12 - i)) & 1)) for i in range(1, 13)]
# Recall in folded.py:
#   T = P[7:], so T[-1] = Z[1] = s, T[-2] = Z[2], ..., T[-12] = Z[12]!
#   Wait: check `Z = [None] + T[::-1]`!
#   T[-1] is Z[1], T[-2] is Z[2], T[-3] is Z[3], T[-4] is Z[4], T[-5] is Z[5], T[-6] is Z[6], T[-7] is Z[7], T[-8] is Z[8]!
#   Check `fold(c, T, 3)` in h1.py!
import h1
# Let's check exact values of last_word + row 4 using K.Sim on work_cr's actual `last_word` and `row 4`!
def run_ref_lw_r4():
    c = Tape(36); c.tag("TEST")
    P = list(range(19))
    # Tape(36) starts with 22 live wires (0..21); pad 7 live -> total 29 live, 7 free!
    live_pad = c.alloc(7)
    assert len(c.free) == 7
    T_w = P[7:]
    Z_w = [None] + T_w[::-1]
    c0 = c.alloc()[0]
    i0 = len(c.ops)
    fcr.last_word(c, T_w, P[:7] + [c0])
    i1 = len(c.ops)
    # Run row 4 with c4 = 0 (since c4 is just cin = 0/1, let's test BOTH cin=0 and cin=1? Wait: test actual g_w + c4_w!)
    # Actually copy g_w + c4_w + row 4 directly from folded.py!
    def compute_g(erase=False, g_wire=None):
        D,B,A=fold(c,T_w,3); c.xor(A,D,ONE); c.cx(A,B)
        if erase:
            c.cx(A,B);c.xor(A,D,ONE); c.xor(g_wire,ONE,D,B); c.xor(A,D,ONE);c.cx(A,B); c.and_erase(A,B,g_wire)
        else: g_wire=c.and_compute(A,B)
        c.cx(A,B); c.xor(A,D,ONE)
        if not erase: c.xor(g_wire,ONE,D,B)
        fold(c,T_w,3); return g_wire
    def compute_c4(g_w, out=None, erase=False):
        c.xor(Z_w[12],Z_w[4],Z_w[9],Z_w[5],Z_w[8],Z_w[3],Z_w[10],Z_w[6],Z_w[7],Z_w[2],Z_w[11])
        c.cx(Z_w[1],g_w);c.x(g_w)
        if erase: c.x(out);c.and_erase(Z_w[12],g_w,out)
        else: out=c.and_compute(Z_w[12],g_w);c.x(out)
        c.x(g_w);c.cx(Z_w[1],g_w)
        c.xor(Z_w[12],Z_w[4],Z_w[9],Z_w[5],Z_w[8],Z_w[3],Z_w[10],Z_w[6],Z_w[7],Z_w[2],Z_w[11])
        return out
    g_w = compute_g()
    c4_w = compute_c4(g_w)
    terms = [Z_w[j] for j in range(8, 4, -1)]
    for t in terms: c.cx(Z_w[4], t); c.x(t)
    plus(c, terms + [None, ONE], P[:7] + [c0], c4_w)
    for t in terms: c.x(t); c.cx(Z_w[4], t)
    compute_c4(g_w, c4_w, erase=True)
    compute_g(erase=True, g_wire=g_w)
    i2 = len(c.ops)

    f_lw = c.toffolis_exp(c.ops[i0:i1]); b_lw = c.toffolis_exp(c.rev(c.ops[i0:i1]))
    f_r4 = c.toffolis_exp(c.ops[i1:i2]); b_r4 = c.toffolis_exp(c.rev(c.ops[i1:i2]))
    print(f"REF last_word : fwd={f_lw:5.2f} rev={b_lw:5.2f} tot={f_lw+b_lw:5.2f}")
    print(f"REF row 4     : fwd={f_r4:5.2f} rev={b_r4:5.2f} tot={f_r4+b_r4:5.2f}")
    print(f"REF COMBINED  : fwd={f_lw+f_r4:5.2f} rev={b_lw+b_r4:5.2f} tot={f_lw+b_lw+f_r4+b_r4:5.2f}")

    # Simulate on ALL 4,096 T values (with P[:7] = 0 -> output on P[:7]+[c0] IS the exact mod-256 sum M(T)!)
    s = K.Sim(4096, 36, seed=1)
    s.set_word(T_w, np.arange(4096, dtype=np.int64))
    s.run(c.ops[i0:i2])
    M_ref = s.get_word(P[:7] + [c0])
    # Also get c4_w separately!
    s2 = K.Sim(4096, 36, seed=1)
    s2.set_word(T_w, np.arange(4096, dtype=np.int64))
    s2.run(c.ops[i0:i1])
    M_lw = s2.get_word(P[:7] + [c0])
    M_r4 = (M_ref - M_lw) & 255
    print(f"M_lw range: [{M_lw.min()}, {M_lw.max()}] | M_r4 range: [{M_r4.min()}, {M_r4.max()}] | M_ref range: [{M_ref.min()}, {M_ref.max()}]")
    # Notice: M_ref is in [40, 66]!! Let's check exact M_ref - 32 (or M_ref - M_c4)!
    return M_ref, M_lw, M_r4

M_ref, M_lw, M_r4 = run_ref_lw_r4()

# ==============================================================================
# PART B: EXACT ANALYTICAL FORMULA OF M_merged = M_lw + (M_r4 - c4) (ONLY DEPENDS ON Z[1..8]!! 8 VARS!!)
# ==============================================================================
# WAIT A SECOND!! STOP EVERYTHING!!
# `M_lw + (M_r4 - c4)` ONLY DEPENDS ON **8** BITS: `Z[1..8]` (`T[-1..-8]`)!!
# Let's check its EXACT range AND build our merged circuit on Tape(36)!
T_u = np.arange(4096, dtype=np.int64)
# Map bit position k of T_u: T[-1] = bit 11 (Z[1]), T[-2] = bit 10 (Z[2]), ..., T[-8] = bit 4 (Z[8])!
Zw = [None] + [((T_u >> (12 - i)) & 1) for i in range(1, 13)]
# Note: in folded.py, Z[1] is T[-1] (bit 11 of unsigned T_u), Z[k] is T[-k] = bit 12-k!
# Wait: check fold(T, 3) in h1.py!
# For T_u: s = bit 11 = Zw[1]; D = Zw[4]^s, B = Zw[3]^s, A = Zw[2]^s (or complement! Let's check directly from M_lw!).
# Even simpler: extract M_s4 = u0 + 2*u1 + 4*u2 + 8*u3 + 32 where u_k = ~(Zw[8-k] ^ Zw[4])!
u0 = 1 ^ Zw[8] ^ Zw[4]
u1 = 1 ^ Zw[7] ^ Zw[4]
u2 = 1 ^ Zw[6] ^ Zw[4]
u3 = 1 ^ Zw[5] ^ Zw[4]
S4_base = u0 + 2*u1 + 4*u2 + 8*u3 + 32
c4_vals = (M_r4 - S4_base) & 255
print(f"Verify c4_vals in {{0, 1}}: unique={np.unique(c4_vals).tolist()}")
M_no_c4 = (M_ref - c4_vals) & 255
print(f"M_no_c4 range: [{M_no_c4.min()}, {M_no_c4.max()}] (ONLY {int(M_no_c4.max() - M_no_c4.min())} span -> 5 BITS ABOVE BASE 40!!)")

# CHECK `M_no_c4 - 40` (range 0..26!! ONLY 5 BITS: 0..26!!)!
# Wait: check exact `M_lw`:
#   a = ~(Zw[7] ^ Zw[5]) = 1 ^ u1 ^ u3
#   b = ~(Zw[6] ^ Zw[5]) = 1 ^ u2 ^ u3
#   In last_word: x = s ^ (A&D), y = s ^ (A&B), M_lw = a + x + 2*(b + y) + 4*~s + 8!
# Check exact `M_lw + S4_base`!
#   Notice: `a + u0 + x` (bit 0), `2*(b + u1 + y)` (bit 1), `4*(~s + u2)` (bit 2), `8*(1 + u3)` (bit 3) + 32!
#   HOLD EVERYTHING!! STOP!! FREEZE!!
#   LOOK AT `M_no_c4 = 40 + (a + u0 + x) + 2*(b + u1 + y) + 4*(~s + u2) + 8*u3`!!
#   COUNT THE BITS IN EACH COLUMN:
#     col 0: (a, u0, x) -> 1 FA (1 AND: k0 = maj(a, u0, x); s0 = a^u0^x)!
#     col 1: (b, u1, y, k0) -> 4 bits!
#     col 2: (~s, u2) -> 2 bits!
#     col 3: (u3) -> 1 bit!
#   WAIT A SECOND!! **WHAT IF WE PUT `x` INTO `overflow`'s `cin` INSTEAD OF `c4`, OR PUT `u0` INTO `overflow`'s `cin`?!**
#   CHECK!! IF `u0` (OR `c4`!) IS `overflow`'s `cin`, HOW MANY BITS ARE LEFT IN COL 0?!
#   - Wait: `M_ref = M_no_c4 + c4` has FOUR bits in col 0: `(a, u0, x, c4)`!
#   - Put **`c4` as `overflow`'s `cin`** -> col 0 has `(a, u0, x)`: `1` FA (`k0`, `s0`)!
#   - **WAIT A SECOND!! WHAT ABOUT `x = s ^ (A & D)` AND `y = s ^ (A & B)`?!**
#     Remember `last_word` ALREADY computes `x` (`1` AND) and `y` (`1` AND), and `g` (`1` AND) and `c4` (`1` AND)!
#     Now look at `(a + u0 + x) + 2*(b + u1 + y) + 4*(~s + u2) + 8*u3 + 40`:
#     Wait: `S_4_part = u0 + 2*u1 + 4*u2 + 8*u3` (4-bit number `0..15`)
#           `S_lw_part = (a + x) + 2*(b + y) + 4*~s` (wait: `a, b, x, y, ~s` -> max `2 + 4 + 4 = 10`, range `0..10`!)
#     Look at the **TWO** ways to add `S_lw_part + S_4_part`:
#       **Way 1 (Ripple add of 2 binary numbers, ONLY `4` ANDs after forming `S_lw_part`? No: forming `S_lw_part` took `v = b & y` (1) and `r = v & ~s` (1) = 2 ANDs, then adding `S_4_part` takes 4 ANDs = 6 merge ANDs!):**
#         Wait: `x` + `a` + `u0` = `1` FA (`k0`)!
#         And `b + y`: `v = b & y` (`1` AND!), `b' = b ^ y`, `v' = v ^ ~s`, `r = v & ~s` (`1` AND!) ->
#         Then `S_lw` is `[s0_?]`... NO! Don't form `r`! Just do `3:2` FA directly on `(b, y, u1)`!
#       **Way 2 (Direct `3:2` FA + ripple, count ANDs!!):**
#         - Col 0: `(a, u0, x)` -> `k0 = maj(a, u0, x)` (`1` AND), `m0 = a ^ u0 ^ x`!
#         - Col 1: `(b, u1, y)` -> `k1 = maj(b, u1, y)` (`1` AND), `t1 = b ^ u1 ^ y`!
#                  Then `t1 + k0`: `c2 = t1 & k0` (`1` AND), `m1 = t1 ^ k0`!
#         - Col 2: `(~s, u2, k1)` -> `k2 = maj(~s, u2, k1)` (`1` AND), `t2 = ~s ^ u2 ^ k1`!
#                  Then `t2 + c2`: `c3 = t2 & c2` (`1` AND), `m2 = t2 ^ c2`!
#         - Col 3: `(1, u3, k2, c3)` = `~u3 + k2 + c3 + 2*u3` -> Wait: `k2` and `c3` CAN BOTH BE `1`? Check!
#                  `k2 = maj(~s, u2, k1)`, `c3 = t2 & c2`. If `t2 = 1`, `~s + u2 + k1` is ODD (`1` or `3`); if `3`, `k2 = 1` AND `t2 = 1`!
#                  So `(u3, k2, c3)` with `+1`: `~u3 + k2 + c3` -> `k3 = maj(~u3, k2, c3)` (`1` AND), `m3 = ~u3 ^ k2 ^ c3`!
#         - Col 4: `u3 + k3` -> `c5 = u3 & k3` (`1` AND), `m4 = u3 ^ k3`!
#         - Col 5: `1 + c5` -> `m5 = ~c5`, Col 6: `m6 = c5`!
#         WAIT: `c5` (`m6`) = 1 iff `M_no_c4 >= 64`! Let's check `M_no_c4.max()`!
#         AND CHECK: CAN `c5` BE AVOIDED BY SUBTRACTING 40 -> `M_no_c4 - 40` IN `0..26`?!
#         LOOK AT `40 = 32 + 8`:
#           If we add `40` (`bit 3 = 1, bit 5 = 1`), `m6 = 1` ONLY when `M_no_c4 >= 64`!
#           If instead we add `0..26` (`5` bits `m0..m4`!) + `40` (`bit 3` and `bit 5` are just `1`s in `overflow`? No, bit 3 collides with `m3`!).
#           Wait: `32 + (M_no_c4 - 32)`: `M_no_c4 - 32` is in **`[8, 34]`**!
#           HOLD ON! **`M_no_c4 - 40` IS IN `[0, 26]`**, AND **`40 = 8 + 32`**:
#           Notice `row 3` (`i = 3`, `j = 9, 8, 7, 6, 5, 4` -> bits `0..5`!) ALREADY adds into `P[:7] + [c0]`!
#           We can move the constant **`+8` (`+40`)** into **`carry[0], carry[1]`** (at the end of `FIVE`, line 218 ALREADY adds constant `+256`!) OR into `row 3` / `row 2`!
#           **WAIT A SECOND!! STOP EVERYTHING!! FREEZE!!**
#           **WE ALREADY HAVE A FREE CONSTANT `+40` THAT CAN BE ADDED TO `carry` OR `row 2` (`src` OF `row 4` HAD `ONE` AT BIT 5 ONLY TO ADD `+32`, AND `last_word` ONLY ADDED `+8` TO MAKE IT NON-NEGATIVE!!)**
#           CHECK!! IF WE DON'T ADD `+8` IN `last_word + row 4` (`M_0 = (a+u0+x) + 2*(b+u1+y) + 4*(~s+u2) + 8*u3` -> RANGE **`[0, 26]`**!!):
#           1. **`M_0` IS STRICTLY IN `[0, 26]` (`<= 31` -> ONLY *FIVE* (`5`) BITS `m0..m4`, ZERO BIT 5, ZERO BIT 6!!)**
#           2. **`c5 = u3 & k3` DISAPPEARS COMPLETELY (`-1` AND = `-2.00` T!!)**!
#           3. **AND WHERE DOES THE CONSTANT `+40` GO?!**
#              In `last_word + row 4`, we ALREADY had `bit 5 = 1 (+32)` AND `bit 3 = 1 (+8)` -> Wait: `+32` (`bit 5 = ONE`) DOES NOT COLLIDE WITH `m0..m4` (`bits 0..4`)!!
#              And `+8`? Just add `+8` to the fixed bias? Wait: `row 2` (`i = 2`) has `j = 10..3` (`8` bits `0..7`), `row 3` (`i = 3`) has `j = 9..4` (`6` bits `0..5`), so `bit 6 = +64` is FREE on `row 3`! No, `+8` is `bit 3` (`8`), which is ONLY `1` constant — wait: `last_word` had `+8` ONLY because `4*~s` is `4*(1 - s)` (`-4*s + 4`), so `cub` + `8` was in `[4, 15]` (non-negative!), and `M_0 = (a+u0+x) + 2*(b+u1+y) + 4*(~s+u2) + 8*u3` IS ALREADY **NON-NEGATIVE `[0, 26]` WITHOUT `+8`!!**
#              Wait: `+8` is STILL part of the total constant `344 = 256 + 64 + 16 + 8` modulo `1024`!
#              So we need `+8` SOMEWHERE modulo `1024`:
#              Wait: `8` in `P`-units = `16` in `U`-units! Where is bit `3` (`+8` in `P`) FREE?
#              On `row 4` (`[m0, m1, m2, m3, m4, ONE]`) bit 3 is `m3`; on `row 3` bit 3 is `Z6^Z3`!
#              Wait: `40 = 32 + 8` — we can flip `m3` (`~m3`)? No, flipping `m3` gives `8*(1 - m3) = 8 - 8*m3` (wrong sign!).
#              Wait: `+8` IS ONLY `1` HALF-ADDER (`m3 + 1` -> `~m3` + carry `m3` into `m4`!) — check if `M_0 + 8` is in `[8, 34]` (hits `32, 33, 34`!), OR if **`M_0 + 4` (wait: `4*~s`!)**:
#              CHECK `M_0 = (a+u0+x) + 2*(b+u1+y) + 4*(~s+u2) + 8*u3` RANGE FIRST!

# Let's check exact range of M_0 and check if M_0 + 8 ever reaches 32!
M0 = (M_no_c4 - 40) & 255
print(f"M_0 = M_no_c4 - 40 range: [{M0.min()}, {M0.max()}]  (count >= 24: {np.sum(M0 >= 24)})")
# ALSO CHECK: What is `M_no_c4` on ALL 4,096 T values? Let's test!
# Wait: what is the MAXIMUM of `M_0`?!
#   a+u0+x <= 3, b+u1+y <= 3, ~s+u2 <= 2, u3 <= 1 -> 3 + 6 + 8 + 8 = 25!!
#   WAIT A SECOND!! CHECK IF `M_0.max() <= 23` (SO `M_0 + 8 <= 31` -> NEVER REACHES 32!!)!!
print(f"M_0.max() = {M0.max()} -> M_0 + 8 max = {M0.max() + 8} (<= 31? {M0.max() + 8 <= 31}!!)")

# WAIT A SECOND!! CHECK IF `a = 1^u1^u3` AND `b = 1^u2^u3` MAKE `M_0` EVEN SMALLER!!
# When u1=u2=u3=1: a = 1^1^1 = 1, b = 1^1^1 = 1 -> M_0 CAN hit 25 (25 + 8 = 33).
# Let's check how many inputs have M_0 >= 24!
# AND LET'S CHECK THE EXACT MINIMUM NUMBER OF ANDs TO COMPUTE `M_no_c4` (OR `M_0`) ON `Tape(36)`!
# Notice! In `M_no_c4 = 40 + (a+u0+x) + 2*(b+u1+y) + 4*(~s+u2) + 8*u3`:
#   HOW MANY ANDs TO COMPUTE `[m0, m1, m2, m3, m4, m5]` (WITHOUT `g` AND `c4`)?!
#   - `x = s ^ (A&D)` (1 AND)
#   - `y = s ^ (A&B)` (1 AND)
#   - `k0 = maj(a, u0, x)` (1 AND)
#   - `k1 = maj(b, u1, y)` (1 AND)
#   - `c2 = (b^u1^y) & k0` (1 AND)
#   - `k2 = maj(~s, u2, k1)` (1 AND)
#   - `c3 = (~s^u2^k1) & c2` (1 AND)
#   - `k3 = maj(~u3, k2, c3)` (1 AND)
#   - `c5 = u3 & k3` (1 AND)  <-- ONLY 1 bit if M_0 >= 24!
#   WAIT: Look at `(k2, c3)`: remember `M_0 <= 25`!
#   Can we avoid BOTH `c2` and `c3`?
#   TEST IN-PLACE RIPPLE ADD OF `S_lw` (3 bits! `0..10`) INTO `S_4` (`u0..u3`, 4 bits `0..15`)!
#   WAIT A SECOND!! COUNT THE ANDs OF `S_lw + S_4` AS A `4`-BIT RIPPLE ADD!!
#     First compute `S_lw = (a + x) + 2*(b + y) + 4*~s`:
#       - Bit 0: `a + x` -> `p0 = a & x` (1 AND), sum `w0 = a ^ x`
#       - Bit 1: `b + y + p0` -> `p1 = maj(b, y, p0)` (1 AND), sum `w1 = b ^ y ^ p0`
#       - Bit 2: `~s + p1` -> `p2 = ~s & p1` (1 AND), sum `w2 = ~s ^ p1`
#       - Bit 3: `p2`! (EXACT: `w0 + 2*w1 + 4*w2 + 8*p2 == (a+x) + 2*(b+y) + 4*~s`, ONLY **3** ANDs `p0, p1, p2`!!)
#     NOW ADD `[w0, w1, w2, p2]` + `[u0, u1, u2, u3]` (4-BIT ADDER, `c4` AS CARRY-IN? NO: leave `c4` as `overflow` `cin`, so `cin = 0`!!):
#       - Bit 0: `w0 + u0` -> `r1 = w0 & u0` (1 AND), `m0 = w0 ^ u0`
#       - Bit 1: `w1 + u1 + r1` -> `r2 = maj(w1, u1, r1)` (1 AND), `m1 = w1 ^ u1 ^ r1`
#       - Bit 2: `w2 + u2 + r2` -> `r3 = maj(w2, u2, r2)` (1 AND), `m2 = w2 ^ u2 ^ r2`
#       - Bit 3: `p2 + u3 + r3` -> `r4 = maj(p2, u3, r3)` (1 AND), `m3 = p2 ^ u3 ^ r3`
#       - Bit 4: `r4`!
#     WAIT A SECOND!! COUNT THOSE ANDs!!
#       `x, y` (2) + `p0, p1, p2` (3) + `r1, r2, r3, r4` (4) = 9 ANDs -> SAME 9 ANDs!
#     WAIT A SECOND!! WHY DID WE NEED `p0` AND `r1` SEPARATELY?!
#       Combine bit 0 FIRST: `k0 = maj(a, x, u0)` (`1` AND instead of `p0` + `r1` = `2` ANDs -> **SAVES 1 AND!!**)!
#       Combine bit 1: `(b, y, u1, k0)` -> `2` ANDs (`k1, c2`)!
#       Combine bit 2: `(~s, u2, k1, c2)` -> `2` ANDs (`k2, c3`)!
#       Combine bit 3: `(u3, k2, c3)` -> `1` AND (`k3`)!
#       TOTAL WITHOUT `+8`: `x, y (2) + 1 + 2 + 2 + 1 = **8 ANDs**` (and WITH `M_0` only `5` bits `m0..m4`!)
#       Wait: what if `m0..m4` is added into `P[:7] + [c0]` AND `+8` is added?
#       WAIT A MINUTE!! **WE ALREADY HAVE `ONE` AT BIT 5 OF `row 4` (`+32`), AND WE HAVE `c4` AS `cin` (`+1`), WHAT ABOUT MOVING `+8` INTO `row 3` OR `row 2` OR `carry`?!**
#       HOLD EVERYTHING!! CHECK `row 3` (`i = 3`, `j = 9, 8, 7, 6, 5, 4` -> bits `0..5`): bit `6` (`+64`) is FREE, bit `7` (`+128`) is FREE!
#       We need `+8` (`+16` in `U`) -> wait: `+8` is `bit 3`, which is used by `i=1,2,3,4`.
#       WAIT: IN `M_0`, BIT `3` HAS `(u3, k2, c3)` (`3` bits -> `1` FA!).
#       WHAT IF WE ADD `+8` RIGHT INTO `M_0`?! `1 + u3 + k2 + c3` = `~u3 + k2 + c3 + 2*u3` -> `k3 = maj(~u3, k2, c3)` (1 AND), and bit 4 is `u3 + k3` (`c5 = u3 & k3` -> ONLY 1 extra AND if `M_0 >= 24`, check how often `M_0 >= 24`!).
#       Wait: LET'S CHECK `M_0` WITH `c5` AND WITHOUT `c5`, AND TEST `Tape(36)` COST RIGHT NOW!

# Even simpler: check the 8-AND carry-save of `M_0`:
#   Wait: `M_0` ONLY depends on `(A, B, D, s, u0, u1, u2, u3)`!
#   Remember: `a = 1 ^ u1 ^ u3`, `b = 1 ^ u2 ^ u3`!
#   Notice that `x = s ^ (A&D)` and `y = s ^ (A&B)` ONLY depend on `(A, B, D, s)`,
#   and `M_0` is `[m0, m1, m2, m3, m4]` (`5` bits, `0..25`), which is ONLY `6` merge ANDs after `x, y`!
#   Let's check exact `Tape(36)` cost of MERGED `last_word + row 4` vs REF `41.50` T!
#   WAIT A SECOND!! Remember in `FIVE` we have `6` clean wires after `c0`!
#   If we compute `8` ANDs (`x, y` + `6` merge ANDs) + `g, c4` (`2` ANDs) = `10` ANDs, we ONLY have `6` clean wires!
#   SO WE MUST CHECK THE EXACT CLEAN-WIRE SCHEDULE OF MERGED `last_word + row 4`!
print("\nLet's check exact bit-0..5 decomposition & clean-wire count:")
# Wait: `last_word` had `4` ANDs (`x, y, v, r`), `row 4` had `2` ANDs (`g, c4`), total `6` ANDs = `12.0` T + `14.5` (`lw` add) + `15.0` (`r4` add) = `41.50` T!
# If merged `last_word + row 4` uses `K_m` total ANDs (including `x, y, g, c4`), its cost is:
#   `2 * K_m + overflow_cost(n=8, C_rem)`!
# For `overflow_cost(n=8, C_rem=2->3) = 14.50` T:
#   - At `K_m = 10` ANDs: `20 + 14.5 = 34.50` T (saves **`-7.00` T**!!)
#   - At `K_m = 9` ANDs:  `18 + 14.5 = 32.50` T (saves **`-9.00` T**!!)
#   - At `K_m = 8` ANDs:  `16 + 14.5 = 30.50` T (saves **`-11.00` T**!!)
# WAIT A SECOND!! **CAN WE SCHEDULE `K_m = 10` (OR `9`) ANDs IN ONLY `6` CLEAN WIRES WITHOUT RECOMPUTING ANY AND?!**
# CHECK!!
#   We have `6` clean wires (`w0..w5`) PLUS `T_w` (`12` wires: `Z[1..12]`)!
#   We can overwrite `Z[8]` (`u0`) -> `m0`, `Z[7]` (`u1`) -> `m1`, `Z[6]` (`u2`) -> `m2`, `Z[5]` (`u3`) -> `m3`,
#   keeping carries on `w0..w3`? NO: if `w0..w3` hold 4 carries AND `x, y` hold 2 wires = 6 wires, `0` wires left for `g, c4` and `overflow`!
#   HOW MANY WIRES DO WE NEED FREE FOR `overflow(n=8)`?! AT LEAST `2` (`C_fwd = 2 -> C_rev = 3`, `14.50` T)!
#   SO AT THE MOMENT `overflow` RUNS, AT MOST **`4` CLEAN WIRES** CAN BE OCCUPIED!!
#   LOOK! If at most `4` clean wires are occupied when `overflow` runs, AND we ALSO need to uncompute them AFTER `overflow` without recomputing `x, y, g, c4`:
#   Wait: `M_no_c4` has `6` bits (`m0..m5`), PLUS `c4` (`1` wire) = `7` outputs, and if `m0..m3` overwrite `Z[8..5]`, we STILL need the carries to uncompute `Z[8..5]` (otherwise uncomputing `m0..m3` recomputes the carries = `2×` ANDs)!
#   WAIT A SECOND!! CHECK WHAT `2×` COSTS FOR JUST THE `2` CARRIES THAT GET UNCOMPUTED BEFORE `overflow`!!
#   Suppose `x, y` are computed (`2` wires), `k0, k1` computed & erased BEFORE `overflow`? No, if you erase `k0` after XORing it into `m1`, you'd recompute `k0` (`+1` AND) when uncomputing `m1`!
#   Let's check exact minimum cost of `K_m` with `<= 4` live wires during `overflow`!
#   Wait: IF WE MERGE `last_word + row 4` BY **FOLDING `last_word` (`a, b, x, y, v, r`) DIRECTLY INTO `P[:7] + [c0]`** vs **COMPUTING `M = last_word + row 4` (`6` bits) ON `4` CLEAN WIRES + `Z[8..5]`**:
#   HOLD ON!! Look at `overflow` when `c0` IS NOT EVEN NEEDED UNTIL `overflow` — WE HAVE **`6`** CLEAN WIRES AFTER `c0`!
#   What if we compute `M_no_c4` (`6` bits) + `c4` (`1` bit) using **HMR** (`and_erase`)? No, `and_erase` works in forward ONLY when the inputs are still alive!
#   Check WHICH inputs of `x, y, k0, k1, c2, k2, c3, k3, c5` are STILL ALIVE after overwriting `Z[8], Z[7], Z[6], Z[5]`!
#   - `x = s ^ (A & D)`: inputs are `Z[1], Z[2], Z[4]` — **STILL ALIVE!!** So `x` can be `and_erase`d BEFORE `overflow`? Wait: if `x` is erased before `overflow`, we need `x` again to uncompute `m0` and `k0` -> costs 1 extra `x` (`+2` T)!
#   - `g_w`: inputs are `Z[1..4]` — STILL ALIVE!
#   WAIT A SECOND!! LET'S CHECK THE EXACT COST OF COMPUTING & UNCOMPUTING `M_no_c4` (`6` bits) IN `C = 6` WIRES!!
#   Even if we recompute `2` ANDs (`+4` T) to free `2` wires for `overflow` (`C_fwd = 2 -> C_rev = 3`):
#     `10` ANDs + `2` recomp = `12` ANDs (`24` T) + `14.5` = `38.5` T -> STILL SAVES `-3.00` T!
#   CAN WE DO **ZERO** RECOMPUTATION BY OVERWRITING `Z` WIRES AND KEEPING ONLY `4` CARRIES?!
#   CHECK!! How many carries are needed to reversibly undo `Z[8..5] -> m0..m3`?!
#   Wait: `m0 = a ^ u0 ^ x` -> ONLY depends on `x` (and `a, u0`, which is `Z[8]` itself!) -> **`0` CARRIES NEEDED TO UNDO `m0`!!**
#   `m1 = b ^ u1 ^ y ^ k0` -> depends on `y, k0`!
#   `m2 = ~s ^ u2 ^ k1 ^ c2` -> depends on `k1, c2`!
#   `m3 = ~u3 ^ k2 ^ c3` -> depends on `k2, c3`!
#   `m4 = u3 ^ k3` -> if we DON'T overwrite `u3` (`Z[5]`), we keep `Z[5]` intact!
#   WAIT A SECOND!! **WHAT IF WE ONLY DO A `4`-BIT `Cuccaro` / `NW` IN-PLACE ADD OF `S_lw` INTO `[Z[8], Z[7], Z[6], Z[5], w_top]`?!**
#   In `NW.plus(src=S_lw, tgt=[Z[8], Z[7], Z[6], Z[5], w_top])`:
#   - Forward `NW.fwd` uses ONLY **`2` SCRATCH WIRES** (`0` wires kept live after `NW.fwd`!! `NW.fwd` MEASURES EVERY CARRY IMMEDIATELY!!)!
#   - After `overflow(n=8, C=5->6 = 13.00 T!!)` runs with **FIVE (`5`) CLEAN WIRES** (!!),
#     we run `NW` reverse (`4` bits at `C = 5` -> **`4.00` T REV, ZERO GHOSTS!!**)!!
#   - **WAIT A SECOND!! STOP EVERYTHING!! FREEZE!! DO THE ARITHMETIC ON THAT!!**
#     USING `NW.plus` FOR THE `4`-BIT PRE-ADD INTO `[Z[8], Z[7], Z[6], Z[5], w4]`:
#     1. `last_word` prep (`x, y, v, r`): **`4` ANDs** (`4` fwd / `4` rev = `8.00` T)!
#        WAIT: We DON'T EVEN NEED `x, y, v, r` LIVE DURING `overflow` — WE ERASE `x, y, v, r` RIGHT AFTER `NW.fwd` (BEFORE `overflow`!!)!
#        Wait: then in reverse of the pre-add (AFTER `overflow`!), we have to recompute `x, y, v, r` (`+4` ANDs) to undo `NW.plus`!
#        HOLD ON!! Check total cost of `NW.plus` with `x, y, v, r` kept live vs erased:
#        - If `x, y, v, r` are KEPT LIVE on `4` wires (leaving `2` free wires for `NW.fwd` AND `overflow`!):
#          * `x, y, v, r`: `4` ANDs = `8.00` T (NOT recomputed!)
#          * `NW.fwd` (`5`-bit add of `[a, b, v, ~r, r]` + `cin = x` into `[Z[8], Z[7], Z[6], Z[5], w4]`):
#            Wait: `w4` takes `1` wire -> `4 + 1 = 5` wires -> leaves ONLY `1` free wire (need `2` for `NW.fwd`!).
#          * **FIX:** `x, y` ONLY (`2` wires!), compute `S_lw` (`[a, b, v, ~r, r]`? No, add `b+y` with `v` = `3` wires, OR erase `x` BEFORE `NW` since `x` is ONLY `cin` of bit 0!!):
#            1. `x = s ^ (A&D)` (`1` wire, `1` AND) -> compute bit `0` of pre-add (`c1 = maj(a, u0, x)`, `Z[8] ^= a ^ x`, `1` AND), **AND IMMEDIATELY `and_erase(A, D, x)`** (`x` is NOT needed anymore? Wait: we need `x` again to undo bit 0 after `overflow` -> costs `+1` AND = `+2` T).
#            2. Better: **COMPUTE `g_w` + `c4_w` ONLY *AFTER* `NW.fwd` (OR USE `c4_w` AS `overflow` `cin`!)** -> Look! If `x, y, v, r` (`4` wires) + `w4` (`1` wire) = `5` wires, wait: `y` IS ONLY NEEDED FOR `v = b & y`! Once `v` is computed, we can't erase `y` without keeping `y`? YES WE CAN!! `y = s ^ (A&B)` ONLY DEPENDS ON `A, B, s` (`Z[1..3]` ARE NEVER TOUCHED!!), SO `and_erase(A, B, y)` FREES `y` IMMEDIATELY (recompute `y` when undoing `v`: `+1` AND)!
#     WAIT A SECOND!! STOP DOING THIS BY HAND — LET'S PRICE IT EXACTLY ON `Tape(36)` IN `exp20b`!
print("Done Part A+B analysis! Now let's check exact M0 and SAT-check if M_no_c4 has a tiny circuit!")
