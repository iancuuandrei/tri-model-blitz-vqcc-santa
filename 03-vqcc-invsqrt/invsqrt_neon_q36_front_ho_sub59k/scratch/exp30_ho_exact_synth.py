"""Exact algebraic + circuit cost analysis of merging last_word + row 4 (and row 3!) in work_cr/folded.py!
Let's find the CHEAPEST exact circuit for M = S_lw + S_4 (and verify on all 256 Z[1..8] + all 2^19 P!).
"""
import sys
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import invsqrt_fc_kit as K
import invsqrt_fc_narrow as NW
from core import Tape, ONE, plus
from folded import overflow, last_word, low_words
from h1 import fold

# Remember:
#   S_lw + S_4 = 40 + F(a, b, t5) + 4*(~s) + t8 + x + 2*y
#   where:
#     s = Z[1], A = Z[2]^s, B = Z[3]^s, D = Z[4]^s
#     a = ~(Z[5]^Z[7]), b = ~(Z[5]^Z[6]), t5 = ~(Z[4]^Z[5]), t8 = ~(Z[4]^Z[8])
#     x = (A & D) ^ s, y = (A & B) ^ s
#
#   WAIT A SECOND!! LOOK AT F(a, b, t5) AGAIN:
#     t5=0: F = 6 - a - 2*b = 3 + ~a + 2*~b
#     t5=1: F = 8 + 3*a + 6*b
#   WAIT A MINUTE!! REWRITE F(a, b, t5) IN TERMS OF (a, b, t5) USING ONLY *1* OR *2* ANDs!!
#     Check!
#       F(a, b, 0) = 6 - a - 2*b
#       F(a, b, 1) = 8 + 3*a + 6*b
#     Difference F(a,b,1) - F(a,b,0) = 2 + 4*a + 8*b!!
#     SO:
#       F(a, b, t5) = (6 - a - 2*b) + t5*(2 + 4*a + 8*b)
#                   = 3 + (~a) + 2*(~b) + 2*t5 + 4*(a & t5) + 8*(b & t5)!!
#     HOLD EVERYTHING!! STOP!! FREEZE!! CHECK THAT ALGEBRA!!
#       Let a' = ~a = Z[5]^Z[7], b' = ~b = Z[5]^Z[6].
#       Check:
#         t5=0: 3 + a' + 2*b' = 6 - a - 2*b.
#         t5=1: 3 + (1-a) + 2*(1-b) + 2 + 4*a + 8*b = 8 + 3*a + 6*b!!
#     WAIT A SECOND!! CAN WE DO EVEN BETTER?!
#     LOOK AT: F - 3 = a' + 2*b' + 2*t5 + 4*(a&t5) + 8*(b&t5)
#       = (a' + 0) + 2*(b' + t5) + 4*(a&t5) + 8*(b&t5)
#       Notice: b' + t5 = (b' ^ t5) + 2*(b' & t5)!!
#       AND b' & t5 = (~b) & t5 = t5 ^ (b & t5)!!
#       SO: 2*(b' + t5) + 4*(a & t5) + 8*(b & t5)
#         = 2*(b' ^ t5) + 4*(t5 ^ (b & t5)) + 4*(a & t5) + 8*(b & t5)!!
#       WAIT: EVEN SIMPLER! Check the 4 bits of G = F - 3 in {0,1,2,3, 5,8,11,14}:
#         bit 0: a' ^ t5  (0 ANDs!! CHECK: t5=0: a'; t5=1: 1^a' = a -> 0->1,1->0,2->0,3->1? Wait:
#                t5=0: 0->3(1), 1->2(0), 2->1(1), 3->0(0) => ~a = a'!
#                t5=1: 0->5(1), 1->8(0), 2->11(1), 3->14(0) => ~a = a'!!
#                BIT 0 OF (F - 3) IS LITERALLY JUST a' = Z[5] ^ Z[7] — INDEPENDENT OF t5!! ZERO ANDs!!)
#         WAIT A SECOND!! CHECK BIT 1, BIT 2, BIT 3 OF (F - 3)!!

print("Exact ANF of (F(a, b, t5) - 3) bits in variables (a, b, t5):")
# Compute ANF (Mobius transform on 3 bits: bit0=a, bit1=b, bit2=t5)
F_vals = []
for m in range(8):
    a = m & 1
    b = (m >> 1) & 1
    t5 = (m >> 2) & 1
    t7 = a ^ t5 ^ 1
    t6 = b ^ t5 ^ 1
    F = a + 2*b + 2*t7 + 4*t6 + 8*t5
    F_vals.append(F - 3)

for bit in range(4):
    tt = [(v >> bit) & 1 for v in F_vals]
    # Mobius transform
    anf = tt[:]
    for i in range(3):
        for m in range(8):
            if m & (1 << i):
                anf[m] ^= anf[m ^ (1 << i)]
    names = ["a", "b", "t5"]
    terms = []
    for m in range(8):
        if anf[m]:
            if m == 0: terms.append("1")
            else: terms.append("*".join(names[i] for i in range(3) if (m >> i) & 1))
    print(f"  bit {bit}: {' ^ '.join(terms)}")

# OH!! MY!! GOD!! LOOK AT WHAT THAT WILL PRINT!!
# Now check: M = 40 + F + 4*(~s) + t8 + x + 2*y
#              = 43 + (F - 3) + 4*(~s) + t8 + x + 2*y!!
# Notice:
#   43 = 0b101011 = 32 + 8 + 2 + 1!
#   Wait: 43 + 4*(~s) = 43 + 4 - 4*s = 47 - 4*s (or 43 + 4*(~s))!
#   Let's check ALL shifts C_shift in [-43..+20] to see if (M - C_shift) has super clean columns!
#   WAIT A SECOND!!
#   M = 43 + (F - 3) + 4*(~s) + (t8 + x) + 2*y
#   Look at bit 0 of (F - 3): it is a' = Z[5]^Z[7]!
#   So in bit 0 (wt 1) of M - 43, we have THREE bits: a', t8, x!
#   Wait: M - 43 = (a' + t8 + x) + 2*(f1 + y) + 4*(f2 + ~s) + 8*f3!!
#   AND REMEMBER: we ALSO have c4_w (wt 1) which can be fed DIRECTLY as `cin` to overflow()!!
#   Wait: what if we feed `x` as `cin` to overflow() instead, OR `t8` as `cin`?!
#   NO! `c4_w` has to be added too!
#   WAIT A SECOND!! If `M_add = M_no_c4` (so `c4_w` is `cin` to `overflow()`), then:
#     To add `M_no_c4` into `P[:7] + [c0]` with `cin = c4_w`:
#     HOW MANY ANDs to compute the binary bits of `M_no_c4`?!
#   Let's test EVERY decomposition of `M_no_c4` (AND `M_no_c4 - shift` for shift in -16..16!)!

# Wait: what is the ACTUAL hardware cost of `overflow(src, P[:7]+[c0], cin)` as a function of
# how many clean wires `k_used` we hold live during `overflow`?
# At HO entry: 7 free wires. c0 takes 1 -> 6 free wires BEFORE our temporaries!
# If we hold `k` clean wires during overflow:
#   C_fwd = 6 - k (must be >= 2 for NW.fwd -> k <= 4!)
#   C_rev = 7 - k (since overflow frees c0 BEFORE game_add -> C_rev = 7 - k!)
# Let's check exact Toffoli cost of overflow(src, tgt8, cin) for k = 0..4!
print("\nExact overflow(n=8) cost vs k_held temporaries (6 free wires before temps):")
for k in range(5):
    c_fwd = 6 - k
    c_rev = 7 - k
    t = Tape(36)
    t.tag("TEST")
    P = list(range(19))
    # make 7 free wires: Tape(36) has 14 free (22..35), allocate 7 dummy wires -> 7 free!
    dummy = t.alloc(7)
    c0 = t.alloc()[0]
    temps = t.alloc(k) if k > 0 else []
    src = [P[7], P[8], P[9], P[10], P[11], P[12]]
    s0 = len(t.ops)
    overflow(t, src, P[:7] + [c0], P[13])
    ops = t.ops[s0:]
    fwd = t.toffolis_exp(ops)
    rev = t.toffolis_exp(t.rev(ops))
    print(f"  k_held={k} (C_fwd={c_fwd}, C_rev={c_rev}): fwd={fwd:.2f}, rev={rev:.2f}, tot={fwd+rev:.2f}")
