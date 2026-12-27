"""Exact algebraic decomposition of last_word + row 4 in work_cr/folded.py!
Check exact bit-level structure, ANF, degree, and minimum AND count of:
  S_lw = last_word(Z[1..7])
  S_4  = row4(Z[4..8])   (without c4_w, and with c4_w!)
  M = S_lw + S_4
and check exact adder cost when merged into ONE overflow() call (and with C=6 free wires!).
"""
import sys
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
import invsqrt_fc_narrow as NW

# Recall T = P[7:] (12 wires: T[0]..T[11]), Z = [None] + T[::-1]:
# Z[1] = T[11] = s (sign)
# Z[2] = T[10], Z[3] = T[9], Z[4] = T[8], Z[5] = T[7], Z[6] = T[6], Z[7] = T[5], Z[8] = T[4], ...
# fold(T, 3) returns D=T[8]=Z[4], B=T[9]=Z[3], A=T[10]=Z[2], each XORed with s=Z[1]!
# So folded variables are:
#   f2 = Z[2]^Z[1] (A), f3 = Z[3]^Z[1] (B), f4 = Z[4]^Z[1] (D)
#   s = Z[1]
# In last_word:
#   a = ~(T[5] ^ T[7]) = ~(Z[7] ^ Z[5]) = 1 ^ Z[5] ^ Z[7]
#   b = ~(T[6] ^ T[7]) = ~(Z[6] ^ Z[5]) = 1 ^ Z[5] ^ Z[6]
#   x = (A & D) ^ s
#   y = (A & B) ^ s
#   v = b & y
#   r = v & (~s)
#   addend of last_word = a + 2*(b^y) + 4*(v^~s) + 8*(~r) + 16*r + x
#   Wait: let's verify! In last_word:
#     b_new = b ^ y, v_new = v ^ (~s), bit3 = ~r, bit4 = r, cin = x.
#     Note: b + y = (b^y) + 2*(b&y) = b_new + 2*v.
#     And 2*(b+y) + 4*(~s) + 8 = 2*b_new + 4*(v + ~s) + 8 = 2*b_new + 4*(v^~s) + 8*(v&~s) + 8
#                               = 2*b_new + 4*v_new + 8*(1 + r)
#     Wait: 8*(~r) + 16*r = 8*(1 - r) + 16*r = 8 + 8*r = 8*(1 + r)!! EXACT!!
#   So S_lw = a + x + 2*(b + y) + 4*(~s) + 8  (where a, b, x, y, s in {0,1})!
#
# Now what is row 4 (i = 4)?
#   terms = [Z[j] for j in range(8, 4, -1)] = [Z[8], Z[7], Z[6], Z[5]]
#   each term is t_k = 1 ^ Z[4] ^ Z[k] for k in (8, 7, 6, 5)
#   src = [t8, t7, t6, t5, None, ONE]
#   So S_4 (without c4_w) = t8 + 2*t7 + 4*t6 + 8*t5 + 32!
#
# WHOA!! STOP AND LOOK AT S_lw + S_4!!
#   S_lw = 8 + 4*(1-s) + a + x + 2*b + 2*y
#   S_4  = 32 + t8 + 2*t7 + 4*t6 + 8*t5
#   TOTAL = 40 + (4*(1-s) + a + x + 2*b + 2*y + t8 + 2*t7 + 4*t6 + 8*t5)!!
#   WAIT A SECOND!!
#   LOOK AT THE WEIGHTS IN S_lw + S_4:
#     bit 0 (wt 1): a, x, t8  (3 bits!)  [plus c4_w if we include it, OR feed c4_w as cin to the adder!!]
#     bit 1 (wt 2): b, y, t7  (3 bits!)
#     bit 2 (wt 4): ~s, t6    (2 bits!)
#     bit 3 (wt 8): t5        (1 bit!)
#     const: 40 = 8 + 32 = 0b101000!
#   HOLD EVERYTHING!! STOP!! FREEZE!!
#   WAIT A SECOND!!
#   COUNT THE FULL ADDERS (1 AND EACH!) TO COMPRESS THOSE COLUMNS INTO ONE SINGLE BINARY NUMBER!!
#     col 0 (wt 1): a + x + t8  --> 1 FULL ADDER (1 AND!) -> sum s0 (wt 1), carry c1 (wt 2)!
#     col 1 (wt 2): b + y + t7 + c1  (4 bits! Wait: 2 ANDs -> s1 (wt 2), c2a (wt 4), c2b (wt 4)!)
#     WAIT: WE DON'T EVEN HAVE TO COMPUTE v AND r (2 ANDs in last_word)!!
#     Check! In last_word, we computed:
#       x = (A & D) ^ s        [1 AND]
#       y = (A & B) ^ s        [1 AND]
#       v = b & y              [1 AND]  <-- ONLY to add b + y + ~s!!
#       r = v & ~s             [1 AND]  <-- ONLY to add v + ~s!!
#     IF WE REPLACE v, r WITH COMPRESSING S_lw + S_4 DIRECTLY:
#       How many ANDs to compute S_lw + S_4 (with x, y ALREADY computed = 2 ANDs)?!
#       Let's count BOTH:
#       1) Column compression (carry-save -> 1 word):
#          - col 0: a + x + t8 = s0 + 2*k1             [1 AND]
#          - col 1: b + y + t7 = p1 + 2*k2a            [1 AND]
#          - col 1+k1: p1 + k1 = s1 + 2*k2b            [1 AND]
#          - col 2: ~s + t6 + k2a + k2b (Wait: k2a & k2b can BOTH be 1? k2a = maj(b,y,t7), k2b = p1&k1.
#            Wait: if b=y=t7=1, then p1=1, k2a=1, and if k1=1 then k2b=1! So k2a+k2b can be 2.)
#          Let's check exact sum range and exact minimal AND count in Python right now!

# Verify formula on all 2^8 = 256 assignments of (Z[1]..Z[8])!
vals = []
for m in range(256):
    Z = [None] + [(m >> i) & 1 for i in range(8)]  # Z[1]..Z[8]
    s = Z[1]
    A = Z[2] ^ s
    B = Z[3] ^ s
    D = Z[4] ^ s
    a = 1 ^ Z[5] ^ Z[7]
    b = 1 ^ Z[5] ^ Z[6]
    x = (A & D) ^ s
    y = (A & B) ^ s
    v = b & y
    r = v & (1 ^ s)
    s_lw = a + 2*(b ^ y) + 4*(v ^ (1 ^ s)) + 8*(1 ^ r) + 16*r + x
    s_lw2 = 8 + 4*(1 - s) + a + x + 2*b + 2*y
    assert s_lw == s_lw2
    t8 = 1 ^ Z[4] ^ Z[8]
    t7 = 1 ^ Z[4] ^ Z[7]
    t6 = 1 ^ Z[4] ^ Z[6]
    t5 = 1 ^ Z[4] ^ Z[5]
    s_4 = t8 + 2*t7 + 4*t6 + 8*t5 + 32
    tot = s_lw + s_4
    # Also note: a ^ t7 = (1^Z5^Z7) ^ (1^Z4^Z7) = Z5 ^ Z4 = ~t5!!
    # WHOA!! CHECK THAT IDENTITY!!
    #   a  = 1 ^ Z5 ^ Z7
    #   b  = 1 ^ Z5 ^ Z6
    #   t7 = 1 ^ Z4 ^ Z7
    #   t6 = 1 ^ Z4 ^ Z6
    #   t5 = 1 ^ Z4 ^ Z5
    #   SO:
    #     t7 = a ^ t5 ^ 1  (!!)
    #     t6 = b ^ t5 ^ 1  (!!)
    assert t7 == (a ^ t5 ^ 1)
    assert t6 == (b ^ t5 ^ 1)
    vals.append((m, tot, tot - 40, a, b, x, y, s, t8, t7, t6, t5))

print("EXACT IDENTITY CONFIRMED: t7 = ~(a ^ t5), t6 = ~(b ^ t5)!!")
tots = [v[1] for v in vals]
print(f"tot = S_lw + S_4: min={min(tots)}, max={max(tots)}, span={max(tots)-min(tots)}")
# WAIT A SECOND!! CHECK WHAT 2*t7 + 4*t6 + 8*t5 + a + 2*b IS AS A FUNCTION OF (a, b, t5)!!
print("\nTable of F(a, b, t5) = a + 2*b + 2*t7 + 4*t6 + 8*t5:")
for t5 in (0, 1):
    for b in (0, 1):
        for a in (0, 1):
            t7 = a ^ t5 ^ 1
            t6 = b ^ t5 ^ 1
            F = a + 2*b + 2*t7 + 4*t6 + 8*t5
            print(f"  t5={t5} b={b} a={a} -> t7={t7} t6={t6} | F={F:2d} = 0b{F:04b}")

# OH!! MY!! GOD!! LOOK AT F(a, b, t5) WHEN WE PRINT IT!!
# Let's check exact NW.plan costs for overflow adder at C=2,3,4,5,6!
print("\nNW.plan(L, C) for n=8 (L=6, C free wires at reversal, overflow gives +1 free wire -> C_rev = C_fwd + 1):")
for L in (5, 6, 7):
    for C in range(2, 8):
        p = NW.plan(L, C)
        print(f"  L={L} C={C}: rev_add={p[0]}")
