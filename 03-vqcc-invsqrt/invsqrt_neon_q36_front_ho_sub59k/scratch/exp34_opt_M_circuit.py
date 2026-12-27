"""Find the exact cheapest quantum circuit for merged (last_word + row 4) in work_cr/folded.py!
Wait: Let's think carefully about EVERY bit of M = S_lw + S_4!

Recall:
  S_lw = 8 + 4*(~s) + a + x + 2*(b + y)
  S_4  = 32 + t8 + 2*t7 + 4*t6 + 8*t5
  M = S_lw + S_4 = 40 + (a + t8 + x) + 2*(b + y + t7) + 4*(~s + t6) + 8*t5  in [43, 65]
  where t7 = ~(a ^ t5), t6 = ~(b ^ t5).

WAIT A SECOND!! STOP EVERYTHING!!
LOOK AT `S_lw` AND `S_4` AGAIN:
  S_4 = 32 + t8 + 2*t7 + 4*t6 + 8*t5
  S_lw = 8 + 4*(~s) + a + x + 2*b + 2*y
Remember we want to add `M + ma_w` into `P[:7] + [c0]` using ONE `overflow()` call!
Currently `last_word + row 4` costs:
  - `last_word`: 4 ANDs (8.0 T) + overflow(n=8, C_fwd=2, C_rev=3: 14.5 T) = 22.50 T
  - `row 4`:     g_w,c4_w (4.0 T) + plus(n=8, C=4: 15.0 T)              = 19.00 T
  Total (excluding g_w, c4_w which move to row 3): 37.50 T (+ 0.50 T penalty on row 3 -> 37.00 T budget!).

NOW LOOK AT TWO COMPLETELY DIFFERENT ARCHITECTURES FOR COMPUTING `M` INTO `overflow()`!

=== ARCHITECTURE A: Direct Carry-Save / Ripple with HMR-erased intermediates! ===
Wait: before overflow(), we have 5 free wires (after c0 and ma_w)!
Suppose we compute `M` in `K` ANDs, keeping ONLY 3 clean wires live during `overflow()`!
Wait: CAN WE COMPUTE `M` IN <= 7 ANDs (ONLY 14-16 T TOTAL!) WITH <= 3 CLEAN WIRES LIVE DURING overflow()?!
Let's check the EXACT number of ANDs needed to compute `M` (bits m0, m1, m2, m3, m4, m6; m5 = ~m6):
  1. `x = (A & D) ^ s`  [AND #1]
  2. `y = (A & B) ^ s`  [AND #2]
  Now we have 7 bits (a, b, t5, t8, s, x, y) -> want 6 bits (m0, m1, m2, m3, m4, m6) of:
    M = 40 + (a + t8 + x) + 2*(b + y + (1^a^t5)) + 4*((1^s) + (1^b^t5)) + 8*t5
  Remember:
    - `m0 = a ^ t8 ^ x`  (0 ANDs!! Linear in (a, t8, x)!)
    - `c1 = MAJ(a, t8, x)` [AND #3]
    Now H = (M - m0)//2 = 20 + c1 + y + 2*(~s) + R(a, b, t5)  in [21, 32]!
    where R(a, b, t5) = b + (1^a^t5) + 2*(1^b^t5) + 4*t5  in {1,2,2,3, 4,5,7,8}!
    LOOK AT THE BINARY BITS OF H (h0=m1, h1=m2, h2=m3, h3=m4, h4=m5=~m6, h5=m6):
      `h0 = m1 = c1 ^ y ^ b ^ (1^a^t5) = 1 ^ a ^ b ^ t5 ^ y ^ c1`  (**0 ANDs!! LINEAR IN (a,b,t5,y,c1)!!**)
      **WHOA!! STOP EVERYTHING!! DID YOU JUST SEE THAT?!**
      - `m0` = `a ^ t8 ^ x`             (**0 ANDs!**)
      - `m1` = `1 ^ a ^ b ^ t5 ^ y ^ c1` (**0 ANDs!!**)
      LET'S CHECK `Q = (H - h0) // 2` = `(M - m0 - 2*m1) // 4`!!
      Let's print `Q` in Python RIGHT NOW! It is ONLY in `[10, 16]` (SPAN = 6, ONLY 7 VALUES: 10, 11, 12, 13, 14, 15, 16)!!
"""
import itertools

# Check Q = (M - m0 - 2*m1) // 4 as a function of (a, b, t5, s, y, c1)!
Q_map = {}
for m in range(64):
    a = (m >> 0) & 1
    b = (m >> 1) & 1
    t5 = (m >> 2) & 1
    s = (m >> 3) & 1
    y = (m >> 4) & 1
    c1 = (m >> 5) & 1
    t7 = 1 ^ a ^ t5
    t6 = 1 ^ b ^ t5
    H = 20 + c1 + y + b + t7 + 2*((1^s) + t6) + 4*t5
    m1 = H & 1
    assert m1 == (1 ^ a ^ b ^ t5 ^ y ^ c1)
    Q = H >> 1
    Q_map[m] = Q

print(f"Q = (M - m0 - 2*m1) // 4: min={min(Q_map.values())}, max={max(Q_map.values())}")
# Wait: what is Q algebraically?!
#   H = 20 + (c1 + y + b + t7) + 2*(~s + t6) + 4*t5
#   Q = 10 + floor((c1 + y + b + t7) / 2) + (~s + t6) + 2*t5 !!
#   Let c2 = floor((c1 + y + b + t7) / 2) in {0, 1, 2}!!
#   HOLD EVERYTHING!! STOP!! FREEZE!!
#   `c1 + y + b + t7` is a sum of 4 bits (0..4), so:
#     `floor((c1+y+b+t7)/2) = (c1+y+b+t7 - (c1^y^b^t7)) / 2` in {0, 1, 2}:
#     - bit 0 of c2 (`c2_lo`): `MAJ_2_of_4` = `(c1&y) ^ (b&t7) ^ ((c1^y)&(b^t7))`!
#       WAIT: `c2_lo = ((c1^b) & (y^t7)) ^ (c1&b) ^ (y&t7)`? Even simpler:
#       Compress 4 bits `(c1, y, b, t7)`:
#         `p = b ^ t7` (= `1 ^ a ^ b ^ t5`, LINEAR!), `g = b & t7` [1 AND]
#         `q = c1 ^ y`, `h = c1 & y` [1 AND]
#         Wait: `c1 + y + b + t7 = (p^q) + 2*(g + h + (p&q))`!!
#         LOOK AT `g + h + (p&q)` (it's in `0..2`, because if `p=1` then `b != t7` so `g=0`! And if `q=1` then `h=0`!!):
#         **THEREFORE `g`, `h`, AND `p&q` CANNOT ALL BE 1! IN FACT `p&q == 1 => g == 0 AND h == 0`!!**
#         SO:
#           `c2_lo = g ^ h ^ (p & q)`  (bit 0 of c2!)
#           `c2_hi = g & h`            (bit 1 of c2! ONLY 1 when c1=y=b=t7=1!)
#         HOLD ON! Look at `Q = 10 + c2_lo + 2*c2_hi + (~s + t6) + 2*t5`!
#         Wait: `Q` has ONLY **4 BITS**: `m2 (bit0), m3 (bit1), m4 (bit2), m6 (bit3)` (since Q in 10..16, `bit3(Q) = [Q==16] = m6`, `bit2(Q) = [Q<16] & ...`, actually:
#           Q=10: 01010, Q=11: 01011, Q=12: 01100, Q=13: 01101, Q=14: 01110, Q=15: 01111, Q=16: 10000!)
#         WHOA!! LOOK AT `Q` IN BINARY (`10..16`):
#           10 = 0_1010
#           11 = 0_1011
#           12 = 0_1100
#           13 = 0_1101
#           14 = 0_1110
#           15 = 0_1111
#           16 = 1_0000
#         **BIT 3 OF Q IS `~m6` (`= m5`!!), BIT 4 OF Q IS `m6`!!**
#         **SO Q ONLY HAS *FOUR* NON-TRIVIAL BITS: `m2 = bit0(Q)`, `m3 = bit1(Q)`, `m4 = bit2(Q)`, `m6 = bit4(Q)`!!**
#
# LET'S PRINT THE EXACT ANF OF `m2, m3, m4, m6` IN `(a, b, t5, s, y, c1)` RIGHT NOW!!

names = ["a", "b", "t5", "s", "y", "c1"]
for bidx, bname in [(0, "m2 (bit0 of Q)"), (1, "m3 (bit1 of Q)"), (2, "m4 (bit2 of Q)"), (4, "m6 (bit4 of Q)")]:
    tt = [(Q_map[m] >> bidx) & 1 for m in range(64)]
    anf = tt[:]
    for i in range(6):
        for m in range(64):
            if m & (1 << i): anf[m] ^= anf[m ^ (1 << i)]
    max_deg = max((bin(m).count("1") for m in range(64) if anf[m]), default=0)
    terms = ["1" if m == 0 else "*".join(names[i] for i in range(6) if (m >> i) & 1) for m in range(64) if anf[m]]
    print(f"\n{bname}: deg={max_deg}, {len(terms)} terms:")
    print("  " + " ^ ".join(terms))

# WAIT A SECOND!! CHECK `m2` (bit 0 of Q)!!
#   Q = 10 + c2_lo + 2*c2_hi + ~s + t6 + 2*t5
#   So `m2 = Q & 1 = c2_lo ^ (~s) ^ t6`!!
#   Look at `c2_lo` = `(b & t7) ^ (c1 & y) ^ ((b ^ t7) & (c1 ^ y))`!
#   Notice `c2_lo` is the symmetric degree-2 function `S_2(b, t7, c1, y)`!!
#   AND WHAT IS THE MULTIPLICATIVE COMPLEXITY OF `S_2(u0, u1, u2, u3)` (sum of all 6 pairs)?!
#   `(u0 ^ u1) & (u2 ^ u3) ^ (u0 & u1) ^ (u2 & u3)` -> Wait: can `S_2(u0,u1,u2,u3)` be computed in **2** ANDs?!
#   CHECK!! `S_2(u0,u1,u2,u3) = (u0 ^ u1 ^ u2) & (u1 ^ u2 ^ u3) ^ ...`?!
#   Check the rank of the quadratic form `S_2(u0,u1,u2,u3)` over GF(2) (4x4 skew-symmetric matrix with all 1s off-diagonal):
#   Rank of J_4 - I_4 over GF(2): rows are (0111), (1011), (1101), (1110), sum of all 4 = 0, wait:
#   det = 1? No, (1111) is NOT in nullspace? (0+1+1+1=1 != 0!). So rank is **4** -> minimum **2** ANDs!!
#   EXACT 2-AND FACTORIZATION OF S_2(u0, u1, u2, u3)!!
#     Let A = (u0 ^ u1) & (u2 ^ u3)  = u0u2 ^ u0u3 ^ u1u2 ^ u1u3
#     Wait: we want u0u1 ^ u0u2 ^ u0u3 ^ u1u2 ^ u1u3 ^ u2u3 = A ^ (u0&u1) ^ (u2&u3) — that's 3 ANDs!
#     Try: (u0 ^ u2) & (u1 ^ u2 ^ u3) ^ (u0 ^ u1) & (u3 ^ u2)? Let's check exact 2-AND factorization!
u_tts = [sum(((m >> i) & 1) << m for m in range(16)) for i in range(4)]
s2 = 0
for i in range(4):
    for j in range(i + 1, 4):
        s2 ^= u_tts[i] & u_tts[j]
aff4 = [sum(u_tts[i] for i in range(4) if (m >> i) & 1) ^ (0xFFFF if (m >> 4) & 1 else 0) for m in range(32)]
found_s2 = None
for a1 in range(1, 16):
    for b1 in range(a1 + 1, 16):
        p1 = aff4[a1] & aff4[b1]
        for a2 in range(1, 16):
            for b2 in range(a2 + 1, 16):
                p2 = aff4[a2] & aff4[b2]
                if (p1 ^ p2 ^ s2) in aff4:
                    found_s2 = (a1, b1, a2, b2, aff4.index(p1 ^ p2 ^ s2))
                    break
            if found_s2: break
        if found_s2: break
    if found_s2: break
print("\n2-AND factorization of S_2(u0,u1,u2,u3):", found_s2)
if found_s2:
    a1, b1, a2, b2, rem = found_s2
    def fmt(m):
        ns = ["u0", "u1", "u2", "u3"]
        t = [ns[i] for i in range(4) if (m >> i) & 1]
        if (m >> 4) & 1: t.append("1")
        return "^".join(t) or "0"
    print(f"  S_2 = ({fmt(a1)})&({fmt(b1)}) ^ ({fmt(a2)})&({fmt(b2)}) ^ ({fmt(rem)})")
