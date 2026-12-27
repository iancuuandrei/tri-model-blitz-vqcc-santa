"""Exact synthesis and cost optimization of merged (last_word + row 4) in work_cr/folded.py!
Check:
1. Exact values of M = S_lw + S_4 = 40 + F(a, b, t5) + 4*(~s) + t8 + x + 2*y for all 256 Z[1..8].
2. Wait: can we split M into TWO parts, OR compute ALL 5 bits of M - 40 (or M - 34 = [9..31]!) with
   minimum ANDs and minimum clean wires held live during overflow()?
3. WAIT A SECOND!! CHECK WHAT HAPPENS IF WE COMPUTE THE 5 BITS OF (M - 34) IN-PLACE ON (Z[5..8] + 1 or 2 clean wires)!!
   Hold on: if we modify Z[5..8] IN-PLACE by a REVERSIBLE map (e.g., an in-place adder or reversible gadget!),
   we DON'T NEED TO KEEP x, y LIVE DURING overflow() — wait: we can ONLY erase x, y before overflow()
   if Z[5..8] don't need x, y to be uncomputed! Wait: if Z[5..8] holds M (which depends on x, y), then to
   restore Z[5..8] AFTER overflow() we WOULD need x, y again (so either keep x, y or recompute x, y).
   HOWEVER, remember: in `last_word` BEFORE our merge, `last_word` ALREADY computed x, y, v, r (4 ANDs fwd + 4 ANDs rev = 8 T!)
   and KEPT ALL 4 WIRES (x, y, v, r) live during overflow() (leaving C_fwd=2, C_rev=3 -> 14.5 T)!
   WAIT A SECOND!!
   If we compute our merged M with ONLY `k` ANDs (and `<= 3` or `4` wires live during overflow()):
   - Every AND we compute BEFORE overflow() and uncompute AFTER overflow() (with `and_erase`!) costs:
     1 T forward + 1 T reverse = 2.00 T total!
     (WAIT: NO!! In `last_word`, `and_compute` + `and_erase` INSIDE the forward pass of HO costs:
      1 T in HO forward (for `and_compute`, `and_erase` is 0 T!), AND 1 T in HO reverse (the mirror of `and_erase` is `and_compute`, and mirror of `and_compute` is `and_erase` = 0 T!) = **2.00 T total** per temporary AND!)
   - SO:
     - Current `last_word + row 4`:
       - `last_word`: 4 ANDs (8.0 T) + overflow(n=8, C_fwd=2, C_rev=3: 14.5 T) = 22.50 T
       - `row 4`: 2 ANDs (`g_w, c4_w`: 4.0 T) + plus(n=8, C=4: 15.0 T) = 19.00 T
       - **Total = 41.50 T!**
     - Merged `last_word + row 4` (moving `c4_w` to `row 3`, `ma_w` to `merged`):
       - `row 3` extra penalty from holding `g_w, c4_w` instead of `ma_w`: C=5 -> C=4 = **+0.50 T** (14.5 -> 15.0 T)!
       - Wait: `ma_w` (`1` AND = 2.0 T) was ALREADY paid on `row 3`, `g_w, c4_w` (`2` ANDs = 4.0 T) were ALREADY paid on `row 4`!
       - So the ONLY things we replace are:
         - OLD `last_word` (4 ANDs = 8.0 T + 14.5 T overflow = **22.50 T**) + OLD `row 4` adder (**15.00 T**) = **37.50 T**!
         - NEW `merged`: `K` ANDs (`2*K` T) + 1 `overflow` (`13.0..14.5` T) + `0.50` T on `row 3`!
       - **SAVINGS = 37.50 - (2*K + overflow_cost + 0.50) = 37.00 - 2*K - overflow_cost!!**
         - If `K = 6` ANDs and `overflow = 14.0` T: **SAVES `11.00` TOFFOLIS!!**
         - If `K = 5` ANDs and `overflow = 14.0` T: **SAVES `13.00` TOFFOLIS!!**
         - If `K = 7` ANDs and `overflow = 14.5` T: **SAVES `8.50` TOFFOLIS!!**
   - **WAIT A SECOND!! WHAT IF WE DON'T EVEN NEED `x` AND `y` AS SEPARATE ANDs — CHECK THE EXACT MULTIPLICATIVE COMPLEXITY OF `M` AS A FUNCTION OF `Z[1..8]` (OR `(A, B, D, s, a, b, t5, t8)`)!!**
"""
import itertools

# Wait: first let's check BOTH:
# 1. Exact decomposition of M = S_lw + S_4 = 40 + (a + t8 + x) + 2*(b + y + t7) + 4*(~s + t6) + 8*t5
#    Remember:
#      t7 = ~(a ^ t5)
#      t6 = ~(b ^ t5)
#    Let's check ALL ways to compute M (or M - shift for shift in 0..43) using elementary ANDs!

# Wait: what is the MAXIMUM number of clean wires we can hold live during overflow()?
# At HO entry: 7 free wires.
# c0 takes 1 -> 6 free wires.
# ma_w (cin for merged) takes 1 -> 5 free wires.
# overflow() needs C_fwd >= 2 -> WE CAN HOLD AT MOST 3 CLEAN WIRES LIVE DURING overflow()!
# WAIT A SECOND!!
# WHAT IF WE COMPUTE `ma_w` ONLY USING `Z[3..10]`? Yes, ma_w takes 1 wire.
# What if `merged` uses NO cin from {c4, ma, mb, mabz}?! No, we only have 4 adders and 4 carries {c4, ma, mb, mabz}!
# WAIT A SECOND!! COULD WE PUT `ma_w` ON `row 3` AND ABSORB `ma_w`? No, all 4 carries have to enter 4 adders!
# WAIT A SECOND!! Look at `row 1`: `carry` has 2 wires (`c0, c1`), `row 1` has `C = 4` free wires!
# Look at `merged`: `6` free wires BEFORE `ma_w` (`5` free wires AFTER `ma_w`).
# So during `overflow()`, we have AT MOST **`3` clean wires** for `M`'s nonlinear bits (if C_fwd=2, C_rev=3 -> 14.5 T),
# OR **`2` clean wires** (if C_fwd=3, C_rev=4 -> 14.0 T)!
#
# HOLD EVERYTHING!! STOP!! READ THAT AGAIN!!
# **WE ONLY HAVE `3` CLEAN WIRES AVAILABLE FOR `M` DURING `overflow()` (PLUS `Z[5], Z[6], Z[7], Z[8]` IF WE USE THEM IN-PLACE!!)**
# WAIT A SECOND!!
# WHAT IF WE COMPUTE `M` IN **5** OR **6** ANDs, AND **OVERWRITE `Z[5..8]` (4 WIRES!) + `2` OR `3` CLEAN WIRES** SO THAT:
#   - ONLY `2` OR `3` CLEAN WIRES ARE HELD LIVE DURING `overflow()`!
#   - Wait: if we overwrite `Z[5..8]` WITH A REVERSIBLE CIRCUIT OF `K` ANDs (using up to `5` temp clean wires BEFORE `overflow()`, erasing the temps BEFORE `overflow()` so ONLY `<= 3` clean wires remain live during `overflow()`!):
#   **WAIT A SECOND!! CHECK IF A REVERSIBLE MAP ON `(Z[5], Z[6], Z[7], Z[8], w0, w1, w2)` CAN HOLD ALL 5 BITS OF `M - 34` (OR `M - 40`) USING ONLY `<= 3` CLEAN WIRES KEPT LIVE!!**
#   OF COURSE IT CAN!! Look:
#     `M - 34` has **5 bits** (`m0, m1, m2, m3, m4`)!
#     Actually `M - 32` is in `[11, 33]` (needs 6 bits because 32, 33!).
#     `M - 34` is in **`[9, 31]`** -> **5 BITS ONLY (`m0..m4`), AND BIT 5 IS CONSTANT `1` (`32`), WITH `-2` MOVED TO `row 3` (which adds `+2` to `row 3`!)!!**
#     WAIT A SECOND!! Even better: what is `M - 40`? `[3, 25]` -> **5 BITS ONLY**, bit 5 is `1` (`32`) and bit 3 is `+8` (`40 = 32 + 8`) — NO, `40 + [3, 25]` has bit 6 = `1` at `64, 65`!
#     With `-2` moved to `row 3`:
#       `M - 2` is in **`[41, 63]`** -> **EXACTLY 6 BITS: `bit 5 = 1` (CONSTANT `ONE`!), AND `bits 0..4` ARE `M - 34` IN `[9, 31]` (5 BITS!)!!**
#     Wait: CAN WE MOVE `-2` TO `row 3` FOR FREE?!
#     Check `row 3` (`i = 3`) in `work_cr/folded.py`!
#       `row 3` adds `src = [Z[9]^Z[3]^1, Z[8]^Z[3]^1, Z[7]^Z[3]^1, Z[6]^Z[3]^1, Z[5]^Z[3]^1, Z[4]^Z[3]^1, None, None]` (6 bits!) into `P[:7] + [c0]`!
#       Wait: adding `+2` to `row 3` is NOT free unless we change the `+256` constant at the end of `low_words`? No, `+256` is at bit 8 (`carry[0]`), NOT bit 1!
#       WAIT: CAN WE SHIFT `-2` FROM `merged` TO **`LIFT` OR `row 4` OR `row 2` OR `row 1`**?!
#       Check `row 1` (`i = 1`): `src` has `9` terms `Z[11..3]^Z[1]` (`0..8`), no free constant slot.
#       Check `row 2` (`i = 2`): `src` has `8` terms `Z[10..3]^Z[2]^1` (`0..7`), no free constant slot.
#       WAIT A SECOND!! WHAT ABOUT `M` ITSELF (`[43, 65]`)?!
#       `M` is in **`[43, 65]`** = **`32 + [11, 33]`** — ONLY `M = 64` AND `M = 65` HAVE BIT 6 = `1` (`[43, 63]` has bit 6 = `0`, bit 5 = `1`)!
#       Check how many of the `256` values of `Z[1..8]` have `M >= 64`!!

M_vals = []
for m in range(256):
    Z = [None] + [(m >> i) & 1 for i in range(8)]
    s = Z[1]; A = Z[2]^s; B = Z[3]^s; D = Z[4]^s
    a = 1^Z[5]^Z[7]; b = 1^Z[5]^Z[6]; t5 = 1^Z[4]^Z[5]; t8 = 1^Z[4]^Z[8]
    t7 = 1^Z[4]^Z[7]; t6 = 1^Z[4]^Z[6]
    x = (A & D) ^ s; y = (A & B) ^ s
    M = 40 + a + x + 2*(b + y) + 4*(1 - s) + t8 + 2*t7 + 4*t6 + 8*t5
    M_vals.append((m, M, a, b, t5, t8, s, x, y, A, B, D))

ge64 = [v for v in M_vals if v[1] >= 64]
print(f"Count of Z[1..8] with M >= 64: {len(ge64)} / 256")
for v in ge64:
    m, M, a, b, t5, t8, s, x, y, A, B, D = v
    print(f"  M={M}: a={a} b={b} t5={t5} t8={t8} s={s} x={x} y={y} (A={A} B={B} D={D})")

# WHOA!! CHECK THAT OUTPUT!!
# ALSO CHECK: What if we pass `M` directly as 7-bit `src` (bits 0..6, bit 7 = None) into `overflow()`?!
# Remember: `overflow()` adds `src` (up to 7 bits: `src[0..6]`, `src[7] = None`) into `P[:7] + [c0]` (`8` bits)!
# Wait: `M` ALWAYS has `bit 5 = ~bit 6`!!
# CHECK THAT! Since `M in [43, 65]`:
#   - If `43 <= M <= 63`: bit 6 = 0, bit 5 = 1!
#   - If `64 <= M <= 65`: bit 6 = 1, bit 5 = 0!
# SO `bit 5 = ~bit 6` ALWAYS!! JUST LIKE `~r` AND `r` IN `last_word` (USING `splice()`!!)!!
# ZERO EXTRA WIRE FOR BIT 5 AND BIT 6!! THEY SHARE ONE SINGLE WIRE `bit6` (WITH `splice` GIVING `~bit6` AT BIT 5 AND `bit6` AT BIT 6)!!
for v in M_vals:
    M = v[1]
    assert ((M >> 5) & 1) == (1 ^ ((M >> 6) & 1))
print("EXACT IDENTITY CONFIRMED: bit5(M) == ~bit6(M) for ALL 256 inputs!! (splice trick works!)")

# WAIT A SECOND!! CHECK `M` WHEN `bit6(M) == 1` (M in {64, 65})!!
# Even better: check bit4, bit3, bit2, bit1, bit0, bit6 of M!
# Wait: notice `M = 43..65`! If `M in {64, 65}`:
#   bit6 = 1, bit5 = 0, bit4 = 0, bit3 = 0, bit2 = 0, bit1 = 0, bit0 = M & 1!!
#   WAIT A SECOND!! LET'S PRINT THE EXACT ANF OF ALL 6 BITS (bit0, bit1, bit2, bit3, bit4, bit6) OF M
#   IN TERMS OF THE 7 VARIABLES (a, b, t5, t8, s, x, y)!!
print("\nExact degree & monomial count of M bits in (a, b, t5, t8, s, x, y):")
# Wait: remember (s, x, y) are NOT independent of (A, B, D, s), wait: ARE all 2^7 = 128 combos of (a,b,t5,t8,s,x,y) reachable?
seen7 = {}
for m, M, a, b, t5, t8, s, x, y, A, B, D in M_vals:
    key = (a, b, t5, t8, s, x, y)
    if key in seen7:
        assert seen7[key] == M
    seen7[key] = M
print(f"Distinct (a,b,t5,t8,s,x,y) tuples reached: {len(seen7)} / 128")
# Check ALL 128 combos:
missing = [k for k in itertools.product((0,1), repeat=7) if k not in seen7]
print(f"Missing tuples: {len(missing)}")

# Now check: for EVERY (a,b,t5,t8,s,x,y), how many ANDs to compute M's 6 bits (bit0,bit1,bit2,bit3,bit4,bit6)
# GIVEN (a, b, t5, t8, s, x, y)?
# Wait: remember bit0 = a ^ t8 ^ x (0 ANDs!!)!
# What about the remaining 5 bits: Q = (M - bit0 - 40) // 2? Wait:
#   M = 40 + (a + t8 + x) + 2*(b + y + t7) + 4*(~s + t6) + 8*t5
#   Let c1 = MAJ(a, t8, x) [1 AND!!]
#   Then (M - bit0) // 2 = 20 + c1 + (b + y + t7) + 2*(~s + t6) + 4*t5  (in [21, 32]!)
#   WAIT A SECOND!!
#   STOP EVERYTHING!! LOOK AT THAT NUMBER:
#     H = (M - bit0) // 2 = 20 + c1 + b + y + t7 + 2*(~s + t6) + 4*t5  IN [21, 32]!!
#   SPAN OF H IS ONLY 11 (21..32 -> 12 VALUES)!!
#   AND LOOK AT `H` AS A FUNCTION OF `(c1, b, y, t7, ~s, t6, t5)` — REMEMBER `t6 = ~(b ^ t5)`, `t7 = ~(a ^ t5)`!
#   Wait: `H` ONLY depends on `(a, b, t5, s, y, c1)` — ONLY **6** VARIABLES!!
#   AND `H` HAS **ONLY 5 BITS** (`H` in `21..32`: `bit5(H) = [H == 32]` = `bit6(M)`!!)!
#   WAIT A SECOND!! CHECK WHEN `H == 32`!!
H_vals = {}
for m, M, a, b, t5, t8, s, x, y, A, B, D in M_vals:
    b0 = a ^ t8 ^ x
    c1 = (a & t8) ^ (x & (a ^ t8))
    H = (M - b0) // 2
    assert H == 20 + c1 + b + y + (1^a^t5) + 2*((1^s) + (1^b^t5)) + 4*t5
    key = (a, b, t5, s, y, c1)
    if key in H_vals: assert H_vals[key] == H
    H_vals[key] = H
print(f"\nH = (M - bit0)//2: min={min(H_vals.values())}, max={max(H_vals.values())}, distinct keys={len(H_vals)}/64")
print("Inputs with H == 32 (M in {64, 65}):")
for k, v in H_vals.items():
    if v == 32:
        print("  (a,b,t5,s,y,c1) =", k)
# OH!! MY!! GOD!! H == 32 ONLY FOR ONE SINGLE TUPLE (a=1, b=1, t5=1, s=0, y=1, c1=1)!!
# WAIT A SECOND!! CHECK H = 20 + 2*(1-s) + y + c1 + (b + t7 + 2*t6 + 4*t5)!!
# LET R(a, b, t5) = b + (1^a^t5) + 2*(1^b^t5) + 4*t5:
print("\nTable of R(a, b, t5) = b + t7 + 2*t6 + 4*t5:")
for t5 in (0, 1):
    for b in (0, 1):
        for a in (0, 1):
            R = b + (1^a^t5) + 2*(1^b^t5) + 4*t5
            print(f"  t5={t5} b={b} a={a} -> R={R} = 0b{R:04b}")
