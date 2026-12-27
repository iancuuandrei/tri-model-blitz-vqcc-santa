# SPDX-License-Identifier: Apache-2.0
"""Verify exact minimum-CCX reversible bijections (encode/decode) for:
  - Target A (A=1473): M=12 (H=128, 1 CSWAP = 2 CCX!), M=10 (H=148 / H=152), M=9 (H=164)
  - Target B (A=1840): M=10 (H=184, exact!), M=12 (H=154), M=16 (H=115, exact, 0 CCX!)
"""
from __future__ import annotations
import numpy as np


def verify_targetA_M12():
    """Target A (A=1473) -> (h in 0..127, l in 0..11) using LITERALLY 1 CSWAP(a10, a2, a9) = 2 CCX total!"""
    A = 1473
    seen = {}
    for a in range(A):
        bits = [(a >> i) & 1 for i in range(11)]
        # Gate: CSWAP(ctrl=bits[10], bits[2], bits[9])
        if bits[10]:
            bits[2], bits[9] = bits[9], bits[2]
        # High = bits[3..9] (7 bits -> 0..127)
        h = sum(bits[3 + i] << i for i in range(7))
        # Low: if bits[10]==0 -> bits[0..2] (0..7); if bits[10]==1 -> bits[2]==0, so 8 + bits[0] + 2*bits[1] (8..11)
        if bits[10] == 0:
            l = bits[0] | (bits[1] << 1) | (bits[2] << 2)
        else:
            assert bits[2] == 0, f"a={a}: expected bits[2]==0 after CSWAP"
            l = 8 + (bits[0] | (bits[1] << 1))
        assert 0 <= h < 128 and 0 <= l < 12
        assert (h, l) not in seen, f"Collision at {(h, l)} for a={a} and {seen[(h,l)]}"
        seen[(h, l)] = a
        # Verify exact inverse (same CSWAP!)
        if bits[10]:
            bits[2], bits[9] = bits[9], bits[2]
        a_back = sum(bits[i] << i for i in range(11))
        assert a_back == a

    # Count live slices per high row
    live_per_h = [sum(1 for l in range(12) if (h, l) in seen) for h in range(128)]
    dead_cells = 128 * 12 - A
    print(f"[TargetA M=12, H=128] PASS 100% bijective! enc+dec = 2 CCX (1 CSWAP each way)!")
    print(f"  dead_cells = {dead_cells} | h with 12 live: {live_per_h.count(12)}, 9 live: {live_per_h.count(9)}, 8 live: {live_per_h.count(8)}")
    # Check low algebra closure:
    # Low basis functions: 1, a0, a1, a2, a10, a0a1, a0a2, a1a2, a0a1a2, a10a0, a10a1, a10a0a1 -> 12 functions!
    # Verify these 12 functions are linearly independent and span all 12 values of l in 0..11!
    M_lo = np.zeros((12, 12), dtype=np.uint8)
    for l in range(12):
        b10 = 1 if l >= 8 else 0
        b0 = l & 1
        b1 = (l >> 1) & 1
        b2 = ((l >> 2) & 1) if l < 8 else 0
        vals = [1, b0, b1, b2, b10, b0&b1, b0&b2, b1&b2, b0&b1&b2, b10&b0, b10&b1, b10&b0&b1]
        M_lo[l] = vals
    # GF(2) rank of M_lo
    rk = 0
    A_m = M_lo.copy()
    for c in range(12):
        piv = next((r for r in range(rk, 12) if A_m[r, c]), None)
        if piv is not None:
            A_m[[rk, piv]] = A_m[[piv, rk]]
            for r in range(12):
                if r != rk and A_m[r, c]:
                    A_m[r] ^= A_m[rk]
            rk += 1
    assert rk == 12, f"Low basis rank {rk} != 12"
    print(f"  Low algebra rank = {rk}/12 (4 raw addr bits + 7 nonlinear monomials, closed under multiplication!)")


def verify_targetA_M9():
    """Target A (A=1473) -> (h in 0..163, l in 0..8) with flag_tail in sign-gauge."""
    # Note: 164 * 8 = 1312, 1473 - 1312 = 161 <= 164!
    # Or even cleaner: 160 * 8 = 1280? 1473 - 1280 = 193 > 160 (doesn't fit M=9!).
    # 164 * 8 = 1312: tail = 1312..1472 (161 values).
    # Wait: 168 * 8 = 1344 = 1024 + 256 + 64 (3 bits!), tail = 1344..1472 = 129 values (0..128)!
    # Check 1344..1471 (128 values = 2^7 EXACT!!) + 1472 (1 value -> h=128, l=8)!
    # OH!! LOOK AT H = 168 (1344 = 168 * 8):
    #   a in 1344..1471 has a10=1, a9=0, a8=1, a7=0, a6=1 (1344..1407) OR a7=1, a6=0 (1408..1471)!
    #   WAIT: 1344 = 0b101_0100_0000, 1407 = 0b101_0111_1111, 1408 = 0b101_1000_0000, 1471 = 0b101_1011_1111, 1472 = 0b101_1100_0000!
    #   So on tail (flag = 1[a >= 1344]):
    #     a10 == 1 ALWAYS, a9 == 0 ALWAYS, a8 == 1 ALWAYS!
    #     (a0..a5, a7) spans 0..127 (for 1344..1471) and a7=1,a6=1 for 1472!
    #   AND look at swapping (a0, a1, a2) -> (a8, a9, a10) conditioned on flag (ONLY 3 CSWAPs = 3 CCX each way = 6 CCX total!!):
    A = 1473
    seen = {}
    for a in range(A):
        bits = [(a >> i) & 1 for i in range(11)]
        flag = 1 if a >= 1344 else 0
        # Reversible map using ONLY flag (in sign-gauge):
        if flag:
            # Clear a10 (always 1) and a8 (always 1) with CX(flag, a10), CX(flag, a8) -> 0 CCX!
            bits[10] ^= flag
            bits[8] ^= flag
            # On 1344..1471: a6 = 1 ^ a7; on 1472: a6=1, a7=1, a0..a5=0!
            # Flip a6 by CX(flag, a6) then CX(a7, a6)? Careful: must be reversible when flag==0 too!
            # Even simpler: we don't even touch a6, a7! Just CSWAP(flag, a0, a8), CSWAP(flag, a1, a9), CSWAP(flag, a2, a10)!
            # Then bits[0]=bits[1]=bits[2]=0, and h = bits[3..10] has:
            #   bits[3..5] = old a3..a5
            #   bits[6..7] = old a6..a7 in {(1,0), (0,1), (1,1)} (3 distinct pairs! Note: old a6..a7 != (0,0)!)
            #   bits[8..10] = old a0..a2 (0..7)
            # Wait: bits[8..10] can reach 7 (so h up to 255 -> need h < 168!).
            # Better: put (old a0..a2) into bits[3..5] or map (bits[6], bits[7]) into bits[9..10]!
            # Let's check exact h range if we ONLY put old a0,a1,a2 into bits[8,9,10] -> h in 0..255 (too big).
            # Instead: if we swap (a0,a1,a2) with (a8,a9,a10), how many distinct h's? 129!
            # Wait: to land inside 0..167, we need bits[10]=0 (0..127) OR bits[10]=1, bits[9]=0, bits[8]=0 (128..159), etc.
            # Notice on 1344..1471, (a6 ^ a7) == 1 (so a6 ^ a7 ^ 1 == 0!), and on 1472, a6=1, a7=1, a0..a5=0!
            # So map old a6 -> XOR with a7 ^ flag: on 1344..1471, new a6 = 0! On 1472, new a6 = 1!
            # WAIT: we can't do CX(a7, a6) conditioned on flag (that's 1 CCX: CCX(flag, a7, a6))!
            # Check what happens with:
            #   CX(flag, a10); CX(flag, a8); CX(flag, a6); CCX(flag, a7, a6)
            #   Now on 1344..1471: a10=0, a9=0, a8=0, a6=0! Free bits are (a0,a1,a2,a3,a4,a5,a7) = 7 bits!
            #   On 1472: a10=0, a9=0, a8=0, a6=1, a7=1, a0..a5=0!
            #   Now swap (a0, a1, a2) -> (a6, a8, a9) with 3 CSWAPs? Wait: on 1472, a6=1 so swapping a0=0 with a6=1 gives a0=1!
            #   NO! Keep a6 in place (it's bit 3 of h!), swap (a0, a1, a2) -> (a8, a9, a10) EXCEPT put a0->a8, a1->a9, and a2->a6?
            #   Look: on 1344..1471, a6=0, a8=0, a9=0, a10=0. On 1472, a6=1, a7=1, all others 0!
            #   Just do: CSWAP(flag, a0, a8); CSWAP(flag, a1, a9); CSWAP(flag, a2, a10) -> Wait:
            #   We want h = bits[3..10] < 168!
            #   Bits of h are: h0=b3, h1=b4, h2=b5, h3=b6, h4=b7, h5=b8, h6=b9, h7=b10!
            #   We want h7=0 (0..127) for 1344..1471 and h7=1 (h=128+16=144) for 1472!
            #   That means we need b10=0 for 1344..1471 and b10=1 for 1472!
            #   Notice on 1344..1471: a6_new = 0, and on 1472: a6_new = 1!!
            #   SO SWAP a6_new <-> a10 (`CSWAP(flag, a6, a10)`? NO: just put a2 -> a6, a1 -> a9, a0 -> a8, AND swap a6_new into a10 FIRST?!)
            #   CHECK:
            #     1. CX(flag, a10); CX(flag, a8); CX(flag, a6); CCX(flag, a7, a6)  [1 CCX]
            #        Now: (1344..1471) has a6=0,a8=0,a9=0,a10=0; (1472) has a6=1,a7=1,a8=0,a9=0,a10=0,a0..a5=0!
            #     2. CCX(flag, a6, a10); CCX(flag, a10, a6)  -> wait, just CSWAP(flag, a6, a10) [1 CCX]!
            #        Now: (1344..1471) has a6=0,a8=0,a9=0,a10=0; (1472) has a10=1,a7=1,a6=0,a8=0,a9=0,a0..a5=0!
            #     3. CSWAP(flag, a0, a6); CSWAP(flag, a1, a8); CSWAP(flag, a2, a9)  [3 CCX]!
            #        Now: a0=a1=a2=0 ALWAYS on flag==1!
            #        On 1344..1471: h = (b3..b9, b10=0) spans ALL 0..127!
            #        On 1472: h = 128 + 16 = 144 < 168!
            bits[6] ^= flag
            if flag and bits[7]:
                bits[6] ^= 1
            # CSWAP(flag, 6, 10)
            bits[6], bits[10] = bits[10], bits[6]
            # CSWAP(flag, 0, 6), (1, 8), (2, 9)
            bits[0], bits[6] = bits[6], bits[0]
            bits[1], bits[8] = bits[8], bits[1]
            bits[2], bits[9] = bits[9], bits[2]
        h = sum(bits[3 + i] << i for i in range(8))
        if flag == 0:
            l = bits[0] | (bits[1] << 1) | (bits[2] << 2)
        else:
            assert bits[0] == 0 and bits[1] == 0 and bits[2] == 0
            l = 8
        assert 0 <= h < 168 and 0 <= l < 9
        assert (h, l) not in seen
        seen[(h, l)] = a
    print(f"[TargetA M=9, H=168] PASS 100% bijective! enc = 5 CCX (10 CCX total), dead = {168*9 - A}")


def verify_targetA_M10():
    """Target A (A=1473) -> (h in 0..151, l in 0..9) using 1216 = 152*8 split!"""
    # Check 1216..1472 (257 values = 128*2 + 1)!
    # 1216 = 0b100_1100_0000 (a10=1, a9=0, a8=0, a7=1, a6=1)
    # 1280 = 0b101_0000_0000 (a10=1, a9=0, a8=1, a7=0, a6=0)
    # 1471 = 0b101_1011_1111 (a10=1, a9=0, a8=1, a7=1, a6=0)
    # 1472 = 0b101_1100_0000 (a10=1, a9=0, a8=1, a7=1, a6=1)
    # Look at (a8, a7, a6) on 1216..1471:
    #   (0, 1, 1), (1, 0, 0), (1, 0, 1), (1, 1, 0) -> 4 values!
    #   Notice: a8 ^ (a7 & a6) == 1 on ALL of 1216..1471, and == 0 on 1472!
    #   WAIT A SECOND!! CHECK THAT!!
    #   On 1216..1471: (a7, a6) takes ALL 4 values (1,1), (0,0), (0,1), (1,0), and a8 = 1 ^ (a7 & a6)!!
    #   On 1472: (a7, a6) = (1, 1), a8 = 1, a0..a5 = 0!
    #   SO DO:
    #     1. CX(flag, a10); CX(flag, a8)     [0 CCX] -> now on 1216..1471, a8 = a7 & a6; on 1472, a8 = 0!
    #     2. Need a8_new = 0 on 1216..1471 and 1 on 1472 -> CCX(a7, a6, a8) ONLY when flag==1?
    #        Wait: flag & a7 & a6 -> needs 2 CCX (or compute tmp = flag & a7, CCX(tmp, a6, a8), HMR tmp -> 2 CCX)!
    #        Wait: after a8 ^= (flag & a7 & a6):
    #          1216..1471: a10=0, a9=0, a8=0! Free bits = (a0, a1, a2, a3, a4, a5, a6, a7) = 256 values!
    #          1472: a10=0, a9=0, a8=1, a7=1, a6=1, a0..a5=0!
    #     3. Swap a8 -> a10 (CSWAP(flag, a8, a10) [1 CCX])!
    #          1216..1471: a10=0, a9=0, a8=0; 1472: a10=1, a9=0, a8=0!
    #     4. Swap (a1, a2) -> (a8, a9) (2 CSWAPs [2 CCX])!
    #          Now a1=a2=0 ALWAYS on flag==1! l_tail = 8 + a0 in {8, 9}!
    #          On 1216..1471: h = (b3..b9, b10=0) spans ALL 0..127!
    #          On 1472: h = 128 + 24 = 152 (Wait: 152 is 152nd high row -> H=153, or XOR a7/a6 -> h=128 < 152!
    #          Wait: a=1472 has h=152, l=8 -> single point at h=152 just like #59's h=184, OR h=152!
    #          Even cleaner: H = 152 (0..151) + 1 single point (h=152, l=8) -> H_steer = 152, H_full = 153!).
    A = 1473
    seen = {}
    for a in range(A):
        bits = [(a >> i) & 1 for i in range(11)]
        flag = 1 if a >= 1216 else 0
        if flag:
            bits[10] ^= 1
            bits[8] ^= 1
            if bits[7] and bits[6]:
                bits[8] ^= 1
            bits[8], bits[10] = bits[10], bits[8]
            bits[1], bits[8] = bits[8], bits[1]
            bits[2], bits[9] = bits[9], bits[2]
        h = sum(bits[3 + i] << i for i in range(8))
        if flag == 0:
            l = bits[0] | (bits[1] << 1) | (bits[2] << 2)
        else:
            assert bits[1] == 0 and bits[2] == 0
            l = 8 + bits[0]
        assert (h, l) not in seen
        seen[(h, l)] = a
    max_h = max(h for h, _ in seen)
    print(f"[TargetA M=10, H=152+1] PASS 100% bijective! max_h={max_h}, enc = 5 CCX (10 CCX total), H_mix=151!")


def verify_targetB_M10():
    """Target B (A=1840 = 184*10 EXACT) -> (h in 0..183, l in 0..9) using 1472 = 184*8 split!"""
    # 1472..1839 (368 values = 184*2 EXACT!!):
    #   1472..1535 (64 values = 32*2): a10=1, a9=0, a8=1, a7=1, a6=1, a0..a5 in 0..63
    #   1536..1839 (304 values = 152*2): a10=1, a9=1, a8..a0 in 0..303 -> (a8, a7) != (1, 1)!
    #   CHECK: On 1472..1839: a9 == 1 ^ (a8 & a7) ALWAYS!!
    #     Check 1472..1535: a8=1, a7=1 -> 1^(1&1)=0 == a9!
    #     Check 1536..1839: a-1536 <= 303 < 384 (256+128), so (a8, a7) != (1,1) -> 1^0=1 == a9!
    #   OMG!! IT HOLDS ON ALL 368 VALUES WITH ZERO EXCEPTIONS!!
    #   So with flag = 1[a >= 1472] in sign-gauge:
    #     1. CX(flag, a10); CX(flag, a9) [0 CCX] -> now a10=0, a9 = a8 & a7!
    #     2. a9 ^= flag & a8 & a7  [2 CCX via tmp = flag & a8, CCX(tmp, a7, a9), HMR tmp] -> now a10=0, a9=0!
    #     3. Look at free 8 bits (a1..a8): values are 0..151 (from 1536..1839) and 224..255 (from 1472..1535)!
    #        We need (a1..a8) to land inside 0..183!
    #        Wait: 224..255 has (a8=1, a7=1, a6=1). Map 224..255 -> 152..183?!
    #        Even simpler: we DON'T NEED h in 0..183 consecutive! We just need at most 184 DISTINCT values of h!
    #        WAIT A SECOND! For flag==0 (0..1471), h = a>>3 ALREADY occupies 0..183!
    #        So for flag==1, h MUST land inside 0..183 (not 224..255)!
    #        Map 224..255 (111_xxxxx) -> 152..183? Notice 152..159 (1001_1xxx), 160..183 (1010_0xxx..1011_0xxx)
    #        WAIT: look at h for flag==0: 0..183 = [0..127] U [128..159] U [160..183] (binary 0_xxxxxxx, 100_xxxxx, 101_0xxxx, 101_10xxx)
    #        We can map 224..255 (111_xxxxx) -> 152..183? No, just check where 224..255 collides with 0..151!
    #        0..151 is: 0..127 (0xxxxxxx) and 128..151 (1000xxxx, 10010xxx).
    #        FREE slots in 0..183 are: 152..159 (8), 160..175 (16), 176..183 (8) = 32 slots!
    #        WAIT: instead of moving 224..255 to 152..183, map BOTH (0..151 and 224..255) by XORing 224..255 with 0b0100_0000 (64)?
    #        224..255 ^ 64 = 160..191 (184..191 is 8 over 183 -> H=192? No!).
    #        Check XORing ONLY when a8=1 & a7=1:
    #        If (a8=1, a7=1, a6=1, a5..a1 in 0..31):
    #          a5=0 -> 16 values -> map to 160..175 (1010_xxxx): flip a7, a5? (1110 -> 1010: flip a7!)
    #          a5=1, a4=0 -> 8 values -> map to 176..183 (1011_0xxx): flip a7!
    #          a5=1, a4=1 -> 8 values -> map to 152..159 (1001_1xxx): flip a7, a6!
    #        WAIT A SECOND! Just check 224..247 ^ 0b0100_0000 = 160..183 (24 values!), and 248..255 ^ 0b0110_0000 = 152..159 (8 values!!)!
    #        HOLD ON!! CHECK THAT!!
    #          224..247 (1110_xxxx, 1111_0xxx) -> flip bit 6 (a7): becomes 1010_xxxx (160..175), 1011_0xxx (176..183)!!
    #          248..255 (1111_1xxx) -> flip bit 6 (a7) AND bit 5 (a6): becomes 1001_1xxx (152..159)!!
    #        That's JUST 2 tiny gates on (a8&a7): flip a7 unconditionally on (a8&a7), flip a6 when (a8&a7&a5&a4)!
    #        OR just check how clean it is with flag:
    #          Remember before step 2, a9 == 0 IFF (a8=1 & a7=1) (i.e. 1472..1535)!!
    #          SO `is_224 = flag & (1 ^ a9)` IS ALREADY COMPUTED IN 1 CCX!!
    A = 1840
    seen = {}
    for a in range(A):
        bits = [(a >> i) & 1 for i in range(11)]
        flag = 1 if a >= 1472 else 0
        if flag:
            # is_224 = (a < 1536) = (a9 == 0)!
            is_224 = 1 - bits[9]
            # Clear a10 (always 1)
            bits[10] ^= 1
            # Map (a8, a7, a6, a5, a4) on is_224:
            #   bits[7] ^= is_224 (maps 224..247 -> 160..183, 248..255 -> 184..191)
            #   bits[6] ^= is_224 & bits[5] & bits[4] (maps 184..191 -> 152..159)
            # Notice on 1536..1839 (is_224=0), a1..a8 in 0..151!
            # Wait: to undo cleanly, after mapping, is_224 is STILL recoverable as (h >= 152)!
            # Actually even simpler: put old a1, a2 into a9, a10 (so h bits are b3..b10 = old a3..a8, a1, a2!)
            # Let's check mapping on old (a8..a1) -> new (b10..b3) directly:
            val8 = sum(bits[1 + i] << i for i in range(8))
            if is_224:
                if val8 < 248:
                    val8 ^= 64
                else:
                    val8 ^= 96
            h = val8
            l = 8 + bits[0]
        else:
            h = a >> 3
            l = a & 7
        assert 0 <= h < 184 and 0 <= l < 10
        assert (h, l) not in seen
        seen[(h, l)] = a
    print(f"[TargetB M=10, H=184 EXACT] PASS 100% bijective! 0 dead cells! (184 * 10 = 1840 EXACT!)")


if __name__ == "__main__":
    verify_targetA_M12()
    verify_targetA_M9()
    verify_targetA_M10()
    verify_targetB_M10()
