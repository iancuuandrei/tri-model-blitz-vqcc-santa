# SPDX-License-Identifier: Apache-2.0
"""Test the invariant-difference / multi-bit remainder discovery on all 9 HEAD functions!

When framing r[lo..hi] by XORing a function f into pivot=r[lo] conjugated by CX(pivot, r[lo+1..hi]):
  - Any wire outside r[lo..hi] (such as z, r[22] in reverse, or U[14..lo-1]) is INVARIANT!
  - Any XOR difference r[i] ^ r[j] for i, j in lo+1..hi (Wait: even r[lo] is changed by f,
    so r[i] ^ r[j] for ANY i, j in lo..hi is INVARIANT before/after framing?
    Check: before CX(lo, i), wire i holds r[i]. After CX(lo, i), wire i holds r[i] ^ r[lo]!
    So wire i and wire j (for i, j in lo+1..hi) hold r[i]^r[lo] and r[j]^r[lo],
    and their XOR is r[i] ^ r[j] — 100% INVARIANT AND ALREADY ON WIRES i AND j!!)
"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fast_synth import load_cache, search_mc, care_bitvecs
from prefix import anf


def main():
    v, u13s = load_cache()
    Xs = u13s >> 1
    d = 129 + 2 * v
    vbits = [(v >> i) & 1 for i in range(6)]
    R18 = 8192 + Xs - 48 * d
    s17 = (R18 < 0).astype(np.int64)
    R17 = R18 - (1 - 2 * s17) * 8 * d
    s16 = (R17 < 0).astype(np.int64)
    R16 = R17 - (1 - 2 * s16) * 4 * d
    s15 = (R16 < 0).astype(np.int64)
    R15 = R16 - (1 - 2 * s15) * 2 * d
    s14 = (R15 < 0).astype(np.int64)
    R14 = R15 - (1 - 2 * s14) * d
    s13 = (R14 < 0).astype(np.int64)

    # Helper to extract bits of R_t (note R_t is shifted by >>14, so bit 8 = r[22], bit 7 = r[21], bit 6 = r[20], bit 9 = z!)
    def b(R, k):
        return (R >> k) & 1

    # IMPORTANT: Check frame signs!
    # In short_end.py forward:
    #   Before t=17: R18 is in complement frame (r[18..23] = ~R18_bits), r[17]=U[17].
    #                Wait: flipping ALL bits of R flips every bit, so b(R,i)^b(R,j) is unchanged!
    #   Before t=16: R17[15..22] is XORed with s17 (constant flip across all of r[15..22]), so b(R17,i)^b(R17,j) is unchanged!
    #   Before t=15: R16[15..22] is XORed with s16, so b(R16,i)^b(R16,j) is unchanged!
    #   Before t=14: R15[15..22] is XORed with s15, so b(R15,i)^b(R15,j) is unchanged!
    # In short_end.py reverse:
    #   Before w22: R14[14..22] is unframed! r[22]=s13, r[21]=b(R14,7), r[20]=b(R14,6)...
    #               Notice if we flip r[14..22] (including r[22]!), then r[22]^r[21], r[21]^r[20], etc. are invariant,
    #               OR if we flip r[14..21] (leaving r[22] untouched as in short_end.py!), then r[22] AND r[21]^r[20], r[20]^r[19] are invariant!
    #   Even better: in short_end.py reverse, why wasn't r[22] in r[15:22]?
    #   BECAUSE in short_end.py, tgt = r[t:23] IS complemented by s_t on r[t..21], while r[22] is NOT in r[15:22] -> wait:
    #   Check short_end.py line 36: `for x in r[14:]: c.xor(x, ONE, z)` — THAT FLIPPED r[22] TOO!
    #   Wait: why did short_end.py reverse NOT flip r[22] in `side()` (`for x in r[15:22]`)?!
    #   Because flipping the TOP bit r[22] before and after `game_add(r[t:23])` CANCELS OUT (top bit only receives XOR, never produces a carry!!)!
    #   WHOA!! THAT'S HUGE! r[22] is NEVER flipped by side() or cofactor()!

    tests = [
        # --- Forward f17 (old 3T) ---
        ("fwd f17: (v2..5, z)", vbits[2:] + [b(R18, 9)], s17),
        ("fwd f17: (v3..5, z, r22^r21)", vbits[3:] + [b(R18, 9), b(R18, 8) ^ b(R18, 7)], s17),
        ("fwd f17: (v3..5, z, r22, r21)", vbits[3:] + [b(R18, 9), b(R18, 8), b(R18, 7)], s17),
        ("fwd f17: (v4..5, z, r22^r21, r21^r20)", vbits[4:] + [b(R18, 9), b(R18, 8) ^ b(R18, 7), b(R18, 7) ^ b(R18, 6)], s17),
        ("fwd f17: (v2..5, z, r22^r21)", vbits[2:] + [b(R18, 9), b(R18, 8) ^ b(R18, 7)], s17),

        # --- Forward f16 (old 3T) ---
        ("fwd f16: (v2..5, z)", vbits[2:] + [b(R17, 9)], s17 ^ s16),
        ("fwd f16: (v3..5, z, r22^r21)", vbits[3:] + [b(R17, 9), b(R17, 8) ^ b(R17, 7)], s17 ^ s16),
        ("fwd f16: (v2..5, z, r22^r21)", vbits[2:] + [b(R17, 9), b(R17, 8) ^ b(R17, 7)], s17 ^ s16),
        ("fwd f16: (v3..5, z, r22, r21)", vbits[3:] + [b(R17, 9), b(R17, 8), b(R17, 7)], s17 ^ s16),

        # --- Forward f15 (old 3T) ---
        ("fwd f15: (v2..5, z)", vbits[2:] + [b(R16, 9)], s16 ^ s15),
        ("fwd f15: (v3..5, z, r22^r21)", vbits[3:] + [b(R16, 9), b(R16, 8) ^ b(R16, 7)], s16 ^ s15),
        ("fwd f15: (v2..5, z, r22^r21)", vbits[2:] + [b(R16, 9), b(R16, 8) ^ b(R16, 7)], s16 ^ s15),
        ("fwd f15: (v3..5, z, r22, r21)", vbits[3:] + [b(R16, 9), b(R16, 8), b(R16, 7)], s16 ^ s15),

        # --- Forward w23 (old 4T) ---
        ("fwd w23: (v1..5, z)", vbits[1:] + [s14], s15),
        ("fwd w23: (v2..5, z, r22^r21)", vbits[2:] + [s14, b(R15, 8) ^ b(R15, 7)], s15),
        ("fwd w23: (v2..5, z, r22^r21, r21^r20)", vbits[2:] + [s14, b(R15, 8) ^ b(R15, 7), b(R15, 7) ^ b(R15, 6)], s15),
        ("fwd w23: (v1..5, z, r22^r21)", vbits[1:] + [s14, b(R15, 8) ^ b(R15, 7)], s15),
        ("fwd w23: (v2..5, z, r22, r21)", vbits[2:] + [s14, b(R15, 8), b(R15, 7)], s15),

        # --- Reverse w22 (old 6T) ---
        ("rev w22: (v0..5, r22)", vbits + [s13], s14),
        ("rev w22: (v1..5, r22, r21^r20)", vbits[1:] + [s13, b(R14, 7) ^ b(R14, 6)], s14),
        ("rev w22: (v2..5, r22, r21^r20, r20^r19)", vbits[2:] + [s13, b(R14, 7) ^ b(R14, 6), b(R14, 6) ^ b(R14, 5)], s14),
        ("rev w22: (v1..5, r22, r21)", vbits[1:] + [s13, b(R14, 7)], s14),
        ("rev w22: (v2..5, r22, r21)", vbits[2:] + [s13, b(R14, 7)], s14),
        ("rev w22: (v2..5, r22, r21, r20)", vbits[2:] + [s13, b(R14, 7), b(R14, 6)], s14),
        ("rev w22: (v3..5, r22, r21, r20)", vbits[3:] + [s13, b(R14, 7), b(R14, 6)], s14),

        # --- Reverse rot14 (old 5T) ---
        ("rev rot14: (v1..5, r22)", vbits[1:] + [b(R15, 8)], s14 ^ s15),
        ("rev rot14: (v2..5, r22, r21^r20)", vbits[2:] + [b(R15, 8), b(R15, 7) ^ b(R15, 6)], s14 ^ s15),
        ("rev rot14: (v2..5, r22, r21)", vbits[2:] + [b(R15, 8), b(R15, 7)], s14 ^ s15),
        ("rev rot14: (v3..5, r22, r21, r20)", vbits[3:] + [b(R15, 8), b(R15, 7), b(R15, 6)], s14 ^ s15),

        # --- Reverse rot15 (old 4T) ---
        ("rev rot15: (v1..5, r22)", vbits[1:] + [b(R16, 8)], s15 ^ s16),
        ("rev rot15: (v2..5, r22, r21^r20)", vbits[2:] + [b(R16, 8), b(R16, 7) ^ b(R16, 6)], s15 ^ s16),
        ("rev rot15: (v2..5, r22, r21)", vbits[2:] + [b(R16, 8), b(R16, 7)], s15 ^ s16),

        # --- Reverse rot16 (old 4T) ---
        ("rev rot16: (v1..5, r22)", vbits[1:] + [b(R17, 8)], s16 ^ s17),
        ("rev rot16: (v2..5, r22, r21^r20)", vbits[2:] + [b(R17, 8), b(R17, 7) ^ b(R17, 6)], s16 ^ s17),
        ("rev rot16: (v2..5, r22, r21)", vbits[2:] + [b(R17, 8), b(R17, 7)], s16 ^ s17),

        # --- Reverse rot17 (old 4T) ---
        ("rev rot17: (v2..5, r22)", vbits[2:] + [b(R18, 8)], s17),
        ("rev rot17: (v3..5, r22, r21^r20)", vbits[3:] + [b(R18, 8), b(R18, 7) ^ b(R18, 6)], s17),
        ("rev rot17: (v3..5, r22, r21)", vbits[3:] + [b(R18, 8), b(R18, 7)], s17),
        ("rev rot17: (v2..5, r22, r21^r20)", vbits[2:] + [b(R18, 8), b(R18, 7) ^ b(R18, 6)], s17),
        ("rev rot17: (v4..5, r22, r21, r20)", vbits[4:] + [b(R18, 8), b(R18, 7), b(R18, 6)], s17),
        ("rev rot17: (v2..5, r22, r21)", vbits[2:] + [b(R18, 8), b(R18, 7)], s17),
    ]

    for name, ins, y in tests:
        cv = care_bitvecs(ins, y)
        if cv is None:
            print(f"  {name:42s}: CONFLICTS", flush=True)
            continue
        M = cv[0]
        # Quick check max_hidden=2!
        r = search_mc(name, ins, y, max_hidden=2, trials1=1500, trials2=200)
        if r:
            print(f"  {name:42s}: care={M:3d} -> COST={r['cost']} (h={r['hidden']}, rk={r['rk']})", flush=True)
        else:
            print(f"  {name:42s}: care={M:3d} -> >2h", flush=True)


if __name__ == "__main__":
    main()
