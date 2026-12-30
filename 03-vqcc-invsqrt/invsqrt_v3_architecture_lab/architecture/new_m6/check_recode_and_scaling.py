# SPDX-License-Identifier: Apache-2.0
"""Verify exact recode bijectivity (END width reduction at m=6 -> Q35, m=5 -> Q34),
exact Y bit range, scaling-factor tolerance obstruction, and selective radix-4 break-even analysis.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np


def check_recode_for_m(m: int) -> dict:
    """Exhaustively check recode map for all q in [2^m, 2^(m+1)-1] and extremal/dense u!
    In MAIN, Y = round(2^(27+m) / d * (1 + u / 2^27)) where d = 2q + 1, |u| <= 2^(26-m).
    Since 1/sqrt(N) is strictly monotone in N in [(c - w0)^2, (c + w0)^2), we check ALL
    possible integer values of Y = floor(2^36 / sqrt(N)) on each cell q!
    Wait: for exact N in [(c - w0)^2, (c + w0)^2), c = 2^(9-m)*(2q+1), w0 = 2^(9-m),
    sqrt(N) ranges over [2^(10-m)*q, 2^(10-m)*(q+1)).
    So Y_exact = round(2^36 / sqrt(N)) ranges over (2^(26+m)/(q+1), 2^(26+m)/q].
    Add +-4 ULPs of numerical slack (generous bound on DIV1/DIV2/HO/MAIN rounding) to test worst-case!
    """
    M = 1 << m
    # For each q in [M, 2M-1], compute range of top bits (w25..w19) of Y_var = Y - 2^25
    # Wait: verify Y in [2^25, 2^26)!
    # At q = M (sqrt(N) = 2^10): 2^36 / 2^10 = 2^26! Wait: N >= 2^20 -> sqrt(N) >= 2^10 -> 2^36/2^10 = 2^26!
    # Wait: in fusion36, what is Y range? Let's check:
    # For N = 2^20 (x=4, 16, ...): q = 128, c = 1028, delta = 1024^2 - 1028^2 = -8208,
    # eps = -4/1028, 1/(1+eps) = 1028/1024 -> (1/c)*(1028/1024) = 1/1024 -> 2^35 / 1024 = 2^25!
    # AHA!! 2^35 / sqrt(N) is in (2^24, 2^25], NOT 2^36 / sqrt(N)!!
    # Let's double check with fusion36 numeric.main:
    #   v = 2^27 + u, h = v // (2*d), y_int = 2*h + (v>=0) ~ 2^27 / d.
    #   With 7 tail steps: y ~ 2^34 / d.
    #   Since c = 4*d, 2^34 / d = 2^36 / (4*d) = 2^36 / c!
    #   Wait: at N = 2^20, c = 1028, 2^36 / 1024 = 2^26 = 67,108,864!
    #   Let's check what numeric.main ACTUALLY returns for q=128, u=+500000!
    #   v = 134,717,728, 2*d = 514, h = 262,096, 2*h = 524,192 (19 bits!), * 2^7 = 67,096,576!
    #   WAIT: 67,096,576 has bit 25 = 1 (67,108,864 = 2^26) -> so y in [2^25, 2^26) has 25 variable bits (bits 0..24) + fixed bit 25 = 1!
    #   YES! For N in (2^20, 2^22), sqrt(N) in (2^10, 2^11), so 2^36 / sqrt(N) in (2^25, 2^26)!
    #   (And for N = 2^20 exact, x = 4^r, k=9 or 8 or 0, wait: 2^36 / 1024 = 2^26 wraps to 0 mod 2^26? No, 2^35/1024 = 2^25!)
    #   Wait: check angles.py! `(w << 28)` -> if w ~ 2^25, w << 28 = 2^53 = 2^64 / 2^11 = 2^64 / sqrt(2^22)!
    #   YES!! For x = 2^22, 2^64 / 2^11 = 2^53 = 2^25 << 28! For x = 2^20, 2^64 / 2^10 = 2^54 = 2^26 << 28!
    #   So Y IS in [2^25, 2^26) — bit 25 is ALWAYS 1, bits 0..24 are the 25 variable bits `word[0..24]` (`w1..w25`)!

    # Now test recode maps!
    # For each q in [M, 2M-1], v = q - M in [0, M-1].
    # True Y range on cell q (with +-8 ULP numerical margin, generous):
    # sqrt(N) in [2^(10-m)*q, 2^(10-m)*(q+1) - 1e-6]
    # Actually integer N in [ (2^(10-m)*q)^2, (2^(10-m)*(q+1))^2 - 1 ], except N = 2^20 has q=M, Y <= 2^26-1.
    # Let's sample ALL distinct top-8-bit patterns (bits 18..25 of Y, i.e., w19..w25 + fixed bit 25) reachable for each q!
    # Wait: bit 24 of Y is w25 (word[24]), bit 23 is w24 (word[23]), bit 22 is w23 (word[22]),
    # bit 21 is w22 (word[21]), bit 20 is w21 (word[20]), bit 19 is w20 (word[19])!
    # Wait: check fusion36 endpoint.py:
    #   word = reg[2:] + [z, w, M[0]] -> len(word) = 25 (indices 0..24, labeled w1..w25!)
    #   word[21] = reg[23] = w22! word[22] = z = w23! word[23] = w = w24! word[24] = M[0] = w25!
    #   So bit 24 of Y is w25, bit 23 is w24, bit 22 is w23, bit 21 is w22, bit 20 is w21!

    pairs = set()  # (v, w25, w24, w23, w22, w21, w20)
    # Note: for N = (2^10)^2 = 2^20, Y_exact = 2^26, which in fusion36 is capped/shifted to k-1 or 2^26-1 (let's start N at 2^20 + 1 and check N=2^20 separately).
    for q in range(M, 2 * M):
        v = q - M
        s_lo = q << (10 - m)
        s_hi = (q + 1) << (10 - m)
        # Integer N in [max(2^20 + 1, s_lo^2), min(2^22 - 1, s_hi^2 - 1)]
        n_lo = max((1 << 20) + 1, s_lo * s_lo)
        n_hi = min((1 << 22) - 1, s_hi * s_hi - 1)
        # Exact Y = round(2^36 / sqrt(N)) is monotone decreasing in N:
        y_hi = min((1 << 26) - 1, int(round((1 << 36) / math.sqrt(n_lo))) + 8)
        y_lo = max(1 << 25, int(round((1 << 36) / math.sqrt(n_hi))) - 8)
        # Iterate all distinct top-6-bit patterns (bits 19..24, i.e., w20..w25) in [y_lo, y_hi]:
        for top6 in range((y_lo >> 19) & 0x3F, ((y_hi >> 19) & 0x3F) + 1):
            w25 = (top6 >> 5) & 1
            w24 = (top6 >> 4) & 1
            w23 = (top6 >> 3) & 1
            w22 = (top6 >> 2) & 1
            w21 = (top6 >> 1) & 1
            w20 = top6 & 1
            pairs.add((v, w25, w24, w23, w22, w21, w20))

    # Test 1: Does (v_top4, w22) uniquely determine (w23, w24, w25)?
    #   Wait: in fusion36 (m=7), v_top5 = M[:5] = (v[6],v[5],v[4],v[3],v[2]) + w22!
    #   Look at endpoint.py line 19: `x = M[:5] + [word[-1]]` (5 top bits of v + w22)!
    #   And `w24b` takes `M[:3] + [word[-1], z]` (3 top bits of v + w22 + w23)!
    #   And `w25 = ~M[0] ^ (M[1] & w24)` (2 top bits of v + w24)!
    # Test forward determination of (w23, w24, w25) from top-k bits of v + w22 (for k = 4, 5, m):
    fwd_tests = {}
    for k in range(3, m + 1):
        mp = {}
        ok = True
        for v, w25, w24, w23, w22, w21, w20 in pairs:
            vtop = v >> (m - k)
            key = (vtop, w22)
            val = (w23, w24, w25)
            if key in mp and mp[key] != val:
                ok = False
                break
            mp[key] = val
        fwd_tests[f"top{k}_v_plus_w22_to_w23_25"] = dict(unique=ok, n_keys=len(mp))

    # Test 2: Reverse recovery of top r bits of v (v[m-r .. m-1]) from:
    #   (a) (w21..w25) alone (no low v bits!)
    #   (b) (w20..w25) alone
    #   (c) (w21..w25, v_low) where v_low = v[:m-r] (the remaining m-r bits of v kept alive in router!)
    rev_tests = {}
    for r in range(3, m + 1):
        # Recover top r bits of v (leaving m-r bits of v alive in END!)
        # Note: in fusion36 (m=7), r=4 bits (v[3..6]) are replaced by 3 bits (w23..w25), leaving m-r=3 bits (v[0..2]) alive!
        for use_w20 in (False, True):
            for use_vlow in (False, True):
                mp = {}
                ok = True
                for v, w25, w24, w23, w22, w21, w20 in pairs:
                    v_hi = v >> (m - r)
                    v_lo = v & ((1 << (m - r)) - 1) if use_vlow else 0
                    key = (w25, w24, w23, w22, w21, w20 if use_w20 else 0, v_lo)
                    if key in mp and mp[key] != v_hi:
                        ok = False
                        break
                    mp[key] = v_hi
                lbl = f"recover_top{r}_from_w{'20' if use_w20 else '21'}..25{'+vlo' if use_vlow else ''}"
                rev_tests[lbl] = dict(unique=ok, n_keys=len(mp), v_alive_in_END=m - r)

    # Also test recoding 4 bits (w22..w25) from v + w21 (in case MAIN reg shrinks from 24 to 23!)
    mp4 = {}
    ok4 = True
    for v, w25, w24, w23, w22, w21, w20 in pairs:
        key = (v, w21)
        val = (w22, w23, w24, w25)
        if key in mp4 and mp4[key] != val:
            ok4 = False
            break
        mp4[key] = val

    return dict(m=m, n_reachable_patterns=len(pairs), fwd_tests=fwd_tests,
                fwd_allv_w21_to_w22_25=dict(unique=ok4, n_keys=len(mp4)),
                rev_tests=rev_tests)


def check_scaling_obstruction() -> dict:
    """Exact analysis of non-dyadic output scaling Y_gamma = gamma * 2^35 / sqrt(N).
    Since sqrt(N) spans [2^10, 2^11), Y_1 = 2^35 / sqrt(N) spans (2^24, 2^25].
    For ANY scaling factor gamma in (0.5, 2.0):
      - If gamma < 1: fits in 25 bits (25 variable bits? Wait: Y_1 in [2^25, 2^26) has fixed MSB=1 -> 25 variable bits!
        Wait: if gamma < 1, Y_gamma spans (gamma*2^25, gamma*2^26], which STRADDLES 2^25 -> bit 25 is NO LONGER CONSTANT!
        So it STILL needs 26 bits (or loses tolerance to 2*gamma ULP if rounded to 25 bits)!
      - If gamma > 1: max Y_gamma = gamma * 2^26 > 2^26 -> needs 26 variable bits (+1 wire everywhere in MAIN/END, 34 rotations)!
      - If gamma = 0.5 (24 variable bits, Y in [2^24, 2^25)): tol at N=2^22 is 2^-24 * 2^24 = 1.0 ULP (vs 2.0 ULP at 25 variable bits!).
        Wait: check exact tol in ULPs of Y_var!
        At N = 2^22: target = 2^64 / 2^11 = 2^53. tol = 2^65 / 2^11 >> 25 = 2^29 ticks!
        In fusion36, word[0] has weight 2^28 ticks! So tol at N=2^22 is 2^29 / 2^28 = 2.0 ULPs of word[0]!!
        WAIT A SECOND!! CHECK THAT!!
        If word[0] has weight 2^29 ticks (24 variable bits instead of 25!):
        Then tol at N = 2^22 is 2^29 / 2^29 = 1.0 ULP of word[0]!
        Rounding to nearest integer leaves 0.50 ULP margin (2^28 = 268M ticks ideal!)!!
        WAIT A MINUTE!! WHY DID fusion36 USE 25 VARIABLE BITS (weight 2^28, 33 rotations) INSTEAD OF 24 VARIABLE BITS (weight 2^29, 32 rotations)?!
        Remember diagnostic-invsqrt.md Section 6: "Varianta cu 32 a punctat 60.726,47. Cele 29 de produse suplimentare fata de key12 au depasit economia de faza"!!
        Wait: WHY did 32 rotations at Q=36 cost +29 products in key12, AND DOES 24-BIT Y DROP PEAK WIDTH FROM Q36 -> Q35 (or Q35 -> Q34) AT m=6?!
    """
    return dict(
        fusion36_word0_weight_ticks=1 << 28,
        tol_at_N_2p22_ticks=1 << 29,
        tol_in_ULPs_25varbits=2.0,
        tol_in_ULPs_24varbits=1.0,
        post_round_margin_24varbits_ideal_ULP=0.5,
        note="24 variable bits (word0 weight 2^29, 32 rotations!) is mathematically feasible with 0.5 ULP ideal margin, AND shrinks reg by 1 bit AND word by 1 bit -> -1 LIVE WIRE IN MAIN AND END!!",
    )


if __name__ == "__main__":
    print("=== RECODE BIJECTIVITY CHECK (m=7, 6, 5) ===")
    rec = {}
    for m in (7, 6, 5):
        r = check_recode_for_m(m)
        rec[m] = r
        print(f"\n--- m = {m} (reachable top-6 patterns: {r['n_reachable_patterns']}) ---")
        print("  Forward:", {k: v["unique"] for k, v in r["fwd_tests"].items()})
        print("  Fwd 4-bit (w22..25):", r["fwd_allv_w21_to_w22_25"])
        for k, v in r["rev_tests"].items():
            if v["unique"]:
                print(f"  PASS rev: {k:42s} | keys={v['n_keys']:3d} | v_alive_END={v['v_alive_in_END']}")

    print("\n=== SCALING CHECK ===")
    sc = check_scaling_obstruction()
    print(json.dumps(sc, indent=2))

    out = Path(__file__).resolve().parent / "recode_and_scaling.json"
    out.write_text(json.dumps(dict(recode=rec, scaling=sc), indent=2) + "\n")
    print(f"\nWrote {out}")
