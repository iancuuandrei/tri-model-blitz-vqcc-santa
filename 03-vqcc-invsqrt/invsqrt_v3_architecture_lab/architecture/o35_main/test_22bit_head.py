# SPDX-License-Identifier: Apache-2.0
"""Test 22-bit and 21-bit HEAD reverse (retiring r[22] and/or r[21] early via HMR)
and check exact care sets & MC of rot14, rot15, rot16, rot17 without r[22] (and without r[21])!
Also check exact carry/phase propagation of HMR(r[22]) and HMR(r[21]) through t=14,15,16,17 and rev(init)!"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fast_synth import load_cache, care_bitvecs, search_mc


def main():
    v, u13s = load_cache()
    Xs = u13s >> 1
    d = 129 + 2 * v
    vbits = [(v >> i) & 1 for i in range(6)]

    # Exact Design A remainders (in units of 2^14):
    # Wire r[14+k] holds bit k of R_t (so r[20] is bit 6, r[21] is bit 7, r[22] is bit 8, z is bit 9)!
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

    # NOTE: In HEAD reverse, at step t (right after game_add(r[t:])), what do r[15..21] hold?!
    # Wait: BEFORE rot_t runs:
    #   At t=14: before rot14, r[14..21] is in frame w22 = ~s14, so r[k] = R15[k] ^ (~s14)!
    #     Wait: at t=14 reverse, after game_add(r[14:]), r[14..21] holds R15[14..21] ^ (~s14) (or ^ s14)!
    #     Let's check BOTH unframed R_t[21] AND framed R_t[21] ^ (~s_{t-1})!
    #   Specifically:
    #     - right after game_add(14): frame of r[14..21] is s14 (from w22 = ~s14), target flip is s14 ^ s15!
    #     - right after game_add(15): frame of r[14..21] is s15, target flip is s15 ^ s16!
    #     - right after game_add(16): frame of r[14..21] is s16, target flip is s16 ^ s17!
    #     - right after game_add(17): frame of r[14..21] is s17, target flip is s17!
    print("=== 1. Check rot14..17 using FRAMED r[21] (NO r[22]!) and FRAMED r[20] (NO r[21], r[22]!) ===", flush=True)
    specs = [
        ("rot17 (old 4T)", R18, s17, s17, 2),
        ("rot16 (old 4T)", R17, s16, s16 ^ s17, 1),
        ("rot15 (old 4T)", R16, s15, s15 ^ s16, 1),
        ("rot14 (old 5T)", R15, s14, s14 ^ s15, 1),
    ]
    for name, R, frame_bit, target, vlo_old in specs:
        r22_raw = (R >> 8) & 1
        r21_raw = (R >> 7) & 1
        r20_raw = (R >> 6) & 1
        r21_fr = r21_raw ^ (1 - frame_bit)  # actual wire r[21] value before rot_t!
        r20_fr = r20_raw ^ (1 - frame_bit)  # actual wire r[20] value before rot_t!
        r19_fr = ((R >> 5) & 1) ^ (1 - frame_bit)
        print(f"\n--- {name} ---")
        for desc, extra_bits in [
            ("v[vlo..5] + r22_raw (baseline)", [r22_raw]),
            ("v[vlo..5] + r21_fr", [r21_fr]),
            ("v[0..5]   + r21_fr", [r21_fr]),
            ("v[vlo..5] + r21_fr + r20_fr", [r21_fr, r20_fr]),
            ("v[0..5]   + r21_fr + r20_fr", [r21_fr, r20_fr]),
            ("v[0..5]   + r20_fr", [r20_fr]),
            ("v[0..5]   + r20_fr + r19_fr", [r20_fr, r19_fr]),
            ("v[0..5]   + r21_raw (unframed)", [r21_raw]),
        ]:
            vlo = 0 if desc.startswith("v[0") else vlo_old
            ins = vbits[vlo:] + extra_bits
            cv = care_bitvecs(ins, target)
            if cv is None:
                print(f"  {desc:32s}: CONFLICTS")
            else:
                # Try dropping even more low v bits!
                min_vlo = vlo
                for vl in range(vlo + 1, 6):
                    if care_bitvecs(vbits[vl:] + extra_bits, target) is not None:
                        min_vlo = vl
                    else:
                        break
                ins2 = vbits[min_vlo:] + extra_bits
                M = care_bitvecs(ins2, target)[0]
                res = search_mc(desc, ins2, target, max_hidden=3 if len(ins2) <= 7 else 2, trials1=1000, trials2=250, trials3=80)
                print(f"  {desc:32s}: 0 CONFLICTS! (v[{min_vlo}..5], {len(ins2)}b, M={M:3d}) -> mc={res['cost'] if res else '>h'} "
                      f"(h={res['hidden'] if res else '-'}, rk={res['rk'] if res else '-'})", flush=True)

    print("\n=== 2. Check ACTUAL r[22] and r[21] values in short_end.py HEAD reverse ===", flush=True)
    # Verify whether r[21] is also clean-0 at HEAD entry and check bit widths of R18..R14!
    for name, R in [("R18", R18), ("R17", R17), ("R16", R16), ("R15", R15), ("R14", R14)]:
        print(f"  {name}>>14 range: [{R.min():5d}, {R.max():5d}]")

if __name__ == "__main__":
    main()
