# SPDX-License-Identifier: Apache-2.0
"""Compare exact FIVE column profiles (L=6 vs L=7) and check if L=7 with C<=31 (hi in 0..7, 3 bits!)
or hi3 in 0..3 (2 bits!) passes 3,133,452 inputs, and measure exact compressor/adder row counts!"""
import os, sys, json
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

ARCH = Path(__file__).resolve().parent.parent
C58 = ARCH / "council58"
CURVE = ARCH / "o35_curve"
sys.path[:0] = [str(C58), str(C58 / "engine"), str(ARCH / "neon58_short"), str(CURVE)]

from screen_v2 import z_bits, folded_square_trunc


def col_profile(L, B, D, keep_half, max_i):
    so = 27 - 2 * L
    top_exp = 2 * B + 2 - so
    cols = {}
    halfs = 0
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            if i > max_i:
                continue
            sh = top_exp - i - j
            # Wait: folded_square_trunc uses D as sum_{i+j <= D} (Z_i ^ Z_j) << (D - i - j),
            # then H = (sq + c3 + ub) >> 1. Let's match folded_square_trunc exactly!
            if i + j <= D:
                cols[D - i - j] = cols.get(D - i - j, 0) + 1
            elif keep_half and i + j == D + 1:
                halfs += 1
    return cols, halfs


def inspect_screen_v2():
    import inspect
    print(inspect.getsource(folded_square_trunc))


def main():
    inspect_screen_v2()
    curves = json.loads((CURVE / "verified_3133452_curves.json").read_text())
    for name in ("T1_j61_L6_D16h_4q2and", "T1_j61_L7_D16h_4q2and"):
        rec = [r for r in curves if r["name"] == name][0]
        m = rec["meta"]
        print(f"\n=== {name}: meta={m} ===")
        L, B, D = m["L"], m["B"], m["D"]
        so = 27 - 2 * L
        # In folded_square_trunc: let's see what weights each pair (i,j) gets in H = (sq + c3 + ub) >> 1!
        # In U units, pair (i,j) has exponent (2*B + 2 - i - j - so)? Check exact!
        cols = {}
        for i in range(1, B + 1):
            for j in range(i + 1, B + 1):
                if i > m["max_i"]:
                    continue
                if i + j <= D:
                    sh = D - i - j  # in U/2? Let's print exact weight in H = sq>>1!
                    cols[sh] = cols.get(sh, 0) + 1
                elif m["keep_half"] and i + j == D + 1:
                    cols[-1] = cols.get(-1, 0) + 1
        print(f"  D={D}, so={so}, pair counts by (D - i - j): {dict(sorted(cols.items()))}")
        # In H = f_even >> 1, check max height of columns 0..(L+1) (for L+2 bits) and 0..(L+2) (for L+3 bits)!
        # Note: in council58 L=6: D=16, so=15 -> weight of pair (i,j) in sq (U-units) is 2^(15 - i - j),
        # so in H (P-units = U/2), weight is 2^(14 - i - j)!
        # Let's check for L=7: B=13, so=13 -> 2*B - i - j - so = 13 - i - j! Wait: let's check folded_square_trunc source!


if __name__ == "__main__":
    main()
