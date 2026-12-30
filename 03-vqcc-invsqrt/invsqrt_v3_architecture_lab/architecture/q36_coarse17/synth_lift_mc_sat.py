# SPDX-License-Identifier: Apache-2.0
"""Exact PySAT (cadical195) multiplicative complexity (min-AND) audit for:
  1. L = 6 LIFT: C[4], C[3], C[2] from (A5, c1, c0) [7b] AND C[1] from (A7, c0, l5, l4) [10b]!
  2. L = 7 LIFT: C[3], C[2] from (A4, c1, c0) [6b] AND C[1] from (A6, c0, l6) [8b]!
  3. S_1024_W8 FIVE post_val: c5_q4 [5b -> 6b] & tail [7b -> 4b]!
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
O35_MAIN = ARCH / "o35_main"
for _p in (O35_MAIN, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mc_sat
from synth_lift_l6_arith import make_hp_s1024_jt6


def find_min_and(name, X, y, max_k=8, timeout=8.0):
    print(f"  [{name}] M={len(y)} care rows, n={X.shape[1]} inputs...", end=" ", flush=True)
    for k in range(1, max_k + 1):
        sol, sat, dt = mc_sat.solve_xor_and(X, y, n_internal=k - 1, n_output_ands=1, timeout_sec=timeout)
        if sol is not None:
            print(f"EXACT k={k} ANDs in {dt:.2f}s!", flush=True)
            return k, sol
        elif sat is None:
            print(f"(k={k} TO {dt:.1f}s)", end=" ", flush=True)
        else:
            print(f"(k={k} UNSAT {dt:.2f}s)", end=" ", flush=True)
    print(f"> {max_k} ANDs", flush=True)
    return None, None


def main():
    hp6 = make_hp_s1024_jt6()
    L = 6; half = 4096
    P = np.arange(-262144, 262144, dtype=np.int64)
    To = P >> L; Lin = P & 63; h = hp6[To + half]; H = P + h
    r6 = (H >= -262144) & (H < 262144) & ((H ^ P) >= 0)
    S = Lin[r6] + h[r6]; C = S >> L; Lo = S & 63
    To = To[r6]; Tn = To + C
    mo = np.where(To < 0, ~To, To); mn = np.where(Tn < 0, ~Tn, Tn)
    c0 = C & 1; c1 = (C >> 1) & 1; l5 = (Lo >> 5) & 1; l4 = (Lo >> 4) & 1

    print("=== 1. L = 6 LIFT C[4], C[3], C[2] FROM (A5, c1, c0) [7b] ===", flush=True)
    mo_both = np.concatenate([mo, mn])
    c0_b = np.concatenate([c0, c0]); c1_b = np.concatenate([c1, c1])
    C_b = np.concatenate([C, C])
    ins_a5 = [(mo_both >> (7 + i)) & 1 for i in range(5)] + [c1_b, c0_b]
    for bit in (4, 3, 2):
        X, y = mc_sat.extract_care_table(ins_a5, (C_b >> bit) & 1)
        find_min_and(f"L6_C[{bit}]_(A5,c1,c0)", X, y, max_k=6, timeout=6.0)

    print("\n=== 2. L = 6 LIFT C[1] FROM (A7, c0, l5, l4) [10b] ===", flush=True)
    l5_b = np.concatenate([l5, l5]); l4_b = np.concatenate([l4, l4])
    ins_a7 = [(mo_both >> (5 + i)) & 1 for i in range(7)] + [c0_b, l5_b, l4_b]
    X1, y1 = mc_sat.extract_care_table(ins_a7, c1_b)
    find_min_and("L6_C[1]_(A7,c0,l5,l4)", X1, y1, max_k=8, timeout=8.0)

    # Also test L = 7 LIFT!
    print("\n=== 3. L = 7 LIFT C[3], C[2] FROM (A4, c1, c0) [6b] & C[1] FROM (A6, c0, l6) [8b] ===", flush=True)
    L7 = 7; h7 = 2048
    t7 = np.arange(-h7, h7, dtype=np.int64)
    p7 = (t7.astype(float) + 0.5) / float(1 << 18)
    hp7 = np.minimum(np.rint((2.0**26) * (0.375 * p7**2 + 0.3125 * p7**3)).astype(np.int64), 1528)
    To7 = P >> L7; Lin7 = P & 127; hv7 = hp7[To7 + h7]; H7 = P + hv7
    r7 = (H7 >= -262144) & (H7 < 262144) & ((H7 ^ P) >= 0)
    S7 = Lin7[r7] + hv7[r7]; C7 = S7 >> L7; Lo7 = S7 & 127
    To7 = To7[r7]; Tn7 = To7 + C7
    m7o = np.where(To7 < 0, ~To7, To7); m7n = np.where(Tn7 < 0, ~Tn7, Tn7)
    m7b = np.concatenate([m7o, m7n])
    c07 = np.concatenate([C7 & 1, C7 & 1]); c17 = np.concatenate([(C7 >> 1) & 1, (C7 >> 1) & 1])
    l67 = np.concatenate([(Lo7 >> 6) & 1, (Lo7 >> 6) & 1]); C7b = np.concatenate([C7, C7])
    ins_a4 = [(m7b >> (7 + i)) & 1 for i in range(4)] + [c17, c07]
    for bit in (3, 2):
        X, y = mc_sat.extract_care_table(ins_a4, (C7b >> bit) & 1)
        find_min_and(f"L7_C[{bit}]_(A4,c1,c0)", X, y, max_k=5, timeout=6.0)
    ins_a6 = [(m7b >> (5 + i)) & 1 for i in range(6)] + [c07, l67]
    X71, y71 = mc_sat.extract_care_table(ins_a6, c17)
    find_min_and("L7_C[1]_(A6,c0,l6)", X71, y71, max_k=8, timeout=8.0)


if __name__ == "__main__":
    main()
