# SPDX-License-Identifier: Apache-2.0
"""Measure EXACT Tape(36) gate cost of LIFT populate(high) for:
  - Case A (c0-only, w=8, ZERO RECOVER!): C[1..3] from (fold(T, 6), L_out[6], c0) [8 bits -> 3 bits]
    using arithmetic quadratic A6^2 vs xag!
  - Case B (c0+c1, w=9, WITH RECOVER):   C[2..3] from (fold(T, 4), c0, c1) [6 bits -> 2 bits]
    + RECOVER C[1] from (fold(T_new, 5), L_out[6], c0) [7 bits -> 1 bit]!
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
for _p in (HERE, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core import Tape, ONE, NW, K
import screen_direct8_v2 as sd8v2


def check_lift_tables():
    curves = sd8v2.build_curves_v2()
    h_p = curves["t_2121_c4cap"]
    L = 7; B = 12; half = 2048
    P = np.arange(-262144, 262144, dtype=np.int64)
    T_old = P >> L; L_in = P & 127
    h = h_p[T_old + half]
    H = P + h
    reach = (H >= -262144) & (H < 262144)
    S = L_in[reach] + h[reach]
    C = S >> L; L_out = S & 127
    T_o = T_old[reach]; T_n = T_o + C
    mag_o = np.where(T_o < 0, ~T_o, T_o)
    mag_n = np.where(T_n < 0, ~T_n, T_n)
    c0 = C & 1; c1 = (C >> 1) & 1; c2 = (C >> 2) & 1; c3 = (C >> 3) & 1
    l6 = (L_out >> 6) & 1

    print("\n=== CASE A (c0-only, ZERO RECOVER!): C[1], C[2], C[3] from (fold(T, k), L_out[6], c0) ===", flush=True)
    # Check MINIMAL k separately for EACH output bit C[3], C[2], C[1] (on BOTH T_old and T_new agreeing!)
    for bit_name, target in [("C[3]", c3), ("C[2]", c2), ("C[1]", c1)]:
        for lb in (0, 1):
            found = False
            for kf in range(2, 8):
                fo = mag_o >> (11 - kf)
                fn = mag_n >> (11 - kf)
                lh = l6 if lb else np.zeros_like(l6)
                for use_c0 in (0, 1):
                    nb = kf + lb + use_c0
                    ko = (((fo << lb) | lh) << use_c0) | (c0 if use_c0 else 0)
                    kn = (((fn << lb) | lh) << use_c0) | (c0 if use_c0 else 0)
                    ns = 1 << nb
                    mn0 = np.full(ns, 9, np.int64); mx0 = np.full(ns, -9, np.int64)
                    mn1 = np.full(ns, 9, np.int64); mx1 = np.full(ns, -9, np.int64)
                    np.minimum.at(mn0, ko, target); np.maximum.at(mx0, ko, target)
                    np.minimum.at(mn1, kn, target); np.maximum.at(mx1, kn, target)
                    if not np.any(mx0 > mn0) and not np.any(mx1 > mn1):
                        both = (mn0 < 9) & (mn1 < 9)
                        if not np.any(mn0[both] != mn1[both]):
                            # Count defined states and print truth table structure!
                            comb = np.where(mn0 < 9, mn0, mn1)
                            n_def = int(np.sum(comb < 9))
                            n_one = int(np.sum(comb == 1))
                            print(f"  {bit_name}: EXACT at (kf={kf}, l6={lb}, c0={use_c0}) -> {nb} inputs ({n_def}/{ns} defined, {n_one} ones)!", flush=True)
                            found = True
                            break
                if found:
                    break
            if found:
                break

    # Also check ARITHMETIC formula for C[1..3] from A6 = fold(T, 6), l6, c0!
    # Recall: h_P(T) ~ 1536 * ((A6+0.5)/64)^2 = (3/8) * (A6+0.5)^2!
    # So C ~ (h_P - L_out + 127) / 128 ~ (3/1024)*(A6+0.5)^2 - 0.5*l6 + 0.75!
    # Check exact residue `C - round_to_parity(M(A6), l6, c0)`!
    A6_o = mag_o >> 5; A6_n = mag_n >> 5
    # Look at exact C range per A6 in 0..63!
    print("\n  Check A6 -> (min C, max C) on T_old U T_new:", flush=True)
    max_span = 0
    for a in range(64):
        m = (A6_o == a) | (A6_n == a)
        if m.any():
            sp = int(C[m].max() - C[m].min())
            if sp > max_span: max_span = sp
    print(f"  Max C span per A6 bin (over T_old U T_new) = {max_span} (<= 2 -> ONLY 1-bit comparison!!)", flush=True)
    # Check with A6 AND l6!
    max_span_l6 = 0
    for a in range(64):
        for lv in (0, 1):
            m = ((A6_o == a) | (A6_n == a)) & (l6 == lv)
            if m.any():
                sp = int(C[m].max() - C[m].min())
                if sp > max_span_l6: max_span_l6 = sp
    print(f"  Max C span per (A6, l6) bin = {max_span_l6} (<= 1 -> C>>1 determined purely by parity c0!!)", flush=True)
    # Wait: if max_span_l6 == 1, then for EVERY (A6, l6), C takes AT MOST TWO CONSECUTIVE VALUES {m, m+1}!
    # Therefore C = m + (c0 ^ (m & 1)) -> C[1..3] = (m + (c0 ^ (m & 1))) >> 1!
    # Check if m(A6, l6) = floor(3/1024 * A6^2 ...) or a tiny 6-bit monotone function!
    m_lo = np.full((64, 2), 99, np.int64)
    m_hi = np.full((64, 2), -99, np.int64)
    for a in range(64):
        for lv in (0, 1):
            m = ((A6_o == a) | (A6_n == a)) & (l6 == lv)
            if m.any():
                m_lo[a, lv] = int(C[m].min())
                m_hi[a, lv] = int(C[m].max())
    # Count how many (a, lv) have m_hi - m_lo >= 2:
    bad2 = int(np.sum((m_hi - m_lo) >= 2))
    print(f"  (A6, l6) bins with span >= 2: {bad2}/128", flush=True)
    # Print transitions of m_lo[:, 0] and m_lo[:, 1]!
    for lv in (0, 1):
        trans = [(a, int(m_lo[a, lv]), int(m_hi[a, lv])) for a in range(64) if a == 0 or m_lo[a, lv] != m_lo[a-1, lv] or m_hi[a, lv] != m_hi[a-1, lv]]
        print(f"  l6={lv} transitions (A6, C_min, C_max): {trans}", flush=True)

    print("\n=== CASE B (c0+c1, w=9, WITH RECOVER): C[2], C[3] from (fold(T, 4), c0, c1) ===", flush=True)
    for bit_name, target in [("C[3]", c3), ("C[2]", c2)]:
        for kf in range(2, 7):
            fo = mag_o >> (11 - kf); fn = mag_n >> (11 - kf)
            ko = (fo << 2) | (c1 << 1) | c0
            kn = (fn << 2) | (c1 << 1) | c0
            ns = 1 << (kf + 2)
            mn0 = np.full(ns, 9, np.int64); mx0 = np.full(ns, -9, np.int64)
            mn1 = np.full(ns, 9, np.int64); mx1 = np.full(ns, -9, np.int64)
            np.minimum.at(mn0, ko, target); np.maximum.at(mx0, ko, target)
            np.minimum.at(mn1, kn, target); np.maximum.at(mx1, kn, target)
            if not np.any(mx0 > mn0) and not np.any(mx1 > mn1):
                both = (mn0 < 9) & (mn1 < 9)
                if not np.any(mn0[both] != mn1[both]):
                    print(f"  {bit_name}: EXACT at (kf={kf}, c0, c1) -> {kf+2} inputs!", flush=True)
                    break


if __name__ == "__main__":
    check_lift_tables()
