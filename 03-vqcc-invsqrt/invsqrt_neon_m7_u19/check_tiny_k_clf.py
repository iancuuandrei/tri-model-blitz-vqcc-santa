"""check_tiny_k_clf.py — Find ULTRA-TINY (<= 5-10 Tof!) exact 255-row classifiers for f8, f9, c8 at DIV2, HO, END!
Tests:
  1. Direct GF(2) affine fit + 1-AND / 2-AND / low-depth decision trees over ALL available wires (not just 10-wire subsets!),
  2. Including exact Hamming-weight / parity / XOR-split search!
"""
from __future__ import annotations

import sys, time
import numpy as np
from compare_q35_champions import norm_root_m
from synth_bool import BoolNet, BoolNode, solve_gf2_affine
from verify_ho_undo_3m import eval_2zone_ho_h4_local

sys.path.insert(0, "D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
import imodel


def check_parity_and_shallow(X: np.ndarray, y: np.ndarray, name: str):
    """Find minimum-AND shallow tree using ALL columns of X (allowing GF(2) affine leaves on ALL columns!)."""
    N, M = X.shape
    aff = solve_gf2_affine(X, y)
    if aff is not None:
        print(f"  {name:12s}: 0 ANDs!! (affine on {len(aff[1])} wires!)")
        return

    # 1-AND check: split on each col i -> if BOTH m0 and m1 are affine, f = a0 ^ (x_i & (a0 ^ a1)) = ONLY 1 AND!!
    for i in range(M):
        m0 = (X[:, i] == 0); m1 = ~m0
        if solve_gf2_affine(X[m0], y[m0]) is not None and solve_gf2_affine(X[m1], y[m1]) is not None:
            print(f"  {name:12s}: 1 AND!! (split on col {i})")
            return

    # 2-AND check: split on pair (i, j) or recursive 1-variable split with full-X affine base case!
    def best_split_depth(mask: np.ndarray, depth: int, max_depth: int):
        sub_X = X[mask]; sub_y = y[mask]
        if len(sub_y) == 0:
            return 0, []
        if solve_gf2_affine(sub_X, sub_y) is not None:
            return 0, []
        if depth == max_depth:
            return 999, []
        # Try splitting on single col i, checking if at least one branch is affine!
        best_cost = 999; best_i = -1; best_info = None
        for i in range(M):
            m0 = mask & (X[:, i] == 0)
            m1 = mask & (X[:, i] == 1)
            if not np.any(m0) or not np.any(m1):
                continue
            a0 = solve_gf2_affine(X[m0], y[m0])
            a1 = solve_gf2_affine(X[m1], y[m1])
            if a0 is not None and a1 is not None:
                return 1, [("split", i, "both_aff")]
            if a0 is not None:
                c1, inf1 = best_split_depth(m1, depth + 1, max_depth)
                if 1 + c1 < best_cost:
                    best_cost = 1 + c1; best_i = i; best_info = [("split_aff0", i, inf1)]
                    if best_cost <= 2:
                        return best_cost, best_info
            elif a1 is not None:
                c0, inf0 = best_split_depth(m0, depth + 1, max_depth)
                if 1 + c0 < best_cost:
                    best_cost = 1 + c0; best_i = i; best_info = [("split_aff1", i, inf0)]
                    if best_cost <= 2:
                        return best_cost, best_info
        if best_cost < 999:
            return best_cost, best_info
        # Fallback: pick col minimizing min(sum(m0), sum(m1)) or most balanced split -> recurse depth 2!
        if depth + 1 < max_depth:
            # Try top-8 cols by balance
            scores = sorted(range(M), key=lambda i: abs(int(np.sum(mask & (X[:, i] == 0))) - int(np.sum(mask)) // 2))
            for i in scores[:12]:
                m0 = mask & (X[:, i] == 0); m1 = mask & (X[:, i] == 1)
                if not np.any(m0) or not np.any(m1): continue
                c0, inf0 = best_split_depth(m0, depth + 1, max_depth)
                if c0 >= 999: continue
                c1, inf1 = best_split_depth(m1, depth + 1, max_depth)
                if 1 + c0 + c1 < best_cost:
                    best_cost = 1 + c0 + c1; best_info = [("split_both", i, inf0, inf1)]
        return best_cost, best_info

    for md in (2, 3, 4):
        c, inf = best_split_depth(np.ones(N, dtype=bool), 0, md)
        if c < 999:
            print(f"  {name:12s}: {c} ANDs (depth <= {md})!! info={inf}")
            return
    print(f"  {name:12s}: > depth 4")


def main():
    xs = np.arange(1, 256, dtype=np.int64)
    k, n, Q, d, delta = norm_root_m(xs, m=7)
    v7 = Q - 128
    f8 = ((k == 8) | (k == 9)).astype(np.uint8)
    f9 = ((k == 9) | (k == 10)).astype(np.uint8)
    c8 = (k >= 8).astype(np.uint8)
    k10 = (k == 10).astype(np.uint8)
    k9 = (k == 9).astype(np.uint8)

    s1, _ = imodel.div1(Q, delta, rows=17)
    D2 = (1 - s1[1]) << 17
    for j in range(2, 18): D2 = D2 + (s1[j] << (18 - j))
    D2_f = imodel._wrap(D2 + (s1[18] ^ f8.astype(np.int64)), 18)
    z2, _ = imodel.div2(Q, D2_f, rows=18)
    _, P19 = imodel.quotient(z2)
    raw_N, _, _, _, _ = eval_2zone_ho_h4_local(P19, off=0, za_shift=2)
    N20_f = imodel._wrap(raw_N ^ f9.astype(np.int64), 20)
    y_m, V_rem = imodel.main_div(Q, N20_f, tail=7, top=18)

    X_d2 = np.column_stack([(v7 >> i) & 1 for i in range(7)] + [f9] + [(D2_f >> i) & 1 for i in range(18)]).astype(np.uint8)
    X_ho = np.column_stack([(v7 >> i) & 1 for i in range(7)] + [(N20_f >> i) & 1 for i in range(20)]).astype(np.uint8)
    X_end = np.column_stack([(v7 >> i) & 1 for i in range(5)] + [y_m[j] for j in range(3, 28)] + [(V_rem >> 0) & 1, (V_rem >> 1) & 1]).astype(np.uint8)
    X_end_full = np.column_stack([(v7 >> i) & 1 for i in range(7)] + [y_m[j] for j in range(6, 28)] + [(V_rem >> 0) & 1, (V_rem >> 1) & 1]).astype(np.uint8)

    print("=== Testing FULL-WIRE AFFINE + SHALLOW SPLIT (all 255 rows x=1..255!) ===")
    check_parity_and_shallow(X_d2, f8, "f8_div2")
    check_parity_and_shallow(X_d2, c8, "c8_div2")
    check_parity_and_shallow(X_ho, f9, "f9_ho")
    check_parity_and_shallow(X_ho, k9, "k9_ho")
    check_parity_and_shallow(X_end, f8, "f8_end")
    check_parity_and_shallow(X_end, f9, "f9_end")
    check_parity_and_shallow(X_end, c8, "c8_end")
    check_parity_and_shallow(X_end, k10, "k10_end")
    check_parity_and_shallow(X_end_full, f8, "f8_pre_y35")
    check_parity_and_shallow(X_end_full, f9, "f9_pre_y35")

    # ALSO test splitting on ONLY the 63 rows k>=8 for f9 given c8==1!!
    m63 = (k >= 8)
    print("\n=== Given c8 == 1 (ONLY 63 rows x=1..63!): ===")
    check_parity_and_shallow(X_end[m63], f9[m63], "f9|c8")
    check_parity_and_shallow(X_end[m63], f8[m63], "f8|c8")
    check_parity_and_shallow(X_end[m63], k10[m63], "k10|c8")
    check_parity_and_shallow(X_end[m63], k9[m63], "k9|c8")
    check_parity_and_shallow(X_ho[m63], f9[m63], "f9_ho|c8")
    check_parity_and_shallow(X_d2[m63], f8[m63], "f8_d2|c8")

    # ALSO test splitting on 1..15 (k>=9, 15 rows!) given f9==1!
    m15 = (k >= 9)
    print("\n=== Given f9 == 1 (ONLY 15 rows x=1..15!): ===")
    check_parity_and_shallow(X_end[m15], f8[m15], "f8|f9")


if __name__ == "__main__":
    main()
