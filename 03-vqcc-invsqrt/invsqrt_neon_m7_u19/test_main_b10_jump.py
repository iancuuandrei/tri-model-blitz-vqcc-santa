"""test_main_b10_jump.py — Verify our B_10(v7) MAIN-Start Annihilation Theorem across ALL 3,133,452 inputs!
Replaces rows t=18, 17, 16, 15 + nets y3_pre16, y3_xor_y4_pre15, y4_xor_y5_pre14 with:
  1. FIELD[14..23] += B_10(v7)   [where B_10(v7) = (2^13 - M_0(v7)*d) mod 2^10, M_0 even!]
  2. Standard row t=14!
Checks:
  (a) |V_pre| < 2^23 on ALL 3,133,452 inputs (0 overflow, FIELD[23] == EXACT y[5]!)
  (b) Exact bit-by-bit AND-count of B_10(v7) (and checks if jumping straight to V_14 is even cheaper!)
"""
from __future__ import annotations

import sys
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
import imodel
from compare_q35_champions import MAX_X, norm_root_m
from verify_ho_c18_h4_3m import eval_2zone_ho_h4
from synth_bool import _synth_shannon_esop


def main():
    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, Q, d, delta = norm_root_m(xs, m=7)
    v7 = Q - 128
    f8 = ((k == 8) | (k == 9)).astype(np.int64)
    f9 = ((k == 9) | (k == 10)).astype(np.int64)
    s1, _ = imodel.div1(Q, delta, rows=17)
    D_div2 = (1 - s1[1]) << 17
    for j in range(2, 18):
        D_div2 = D_div2 + (s1[j] << (18 - j))
    D_div2 = imodel._wrap(D_div2 + (s1[18] ^ f8), 18)
    z2, _ = imodel.div2(Q, D_div2, rows=18)
    _, P19 = imodel.quotient(z2)
    raw_N, *_ = eval_2zone_ho_h4(P19, off=0, za_shift=2)
    N20 = imodel._wrap(raw_N ^ f9, 20)
    y_exp, _ = imodel.main_div(Q, N20, tail=7, top=18)

    # Compute exact V_pre right before row t=14!
    V = (1 << 27) + N20.astype(np.int64)
    for t in (18, 17, 16, 15):
        st = (V < 0).astype(np.int64)
        V = V - (1 - 2 * st) * (d << t)
    # Check M_0 = (2^27 + N20 - V) / (d * 2^14) for every v7!
    M_true = ((1 << 27) + N20 - V) // (d << 14)
    print(f"V_pre range: [{V.min():,d}, {V.max():,d}] (2^23 = {1<<23:,d})")
    ovf = int(np.count_nonzero((V < -(1 << 23)) | (V >= (1 << 23))))
    print(f"V_pre outside [-2^23, 2^23): {ovf} / {len(xs):,d}")
    s_pre = ((V >> 23) & 1).astype(np.int64)
    print(f"FIELD[23] == y[5] mismatches: {int(np.count_nonzero(s_pre != y_exp[5]))}")

    # Check how many distinct M_true occur for each v7!
    ambig_M = []
    M0_tab = np.zeros(128, dtype=np.int64)
    for v in range(128):
        vals = np.unique(M_true[v7 == v])
        M0_tab[v] = vals[0]
        if len(vals) > 1:
            ambig_M.append((v, vals.tolist()))
    print(f"v7 values with >1 M_true before t=14: {ambig_M}")

    # Wait: even at ambig_M (v=18, 42, 76), what is M_true? It's STILL the exact same M_0?
    # Let's check! Before t=14: M_true = 24 - 4*(2*y3-1) - 2*(2*y4-1) = 30 - 8*y3 - 4*y4!
    # At v=42: (y3, y4) in [(0, 1), (1, 0)] -> 8*0+4*1 = 4 vs 8*1+4*0 = 8 -> Delta = 4!!
    # At v=18, 76: y4 flips -> Delta = 4!!
    # AHA! At v=18, 42, 76, M_true before t=14 takes 2 values differing by 4 (i.e. 4*d*2^14 = d*2^16)!
    # NOW CHECK AFTER t=14 (V_14)!
    s14 = (V < 0).astype(np.int64)
    V14 = V - (1 - 2 * s14) * (d << 14)
    M14 = ((1 << 27) + N20 - V14) // (d << 14)
    ambig_M14 = []
    for v in range(128):
        vals = np.unique(M14[v7 == v])
        if len(vals) > 1:
            ambig_M14.append((v, vals.tolist()))
    print(f"v7 values with >1 M14 AFTER t=14: {ambig_M14}")
    print(f"V14 range: [{V14.min():,d}, {V14.max():,d}] (2^23 = {1<<23:,d})")

    # WAIT A SECOND!! At EVERY v7 in 0..127, check M_even = 2 * round(2^12 / d)!
    # Notice: V_jump = (2^27 + N20) - M_even * d * 2^14!
    # Let's check if V_jump - (1 - 2*(V_jump<0))*d*2^14 == V14!!
    d_tab = 257 + 2 * np.arange(128, dtype=np.int64)
    M_even_tab = 2 * np.floor((1 << 12) / d_tab.astype(np.float64) + 0.5).astype(np.int64)
    V_jump = (1 << 27) + N20 - (M_even_tab[v7] * d << 14)
    ovf_j = int(np.count_nonzero((V_jump < -(1 << 23)) | (V_jump >= (1 << 23))))
    y5_j = (V_jump < 0).astype(np.int64)
    V14_j = V_jump - (1 - 2 * y5_j) * (d << 14)
    bad_V14 = int(np.count_nonzero(V14_j != V14))
    bad_y5 = int(np.count_nonzero(y5_j != y_exp[5]))
    print(f"\n=== M_even JUMP TEST (pure function of v7 -> V_jump -> 1 row t=14 -> V14!) ===")
    print(f"  V_jump range: [{V_jump.min():,d}, {V_jump.max():,d}], ovf(2^23)={ovf_j}")
    print(f"  V14_j == V14 mismatches: {bad_V14} / {len(xs):,d}!!")
    print(f"  y5_j  == y[5] mismatches: {bad_y5} / {len(xs):,d}!!")

    # Check if V14_j == V14 even when we just pick M_even_tab[v] = (vals[0] + vals[1])//2 at ambig_M14!
    M_even2 = np.zeros(128, dtype=np.int64)
    for v in range(128):
        vals = sorted(np.unique(M14[v7 == v]).tolist())
        if len(vals) == 2:
            M_even2[v] = (vals[0] + vals[1]) // 2
        else:
            # vals[0] is ODD! Choose nearest even: vals[0]-1 or vals[0]+1 that minimizes |8192 - M*d|!
            c1, c2 = vals[0] - 1, vals[0] + 1
            M_even2[v] = c1 if abs(8192 - c1 * d_tab[v]) < abs(8192 - c2 * d_tab[v]) else c2
    V_j2 = (1 << 27) + N20 - (M_even2[v7] * d << 14)
    ovf_j2 = int(np.count_nonzero((V_j2 < -(1 << 23)) | (V_j2 >= (1 << 23))))
    s_j2 = (V_j2 < 0).astype(np.int64)
    V14_j2 = V_j2 - (1 - 2 * s_j2) * (d << 14)
    print(f"  [Optimal M_even2]: ovf(2^23)={ovf_j2}, V14_j2 != V14: {int(np.count_nonzero(V14_j2 != V14))}, s_j2 != y5: {int(np.count_nonzero(s_j2 != y_exp[5]))}")
    # Also check B_10(v7) = (8192 - M_even2[v7] * d_tab[v7]) mod 1024 AND-counts!
    B10 = (8192 - M_even2 * d_tab) & 1023
    X7 = np.column_stack([((np.arange(128) >> i) & 1) for i in range(7)]).astype(np.uint8)
    # Wait: even better, check how many bits M_even2[v7] = 16 + 2*q(v7) needs!!
    # q(v7) in [0..8] is ONLY 4 BITS (q0, q1, q2, q3)!!
    q4 = (M_even2 - 16) // 2
    print(f"  q4 = (M_even2 - 16)//2 range: [{q4.min()}, {q4.max()}]")
    for b in range(4):
        net = _synth_shannon_esop(X7, ((q4 >> b) & 1).astype(np.uint8))
        print(f"    q4 bit {b}: {len(net.nodes)} ANDs")
    tot_b10 = 0
    for b in range(10):
        net = _synth_shannon_esop(X7, ((B10 >> b) & 1).astype(np.uint8))
        tot_b10 += len(net.nodes)
        print(f"    B10 bit {b}: {len(net.nodes)} ANDs")
    print(f"  Total B10 direct ANDs: {tot_b10}")


if __name__ == "__main__":
    main()
