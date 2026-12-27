"""crack_main_and_recode.py — Fast algebraic discovery for:
  1. How to compute (y3, y4, y5) and retire (v6, v5, v4, v3) in ~6-15 Tof (vs our 122 Tof!)
     by checking EVERY exact 0/1/2-AND & arithmetic identity relating (v6..v0) <-> (y3..y11)!
  2. How to cut MAIN t=18..14 from 72.3 fwd / 87.9 undo down to ~39 fwd / ~47 undo (-74 Tof!)
     by testing ALL small-input formulas for y3, y4, y5, y6!
  3. How to compress f8_div2, f9_ho, c8_end, k9, k10 classifiers from 55 Tof down to ~10-15 Tof!
"""
from __future__ import annotations

import os
import sys
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
import imodel
from compare_q35_champions import MAX_X, norm_root_m
from verify_ho_c18_h4_3m import eval_2zone_ho_h4
from synth_bool import solve_gf2_affine, _synth_shannon_esop


def test_subset(name: str, cols: dict[str, np.ndarray], tgt: np.ndarray):
    names = list(cols.keys())
    k = len(names)
    X = np.column_stack([cols[nm] for nm in names]).astype(np.uint8)
    keys = np.zeros(len(tgt), dtype=np.int64)
    for i in range(k):
        keys |= (X[:, i].astype(np.int64) << i)
    order = np.argsort(keys)
    ks, ts = keys[order], tgt[order]
    bad = int(np.sum((ks[1:] == ks[:-1]) & (ts[1:] != ts[:-1])))
    if bad > 0:
        return None
    u_keys, idx = np.unique(keys, return_index=True)
    Xu = X[idx]
    yu = tgt[idx]
    aff = solve_gf2_affine(Xu, yu)
    if aff is not None:
        print(f"  [0 ANDs!!] {name:28s}: c={aff[0]} ^ {[names[i] for i in aff[1]]} (on {names})", flush=True)
        return 0
    net = _synth_shannon_esop(Xu, yu)
    print(f"  [{len(net.nodes):2d} ANDs]  {name:28s}: def={len(u_keys):4d}/{1<<k:4d} on {names}", flush=True)
    return len(net.nodes)


def main():
    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, Q, d, delta = norm_root_m(xs, m=7)
    v7 = Q - 128
    f8 = ((k == 8) | (k == 9)).astype(np.int64)
    f9 = ((k == 9) | (k == 10)).astype(np.int64)
    s1, _ = imodel.div1(Q, delta, rows=17)
    D_div2 = (1 - s1[1]) << 17
    for j in range(2, 18): D_div2 = D_div2 + (s1[j] << (18 - j))
    D_div2 = imodel._wrap(D_div2 + (s1[18] ^ f8), 18)
    z2, _ = imodel.div2(Q, D_div2, rows=18)
    _, P19 = imodel.quotient(z2)
    raw_N, _, _, _, _ = eval_2zone_ho_h4(P19, off=0, za_shift=2)
    N20 = imodel._wrap(raw_N ^ f9, 20)
    y, V_rem = imodel.main_div(Q, N20, tail=7, top=18)

    bv = {f"v{i}": ((v7 >> i) & 1).astype(np.uint8) for i in range(7)}
    by = {f"y{j}": y[j].astype(np.uint8) for j in range(3, 14)}

    # Check exact (v6, v5, v4, v3) as functions of y[3..11] + remaining v!
    print("=== 1. EXACT RE-CODE: v6, v5, v4, v3 & y3, y4, y5, y6 ===", flush=True)
    # 1a. Notice y[3..6] vs v7: print intervals of v7 for each (y3, y4, y5, y6)!
    Y36 = (by["y3"].astype(np.int64) << 3) | (by["y4"].astype(np.int64) << 2) | (by["y5"].astype(np.int64) << 1) | by["y6"].astype(np.int64)
    for code in range(16):
        mk = (Y36 == code)
        if np.any(mk):
            vs = np.unique(v7[mk])
            print(f"  Y36={code:04b} (y3..6): v7 in [{vs.min():3d}..{vs.max():3d}] (cnt={len(vs):2d}) | v6={np.unique(bv['v6'][mk]).tolist()} v5={np.unique(bv['v5'][mk]).tolist()} v4={np.unique(bv['v4'][mk]).tolist()} v3={np.unique(bv['v3'][mk]).tolist()}", flush=True)

    # 1b. Check sequential elimination order: FIRST v6, THEN v5, THEN v4, THEN v3 (OR v3 first?!)
    print("\n--- Testing sequential formulas for v6, v5, v4, v3 ---", flush=True)
    for tgt_nm, col_lists in [
        ("v6", [["y3", "y4", "v5"], ["y3", "y4", "y5", "y6"]]),
        ("v5", [["y3", "y4", "y5", "v4"], ["y3", "y4", "y5", "y6", "v4"], ["y3", "y4", "y5", "y6", "y7"], ["y4", "y5", "y6", "v6", "v4"]]),
        ("v4", [["y3", "y4", "y5", "y6", "v3"], ["y3", "y4", "y5", "y6", "y7", "v3"], ["y4", "y5", "y6", "y7", "v3"], ["y3", "y4", "y5", "y6", "y7", "y8"]]),
        ("v3", [["y3", "y4", "y5", "y6", "y7", "y8", "v2"], ["y3", "y4", "y5", "y6", "y7", "y8", "y9"], ["y3", "y4", "y5", "y6", "y7", "y8", "y9", "v2"], ["y4", "y5", "y6", "y7", "y8", "v4", "v2"], ["y5", "y6", "y7", "y8", "v5", "v4", "v2"]]),
        ("y6", [["v6", "v5", "v4", "v3", "v2", "v1", "y7"], ["v6", "v5", "v4", "v3", "v2", "v1", "v0", "y8"], ["y3", "y4", "y5", "v4", "v3", "v2", "y7"], ["y3", "y4", "y5", "v3", "v2", "v1", "y7"]]),
    ]:
        all_cols = bv | by
        tgt = all_cols[tgt_nm]
        for cl in col_lists:
            test_subset(f"{tgt_nm} <- {','.join(cl)}", {c: all_cols[c] for c in cl}, tgt)

    # 1c. WAIT A SECOND!! Check if `y[3]`, `y[4]`, `y[5]` can be computed FROM `(v6..v0)` + `(y6, y7)` MUCH CHEAPER!
    print("\n--- Testing y3, y4, y5 with y6, y7 available! ---", flush=True)
    all_cols = bv | by
    for tgt_nm, col_lists in [
        ("y3", [["v6", "v5", "v4", "v3", "y6"], ["v6", "v5", "v4", "v3", "v2", "v1"]]),
        ("y4", [["v6", "v5", "v4", "v3", "y6"], ["v6", "v5", "v4", "v3", "v2", "y6"], ["v6", "v5", "v4", "v3", "y6", "y7"], ["y3", "v5", "v4", "v3", "y6"], ["y3", "v5", "v4", "v3", "v2", "y6"]]),
        ("y5", [["y3", "y4", "v5", "v4", "v3", "v2", "y6"], ["y3", "y4", "v5", "v4", "v3", "y6", "y7"], ["v6", "v5", "v4", "v3", "v2", "y6", "y7"]]),
        ("v5^y5", [["y3", "y4", "v4", "v3", "y6", "y7"], ["y3", "y4", "v4", "v3", "v2", "y6"], ["y3", "y4", "v4", "v3", "v2", "y6", "y7"]]),
    ]:
        tgt = (bv["v5"] ^ by["y5"]) if tgt_nm == "v5^y5" else all_cols[tgt_nm]
        for cl in col_lists:
            test_subset(f"{tgt_nm} <- {','.join(cl)}", {c: all_cols[c] for c in cl}, tgt)

    # 2. Check MAIN t=18..14 post-r14 y5 with extra FIELD bits (f23, f22, f21, f20)!
    print("\n=== 2. MAIN t=18..14: y5_post14 AND y6_pre13 WITH EXTRA FIELD BITS ===", flush=True)
    V = (1 << 27) + N20.astype(np.int64)
    for t in range(18, 13, -1):
        st = (V < 0).astype(np.int64)
        V = V - (1 - 2 * st) * (d << t)
    bf = {f"f{b}": ((V >> b) & 1).astype(np.uint8) for b in range(18, 24)}
    # Check y5 given subsets of v6..v2 and f23..f19!
    for cl in [
        ["v6", "v5", "v4", "v3", "f23", "f22"],
        ["v6", "v5", "v4", "v3", "f23", "f22", "f21"],
        ["v6", "v5", "v4", "v3", "v2", "f23"],
        ["v6", "v5", "v4", "v3", "v2", "f23", "f22"],
    ]:
        test_subset(f"y5_post14 <- {','.join(cl)}", {c: (bv | bf)[c] for c in cl}, by["y5"])

    # 3. Check if `c8_end`, `f8_div2`, `f9_ho` have SMALLER support or 0-AND/1-AND forms when using s3==7!
    print("\n=== 3. CLASSIFIERS ON s3 == 7 (255 inputs: x = 1..255) ===", flush=True)
    m255 = (xs <= 255)
    c8 = (k[m255] >= 8).astype(np.uint8)
    k9 = (k[m255] == 9).astype(np.uint8)
    k10 = (k[m255] == 10).astype(np.uint8)
    f8_255 = f8[m255].astype(np.uint8)
    f9_255 = f9[m255].astype(np.uint8)
    # Check GF(2) linear separability of c8, f8, f9 on ALL live wires at each cut!
    # Cut A (END): v0..v3 (4) + y3..y27 (25) + rem0..1 (2) = 31 wires!
    X_end = np.column_stack(
        [((v7[m255] >> i) & 1) for i in range(4)]
        + [y[j][m255] for j in range(3, 28)]
        + [(V_rem[m255] & 1), ((V_rem[m255] >> 1) & 1)]
    ).astype(np.uint8)
    # Cut B (HO/f9): v0..v6 (7) + N20[0..19] (20) = 27 wires!
    X_ho = np.column_stack(
        [((v7[m255] >> i) & 1) for i in range(7)]
        + [((N20[m255] >> i) & 1) for i in range(20)]
    ).astype(np.uint8)
    # Cut C (DIV2/f8): v0..v6 (7) + f9 (1) + D_div2[0..17] (18) = 26 wires!
    X_d2 = np.column_stack(
        [((v7[m255] >> i) & 1) for i in range(7)]
        + [f9_255]
        + [((D_div2[m255] >> i) & 1) for i in range(18)]
    ).astype(np.uint8)

    for nm, Xm, ym in [
        ("c8 @ END (31w)", X_end, c8),
        ("f8 @ END (31w)", X_end, f8_255),
        ("f9 @ END (31w)", X_end, f9_255),
        ("k9 @ END|c8 (63 rows)", X_end[c8 == 1], k9[c8 == 1]),
        ("k10 @ END|c8 (63 rows)", X_end[c8 == 1], k10[c8 == 1]),
        ("f9 @ HO (27w)", X_ho, f9_255),
        ("f8 @ DIV2 (26w)", X_d2, f8_255),
    ]:
        aff = solve_gf2_affine(Xm, ym)
        print(f"  {nm:26s}: affine={'YES! len=' + str(len(aff[1])) if aff is not None else 'no'}", flush=True)


if __name__ == "__main__":
    main()
