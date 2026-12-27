"""analyze_main_end_8tof.py — Fast Windows analysis of:
  1. Why 19ac's END recode (y3, y4, y5, ret_v6, ret_v5, ret_v4, ret_v3) costs ONLY ~8 Toffolis!
  2. Exact minimal AND counts for y3..y6 and ret_v3..v6 using exact threshold/monotone structure!
  3. Exact minimal AND count for y6_from_post13 (reading FIELD[20..22] after t=13 undo!) vs y6_from_v7_y78!
"""
from __future__ import annotations

import sys
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
import imodel
from compare_q35_champions import MAX_X, norm_root_m
from verify_ho_c18_h4_3m import eval_2zone_ho_h4
from synth_bool import _synth_shannon_esop, solve_gf2_affine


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
    raw_N, _, _, _, _ = eval_2zone_ho_h4(P19, off=0, za_shift=2)
    N20 = imodel._wrap(raw_N ^ f9, 20)
    y, V_rem = imodel.main_div(Q, N20, tail=7, top=18)

    # 1. Check exact dependence of y[3], y[4], y[5], y[6], y[7] on v7 = 0..127!
    print("=== Exact (v7 -> y3..y7) Transitions across ALL 3,133,452 inputs ===")
    for j in (3, 4, 5, 6, 7):
        yj = y[j]
        always0, always1, ambig = [], [], []
        for v in range(128):
            m = (v7 == v)
            vals = np.unique(yj[m])
            if len(vals) == 1:
                if vals[0] == 0: always0.append(v)
                else: always1.append(v)
            else:
                ambig.append(v)
        print(f"  y[{j}]: always0={len(always0)}, always1={len(always1)}, ambig_v7={ambig}")
        # For each ambig v7, check what next sign(s) disambiguate it!
        for v in ambig:
            m = (v7 == v)
            # Check (y[j+1], y[j+2])
            pairs = set(zip(yj[m].tolist(), y[j+1][m].tolist(), y[j+2][m].tolist()))
            print(f"    v7={v:3d} (0b{v:07b}): (y{j}, y{j+1}, y{j+2}) in {sorted(pairs)}")

    # 2. Check REVERSIBLE chain v7[6..3] <-> y[3..6]!
    # Notice: y3 is a threshold on v7 -> 1 for v7 >= 43? Let's print the exact intervals!
    print("\n=== Exact y[3..6] intervals on v7 (for non-ambig v7) ===")
    for j in (3, 4, 5, 6):
        s = ""
        for v in range(128):
            m = (v7 == v)
            u = np.unique(y[j][m])
            s += str(u[0]) if len(u) == 1 else "?"
        print(f"  y[{j}]: {s}")

    # 3. Check exact minimal dependence of (v6, v5, v4, v3) on (y3, y4, y5, y6, y7, y8, v0..v2)
    # Wait: in 19ac, HOW did it erase Q6, Q5, Q4, Q3 and build y3, y4, y5 in ONLY 8.0 Tof?!
    # Check sequential bijection:
    #   Can we do: (v6, v5, v4, v3) -> (y3, y4, y5, ?) directly?!
    # Wait: Q6 is bit 6 of v7! Let's check for every (v6..v0, y6, y7, y8) what the exact minimal nets are
    # for:
    #   (A) y3 as function of (v6, v5, v4, v3, v2, v1, v0, y6, y7, y8)
    #   (B) v6 as function of (y3, v5, v4, v3, y6, y7) -> WAIT: check if v6 is ONLY 1 AND of (y3, ...) or (y3, y4)!
    #   (C) v5 as function of (y3, y4, y5, v4, v3, y6)
    #   (D) v4 as function of (y3, y4, y5, y6, v3, y7)
    #   (E) v3 as function of (y3, y4, y5, y6, y7, y8, v2)
    def test_net(name, cols_dict, target):
        names = list(cols_dict.keys())
        X = np.column_stack([cols_dict[nm] for nm in names]).astype(np.uint8)
        # Deduplicate rows
        keys = np.zeros(len(target), dtype=np.int64)
        for i in range(X.shape[1]):
            keys |= (X[:, i].astype(np.int64) << i)
        uniq, idx = np.unique(keys, return_index=True)
        # Check consistency!
        # Map keys -> target
        ok = True
        # Fast consistency check via sorting:
        order = np.argsort(keys)
        ks = keys[order]
        ts = target[order]
        diffs = (ks[1:] == ks[:-1]) & (ts[1:] != ts[:-1])
        if np.any(diffs):
            n_conf = int(np.sum(diffs))
            print(f"  {name:24s}: CONFLICT ({n_conf} pairs) on {names}")
            return
        Xu = X[idx]
        yu = target[idx].astype(np.uint8)
        net = _synth_shannon_esop(Xu, yu)
        print(f"  {name:24s}: {len(net.nodes):2d} ANDs (uniq={len(uniq):4d}) on {names}")

    bits_v = {f"v{i}": (v7 >> i) & 1 for i in range(7)}
    bits_y = {f"y{j}": y[j] for j in range(3, 11)}
    print("\n=== Searching ultra-compact nets for y3..y6 & ret_v3..v6 ===")
    test_net("y3(v6,v5,v4,v3,y6)", {k: bits_v[k] for k in ("v6","v5","v4","v3")} | {"y6": y[6]}, y[3])
    test_net("y3(v6,v5,v4,v3,y7)", {k: bits_v[k] for k in ("v6","v5","v4","v3")} | {"y7": y[7]}, y[3])
    test_net("y3(v6,v5,v4,v3,y8)", {k: bits_v[k] for k in ("v6","v5","v4","v3")} | {"y8": y[8]}, y[3])
    test_net("y4(v6,v5,v4,v3,v2,y3)", {k: bits_v[k] for k in ("v6","v5","v4","v3","v2")} | {"y3": y[3]}, y[4])
    test_net("y4(v6,v5,v4,v3,y3,y6)", {k: bits_v[k] for k in ("v6","v5","v4","v3")} | {"y3": y[3], "y6": y[6]}, y[4])
    test_net("y4(v5,v4,v3,y3,y6)", {k: bits_v[k] for k in ("v5","v4","v3")} | {"y3": y[3], "y6": y[6]}, y[4])
    test_net("y4(v5,v4,v3,v2,y3,y6)", {k: bits_v[k] for k in ("v5","v4","v3","v2")} | {"y3": y[3], "y6": y[6]}, y[4])
    test_net("y4(v5,v4,v3,y3,y6,y7)", {k: bits_v[k] for k in ("v5","v4","v3")} | {"y3": y[3], "y6": y[6], "y7": y[7]}, y[4])
    test_net("y5(v5,v4,v3,y3,y4,y6)", {k: bits_v[k] for k in ("v5","v4","v3")} | {"y3": y[3], "y4": y[4], "y6": y[6]}, y[5])
    test_net("y5(v5,v4,v3,v2,y3,y4,y6)", {k: bits_v[k] for k in ("v5","v4","v3","v2")} | {"y3": y[3], "y4": y[4], "y6": y[6]}, y[5])
    test_net("y5(v5,v4,v3,y3,y4,y6,y7)", {k: bits_v[k] for k in ("v5","v4","v3")} | {"y3": y[3], "y4": y[4], "y6": y[6], "y7": y[7]}, y[5])
    test_net("v6(y3,y4,v5)", {"y3": y[3], "y4": y[4], "v5": bits_v["v5"]}, bits_v["v6"])
    test_net("v5(y3,y4,y5,v4)", {"y3": y[3], "y4": y[4], "y5": y[5], "v4": bits_v["v4"]}, bits_v["v5"])
    test_net("v5(y4,y5,y6,v4,v3)", {"y4": y[4], "y5": y[5], "y6": y[6], "v4": bits_v["v4"], "v3": bits_v["v3"]}, bits_v["v5"])
    test_net("v4(y3,y4,y5,y6,y7,v3)", {"y3": y[3], "y4": y[4], "y5": y[5], "y6": y[6], "y7": y[7], "v3": bits_v["v3"]}, bits_v["v4"])
    test_net("v4(y3,y4,y5,y6,y7,v3,v2)", {"y3": y[3], "y4": y[4], "y5": y[5], "y6": y[6], "y7": y[7], "v3": bits_v["v3"], "v2": bits_v["v2"]}, bits_v["v4"])
    test_net("v4(y4,y5,y6,y7,y8,v3)", {"y4": y[4], "y5": y[5], "y6": y[6], "y7": y[7], "y8": y[8], "v3": bits_v["v3"]}, bits_v["v4"])
    test_net("v3(y3,y4,y5,y6,y7,y8,v2)", {"y3": y[3], "y4": y[4], "y5": y[5], "y6": y[6], "y7": y[7], "y8": y[8], "v2": bits_v["v2"]}, bits_v["v3"])
    test_net("v3(y3..y9,v2)", {"y3": y[3], "y4": y[4], "y5": y[5], "y6": y[6], "y7": y[7], "y8": y[8], "y9": y[9], "v2": bits_v["v2"]}, bits_v["v3"])

    # 4. Also check y[6] AFTER row t=13 (reading post-t=13 remainder top bits FIELD[20..22] = [y[9], y[8], y[7]] ->
    #    wait: RIGHT BEFORE row t=13 undo (AFTER row t=12 undo!), FIELD[22] is y[7], FIELD[21] is y[8], FIELD[20] is y[9],
    #    and FIELD[13..21] hold the EXACT post-row-13 remainder V_13 (modulo 2^23)!!
    #    Let's simulate MAIN up to t=13 and check y[6] as a function of (v7, FIELD[22]=y[7], FIELD[21]=R13[21], FIELD[20]=R13[20])!!
    V = (1 << 27) + N20.astype(np.int64)
    for t in range(18, 12, -1):
        s_t = (V < 0).astype(np.int64)
        V = V - (1 - 2 * s_t) * (d << t)
    # Now V is EXACT post-t=13 remainder! (wait: after t=13, sign of V is y[7] = (V < 0)!)
    # Check V bits [20, 21, 22]!
    r13_22 = (V >> 22) & 1
    r13_21 = (V >> 21) & 1
    r13_20 = (V >> 20) & 1
    r13_19 = (V >> 19) & 1
    assert np.array_equal(r13_22, y[7]), "r13_22 != y[7]!"
    print("\n=== y[6] at t=13 undo (reading post-t=13 remainder FIELD[19..22]!) ===")
    test_net("y6(v6..v1, y7)", {f"v{i}": bits_v[f"v{i}"] for i in range(1, 7)} | {"y7": y[7]}, y[6])
    test_net("y6(v6..v3, y7, r21, r20)", {f"v{i}": bits_v[f"v{i}"] for i in range(3, 7)} | {"y7": y[7], "r21": r13_21, "r20": r13_20}, y[6])
    test_net("y6(v6..v2, y7, r21, r20)", {f"v{i}": bits_v[f"v{i}"] for i in range(2, 7)} | {"y7": y[7], "r21": r13_21, "r20": r13_20}, y[6])
    test_net("y6(v6..v1, y7, r21, r20)", {f"v{i}": bits_v[f"v{i}"] for i in range(1, 7)} | {"y7": y[7], "r21": r13_21, "r20": r13_20}, y[6])
    test_net("y6(v6..v0, y7, r21, r20, r19)", {f"v{i}": bits_v[f"v{i}"] for i in range(0, 7)} | {"y7": y[7], "r21": r13_21, "r20": r13_20, "r19": r13_19}, y[6])
    # Also check y[6] at END (from y3, y4, y5, v7, y7, y8)!
    test_net("y6(v6..v2, y7, y8)", {f"v{i}": bits_v[f"v{i}"] for i in range(2, 7)} | {"y7": y[7], "y8": y[8]}, y[6])
    test_net("y6(v6..v1, y7, y8)", {f"v{i}": bits_v[f"v{i}"] for i in range(1, 7)} | {"y7": y[7], "y8": y[8]}, y[6])
    test_net("y6(v5..v1, y3, y4, y5, y7)", {f"v{i}": bits_v[f"v{i}"] for i in range(1, 6)} | {"y3": y[3], "y4": y[4], "y5": y[5], "y7": y[7]}, y[6])
    test_net("y6(v3..v1, y3..y5, y7, y8)", {f"v{i}": bits_v[f"v{i}"] for i in range(1, 4)} | {"y3": y[3], "y4": y[4], "y5": y[5], "y7": y[7], "y8": y[8]}, y[6])


if __name__ == "__main__":
    main()
