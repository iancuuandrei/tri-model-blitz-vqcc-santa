"""synth_inplace_y345_and_main.py — Verify and synthesize ultra-compact IN-PLACE END_Y35 bijection
  (q31 <- y4, q21: v6 -> y3 in 1 CCX!, q20: v5 -> y5 in-place!)
and compact MAIN framing nets across ALL 3,133,452 inputs!
"""
from __future__ import annotations

import json
import os
import sys
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
import imodel
from compare_q35_champions import MAX_X, norm_root_m
from verify_ho_c18_h4_3m import eval_2zone_ho_h4
from synth_bool import BoolNet, _synth_shannon_esop


def synth_checked(name: str, cols_dict: dict[str, np.ndarray], target: np.ndarray) -> BoolNet | None:
    names = list(cols_dict.keys())
    X = np.column_stack([cols_dict[nm] for nm in names]).astype(np.uint8)
    keys = np.zeros(len(target), dtype=np.int64)
    for i in range(X.shape[1]):
        keys |= (X[:, i].astype(np.int64) << i)
    order = np.argsort(keys)
    ks = keys[order]
    ts = target[order]
    diffs = (ks[1:] == ks[:-1]) & (ts[1:] != ts[:-1])
    if np.any(diffs):
        print(f"  {name:28s}: CONFLICT ({int(np.sum(diffs))}) on {names}")
        return None
    _, idx = np.unique(keys, return_index=True)
    Xu = X[idx]
    yu = target[idx].astype(np.uint8)
    net = _synth_shannon_esop(Xu, yu)
    assert np.array_equal(net.eval(Xu), yu)
    print(f"  {name:28s}: {len(net.nodes):2d} ANDs (uniq={len(idx):4d}) on {names}")
    return net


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

    bv = {f"v{i}": ((v7 >> i) & 1).astype(np.uint8) for i in range(7)}
    by = {f"y{j}": y[j].astype(np.uint8) for j in range(3, 10)}

    # 1. Verify exact 1-CCX theorem: v6 ^ y3 == v5 & ~y4 across ALL 3,133,452 inputs!
    lhs = bv["v6"] ^ by["y3"]
    rhs = bv["v5"] & (1 - by["y4"])
    bad_1ccx = int(np.count_nonzero(lhs != rhs))
    print(f"=== 1-CCX THEOREM: (v6 ^ y3 == v5 & ~y4): mismatches = {bad_1ccx} / {len(xs):,d} ===", flush=True)
    assert bad_1ccx == 0

    # 2. Check y4 from v7 + y6 (WITHOUT y3, so we compute y4 FIRST onto q31 with q32 clean!)
    n_y4_a = synth_checked("y4(v6..v2, y6)", {f"v{i}": bv[f"v{i}"] for i in range(2, 7)} | {"y6": by["y6"]}, by["y4"])
    n_y4_b = synth_checked("y4(v6..v1, y6)", {f"v{i}": bv[f"v{i}"] for i in range(1, 7)} | {"y6": by["y6"]}, by["y4"])
    n_y4_c = synth_checked("y4(v6..v2, y6, y7)", {f"v{i}": bv[f"v{i}"] for i in range(2, 7)} | {"y6": by["y6"], "y7": by["y7"]}, by["y4"])

    # 3. Check IN-PLACE v5 -> y5: (v5 ^ y5) as function of (y3, y4, y6, v4, v3, v2)!
    t_v5y5 = bv["v5"] ^ by["y5"]
    n_v5y5_a = synth_checked("v5^y5(y3,y4,y6,v4,v3)", {"y3": by["y3"], "y4": by["y4"], "y6": by["y6"], "v4": bv["v4"], "v3": bv["v3"]}, t_v5y5)
    n_v5y5_b = synth_checked("v5^y5(y3,y4,y6,v4,v3,v2)", {"y3": by["y3"], "y4": by["y4"], "y6": by["y6"], "v4": bv["v4"], "v3": bv["v3"], "v2": bv["v2"]}, t_v5y5)
    n_v5y5_c = synth_checked("v5^y5(y3,y4,y6,y7,v4,v3)", {"y3": by["y3"], "y4": by["y4"], "y6": by["y6"], "y7": by["y7"], "v4": bv["v4"], "v3": bv["v3"]}, t_v5y5)
    n_v5y5_d = synth_checked("v5^y5(y4,y6,v4,v3,v2)", {"y4": by["y4"], "y6": by["y6"], "v4": bv["v4"], "v3": bv["v3"], "v2": bv["v2"]}, t_v5y5)

    # 4. Also check IN-PLACE v4 -> y5 (or v4 retirement from y3..y7, v3) and check if v4 is needed at all!
    # Wait: if q31=y4, q21=y3, q20=y5, q32=CLEAN |0>, then v4 is STILL on q19!
    # We only retire v4 (q19) inside END to hold Q_C8 = [k >= 8]!
    # Check smaller subsets for ret_v4 (using y3, y4, y5, y6, y7, v3, v2, v1, v0)!
    n_rv4_a = synth_checked("ret_v4(y3..y6,v3,v2)", {f"y{j}": by[f"y{j}"] for j in range(3, 7)} | {"v3": bv["v3"], "v2": bv["v2"]}, bv["v4"])
    n_rv4_b = synth_checked("ret_v4(y3..y7,v3)", {f"y{j}": by[f"y{j}"] for j in range(3, 8)} | {"v3": bv["v3"]}, bv["v4"])
    n_rv4_c = synth_checked("ret_v4(y4..y7,v3)", {f"y{j}": by[f"y{j}"] for j in range(4, 8)} | {"v3": bv["v3"]}, bv["v4"])
    n_rv4_d = synth_checked("ret_v4(y3..y7,v3,v2)", {f"y{j}": by[f"y{j}"] for j in range(3, 8)} | {"v3": bv["v3"], "v2": bv["v2"]}, bv["v4"])

    # 5. Also check y5_post14 using post-r14 FIELD[22..23] (top 2 bits of V_14!)!
    V = (1 << 27) + N20.astype(np.int64)
    for t in range(18, 13, -1):
        s_t = (V < 0).astype(np.int64)
        V = V - (1 - 2 * s_t) * (d << t)
    # After t=14: FIELD[23] = y[6], FIELD[22] = (V >> 22) & 1, FIELD[21] = (V >> 21) & 1!
    f23 = ((V >> 23) & 1).astype(np.uint8)
    f22 = ((V >> 22) & 1).astype(np.uint8)
    f21 = ((V >> 21) & 1).astype(np.uint8)
    assert np.array_equal(f23, by["y6"])
    print("\n=== Checking smaller y5_post14 using post-r14 FIELD[21..23] ===", flush=True)
    n_y5p_a = synth_checked("y5_p14(v6..v2,f23)", {f"v{i}": bv[f"v{i}"] for i in range(2, 7)} | {"f23": f23}, by["y5"])
    n_y5p_b = synth_checked("y5_p14(v6..v3,f23,f22)", {f"v{i}": bv[f"v{i}"] for i in range(3, 7)} | {"f23": f23, "f22": f22}, by["y5"])
    n_y5p_c = synth_checked("y5_p14(v6..v2,f23,f22)", {f"v{i}": bv[f"v{i}"] for i in range(2, 7)} | {"f23": f23, "f22": f22}, by["y5"])
    n_y5p_d = synth_checked("y5_p14(v6..v3,f23,f22,f21)", {f"v{i}": bv[f"v{i}"] for i in range(3, 7)} | {"f23": f23, "f22": f22, "f21": f21}, by["y5"])

    # Save best new nets into main_bool_nets.json!
    base_dir = os.path.dirname(os.path.abspath(__file__))
    mpath = os.path.join(base_dir, "main_bool_nets.json")
    with open(mpath) as fp:
        mdata = json.load(fp)

    def pack(net: BoolNet, names: list[str]) -> dict:
        return {
            "k": net.k,
            "in_names": names,
            "nodes": [{"ca": nd.const_a, "la": list(nd.lin_a), "cb": nd.const_b, "lb": list(nd.lin_b)} for nd in net.nodes],
            "out_const": net.out_const,
            "out_lin": list(net.out_lin),
        }

    if n_y4_a is not None:
        mdata["y4_end_first"] = pack(n_y4_a, [f"v{i}" for i in range(2, 7)] + ["y6"])
    if n_v5y5_b is not None:
        mdata["v5_xor_y5"] = pack(n_v5y5_b, ["y3", "y4", "y6", "v4", "v3", "v2"])
    if n_y5p_b is not None and len(n_y5p_b.nodes) < len(mdata["y5_post14"]["nodes"]):
        mdata["y5_post14_f22"] = pack(n_y5p_b, [f"v{i}" for i in range(3, 7)] + ["f23", "f22"])
    with open(mpath, "w") as fp:
        json.dump(mdata, fp, indent=2)
    print(f"Saved new nets to {mpath}!", flush=True)


if __name__ == "__main__":
    main()
