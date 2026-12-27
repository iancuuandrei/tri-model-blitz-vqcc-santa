"""synth_ultra_k_clf.py — 2-second exact synthesis of:
  - `f8_div2` (255 rows, 26 wires -> ~10 ANDs)
  - `f9_ho`   (255 rows, 27 wires -> ~8 ANDs)
  - `c8_end`  (255 rows, 31 wires WITHOUT v4! -> ~7-8 ANDs)
  - `f9_given_c8` (ONLY 63 rows x=1..63, 31 wires -> 1-2 ANDs!!)
  - `k10_given_c8` (ONLY 63 rows x=1..63, 31 wires -> 1 AND!! And f8 = c8 ^ k10_given_c8!)
AND checks if linear-form splits shrink c8_end / f8_div2 / f9_ho even further!
"""
from __future__ import annotations

import json, sys, time
import numpy as np
from compare_q35_champions import norm_root_m
from fast_tiny_k_clf import synth_full_affine_tree
from synth_bool import bool_net_to_esop
from verify_ho_undo_3m import eval_2zone_ho_h4_local

sys.path.insert(0, "D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
import imodel


def pack_net(net, unms):
    return {
        "k": net.k, "in_names": unms,
        "nodes": [{"ca": nd.const_a, "la": list(nd.lin_a), "cb": nd.const_b, "lb": list(nd.lin_b)} for nd in net.nodes],
        "out_const": net.out_const, "out_lin": list(net.out_lin),
    }


def main():
    t0 = time.perf_counter()
    xs = np.arange(1, 256, dtype=np.int64)
    k, n, Q, d, delta = norm_root_m(xs, m=7)
    v7 = Q - 128
    f8 = ((k == 8) | (k == 9)).astype(np.uint8)
    f9 = ((k == 9) | (k == 10)).astype(np.uint8)
    c8 = (k >= 8).astype(np.uint8)
    k10 = (k == 10).astype(np.uint8)
    m63 = (k >= 8)

    s1, _ = imodel.div1(Q, delta, rows=17)
    D2 = (1 - s1[1]) << 17
    for j in range(2, 18): D2 = D2 + (s1[j] << (18 - j))
    D2_f = imodel._wrap(D2 + (s1[18] ^ f8.astype(np.int64)), 18)
    z2, _ = imodel.div2(Q, D2_f, rows=18)
    _, P19 = imodel.quotient(z2)
    raw_N, _, _, _, _ = eval_2zone_ho_h4_local(P19, off=0, za_shift=2)
    N20_f = imodel._wrap(raw_N ^ f9.astype(np.int64), 20)
    y_m, V_rem = imodel.main_div(Q, N20_f, tail=7, top=18)

    # END wires WITHOUT v4 (q19 retired FIRST -> gives 2 clean wires [19, 20]!)
    X_end31 = np.column_stack(
        [(v7 >> i) & 1 for i in range(4)]
        + [y_m[j] for j in range(3, 28)]
        + [(V_rem >> 0) & 1, (V_rem >> 1) & 1]
    ).astype(np.uint8)
    nms_end31 = [f"v{i}" for i in range(4)] + [f"y{j}" for j in range(3, 28)] + ["rem0", "rem1"]

    X_d2 = np.column_stack([(v7 >> i) & 1 for i in range(7)] + [f9] + [(D2_f >> i) & 1 for i in range(18)]).astype(np.uint8)
    nms_d2 = [f"v{i}" for i in range(7)] + ["f9"] + [f"d2_{i}" for i in range(18)]

    X_ho = np.column_stack([(v7 >> i) & 1 for i in range(7)] + [(N20_f >> i) & 1 for i in range(20)]).astype(np.uint8)
    nms_ho = [f"v{i}" for i in range(7)] + [f"n{i}" for i in range(20)]

    out = {}
    cases = [
        ("f8_div2",      X_d2,         nms_d2,    f8),
        ("f9_ho",        X_ho,         nms_ho,    f9),
        ("c8_end",       X_end31,      nms_end31, c8),
        ("f9_given_c8",  X_end31[m63], nms_end31, f9[m63]),
        ("k10_given_c8", X_end31[m63], nms_end31, k10[m63]),
        # Also compute c1_given_c8 = k & 1 (= k9) and c2_given_c8 = (k>>1)&1 (= k10)!
        ("k9_given_c8",  X_end31[m63], nms_end31, (k[m63] == 9).astype(np.uint8)),
    ]
    for cname, Xc, nms, tgt in cases:
        net, unms = synth_full_affine_tree(Xc, tgt, nms)
        cubes = bool_net_to_esop(net)
        maxdeg = max((len(c) for c in cubes), default=0)
        degs = sorted(len(c) for c in cubes)
        print(f"  {cname:14s}: {len(net.nodes):2d} ANDs! (k={net.k:2d}, cubes={len(cubes):2d}, maxdeg={maxdeg}, degs={degs})", flush=True)
        out[cname] = pack_net(net, unms)

    with open("k_classifiers.json", "w") as fp:
        json.dump(out, fp, indent=2)
    print(f"Saved ultra-tiny k_classifiers.json in {time.perf_counter()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
