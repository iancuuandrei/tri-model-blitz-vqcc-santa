"""check_deltad_lp_and_main_dc.py —
  1. Exact 3.13M LP for DIV1=delta/d F1=5,F2=1 & F1=4,F2=1 with coll=0 S=(16,15) H5!
  2. Dump exact truth tables (with don't-cares!) for y6(v6..v0, y8), y5_post14(v6..v2, f23, f22),
     ret_v4, y4_end_first, v5_xor_y5, y3^y4_pre15, y4^y5_pre14 so CaDiCaL can find exact minimal-AND nets!
"""
from __future__ import annotations

import gc
import json
import os
import sys
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
import imodel
from compare_q35_champions import MAX_X, norm_root_m
from test_deltad_v2 import div1_delta_over_d_s5
from test_deltad_19b import div2_19b_s8
from test_deltad_3m_lp import solve_lp_exact
from opt_ho_and_main_fast import eval_deltad_smooth_ho
from verify_ho_c18_h4_3m import eval_2zone_ho_h4


def dump_tt(name: str, cols: dict[str, np.ndarray], target: np.ndarray):
    names = list(cols.keys())
    k = len(names)
    X = np.column_stack([cols[nm] for nm in names]).astype(np.uint8)
    keys = np.zeros(len(target), dtype=np.int64)
    for i in range(k):
        keys |= (X[:, i].astype(np.int64) << i)
    order = np.argsort(keys)
    ks, ts = keys[order], target[order]
    bad = int(np.sum((ks[1:] == ks[:-1]) & (ts[1:] != ts[:-1])))
    if bad > 0:
        print(f"  TT {name:24s}: CONFLICT ({bad}) on {names}", flush=True)
        return None
    u_keys, idx = np.unique(keys, return_index=True)
    tt = [-1] * (1 << k)
    for kk, ii in zip(u_keys, idx):
        tt[int(kk)] = int(target[ii])
    n_def = len(u_keys)
    n_dc = (1 << k) - n_def
    print(f"  TT {name:24s}: k={k}, def={n_def}/{1<<k} (DC={n_dc}) on {names}", flush=True)
    return {"k": k, "in_names": names, "tt": tt}


def main():
    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, Q, d, delta = norm_root_m(xs, m=7)
    v7 = Q - 128

    # 1. Exact 3.13M LP for DIV1=delta/d S=(16,15) H5 (coll=0, wr=0!)
    print("=== 1. DIV1=delta/d S=(16,15) H5 3.13M LP ===", flush=True)
    for F1, F2 in [(5, 1), (4, 1)]:
        s1, _ = div1_delta_over_d_s5(Q, delta, F1=F1, rows=18)
        D19 = (1 - s1[1]) << 18
        for j in range(2, 19):
            D19 = D19 + (s1[j] << (19 - j))
        D19 = imodel._wrap(D19 + (s1[19] ^ ((k == 8) | (k == 9)).astype(np.int64)), 19)
        del s1; gc.collect()
        z2, _ = div2_19b_s8(Q, D19, F2=F2, rows=18)
        _, P19 = imodel.quotient(z2)
        del D19, z2; gc.collect()
        for off in (-1, 0):
            C_all, _ = eval_deltad_smooth_ho(P19, 16, 15, "H5", off=off)
            raw_N = 2 * P19 + C_all
            wr = int(np.count_nonzero((raw_N < -(1 << 19)) | (raw_N >= (1 << 19))))
            if wr > 0:
                print(f"  F1={F1} F2={F2} off={off:+d}: wr={wr} SKIP", flush=True)
                continue
            N20 = imodel._wrap(raw_N ^ ((k == 9) | (k == 10)).astype(np.int64), 20)
            y_m, _ = imodel.main_div(Q, N20, tail=7, top=18)
            W = imodel.end_word(k, y_m, digits=26, junk=True)
            del C_all, raw_N, N20, y_m; gc.collect()
            sl32, mr32, cr32 = solve_lp_exact(xs, W, k, drop_lsb=True)
            sl33, mr33, cr33 = solve_lp_exact(xs, W, k, drop_lsb=False)
            del W; gc.collect()
            print(f"  F1={F1} F2={F2} S=(16,15) H5 off={off:+d}: 32r={sl32:11.0f} ({mr32:.4f}x, C~{cr32:.1f}) | 33r={sl33:11.0f} (C~{cr33:.1f})", flush=True)
        del P19; gc.collect()

    # 2. Exact truth tables (with don't-cares!) for ALL MAIN/END Boolean nets on cont-root!
    print("\n=== 2. MAIN & END Truth Tables with Don't-Cares (ALL 3,133,452 inputs!) ===", flush=True)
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
    by = {f"y{j}": y[j].astype(np.uint8) for j in range(3, 10)}

    # Also post-r14 V bits f23, f22, f21:
    V = (1 << 27) + N20.astype(np.int64)
    for t in range(18, 13, -1):
        st = (V < 0).astype(np.int64)
        V = V - (1 - 2 * st) * (d << t)
    f23 = ((V >> 23) & 1).astype(np.uint8)
    f22 = ((V >> 22) & 1).astype(np.uint8)
    f21 = ((V >> 21) & 1).astype(np.uint8)

    # Also pre-r16, pre-r15, pre-r14 V bits!
    V0 = (1 << 27) + N20.astype(np.int64)
    V18 = V0 - (d << 18)
    V17 = V18 - (1 - 2 * (V18 < 0).astype(np.int64)) * (d << 17)
    f23_16 = ((V17 >> 23) & 1).astype(np.uint8)
    V16 = V17 - (1 - 2 * (V17 < 0).astype(np.int64)) * (d << 16)
    f23_15 = ((V16 >> 23) & 1).astype(np.uint8)
    V15 = V16 - (1 - 2 * (V16 < 0).astype(np.int64)) * (d << 15)
    f23_14 = ((V15 >> 23) & 1).astype(np.uint8)

    tts = {}
    for nm, cols, tgt in [
        ("y6_from_v61_y7", {f"v{i}": bv[f"v{i}"] for i in range(1, 7)} | {"y7": by["y7"]}, by["y6"]),
        ("y6_from_v60_y8", {f"v{i}": bv[f"v{i}"] for i in range(0, 7)} | {"y8": by["y8"]}, by["y6"]),
        ("y6_from_v61_y8", {f"v{i}": bv[f"v{i}"] for i in range(1, 7)} | {"y8": by["y8"]}, by["y6"]),
        ("y6_from_v62_y78", {f"v{i}": bv[f"v{i}"] for i in range(2, 7)} | {"y7": by["y7"], "y8": by["y8"]}, by["y6"]),
        ("y5_p14_v62_f23", {f"v{i}": bv[f"v{i}"] for i in range(2, 7)} | {"f23": f23}, by["y5"]),
        ("y5_p14_v63_f23_f22", {f"v{i}": bv[f"v{i}"] for i in range(3, 7)} | {"f23": f23, "f22": f22}, by["y5"]),
        ("y5_p14_v62_f23_f22", {f"v{i}": bv[f"v{i}"] for i in range(2, 7)} | {"f23": f23, "f22": f22}, by["y5"]),
        ("y5_p14_v63_f2321", {f"v{i}": bv[f"v{i}"] for i in range(3, 7)} | {"f23": f23, "f22": f22, "f21": f21}, by["y5"]),
        ("ret_v4_y37_v3", {f"y{j}": by[f"y{j}"] for j in range(3, 8)} | {"v3": bv["v3"]}, bv["v4"]),
        ("ret_v4_y47_v3", {f"y{j}": by[f"y{j}"] for j in range(4, 8)} | {"v3": bv["v3"]}, bv["v4"]),
        ("y4_end_v62_y6", {f"v{i}": bv[f"v{i}"] for i in range(2, 7)} | {"y6": by["y6"]}, by["y4"]),
        ("v5_xor_y5_6in", {"y3": by["y3"], "y4": by["y4"], "y6": by["y6"], "v4": bv["v4"], "v3": bv["v3"], "v2": bv["v2"]}, bv["v5"] ^ by["y5"]),
        ("y3_pre16", {f"v{i}": bv[f"v{i}"] for i in range(3, 7)} | {"f23": f23_16}, by["y3"]),
        ("y34_pre15", {f"v{i}": bv[f"v{i}"] for i in range(2, 7)} | {"f23": f23_15}, by["y3"] ^ by["y4"]),
        ("y45_pre14", {f"v{i}": bv[f"v{i}"] for i in range(3, 7)} | {"f23": f23_14}, by["y4"] ^ by["y5"]),
    ]:
        res = dump_tt(nm, cols, tgt)
        if res is not None:
            tts[nm] = res

    out_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_main_tts_dc.json")
    with open(out_p, "w") as fp:
        json.dump(tts, fp)
    print(f"Saved {len(tts)} truth tables to {out_p}!", flush=True)


if __name__ == "__main__":
    main()
