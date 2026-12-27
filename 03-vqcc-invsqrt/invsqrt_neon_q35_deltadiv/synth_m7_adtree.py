#!/usr/bin/env python3
"""
synth_m7_adtree.py — Synthesize & benchmark ZERO-BLOWUP ADTrees for EVERY Boolean function
in Q = 35, m = 7 delta/d (H1 direct br_pre/br_post + fused BM_init + Peak-35 cascade)!
Prints exact emitted Toffoli count at each function's ACTUAL `avail`!
Saves verified ADTrees to progs_m7_v2.json!
"""
import json, os, time
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
from kit import Circ
from explore_m6_model import ref_norm, ref_root, nr_div_line, ref_main_w26, MAX_X
import adtree as AD

OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "progs_m7_v2.json")


def build_and_price(name: str, key: np.ndarray, n_in: int, tgt: np.ndarray, avail: int) -> tuple[dict, float]:
    o = np.argsort(key)
    ks, ts = key[o], tgt[o]
    bad = int(np.sum((ks[1:] == ks[:-1]) & (ts[1:] != ts[:-1])))
    assert bad == 0, f"FAIL {name}: bad = {bad}!"
    uk, idx = np.unique(key, return_index=True)
    X_r = np.array([[(int(kv) >> i) & 1 for i in range(n_in)] for kv in uk], dtype=np.uint8)
    y_r = tgt[idx].astype(np.uint8)
    t0 = time.time()
    tree = AD.synth_adtree(X_r, y_r, avail_hint=avail, try_sat_leaf=True)
    assert np.array_equal(AD.eval_adtree(tree, X_r), y_r)
    # Measure exact emitted Toffolis at `avail`!
    n_dirty = 14
    n_fix = n_in + 1 + n_dirty
    c = Circ(n_fixed=n_fix, cap=n_fix + avail)
    AD.emit_adtree_xor(c, list(range(n_in)), n_in, tree, list(range(n_in + 1, n_fix)))
    tof = c.toffolis_exp()
    print(f"  {name:16s}: n_in={n_in:2d}, uniq={len(uk):4d}, avail={avail} -> {tof:6.1f} Tof [{time.time()-t0:.2f}s]", flush=True)
    return tree, tof


def main():
    t_start = time.time()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    n, k = ref_norm(x)
    m = 7
    Q, _ = ref_root(n, m)
    d = 2 * Q + 1
    v7 = Q - 128
    delta = n - 16 * d * d

    # Exact H1(m=7, k_lo=7)
    T11 = np.arange(1 << 11, dtype=np.int64)
    S11 = sum(((T11 >> i) & 1) << (2 * i - 12) for i in range(6, 11))
    S10 = np.zeros(1 << 11, dtype=np.int64)
    S9 = np.zeros(1 << 11, dtype=np.int64)
    for j in range(11):
        tj = (T11 >> j) & 1
        for i in range(j):
            ti = (T11 >> i) & 1
            if i + j >= 11: S11 += (ti & tj) << (i + j - 11)
            elif i + j == 10: S10 += (ti & tj)
            elif i + j == 9: S9 += (ti & tj)
    hq = (3 * S11 + 2 * S10 + S9 + ((T11 >> 5) & 1) + 1) >> 1
    cub5_arr = np.array([0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,2,2,2,3,3,3,4,5,5,6,6,7,8,9,9], dtype=np.int64)
    h_hw = np.stack([hq + cub5_arr[T11 >> 6], np.maximum(hq - cub5_arr[T11 >> 6], 0)], axis=0)

    # Exact H1 Step 2 tables on ALL 522,756 U:
    all_U = np.arange(-262140, 260616, dtype=np.int64)
    s_all = (all_U < 0).astype(np.int64)
    T_all = np.where(s_all == 0, all_U, ~all_U)
    U_new_all = all_U + h_hw[s_all, T_all >> 7]
    C_all = (U_new_all >> 7) - (all_U >> 7)
    c0_all, q_all = C_all & 1, C_all >> 1
    B3_all = ((U_new_all & 127) >> 5) + 4 * c0_all
    T_new_all = np.where(s_all == 0, U_new_all, ~U_new_all)
    T5_pre = T_all >> 13
    T5_post = T_new_all >> 13

    progs = {}
    costs = {}

    print("=== [1] H1(m=7, k_lo=7): cub5 + DIRECT q_pre[0..2] & q_post[0..2] (NO Rlo/br split needed!!) ===", flush=True)
    # Wait: test BOTH direct q_pre[0..2] (q0 at avail=3, q1 at avail=2, q2 at avail=1!) AND br+Qhi!
    k5_idx = np.arange(32, dtype=np.int64)
    for b, av in ((0, 3), (1, 2), (2, 3), (3, 2)):
        progs[f"cub5_{b}"], costs[f"cub5_{b}"] = build_and_price(f"cub5_{b}", k5_idx, 5, (cub5_arr >> b) & 1, av)

    # Direct q_pre[0..2] from [T5_pre[0..4], s, B3[0..2]] (9 inputs!)
    # Compute in order: q0 (avail=3 -> biggest!), q1 (avail=2), q2 (avail=1 -> smallest!)
    key_qpre = T5_pre | (s_all << 5) | (B3_all << 6)
    for b, av in ((0, 3), (1, 2), (2, 1)):
        progs[f"q_pre_{b}"], costs[f"q_pre_{b}"] = build_and_price(f"q_pre_{b}", key_qpre, 9, (q_all >> b) & 1, av)

    # Direct q_post[0..2] from [T5_post[0..4], B3[0..2]] (8 inputs, s-INDEPENDENT!)
    # Uncompute in reverse order: q2 (avail=1 -> smallest!), q1 (avail=2), q0 (avail=3 -> biggest!)
    key_qpost = T5_post | (B3_all << 5)
    for b, av in ((2, 1), (1, 2), (0, 3)):
        progs[f"q_post_{b}"], costs[f"q_post_{b}"] = build_and_price(f"q_post_{b}", key_qpost, 8, (q_all >> b) & 1, av)

    # Collect universal mix12 + lvl1 (bt=4 & bt=5) rows across ALL 3.13M inputs!
    U_tots = []
    for s1 in ([0,0,0,0,1,2,3,4], [0,0,0,1,2,3,4,5]):
        _, v1 = nr_div_line(delta, d, 9, s1, F_shift=4)
        _, v2 = nr_div_line(v1, d, 10, [0,0,0,1,2,3,4,5], F_shift=0)
        U_ = -(v2 + 1) >> 1
        su = (U_ < 0).astype(np.int64); Tu = np.where(U_ < 0, ~U_, U_)
        U_tots.append(U_ + h_hw[su, Tu >> 7])

    v7_all, Y_all, sigs_all = [], [], {b: [] for b in range(18, 25)}
    R24_all, R23_all, R22_all, R21_all = [], [], [], []
    for U_tot, bt in ((U_tots[0], 5), (U_tots[0], 4), (U_tots[1], 4)):
        Y_, sigs_, _ = ref_main_w26((1 << 26) + U_tot, d, m, bt=bt)
        R_mod = (U_tot >> 13) & 511
        R24_ = (R_mod - 24 * d) & 511
        R23_ = (R24_ - np.where(sigs_[23] == 0, 1, -1) * 4 * d) & 511
        R22_ = (R23_ - np.where(sigs_[22] == 0, 1, -1) * 2 * d) & 511
        R21_ = (R22_ - np.where(sigs_[21] == 0, 1, -1) * 1 * d) & 511
        v7_all.append(v7); Y_all.append(Y_)
        for b in range(18, 25): sigs_all[b].append(sigs_[b])
        R24_all.append(R24_); R23_all.append(R23_); R22_all.append(R22_); R21_all.append(R21_)

    v7_u = np.concatenate(v7_all); Y_u = np.concatenate(Y_all)
    sigs_u = {b: np.concatenate(sigs_all[b]) for b in range(18, 25)}
    R24_u = np.concatenate(R24_all); R23_u = np.concatenate(R23_all)
    R22_u = np.concatenate(R22_all); R21_u = np.concatenate(R21_all)

    def pack(*arrs):
        out = np.zeros_like(v7_u, dtype=np.int64); sh = 0
        for a, nb in arrs:
            out |= (a & ((1 << nb) - 1)) << sh; sh += nb
        return out, sh

    print("\n=== [2] FUSED BM_init (4 calls instead of 6!) + early retirements ===", flush=True)
    # 1. s23_bef(v7, R24[8]) at avail=0
    k_, nb = pack((v7_u, 7), ((R24_u >> 8) & 1, 1))
    progs["s23_bef"], costs["s23_bef"] = build_and_price("s23_bef", k_, nb, sigs_u[23], 0)
    # 2. FUSED d23_22 = s23 ^ s22 from (v7, R23[8]) at avail=0!
    k_, nb = pack((v7_u, 7), ((R23_u >> 8) & 1, 1))
    progs["d23_22"], costs["d23_22"] = build_and_price("d23_22", k_, nb, sigs_u[23] ^ sigs_u[22], 0)
    # 3. FUSED d22_21 = s22 ^ s21 from (v7, R22[8]) at avail=0!
    k_, nb = pack((v7_u, 7), ((R22_u >> 8) & 1, 1))
    progs["d22_21"], costs["d22_21"] = build_and_price("d22_21", k_, nb, sigs_u[22] ^ sigs_u[21], 0)
    # 4. flip_21_20 = s21 ^ sig[20] from (v7, R21[8]) at avail=0!
    k_, nb = pack((v7_u, 7), ((R21_u >> 8) & 1, 1))
    progs["flip_21_20"], costs["flip_21_20"] = build_and_price("flip_21_20", k_, nb, sigs_u[21] ^ sigs_u[20], 0)
    # 5. ret_sig20(v7, sig19) at avail=0, ret_sig19(v7, sig18) at avail=1!
    k_, nb = pack((v7_u, 7), (sigs_u[19], 1))
    progs["ret_sig20"], costs["ret_sig20"] = build_and_price("ret_sig20", k_, nb, sigs_u[20], 0)
    k_, nb = pack((v7_u, 7), (sigs_u[18], 1))
    progs["ret_sig19"], costs["ret_sig19"] = build_and_price("ret_sig19", k_, nb, sigs_u[19], 1)

    print("\n=== [3] Peak-35 MAIN->END Cascade (ADTree!) ===", flush=True)
    w = {j: (Y_u >> j) & 1 for j in range(16, 25)}
    k_, nb = pack((v7_u, 7), (w[19], 1))
    progs["w24"], costs["w24"] = build_and_price("w24", k_, nb, w[24], 1)
    progs["w23"], costs["w23"] = build_and_price("w23", k_, nb, w[23], 0)
    k_, nb = pack((v7_u, 6), (w[23], 1), (w[24], 1))
    progs["v6_ret"], costs["v6_ret"] = build_and_price("v6_ret", k_, nb, (v7_u >> 6) & 1, 0)
    k_, nb = pack((v7_u, 6), (w[23], 1), (w[24], 1), (w[19], 1))
    progs["w22"], costs["w22"] = build_and_price("w22", k_, nb, w[22], 0)
    k_, nb = pack((v7_u, 5), (w[22], 1), (w[23], 1), (w[24], 1))
    progs["v5_ret"], costs["v5_ret"] = build_and_price("v5_ret", k_, nb, (v7_u >> 5) & 1, 0)
    k_, nb = pack((v7_u, 5), (w[22], 1), (w[23], 1), (w[24], 1), (w[19], 1))
    progs["w21"], costs["w21"] = build_and_price("w21", k_, nb, w[21], 0)
    k_, nb = pack((v7_u, 4), (w[21], 1), (w[22], 1), (w[23], 1), (w[24], 1))
    progs["v4_ret"], costs["v4_ret"] = build_and_price("v4_ret", k_, nb, (v7_u >> 4) & 1, 0)
    k_, nb = pack((v7_u, 4), (w[21], 1), (w[22], 1), (w[23], 1), (w[24], 1), (w[19], 1))
    progs["w20"], costs["w20"] = build_and_price("w20", k_, nb, w[20], 0)
    k_, nb = pack((v7_u, 3), (w[19], 1), (w[20], 1), (w[21], 1), (w[22], 1), (w[23], 1), (w[24], 1))
    progs["v3_ret"], costs["v3_ret"] = build_and_price("v3_ret", k_, nb, (v7_u >> 3) & 1, 0)
    k_, nb = pack((v7_u, 2), (w[18], 1), (w[19], 1), (w[20], 1), (w[21], 1), (w[22], 1), (w[23], 1), (w[24], 1))
    progs["v2_ret"], costs["v2_ret"] = build_and_price("v2_ret", k_, nb, (v7_u >> 2) & 1, 1)
    k_, nb = pack((v7_u, 1), (w[17], 1), (w[18], 1), (w[19], 1), (w[20], 1), (w[21], 1), (w[22], 1), (w[23], 1), (w[24], 1))
    progs["v1_ret"], costs["v1_ret"] = build_and_price("v1_ret", k_, nb, (v7_u >> 1) & 1, 2)

    c_h1 = sum(costs[k_] for k_ in costs if k_.startswith(("cub5", "q_")))
    c_bm = sum(costs[k_] for k_ in ("s23_bef","d23_22","d22_21","flip_21_20","ret_sig20","ret_sig19"))
    c_cas = sum(costs[k_] for k_ in ("w24","w23","v6_ret","w22","v5_ret","w21","v4_ret","w20","v3_ret","v2_ret","v1_ret"))
    print(f"\nDONE in {time.time()-t_start:.1f}s! Emitted FWD Tof totals:")
    print(f"  H1 cub5+q_pre+q_post : {c_h1:6.1f} Tof (WAS 794.0!!)")
    print(f"  BM_init + ret_sig20/19: {c_bm:6.1f} Tof (WAS 1453.0!!)")
    print(f"  Peak-35 cascade      : {c_cas:6.1f} Tof (WAS 4087.0!!)")
    with open(OUT_JSON, "w") as f:
        json.dump(dict(cub5=cub5_arr.tolist(), progs=progs, costs=costs), f)


if __name__ == "__main__":
    main()
