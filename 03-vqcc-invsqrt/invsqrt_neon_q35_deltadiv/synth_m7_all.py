#!/usr/bin/env python3
"""
synth_m7_all.py — Verify (bad = 0 across ALL 3,133,452 inputs!) and synthesize
ALL low-temp Shannon-tree Boolean programs for Q = 35, m = 7 delta/d (ZERO f3 parking!):
  - H1(m=7, k_lo=7): cub5[0..3], Q_hi_pre[0..2], R_lo_pre[0..2], Q_hi_post[0..2], R_lo_post[0..2]
  - BM_init (9-bit R_top): s23_bef, s23_aft, s22_bef, s22_aft, s21_bef, flip_21_20, ret_sig20, ret_sig19
  - Peak-35 MAIN->END cascade: w24, w23, v6_ret, w22, v5_ret, w21, v4_ret, w20, v3_ret, v2_ret, v1_ret
Saves verified trees + metadata to progs_m7.json.
"""
import json, os, time
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
from explore_m6_model import ref_norm, ref_root, nr_div_line, ref_main_w26, MAX_X
import bool_synth as BS

OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "progs_m7.json")


def tree_ands(t: dict) -> int:
    if t["kind"] == "leaf":
        return t["prog"]["r"]
    d_ands = tree_ands(t["diff"])
    if t["diff"]["kind"] == "leaf" and t["diff"]["prog"]["r"] == 0:
        mO, _ = t["diff"]["prog"]["outs"][0]
        return tree_ands(t["base"]) + (1 if mO != 0 else 0)
    return tree_ands(t["base"]) + d_ands + 1


def synth_from_key(name: str, key: np.ndarray, n_in: int, tgt: np.ndarray,
                   sat_lim: int = 4, conf_budget: int = 6000, cache: dict | None = None) -> dict:
    o = np.argsort(key)
    ks, ts = key[o], tgt[o]
    bad = int(np.sum((ks[1:] == ks[:-1]) & (ts[1:] != ts[:-1])))
    assert bad == 0, f"FAIL {name}: bad = {bad}!"
    uk, idx = np.unique(key, return_index=True)
    X_r = np.array([[(int(kv) >> i) & 1 for i in range(n_in)] for kv in uk], dtype=np.uint8)
    y_r = tgt[idx].astype(np.uint8)
    if cache is not None and name in cache:
        tree = cache[name]
        if tree["n_in"] == n_in and np.array_equal(BS.eval_tree_vec(tree, X_r), y_r):
            print(f"  {name:18s}: CACHED ({tree_ands(tree):2d} ANDs)", flush=True)
            return tree
    t0 = time.time()
    tree = BS.synthesize_tree(X_r, y_r, sat_lim=sat_lim, conf_budget=conf_budget)
    pred = BS.eval_tree_vec(tree, X_r)
    assert np.array_equal(pred, y_r), f"Tree eval mismatch for {name}!"
    na = tree_ands(tree)
    print(f"  {name:18s}: n_in={n_in:2d}, uniq={len(uk):4d} -> {na:2d} ANDs ({tree['kind']:7s}) [{time.time()-t0:.2f}s]", flush=True)
    return tree


def main():
    t_start = time.time()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    n, k = ref_norm(x)
    m = 7
    Q, _ = ref_root(n, m)
    d = 2 * Q + 1
    v7 = Q - 128
    delta = n - 16 * d * d

    # Exact H1(m=7, k_lo=7, T=11b)
    T11 = np.arange(1 << 11, dtype=np.int64)
    S11 = np.zeros(1 << 11, dtype=np.int64)
    for i in range(6, 11): S11 += ((T11 >> i) & 1) << (2 * i - 12)
    S10 = np.zeros(1 << 11, dtype=np.int64)
    S9  = np.zeros(1 << 11, dtype=np.int64)
    for j in range(11):
        tj = (T11 >> j) & 1
        for i in range(j):
            ti = (T11 >> i) & 1
            if i + j >= 11: S11 += (ti & tj) << (i + j - 11)
            elif i + j == 10: S10 += (ti & tj)
            elif i + j == 9: S9 += (ti & tj)
    hq = (3 * S11 + 2 * S10 + 1 * S9 + ((T11 >> 5) & 1) + 1) >> 1
    cub5_arr = np.array([0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,2,2,2,3,3,3,4,5,5,6,6,7,8,9,9], dtype=np.int64)
    h_hw = np.stack([hq + cub5_arr[T11 >> 6], np.maximum(hq - cub5_arr[T11 >> 6], 0)], axis=0)

    # Derive exact H5_pre(s, T5) and H5_post(T5) on ALL 522,756 reachable 19-bit signed U!
    all_U = np.arange(-262140, 260616, dtype=np.int64)
    s_all = (all_U < 0).astype(np.int64)
    T_all = np.where(s_all == 0, all_U, ~all_U)
    h_all = h_hw[s_all, T_all >> 7]
    U_new_all = all_U + h_all
    assert np.all((U_new_all >= -(1 << 18)) & (U_new_all < (1 << 18)))
    assert np.array_equal((U_new_all < 0).astype(np.int64), s_all)
    C_all = (U_new_all >> 7) - (all_U >> 7)
    c0_all, q_all = C_all & 1, C_all >> 1
    B3_all = ((U_new_all & 127) >> 5) + 4 * c0_all
    T_new_all = np.where(s_all == 0, U_new_all, ~U_new_all)

    T5_pre = T_all >> 13
    T5_post = T_new_all >> 13

    H5_pre = np.zeros((2, 32), dtype=np.int64)
    for sv in (0, 1):
        for t5v in range(32):
            msk = (s_all == sv) & (T5_pre == t5v)
            lo_v = int(np.max(8 * q_all[msk] + B3_all[msk]))
            hi_v = int(np.min(8 * q_all[msk] + B3_all[msk] + 7))
            assert lo_v <= hi_v, f"H5_pre infeasible at s={sv}, t5={t5v}"
            H5_pre[sv, t5v] = (lo_v + hi_v) // 2
    assert np.array_equal((H5_pre[s_all, T5_pre] - B3_all) >> 3, q_all)

    H5_post = np.zeros(32, dtype=np.int64)
    for t5v in range(32):
        msk = (T5_post == t5v)
        lo_v = int(np.max(8 * q_all[msk] + B3_all[msk]))
        hi_v = int(np.min(8 * q_all[msk] + B3_all[msk] + 7))
        assert lo_v <= hi_v, f"H5_post infeasible at t5={t5v}"
        H5_post[t5v] = (lo_v + hi_v) // 2
    assert np.array_equal((H5_post[T5_post] - B3_all) >> 3, q_all)

    # Note: (H5 - B3) >> 3 == Q_hi - [B3 > R_lo] where H5 = 8 * Q_hi + R_lo (R_lo in 0..7)!
    assert np.array_equal((H5_pre[s_all, T5_pre] >> 3) - (B3_all > (H5_pre[s_all, T5_pre] & 7)).astype(np.int64), q_all)
    assert np.array_equal((H5_post[T5_post] >> 3) - (B3_all > (H5_post[T5_post] & 7)).astype(np.int64), q_all)

    progs = {}
    if os.path.exists(OUT_JSON):
        try:
            with open(OUT_JSON) as f:
                progs = json.load(f).get("progs", {})
        except Exception:
            progs = {}

    def save_ckpt():
        with open(OUT_JSON, "w") as f:
            json.dump(dict(H5_pre=H5_pre.tolist(), H5_post=H5_post.tolist(), cub5=cub5_arr.tolist(), progs=progs), f)

    def reg(nm, key, nb, tgt, sl=4, cb=6000):
        progs[nm] = synth_from_key(nm, key, nb, tgt, sat_lim=sl, conf_budget=cb, cache=progs)
        save_ckpt()

    print("=== [1] Synthesizing H1(m=7, k_lo=7) tables ===", flush=True)
    k5_idx = np.arange(32, dtype=np.int64)
    for b in range(4):
        reg(f"cub5_{b}", k5_idx, 5, (cub5_arr >> b) & 1, sl=4, cb=15000)

    k6_pre = np.arange(64, dtype=np.int64)
    h5_pre_flat = H5_pre.reshape(-1)
    for b in range(3):
        reg(f"Qhi_pre_{b}", k6_pre, 6, ((h5_pre_flat >> 3) >> b) & 1, sl=4, cb=10000)
        reg(f"Rlo_pre_{b}", k6_pre, 6, ((h5_pre_flat & 7) >> b) & 1, sl=4, cb=10000)
    for b in range(3):
        reg(f"Qhi_post_{b}", k5_idx, 5, ((H5_post >> 3) >> b) & 1, sl=4, cb=15000)
        reg(f"Rlo_post_{b}", k5_idx, 5, ((H5_post & 7) >> b) & 1, sl=4, cb=15000)

    # Build BOTH lvl1 (bt=4) and mix12 (bt=4 & bt=5) data to ensure universal validity across ALL 3.13M!
    # Stack all reachable (v7, R, w) rows from BOTH lvl1 and mix12 so ONE progs_m7.json works for BOTH!
    print("\n=== [2] Collecting universal (mix12 + lvl1, bt=4 & bt=5) rows across ALL 3,133,452 inputs ===", flush=True)
    U_tots = []
    for s1 in ([0,0,0,0,1,2,3,4], [0,0,0,1,2,3,4,5]):
        _, v1 = nr_div_line(delta, d, 9, s1, F_shift=4)
        _, v2 = nr_div_line(v1, d, 10, [0,0,0,1,2,3,4,5], F_shift=0)
        U_ = -(v2 + 1) >> 1
        su = (U_ < 0).astype(np.int64)
        Tu = np.where(U_ < 0, ~U_, U_)
        U_tots.append(U_ + h_hw[su, Tu >> 7])

    # Concatenate mix12 (bt=4, bt=5) and lvl1 (bt=4) -> 9.4M samples!
    v7_all, Y_all, sigs_all = [], [], {b: [] for b in range(18, 25)}
    R24_all, R23_all, R22_all, R21_all = [], [], [], []
    for U_tot, bt in ((U_tots[0], 5), (U_tots[0], 4), (U_tots[1], 4)):
        Y_, sigs_, _ = ref_main_w26((1 << 26) + U_tot, d, m, bt=bt)
        R_mod = (U_tot >> 13) & 511
        R24_ = (R_mod - 24 * d) & 511
        R23_ = (R24_ - np.where(sigs_[23] == 0, 1, -1) * 4 * d) & 511
        R22_ = (R23_ - np.where(sigs_[22] == 0, 1, -1) * 2 * d) & 511
        R21_ = (R22_ - np.where(sigs_[21] == 0, 1, -1) * 1 * d) & 511
        v7_all.append(v7)
        Y_all.append(Y_)
        for b in range(18, 25): sigs_all[b].append(sigs_[b])
        R24_all.append(R24_); R23_all.append(R23_); R22_all.append(R22_); R21_all.append(R21_)

    v7_u = np.concatenate(v7_all)
    Y_u = np.concatenate(Y_all)
    sigs_u = {b: np.concatenate(sigs_all[b]) for b in range(18, 25)}
    R24_u = np.concatenate(R24_all)
    R23_u = np.concatenate(R23_all)
    R22_u = np.concatenate(R22_all)
    R21_u = np.concatenate(R21_all)

    # Helper to pack bits: in_wires order = bit 0, bit 1, ...
    def pack(*arrs):
        out = np.zeros_like(v7_u, dtype=np.int64)
        sh = 0
        for a, nb in arrs:
            out |= (a & ((1 << nb) - 1)) << sh
            sh += nb
        return out, sh

    print("\n=== [3] Synthesizing BM_init (9-bit R_top) & early retirements ===", flush=True)
    k_s23b, nb = pack((v7_u, 7), ((R24_u >> 8) & 1, 1))
    reg("s23_bef", k_s23b, nb, sigs_u[23])
    k_s23a, nb = pack((v7_u, 7), ((R23_u >> 8) & 1, 1))
    reg("s23_aft", k_s23a, nb, sigs_u[23])
    k_s22b, nb = pack((v7_u, 7), ((R23_u >> 8) & 1, 1))
    reg("s22_bef", k_s22b, nb, sigs_u[22])
    k_s22a, nb = pack((v7_u, 7), ((R22_u >> 8) & 1, 1))
    reg("s22_aft", k_s22a, nb, sigs_u[22])
    k_s21b, nb = pack((v7_u, 7), ((R22_u >> 8) & 1, 1))
    reg("s21_bef", k_s21b, nb, sigs_u[21])
    k_flip, nb = pack((v7_u, 7), ((R21_u >> 8) & 1, 1))
    reg("flip_21_20", k_flip, nb, sigs_u[21] ^ sigs_u[20])
    k_r20, nb = pack((v7_u, 7), (sigs_u[19], 1))
    reg("ret_sig20", k_r20, nb, sigs_u[20])
    k_r19, nb = pack((v7_u, 7), (sigs_u[18], 1))
    reg("ret_sig19", k_r19, nb, sigs_u[19])

    print("\n=== [4] Synthesizing Peak-35 MAIN->END cascade (w[24..20] + v7[6..1]!) ===", flush=True)
    w = {j: (Y_u >> j) & 1 for j in range(17, 25)}
    k_, nb = pack((v7_u, 7), (w[19], 1))
    reg("w24", k_, nb, w[24])
    reg("w23", k_, nb, w[23])
    k_, nb = pack((v7_u, 6), (w[23], 1), (w[24], 1))
    reg("v6_ret", k_, nb, (v7_u >> 6) & 1)
    k_, nb = pack((v7_u, 6), (w[23], 1), (w[24], 1), (w[19], 1))
    reg("w22", k_, nb, w[22])
    k_, nb = pack((v7_u, 5), (w[22], 1), (w[23], 1), (w[24], 1))
    reg("v5_ret", k_, nb, (v7_u >> 5) & 1)
    k_, nb = pack((v7_u, 5), (w[22], 1), (w[23], 1), (w[24], 1), (w[19], 1))
    reg("w21", k_, nb, w[21])
    k_, nb = pack((v7_u, 4), (w[21], 1), (w[22], 1), (w[23], 1), (w[24], 1))
    reg("v4_ret", k_, nb, (v7_u >> 4) & 1)
    k_, nb = pack((v7_u, 4), (w[21], 1), (w[22], 1), (w[23], 1), (w[24], 1), (w[19], 1))
    reg("w20", k_, nb, w[20])
    # v3_ret uses (v7[0..2], w19..24), v2_ret uses (v7[0..1], w18..24), v1_ret uses (v7[0], w17..24)!
    k_, nb = pack((v7_u, 3), (w[19], 1), (w[20], 1), (w[21], 1), (w[22], 1), (w[23], 1), (w[24], 1))
    reg("v3_ret", k_, nb, (v7_u >> 3) & 1)
    k_, nb = pack((v7_u, 2), (w[18], 1), (w[19], 1), (w[20], 1), (w[21], 1), (w[22], 1), (w[23], 1), (w[24], 1))
    reg("v2_ret", k_, nb, (v7_u >> 2) & 1)
    k_, nb = pack((v7_u, 1), (w[17], 1), (w[18], 1), (w[19], 1), (w[20], 1), (w[21], 1), (w[22], 1), (w[23], 1), (w[24], 1))
    reg("v1_ret", k_, nb, (v7_u >> 1) & 1)

    payload = dict(
        H5_pre=H5_pre.tolist(),
        H5_post=H5_post.tolist(),
        cub5=cub5_arr.tolist(),
        progs=progs,
    )
    with open(OUT_JSON, "w") as f:
        json.dump(payload, f)
    tot_h1 = sum(tree_ands(progs[k_]) for k_ in progs if k_.startswith(("cub5", "Qhi", "Rlo")))
    tot_bm = sum(tree_ands(progs[k_]) for k_ in ("s23_bef","s23_aft","s22_bef","s22_aft","s21_bef","flip_21_20","ret_sig20","ret_sig19"))
    tot_cas = sum(tree_ands(progs[k_]) for k_ in ("w24","w23","v6_ret","w22","v5_ret","w21","v4_ret","w20","v3_ret","v2_ret","v1_ret"))
    print(f"\nALL 35 PROGRAMS SYNTHESIZED & VERIFIED in {time.time()-t_start:.1f}s -> {OUT_JSON}", flush=True)
    print(f"  H1 trees: {tot_h1} ANDs | BM_init: {tot_bm} ANDs | Cascade: {tot_cas} ANDs", flush=True)


if __name__ == "__main__":
    main()
