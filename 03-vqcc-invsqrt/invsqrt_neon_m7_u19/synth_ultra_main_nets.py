"""synth_ultra_main_nets.py — Re-synthesize ultra-compact MAIN & END BoolNets using ALL available live wires
(incl. f22_framed for t=16..14, y7+y8 for y6_retire & y3..y5_end, and full y[3..27] for ret_v4)!
Updates main_bool_nets.json ONLY when strictly fewer AND nodes are found and 100% verified on all reachable patterns!
"""
from __future__ import annotations

import json
import os
import sys
import time
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
import imodel
from compare_q35_champions import MAX_X, norm_root_m
from verify_ho_c18_h4_3m import eval_2zone_ho_h4
from synth_bool import BoolNet, _synth_shannon_esop, load_bool_net


def save_net(net: BoolNet, in_names):
    return {
        "k": net.k,
        "in_names": list(in_names),
        "nodes": [{"ca": nd.const_a, "la": list(nd.lin_a), "cb": nd.const_b, "lb": list(nd.lin_b)} for nd in net.nodes],
        "out_const": net.out_const,
        "out_lin": list(net.out_lin),
    }


def synth_best(X: np.ndarray, y: np.ndarray, names, label: str):
    """Deduplicate (X, y), check consistency, synthesize minimal Shannon-XOR net, prune unused inputs."""
    # Pack rows of X into tuples/uint64 for fast deduplication!
    N, k = X.shape
    assert k <= 60
    keys = np.zeros(N, dtype=np.uint64)
    for i in range(k):
        keys |= X[:, i].astype(np.uint64) << np.uint64(i)
    uk, idx = np.unique(keys, return_index=True)
    # Check 0 conflicts!
    # Verify y is unique per key:
    order = np.argsort(keys)
    ks = keys[order]
    ys = y[order]
    diff_k = np.concatenate([[True], ks[1:] != ks[:-1]])
    starts = np.nonzero(diff_k)[0]
    ends = np.concatenate([starts[1:], [N]])
    # Check if y has any variation within same key:
    # Fast vectorized check: compare ys with ys[starts] repeated!
    reps = np.repeat(ys[starts], ends - starts)
    conflicts = int(np.count_nonzero(ys != reps))
    if conflicts > 0:
        print(f"  [{label}] INFEASIBLE: {conflicts} conflicting rows (k={k}, unique={len(uk)})")
        return None
    Xu = X[idx].astype(np.uint8)
    yu = y[idx].astype(np.uint8)
    # Prune irrelevant columns via greedy check!
    active = list(range(k))
    # First run synth directly on all active (or subset):
    net = _synth_shannon_esop(Xu, yu)
    assert np.array_equal(net.eval(Xu), yu)
    # Remap to only variables actually used in net!
    used = set(j for j in net.out_lin if j < k)
    for nd in net.nodes:
        for j in nd.lin_a + nd.lin_b:
            if j < k: used.add(j)
    used_sorted = sorted(used)
    vmap = {old: new for new, old in enumerate(used_sorted)}
    k_new = len(used_sorted)
    from synth_bool import BoolNode
    new_nodes = []
    for nd in net.nodes:
        la = tuple(vmap[j] if j < k else (k_new + (j - k)) for j in nd.lin_a)
        lb = tuple(vmap[j] if j < k else (k_new + (j - k)) for j in nd.lin_b)
        new_nodes.append(BoolNode(nd.const_a, la, nd.const_b, lb))
    ol = tuple(vmap[j] if j < k else (k_new + (j - k)) for j in net.out_lin)
    net_c = BoolNet(k=k_new, nodes=new_nodes, out_const=net.out_const, out_lin=ol)
    in_names_c = [names[i] for i in used_sorted]
    assert np.array_equal(net_c.eval(X[:, used_sorted].astype(np.uint8)), y.astype(np.uint8))
    print(f"  [{label}] OK: {len(uk)} patterns -> {len(net_c.nodes)} ANDs, k={k_new} {in_names_c}")
    return net_c, in_names_c


def main():
    t0 = time.perf_counter()
    # Check ALL 3,133,452 inputs!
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
    y_m, V_rem = imodel.main_div(Q, N20, tail=7, top=18)
    print(f"Computed exact 3.13M MAIN traces in {time.perf_counter()-t0:.1f}s")

    # Also compute exact FIELD[20..23] at pre16, pre15, pre14, post14!
    # At start of MAIN: V = (1<<27) + N20 (24-bit wrap FIELD = N20 mod 2^24).
    # After t=18, 17: V_pre16 = (1<<27) + N20 - 3*d*(1<<17) = ... FIELD = (N20 + (253 - 6*v7)<<17) & ((1<<24)-1)!
    V16 = (N20 + ((253 - 6 * v7) << 17)) & ((1 << 24) - 1)
    # Row t=16: framed by y3 (FIELD[14..22] ^= ~y3 -> add d<<16 mod 2^24, unframed? In stage_bm.py, FIELD[14..22] stays framed!)
    # Check exact stage_bm.py differential framing:
    #   Before t=16: FIELD[14..22] ^= (1 ^ y3); then FIELD[16..23] += (d << 16) mod 2^24 (Wait: add_16 is [1, v0..v6] = 8 bits on 16..23!)
    def _frame(V_arr, bit_y):
        mask = ((1 << 23) - (1 << 14))
        return np.where(bit_y == 0, V_arr ^ mask, V_arr)

    F_pre16 = V16
    F_in16 = _frame(F_pre16, y_m[3])
    # add_16: FIELD[16..23] += (1 + 2*v7) mod 256 (note d = 257 + 2*v7, mod 256 is 1 + 2*v7!)
    hi8 = ((F_in16 >> 16) + (1 + 2 * v7)) & 255
    F_pre15 = (F_in16 & ((1 << 16) - 1)) | (hi8 << 16)

    # Flip framing by y3^y4:
    mask14_22 = ((1 << 23) - (1 << 14))
    F_in15 = np.where((y_m[3] ^ y_m[4]) == 1, F_pre15 ^ mask14_22, F_pre15)
    hi9 = ((F_in15 >> 15) + d) & 511
    F_pre14 = (F_in15 & ((1 << 15) - 1)) | (hi9 << 15)

    F_in14 = np.where((y_m[4] ^ y_m[5]) == 1, F_pre14 ^ mask14_22, F_pre14)
    # Row t=14: FIELD[14..22] += d, top carry XORs into FIELD[23]!
    lo9 = (F_in14 >> 14) & 511
    s14 = lo9 + d
    c14 = (s14 >> 9) & 1
    F_post14 = (F_in14 & ((1 << 14) - 1)) | ((s14 & 511) << 14) | ((((F_in14 >> 23) & 1) ^ c14) << 23)
    assert np.array_equal((F_post14 >> 23) & 1, y_m[6]), "F_post14 bit 23 != y6!"

    # Now build candidate feature tables and synthesize MINIMAL nets!
    v_cols = [((v7 >> i) & 1) for i in range(7)]

    base_dir = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_m7_u19"
    with open(os.path.join(base_dir, "main_bool_nets.json")) as fp:
        old_nets = json.load(fp)
    new_nets = dict(old_nets)

    def try_update(key: str, cols, names, target_y):
        X = np.column_stack(cols)
        res = synth_best(X, target_y, names, key)
        if res is not None:
            net, in_names = res
            old_n = len(old_nets[key]["nodes"]) if key in old_nets else 999
            if len(net.nodes) < old_n:
                print(f"    >>> IMPROVED {key}: {old_n} -> {len(net.nodes)} ANDs!")
                new_nets[key] = save_net(net, in_names)

    # 1. y3_pre16, y3_xor_y4_pre15, y4_xor_y5_pre14, y5_post14 — try with f22, f23 (and v0..v6)!
    # Wait: test subset v3..v6 + f22 + f23 AND v2..v6 + f22 + f23 AND v0..v6 + f21 + f22 + f23!
    print("\n--- Testing MAIN early framing nets (with f22, f23) ---")
    try_update("y3_pre16", v_cols[2:7] + [(F_pre16 >> 22) & 1, (F_pre16 >> 23) & 1], ["v2","v3","v4","v5","v6","f22","f23"], y_m[3])
    try_update("y3_xor_y4_pre15", v_cols[2:7] + [(F_pre15 >> 22) & 1, (F_pre15 >> 23) & 1], ["v2","v3","v4","v5","v6","f22","f23"], y_m[3] ^ y_m[4])
    try_update("y4_xor_y5_pre14", v_cols[2:7] + [(F_pre14 >> 22) & 1, (F_pre14 >> 23) & 1], ["v2","v3","v4","v5","v6","f22","f23"], y_m[4] ^ y_m[5])
    try_update("y5_post14", v_cols[1:7] + [(F_post14 >> 21) & 1, (F_post14 >> 22) & 1, (F_post14 >> 23) & 1], ["v1","v2","v3","v4","v5","v6","f21","f22","f23"], y_m[5])
    # Also test y5_post14 with ONLY v2..v6 + f22 + f23!
    synth_best(np.column_stack(v_cols[2:7] + [(F_post14 >> 22) & 1, (F_post14 >> 23) & 1]), y_m[5], ["v2","v3","v4","v5","v6","f22","f23"], "y5_post14_v26_f22_23")

    # 2. y6_from_v7_y78: give it v0..v6 + y7 + y8 + y9!
    print("\n--- Testing y6_from_v7_y78 (with y7, y8, y9) ---")
    try_update("y6_from_v7_y78", v_cols + [y_m[7], y_m[8]], ["v0","v1","v2","v3","v4","v5","v6","y7","y8"], y_m[6])
    synth_best(np.column_stack(v_cols + [y_m[8]]), y_m[6], ["v0","v1","v2","v3","v4","v5","v6","y8"], "y6_from_v7_y8_only")
    synth_best(np.column_stack(v_cols + [y_m[7], y_m[8], y_m[9]]), y_m[6], ["v0","v1","v2","v3","v4","v5","v6","y7","y8","y9"], "y6_from_v7_y789")

    # 3. y3_end, y4_end, y5_end_nov6, ret_v4 (with y6, y7, y8, y9!):
    print("\n--- Testing END y3, y4, y5, ret_v4 ---")
    try_update("y3_end", v_cols[2:7] + [y_m[6], y_m[7], y_m[8]], ["v2","v3","v4","v5","v6","y6","y7","y8"], y_m[3])
    try_update("y4_end", v_cols[1:7] + [y_m[3], y_m[6], y_m[7], y_m[8]], ["v1","v2","v3","v4","v5","v6","y3","y6","y7","y8"], y_m[4])
    try_update("y5_end_nov6", v_cols[0:6] + [y_m[3], y_m[4], y_m[6], y_m[7], y_m[8]], ["v0","v1","v2","v3","v4","v5","y3","y4","y6","y7","y8"], y_m[5])
    try_update("ret_v4", v_cols[0:4] + [y_m[3], y_m[4], y_m[5], y_m[6], y_m[7], y_m[8], y_m[9]], ["v0","v1","v2","v3","y3","y4","y5","y6","y7","y8","y9"], v_cols[4])

    out_p = os.path.join(base_dir, "main_bool_nets_v2.json")
    with open(out_p, "w") as fp:
        json.dump(new_nets, fp, indent=2)
    print(f"\nSaved {out_p} in {time.perf_counter()-t0:.1f}s!")


if __name__ == "__main__":
    main()
