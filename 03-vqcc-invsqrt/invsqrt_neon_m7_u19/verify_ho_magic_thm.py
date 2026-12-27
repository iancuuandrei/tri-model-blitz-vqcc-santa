"""verify_ho_magic_thm.py — Verify the 6-bit reversible in-place c_12 theorem:
  q30 ^= [L_1 < max(-Dzb_s(H8'), Dza_s(H8', 0))]  ==>  q30 == EXACT c_12 on ALL 447,323 reachable u_P!
And synthesize tiny BoolNets for T(H8') (6 bits), delta_Dzb(H8) (7 bits), and CUBE_H4 (3 bits)!
"""
from __future__ import annotations

import json, sys
import numpy as np
from compare_q35_champions import MAX_X, norm_root_m
from synth_bool import _synth_shannon_esop
from verify_ho_undo_3m import eval_2zone_ho_h4_local

sys.path.insert(0, "D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
import imodel


def net_to_dict(net):
    return {
        "k": net.k,
        "nodes": [{"ca": n.const_a, "la": list(n.lin_a), "cb": n.const_b, "lb": list(n.lin_b)} for n in net.nodes],
        "out_const": net.out_const,
        "out_lin": list(net.out_lin),
    }


def main():
    xs_all = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, Q, d, delta = norm_root_m(xs_all, m=7)
    f8 = ((k == 8) | (k == 9)).astype(np.int64)
    s1, _ = imodel.div1(Q, delta, rows=17)
    D_div2 = (1 - s1[1]) << 17
    for j in range(2, 18):
        D_div2 = D_div2 + (s1[j] << (18 - j))
    D_div2 = imodel._wrap(D_div2 + (s1[18] ^ f8), 18)
    z2, _ = imodel.div2(Q, D_div2, rows=18)
    _, P19 = imodel.quotient(z2)
    u_P = np.unique(P19)

    P_all = np.arange(-(1 << 18), 1 << 18, dtype=np.int64)
    raw_N_all, C_all, Dza_all, Dzb_all, _ = eval_2zone_ho_h4_local(P_all, off=0, za_shift=2)
    sh = 14
    Dza_s = Dza_all + sh
    Dzb_s = Dzb_all - sh
    idx_e0 = (np.arange(-128, 128, dtype=np.int64) << 11) + (1 << 18)
    Dza_e0 = Dza_s[idx_e0]
    Dzb_e0 = Dzb_s[idx_e0]
    T_h8 = np.maximum(-Dzb_e0, Dza_e0)
    print(f"T(H8') = max(-Dzb_s, Dza_s) range: [{T_h8.min()}, {T_h8.max()}] (< 64: {T_h8.max() < 64})!")

    raw_N = raw_N_all[u_P + (1 << 18)]
    C_val = C_all[u_P + (1 << 18)]
    c12_t = (((2 * (u_P & 2047)) + C_val) >> 12) & 1
    H8_p = raw_N >> 12
    L_out = raw_N & 4095
    # Exact hardware subtraction of B1+B2+B3+B4 (= 4096 + Dzb_s(H8')) with X(q30) before:
    # borrow_sum = number of borrows across B1..B4 = floor((B1+B2+B3+B4 - L_out - 1)/4096) + 1?
    # Exact: L_out - (4096 + Dzb_s) = L_1 - 4096 * borrow_sum where L_1 in [0..4095]!
    # So borrow_sum = (4096 + Dzb_s - L_out + L_1) // 4096 = -(floor((L_out - 4096 - Dzb_s) / 4096))!
    L_1 = (L_out - Dzb_e0[H8_p + 128]) & 4095
    borrow_sum = (4096 + Dzb_e0[H8_p + 128] - L_out + L_1) // 4096
    assert np.all((borrow_sum >= 0) & (borrow_sum <= 2)), f"Unexpected borrow_sum: {np.unique(borrow_sum)}"
    q30_after_sub = 1 ^ (borrow_sum & 1)
    q30_final = q30_after_sub ^ (L_1 < T_h8[H8_p + 128]).astype(np.int64)
    err = int(np.count_nonzero(q30_final != c12_t))
    print(f"*** MAGIC THEOREM CHECK ON ALL 447,323 REACHABLE u_P (ALL 3,133,452 INPUTS): ERRORS = {err}!! ***")
    assert err == 0

    # Also check: what is delta_Dzb(H8) = Dzb_s(H8 + 1) - Dzb_s(H8) on ALL H8 where c_12 == 1?!
    H8_c1 = np.unique((u_P >> 11)[c12_t == 1])
    print(f"H8 values where c_12 == 1: [{H8_c1.min()}, {H8_c1.max()}] ({len(H8_c1)} distinct values)")
    # Note: H8 = 127 never has c_12 == 1 (wr == 0!), so H8 + 1 <= 127!
    delta_dzb = np.zeros(256, dtype=np.int64)
    delta_dzb[:255] = Dzb_e0[1:] - Dzb_e0[:-1]
    print(f"delta_Dzb(H8) range on c_12==1: [{delta_dzb[H8_c1 + 128].min()}, {delta_dzb[H8_c1 + 128].max()}]")

    # Synthesize T(H8') (6 bits on 8-bit H8'), and check BoolNet sizes!
    H8_vals = np.arange(-128, 128, dtype=np.int64)
    X8 = np.array([[((h & 255) >> b) & 1 for b in range(8)] for h in H8_vals], dtype=np.uint8)
    # Only care about H8' values actually reached by H8_p!
    care_p = np.isin(H8_vals, np.unique(H8_p))
    print(f"\n=== T(H8') 6-bit BoolNet (care={int(np.sum(care_p))}/256) ===")
    t_nets = []
    tot_t = 0
    for b in range(6):
        yb = ((T_h8 >> b) & 1).astype(np.uint8)
        net = _synth_shannon_esop(X8[care_p], yb[care_p])
        t_nets.append(net_to_dict(net))
        tot_t += len(net.nodes)
        print(f"  T[{b}]: {len(net.nodes)} ANDs")
    print(f"  TOTAL T(H8') ANDs: {tot_t}")

    # Synthesize delta_Dzb(H8) (7-bit signed mod 128 on H8_c1!)
    care_c1 = np.isin(H8_vals, H8_c1)
    # Wait: delta_Dzb in [-32, +32] -> 7-bit signed (-64..63), add +32 -> unsigned 0..64 (7 bits)!
    # Even better: add +64 -> unsigned [32, 96], or signed two's complement mod 128 (7 bits)!
    d_signed7 = delta_dzb & 127
    print(f"\n=== delta_Dzb(H8) 7-bit signed BoolNet (care={int(np.sum(care_c1))}/256) ===")
    d_nets = []
    tot_d = 0
    for b in range(7):
        yb = ((d_signed7 >> b) & 1).astype(np.uint8)
        net = _synth_shannon_esop(X8[care_c1], yb[care_c1])
        d_nets.append(net_to_dict(net))
        tot_d += len(net.nodes)
        print(f"  d[{b}]: {len(net.nodes)} ANDs")
    print(f"  TOTAL delta_Dzb(H8) ANDs: {tot_d}")

    # Also check: what is Dzb_s(H8+1) - Dzb_s(H8) ALGEBRAICALLY?!
    # Since Dzb_s(H8) = 2002 - A_zb(H8) + cube(H4), A_zb(H8) is quadratic in H8!
    # Wait: H8 is an 8-bit integer, so Dzb_s(H8+1) - Dzb_s(H8) is almost -2*H8/8 = -H8/4 (linear!!)!
    # Check how close delta_Dzb(H8) is to a linear function of H8:
    lin_est = -(H8_vals >> 2)
    resid = delta_dzb[care_c1] - lin_est[care_c1]
    print(f"  Algebraic check: delta_Dzb - (-(H8>>2)) range = [{resid.min()}, {resid.max()}]!")

    # Synthesize CUBE_H4 (3 bits on 4 inputs H4)
    from design_ho_c18_exact import CUBE_H4
    X4 = np.array([[(v >> b) & 1 for b in range(4)] for v in range(16)], dtype=np.uint8)
    c_nets = [net_to_dict(_synth_shannon_esop(X4, ((CUBE_H4 >> b) & 1).astype(np.uint8))) for b in range(3)]

    with open("ho_c18_nets.json", "w") as fp:
        json.dump({"cube_h4": c_nets, "T_h8": t_nets, "delta_dzb": d_nets}, fp, indent=2)
    print("Saved ho_c18_nets.json!")


if __name__ == "__main__":
    main()
