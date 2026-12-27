"""check_ho_tiny2_c6.py — Verify tiny2(H8') (2 bits!) and exact c_6 recovery on all 447,323 reachable u_P!"""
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
    P_all = np.arange(-(1 << 18), 1 << 18, dtype=np.int64)
    raw_N_all, C_all, Dza_all, Dzb_all, _ = eval_2zone_ho_h4_local(P_all, off=0, za_shift=2)
    sh = 14
    Dza_s = Dza_all + sh
    Dzb_s = Dzb_all - sh

    # 1. Verify T(H8') = (Z6 >> 1) + 13 + tiny2(H8') where tiny2 in [0..3]!
    H8_vals = np.arange(-128, 128, dtype=np.int64)
    idx_e0 = (H8_vals << 11) + (1 << 18)
    T_h8 = np.maximum(-Dzb_s[idx_e0], Dza_s[idx_e0])
    z1 = (H8_vals < 0).astype(np.int64)
    z2 = 1 - ((H8_vals >> 6) & 1)
    z3 = 1 - ((H8_vals >> 5) & 1)
    z4 = 1 - ((H8_vals >> 4) & 1)
    z5 = 1 - ((H8_vals >> 3) & 1)
    z6 = 1 - ((H8_vals >> 2) & 1)
    Z6_hi = z5 + 2*z4 + 4*z3 + 8*z2 + 16*z1  # 0..31!
    tiny2 = T_h8 - Z6_hi - 13
    print(f"tiny2(H8') range: [{tiny2.min()}, {tiny2.max()}] (fits in 2 bits: {tiny2.min() >= 0 and tiny2.max() <= 3})!")
    assert tiny2.min() >= 0 and tiny2.max() <= 3

    X8 = np.array([[((h & 255) >> b) & 1 for b in range(8)] for h in H8_vals], dtype=np.uint8)
    t2_nets = []
    for b in range(2):
        net = _synth_shannon_esop(X8, ((tiny2 >> b) & 1).astype(np.uint8))
        t2_nets.append(net_to_dict(net))
        print(f"  tiny2[{b}]: {len(net.nodes)} ANDs")

    # 2. Check c_6_simple = [L_mid[0..5] < D_za_s(H8, eh6')] on ALL 447,323 reachable u_P!
    xs_all = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, Q, d, delta = norm_root_m(xs_all, m=7)
    f8 = ((k == 8) | (k == 9)).astype(np.int64)
    s1, _ = imodel.div1(Q, delta, rows=17)
    D_div2 = (1 - s1[1]) << 17
    for j in range(2, 18):
        D_div2 = D_div2 + (s1[j] << (18 - j))
    D_div2 = imodel._wrap(D_div2 + (s1[18] ^ f8), 18)
    z2_d, _ = imodel.div2(Q, D_div2, rows=18)
    _, P19 = imodel.quotient(z2_d)
    u_P = np.unique(P19)

    Dza_u = Dza_s[u_P + (1 << 18)]
    c6_t = ((2 * (u_P & 31) + Dza_u) >> 6) & 1
    lo6_p = (2 * (u_P & 31) + Dza_u) & 63
    eh6 = (u_P >> 5) & 63
    eh6_p = (eh6 + c6_t) & 63
    H8 = u_P >> 11
    Dza_g = Dza_s[((H8 << 11) | (eh6_p << 5)) + (1 << 18)]
    c6_simple = (lo6_p < Dza_g).astype(np.int64)
    bad = np.nonzero(c6_simple != c6_t)[0]
    print(f"c6_simple = [lo6' < Dza_s(H8, eh6')] on ALL 447,323 u_P: errors = {len(bad)}")
    if len(bad):
        for i in bad[:10]:
            print(f"  bad P19={u_P[i]} H8={H8[i]} eh6={eh6[i]} eh6'={eh6_p[i]} lo6'={lo6_p[i]} Dza_g={Dza_g[i]} Dza_u={Dza_u[i]} c6_t={c6_t[i]}")
        # Check if ALL bad have eh6' == 0 (i.e. co_0 == 1)!
        print(f"  All bad have eh6'==0? {bool(np.all(eh6_p[bad] == 0))}")
        # Check exact fix: when eh6'==0, compare lo6' < Dza_s(H8, 63) or max(Dza_s(H8,0), Dza_s(H8,63))?
        Dza_63 = Dza_s[((H8 << 11) | (63 << 5)) + (1 << 18)]
        c6_fix = np.where(eh6_p == 0, (lo6_p < np.maximum(Dza_g, Dza_63)).astype(np.int64), c6_simple)
        # Wait: if eh6==0 & c6==0, lo6' = 2*(P&31) + Dza_s(H8,0) >= Dza_s(H8,0)! Could lo6' < Dza_s(H8,63) cause false positive?
        print(f"  c6_fix (eh6'==0 -> max(Dza_0, Dza_63)) errors = {int(np.count_nonzero(c6_fix != c6_t))}!")

    # Save tiny2 into ho_c18_nets.json!
    with open("ho_c18_nets.json") as fp:
        data = json.load(fp)
    data["tiny2_h8"] = t2_nets
    with open("ho_c18_nets.json", "w") as fp:
        json.dump(data, fp, indent=2)
    print("Updated ho_c18_nets.json with tiny2_h8!")


if __name__ == "__main__":
    main()
