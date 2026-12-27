"""_finish_ho_v2_nets.py — Add exact `h1_post` (using U7=l6!), `h2_post`, `b_neg_pre`, `b_neg_post`
to `ho_t12_v2_nets.json` (verified over ALL 3,133,452 inputs!).
"""
import gc, json, os, sys, time
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
import imodel
from compare_q35_champions import MAX_X, norm_root_m
from fit_t12_angles_and_clfs import eval_t8_cr
from _synth_ho_v2_and_y5 import _synth_best


def main():
    t0 = time.perf_counter()
    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, Q, d, delta = norm_root_m(xs, m=7)
    f8 = ((k == 8) | (k == 9)).astype(np.int64)
    s1, _ = imodel.div1(Q, delta, rows=17)
    D_div2 = (1 - s1[1]) << 17
    for j in range(2, 18): D_div2 = D_div2 + (s1[j] << (18 - j))
    D_div2 = imodel._wrap(D_div2 + (s1[18] ^ f8), 18)
    z2, _ = imodel.div2(Q, D_div2, rows=18)
    _, P19 = imodel.quotient(z2)
    del s1, z2, D_div2; gc.collect()

    Cp = eval_t8_cr(P19, S_cut=14, cube_bits=5, off=-2)
    Pu = P19 & ((1 << 19) - 1)
    P_new = (Pu + (Cp >> 1)) & ((1 << 19) - 1)
    L_new = P_new & 127
    T_old = (Pu >> 7) & 4095
    T_new = (P_new >> 7) & 4095
    H_add = ((T_new - T_old + 2048) & 4095) - 2048
    assert int(H_add.min()) == -1 and int(H_add.max()) == 8

    h0 = (H_add & 1).astype(np.uint8)
    h1 = ((H_add >> 1) & 1).astype(np.uint8)
    h2 = ((H_add >> 2) & 1).astype(np.uint8)
    b_neg = (H_add == -1).astype(np.uint8)
    assert np.array_equal(b_neg, (((H_add >> 3) & 1) & h1).astype(np.uint8))

    p_json = os.path.join(BASE, "ho_t12_v2_nets.json")
    out_nets = json.load(open(p_json))

    # h2_post(T_new[7..11], h0, h1)
    for lo_b in (7, 6):
        X = np.column_stack([((T_new >> b) & 1) for b in range(lo_b, 12)] + [h0, h1]).astype(np.uint8)
        nm = [f"tn{b}" for b in range(lo_b, 12)] + ["h0", "h1"]
        net = _synth_best(X, h2, nm, f"h2_post(T{lo_b}..11)", try_sat_max=5)
        if net is not None:
            out_nets["h2_post"] = net; break

    # b_neg_pre & b_neg_post
    for tag, Tr, pref in [("b_neg_pre", T_old, "to"), ("b_neg_post", T_new, "tn")]:
        for lo_b in (7, 6):
            X = np.column_stack([((Tr >> b) & 1) for b in range(lo_b, 12)] + [h0, h1]).astype(np.uint8)
            nm = [f"{pref}{b}" for b in range(lo_b, 12)] + ["h0", "h1"]
            net = _synth_best(X, b_neg, nm, f"{tag}(T{lo_b}..11)", try_sat_max=4)
            if net is not None:
                out_nets[tag] = net; break

    # h1_post WITH U7 = L_new[6] (and fallback with T_new[6] / L_new[5] if needed)!
    cands = [
        ([7,8,9,10,11], [6]),
        ([6,7,8,9,10,11], [6]),
        ([7,8,9,10,11], [5,6]),
        ([6,7,8,9,10,11], [5,6]),
        ([5,6,7,8,9,10,11], [6]),
    ]
    for tb, lb in cands:
        X = np.column_stack([((T_new >> b) & 1) for b in tb] + [((L_new >> b) & 1) for b in lb] + [h0]).astype(np.uint8)
        nm = [f"tn{b}" for b in tb] + [f"l{b}" for b in lb] + ["h0"]
        net = _synth_best(X, h1, nm, f"h1_post(T{tb[0]}..11,L{lb})", try_sat_max=5)
        if net is not None:
            out_nets["h1_post"] = net; break
    assert "h1_post" in out_nets, "h1_post not found!"

    with open(p_json, "w") as fp:
        json.dump(out_nets, fp, indent=2)
    print(f"Updated ho_t12_v2_nets.json cleanly in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
