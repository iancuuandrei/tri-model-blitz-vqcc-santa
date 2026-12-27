"""synth_ho_t12_nets_v2.py — Synthesize SAT-minimal single-side DAG nets for T12 Parity-Slot HO:
  - `CR S=13 H4 off=-4` (33r = 56.8M, C_rot = 236.1; ultra-cheap 4-AND H4 cube!)
  - `CR S=14 H5 off=-2` (33r = 110.1M, C_rot = 231.7; -4.4 Tof-eq on rotations!)
Computes exact SAT-minimal `c2(Hf3, c0, c1)`, `c3(Hf3, c0, c1)` (PRE+POST identical!),
`b_neg(Hf3, c1)` check, and `c1_undo(Hf5, U7, c0)` (checking split on Hf6, Hf5, U7, c0 + Depth-2!),
plus exact H4 cube nets `c_pos_h4[0..2]` (3in -> 1/1/2 ANDs!), saving to `ho_t12_nets.json`!
"""
from __future__ import annotations

import json
import os
import time
import numpy as np

from sat_mc_synth import synth_mc_exact
from synth_bool import _synth_shannon_esop
from synth_hard_nets import combine_split_nets, split_tt_on_var, verify_net_tt


def eval_t8_cr(P: np.ndarray, S_cut: int, cube_bits: int, off: int):
    Pu = P & ((1 << 19) - 1)
    z = [None, ((Pu >> 18) & 1).astype(np.int64)]
    for j in range(2, 13):
        z.append((1 - ((Pu >> (19 - j)) & 1)).astype(np.int64))
    N0 = (2 * P) & ((1 << 20) - 1)
    T0 = (N0 >> 8) & 1
    acc2 = np.zeros_like(P, dtype=np.int64)
    sum_w2 = 0
    for i in range(1, 13):
        for j in range(i + 1, 13):
            if i + j <= S_cut:
                w2 = 1 << (14 - i - j)
                acc2 += (1 - (z[i] ^ z[j])) * w2
                sum_w2 += w2
    sh = 19 - cube_bits
    Hc = P >> sh
    Bc = (Hc << sh) + (1 << (sh - 1))
    cube_v = np.floor((Bc.astype(np.float64) ** 3) / (2.0 ** 51) + 0.5).astype(np.int64)
    C = ((4096 - sum_w2 + acc2 + 1) >> 1) + cube_v + off
    return (C & ~1) | T0


def pack_net(net) -> dict:
    return {
        "k": net.k,
        "nodes": [{"ca": nd.const_a, "la": list(nd.lin_a), "cb": nd.const_b, "lb": list(nd.lin_b)} for nd in net.nodes],
        "out_const": net.out_const,
        "out_lin": list(net.out_lin),
    }


def make_tt(X: np.ndarray, y: np.ndarray):
    k = X.shape[1]
    keys = np.zeros(len(y), dtype=np.int64)
    for i in range(k):
        keys |= (X[:, i].astype(np.int64) << i)
    ord_k = np.argsort(keys)
    ks, ys = keys[ord_k], y[ord_k]
    if np.any((ks[1:] == ks[:-1]) & (ys[1:] != ys[:-1])):
        return None
    uk, uidx = np.unique(keys, return_index=True)
    tt = [-1] * (1 << k)
    for kk, ii in zip(uk, uidx):
        tt[int(kk)] = int(y[ii])
    return tt


def synth_best(name: str, k: int, tt: list, max_t: int = 6, tmo: float = 8.0) -> dict:
    for t in range(0, max_t + 1):
        t0 = time.perf_counter()
        res = synth_mc_exact(k, tt, t, timeout_s=tmo, single_side=True)
        if res is not None:
            print(f"    SAT {name:18s}: EXACT {t:2d} ANDs ({time.perf_counter()-t0:.1f}s)!", flush=True)
            return res
    rows = [(i, v) for i, v in enumerate(tt) if v in (0, 1)]
    X = np.array([[(i >> j) & 1 for j in range(k)] for i, _ in rows], dtype=np.uint8)
    y = np.array([v for _, v in rows], dtype=np.uint8)
    net = _synth_shannon_esop(X, y)
    print(f"    SHA {name:18s}: {len(net.nodes):2d} ANDs (fallback)", flush=True)
    return pack_net(net)


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    uP = np.load(os.path.join(base, "_cache_uP_c18.npy"))
    N0 = (2 * uP) & ((1 << 20) - 1)
    L = N0 & 255
    s_t = (N0 >> 19) & 1
    Hf_pre = ((N0 >> 12) & 127) ^ (s_t * 127)

    # H4 exact odd cube table: f in 0..7 -> Bc = (f + 0.5) * 2^15 -> round(Bc^3 / 2^51)
    f3 = np.arange(8, dtype=np.int64)
    Bc_pos = (f3 << 15) + (1 << 14)
    c_pos_h4 = np.floor((Bc_pos.astype(np.float64) ** 3) / (2.0 ** 51) + 0.5).astype(np.int64)
    c_neg_h4 = np.floor(((-Bc_pos).astype(np.float64) ** 3) / (2.0 ** 51) + 0.5).astype(np.int64)
    assert np.array_equal(c_neg_h4, -c_pos_h4)
    print(f"H4 c_pos = {c_pos_h4.tolist()} (exact odd!)", flush=True)
    X3 = np.array([[(i >> b) & 1 for b in range(3)] for i in range(8)], dtype=np.uint8)
    h4_nets = []
    for b in range(3):
        yb = ((c_pos_h4 >> b) & 1).astype(np.uint8)
        tt = [int(v) for v in yb]
        h4_nets.append(synth_best(f"h4_cpos[{b}]", 3, tt, max_t=3, tmo=3.0))

    results = {"c_pos_h4": h4_nets}

    for Sc, cb, off in [(13, 4, -4), (14, 5, -2)]:
        key = f"cr_s{Sc}_h{cb}_off{off}"
        print(f"\n=== {key} ===", flush=True)
        Cp = eval_t8_cr(uP, Sc, cb, off)
        c = (L + Cp) >> 8
        c_sh = c + 4
        assert c_sh.min() >= 3 and c_sh.max() <= 12
        U = (N0 + Cp) & ((1 << 20) - 1)
        s_u = (U >> 19) & 1
        Hf_post = ((U >> 12) & 127) ^ (s_u * 127)
        c0 = (c_sh & 1).astype(np.uint8)
        c1 = ((c_sh >> 1) & 1).astype(np.uint8)
        c2 = ((c_sh >> 2) & 1).astype(np.uint8)
        c3 = ((c_sh >> 3) & 1).astype(np.uint8)
        U7 = ((U >> 7) & 1).astype(np.uint8)

        # Verify b_neg == (~Hf[6]) & (~Hf[5]) & (~Hf[4]) & c1 on BOTH Hf_pre AND Hf_post!
        b_neg_true = (c == -1).astype(np.uint8)
        b_neg_pre = (((Hf_pre >> 4) == 0) & (c1 == 1)).astype(np.uint8)
        b_neg_post = (((Hf_post >> 4) == 0) & (c1 == 1)).astype(np.uint8)
        print(f"  b_neg check: pre_mis={int(np.count_nonzero(b_neg_pre!=b_neg_true))}, post_mis={int(np.count_nonzero(b_neg_post!=b_neg_true))}", flush=True)

        # Upper lift c2, c3 (5 inputs: Hf[4,5,6], c0, c1) PRE+POST identical!
        X_pre = np.column_stack([((Hf_pre >> (4 + i)) & 1) for i in range(3)] + [c0, c1]).astype(np.uint8)
        X_post = np.column_stack([((Hf_post >> (4 + i)) & 1) for i in range(3)] + [c0, c1]).astype(np.uint8)
        X_both = np.vstack([X_pre, X_post])
        tt_c2 = make_tt(X_both, np.concatenate([c2, c2]))
        tt_c3 = make_tt(X_both, np.concatenate([c3, c3]))
        assert tt_c2 is not None and tt_c3 is not None
        net_c2 = synth_best("c2(Hf3,c0,c1)", 5, tt_c2, max_t=5, tmo=6.0)
        net_c3 = synth_best("c3(Hf3,c0,c1)", 5, tt_c3, max_t=5, tmo=6.0)

        # c1_undo (7 inputs: Hf_post[2,3,4,5,6], U7, c0):
        # First check exact c1 ^ c0 too (sometimes 2-3 fewer ANDs!!)!
        X_c1 = np.column_stack([((Hf_post >> (2 + i)) & 1) for i in range(5)] + [U7, c0]).astype(np.uint8)
        tt_c1 = make_tt(X_c1, c1)
        assert tt_c1 is not None
        best_c1 = None
        for vi, vnm in [(4, "Hf6"), (3, "Hf5"), (5, "U7"), (6, "c0")]:
            a0, a1 = split_tt_on_var(7, tt_c1, vi)
            m0 = synth_best(f"c1_{vnm}=0", 6, a0, max_t=6, tmo=6.0)
            m1 = synth_best(f"c1_{vnm}=1", 6, a1, max_t=6, tmo=6.0)
            cb_n = combine_split_nets(7, vi, m0, m1)
            verify_net_tt(cb_n, tt_c1)
            print(f"    SPLIT {vnm}: {len(m0['nodes'])}+{len(m1['nodes'])}+1 = {len(cb_n['nodes'])} ANDs!", flush=True)
            if best_c1 is None or len(cb_n["nodes"]) < len(best_c1["nodes"]):
                best_c1 = cb_n

        # Also check computing c1_base(Hf_post[2..6]) + delta_c1(Hf_post[2..6], U7, c0)!
        # WAIT: print how many Hf5 bins depend on U7 or c0!
        results[key] = {
            "c2": net_c2,
            "c3": net_c3,
            "c1_undo": best_c1,
            "b_neg_exact": bool(np.array_equal(b_neg_pre, b_neg_true) and np.array_equal(b_neg_post, b_neg_true)),
        }

    out_p = os.path.join(base, "ho_t12_nets.json")
    with open(out_p, "w") as fp:
        json.dump(results, fp, indent=2)
    print(f"\nSaved {out_p}!", flush=True)


if __name__ == "__main__":
    main()
