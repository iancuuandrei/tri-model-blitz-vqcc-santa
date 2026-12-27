"""synth_ho_t12_nets.py —
  1. Check `CR S=13 H4`, `CR S=13 H5`, `CR S=14 H5` with `off` making `C' >= 0` (`c in [0..8]` strictly -> ZERO `-4` lift bias!)
     AND compare against `CR S=13 H4 off=-4` / `CR S=14 H5 off=-2` on 3.13M LP!
  2. Synthesize SAT-minimal (CaDiCaL) single-side-DAG nets for:
       - `c2(Hf[3b], c0, c1)` and `c3(Hf[3b], c0, c1)` (PRE+POST identical!)
       - `c1_undo(Hf_post[5b], U7, c0)` (depth-2 or minimal single-side!)
       - `H4` / `H5` cube nets!
     Saves best verified nets to `ho_t12_nets.json`!
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
import numpy as np

sys.path.insert(0, "/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
import imodel
from compare_q35_champions import MAX_X, norm_root_m
from check_dd_t12_fast import eval_t8_cr
from sat_mc_synth import synth_mc_exact
from synth_bool import _synth_shannon_esop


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


def synth_best(name: str, k: int, tt: list, max_t: int = 8, tmo: float = 10.0) -> dict:
    for t in range(0, max_t + 1):
        t0 = time.perf_counter()
        res = synth_mc_exact(k, tt, t, timeout_s=tmo, single_side=True)
        if res is not None:
            print(f"    SAT {name:16s}: EXACT {t:2d} ANDs ({time.perf_counter()-t0:.1f}s)!", flush=True)
            return res
    # Fallback Shannon
    rows = [(i, v) for i, v in enumerate(tt) if v in (0, 1)]
    X = np.array([[(i >> j) & 1 for j in range(k)] for i, _ in rows], dtype=np.uint8)
    y = np.array([v for _, v in rows], dtype=np.uint8)
    net = _synth_shannon_esop(X, y)
    print(f"    SHA {name:16s}: {len(net.nodes):2d} ANDs (fallback)", flush=True)
    return pack_net(net)


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    uP = np.load(os.path.join(base, "_cache_uP_c18.npy"))
    N0 = (2 * uP) & ((1 << 20) - 1)
    L = N0 & 255
    s_t = (N0 >> 19) & 1
    Hf_pre = ((N0 >> 12) & 127) ^ (s_t * 127)

    print("=== 1. CHECK C' >= 0 (c in [0..8] STRICTLY!) FOR CONT-ROOT T12 ===", flush=True)
    cands = []
    for Sc, cb in [(13, 4), (13, 5), (14, 5)]:
        for off in (-4, -2, 0, 2):
            Cp = eval_t8_cr(uP, Sc, cb, off)
            raw = 2 * uP + Cp
            wr = int(np.count_nonzero((raw < -(1 << 19)) | (raw >= (1 << 19))))
            coll = len(uP) - len(np.unique(raw))
            c = (L + Cp) >> 8
            U = (N0 + Cp) & ((1 << 20) - 1)
            s_u = (U >> 19) & 1
            Hf_post = ((U >> 12) & 127) ^ (s_u * 127)
            c0 = c & 1
            c1 = (c >> 1) & 1
            U7 = (U >> 7) & 1
            # Check if c >= 0 AND pre+post upper lift (k_top=3) works!
            ok_pos = (c.min() >= 0 and c.max() <= 8)
            ok_up = False
            if ok_pos:
                X_pre = np.column_stack([((Hf_pre >> (4 + i)) & 1) for i in range(3)] + [c0, c1]).astype(np.uint8)
                X_post = np.column_stack([((Hf_post >> (4 + i)) & 1) for i in range(3)] + [c0, c1]).astype(np.uint8)
                X_both = np.vstack([X_pre, X_post])
                t2 = make_tt(X_both, np.concatenate([(c >> 2) & 1, (c >> 2) & 1]).astype(np.uint8))
                t3 = make_tt(X_both, np.concatenate([(c >> 3) & 1, (c >> 3) & 1]).astype(np.uint8))
                ok_up = (t2 is not None and t3 is not None)
            print(f"  CR S={Sc} H{cb} off={off:+d}: C'=[{Cp.min():+d},{Cp.max()}] c=[{c.min()},{c.max()}] wr={wr} coll={coll} pos={int(ok_pos)} up3={int(ok_up)}", flush=True)
            if wr == 0 and coll == 0 and ok_pos and ok_up:
                cands.append((Sc, cb, off))

    # Synthesize SAT-minimal c2, c3, and c1_undo for the cleanest C'>=0 candidate(s)!
    print("\n=== 2. SAT-MINIMAL LIFT NETS FOR C' >= 0 CANDIDATES ===", flush=True)
    # Focus on (13, 4, 0) [cheapest HO!] and (13, 5, 0) [higher LP margin!]
    results = {}
    for Sc, cb, off in cands:
        if (Sc, cb) not in ((13, 4), (13, 5)):
            continue
        key = f"cr_s{Sc}_h{cb}_off{off}"
        print(f"\n--- {key} ---", flush=True)
        Cp = eval_t8_cr(uP, Sc, cb, off)
        c = (L + Cp) >> 8
        U = (N0 + Cp) & ((1 << 20) - 1)
        s_u = (U >> 19) & 1
        Hf_post = ((U >> 12) & 127) ^ (s_u * 127)
        c0 = (c & 1).astype(np.uint8)
        c1 = ((c >> 1) & 1).astype(np.uint8)
        c2 = ((c >> 2) & 1).astype(np.uint8)
        c3 = ((c >> 3) & 1).astype(np.uint8)
        U7 = ((U >> 7) & 1).astype(np.uint8)

        X_pre = np.column_stack([((Hf_pre >> (4 + i)) & 1) for i in range(3)] + [c0, c1]).astype(np.uint8)
        X_post = np.column_stack([((Hf_post >> (4 + i)) & 1) for i in range(3)] + [c0, c1]).astype(np.uint8)
        X_both = np.vstack([X_pre, X_post])
        tt_c2 = make_tt(X_both, np.concatenate([c2, c2]))
        tt_c3 = make_tt(X_both, np.concatenate([c3, c3]))
        net_c2 = synth_best("c2(Hf3,c0,c1)", 5, tt_c2, max_t=5, tmo=8.0)
        net_c3 = synth_best("c3(Hf3,c0,c1)", 5, tt_c3, max_t=5, tmo=8.0)

        # Now c1_undo: check minimal k_top (4 or 5) on (Hf_post[top k], U7, c0)!
        X_c1 = np.column_stack([((Hf_post >> (2 + i)) & 1) for i in range(5)] + [U7, c0]).astype(np.uint8)
        tt_c1 = make_tt(X_c1, c1)
        assert tt_c1 is not None
        # Also test splitting c1 on Hf_post[6] (MSB of Hf_post!) -> two 6-input halves (super fast SAT!!)!
        from synth_hard_nets import split_tt_on_var, combine_split_nets, verify_net_tt
        tt0, tt1 = split_tt_on_var(7, tt_c1, 4)  # var 4 is Hf_post[6] (MSB)!
        n0 = synth_best("c1_h6=0", 6, tt0, max_t=7, tmo=12.0)
        n1 = synth_best("c1_h6=1", 6, tt1, max_t=7, tmo=12.0)
        net_c1 = combine_split_nets(7, 4, n0, n1)
        verify_net_tt(net_c1, tt_c1)
        print(f"    COMBINED c1_undo (split Hf6): {len(net_c1['nodes'])} ANDs!", flush=True)

        # Also try splitting on c0 (var 6) or Hf_post[5] (var 3)!
        for vi, vnm in [(6, "c0"), (3, "Hf5"), (5, "U7")]:
            a0, a1 = split_tt_on_var(7, tt_c1, vi)
            m0 = synth_best(f"c1_{vnm}=0", 6, a0, max_t=6, tmo=8.0)
            m1 = synth_best(f"c1_{vnm}=1", 6, a1, max_t=6, tmo=8.0)
            cb_n = combine_split_nets(7, vi, m0, m1)
            verify_net_tt(cb_n, tt_c1)
            print(f"    COMBINED c1_undo (split {vnm}): {len(cb_n['nodes'])} ANDs!", flush=True)
            if len(cb_n["nodes"]) < len(net_c1["nodes"]):
                net_c1 = cb_n

        results[key] = {"c2": net_c2, "c3": net_c3, "c1_undo": net_c1}

    out_p = os.path.join(base, "ho_t12_nets.json")
    with open(out_p, "w") as fp:
        json.dump(results, fp, indent=2)
    print(f"\nSaved {out_p}!", flush=True)


if __name__ == "__main__":
    main()
