"""design_ho_t12_exact.py — 10-second diagnostic for:
  1. Exact T12 Parity-Slot HO upper lift `(c+4)>>2` given `(c0, c1, H_fold[3b])` AND minimal `c1` recovery!
  2. Exact worst-x diagnosis of why `DD F1=5` T12 failed in task-1917 (is it 1 point / z_13 / offset?).
  3. Inspect `main_bool_nets.json` DAG depths (why did 8-AND `y6_from_v7_y78` cost 36.85 Tof?!).
"""
from __future__ import annotations

import json
import os
import sys
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
import imodel
from compare_q35_champions import MAX_X, norm_root_m
from check_dd_t12_fast import eval_t8_cr, eval_t8_dd
from test_deltad_v2 import div1_delta_over_d_s5
from test_deltad_19b import div2_19b_s8
from synth_bool import _synth_shannon_esop


def check_two_stage_lift(uP: np.ndarray, Cp: np.ndarray, label: str):
    N0 = (2 * uP) & ((1 << 20) - 1)
    L = N0 & 255
    U = (N0 + Cp) & ((1 << 20) - 1)
    c = (L + Cp) >> 8
    c_sh = c + 4  # [3..12] for CR, [3..16] for DD
    c0 = c_sh & 1
    c1 = (c_sh >> 1) & 1
    c2 = (c_sh >> 2) & 1
    c3 = (c_sh >> 3) & 1
    s_u = (U >> 19) & 1
    # Check BOTH pre-add H_fold (from T = N0[8..19]) AND post-add H_fold (from U[8..19])!
    s_t = (N0 >> 19) & 1
    Hf_pre = ((N0 >> 12) & 127) ^ (s_t * 127)
    Hf_post = ((U >> 12) & 127) ^ (s_u * 127)
    U7 = (U >> 7) & 1

    print(f"\n=== TWO-STAGE LIFT [{label}] (c in [{c.min()},{c.max()}], c+4 in [{c_sh.min()},{c_sh.max()}]) ===", flush=True)
    # 1. Upper lift: c2, c3 from (c0, c1, Hf[top k]) — MUST work identically on BOTH Hf_pre AND Hf_post!
    for k_top in (3, 4, 5):
        cols_pre = [((Hf_pre >> (7 - k_top + i)) & 1) for i in range(k_top)] + [c0, c1]
        cols_post = [((Hf_post >> (7 - k_top + i)) & 1) for i in range(k_top)] + [c0, c1]
        X_pre = np.column_stack(cols_pre).astype(np.uint8)
        X_post = np.column_stack(cols_post).astype(np.uint8)
        X_both = np.vstack([X_pre, X_post])
        c2_both = np.concatenate([c2, c2]).astype(np.uint8)
        c3_both = np.concatenate([c3, c3]).astype(np.uint8)
        keys = np.zeros(len(X_both), dtype=np.int64)
        for i in range(X_both.shape[1]): keys |= (X_both[:, i].astype(np.int64) << i)
        ord_k = np.argsort(keys)
        ks = keys[ord_k]
        amb2 = int(np.sum((ks[1:] == ks[:-1]) & (c2_both[ord_k][1:] != c2_both[ord_k][:-1])))
        amb3 = int(np.sum((ks[1:] == ks[:-1]) & (c3_both[ord_k][1:] != c3_both[ord_k][:-1])))
        if amb2 == 0 and amb3 == 0:
            _, uidx = np.unique(keys, return_index=True)
            n2 = _synth_shannon_esop(X_both[uidx], c2_both[uidx])
            n3 = _synth_shannon_esop(X_both[uidx], c3_both[uidx])
            print(f"  UPPER LIFT (PRE+POST IDENTICAL!) k_top={k_top} ({k_top+2}in, def={len(uidx)}/{1<<(k_top+2)}): c2={len(n2.nodes)} ANDs, c3={len(n3.nodes)} ANDs!", flush=True)
            break
        else:
            print(f"  upper lift k_top={k_top}: amb2={amb2}, amb3={amb3}")

    # 2. Undo c1 recovery: check with (Hf_post[top k], U7, c0) AND check if adding U6 or s_u helps!
    for k_top in (4, 5):
        cols = [((Hf_post >> (7 - k_top + i)) & 1) for i in range(k_top)] + [U7, c0]
        X = np.column_stack(cols).astype(np.uint8)
        keys = np.zeros(len(X), dtype=np.int64)
        for i in range(X.shape[1]): keys |= (X[:, i].astype(np.int64) << i)
        ord_k = np.argsort(keys)
        ks = keys[ord_k]
        amb = int(np.sum((ks[1:] == ks[:-1]) & (c1[ord_k][1:] != c1[ord_k][:-1])))
        if amb == 0:
            _, uidx = np.unique(keys, return_index=True)
            # Check c1 ^ c0 too!
            n1 = _synth_shannon_esop(X[uidx], c1[uidx].astype(np.uint8))
            print(f"  UNDO c1 (Hf_post[{k_top}b], U7, c0): def={len(uidx)}/{1<<X.shape[1]}, Shannon={len(n1.nodes)} ANDs", flush=True)
            # Check how many U7=0 vs U7=1 rows even depend on U7!
            # Check exact formula: c1 == c1_base(Hf_post[5b]) ^ (U7 & carry_flip) ^ ...
            # Print table of c(Hf_post[5b], U7, c0)!
            by_h = {}
            for ii in uidx:
                hf = int(Hf_post[ii] >> (7 - k_top))
                by_h.setdefault(hf, set()).add((int(U7[ii]), int(c0[ii]), int(c[ii])))
            # Check range of c for each hf!
            max_span = max(max(v[2] for v in s) - min(v[2] for v in s) for s in by_h.values())
            print(f"    max c-span per 5-bit H_fold bin = {max_span} (values: {sorted(list(by_h.items()))[:6]} ... {sorted(list(by_h.items()))[-4:]})", flush=True)
            break


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    # 3. Inspect main_bool_nets.json depths first (0.01s!)
    print("=== 3. main_bool_nets.json NODE DEPTHS ===", flush=True)
    m = json.load(open(os.path.join(base, "main_bool_nets.json")))
    for nm, nd in m.items():
        k = nd["k"]
        depths = [0] * k
        for node in nd["nodes"]:
            d = 1 + max([depths[j] for j in node["la"] + node["lb"]], default=0)
            depths.append(d)
        max_d = max(depths[k:], default=0)
        n_int = len({j - k for node in nd["nodes"] for j in node["la"] + node["lb"] if j >= k})
        print(f"  {nm:20s}: k={k}, ANDs={len(nd['nodes']):2d}, internal={n_int:2d}, max_depth={max_d}", flush=True)

    # 1. Check CR T12 two-stage lift on cached uP (0.5s!)
    uP = np.load(os.path.join(base, "_cache_uP_c18.npy"))
    for Sc, cb, off in [(13, 4, -5), (13, 5, -4), (14, 5, -2)]:
        Cpu = eval_t8_cr(uP, Sc, cb, off)
        check_two_stage_lift(uP, Cpu, f"CR S={Sc} H{cb} off={off}")

    # 2. Fast 3-second worst-x diagnosis of DD F1=5 T12!
    print("\n=== 2. FAST DIAGNOSIS OF DD F1=5 T12 ERROR (100k sample) ===", flush=True)
    rng = np.random.default_rng(7)
    xs = np.concatenate([
        np.arange(1, 2048, dtype=np.int64),
        np.arange(MAX_X - 2048, MAX_X + 1, dtype=np.int64),
        rng.integers(2048, MAX_X - 2048, size=100000, dtype=np.int64),
    ])
    k, n, Q, d, delta = norm_root_m(xs, m=7)
    f8 = ((k == 8) | (k == 9)).astype(np.int64)
    f9 = ((k == 9) | (k == 10)).astype(np.int64)
    s1, _ = div1_delta_over_d_s5(Q, delta, F1=5, rows=18)
    D19 = (1 - s1[1]) << 18
    for j in range(2, 19): D19 = D19 + (s1[j] << (19 - j))
    D19 = imodel._wrap(D19 + (s1[19] ^ f8), 19)
    z2, _ = div2_19b_s8(Q, D19, F2=1, rows=18)
    _, P19 = imodel.quotient(z2)
    t_a = -P19.astype(np.float64) / (1 << 25)
    C_id = (1 << 27) * (0.375 * t_a**2 - 0.3125 * t_a**3 + (35.0 / 128.0) * t_a**4)
    for Sm, Sh, cb, off in [(14, 14, 5, -2), (14, 14, 5, 0), (15, 15, 5, -2)]:
        Cp, mb = eval_t8_dd(P19, Sm, Sh, cb, off)
        err_c = Cp - C_id
        raw = 2 * P19 + Cp
        wr = int(np.count_nonzero((raw < -(1 << 19)) | (raw >= (1 << 19))))
        N20 = imodel._wrap(raw ^ f9, 20)
        y_m, _ = imodel.main_div(Q, N20, tail=7, top=18)
        W = imodel.end_word(k, y_m, digits=26, junk=True)
        inv_sq = 1.0 / np.sqrt(xs.astype(np.float64))
        tol = (2.0 ** -24) * inv_sq
        ph = ((-W) & ((1 << 36) - 1)).astype(np.float64) / (1 << 36)
        perr = np.abs((ph - (inv_sq % 1.0) + 0.5) % 1.0 - 0.5)
        mk = xs >= 16
        r = perr[mk] / tol[mk]
        wi = np.argmax(r)
        wx = xs[mk][wi]
        print(f"  DD S=({Sm},{Sh}) H{cb} off={off:+d}: errC=[{err_c.min():+.2f},{err_c.max():+.2f}] wr={wr} max_nom_err={r[wi]:.4f}x at x={wx} (P={P19[mk][wi]}, raw={raw[mk][wi]}, errC={err_c[mk][wi]:+.2f})", flush=True)


if __name__ == "__main__":
    main()
