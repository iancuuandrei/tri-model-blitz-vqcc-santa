"""add_y34_net.py — Synthesize y3_xor_y4_pre15 and append to main_bool_nets.json!"""
from __future__ import annotations

import itertools, json
import numpy as np
from compare_q35_champions import MAX_X, norm_root_m
from synth_bool import _synth_shannon_esop
from synth_main_nets import net_to_dict


def main():
    xs_samp = np.unique(np.concatenate([
        np.arange(1, 20000, dtype=np.int64),
        np.arange(1, MAX_X + 1, 5, dtype=np.int64),
    ]))
    k7, n7, Q7, d7, delta7 = norm_root_m(xs_samp, m=7)
    v7_s = Q7 - 128
    eps_s = delta7.astype(np.float64) / (16.0 * d7.astype(np.float64) ** 2)
    N_exact = np.rint(float(1 << 27) * (1.0 / np.sqrt(1.0 + eps_s) - 1.0)).astype(np.int64)
    v7_list, N_list = [], []
    for v in range(128):
        m = (v7_s == v)
        lo = max(-(1 << 19), int(N_exact[m].min()) - 64)
        hi = min((1 << 19) - 1, int(N_exact[m].max()) + 64)
        pts = np.unique(np.concatenate([
            np.linspace(lo, hi, 257, dtype=np.int64),
            np.arange(lo, min(hi + 1, lo + 32), dtype=np.int64),
            np.arange(max(lo, hi - 31), hi + 1, dtype=np.int64),
            np.array([0, -1, 1, -(1<<17), (1<<17)-1, -(1<<18), (1<<18)-1], dtype=np.int64),
        ]))
        pts = pts[(pts >= lo) & (pts <= hi)]
        v7_list.append(np.full(len(pts), v, dtype=np.int64))
        N_list.append(pts)
    v7 = np.concatenate(v7_list); N20 = np.concatenate(N_list); d = 257 + 2 * v7
    V = (np.int64(1) << 27) + N20
    y = {1: np.zeros_like(V)}
    V_after = {}
    j = 1
    for t in range(18, 13, -1):
        V = V - (1 - 2 * y[j]) * (d << t)
        j += 1
        y[j] = (V < 0).astype(np.int64)
        V_after[t] = V.copy()

    v_cols = [(v7 >> b) & 1 for b in range(7)]
    v_names = [f"v{b}" for b in range(7)]
    cand_cols = v_cols + [(V_after[16] >> 23) & 1]
    cand_names = v_names + ["f23"]
    tgt = y[3] ^ y[4]
    best = None
    for kk in range(1, 7):
        hits = []
        for comb in itertools.combinations(range(8), kk):
            keys = np.zeros(len(tgt), dtype=np.int64)
            for b, ci in enumerate(comb): keys |= cand_cols[ci] << b
            order = np.argsort(keys, kind="mergesort")
            ks = keys[order]; ts = tgt[order]
            same = (ks[1:] == ks[:-1])
            if np.any(same & (ts[1:] != ts[:-1])): continue
            uniq_idx = np.concatenate(([0], np.nonzero(~same)[0] + 1))
            X_u = np.column_stack([cand_cols[ci][order[uniq_idx]] for ci in comb]).astype(np.uint8)
            net = _synth_shannon_esop(X_u, ts[uniq_idx].astype(np.uint8))
            hits.append((len(net.nodes), [cand_names[ci] for ci in comb], net))
        if hits:
            hits.sort(key=lambda z: z[0])
            if best is None or hits[0][0] < best[0]: best = hits[0]
            if best[0] <= 2 or kk >= len(best[1]) + 1: break
    assert best is not None
    print(f"y3_xor_y4_pre15: {best[0]} Tof on {best[1]}")
    with open("main_bool_nets.json") as fp:
        data = json.load(fp)
    data["y3_xor_y4_pre15"] = net_to_dict(best[2], best[1])
    with open("main_bool_nets.json", "w") as fp:
        json.dump(data, fp, indent=2)
    print("Updated main_bool_nets.json!")

if __name__ == "__main__":
    main()
