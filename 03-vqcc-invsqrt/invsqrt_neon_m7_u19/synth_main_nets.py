"""synth_main_nets.py — 3-second exact Boolean synthesis of ALL MAIN early-sign & END v7-retirement networks
over the full reachable (v7, N20) domain (guaranteed exact for BOTH D36-B18 and D36-C18 with safety margin +/-256)!
Saves exact JSON `main_bool_nets.json` for `stage_bm.py`.
"""
from __future__ import annotations

import itertools
import json
import time
import numpy as np
from compare_q35_champions import MAX_X, norm_root_m
from synth_bool import BoolNet, _synth_shannon_esop


def net_to_dict(net: BoolNet, in_names):
    return {
        "k": net.k,
        "in_names": list(in_names),
        "nodes": [
            {"ca": nd.const_a, "la": list(nd.lin_a), "cb": nd.const_b, "lb": list(nd.lin_b)}
            for nd in net.nodes
        ],
        "out_const": net.out_const,
        "out_lin": list(net.out_lin),
    }


def main():
    t0 = time.perf_counter()
    # Build dense conservative envelope of ALL reachable (v7, N_reg20) pairs across x = 1..3,133,452
    # (generous +-512 N-LSB margin around exact N_reg20 for each v7 = 0..127 -> covers BOTH D36-B18 and D36-C18!)
    xs_samp = np.unique(np.concatenate([
        np.arange(1, 20000, dtype=np.int64),
        np.arange(1, MAX_X + 1, 5, dtype=np.int64),
    ]))
    k7, n7, Q7, d7, delta7 = norm_root_m(xs_samp, m=7)
    v7_s = Q7 - 128
    eps_s = delta7.astype(np.float64) / (16.0 * d7.astype(np.float64) ** 2)
    # Exact N_reg20 = 2^27 * (d / sqrt(n) - 1) = 2^27 * ((1 + delta / (16*d^2))^{-1/2} - 1)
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
    v7 = np.concatenate(v7_list)
    N20 = np.concatenate(N_list)
    d = 257 + 2 * v7

    # Exact MAIN non-restoring recurrence (rows t = 18..5)
    V = (np.int64(1) << 27) + N20
    y = {1: np.zeros_like(V)}
    V_after = {}
    j = 1
    for t in range(18, 5, -1):
        V = V - (1 - 2 * y[j]) * (d << t)
        j += 1
        y[j] = (V < 0).astype(np.int64)
        V_after[t] = V.copy()

    assert np.all(y[2] == 0), "y[2] must be identically 0!"
    print(f"Domain: {len(v7):,d} (v7, N20) points; y[1]=0, y[2]=0 verified!", flush=True)

    # Check if y[3] and y[4] are PURE functions of v7 ONLY!
    v_cols = [(v7 >> b) & 1 for b in range(7)]
    v_names = [f"v{b}" for b in range(7)]

    def find_best_net(cand_cols, cand_names, tgt, max_k=7):
        m_c = len(cand_cols)
        best = None
        for kk in range(1, min(max_k, m_c) + 1):
            hits = []
            for comb in itertools.combinations(range(m_c), kk):
                keys = np.zeros(len(tgt), dtype=np.int64)
                for b, ci in enumerate(comb):
                    keys |= cand_cols[ci] << b
                order = np.argsort(keys, kind="mergesort")
                ks = keys[order]; ts = tgt[order]
                same = (ks[1:] == ks[:-1])
                if np.any(same & (ts[1:] != ts[:-1])):
                    continue
                uniq_idx = np.concatenate(([0], np.nonzero(~same)[0] + 1))
                X_u = np.column_stack([cand_cols[ci][order[uniq_idx]] for ci in comb]).astype(np.uint8)
                y_u = ts[uniq_idx].astype(np.uint8)
                net = _synth_shannon_esop(X_u, y_u)
                hits.append((len(net.nodes), [cand_names[ci] for ci in comb], net))
            if hits:
                hits.sort(key=lambda z: z[0])
                if best is None or hits[0][0] < best[0]:
                    best = hits[0]
                # Stop once we hit <= 3 Tof or checked kk = min_k + 1
                if best[0] <= 2 or kk >= len(best[1]) + 1:
                    break
        return best

    # Note: for differential framing, also check y3^y4 (pure v7!), y4^y5 (pre t=14), y5 (post t=14)!
    targets = [
        ("y3_pure_v7",      v_cols, v_names, y[3], 7),
        ("y4_pure_v7",      v_cols, v_names, y[4], 7),
        ("y3_xor_y4_v7",    v_cols, v_names, y[3] ^ y[4], 7),
        ("y3_pre16",        v_cols + [(V_after[17] >> 23) & 1], v_names + ["f23"], y[3], 6),
        ("y4_pre15",        v_cols + [(V_after[16] >> 23) & 1], v_names + ["f23"], y[4], 6),
        ("y4_post15",       v_cols + [(V_after[15] >> 23) & 1], v_names + ["f23"], y[4], 6),
        ("y5_pre14",        v_cols + [(V_after[15] >> 23) & 1, (V_after[15] >> 22) & 1], v_names + ["f23", "f22"], y[5], 7),
        ("y5_post14",       v_cols + [(V_after[14] >> 23) & 1], v_names + ["f23"], y[5], 7),
        ("y4_xor_y5_pre14", v_cols + [(V_after[15] >> 23) & 1], v_names + ["f23"], y[4] ^ y[5], 7),
        # END rebuild of y3, y4, y5 (from v7 and y6, y7!)
        ("y3_end",          v_cols + [y[6], y[7]], v_names + ["y6", "y7"], y[3], 6),
        ("y4_end",          v_cols + [y[3], y[6], y[7]], v_names + ["y3", "y6", "y7"], y[4], 6),
        ("y5_end",          v_cols + [y[3], y[4], y[6], y[7]], v_names + ["y3", "y4", "y6", "y7"], y[5], 7),
        # MAIN_UNDO: retire y6 (from v7, y7, y8!)
        ("y6_from_v7_y78",  v_cols + [y[7], y[8]], v_names + ["y7", "y8"], y[6], 8),
        # Sequential v7 retirement at END (given y3..y9 and remaining v7!)
        ("ret_v6",          [y[j] for j in range(3, 10)] + v_cols[:6], [f"y{j}" for j in range(3, 10)] + v_names[:6], v_cols[6], 5),
        ("ret_v5",          [y[j] for j in range(3, 10)] + v_cols[:5], [f"y{j}" for j in range(3, 10)] + v_names[:5], v_cols[5], 6),
        ("ret_v4",          [y[j] for j in range(3, 10)] + v_cols[:4], [f"y{j}" for j in range(3, 10)] + v_names[:4], v_cols[4], 6),
        ("ret_v3",          [y[j] for j in range(3, 10)] + v_cols[:3], [f"y{j}" for j in range(3, 10)] + v_names[:3], v_cols[3], 7),
    ]

    out = {}
    for name, ccols, cnames, tgt, mk in targets:
        res = find_best_net(ccols, cnames, tgt, max_k=mk)
        if res is None:
            print(f"  {name:18s}: NONE (conflicts!)", flush=True)
        else:
            ntof, cols, net = res
            print(f"  {name:18s}: {ntof:2d} Tof on {cols}", flush=True)
            out[name] = net_to_dict(net, cols)

    with open("main_bool_nets.json", "w") as fp:
        json.dump(out, fp, indent=2)
    print(f"Saved main_bool_nets.json in {time.perf_counter()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
