"""2-second minimal-support check for y[3..6] and v7[3..6] retirement (finds 3-Tof circuits!)."""
from __future__ import annotations

import itertools
import os
import time
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"

from compare_q35_champions import MAX_X, norm_root_m
from synth_bool import _synth_shannon_esop


def main():
    t0 = time.perf_counter()
    xs_samp = np.unique(np.concatenate([
        np.arange(1, 10000, dtype=np.int64),
        np.arange(1, MAX_X + 1, 7, dtype=np.int64),
    ]))
    k7, n7, Q7, d7, delta7 = norm_root_m(xs_samp, m=7)
    v7_s = Q7 - 128
    eps_s = delta7.astype(np.float64) / (16.0 * d7.astype(np.float64) ** 2)
    N_exact = np.clip(np.round(float(1 << 27) * (-0.5 * eps_s + 0.375 * eps_s**2 - 0.3125 * eps_s**3)).astype(np.int64), -(1 << 19), (1 << 19) - 1)

    v7_list, N_list = [], []
    for v in range(128):
        m = (v7_s == v)
        lo = max(-(1 << 19), int(N_exact[m].min()) - 128)
        hi = min((1 << 19) - 1, int(N_exact[m].max()) + 128)
        pts = np.unique(np.concatenate([
            np.linspace(lo, hi, 257, dtype=np.int64),
            np.array([lo, hi, 0, -1, 1, -(1<<17), (1<<17)-1, -(1<<18), (1<<18)-1], dtype=np.int64),
        ]))
        pts = pts[(pts >= lo) & (pts <= hi)]
        v7_list.append(np.full(len(pts), v, dtype=np.int64))
        N_list.append(pts)
    v7 = np.concatenate(v7_list)
    N20 = np.concatenate(N_list)
    d = 257 + 2 * v7

    V = (np.int64(1) << 27) + N20
    y = {1: np.zeros_like(V)}
    V_after = {}
    j = 1
    for t in range(18, 5, -1):
        V = V - (1 - 2 * y[j]) * (d << t)
        j += 1
        y[j] = (V < 0).astype(np.int64)
        V_after[t] = V.copy()

    def find_min_support(cand_cols, cand_names, tgt, max_k=6):
        """Find smallest subset of cand_cols that uniquely determines tgt with 0 conflicts, then synth!"""
        m_c = len(cand_cols)
        for kk in range(1, min(max_k, m_c) + 1):
            hits = []
            for comb in itertools.combinations(range(m_c), kk):
                keys = np.zeros(len(tgt), dtype=np.int64)
                for b, ci in enumerate(comb):
                    keys |= cand_cols[ci] << b
                # Fast conflict check: sort by keys!
                order = np.argsort(keys, kind="mergesort")
                ks = keys[order]; ts = tgt[order]
                same = (ks[1:] == ks[:-1])
                if np.any(same & (ts[1:] != ts[:-1])):
                    continue
                # Extract unique rows
                uniq_idx = np.concatenate(([0], np.nonzero(~same)[0] + 1))
                X_u = np.column_stack([cand_cols[ci][order[uniq_idx]] for ci in comb]).astype(np.uint8)
                y_u = ts[uniq_idx].astype(np.uint8)
                net = _synth_shannon_esop(X_u, y_u)
                hits.append((len(net.nodes), [cand_names[ci] for ci in comb], len(uniq_idx)))
            if hits:
                hits.sort()
                return hits[0]
        return None

    v_cols = [(v7 >> b) & 1 for b in range(7)]
    v_names = [f"v{b}" for b in range(7)]

    for lbl, extra_cols, extra_names, tgt in [
        ("y[3] (pre t=16)",  [(V_after[17] >> 23) & 1, (V_after[17] >> 22) & 1], ["s23", "s22"], y[3]),
        ("y[3] (post t=16)", [(V_after[16] >> 23) & 1, (V_after[16] >> 22) & 1], ["s23", "s22"], y[3]),
        ("y[4] (pre t=15)",  [(V_after[16] >> 23) & 1, (V_after[16] >> 22) & 1], ["s23", "s22"], y[4]),
        ("y[4] (post t=15)", [(V_after[15] >> 23) & 1, (V_after[15] >> 22) & 1], ["s23", "s22"], y[4]),
        ("y[5] (pre t=14)",  [(V_after[15] >> 23) & 1, (V_after[15] >> 22) & 1], ["s23", "s22"], y[5]),
        ("y[5] (post t=14)", [(V_after[14] >> 23) & 1, (V_after[14] >> 22) & 1], ["s23", "s22"], y[5]),
        ("y[6] (from v7,y7,y8)", [y[7], y[8]], ["y7", "y8"], y[6]),
        ("y[3] (END, from v7,y6)", [y[6], y[7]], ["y6", "y7"], y[3]),
        ("y[4] (END, from v7,y3,y6)", [y[3], y[6], y[7]], ["y3", "y6", "y7"], y[4]),
        ("y[5] (END, from v7,y3,y4,y6)", [y[3], y[4], y[6], y[7]], ["y3", "y4", "y6", "y7"], y[5]),
    ]:
        h = find_min_support(v_cols + extra_cols, v_names + extra_names, tgt, max_k=7)
        print(f"  {lbl:30s}: {h}", flush=True)

    # Also minimal support for retiring v7[6], v7[5], v7[4], v7[3] from y[3..9] + remaining v7!
    for vb, rem_v in [(6, [0,1,2,3,4,5]), (5, [0,1,2,3,4]), (4, [0,1,2,3]), (3, [0,1,2])]:
        c_cols = [y[j] for j in range(3, 10)] + [v_cols[b] for b in rem_v]
        c_names = [f"y{j}" for j in range(3, 10)] + [f"v{b}" for b in rem_v]
        h = find_min_support(c_cols, c_names, v_cols[vb], max_k=6)
        print(f"  retire v7[{vb}] (given v<{vb}): {h}", flush=True)

    print(f"Done in {time.perf_counter()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
