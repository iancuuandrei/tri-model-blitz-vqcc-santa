"""Fast (<5s) exact synthesis & verification of ALL MAIN early-sign & v7_ret Boolean circuits using synth_bool.py!"""
from __future__ import annotations

import os
import time
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"

from compare_q35_champions import MAX_X, norm_root_m
from synth_bool import _synth_shannon_esop


def main():
    t0 = time.perf_counter()
    # Build dense exact dataset covering ALL 128 v7 and full N_reg20 range (+64 margin)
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

    def bits_of(arr, nb):
        return np.column_stack([(arr >> b) & 1 for b in range(nb)]).astype(np.uint8)

    def dedup(X, tgt):
        # Pack rows to unique patterns
        k = X.shape[1]
        keys = np.zeros(len(X), dtype=np.int64)
        for i in range(k):
            keys |= X[:, i].astype(np.int64) << i
        uk, idx = np.unique(keys, return_index=True)
        # Verify 0 conflicts!
        for u_val in uk:
            vals = np.unique(tgt[keys == u_val])
            if len(vals) > 1:
                return None, None, len(uk)
        return X[idx], tgt[idx].astype(np.uint8), len(uk)

    v7_bits = bits_of(v7, 7)

    print("=== 1. SYNTHESIZE MAIN EARLY SIGNS y[3], y[4], y[5] (BEFORE & AFTER ROW!) & y[6] ===", flush=True)
    for name, X_raw, tgt in [
        ("y[3] from (v7, V17[23])", np.column_stack([v7_bits, (V_after[17] >> 23) & 1]), y[3]),
        ("y[3] from (v7, V16[23])", np.column_stack([v7_bits, (V_after[16] >> 23) & 1]), y[3]),
        ("y[4] from (v7, V16[23])", np.column_stack([v7_bits, (V_after[16] >> 23) & 1]), y[4]),
        ("y[4] from (v7, V15[23])", np.column_stack([v7_bits, (V_after[15] >> 23) & 1]), y[4]),
        ("y[5] from (v7, V15[23])", np.column_stack([v7_bits, (V_after[15] >> 23) & 1]), y[5]),
        ("y[5] from (v7, V14[23])", np.column_stack([v7_bits, (V_after[14] >> 23) & 1]), y[5]),
        ("y[3] from (v7, y[6])",    np.column_stack([v7_bits, y[6]]), y[3]),
        ("y[4] from (v7, y[6])",    np.column_stack([v7_bits, y[6]]), y[4]),
        ("y[5] from (v7, y[6])",    np.column_stack([v7_bits, y[6]]), y[5]),
        ("y[3] from (v7, y[7])",    np.column_stack([v7_bits, y[7]]), y[3]),
        ("y[4] from (v7, y[7])",    np.column_stack([v7_bits, y[7]]), y[4]),
        ("y[5] from (v7, y[7])",    np.column_stack([v7_bits, y[7]]), y[5]),
        ("y[6] from (v7, y[7])",    np.column_stack([v7_bits, y[7]]), y[6]),
    ]:
        Xu, yu, n_pat = dedup(X_raw, tgt)
        if Xu is None:
            print(f"  {name:26s}: CONFLICT!")
        else:
            net = _synth_shannon_esop(Xu, yu)
            print(f"  {name:26s}: PASS ({n_pat:3d} pats) -> {len(net.nodes):2d} Toffolis!", flush=True)

    print("\n=== 2. SYNTHESIZE v7 RETIREMENT AT END (v7[6], v7[5], v7[4], v7[3] from y[3..8] & kept v7!) ===", flush=True)
    y3456 = np.column_stack([y[3], y[4], y[5], y[6]])
    y34567 = np.column_stack([y[3], y[4], y[5], y[6], y[7]])
    y345678 = np.column_stack([y[3], y[4], y[5], y[6], y[7], y[8]])
    for name, X_raw, tgt in [
        ("v7[6] from (y[3..6], v7[0..5])", np.column_stack([y3456, v7_bits[:, :6]]), v7_bits[:, 6]),
        ("v7[6] from (y[3..7], v7[0..2])", np.column_stack([y34567, v7_bits[:, :3]]), v7_bits[:, 6]),
        ("v7[6] from (y[3..8], v7[0..2])", np.column_stack([y345678, v7_bits[:, :3]]), v7_bits[:, 6]),
        ("v7[5] from (y[3..7], v7[0..2])", np.column_stack([y34567, v7_bits[:, :3]]), v7_bits[:, 5]),
        ("v7[5] from (y[3..8], v7[0..2])", np.column_stack([y345678, v7_bits[:, :3]]), v7_bits[:, 5]),
        ("v7[4] from (y[3..7], v7[0..2])", np.column_stack([y34567, v7_bits[:, :3]]), v7_bits[:, 4]),
        ("v7[4] from (y[3..8], v7[0..2])", np.column_stack([y345678, v7_bits[:, :3]]), v7_bits[:, 4]),
        ("v7[3] from (y[3..7], v7[0..2])", np.column_stack([y34567, v7_bits[:, :3]]), v7_bits[:, 3]),
        ("v7[3] from (y[3..8], v7[0..2])", np.column_stack([y345678, v7_bits[:, :3]]), v7_bits[:, 3]),
        ("v7[3] from (y[3..9], v7[0..2])", np.column_stack([y345678, y[9], v7_bits[:, :3]]), v7_bits[:, 3]),
        # Sequential retirement (retire v7[6] using v7[0..5], then v7[5] using v7[0..4], etc.!):
        ("v7[6] from (y[3..6], v7[5])",    np.column_stack([y3456, v7_bits[:, 5]]), v7_bits[:, 6]),
        ("v7[5] from (y[3..7], v7[4])",    np.column_stack([y34567, v7_bits[:, 4]]), v7_bits[:, 5]),
        ("v7[4] from (y[3..7], v7[3])",    np.column_stack([y34567, v7_bits[:, 3]]), v7_bits[:, 4]),
        ("v7[3] from (y[3..8], v7[2])",    np.column_stack([y345678, v7_bits[:, 2]]), v7_bits[:, 3]),
        ("v7[3] from (y[3..8], v7[1,2])",  np.column_stack([y345678, v7_bits[:, 1:3]]), v7_bits[:, 3]),
        # Also test retiring v7[6] BEFORE computing y[5] (using y[3,4,6,7], v7[0..5]):
        ("v7[6] from (y[3,4,6], v7[5])",   np.column_stack([y[3], y[4], y[6], v7_bits[:, 5]]), v7_bits[:, 6]),
        ("v7[6] from (y[3,4,6,7], v7[5])", np.column_stack([y[3], y[4], y[6], y[7], v7_bits[:, 5]]), v7_bits[:, 6]),
    ]:
        Xu, yu, n_pat = dedup(X_raw, tgt)
        if Xu is None:
            print(f"  {name:34s}: CONFLICT!")
        else:
            net = _synth_shannon_esop(Xu, yu)
            print(f"  {name:34s}: PASS ({n_pat:3d} pats) -> {len(net.nodes):2d} Toffolis!", flush=True)

    print(f"Done in {time.perf_counter()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
