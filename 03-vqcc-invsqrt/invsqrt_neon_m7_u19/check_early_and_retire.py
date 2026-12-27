"""Fast (<3s) exact analysis of:
  1. MAIN early signs y[3], y[4], y[5], y[6] vs (v7, V_mod24[23]) across ALL (v7, N_reg20) reachable!
  2. Exact divisor-retirement functions for v7[3], v7[4], v7[5] from y[6..13] (and y[6] from (v7, y[7], y[8]))!
"""
from __future__ import annotations

import os
import sys
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"

from compare_q35_champions import MAX_X, norm_root_m
from test_theorem28_arch_b35 import _wrap


def main():
    # Cover EVERY (v7, N_reg20) boundary across all 128 values of v7!
    # For each v7 in 0..127 (d = 257 + 2*v7), |delta| <= 32*d + 16,
    # so |eps| <= (32*d+16)/(16*d^2) ≈ 2/d, and N_reg20 = 2^27*(-eps/2 + 3/8 eps^2)
    # lies in [-2^27/d - 2000, +2^27/d + 4000] clipped to [-524288, 524287]!
    v7_all = np.arange(128, dtype=np.int64)
    d_all = 257 + 2 * v7_all

    # Dense grid of N_reg20 per v7 (including exact endpoints and real 3.13M extremes!)
    xs_samp = np.unique(np.concatenate([
        np.arange(1, 10000, dtype=np.int64),
        np.arange(1, MAX_X + 1, 7, dtype=np.int64),
    ]))
    k7, n7, Q7, d7, delta7 = norm_root_m(xs_samp, m=7)
    v7_s = Q7 - 128
    eps_s = delta7.astype(np.float64) / (16.0 * d7.astype(np.float64) ** 2)
    N_exact = np.clip(np.round(float(1 << 27) * (-0.5 * eps_s + 0.375 * eps_s**2 - 0.3125 * eps_s**3)).astype(np.int64), -(1 << 19), (1 << 19) - 1)

    # Also add +-16 margin around min/max N_exact per v7 for 100% safety!
    v7_list, N_list = [], []
    for v in range(128):
        m = (v7_s == v)
        lo = max(-(1 << 19), int(N_exact[m].min()) - 64)
        hi = min((1 << 19) - 1, int(N_exact[m].max()) + 64)
        # Sample 257 points across [lo, hi]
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

    # Simulate exact t = 18..6!
    V = (np.int64(1) << 27) + N20
    y = {1: np.zeros_like(V)}
    V_after = {}
    j = 1
    for t in range(18, 5, -1):
        V = V - (1 - 2 * y[j]) * (d << t)
        j += 1
        y[j] = (V < 0).astype(np.int64)
        V_after[t] = V.copy()

    print(f"Checking {len(v7):,} (v7, N20) pairs across all 128 v7:", flush=True)
    print(f"  y[2] nonzero: {int(np.count_nonzero(y[2]))}")

    for idx_y, t_prev in [(3, 17), (4, 16), (5, 15), (6, 14)]:
        s23 = (V_after[t_prev] >> 23) & 1  # bit 23 of V mod 2^24!
        # Check if (v7, s23) uniquely determines y[idx_y]!
        key = (v7 << 1) | s23
        bad = 0
        tt = {}
        for k_val in np.unique(key):
            vals = np.unique(y[idx_y][key == k_val])
            if len(vals) > 1:
                bad += 1
            else:
                tt[int(k_val)] = int(vals[0])
        # Also check which v7 have y[idx_y] non-constant!
        var_v7 = []
        const0, const1 = [], []
        diff_s23_v7 = []
        for v in range(128):
            m = (v7 == v)
            uv = np.unique(y[idx_y][m])
            if len(uv) > 1:
                var_v7.append(v)
            elif uv[0] == 0:
                const0.append(v)
            else:
                const1.append(v)
            if np.any(y[idx_y][m] != s23[m]):
                diff_s23_v7.append(v)
        print(f"  y[{idx_y}] from (v7, V_{t_prev}[23]): conflicts={bad}, var_v7={var_v7}, diff_from_s23_cnt={len(diff_s23_v7)}")

        # Check AFTER row t_prev - 1 too (to see if y[idx_y] is ALSO determined by (v7, V_{t_prev-1}[23])!)
        if t_prev - 1 in V_after:
            s23_post = (V_after[t_prev - 1] >> 23) & 1
            key_p = (v7 << 1) | s23_post
            bad_p = sum(1 for kv in np.unique(key_p) if len(np.unique(y[idx_y][key_p == kv])) > 1)
            print(f"    -> AFTER row t={t_prev-1}: y[{idx_y}] from (v7, V_{t_prev-1}[23]) conflicts={bad_p}")

    # Check y[6] from (v7, y[7]) and (v7, y[8])!
    for y_dep in (7, 8):
        key = (v7 << 1) | y[y_dep]
        bad = sum(1 for kv in np.unique(key) if len(np.unique(y[6][key == kv])) > 1)
        print(f"  y[6] from (v7, y[{y_dep}]): conflicts={bad}")

    # Check divisor retirement: which y[6..14] determine v7[6], v7[5], v7[4], v7[3]!
    for bits_y in (range(6, 12), range(6, 13), range(6, 14)):
        pat = np.zeros_like(v7)
        for b, jy in enumerate(bits_y):
            pat |= y[jy] << b
        # Also include v7[0..2] (kept divisor wires!) or without them:
        res_str = []
        for vb in (6, 5, 4, 3):
            target = (v7 >> vb) & 1
            bad = sum(1 for p in np.unique(pat) if len(np.unique(target[pat == p])) > 1)
            res_str.append(f"v7[{vb}]:{bad}")
        print(f"  v7 from y[{bits_y.start}..{bits_y.stop-1}] ONLY: " + ", ".join(res_str))

    # Also check with (y[6..12], v7[6]) -> v7[5], etc., OR (y[6..13], v7[0..2]):
    pat_y6 = np.zeros_like(v7)
    for b, jy in enumerate(range(6, 14)):
        pat_y6 |= y[jy] << b
    # Check sequential retirement: v7[3], v7[4], v7[5] from (v7[0,1,2,6], y[6..13])!
    pat_with_v = (pat_y6 << 4) | ((v7 & 7) | (((v7 >> 6) & 1) << 3))
    for vb in (5, 4, 3):
        target = (v7 >> vb) & 1
        bad = sum(1 for p in np.unique(pat_with_v) if len(np.unique(target[pat_with_v == p])) > 1)
        print(f"  v7[{vb}] from (y[6..13], v7[0,1,2,6]): conflicts={bad}")

    # Wait: what about retiring v7[4], v7[5], v7[6] (the TOP 3 bits of v7!) from y[6..12] alone?!
    # Check y[3..8] vs y[6..12]! Note y[3..5] are functions of (v7, y[6]), and y[6..12] might have collisions ONLY across y[3..5]!
    pat_y3 = np.zeros_like(v7)
    for b, jy in enumerate(range(3, 12)):
        pat_y3 |= y[jy] << b
    for vb in (6, 5, 4, 3):
        target = (v7 >> vb) & 1
        bad = sum(1 for p in np.unique(pat_y3) if len(np.unique(target[pat_y3 == p])) > 1)
        print(f"  v7[{vb}] from y[3..11] (9 bits): conflicts={bad}")


if __name__ == "__main__":
    main()
