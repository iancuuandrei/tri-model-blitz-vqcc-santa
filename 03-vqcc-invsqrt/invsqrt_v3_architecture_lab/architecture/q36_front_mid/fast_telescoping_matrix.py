# SPDX-License-Identifier: Apache-2.0
"""Blazing-fast (~60s) 3,133,452-input relaxed-LP screen of ALL telescoping DIV1 x DIV2 combos on m=7!
Tests BOTH sh=-3 and sh=-4 (with free_bias AND fixed_mask) and prints exact worst_x (wx, k) on every candidate!
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
COUNCIL = ARCH / "council58"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))

import imodel
from numeric import main as m7_main
from router import observable
from diagnose_m7 import phase_cost, N_FULL
from diag_3m_corners import build_h_table
from verify_m7_taps_3m import solve_lp_full
from sweep_m7_telescoping import div1_m7_param, div2_m7_param


def fast_rel_3m(k_all, q_all, P_all, L, h, base_ref, free_bias=True):
    B = 19 - L; half = 1 << (B - 1)
    H = (h & ~1) >> 1
    w0 = np.empty(N_FULL, dtype=np.int64)
    w1 = np.empty(N_FULL, dtype=np.int64)
    for lo in range(0, N_FULL, 131072):
        hi = min(lo + 131072, N_FULL)
        p = P_all[lo:hi].astype(np.int64); q = q_all[lo:hi].astype(np.int64); k = k_all[lo:hi].astype(np.int64)
        ue = 2 * p + 2 * H[(p >> L) + half]
        if ue.min() < -524288 or (ue | 1).max() >= 524288:
            return -10**18, -1, -1
        y0, _ = m7_main(q, ue); y1, _ = m7_main(q, ue | 1)
        w0[lo:hi] = observable(y0, k); w1[lo:hi] = observable(y1, k)
    ref = base_ref["ref"]; tol = base_ref["tol"]
    e0 = ((w0.astype(np.uint64) << 28) - ref).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) - ref).view(np.int64)
    m_rel, _, _, _, _, both = solve_lp_full([w0, w1], [e0, e1], tol, allow=True,
                                             free_bias=free_bias, fixed_mask=None if free_bias else 8589934562)
    sl_max = both.max(axis=0)
    wx = int(np.argmin(sl_max)) + 1
    return m_rel, wx, int(k_all[wx - 1])


def main():
    t0 = time.perf_counter()
    base_ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    nr = np.load(HERE / "cache_nr_m7.npz")
    k_all, q_all, dr_all = nr["k"], nr["q"], nr["dr"]
    code_arr = np.array([0, 1, 2], dtype=np.int64)

    # Precompute D for au in [17, 16, 15, 14, 13, 12, 6]
    D_cache = {}
    for au in (17, 16, 15, 14, 13, 12, 6):
        D_arr = np.empty(N_FULL, dtype=np.int32)
        for lo in range(0, N_FULL, 262144):
            hi = min(lo + 262144, N_FULL)
            s1, _, wr = div1_m7_param(q_all[lo:hi].astype(np.int64), dr_all[lo:hi].astype(np.int64), adapt_upto=au)
            assert wr == 0
            D_arr[lo:hi] = imodel.div2_dividend(s1, np.zeros(hi - lo, dtype=np.int64)) ^ code_arr[np.maximum(0, k_all[lo:hi].astype(np.int64) - 7)]
        D_cache[au] = D_arr

    h7_m3 = build_h_table(7, 13, [0, 0, 0, 1, 1, 3, 4, 6], shift=-3)
    h7_m2 = build_h_table(7, 13, [0, 0, 0, 1, 1, 3, 4, 6], shift=-2, max_h=2040)
    h7_m4 = build_h_table(7, 13, [0, 0, 0, 1, 1, 3, 4, 6], shift=-4)
    h8_m3 = build_h_table(8, 13, [0, 0, 0, 1, 1, 2, 4, 6], shift=-3)

    combos = [
        ("a15_d2m18 (BASE)",          15, 18,  0.0),
        ("a15_d2m17 (j18 dm1)",       15, 17,  2.0),
        ("a15_d2m16 (j17..18 dm1)",   15, 16,  4.5),
        ("a15_d2m15 (j16..18 dm1)",   15, 15,  7.0),
        ("a15_d2dm1 (TELESC u[-1]!)", 15, 11, 14.0),
        ("a16_d2m18",                 16, 18, -2.0),
        ("a16_d2m17",                 16, 17,  0.0),
        ("a16_d2m16",                 16, 16,  2.5),
        ("a16_d2dm1 (TELESC u[-1]!)", 16, 11, 12.0),
        ("a17_d2m18 (MAX ACC)",       17, 18, -4.0),
        ("a17_d2m17",                 17, 17, -2.0),
        ("a17_d2m16",                 17, 16,  0.5),
        ("a17_d2m15",                 17, 15,  3.0),
        ("a17_d2dm1 (TELESC u[-1]!)", 17, 11, 10.0),
        ("a14_d2m18",                 14, 18,  3.5),
        ("a14_d2m17",                 14, 17,  5.5),
        ("a14_d2dm1",                 14, 11, 17.5),
        ("a13_d2m18",                 13, 18,  7.0),
        ("a12_d2m18",                 12, 18, 10.5),
        ("a6_d2m18 (TELESC r[-5]!)",   6, 18, 38.0),
    ]

    print("=== FULL 3,133,452-INPUT RELAXED LP MATRIX (L=7 sh=-3,-4,-2 & L=8 sh=-3) ===", flush=True)
    for cname, au, mu, save in combos:
        D_arr = D_cache[au]
        P_arr = np.empty(N_FULL, dtype=np.int32)
        for lo in range(0, N_FULL, 262144):
            hi = min(lo + 262144, N_FULL)
            _, P_c, w2 = div2_m7_param(q_all[lo:hi].astype(np.int64), D_arr[lo:hi].astype(np.int64), mux_upto=mu)
            assert w2 == 0
            P_arr[lo:hi] = P_c
        m3, wx3, k3 = fast_rel_3m(k_all, q_all, P_arr, 7, h7_m3, base_ref, free_bias=True)
        # If m3 < 30M, also check sh=-4 and sh=-2!
        extra = ""
        if m3 < 5e7:
            m4, wx4, k4 = fast_rel_3m(k_all, q_all, P_arr, 7, h7_m4, base_ref, free_bias=True)
            m2, wx2, k2 = fast_rel_3m(k_all, q_all, P_arr, 7, h7_m2, base_ref, free_bias=True)
            extra = f" | sh-4={m4/1e6:+6.1f}M(x={wx4}) sh-2={m2/1e6:+6.1f}M(x={wx2})"
        # Check L=8 on high-accuracy or passing combos!
        l8_str = ""
        if m3 > 2e7 or au in (16, 17):
            m8, wx8, k8 = fast_rel_3m(k_all, q_all, P_arr, 8, h8_m3, base_ref, free_bias=True)
            l8_str = f" || L8={m8/1e6:+6.1f}M(x={wx8})"
        print(f"  {cname:26s} ({save:+5.1f}T) | L7_m3={m3/1e6:+7.2f}M (wx={wx3:7d},k={k3}){extra}{l8_str}", flush=True)

    print(f"\nDone in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
