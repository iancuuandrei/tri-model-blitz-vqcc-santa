# SPDX-License-Identifier: Apache-2.0
"""Test 100%-Unitary 18-bit D18 (rows=17) with K=5, 6, F1=6 (p=-6 virtual dm1) + Tapered F1=6->5!

Checks ALL 3,133,452 inputs for:
  - H6_F6 (K=6, F1=6, rows=17 -> 18-bit D18): 4x smaller quadratic error than K=5!
  - H5_F6 (K=5, F1=6, rows=17 -> 18-bit D18) with bias_uK in {-2,-1,0,1,2} and drop_f6_at in {0, 12, 13, 14}!
  - Paired with 100%-unitary DIV2_18 (mux 243T, m17 241T, m16 239T, dm1 229T) + Track (b) BM_TAIL (j3=dm1, j6=low1)!
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
U19_DIR = ARCH / "q35_q36_u19"
HYB_DIR = ARCH / "q36_hybrid_div1"
ROUTER_OPT = ARCH / "router_opt"
Q36BE = ARCH / "q36_back_end"
Q36LIN = ARCH / "q36_lin_sub58"
for _p in (HERE, U19_DIR, HYB_DIR, ROUTER_OPT, Q36BE, Q36LIN, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from folded import correction
from exception import offset
from fast_models import load_or_build_cache, div2_18_fast, _wrap_fast
from probe_b_c_r160_and_gates import run_physical_r160
import screen_phase1_3m as hyb_s


def div1_hyb_f6_k(Q, delta, K=6, rows=17, cut_mode="1ms", bias_uK=0, drop_at=0):
    """100%-unitary 18-bit D18 (rows=17) with K in {5, 6}, F1=6 (units 2^-6, virtual r[-6] dm1!)."""
    F1 = 6
    U = _wrap_fast(delta.astype(np.int64) << F1, 15 + F1)
    s = {1: (U < 0).astype(np.int64)}
    b_acc = np.zeros_like(U)
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    ovfs = []
    for j in range(1, K + 1):
        bj = 1 - s[j]
        b_acc = (b_acc << 1) | bj
        p = low[j]
        Bfull = (Q << j) | b_acc
        sh = p + j - 6 + j
        T = (Bfull >> sh) << (p + F1) if sh >= 0 else Bfull << (p + F1 - sh)
        if j <= 2:
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1)); cin = 0
        elif j <= 5:
            cin = (Bfull >> (sh - 1)) & 1 if sh >= 1 else 0
        else:
            cin = s[6]
        ext = 0
        if j == 5:
            ext = ((1 ^ s[4] ^ s[3]) << 5) + (1 << 4)
        elif j == 6:
            ext = (1 ^ s[5] ^ s[4]) << 3
        U = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U, ov = hyb_s._check_wrap(U, 15 - j + F1)
        if ov: ovfs.append((j, ov))
        s[j + 1] = (U < 0).astype(np.int64)

    if K == 5:
        U = U + ((1 ^ s[5] ^ s[4]) << 3) + 7 + bias_uK
    elif K == 6:
        # Exact skip ext at j=7 in units 2^-6: ((s6^s4) << 2) + ((s6^s5) << 1) + 1 (half-bit for -6!)
        U = U + ((s[6] ^ s[4]) << 2) + ((s[6] ^ s[5]) << 1) + 1 + bias_uK

    D_int = (Q << (K + 1)) | (b_acc << 1) | 1
    cur_F1 = 6
    for j in range(K + 1, rows + 1):
        if drop_at and j == drop_at + 1 and cur_F1 == 6:
            U = U >> 1
            cur_F1 = 5
        t = 5 - K - j
        if t >= -cur_F1:
            T = D_int << (t + cur_F1); cin = 0
        elif t == -cur_F1 - 1:
            T = D_int >> 1; cin = (1 - s[j]) if cut_mode == "1ms" else s[j]
        else:
            sh = (-cur_F1) - t; T = D_int >> sh; cin = (D_int >> (sh - 1)) & 1
        U = U - (1 - 2 * s[j]) * (T + cin)
        U, ov = hyb_s._check_wrap(U, 15 - j + cur_F1)
        if ov: ovfs.append((j, ov))
        s[j + 1] = (U < 0).astype(np.int64)

    W = rows + 1
    D = (1 - s[1]) << (W - 1)
    for j in range(2, W + 1):
        D = D + (s[j] << (W - j))
    D = _wrap_fast(D, W)
    return s, D, ovfs


def main():
    t0 = time.time()
    C = load_or_build_cache()
    x, k, q, dr, target, tol = C["x"], C["k_route"], C["q_in"], C["dr_in"], C["target"], C["tol"]
    off_u = offset(x).astype(np.uint64) << 61
    h_skip = correction()
    cx = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    n_in = (8 * q + 4) ** 2 + dr
    U_ideal = (1 << 27) * (4.0 * (2 * q + 1) / np.sqrt(n_in.astype(np.float64)) - 1.0)
    k7 = x >= 256

    cands = []
    for K, cm_list, bu_list, da_list in [
        (6, ["1ms"], [-2, -1, 0, 1, 2], [0, 12, 13, 14]),
        (5, ["1ms", "s"], [-2, -1, 0, 1], [0, 12, 13, 14]),
    ]:
        for cm in cm_list:
            for bu in bu_list:
                for da in da_list:
                    _, D18, ov1 = div1_hyb_f6_k(q, dr, K=K, rows=17, cut_mode=cm, bias_uK=bu, drop_at=da)
                    if ov1: continue
                    for d2m in ("mux", "m17", "dm1"):
                        _, P19 = div2_18_fast(q, D18 ^ cx, j10_mode="s", mode=d2m)
                        U = 2 * P19 + h_skip[np.clip((P19 >> 7) + 2048, 0, 4095)]
                        u_ovf = int(np.count_nonzero((U < -(1 << 19)) | (U >= (1 << 19)) | ((U ^ P19) < 0)))
                        if u_ovf: continue
                        eU = U[k7] - U_ideal[k7]
                        sp = float(eU.max() - eU.min())
                        if sp < 16.0:
                            cands.append((sp, f"H{K}_F6_{cm}_b{bu:+d}_d{da} + D2_{d2m}", K, da, d2m, U, float(eU.min()), float(eU.max())))

    cands.sort(key=lambda r: r[0])
    print(f"Found {len(cands)} candidates (spanU < 16.0) in {time.time()-t0:.1f}s. Top 20:", flush=True)
    for sp, tag, _, _, _, _, emn, emx in cands[:20]:
        print(f"  {tag:36s} | spanU(k<=7)={sp:5.2f} U [{emn:+6.2f}, {emx:+6.2f}]", flush=True)

    # Physical r160 taps on top diverse winners (ALL 3,133,452 inputs with skip_obs!)
    picked = {}
    for rec in cands:
        key = (rec[2], rec[3] > 0, rec[4])  # (K, tapered, d2m)
        if key not in picked:
            picked[key] = rec
    res = []
    for key in [(6, False, "mux"), (6, False, "m17"), (6, False, "dm1"),
                (6, True, "mux"), (5, False, "mux"), (5, True, "mux")]:
        if key not in picked: continue
        sp, tag, K, da, d2m, U, _, _ = picked[key]
        r = run_physical_r160(f"{tag} (ALL 3.13M skip_obs)", q, k, U, target, tol, off_u,
                              use_skip_obs=True, rounds=3)
        r["spanU"] = round(sp, 3)
        res.append(r)
        if r.get("phys33", -1) >= 45_000_000 and d2m == "mux":
            for j3m, j6l, btag in [("dm1", 0, "BM j3=dm1 (-2.5T)"), ("mux", 1, "BM j6=low1 (-2.0T)"), ("dm1", 1, "BM j3+j6 (-4.5T)")]:
                rb = run_physical_r160(f"{tag} + {btag}", q, k, U, target, tol, off_u,
                                       j3_mode=j3m, j6_low=j6l, use_skip_obs=True, rounds=3)
                res.append(rb)

    (HERE / "k6_f6_d18_results.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL DONE in {time.time()-t0:.1f}s -> k6_f6_d18_results.json", flush=True)


if __name__ == "__main__":
    main()
