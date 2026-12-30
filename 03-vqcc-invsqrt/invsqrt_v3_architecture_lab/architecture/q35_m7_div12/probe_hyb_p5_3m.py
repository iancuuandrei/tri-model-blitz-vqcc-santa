# SPDX-License-Identifier: Apache-2.0
"""Test the MISSING GOLDILOCKS 100%-Unitary 18-bit D18 Frontend:
    DIV1_hyb(K = 4, 5, 6, p_min = -5, virtual telescoping r[-5] dm1, rows = 17 -> 18-bit D18)!

Why this is the exact Goldilocks sweet spot between F1=5 (p=-4, too coarse) and F1=6 (p=-6, too wide ~317T):
  - Exact same p = -5 precision as council58/skip (F1 = 5), EXCEPT j = K+1..17 is pure linear dm1!
  - Because cin = D_K[sh - 1] is pure linear (NO mux!), r[-5] TELESCOPES -> ZERO physical r[-5] wire!
  - C_rev jumps from 5 -> 6 on EVERY row j = 8..17, and only 1 wire r[-4] sits below D18!
  - Estimated Tape(36) cost: ~262 - 275 T (-45 to -58 T vs skip's 320.50 T!), 100% UNITARY D18 -> P19 -> U!

Screens K in {4, 5, 6} x cut_mode in {'s', '1ms'} x bias_uK in {-2,-1,0,1,2} x DIV2_18 (mux, m17, m16, dm1)
on ALL 3,133,452 inputs (spanU, REL33, physical r160 PHYS33, and Track (b) BM_TAIL j3=dm1 / j6=low1)!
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


def div1_hyb_p5_dm1(Q: np.ndarray, delta: np.ndarray, K: int = 5, rows: int = 17,
                    cut_mode: str = "1ms", bias_uK: int = 0, use_mux: bool = False):
    """Exact hardware model for DIV1_hyb with p_min = -5 (units 2^-5, SAME bit scale as skip F1=5!).
    - j = 1..K: exact continued-root steps (same as imodel.div1, F1 = 5).
    - After step K, linearize with exact carry-free tangent D_K = [1, b_K, ..., b_1, v_0..v_6, 1] (width K+9 bits,
      value = (Q << (K+1)) | (b_acc << 1) | 1, positioned at bit t = 5 - K - j in units 2^0, i.e. t + 5 in units 2^-5!).
    - Exact remainder alignment at transition K (in units 2^-5):
        K = 4: exact missing tail below p=0 after j=4 is r[-1]=1^s4^s3, r[-2]=1, r[-3..r[-5]]=0 -> wait:
               in skip, j=5 adds ext = ((1^s4^s3) << 4) + (1 << 3), j=6 adds (1^s5^s4)<<2, j=7 adds (s6^s4)<<1 + (s6^s5).
               In linear mode after K:
                 K=4: add ((1^s4^s3) << 4) + (1 << 3) + (3 << 1) + bias_uK  [or exact midpoint of remaining -w^2 terms]
                 K=5: add ((1^s5^s4) << 2) + 3 + bias_uK  [exact remaining r[-3]=1^s5^s4, r[-4]=1, r[-5]=1!]
                 K=6: add ((s6^s4) << 1) + (s6^s5) + bias_uK  [EXACT skip j=7 ext! Zero extra bits!]
    - For j = K+1..rows (t = 5 - K - j):
        * t >= -5: exact! T = D_int << (t + 5), cin = 0
        * t == -6 (cut row!): p = -5, T = D_int >> 1, cin = (1 - s[j]) if cut_mode=='1ms' else s[j]
        * t <= -7: p = -5, sh = (-5) - t = K + j - 10, T = D_int >> sh,
                   cin = dm1 = (D_int >> (sh - 1)) & 1  (telescoping virtual r[-5]!),
                   OR if use_mux: cin = where(s[j]==s_cut, dm2, dm1) (physical r[-5], mux).
    """
    F1 = 5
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
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1))
            cin = 0
        elif j <= 5:
            cin = (Bfull >> (sh - 1)) & 1 if sh >= 1 else 0
        else:  # j == 6
            cin = s[6]
        ext = 0
        if j == 5:
            ext = ((1 ^ s[4] ^ s[3]) << 4) + (1 << 3)
        elif j == 6:
            ext = (1 ^ s[5] ^ s[4]) << 2
        U = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U, ov = hyb_s._check_wrap(U, 15 - j + F1)
        if ov:
            ovfs.append((j, ov))
        s[j + 1] = (U < 0).astype(np.int64)

    # Exact transition ext into units 2^-5!
    if K == 4:
        U = U + ((1 ^ s[4] ^ s[3]) << 4) + (1 << 3) + 4 + bias_uK
    elif K == 5:
        U = U + ((1 ^ s[5] ^ s[4]) << 2) + 3 + bias_uK
    elif K == 6:
        U = U + ((s[6] ^ s[4]) << 1) + (s[6] ^ s[5]) + bias_uK

    # Carry-free tangent divisor D_int = [1, b_K..b_1, v0..v6, 1] (K+9 bits)
    D_int = (Q << (K + 1)) | (b_acc << 1) | 1
    s_cut = None
    for j in range(K + 1, rows + 1):
        t = 5 - K - j
        if t >= -5:
            T = D_int << (t + 5)
            cin = 0
        elif t == -6:
            s_cut = s[j]
            T = D_int >> 1
            cin = (1 - s[j]) if cut_mode == "1ms" else s[j]
        else:
            sh = (-5) - t
            T = D_int >> sh
            dm1 = (D_int >> (sh - 1)) & 1
            if use_mux and sh >= 2:
                dm2 = (D_int >> (sh - 2)) & 1
                cin = np.where(s[j] == s_cut, dm2, dm1)
            else:
                cin = dm1
        U = U - (1 - 2 * s[j]) * (T + cin)
        U, ov = hyb_s._check_wrap(U, 15 - j + F1)
        if ov:
            ovfs.append((j, ov))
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
    m4 = x >= 4
    n_in = (8 * q + 4) ** 2 + dr
    U_ideal = (1 << 27) * (4.0 * (2 * q + 1) / np.sqrt(n_in.astype(np.float64)) - 1.0)
    k7 = x >= 256

    print("=== 1. SCREENING GOLDILOCKS DIV1_hyb(K=4,5,6, p_min=-5, rows=17 -> 18-bit D18) ===", flush=True)
    cands = []
    for K in (4, 5, 6):
        for use_mux in (False, True):
            for cm in ("1ms", "s"):
                for bu in (-2, -1, 0, 1, 2) if not use_mux else (0,):
                    _, D18, ov1 = div1_hyb_p5_dm1(q, dr, K=K, rows=17, cut_mode=cm, bias_uK=bu, use_mux=use_mux)
                    if ov1:
                        continue
                    for d2m in ("mux", "m17", "dm1"):
                        _, P19 = div2_18_fast(q, D18 ^ cx, j10_mode="s", mode=d2m)
                        U = 2 * P19 + h_skip[np.clip((P19 >> 7) + 2048, 0, 4095)]
                        u_ovf = int(np.count_nonzero((U < -(1 << 19)) | (U >= (1 << 19)) | ((U ^ P19) < 0)))
                        if u_ovf:
                            continue
                        eU = U[k7] - U_ideal[k7]
                        sp = float(eU.max() - eU.min())
                        tag = f"H{K}_p5_{'mux' if use_mux else 'dm1'}_{cm}_b{bu:+d} + D2_{d2m}"
                        if sp < 16.5:
                            cands.append((sp, tag, K, use_mux, d2m, U, float(eU.min()), float(eU.max())))

    cands.sort(key=lambda r: r[0])
    print(f"Found {len(cands)} candidates with spanU < 16.5 U in {time.time()-t0:.1f}s. Top 25:", flush=True)
    for sp, tag, _, _, _, _, emn, emx in cands[:25]:
        print(f"  {tag:34s} | spanU(k<=7)={sp:5.2f} U [{emn:+6.2f}, {emx:+6.2f}]", flush=True)

    # Pick top diverse winners (especially K=5 dm1, K=6 dm1, K=4 dm1!) and test ALL 3.13M w/ skip_obs + physical r160!
    print("\n=== 2. FULL 3.13M PHYSICAL r160 TAPS (PRE-D2 FOLD_K + skip_obs, ALL x >= 4 & ALL x >= 1!) ===", flush=True)
    picked = {}
    for rec in cands:
        sp, tag, K, um, d2m, U, _, _ = rec
        key = (K, um, d2m)
        if key not in picked:
            picked[key] = rec

    res = []
    for key in [(6, False, "mux"), (6, False, "m17"), (6, False, "dm1"),
                (5, False, "mux"), (5, False, "m17"), (5, False, "dm1"),
                (4, False, "mux"), (6, True, "mux"), (5, True, "mux")]:
        if key not in picked:
            continue
        sp, tag, K, um, d2m, U, _, _ = picked[key]
        # Test on ALL 3,133,452 inputs (x = 1..3,133,452!) with skip_obs!
        r = run_physical_r160(f"{tag} (ALL 3.13M skip_obs)", q, k, U, target, tol, off_u,
                              use_skip_obs=True, rounds=3)
        r["spanU"] = round(sp, 3)
        res.append(r)

        # If strong (>= +35M), also test Track (b) BM_TAIL j3=dm1 (-2.5T) & j6=low1 (-2.0T)!
        if r.get("phys33", -1) >= 35_000_000 and d2m == "mux" and not um:
            for j3m, j6l, btag in [("dm1", 0, "BM j3=dm1 (-2.5T)"), ("mux", 1, "BM j6=low1 (-2.0T)")]:
                rb = run_physical_r160(f"{tag} + {btag}", q, k, U, target, tol, off_u,
                                       j3_mode=j3m, j6_low=j6l, use_skip_obs=True, rounds=3)
                res.append(rb)

    (HERE / "hyb_p5_3m_results.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL DONE in {time.time()-t0:.1f}s -> hyb_p5_3m_results.json", flush=True)


if __name__ == "__main__":
    main()
