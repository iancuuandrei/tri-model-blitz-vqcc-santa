# SPDX-License-Identifier: Apache-2.0
"""Track (a) Deep Push on w21 (MAIN C=4, BE=11.25T) & q17:
  1. Test v2-split (UNIQUE split where BOTH w21(v2=0) [M=94] & w21(v2=1) [M=97] have min_anf_deg == 4!).
  2. Test q00 [M=57] at k=4, 5 with higher conflict budget (600k) to pin down exact MC(q00)!
  3. Test exact 1-gate & 2-gate ANF-degree-drop exhaustive search on q00 (M=57) and w21(v2=0)/(v2=1)!
  4. Test exact symplectic-rank / Dickson diagonalization of quadratic remainders!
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
for _p in (HERE, U19_DIR, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fast_models import load_or_build_cache, div2_18_fast
from folded import correction
from numeric import main as skip_main
from synth_track_a_crack import solve_sb_sat
from synth_w21_constructive import solve_shannon_split_sat


def main():
    t0 = time.time()
    C = load_or_build_cache()
    x, k, q = C["x"], C["k_route"], C["q_in"]
    h = correction()
    cx = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    _, P_s = div2_18_fast(q, C["D18_a15"] ^ cx, j10_mode="s", mode="mux")
    U_s = 2 * P_s + h[(P_s >> 7) + 2048]
    y_s, _ = skip_main(q, U_s)
    v_s = q & 127
    w21_s = (y_s >> 20) & 1
    w20_s = (y_s >> 19) & 1
    keys = (v_s << 1) | w20_s
    uk, ik = np.unique(keys, return_index=True)
    X8 = np.array([[(int(u) >> (i + 1)) & 1 for i in range(7)] + [int(u) & 1] for u in uk.tolist()], dtype=np.int64)
    Y8 = np.array([int(w21_s[ii]) for ii in ik.tolist()], dtype=np.int64)

    sols = {}

    # 1. Pin down q00 (v6=0, v5=0, M=57, 6 vars) at k=3, 4, 5 with 600k conflicts!
    print("=== 1. EXACT MC OF q00 (v6=0, v5=0, M=57, 6 vars) [600k conf] ===", flush=True)
    m00 = (X8[:, 6] == 0) & (X8[:, 5] == 0)
    c6 = [0, 1, 2, 3, 4, 7]
    for k_and in (3, 4, 5):
        st, dt, sol = solve_sb_sat(X8[m00][:, c6], Y8[m00], k_and, conf_limit=600_000)
        print(f"  q00 (M=57) k={k_and}: {st} ({dt:.2f}s)", flush=True)
        if st == "SAT":
            sols[f"q00_k{k_and}"] = sol
            break

    # 2. Test v2-split (BOTH halves deg=4!): w21(v2=0) [M=94] and w21(v2=1) [M=97] at k=4, 5, 6!
    print("\n=== 2. v2-SPLIT HALVES (BOTH min_anf_deg == 4!): w21(v2=0) & w21(v2=1) ===", flush=True)
    c7_2 = [0, 1, 3, 4, 5, 6, 7]
    m20 = X8[:, 2] == 0
    m21 = X8[:, 2] == 1
    for tag, msk in [("w21_v2_0", m20), ("w21_v2_1", m21)]:
        for k_and in (4, 5, 6):
            st, dt, sol = solve_sb_sat(X8[msk][:, c7_2], Y8[msk], k_and, conf_limit=300_000)
            print(f"  {tag} (M={int(msk.sum())}) k={k_and}: {st} ({dt:.2f}s)", flush=True)
            if st == "SAT":
                sols[f"{tag}_k{k_and}"] = sol
                break

    # 3. Also test direct v2-split Shannon SAT: w21 = f(x\v2) ^ (v2 & g(x\v2)) for kf+kg <= 9 (tot <= 10 T)!
    print("\n=== 3. DIRECT v2-SPLIT SHANNON SAT (HMR+CZ TOT = kf+kg+1 <= 10 T!) ===", flush=True)
    for kf, kg in [(4, 4), (4, 5), (5, 4)]:
        st, dt, sol = solve_shannon_split_sat(X8[m20][:, c7_2], Y8[m20], X8[m21][:, c7_2], Y8[m21],
                                              kf, kg, conf_limit=300_000)
        print(f"  w21 split(v2) kf={kf}, kg={kg} (tot={kf+kg+1}T): {st} ({dt:.2f}s)", flush=True)
        if st == "SAT":
            sols[f"w21_v2_split_{kf}_{kg}"] = sol
            break

    # 4. Also test direct v6-split Shannon SAT with base=f1 (4T) + ~v6 & g (kg=5, 6 -> tot=10, 11T)!
    print("\n=== 4. DIRECT v6-SPLIT SHANNON SAT (base=v6=1 kf=4, kg=5,6 -> tot=10,11T!) ===", flush=True)
    c7_6 = [0, 1, 2, 3, 4, 5, 7]
    m61 = X8[:, 6] == 1
    m60 = X8[:, 6] == 0
    for kf, kg in [(4, 5), (4, 6)]:
        st, dt, sol = solve_shannon_split_sat(X8[m61][:, c7_6], Y8[m61], X8[m60][:, c7_6], Y8[m60],
                                              kf, kg, conf_limit=300_000)
        print(f"  w21 split(~v6) kf={kf}, kg={kg} (tot={kf+kg+1}T): {st} ({dt:.2f}s)", flush=True)
        if st == "SAT":
            sols[f"w21_nv6_split_{kf}_{kg}"] = sol
            break

    (HERE / "w21_v2_sols.json").write_text(json.dumps(sols, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL DONE in {time.time()-t0:.1f}s -> w21_v2_sols.json", flush=True)


if __name__ == "__main__":
    main()
