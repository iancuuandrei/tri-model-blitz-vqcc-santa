# SPDX-License-Identifier: Apache-2.0
"""Mega-combination screen of:
  - FOLD_K CODE in {(0,1,2), (0,2,1), (0,1,3), (0,3,1), (0,2,3), (0,3,2)} on D[0..1]
    AND post-DIV2 CODE=(0,1,2)/(0,2,1) on P[0..1]!
  - DIV1: F1=5 vs F1=4 (mux15, mux14, mux13)
  - DIV2: F2=1 vs F2=0 (j11=mux_1, j12=mux_1 / dig_m1, j18=exact_free!)
  - P->U: L=7, L=8, L=9 with 0-AND Walsh cubics (walsh6_0and, walsh6_even, walsh6_max5) & exact_cap5!
Uses free_bias LP (realizable for 0 T via optimal 33-bit mask in angles.py).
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
from diagnose_m7 import div1_check, norm_root_m7, phase_cost, N_FULL
from screen_breakthroughs import build_h_custom
from diagnose_m7_v2 import div2_f2_0
from diagnose_winners import relaxed_lp_diag


def main():
    t0 = time.perf_counter()
    base_ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    rng = np.random.default_rng(2026)
    x_s = np.unique(np.r_[
        np.arange(1, 2049, dtype=np.int64),
        rng.integers(1, N_FULL + 1, 25000, dtype=np.int64),
    ])
    ref_s = base_ref["ref"][x_s - 1].astype(np.uint64)
    tol_s = base_ref["tol"][x_s - 1].astype(np.int64)
    k_s, q_s, dr_s = norm_root_m7(x_s)

    # Precompute raw D for F1=5 and F1=4!
    s5, _ = imodel.div1(q_s, dr_s)
    D5_raw = imodel.div2_dividend(s5, np.zeros_like(k_s))

    s4, _, wr4 = div1_check(q_s, dr_s, F1=4, j6_cin="s6", j7_rule="mux_s6", mux_stop=15)
    assert wr4 == 0
    D4_raw = imodel.div2_dividend(s4, np.zeros_like(k_s))

    print("=== STEP 1: BEST CODE FOR F2=0 & F1=4 & L=8/9 ===", flush=True)
    # Test all 6 pre-DIV2 CODEs on D + 2 post-DIV2 CODEs on P!
    codes_pre = [(0, 1, 2), (0, 2, 1), (0, 1, 3), (0, 3, 1), (0, 2, 3), (0, 3, 2)]

    # Quick check of F2=0 (with F1=5 and F1=4) across all 6 pre-DIV2 CODEs + post-DIV2 CODEs!
    for f1_name, D_raw in [("F1=5", D5_raw), ("F1=4", D4_raw)]:
        print(f"\n--- {f1_name} + F2=0 (j10=z10, j11=mux_1, j12=mux_1, j18=free) across CODEs ---", flush=True)
        for code in codes_pre:
            D_in = D_raw ^ np.array(code, dtype=np.int64)[np.maximum(0, k_s - 7)]
            _, P, wr2 = div2_f2_0(q_s, D_in, j10="z10", j11="mux_1", j12_rule="mux_1", mux_stop=17, j18_mode="exact_free")
            if wr2 > 0:
                print(f"  pre CODE={code}: wr2={wr2}")
                continue
            h = build_h_custom(L=7, depth=13, cubic="walsh6_0and", shift=-3, max_h=2040)
            u = (2 * P + h[(P >> 7) + 2048]) & ~1
            m_fr, _, w_fr = relaxed_lp_diag(q_s, k_s, u, ref_s, tol_s, x_s, free_bias=True)
            print(f"  pre  CODE={code}: wr2=0 | L=7 walsh6 free_M={m_fr:13,d} worst={w_fr[0][:2]}", flush=True)
        # Also post-DIV2 CODE on P (0 pert to DIV2!):
        _, P_raw, wr2 = div2_f2_0(q_s, D_raw, j10="z10", j11="mux_1", j12_rule="mux_1", mux_stop=17, j18_mode="exact_free")
        for code in [(0, 1, 2), (0, 2, 1), (0, 1, 3), (0, 3, 1)]:
            P = P_raw ^ np.array(code, dtype=np.int64)[np.maximum(0, k_s - 7)]
            h = build_h_custom(L=7, depth=13, cubic="walsh6_0and", shift=-3, max_h=2040)
            u = (2 * P + h[(P >> 7) + 2048]) & ~1
            m_fr, _, w_fr = relaxed_lp_diag(q_s, k_s, u, ref_s, tol_s, x_s, free_bias=True)
            print(f"  post CODE={code}: wr2={wr2} | L=7 walsh6 free_M={m_fr:13,d} worst={w_fr[0][:2]}", flush=True)

    print("\n=== STEP 2: ALL TOP FRONTENDS x L=7, L=8, L=9 (0-AND WALSH & EXACT_CAP5) ===", flush=True)
    # Build candidate (name, P, est_front_save_T)
    front_list = []
    # 1) F1=5, F2=1 with CODE=(0,1,2) and CODE=(0,2,1) and CODE=(0,1,3)
    for code in [(0, 1, 2), (0, 2, 1), (0, 1, 3)]:
        D_in = D5_raw ^ np.array(code, dtype=np.int64)[np.maximum(0, k_s - 7)]
        _, P = imodel.quotient(imodel.div2(q_s, D_in)[0])
        front_list.append((f"F1=5 F2=1 pre{code}", P, 0.0))
    # 2) F1=4, F2=1 with CODE=(0,1,2), (0,2,1), (0,1,3)
    for code in [(0, 1, 2), (0, 2, 1), (0, 1, 3)]:
        D_in = D4_raw ^ np.array(code, dtype=np.int64)[np.maximum(0, k_s - 7)]
        _, P = imodel.quotient(imodel.div2(q_s, D_in)[0])
        front_list.append((f"F1=4 F2=1 pre{code}", P, 45.0))
    # 3) F1=5, F2=0 (j11=mux_1, j12=mux_1, j18=free) with best CODEs
    for code in [(0, 2, 1), (0, 1, 3), (0, 3, 1)]:
        D_in = D5_raw ^ np.array(code, dtype=np.int64)[np.maximum(0, k_s - 7)]
        _, P, wr = div2_f2_0(q_s, D_in, j10="z10", j11="mux_1", j12_rule="mux_1", mux_stop=17, j18_mode="exact_free")
        if wr == 0:
            front_list.append((f"F1=5 F2=0 pre{code}", P, 22.0))
    # 4) F1=4, F2=0 with best CODEs
    for code in [(0, 2, 1), (0, 1, 3), (0, 3, 1)]:
        D_in = D4_raw ^ np.array(code, dtype=np.int64)[np.maximum(0, k_s - 7)]
        _, P, wr = div2_f2_0(q_s, D_in, j10="z10", j11="mux_1", j12_rule="mux_1", mux_stop=17, j18_mode="exact_free")
        if wr == 0:
            front_list.append((f"F1=4 F2=0 pre{code}", P, 67.0))
    # 5) F1=4, F2=0 NO_MUX (j12=dig_m1) with pre(0,2,1) & post(0,1,2)
    for code in [(0, 2, 1), (0, 1, 3)]:
        D_in = D4_raw ^ np.array(code, dtype=np.int64)[np.maximum(0, k_s - 7)]
        _, P, wr = div2_f2_0(q_s, D_in, j10="z10", j11="dig", j12_rule="dig_m1", mux_stop=17, j18_mode="exact_free")
        if wr == 0:
            front_list.append((f"F1=4 F2=0_NM pre{code}", P, 79.0))
    # 6) F1=5, F2=0 NO_MUX (j12=dig_m1) with pre(0,2,1) & pre(0,1,3)
    for code in [(0, 2, 1), (0, 1, 3)]:
        D_in = D5_raw ^ np.array(code, dtype=np.int64)[np.maximum(0, k_s - 7)]
        _, P, wr = div2_f2_0(q_s, D_in, j10="z10", j11="dig", j12_rule="dig_m1", mux_stop=17, j18_mode="exact_free")
        if wr == 0:
            front_list.append((f"F1=5 F2=0_NM pre{code}", P, 34.0))

    for fname, P, est_f in front_list:
        hits = []
        for L in (7, 8, 9):
            B = 19 - L; half = 1 << (B - 1)
            for ctype in ("walsh6_0and", "walsh6_even", "walsh6_max5", "exact_cap5"):
                best_m = -10**18; best_sh = 0; best_cap = ""
                for sh in (-4, -3, -2, -1):
                    h = build_h_custom(L=L, depth=13, cubic=ctype, shift=sh, max_h=None)
                    u = (2 * P + h[(P >> L) + half]) & ~1
                    cap = "NC"
                    if u.min() < -524288 or u.max() >= 524288:
                        h = build_h_custom(L=L, depth=13, cubic=ctype, shift=sh, max_h=2040)
                        u = (2 * P + h[(P >> L) + half]) & ~1
                        cap = "C2040"
                        if u.min() < -524288 or u.max() >= 524288:
                            continue
                    m_fr, _, _ = relaxed_lp_diag(q_s, k_s, u, ref_s, tol_s, x_s, free_bias=True)
                    if m_fr > best_m:
                        best_m = m_fr; best_sh = sh; best_cap = cap
                if best_m > 3e7:
                    hits.append((L, ctype, best_sh, best_cap, best_m))
        if hits:
            print(f"\n  [{fname}] (est front save ~{est_f:.0f} T):", flush=True)
            for L, ctype, sh, cap, m_fr in hits:
                print(f"     L={L} {ctype:12s} sh={sh:+2d} {cap:5s} | free_M={m_fr:12,d} | ph={phase_cost(m_fr):.3f} T", flush=True)

    print(f"\nDone in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
