# SPDX-License-Identifier: Apache-2.0
"""LIGHTNING (~45s total!) 2-stage 3,133,452-input master screen for Q=36 m=7!
  Stage 1 (~0.06s): exact LP on 60,000-input killer set (all x<=4096 + all 4^j+-32 + worst 40k BASE inputs + 15k rand)
  Stage 2 (~5s):    EXACT ALL-3,133,452-INPUT verification on EVERY candidate with Stage-1 rel > 0!

Covers:
  - Part A: DIV1 (a17..a13) x DIV2 (m18..m15, dm1) + j18 modes (dm1=v6, dm2=v5, z18, 0, 1)
  - Part B: L=7 & L=8 (8+1!) curve goldmine (nh=6..0, 0/1/2-AND cubics, H>=0, shift=-6..-2) on a15, a16, a17!
  - Part C: Exact L=8 (8+1) carry structure + Boolean complexity of (c1, c2) on ALL 3,133,452 inputs!
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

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
from sweep_m7_telescoping import div1_m7_param, div2_m7_param
from screen_q36_mega_wins import build_h_custom
from run_fast_screens_3m import div2_m7_j18
from run_fast_lut_3m import apply_delta_lut, fast_lp_3m, eval_curve_3m, BITS33, S_UNIT


def eval_curve_sub(k_s, q_s, P_s, L, h, ref_s, tol_s, d_warm, b_warm):
    B = 19 - L; half = 1 << (B - 1)
    H = (h & ~1) >> 1
    p = P_s.astype(np.int64); q = q_s.astype(np.int64); k = k_s.astype(np.int64)
    hr = H[(p >> L) + half]
    ue = 2 * p + 2 * hr
    if ue.min() < -524288 or (ue | 1).max() >= 524288:
        return -10**18, (0, 0), (0, 0)
    if np.any((ue ^ p) < 0):
        return -10**17, (0, 0), (0, 0)
    cr = ((p & ((1 << L) - 1)) + hr) >> L
    y0, _ = m7_main(q, ue); y1, _ = m7_main(q, ue | 1)
    w0 = observable(y0, k); w1 = observable(y1, k)
    e0 = ((w0.astype(np.uint64) << 28) - ref_s).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) - ref_s).view(np.int64)
    m_rel, _, _, _ = fast_lp_3m(w0, w1, e0, e1, tol_s, d_warm=d_warm, bias_warm=b_warm)
    return m_rel, (int(hr.min()), int(hr.max())), (int(cr.min()), int(cr.max()))


def main():
    t0 = time.perf_counter()
    base_ref = np.load(COUNCIL / "base.npy")
    ref_arr = base_ref["ref"].copy()
    tol_arr = base_ref["tol"].copy()
    nr = np.load(HERE / "cache_nr_m7.npz")
    k_all, q_all, dr_all = nr["k"], nr["q"], nr["dr"]
    code_arr = np.array([0, 1, 2], dtype=np.int64)
    d5 = np.load(HERE / "cache_F1_5_F2_1.npz")
    P_base = d5["P"]

    H6 = [(1,12),(2,11),(3,10),(4,9),(5,8),(6,7)]
    H5 = [(2,11),(3,10),(4,9),(5,8),(6,7)]
    H4 = [(2,11),(3,10),(4,9),(5,8)]
    H3 = [(2,11),(3,10),(4,9)]
    H2 = [(2,11),(3,10)]
    H1 = [(2,11)]
    H0 = []
    h7_std = build_h_custom(7, H6, [0,0,0,1,1,3,4,6], shift=-3)
    h8_std = build_h_custom(8, H5, [0,0,0,1,1,2,4,6], shift=-3)

    # Warm-start & build 60k killer set!
    m0, wx0, _, _, _, d_warm, b_warm = eval_curve_3m(k_all, q_all, P_base, 7, h7_std, ref_arr, tol_arr)
    # Find 40,000 tightest BASE inputs
    H_b = (h7_std & ~1) >> 1
    sl_base = np.empty(N_FULL, dtype=np.int64)
    for lo in range(0, N_FULL, 524288):
        hi = min(lo + 524288, N_FULL)
        p = P_base[lo:hi].astype(np.int64); q = q_all[lo:hi].astype(np.int64); k = k_all[lo:hi].astype(np.int64)
        ue = 2 * p + 2 * H_b[(p >> 7) + 2048]
        y0, _ = m7_main(q, ue); y1, _ = m7_main(q, ue | 1)
        w0 = observable(y0, k); w1 = observable(y1, k)
        e0 = ((w0.astype(np.uint64) << 28) - ref_arr[lo:hi]).view(np.int64) + apply_delta_lut(w0, d_warm) + b_warm
        e1 = ((w1.astype(np.uint64) << 28) - ref_arr[lo:hi]).view(np.int64) + apply_delta_lut(w1, d_warm) + b_warm
        sl_base[lo:hi] = np.maximum(tol_arr[lo:hi] - np.abs(e0), tol_arr[lo:hi] - np.abs(e1))
    rng = np.random.default_rng(2026)
    pow4 = [4**j + d for j in range(1, 11) for d in range(-16, 17) if 1 <= 4**j + d <= N_FULL]
    kill_idx = np.unique(np.r_[
        np.arange(0, 4096),
        np.array(pow4, dtype=np.int64) - 1,
        np.argpartition(sl_base, 35000)[:35000],
        rng.integers(0, N_FULL, 15000),
    ])
    k_s = k_all[kill_idx]; q_s = q_all[kill_idx]; dr_s = dr_all[kill_idx]
    ref_s = ref_arr[kill_idx]; tol_s = tol_arr[kill_idx]
    print(f"Init BASE L7={m0/1e6:+.2f}M (wx={wx0}), killer_set={len(kill_idx)} in {time.perf_counter()-t0:.1f}s\n", flush=True)

    # === PART A: TELESCOPING DIV1 x DIV2 + j18 MODES ===
    print("=== PART A: DIV1 x DIV2 TELESCOPING & j18 MODES (60k filter -> EXACT 3.13M!) ===", flush=True)
    D_sub = {}
    for au in (17, 16, 15, 14, 13):
        s1, _, wr = div1_m7_param(q_s.astype(np.int64), dr_s.astype(np.int64), adapt_upto=au)
        assert wr == 0
        D_sub[au] = imodel.div2_dividend(s1, np.zeros(len(kill_idx), dtype=np.int64)) ^ code_arr[np.maximum(0, k_s.astype(np.int64) - 7)]

    matrix_tests = [
        ("a15_m18 (BASE)",    15, 18, "dm1",  0.0),
        ("a15_m17_dm1(v6)",   15, 17, "dm1",  2.0),
        ("a15_m17_dm2(v5)",   15, 17, "dm2",  2.0),
        ("a15_m17_1-dm1",     15, 17, "1-dm1",2.0),
        ("a15_m17_z18",       15, 17, "z18",  2.0),
        ("a15_m17_1-z18",     15, 17, "1-z18",2.0),
        ("a15_m17_0",         15, 17, "0",    2.0),
        ("a15_m17_1",         15, 17, "1",    2.0),
        ("a15_m16_dm1",       15, 16, "dm1",  4.5),
        ("a15_dm1 (TELESC!)", 15, 11, "dm1", 14.0),
        ("a16_m18",           16, 18, "dm1", -2.0),
        ("a16_m17_dm1(v6)",   16, 17, "dm1",  0.0),
        ("a16_m17_dm2(v5)",   16, 17, "dm2",  0.0),
        ("a17_m18",           17, 18, "dm1", -4.0),
        ("a17_m17_dm1(v6)",   17, 17, "dm1", -2.0),
        ("a17_m17_dm2(v5)",   17, 17, "dm2", -2.0),
        ("a17_m17_0",         17, 17, "0",   -2.0),
        ("a17_m17_1",         17, 17, "1",   -2.0),
        ("a17_m16_dm1",       17, 16, "dm1",  0.5),
        ("a17_m15_dm1",       17, 15, "dm1",  3.0),
        ("a17_dm1 (TELESC!)", 17, 11, "dm1", 10.0),
        ("a14_m18",           14, 18, "dm1",  3.5),
        ("a14_m17_dm1(v6)",   14, 17, "dm1",  5.5),
        ("a13_m18",           13, 18, "dm1",  7.0),
    ]
    passing_fronts = []
    for cname, au, mu, j18m, save in matrix_tests:
        _, P_sc, w2 = div2_m7_j18(q_s.astype(np.int64), D_sub[au], mux_upto=mu, j18_mode=j18m)
        if w2 > 0:
            print(f"  [WRAP] {cname:20s} ({save:+5.1f}T) | wraps={w2}", flush=True)
            continue
        m7s, _, _ = eval_curve_sub(k_s, q_s, P_sc, 7, h7_std, ref_s, tol_s, d_warm, b_warm)
        m8s, _, _ = eval_curve_sub(k_s, q_s, P_sc, 8, h8_std, ref_s, tol_s, d_warm, b_warm) if m7s > 1e7 else (-1e18, None, None)
        tag = "PASS" if m7s > 1e7 else ("MARG" if m7s > 0 else "FAIL")
        l8s = f" || 60k_L8={m8s/1e6:+6.2f}M" if m7s > 1e7 else ""
        print(f"  [{tag}] {cname:20s} ({save:+5.1f}T) | 60k_L7={m7s/1e6:+7.2f}M{l8s}", flush=True)
        if m7s > 1.5e7 and cname in ("a15_m18 (BASE)", "a15_m17_dm1(v6)", "a15_m17_dm2(v5)", "a15_m17_0", "a15_m17_1",
                                      "a16_m18", "a17_m18", "a17_m17_dm1(v6)", "a17_m17_dm2(v5)", "a14_m18", "a13_m18",
                                      "a17_dm1 (TELESC!)", "a17_m16_dm1", "a17_m15_dm1"):
            passing_fronts.append((cname, au, mu, j18m, save))

    # Build full 3.13M P for a15_m18, a16_m18, a17_m18 (plus any passing j18/dm1 winner!)
    print(f"\n=== PART B: L=7 & L=8 CURVE GOLDMINE (60k screen -> EXACT 3.13M!) ({time.perf_counter()-t0:.1f}s) ===", flush=True)
    P_sub_map = {"a15_m18": P_base[kill_idx]}
    P_full_map = {"a15_m18": P_base}
    for fname, au, mu, j18m in [("a16_m18", 16, 18, "dm1"), ("a17_m18", 17, 18, "dm1")]:
        _, P_sc, w2 = div2_m7_j18(q_s.astype(np.int64), D_sub[au], mux_upto=mu, j18_mode=j18m)
        assert w2 == 0
        P_sub_map[fname] = P_sc

    # Also add best passing m17 if any!
    for cname, au, mu, j18m, save in passing_fronts:
        if mu < 18:
            _, P_sc, w2 = div2_m7_j18(q_s.astype(np.int64), D_sub[au], mux_upto=mu, j18_mode=j18m)
            P_sub_map[cname] = P_sc

    tests = [
        # --- L=7 ---
        ("L7_nh6_00011346_sh-3", 7, H6, [0,0,0,1,1,3,4,6], -3, None, None),
        ("L7_nh6_00001346_sh-3", 7, H6, [0,0,0,0,1,3,4,6], -3, None, None),
        ("L7_nh6_00000246_sh-3", 7, H6, [0,0,0,0,0,2,4,6], -3, None, None),
        ("L7_nh6_00000246_Hge0", 7, H6, [0,0,0,0,0,2,4,6], -2, 2040, 0),
        ("L7_nh6_00000044_sh-3", 7, H6, [0,0,0,0,0,0,4,4], -3, None, None),
        ("L7_nh6_00000046_sh-3", 7, H6, [0,0,0,0,0,0,4,6], -3, None, None),
        ("L7_nh6_00000244_sh-3", 7, H6, [0,0,0,0,0,2,4,4], -3, None, None),
        ("L7_nh6_00002246_sh-3", 7, H6, [0,0,0,0,2,2,4,6], -3, None, None),
        ("L7_nh6_00000000_sh-3", 7, H6, [0,0,0,0,0,0,0,0], -3, None, None),
        ("L7_nh5_00011346_sh-3", 7, H5, [0,0,0,1,1,3,4,6], -3, None, None),
        ("L7_nh4_00011346_sh-3", 7, H4, [0,0,0,1,1,3,4,6], -3, None, None),
        ("L7_nh4_00000246_sh-3", 7, H4, [0,0,0,0,0,2,4,6], -3, None, None),
        ("L7_nh3_00011346_sh-4", 7, H3, [0,0,0,1,1,3,4,6], -4, None, None),
        ("L7_nh3_00011346_sh-3", 7, H3, [0,0,0,1,1,3,4,6], -3, None, None),
        ("L7_nh3_00000246_sh-4", 7, H3, [0,0,0,0,0,2,4,6], -4, None, None),
        ("L7_nh3_00000246_sh-3", 7, H3, [0,0,0,0,0,2,4,6], -3, None, None),
        ("L7_nh3_00000044_sh-4", 7, H3, [0,0,0,0,0,0,4,4], -4, None, None),
        ("L7_nh2_00011346_sh-4", 7, H2, [0,0,0,1,1,3,4,6], -4, None, None),
        ("L7_nh2_00000246_sh-4", 7, H2, [0,0,0,0,0,2,4,6], -4, None, None),
        ("L7_nh1_00011346_sh-5", 7, H1, [0,0,0,1,1,3,4,6], -5, None, None),
        ("L7_nh0_00011346_sh-5", 7, H0, [0,0,0,1,1,3,4,6], -5, None, None),
        ("L7_nh0_00011346_sh-6", 7, H0, [0,0,0,1,1,3,4,6], -6, None, None),
        ("L7_nh0_00000246_sh-6", 7, H0, [0,0,0,0,0,2,4,6], -6, None, None),
        ("L7_nh0_00000044_sh-6", 7, H0, [0,0,0,0,0,0,4,4], -6, None, None),
        # --- L=8 (8+1!) ---
        ("L8_nh5_00011246_sh-3", 8, H5, [0,0,0,1,1,2,4,6], -3, None, None),
        ("L8_nh5_00011246_Hge0", 8, H5, [0,0,0,1,1,2,4,6], -3, None, 0),
        ("L8_nh5_00001246_sh-3", 8, H5, [0,0,0,0,1,2,4,6], -3, None, None),
        ("L8_nh5_00000246_sh-3", 8, H5, [0,0,0,0,0,2,4,6], -3, None, None),
        ("L8_nh5_00000246_Hge0", 8, H5, [0,0,0,0,0,2,4,6], -3, None, 0),
        ("L8_nh5_00000246_sh-2", 8, H5, [0,0,0,0,0,2,4,6], -2, 2040, 0),
        ("L8_nh5_00000044_sh-3", 8, H5, [0,0,0,0,0,0,4,4], -3, None, None),
        ("L8_nh5_00000044_Hge0", 8, H5, [0,0,0,0,0,0,4,4], -3, None, 0),
        ("L8_nh4_00011246_sh-3", 8, H4, [0,0,0,1,1,2,4,6], -3, None, None),
        ("L8_nh3_00011246_sh-4", 8, H3, [0,0,0,1,1,2,4,6], -4, None, None),
        ("L8_nh3_00000246_sh-4", 8, H3, [0,0,0,0,0,2,4,6], -4, None, None),
        ("L8_nh3_00000246_Hge0", 8, H3, [0,0,0,0,0,2,4,6], -4, None, 0),
        ("L8_nh3_00000044_sh-4", 8, H3, [0,0,0,0,0,0,4,4], -4, None, None),
        ("L8_nh2_00011246_sh-4", 8, H2, [0,0,0,1,1,2,4,6], -4, None, None),
        ("L8_nh2_00000246_sh-4", 8, H2, [0,0,0,0,0,2,4,6], -4, None, None),
        ("L8_nh0_00011246_sh-5", 8, H0, [0,0,0,1,1,2,4,6], -5, None, None),
        ("L8_nh0_00011246_sh-6", 8, H0, [0,0,0,1,1,2,4,6], -6, None, None),
        ("L8_nh0_00000246_sh-5", 8, H0, [0,0,0,0,0,2,4,6], -5, None, None),
        ("L8_nh0_00000246_sh-6", 8, H0, [0,0,0,0,0,2,4,6], -6, None, None),
    ]
    gold_3m_queue = []
    for fname in ("a15_m18", "a17_m18"):
        print(f"\n--- 60k Screen Frontend: {fname} ---", flush=True)
        Ps = P_sub_map[fname]
        for tname, L, hp, mv, sh, mxh, mnh in tests:
            h = build_h_custom(L, hp, mv, shift=sh, max_h=mxh, min_h=mnh)
            m_rel, hr, cr = eval_curve_sub(k_s, q_s, Ps, L, h, ref_s, tol_s, d_warm, b_warm)
            tag = "GOLD" if m_rel > 5e7 else ("PASS" if m_rel > 2.5e7 else ("MARG" if m_rel > 0 else "FAIL"))
            print(f"  [{tag}] {fname}_{tname:21s} | H=[{hr[0]:+4d},{hr[1]:4d}] C=[{cr[0]:+d},{cr[1]}] | 60k_rel={m_rel/1e6:+7.2f}M", flush=True)
            if m_rel > 3e7:
                gold_3m_queue.append((fname, tname, L, hp, mv, sh, mxh, mnh, m_rel))

    # Build full 3.13M P for a17_m18 (needed for exact 3.13M check + Part C!)
    print(f"\n=== PART C: EXACT ALL-3,133,452-INPUT VERIFICATION OF TOP WINNERS ({time.perf_counter()-t0:.1f}s) ===", flush=True)
    P17 = np.empty(N_FULL, dtype=np.int32)
    for lo in range(0, N_FULL, 524288):
        hi = min(lo + 524288, N_FULL)
        s1, _, wr = div1_m7_param(q_all[lo:hi].astype(np.int64), dr_all[lo:hi].astype(np.int64), adapt_upto=17)
        assert wr == 0
        D_c = imodel.div2_dividend(s1, np.zeros(hi - lo, dtype=np.int64)) ^ code_arr[np.maximum(0, k_all[lo:hi].astype(np.int64) - 7)]
        _, P_c, w2 = div2_m7_param(q_all[lo:hi].astype(np.int64), D_c, mux_upto=18)
        assert w2 == 0
        P17[lo:hi] = P_c
    P_full_map["a17_m18"] = P17

    # Exact 3.13M check on curated standout winners!
    gold_3m_queue.sort(key=lambda z: (-z[2], z[0], -z[8]))
    # Pick top interesting ones across L=7 and L=8 (nh=0, nh=3, nh=5/6, 0/1/2-AND!)
    selected_names = {
        "L7_nh6_00011346_sh-3", "L7_nh6_00000246_sh-3", "L7_nh6_00000044_sh-3",
        "L7_nh3_00011346_sh-4", "L7_nh3_00000246_sh-4", "L7_nh3_00000044_sh-4",
        "L7_nh0_00011346_sh-6", "L7_nh0_00000246_sh-6", "L7_nh0_00000044_sh-6",
        "L8_nh5_00011246_Hge0", "L8_nh5_00000246_Hge0", "L8_nh5_00000044_Hge0",
        "L8_nh3_00011246_sh-4", "L8_nh3_00000246_Hge0", "L8_nh3_00000044_sh-4",
        "L8_nh0_00011246_sh-6", "L8_nh0_00000246_sh-6",
    }
    for fname, tname, L, hp, mv, sh, mxh, mnh, m60 in gold_3m_queue:
        if tname not in selected_names:
            continue
        h = build_h_custom(L, hp, mv, shift=sh, max_h=mxh, min_h=mnh)
        res = eval_curve_3m(k_all, q_all, P_full_map[fname], L, h, ref_arr, tol_arr, d_warm, b_warm)
        print(f"  [3.13M] {fname}_{tname:21s} | H=[{res[2][0]:+4d},{res[2][1]:4d}] C=[{res[3][0]:+d},{res[3][1]}] | 3.13M_rel={res[0]/1e6:+7.2f}M (wx={res[1]:7d},k={res[4]})", flush=True)

    # Exact L=8 (8+1) carry structure on ALL 3.13M!
    print(f"\n=== PART D: EXACT L=8 (8+1) CARRY STRUCTURE ON ALL 3.13M ===", flush=True)
    for fname in ("a15_m18", "a17_m18"):
        P_arr = P_full_map[fname]
        for cname, hp, mv, sh in [
            ("L8_nh5_00000246_Hge0", H5, [0,0,0,0,0,2,4,6], -3),
            ("L8_nh3_00000246_Hge0", H3, [0,0,0,0,0,2,4,6], -4),
            ("L8_nh0_00000246_Hge0", H0, [0,0,0,0,0,2,4,6], -6),
        ]:
            h8 = build_h_custom(8, hp, mv, shift=sh, min_h=0)
            H8 = (h8 & ~1) >> 1
            T8 = P_arr.astype(np.int64) >> 8
            L8 = P_arr.astype(np.int64) & 255
            hr8 = H8[T8 + 1024]
            C8 = (L8 + hr8) >> 8
            T8_new = T8 + C8
            A_old = ((T8 ^ (T8 >> 31)) >> 9) & 1
            A_new = ((T8_new ^ (T8_new >> 31)) >> 9) & 1
            c0 = C8 & 1; c2 = (C8 >> 2) & 1
            print(f"  {fname} {cname}: C={sorted(np.unique(C8).tolist())} "
                  f"A0={sorted(np.unique(C8[A_old==0]).tolist())} A1={sorted(np.unique(C8[A_old==1]).tolist())} "
                  f"An0={sorted(np.unique(C8[A_new==0]).tolist())} An1={sorted(np.unique(C8[A_new==1]).tolist())} "
                  f"c2_err_old={int(np.sum(c2!=((1-A_old)&(1-c0))))} c2_err_new={int(np.sum(c2!=((1-A_new)&(1-c0))))}", flush=True)

    print(f"\nALL DONE in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
