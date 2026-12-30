# SPDX-License-Identifier: Apache-2.0
"""EXACT ALL-3,133,452-INPUT verification of:
  1. DIV1 (a17..a12) x DIV2 (m18, m17_dm1) on BOTH L=7 and L=8 (exact 3.13M rel_M + worst_x!).
  2. Half-bit pruning (nh=0,1,2,3,4,5) + shifts (-7..-2) + cubics ([00011246],[00001246],[00000246],[00010246])
     on a17_m18 (exact 3.13M!).
  3. Exact L=8 (8+1) carry structure & minimum Boolean bit-dependency of c1=(C>>1)&1 and c2=(C>>2)&1
     as functions of (c0, T_old) AND (c0, T_new, L_new) across ALL 3,133,452 inputs!
  4. Multi-round greedy GF(2) PHYSICAL CNOT TAPS on the top winning frontends x L=7 / L=8!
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
from sweep_m7_telescoping import div1_m7_param, solve_greedy_gf2_fast
from screen_q36_mega_wins import build_h_custom
from run_fast_screens_3m import div2_m7_j18
from run_fast_lut_3m import apply_delta_lut, fast_lp_3m, eval_curve_3m
from verify_m7_taps_3m import m7_taps_matrix, eval_taps_selected, solve_lp_full


def build_P_3m(k_all, q_all, dr_all, au, mu):
    code_arr = np.array([0, 1, 2], dtype=np.int64)
    P_arr = np.empty(N_FULL, dtype=np.int32)
    for lo in range(0, N_FULL, 524288):
        hi = min(lo + 524288, N_FULL)
        s1, _, w1 = div1_m7_param(q_all[lo:hi].astype(np.int64), dr_all[lo:hi].astype(np.int64), adapt_upto=au)
        assert w1 == 0
        D_c = imodel.div2_dividend(s1, np.zeros(hi - lo, dtype=np.int64)) ^ code_arr[np.maximum(0, k_all[lo:hi].astype(np.int64) - 7)]
        _, P_c, w2 = div2_m7_j18(q_all[lo:hi].astype(np.int64), D_c, mux_upto=mu, j18_mode="dm1")
        assert w2 == 0
        P_arr[lo:hi] = P_c
    return P_arr


def greedy_taps_3m(name, k_all, q_all, P_all, L, h, ref_arr, tol_arr, d_warm, b_warm, rounds=3):
    t0 = time.perf_counter()
    B = 19 - L; half = 1 << (B - 1)
    H = (h & ~1) >> 1
    u_even = np.empty(N_FULL, dtype=np.int32)
    old = np.empty(N_FULL, dtype=np.uint8)
    w0 = np.empty(N_FULL, dtype=np.int64)
    w1 = np.empty(N_FULL, dtype=np.int64)
    for lo in range(0, N_FULL, 524288):
        hi = min(lo + 524288, N_FULL)
        p = P_all[lo:hi].astype(np.int64); q = q_all[lo:hi].astype(np.int64); k = k_all[lo:hi].astype(np.int64)
        ue = 2 * p + 2 * H[(p >> L) + half]
        u_even[lo:hi] = ue; old[lo:hi] = (p >> L) & 1
        y0, _ = m7_main(q, ue); y1, _ = m7_main(q, ue | 1)
        w0[lo:hi] = observable(y0, k); w1[lo:hi] = observable(y1, k)
    e0 = ((w0.astype(np.uint64) << 28) - ref_arr).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) - ref_arr).view(np.int64)
    m_rel, wx_rel, d_cur, b_cur = fast_lp_3m(w0, w1, e0, e1, tol_arr, d_warm=d_warm, bias_warm=b_warm)
    if m_rel <= 0:
        print(f"  [FAIL] {name:30s} | rel={m_rel/1e6:+7.2f}M (wx={wx_rel})", flush=True)
        return m_rel, -10**18, 0
    best_m = -10**18; best_taps = []; best_wx = -1
    for rd in range(rounds):
        v0 = e0 + apply_delta_lut(w0, d_cur) + b_cur
        v1 = e1 + apply_delta_lut(w1, d_cur) + b_cur
        sl0 = tol_arr - np.abs(v0); sl1 = tol_arr - np.abs(v1)
        both = np.array([sl0, sl1])
        mins = np.minimum(sl0, sl1)
        lim = int(np.maximum(sl0, sl1).min())
        ix = np.flatnonzero(mins < lim)
        order = np.argsort(mins[ix])
        if len(order) > 3500:
            order = order[:3500]
        ix_ord = ix[order]
        keys, A_mat = m7_taps_matrix(q_all[ix_ord], u_even[ix_ord], k_all[ix_ord])
        target = (sl1[ix_ord] > sl0[ix_ord]).astype(np.uint8) ^ old[ix_ord]
        s_mask, _ = solve_greedy_gf2_fast(A_mat, target, both[:, ix_ord], old[ix_ord], seed=2026 + rd * 13)
        used_keys = [keys[i] for i in range(len(keys)) if (s_mask >> i) & 1]
        decision = old.astype(np.int64).copy()
        for lo in range(0, N_FULL, 524288):
            hi = min(lo + 524288, N_FULL)
            decision[lo:hi] ^= eval_taps_selected(q_all[lo:hi], u_even[lo:hi], k_all[lo:hi], used_keys)
        w_fin = np.where(decision, w1, w0); e_fin = np.where(decision, e1, e0)
        # Re-solve exact locked LP with fast_lp_3m (w0=w1=w_fin, e0=e1=e_fin)
        m_fin, wx_fin, d_new, b_new = fast_lp_3m(w_fin, w_fin, e_fin, e_fin, tol_arr, d_warm=d_cur, bias_warm=b_cur)
        if m_fin > best_m:
            best_m = m_fin; best_taps = used_keys; best_wx = wx_fin
        d_cur, b_cur = d_new, b_new
    print(f"  [{'PASS' if best_m>0 else 'T_FL'}] {name:30s} | rel={m_rel/1e6:5.2f}M -> PHYS={best_m:10,d} (wx={best_wx:7d}) | ph={phase_cost(best_m):6.2f} T | taps={len(best_taps):2d} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return m_rel, best_m, len(best_taps)


def analyze_l8_carries(name, P_all, h):
    """Check exact minimum bit dependency of L=8 (8+1) carries c1=(C>>1)&1, c2=(C>>2)&1
    from (c0, fold(T_old, k)) AND from (c0, fold(T_new, k), L_new[7], T_new[0]) across ALL 3.13M!
    """
    H = (h & ~1) >> 1
    T = P_all.astype(np.int64) >> 8
    L = P_all.astype(np.int64) & 255
    hr = H[T + 1024]
    S = L + hr
    L_new = S & 255
    C = S >> 8
    T_new = T + C
    c0 = C & 1; c1 = (C >> 1) & 1; c2 = (C >> 2) & 1
    print(f"\n  === L=8 (8+1) EXACT CARRY DEPENDENCY ({name}): C in {sorted(np.unique(C).tolist())} ===")
    # Check how many folded top bits of T_old determine (c1, c2) given c0!
    sgn_o = (T < 0).astype(np.int64)
    mag_o = T ^ (-sgn_o)  # 10-bit folded magnitude T[0..9] ^ sgn! (Actually fold(T, k) is top k bits of T[:-1] ^ T[-1]!)
    for nbits in (2, 3, 4, 5, 6):
        # top nbits of 10-bit magnitude (bits 9 down to 10-nbits)
        top = mag_o >> (10 - nbits)
        key = (top << 1) | c0
        # Check collisions for c1 and c2!
        vals = (c2 << 1) | c1
        u_keys = np.unique(key)
        col_c1 = 0; col_c2 = 0
        # fast check using min/max per key
        kmax = int(key.max()) + 1
        c1_min = np.full(kmax, 9, dtype=np.int64); c1_max = np.full(kmax, -1, dtype=np.int64)
        c2_min = np.full(kmax, 9, dtype=np.int64); c2_max = np.full(kmax, -1, dtype=np.int64)
        np.minimum.at(c1_min, key, c1); np.maximum.at(c1_max, key, c1)
        np.minimum.at(c2_min, key, c2); np.maximum.at(c2_max, key, c2)
        col_c1 = int(np.sum((c1_max >= 0) & (c1_min != c1_max)))
        col_c2 = int(np.sum((c2_max >= 0) & (c2_min != c2_max)))
        print(f"    FWD (c0 + fold(T_old, {nbits})): c1_collisions={col_c1}, c2_collisions={col_c2} (care_keys={len(u_keys)}/{1<<(nbits+1)})")

    # Now check REVERSE: from (c0, fold(T_new, nbits)) OR (c0, fold(T_new, nbits), L_new[7], T_new[0])!
    # Wait: remember slot = c0 ^ T_new[0] = T_old[0], so c0 = slot ^ T_new[0] is ALREADY known!
    sgn_n = (T_new < 0).astype(np.int64)
    mag_n = T_new ^ (-sgn_n)
    l7 = (L_new >> 7) & 1
    t0 = T_new & 1
    for nbits in (2, 3, 4, 5, 6):
        top = mag_n >> (10 - nbits)
        for extra_name, extra_val, ebits in [
            ("c0 only", c0, 1),
            ("c0+L7", (c0 << 1) | l7, 2),
            ("c0+L7+T0", (c0 << 2) | (l7 << 1) | t0, 3),
        ]:
            key = (top << ebits) | extra_val
            kmax = int(key.max()) + 1
            c1_min = np.full(kmax, 9, dtype=np.int64); c1_max = np.full(kmax, -1, dtype=np.int64)
            c2_min = np.full(kmax, 9, dtype=np.int64); c2_max = np.full(kmax, -1, dtype=np.int64)
            np.minimum.at(c1_min, key, c1); np.maximum.at(c1_max, key, c1)
            np.minimum.at(c2_min, key, c2); np.maximum.at(c2_max, key, c2)
            col_c1 = int(np.sum((c1_max >= 0) & (c1_min != c1_max)))
            col_c2 = int(np.sum((c2_max >= 0) & (c2_min != c2_max)))
            if col_c1 == 0 and col_c2 == 0:
                print(f"    REV [EXACT 0-COLL!] (fold(T_new,{nbits}) + {extra_name} = {nbits+ebits} bits): c1=0, c2=0")
                break
            elif extra_name == "c0+L7+T0":
                print(f"    REV (fold(T_new,{nbits}) + {extra_name}): c1_col={col_c1}, c2_col={col_c2}")


def main():
    t0 = time.perf_counter()
    base_ref = np.load(COUNCIL / "base.npy")
    ref_arr = base_ref["ref"].copy()
    tol_arr = base_ref["tol"].copy()
    nr = np.load(HERE / "cache_nr_m7.npz")
    k_all, q_all, dr_all = nr["k"], nr["q"], nr["dr"]
    d5 = np.load(HERE / "cache_F1_5_F2_1.npz")
    P_base = d5["P"]

    H6 = [(1,12),(2,11),(3,10),(4,9),(5,8),(6,7)]
    H5 = [(2,11),(3,10),(4,9),(5,8),(6,7)]
    H4 = [(2,11),(3,10),(4,9),(5,8)]
    H3 = [(2,11),(3,10),(4,9)]
    H0 = []
    h7_std = build_h_custom(7, H6, [0,0,0,1,1,3,4,6], shift=-3)
    h8_std = build_h_custom(8, H5, [0,0,0,1,1,2,4,6], shift=-3, min_h=0)

    m0, wx0, _, _, _, d_warm, b_warm = eval_curve_3m(k_all, q_all, P_base, 7, h7_std, ref_arr, tol_arr)

    print("=== 1. EXACT ALL-3.13M FRONTEND MATRIX (a17..a12 x m18/m17) ===", flush=True)
    P_map = {"a15_m18": P_base}
    configs = [
        ("a15_m18 (BASE)",  15, 18,  0.0),
        ("a15_m17 (-2T)",   15, 17,  2.0),
        ("a14_m18 (-3.5T)", 14, 18,  3.5),
        ("a14_m17 (-5.5T)", 14, 17,  5.5),
        ("a13_m18 (-7.0T)", 13, 18,  7.0),
        ("a13_m17 (-9.0T)", 13, 17,  9.0),
        ("a12_m18 (-10.5T)",12, 18, 10.5),
        ("a16_m18 (+2.0T)", 16, 18, -2.0),
        ("a16_m17 (+0.0T)", 16, 17,  0.0),
        ("a17_m18 (+4.0T)", 17, 18, -4.0),
        ("a17_m17 (+2.0T)", 17, 17, -2.0),
    ]
    for cname, au, mu, save in configs:
        key = f"a{au}_m{mu}"
        P_arr = P_map[key] if key in P_map else build_P_3m(k_all, q_all, dr_all, au, mu)
        P_map[key] = P_arr
        r7 = eval_curve_3m(k_all, q_all, P_arr, 7, h7_std, ref_arr, tol_arr, d_warm, b_warm)
        r8 = eval_curve_3m(k_all, q_all, P_arr, 8, h8_std, ref_arr, tol_arr, d_warm, b_warm)
        print(f"  {cname:18s} | 3.13M L7={r7[0]/1e6:+7.2f}M(wx={r7[1]:7d},k={r7[4]}) || L8={r8[0]/1e6:+7.2f}M(wx={r8[1]:7d},k={r8[4]})", flush=True)

    print(f"\n=== 2. EXACT ALL-3.13M HALF-BIT PRUNING & CUBIC SHIFT SWEEP ON a17_m18 ({time.perf_counter()-t0:.1f}s) ===", flush=True)
    P17 = P_map["a17_m18"]
    # Test EVERY shift -4, -5, -6, -7 with [00001246] and [00011246] and [00000246] for nh=0, 3, 4, 5!
    nh_tests = [
        ("L7_nh5_no112_00011246_sh-4", 7, H5, [0,0,0,1,1,2,4,6], -4, None),
        ("L7_nh5_no112_00011346_sh-4", 7, H5, [0,0,0,1,1,3,4,6], -4, None),
        ("L7_nh4_00011246_sh-4",       7, H4, [0,0,0,1,1,2,4,6], -4, None),
        ("L7_nh3_00011246_sh-4",       7, H3, [0,0,0,1,1,2,4,6], -4, None),
        ("L7_nh3_00011246_sh-5",       7, H3, [0,0,0,1,1,2,4,6], -5, None),
        ("L7_nh3_00001246_sh-5",       7, H3, [0,0,0,0,1,2,4,6], -5, None),
        ("L7_nh0_00011246_sh-6",       7, H0, [0,0,0,1,1,2,4,6], -6, None),
        ("L7_nh0_00001246_sh-6",       7, H0, [0,0,0,0,1,2,4,6], -6, None),
        ("L7_nh0_00001246_sh-7",       7, H0, [0,0,0,0,1,2,4,6], -7, None),
        ("L8_nh4_00011246_sh-4",       8, H4, [0,0,0,1,1,2,4,6], -4, 0),
        ("L8_nh3_00011246_sh-4",       8, H3, [0,0,0,1,1,2,4,6], -4, 0),
        ("L8_nh3_00011246_sh-5",       8, H3, [0,0,0,1,1,2,4,6], -5, 0),
        ("L8_nh3_00001246_sh-5",       8, H3, [0,0,0,0,1,2,4,6], -5, 0),
        ("L8_nh0_00011246_sh-6",       8, H0, [0,0,0,1,1,2,4,6], -6, 0),
        ("L8_nh0_00001246_sh-6",       8, H0, [0,0,0,0,1,2,4,6], -6, 0),
        # Also test L7 H>=0!
        ("L7_nh6_00011346_Hge0_sh-3",  7, H6, [0,0,0,1,1,3,4,6], -3, 0),
        ("L7_nh6_00001346_Hge0_sh-3",  7, H6, [0,0,0,0,1,3,4,6], -3, 0),
        ("L7_nh6_00000246_Hge0_sh-3",  7, H6, [0,0,0,0,0,2,4,6], -3, 0),
        ("L8_nh5_00001246_Hge0_sh-3",  8, H5, [0,0,0,0,1,2,4,6], -3, 0),
    ]
    for nm, L, hp, mv, sh, mnh in nh_tests:
        h = build_h_custom(L, hp, mv, shift=sh, min_h=mnh)
        r = eval_curve_3m(k_all, q_all, P17, L, h, ref_arr, tol_arr, d_warm, b_warm)
        print(f"  {nm:28s} | H=[{r[2][0]:+4d},{r[2][1]:4d}] C=[{r[3][0]:+d},{r[3][1]}] | 3.13M={r[0]/1e6:+7.2f}M(wx={r[1]:7d},k={r[4]})", flush=True)

    print(f"\n=== 3. EXACT L=8 (8+1) CARRY DEPENDENCY ANALYSIS ===", flush=True)
    analyze_l8_carries("a17_m18 L8_nh5_00011246_Hge0", P17, h8_std)
    analyze_l8_carries("a15_m18 L8_nh5_00011246_Hge0", P_base, h8_std)

    print(f"\n=== 4. GREEDY PHYSICAL CNOT TAPS ON TOP CANDIDATES (ALL 3.13M!) ===", flush=True)
    h7_00001346 = build_h_custom(7, H6, [0,0,0,0,1,3,4,6], shift=-3)
    h8_00001246 = build_h_custom(8, H5, [0,0,0,0,1,2,4,6], shift=-3, min_h=0)
    tap_cands = [
        ("a15_m18 L7 [00011346]",      "a15_m18", 7, h7_std),
        ("a15_m17 L7 [00011346]",      "a15_m17", 7, h7_std),
        ("a14_m18 L7 [00011346]",      "a14_m18", 7, h7_std),
        ("a13_m18 L7 [00011346]",      "a13_m18", 7, h7_std),
        ("a16_m18 L8 [00011246] Hge0", "a16_m18", 8, h8_std),
        ("a16_m17 L8 [00011246] Hge0", "a16_m17", 8, h8_std),
        ("a17_m18 L8 [00011246] Hge0", "a17_m18", 8, h8_std),
        ("a17_m17 L8 [00011246] Hge0", "a17_m17", 8, h8_std),
        ("a17_m18 L8 [00001246] Hge0", "a17_m18", 8, h8_00001246),
        ("a17_m18 L7 [00011346]",      "a17_m18", 7, h7_std),
        ("a17_m17 L7 [00011346]",      "a17_m17", 7, h7_std),
    ]
    for nm, pkey, L, h in tap_cands:
        greedy_taps_3m(nm, k_all, q_all, P_map[pkey], L, h, ref_arr, tol_arr, d_warm, b_warm, rounds=3)

    print(f"\nALL DONE in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
