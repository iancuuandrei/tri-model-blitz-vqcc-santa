# SPDX-License-Identifier: Apache-2.0
"""Blazing-fast (<60s total!) EXACT 3,133,452-input master screen for Q=36 m=7:
  1. Part 1: ALL non-wrapping (j6_mode, j7_mode) DIV1 rounding rules (j6_1 analogue on m=7!)
  2. Part 2: Telescoping DIV1 (a17..a12) x DIV2 (m18..m15, dm1) matrix (incl. j18 cin variants!)
  3. Part 3: L=7 & L=8 (8+1!) curve goldmine (nh=6..0, 0-AND Walsh / 1-AND / 2-AND cubics, H>=0)
             on a15_m18 (0 extra T), a16_m18, a17_m18, a15_m17, and best Part 1 frontend!
  4. Part 4: Exact L=8 (8+1) carry structure (C in [0,4], A-partition, exact bit-dependency).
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
from screen_q36_mega_wins import build_h_custom, div1_m7_j567

S_UNIT = float(1 << 28)
BITS33 = np.arange(33, dtype=np.int64)


def apply_delta_fast(w, d):
    out = np.zeros(len(w), dtype=np.int64)
    for j in np.flatnonzero(d):
        out += ((w >> int(j)) & 1) * int(d[j])
    return out


def fast_lp_3m(w0, w1, e0, e1, tol, d_warm=None, bias_warm=0):
    """Exact cutting-plane minimax LP over ALL 3,133,452 inputs in ~1.2s!"""
    d = d_warm.copy() if d_warm is not None else np.zeros(33, dtype=np.int64)
    bias = int(bias_warm)
    v0 = e0 + apply_delta_fast(w0, d) + bias
    v1 = e1 + apply_delta_fast(w1, d) + bias
    y_lo = v1 < v0
    y_hi = v1 > v0
    ui = np.minimum(tol - np.where(y_lo, v1, v0), tol + np.where(y_hi, v1, v0))

    ix = np.union1d(np.arange(256, dtype=np.int64), np.argpartition(ui, 300)[:300])
    for it in range(10):
        wa = np.r_[np.where(y_lo[ix], w1[ix], w0[ix]), np.where(y_hi[ix], w1[ix], w0[ix])]
        ea_lo = np.where(y_lo[ix], e1[ix], e0[ix])
        ea_hi = np.where(y_hi[ix], e1[ix], e0[ix])
        A = ((wa[:, None] >> BITS33) & 1).astype(np.float64)
        A = np.column_stack([A, np.ones(len(A))])
        A[len(ix):] *= -1.0
        a_ub = np.column_stack([A, np.ones(len(A))])
        b_ub = np.r_[(tol[ix] - ea_lo) / S_UNIT, (tol[ix] + ea_hi) / S_UNIT]
        res = linprog([0.0] * 34 + [-1.0], A_ub=a_ub, b_ub=b_ub, bounds=(None, None), method="highs")
        if not res.success:
            return -10**18, -1, d, bias
        z = res.x * S_UNIT
        d = np.rint(z[:33]).astype(np.int64)
        bias = int(round(z[33]))
        v0 = e0 + apply_delta_fast(w0, d) + bias
        v1 = e1 + apply_delta_fast(w1, d) + bias
        y_lo = v1 < v0
        y_hi = v1 > v0
        ui = np.minimum(tol - np.where(y_lo, v1, v0), tol + np.where(y_hi, v1, v0))
        m_cur = int(ui.min())
        if m_cur >= z[-1] - 50000:
            break
        ix = np.union1d(ix, np.argpartition(ui, 150)[:150])
    both_max = np.maximum(tol - np.abs(v0), tol - np.abs(v1))
    wx = int(np.argmin(both_max)) + 1
    return int(both_max[wx - 1]), wx, d, bias


def eval_curve_3m(k_all, q_all, P_all, L, h, base_ref, d_warm=None, bias_warm=0):
    B = 19 - L; half = 1 << (B - 1)
    H = (h & ~1) >> 1
    w0 = np.empty(N_FULL, dtype=np.int64)
    w1 = np.empty(N_FULL, dtype=np.int64)
    C_min = 999; C_max = -999; H_min = 9999; H_max = -9999
    for lo in range(0, N_FULL, 262144):
        hi = min(lo + 262144, N_FULL)
        p = P_all[lo:hi].astype(np.int64)
        q = q_all[lo:hi].astype(np.int64)
        k = k_all[lo:hi].astype(np.int64)
        hr = H[(p >> L) + half]
        ue = 2 * p + 2 * hr
        if ue.min() < -524288 or (ue | 1).max() >= 524288:
            return -10**18, -1, (0, 0), (0, 0), -1
        sf = int(np.sum((ue ^ p) < 0))
        if sf:
            return -10**17, -sf, (0, 0), (0, 0), -1
        cr = ((p & ((1 << L) - 1)) + hr) >> L
        H_min = min(H_min, int(hr.min())); H_max = max(H_max, int(hr.max()))
        C_min = min(C_min, int(cr.min())); C_max = max(C_max, int(cr.max()))
        y0, _ = m7_main(q, ue); y1, _ = m7_main(q, ue | 1)
        w0[lo:hi] = observable(y0, k); w1[lo:hi] = observable(y1, k)
    ref = base_ref["ref"]; tol = base_ref["tol"]
    e0 = ((w0.astype(np.uint64) << 28) - ref).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) - ref).view(np.int64)
    m_rel, wx, _, _ = fast_lp_3m(w0, w1, e0, e1, tol, d_warm=d_warm, bias_warm=bias_warm)
    return m_rel, wx, (H_min, H_max), (C_min, C_max), int(k_all[wx - 1])


def div2_m7_j18(Q, D, mux_upto=18, j18_mode="dm1"):
    """Exact m=7 F2=1 DIV2 with explicit j18_mode when mux_upto <= 17."""
    V = D.astype(np.int64) << 1
    z = {1: (V < 0).astype(np.int64)}
    wraps = 0
    def dig(pos, j):
        i = pos - (9 - j)
        if i == 0 or i == 8: return np.ones_like(V)
        if 1 <= i <= 7: return (Q >> (i - 1)) & 1
        return np.zeros_like(V)
    for j in range(1, 19):
        p = (9 - j) if j <= 9 else (0 if j <= 11 else -1)
        T = np.zeros_like(V)
        for pos in range(p, 19):
            T = T + (dig(pos, j) << (pos + 1))
        if j <= 9: cin = 0
        elif j == 10: cin = z[10]
        elif j == 11: cin = dig(-1, 11)
        elif j <= mux_upto:
            cin = np.where(z[j] == 1, dig(-2, j), dig(-3, j))
        elif j == 18:
            if j18_mode == "dm1": cin = dig(-2, 18)        # v[6]
            elif j18_mode == "dm2": cin = dig(-3, 18)      # v[5]
            elif j18_mode == "1-dm1": cin = 1 - dig(-2, 18)
            elif j18_mode == "z18": cin = z[18]
            elif j18_mode == "1-z18": cin = 1 - z[18]
            elif j18_mode == "0": cin = 0
            elif j18_mode == "1": cin = 1
        else:
            cin = dig(-2, j)
        ext = (z[11] ^ (Q & 1)) if j == 12 else 0
        V_new = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + 1)))
        bits = (18 if j == 1 else 19 - j) + 1
        lo_lim = -(1 << (bits - 1)); hi_lim = (1 << (bits - 1)) - 1
        wraps += int(np.sum((V_new < lo_lim) | (V_new > hi_lim)))
        if wraps > 0:
            return None, None, wraps
        V = imodel._wrap(V_new, bits)
        z[j + 1] = (V < 0).astype(np.int64)
    _, P = imodel.quotient(z)
    return z, P, 0


def main():
    t0 = time.perf_counter()
    base_ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    nr = np.load(HERE / "cache_nr_m7.npz")
    k_all, q_all, dr_all = nr["k"], nr["q"], nr["dr"]
    code_arr = np.array([0, 1, 2], dtype=np.int64)
    d5 = np.load(HERE / "cache_F1_5_F2_1.npz")
    P_base = d5["P"]

    # Warm-start LP delta from baseline!
    H6 = [(1,12),(2,11),(3,10),(4,9),(5,8),(6,7)]
    H5 = [(2,11),(3,10),(4,9),(5,8),(6,7)]
    H4 = [(2,11),(3,10),(4,9),(5,8)]
    H3 = [(2,11),(3,10),(4,9)]
    H2 = [(2,11),(3,10)]
    H0 = []
    h7_std = build_h_custom(7, H6, [0,0,0,1,1,3,4,6], shift=-3)
    h8_std = build_h_custom(8, H5, [0,0,0,1,1,2,4,6], shift=-3)

    # Get warm start d_warm, bias_warm
    B = 12; half = 2048; H = (h7_std & ~1) >> 1
    w0 = np.empty(N_FULL, dtype=np.int64); w1 = np.empty(N_FULL, dtype=np.int64)
    for lo in range(0, N_FULL, 262144):
        hi = min(lo + 262144, N_FULL)
        p = P_base[lo:hi].astype(np.int64); q = q_all[lo:hi].astype(np.int64); k = k_all[lo:hi].astype(np.int64)
        ue = 2 * p + 2 * H[(p >> 7) + half]
        y0, _ = m7_main(q, ue); y1, _ = m7_main(q, ue | 1)
        w0[lo:hi] = observable(y0, k); w1[lo:hi] = observable(y1, k)
    e0 = ((w0.astype(np.uint64) << 28) - base_ref["ref"]).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) - base_ref["ref"]).view(np.int64)
    m0, wx0, d_warm, b_warm = fast_lp_3m(w0, w1, e0, e1, base_ref["tol"])
    print(f"Warm-start BASE L7: rel={m0/1e6:+.2f}M (wx={wx0}) in {time.perf_counter()-t0:.1f}s\n", flush=True)

    # === PART 1: NON-WRAPPING (j6_mode, j7_mode) ON ALL 3.13M ===
    print("=== PART 1: ALL NON-WRAPPING (j6_mode, j7_mode) ON ALL 3.13M ===", flush=True)
    rng = np.random.default_rng(7)
    idx_sub = np.unique(np.r_[np.arange(0, 4096), np.arange(N_FULL - 4096, N_FULL), rng.integers(0, N_FULL, 60000)])
    q_sub = q_all[idx_sub].astype(np.int64); dr_sub = dr_all[idx_sub].astype(np.int64)
    for m6 in ["s6", "1-s6", "1-s5", "s5", "1-s4", "s4", "0", "1", "dm1"]:
        for m7 in ["mux", "s7", "1-s7", "dm1", "dm2", "0", "1"]:
            _, _, wr = div1_m7_j567(q_sub, dr_sub, m6, m7, adapt_upto=15)
            if wr == 0:
                wr_all = 0
                P_arr = np.empty(N_FULL, dtype=np.int32)
                for lo in range(0, N_FULL, 262144):
                    hi = min(lo + 262144, N_FULL)
                    s1, _, wr_c = div1_m7_j567(q_all[lo:hi].astype(np.int64), dr_all[lo:hi].astype(np.int64), m6, m7, adapt_upto=15)
                    if wr_c > 0: wr_all = wr_c; break
                    D_c = imodel.div2_dividend(s1, np.zeros(hi - lo, dtype=np.int64)) ^ code_arr[np.maximum(0, k_all[lo:hi].astype(np.int64) - 7)]
                    _, P_c, w2 = div2_m7_param(q_all[lo:hi].astype(np.int64), D_c, mux_upto=18)
                    if w2 > 0: wr_all = w2; break
                    P_arr[lo:hi] = P_c
                if wr_all == 0:
                    m_rel, wx, _, _, wk = eval_curve_3m(k_all, q_all, P_arr, 7, h7_std, base_ref, d_warm, b_warm)
                    print(f"  [0-WRAP] j6={m6:4s} j7={m7:4s} | L7 rel={m_rel/1e6:+7.2f}M (wx={wx:7d}, k={wk})", flush=True)

    # === PART 2: TELESCOPING DIV1 x DIV2 + j18 MODES ===
    print(f"\n=== PART 2: TELESCOPING DIV1 x DIV2 & j18 VARIANTS ({time.perf_counter()-t0:.1f}s) ===", flush=True)
    D_cache = {}
    for au in (17, 16, 15, 14, 13):
        D_arr = np.empty(N_FULL, dtype=np.int32)
        for lo in range(0, N_FULL, 262144):
            hi = min(lo + 262144, N_FULL)
            s1, _, wr = div1_m7_param(q_all[lo:hi].astype(np.int64), dr_all[lo:hi].astype(np.int64), adapt_upto=au)
            assert wr == 0
            D_arr[lo:hi] = imodel.div2_dividend(s1, np.zeros(hi - lo, dtype=np.int64)) ^ code_arr[np.maximum(0, k_all[lo:hi].astype(np.int64) - 7)]
        D_cache[au] = D_arr

    P_saved = {"a15_m18": P_base}
    matrix_tests = [
        ("a15_m18 (BASE)",    15, 18, "dm1",  0.0),
        ("a15_m17_dm1(v6)",   15, 17, "dm1",  2.0),
        ("a15_m17_dm2(v5)",   15, 17, "dm2",  2.0),
        ("a15_m17_z18",       15, 17, "z18",  2.0),
        ("a15_m17_0",         15, 17, "0",    2.0),
        ("a15_m17_1",         15, 17, "1",    2.0),
        ("a15_m16_dm1",       15, 16, "dm1",  4.5),
        ("a15_dm1 (TELESC!)", 15, 11, "dm1", 14.0),
        ("a16_m18",           16, 18, "dm1", -2.0),
        ("a16_m17_dm1(v6)",   16, 17, "dm1",  0.0),
        ("a17_m18",           17, 18, "dm1", -4.0),
        ("a17_m17_dm1(v6)",   17, 17, "dm1", -2.0),
        ("a17_m17_dm2(v5)",   17, 17, "dm2", -2.0),
        ("a17_m16_dm1",       17, 16, "dm1",  0.5),
        ("a17_m15_dm1",       17, 15, "dm1",  3.0),
        ("a17_dm1 (TELESC!)", 17, 11, "dm1", 10.0),
        ("a14_m18",           14, 18, "dm1",  3.5),
        ("a14_m17_dm1(v6)",   14, 17, "dm1",  5.5),
        ("a13_m18",           13, 18, "dm1",  7.0),
    ]
    for cname, au, mu, j18m, save in matrix_tests:
        D_arr = D_cache[au]
        P_arr = np.empty(N_FULL, dtype=np.int32)
        wr_all = 0
        for lo in range(0, N_FULL, 262144):
            hi = min(lo + 262144, N_FULL)
            _, P_c, w2 = div2_m7_j18(q_all[lo:hi].astype(np.int64), D_arr[lo:hi].astype(np.int64), mux_upto=mu, j18_mode=j18m)
            if w2 > 0: wr_all = w2; break
            P_arr[lo:hi] = P_c
        if wr_all > 0:
            print(f"  [WRAP] {cname:20s} ({save:+5.1f}T) | wraps={wr_all}", flush=True)
            continue
        if cname in ("a16_m18", "a17_m18", "a15_m17_dm1(v6)", "a17_m17_dm1(v6)"):
            P_saved[cname] = P_arr.copy()
        m7, wx7, _, _, k7 = eval_curve_3m(k_all, q_all, P_arr, 7, h7_std, base_ref, d_warm, b_warm)
        m8_str = ""
        if m7 > 2e7:
            m8, wx8, _, _, _ = eval_curve_3m(k_all, q_all, P_arr, 8, h8_std, base_ref, d_warm, b_warm)
            m8_str = f" || L8={m8/1e6:+6.2f}M(wx={wx8})"
        print(f"  {cname:20s} ({save:+5.1f}T) | L7={m7/1e6:+7.2f}M(wx={wx7:7d},k={k7}){m8_str}", flush=True)

    # === PART 3: L=7 & L=8 CURVE GOLDMINE ===
    print(f"\n=== PART 3: L=7 & L=8 CURVE GOLDMINE ({time.perf_counter()-t0:.1f}s) ===", flush=True)
    tests = [
        ("L7_nh6_00011346_sh-3", 7, H6, [0,0,0,1,1,3,4,6], -3, None, None),
        ("L7_nh6_00000246_sh-3", 7, H6, [0,0,0,0,0,2,4,6], -3, None, None),
        ("L7_nh6_00000246_Hge0", 7, H6, [0,0,0,0,0,2,4,6], -2, 2040, 0),
        ("L7_nh6_00000044_sh-3", 7, H6, [0,0,0,0,0,0,4,4], -3, None, None),
        ("L7_nh6_00000046_sh-3", 7, H6, [0,0,0,0,0,0,4,6], -3, None, None),
        ("L7_nh6_00000244_sh-3", 7, H6, [0,0,0,0,0,2,4,4], -3, None, None),
        ("L7_nh6_00000000_sh-3", 7, H6, [0,0,0,0,0,0,0,0], -3, None, None),
        ("L7_nh5_00011346_sh-3", 7, H5, [0,0,0,1,1,3,4,6], -3, None, None),
        ("L7_nh4_00011346_sh-3", 7, H4, [0,0,0,1,1,3,4,6], -3, None, None),
        ("L7_nh3_00011346_sh-4", 7, H3, [0,0,0,1,1,3,4,6], -4, None, None),
        ("L7_nh3_00000246_sh-4", 7, H3, [0,0,0,0,0,2,4,6], -4, None, None),
        ("L7_nh3_00000246_Hge0", 7, H3, [0,0,0,0,0,2,4,6], -4, None, 0),
        ("L7_nh2_00011346_sh-4", 7, H2, [0,0,0,1,1,3,4,6], -4, None, None),
        ("L7_nh0_00011346_sh-6", 7, H0, [0,0,0,1,1,3,4,6], -6, None, None),
        ("L7_nh0_00000246_sh-6", 7, H0, [0,0,0,0,0,2,4,6], -6, None, None),
        # L=8 (8+1!)
        ("L8_nh5_00011246_sh-3", 8, H5, [0,0,0,1,1,2,4,6], -3, None, None),
        ("L8_nh5_00011246_Hge0", 8, H5, [0,0,0,1,1,2,4,6], -3, None, 0),
        ("L8_nh5_00000246_sh-3", 8, H5, [0,0,0,0,0,2,4,6], -3, None, None),
        ("L8_nh5_00000246_Hge0", 8, H5, [0,0,0,0,0,2,4,6], -3, None, 0),
        ("L8_nh5_00000246_sh-2", 8, H5, [0,0,0,0,0,2,4,6], -2, 2040, 0),
        ("L8_nh5_00000044_sh-3", 8, H5, [0,0,0,0,0,0,4,4], -3, None, None),
        ("L8_nh4_00011246_sh-3", 8, H4, [0,0,0,1,1,2,4,6], -3, None, None),
        ("L8_nh3_00011246_sh-4", 8, H3, [0,0,0,1,1,2,4,6], -4, None, None),
        ("L8_nh3_00000246_sh-4", 8, H3, [0,0,0,0,0,2,4,6], -4, None, None),
        ("L8_nh2_00011246_sh-4", 8, H2, [0,0,0,1,1,2,4,6], -4, None, None),
        ("L8_nh0_00011246_sh-6", 8, H0, [0,0,0,1,1,2,4,6], -6, None, None),
        ("L8_nh0_00000246_sh-6", 8, H0, [0,0,0,0,0,2,4,6], -6, None, None),
    ]
    for fname in ("a15_m18", "a17_m18"):
        print(f"\n--- Frontend: {fname} ---", flush=True)
        P_arr = P_saved[fname]
        for tname, L, hp, mv, sh, mxh, mnh in tests:
            h = build_h_custom(L, hp, mv, shift=sh, max_h=mxh, min_h=mnh)
            m_rel, wx, hr, cr, wk = eval_curve_3m(k_all, q_all, P_arr, L, h, base_ref, d_warm, b_warm)
            tag = "GOLD" if m_rel > 5e7 else ("PASS" if m_rel > 2e7 else ("MARG" if m_rel > 0 else "FAIL"))
            print(f"  [{tag}] {fname}_{tname:21s} | H=[{hr[0]:+4d},{hr[1]:4d}] C=[{cr[0]:+d},{cr[1]}] | rel={m_rel/1e6:+7.2f}M (wx={wx:7d},k={wk})", flush=True)

    # === PART 4: EXACT L=8 (8+1) CARRY STRUCTURE ===
    print(f"\n=== PART 4: EXACT L=8 (8+1) CARRY STRUCTURE ({time.perf_counter()-t0:.1f}s) ===", flush=True)
    for fname in ("a15_m18", "a17_m18"):
        P_arr = P_saved[fname]
        for cname, hp, mv, sh in [
            ("L8_nh5_00000246_Hge0", H5, [0,0,0,0,0,2,4,6], -3),
            ("L8_nh3_00000246_sh-4", H3, [0,0,0,0,0,2,4,6], -4),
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
                  f"A_old0={sorted(np.unique(C8[A_old==0]).tolist())} A_old1={sorted(np.unique(C8[A_old==1]).tolist())} "
                  f"A_new0={sorted(np.unique(C8[A_new==0]).tolist())} A_new1={sorted(np.unique(C8[A_new==1]).tolist())} "
                  f"c2!=~A0&~c0:{int(np.sum(c2!=((1-A_old)&(1-c0))))} c2!=~An&~c0:{int(np.sum(c2!=((1-A_new)&(1-c0))))}", flush=True)

    print(f"\nALL DONE in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
