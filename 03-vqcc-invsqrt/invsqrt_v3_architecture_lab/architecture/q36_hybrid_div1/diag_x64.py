# SPDX-License-Identifier: Apache-2.0
import os, sys, time
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import screen_phase1_3m as S
import router_lin, endpoint_opt

x, kr, qi, dri, target, tol = S.load_domain_and_ref()
off = S.offset(x).astype(np.uint64) << 61
cx = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, kr - 7)]
h = S.correction()

def quick_lp(q, U, k_route, target, tol, off_arr, use_clean=False, start_ix=63, label=""):
    q_s = q[start_ix:]; u_ev = U[start_ix:] & ~1; k_s = k_route[start_ix:]
    t_s = target[start_ix:]; tol_s = tol[start_ix:]; off_s = off_arr[start_ix:]
    N = len(q_s)
    obs_fn = router_lin.observable_lin if use_clean else endpoint_opt.observable
    w0 = np.empty(N, dtype=np.int64); w1 = np.empty(N, dtype=np.int64)
    for lo in range(0, N, 524288):
        hi = min(lo + 524288, N); sl = slice(lo, hi)
        y0, _ = S.skip_main(q_s[sl], u_ev[sl])
        y1, _ = S.skip_main(q_s[sl], u_ev[sl] | 1)
        w0[sl] = obs_fn(y0, k_s[sl])
        w1[sl] = obs_fn(y1, k_s[sl])
    e0 = ((w0.astype(np.uint64) << 28) + off_s - t_s).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) + off_s - t_s).view(np.int64)

    med = int(np.median(e0))
    pick1 = np.abs(e1 - med) < np.abs(e0 - med)
    rand_idx = np.random.default_rng(777).integers(min(512, N - 1), N, 2500)
    S_sc = float(1 << 28)
    bits = np.arange(33)
    c_obj = np.zeros(35); c_obj[-1] = -1.0
    vals = np.arange(256, dtype=np.int64)
    d_pad = np.zeros(40, dtype=np.int64)

    for outer in range(4):
        wb = np.where(pick1, w1, w0); eb = np.where(pick1, e1, e0)
        raw_sl = tol_s - np.abs(eb - int(np.median(eb)))
        idx = np.unique(np.concatenate([np.arange(min(512, N)), np.argpartition(raw_sl, 2500)[:2500], rand_idx]))
        lm_best = -10**18; d_best = np.zeros(33, dtype=np.int64); b_best = 0; wx_best = -1; lp_last = 0.0
        for it in range(20):
            A = ((wb[idx, None] >> bits) & 1).astype(np.float64)
            Ab = np.column_stack([A, np.ones(len(idx))])
            A_ub = np.vstack([np.column_stack([Ab, np.ones(len(idx))]), np.column_stack([-Ab, np.ones(len(idx))])])
            b_ub = np.concatenate([(tol_s[idx] - eb[idx]) / S_sc, (tol_s[idx] + eb[idx]) / S_sc])
            res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=(None, None), method="highs")
            if not res.success: return -10**18, -1
            lp_last = float(res.x[-1] * S_sc)
            d_new = np.rint(res.x[:33] * S_sc).astype(np.int64)
            b_new = int(round(res.x[33] * S_sc))
            d_pad[:] = 0; d_pad[:33] = d_new
            M_lut = (((vals[:, None] >> np.arange(8)) & 1) @ d_pad.reshape(5, 8).T).T
            z = eb + b_new
            for j in range(5): z += M_lut[j, (wb >> (8 * j)) & 255]
            sl = tol_s - np.abs(z)
            lm = int(sl.min())
            if lm > lm_best:
                lm_best = lm; wx_best = int(np.argmin(sl)) + 1 + start_ix; d_best = d_new; b_best = b_new
            if lp_last - lm < 5000.0:
                break
            w_idx = np.argpartition(sl, 800)[:800]
            new_idx = np.union1d(idx, w_idx)
            if len(new_idx) == len(idx): break
            idx = new_idx
        d_pad[:] = 0; d_pad[:33] = d_best
        M_lut = (((vals[:, None] >> np.arange(8)) & 1) @ d_pad.reshape(5, 8).T).T
        z0 = e0 + b_best; z1 = e1 + b_best
        for j in range(5):
            z0 += M_lut[j, (w0 >> (8 * j)) & 255]
            z1 += M_lut[j, (w1 >> (8 * j)) & 255]
        np1 = np.abs(z1) < np.abs(z0)
        if np.array_equal(np1, pick1): break
        pick1 = np1
    print(f"  [{label:36s}] R33={lm_best:+12,d} (lp={lp_last:+11,.0f}, wx={wx_best:7d}, ph={S.phase_charge(lm_best):7.4f} T)", flush=True)
    return lm_best, wx_best

# 1. Test K=4, 5, 6 (dm1) on x >= 64 (k <= 7) AND on ALL x >= 4 with ZERO CODE XOR (post-DIV2 FOLD_K!)
for K, cm, bu in [(4, "1ms", 0), (4, "1ms", -1), (4, "s", 0), (5, "1ms", 0), (5, "s", 0), (6, "s", 0)]:
    _, D, _ = S.div1_hyb_exact_hw(qi, dri, K=K, F1=5, cut_mode=cm, bias_uK=bu)
    # Test A: with CODE XOR on x >= 64 (same as no CODE XOR on x >= 64!)
    P_sk, _ = S.div2_hw(qi, D ^ cx, mode="skip")
    U_sk = 2 * P_sk + h[(P_sk >> 7) + 2048]
    quick_lp(qi, U_sk, kr, target, tol, off, use_clean=False, start_ix=63, label=f"K={K} {cm:3s} bu={bu:+d} + skip (x>=64)")
    # Test B: with ZERO CODE XOR (post-DIV2 FOLD_K) on ALL x >= 4 with clean router!
    P_no, _ = S.div2_hw(qi, D, mode="skip")
    U_no = 2 * P_no + h[(P_no >> 7) + 2048]
    quick_lp(qi, U_no, kr, target, tol, off, use_clean=True, start_ix=3, label=f"K={K} {cm:3s} bu={bu:+d} + skip NO_XOR(x>=4)")

# Also test K=4 + DIV2_dm1 on x >= 64!
for K, cm, bu in [(4, "1ms", 0), (4, "1ms", -1), (5, "1ms", 0), (5, "s", 0)]:
    _, D, _ = S.div1_hyb_exact_hw(qi, dri, K=K, F1=5, cut_mode=cm, bias_uK=bu)
    for d2m in ("dm1_s", "dm1_1ms"):
        P, _ = S.div2_hw(qi, D ^ cx, mode=d2m)
        U = 2 * P + h[(P >> 7) + 2048]
        quick_lp(qi, U, kr, target, tol, off, use_clean=False, start_ix=63, label=f"K={K} {cm:3s} bu={bu:+d} + {d2m:7s} (x>=64)")
