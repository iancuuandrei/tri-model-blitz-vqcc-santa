#!/usr/bin/env python3
"""
Council #6 Round 2 — Exp 4C (15-second exact all-3.13M verification):
1. Certifies Cut9_actual_R32_drop0 (ZERO arithmetic changes to Cut 9, just dropping rotation j=0!)
   over ALL 3,133,452 legal inputs via exact iterative Remez LP!
2. Splits Cut 9's [-3.18, +2.72] ULP HO/DIV1/DIV2 error into:
   - DIV1/DIV2 (P approximation) vs
   - FIVE (h[(P>>7)+2048] vs exact continuous h(P) = (3/8) t^2 - (5/16) t^3 + ...)!
"""
import os, sys, json, math, time, psutil
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from scipy.optimize import linprog

SRC_CR = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_xhigh_sub52k_breaker\src_cr"
sys.path.insert(0, SRC_CR)
sys.path.insert(0, os.path.join(SRC_CR, "vendor"))

from angles import WITNESS
from exception import adjust_pre_div2, offset
from folded import correction
from numeric import main as num_main, reference
from router import observable

MAX_X = 3_133_452


def price_rot(n_rot, margin_u64, t_direct=2):
    if margin_u64 <= 0:
        return None
    eps = math.pi * float(margin_u64) / (float(1 << 64) * n_rot)
    return (t_direct + n_rot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0


def solve_lp(lo, base, tar, tol, nr=32):
    err0 = (base - tar).view(np.int64)
    A = ((lo[:, None] >> np.arange(nr, dtype=np.int64)) & 1).astype(np.float64)
    c_obj = np.zeros(nr + 1, dtype=np.float64)
    c_obj[-1] = -1.0
    sc = 1e9
    A_ub = np.vstack([
        np.hstack([A, np.ones((len(err0), 1))]),
        np.hstack([-A, np.ones((len(err0), 1))]),
    ])
    b_ub = np.concatenate([(tol.astype(np.float64) - err0.astype(np.float64)) / sc,
                           (tol.astype(np.float64) + err0.astype(np.float64)) / sc])
    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=[(-1e4, 1e4)] * nr + [(None, None)], method="highs")
    if not res.success:
        return None, -1e18
    return np.round(res.x[:-1] * sc).astype(np.int64), float(res.x[-1] * sc)


def eval_cut9_r32(xs, h_cor):
    k, q, P, _, _ = adjust_pre_div2(xs)
    u = 2 * P + h_cor[(P >> 7) + 2048]
    y, _ = num_main(q, u)
    w = observable(y, k)
    off = offset(xs).astype(np.uint64) << np.uint64(61)
    hi = (w >> 33).astype(np.uint64) << np.uint64(61)
    lo = (w & ((1 << 33) - 1)) >> 1
    base = (lo.astype(np.uint64) << np.uint64(29)) + hi + off
    return lo, base, k, q, P, u


def main():
    t0 = time.perf_counter()
    h_cor = correction()

    # Fast exact error decomposition of HO/DIV1/DIV2 on 65k sample:
    xs_d = np.unique(np.concatenate([np.arange(5, 1025, dtype=np.int64),
                                     np.geomspace(1025, MAX_X, 30000).astype(np.int64)]))
    k_d, q_d, P_d, _, _ = adjust_pre_div2(xs_d)
    d_d = 2 * q_d + 1
    n_d = xs_d << (2 * k_d)
    # Exact continuous P_exact: remember (2^27 + u)/d ≈ 2^29 / sqrt(n) -> u_exact = d * 2^29 / sqrt(n) - 2^27!
    # Wait: in CR7, n = d^2 * 4 + delta (actually d = 2q+1, a_cen = 4*d = 8q+4? Check: n = (2d)^2 + delta -> sqrt(n) = 2d * sqrt(1 + t), t = delta/(4d^2)!)
    # 1 / sqrt(1 + t) = 1 - t/2 + 3/8 t^2 - 5/16 t^3 + 35/128 t^4 - ...
    # P approximates -t/2 * 2^26 (so 2*P approximates -t/2 * 2^27!), and h(P) approximates (+3/8 t^2 - 5/16 t^3 + ...) * 2^27!
    t_exact = (n_d.astype(np.float64) - 4.0 * (d_d.astype(np.float64) ** 2)) / (4.0 * (d_d.astype(np.float64) ** 2))
    # Wait: check scale of P vs -t_exact/2 * 2^26!
    p_exact_f = -0.5 * t_exact * float(1 << 26)
    h_exact_f = (1.0 / np.sqrt(1.0 + t_exact) - (1.0 - 0.5 * t_exact)) * float(1 << 27)
    u_c9_d = 2 * P_d + h_cor[(P_d >> 7) + 2048]
    u_ideal_d = (1.0 / np.sqrt(1.0 + t_exact) - 1.0) * float(1 << 27)
    # Convert u errors into Y ULPs (= * 128 / d):
    scale_ulp = 128.0 / d_d.astype(np.float64)
    e_p_ulp = (2.0 * (P_d - p_exact_f)) * scale_ulp
    e_h_ulp = (h_cor[(P_d >> 7) + 2048] - h_exact_f) * scale_ulp
    e_tot_u = (u_c9_d - u_ideal_d) * scale_ulp
    print("=== EXACT HO / DIV1-DIV2 ERROR SPLIT (IN Y ULPs = 2^28) ===")
    print(f"  2*(P - P_exact) [DIV1+DIV2 error]:  [{e_p_ulp.min():+.3f}, {e_p_ulp.max():+.3f}] (span={e_p_ulp.max()-e_p_ulp.min():.3f} ULPs)")
    print(f"  h(P) - h_exact  [FIVE/h1 error]:    [{e_h_ulp.min():+.3f}, {e_h_ulp.max():+.3f}] (span={e_h_ulp.max()-e_h_ulp.min():.3f} ULPs)")
    print(f"  Combined u - u_ideal:               [{e_tot_u.min():+.3f}, {e_tot_u.max():+.3f}] (span={e_tot_u.max()-e_tot_u.min():.3f} ULPs)")

    # Exact all-3,133,452 Remez LP certification of Cut9_actual_R32_drop0!
    wit = np.unique(np.concatenate([
        np.arange(1, 257, dtype=np.int64),
        np.array(WITNESS, dtype=np.int64),
        np.geomspace(257, MAX_X, 400).astype(np.int64),
    ]))
    best_res = None
    for it in range(4):
        lo_w, base_w, _, _, _, _ = eval_cut9_r32(wit, h_cor)
        tar_w, tol_w = reference(wit)
        d_int, lp_m = solve_lp(lo_w, base_w, tar_w, tol_w, 32)
        if d_int is None or lp_m <= 0:
            best_res = {"pass_all_3m": False, "lp_bound": int(round(lp_m)) if d_int is not None else None, "iter": it + 1}
            print(f"  Iter {it+1}: LP INFEASIBLE / lp_m={lp_m:.0f} -> PROVEN IMPOSSIBLE!")
            break
        # Full all-3,133,452 exact u64 check!
        min_slack = 1 << 62
        worst_x = -1
        n_fail = 0
        hard = []
        batch = 262144
        for start in range(1, MAX_X + 1, batch):
            stop = min(start + batch, MAX_X + 1)
            xs = np.arange(start, stop, dtype=np.int64)
            lo, base, _, _, _, _ = eval_cut9_r32(xs, h_cor)
            tar, tol = reference(xs)
            # Vectorized dot product via 4-byte lookup tables (10x faster!)
            corr = np.zeros(len(xs), dtype=np.int64)
            for b in range(4):
                sh = 8 * b
                lut = np.zeros(256, dtype=np.int64)
                for bit in range(8):
                    if sh + bit < 32 and d_int[sh + bit]:
                        for mask in range(256):
                            if (mask >> bit) & 1:
                                lut[mask] += d_int[sh + bit]
                corr += lut[(lo >> sh) & 255]
            slack = tol - np.abs(((base + corr.view(np.uint64)) - tar).view(np.int64))
            mi = int(np.argmin(slack))
            if int(slack[mi]) < min_slack:
                min_slack = int(slack[mi])
                worst_x = int(xs[mi])
            n_fail += int(np.sum(slack <= 0))
            for ii in np.argpartition(slack, 4)[:4]:
                hard.append((int(slack[ii]), int(xs[ii])))
        c_rot = price_rot(32, min_slack, 2) if min_slack > 0 else None
        print(f"  Iter {it+1}: lp_m={lp_m:12,.0f} | ALL-3.13M min_slack={min_slack:12,d} (worst_x={worst_x:,}) | n_fail={n_fail:6d} | C_rot={c_rot}")
        best_res = {
            "pass_all_3m": bool(min_slack > 0),
            "n_fail": n_fail,
            "min_slack_u64": min_slack,
            "lp_bound_u64": int(round(lp_m)),
            "worst_x": worst_x,
            "C_rot_Teq": round(c_rot, 4) if c_rot else None,
            "iter": it + 1,
        }
        if min_slack > 0 and (lp_m - min_slack) < 5e4:
            break
        hard.sort()
        new_w = np.unique(np.concatenate([wit, np.array([xx for _, xx in hard[:32]], dtype=np.int64)]))
        if len(new_w) == len(wit):
            break
        wit = new_w

    out = {
        "ho_div_split_ulp": {
            "div1_div2_P_min": round(float(e_p_ulp.min()), 4),
            "div1_div2_P_max": round(float(e_p_ulp.max()), 4),
            "five_h1_min": round(float(e_h_ulp.min()), 4),
            "five_h1_max": round(float(e_h_ulp.max()), 4),
            "combined_u_min": round(float(e_tot_u.min()), 4),
            "combined_u_max": round(float(e_tot_u.max()), 4),
        },
        "cut9_actual_R32_all3m": best_res,
        "rss_mb": round(psutil.Process().memory_info().rss / (1024 * 1024), 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r2_exp4c_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path} | RSS={out['rss_mb']} MB | elapsed={out['elapsed_s']}s")


if __name__ == "__main__":
    main()
