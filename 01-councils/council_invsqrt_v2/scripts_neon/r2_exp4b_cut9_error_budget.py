#!/usr/bin/env python3
"""
Council #6 Round 2 — Exp 4B (15-second precision diagnostic):
1. Decompose Cut 9's exact Y phase error into:
   (a) FIVE (h1 HO) error vs exact 1/sqrt(n) -> u_exact,
   (b) BM_TAIL 7-step truncation error vs exact floor/round((a<<7)/d),
   (c) Cut 9's exact R = 32 (drop bit 0) LP feasibility from Cut 9's exact 34 witnesses!
2. Test whether fixing ONLY BM_TAIL (exact 26-bit division of Cut 9's actual u, keeping FIVE unchanged!)
   or fixing ONLY FIVE (exact u, keeping Cut 9's BM_TAIL!) unlocks R = 32 (220-225 T-eq)!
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


def solve_lp_exact(A, err0, tol):
    n_rot = A.shape[1]
    c_obj = np.zeros(n_rot + 1, dtype=np.float64)
    c_obj[-1] = -1.0
    sc = 1e9
    A_ub = np.vstack([
        np.hstack([A, np.ones((len(err0), 1))]),
        np.hstack([-A, np.ones((len(err0), 1))]),
    ])
    b_ub = np.concatenate([(tol.astype(np.float64) - err0.astype(np.float64)) / sc,
                           (tol.astype(np.float64) + err0.astype(np.float64)) / sc])
    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=[(-1e4, 1e4)] * n_rot + [(None, None)], method="highs")
    if not res.success:
        return None, -1e18
    return np.round(res.x[:-1] * sc).astype(np.int64), float(res.x[-1] * sc)


def main():
    t0 = time.perf_counter()
    h_cor = correction()

    # 1) Measure exact error decomposition of Cut 9's Y across a dense 65k sample + all 34 witnesses + tail!
    rng = np.random.default_rng(7)
    xs_sub = np.unique(np.concatenate([
        np.arange(1, 1025, dtype=np.int64),
        np.array(WITNESS, dtype=np.int64),
        np.geomspace(1025, MAX_X, 30000).astype(np.int64),
        np.arange(MAX_X - 8191, MAX_X + 1, dtype=np.int64),
        rng.integers(1025, MAX_X + 1, size=25000, dtype=np.int64),
    ]))
    tar, tol = reference(xs_sub)
    k, q, P, _, _ = adjust_pre_div2(xs_sub)
    d = 2 * q + 1
    u_c9 = 2 * P + h_cor[(P >> 7) + 2048]
    y_c9, _ = num_main(q, u_c9)

    # Exact Euclidean floor/round quotient of Cut 9's ACTUAL (q, u_c9) — note Cut 9's main(q, u) computes:
    #   h = ((1<<27)+u)//(2*d), v = (1<<27)+u - (2*h+1)*d, y_top = 2*h + (v>=0), then 7 NR steps ->
    #   exact value is y_true_div = floor((a << 7) / d)  (let's check y_c9 - ((a << 7) // d)!)
    a_c9 = (1 << 27) + u_c9
    y_div_floor = (a_c9 << 7) // d
    # Wait: why did exactTail fail in r2_exp4? Check y_c9 vs y_div_floor!
    diff_tail = y_c9 - y_div_floor
    print("=== CUT 9 Y vs EXACT FLOOR((a<<7)/d) ===")
    print(f"  y_c9 - ((a<<7)//d): min={int(diff_tail.min())}, max={int(diff_tail.max())}, mean={float(diff_tail.mean()):.4f}")
    # Check exact target y_ideal = round((tar_unwrapped / 2^28) >> k) for x >= 5!
    mask5 = xs_sub >= 5
    # Exact 1/sqrt(n) in Cut 9 Y units (1 ULP of Y << k equals 2^28 in u64! So Y_ideal = (tar >> 28) / 2^k!):
    # Wait: tar is 2^64 / sqrt(x). In Cut 9, (Y << k) * 2^28 approximates tar!
    # So Y_ideal = round(2^36 / (2^k * sqrt(x))) = round(2^36 / sqrt(x * 4^k)) = round(2^36 / sqrt(n))!!
    n_5 = xs_sub[mask5] << (2 * k[mask5])
    y_ideal_f = float(1 << 36) / np.sqrt(n_5.astype(np.float64))
    y_ideal_r = np.rint(y_ideal_f).astype(np.int64)
    # Also compute exact u_ideal such that (2^27 + u_ideal)*128/d = y_ideal_f -> u_ideal = round(y_ideal_f*d/128 - 2^27)!
    u_ideal = np.rint(y_ideal_f * d[mask5] / 128.0 - float(1 << 27)).astype(np.int64)
    # Wait: compare y_c9, y_div_floor, and y_ideal_f!
    err_total_ulp = y_c9[mask5] - y_ideal_f
    err_ho_ulp = (a_c9[mask5] * 128.0 / d[mask5]) - y_ideal_f
    err_tail_ulp = y_c9[mask5] - (a_c9[mask5] * 128.0 / d[mask5])
    print(f"  Total Y err (y_c9 - y_ideal) in ULPs (2^28):   [{err_total_ulp.min():+.3f}, {err_total_ulp.max():+.3f}] (span={err_total_ulp.max()-err_total_ulp.min():.3f})")
    print(f"  HO/DIV1/DIV2 err (128*a/d - y_ideal) in ULPs:  [{err_ho_ulp.min():+.3f}, {err_ho_ulp.max():+.3f}] (span={err_ho_ulp.max()-err_ho_ulp.min():.3f})")
    print(f"  BM_TAIL+div err (y_c9 - 128*a/d) in ULPs:      [{err_tail_ulp.min():+.3f}, {err_tail_ulp.max():+.3f}] (span={err_tail_ulp.max()-err_tail_ulp.min():.3f})")
    # Check tol in ULPs (2^28) at max_x = 3,133,452:
    tol_min_ulp = float(tol.min()) / float(1 << 28)
    print(f"  Verifier tol at max_x in ULPs (2^28):          ±{tol_min_ulp:.3f} ULPs ({int(tol.min()):,} u64)")

    # 2) Exact Remez LP on Cut 9 witnesses + screen for:
    #   (A) Cut 9 R=33 (reproduce 72.0M, 234.99 T-eq!)
    #   (B) Cut 9 R=32 (drop bit 0 — does it even pass on the 65k screen? If it FAILS on 65k, it's PROVEN IMPOSSIBLE on 3.13M!)
    #   (C) Cut 9 with exact BM_TAIL (y = floor((a<<7)/d) vs round((a<<7)/d)!) at R=33 and R=32!
    #   (D) Cut 9 with exact u_ideal (no HO error, WITH Cut 9's actual BM_TAIL!) at R=33 and R=32!
    off = offset(xs_sub).astype(np.uint64) << np.uint64(61)
    y_ex_ho_c9tail = y_c9.copy()
    u_full = u_c9.copy()
    u_full[mask5] = u_ideal
    y_ex_ho_c9tail[mask5], _ = num_main(q[mask5], u_full[mask5])
    # Wait: why did exactTail fail in r2_exp4?! Look at y_div_floor vs y_c9 above:
    # Let's check exact ((a<<7)//d) AND ((a<<7)+(d>>1))//d!
    y_div_round = ((a_c9 << 7) + (d >> 1)) // d
    # Keep x<=4 identical to Cut 9 so exception offsets match!
    y_div_floor[~mask5] = y_c9[~mask5]
    y_div_round[~mask5] = y_c9[~mask5]

    def check_case(name, y_vec, drop_b):
        w = observable(y_vec, k)
        nr = 33 - drop_b
        hi = (w >> 33).astype(np.uint64) << np.uint64(61)
        lo = (w & ((1 << 33) - 1)) >> drop_b
        base = (lo.astype(np.uint64) << np.uint64(28 + drop_b)) + hi + off
        err0 = (base - tar).view(np.int64)
        # Remez cutting plane on xs_sub (starts from WITNESS + random)
        w_idx = np.unique(np.concatenate([np.where(np.isin(xs_sub, WITNESS))[0],
                                          np.linspace(0, len(xs_sub) - 1, 200, dtype=np.int64)]))
        for _ in range(8):
            A_w = ((lo[w_idx, None] >> np.arange(nr, dtype=np.int64)) & 1).astype(np.float64)
            d_int, lp_m = solve_lp_exact(A_w, err0[w_idx], tol[w_idx])
            if d_int is None:
                return {"name": name, "R": nr, "pass_65k": False, "lp_bound": None}
            corr = np.zeros(len(xs_sub), dtype=np.int64)
            for j in range(nr):
                if d_int[j]:
                    corr += np.where((lo >> j) & 1, d_int[j], 0)
            slack = tol - np.abs(((base + corr.view(np.uint64)) - tar).view(np.int64))
            mn = int(slack.min())
            if (lp_m - mn) < 5e3:
                break
            worst_i = np.argpartition(slack, 40)[:40]
            new_w = np.unique(np.concatenate([w_idx, worst_i]))
            if len(new_w) == len(w_idx):
                break
            w_idx = new_w
        c_rot = price_rot(nr, mn, 2) if mn > 0 else None
        return {"name": name, "R": nr, "pass_65k": bool(mn > 0), "min_slack_65k": mn,
                "lp_bound_65k": int(round(lp_m)), "C_rot_65k": round(c_rot, 4) if c_rot else None}

    print("\n=== EXACT REMEZ LP DIAGNOSTIC ON 65k SCREEN (INCLUDING ALL 34 CUT 9 WITNESSES) ===")
    diag = []
    for nm, yv, db in [
        ("Cut9_actual_R33",          y_c9,           0),
        ("Cut9_actual_R32_drop0",    y_c9,           1),
        ("Cut9_exactFloorDiv_R33",   y_div_floor,    0),
        ("Cut9_exactFloorDiv_R32",   y_div_floor,    1),
        ("Cut9_exactRoundDiv_R33",   y_div_round,    0),
        ("Cut9_exactRoundDiv_R32",   y_div_round,    1),
        ("Cut9_exactHO_c9Tail_R33",  y_ex_ho_c9tail, 0),
        ("Cut9_exactHO_c9Tail_R32",  y_ex_ho_c9tail, 1),
    ]:
        r = check_case(nm, yv, db)
        diag.append(r)
        print(f"  {nm:26s}: R={r['R']} | pass_65k={str(r['pass_65k']):5s} | slack={r['min_slack_65k']:13,d} | C_rot_65k={r['C_rot_65k']}")

    out = {
        "y_error_ulp_breakdown": {
            "total_min_ulp": round(float(err_total_ulp.min()), 4),
            "total_max_ulp": round(float(err_total_ulp.max()), 4),
            "ho_min_ulp": round(float(err_ho_ulp.min()), 4),
            "ho_max_ulp": round(float(err_ho_ulp.max()), 4),
            "tail_min_ulp": round(float(err_tail_ulp.min()), 4),
            "tail_max_ulp": round(float(err_tail_ulp.max()), 4),
            "tol_min_ulp": round(tol_min_ulp, 4),
        },
        "remez_diagnostics": diag,
        "rss_mb": round(psutil.Process().memory_info().rss / (1024 * 1024), 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r2_exp4b_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path} | RSS={out['rss_mb']} MB | elapsed={out['elapsed_s']}s")


if __name__ == "__main__":
    main()
