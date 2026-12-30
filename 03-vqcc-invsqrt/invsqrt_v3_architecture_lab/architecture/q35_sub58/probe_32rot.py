# SPDX-License-Identifier: Apache-2.0
"""Check if 32 arbitrary rotations (dropping bit 0 or setting delta[0] = -2^28, i.e., zeroing angle 0!)
is feasible on T1_j61_L6_D16h_4q2and or T3_j61j17_L6_D16h_4q2and (could save ~7.4 T = 260 pts!)."""
import os, sys, json
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

ARCH = Path(__file__).resolve().parent.parent
C58 = ARCH / "council58"
CURVE = ARCH / "o35_curve"
sys.path[:0] = [str(C58), str(C58 / "engine"), str(ARCH / "neon58_short"), str(CURVE)]

import explore_short as E
import test_centered as T
from short_parity import cache, batches, apply, objective, N, S
from short_body import inputs as body_inputs
from verify_full_domain_taps import build_table


def check_drop_bit0(curve_name, db_path):
    curves = json.loads((CURVE / "verified_3133452_curves.json").read_text())
    rec = [r for r in curves if r["name"] == curve_name][0]
    m = rec["meta"]
    db = np.load(db_path, mmap_mode="r")
    ref = cache()
    res = build_table(m["L"], m["D"], m["keep_half"], m["max_i"], m["cubic"], m["ub"], m["step4"])
    f_par = res[0]
    half_n = 1 << (m["B"] - 1)
    p = db["p"].astype(np.int64)
    u = 2 * p + f_par[(p >> m["L"]) + half_n]

    # Compute physical w_all
    w_all = np.empty(N, dtype=np.int64)
    for sl in batches():
        d_sl = db[sl]; u_sl = u[sl]
        keys, A = body_inputs(d_sl, u_sl & ~1)
        sel = [keys.index(tuple(bb)) for bb in rec["cnot"]]
        act = u_sl ^ np.bitwise_xor.reduce(A[:, sel], 1)
        if rec.get("x_count", 0):
            act ^= 1
        y_sl, _ = E.main_m(d_sl["q"].astype(np.int64), act, 6)
        w_all[sl] = T.obs_standard(y_sl, d_sl["k"].astype(np.int64))

    tol = ref["tol"]
    err = ((w_all.astype(np.uint64) << 28) - ref["ref"]).view(np.int64)

    # First check error breakdown by k for the 33-rot baseline!
    d33 = np.array(rec["phase_fit"]["delta"], dtype=np.int64)
    sl33 = tol - np.abs(err + apply(w_all, d33))
    print(f"\n=== {curve_name}: 33-rot margin={int(sl33.min()):,d}, phase={rec['phase']:.4f} T ===")
    k_all = db["k"].astype(np.int64)
    for kv in range(10):
        mk = (k_all == kv)
        if np.any(mk):
            print(f"  k={kv}: min_tol={int(tol[mk].min()):12,d}, max_|e|={int(np.abs(err[mk] + apply(w_all[mk], d33)).max()):12,d}, min_margin={int(sl33[mk].min()):11,d}")

    # Now test DROPPING bit b (setting angle[b] = 0 <=> delta[b] = -(1 << (28 + b))) for b = 0, 1!
    for drop_b in (0, 1):
        # Fix delta[drop_b] = -(1 << (28 + drop_b)), optimize remaining 32 deltas + optional global bias!
        fixed_d = np.zeros(33, dtype=np.int64)
        fixed_d[drop_b] = -(1 << (28 + drop_b))
        err_adj = err + apply(w_all, fixed_d)
        keep_bits = np.array([b for b in range(33) if b != drop_b], dtype=np.int64)
        # Active-set LP over 32 deltas + global bias (Wait: global bias is FREE in phase!)
        sl_cur = tol - np.abs(err_adj)
        ix = np.unique(np.r_[np.arange(256), np.argpartition(sl_cur, 3000)[:3000]])
        best_m = -10**18
        for it in range(20):
            A_m = ((w_all[ix, None] >> keep_bits) & 1).astype(np.float64)
            # Include constant bias column (free global phase!)
            A_full = np.column_stack([A_m, np.ones(len(ix))])
            a_ub = np.vstack([np.column_stack([A_full, np.ones(len(ix))]),
                              np.column_stack([-A_full, np.ones(len(ix))])])
            b_ub = np.r_[(tol[ix] - err_adj[ix]) / S, (tol[ix] + err_adj[ix]) / S]
            lp_res = linprog([0]*33 + [-1], A_ub=a_ub, b_ub=b_ub, bounds=(None, None), options=dict(threads=1))
            if not lp_res.success:
                break
            ub = float(lp_res.x[-1] * S)
            d_sub = np.rint(lp_res.x[:32] * S).astype(np.int64)
            bias = int(np.rint(lp_res.x[32] * S))
            d_full = fixed_d.copy()
            d_full[keep_bits] = d_sub
            sl_cur = tol - np.abs(err_adj + apply(w_all, d_full - fixed_d) + bias)
            m_now = int(sl_cur.min())
            if m_now > best_m:
                best_m = m_now
            if ub <= 0 or m_now >= ub - 1000:
                break
            ix = np.union1d(ix, np.argpartition(sl_cur, 2000)[:2000])
        if best_m > 0:
            # Compute 32-rotation phase cost!
            import math
            # eps = (2*pi * best_m / 2^64) / (2 * 32)
            eps = (math.pi * best_m / (2.0**64)) / 32.0
            ph32 = 0.25 + 32 * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0
            print(f"  *** [MIRACLE!!] DROP bit {drop_b} (32 ROTS!!) PASSES!! margin={best_m:,d}, phase32={ph32:.4f} T (SAVES {rec['phase'] - ph32:+.4f} T!!) ***")
        else:
            print(f"  drop bit {drop_b}: infeasible (best_m={best_m:,d}, ub={ub:,.0f})")


if __name__ == "__main__":
    check_drop_bit0("T3_j61j17_L6_D16h_4q2and", CURVE / "p_j6_1_j17.npy")
    check_drop_bit0("T1_j61_L6_D16h_4q2and", CURVE / "p_j6_1.npy")
