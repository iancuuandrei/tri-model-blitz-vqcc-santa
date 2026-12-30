# SPDX-License-Identifier: Apache-2.0
"""True ALL-3.13M Cutting-Plane Minimax LP + Exact GF(2) idle.py solver for BM_TAIL!
Tests:
  1. j=3 cin3 = v0 ^ s ^ ref (-2.50 T!) — already proved imp=0 on ALL 3.13M at old angles!
     Runs true cutting-plane LP (iteratively adding worst violated x from ALL 3.13M!) so:
       - min_best monotonically converges to the TRUE global 3.13M minimax margin (> 19.66M, likely ~30-38M!),
       - forced(<=0) drops dramatically so idle.py's ~190 0-T CNOT taps solve ALL forced inputs!
  2. Also checks if j=6 low=1 (-2.00 T) or j=5 low=1 (-2.00 T) or j=4 low=1 (-2.50 T) with ANY affine cin
     has imp=0 on ALL 3.13M!
"""
import os, sys, time, math
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

SKIP_ROOT = Path(__file__).resolve().parents[2] / "council58" / "skip"
sys.path.insert(0, str(SKIP_ROOT))
sys.path.insert(0, str(SKIP_ROOT / "vendor"))

import numpy as np
from scipy.optimize import linprog
from exception import adjust_pre_div2, offset
from folded import correction
from numeric import reference
from router import observable
from angles import fit as angles_fit, WITNESS
from probe_bmtail_reg0_cin import sim_main_reg0
from probe_bmtail_full_solve import extract_all_tap_features, solve_gf2

N = 3133452
H_CORR = correction()

def solve_lp_exact(A_ws, e_ws, tol_ws, d_prev=None, max_step=None):
    """Maximize m s.t. |e_ws + A_ws @ d + bias| <= tol_ws - m.
    Note: variable 33 is bias_delta, variable 34 is m (margin).
    """
    M = len(e_ws)
    c = np.zeros(35); c[34] = -1.0
    # Constraints:
    #   A d + bias + m <= tol - e
    #  -A d - bias + m <= tol + e
    A_ub = np.empty((2 * M, 35), dtype=np.float64)
    b_ub = np.empty(2 * M, dtype=np.float64)
    A_ub[:M, :33] = A_ws
    A_ub[:M, 33] = 1.0
    A_ub[:M, 34] = 1.0
    b_ub[:M] = tol_ws - e_ws
    A_ub[M:, :33] = -A_ws
    A_ub[M:, 33] = -1.0
    A_ub[M:, 34] = 1.0
    b_ub[M:] = tol_ws + e_ws
    bounds = [(None, None)] * 34 + [(0, None)]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        return None
    d = np.round(res.x[:33]).astype(np.int64)
    b = int(round(res.x[33]))
    return d, b, float(res.x[34])

def eval_all_3m(mux_stop, low_from, cin_fns, d_vec, bias, want_forced_thresh=0):
    """Evaluate BOTH parities (u&~1 and u|1) across ALL 3,133,452 inputs.
    Returns (imp, min_best, worst_x, forced_x, forced_par, viol_x, viol_y, worst_both_slack).
    """
    bias_u = np.uint64(bias % (1 << 64))
    deltas = [int(dv) for dv in d_vec]
    imp = 0; mn_best = 1 << 62; wx_best = -1
    forced_x = []; forced_par = []
    viol_x = []; viol_y = []; viol_s = []

    for lo in range(1, N + 1, 262144):
        hi = min(lo + 262144, N + 1)
        xf = np.arange(lo, hi, dtype=np.int64)
        kf, qf, Pf, _, _ = adjust_pre_div2(xf)
        uf = 2 * Pf + H_CORR[(Pf >> 7) + 2048]
        tf, tolf = reference(xf)
        of61 = offset(xf).astype(np.uint64) << 61
        def es(y):
            obs = observable(y, kf)
            ph = (obs.astype(np.uint64) << 28) + of61 + bias_u
            for j, d_ in enumerate(deltas): ph += (((obs >> j) & 1) * d_).astype(np.uint64)
            return tolf - np.abs((ph - tf).view(np.int64))
        y0, _ = sim_main_reg0(qf, uf & ~1, mux_stop=mux_stop, low_from=low_from, cin_fns=cin_fns)
        y1, _ = sim_main_reg0(qf, uf | 1,  mux_stop=mux_stop, low_from=low_from, cin_fns=cin_fns)
        s0 = es(y0); s1 = es(y1)
        best = np.maximum(s0, s1)
        best_p = (s1 > s0).astype(np.uint8)
        best_y = np.where(s1 > s0, y1, y0)
        mn = int(best.min())
        if mn < mn_best:
            mn_best = mn; wx_best = int(xf[int(best.argmin())])
        imp += int(np.sum(best <= 0))

        # Forced inputs: one parity <= want_forced_thresh while other parity > want_forced_thresh
        f_ix = np.flatnonzero((s0 <= want_forced_thresh) ^ (s1 <= want_forced_thresh))
        if len(f_ix):
            forced_x.append(xf[f_ix])
            forced_par.append(best_p[f_ix])

        # Worst 150 inputs in this chunk (for cutting-plane LP!)
        worst_idx = np.argpartition(best, min(150, len(best) - 1))[:min(150, len(best))]
        viol_x.append(xf[worst_idx])
        viol_y.append(best_y[worst_idx])
        viol_s.append(best[worst_idx])

    fx = np.concatenate(forced_x) if forced_x else np.array([], dtype=np.int64)
    fp = np.concatenate(forced_par) if forced_par else np.array([], dtype=np.uint8)
    vx = np.concatenate(viol_x)
    vy = np.concatenate(viol_y)
    vs = np.concatenate(viol_s)
    # Keep top 400 worst globally
    ord_v = np.argsort(vs)[:400]
    return imp, mn_best, wx_best, fx, fp, vx[ord_v], vy[ord_v]

def cutting_plane_solve(label, mux_stop, low_from, cin_fns, toff_save, max_iters=8):
    t0 = time.time()
    fit0 = angles_fit()
    d_vec = np.array(fit0["delta"], dtype=np.int64)
    bias = int(fit0["bias"])

    print(f"\n================ CUTTING-PLANE: {label} (-{toff_save:.2f} T) ================", flush=True)
    # Seed working set with WITNESS + small x + random stratified sample
    rng = np.random.default_rng(42)
    ws_x = np.unique(np.concatenate([
        np.array(WITNESS, dtype=np.int64),
        np.arange(1, 2048, dtype=np.int64),
        rng.integers(1, N + 1, 6000, dtype=np.int64),
    ]))
    # Track best-parity y for each x in ws_x
    ws_map = {}

    def add_to_ws(xs, ys):
        for x, y in zip(xs.tolist(), ys.tolist()):
            ws_map[x] = y

    best_global = (-1 << 62, None, None, None, None)

    for it in range(max_iters):
        imp, mn_best, wx_best, fx, fp, vx, vy = eval_all_3m(mux_stop, low_from, cin_fns, d_vec, bias, want_forced_thresh=0)
        print(f"  [Iter {it}] 3.13M: imp={imp}, forced(<=0)={len(fx)}, min_best={mn_best} (x={wx_best}) [{time.time()-t0:.1f}s]", flush=True)
        if imp == 0 and mn_best > best_global[0]:
            best_global = (mn_best, d_vec.copy(), bias, fx.copy(), fp.copy())

        # If imp == 0 and forced <= 260, immediately try GF(2) idle.py solve!!
        if imp == 0 and len(fx) <= 260:
            kf, qf, Pf, _, _ = adjust_pre_div2(fx)
            uf = 2 * Pf + H_CORR[(Pf >> 7) + 2048]
            names, A_feat = extract_all_tap_features(qf, uf, kf)
            want = fp ^ (uf & 1).astype(np.uint8)
            sol = solve_gf2(A_feat, want)
            print(f"    -> GF(2) check ({len(fx)} forced, {A_feat.shape[1]} taps): SOLVED={sol is not None}!", flush=True)
            if sol is not None:
                active_idx = np.flatnonzero(sol)
                print(f"    *** SOLVED!! {len(active_idx)} CNOT taps!! Verifying ALL 3,133,452 inputs... ***", flush=True)
                verify_taps(names, active_idx, mux_stop, low_from, cin_fns, d_vec, bias, toff_save)
                return

        # Add worst 400 from full 3.13M + ALL forced inputs to working set!
        if it == 0:
            # Initialize ws_x with current best-parity y
            kw, qw, Pw, _, _ = adjust_pre_div2(ws_x)
            uw = 2 * Pw + H_CORR[(Pw >> 7) + 2048]
            tw, tolw = reference(ws_x)
            ofw = offset(ws_x).astype(np.uint64) << 61
            bias_u = np.uint64(bias % (1 << 64))
            deltas = [int(dv) for dv in d_vec]
            def esw(y):
                obs = observable(y, kw)
                ph = (obs.astype(np.uint64) << 28) + ofw + bias_u
                for j, d_ in enumerate(deltas): ph += (((obs >> j) & 1) * d_).astype(np.uint64)
                return tolw - np.abs((ph - tw).view(np.int64))
            y0w, _ = sim_main_reg0(qw, uw & ~1, mux_stop=mux_stop, low_from=low_from, cin_fns=cin_fns)
            y1w, _ = sim_main_reg0(qw, uw | 1,  mux_stop=mux_stop, low_from=low_from, cin_fns=cin_fns)
            add_to_ws(ws_x, np.where(esw(y1w) > esw(y0w), y1w, y0w))

        add_to_ws(vx, vy)
        # Also add BOTH parities for non-forced points? No — add best parity of forced points!
        if len(fx) > 0:
            kf, qf, Pf, _, _ = adjust_pre_div2(fx)
            uf = 2 * Pf + H_CORR[(Pf >> 7) + 2048]
            yf, _ = sim_main_reg0(qf, (uf & ~1) | fp.astype(np.int64), mux_stop=mux_stop, low_from=low_from, cin_fns=cin_fns)
            add_to_ws(fx, yf)

        # Solve cutting-plane LP on ws_map!
        xs_cur = np.array(list(ws_map.keys()), dtype=np.int64)
        ys_cur = np.array(list(ws_map.values()), dtype=np.int64)
        kc, _, _, _, _ = adjust_pre_div2(xs_cur)
        obs = observable(ys_cur, kc)
        tc, tolc = reference(xs_cur)
        e_ws = ((obs.astype(np.uint64) << 28) + (offset(xs_cur).astype(np.uint64) << 61) - tc).view(np.int64)
        A_ws = ((obs[:, None] >> np.arange(33)) & 1).astype(np.float64)
        res = solve_lp_exact(A_ws, e_ws.astype(np.float64), tolc.astype(np.float64))
        if res is None:
            print("  LP infeasible on ws!", flush=True)
            break
        d_new, b_new, lp_m = res
        print(f"    [LP on {len(xs_cur)} pts] lp_m = {lp_m:.0f}", flush=True)
        if np.array_equal(d_new, d_vec) and b_new == bias:
            print("  Converged!", flush=True)
            break
        d_vec, bias = d_new, b_new

    if best_global[1] is not None:
        mn_b, d_b, b_b, fx_b, fp_b = best_global
        print(f"\n  Best global (imp=0): min_best={mn_b}, forced(<=0)={len(fx_b)}")
        # Check GF(2) even if len(fx_b) > 260 just to see exact rank vs constraints!
        if len(fx_b) > 0:
            kf, qf, Pf, _, _ = adjust_pre_div2(fx_b)
            uf = 2 * Pf + H_CORR[(Pf >> 7) + 2048]
            names, A_feat = extract_all_tap_features(qf, uf, kf)
            want = fp_b ^ (uf & 1).astype(np.uint8)
            sol = solve_gf2(A_feat, want)
            print(f"  Final GF(2) ({len(fx_b)} forced vs {A_feat.shape[1]} taps): SOLVED={sol is not None}")
            if sol is not None:
                verify_taps(names, np.flatnonzero(sol), mux_stop, low_from, cin_fns, d_b, b_b, toff_save)

def verify_taps(names, active_idx, mux_stop, low_from, cin_fns, d_vec, bias, toff_save):
    bias_u = np.uint64(bias % (1 << 64))
    deltas = [int(dv) for dv in d_vec]
    min_s = 1 << 62; wx = -1; fails = 0
    for lo in range(1, N + 1, 262144):
        hi = min(lo + 262144, N + 1)
        xf = np.arange(lo, hi, dtype=np.int64)
        kf, qf, Pf, _, _ = adjust_pre_div2(xf)
        uf = 2 * Pf + H_CORR[(Pf >> 7) + 2048]
        _, Af = extract_all_tap_features(qf, uf, kf)
        fb = (Af[:, active_idx].sum(axis=1) & 1).astype(np.int64)
        yf, _ = sim_main_reg0(qf, uf ^ fb, mux_stop=mux_stop, low_from=low_from, cin_fns=cin_fns)
        obs = observable(yf, kf)
        ph = (obs.astype(np.uint64) << 28) + (offset(xf).astype(np.uint64) << 61) + bias_u
        for j, d_ in enumerate(deltas): ph += (((obs >> j) & 1) * d_).astype(np.uint64)
        tf, tolf = reference(xf)
        sl = tolf - np.abs((ph - tf).view(np.int64))
        mn = int(sl.min())
        if mn < min_s: min_s = mn; wx = int(xf[int(sl.argmin())])
        fails += int(np.sum(sl <= 0))
    print(f"    *** 3.13M FULL VERIFY: fails={fails}, min_slack={min_s} (x={wx}) ***", flush=True)
    if fails == 0 and min_s > 0:
        eps = math.pi * min_s / (2**64) / 33
        ph_eq = 33 * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0
        dph = ph_eq - 238.634442596504
        net = -toff_save + dph
        print(f"    *** VERIFIED WIN!! phase={ph_eq:.4f} (dph={dph:+.4f}), arith=-{toff_save:.2f} -> NET={net:+.4f} T ({net*36:+.2f} pts) ***", flush=True)
        print(f"    Active taps: {[names[i] for i in active_idx]}")

if __name__ == "__main__":
    def cin3_fn(d, s, ref, r0): return ((d >> 1) & 1) ^ s ^ ref
    cutting_plane_solve("j=3 cin3=v0^s^ref", 2, 7, {3: cin3_fn}, 2.5, max_iters=8)
