# SPDX-License-Identifier: Apache-2.0
"""Test BOTH-PARITY IRLS LP + exact GF(2) idle.py solve on:
  1. BM_TAIL j=6, low=1, cin6=src[6]=v5 (-2.00 T! Only imp=8, forced=188 on ALL 3.13M at OLD angles!!)
  2. BM_TAIL j=(5,6), low=1, cin=(v4, v5) (-4.00 T! Only imp=21, forced=312 on ALL 3.13M at OLD angles!!)
First inspects the exact 8 (and 21) failing inputs at old angles, then runs IRLS Both-Parity LP
to push imp -> 0 AND forced(<=0) <= 160 (GF(2) idle.py rank)!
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
from scipy.sparse import csc_matrix
from exception import adjust_pre_div2, offset
from folded import correction
from numeric import reference
from router import observable
from angles import fit as angles_fit, WITNESS
from probe_bmtail_reg0_cin import sim_main_reg0
from probe_bmtail_full_solve import extract_all_tap_features, solve_gf2

N = 3133452
H_CORR = correction()

def eval_3m(low_from, d_vec, bias):
    bias_u = np.uint64(bias % (1 << 64))
    deltas = [int(dv) for dv in d_vec]
    imp_x, imp_s = [], []
    fx_l, fp_l, fbad_l = [], [], []
    tx_l = []
    mn_best = 1 << 62; wx_best = -1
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
        y0, _ = sim_main_reg0(qf, uf & ~1, mux_stop=3, low_from=low_from)
        y1, _ = sim_main_reg0(qf, uf | 1,  mux_stop=3, low_from=low_from)
        s0 = es(y0); s1 = es(y1)
        best = np.maximum(s0, s1)
        worse = np.minimum(s0, s1)
        mn = int(best.min())
        if mn < mn_best: mn_best = mn; wx_best = int(xf[int(best.argmin())])
        i_ix = np.flatnonzero(best <= 0)
        if len(i_ix):
            imp_x.append(xf[i_ix]); imp_s.append(best[i_ix])
        f_ix = np.flatnonzero((worse <= 0) & (best > 0))
        if len(f_ix):
            fx_l.append(xf[f_ix])
            fp_l.append((s1[f_ix] > s0[f_ix]).astype(np.uint8))
            fbad_l.append(worse[f_ix])
        t_ix = np.flatnonzero((worse < 20_000_000) | (best < 40_000_000))
        if len(t_ix) > 1000:
            must = np.flatnonzero((worse <= 0) | (best < 25_000_000))
            if len(must) < 1000:
                ord_w = np.argsort(worse[t_ix])[:1000]
                t_ix = np.union1d(must, t_ix[ord_w])
            else:
                t_ix = must[:2000]
        if len(t_ix): tx_l.append(xf[t_ix])
    ix = np.concatenate(imp_x) if imp_x else np.array([], dtype=np.int64)
    is_ = np.concatenate(imp_s) if imp_s else np.array([], dtype=np.int64)
    fx = np.concatenate(fx_l) if fx_l else np.array([], dtype=np.int64)
    fp = np.concatenate(fp_l) if fp_l else np.array([], dtype=np.uint8)
    fbad = np.concatenate(fbad_l) if fbad_l else np.array([], dtype=np.int64)
    tx = np.concatenate(tx_l) if tx_l else np.array([], dtype=np.int64)
    return ix, is_, mn_best, wx_best, fx, fp, fbad, tx

def run_attack(label, low_from, save_t, max_iters=6):
    t0 = time.time()
    fit0 = angles_fit()
    d_cur = np.array(fit0["delta"], dtype=np.int64)
    b_cur = int(fit0["bias"])
    print(f"\n================ {label} (low_from={low_from}, -{save_t:.2f} T) ================", flush=True)

    rng = np.random.default_rng(77)
    ws_x_set = set(WITNESS) | set(range(1, 1024)) | set(rng.integers(1, N + 1, 2500, dtype=np.int64).tolist())
    cache = {}
    def ensure_cache(xs):
        miss = [int(x) for x in xs if int(x) not in cache]
        if not miss: return
        xm = np.array(miss, dtype=np.int64)
        km, qm, Pm, _, _ = adjust_pre_div2(xm)
        um = 2 * Pm + H_CORR[(Pm >> 7) + 2048]
        y0m, _ = sim_main_reg0(qm, um & ~1, mux_stop=3, low_from=low_from)
        y1m, _ = sim_main_reg0(qm, um | 1,  mux_stop=3, low_from=low_from)
        tm, tolm = reference(xm)
        ofm = offset(xm).astype(np.uint64) << 61
        o0 = observable(y0m, km); o1 = observable(y1m, km)
        e0 = ((o0.astype(np.uint64) << 28) + ofm - tm).view(np.int64)
        e1 = ((o1.astype(np.uint64) << 28) + ofm - tm).view(np.int64)
        A0 = ((o0[:, None] >> np.arange(33)) & 1).astype(np.float64)
        A1 = ((o1[:, None] >> np.arange(33)) & 1).astype(np.float64)
        for i, x in enumerate(miss):
            cache[x] = (int(tolm[i]), int(e0[i]), int(e1[i]), A0[i], A1[i])

    # First check Iter 0!
    M_HARD = 15_000_000.0
    M_SOFT = 1_500_000.0
    for it in range(max_iters):
        ix, is_, mnb, wxb, fx, fp, fbad, tx = eval_3m(low_from, d_cur, b_cur)
        print(f"  [Iter {it}] imp={len(ix)}, forced(<=0)={len(fx)}, min_best={mnb} (x={wxb}) [{time.time()-t0:.1f}s]", flush=True)
        if it == 0 and len(ix) > 0:
            print(f"    imp xs (up to 15): {list(zip(ix[:15].tolist(), is_[:15].tolist()))}", flush=True)
        if len(fx) > 0:
            pct = np.percentile(fbad, [0, 10, 25, 50, 75, 90])
            print(f"    forced worse quantiles: {[int(v) for v in pct]}", flush=True)

        if len(ix) == 0 and len(fx) <= 170:
            kf, qf, Pf, _, _ = adjust_pre_div2(fx)
            uf = 2 * Pf + H_CORR[(Pf >> 7) + 2048]
            nms, Af = extract_all_tap_features(qf, uf, kf)
            want = fp ^ (uf & 1).astype(np.uint8)
            sol = solve_gf2(Af, want)
            print(f"    >>> GF(2) TRY ({len(fx)} forced): SOLVED = {sol is not None}!!", flush=True)
            if sol is not None:
                active = np.flatnonzero(sol)
                print(f"    *** JACKPOT!! SOLVED {label} WITH {len(active)} TAPS!! ***", flush=True)
                np.savez(Path(__file__).parent / f"bmtail_low{low_from}_sol.npz",
                         d=d_cur, bias=b_cur, active_idx=active, names=np.array(nms))
                # Full 3.13M verify!
                bias_u = np.uint64(b_cur % (1 << 64))
                deltas = [int(dv) for dv in d_cur]
                min_s = 1 << 62; wx = -1; fails = 0
                for lo in range(1, N + 1, 262144):
                    hi = min(lo + 262144, N + 1)
                    xf = np.arange(lo, hi, dtype=np.int64)
                    kf2, qf2, Pf2, _, _ = adjust_pre_div2(xf)
                    uf2 = 2 * Pf2 + H_CORR[(Pf2 >> 7) + 2048]
                    _, Af2 = extract_all_tap_features(qf2, uf2, kf2)
                    fb = (Af2[:, active].sum(axis=1) & 1).astype(np.int64)
                    yf, _ = sim_main_reg0(qf2, uf2 ^ fb, mux_stop=3, low_from=low_from)
                    obs = observable(yf, kf2)
                    ph = (obs.astype(np.uint64) << 28) + (offset(xf).astype(np.uint64) << 61) + bias_u
                    for j, d_ in enumerate(deltas): ph += (((obs >> j) & 1) * d_).astype(np.uint64)
                    tf2, tolf2 = reference(xf)
                    sl = tolf2 - np.abs((ph - tf2).view(np.int64))
                    mn = int(sl.min())
                    if mn < min_s: min_s = mn; wx = int(xf[int(sl.argmin())])
                    fails += int(np.sum(sl <= 0))
                eps = math.pi * max(1, min_s) / (2**64) / 33
                ph_eq = 33 * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0
                dph = ph_eq - 238.634442596504
                print(f"    *** 3.13M VERIFIED: fails={fails}, min_slack={min_s} (x={wx}), dph={dph:+.4f}, NET={-save_t+dph:+.4f} T ***", flush=True)
                return

        ws_x_set.update(ix.tolist())
        ws_x_set.update(fx.tolist())
        ws_x_set.update(tx.tolist())
        ws_list = sorted(ws_x_set)
        ensure_cache(ws_list)

        M_all = len(ws_list)
        tols = np.array([cache[x][0] for x in ws_list], dtype=np.float64)
        e0s  = np.array([cache[x][1] for x in ws_list], dtype=np.float64)
        e1s  = np.array([cache[x][2] for x in ws_list], dtype=np.float64)
        A0s  = np.vstack([cache[x][3] for x in ws_list])
        A1s  = np.vstack([cache[x][4] for x in ws_list])
        s0_c = tols - np.abs(e0s + A0s @ d_cur + b_cur)
        s1_c = tols - np.abs(e1s + A1s @ d_cur + b_cur)
        pick1 = s1_c > s0_c
        Ab = np.where(pick1[:, None], A1s, A0s)
        eb = np.where(pick1, e1s, e0s)
        Aw = np.where(pick1[:, None], A0s, A1s)
        ew = np.where(pick1, e0s, e1s)
        sw_c = np.minimum(s0_c, s1_c)

        # First check if M_HARD is even feasible on Ab, eb (if imp > 0, check max achievable margin!)
        if len(ix) > 0:
            # Solve pure minimax LP on best parity first to see if imp == 0 is achievable!
            SC = 1e-8
            c_m = np.zeros(35); c_m[34] = -1.0
            r_p = np.arange(M_all); r_m = np.arange(M_all, 2 * M_all)
            nz_r, nz_c = np.nonzero(Ab)
            rows = np.concatenate([nz_r, r_p, r_p, nz_r + M_all, r_m, r_m])
            cols = np.concatenate([nz_c, np.full(M_all, 33), np.full(M_all, 34), nz_c, np.full(M_all, 33), np.full(M_all, 34)])
            vals = np.concatenate([np.ones(len(nz_r)), np.ones(M_all), np.ones(M_all), -np.ones(len(nz_r)), -np.ones(M_all), np.ones(M_all)])
            rhs_m = np.concatenate([(tols - eb) * SC, (tols + eb) * SC])
            A_m = csc_matrix((vals, (rows, cols)), shape=(2 * M_all, 35))
            res_m = linprog(c_m, A_ub=A_m, b_ub=rhs_m, bounds=[(None, None)] * 35, method="highs")
            if not res_m.success or res_m.x[34] / SC <= 0:
                print(f"    *** INFEASIBLE EVEN ON BEST PARITY! max_margin = {res_m.x[34]/SC if res_m.success else -999:.0f} ***", flush=True)
                return
            max_m = res_m.x[34] / SC
            print(f"    [Best-parity minimax check] max_m = {max_m:.0f}", flush=True)
            M_HARD = min(M_HARD, 0.7 * max_m)

        # IRLS Both-Parity LP!
        soft_idx = np.flatnonzero(sw_c < 25_000_000.0)
        K = len(soft_idx)
        nvars = 34 + K
        c_obj = np.zeros(nvars, dtype=np.float64)
        for k_i, idx in enumerate(soft_idx):
            viol = max(0.0, M_SOFT - sw_c[idx])
            c_obj[34 + k_i] = 1.0 / (viol / 1e7 + 0.5)
        SC = 1e-8
        nrows = 2 * M_all + 2 * K
        rows = []; cols = []; vals = []; rhs = np.empty(nrows, dtype=np.float64)
        r_p = np.arange(M_all); r_m = np.arange(M_all, 2 * M_all)
        nz_r, nz_c = np.nonzero(Ab)
        rows.extend([nz_r, r_p, nz_r + M_all, r_m])
        cols.extend([nz_c, np.full(M_all, 33), nz_c, np.full(M_all, 33)])
        vals.extend([np.ones(len(nz_r)), np.ones(M_all), -np.ones(len(nz_r)), -np.ones(M_all)])
        rhs[:M_all] = (tols - M_HARD - eb) * SC
        rhs[M_all:2*M_all] = (tols - M_HARD + eb) * SC
        Aw_s = Aw[soft_idx]; ew_s = ew[soft_idx]; tol_s = tols[soft_idx]
        r_sp = np.arange(2 * M_all, 2 * M_all + K)
        r_sm = np.arange(2 * M_all + K, 2 * M_all + 2 * K)
        z_cols = np.arange(34, 34 + K)
        nz_sr, nz_sc = np.nonzero(Aw_s)
        rows.extend([nz_sr + 2*M_all, r_sp, r_sp, nz_sr + 2*M_all + K, r_sm, r_sm])
        cols.extend([nz_sc, np.full(K, 33), z_cols, nz_sc, np.full(K, 33), z_cols])
        vals.extend([np.ones(len(nz_sr)), np.ones(K), -np.ones(K), -np.ones(len(nz_sr)), -np.ones(K), -np.ones(K)])
        rhs[2*M_all:2*M_all+K] = (tol_s - M_SOFT - ew_s) * SC
        rhs[2*M_all+K:] = (tol_s - M_SOFT + ew_s) * SC
        A_sp = csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nrows, nvars))
        step_cap = 3.0e8 * SC if it < 2 else 1.0e8 * SC
        bounds = [((d_cur[j] * SC) - step_cap, (d_cur[j] * SC) + step_cap) for j in range(33)]
        bounds.append(((b_cur * SC) - 5.0 * step_cap, (b_cur * SC) + 5.0 * step_cap))
        bounds.extend([(0.0, None)] * K)
        res = linprog(c_obj, A_ub=A_sp, b_ub=rhs, bounds=bounds, method="highs")
        if not res.success:
            print(f"    LP failed ({res.message})", flush=True)
            break
        d_cur = np.round(res.x[:33] / SC).astype(np.int64)
        b_cur = int(round(res.x[33] / SC))
        print(f"    [IRLS LP {M_all} pts, {K} soft] nonzero_z={int(np.sum(res.x[34:] > 1e-6))}, M_HARD={M_HARD:.0f}", flush=True)

if __name__ == "__main__":
    run_attack("j=6 low=1 (cin6=v5)", 6, 2.0, max_iters=6)
    run_attack("j=5,6 low=1 (cin=v4,v5)", 5, 4.0, max_iters=5)
