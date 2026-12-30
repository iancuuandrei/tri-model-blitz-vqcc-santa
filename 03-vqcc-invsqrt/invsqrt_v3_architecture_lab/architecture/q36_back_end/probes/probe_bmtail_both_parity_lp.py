# SPDX-License-Identifier: Apache-2.0
"""BOTH-PARITY LP + IRLS L0-Forced Minimization + Exact GF(2) idle.py solver for BM_TAIL j=3 cin3=v0^s^ref (-2.50 T)!
First audits baseline skip's own forced count & GF(2) rank, then drives j=3 cin3=v0^s^ref's
forced(<=0) count below GF(2) rank (~189 0-T CNOT taps) while maintaining large 3.13M margin!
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

def cin3_fn(d, s, ref, r0):
    return ((d >> 1) & 1) ^ s ^ ref

def eval_both_3m(mux_stop, low_from, cin_fns, d_vec, bias):
    """Scan ALL 3,133,452 inputs for BOTH parities (u&~1 and u|1)."""
    bias_u = np.uint64(bias % (1 << 64))
    deltas = [int(dv) for dv in d_vec]
    imp = 0; mn_best = 1 << 62; wx_best = -1
    fx_l, fp_l, fs_bad_l = [], [], []
    tight_x, tight_s0, tight_s1, tight_y0, tight_y1 = [], [], [], [], []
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
        worse = np.minimum(s0, s1)
        mn = int(best.min())
        if mn < mn_best:
            mn_best = mn; wx_best = int(xf[int(best.argmin())])
        imp += int(np.sum(best <= 0))
        f_ix = np.flatnonzero((worse <= 0) & (best > 0))
        if len(f_ix):
            fx_l.append(xf[f_ix])
            fp_l.append((s1[f_ix] > s0[f_ix]).astype(np.uint8))
            fs_bad_l.append(worse[f_ix])
        # Collect ALL points with worse < 35M OR best < 50M (capped per chunk if huge)
        t_ix = np.flatnonzero((worse < 20_000_000) | (best < 40_000_000))
        if len(t_ix) > 1200:
            # Always keep all worse <= 0 and best < 25M, plus smallest worse
            must = np.flatnonzero((worse <= 0) | (best < 25_000_000))
            if len(must) < 1200:
                ord_w = np.argsort(worse[t_ix])[:1200]
                t_ix = np.union1d(must, t_ix[ord_w])
            else:
                t_ix = must[:2500]
        if len(t_ix):
            tight_x.append(xf[t_ix])
            tight_y0.append(y0[t_ix]); tight_y1.append(y1[t_ix])
            tight_s0.append(s0[t_ix]); tight_s1.append(s1[t_ix])
    fx = np.concatenate(fx_l) if fx_l else np.array([], dtype=np.int64)
    fp = np.concatenate(fp_l) if fp_l else np.array([], dtype=np.uint8)
    fbad = np.concatenate(fs_bad_l) if fs_bad_l else np.array([], dtype=np.int64)
    tx = np.concatenate(tight_x) if tight_x else np.array([], dtype=np.int64)
    ty0 = np.concatenate(tight_y0) if tight_y0 else np.array([], dtype=np.int64)
    ty1 = np.concatenate(tight_y1) if tight_y1 else np.array([], dtype=np.int64)
    return imp, mn_best, wx_best, fx, fp, fbad, tx, ty0, ty1

def main():
    t0 = time.time()
    fit0 = angles_fit()
    d0 = np.array(fit0["delta"], dtype=np.int64)
    b0 = int(fit0["bias"])

    # 0. Quick check on baseline skip's forced(<=0) count and max GF(2) tap rank!
    imp_s, mnb_s, wxb_s, fx_s, fp_s, fbad_s, _, _, _ = eval_both_3m(3, 7, {}, d0, b0)
    print(f"[BASELINE skip] imp={imp_s}, forced(<=0)={len(fx_s)}, min_best={mnb_s} (x={wxb_s}) [{time.time()-t0:.1f}s]", flush=True)
    # Check GF(2) rank of extract_all_tap_features on 500 random x!
    rng = np.random.default_rng(123)
    rx = rng.integers(1, N + 1, 500, dtype=np.int64)
    kr, qr, Pr, _, _ = adjust_pre_div2(rx)
    ur = 2 * Pr + H_CORR[(Pr >> 7) + 2048]
    names, Ar = extract_all_tap_features(qr, ur, kr)
    # Compute rank over GF(2)
    def gf2_rank(M):
        bas = {}
        for j in range(M.shape[1]):
            w = int.from_bytes(np.packbits(M[:, j], bitorder="little"), "little")
            while w:
                p = w.bit_length() - 1
                if p not in bas: bas[p] = w; break
                w ^= bas[p]
        return len(bas)
    rk_taps = gf2_rank(Ar)
    print(f"[GF(2) TAPS] total features={len(names)}, rank={rk_taps}", flush=True)

    # 1. Now run IRLS Both-Parity LP on j=3 cin3=v0^s^ref (-2.50 T)!!
    d_cur = d0.copy(); b_cur = b0
    ws_x_set = set(WITNESS) | set(range(1, 1024))
    ws_x_set |= set(rng.integers(1, N + 1, 3000, dtype=np.int64).tolist())

    # Cache (k, y0, y1, e0, e1, A0, A1, tol) for working set!
    cache = {}
    def ensure_cache(xs):
        miss = [int(x) for x in xs if int(x) not in cache]
        if not miss: return
        xm = np.array(miss, dtype=np.int64)
        km, qm, Pm, _, _ = adjust_pre_div2(xm)
        um = 2 * Pm + H_CORR[(Pm >> 7) + 2048]
        y0m, _ = sim_main_reg0(qm, um & ~1, mux_stop=2, low_from=7, cin_fns={3: cin3_fn})
        y1m, _ = sim_main_reg0(qm, um | 1,  mux_stop=2, low_from=7, cin_fns={3: cin3_fn})
        tm, tolm = reference(xm)
        ofm = offset(xm).astype(np.uint64) << 61
        o0 = observable(y0m, km); o1 = observable(y1m, km)
        e0 = ((o0.astype(np.uint64) << 28) + ofm - tm).view(np.int64)
        e1 = ((o1.astype(np.uint64) << 28) + ofm - tm).view(np.int64)
        A0 = ((o0[:, None] >> np.arange(33)) & 1).astype(np.float64)
        A1 = ((o1[:, None] >> np.arange(33)) & 1).astype(np.float64)
        for i, x in enumerate(miss):
            cache[x] = (int(tolm[i]), int(e0[i]), int(e1[i]), A0[i], A1[i])

    # Run 7 rounds of IRLS Both-Parity LP with cutting planes from ALL 3.13M!
    M_HARD = 22_000_000.0  # hard lower bound on best parity!
    M_SOFT = 1_500_000.0   # soft target on worse parity!
    best_found = (999999, 0, None, None, None, None)

    for it in range(7):
        imp, mnb, wxb, fx, fp, fbad, tx, ty0, ty1 = eval_both_3m(2, 7, {3: cin3_fn}, d_cur, b_cur)
        print(f"\n[Iter {it}] 3.13M: imp={imp}, forced(<=0)={len(fx)}, min_best={mnb} (x={wxb}) [{time.time()-t0:.1f}s]", flush=True)
        if len(fx) > 0:
            pct = np.percentile(fbad, [0, 10, 25, 50, 75, 90])
            print(f"    forced worse-parity quantiles: {[int(v) for v in pct]}", flush=True)
        if imp == 0 and len(fx) < best_found[0]:
            best_found = (len(fx), mnb, d_cur.copy(), b_cur, fx.copy(), fp.copy())

        if imp == 0 and len(fx) <= rk_taps + 10:
            kf, qf, Pf, _, _ = adjust_pre_div2(fx)
            uf = 2 * Pf + H_CORR[(Pf >> 7) + 2048]
            nms, Af = extract_all_tap_features(qf, uf, kf)
            want = fp ^ (uf & 1).astype(np.uint8)
            sol = solve_gf2(Af, want)
            print(f"    >>> GF(2) TRY ({len(fx)} forced vs {rk_taps} rank): SOLVED = {sol is not None}!!", flush=True)
            if sol is not None:
                active = np.flatnonzero(sol)
                print(f"    *** BOOM!! SOLVED WITH {len(active)} CNOT TAPS!! ***", flush=True)
                # Save solution immediately!
                np.savez(Path(__file__).parent / "bmtail_j3_sol.npz",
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
                    yf, _ = sim_main_reg0(qf2, uf2 ^ fb, mux_stop=2, low_from=7, cin_fns={3: cin3_fn})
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
                print(f"    *** 3.13M VERIFIED: fails={fails}, min_slack={min_s} (x={wx}), dph={dph:+.4f}, NET={-2.5+dph:+.4f} T ({(-2.5+dph)*36:+.2f} pts) ***", flush=True)
                return

        # Add all tight & forced x to ws_x_set!
        ws_x_set.update(tx.tolist())
        ws_x_set.update(fx.tolist())
        ws_list = sorted(ws_x_set)
        ensure_cache(ws_list)

        # Build IRLS Both-Parity LP!
        # Variables: d[0..32] (33), bias (1), z[0..K-1] (K slacks for worse parity of soft points)!
        # For every x in ws_list:
        #   Evaluate current s0, s1.
        #   Hard constraint on BETTER parity: |e_best + A_best d + b| <= tol - M_HARD
        #   Soft constraint on WORSE parity (only for points where worse < 25M):
        #     |e_worse + A_worse d + b| <= tol - M_SOFT + z_i
        #   IRLS weight w_i = 1 / (max(0, M_SOFT - s_worse) / 1e7 + 0.5)  (encourages L0 sparsity!)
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

        # Soft set: points where sw_c < 25M (typically ~1500-4000 pts!)
        soft_idx = np.flatnonzero(sw_c < 25_000_000.0)
        K = len(soft_idx)
        nvars = 34 + K
        # Use sparse scipy matrix for blazing fast HiGHS LP!
        from scipy.sparse import lil_matrix, csc_matrix
        c_obj = np.zeros(nvars, dtype=np.float64)
        # Reweighted L1 weights (IRLS):
        for k_i, idx in enumerate(soft_idx):
            viol = max(0.0, M_SOFT - sw_c[idx])
            # Stronger weight on moderately negative violations so they flip positive;
            # tiny weight on hopelessly negative violations (|e_w - e_b| >> 2*tol)!
            c_obj[34 + k_i] = 1.0 / (viol / 1e7 + 0.5)

        nrows = 2 * M_all + 2 * K
        rows = []; cols = []; vals = []; rhs = np.empty(nrows, dtype=np.float64)
        # Scale by 1e-8 for numerical stability
        SC = 1e-8
        # Hard constraints (2 * M_all rows)
        # +Ab d + b <= tol - M_HARD - eb
        # -Ab d - b <= tol - M_HARD + eb
        # Vectorized COO construction!
        r_idx_p = np.arange(M_all)
        r_idx_m = np.arange(M_all, 2 * M_all)
        nz_r, nz_c = np.nonzero(Ab)
        rows.extend([nz_r, r_idx_p, nz_r + M_all, r_idx_m])
        cols.extend([nz_c, np.full(M_all, 33), nz_c, np.full(M_all, 33)])
        vals.extend([np.ones(len(nz_r)), np.ones(M_all), -np.ones(len(nz_r)), -np.ones(M_all)])
        rhs[:M_all] = (tols - M_HARD - eb) * SC
        rhs[M_all:2*M_all] = (tols - M_HARD + eb) * SC

        # Soft constraints (2 * K rows)
        Aw_s = Aw[soft_idx]; ew_s = ew[soft_idx]; tol_s = tols[soft_idx]
        r_sp = np.arange(2 * M_all, 2 * M_all + K)
        r_sm = np.arange(2 * M_all + K, 2 * M_all + 2 * K)
        z_cols = np.arange(34, 34 + K)
        nz_sr, nz_sc = np.nonzero(Aw_s)
        rows.extend([nz_sr + 2*M_all, r_sp, r_sp, nz_sr + 2*M_all + K, r_sm, r_sm])
        cols.extend([nz_sc, np.full(K, 33), z_cols, nz_sc, np.full(K, 33), z_cols])
        vals.extend([np.ones(len(nz_sr)), np.ones(K), -np.ones(K),
                     -np.ones(len(nz_sr)), -np.ones(K), -np.ones(K)])
        rhs[2*M_all:2*M_all+K] = (tol_s - M_SOFT - ew_s) * SC
        rhs[2*M_all+K:] = (tol_s - M_SOFT + ew_s) * SC

        A_sp = csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(nrows, nvars))
        # Trust region around current d_cur, b_cur so we don't blow up unseen 3.13M points!
        step_cap = 2.0e8 * SC if it < 2 else 0.8e8 * SC
        bounds = [((d_cur[j] * SC) - step_cap, (d_cur[j] * SC) + step_cap) for j in range(33)]
        bounds.append(((b_cur * SC) - 5.0 * step_cap, (b_cur * SC) + 5.0 * step_cap))
        bounds.extend([(0.0, None)] * K)

        res = linprog(c_obj, A_ub=A_sp, b_ub=rhs, bounds=bounds, method="highs")
        if not res.success:
            print(f"    LP failed ({res.message}); loosening M_HARD -> 12M", flush=True)
            M_HARD = 12_000_000.0
            continue
        d_new = np.round(res.x[:33] / SC).astype(np.int64)
        b_new = int(round(res.x[33] / SC))
        n_pos_z = int(np.sum(res.x[34:] > 1e-6))
        print(f"    [IRLS LP on {M_all} pts, {K} soft] nonzero slacks={n_pos_z}, obj={res.fun:.2f}", flush=True)
        d_cur, b_cur = d_new, b_new

    print(f"\nBest found: forced={best_found[0]}, min_best={best_found[1]}")

if __name__ == "__main__":
    main()
