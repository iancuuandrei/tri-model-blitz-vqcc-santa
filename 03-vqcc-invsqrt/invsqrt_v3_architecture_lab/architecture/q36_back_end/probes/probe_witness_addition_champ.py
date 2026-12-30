# SPDX-License-Identifier: Apache-2.0
"""ITERATIVE WITNESS-ADDITION + PIVOT-PRUNING/SWAPPING PHASE CHAMPION ENGINE (0.00 T arithmetic!!):

Breakthrough insight from 3.13M parity anatomy:
  - Only ~112 var points in ALL 3,133,452 have sw < 0 (hard forced), leaving ~48 FREE pivots
    out of our 160 K.Sim-verified 100%-reversible GF(2) tap dimensions (+11 more than skip's 149!).
  - Instead of trying to protect all 220 artificially-low opposite parities at fixed d0, we maintain
    a lean pinned set P (size <= 160) of ONLY the actually-needed var constraints:
      1. Seed P with hard-forced points (sw < 10M at bp36/bp38/bp40/d0 -> ~100-120 pts).
      2. Solve A_160[P] @ tv = want[P] (with nullspace screening if rank < 160).
      3. Solve exact 33-angle minimax LP on full stratified ws (~12,000 pts) -> (d, b, M).
      4. PRUNE any p in P whose opposite parity s_opp(p) under the NEW (d, b) is now safe (> M + 25M)!
      5. ADD the worst active var witnesses (sa <= M + 1M, so > M + 10M) into P!
      6. Once rank(P) == 160, run Pivot-Swap local search: swap out the highest-s_opp entry in P
         for the worst active var witness -> keep whenever LP margin M increases!
      7. Verify top champions on ALL 3,133,452 inputs with cutting-plane + witness-addition repair!
"""
import os, sys, time, math, json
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
from numeric import main as skip_main, reference
from router import observable as skip_observable
from angles import fit as angles_fit, WITNESS
from idle import TAPS as SKIP_TAPS
from probe_alternating_idle_angles import extract_full_legal_taps, taps_dict_to_vec, vec_to_taps_dict
from probe_stratified_phase_champ import obs_with_fmask
from probe_phase_champ_v2 import phase_eq, solve_lp_box, gf2_solve_greedy
from probe_phase_champ_v3 import indep_col_basis
from probe_phase_champ_v4 import extract_rev_taps, scan_3m_rev

N = 3133452
H_CORR = correction()

def main():
    t0 = time.time()
    rng = np.random.default_rng(20261230)
    fit0 = angles_fit()
    d0 = np.array(fit0["delta"], dtype=np.int64)
    b0 = int(fit0["bias"])
    m0 = int(fit0["margin"])

    k_t, q_t, P_t, _, _ = adjust_pre_div2(np.array([1, 2, 3, 4], dtype=np.int64))
    u_t = 2 * P_t + H_CORR[(P_t >> 7) + 2048]
    keys_rev, _ = extract_rev_taps(q_t, u_t, k_t)
    n_raw = len(keys_rev)

    # STEP 1: Build comprehensive initial working set across ALL 3.13M (1 scan ~22s)
    anch = [np.arange(1, 2049, dtype=np.int64), np.array(WITNESS, dtype=np.int64),
            np.array([1100, 3715, 3867, 12910, 27190, 61470, 352359, 2302768], dtype=np.int64)]
    for lo, hi, cnt in [
        (2049, 4096, 600), (4096, 16384, 900), (16384, 65536, 1000),
        (65536, 262144, 1200), (262144, 1048576, 1500), (1048576, N + 1, 2000),
    ]:
        anch.append(rng.integers(lo, hi, cnt, dtype=np.int64))
    ws_set = set(np.unique(np.concatenate(anch)).tolist())

    bu0 = np.uint64(b0 % (1 << 64)); dl0 = [int(z) for z in d0]
    inv_t = []; var_t = []
    for lo in range(1, N + 1, 262144):
        hi = min(lo + 262144, N + 1)
        x = np.arange(lo, hi, dtype=np.int64)
        k, q, P, _, _ = adjust_pre_div2(x)
        u = 2 * P + H_CORR[(P >> 7) + 2048]
        y0, _ = skip_main(q, u & ~1); y1, _ = skip_main(q, u | 1)
        same = (y0 == y1)
        t, tol = reference(x); of61 = offset(x).astype(np.uint64) << 61
        def es(y):
            obs = skip_observable(y, k)
            ph = (obs.astype(np.uint64) << 28) + of61 + bu0
            for j, dj in enumerate(dl0): ph += (((obs >> j) & 1) * dj).astype(np.uint64)
            return tol - np.abs((ph - t).view(np.int64))
        s0 = es(y0); s1 = es(y1); sw = np.minimum(s0, s1)
        inv_t.append(x[same & (s0 < 180_000_000)])
        var_t.append(x[(~same) & (sw < 130_000_000)])
    ws_set.update(np.concatenate(inv_t).tolist())
    ws_set.update(np.concatenate(var_t).tolist())
    print(f"[Init] ws_set={len(ws_set)} [{time.time()-t0:.1f}s]", flush=True)

    cache = {}
    def ensure_cache(x_list):
        miss = [int(x) for x in x_list if int(x) not in cache]
        if not miss: return
        xm = np.array(miss, dtype=np.int64)
        km, qm, Pm, _, _ = adjust_pre_div2(xm)
        um = 2 * Pm + H_CORR[(Pm >> 7) + 2048]
        _, Am = extract_rev_taps(qm, um, km)
        y0m, _ = skip_main(qm, um & ~1); y1m, _ = skip_main(qm, um | 1)
        tm, tolm = reference(xm)
        ofm = offset(xm).astype(np.uint64) << 61
        u0b = (um & 1).astype(np.uint8)
        for i, x in enumerate(miss):
            cache[x] = (int(tolm[i]), int(y0m[i]), int(y1m[i]), int(km[i]), int(tm[i]), int(ofm[i]), Am[i], int(u0b[i]))

    def build_ws(fmask):
        xl = sorted(ws_set)
        ensure_cache(xl)
        xs = np.array(xl, dtype=np.int64)
        tols = np.array([cache[x][0] for x in xl], dtype=np.float64)
        y0s  = np.array([cache[x][1] for x in xl], dtype=np.int64)
        y1s  = np.array([cache[x][2] for x in xl], dtype=np.int64)
        ks   = np.array([cache[x][3] for x in xl], dtype=np.int64)
        ts   = np.array([cache[x][4] for x in xl], dtype=np.uint64)
        ofs  = np.array([cache[x][5] for x in xl], dtype=np.uint64)
        Araw = np.vstack([cache[x][6] for x in xl]).astype(np.uint8)
        u0b  = np.array([cache[x][7] for x in xl], dtype=np.uint8)
        same = (y0s == y1s)
        o0 = obs_with_fmask(y0s, ks, fmask)
        o1 = obs_with_fmask(y1s, ks, fmask)
        e0s = ((o0.astype(np.uint64) << 28) + ofs - ts).view(np.int64).astype(np.float64)
        e1s = ((o1.astype(np.uint64) << 28) + ofs - ts).view(np.int64).astype(np.float64)
        A0s = ((o0[:, None] >> np.arange(33)) & 1).astype(np.float64)
        A1s = ((o1[:, None] >> np.arange(33)) & 1).astype(np.float64)
        return xs, tols, same, e0s, e1s, A0s, A1s, Araw, u0b

    xs0, _, _, _, _, _, _, Araw0, _ = build_ws(3)
    basis_cols = indep_col_basis(Araw0)
    rk = len(basis_cols)
    print(f"Exact 100%-reversible basis rank = {rk}", flush=True)

    def basis_to_full(tv_b):
        full = np.zeros(n_raw, dtype=np.uint8)
        for bi, col in enumerate(basis_cols): full[col] = tv_b[bi]
        return full

    best_3m_margin = m0
    best_3m_info = None
    verified_champs = []

    def run_witness_addition(fm, init_d, init_b, seed_thr, batch_sz, label, box=260_000_000, max_iters=60):
        """Core Iterative Witness-Addition + Pruning + Pivot-Swap engine!"""
        xs, tols, same, e0s, e1s, A0s, A1s, Araw, u0b = build_ws(fm)
        Atap = Araw[:, basis_cols]
        var_idx = np.flatnonzero(~same)
        Av = Atap[var_idx]; u0v = u0b[var_idx]
        x_to_vi = {int(xs[var_idx[vi]]): vi for vi in range(len(var_idx))}

        def eval_lp(tv_b):
            p_act = u0b ^ ((Atap @ tv_b) & 1)
            A_act = np.where(p_act[:, None] == 1, A1s, A0s)
            e_act = np.where(p_act == 1, e1s, e0s)
            res = solve_lp_box(A_act, e_act, tols, d_center=d0, box=box)
            if res is None: res = solve_lp_box(A_act, e_act, tols)
            return res

        def pick_tv_from_P(P_list, cur_d, cur_b, n_null_samp=2000):
            # P_list: list of (vi, want_parity_bit) where want_parity_bit in {0, 1} is target p = u0 ^ (A@tv)
            if not P_list:
                return np.zeros(rk, dtype=np.uint8), 0
            vis = np.array([p[0] for p in P_list], dtype=np.int64)
            wants = np.array([p[1] ^ int(u0v[p[0]]) for p in P_list], dtype=np.uint8)
            part, nulls, n_sat, n_sk = gf2_solve_greedy(Av[vis], wants, rk, max_pivs=rk)
            kn = nulls.shape[0]
            if kn == 0 or n_null_samp <= 0:
                return part, rk - kn
            # Screen nullspace against tight var points under (cur_d, cur_b)!
            s0v = tols[var_idx] - np.abs(e0s[var_idx] + A0s[var_idx] @ cur_d + cur_b)
            s1v = tols[var_idx] - np.abs(e1s[var_idx] + A1s[var_idx] @ cur_d + cur_b)
            chk = np.flatnonzero(np.minimum(s0v, s1v) < 60_000_000)
            if len(chk) == 0:
                return part, rk - kn
            bp = u0v[chk] ^ ((Av[chk] @ part) & 1)
            AN = (Av[chk] @ nulls.T) & 1
            Cr = rng.integers(0, 2, size=(kn, n_null_samp), dtype=np.uint8)
            pm = bp[:, None] ^ ((AN @ Cr) & 1)
            sm = np.where(pm == 1, s1v[chk, None], s0v[chk, None])
            # Score by min(sm) + 0.01 * sum of 5 smallest
            mins = sm.min(axis=0)
            bi = int(np.argmax(mins))
            best_tv = (part ^ ((Cr[:, bi] @ nulls) & 1)).astype(np.uint8)
            return best_tv, rk - kn

        # Seed P with points having sw < seed_thr under (init_d, init_b)!
        s0_i = tols[var_idx] - np.abs(e0s[var_idx] + A0s[var_idx] @ init_d + init_b)
        s1_i = tols[var_idx] - np.abs(e1s[var_idx] + A1s[var_idx] @ init_d + init_b)
        sw_i = np.minimum(s0_i, s1_i)
        ord_i = np.argsort(sw_i)
        P_dict = {}  # vi -> want_p
        for vi in ord_i:
            if sw_i[vi] >= seed_thr or len(P_dict) >= 128:
                break
            P_dict[int(vi)] = int(s1_i[vi] > s0_i[vi])

        dv, bv = init_d.copy(), init_b
        best_loc = None
        P_order = list(P_dict.keys())
        for it in range(max_iters):
            P_list = [(vi, P_dict[vi]) for vi in P_order]
            tv, p_rk = pick_tv_from_P(P_list, dv, bv, n_null_samp=2500 if p_rk_est(len(P_list), rk) else 0)
            res = eval_lp(tv)
            if res is None: break
            dv, bv, m_cur = res
            if best_loc is None or m_cur > best_loc[0]:
                best_loc = (m_cur, tv.copy(), dv.copy(), bv, dict(P_dict))
            # Evaluate all var points under (dv, bv)
            s0v = tols[var_idx] - np.abs(e0s[var_idx] + A0s[var_idx] @ dv + bv)
            s1v = tols[var_idx] - np.abs(e1s[var_idx] + A1s[var_idx] @ dv + bv)
            pv = u0v ^ ((Av @ tv) & 1)
            sav = np.where(pv == 1, s1v, s0v)
            sov = np.where(pv == 1, s0v, s1v)

            # PRUNE: drop any vi in P whose opposite parity sov[vi] is ALREADY super-safe (> m_cur + 28M)!
            pruned = []
            if len(P_order) > 135:
                for vi in list(P_order):
                    if sov[vi] > m_cur + 28_000_000:
                        pruned.append(vi)
                for vi in pruned[:8]:
                    P_order.remove(vi)
                    del P_dict[vi]

            # Find active/near-active var witnesses stuck on BAD parity (so > sa + 5M)!
            upg = np.flatnonzero((sav < m_cur + 3_000_000) & (sov > sav + 5_000_000))
            upg = upg[np.argsort(sav[upg])]
            added = 0
            for vi in upg:
                vi = int(vi)
                if vi in P_dict: continue
                if p_rk + added >= rk: break
                # Check if adding vi is linearly independent of current P? gf2_solve_greedy handles it cleanly!
                P_dict[vi] = int(s1v[vi] > s0v[vi])
                P_order.append(vi)
                added += 1
                if added >= batch_sz: break

            if added == 0 and p_rk >= rk - 1:
                break
            if added == 0:
                # Add worst unpinned var point with sov < m_cur + 2M? No, add worst sav with so > sa!
                upg2 = np.flatnonzero(sov > sav + 5_000_000)
                upg2 = upg2[np.argsort(sav[upg2])]
                for vi in upg2:
                    vi = int(vi)
                    if vi not in P_dict:
                        P_dict[vi] = int(s1v[vi] > s0v[vi])
                        P_order.append(vi)
                        added += 1
                        break
                if added == 0: break

        # PHASE 2: Pivot-Swap Local Search around best_loc!
        if best_loc is not None:
            m_cur, tv, dv, bv, P_dict = best_loc
            print(f"  [{label} phase1] ws_m={m_cur:,.0f} (|P|={len(P_dict)}, dph={phase_eq(m_cur)-phase_eq(m0):+.4f} T)", flush=True)
            for sw_it in range(18):
                s0v = tols[var_idx] - np.abs(e0s[var_idx] + A0s[var_idx] @ dv + bv)
                s1v = tols[var_idx] - np.abs(e1s[var_idx] + A1s[var_idx] @ dv + bv)
                pv = u0v ^ ((Av @ tv) & 1)
                sav = np.where(pv == 1, s1v, s0v)
                sov = np.where(pv == 1, s0v, s1v)
                # Active var witnesses stuck on BAD parity
                upg = np.flatnonzero((sav < m_cur + 1_500_000) & (sov > sav + 5_000_000))
                upg = upg[np.argsort(sav[upg])]
                upg = [int(vi) for vi in upg if int(vi) not in P_dict]
                if not upg: break
                # Candidates in P to drop: highest sov[vi] (safest opposite parity!)
                p_list_sorted = sorted(P_dict.keys(), key=lambda vi: sov[vi], reverse=True)
                # Try dropping top 1..3 safest from P and inserting top 1..3 from upg!
                improved = False
                for n_drop in (1, 2, 3, 5):
                    drop_set = set(p_list_sorted[:n_drop])
                    # Also try random subsets of top 25 safest in P!
                    trials = [drop_set]
                    if len(p_list_sorted) >= 20:
                        for _ in range(3):
                            trials.append(set(rng.choice(p_list_sorted[:28], size=n_drop, replace=False).tolist()))
                    for dset in trials:
                        P_new = {k: v for k, v in P_dict.items() if k not in dset}
                        for wi in upg[:n_drop + 1]:
                            P_new[wi] = int(s1v[wi] > s0v[wi])
                        # Order P_new by worst min(s0v, s1v) so truly forced ones keep priority!
                        P_ord = sorted(P_new.keys(), key=lambda vi: min(s0v[vi], s1v[vi]))
                        tv_t, _ = pick_tv_from_P([(vi, P_new[vi]) for vi in P_ord], dv, bv, n_null_samp=1000)
                        res_t = eval_lp(tv_t)
                        if res_t is None: continue
                        dt, bt, mt = res_t
                        if mt > m_cur + 50_000:
                            m_cur, tv, dv, bv, P_dict = mt, tv_t, dt, bt, P_new
                            best_loc = (m_cur, tv.copy(), dv.copy(), bv, dict(P_dict))
                            improved = True
                            print(f"    [{label} swap#{sw_it+1}] ws_m={m_cur:,.0f} (dph={phase_eq(m_cur)-phase_eq(m0):+.4f} T)", flush=True)
                            break
                    if improved: break
                if not improved: break
        return best_loc

    def p_rk_est(plen, rk_):
        return plen < rk_

    def verify_3m_with_repair(tv_b, fm, tag):
        nonlocal best_3m_margin, best_3m_info
        cur_tv = tv_b.copy()
        for r_round in range(2):
            tv_full = basis_to_full(cur_tv)
            xs, tols, same, e0s, e1s, A0s, A1s, Araw, u0b = build_ws(fm)
            Atap = Araw[:, basis_cols]
            p_act = u0b ^ ((Atap @ cur_tv) & 1)
            A_act = np.where(p_act[:, None] == 1, A1s, A0s)
            e_act = np.where(p_act == 1, e1s, e0s)
            res = solve_lp_box(A_act, e_act, tols)
            if res is None: return 0
            d_v, b_v, m_ws = res
            if m_ws <= max(m0 + 100_000, best_3m_margin - 500_000) and r_round == 0:
                return m_ws
            for cp in range(5):
                f3, m3, wx3, ax3 = scan_3m_rev(tv_full, d_v, b_v, fm, collect_thresh=max(55_000_000, int(m_ws + 6_000_000)))
                print(f"    [3.13M {tag} r{r_round} cp={cp}] fails={f3}, m3={m3:,} (wx={wx3}), ws_m={m_ws:,.0f}, add={len(ax3)} [{time.time()-t0:.1f}s]", flush=True)
                if f3 == 0 and m3 > m0 + 100_000:
                    dph = phase_eq(m3) - phase_eq(m0)
                    rec = {
                        "margin": int(m3), "worst_x": int(wx3), "fmask": int(fm),
                        "phase": phase_eq(m3), "dph": dph, "score_delta": dph * 36.0,
                        "source": f"{tag}_r{r_round}",
                        "taps": vec_to_taps_dict(tv_full, keys_rev),
                        "delta": [int(z) for z in d_v], "bias": int(b_v),
                    }
                    verified_champs.append(rec)
                    verified_champs.sort(key=lambda r: r["margin"], reverse=True)
                    Path(__file__).with_name("top_phase_champs_wa.json").write_text(json.dumps(verified_champs[:15], indent=2))
                    if m3 > best_3m_margin:
                        best_3m_margin = m3
                        best_3m_info = rec
                        Path(__file__).with_name("best_phase_champ_wa.json").write_text(json.dumps(best_3m_info, indent=2))
                        print(f"    *** VERIFIED 3.13M RECORD!! margin={m3:,} (wx={wx3}), dph={dph:+.4f} T ({dph*36:+.2f} pts) ***", flush=True)
                if m3 >= m_ws - 20 or len(ax3) == 0:
                    break
                ws_set.update(ax3.tolist())
                xs, tols, same, e0s, e1s, A0s, A1s, Araw, u0b = build_ws(fm)
                Atap = Araw[:, basis_cols]
                p_act = u0b ^ ((Atap @ cur_tv) & 1)
                A_act = np.where(p_act[:, None] == 1, A1s, A0s)
                e_act = np.where(p_act == 1, e1s, e0s)
                res = solve_lp_box(A_act, e_act, tols)
                if res is None: break
                d_v, b_v, m_ws = res
                if m_ws <= m0: break
            if r_round == 0 and m3 < m_ws - 500_000:
                # Re-run witness addition on the expanded ws!
                loc_rep = run_witness_addition(fm, d_v, b_v, 5_000_000, 2, f"{tag}_rep", box=280_000_000, max_iters=45)
                if loc_rep and loc_rep[0] > best_3m_margin + 100_000:
                    cur_tv = loc_rep[1]
                    continue
            break
        return best_3m_margin

    # Build diverse symmetric Both-Parity LP centers at SWEET-SPOT mh (34M, 37M, 40M) where worse #160 is HIGH!
    for fm in (3, 5, 1, 7):
        print(f"\n==================== fmask={fm} (Witness-Addition + Pivot-Swap, r={rk}) ====================", flush=True)
        xs, tols, same, e0s, e1s, A0s, A1s, Araw, u0b = build_ws(fm)
        centers = [("d0", d0.copy(), b0)]
        for mh, ms, cn in [(34e6, 38e6, "bp34"), (37e6, 40e6, "bp37"), (40e6, 43e6, "bp40")]:
            dv, bv = d0.copy(), b0
            ok = False
            for _ in range(3):
                s0 = tols - np.abs(e0s + A0s @ dv + bv)
                s1 = tols - np.abs(e1s + A1s @ dv + bv)
                sw = np.minimum(s0, s1)
                pick1 = s1 > s0
                Ab = np.where(pick1[:, None], A1s, A0s); eb = np.where(pick1, e1s, e0s)
                Aw = np.where(pick1[:, None], A0s, A1s); ew = np.where(pick1, e0s, e1s)
                soft_idx = np.flatnonzero((~same) & (sw < ms + 25e6))
                K = len(soft_idx); M_all = len(xs); SC = 1e-8
                c_obj = np.zeros(34 + K)
                for ki, idx in enumerate(soft_idx):
                    viol = max(0.0, ms - sw[idx])
                    c_obj[34 + ki] = 1.0 / (viol / 1e7 + 0.4) if sw[idx] > -60e6 else 0.005
                nrows = 2 * M_all + 2 * K
                rows = []; cols = []; vals = []; rhs = np.empty(nrows)
                r_p = np.arange(M_all); r_m = np.arange(M_all, 2 * M_all)
                nz_r, nz_c = np.nonzero(Ab)
                rows.extend([nz_r, r_p, nz_r + M_all, r_m])
                cols.extend([nz_c, np.full(M_all, 33), nz_c, np.full(M_all, 33)])
                vals.extend([np.ones(len(nz_r)), np.ones(M_all), -np.ones(len(nz_r)), -np.ones(M_all)])
                rhs[:M_all] = (tols - mh - eb) * SC
                rhs[M_all:2*M_all] = (tols - mh + eb) * SC
                Aw_s = Aw[soft_idx]; ew_s = ew[soft_idx]; tol_s = tols[soft_idx]
                r_sp = np.arange(2 * M_all, 2 * M_all + K)
                r_sm = np.arange(2 * M_all + K, 2 * M_all + 2 * K)
                z_cols = np.arange(34, 34 + K)
                nz_sr, nz_sc = np.nonzero(Aw_s)
                rows.extend([nz_sr + 2*M_all, r_sp, r_sp, nz_sr + 2*M_all + K, r_sm, r_sm])
                cols.extend([nz_sc, np.full(K, 33), z_cols, nz_sc, np.full(K, 33), z_cols])
                vals.extend([np.ones(len(nz_sr)), np.ones(K), -np.ones(K), -np.ones(len(nz_sr)), -np.ones(K), -np.ones(K)])
                rhs[2*M_all:2*M_all+K] = (tol_s - ms - ew_s) * SC
                rhs[2*M_all+K:] = (tol_s - ms + ew_s) * SC
                A_sp = csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nrows, 34 + K))
                bnds = [((float(d0[j]) - 260e6) * SC, (float(d0[j]) + 260e6) * SC) for j in range(33)] + [(None, None)] + [(0.0, None)] * K
                res = linprog(c_obj, A_ub=A_sp, b_ub=rhs, bounds=bnds, method="highs")
                if not res.success: break
                dv = np.round(res.x[:33] / SC).astype(np.int64)
                bv = int(round(res.x[33] / SC))
                ok = True
            if ok:
                s0 = tols - np.abs(e0s + A0s @ dv + bv)
                s1 = tols - np.abs(e1s + A1s @ dv + bv)
                swv = np.sort(np.minimum(s0[~same], s1[~same]))
                print(f"  [fm{fm} {cn}] worse #115={swv[114]:,.0f}, #140={swv[139]:,.0f}, #155={swv[154]:,.0f}, #160={swv[159]:,.0f}", flush=True)
                centers.append((cn, dv, bv))

        # Run Iterative Witness-Addition + Pivot-Swap from every center x schedule!
        cands = []
        for cn, dv_c, bv_c in centers:
            for seed_thr, bsz in [(0, 1), (8_000_000, 2), (18_000_000, 1)]:
                loc = run_witness_addition(fm, dv_c, bv_c, seed_thr, bsz, f"fm{fm}_{cn}_t{seed_thr//1000000}_b{bsz}")
                if loc:
                    cands.append((f"fm{fm}_{cn}_t{seed_thr//1000000}_b{bsz}", loc))
        cands.sort(key=lambda r: r[1][0], reverse=True)
        print(f"\n  Top 5 ws champions for fmask={fm}:", flush=True)
        for nm, loc in cands[:5]:
            print(f"    {nm:26s}: ws_m={loc[0]:10,.0f} (est dph={phase_eq(loc[0])-phase_eq(m0):+.4f} T = {(phase_eq(loc[0])-phase_eq(m0))*36:+.2f} pts)", flush=True)

        # Verify top 3 distinct winners on ALL 3,133,452 inputs!
        seen = set(); nv = 0
        for nm, loc in cands:
            tk = loc[1].tobytes()
            if tk in seen: continue
            seen.add(tk)
            if loc[0] <= max(m0 + 150_000, best_3m_margin - 400_000): continue
            nv += 1
            if nv > 3: break
            verify_3m_with_repair(loc[1], fm, nm)

    print(f"\n=== FINAL VERIFIED 3.13M CHAMPION [{time.time()-t0:.1f}s] ===", flush=True)
    print(f"  Best margin = {best_3m_margin:,} (vs skip {m0:,})", flush=True)
    if best_3m_info:
        print(f"  dph = {best_3m_info['dph']:+.4f} T ({best_3m_info['score_delta']:+.2f} pts), fmask={best_3m_info['fmask']}, source={best_3m_info['source']}", flush=True)

if __name__ == "__main__":
    main()
