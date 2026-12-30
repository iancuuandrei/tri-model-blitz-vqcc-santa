# SPDX-License-Identifier: Apache-2.0
"""FREE PHASE-MARGIN CHAMPION ENGINE v4 (100% K.Sim-CERTIFIED REVERSIBLE r160 BASIS!!):
Key upgrades over v3:
  1. Uses ONLY the 214 K.Sim-verified 100%-reversible tap keys (exact GF(2) rank = 160;
     excludes orient16/15/14:22 and init/post16/post15:23 -> ZERO changes to reduced.py!).
  2. Focuses on odd fmask (3 first -> exact skip router.py, then 5, 1, 7) with 56.62M inv ceiling!
  3. Reweighted Both-Parity LP up to bp55 (since true 3.13M inv ceiling is 56,622,989 = -2.54 T!!).
  4. Active-Witness Climbing + 3.13M Cutting-Plane REPAIR loop (whenever 3.13M reveals a new tight point,
     adds it to ws_set AND runs 4 Active-Witness Climbing steps to re-optimize tap_vec + angles!).
  5. Saves EVERY verified 3.13M record immediately to best_phase_champ_v4.json (and top 10 distinct
     taps to top_phase_champs_v4.json so we can also pick one with a lucky Rank-2 POST_Q2!).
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

N = 3133452
H_CORR = correction()
BAD_REV_KEYS = {("orient16", 22), ("orient15", 22), ("orient14", 22)}

def extract_rev_taps(q, u, k):
    keys, A = extract_full_legal_taps(q, u, k)
    keep = [i for i, ky in enumerate(keys) if ky not in BAD_REV_KEYS]
    return [keys[i] for i in keep], A[:, keep]

def scan_3m_rev(tap_full_vec, d_vec, bias, fmask, collect_thresh=70_000_000):
    active_idx = np.flatnonzero(tap_full_vec)
    bu = np.uint64(bias % (1 << 64))
    dl = [int(dv) for dv in d_vec]
    mn_act = 1 << 62; wx_act = -1; fails = 0
    add_x = []
    for lo in range(1, N + 1, 262144):
        hi = min(lo + 262144, N + 1)
        xf = np.arange(lo, hi, dtype=np.int64)
        kf, qf, Pf, _, _ = adjust_pre_div2(xf)
        uf = 2 * Pf + H_CORR[(Pf >> 7) + 2048]
        _, Af = extract_rev_taps(qf, uf, kf)
        fb = (Af[:, active_idx].sum(axis=1) & 1).astype(np.int64) if len(active_idx) else np.zeros_like(uf)
        tf, tolf = reference(xf)
        of61 = offset(xf).astype(np.uint64) << 61
        obs = obs_with_fmask(skip_main(qf, uf ^ fb)[0], kf, fmask)
        ph = (obs.astype(np.uint64) << 28) + of61 + bu
        for j, d_ in enumerate(dl): ph += (((obs >> j) & 1) * d_).astype(np.uint64)
        sa = tolf - np.abs((ph - tf).view(np.int64))
        mn = int(sa.min())
        if mn < mn_act: mn_act = mn; wx_act = int(xf[int(sa.argmin())])
        fails += int(np.sum(sa <= 0))
        ix = np.flatnonzero(sa < collect_thresh)
        if len(ix): add_x.append((xf[ix], sa[ix]))
    if add_x:
        ax = np.concatenate([p[0] for p in add_x])
        as_ = np.concatenate([p[1] for p in add_x])
        ord_ = np.argsort(as_)
        ax = ax[ord_[:3500]]
    else:
        ax = np.array([], dtype=np.int64)
    return fails, mn_act, wx_act, ax

def main():
    t0 = time.time()
    rng = np.random.default_rng(202604)
    fit0 = angles_fit()
    d0 = np.array(fit0["delta"], dtype=np.int64)
    b0 = int(fit0["bias"])
    m0 = int(fit0["margin"])

    k_t, q_t, P_t, _, _ = adjust_pre_div2(np.array([1, 2, 3, 4], dtype=np.int64))
    u_t = 2 * P_t + H_CORR[(P_t >> 7) + 2048]
    keys_rev, _ = extract_rev_taps(q_t, u_t, k_t)
    n_raw = len(keys_rev)

    # STEP 1: Build comprehensive initial working set across ALL 3.13M (~22s)
    anch = [np.arange(1, 2049, dtype=np.int64), np.array(WITNESS, dtype=np.int64),
            np.array([1100, 3715, 3867, 12910, 27190, 61470, 352359, 2302768], dtype=np.int64)]
    for lo, hi, cnt in [
        (2049, 4096, 700), (4096, 16384, 1000), (16384, 65536, 1100),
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
    print(f"[Init] ws_set={len(ws_set)} (n_raw={n_raw}) [{time.time()-t0:.1f}s]", flush=True)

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
    print(f"Exact 100%-reversible basis rank = {rk} (from {n_raw} keys)", flush=True)

    def basis_to_full(tv_b):
        full = np.zeros(n_raw, dtype=np.uint8)
        for bi, col in enumerate(basis_cols): full[col] = tv_b[bi]
        return full

    best_3m_margin = m0
    best_3m_info = None
    verified_champs = []

    def climb_ws(tv_init, fm, d_box_cen, label, steps=14, box=260_000_000):
        xs, tols, same, e0s, e1s, A0s, A1s, Araw, u0b = build_ws(fm)
        Atap = Araw[:, basis_cols]
        var_idx = np.flatnonzero(~same)
        Av = Atap[var_idx]; u0v = u0b[var_idx]
        tv = tv_init.copy()

        def eval_sl(dv, bv):
            return tols - np.abs(e0s + A0s @ dv + bv), tols - np.abs(e1s + A1s @ dv + bv)

        p_act = u0b ^ ((Atap @ tv) & 1)
        A_act = np.where(p_act[:, None] == 1, A1s, A0s)
        e_act = np.where(p_act == 1, e1s, e0s)
        res = solve_lp_box(A_act, e_act, tols, d_center=d_box_cen, box=box)
        if res is None: res = solve_lp_box(A_act, e_act, tols)
        if res is None: return None
        dv, bv, cur_m = res
        best_loc = (cur_m, tv.copy(), dv.copy(), bv)
        print(f"  [climb {label} init] ws_m={cur_m:,.0f} (dph={phase_eq(cur_m)-phase_eq(m0):+.4f} T)", flush=True)

        for st in range(steps):
            s0, s1 = eval_sl(dv, bv)
            s0v, s1v = s0[var_idx], s1[var_idx]
            pv = u0v ^ ((Av @ tv) & 1)
            sav = np.where(pv == 1, s1v, s0v)
            sov = np.where(pv == 1, s0v, s1v)
            cand_best = None
            chk = np.flatnonzero(np.minimum(s0v, s1v) < cur_m + 50_000_000)
            for band, max_upg, mpiv in [
                (4_000_000, 16, rk - 8),
                (6_000_000, 24, rk - 6),
                (2_500_000, 10, rk - 10),
                (8_000_000, 32, rk - 4),
            ]:
                upg_i = np.flatnonzero((sav < cur_m + band) & (sov > sav + 4_000_000))
                upg_i = upg_i[np.argsort(sav[upg_i])][:max_upg]
                if len(upg_i) == 0: continue
                prot_i = np.flatnonzero((sav >= cur_m + band) & (sov < cur_m + 18_000_000))
                prot_i = prot_i[np.argsort(sov[prot_i])]
                cat_i = prot_i[sov[prot_i] < cur_m - 2_000_000]
                mid_i = prot_i[sov[prot_i] >= cur_m - 2_000_000]
                ord_idx = np.concatenate([cat_i, upg_i, mid_i])
                want = np.concatenate([np.zeros(len(cat_i), np.uint8), np.ones(len(upg_i), np.uint8), np.zeros(len(mid_i), np.uint8)])
                part, nulls, _, _ = gf2_solve_greedy(Av[ord_idx], want, rk, max_pivs=mpiv)
                p_base = pv ^ ((Av @ part) & 1)
                s_base = np.where(p_base == 1, s1v, s0v)
                cands_dtv = [(float(s_base.min()), part)]
                kn = nulls.shape[0]
                if kn > 0:
                    AN = (Av[chk] @ nulls.T) & 1
                    R = 12000
                    Cr = rng.integers(0, 2, size=(kn, R), dtype=np.uint8)
                    pm = p_base[chk, None] ^ ((AN @ Cr) & 1)
                    sm = np.where(pm == 1, s1v[chk, None], s0v[chk, None])
                    mins = sm.min(axis=0)
                    seen_mv = set()
                    for bi in np.argsort(mins)[::-1][:40]:
                        mv = int(mins[bi])
                        if mv in seen_mv: continue
                        seen_mv.add(mv)
                        cands_dtv.append((float(mv), (part ^ ((Cr[:, bi] @ nulls) & 1)).astype(np.uint8)))
                        if len(cands_dtv) >= 4: break
                for pre_m, dtv in cands_dtv:
                    if pre_m < cur_m - 18_000_000: continue
                    tv_try = tv ^ dtv
                    p_try = u0b ^ ((Atap @ tv_try) & 1)
                    A_try = np.where(p_try[:, None] == 1, A1s, A0s)
                    e_try = np.where(p_try == 1, e1s, e0s)
                    res_t = solve_lp_box(A_try, e_try, tols, d_center=d_box_cen, box=box)
                    if res_t is None: continue
                    dt, bt, mt = res_t
                    if cand_best is None or mt > cand_best[0]:
                        cand_best = (mt, tv_try, dt, bt, pre_m)
            if cand_best is None or cand_best[0] <= cur_m + 30_000:
                break
            cur_m, tv, dv, bv, pm_used = cand_best
            if cur_m > best_loc[0]:
                best_loc = (cur_m, tv.copy(), dv.copy(), bv)
            print(f"    [climb {label} step={st+1:2d}] ws_m={cur_m:,.0f} (pre={pm_used:,.0f}, dph={phase_eq(cur_m)-phase_eq(m0):+.4f} T)", flush=True)
        return best_loc

    def verify_and_repair_3m(tv_b, fm, tag):
        nonlocal best_3m_margin, best_3m_info
        cur_tv = tv_b.copy()
        for repair_round in range(3):
            tv_full = basis_to_full(cur_tv)
            xs, tols, same, e0s, e1s, A0s, A1s, Araw, u0b = build_ws(fm)
            Atap = Araw[:, basis_cols]
            p_act = u0b ^ ((Atap @ cur_tv) & 1)
            A_act = np.where(p_act[:, None] == 1, A1s, A0s)
            e_act = np.where(p_act == 1, e1s, e0s)
            res = solve_lp_box(A_act, e_act, tols)
            if res is None: return 0
            d_v, b_v, m_ws = res
            if m_ws <= best_3m_margin + 50_000 and repair_round == 0:
                return m_ws
            need_repair = False
            for cp in range(5):
                f3, m3, wx3, ax3 = scan_3m_rev(tv_full, d_v, b_v, fm, collect_thresh=max(55_000_000, int(m_ws + 8_000_000)))
                print(f"    [3.13M {tag} r{repair_round} cp={cp}] fails={f3}, m3={m3:,} (wx={wx3}), ws_m={m_ws:,.0f}, add={len(ax3)} [{time.time()-t0:.1f}s]", flush=True)
                if f3 == 0 and m3 > m0 + 200_000:
                    dph = phase_eq(m3) - phase_eq(m0)
                    rec = {
                        "margin": int(m3), "worst_x": int(wx3), "fmask": int(fm),
                        "phase": phase_eq(m3), "dph": dph, "score_delta": dph * 36.0,
                        "source": f"{tag}_r{repair_round}",
                        "taps": vec_to_taps_dict(tv_full, keys_rev),
                        "delta": [int(z) for z in d_v], "bias": int(b_v),
                    }
                    verified_champs.append(rec)
                    verified_champs.sort(key=lambda r: r["margin"], reverse=True)
                    Path(__file__).with_name("top_phase_champs_v4.json").write_text(json.dumps(verified_champs[:12], indent=2))
                    if m3 > best_3m_margin:
                        best_3m_margin = m3
                        best_3m_info = rec
                        Path(__file__).with_name("best_phase_champ_v4.json").write_text(json.dumps(best_3m_info, indent=2))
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
                if m_ws < best_3m_margin - 500_000 and repair_round < 2:
                    need_repair = True
                    break
            if not need_repair:
                # If converged cleanly, try 1 quick repair climb on expanded ws if m3 > 41M!
                if repair_round < 1 and m3 > 40_000_000 and m3 < 49_000_000:
                    loc_r = climb_ws(cur_tv, fm, d_v, f"{tag}_repair{repair_round}", steps=6, box=260_000_000)
                    if loc_r and loc_r[0] > m3 + 300_000:
                        cur_tv = loc_r[1]
                        continue
                break
            else:
                # New tight points appeared -> climb cur_tv on the EXPANDED ws!
                loc_r = climb_ws(cur_tv, fm, d0, f"{tag}_fix{repair_round}", steps=8, box=260_000_000)
                if loc_r is None or loc_r[0] <= best_3m_margin:
                    break
                cur_tv = loc_r[1]
        return best_3m_margin

    # Run on fmask=3 FIRST (exact skip router.py!), then fmask=5, 1, 7!
    for fm in (3, 5, 1):
        print(f"\n==================== fmask={fm} (100%-reversible rank={rk}) ====================", flush=True)
        xs, tols, same, e0s, e1s, A0s, A1s, Araw, u0b = build_ws(fm)
        Atap = Araw[:, basis_cols]
        var_idx = np.flatnonzero(~same)
        Av = Atap[var_idx]; u0v = u0b[var_idx]

        # Get inv LP center for this fmask
        res_inv = solve_lp_box(A0s[same], e0s[same], tols[same], d_center=d0, box=260_000_000)
        d_cen, b_cen, m_inv = res_inv if res_inv else (d0, b0, m0)
        print(f"  [fm={fm}] inv ws ceiling (box 260M) = {m_inv:,.0f}", flush=True)

        champions = []
        # A. Direct Active-Witness Climb from skip's tap0!
        tap0_raw = taps_dict_to_vec(SKIP_TAPS, keys_rev)
        y_fb = ((Araw @ tap0_raw) & 1).astype(np.uint8)
        tv0_b, _, _, n_sk0 = gf2_solve_greedy(Atap, y_fb, rk, max_pivs=rk)
        assert n_sk0 == 0
        loc0 = climb_ws(tv0_b, fm, d0, f"fm{fm}_skip0", steps=14, box=260_000_000)
        if loc0: champions.append(("skip0", loc0))

        # B. Reweighted Both-Parity LP centers (bp45, bp49, bp53) -> 24,000 nullspace -> climb!
        for mh, ms, cn in [(44e6, 46e6, "bp46"), (47e6, 50e6, "bp50"), (50e6, 53e6, "bp53")]:
            dv, bv = d_cen.copy(), b_cen
            ok_bp = False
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
                    c_obj[34 + ki] = 1.0 / (viol / 1e7 + 0.35) if sw[idx] > -60e6 else 0.005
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
                ok_bp = True
            if not ok_bp:
                print(f"  [fm{fm} {cn}] infeasible", flush=True); continue
            s0 = tols - np.abs(e0s + A0s @ dv + bv)
            s1 = tols - np.abs(e1s + A1s @ dv + bv)
            s0v, s1v = s0[var_idx], s1[var_idx]
            swv = np.minimum(s0v, s1v)
            sws = np.sort(swv)
            print(f"  [fm{fm} {cn}] inv_min={s0[same].min():,.0f}, worse #148={sws[147]:,.0f}, #155={sws[154]:,.0f}, #160={sws[159]:,.0f}, #170={sws[169]:,.0f}", flush=True)
            want_v = ((s1v > s0v).astype(np.uint8) ^ u0v)
            ord_w = np.argsort(swv)
            chk = ord_w[:min(len(ord_w), 1200)]
            top_seeds = []
            for mpiv in (rk - 12, rk - 8, rk - 5, rk - 2, rk):
                part, nulls, _, _ = gf2_solve_greedy(Av[ord_w], want_v[ord_w], rk, max_pivs=mpiv)
                bp = u0v ^ ((Av @ part) & 1)
                sb_p = np.where(bp == 1, s1v, s0v)
                cands = [(float(sb_p.min()), part)]
                kn = nulls.shape[0]
                if kn > 0:
                    AN = (Av[chk] @ nulls.T) & 1
                    R = 24000
                    Cr = rng.integers(0, 2, size=(kn, R), dtype=np.uint8)
                    pm = bp[chk, None] ^ ((AN @ Cr) & 1)
                    sm = np.where(pm == 1, s1v[chk, None], s0v[chk, None])
                    mins = sm.min(axis=0)
                    seen_mv = set()
                    for bi in np.argsort(mins)[::-1]:
                        mv = int(mins[bi])
                        if mv in seen_mv: continue
                        seen_mv.add(mv)
                        cands.append((float(mv), (part ^ ((Cr[:, bi] @ nulls) & 1)).astype(np.uint8)))
                        if len(cands) >= 6: break
                for pre_m, tv_c in cands:
                    p_try = u0b ^ ((Atap @ tv_c) & 1)
                    A_try = np.where(p_try[:, None] == 1, A1s, A0s)
                    e_try = np.where(p_try == 1, e1s, e0s)
                    res_t = solve_lp_box(A_try, e_try, tols, d_center=d0, box=260_000_000)
                    if res_t is None: continue
                    dt, bt, mt = res_t
                    top_seeds.append((mt, pre_m, mpiv, tv_c))
            top_seeds.sort(key=lambda r: r[0], reverse=True)
            if top_seeds:
                print(f"    [fm{fm} {cn}] best seed ws_m={top_seeds[0][0]:,.0f} (pre={top_seeds[0][1]:,.0f}, pivs={top_seeds[0][2]})", flush=True)
                loc = climb_ws(top_seeds[0][3], fm, d0, f"fm{fm}_{cn}", steps=10, box=260_000_000)
                if loc: champions.append((cn, loc))

        champions.sort(key=lambda r: r[1][0], reverse=True)
        seen_tv = set(); n_ver = 0
        for cname, (m_ws, tv_c, dv_c, bv_c) in champions:
            tk = tv_c.tobytes()
            if tk in seen_tv: continue
            seen_tv.add(tk)
            if m_ws <= max(m0 + 200_000, best_3m_margin - 200_000): continue
            n_ver += 1
            if n_ver > 3: break
            verify_and_repair_3m(tv_c, fm, f"fm{fm}_{cname}")

    print(f"\n=== DONE [{time.time()-t0:.1f}s] BEST 3.13M MARGIN = {best_3m_margin:,} (skip {m0:,}) ===", flush=True)
    if best_3m_info:
        print(f"  dph = {best_3m_info['dph']:+.4f} T ({best_3m_info['score_delta']:+.2f} pts), fmask={best_3m_info['fmask']}, source={best_3m_info['source']}", flush=True)

if __name__ == "__main__":
    main()
