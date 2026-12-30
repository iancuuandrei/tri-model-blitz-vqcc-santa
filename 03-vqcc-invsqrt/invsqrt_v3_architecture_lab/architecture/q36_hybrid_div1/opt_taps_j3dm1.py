# SPDX-License-Identifier: Apache-2.0
"""High-power r160 0-T Idle-Tap + Exact 3,133,452-Input LP + Pivot-Swap Polisher
for Q=36, m=7 DIV1_hyb(K=5, F1=6, cm='s', dc=15) [316.50 T] + BM_TAIL j3=dm1 [-2.50 T] + router_opt [-1.00 T]!
Arithmetic total = 1,413.50 T (ZERO affine_erase, -7.50 T vs skip, -6.00 T vs q35_m7_div12!).
Break-even vs j3=mux (59,572.19 @ M=39.263M) is M >= 26,983,000!
"""
from __future__ import annotations

import json, math, os, sys, time
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36BE = ARCH / "q36_back_end"
U19 = ARCH / "q35_q36_u19"
M7D = ARCH / "q35_m7_div12"
for _p in (HERE, M7D, U19, Q36BE, Q36BE / "probes", SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from exception import offset
from folded import correction
from numeric import reference
from angles import WITNESS
import bm_opt, endpoint_opt, main_opt_q36
from exact_lp_3m import solve_lp_3m_exact
from opt_taps_hyb import adjust_pre_div2_hyb
from probe_alternating_idle_angles import vec_to_taps_dict
from probe_phase_champ_v2 import phase_eq, solve_lp_box, gf2_solve_greedy
from probe_phase_champ_v3 import indep_col_basis
from probe_phase_champ_v4 import extract_rev_taps

N = 3133452
H_CORR = correction()
ARITH_T = 1413.50


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261231)
    print("=== Building full-3.13M data for DIV1_hyb(K=5,F1=6,s,dc=15) + BM_TAIL j3=dm1 (-2.50 T) ===", flush=True)
    x_all = np.arange(1, N + 1, dtype=np.int64)
    k_all, q_all, P_all, _, _ = adjust_pre_div2_hyb(x_all)
    u_all = 2 * P_all + H_CORR[(P_all >> 7) + 2048]
    t_all, tol_all = reference(x_all)
    off_all = offset(x_all).astype(np.uint64) << 61

    y0_all = np.empty(N, dtype=np.int64)
    y1_all = np.empty(N, dtype=np.int64)
    for lo in range(0, N, 524288):
        hi = min(lo + 524288, N); sl = slice(lo, hi)
        y0_all[sl], _ = main_opt_q36.bm_tail_oracle(q_all[sl], u_all[sl] & ~1, j3_mode="dm1", j6_low=0)
        y1_all[sl], _ = main_opt_q36.bm_tail_oracle(q_all[sl], u_all[sl] | 1, j3_mode="dm1", j6_low=0)
    same_all = (y0_all == y1_all)

    lut_bits = ((np.arange(2048, dtype=np.int64)[:, None] >> np.arange(11, dtype=np.int64)[None, :]) & 1)

    def eval_slack_all(w_arr, d_v, b_v):
        L0_ = lut_bits @ d_v[0:11]; L1_ = lut_bits @ d_v[11:22]; L2_ = lut_bits @ d_v[22:33]
        e = ((w_arr.astype(np.uint64) << 28) + off_all - t_all).view(np.int64)
        z = e + b_v + L0_[w_arr & 0x7FF] + L1_[(w_arr >> 11) & 0x7FF] + L2_[(w_arr >> 22) & 0x7FF]
        return tol_all - np.abs(z)

    # Check M_inv across ALL 8 fmask values first (~25s total) to pick top fmasks!
    fm_inv = {}
    for fm in (3, 7, 1, 5, 0, 2, 4, 6):
        w0 = endpoint_opt.observable(y0_all, k_all, fmask=fm)
        w1 = endpoint_opt.observable(y1_all, k_all, fmask=fm)
        inv = (w0 == w1)
        mi, wxi, di, bi, _, _ = solve_lp_3m_exact(w0[inv], k_all[inv], t_all[inv], tol_all[inv], off_units=off_all[inv])
        s0 = eval_slack_all(w0, di, bi); s1 = eval_slack_all(w1, di, bi)
        mand0 = int(np.sum((s0 <= 0) ^ (s1 <= 0)))
        mand25 = int(np.sum((s0 < 25_000_000) ^ (s1 < 25_000_000)))
        fm_inv[fm] = (int(mi), int(x_all[inv][wxi]), di, int(bi), mand0, mand25)
        print(f"  fmask={fm}: M_inv={mi:+,d} (wx={int(x_all[inv][wxi]):7d}), mand<=0={mand0}, mand<25M={mand25} [{time.time()-t0:.1f}s]", flush=True)

    # Pick top 3 fmasks by M_inv!
    top_fms = sorted(fm_inv.keys(), key=lambda f: fm_inv[f][0], reverse=True)[:3]
    print(f"Top 3 fmasks for j3=dm1: {top_fms}", flush=True)

    # Build tight working set using best fmask's invariant solution d0, b0
    fm0 = top_fms[0]
    _, _, d0, b0, _, _ = fm_inv[fm0]
    w0_0 = endpoint_opt.observable(y0_all, k_all, fmask=fm0)
    w1_0 = endpoint_opt.observable(y1_all, k_all, fmask=fm0)
    s0_0 = eval_slack_all(w0_0, d0, b0); s1_0 = eval_slack_all(w1_0, d0, b0)
    sw_0 = np.minimum(s0_0, s1_0)

    anch = [np.arange(1, 2049, dtype=np.int64), np.array(WITNESS, dtype=np.int64)]
    for lo, hi, cnt in [(2049, 16384, 900), (16384, 262144, 1500), (262144, N + 1, 2500)]:
        anch.append(rng.integers(lo, hi, cnt, dtype=np.int64))
    ws_set = set(np.unique(np.concatenate(anch)).tolist())
    ws_set.update((np.flatnonzero(same_all & (s0_0 < 170_000_000)) + 1).tolist())
    ws_set.update((np.flatnonzero((~same_all) & (sw_0 < 120_000_000)) + 1).tolist())
    ws_xs = np.array(sorted(ws_set), dtype=np.int64)
    ws_ix = ws_xs - 1
    print(f"Working set: {len(ws_xs)} inputs [{time.time()-t0:.1f}s]", flush=True)

    keys_rev, Araw = extract_rev_taps(q_all[ws_ix], u_all[ws_ix], k_all[ws_ix])
    n_raw = len(keys_rev)
    basis_cols = indep_col_basis(Araw)
    rk = len(basis_cols)
    print(f"Extracted {n_raw} reversible tap keys -> GF(2) rank = {rk} [{time.time()-t0:.1f}s]", flush=True)

    xs_full = ws_xs.copy()
    ks_full = k_all[ws_ix].copy()
    y0_full = y0_all[ws_ix].copy()
    y1_full = y1_all[ws_ix].copy()
    ts_full = t_all[ws_ix].copy()
    tols_full = tol_all[ws_ix].astype(np.float64)
    ofs_full = off_all[ws_ix].copy()
    u0_full = (u_all[ws_ix] & 1).astype(np.uint8)
    Araw_full = Araw.copy()
    Atap_full = Araw_full[:, basis_cols]
    same_full = (y0_full == y1_full)
    extra_x_set = set(xs_full.tolist())

    def append_xs(new_xs):
        nonlocal xs_full, ks_full, y0_full, y1_full, ts_full, tols_full, ofs_full, u0_full, Araw_full, Atap_full, same_full
        miss = [int(z) for z in new_xs if int(z) not in extra_x_set]
        if not miss: return False
        for z in miss: extra_x_set.add(z)
        xm = np.array(miss, dtype=np.int64); im = xm - 1
        _, Am = extract_rev_taps(q_all[im], u_all[im], k_all[im])
        xs_full = np.concatenate([xs_full, xm]); ks_full = np.concatenate([ks_full, k_all[im]])
        y0_full = np.concatenate([y0_full, y0_all[im]]); y1_full = np.concatenate([y1_full, y1_all[im]])
        ts_full = np.concatenate([ts_full, t_all[im]]); tols_full = np.concatenate([tols_full, tol_all[im].astype(np.float64)])
        ofs_full = np.concatenate([ofs_full, off_all[im]]); u0_full = np.concatenate([u0_full, (u_all[im] & 1).astype(np.uint8)])
        Araw_full = np.vstack([Araw_full, Am]); Atap_full = Araw_full[:, basis_cols]
        same_full = (y0_full == y1_full)
        return True

    def exact_3m_eval(tv_b, fmask):
        tv_full = np.zeros(n_raw, dtype=np.uint8)
        tv_full[basis_cols] = tv_b
        td = vec_to_taps_dict(tv_full, keys_rev)
        bm_opt.validate_taps(td)
        fb = bm_opt.folded_bit(q_all, u_all, k_all, taps=td)
        y_act = np.where(((u_all ^ fb) & 1) == 1, y1_all, y0_all)
        w_act = endpoint_opt.observable(y_act, k_all, fmask=fmask)
        m, wx, d_f, b_i, _, _ = solve_lp_3m_exact(w_act, k_all, t_all, tol_all, off_units=off_all)
        sl = eval_slack_all(w_act, d_f, b_i)
        tight = (np.flatnonzero(sl < max(45_000_000, m + 15_000_000)) + 1)
        if len(tight) > 2000:
            tight = tight[np.argsort(sl[tight - 1])[:2000]]
        return int(m), int(wx + 1), d_f, int(b_i), td, tight

    best_3m = []
    for fmask in top_fms:
        print(f"\n=== Optimizing r160 taps for j3=dm1, fmask={fmask} [{time.time()-t0:.1f}s] ===", flush=True)
        _, _, dfm, bfm, _, _ = fm_inv[fmask]
        o0 = endpoint_opt.observable(y0_full, ks_full, fmask=fmask)
        o1 = endpoint_opt.observable(y1_full, ks_full, fmask=fmask)
        e0 = ((o0.astype(np.uint64) << 28) + ofs_full - ts_full).view(np.int64).astype(np.float64)
        e1 = ((o1.astype(np.uint64) << 28) + ofs_full - ts_full).view(np.int64).astype(np.float64)
        A0 = ((o0[:, None] >> np.arange(33)) & 1).astype(np.float64)
        A1 = ((o1[:, None] >> np.arange(33)) & 1).astype(np.float64)
        s0_i = tols_full - np.abs(e0 + A0 @ dfm + bfm)
        s1_i = tols_full - np.abs(e1 + A1 @ dfm + bfm)
        sw_i = np.minimum(s0_i, s1_i)
        cm = (xs_full <= 512) | np.isin(xs_full, WITNESS) | (same_full & (s0_i < 110_000_000)) | ((~same_full) & (sw_i < 85_000_000))
        core_idx = np.flatnonzero(cm).tolist()

        def refresh_obs():
            nonlocal o0, o1, e0, e1, A0, A1
            o0 = endpoint_opt.observable(y0_full, ks_full, fmask=fmask)
            o1 = endpoint_opt.observable(y1_full, ks_full, fmask=fmask)
            e0 = ((o0.astype(np.uint64) << 28) + ofs_full - ts_full).view(np.int64).astype(np.float64)
            e1 = ((o1.astype(np.uint64) << 28) + ofs_full - ts_full).view(np.int64).astype(np.float64)
            A0 = ((o0[:, None] >> np.arange(33)) & 1).astype(np.float64)
            A1 = ((o1[:, None] >> np.arange(33)) & 1).astype(np.float64)

        def fast_lp(tv_b, box=260_000_000):
            p_act = u0_full ^ ((Atap_full @ tv_b) & 1)
            A_act = np.where(p_act[:, None] == 1, A1, A0)
            e_act = np.where(p_act == 1, e1, e0)
            for _ in range(4):
                ci = np.array(core_idx, dtype=np.int64)
                res = solve_lp_box(A_act[ci], e_act[ci], tols_full[ci], d_center=dfm, box=box)
                if res is None: res = solve_lp_box(A_act[ci], e_act[ci], tols_full[ci])
                if res is None: return None
                dv, bv, m_c = res
                sl_all = tols_full - np.abs(e_act + A_act @ dv + bv)
                m_all = float(sl_all.min())
                if m_all >= m_c - 50: return dv, bv, m_all
                bad = np.flatnonzero(sl_all < m_c - 50)
                bad = bad[np.argsort(sl_all[bad])[:60]]
                cset = set(core_idx)
                for bi in bad:
                    if int(bi) not in cset: core_idx.append(int(bi)); cset.add(int(bi))
            return dv, bv, m_all

        def bp_center(target_m, bonus):
            d_c, b_c = dfm.copy(), bfm
            for _ in range(4):
                s0 = tols_full - np.abs(e0 + A0 @ d_c + b_c)
                s1 = tols_full - np.abs(e1 + A1 @ d_c + b_c)
                ci = np.array(core_idx, dtype=np.int64)
                p1 = np.where(s1[ci] > s0[ci], 1, 0)
                Ac = np.where(p1[:, None] == 1, A1[ci], A0[ci])
                ec = np.where(p1 == 1, e1[ci], e0[ci])
                tc = tols_full[ci]
                bix = np.flatnonzero((~same_full) & (np.minimum(s0, s1) < target_m) & (np.minimum(s0, s1) > -20_000_000))
                if len(bix) > 400: bix = bix[np.argsort(np.minimum(s0[bix], s1[bix]))[-400:]]
                if len(bix):
                    p_oth = np.where(s1[bix] > s0[bix], 0, 1)
                    Ao = np.where(p_oth[:, None] == 1, A1[bix], A0[bix])
                    eo = np.where(p_oth == 1, e1[bix], e0[bix])
                    to = tols_full[bix] + bonus
                    Ac = np.vstack([Ac, Ao]); ec = np.concatenate([ec, eo]); tc = np.concatenate([tc, to])
                res = solve_lp_box(Ac, ec, tc, d_center=dfm, box=220_000_000)
                if res is None: break
                d_c, b_c, _ = res
            return d_c, b_c

        centers = [("inv", dfm, bfm)]
        for bp_t, bon in [(26_000_000, 18_000_000), (32_000_000, 22_000_000), (38_000_000, 25_000_000)]:
            dc, bc = bp_center(bp_t, bon)
            centers.append((f"bp{bp_t//1000000}", dc, bc))

        restarts = []
        n_seeds = 4 if fmask == top_fms[0] else 2
        for cname, dc, bc in centers:
            s0 = tols_full - np.abs(e0 + A0 @ dc + bc)
            s1 = tols_full - np.abs(e1 + A1 @ dc + bc)
            sw = np.minimum(s0, s1)
            want_p = (s1 > s0).astype(np.uint8)
            for thresh in (20_000_000, 28_000_000, 36_000_000):
                for rs in range(n_seeds):
                    cand = np.flatnonzero((~same_full) & (sw < thresh))
                    if len(cand) == 0: continue
                    jitter = rng.uniform(0, 5_000_000, size=len(cand)) if rs > 0 else np.zeros(len(cand))
                    order = cand[np.argsort(sw[cand] + jitter)]
                    part, nulls, _, _ = gf2_solve_greedy(Atap_full[order], (u0_full[order] ^ want_p[order]), rk)
                    tv = part.copy()
                    if len(nulls) > 0 and rs > 0:
                        bits_r = rng.integers(0, 2, size=len(nulls), dtype=np.uint8)
                        tv = (tv ^ ((bits_r @ nulls) & 1)).astype(np.uint8)
                    res = fast_lp(tv)
                    if res is None: continue
                    dv, bv, mv = res
                    for _ in range(10):
                        p_act = u0_full ^ ((Atap_full @ tv) & 1)
                        s0_w = tols_full - np.abs(e0 + A0 @ dv + bv)
                        s1_w = tols_full - np.abs(e1 + A1 @ dv + bv)
                        s_cur = np.where(p_act == 1, s1_w, s0_w)
                        s_oth = np.where(p_act == 1, s0_w, s1_w)
                        bad_v = np.flatnonzero((~same_full) & (s_cur < mv + 14_000_000) & (s_oth > s_cur + 500_000))
                        if len(bad_v) == 0: break
                        bad_v = bad_v[np.argsort(s_cur[bad_v])]
                        good_v = np.flatnonzero((~same_full) & (s_oth < mv + 8_000_000) & (s_cur >= mv + 1_000_000))
                        good_v = good_v[np.argsort(s_oth[good_v])]
                        pri = np.concatenate([bad_v[:18], good_v[:160]])
                        want_new = np.where(s1_w[pri] > s0_w[pri], 1, 0).astype(np.uint8)
                        p2, _, _, _ = gf2_solve_greedy(Atap_full[pri], (u0_full[pri] ^ want_new), rk)
                        res2 = fast_lp(p2)
                        if res2 is not None and res2[2] > mv + 25_000:
                            dv, bv, mv = res2; tv = p2
                        else:
                            break
                    restarts.append((mv, f"{cname}_t{thresh//1000000}_s{rs}", tv, dv, bv))

        restarts.sort(key=lambda r: r[0], reverse=True)
        print(f"  fm={fmask}: {len(restarts)} restarts; top 5 ws_m={[int(r[0]) for r in restarts[:5]]} [{time.time()-t0:.1f}s]", flush=True)

        seen_tv = set()
        for rank_i, (mv0, src_lbl, tv_init, dv_init, bv_init) in enumerate(restarts[:6]):
            kb = tv_init.tobytes()
            if kb in seen_tv: continue
            seen_tv.add(kb)
            if len(seen_tv) > (4 if fmask == top_fms[0] else 2): break
            tv = tv_init.copy(); dv = dv_init.copy(); bv = bv_init; mv = mv0
            for cp in range(4):
                m3, wx3, d3, b3, td3, tight3 = exact_3m_eval(tv, fmask=fmask)
                ph3 = phase_eq(m3) if m3 > 0 else 999.0
                sc3 = 36.0 * (ARITH_T + 0.25 + ph3)
                print(f"  [3.13M j3=dm1 fm={fmask} #{rank_i} {src_lbl} cp={cp}] M={m3:+,d} (wx={wx3}, ph={ph3:.4f} T, 36x={sc3:.2f}) [{time.time()-t0:.1f}s]", flush=True)
                best_3m.append(dict(
                    margin=m3, worst_x=wx3, fmask=fmask, phase=round(ph3, 6), est_36x=round(sc3, 2),
                    source=f"j3dm1_{src_lbl}_cp{cp}", taps={k: list(v) for k, v in td3.items()},
                    delta=[int(z) for z in d3], bias=int(b3), j3_mode="dm1", j6_low=0,
                ))
                if m3 >= mv - 100_000:
                    break
                added = append_xs(tight3)
                if added: refresh_obs()
                p_act = u0_full ^ ((Atap_full @ tv) & 1)
                s0_w = tols_full - np.abs(e0 + A0 @ d3 + b3)
                s1_w = tols_full - np.abs(e1 + A1 @ d3 + b3)
                s_cur = np.where(p_act == 1, s1_w, s0_w)
                s_oth = np.where(p_act == 1, s0_w, s1_w)
                bad_v = np.flatnonzero((~same_full) & (s_cur < m3 + 12_000_000) & (s_oth > s_cur + 500_000))
                if len(bad_v) == 0: break
                bad_v = bad_v[np.argsort(s_cur[bad_v])]
                good_v = np.flatnonzero((~same_full) & (s_oth < m3 + 12_000_000) & (s_cur >= m3 + 500_000))
                good_v = good_v[np.argsort(s_oth[good_v])]
                pri = np.concatenate([bad_v[:25], good_v[:180]])
                want_new = np.where(s1_w[pri] > s0_w[pri], 1, 0).astype(np.uint8)
                p2, _, _, _ = gf2_solve_greedy(Atap_full[pri], (u0_full[pri] ^ want_new), rk)
                res2 = fast_lp(p2)
                if res2 is None or res2[2] <= m3 + 50_000: break
                tv = p2; dv, bv, mv = res2

    best_3m.sort(key=lambda r: r["margin"], reverse=True)
    uniq = []
    st = set()
    for r in best_3m:
        k = json.dumps(r["taps"], sort_keys=True) + f"_{r['fmask']}"
        if k not in st:
            st.add(k); uniq.append(r)

    print(f"\n=== TOP VERIFIED 3.13M r160 CHAMPIONS FOR K5_F6_s_dc15 + BM_TAIL j3=dm1 (arith=1413.50 T) [{time.time()-t0:.1f}s] ===", flush=True)
    for i, r in enumerate(uniq[:8]):
        print(f"  #{i+1}: fm={r['fmask']} M={r['margin']:+,d} (wx={r['worst_x']:7d}) | ph={r['phase']:.4f} T | est_36x={r['est_36x']:.2f} | {r['source']}", flush=True)

    (HERE / "best_taps_j3dm1.json").write_text(json.dumps(uniq[0], indent=2) + "\n")
    (HERE / "top_taps_j3dm1.json").write_text(json.dumps(uniq[:10], indent=2) + "\n")
    print("Saved best_taps_j3dm1.json and top_taps_j3dm1.json!", flush=True)


if __name__ == "__main__":
    main()
