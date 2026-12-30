# SPDX-License-Identifier: Apache-2.0
"""Quick 90s Both-Parity Multi-Center r160 Polisher (bp30..bp44 x diverse seeds) for fmask=3
on DIV1_hyb(K=5, F1=6, cm='s', dc=15) — tests if fresh BP basins push 39.263M -> 40.0M+!"""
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
for _p in (HERE, U19, Q36BE, Q36BE / "probes", SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from exception import offset
from folded import correction
from numeric import main as skip_main, reference
from angles import WITNESS
import bm_opt, endpoint_opt
from exact_lp_3m import solve_lp_3m_exact
from probe_alternating_idle_angles import vec_to_taps_dict
from probe_phase_champ_v2 import phase_eq, solve_lp_box, gf2_solve_greedy
from probe_phase_champ_v3 import indep_col_basis
from probe_phase_champ_v4 import extract_rev_taps
from opt_taps_hyb import adjust_pre_div2_hyb

N = 3133452
H_CORR = correction()


def main():
    t0 = time.time()
    rng = np.random.default_rng(2026555)
    prev_best = json.loads((HERE / "best_taps_hyb.json").read_text())

    x_all = np.arange(1, N + 1, dtype=np.int64)
    k_all, q_all, P_all, _, _ = adjust_pre_div2_hyb(x_all)
    u_all = 2 * P_all + H_CORR[(P_all >> 7) + 2048]
    t_all, tol_all = reference(x_all)
    off_all = offset(x_all).astype(np.uint64) << 61
    y0_all = np.empty(N, dtype=np.int64); y1_all = np.empty(N, dtype=np.int64)
    for lo in range(0, N, 524288):
        hi = min(lo + 524288, N); sl = slice(lo, hi)
        y0_all[sl], _ = skip_main(q_all[sl], u_all[sl] & ~1)
        y1_all[sl], _ = skip_main(q_all[sl], u_all[sl] | 1)
    same_all = (y0_all == y1_all)
    lut_bits = ((np.arange(2048, dtype=np.int64)[:, None] >> np.arange(11, dtype=np.int64)[None, :]) & 1)

    def eval_slack_all(w_arr, d_v, b_v):
        L0 = lut_bits @ d_v[0:11]; L1 = lut_bits @ d_v[11:22]; L2 = lut_bits @ d_v[22:33]
        e = ((w_arr.astype(np.uint64) << 28) + off_all - t_all).view(np.int64)
        z = e + b_v + L0[w_arr & 0x7FF] + L1[(w_arr >> 11) & 0x7FF] + L2[(w_arr >> 22) & 0x7FF]
        return tol_all - np.abs(z)

    d0 = np.array(prev_best["delta"], dtype=np.int64); b0 = int(prev_best["bias"])
    w0_all = endpoint_opt.observable(y0_all, k_all, fmask=3)
    w1_all = endpoint_opt.observable(y1_all, k_all, fmask=3)
    s0_all = eval_slack_all(w0_all, d0, b0)
    s1_all = eval_slack_all(w1_all, d0, b0)
    sw_all = np.minimum(s0_all, s1_all)
    # Check invariant ceiling of DIV1_hyb K5_F6_s dc=15!
    inv_ix = np.flatnonzero(same_all)
    m_inv, wx_inv, d_inv, b_inv, _, _ = solve_lp_3m_exact(w0_all[inv_ix], k_all[inv_ix], t_all[inv_ix], tol_all[inv_ix], off_units=off_all[inv_ix])
    print(f"Exact 3.13M INVARIANT ceiling (y0==y1 only, fm=3): M_inv = {m_inv:+,d} (wx={inv_ix[wx_inv]+1}) [{time.time()-t0:.1f}s]", flush=True)

    anch = [np.arange(1, 2049, dtype=np.int64), np.array(WITNESS, dtype=np.int64)]
    for lo, hi, cnt in [(2049, 16384, 700), (16384, 262144, 1100), (262144, N + 1, 1800)]:
        anch.append(rng.integers(lo, hi, cnt, dtype=np.int64))
    ws_set = set(np.unique(np.concatenate(anch)).tolist())
    ws_set.update((np.flatnonzero(same_all & (s0_all < 140_000_000)) + 1).tolist())
    ws_set.update((np.flatnonzero((~same_all) & (sw_all < 110_000_000)) + 1).tolist())
    ws_xs = np.array(sorted(ws_set), dtype=np.int64); ws_ix = ws_xs - 1

    keys_rev, Araw = extract_rev_taps(q_all[ws_ix], u_all[ws_ix], k_all[ws_ix])
    n_raw = len(keys_rev); basis_cols = indep_col_basis(Araw); rk = len(basis_cols)
    xs_full = ws_xs.copy(); ks_full = k_all[ws_ix].copy()
    y0_full = y0_all[ws_ix].copy(); y1_full = y1_all[ws_ix].copy()
    ts_full = t_all[ws_ix].copy(); tols_full = tol_all[ws_ix].astype(np.float64)
    ofs_full = off_all[ws_ix].copy(); u0_full = (u_all[ws_ix] & 1).astype(np.uint8)
    Araw_full = Araw.copy(); Atap_full = Araw_full[:, basis_cols]; same_full = (y0_full == y1_full)
    extra_x_set = set(xs_full.tolist())

    o0 = endpoint_opt.observable(y0_full, ks_full, fmask=3)
    o1 = endpoint_opt.observable(y1_full, ks_full, fmask=3)
    e0 = ((o0.astype(np.uint64) << 28) + ofs_full - ts_full).view(np.int64).astype(np.float64)
    e1 = ((o1.astype(np.uint64) << 28) + ofs_full - ts_full).view(np.int64).astype(np.float64)
    A0 = ((o0[:, None] >> np.arange(33)) & 1).astype(np.float64)
    A1 = ((o1[:, None] >> np.arange(33)) & 1).astype(np.float64)
    core_idx = np.flatnonzero((xs_full <= 512) | np.isin(xs_full, WITNESS) | same_full).tolist()

    def append_xs(new_xs):
        nonlocal xs_full, ks_full, y0_full, y1_full, ts_full, tols_full, ofs_full, u0_full, Araw_full, Atap_full, same_full
        nonlocal o0, o1, e0, e1, A0, A1
        miss = [int(z) for z in new_xs if int(z) not in extra_x_set]
        if not miss: return False
        for z in miss: extra_x_set.add(z)
        xm = np.array(miss, dtype=np.int64); im = xm - 1
        _, Am = extract_rev_taps(q_all[im], u_all[im], k_all[im])
        xs_full = np.concatenate([xs_full, xm]); ks_full = np.concatenate([ks_full, k_all[im]])
        y0_full = np.concatenate([y0_full, y0_all[im]]); y1_full = np.concatenate([y1_full, y1_all[im]])
        ts_full = np.concatenate([ts_full, t_all[im]]); tols_full = np.concatenate([tols_full, tol_all[im].astype(np.float64)])
        ofs_full = np.concatenate([ofs_full, off_all[im]]); u0_full = np.concatenate([u0_full, (u_all[im] & 1).astype(np.uint8)])
        Araw_full = np.vstack([Araw_full, Am]); Atap_full = Araw_full[:, basis_cols]; same_full = (y0_full == y1_full)
        o0 = endpoint_opt.observable(y0_full, ks_full, fmask=3); o1 = endpoint_opt.observable(y1_full, ks_full, fmask=3)
        e0 = ((o0.astype(np.uint64) << 28) + ofs_full - ts_full).view(np.int64).astype(np.float64)
        e1 = ((o1.astype(np.uint64) << 28) + ofs_full - ts_full).view(np.int64).astype(np.float64)
        A0 = ((o0[:, None] >> np.arange(33)) & 1).astype(np.float64); A1 = ((o1[:, None] >> np.arange(33)) & 1).astype(np.float64)
        return True

    def fast_lp(tv_b, d_ref=d0, box=260_000_000):
        p_act = u0_full ^ ((Atap_full @ tv_b) & 1)
        A_act = np.where(p_act[:, None] == 1, A1, A0); e_act = np.where(p_act == 1, e1, e0)
        for _ in range(5):
            ci = np.array(core_idx, dtype=np.int64)
            res = solve_lp_box(A_act[ci], e_act[ci], tols_full[ci], d_center=d_ref, box=box)
            if res is None: res = solve_lp_box(A_act[ci], e_act[ci], tols_full[ci])
            if res is None: return None
            dv, bv, m_c = res
            sl_all = tols_full - np.abs(e_act + A_act @ dv + bv)
            m_all = float(sl_all.min())
            if m_all >= m_c - 50: return dv, bv, m_all
            bad = np.flatnonzero(sl_all < m_c - 50)
            bad = bad[np.argsort(sl_all[bad])[:70]]
            cset = set(core_idx)
            for bi in bad:
                if int(bi) not in cset: core_idx.append(int(bi)); cset.add(int(bi))
        return dv, bv, m_all

    def exact_3m_eval(tv_b):
        tv_full = np.zeros(n_raw, dtype=np.uint8); tv_full[basis_cols] = tv_b
        td = vec_to_taps_dict(tv_full, keys_rev); bm_opt.validate_taps(td)
        fb = bm_opt.folded_bit(q_all, u_all, k_all, taps=td)
        y_act = np.where(((u_all ^ fb) & 1) == 1, y1_all, y0_all)
        w_act = endpoint_opt.observable(y_act, k_all, fmask=3)
        m, wx, d_f, b_i, _, _ = solve_lp_3m_exact(w_act, k_all, t_all, tol_all, off_units=off_all)
        sl = eval_slack_all(w_act, d_f, b_i)
        tight = (np.flatnonzero(sl < max(54_000_000, m + 15_000_000)) + 1)
        if len(tight) > 2500: tight = tight[np.argsort(sl[tight - 1])[:2500]]
        return int(m), int(wx + 1), d_f, int(b_i), td, tight

    # Build 6 diverse Both-Parity LP centers (true both-parity LP on tightest 1500 var points!)
    def true_bp_center(bonus_M, d_init):
        dc, bc = d_init.copy(), b0
        for _ in range(4):
            s0 = tols_full - np.abs(e0 + A0 @ dc + bc)
            s1 = tols_full - np.abs(e1 + A1 @ dc + bc)
            ci = np.array(core_idx, dtype=np.int64)
            p1 = np.where(s1[ci] > s0[ci], 1, 0)
            Ac = np.where(p1[:, None] == 1, A1[ci], A0[ci])
            ec = np.where(p1 == 1, e1[ci], e0[ci]); tc = tols_full[ci]
            # Add BOTH parities for ALL variant points with min(s0,s1) < 50M, penalized by bonus_M!
            bix = np.flatnonzero((~same_full) & (np.minimum(s0, s1) < 50_000_000))
            if len(bix) > 700: bix = bix[np.argsort(np.minimum(s0[bix], s1[bix]))[:700]]
            p_o = np.where(s1[bix] > s0[bix], 0, 1)
            Ac = np.vstack([Ac, np.where(p_o[:, None] == 1, A1[bix], A0[bix])])
            ec = np.concatenate([ec, np.where(p_o == 1, e1[bix], e0[bix])])
            tc = np.concatenate([tc, tols_full[bix] + bonus_M * 1_000_000])
            res = solve_lp_box(Ac, ec, tc)
            if res is None: break
            dc, bc, _ = res
        return dc, bc

    centers = [("inv", d_inv, b_inv)]
    for bm in (0, 8, 16, 24, 32):
        dc, bc = true_bp_center(bm, d_inv)
        centers.append((f"bp_b{bm}", dc, bc))

    cands = []
    for cname, dc, bc in centers:
        s0 = tols_full - np.abs(e0 + A0 @ dc + bc)
        s1 = tols_full - np.abs(e1 + A1 @ dc + bc)
        sw = np.minimum(s0, s1); want = (s1 > s0).astype(np.uint8)
        for thresh in (30_000_000, 38_000_000, 44_000_000):
            for rs in range(3):
                cand = np.flatnonzero((~same_full) & (sw < thresh))
                if len(cand) == 0: continue
                jit = rng.uniform(0, 6_000_000, size=len(cand)) if rs > 0 else np.zeros(len(cand))
                order = cand[np.argsort(sw[cand] + jit)]
                part, nulls, _, _ = gf2_solve_greedy(Atap_full[order], (u0_full[order] ^ want[order]), rk)
                tv = part.copy()
                if len(nulls) > 0 and rs > 0:
                    tv = (tv ^ ((rng.integers(0, 2, size=len(nulls), dtype=np.uint8) @ nulls) & 1)).astype(np.uint8)
                res = fast_lp(tv, d_ref=dc)
                if res is None: continue
                dv, bv, mv = res
                for _ in range(8):
                    p_act = u0_full ^ ((Atap_full @ tv) & 1)
                    s0_w = tols_full - np.abs(e0 + A0 @ dv + bv)
                    s1_w = tols_full - np.abs(e1 + A1 @ dv + bv)
                    s_cur = np.where(p_act == 1, s1_w, s0_w); s_oth = np.where(p_act == 1, s0_w, s1_w)
                    bad_v = np.flatnonzero((~same_full) & (s_cur < mv + 10_000_000) & (s_oth > s_cur + 250_000))
                    if len(bad_v) == 0: break
                    bad_v = bad_v[np.argsort(s_cur[bad_v])]
                    good_v = np.flatnonzero((~same_full) & (s_oth < mv + 10_000_000) & (s_cur >= mv + 150_000))
                    good_v = good_v[np.argsort(s_oth[good_v])]
                    pri = np.concatenate([bad_v[:10], good_v[:190]])
                    wn = np.where(s1_w[pri] > s0_w[pri], 1, 0).astype(np.uint8)
                    p2, _, _, _ = gf2_solve_greedy(Atap_full[pri], (u0_full[pri] ^ wn), rk)
                    r2 = fast_lp(p2, d_ref=dv)
                    if r2 is not None and r2[2] > mv + 20_000:
                        dv, bv, mv = r2; tv = p2
                    else:
                        break
                cands.append((mv, f"{cname}_t{thresh//1000000}_s{rs}", tv, dv, bv))

    cands.sort(key=lambda r: r[0], reverse=True)
    print(f"54 diverse BP restarts done in {time.time()-t0:.1f}s; top 6 ws_m = {[int(r[0]) for r in cands[:6]]}", flush=True)

    best_rec = prev_best
    for ci_k, (mv, lbl, tv, dv, bv) in enumerate(cands[:6]):
        for cp in range(5):
            m3, wx3, d3, b3, td3, tight3 = exact_3m_eval(tv)
            print(f"  [BP #{ci_k} {lbl} cp={cp}] TRUE 3.13M M={m3:+,d} (wx={wx3:7d}, ph={phase_eq(m3):.4f} T, 36x={36*(1416.25+phase_eq(m3)):.2f}) [{time.time()-t0:.1f}s]", flush=True)
            if m3 > best_rec["margin"]:
                best_rec = dict(margin=m3, worst_x=wx3, fmask=3, phase=round(phase_eq(m3), 6), source=f"bp_{lbl}_cp{cp}", taps={k: list(v) for k, v in td3.items()}, delta=[int(z) for z in d3], bias=int(b3))
                (HERE / "best_taps_hyb_bp.json").write_text(json.dumps(best_rec, indent=2) + "\n")
            if m3 >= mv - 50_000:
                break
            append_xs(tight3)
            p_act = u0_full ^ ((Atap_full @ tv) & 1)
            s0_w = tols_full - np.abs(e0 + A0 @ d3 + b3); s1_w = tols_full - np.abs(e1 + A1 @ d3 + b3)
            s_cur = np.where(p_act == 1, s1_w, s0_w); s_oth = np.where(p_act == 1, s0_w, s1_w)
            bad_v = np.flatnonzero((~same_full) & (s_cur < m3 + 10_000_000) & (s_oth > s_cur + 250_000))
            if len(bad_v) == 0: break
            bad_v = bad_v[np.argsort(s_cur[bad_v])]
            good_v = np.flatnonzero((~same_full) & (s_oth < m3 + 10_000_000) & (s_cur >= m3 + 200_000))
            good_v = good_v[np.argsort(s_oth[good_v])]
            pri = np.concatenate([bad_v[:12], good_v[:200]])
            wn = np.where(s1_w[pri] > s0_w[pri], 1, 0).astype(np.uint8)
            p2, _, _, _ = gf2_solve_greedy(Atap_full[pri], (u0_full[pri] ^ wn), rk)
            r2 = fast_lp(p2, d_ref=d3)
            if r2 is None or r2[2] <= m3 + 20_000: break
            tv = p2; dv, bv, mv = r2

    print(f"\nBEST BP CHAMPION: M={best_rec['margin']:+,d} (ph={best_rec['phase']:.4f} T, 36x={36*(1416.25+best_rec['phase']):.2f}, src={best_rec['source']})", flush=True)


if __name__ == "__main__":
    main()
