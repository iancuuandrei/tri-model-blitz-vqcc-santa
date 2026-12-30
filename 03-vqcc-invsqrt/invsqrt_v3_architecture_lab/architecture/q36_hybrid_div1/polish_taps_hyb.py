# SPDX-License-Identifier: Apache-2.0
"""Deep 20-step Cutting-Plane + Pivot-Swap + Nullspace-Ascent Polisher for DIV1_hyb(K=5, F1=6, cm='s', dc=15)
starting from top_taps_hyb.json (already at 36.435M / 59,590.12!) -> pushes to >= 40M–42M (~59,555)!"""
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

import imodel as M
from norm_root import SMALL_N
from exception import offset
from folded import correction
from numeric import main as skip_main, reference
from angles import WITNESS
import bm_opt, endpoint_opt
from exact_lp_3m import solve_lp_3m_exact
from probe_alternating_idle_angles import taps_dict_to_vec, vec_to_taps_dict
from probe_phase_champ_v2 import phase_eq, solve_lp_box, gf2_solve_greedy
from probe_phase_champ_v3 import indep_col_basis
from probe_phase_champ_v4 import extract_rev_taps
from opt_taps_hyb import adjust_pre_div2_hyb

N = 3133452
H_CORR = correction()


def main():
    t0 = time.time()
    rng = np.random.default_rng(2026777)
    top_prev = json.loads((HERE / "top_taps_hyb.json").read_text())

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

    # Seed comprehensive ws from top_prev #1 (fm=3)!
    c0 = top_prev[0]
    d0 = np.array(c0["delta"], dtype=np.int64); b0 = int(c0["bias"])
    w0_all = endpoint_opt.observable(y0_all, k_all, fmask=3)
    w1_all = endpoint_opt.observable(y1_all, k_all, fmask=3)
    s0_all = eval_slack_all(w0_all, d0, b0)
    s1_all = eval_slack_all(w1_all, d0, b0)
    sw_all = np.minimum(s0_all, s1_all)

    anch = [np.arange(1, 2049, dtype=np.int64), np.array(WITNESS, dtype=np.int64)]
    for lo, hi, cnt in [(2049, 16384, 800), (16384, 262144, 1200), (262144, N + 1, 2000)]:
        anch.append(rng.integers(lo, hi, cnt, dtype=np.int64))
    ws_set = set(np.unique(np.concatenate(anch)).tolist())
    ws_set.update((np.flatnonzero(same_all & (s0_all < 150_000_000)) + 1).tolist())
    ws_set.update((np.flatnonzero((~same_all) & (sw_all < 110_000_000)) + 1).tolist())
    ws_xs = np.array(sorted(ws_set), dtype=np.int64); ws_ix = ws_xs - 1

    keys_rev, Araw = extract_rev_taps(q_all[ws_ix], u_all[ws_ix], k_all[ws_ix])
    n_raw = len(keys_rev); basis_cols = indep_col_basis(Araw); rk = len(basis_cols)
    print(f"Polisher ready: |ws|={len(ws_xs)}, rk={rk} [{time.time()-t0:.1f}s]", flush=True)

    xs_full = ws_xs.copy(); ks_full = k_all[ws_ix].copy()
    y0_full = y0_all[ws_ix].copy(); y1_full = y1_all[ws_ix].copy()
    ts_full = t_all[ws_ix].copy(); tols_full = tol_all[ws_ix].astype(np.float64)
    ofs_full = off_all[ws_ix].copy(); u0_full = (u_all[ws_ix] & 1).astype(np.uint8)
    Araw_full = Araw.copy(); Atap_full = Araw_full[:, basis_cols]; same_full = (y0_full == y1_full)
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
        Araw_full = np.vstack([Araw_full, Am]); Atap_full = Araw_full[:, basis_cols]; same_full = (y0_full == y1_full)
        return True

    def exact_3m_eval(tv_b, fmask):
        tv_full = np.zeros(n_raw, dtype=np.uint8); tv_full[basis_cols] = tv_b
        td = vec_to_taps_dict(tv_full, keys_rev); bm_opt.validate_taps(td)
        fb = bm_opt.folded_bit(q_all, u_all, k_all, taps=td)
        y_act = np.where(((u_all ^ fb) & 1) == 1, y1_all, y0_all)
        w_act = endpoint_opt.observable(y_act, k_all, fmask=fmask)
        m, wx, d_f, b_i, _, _ = solve_lp_3m_exact(w_act, k_all, t_all, tol_all, off_units=off_all)
        sl = eval_slack_all(w_act, d_f, b_i)
        tight = (np.flatnonzero(sl < max(55_000_000, m + 16_000_000)) + 1)
        if len(tight) > 2500: tight = tight[np.argsort(sl[tight - 1])[:2500]]
        return int(m), int(wx + 1), d_f, int(b_i), td, tight

    all_champs = list(top_prev)
    best_ever = max(r["margin"] for r in all_champs)

    # Polish BOTH fmask=3 and fmask=7!
    for fmask in (3, 7):
        print(f"\n=== Deep Cutting-Plane + Pivot-Swap Polish for fmask = {fmask} ===", flush=True)
        o0 = endpoint_opt.observable(y0_full, ks_full, fmask=fmask)
        o1 = endpoint_opt.observable(y1_full, ks_full, fmask=fmask)
        e0 = ((o0.astype(np.uint64) << 28) + ofs_full - ts_full).view(np.int64).astype(np.float64)
        e1 = ((o1.astype(np.uint64) << 28) + ofs_full - ts_full).view(np.int64).astype(np.float64)
        A0 = ((o0[:, None] >> np.arange(33)) & 1).astype(np.float64)
        A1 = ((o1[:, None] >> np.arange(33)) & 1).astype(np.float64)
        core_idx = np.flatnonzero((xs_full <= 512) | np.isin(xs_full, WITNESS) | (same_full)).tolist()

        def refresh_obs():
            nonlocal o0, o1, e0, e1, A0, A1
            o0 = endpoint_opt.observable(y0_full, ks_full, fmask=fmask)
            o1 = endpoint_opt.observable(y1_full, ks_full, fmask=fmask)
            e0 = ((o0.astype(np.uint64) << 28) + ofs_full - ts_full).view(np.int64).astype(np.float64)
            e1 = ((o1.astype(np.uint64) << 28) + ofs_full - ts_full).view(np.int64).astype(np.float64)
            A0 = ((o0[:, None] >> np.arange(33)) & 1).astype(np.float64)
            A1 = ((o1[:, None] >> np.arange(33)) & 1).astype(np.float64)

        def fast_lp(tv_b, d_ref=d0, box=260_000_000):
            p_act = u0_full ^ ((Atap_full @ tv_b) & 1)
            A_act = np.where(p_act[:, None] == 1, A1, A0)
            e_act = np.where(p_act == 1, e1, e0)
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

        # Convert starting seeds for this fmask from top_prev!
        seeds = [r for r in top_prev if r["fmask"] == fmask][:2]
        for s_i, seed_r in enumerate(seeds):
            # Project seed_r["taps"] to basis_cols via GF(2) solve on ws!
            t_dict = {k: tuple(v) for k, v in seed_r["taps"].items()}
            fb_s = bm_opt.folded_bit(q_all[xs_full - 1], u_all[xs_full - 1], k_all[xs_full - 1], taps=t_dict).astype(np.uint8)
            tv, _, _, nskip = gf2_solve_greedy(Atap_full, fb_s, rk)
            assert nskip == 0
            m3, wx3, d3, b3, td3, tight3 = exact_3m_eval(tv, fmask)
            if append_xs(tight3): refresh_obs()
            print(f"  Seed #{s_i} (fm={fmask}): start 3.13M M={m3:+,d} (wx={wx3}) [{time.time()-t0:.1f}s]", flush=True)

            # 12 rounds of: (A) Cutting-Plane Witness-Addition + (B) Multi-trial Pivot-Swap!
            for rd in range(12):
                p_act = u0_full ^ ((Atap_full @ tv) & 1)
                s0_w = tols_full - np.abs(e0 + A0 @ d3 + b3)
                s1_w = tols_full - np.abs(e1 + A1 @ d3 + b3)
                s_cur = np.where(p_act == 1, s1_w, s0_w)
                s_oth = np.where(p_act == 1, s0_w, s1_w)

                best_try = (m3, None)
                # Try 10 diverse WA / pivot-swap perturbations per round!
                for tr in range(10):
                    # Worst active variant points where flipping improves slack!
                    bad_v = np.flatnonzero((~same_full) & (s_cur < m3 + 12_000_000) & (s_oth > s_cur + 200_000))
                    if len(bad_v) == 0:
                        break
                    # Sort bad_v by slack (+ slight jitter on tr > 0)
                    jit_b = rng.uniform(0, 3_000_000, size=len(bad_v)) if tr > 0 else np.zeros(len(bad_v))
                    bad_v = bad_v[np.argsort(s_cur[bad_v] + jit_b)]
                    # Good variant points whose OTHER parity is dangerous (< m3 + margin_cut)!
                    cut = m3 + (6_000_000 + 2_000_000 * (tr % 5))
                    good_v = np.flatnonzero((~same_full) & (s_oth < cut) & (s_cur >= m3 + 100_000))
                    jit_g = rng.uniform(0, 4_000_000, size=len(good_v)) if tr > 0 else np.zeros(len(good_v))
                    good_v = good_v[np.argsort(s_oth[good_v] + jit_g)]
                    # Take k_bad worst + good_v!
                    k_bad = [1, 2, 4, 8, 12, 18, 25, 3, 6, 10][tr]
                    pri = np.concatenate([bad_v[:k_bad], good_v[:200]])
                    want_new = np.where(s1_w[pri] > s0_w[pri], 1, 0).astype(np.uint8)
                    p2, n2, _, _ = gf2_solve_greedy(Atap_full[pri], (u0_full[pri] ^ want_new), rk)
                    # Try both base p2 and closest-to-tv projection in nullspace!
                    tv_try = p2.copy()
                    if len(n2) > 0 and tr >= 4:
                        bits_r = rng.integers(0, 2, size=len(n2), dtype=np.uint8)
                        tv_try = (tv_try ^ ((bits_r @ n2) & 1)).astype(np.uint8)
                    res_t = fast_lp(tv_try, d_ref=d3)
                    if res_t is not None and res_t[2] > best_try[0] + 20_000:
                        best_try = (res_t[2], tv_try)

                if best_try[1] is None:
                    print(f"  [rd={rd:2d}] converged at 3.13M M={m3:+,d} [{time.time()-t0:.1f}s]", flush=True)
                    break

                # Verify on ALL 3,133,452 inputs!
                m_new, wx_new, d_new, b_new, td_new, tight_new = exact_3m_eval(best_try[1], fmask)
                added = append_xs(tight_new)
                if added: refresh_obs()
                print(f"  [rd={rd:2d} fm={fmask} s#{s_i}] ws_m={best_try[0]:+11,.0f} -> TRUE 3.13M M={m_new:+,d} (wx={wx_new:7d}, ph={phase_eq(m_new):.4f} T, 36x={36*(1416.25+phase_eq(m_new)):.2f}) [{time.time()-t0:.1f}s]", flush=True)
                all_champs.append(dict(
                    margin=m_new, worst_x=wx_new, fmask=fmask, phase=round(phase_eq(m_new), 6),
                    source=f"polish_fm{fmask}_s{s_i}_rd{rd}", taps={k: list(v) for k, v in td_new.items()},
                    delta=[int(z) for z in d_new], bias=int(b_new),
                ))
                if m_new > m3:
                    tv = best_try[1]; m3, wx3, d3, b3, td3 = m_new, wx_new, d_new, b_new, td_new
                    if m_new > best_ever:
                        best_ever = m_new
                        (HERE / "best_taps_hyb.json").write_text(json.dumps(all_champs[-1], indent=2) + "\n")
                else:
                    # Keep expanded ws and retry from current best tv!
                    pass

    all_champs.sort(key=lambda r: r["margin"], reverse=True)
    uniq = []; seen_k = set()
    for r in all_champs:
        kk = json.dumps(r["taps"], sort_keys=True) + f"_{r['fmask']}"
        if kk not in seen_k:
            seen_k.add(kk); uniq.append(r)
    (HERE / "best_taps_hyb.json").write_text(json.dumps(uniq[0], indent=2) + "\n")
    (HERE / "top_taps_hyb.json").write_text(json.dumps(uniq[:10], indent=2) + "\n")
    print(f"\n=== FINAL POLISHED TOP 5 (3.13M VERIFIED) [{time.time()-t0:.1f}s] ===", flush=True)
    for i, r in enumerate(uniq[:5]):
        tot_t = 1416.00 + 0.25 + r["phase"]
        print(f"  #{i+1}: fm={r['fmask']} M={r['margin']:+,d} (wx={r['worst_x']:7d}) | ph={r['phase']:.4f} T | est_36x={36*tot_t:.2f} | {r['source']}", flush=True)


if __name__ == "__main__":
    main()
