# SPDX-License-Identifier: Apache-2.0
"""10x-FAST fmask=3 MULTI-RESTART WITNESS-ADDITION + DEEP PIVOT-SWAP POLISHER (r160, 0.00 T!!):
Builds directly on our two verified 3.13M records (39,416,642 & 39,379,019 & 39,270,992):
  1. Uses the 10x-faster two-tier `core_ws` LP (~0.035s/LP) from ws_cache_r160.npz!
  2. Sweeps the exact sweet-spot Both-Parity centers (bp30, bp32, bp34, bp36, bp38) x
     high seed thresholds (t16, t20, t24, t27, t30) x multiple RNG seeds (30+ fast restarts in ~90s!).
  3. Runs aggressive 35-step Pivot-Swap + random-nullspace polishing on the top 6 restarts!
  4. Runs exact 3,133,452 cutting-plane verification on the top 5 distinct winners and saves
     EVERY verified 3.13M champion to `best_fm3_champ.json` and `top_fm3_champs.json`!
"""
import os, sys, time, math, json
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = Path(__file__).resolve().parent
SKIP_ROOT = HERE.parent.parent / "council58" / "skip"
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
from probe_alternating_idle_angles import taps_dict_to_vec, vec_to_taps_dict
from probe_phase_champ_v2 import phase_eq, solve_lp_box, gf2_solve_greedy
from probe_phase_champ_v4 import extract_rev_taps, scan_3m_rev

N = 3133452
H_CORR = correction()
CACHE_NPZ = HERE / "ws_cache_r160.npz"

def main():
    t0 = time.time()
    rng = np.random.default_rng(202699)
    fit0 = angles_fit()
    d0 = np.array(fit0["delta"], dtype=np.int64)
    b0 = int(fit0["bias"])
    m0 = int(fit0["margin"])

    k_t, q_t, P_t, _, _ = adjust_pre_div2(np.array([1, 2, 3, 4], dtype=np.int64))
    u_t = 2 * P_t + H_CORR[(P_t >> 7) + 2048]
    keys_rev, _ = extract_rev_taps(q_t, u_t, k_t)
    n_raw = len(keys_rev)

    raw = np.load(CACHE_NPZ)
    xs_full = raw["xs"]; ks_full = raw["ks"]; y0_full = raw["y0s"]; y1_full = raw["y1s"]
    ts_full = raw["ts"]; tols_full = raw["tols"].astype(np.float64); ofs_full = raw["ofs"]
    u0_full = raw["u0b"]; Araw_full = raw["Araw"]; basis_cols = raw["basis_cols"].tolist()
    rk = len(basis_cols)
    Atap_full = Araw_full[:, basis_cols]
    same_full = (y0_full == y1_full)
    var_idx_full = np.flatnonzero(~same_full)
    Av_full = Atap_full[var_idx_full]; u0v_full = u0_full[var_idx_full]
    extra_x_set = set(xs_full.tolist())

    def append_xs(new_xs):
        nonlocal xs_full, ks_full, y0_full, y1_full, ts_full, tols_full, ofs_full, u0_full, Araw_full, Atap_full, same_full, var_idx_full, Av_full, u0v_full
        miss = [int(x) for x in new_xs if int(x) not in extra_x_set]
        if not miss: return False
        for x in miss: extra_x_set.add(x)
        xm = np.array(miss, dtype=np.int64)
        km, qm, Pm, _, _ = adjust_pre_div2(xm)
        um = 2 * Pm + H_CORR[(Pm >> 7) + 2048]
        _, Am = extract_rev_taps(qm, um, km)
        y0m, _ = skip_main(qm, um & ~1); y1m, _ = skip_main(qm, um | 1)
        tm, tolm = reference(xm); ofm = offset(xm).astype(np.uint64) << 61
        u0m = (um & 1).astype(np.uint8)
        xs_full = np.concatenate([xs_full, xm]); ks_full = np.concatenate([ks_full, km])
        y0_full = np.concatenate([y0_full, y0m]); y1_full = np.concatenate([y1_full, y1m])
        ts_full = np.concatenate([ts_full, tm]); tols_full = np.concatenate([tols_full, tolm.astype(np.float64)])
        ofs_full = np.concatenate([ofs_full, ofm]); u0_full = np.concatenate([u0_full, u0m])
        Araw_full = np.vstack([Araw_full, Am]); Atap_full = Araw_full[:, basis_cols]
        same_full = (y0_full == y1_full); var_idx_full = np.flatnonzero(~same_full)
        Av_full = Atap_full[var_idx_full]; u0v_full = u0_full[var_idx_full]
        return True

    def build_obs():
        o0 = skip_observable(y0_full, ks_full); o1 = skip_observable(y1_full, ks_full)
        e0 = ((o0.astype(np.uint64) << 28) + ofs_full - ts_full).view(np.int64).astype(np.float64)
        e1 = ((o1.astype(np.uint64) << 28) + ofs_full - ts_full).view(np.int64).astype(np.float64)
        A0 = ((o0[:, None] >> np.arange(33)) & 1).astype(np.float64)
        A1 = ((o1[:, None] >> np.arange(33)) & 1).astype(np.float64)
        s0_0 = tols_full - np.abs(e0 + A0 @ d0 + b0)
        s1_0 = tols_full - np.abs(e1 + A1 @ d0 + b0)
        sw_0 = np.minimum(s0_0, s1_0)
        cm = (xs_full <= 512) | np.isin(xs_full, WITNESS) | (same_full & (s0_0 < 120_000_000)) | ((~same_full) & (sw_0 < 95_000_000))
        for kv in range(7):
            ix_k = np.flatnonzero(ks_full == kv)
            if len(ix_k) > 180: ix_k = rng.choice(ix_k, size=180, replace=False)
            cm[ix_k] = True
        return e0, e1, A0, A1, np.flatnonzero(cm).tolist()

    e0, e1, A0, A1, core_idx = build_obs()

    def fast_lp(tv_b, box=280_000_000):
        p_act = u0_full ^ ((Atap_full @ tv_b) & 1)
        A_act = np.where(p_act[:, None] == 1, A1, A0)
        e_act = np.where(p_act == 1, e1, e0)
        for _ in range(4):
            ci = np.array(core_idx, dtype=np.int64)
            res = solve_lp_box(A_act[ci], e_act[ci], tols_full[ci], d_center=d0, box=box)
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

    def pick_tv(P_list, cur_d, cur_b, n_ns=3000):
        vis = np.array([p[0] for p in P_list], dtype=np.int64)
        wants = np.array([p[1] ^ int(u0v_full[p[0]]) for p in P_list], dtype=np.uint8)
        part, nulls, _, _ = gf2_solve_greedy(Av_full[vis], wants, rk, max_pivs=rk)
        kn = nulls.shape[0]
        if kn == 0 or n_ns <= 0: return part, rk - kn
        s0v = tols_full[var_idx_full] - np.abs(e0[var_idx_full] + A0[var_idx_full] @ cur_d + cur_b)
        s1v = tols_full[var_idx_full] - np.abs(e1[var_idx_full] + A1[var_idx_full] @ cur_d + cur_b)
        chk = np.flatnonzero(np.minimum(s0v, s1v) < 62_000_000)
        if len(chk) == 0: return part, rk - kn
        bp = u0v_full[chk] ^ ((Av_full[chk] @ part) & 1)
        AN = (Av_full[chk] @ nulls.T) & 1
        Cr = rng.integers(0, 2, size=(kn, n_ns), dtype=np.uint8)
        pm = bp[:, None] ^ ((AN @ Cr) & 1)
        sm = np.where(pm == 1, s1v[chk, None], s0v[chk, None])
        bi = int(np.argmax(sm.min(axis=0)))
        return (part ^ ((Cr[:, bi] @ nulls) & 1)).astype(np.uint8), rk - kn

    # Build 5 sweet-spot Both-Parity centers (bp30, bp32, bp34, bp36, bp38) using lean core_idx!
    centers = [("d0", d0.copy(), b0)]
    for mh, ms, cn in [(30e6, 36e6, "bp30"), (32e6, 37e6, "bp32"), (34e6, 38e6, "bp34"), (36e6, 40e6, "bp36"), (38e6, 42e6, "bp38")]:
        dv, bv = d0.copy(), b0
        for _ in range(3):
            s0 = tols_full - np.abs(e0 + A0 @ dv + bv)
            s1 = tols_full - np.abs(e1 + A1 @ dv + bv)
            sw = np.minimum(s0, s1)
            pick1 = s1 > s0
            Ab = np.where(pick1[:, None], A1, A0); eb = np.where(pick1, e1, e0)
            Aw = np.where(pick1[:, None], A0, A1); ew = np.where(pick1, e0, e1)
            ci = np.array(core_idx, dtype=np.int64)
            soft_idx = np.flatnonzero((~same_full) & (sw < ms + 25e6))
            K = len(soft_idx); M_c = len(ci); SC = 1e-8
            c_obj = np.zeros(34 + K)
            for ki, idx in enumerate(soft_idx):
                viol = max(0.0, ms - sw[idx])
                c_obj[34 + ki] = 1.0 / (viol / 1e7 + 0.4) if sw[idx] > -60e6 else 0.005
            nrows = 2 * M_c + 2 * K
            rows = []; cols = []; vals = []; rhs = np.empty(nrows)
            Ab_c = Ab[ci]; eb_c = eb[ci]; tol_c = tols_full[ci]
            r_p = np.arange(M_c); r_m = np.arange(M_c, 2 * M_c)
            nz_r, nz_c = np.nonzero(Ab_c)
            rows.extend([nz_r, r_p, nz_r + M_c, r_m])
            cols.extend([nz_c, np.full(M_c, 33), nz_c, np.full(M_c, 33)])
            vals.extend([np.ones(len(nz_r)), np.ones(M_c), -np.ones(len(nz_r)), -np.ones(M_c)])
            rhs[:M_c] = (tol_c - mh - eb_c) * SC; rhs[M_c:2*M_c] = (tol_c - mh + eb_c) * SC
            Aw_s = Aw[soft_idx]; ew_s = ew[soft_idx]; tol_s = tols_full[soft_idx]
            r_sp = np.arange(2 * M_c, 2 * M_c + K); r_sm = np.arange(2 * M_c + K, 2 * M_c + 2 * K)
            z_cols = np.arange(34, 34 + K)
            nz_sr, nz_sc = np.nonzero(Aw_s)
            rows.extend([nz_sr + 2*M_c, r_sp, r_sp, nz_sr + 2*M_c + K, r_sm, r_sm])
            cols.extend([nz_sc, np.full(K, 33), z_cols, nz_sc, np.full(K, 33), z_cols])
            vals.extend([np.ones(len(nz_sr)), np.ones(K), -np.ones(K), -np.ones(len(nz_sr)), -np.ones(K), -np.ones(K)])
            rhs[2*M_c:2*M_c+K] = (tol_s - ms - ew_s) * SC; rhs[2*M_c+K:] = (tol_s - ms + ew_s) * SC
            A_sp = csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nrows, 34 + K))
            bnds = [((float(d0[j]) - 260e6) * SC, (float(d0[j]) + 260e6) * SC) for j in range(33)] + [(None, None)] + [(0.0, None)] * K
            res = linprog(c_obj, A_ub=A_sp, b_ub=rhs, bounds=bnds, method="highs")
            if not res.success: break
            dv = np.round(res.x[:33] / SC).astype(np.int64); bv = int(round(res.x[33] / SC))
        s0 = tols_full - np.abs(e0 + A0 @ dv + bv); s1 = tols_full - np.abs(e1 + A1 @ dv + bv)
        sws = np.sort(np.minimum(s0[~same_full], s1[~same_full]))
        print(f"[{cn}] worse #140={sws[139]:,.0f}, #155={sws[154]:,.0f}, #160={sws[159]:,.0f} [{time.time()-t0:.1f}s]", flush=True)
        centers.append((cn, dv, bv))

    # Fast Witness-Addition across 6 centers x 6 seed sizes (k_init = 125, 132, 138, 144, 149, 154)!
    cands = []
    for cn, dv_c, bv_c in centers:
        s0_i = tols_full[var_idx_full] - np.abs(e0[var_idx_full] + A0[var_idx_full] @ dv_c + bv_c)
        s1_i = tols_full[var_idx_full] - np.abs(e1[var_idx_full] + A1[var_idx_full] @ dv_c + bv_c)
        sw_i = np.minimum(s0_i, s1_i)
        ord_i = np.argsort(sw_i)
        for k_init in (128, 136, 142, 147, 151, 155):
            P_dict = {int(ord_i[j]): int(s1_i[ord_i[j]] > s0_i[ord_i[j]]) for j in range(k_init)}
            P_order = [int(ord_i[j]) for j in range(k_init)]
            dv, bv = dv_c.copy(), bv_c
            best_loc = None
            for it in range(45):
                tv, p_rk = pick_tv([(vi, P_dict[vi]) for vi in P_order], dv, bv, n_ns=3500 if len(P_order) < rk else 0)
                res = fast_lp(tv)
                if res is None: break
                dv, bv, mc = res
                if best_loc is None or mc > best_loc[0]:
                    best_loc = (mc, tv.copy(), dv.copy(), bv, dict(P_dict))
                if p_rk >= rk: break
                s0v = tols_full[var_idx_full] - np.abs(e0[var_idx_full] + A0[var_idx_full] @ dv + bv)
                s1v = tols_full[var_idx_full] - np.abs(e1[var_idx_full] + A1[var_idx_full] @ dv + bv)
                pv = u0v_full ^ ((Av_full @ tv) & 1)
                sav = np.where(pv == 1, s1v, s0v); sov = np.where(pv == 1, s0v, s1v)
                upg = np.flatnonzero((sav < mc + 2_000_000) & (sov > sav + 5_000_000))
                upg = upg[np.argsort(sav[upg])]
                added = 0
                for vi in upg:
                    vi = int(vi)
                    if vi not in P_dict:
                        P_dict[vi] = int(s1v[vi] > s0v[vi]); P_order.append(vi); added += 1; break
                if added == 0: break
            if best_loc:
                cands.append((f"{cn}_k{k_init}", best_loc))
                if best_loc[0] > 39_000_000:
                    print(f"  [WA {cn}_k{k_init:3d}] ws_m={best_loc[0]:10,.0f} (dph={phase_eq(best_loc[0])-phase_eq(m0):+.4f} T) [{time.time()-t0:.1f}s]", flush=True)

    cands.sort(key=lambda r: r[1][0], reverse=True)
    print(f"\n=== Top 8 WA seeds -> running Deep 40-step Pivot-Swap Polish [{time.time()-t0:.1f}s] ===", flush=True)
    polished = []
    for nm, (mc, tv, dv, bv, P_dict) in cands[:8]:
        P_dict = dict(P_dict)
        for sw in range(40):
            s0v = tols_full[var_idx_full] - np.abs(e0[var_idx_full] + A0[var_idx_full] @ dv + bv)
            s1v = tols_full[var_idx_full] - np.abs(e1[var_idx_full] + A1[var_idx_full] @ dv + bv)
            pv = u0v_full ^ ((Av_full @ tv) & 1)
            sav = np.where(pv == 1, s1v, s0v); sov = np.where(pv == 1, s0v, s1v)
            upg = [int(vi) for vi in np.argsort(sav) if sav[vi] < mc + 1_500_000 and sov[vi] > sav[vi] + 5_000_000 and int(vi) not in P_dict]
            if not upg: break
            p_safe = sorted(P_dict.keys(), key=lambda vi: sov[vi], reverse=True)
            imp = False
            for trial in range(18):
                n_drop = 1 if trial < 6 else (2 if trial < 12 else (3 if trial < 15 else 5))
                if trial == 0:
                    dset = set(p_safe[:n_drop])
                else:
                    pool = p_safe[:min(len(p_safe), 40)]
                    dset = set(rng.choice(pool, size=min(n_drop, len(pool)), replace=False).tolist())
                P_new = {k: v for k, v in P_dict.items() if k not in dset}
                for wi in upg[:min(len(upg), n_drop + (trial % 2))]:
                    P_new[wi] = int(s1v[wi] > s0v[wi])
                P_ord = sorted(P_new.keys(), key=lambda vi: min(s0v[vi], s1v[vi]))
                tv_t, _ = pick_tv([(vi, P_new[vi]) for vi in P_ord], dv, bv, n_ns=2000)
                rt = fast_lp(tv_t)
                if rt is not None and rt[2] > mc + 40_000:
                    dv, bv, mc = rt; tv = tv_t; P_dict = P_new; imp = True
                    print(f"    [SWAP {nm} #{sw+1:2d}] ws_m={mc:10,.0f} (dph={phase_eq(mc)-phase_eq(m0):+.4f} T = {(phase_eq(mc)-phase_eq(m0))*36:+.2f} pts) [{time.time()-t0:.1f}s]", flush=True)
                    break
            if not imp: break
        polished.append((mc, nm, tv, dv, bv))

    polished.sort(key=lambda r: r[0], reverse=True)
    # Also load previous verified 39,416,642 champion if exists
    verified = []
    if (HERE / "top_phase_champs_wa.json").exists():
        verified.extend(json.loads((HERE / "top_phase_champs_wa.json").read_text()))
    best_3m = max([m0] + [r["margin"] for r in verified])

    def basis_to_full(tv_b):
        full = np.zeros(n_raw, dtype=np.uint8)
        for bi, col in enumerate(basis_cols): full[col] = tv_b[bi]
        return full

    print(f"\n=== Verifying top 5 polished champions on ALL 3,133,452 inputs [{time.time()-t0:.1f}s] ===", flush=True)
    seen = set(); nv = 0
    for m_ws, nm, tv, dv, bv in polished:
        tk = tv.tobytes()
        if tk in seen: continue
        seen.add(tk)
        if m_ws <= max(m0 + 200_000, best_3m - 800_000): continue
        nv += 1
        if nv > 5: break
        tv_full = basis_to_full(tv)
        res = fast_lp(tv, box=None)
        if res is None: continue
        d_v, b_v, m_w = res
        for cp in range(5):
            f3, m3, wx3, ax3 = scan_3m_rev(tv_full, d_v, b_v, 3, collect_thresh=max(55_000_000, int(m_w + 6_000_000)))
            print(f"  [3.13M {nm} cp={cp}] fails={f3}, m3={m3:,} (wx={wx3}), ws_m={m_w:,.0f}, add={len(ax3)} [{time.time()-t0:.1f}s]", flush=True)
            if f3 == 0 and m3 > m0 + 100_000:
                dph = phase_eq(m3) - phase_eq(m0)
                rec = dict(margin=int(m3), worst_x=int(wx3), fmask=3, phase=phase_eq(m3), dph=dph,
                           score_delta=dph * 36.0, source=nm,
                           taps=vec_to_taps_dict(tv_full, keys_rev),
                           delta=[int(z) for z in d_v], bias=int(b_v))
                verified.append(rec)
                verified.sort(key=lambda r: r["margin"], reverse=True)
                (HERE / "top_fm3_champs.json").write_text(json.dumps(verified[:20], indent=2))
                if m3 > best_3m:
                    best_3m = m3
                    (HERE / "best_fm3_champ.json").write_text(json.dumps(rec, indent=2))
                    print(f"  *** NEW VERIFIED 3.13M RECORD!! margin={m3:,} (wx={wx3}), dph={dph:+.4f} T ({dph*36:+.2f} pts) ***", flush=True)
            if m3 >= m_w - 20 or len(ax3) == 0: break
            append_xs(ax3)
            e0, e1, A0, A1, core_idx = build_obs()
            res = fast_lp(tv, box=None)
            if res is None: break
            d_v, b_v, m_w = res

    print(f"\n=== FM3 POLISH DONE [{time.time()-t0:.1f}s]: BEST VERIFIED 3.13M MARGIN = {best_3m:,} (dph={phase_eq(best_3m)-phase_eq(m0):+.4f} T = {(phase_eq(best_3m)-phase_eq(m0))*36:+.2f} pts) ===", flush=True)

if __name__ == "__main__":
    main()
