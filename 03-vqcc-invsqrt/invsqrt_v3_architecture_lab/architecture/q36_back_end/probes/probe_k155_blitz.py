# SPDX-License-Identifier: Apache-2.0
"""2-MINUTE TURBO BLITZ: Randomized k_init=152..158 + Exact Full Nullspace Enumeration (fmask=3, r160)!
In probe_fm3_polish.py, a SINGLE bp34_k155 trial jumped straight to verified 3.13M margin = 40,032,812
(-0.2309 T = -8.31 pts) in < 1 second!
Now we run 300+ randomized k_init=151..157 cores across bp28..bp36 with exact full enumeration of
2^(160-k_init) nullspace vectors, fast core_ws LP (~0.03s), and 3.13M verification of the top winners!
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
from probe_alternating_idle_angles import vec_to_taps_dict
from probe_phase_champ_v2 import phase_eq, solve_lp_box, gf2_solve_greedy
from probe_phase_champ_v4 import extract_rev_taps, scan_3m_rev

N = 3133452
H_CORR = correction()
CACHE_NPZ = HERE / "ws_cache_r160.npz"

def main():
    t0 = time.time()
    rng = np.random.default_rng(2026777)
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

    # Pre-seed extra tight points discovered in previous 3.13M runs (3401, 6394, 1236821, etc.)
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

    append_xs([3401, 6394, 7575, 30289, 33682, 70750, 1099447, 1189234, 1236821])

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

    # Build 6 sweet-spot Both-Parity centers (bp28..bp36) in ~3s!
    centers = []
    for mh, ms, cn in [(28e6, 35e6, "bp28"), (30e6, 36e6, "bp30"), (32e6, 37e6, "bp32"),
                       (33.5e6, 38e6, "bp335"), (34.5e6, 39e6, "bp345"), (36e6, 40e6, "bp36")]:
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
        s0v = tols_full[var_idx_full] - np.abs(e0[var_idx_full] + A0[var_idx_full] @ dv + bv)
        s1v = tols_full[var_idx_full] - np.abs(e1[var_idx_full] + A1[var_idx_full] @ dv + bv)
        swv = np.minimum(s0v, s1v)
        print(f"[{cn}] worse #152={np.sort(swv)[151]:,.0f}, #156={np.sort(swv)[155]:,.0f}, #160={np.sort(swv)[159]:,.0f} [{time.time()-t0:.1f}s]", flush=True)
        centers.append((cn, dv, bv, s0v, s1v, swv))

    # Precompute bit matrices for exact enumeration of 2^k (k <= 9)!
    enum_mats = {}
    for kn in range(1, 10):
        arr = np.arange(1 << kn, dtype=np.int64)
        enum_mats[kn] = ((arr[None, :] >> np.arange(kn)[:, None]) & 1).astype(np.uint8)

    # 90-second turbo blitz: randomized k_init=151..157 cores + EXACT nullspace enum + 6-step WA!
    best_ws = 40_032_812
    top_pool = []
    trial = 0
    while time.time() - t0 < 95.0:
        trial += 1
        cn, dv_c, bv_c, s0v, s1v, swv = centers[trial % len(centers)]
        # Perturb swv slightly for rows >= 120 so every trial explores a distinct 152..157 core!
        noise = rng.normal(0.0, 2_500_000.0 if trial > len(centers) else 0.0, size=len(swv))
        # Never perturb catastrophic swv < 15M!
        noise[swv < 15_000_000] = 0.0
        ord_i = np.argsort(swv + noise)
        k_init = int(rng.choice([151, 152, 153, 154, 155, 156]))
        vis = ord_i[:k_init]
        wants = ((s1v[vis] > s0v[vis]).astype(np.uint8) ^ u0v_full[vis])
        part, nulls, _, _ = gf2_solve_greedy(Av_full[vis], wants, rk, max_pivs=rk)
        kn = nulls.shape[0]
        chk = np.flatnonzero(swv < 58_000_000)
        if 0 < kn <= 9:
            Cr = enum_mats[kn]
        elif kn > 9:
            Cr = rng.integers(0, 2, size=(kn, 2048), dtype=np.uint8)
        else:
            Cr = None

        cands_tv = []
        if Cr is not None:
            bp = u0v_full[chk] ^ ((Av_full[chk] @ part) & 1)
            AN = (Av_full[chk] @ nulls.T) & 1
            pm = bp[:, None] ^ ((AN @ Cr) & 1)
            sm = np.where(pm == 1, s1v[chk, None], s0v[chk, None])
            # Score by min(sm) + 0.05 * 2nd_min!
            mins = sm.min(axis=0)
            ord_m = np.argsort(mins)[::-1]
            seen_mv = set()
            for bi in ord_m[:30]:
                mv = int(mins[bi])
                if mv in seen_mv: continue
                seen_mv.add(mv)
                cands_tv.append((float(mv), (part ^ ((Cr[:, bi] @ nulls) & 1)).astype(np.uint8)))
                if len(cands_tv) >= 3: break
        else:
            cands_tv.append((0.0, part))

        for pre_m, tv in cands_tv:
            res = fast_lp(tv)
            if res is None: continue
            dv, bv, mc = res
            if mc > 39_600_000:
                top_pool.append((mc, f"{cn}_t{trial}_k{k_init}", tv.copy(), dv.copy(), bv))
                if mc > best_ws:
                    best_ws = mc
                    print(f"  [BLITZ #{trial:3d} {cn}_k{k_init}] NEW WS RECORD: {mc:10,.0f} (pre={pre_m:,.0f}, dph={phase_eq(mc)-phase_eq(m0):+.4f} T = {(phase_eq(mc)-phase_eq(m0))*36:+.2f} pts) [{time.time()-t0:.1f}s]", flush=True)
            # Also try 1-3 quick Witness-Addition steps from the best candidate if mc > 38.5M and kn > 0!
            if mc > 38_500_000 and kn > 0:
                P_vis = vis.tolist(); P_w = [int(s1v[v] > s0v[v]) for v in P_vis]
                P_set = set(P_vis)
                for _ in range(min(kn, 4)):
                    s0a = tols_full[var_idx_full] - np.abs(e0[var_idx_full] + A0[var_idx_full] @ dv + bv)
                    s1a = tols_full[var_idx_full] - np.abs(e1[var_idx_full] + A1[var_idx_full] @ dv + bv)
                    pa = u0v_full ^ ((Av_full @ tv) & 1)
                    saa = np.where(pa == 1, s1a, s0a); soa = np.where(pa == 1, s0a, s1a)
                    upg = [int(v) for v in np.argsort(saa) if saa[v] < mc + 1_500_000 and soa[v] > saa[v] + 5_000_000 and int(v) not in P_set]
                    if not upg: break
                    P_vis.append(upg[0]); P_w.append(int(s1a[upg[0]] > s0a[upg[0]])); P_set.add(upg[0])
                    w_arr = np.array([P_w[i] ^ int(u0v_full[P_vis[i]]) for i in range(len(P_vis))], dtype=np.uint8)
                    pt2, nl2, _, _ = gf2_solve_greedy(Av_full[np.array(P_vis)], w_arr, rk, max_pivs=rk)
                    kn2 = nl2.shape[0]
                    if 0 < kn2 <= 9:
                        Cr2 = enum_mats[kn2]
                        bp2 = u0v_full[chk] ^ ((Av_full[chk] @ pt2) & 1)
                        AN2 = (Av_full[chk] @ nl2.T) & 1
                        pm2 = bp2[:, None] ^ ((AN2 @ Cr2) & 1)
                        sm2 = np.where(pm2 == 1, s1a[chk, None], s0a[chk, None])
                        bi2 = int(np.argmax(sm2.min(axis=0)))
                        tv = (pt2 ^ ((Cr2[:, bi2] @ nl2) & 1)).astype(np.uint8)
                    else:
                        tv = pt2
                    r2 = fast_lp(tv)
                    if r2 is None: break
                    dv, bv, mc = r2
                    if mc > 39_600_000:
                        top_pool.append((mc, f"{cn}_t{trial}_k{k_init}_wa", tv.copy(), dv.copy(), bv))
                        if mc > best_ws:
                            best_ws = mc
                            print(f"  [BLITZ-WA #{trial:3d} {cn}_k{k_init}] NEW WS RECORD: {mc:10,.0f} (dph={phase_eq(mc)-phase_eq(m0):+.4f} T = {(phase_eq(mc)-phase_eq(m0))*36:+.2f} pts) [{time.time()-t0:.1f}s]", flush=True)

    print(f"\nCompleted {trial} randomized k_init=151..156 cores in {time.time()-t0:.1f}s! Top ws hits: {len(top_pool)}", flush=True)
    top_pool.sort(key=lambda r: r[0], reverse=True)
    for r in top_pool[:8]:
        print(f"  {r[1]:24s}: ws_m={r[0]:10,.0f} (est dph={phase_eq(r[0])-phase_eq(m0):+.4f} T)", flush=True)

    # Verify top 3 distinct winners > 40,032,812 on ALL 3,133,452 inputs!
    best_3m = 40_032_812
    best_rec = json.loads((HERE / "best_fm3_champ.json").read_text()) if (HERE / "best_fm3_champ.json").exists() else None
    def basis_to_full(tv_b):
        full = np.zeros(n_raw, dtype=np.uint8)
        for bi, col in enumerate(basis_cols): full[col] = tv_b[bi]
        return full

    seen = set(); nv = 0
    for m_ws, nm, tv, dv, bv in top_pool:
        tk = tv.tobytes()
        if tk in seen: continue
        seen.add(tk)
        if m_ws <= best_3m + 30_000: break
        nv += 1
        if nv > 3: break
        tv_full = basis_to_full(tv)
        res = fast_lp(tv, box=None)
        if res is None: continue
        d_v, b_v, m_w = res
        for cp in range(5):
            f3, m3, wx3, ax3 = scan_3m_rev(tv_full, d_v, b_v, 3, collect_thresh=max(55_000_000, int(m_w + 6_000_000)))
            print(f"  [3.13M {nm} cp={cp}] fails={f3}, m3={m3:,} (wx={wx3}), ws_m={m_w:,.0f}, add={len(ax3)} [{time.time()-t0:.1f}s]", flush=True)
            if f3 == 0 and m3 > best_3m:
                best_3m = m3
                dph = phase_eq(m3) - phase_eq(m0)
                best_rec = dict(margin=int(m3), worst_x=int(wx3), fmask=3, phase=phase_eq(m3), dph=dph,
                                score_delta=dph * 36.0, source=nm,
                                taps=vec_to_taps_dict(tv_full, keys_rev),
                                delta=[int(z) for z in d_v], bias=int(b_v))
                (HERE / "best_fm3_champ.json").write_text(json.dumps(best_rec, indent=2))
                print(f"  *** NEW VERIFIED 3.13M RECORD!! margin={m3:,} (wx={wx3}), dph={dph:+.4f} T ({dph*36:+.2f} pts) ***", flush=True)
            if m3 >= m_w - 20 or len(ax3) == 0: break
            append_xs(ax3)
            e0, e1, A0, A1, core_idx = build_obs()
            res = fast_lp(tv, box=None)
            if res is None: break
            d_v, b_v, m_w = res

    print(f"\n=== BLITZ DONE [{time.time()-t0:.1f}s]: BEST VERIFIED 3.13M MARGIN = {best_3m:,} (dph={phase_eq(best_3m)-phase_eq(m0):+.4f} T = {(phase_eq(best_3m)-phase_eq(m0))*36:+.2f} pts) ===", flush=True)

if __name__ == "__main__":
    main()
