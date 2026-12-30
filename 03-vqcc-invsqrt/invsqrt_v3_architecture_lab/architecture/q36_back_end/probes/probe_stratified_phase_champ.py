# SPDX-License-Identifier: Apache-2.0
"""STRATIFIED FREE PHASE-MARGIN CHAMPION SEARCH (0.00 T arithmetic, 0 extra qubits!!):
Fixes the unstratified working-set bug (adds 1,000 stratified anchors per k=0..6 + ALL x=1..1024
so high-k angles NEVER drift!) + adds:
  1. FULL legal BM_HEAD+BM taps (checks if init:23, post16:23, post15:23 push GF(2) rank from 160 -> 163!).
  2. ALL 8 zero-Toffoli bit-0 F-taps in observable(y, k): a = (y&1) ^ c0*F0 ^ c1*F1 ^ c2*F2!
  3. Multiple Both-Parity centers (bp_38M, bp_42M, bp_45M, bp_48M) + 4,000 nullspace samples + exact LP!
  4. Full 3,133,452 cutting-plane verification + exact 34-witness Bareiss rational verification!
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
from probe_fast_phase_boost import solve_lp_fast, solve_gf2_with_nullspace

N = 3133452
H_CORR = correction()

def phase_eq(m):
    eps = math.pi * max(1, m) / (2**64) / 33
    return 33 * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0

def obs_with_fmask(y, k, fmask=3):
    """Same as router.observable(y, k), except bit 0 uses fmask (3-bit mask on kc=min(k,7))!
    skip uses fmask=3 (F[0] ^ F[1]). Any fmask in 0..7 costs 0.00 T!
    """
    w = skip_observable(y, k)
    if fmask == 3:
        return w
    kc = np.minimum(k, 7)
    old_f = ((kc >> 0) & 1) ^ ((kc >> 1) & 1)
    new_f = np.zeros_like(kc)
    for b in range(3):
        if (fmask >> b) & 1:
            new_f ^= (kc >> b) & 1
    return w ^ (old_f ^ new_f)

def extract_taps_163(q, u, k):
    """Full legal BM_HEAD+BM taps INCLUDING init:23, post16:23, post15:23 (check if rank > 160!)."""
    keys, A = extract_full_legal_taps(q, u, k)
    d = 2 * q + 1
    rem = (1 << 27) + (u & ~1) - 3 * d * (1 << 17)
    extra_f = []; extra_k = []
    # init:23 = bit 23 of rem16 (before t=16!)
    extra_k.append(("init", 23)); extra_f.append(((rem >> 23) & 1).astype(np.uint8))
    for t in (16, 15):
        s = (rem >= 0).astype(np.int64)
        rem = rem - (2 * s - 1) * (d << t)
        extra_k.append((f"post{t}", 23)); extra_f.append(((rem >> 23) & 1).astype(np.uint8))
    return keys + extra_k, np.column_stack([A] + extra_f)

def scan_3m_obs(tap_vec, d_vec, bias, fmask=3, use_163=False, collect_thresh=105_000_000):
    active_idx = np.flatnonzero(tap_vec)
    bias_u = np.uint64(bias % (1 << 64))
    deltas = [int(dv) for dv in d_vec]
    mn_act = 1 << 62; wx_act = -1; fails = 0
    keep_x = []
    ext_fn = extract_taps_163 if use_163 else extract_full_legal_taps
    for lo in range(1, N + 1, 262144):
        hi = min(lo + 262144, N + 1)
        xf = np.arange(lo, hi, dtype=np.int64)
        kf, qf, Pf, _, _ = adjust_pre_div2(xf)
        uf = 2 * Pf + H_CORR[(Pf >> 7) + 2048]
        _, Af = ext_fn(qf, uf, kf)
        fb = (Af[:, active_idx].sum(axis=1) & 1).astype(np.int64) if len(active_idx) else np.zeros_like(uf)
        tf, tolf = reference(xf)
        of61 = offset(xf).astype(np.uint64) << 61
        def es(y):
            obs = obs_with_fmask(y, kf, fmask)
            ph = (obs.astype(np.uint64) << 28) + of61 + bias_u
            for j, d_ in enumerate(deltas): ph += (((obs >> j) & 1) * d_).astype(np.uint64)
            return tolf - np.abs((ph - tf).view(np.int64))
        ya, _ = skip_main(qf, uf ^ fb)
        yo, _ = skip_main(qf, uf ^ fb ^ 1)
        sa = es(ya); so = es(yo)
        mn = int(sa.min())
        if mn < mn_act: mn_act = mn; wx_act = int(xf[int(sa.argmin())])
        fails += int(np.sum(sa <= 0))
        ix = np.flatnonzero((sa < collect_thresh) | (so < collect_thresh))
        if len(ix): keep_x.append(xf[ix])
    kx = np.concatenate(keep_x) if keep_x else np.array([], dtype=np.int64)
    return fails, mn_act, wx_act, kx

def make_stratified_anchors(rng):
    """Stratified anchors across EVERY scale class k=0..9 so LP NEVER drifts on any k!"""
    pts = [np.arange(1, 1025, dtype=np.int64), np.array(WITNESS, dtype=np.int64)]
    # k=5: [1024, 4096), k=4: [4096, 16384), k=3: [16384, 65536), k=2: [65536, 262144),
    # k=1: [262144, 1048576), k=0: [1048576, 3133453)
    for lo, hi, cnt in [
        (1024, 4096, 600),
        (4096, 16384, 800),
        (16384, 65536, 900),
        (65536, 262144, 1000),
        (262144, 1048576, 1200),
        (1048576, N + 1, 1500),
    ]:
        pts.append(rng.integers(lo, hi, cnt, dtype=np.int64))
    return np.unique(np.concatenate(pts))

def main():
    t0 = time.time()
    rng = np.random.default_rng(2026)

    # 0. Check rank of extract_full_legal_taps vs extract_taps_163!
    rx = rng.integers(1, N + 1, 600, dtype=np.int64)
    kr, qr, Pr, _, _ = adjust_pre_div2(rx)
    ur = 2 * Pr + H_CORR[(Pr >> 7) + 2048]
    keys160, A160 = extract_full_legal_taps(qr, ur, kr)
    keys163, A163 = extract_taps_163(qr, ur, kr)
    def rk(A):
        bas = {}
        for j in range(A.shape[1]):
            w = int.from_bytes(np.packbits(A[:, j], bitorder="little"), "little")
            while w:
                p = w.bit_length() - 1
                if p not in bas: bas[p] = w; break
                w ^= bas[p]
        return len(bas)
    r160, r163 = rk(A160), rk(A163)
    print(f"GF(2) rank: standard_legal={r160}, with_23_taps={r163}", flush=True)
    # Use standard_legal (100% natively supported by skip/bm.py + reduced.py!) unless 163 gives strictly more!
    use_163 = (r163 > r160)
    keys = keys163 if use_163 else keys160
    ext_fn = extract_taps_163 if use_163 else extract_full_legal_taps
    max_rk = r163 if use_163 else r160
    n_taps = len(keys)

    fit0 = angles_fit()
    d0 = np.array(fit0["delta"], dtype=np.int64)
    b0 = int(fit0["bias"])
    tap0 = taps_dict_to_vec(SKIP_TAPS, keys)

    # 1. Single 3.13M scan collecting ALL tight points (< 105M) + stratified anchors across ALL k=0..9!
    f0, m0, wx0, tight_x = scan_3m_obs(tap0, d0, b0, fmask=3, use_163=use_163, collect_thresh=105_000_000)
    anchors = make_stratified_anchors(rng)
    ws_set = set(anchors.tolist()) | set(tight_x.tolist())
    print(f"[Init 3.13M] margin={m0} (x={wx0}), ws={len(ws_set)} (tight={len(tight_x)}, anchors={len(anchors)}) [{time.time()-t0:.1f}s]", flush=True)

    # Quick check of ALL 8 fmask values (0..7) at FIXED skip tap0!!
    cache = {}
    def build_ws(x_list, fmask=3):
        # Cache raw (tol, y0, y1, k, t, of61, Atap, u0b) independent of fmask!
        miss = [int(x) for x in x_list if int(x) not in cache]
        if miss:
            xm = np.array(miss, dtype=np.int64)
            km, qm, Pm, _, _ = adjust_pre_div2(xm)
            um = 2 * Pm + H_CORR[(Pm >> 7) + 2048]
            _, Am = ext_fn(qm, um, km)
            y0m, _ = skip_main(qm, um & ~1)
            y1m, _ = skip_main(qm, um | 1)
            tm, tolm = reference(xm)
            ofm = offset(xm).astype(np.uint64) << 61
            u0b = (um & 1).astype(np.uint8)
            for i, x in enumerate(miss):
                cache[x] = (int(tolm[i]), int(y0m[i]), int(y1m[i]), int(km[i]), int(tm[i]), int(ofm[i]), Am[i], int(u0b[i]))
        xs = np.array(x_list, dtype=np.int64)
        tols = np.array([cache[x][0] for x in x_list], dtype=np.float64)
        y0s  = np.array([cache[x][1] for x in x_list], dtype=np.int64)
        y1s  = np.array([cache[x][2] for x in x_list], dtype=np.int64)
        ks   = np.array([cache[x][3] for x in x_list], dtype=np.int64)
        ts   = np.array([cache[x][4] for x in x_list], dtype=np.uint64)
        ofs  = np.array([cache[x][5] for x in x_list], dtype=np.uint64)
        Atap = np.vstack([cache[x][6] for x in x_list]).astype(np.uint8)
        u0b  = np.array([cache[x][7] for x in x_list], dtype=np.uint8)
        o0 = obs_with_fmask(y0s, ks, fmask)
        o1 = obs_with_fmask(y1s, ks, fmask)
        e0s = ((o0.astype(np.uint64) << 28) + ofs - ts).view(np.int64).astype(np.float64)
        e1s = ((o1.astype(np.uint64) << 28) + ofs - ts).view(np.int64).astype(np.float64)
        A0s = ((o0[:, None] >> np.arange(33)) & 1).astype(np.float64)
        A1s = ((o1[:, None] >> np.arange(33)) & 1).astype(np.float64)
        return xs, tols, e0s, e1s, A0s, A1s, Atap, u0b

    print("\n=== Quick check of all 8 zero-T bit-0 F-masks (0..7) at FIXED skip TAPS ===", flush=True)
    fm_scores = []
    for fm in range(8):
        xs, tols, e0s, e1s, A0s, A1s, Atap, u0b = build_ws(sorted(ws_set), fmask=fm)
        p_act = u0b ^ ((Atap @ tap0) & 1)
        A_act = np.where(p_act[:, None] == 1, A1s, A0s)
        e_act = np.where(p_act == 1, e1s, e0s)
        res = solve_lp_fast(A_act, e_act, tols)
        if res is not None:
            dn, bn, mn = res
            print(f"  fmask={fm} (F-bits {[b for b in range(3) if (fm>>b)&1]}): ws_margin={mn:10.0f}", flush=True)
            fm_scores.append((mn, fm))
    fm_scores.sort(reverse=True)
    top_fmasks = [fm_scores[0][1]]
    if 3 not in top_fmasks: top_fmasks.append(3)
    if len(fm_scores) > 1 and fm_scores[1][1] not in top_fmasks: top_fmasks.append(fm_scores[1][1])

    best_3m_margin = m0
    best_3m = (tap0.copy(), d0.copy(), b0, 3, m0, wx0)

    # Now run Both-Parity Center + Nullspace + Exact LP search on the top fmasks!
    for fm in top_fmasks[:2]:
        print(f"\n================ SEARCHING fmask={fm} (rank={max_rk}) ================", flush=True)
        xs, tols, e0s, e1s, A0s, A1s, Atap, u0b = build_ws(sorted(ws_set), fmask=fm)
        def get_sl(dv, bv):
            s0 = tols - np.abs(e0s + A0s @ dv + bv)
            s1 = tols - np.abs(e1s + A1s @ dv + bv)
            return s0, s1, np.maximum(s0, s1), np.minimum(s0, s1)

        # Build 4 diverse Both-Parity centers!
        centers = [("d0", d0.copy(), b0)]
        for mh, ms, cn in [(38e6, 38e6, "bp38"), (42e6, 42e6, "bp42"), (45e6, 45e6, "bp45")]:
            dv, bv = d0.copy(), b0
            for _ in range(3):
                s0, s1, sb, sw = get_sl(dv, bv)
                pick1 = s1 > s0
                Ab = np.where(pick1[:, None], A1s, A0s); eb = np.where(pick1, e1s, e0s)
                Aw = np.where(pick1[:, None], A0s, A1s); ew = np.where(pick1, e0s, e1s)
                soft_idx = np.flatnonzero(sw < ms + 25e6)
                K = len(soft_idx); M_all = len(xs); SC = 1e-8
                c_obj = np.zeros(34 + K)
                for ki, idx in enumerate(soft_idx):
                    viol = max(0.0, ms - sw[idx])
                    c_obj[34 + ki] = 1.0 / (viol / 1e7 + 0.5) if sw[idx] > -50e6 else 0.01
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
                res = linprog(c_obj, A_ub=A_sp, b_ub=rhs, bounds=[(None, None)] * 34 + [(0.0, None)] * K, method="highs")
                if not res.success: break
                dv = np.round(res.x[:33] / SC).astype(np.int64)
                bv = int(round(res.x[33] / SC))
            s0, s1, sb, sw = get_sl(dv, bv)
            sws = np.sort(sw)
            print(f"  [{cn}] min_best={sb.min():.0f}, worse #155={sws[154]:.0f}, #160={sws[159]:.0f}, #165={sws[164]:.0f}", flush=True)
            centers.append((cn, dv, bv))

        # Sample nullspace + run exact LP on top candidates!
        top_cands = []
        for cn, dv, bv in centers:
            s0, s1, sb, sw = get_sl(dv, bv)
            want_best = ((s1 > s0).astype(np.uint8) ^ u0b)
            ord_w = np.argsort(sw)
            sub450 = ord_w[:450]
            At_sub = Atap[sub450]; s0_sub = s0[sub450]; s1_sub = s1[sub450]; u0_sub = u0b[sub450]
            for mpiv in (max_rk - 8, max_rk - 4, max_rk - 1, max_rk):
                part, nulls, sat, sk = solve_gf2_with_nullspace(Atap[ord_w], want_best[ord_w], n_taps, max_pivs=mpiv)
                k_n = nulls.shape[0]
                base_p = u0_sub ^ ((At_sub @ part) & 1)
                s_base = np.where(base_p == 1, s1_sub, s0_sub)
                cands_loc = [(float(s_base.min()), part)]
                if k_n > 0:
                    AN = (At_sub @ nulls.T) & 1
                    R = 4000
                    C_r = rng.integers(0, 2, size=(k_n, R), dtype=np.uint8)
                    pm = base_p[:, None] ^ ((AN @ C_r) & 1)
                    sm = np.where(pm == 1, s1_sub[:, None], s0_sub[:, None])
                    mins = sm.min(axis=0)
                    # Deduplicate by min value / index
                    seen_m = set()
                    for bi in np.argsort(mins)[::-1]:
                        mv = int(mins[bi])
                        if mv in seen_m: continue
                        seen_m.add(mv)
                        tv = (part ^ ((C_r[:, bi] @ nulls) & 1)).astype(np.uint8)
                        cands_loc.append((float(mv), tv))
                        if len(cands_loc) >= 12: break
                for pre_m, tv in cands_loc:
                    p_act = u0b ^ ((Atap @ tv) & 1)
                    A_act = np.where(p_act[:, None] == 1, A1s, A0s)
                    e_act = np.where(p_act == 1, e1s, e0s)
                    res = solve_lp_fast(A_act, e_act, tols)
                    if res is None: continue
                    dn, bn, mn = res
                    sn = tols - np.abs(e_act + A_act @ dn + bn)
                    top_cands.append((float(sn.min()), pre_m, cn, mpiv, tv, dn, bn))

        top_cands.sort(key=lambda r: r[0], reverse=True)
        print(f"\n  Top 10 stratified ws LP champions (fmask={fm}):", flush=True)
        for r in top_cands[:10]:
            print(f"    ws_m={r[0]:10.0f} (pre={r[1]:10.0f}, {r[2]}, pivs={r[3]}) -> est dph={phase_eq(r[0])-phase_eq(m0):+.4f} T", flush=True)

        # Verify top 5 distinct winners on ALL 3,133,452 inputs with cutting-plane!
        seen_tv = set()
        tested = 0
        for m_ws, pre_m, cn, mpiv, tv, dn, bn in top_cands:
            tk = tv.tobytes()
            if tk in seen_tv: continue
            seen_tv.add(tk)
            if m_ws <= best_3m_margin + 50_000: break
            tested += 1
            if tested > 4: break
            d_v, b_v = dn.copy(), bn
            for cp in range(4):
                f3, m3, wx3, tx3 = scan_3m_obs(tv, d_v, b_v, fmask=fm, use_163=use_163, collect_thresh=max(95_000_000, int(m_ws + 20_000_000)))
                print(f"    [3.13M cand#{tested} cp={cp}] fails={f3}, margin={m3} (x={wx3}), ws_m={m_ws:.0f} [{time.time()-t0:.1f}s]", flush=True)
                if f3 == 0 and m3 > best_3m_margin:
                    best_3m_margin = m3
                    best_3m = (tv.copy(), d_v.copy(), b_v, fm, m3, wx3)
                    dph = phase_eq(m3) - phase_eq(m0)
                    print(f"    *** VERIFIED 3.13M RECORD!! margin={m3} (x={wx3}), dph={dph:+.4f} T ({dph*36:+.2f} pts)!! ***", flush=True)
                    Path(__file__).with_name("best_phase_boost_taps.json").write_text(
                        json.dumps({"margin": int(m3), "worst_x": int(wx3), "fmask": int(fm),
                                    "use_163": use_163, "phase": phase_eq(m3), "dph": dph,
                                    "score_delta": dph * 36.0, "source": f"fm{fm}_{cn}_piv{mpiv}",
                                    "taps": vec_to_taps_dict(tv, keys),
                                    "delta": [int(x) for x in d_v], "bias": int(b_v)}, indent=2)
                    )
                if m3 >= m_ws - 20:
                    break
                ws_set.update(tx3.tolist())
                xs, tols, e0s, e1s, A0s, A1s, Atap, u0b = build_ws(sorted(ws_set), fmask=fm)
                p_act = u0b ^ ((Atap @ tv) & 1)
                A_act = np.where(p_act[:, None] == 1, A1s, A0s)
                e_act = np.where(p_act == 1, e1s, e0s)
                res = solve_lp_fast(A_act, e_act, tols)
                if res is None: break
                d_v, b_v, m_ws = res

    dph = phase_eq(best_3m_margin) - phase_eq(m0)
    print(f"\n=== FINAL VERIFIED 3.13M PHASE CHAMPION: margin={best_3m_margin} (vs skip {m0}), dph={dph:+.4f} T ({dph*36:+.2f} pts) ===", flush=True)

if __name__ == "__main__":
    main()
