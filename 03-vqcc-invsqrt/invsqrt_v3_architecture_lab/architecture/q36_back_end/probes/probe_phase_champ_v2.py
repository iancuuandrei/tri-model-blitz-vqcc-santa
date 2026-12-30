# SPDX-License-Identifier: Apache-2.0
"""FREE PHASE-MARGIN CHAMPION ENGINE v2 (0.00 T arithmetic, 0 extra qubits!!):
Combines:
  1. Complete tight-point working set across ALL 3,133,452 inputs (all inv<180M, all var sw<130M,
     plus 8,000 stratified anchors across k=0..9) — eliminates LP drift!
  2. Trust-region LP during exploration (|d[j] - d0[j]| <= 180M) + exact unbounded LP + 3.13M cutting planes!
  3. Iterative Active-Witness Upgrade in GF(2)^163 (and GF(2)^160) starting from skip's 38.67M AND from
     fresh reweighted Both-Parity LP centers (bp45, bp48, bp51, bp54), screening ALL tight var points!
  4. Tests BOTH fmask=3 (skip) AND fmask=0 (even fmask -> 58.43M inv ceiling!) AND fmask=2!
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
from probe_stratified_phase_champ import obs_with_fmask, extract_taps_163

N = 3133452
H_CORR = correction()

def phase_eq(m):
    eps = math.pi * max(1, m) / (2**64) / 33
    return 33 * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0

def solve_lp_box(A, e, tol, d_center=None, box=None):
    """Maximize m s.t. |e + A @ d + b| <= tol - m, optionally |d - d_center| <= box."""
    M = A.shape[0]
    SC = 1e-8
    r_p = np.arange(M); r_m = np.arange(M, 2 * M)
    nz_r, nz_c = np.nonzero(A)
    rows = np.concatenate([nz_r, r_p, r_p, nz_r + M, r_m, r_m])
    cols = np.concatenate([nz_c, np.full(M, 33), np.full(M, 34),
                           nz_c, np.full(M, 33), np.full(M, 34)])
    vals = np.concatenate([np.ones(len(nz_r)), np.ones(M), np.ones(M),
                           -np.ones(len(nz_r)), -np.ones(M), np.ones(M)])
    A_ub = csc_matrix((vals, (rows, cols)), shape=(2 * M, 35))
    b_ub = np.concatenate([(tol - e) * SC, (tol + e) * SC])
    c_obj = np.zeros(35); c_obj[34] = -1.0
    if d_center is not None and box is not None:
        bounds = [((float(d_center[j]) - box) * SC, (float(d_center[j]) + box) * SC) for j in range(33)]
        bounds += [(None, None), (None, None)]
    else:
        bounds = [(None, None)] * 35
    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        return None
    d = np.round(res.x[:33] / SC).astype(np.int64)
    b = int(round(res.x[33] / SC))
    m = float(res.x[34] / SC)
    return d, b, m

def gf2_solve_greedy(A_rows, want_bits, n_cols, max_pivs=None):
    """Greedily add consistent rows from A_rows (uint8) @ x = want_bits over GF(2).
    Returns (part_vec, null_basis (k x n_cols uint8), n_sat, n_skip)."""
    pivs = {}  # col -> (row_int, rhs)
    n_sat = 0; n_skip = 0
    for i in range(A_rows.shape[0]):
        if max_pivs is not None and len(pivs) >= max_pivs:
            break
        row = 0
        nz = np.flatnonzero(A_rows[i])
        for c in nz: row |= (1 << int(c))
        rhs = int(want_bits[i])
        while row:
            p = row.bit_length() - 1
            if p not in pivs:
                pivs[p] = (row, rhs)
                n_sat += 1
                break
            pr, pb = pivs[p]
            row ^= pr; rhs ^= pb
        else:
            if rhs == 0: n_sat += 1
            else: n_skip += 1
    # Back-substitute to RREF
    piv_cols = sorted(pivs.keys())
    for p in piv_cols:
        r, b = pivs[p]
        for q in piv_cols:
            if q < p and ((r >> q) & 1):
                qr, qb = pivs[q]
                r ^= qr; b ^= qb
        pivs[p] = (r, b)
    part = np.zeros(n_cols, dtype=np.uint8)
    for p, (r, b) in pivs.items():
        part[p] = b
    free_cols = [c for c in range(n_cols) if c not in pivs]
    nulls = np.zeros((len(free_cols), n_cols), dtype=np.uint8)
    for idx, fc in enumerate(free_cols):
        nulls[idx, fc] = 1
        for p, (r, _) in pivs.items():
            if (r >> fc) & 1:
                nulls[idx, p] = 1
    return part, nulls, n_sat, n_skip

def scan_3m(tap_vec, d_vec, bias, fmask, use_163, collect_thresh=90_000_000):
    active_idx = np.flatnonzero(tap_vec)
    bu = np.uint64(bias % (1 << 64))
    dl = [int(dv) for dv in d_vec]
    mn_act = 1 << 62; wx_act = -1; fails = 0
    add_x = []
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
            ph = (obs.astype(np.uint64) << 28) + of61 + bu
            for j, d_ in enumerate(dl): ph += (((obs >> j) & 1) * d_).astype(np.uint64)
            return tolf - np.abs((ph - tf).view(np.int64))
        ya, _ = skip_main(qf, uf ^ fb)
        sa = es(ya)
        mn = int(sa.min())
        if mn < mn_act: mn_act = mn; wx_act = int(xf[int(sa.argmin())])
        fails += int(np.sum(sa <= 0))
        ix = np.flatnonzero(sa < collect_thresh)
        if len(ix): add_x.append(xf[ix])
    ax = np.concatenate(add_x) if add_x else np.array([], dtype=np.int64)
    return fails, mn_act, wx_act, ax

def main():
    t0 = time.time()
    rng = np.random.default_rng(202601)
    fit0 = angles_fit()
    d0 = np.array(fit0["delta"], dtype=np.int64)
    b0 = int(fit0["bias"])
    m0 = int(fit0["margin"])

    # Determine keys for 163 taps (last 3 are init:23, post16:23, post15:23)
    k_t, q_t, P_t, _, _ = adjust_pre_div2(np.array([1, 2, 3, 4], dtype=np.int64))
    u_t = 2 * P_t + H_CORR[(P_t >> 7) + 2048]
    keys163, _ = extract_taps_163(q_t, u_t, k_t)
    keys160, _ = extract_full_legal_taps(q_t, u_t, k_t)
    n163 = len(keys163); n160 = len(keys160)
    tap0_163 = taps_dict_to_vec(SKIP_TAPS, keys163)

    # STEP 1: Build comprehensive initial working set across ALL 3.13M (1 scan, ~22s)
    anch = [np.arange(1, 2049, dtype=np.int64), np.array(WITNESS, dtype=np.int64),
            np.array([1100, 3867, 27190, 61470, 2302768], dtype=np.int64)]
    for lo, hi, cnt in [
        (2049, 4096, 600),
        (4096, 16384, 900),
        (16384, 65536, 1000),
        (65536, 262144, 1200),
        (262144, 1048576, 1400),
        (1048576, N + 1, 1800),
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
    print(f"[Init] ws_set={len(ws_set)} (inv<180M={sum(len(z) for z in inv_t)}, var<130M={sum(len(z) for z in var_t)}) [{time.time()-t0:.1f}s]", flush=True)

    # Raw per-x cache (independent of fmask!)
    cache = {}
    def ensure_cache(x_list):
        miss = [int(x) for x in x_list if int(x) not in cache]
        if not miss: return
        xm = np.array(miss, dtype=np.int64)
        km, qm, Pm, _, _ = adjust_pre_div2(xm)
        um = 2 * Pm + H_CORR[(Pm >> 7) + 2048]
        _, Am = extract_taps_163(qm, um, km)
        y0m, _ = skip_main(qm, um & ~1)
        y1m, _ = skip_main(qm, um | 1)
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
        A163 = np.vstack([cache[x][6] for x in xl]).astype(np.uint8)
        u0b  = np.array([cache[x][7] for x in xl], dtype=np.uint8)
        same = (y0s == y1s)
        o0 = obs_with_fmask(y0s, ks, fmask)
        o1 = obs_with_fmask(y1s, ks, fmask)
        e0s = ((o0.astype(np.uint64) << 28) + ofs - ts).view(np.int64).astype(np.float64)
        e1s = ((o1.astype(np.uint64) << 28) + ofs - ts).view(np.int64).astype(np.float64)
        A0s = ((o0[:, None] >> np.arange(33)) & 1).astype(np.float64)
        A1s = ((o1[:, None] >> np.arange(33)) & 1).astype(np.float64)
        return xs, tols, same, e0s, e1s, A0s, A1s, A163, u0b

    best_3m_margin = m0
    best_3m_info = None

    def try_verify_3m(tv, dv, bv, fm, use_163, tag):
        nonlocal best_3m_margin, best_3m_info
        keys = keys163 if use_163 else keys160
        # First refine on current ws unbounded
        xs, tols, same, e0s, e1s, A0s, A1s, A163, u0b = build_ws(fm)
        Atap = A163 if use_163 else A163[:, :n160]
        p_act = u0b ^ ((Atap @ tv) & 1)
        A_act = np.where(p_act[:, None] == 1, A1s, A0s)
        e_act = np.where(p_act == 1, e1s, e0s)
        res = solve_lp_box(A_act, e_act, tols)
        if res is None: return 0
        d_v, b_v, m_ws = res
        if m_ws <= best_3m_margin + 100_000:
            return m_ws
        for cp in range(5):
            f3, m3, wx3, ax3 = scan_3m(tv, d_v, b_v, fm, use_163, collect_thresh=max(55_000_000, int(m_ws + 8_000_000)))
            print(f"    [3.13M {tag} cp={cp}] fails={f3}, m3={m3:,} (wx={wx3}), ws_m={m_ws:,.0f}, add={len(ax3)} [{time.time()-t0:.1f}s]", flush=True)
            if f3 == 0 and m3 > best_3m_margin:
                best_3m_margin = m3
                dph = phase_eq(m3) - phase_eq(m0)
                best_3m_info = {
                    "margin": int(m3), "worst_x": int(wx3), "fmask": int(fm),
                    "use_163": bool(use_163), "phase": phase_eq(m3), "dph": dph,
                    "score_delta": dph * 36.0, "source": tag,
                    "taps": vec_to_taps_dict(tv, keys),
                    "delta": [int(z) for z in d_v], "bias": int(b_v),
                }
                Path(__file__).with_name("best_phase_champ_v2.json").write_text(json.dumps(best_3m_info, indent=2))
                print(f"    *** VERIFIED 3.13M RECORD!! margin={m3:,} (wx={wx3}), dph={dph:+.4f} T ({dph*36:+.2f} pts) ***", flush=True)
            if m3 >= m_ws - 20 or len(ax3) == 0:
                return m3
            if len(ax3) > 6000:
                # Only keep worst 3000 so ws stays lean
                ax3 = ax3[:3000]
            ws_set.update(ax3.tolist())
            xs, tols, same, e0s, e1s, A0s, A1s, A163, u0b = build_ws(fm)
            Atap = A163 if use_163 else A163[:, :n160]
            p_act = u0b ^ ((Atap @ tv) & 1)
            A_act = np.where(p_act[:, None] == 1, A1s, A0s)
            e_act = np.where(p_act == 1, e1s, e0s)
            res = solve_lp_box(A_act, e_act, tols)
            if res is None: return m3
            d_v, b_v, m_ws = res
            if m_ws <= best_3m_margin + 50_000:
                return m_ws
        return m3

    # Also find exact 3.13M invariant ceiling for fmask=0 first!
    for fm in (3, 0):
        xs, tols, same, e0s, e1s, A0s, A1s, A163, u0b = build_ws(fm)
        res_inv = solve_lp_box(A0s[same], e0s[same], tols[same], d_center=d0, box=250_000_000)
        if res_inv:
            print(f"[fmask={fm}] inv ws ceiling (box 250M): {res_inv[2]:,.0f} (dph={phase_eq(res_inv[2])-phase_eq(m0):+.4f} T)", flush=True)

    # MAIN SEARCH over (fmask, use_163) configurations!
    configs = [
        (3, False),  # rank=160, skip's fmask=3 (0 changes to reduced.py or router.py!)
        (3, True),   # rank=163, skip's fmask=3 (+init/post16/post15:23)
        (0, False),  # rank=160, fmask=0 (even fmask -> higher inv ceiling!)
        (0, True),   # rank=163, fmask=0
    ]

    for fm, use_163 in configs:
        tag_base = f"fm{fm}_r{163 if use_163 else 160}"
        print(f"\n==================== {tag_base} ====================", flush=True)
        xs, tols, same, e0s, e1s, A0s, A1s, A163, u0b = build_ws(fm)
        Atap = A163 if use_163 else A163[:, :n160]
        n_t = Atap.shape[1]
        var_idx = np.flatnonzero(~same)
        Av = Atap[var_idx]; u0v = u0b[var_idx]

        def eval_sl(dv, bv):
            s0 = tols - np.abs(e0s + A0s @ dv + bv)
            s1 = tols - np.abs(e1s + A1s @ dv + bv)
            return s0, s1

        def climb_from(tv_init, dv_init, bv_init, label, steps=12):
            """Iterative Active-Witness Upgrade in GF(2)^n_t + exact LP!"""
            tv = tv_init.copy()
            p_act = u0b ^ ((Atap @ tv) & 1)
            A_act = np.where(p_act[:, None] == 1, A1s, A0s)
            e_act = np.where(p_act == 1, e1s, e0s)
            res = solve_lp_box(A_act, e_act, tols, d_center=d0, box=220_000_000)
            if res is None:
                res = solve_lp_box(A_act, e_act, tols)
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
                # Active/near-active points stuck on BAD parity (want flip=1!)
                cand_best = None
                for band, prot_gap, upg_first in [
                    (4_000_000, 6_000_000, True),
                    (7_000_000, 9_000_000, True),
                    (5_000_000, 12_000_000, False),
                    (2_000_000, 15_000_000, True),
                ]:
                    upg_i = np.flatnonzero((sav < cur_m + band) & (sov > sav + 5_000_000))
                    upg_i = upg_i[np.argsort(sav[upg_i])]
                    prot_i = np.flatnonzero((sav >= cur_m + band) & (sov < cur_m + prot_gap))
                    prot_i = prot_i[np.argsort(sov[prot_i])]
                    if len(upg_i) == 0: continue
                    # Build prioritized GF(2) system for delta_tv:
                    # Must ALWAYS protect catastrophic traps (sov < cur_m - 10M) FIRST!
                    cat_i = prot_i[sov[prot_i] < cur_m - 5_000_000]
                    mid_i = prot_i[sov[prot_i] >= cur_m - 5_000_000]
                    if upg_first:
                        ord_idx = np.concatenate([cat_i, upg_i, mid_i])
                        want = np.concatenate([np.zeros(len(cat_i), np.uint8), np.ones(len(upg_i), np.uint8), np.zeros(len(mid_i), np.uint8)])
                    else:
                        ord_idx = np.concatenate([cat_i, mid_i[:max(0, n_t - len(cat_i) - min(18, len(upg_i)))], upg_i, mid_i[max(0, n_t - len(cat_i) - min(18, len(upg_i))):]])
                        want = np.concatenate([np.zeros(len(cat_i), np.uint8), np.zeros(len(ord_idx) - len(cat_i) - len(upg_i) - max(0, len(mid_i) - max(0, n_t - len(cat_i) - min(18, len(upg_i)))), np.uint8)])
                        # Cleaner build:
                        k_mid = max(0, n_t - len(cat_i) - min(22, len(upg_i)))
                        ord_idx = np.concatenate([cat_i, mid_i[:k_mid], upg_i, mid_i[k_mid:]])
                        want = np.concatenate([np.zeros(len(cat_i) + len(mid_i[:k_mid]), np.uint8),
                                               np.ones(len(upg_i), np.uint8),
                                               np.zeros(len(mid_i[k_mid:]), np.uint8)])
                    # Also try capping pivots at n_t - 4 and n_t
                    for mpiv in (n_t - 5, n_t):
                        part, nulls, n_sat, n_sk = gf2_solve_greedy(Av[ord_idx], want, n_t, max_pivs=mpiv)
                        # Evaluate part + 4000 nullspace samples on ALL var_idx!
                        base_fl = (Av @ part) & 1
                        p_base = pv ^ base_fl
                        s_base = np.where(p_base == 1, s1v, s0v)
                        cands_dtv = [(float(s_base.min()), part)]
                        kn = nulls.shape[0]
                        if kn > 0:
                            # Screen against ALL var points where min(s0v, s1v) < cur_m + 40M
                            chk = np.flatnonzero(np.minimum(s0v, s1v) < cur_m + 45_000_000)
                            AN = (Av[chk] @ nulls.T) & 1
                            R = 4000
                            Cr = rng.integers(0, 2, size=(kn, R), dtype=np.uint8)
                            pm = p_base[chk, None] ^ ((AN @ Cr) & 1)
                            sm = np.where(pm == 1, s1v[chk, None], s0v[chk, None])
                            mins = sm.min(axis=0)
                            bi = int(np.argmax(mins))
                            dtv_b = (part ^ ((Cr[:, bi] @ nulls) & 1)).astype(np.uint8)
                            cands_dtv.append((float(mins[bi]), dtv_b))
                            # Also take 2nd best distinct
                            ord_b = np.argsort(mins)[::-1]
                            for idx_b in ord_b[1:20]:
                                if mins[idx_b] < mins[bi] - 500_000: break
                                if int(mins[idx_b]) != int(mins[bi]):
                                    cands_dtv.append((float(mins[idx_b]), (part ^ ((Cr[:, idx_b] @ nulls) & 1)).astype(np.uint8)))
                                    break
                        for pre_m, dtv in cands_dtv:
                            if pre_m < cur_m - 25_000_000: continue
                            tv_try = tv ^ dtv
                            p_try = u0b ^ ((Atap @ tv_try) & 1)
                            A_try = np.where(p_try[:, None] == 1, A1s, A0s)
                            e_try = np.where(p_try == 1, e1s, e0s)
                            res_t = solve_lp_box(A_try, e_try, tols, d_center=d0, box=220_000_000)
                            if res_t is None: continue
                            dt, bt, mt = res_t
                            if cand_best is None or mt > cand_best[0]:
                                cand_best = (mt, tv_try, dt, bt, pre_m)
                if cand_best is None or cand_best[0] <= cur_m + 50_000:
                    break
                cur_m, tv, dv, bv, pm_used = cand_best
                if cur_m > best_loc[0]:
                    best_loc = (cur_m, tv.copy(), dv.copy(), bv)
                print(f"    [climb {label} step={st+1}] ws_m={cur_m:,.0f} (pre={pm_used:,.0f}, dph={phase_eq(cur_m)-phase_eq(m0):+.4f} T)", flush=True)
            return best_loc

        champions = []
        # A. Climb directly from skip's tap0!
        tv_start = tap0_163[:n_t].copy()
        loc0 = climb_from(tv_start, d0, b0, f"{tag_base}_skip0", steps=10)
        if loc0: champions.append(("skip0", loc0))

        # B. Build 3 Both-Parity LP centers (with box 200M so d never blows up!) -> sample nullspace -> climb!
        for mh, ms, cn in [(42e6, 44e6, "bp44"), (45e6, 47e6, "bp47"), (47e6, 50e6, "bp50")]:
            dv, bv = d0.copy(), b0
            ok_bp = False
            for _ in range(3):
                s0, s1 = eval_sl(dv, bv)
                sb = np.maximum(s0, s1); sw = np.minimum(s0, s1)
                pick1 = s1 > s0
                Ab = np.where(pick1[:, None], A1s, A0s); eb = np.where(pick1, e1s, e0s)
                Aw = np.where(pick1[:, None], A0s, A1s); ew = np.where(pick1, e0s, e1s)
                # Soft penalties ONLY on (~same) points with sw < ms + 25M!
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
                bnds = [((float(d0[j]) - 220e6) * SC, (float(d0[j]) + 220e6) * SC) for j in range(33)] + [(None, None)] + [(0.0, None)] * K
                res = linprog(c_obj, A_ub=A_sp, b_ub=rhs, bounds=bnds, method="highs")
                if not res.success: break
                dv = np.round(res.x[:33] / SC).astype(np.int64)
                bv = int(round(res.x[33] / SC))
                ok_bp = True
            if not ok_bp:
                print(f"  [{tag_base} {cn}] infeasible", flush=True); continue
            s0, s1 = eval_sl(dv, bv)
            s0v, s1v = s0[var_idx], s1[var_idx]
            swv = np.minimum(s0v, s1v)
            sws = np.sort(swv)
            print(f"  [{tag_base} {cn}] inv_min={s0[same].min():,.0f}, worse #{n_t-5}={sws[n_t-6]:,.0f}, #{n_t}={sws[n_t-1]:,.0f}, #{n_t+10}={sws[n_t+9]:,.0f}", flush=True)
            want_v = ((s1v > s0v).astype(np.uint8) ^ u0v)
            ord_w = np.argsort(swv)
            chk = ord_w[:min(len(ord_w), 1200)]  # Check ALL tight var points!
            best_bp_seed = None
            for mpiv in (n_t - 8, n_t - 4, n_t):
                part, nulls, _, _ = gf2_solve_greedy(Av[ord_w], want_v[ord_w], n_t, max_pivs=mpiv)
                bp = u0v ^ ((Av @ part) & 1)
                sb_p = np.where(bp == 1, s1v, s0v)
                cands = [(float(sb_p.min()), part)]
                kn = nulls.shape[0]
                if kn > 0:
                    AN = (Av[chk] @ nulls.T) & 1
                    R = 8000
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
                    res_t = solve_lp_box(A_try, e_try, tols, d_center=d0, box=220_000_000)
                    if res_t is None: continue
                    dt, bt, mt = res_t
                    if best_bp_seed is None or mt > best_bp_seed[0]:
                        best_bp_seed = (mt, tv_c, dt, bt)
            if best_bp_seed:
                loc = climb_from(best_bp_seed[1], best_bp_seed[2], best_bp_seed[3], f"{tag_base}_{cn}", steps=8)
                if loc: champions.append((cn, loc))

        # Verify top 2 distinct champions from this config on ALL 3,133,452 inputs!
        champions.sort(key=lambda r: r[1][0], reverse=True)
        seen_tv = set(); n_ver = 0
        for cname, (m_ws, tv_c, dv_c, bv_c) in champions:
            tk = tv_c.tobytes()
            if tk in seen_tv: continue
            seen_tv.add(tk)
            if m_ws <= best_3m_margin + 100_000: continue
            n_ver += 1
            if n_ver > 2: break
            try_verify_3m(tv_c, dv_c, bv_c, fm, use_163, f"{tag_base}_{cname}")

    print(f"\n=== DONE [{time.time()-t0:.1f}s] BEST 3.13M MARGIN = {best_3m_margin:,} (skip {m0:,}) ===", flush=True)
    if best_3m_info:
        print(f"  dph = {best_3m_info['dph']:+.4f} T ({best_3m_info['score_delta']:+.2f} pts), fmask={best_3m_info['fmask']}, use_163={best_3m_info['use_163']}, source={best_3m_info['source']}", flush=True)

if __name__ == "__main__":
    main()
