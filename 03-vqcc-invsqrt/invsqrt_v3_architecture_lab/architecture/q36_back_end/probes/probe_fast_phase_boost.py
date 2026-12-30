# SPDX-License-Identifier: Apache-2.0
"""ULTRA-FAST IN-MEMORY WITNESS-TARGETED NULLSPACE IDLE.PY + ANGLES.PY MARGIN BOOSTER!
Zero arithmetic cost, zero extra qubits — pure FREE phase cost reduction below skip's 238.6344 T (margin=38,669,880)!
Algorithm:
  1. Single 3.13M scan (25s) collects ALL inputs with min(s0, s1) < 95M (~1,500 inputs) + 3,000 random anchors.
  2. Cache (A0, e0, A1, e1, tol, A_tap) for this ~4,500-point working set in RAM!
  3. Run 40+ FAST in-memory alternating rounds (0.15s per round!):
     - Solve exact 33-angle minimax LP on active parity -> exact margin M_cur and active witness set W (slack <= M_cur + 50k)!
     - Identify W_flip = {x in W : sl_opp(x) > M_cur + 500k} (typically 5-25 LP witnesses!).
     - Build GF(2) constraint system on delta_tap:
         * Hard: protect ALL inputs with sl_opp(x) <= M_safe (starts at 0, or M_cur - 15M), want=0
         * Flip: set delta_tap = 1 on W_flip (or top k of W_flip!)
         * Soft: protect worst remaining sl_opp(x) < M_cur + 10M up to (rank - n_free) constraints!
       Leave n_free in {8..14} nullspace dimensions -> sample 2,000 nullspace combinations in 0.05s (vectorized numpy!)
       and pick the exact tap_new maximizing min_x sl_new(x) (AND checking fast LP margin)!
     - Re-solve LP on working set (0.05s)!
  4. Whenever working-set margin hits a new record (e.g. > 42M, > 46M, > 50M, > 55M...), run FULL 3,133,452
     verification (25s)! If ANY unseen input has slack < M_ws, add it to the working set and keep climbing!
  5. Save the verified global 3.13M champion (TAPS, delta, bias, exact margin, worst_x)!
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
from router import observable
from angles import fit as angles_fit, WITNESS
from idle import TAPS as SKIP_TAPS
from probe_alternating_idle_angles import extract_full_legal_taps, taps_dict_to_vec, vec_to_taps_dict

N = 3133452
H_CORR = correction()

def scan_3m(tap_vec, keys, d_vec, bias, collect_thresh=90_000_000):
    """Exact 3.13M scan of active parity (and opposite parity for tight collection)."""
    active_idx = np.flatnonzero(tap_vec)
    bias_u = np.uint64(bias % (1 << 64))
    deltas = [int(dv) for dv in d_vec]
    mn_act = 1 << 62; wx_act = -1; fails = 0
    keep_x = []
    for lo in range(1, N + 1, 262144):
        hi = min(lo + 262144, N + 1)
        xf = np.arange(lo, hi, dtype=np.int64)
        kf, qf, Pf, _, _ = adjust_pre_div2(xf)
        uf = 2 * Pf + H_CORR[(Pf >> 7) + 2048]
        _, Af = extract_full_legal_taps(qf, uf, kf)
        fb = (Af[:, active_idx].sum(axis=1) & 1).astype(np.int64) if len(active_idx) else np.zeros_like(uf)
        tf, tolf = reference(xf)
        of61 = offset(xf).astype(np.uint64) << 61
        def es(y):
            obs = observable(y, kf)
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

def solve_lp_fast(A_ws, e_ws, tol_ws):
    M_all = len(e_ws); SC = 1e-8
    c_m = np.zeros(35); c_m[34] = -1.0
    r_p = np.arange(M_all); r_m = np.arange(M_all, 2 * M_all)
    nz_r, nz_c = np.nonzero(A_ws)
    rows = np.concatenate([nz_r, r_p, r_p, nz_r + M_all, r_m, r_m])
    cols = np.concatenate([nz_c, np.full(M_all, 33), np.full(M_all, 34), nz_c, np.full(M_all, 33), np.full(M_all, 34)])
    vals = np.concatenate([np.ones(len(nz_r)), np.ones(M_all), np.ones(M_all), -np.ones(len(nz_r)), -np.ones(M_all), np.ones(M_all)])
    rhs_m = np.concatenate([(tol_ws - e_ws) * SC, (tol_ws + e_ws) * SC])
    A_m = csc_matrix((vals, (rows, cols)), shape=(2 * M_all, 35))
    res = linprog(c_m, A_ub=A_m, b_ub=rhs_m, bounds=[(None, None)] * 35, method="highs")
    if not res.success: return None
    d = np.round(res.x[:33] / SC).astype(np.int64)
    b = int(round(res.x[33] / SC))
    return d, b, float(res.x[34] / SC)

def solve_gf2_with_nullspace(A_rows, want_rows, n_cols, max_pivs=148):
    """Build consistent priority constraints up to max_pivs independent rows!
    Returns (particular_sol uint8[n_cols], null_basis uint8[k_null, n_cols], sat, skipped).
    """
    pivs = {}
    sat = 0; skipped = 0
    for i in range(len(want_rows)):
        r = 0
        for j in np.flatnonzero(A_rows[i]):
            r |= 1 << (int(j) + 1)
        r |= int(want_rows[i])
        t = r
        while t >= 2:
            tc = t >> 1
            p = (tc & -tc).bit_length()
            if p not in pivs:
                if len(pivs) >= max_pivs:
                    skipped += 1
                    break
                pivs[p] = t
                sat += 1
                break
            t ^= pivs[p]
        else:
            if t == 0: sat += 1
            else: skipped += 1
    pkeys = sorted(pivs.keys())
    for p in reversed(pkeys):
        rp = pivs[p]
        for q in pkeys:
            if q < p and ((pivs[q] >> p) & 1):
                pivs[q] ^= rp
    part = np.zeros(n_cols, dtype=np.uint8)
    for p, rp in pivs.items():
        if rp & 1: part[p - 1] = 1
    free_cols = [j for j in range(n_cols) if (j + 1) not in pivs]
    nulls = []
    for fc in free_cols:
        v = np.zeros(n_cols, dtype=np.uint8)
        v[fc] = 1
        for p, rp in pivs.items():
            if (rp >> (fc + 1)) & 1:
                v[p - 1] = 1
        nulls.append(v)
    return part, np.array(nulls, dtype=np.uint8) if nulls else np.zeros((0, n_cols), dtype=np.uint8), sat, skipped

def main():
    t0 = time.time()
    fit0 = angles_fit()
    d_cur = np.array(fit0["delta"], dtype=np.int64)
    b_cur = int(fit0["bias"])

    # Get keys
    k0, q0, P0, _, _ = adjust_pre_div2(np.array([1, 2], dtype=np.int64))
    u0 = 2 * P0 + H_CORR[(P0 >> 7) + 2048]
    keys, _ = extract_full_legal_taps(q0, u0, k0)
    tap_cur = taps_dict_to_vec(SKIP_TAPS, keys)
    n_taps = len(keys)

    # Step 1: Initial 3.13M scan to collect ALL points with min(s0, s1) < 90M!
    fails, mn_3m, wx_3m, tight_x = scan_3m(tap_cur, keys, d_cur, b_cur, collect_thresh=90_000_000)
    print(f"[Init 3.13M] fails={fails}, margin={mn_3m} (x={wx_3m}), collected(<90M)={len(tight_x)} [{time.time()-t0:.1f}s]", flush=True)
    assert fails == 0 and mn_3m == 38669880

    rng = np.random.default_rng(2026)
    ws_set = set(WITNESS) | set(range(1, 512)) | set(tight_x.tolist()) | set(rng.integers(1, N + 1, 3500, dtype=np.int64).tolist())

    # Cache dict for working set
    cache = {}
    def build_ws_arrays(x_list):
        miss = [int(x) for x in x_list if int(x) not in cache]
        if miss:
            xm = np.array(miss, dtype=np.int64)
            km, qm, Pm, _, _ = adjust_pre_div2(xm)
            um = 2 * Pm + H_CORR[(Pm >> 7) + 2048]
            _, Am = extract_full_legal_taps(qm, um, km)
            y0m, _ = skip_main(qm, um & ~1)
            y1m, _ = skip_main(qm, um | 1)
            tm, tolm = reference(xm)
            ofm = offset(xm).astype(np.uint64) << 61
            o0 = observable(y0m, km); o1 = observable(y1m, km)
            e0 = ((o0.astype(np.uint64) << 28) + ofm - tm).view(np.int64)
            e1 = ((o1.astype(np.uint64) << 28) + ofm - tm).view(np.int64)
            A0 = ((o0[:, None] >> np.arange(33)) & 1).astype(np.uint8)
            A1 = ((o1[:, None] >> np.arange(33)) & 1).astype(np.uint8)
            u0_bit = (um & 1).astype(np.uint8)
            for i, x in enumerate(miss):
                cache[x] = (int(tolm[i]), int(e0[i]), int(e1[i]), A0[i], A1[i], Am[i], int(u0_bit[i]))
        xs = np.array(x_list, dtype=np.int64)
        tols = np.array([cache[x][0] for x in x_list], dtype=np.float64)
        e0s  = np.array([cache[x][1] for x in x_list], dtype=np.float64)
        e1s  = np.array([cache[x][2] for x in x_list], dtype=np.float64)
        A0s  = np.vstack([cache[x][3] for x in x_list]).astype(np.float64)
        A1s  = np.vstack([cache[x][4] for x in x_list]).astype(np.float64)
        Atap = np.vstack([cache[x][5] for x in x_list]).astype(np.uint8)
        u0b  = np.array([cache[x][6] for x in x_list], dtype=np.uint8)
        return xs, tols, e0s, e1s, A0s, A1s, Atap, u0b

    xs, tols, e0s, e1s, A0s, A1s, Atap, u0b = build_ws_arrays(sorted(ws_set))
    best_3m_margin = mn_3m
    best_3m = (tap_cur.copy(), d_cur.copy(), b_cur, mn_3m, wx_3m)

    # Also test: what if we ONLY allow taps that are in `Atap` AND track active parity p = u0b ^ ((Atap @ tap) & 1)!
    for outer in range(6):
        print(f"\n=== OUTER EPOCH {outer} (ws={len(xs)}, best_3m={best_3m_margin}) ===", flush=True)
        # Run 12 fast in-memory hill-climbing rounds!
        cur_tap = best_3m[0].copy(); cur_d = best_3m[1].copy(); cur_b = best_3m[2]
        # Evaluate current ws margin
        def eval_ws(tv, dv, bv):
            p = u0b ^ ((Atap @ tv) & 1)
            s0 = tols - np.abs(e0s + A0s @ dv + bv)
            s1 = tols - np.abs(e1s + A1s @ dv + bv)
            sa = np.where(p == 1, s1, s0)
            so = np.where(p == 1, s0, s1)
            return sa, so, p

        sa, so, p = eval_ws(cur_tap, cur_d, cur_b)
        cur_m = float(sa.min())
        best_ws_m = cur_m
        best_ws_state = (cur_tap.copy(), cur_d.copy(), cur_b)

        for step in range(18):
            # Active witness points: sa <= cur_m + 300_000 (or bottom 25 points with so > sa!)
            can_flip = np.flatnonzero((sa < cur_m + 4_000_000) & (so > sa + 1_000_000))
            can_flip = can_flip[np.argsort(sa[can_flip])]
            if len(can_flip) == 0:
                print(f"  [step {step}] No flippable tight witnesses! cur_m={cur_m:.0f}", flush=True)
                break
            # Tight witness core (must flip to break current minimax face!):
            core_flip = can_flip[sa[can_flip] <= cur_m + 1_000_000]
            if len(core_flip) == 0: core_flip = can_flip[:6]

            # Protect points: all points with so < cur_m + 8M that we DON'T want to flip!
            core_set = set(core_flip.tolist())
            prot = np.array([i for i in np.flatnonzero(so < cur_m + 12_000_000) if i not in core_set], dtype=np.int64)
            prot = prot[np.argsort(so[prot])]

            # Try several (n_flip_want, max_pivs) + 1500 nullspace samples each!!
            cand_best = (-1e18, None)
            # Restrict fast evaluation to tight subset (min(sa, so) < cur_m + 20M) for blazing speed!
            t_sub = np.flatnonzero(np.minimum(sa, so) < cur_m + 25_000_000)
            At_sub = Atap[t_sub]; sa_sub = sa[t_sub]; so_sub = so[t_sub]

            for nf_try in sorted({min(len(core_flip), k) for k in (len(core_flip), 8, 16, 24)}):
                if nf_try == 0: continue
                flip_use = can_flip[:nf_try]
                fset = set(flip_use.tolist())
                pr_use = np.array([i for i in prot if i not in fset], dtype=np.int64)
                # Priority: FIRST protect all so <= 0 (never fail!), THEN flip flip_use, THEN protect worst remaining so!
                p_neg = pr_use[so[pr_use] <= 0]
                p_pos = pr_use[so[pr_use] > 0]
                order = np.concatenate([p_neg, flip_use, p_pos])
                want = np.concatenate([
                    np.zeros(len(p_neg), dtype=np.uint8),
                    np.ones(len(flip_use), dtype=np.uint8),
                    np.zeros(len(p_pos), dtype=np.uint8),
                ])
                for mpiv in (148, 155, 160):
                    part, nulls, sat, sk = solve_gf2_with_nullspace(Atap[order], want, n_taps, max_pivs=mpiv)
                    # Evaluate particular solution + 600 random nullspace combos on t_sub!
                    k_n = nulls.shape[0]
                    # Compute At_sub @ part (len T) and At_sub @ nulls.T (T x k_n)
                    base_fl = (At_sub @ part) & 1
                    # Test base_fl first
                    s_base = np.where(base_fl == 1, so_sub, sa_sub)
                    mb = float(s_base.min())
                    if mb > cand_best[0]:
                        cand_best = (mb, cur_tap ^ part)
                    if k_n > 0:
                        AN = (At_sub @ nulls.T) & 1  # T x k_n
                        # Sample 500 random binary combinations of up to min(k_n, 24) null vectors (actually all k_n!)
                        R = 500
                        C_rand = rng.integers(0, 2, size=(k_n, R), dtype=np.uint8)
                        fl_mat = (base_fl[:, None] ^ ((AN @ C_rand) & 1))  # T x R
                        s_mat = np.where(fl_mat == 1, so_sub[:, None], sa_sub[:, None])
                        mins = s_mat.min(axis=0)
                        bi = int(np.argmax(mins))
                        if float(mins[bi]) > cand_best[0]:
                            delta = (part ^ ((C_rand[:, bi] @ nulls) & 1)).astype(np.uint8)
                            cand_best = (float(mins[bi]), cur_tap ^ delta)

            if cand_best[1] is None or cand_best[0] <= 1_000_000:
                print(f"  [step {step}] Stalled (cand_min={cand_best[0]:.0f})", flush=True)
                break

            # Run fast LP on cand_best[1]!
            tv_new = cand_best[1]
            p_new = u0b ^ ((Atap @ tv_new) & 1)
            A_act = np.where(p_new[:, None] == 1, A1s, A0s)
            e_act = np.where(p_new == 1, e1s, e0s)
            lp_res = solve_lp_fast(A_act, e_act, tols)
            if lp_res is None: break
            d_n, b_n, m_n = lp_res
            sa_n, so_n, _ = eval_ws(tv_new, d_n, b_n)
            m_real = float(sa_n.min())
            print(f"  [step {step:2d}] pre_lp_min={cand_best[0]:10.0f} -> post_lp_ws_margin={m_real:10.0f} (core_flip={len(core_flip)})", flush=True)
            if m_real > cur_m + 50_000:
                cur_tap, cur_d, cur_b, sa, so, cur_m = tv_new, d_n, b_n, sa_n, so_n, m_real
                if cur_m > best_ws_m:
                    best_ws_m = cur_m
                    best_ws_state = (cur_tap.copy(), cur_d.copy(), cur_b)
            else:
                # Even if single step didn't improve cur_m, accept if within 2M to escape local minimum?
                # No — stop inner loop and verify best_ws_state on ALL 3.13M!
                break

        # Verify best_ws_state on ALL 3,133,452 inputs!!
        tv_b, dv_b, bv_b = best_ws_state
        f3, m3, wx3, new_tx = scan_3m(tv_b, keys, dv_b, bv_b, collect_thresh=max(90_000_000, int(best_ws_m + 30_000_000)))
        eps = math.pi * max(1, m3) / (2**64) / 33
        ph = 33 * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0
        dph = ph - 238.634442596504
        print(f"  *** [EPOCH {outer} 3.13M VERIFY] fails={f3}, 3.13M_margin={m3} (x={wx3}, ws_m={best_ws_m:.0f}), dph={dph:+.4f} T ({dph*36:+.2f} pts) [{time.time()-t0:.1f}s] ***", flush=True)
        if f3 == 0 and m3 > best_3m_margin:
            best_3m_margin = m3
            best_3m = (tv_b.copy(), dv_b.copy(), bv_b, m3, wx3)
            Path(__file__).with_name("best_phase_boost_taps.json").write_text(
                json.dumps({"margin": int(m3), "worst_x": int(wx3), "phase": ph, "dph": dph,
                            "score_delta": dph * 36.0,
                            "taps": vec_to_taps_dict(tv_b, keys),
                            "delta": [int(x) for x in dv_b], "bias": int(bv_b)}, indent=2)
            )
            print(f"  *** SAVED NEW 3.13M RECORD: margin={m3}, dph={dph:+.4f} T ({dph*36:+.2f} pts)!! ***", flush=True)
        # Add newly discovered tight/violating 3.13M points to working set!
        old_n = len(ws_set)
        ws_set.update(new_tx.tolist())
        if len(ws_set) > old_n:
            xs, tols, e0s, e1s, A0s, A1s, Atap, u0b = build_ws_arrays(sorted(ws_set))
            print(f"  Added {len(ws_set) - old_n} new 3.13M points -> ws={len(xs)}", flush=True)
        elif f3 == 0 and m3 >= best_ws_m - 100:
            # Converged! Try one more epoch with higher collect_thresh or stop if no progress
            if outer >= 2 and m3 <= best_3m_margin:
                break

    print(f"\n=== DONE!! Best 3.13M margin = {best_3m_margin} (skip baseline = 38,669,880) ===", flush=True)

if __name__ == "__main__":
    main()
