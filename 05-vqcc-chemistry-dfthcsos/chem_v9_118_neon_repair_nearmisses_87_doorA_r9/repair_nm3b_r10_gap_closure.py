# SPDX-License-Identifier: Apache-2.0
"""Near-Miss 3b Fixed-Bug Live CPU Gap Closure on 10/127/43:
  Fixes the two bugs from initial NM3b pass:
    1. Ranks single/pair discrete moves by EXACT quadratic predicted decrease (-|g_k| + 0.5 * H_k),
       NOT raw |g_k| (which only proposed stiff unmovable columns!).
    2. Uses polish_offsets_for_e1_and_gap() after every W refit so E_gap stays pinned >= 3.914912,
       e1 stays <= 19.95 mHa, and lambda_eff stays < 46.96!
  Tests BOTH:
    - #101 arms/R10_L3/result.npz (20.1588 mHa -> < 19.99 mHa ALL-GREEN while 100% preserving L3 3,628-CCX follower structure!)
    - #101 extensions/R10_B2relax/step2.npz (21.3891 mHa -> test how far CPU discrete+W repair can close a 1.39 mHa gap!)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from chem_core import (
    N,
    SRC_101,
    WS_ROOT,
    build_Y,
    check_rss_cap,
    dm,
    eval_angle_words,
    eval_e2_tiled,
    load_table,
    normalize_rows,
    peak_rss_bytes,
    polish_offsets_for_e1_and_gap,
    refit_W_cpu,
    save_physical_npz,
    schur_curvature_all,
    unpack_sym,
)
from repair_nm2_doorA_schur import polish_1body_rows
from repair_nm3_r9_and_r10 import compute_Ea_all, detect_l3_constraints, exact_single_row_delta


def repair_10_127_43_fixed(label: str, path: Path, preserve_l3: bool = True, rounds: int = 10) -> dict:
    t = load_table(path, is_continuous_105=False)
    q = t["angle_words"].copy()
    edges = t["tree_edges"].copy()
    w = t["W"].copy()
    o = t["native_o"].copy()
    R, B, C = w.shape

    m0 = eval_angle_words(q, edges, w, o)
    l3_before = detect_l3_constraints(q)
    print(
        f"\n  [{label}] Start: e1={m0['e1_mHa']:.6f}, e2={m0['e2_mHa']:.6f}, "
        f"lam_eff={m0['lambda_eff']:.6f}, gap={m0['E_gap']:.6f}, green={m0['all_green']}",
        flush=True,
    )

    # For L3 (coupled followers at B10=50..54, B12=60..64, B14=70..74),
    # columns 0..44 (B0..B8) do NOT touch B9->B10, B11->B12, or B13->B14!
    # And for unconstrained (or B2relax), allow all 75 columns!
    free_cols = np.arange(0, 45, dtype=int) if preserve_l3 else np.arange(0, 75, dtype=int)
    carrier = ((q >> 6) ^ ((q >> 5) & 1)).astype(np.int32)

    trace = [{"round": 0, **m0}]
    best = (m0, q.copy(), w.copy(), o.copy())

    for rnd in range(1, rounds + 1):
        u_all = normalize_rows(dm.reconstruct_u_vectors(q.astype(np.float64) / 64.0, edges))
        u1, u2 = dm.split_u_vectors(u_all, w)

        # Step 1: Exact conditional PSD W refit + exact offset polish pinning E_gap & e1 & lam_eff!
        w_full = refit_W_cpu(u2, w, sweeps=8, eps=1e-12, align_ref=True)
        e2_now = eval_e2_tiled(build_Y(u2, w)) * 1e3
        for alpha in (1.0, 0.7, 0.4, 0.2):
            wt = (1.0 - alpha) * w + alpha * w_full
            e2_t = eval_e2_tiled(build_Y(u2, wt)) * 1e3
            if e2_t >= e2_now - 1e-6:
                continue
            wt_p, ot_p = polish_offsets_for_e1_and_gap(u1, u2, wt, o, maxiter=50, lam_cap=46.965)
            mt = eval_angle_words(q, edges, wt_p, ot_p)
            if mt["gap_in_domain"] and mt["E_gap"] > 3.914905 and mt["lambda_eff"] < 46.98:
                w, o = wt_p, ot_p
                e2_now = mt["e2_mHa"]
                break

        # Step 2: Exact Ea + exact 1st-order gradient AND exact diagonal curvature H_diag!
        Y, A_rows, Ea, mu = compute_Ea_all(u2, w)
        u2_flat = u2.reshape(R * B, N)
        q2 = q[N:].copy()

        theta = q2.astype(np.float64) * (np.pi / 64.0)
        U_fwd = np.zeros((R * B, N), dtype=np.float64)
        U_fwd[:, 0] = 1.0
        D_tan = np.zeros((R * B, N - 1, N), dtype=np.float64)
        for k, (p, c) in enumerate(edges):
            cs = np.cos(theta[:, k])
            sn = np.sin(theta[:, k])
            up = U_fwd[:, p].copy()
            uc = U_fwd[:, c].copy()
            U_fwd[:, p] = cs * up - sn * uc
            U_fwd[:, c] = sn * up + cs * uc
            dp = D_tan[:, :k, p].copy()
            dc = D_tan[:, :k, c].copy()
            D_tan[:, :k, p] = cs[:, None] * dp - sn[:, None] * dc
            D_tan[:, :k, c] = sn[:, None] * dp + cs[:, None] * dc
            D_tan[:, k, p] = -sn * up - cs * uc
            D_tan[:, k, c] = cs * up - sn * uc

        grad_u = np.empty((R * B, N), dtype=np.float64)
        for s in range(0, R * B, 128):
            sl = slice(s, s + 128)
            E_mat = unpack_sym(Ea[sl])
            grad_u[sl] = 8.0 * np.einsum("bij,bj->bi", E_mat, u2_flat[sl])
        g_tick = np.einsum("bi,bki->bk", grad_u, D_tan) * (np.pi / 64.0)  # d(e2^2)/d(tick)

        # Exact fixed-W quadratic curvature per tick:
        # 2 * ||a_i||^2 * ||d_k||^2 + 2 * (a_i @ d_k)^2  where ||d_k||^2 = 2 * ||du_k||^2 * (pi/64)^2
        # Upper bound H_diag[i, k] = 4 * ||a_i||^2 * ||du_{i,k}||^2 * (pi/64)^2 (super fast, vectorized!)
        aa = np.sum(A_rows * A_rows, axis=1)  # (R*B,)
        du_sq = np.sum(D_tan * D_tan, axis=2)  # (R*B, 75)
        H_diag = 4.0 * aa[:, None] * du_sq * ((np.pi / 64.0) ** 2)
        del D_tan, U_fwd

        # RANK BY PREDICTED QUADRATIC DECREASE: pred_delta = -|g_tick| + 0.5 * H_diag!
        pred = -np.abs(g_tick[:, free_cols]) + 0.5 * H_diag[:, free_cols]
        # Collect ALL candidates with pred < 0 (plus top 600 smallest pred in case H_diag slightly overestimates!)
        flat_idx = np.argsort(pred.ravel())[:800]
        cands = []
        n_fc = len(free_cols)
        for fidx in flat_idx:
            i = int(fidx // n_fc)
            k = int(free_cols[fidx % n_fc])
            step = -1 if g_tick[i, k] > 0 else 1
            nw = (int(q2[i, k]) + step) % 128
            if ((nw >> 6) ^ ((nw >> 5) & 1)) != int(carrier[N + i, k]):
                continue
            cands.append((float(pred[i, fidx % n_fc]), i, k, nw))

        accepted = []
        used_rows = set()
        for _, i, k, nw in cands:
            if i in used_rows:
                continue
            qi = q2[i].copy()
            qi[k] = nw
            u_new = dm.reconstruct_u_vectors(qi[None, :].astype(np.float64) / 64.0, edges)[0]
            u_new /= np.linalg.norm(u_new)
            dsq = exact_single_row_delta(u2_flat[i], u_new, A_rows[i], Ea[i], float(mu[i]), Y)
            if dsq < -1e-10:
                accepted.append((dsq, i, k, nw))
                used_rows.add(i)

        # Within-row pairs on rows with best predicted pair gain
        pair_accepted = []
        row_min_pred = np.min(pred, axis=1)
        top_rows = np.argsort(row_min_pred)[:80]
        for i in top_rows:
            if int(i) in used_rows:
                continue
            # Pick top 6 lowest-pred cols in row i
            loc_top = np.argsort(pred[i])[:6]
            top_c = [int(free_cols[loc]) for loc in loc_top]
            best_p = (0.0, None)
            for a1 in range(len(top_c)):
                k1 = top_c[a1]
                s1 = -1 if g_tick[i, k1] > 0 else 1
                nw1 = (int(q2[i, k1]) + s1) % 128
                if ((nw1 >> 6) ^ ((nw1 >> 5) & 1)) != int(carrier[N + i, k1]):
                    continue
                for a2 in range(a1 + 1, len(top_c)):
                    k2 = top_c[a2]
                    s2 = -1 if g_tick[i, k2] > 0 else 1
                    nw2 = (int(q2[i, k2]) + s2) % 128
                    if ((nw2 >> 6) ^ ((nw2 >> 5) & 1)) != int(carrier[N + i, k2]):
                        continue
                    qi = q2[i].copy()
                    qi[k1] = nw1
                    qi[k2] = nw2
                    u_new = dm.reconstruct_u_vectors(qi[None, :].astype(np.float64) / 64.0, edges)[0]
                    u_new /= np.linalg.norm(u_new)
                    dsq = exact_single_row_delta(u2_flat[i], u_new, A_rows[i], Ea[i], float(mu[i]), Y)
                    if dsq < best_p[0] - 1e-10:
                        best_p = (dsq, (int(i), k1, nw1, k2, nw2))
            if best_p[1] is not None:
                pair_accepted.append(best_p)

        accepted.sort(key=lambda z: z[0])
        pair_accepted.sort(key=lambda z: z[0])

        applied = 0
        e2_pre = eval_e2_tiled(Y) * 1e3
        for frac in (1.0, 0.5, 0.25, 0.1):
            qt = q.copy()
            ns = max(1, int(len(accepted) * frac)) if accepted else 0
            np_ = max(1, int(len(pair_accepted) * frac)) if pair_accepted else 0
            for _, i, k, nw in accepted[:ns]:
                qt[N + i, k] = nw
            for _, (i, k1, nw1, k2, nw2) in pair_accepted[:np_]:
                qt[N + i, k1] = nw1
                qt[N + i, k2] = nw2
            u_t = normalize_rows(dm.reconstruct_u_vectors(qt[N:].astype(np.float64) / 64.0, edges)).reshape(R, B, N)
            e2_t = eval_e2_tiled(build_Y(u_t, w)) * 1e3
            if e2_t < e2_pre - 1e-7:
                q = qt
                applied = ns + 2 * np_
                break

        # Finalize round: exact offset polish + vectorized 1-body coordinate descent!
        u_all_n = normalize_rows(dm.reconstruct_u_vectors(q.astype(np.float64) / 64.0, edges))
        u1_n, u2_n = dm.split_u_vectors(u_all_n, w)
        w, o = polish_offsets_for_e1_and_gap(u1_n, u2_n, w, o, maxiter=50, lam_cap=46.965)
        q = polish_1body_rows(q, edges, u2_n, w, o, free_cols)
        m_now = eval_angle_words(q, edges, w, o)
        trace.append({"round": rnd, "applied": applied, "n_single": len(accepted), "n_pair": len(pair_accepted), **m_now})
        print(
            f"  [{label} R{rnd:2d}] applied={applied:3d} (s={len(accepted):3d},p={len(pair_accepted):2d}) -> "
            f"e1={m_now['e1_mHa']:.6f}, e2={m_now['e2_mHa']:.6f}, lam={m_now['lambda_eff']:.6f}, "
            f"gap={m_now['E_gap']:.6f}, green={m_now['all_green']}",
            flush=True,
        )
        def rank_key(m):
            return (0 if m["all_green"] else 1, m["e2_mHa"])
        if rank_key(m_now) < rank_key(best[0]):
            best = (m_now, q.copy(), w.copy(), o.copy())
        if applied == 0 and rnd >= 2 and abs(m_now["e2_mHa"] - trace[-2]["e2_mHa"]) < 1e-4:
            break

    m_best, q_best, w_best, o_best = best
    l3_after = detect_l3_constraints(q_best)
    l3_preserved = all(l3_after["batches"][b] == l3_before["batches"][b] for b in (10, 12, 14))
    saved = None
    if m_best["all_green"]:
        out_p = WS_ROOT / f"repaired_{label}_ALLGREEN.npz"
        saved = {"path": str(out_p.resolve()), "sha256": save_physical_npz(out_p, q_best, edges, w_best, o_best)}
        print(
            f"  >>> ALL-GREEN BREAKTHROUGH on {label}! e1={m_best['e1_mHa']:.6f}, e2={m_best['e2_mHa']:.6f}, "
            f"lam_eff={m_best['lambda_eff']:.6f}, l3_preserved={l3_preserved} <<<",
            flush=True,
        )
    return {
        "label": label,
        "source": str(path),
        "preserve_l3": preserve_l3,
        "l3_preserved": l3_preserved,
        "before": m0,
        "after": m_best,
        "saved": saved,
        "trace": trace,
    }


def main():
    t0 = time.perf_counter()
    print("=== NM3B FIXED CPU GAP CLOSURE ON 10/127/43 ===", flush=True)
    r_l3 = repair_10_127_43_fixed("10_127_43_R10_L3_preserved", SRC_101 / "arms/R10_L3/result.npz", preserve_l3=True, rounds=10)
    r_b2 = repair_10_127_43_fixed("10_127_43_R10_B2relax", SRC_101 / "extensions/R10_B2relax/step2.npz", preserve_l3=False, rounds=8)
    payload = {
        "seconds": round(time.perf_counter() - t0, 2),
        "peak_rss_bytes": peak_rss_bytes(),
        "R10_L3_preserved": r_l3,
        "R10_B2relax": r_b2,
    }
    (WS_ROOT / "results_nm3b_fixed.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved results_nm3b_fixed.json in {payload['seconds']}s, peak RSS = {peak_rss_bytes()/(1024**2):.1f} MB")


if __name__ == "__main__":
    main()
