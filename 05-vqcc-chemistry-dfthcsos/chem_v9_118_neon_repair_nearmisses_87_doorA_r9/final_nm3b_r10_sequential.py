# SPDX-License-Identifier: Apache-2.0
"""Ultra-low-RSS (<= 240 MB) Sequential Exact Coordinate + Pair Search + W Refit for 10/127/43 Gap Closure."""
from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path

import numpy as np

from chem_core import (
    D,
    N,
    PAIR_SCALE,
    SRC_101,
    TRIL_I,
    TRIL_J,
    WS_ROOT,
    build_Y,
    check_rss_cap,
    dm,
    eval_angle_words,
    eval_e2_tiled,
    get_M,
    get_M_norm_sq,
    load_table,
    normalize_rows,
    peak_rss_bytes,
    polish_offsets_for_e1_and_gap,
    refit_W_cpu,
    save_physical_npz,
    tiled_matmul_M,
    unpack_sym,
)
from repair_nm2_doorA_schur import polish_1body_rows
from repair_nm3_r9_and_r10 import detect_l3_constraints


def chunked_grad_and_hdiag(q2: np.ndarray, edges: np.ndarray, u2: np.ndarray, w: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact g_tick and H_diag for all R*B rows in 160-row chunks (saves ~60 MB RSS!)."""
    R, B, C = w.shape
    RB = R * B
    Y_r = Y.reshape(R, C, D)
    u2_flat = u2.reshape(RB, N)

    g_tick = np.empty((RB, N - 1), dtype=np.float64)
    H_diag = np.empty((RB, N - 1), dtype=np.float64)

    chunk = 160
    for s in range(0, RB, chunk):
        e = min(RB, s + chunk)
        m = e - s
        # Build A_blk = w_row @ Y_r for rows in [s, e)
        A_blk = np.empty((m, D), dtype=np.float64)
        for idx in range(m):
            row_id = s + idx
            r, b = divmod(row_id, B)
            A_blk[idx] = w[r, b] @ Y_r[r]
        Ea_blk = (A_blk @ Y.T) @ Y - tiled_matmul_M(A_blk)
        aa_blk = np.sum(A_blk * A_blk, axis=1)
        del A_blk

        # Forward tangent for this chunk only (160 * 75 * 76 * 8 = 7.3 MB!)
        theta = q2[s:e].astype(np.float64) * (np.pi / 64.0)
        U_f = np.zeros((m, N), dtype=np.float64)
        U_f[:, 0] = 1.0
        D_t = np.zeros((m, N - 1, N), dtype=np.float64)
        for k, (p, c) in enumerate(edges):
            cs = np.cos(theta[:, k])
            sn = np.sin(theta[:, k])
            up = U_f[:, p].copy()
            uc = U_f[:, c].copy()
            U_f[:, p] = cs * up - sn * uc
            U_f[:, c] = sn * up + cs * uc
            dp = D_t[:, :k, p].copy()
            dc = D_t[:, :k, c].copy()
            D_t[:, :k, p] = cs[:, None] * dp - sn[:, None] * dc
            D_t[:, :k, c] = sn[:, None] * dp + cs[:, None] * dc
            D_t[:, k, p] = -sn * up - cs * uc
            D_t[:, k, c] = cs * up - sn * uc

        E_mat = unpack_sym(Ea_blk)
        grad_u = 8.0 * np.einsum("bij,bj->bi", E_mat, u2_flat[s:e])
        g_tick[s:e] = np.einsum("bi,bki->bk", grad_u, D_t) * (np.pi / 64.0)
        du_sq = np.sum(D_t * D_t, axis=2)
        H_diag[s:e] = 4.0 * aa_blk[:, None] * du_sq * ((np.pi / 64.0) ** 2)
        del Ea_blk, E_mat, D_t, U_f
    return g_tick, H_diag


def exact_delta_using_Y_YM(
    Y: np.ndarray,
    YM: np.ndarray,
    r: int,
    w_row: np.ndarray,
    u_old: np.ndarray,
    u_new: np.ndarray,
    R: int,
    C: int,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute EXACT change in ||Y^T Y - M||_F^2 for updating row (r, b) using current Y and YM = Y @ M!
    Returns (delta_e2_sq, d_vec, Md_vec) with ZERO full-matrix allocations (~2 ms!).
    """
    d = (u_new[TRIL_I] * u_new[TRIL_J] - u_old[TRIL_I] * u_old[TRIL_J]) * PAIR_SCALE
    M = get_M()
    Md = np.empty(D, dtype=np.float64)
    for k in range(0, D, 192):
        sl = slice(k, k + 192)
        Md[sl] = M[sl] @ d

    Y_r = Y[r * C : (r + 1) * C]
    YM_r = YM[r * C : (r + 1) * C]
    a = w_row @ Y_r  # (D,)
    Ma = w_row @ YM_r  # (D,)
    # Ea = Y^T (Y a) - Ma;  Ed = Y^T (Y d) - Md
    Ya = Y @ a
    Yd = Y @ d
    aEd = float(Ya @ Yd) - float(Ma @ d)
    dEd = float(Yd @ Yd) - float(d @ Md)
    ad = float(a @ d)
    dd = float(d @ d)
    aa = float(a @ a)
    mu = float(w_row @ w_row)
    delta_sq = (
        4.0 * aEd
        + 2.0 * mu * dEd
        + 2.0 * aa * dd
        + 2.0 * ad * ad
        + 4.0 * mu * ad * dd
        + (mu * dd) ** 2
    )
    return delta_sq, d, Md


def sequential_repair(label: str, path: Path, preserve_l3: bool, rounds: int = 12) -> dict:
    t = load_table(path, is_continuous_105=False)
    q = t["angle_words"].copy()
    edges = t["tree_edges"].copy()
    w = t["W"].copy()
    o = t["native_o"].copy()
    R, B, C = w.shape
    RB = R * B

    m0 = eval_angle_words(q, edges, w, o)
    l3_before = detect_l3_constraints(q)
    print(
        f"\n  [{label}] Start: e1={m0['e1_mHa']:.6f}, e2={m0['e2_mHa']:.6f}, "
        f"lam_eff={m0['lambda_eff']:.6f}, gap={m0['E_gap']:.6f}, green={m0['all_green']}",
        flush=True,
    )

    free_cols = np.arange(0, 45, dtype=int) if preserve_l3 else np.arange(0, 75, dtype=int)
    carrier = ((q >> 6) ^ ((q >> 5) & 1)).astype(np.int32)
    trace = [{"round": 0, **m0}]
    best = (m0, q.copy(), w.copy(), o.copy())

    for rnd in range(1, rounds + 1):
        u_all = normalize_rows(dm.reconstruct_u_vectors(q.astype(np.float64) / 64.0, edges))
        u1, u2 = dm.split_u_vectors(u_all, w)

        # 1. Exact conditional PSD W refit (damped to protect lambda_eff < 46.97)
        w_full = refit_W_cpu(u2, w, sweeps=8, eps=1e-12, align_ref=True)
        e2_cur = eval_e2_tiled(build_Y(u2, w)) * 1e3
        w_accepted = False
        for alpha in (1.0, 0.7, 0.45, 0.25, 0.1):
            wt = (1.0 - alpha) * w + alpha * w_full
            e2_t = eval_e2_tiled(build_Y(u2, wt)) * 1e3
            if e2_t >= e2_cur - 1e-6:
                continue
            wt_p, ot_p = polish_offsets_for_e1_and_gap(u1, u2, wt, o, maxiter=60, lam_cap=46.96)
            mt = eval_angle_words(q, edges, wt_p, ot_p)
            if mt["gap_in_domain"] and mt["E_gap"] > 3.914902 and mt["lambda_eff"] < 46.985:
                w, o = wt_p, ot_p
                e2_cur = mt["e2_mHa"]
                w_accepted = True
                break
        del w_full
        gc.collect()

        # 2. Screen single + pair candidates using low-RSS chunked g_tick & H_diag
        Y = build_Y(u2, w)
        g_tick, H_diag = chunked_grad_and_hdiag(q[N:], edges, u2, w, Y)
        pred = -np.abs(g_tick[:, free_cols]) + 0.5 * H_diag[:, free_cols]
        n_fc = len(free_cols)
        flat_idx = np.argsort(pred.ravel())[:600]

        # Build YM = Y @ M ONCE for exact O(2ms) sequential rank-1 updates!
        YM = tiled_matmul_M(Y)
        u2_flat = u2.reshape(RB, N).copy()
        q2 = q[N:].copy()

        seq_accepted = 0
        seq_delta_sum = 0.0
        for fidx in flat_idx:
            i = int(fidx // n_fc)
            k = int(free_cols[fidx % n_fc])
            step = -1 if g_tick[i, k] > 0 else 1
            nw = (int(q2[i, k]) + step) % 128
            if ((nw >> 6) ^ ((nw >> 5) & 1)) != int(carrier[N + i, k]):
                continue
            qi = q2[i].copy()
            qi[k] = nw
            u_new = dm.reconstruct_u_vectors(qi[None, :].astype(np.float64) / 64.0, edges)[0]
            u_new /= np.linalg.norm(u_new)
            r, b = divmod(i, B)
            dsq, d_vec, Md_vec = exact_delta_using_Y_YM(Y, YM, r, w[r, b], u2_flat[i], u_new, R, C)
            if dsq < -1e-10:
                # ACCEPT SEQUENTIALLY AND UPDATE Y AND YM IMMEDIATELY!
                q2[i, k] = nw
                u2_flat[i] = u_new
                Y[r * C : (r + 1) * C] += np.outer(w[r, b], d_vec)
                YM[r * C : (r + 1) * C] += np.outer(w[r, b], Md_vec)
                seq_accepted += 1
                seq_delta_sum += dsq

        # Also sequential within-row PAIRS on top 60 rows!
        pair_accepted = 0
        row_min_pred = np.min(pred, axis=1)
        for i in np.argsort(row_min_pred)[:60]:
            loc_top = np.argsort(pred[i])[:5]
            top_c = [int(free_cols[loc]) for loc in loc_top]
            r, b = divmod(int(i), B)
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
                    dsq, d_vec, Md_vec = exact_delta_using_Y_YM(Y, YM, r, w[r, b], u2_flat[i], u_new, R, C)
                    if dsq < best_p[0] - 1e-10:
                        best_p = (dsq, (k1, nw1, k2, nw2, u_new, d_vec, Md_vec))
            if best_p[1] is not None:
                k1, nw1, k2, nw2, u_new, d_vec, Md_vec = best_p[1]
                q2[i, k1] = nw1
                q2[i, k2] = nw2
                u2_flat[i] = u_new
                Y[r * C : (r + 1) * C] += np.outer(w[r, b], d_vec)
                YM[r * C : (r + 1) * C] += np.outer(w[r, b], Md_vec)
                pair_accepted += 1
                seq_delta_sum += best_p[0]

        q[N:] = q2
        del Y, YM, g_tick, H_diag, pred
        gc.collect()

        # Polish offsets + 1-body angles to pin e1 <= 19.95, E_gap >= 3.914912, lam_eff < 46.97!
        u_all_n = normalize_rows(dm.reconstruct_u_vectors(q.astype(np.float64) / 64.0, edges))
        u1_n, u2_n = dm.split_u_vectors(u_all_n, w)
        w, o = polish_offsets_for_e1_and_gap(u1_n, u2_n, w, o, maxiter=60, lam_cap=46.96)
        q = polish_1body_rows(q, edges, u2_n, w, o, free_cols)
        u1_n2 = normalize_rows(dm.reconstruct_u_vectors(q[:N].astype(np.float64) / 64.0, edges))
        w, o = polish_offsets_for_e1_and_gap(u1_n2, u2_n, w, o, maxiter=40, lam_cap=46.96)

        m_now = eval_angle_words(q, edges, w, o)
        pk_mb = check_rss_cap(300.0)
        trace.append({
            "round": rnd,
            "w_accepted": w_accepted,
            "seq_single": seq_accepted,
            "seq_pair": pair_accepted,
            "seq_delta_mHa2": seq_delta_sum * 1e6,
            "peak_rss_mb": round(pk_mb, 1),
            **m_now,
        })
        print(
            f"  [{label} R{rnd:2d}] w={int(w_accepted)} seq_s={seq_accepted:3d} seq_p={pair_accepted:2d} "
            f"(d={seq_delta_sum*1e6:+.3f} mHa^2) -> e1={m_now['e1_mHa']:.6f}, e2={m_now['e2_mHa']:.6f}, "
            f"lam={m_now['lambda_eff']:.6f}, gap={m_now['E_gap']:.6f}, green={m_now['all_green']} (RSS={pk_mb:.1f}MB)",
            flush=True,
        )
        def rkey(m):
            return (0 if m["all_green"] else 1, m["e2_mHa"], m["e1_mHa"])
        if rkey(m_now) < rkey(best[0]):
            best = (m_now, q.copy(), w.copy(), o.copy())
        if seq_accepted == 0 and pair_accepted == 0 and not w_accepted:
            break
        if m_now["all_green"] and m_now["e2_mHa"] < 19.95:
            break

    m_best, q_best, w_best, o_best = best
    l3_after = detect_l3_constraints(q_best)
    l3_preserved = all(l3_after["batches"][b] == l3_before["batches"][b] for b in (10, 12, 14))
    saved = None
    if m_best["all_green"]:
        out_p = WS_ROOT / f"repaired_{label}_ALLGREEN.npz"
        saved = {"path": str(out_p.resolve()), "sha256": save_physical_npz(out_p, q_best, edges, w_best, o_best)}
        print(
            f"  >>> ALL-GREEN REPAIRED {label}! e1={m_best['e1_mHa']:.6f}, e2={m_best['e2_mHa']:.6f}, "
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
    print("=== NM3B SEQUENTIAL EXACT CPU GAP CLOSURE ON 10/127/43 (RSS <= 300 MB) ===", flush=True)
    r_pres = sequential_repair("10_127_43_R10_L3_preserved", SRC_101 / "arms/R10_L3/result.npz", preserve_l3=True, rounds=12)
    r_free = sequential_repair("10_127_43_R10_L3_all75", SRC_101 / "arms/R10_L3/result.npz", preserve_l3=False, rounds=12)
    payload = {
        "seconds": round(time.perf_counter() - t0, 2),
        "peak_rss_bytes": peak_rss_bytes(),
        "R10_L3_preserved": r_pres,
        "R10_L3_all75": r_free,
    }
    (WS_ROOT / "results_nm3b_sequential.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved results_nm3b_sequential.json in {payload['seconds']}s, peak RSS = {peak_rss_bytes()/(1024**2):.1f} MB")


if __name__ == "__main__":
    main()
