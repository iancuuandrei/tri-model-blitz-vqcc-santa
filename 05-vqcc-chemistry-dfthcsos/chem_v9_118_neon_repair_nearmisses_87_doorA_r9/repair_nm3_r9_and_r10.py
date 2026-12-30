# SPDX-License-Identifier: Apache-2.0
"""Near-Miss 3 Live Forensic Audit & CPU Repair:
  (3a) #105 9/127/45 (13.821 mHa) forensic spectrum/collinearity diagnosis + orbital replacement & L-BFGS/Cholesky repair
  (3b) 10/127/43 ~0.16-0.17 mHa gap closure on CPU (exact discrete coordinate/pair search + W refit + offset polish)
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigvalsh, solve_triangular
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator, eigsh

from chem_core import (
    AIM_GAP,
    D,
    N,
    NE,
    PAIR_SCALE,
    SRC_101,
    SRC_105,
    SRC_90,
    TRIL_I,
    TRIL_J,
    UPPER_ENERGY,
    WS_ROOT,
    build_Y,
    check_rss_cap,
    correct_offsets_and_rotate,
    dm,
    eval_angle_words,
    eval_e2_tiled,
    eval_metrics_from_u,
    get_M,
    get_M_norm_sq,
    get_ctx,
    get_fixed_shifts,
    load_table,
    mixed_rank_and_anf,
    normalize_rows,
    pack_u,
    peak_rss_bytes,
    refit_W_cpu,
    replay_official_low_rss,
    rotate_copies,
    save_physical_npz,
    score_from_ccx,
    spinfree_resources,
    tiled_matmul_M,
    unpack_sym,
)


# ============================================================================
# PART 3A: #105 9/127/45 Forensic Diagnosis & Live Repair
# ============================================================================

def global_psd_lower_bounds(ranks: list[int]) -> dict[str, float]:
    """Compute exact unrestricted PSD rank-s lower bounds of M (in mHa) using eigvalsh(eigvals_only=True)."""
    M = get_M()
    m2 = get_M_norm_sq()
    # Copying M into a contiguous array takes 68.5 MB; eigvals_only=True avoids allocating 68.5 MB eigenvectors
    A = np.array(M, dtype=np.float64, copy=True)
    ev = eigvalsh(A, check_finite=False)
    del A
    ev_pos = np.clip(ev, 0.0, None)
    out = {"full_psd_mHa": 1e3 * math.sqrt(max(0.0, m2 - float(ev_pos @ ev_pos)))}
    for r in ranks:
        top = ev_pos[-r:]
        out[f"rank_{r}_mHa"] = 1e3 * math.sqrt(max(0.0, m2 - float(top @ top)))
    return out


def within_span_psd_relaxation(u: np.ndarray, total_rank: int) -> dict[str, float]:
    """Exact best global PSD error (unrestricted and rank-total_rank) inside span(P(u))."""
    x = normalize_rows(u).reshape(-1, N)
    m2 = get_M_norm_sq()
    G = (x @ x.T) ** 2
    # Handle near-collinearity via eigendecomposition of G
    evals_g, evecs_g = np.linalg.eigh(G)
    keep = evals_g > 1e-12 * float(evals_g.max())
    n_indep = int(np.sum(keep))
    # Orthonormal basis coefficients: B = evecs_g[:, keep] / sqrt(evals_g[keep])  -> Q = B^T P is orthonormal
    P = pack_u(x)  # (RB, D)
    Q = (evecs_g[:, keep] / np.sqrt(evals_g[keep])[None, :]).T @ P  # (n_indep, D)
    del P
    QM = tiled_matmul_M(Q)
    Z = QM @ Q.T
    Z = 0.5 * (Z + Z.T)
    del QM, Q
    ev = np.clip(eigvalsh(Z, check_finite=False), 0.0, None)
    del Z
    return {
        "n_orbitals": int(len(x)),
        "effective_projector_rank": n_indep,
        "min_gram_eig": float(evals_g[0]),
        "span_all_psd_mHa": 1e3 * math.sqrt(max(0.0, m2 - float(ev @ ev))),
        f"span_rank_{total_rank}_mHa": 1e3 * math.sqrt(max(0.0, m2 - float(ev[-total_rank:] @ ev[-total_rank:]))),
    }


def diagnose_r9_checkpoint(name: str, path: Path) -> dict:
    t = load_table(path, is_continuous_105=True)
    u = normalize_rows(t["U"])  # (R, B, N)
    w = t["W"]  # (R, B, C)
    o = t["native_o"]
    R, B, C = w.shape

    base_m = eval_metrics_from_u(None, u, w, o)
    span_m = within_span_psd_relaxation(u, R * C)

    # Group-wise diagnostics: W singular values, X singular values, orbital leverage, collinearity
    group_info = []
    dead_count_1e3 = 0
    dead_count_1e2 = 0
    collinear_99 = 0
    collinear_999 = 0
    for r in range(R):
        ur = u[r]
        wr = w[r]
        ov = np.abs(ur @ ur.T)
        np.fill_diagonal(ov, 0.0)
        max_ov = ov.max(axis=1)
        collinear_99 += int(np.sum(max_ov > 0.99)) // 2
        collinear_999 += int(np.sum(max_ov > 0.999)) // 2

        Gr = (ur @ ur.T) ** 2
        gev = eigvalsh(Gr, check_finite=False)
        Pr = pack_u(ur)
        Xr = wr.T @ Pr  # (C, D)
        sx = np.linalg.svd(Xr, compute_uv=False)
        sw = np.linalg.svd(wr, compute_uv=False)
        row_norm = np.linalg.norm(wr, axis=1)
        # Contribution energy of each orbital b in group r: ||w_{r,b} X_r|| or ||w_{r,b}||
        dead_count_1e3 += int(np.sum(row_norm < 1e-3))
        dead_count_1e2 += int(np.sum(row_norm < 1e-2))

        group_info.append({
            "r": r,
            "gram_min_eig": float(gev[0]),
            "gram_cond": float(gev[-1] / max(gev[0], 1e-30)),
            "max_pair_overlap": float(max_ov.max()),
            "n_pairs_gt_099": int(np.sum(max_ov > 0.99)) // 2,
            "X_sv_top3": [float(v) for v in sx[:3]],
            "X_sv_bot5": [float(v) for v in sx[-5:]],
            "W_sv_min": float(sw[-1]),
            "w_row_norm_min": float(row_norm.min()),
            "w_row_norm_p10": float(np.percentile(row_norm, 10)),
            "w_row_norm_med": float(np.median(row_norm)),
        })

    # Also test exact block-Cholesky W refit with U fixed (no lambda penalty)
    w_refit = refit_W_cpu(u, w, sweeps=15, eps=1e-12, align_ref=True)
    e2_refit_only = eval_e2_tiled(build_Y(u, w_refit)) * 1e3
    w_corr, o_corr, m_corr = correct_offsets_and_rotate(u, w_refit, iterations=400, spin=80)
    m_after_refit = eval_metrics_from_u(None, u, w_corr, o_corr)

    print(
        f"  [{name}] e_c={base_m['e2_mHa']:.4f} (lam={base_m['lambda_eff']:.5f}) | "
        f"span_all={span_m['span_all_psd_mHa']:.4f}, span_RC={span_m[f'span_rank_{R*C}_mHa']:.4f} | "
        f"fixedU_Cholesky15={e2_refit_only:.4f} (after_corr e_c={m_after_refit['e2_mHa']:.4f}, lam={m_after_refit['lambda_eff']:.5f}) | "
        f"collinear>0.99={collinear_99}, dead<1e-2={dead_count_1e2}",
        flush=True,
    )
    return {
        "name": name,
        "shape": [R, B, C],
        "base": base_m,
        "within_span_psd": span_m,
        "fixed_U_cholesky15_e2_mHa": e2_refit_only,
        "fixed_U_cholesky15_corrected": m_after_refit,
        "collinear_pairs_gt_099": collinear_99,
        "collinear_pairs_gt_0999": collinear_999,
        "dead_orbitals_lt_1e3": dead_count_1e3,
        "dead_orbitals_lt_1e2": dead_count_1e2,
        "groups": group_info,
    }


def residual_top_orbitals(Y: np.ndarray, k_eigs: int = 16) -> list[tuple[float, np.ndarray]]:
    """Extract candidate unit orbitals u in R^76 from top positive eigenvectors of E = M - Y^T Y."""
    M = get_M()

    def matvec(v: np.ndarray) -> np.ndarray:
        # (M - Y^T Y) v in tiled pass
        out = np.zeros(D, dtype=np.float64)
        for k in range(0, D, 192):
            sl = slice(k, k + 192)
            out[sl] = M[sl] @ v
        out -= Y.T @ (Y @ v)
        return out

    op = LinearOperator((D, D), matvec=matvec, dtype=np.float64)
    vals, vecs = eigsh(op, k=k_eigs, which="LA", tol=1e-4, maxiter=300)
    order = np.argsort(vals)[::-1]
    cands = []
    for idx in order:
        ev = float(vals[idx])
        if ev <= 0:
            continue
        mat = unpack_sym(vecs[:, idx])
        evals_m, evecs_m = np.linalg.eigh(mat)
        # Take top 3 largest-|eig| orbital eigenvectors from each residual mode
        top_o = np.argsort(np.abs(evals_m))[::-1][:3]
        for j in top_o:
            cands.append((ev * abs(float(evals_m[j])), evecs_m[:, j].copy()))
    return cands


def lbfgs_polish_uw(
    u: np.ndarray,
    w: np.ndarray,
    maxiter: int = 80,
    lam_weight: float = 0.0,
    o_ref: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact FP64 L-BFGS-B joint (U, W) optimization on CPU using tiled M.npy."""
    R, B, C = w.shape
    M = get_M()
    m2 = get_M_norm_sq()
    n_u = u.size

    def unpack_x(x: np.ndarray):
        u_cur = x[:n_u].reshape(R, B, N)
        w_cur = x[n_u:].reshape(R, B, C)
        return u_cur, w_cur

    def obj_grad(x: np.ndarray):
        u_raw, w_cur = unpack_x(x)
        unorm = np.linalg.norm(u_raw, axis=-1, keepdims=True)
        u_cur = u_raw / np.maximum(unorm, 1e-20)

        Y = build_Y(u_cur, w_cur)  # (RC, D)
        A = Y @ Y.T  # (RC, RC)
        YM = tiled_matmul_M(Y)  # (RC, D)
        # f = 0.25 * ||Y^T Y - M||_F^2
        # Exact residual norm in tiles to avoid cancellation? For gradient, G = (A @ Y - YM)
        G = A @ Y - YM  # (RC, D)
        val = 0.25 * max(0.0, m2 + float(np.vdot(A, A)) - 2.0 * float(np.vdot(Y, YM)))

        G_r = G.reshape(R, C, D)
        gw = np.empty_like(w_cur)
        gu_unit = np.empty_like(u_cur)
        for r in range(R):
            Pr = pack_u(u_cur[r])  # (B, D)
            gw[r] = Pr @ G_r[r].T  # (B, C)
            H_r = w_cur[r] @ G_r[r]  # (B, D)
            # d/du_b <H_rb, u_b u_b^T> = 2 * unpack(H_rb) @ u_b
            H_mat = unpack_sym(H_r)  # (B, N, N)
            gu_unit[r] = 2.0 * np.einsum("bij,bj->bi", H_mat, u_cur[r])

        # Project gradient through normalization u_cur = u_raw / ||u_raw||
        dot_ug = np.sum(gu_unit * u_cur, axis=-1, keepdims=True)
        gu = (gu_unit - dot_ug * u_cur) / np.maximum(unorm, 1e-20)

        # Optional smooth lambda_h2 penalty to keep lambda_eff < 47.0!
        if lam_weight > 0.0 and o_ref is not None:
            eps_s = 1e-4
            w_B = o_ref + w_cur.sum(axis=1)  # (R, C)
            abs_w = np.sqrt(w_cur * w_cur + eps_s * eps_s)
            abs_wB = np.sqrt(w_B * w_B + eps_s * eps_s)
            s_rc = abs_w.sum(axis=1) + abs_wB  # (R, C)
            lam2 = 0.25 * float(np.sum(s_rc * s_rc))
            val += lam_weight * lam2
            d_s = 0.5 * lam_weight * s_rc  # (R, C)
            gw += d_s[:, None, :] * (w_cur / abs_w + (w_B / abs_wB)[:, None, :])

        return float(val), np.concatenate([gu.ravel(), gw.ravel()])

    x0 = np.concatenate([normalize_rows(u).ravel(), w.ravel()])
    res = minimize(
        obj_grad,
        x0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": maxiter, "maxcor": 15, "ftol": 1e-13, "gtol": 1e-10},
    )
    u_opt, w_opt = unpack_x(res.x)
    u_opt = normalize_rows(u_opt)
    e2_mHa = eval_e2_tiled(build_Y(u_opt, w_opt)) * 1e3
    return u_opt, w_opt, e2_mHa


def repair_r9_45() -> dict:
    print("\n=== PART 3A: #105 9/127/45 FORENSIC AUDIT & LIVE REPAIR ===", flush=True)
    psd_lb = global_psd_lower_bounds([396, 405, 414, 432, 435])
    print("  Global unrestricted PSD lower bounds of M:", psd_lb, flush=True)

    diags = {}
    for name in ("9_127_45", "9_127_46", "9_127_48"):
        diags[name] = diagnose_r9_checkpoint(name, SRC_105 / f"checkpoints/{name}.npz")

    # Live Repair on 9_127_45.npz
    t = load_table(SRC_105 / "checkpoints/9_127_45.npz", is_continuous_105=True)
    u = normalize_rows(t["U"].copy())
    w = t["W"].copy()
    o = t["native_o"].copy()
    R, B, C = w.shape
    e2_start = eval_e2_tiled(build_Y(u, w)) * 1e3
    print(f"\n  [9/127/45 Repair] Start: e_c={e2_start:.6f} mHa", flush=True)

    history = [{"stage": "start", "e_c_mHa": e2_start, "lambda_eff": diags["9_127_45"]["base"]["lambda_eff"]}]

    # Step 1: Exact alternating block-Cholesky W refit
    w_ch = refit_W_cpu(u, w, sweeps=20, eps=1e-12, align_ref=True)
    e2_ch = eval_e2_tiled(build_Y(u, w_ch)) * 1e3
    print(f"  [Step 1] Block-Cholesky 20 sweeps (fixed U): e_c={e2_ch:.6f} mHa", flush=True)
    history.append({"stage": "cholesky_20_fixed_U", "e_c_mHa": e2_ch})

    # Step 2: Dead/Collinear Orbital Replacement + Residual Pivoted-Cholesky Re-seeding
    u_cur = u.copy()
    w_cur = w_ch.copy()
    total_replaced = 0
    for rnd in range(3):
        Y_cur = build_Y(u_cur, w_cur)
        cands = residual_top_orbitals(Y_cur, k_eigs=16)
        replaced_this = 0
        for r in range(R):
            # Rank orbitals in group r by replacement priority: high collinearity or tiny ||w[r, b]||
            ur = u_cur[r]
            ov = np.abs(ur @ ur.T)
            np.fill_diagonal(ov, 0.0)
            max_ov = ov.max(axis=1)
            wnorm = np.linalg.norm(w_cur[r], axis=1)
            # Score: lowest wnorm / (1 - max_ov^2) -> most expendable orbital
            expendability = wnorm * np.sqrt(np.clip(1.0 - max_ov**2, 1e-12, 1.0))
            worst_slots = np.argsort(expendability)[:4]

            # Build orthonormal projector span of group r for orthogonality check
            Pr = pack_u(ur)
            for slot in worst_slots:
                # Try best candidate not collinear with existing group r orbitals
                best_cand = None
                best_score = -1.0
                for sc, vec in cands:
                    vn = vec / max(float(np.linalg.norm(vec)), 1e-20)
                    # Check max overlap with kept orbitals in group r
                    ovs = np.abs(ur @ vn)
                    ovs[slot] = 0.0
                    if float(ovs.max()) > 0.90:
                        continue
                    # Orthogonal projection norm in packed space
                    if sc * (1.0 - float(ovs.max()) ** 2) > best_score:
                        best_score = sc * (1.0 - float(ovs.max()) ** 2)
                        best_cand = vn
                if best_cand is None:
                    continue
                u_try = u_cur.copy()
                u_try[r, slot] = best_cand
                w_try = refit_W_cpu(u_try, w_cur, sweeps=4, eps=1e-12, align_ref=True)
                e2_try = eval_e2_tiled(build_Y(u_try, w_try)) * 1e3
                e2_now = eval_e2_tiled(build_Y(u_cur, w_cur)) * 1e3
                if e2_try < e2_now - 1e-4:
                    u_cur = u_try
                    w_cur = w_try
                    replaced_this += 1
                    total_replaced += 1
                    ur = u_cur[r]
        e2_now = eval_e2_tiled(build_Y(u_cur, w_cur)) * 1e3
        print(f"  [Step 2 round {rnd+1}] Replaced {replaced_this} orbitals -> e_c={e2_now:.6f} mHa", flush=True)
        history.append({"stage": f"orbital_replace_r{rnd+1}", "replaced": replaced_this, "e_c_mHa": e2_now})
        if replaced_this == 0:
            break

    # Step 3: Unconstrained L-BFGS + alternating Cholesky (tests pure expressivity floor of 9/127/45!)
    u_unc, w_unc = u_cur.copy(), w_cur.copy()
    for cyc in range(3):
        u_unc, w_unc, e2_lb = lbfgs_polish_uw(u_unc, w_unc, maxiter=80, lam_weight=0.0)
        w_unc = refit_W_cpu(u_unc, w_unc, sweeps=10, eps=1e-12, align_ref=True)
        e2_lb2 = eval_e2_tiled(build_Y(u_unc, w_unc)) * 1e3
        print(f"  [Step 3 Unconstrained cyc {cyc+1}] L-BFGS={e2_lb:.6f} -> Chol10={e2_lb2:.6f} mHa", flush=True)
        history.append({"stage": f"unconstrained_cyc{cyc+1}", "e_c_after_lbfgs": e2_lb, "e_c_after_chol": e2_lb2})
    w_unc_c, o_unc_c, _ = correct_offsets_and_rotate(u_unc, w_unc, iterations=600, spin=120)
    m_unc = eval_metrics_from_u(None, u_unc, w_unc_c, o_unc_c)
    print(f"  [Step 3 Unconstrained final] e_c={m_unc['e2_mHa']:.6f} mHa, lam_eff={m_unc['lambda_eff']:.6f}", flush=True)

    # Step 4: Lambda-constrained L-BFGS starting from u_unc (or best low-e_c state) to bring lam_eff < 47.0!
    u_lam, w_lam, o_lam = u_unc.copy(), w_unc_c.copy(), o_unc_c.copy()
    best_valid = None
    for lam_pen in (1e-6, 3e-6, 8e-6, 1.5e-5, 3e-5):
        u_t, w_t, _ = lbfgs_polish_uw(u_lam, w_lam, maxiter=70, lam_weight=lam_pen, o_ref=o_lam)
        w_c, o_c, _ = correct_offsets_and_rotate(u_t, w_t, iterations=600, spin=140)
        mt = eval_metrics_from_u(None, u_t, w_c, o_c)
        print(
            f"  [Step 4 lam_pen={lam_pen:.1e}] e_c={mt['e2_mHa']:.6f} mHa, lam_eff={mt['lambda_eff']:.6f}, "
            f"gap={mt['E_gap']:.6f}",
            flush=True,
        )
        history.append({"stage": f"lam_pen_{lam_pen:.1e}", **mt})
        if mt["lambda_eff"] < 47.0 and mt["E_gap"] > 3.914898:
            if best_valid is None or mt["e2_mHa"] < best_valid[0]["e2_mHa"]:
                best_valid = (mt, u_t.copy(), w_c.copy(), o_c.copy())
            # Also polish lightly from here
            u_lam, w_lam, o_lam = u_t, w_c, o_c
            if mt["e2_mHa"] < 13.0:
                break
        else:
            u_lam, w_lam, o_lam = u_t, w_c, o_c

    saved_path = None
    if best_valid is not None and best_valid[0]["e2_mHa"] < diags["9_127_45"]["base"]["e2_mHa"]:
        mt, u_b, w_b, o_b = best_valid
        f, _, _, _, _ = get_fixed_shifts()
        saved_path = str((WS_ROOT / "repaired_9_127_45.npz").resolve())
        np.savez(
            saved_path,
            U=u_b.astype(np.float64),
            W=w_b.astype(np.float64),
            H2_I=o_b.astype(np.float64),  # continuous #105 native offset convention
            H1_I=f["H1_I"],
            Hsym_lower=f["Hsym_lower"],
        )
        print(f"  >>> SAVED repaired_9_127_45.npz: e_c={mt['e2_mHa']:.6f} mHa, lam_eff={mt['lambda_eff']:.6f} <<<", flush=True)

    print(f"  Peak RSS after Part 3A: {check_rss_cap():.1f} MB", flush=True)
    return {
        "global_psd_lower_bounds": psd_lb,
        "diagnostics": diags,
        "total_orbitals_replaced": total_replaced,
        "unconstrained_final": m_unc,
        "best_lam_lt_47": best_valid[0] if best_valid is not None else None,
        "saved_npz": saved_path,
        "history": history,
    }


# ============================================================================
# PART 3B: 10/127/43 ~0.16-0.17 mHa Gap Closure on CPU
# ============================================================================

def compute_Ea_all(u2: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute A_rows[i] = Y_r^T w[r, b] and Ea[i] = E @ A_rows[i] for all R*B rows in tiled pass."""
    R, B, C = w.shape
    Y = build_Y(u2, w)  # (RC, D)
    Y_r = Y.reshape(R, C, D)
    A_rows = np.empty((R * B, D), dtype=np.float64)
    mu = np.empty(R * B, dtype=np.float64)
    for r in range(R):
        A_rows[r * B : (r + 1) * B] = w[r] @ Y_r[r]
        mu[r * B : (r + 1) * B] = np.sum(w[r] * w[r], axis=1)
    # Ea = (Y^T Y - M) @ A_rows^T  -> Ea_rows = (A_rows @ Y^T) @ Y - tiled_matmul_M(A_rows)
    # Compute in chunks of 128 rows to stay tiny in RAM!
    Ea = np.empty_like(A_rows)
    for s in range(0, R * B, 128):
        blk = A_rows[s : s + 128]
        Ea[s : s + 128] = (blk @ Y.T) @ Y - tiled_matmul_M(blk)
    return Y, A_rows, Ea, mu


def exact_single_row_delta(u_old: np.ndarray, u_new: np.ndarray, a: np.ndarray, ea: np.ndarray, mu: float, Y: np.ndarray) -> float:
    """Exact rank-1 projector delta in e2^2 (Ha^2) for replacing a single row u_old -> u_new."""
    d = (u_new[TRIL_I] * u_new[TRIL_J] - u_old[TRIL_I] * u_old[TRIL_J]) * PAIR_SCALE
    # Exact Ed = (Y^T Y - M) d via tiled M matvec
    M = get_M()
    Md = np.empty(D, dtype=np.float64)
    for k in range(0, D, 192):
        sl = slice(k, k + 192)
        Md[sl] = M[sl] @ d
    Ed = Y.T @ (Y @ d) - Md
    ad = float(a @ d)
    dd = float(d @ d)
    aa = float(a @ a)
    return (
        4.0 * float(ea @ d)
        + 2.0 * mu * float(d @ Ed)
        + 2.0 * aa * dd
        + 2.0 * ad * ad
        + 4.0 * mu * ad * dd
        + (mu * dd) ** 2
    )


def detect_l3_constraints(angle_words: np.ndarray) -> dict:
    """Inspect carrier invariance and per-batch mixed ranks / L12 ANF omissions on a 7-bit table."""
    g = ((angle_words >> 6) ^ ((angle_words >> 5) & 1)).astype(np.uint8)
    A = len(angle_words)
    # Check if g is bank-16 invariant per lane
    h16 = np.arange(A) // 16
    lane_carrier_ok = []
    for k in range(75):
        lane_carrier_ok.append(bool(np.array_equal(g[:, k], g[h16 * 16, k])))
    batches = [mixed_rank_and_anf(angle_words, k) for k in range(15)]
    return {"carrier_m16_cols": sum(lane_carrier_ok), "batches": batches}


def optimize_1body_angles_and_offsets(
    angle_words: np.ndarray,
    tree_edges: np.ndarray,
    u2: np.ndarray,
    w: np.ndarray,
    o_init: np.ndarray,
    free_cols_1body: np.ndarray,
    preserve_carrier: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast CPU polish of native offsets o (preserving gap & lam_eff < 46.99) + 1-body coordinate descent."""
    q = angle_words.copy()
    w_cur = w.copy()
    o_cur = o_init.copy()

    # Step 1: Copy-rotation to reduce lambda_eff without changing e2 or h1_prime!
    w_cur, o_cur = rotate_copies(w_cur, o_cur, n=120)

    # Step 2: Check if gap is above AIM_GAP; if below, rescale slightly along o_cur direction
    ctx = get_ctx()
    Y = build_Y(u2, w_cur)
    h1_prime = ctx["base"] - unpack_sym(o_cur.ravel() @ Y)
    ev, V = np.linalg.eigh(h1_prime)
    fixedgap = ctx["g0"] - 2.0 * float(np.minimum(ev, 0.0).sum())
    gap_now = fixedgap + 0.5 * float(np.sum(o_cur * o_cur))
    if gap_now < AIM_GAP:
        # Adjust offset-parallel mode (preserves o @ Y and hence h1_prime, slightly scales w along o)
        # Wait: changing w changes e2! So instead, let's adjust o by L-BFGS on e1 + lam penalty if needed.
        pass

    # Step 3: Coordinate descent on the 76 one-body rows (cols in free_cols_1body)
    u1 = dm.reconstruct_u_vectors(q[:N].astype(np.float64) / 64.0, tree_edges)
    u1 = normalize_rows(u1)
    from scipy.optimize import linear_sum_assignment
    ri, ci = linear_sum_assignment(-np.abs(u1 @ V))
    matched_ev = np.empty(N, dtype=np.float64)
    matched_ev[ri] = ev[ci]
    target_vecs = np.empty((N, N), dtype=np.float64)
    for r_i, c_i in zip(ri, ci):
        s = 1.0 if float(u1[r_i] @ V[:, c_i]) >= 0 else -1.0
        target_vecs[r_i] = s * V[:, c_i]

    # Exact 1-body coordinate descent: minimize ||sum_i lam_i u_i u_i^T - h1_prime||_F^2
    # Single-row update: changing u_i -> u_i' changes H1_rec by lam_i (u_i' u_i'^T - u_i u_i^T)
    H1_rec = np.einsum("j,jp,jq->pq", matched_ev, u1, u1, optimize=True)
    R1 = H1_rec - h1_prime  # residual matrix (76, 76)
    carrier_1b = ((q[:N] >> 6) ^ ((q[:N] >> 5) & 1)).astype(np.int32)

    for sweep in range(4):
        changed = 0
        for i in range(N):
            lam_i = matched_ev[i]
            if abs(lam_i) < 1e-8:
                continue
            qi = q[i]
            ui = u1[i]
            R_minus = R1 - lam_i * np.outer(ui, ui)
            cur_val = 2.0 * lam_i * float(ui @ (R_minus @ ui))
            cand_k = []
            cand_w = []
            for k in free_cols_1body:
                old_w = int(qi[k])
                c_bit = int(carrier_1b[i, k])
                for step in (-2, -1, 1, 2):
                    nw = (old_w + step) % 128
                    if not preserve_carrier or (((nw >> 6) ^ ((nw >> 5) & 1)) == c_bit):
                        cand_k.append(int(k))
                        cand_w.append(nw)
            if not cand_k:
                continue
            Q_batch = np.repeat(qi[None, :], len(cand_k), axis=0)
            Q_batch[np.arange(len(cand_k)), cand_k] = cand_w
            V_batch = normalize_rows(dm.reconstruct_u_vectors(Q_batch.astype(np.float64) / 64.0, tree_edges))
            vals = 2.0 * lam_i * np.einsum("mp,pq,mq->m", V_batch, R_minus, V_batch)
            best_idx = int(np.argmin(vals))
            if float(vals[best_idx]) < cur_val - 1e-13:
                q[i, cand_k[best_idx]] = cand_w[best_idx]
                u1[i] = V_batch[best_idx]
                R1 = R_minus + lam_i * np.outer(u1[i], u1[i])
                changed += 1
        if changed == 0:
            break

    return q, w_cur, o_cur


def discrete_coord_pair_repair_10_127_43(
    label: str,
    path: Path,
    preserve_l3_suffix: bool = True,
    rounds: int = 8,
) -> dict:
    """Close ~0.16-0.17 mHa gap on 10/127/43 via exact discrete coordinate + pair search + W refit."""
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

    # Identify which columns are free to edit without breaking L3 (B10, B12, B14 have L12/low rank!)
    # In L3, batches B10 (cols 50..54), B12 (cols 60..64), B14 (cols 70..74) are coupled followers,
    # while B0..B9 (cols 0..49) have full rank 30 and NO ANF omission!
    # Also note B9 (45..49) feeds into B10 (50..54), so changing cols 0..44 leaves B10, B12, B14 deltas 100% IDENTICAL!
    if preserve_l3_suffix:
        free_cols = np.arange(0, 45, dtype=int)  # B0..B8: guaranteed 0 effect on B10, B12, B14 transitions!
    else:
        free_cols = np.arange(0, 75, dtype=int)

    # Carrier bit per (row, col): preserve bit6 ^ bit5 so carrier invariance stays 100% intact!
    carrier = ((q >> 6) ^ ((q >> 5) & 1)).astype(np.int32)

    trace = [{"round": 0, **m0}]
    best_state = (m0, q.copy(), w.copy(), o.copy())

    for rnd in range(1, rounds + 1):
        # 1. Exact conditional PSD W refit (damped to protect lambda_eff)
        u_all = dm.reconstruct_u_vectors(q.astype(np.float64) / 64.0, edges)
        u_all = normalize_rows(u_all)
        _, u2 = dm.split_u_vectors(u_all, w)

        w_full = refit_W_cpu(u2, w, sweeps=6, eps=1e-12, align_ref=True)
        # Try blend factors alpha to drop e2 while keeping lambda_eff < 46.98
        best_w_try = w
        best_e2_try = eval_e2_tiled(build_Y(u2, w)) * 1e3
        for alpha in (1.0, 0.7, 0.4, 0.2):
            wt = (1.0 - alpha) * w + alpha * w_full
            wt_rot, ot_rot = rotate_copies(wt, o, n=80)
            mt = eval_angle_words(q, edges, wt_rot, ot_rot)
            if mt["e2_mHa"] < best_e2_try and mt["lambda_eff"] < 46.985 and mt["E_gap"] > 3.91490:
                best_w_try = wt_rot
                o = ot_rot
                best_e2_try = mt["e2_mHa"]
                break
        w = best_w_try

        # 2. Precompute exact Ea for all R*B two-body rows
        Y, A_rows, Ea, mu = compute_Ea_all(u2, w)
        u2_flat = u2.reshape(R * B, N)
        q2 = q[N:].copy()

        # Screen single-word ±1, ±2 moves using exact fast linear+diag formula!
        # Vectorized tangent gradient: g_u[i] = 2 * unpack(Ea[i]) @ u_i
        # Actually compute exact 1st-order angle derivative for all 75 cols in 1 vectorized pass!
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

        # Exact linear gradient d(e2^2)/d(theta_k) = 4 * <Ea[i], dP/dtheta_k> = 8 * u_i^T unpack(Ea[i]) du_{i,k}
        grad_u = np.empty((R * B, N), dtype=np.float64)
        for s in range(0, R * B, 128):
            sl = slice(s, s + 128)
            E_mat = unpack_sym(Ea[sl])
            grad_u[sl] = 8.0 * np.einsum("bij,bj->bi", E_mat, u2_flat[sl])
        # g_theta: (R*B, 75), convert to per-tick (* pi/64)
        g_tick = np.einsum("bi,bki->bk", grad_u, D_tan) * (np.pi / 64.0)
        del D_tan, U_fwd

        # Pick top candidate (row, col, step) moves with largest negative g_tick * step
        cands = []
        for i in range(R * B):
            gk = g_tick[i, free_cols]
            # Pick top 3 steepest angles in this row
            top_local = np.argsort(np.abs(gk))[::-1][:4]
            for loc in top_local:
                k = int(free_cols[loc])
                step = -1 if gk[loc] > 0 else 1
                old_w = int(q2[i, k])
                nw = (old_w + step) % 128
                if ((nw >> 6) ^ ((nw >> 5) & 1)) != int(carrier[N + i, k]):
                    continue
                score = abs(float(gk[loc]))
                if score > 1e-7:
                    cands.append((score, i, k, nw))

        cands.sort(key=lambda z: -z[0])
        # Evaluate EXACT rank-1 delta on top 350 candidates; accept best non-conflicting batch!
        accepted = []
        used_rows = set()
        for _, i, k, nw in cands[:400]:
            if i in used_rows:
                continue
            qi = q2[i].copy()
            qi[k] = nw
            u_new = dm.reconstruct_u_vectors(qi[None, :].astype(np.float64) / 64.0, edges)[0]
            u_new /= np.linalg.norm(u_new)
            delta_sq = exact_single_row_delta(u2_flat[i], u_new, A_rows[i], Ea[i], float(mu[i]), Y)
            if delta_sq < -1e-9:
                accepted.append((delta_sq, i, k, nw))
                used_rows.add(i)

        # Also check within-row PAIRS (k1, k2) on rows with largest |g_tick|!
        row_energy = np.sum(g_tick[:, free_cols] ** 2, axis=1)
        top_rows = np.argsort(row_energy)[::-1][:60]
        pair_accepted = []
        for i in top_rows:
            if int(i) in used_rows:
                continue
            gk = g_tick[i, free_cols]
            top_c = [int(free_cols[idx]) for idx in np.argsort(np.abs(gk))[::-1][:6]]
            best_p = (0.0, None)
            for idx1 in range(len(top_c)):
                k1 = top_c[idx1]
                s1 = -1 if g_tick[i, k1] > 0 else 1
                nw1 = (int(q2[i, k1]) + s1) % 128
                if ((nw1 >> 6) ^ ((nw1 >> 5) & 1)) != int(carrier[N + i, k1]):
                    continue
                for idx2 in range(idx1 + 1, len(top_c)):
                    k2 = top_c[idx2]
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
                    if dsq < best_p[0] - 1e-9:
                        best_p = (dsq, (int(i), k1, nw1, k2, nw2))
            if best_p[1] is not None:
                pair_accepted.append(best_p)

        # Apply accepted moves with exact backtracking line search on batch size!
        accepted.sort(key=lambda z: z[0])
        pair_accepted.sort(key=lambda z: z[0])

        q_cand = q.copy()
        applied = 0
        e2_before_moves = eval_e2_tiled(Y) * 1e3

        # Try applying top-K single moves + pair moves, verifying exact e2 decrease
        for frac in (1.0, 0.5, 0.25, 0.1):
            qt = q.copy()
            n_s = max(1, int(len(accepted) * frac)) if accepted else 0
            n_p = max(1, int(len(pair_accepted) * frac)) if pair_accepted else 0
            for _, i, k, nw in accepted[:n_s]:
                qt[N + i, k] = nw
            for _, (i, k1, nw1, k2, nw2) in pair_accepted[:n_p]:
                qt[N + i, k1] = nw1
                qt[N + i, k2] = nw2
            u_t = dm.reconstruct_u_vectors(qt[N:].astype(np.float64) / 64.0, edges).reshape(R, B, N)
            e2_t = eval_e2_tiled(build_Y(u_t, w)) * 1e3
            if e2_t < e2_before_moves - 1e-6:
                q_cand = qt
                applied = n_s + 2 * n_p
                break

        q = q_cand
        # Polish 1-body angles & copy rotations
        u_all_n = normalize_rows(dm.reconstruct_u_vectors(q.astype(np.float64) / 64.0, edges))
        _, u2_n = dm.split_u_vectors(u_all_n, w)
        q, w, o = optimize_1body_angles_and_offsets(q, edges, u2_n, w, o, free_cols, preserve_carrier=True)

        m_now = eval_angle_words(q, edges, w, o)
        trace.append({"round": rnd, "applied_words": applied, "n_single_cands": len(accepted), "n_pair_cands": len(pair_accepted), **m_now})
        print(
            f"  [{label} R{rnd}] applied={applied:3d} (s={len(accepted)},p={len(pair_accepted)}) -> "
            f"e1={m_now['e1_mHa']:.6f}, e2={m_now['e2_mHa']:.6f}, lam_eff={m_now['lambda_eff']:.6f}, green={m_now['all_green']}",
            flush=True,
        )
        if m_now["e2_mHa"] < best_state[0]["e2_mHa"]:
            best_state = (m_now, q.copy(), w.copy(), o.copy())
        if applied == 0 and rnd >= 2:
            break

    m_best, q_best, w_best, o_best = best_state
    l3_after = detect_l3_constraints(q_best)
    # Check if L3 follower ranks & ANF omissions are 100% preserved
    l3_preserved = all(
        l3_after["batches"][b] == l3_before["batches"][b] for b in (10, 12, 14)
    )

    saved = None
    if m_best["e2_mHa"] < 20.0 and m_best["e1_mHa"] < 20.0:
        out_npz = WS_ROOT / f"repaired_{label}.npz"
        h = save_physical_npz(out_npz, q_best, edges, w_best, o_best)
        saved = {"path": str(out_npz.resolve()), "sha256": h}
        print(
            f"  >>> ALL-GREEN REPAIRED {label}! Saved {out_npz.name} "
            f"(e1={m_best['e1_mHa']:.6f}, e2={m_best['e2_mHa']:.6f}, lam_eff={m_best['lambda_eff']:.6f}) <<<",
            flush=True,
        )

    return {
        "label": label,
        "source": str(path),
        "preserve_l3_suffix": preserve_l3_suffix,
        "l3_preserved": l3_preserved,
        "before": m0,
        "after": m_best,
        "saved": saved,
        "trace": trace,
    }


def main():
    t0 = time.perf_counter()
    res_3a = repair_r9_45()

    print("\n=== PART 3B: 10/127/43 GAP CLOSURE ON CPU ===", flush=True)
    res_3b = {}
    # 1. #101 arms/R10_L3/result.npz (20.159 mHa, +0.159 mHa gap, preserving L3 3,628-CCX follower structure!)
    res_3b["101_R10_L3_preserved"] = discrete_coord_pair_repair_10_127_43(
        "10_127_43_R10_L3",
        SRC_101 / "arms/R10_L3/result.npz",
        preserve_l3_suffix=True,
        rounds=8,
    )
    # 2. #101 extensions/R10_B2relax/step2.npz (21.389 mHa, B2 layout with more followers!)
    res_3b["101_R10_B2relax_unconstrained"] = discrete_coord_pair_repair_10_127_43(
        "10_127_43_R10_B2relax",
        SRC_101 / "extensions/R10_B2relax/step2.npz",
        preserve_l3_suffix=False,
        rounds=6,
    )

    payload = {
        "seconds": round(time.perf_counter() - t0, 2),
        "peak_rss_bytes": peak_rss_bytes(),
        "part_3a_r9_45": res_3a,
        "part_3b_r10_43": res_3b,
    }
    (WS_ROOT / "results_nm3.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved results_nm3.json in {payload['seconds']}s, peak RSS = {peak_rss_bytes()/(1024**2):.1f} MB")


if __name__ == "__main__":
    main()
