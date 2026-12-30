# SPDX-License-Identifier: Apache-2.0
"""Phase 1 Forensic Autopsy: B=63 vs B=95/111/127 Quantization Geometry & #135 Cliff Analysis.

CPU-only, single-threaded, memory-mapped M.npy, strict <=450 MB RSS.
"""
import os
for _k in ("CUDA_VISIBLE_DEVICES",):
    os.environ[_k] = "-1"
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import ctypes as ct
import json
import math
import pathlib
import sys
import numpy as np
from scipy.linalg import solve_triangular

R135 = pathlib.Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_135_rtx5050_v9lock_sin2_24x63_sub244m")
R111 = pathlib.Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v9_111_gpu_15x95_deepfollowers_and_24x63")
RA100 = pathlib.Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_a100_overnight")
OUT = pathlib.Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_rescue_neon2_b63_sub200m")

sys.path.insert(0, str(R135))
from dfthcsos.scoreinfra import dfthc_math as dm

N = 76
I_IDX, J_IDX = np.triu_indices(N)
D = len(I_IDX)
SCALE = np.where(I_IDX == J_IDX, 1.0, math.sqrt(2.0))
STEP = math.pi / 64.0


def peak_rss_mb() -> float:
    data = (ct.c_size_t * 10)()
    ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1), data, ct.sizeof(data))
    return data[1] / (1024.0 * 1024.0)


def load_M():
    return np.load(R135 / "M.npy", mmap_mode="r")


def pack_u(u: np.ndarray) -> np.ndarray:
    """u: (..., N) -> P: (..., D) with sqrt(2) off-diagonal scaling."""
    return u[..., I_IDX] * u[..., J_IDX] * SCALE


def eval_e2_mha(M, u: np.ndarray, w: np.ndarray) -> float:
    """Exact Frobenius error ||M - sum_r Y_r^T Y_r||_F in mHa. Low RAM via chunked accumulation."""
    r, b, c = w.shape
    P = pack_u(u)  # (R, B, D)
    Y = np.einsum("rbc,rbd->rcd", w, P, optimize=True).reshape(r * c, D)
    # ||M - Y^T Y||_F^2 = ||M||_F^2 - 2 <M, Y^T Y> + ||Y^T Y||_F^2
    # Wait: compute exact residual matrix (2926 x 2926 float64 = 68 MB) once for exact precision
    Rmat = Y.T @ Y
    diff = M - Rmat
    val = float(np.sqrt(np.sum(diff * diff)) * 1000.0)
    del Rmat, diff
    return val


def angles_from_u(u: np.ndarray, edges: np.ndarray) -> np.ndarray:
    v = u.copy()
    th = np.empty((*v.shape[:-1], 75), dtype=np.float64)
    for k in reversed(range(75)):
        a, b = int(edges[k, 0]), int(edges[k, 1])
        th[..., k] = np.arctan2(v[..., b], v[..., a])
        v[..., a] = np.hypot(v[..., a], v[..., b])
    return th


def forward_u_and_du(th: np.ndarray, edges: np.ndarray):
    """Exact forward Givens sweep returning U (..., N) and dU/dtheta (..., 75, N)."""
    shape = th.shape[:-1]
    th2 = th.reshape(-1, 75)
    m = len(th2)
    U = np.zeros((m, N), dtype=np.float64)
    U[:, 0] = 1.0
    DU = np.zeros((m, 75, N), dtype=np.float64)
    for j, (p, c) in enumerate(edges):
        p, c = int(p), int(c)
        cs = np.cos(th2[:, j])
        sn = np.sin(th2[:, j])
        U[:, c] = U[:, p] * sn
        U[:, p] *= cs
        if j > 0:
            DU[:, :j, c] = DU[:, :j, p] * sn[:, None]
            DU[:, :j, p] *= cs[:, None]
        DU[:, j, p] = -U[:, c]
        DU[:, j, c] = U[:, p]
    return U.reshape(*shape, N), DU.reshape(*shape, 75, N)


def tree_depths(edges: np.ndarray):
    """Return edge depth (0..depth-1) and leaf depth for each orbital 0..75."""
    node_depth = np.zeros(N, dtype=int)
    edge_depth = np.zeros(len(edges), dtype=int)
    for k, (p, c) in enumerate(edges):
        p, c = int(p), int(c)
        d = node_depth[p]
        edge_depth[k] = d
        node_depth[p] = d + 1
        node_depth[c] = d + 1
    return edge_depth, node_depth


def compute_curvatures(u: np.ndarray, w: np.ndarray, edges: np.ndarray, th: np.ndarray = None):
    """Compute exact Gauss-Newton raw & Schur curvatures for e2^2 (in Ha^2 / rad^2).

    Let F(theta, W) = ||M - sum_r Y_r^T Y_r||_F^2  (so e2_mHa^2 = 1e6 * F).
    Check exact Taylor coefficient:
      d(Y_r^T Y_r) = Y_r^T dY_r + dY_r^T Y_r
      For single-row perturbation dP_{r,b} (orthogonal to u_{r,b}):
        dY_r = w_{r,b} dP_{r,b}^T  (rank 1 in C x D)
        ||d(Y_r^T Y_r)||_F^2 = 2 ||Y_r^T dY_r||_F^2 + 2 Tr((Y_r^T dY_r)^2)
      Note: Y_r^T dY_r = (Y_r^T w_{r,b}) dP_{r,b}^T = a_{r,b} dP_{r,b}^T where a_{r,b} = Y_r^T w_{r,b} in R^D.
      Thus ||d(Y_r^T Y_r)||_F^2 = 2 ||a_{r,b}||^2 ||dP_{r,b}||^2 + 2 (a_{r,b} . dP_{r,b})^2.
      Notice the leading Gauss-Newton diagonal of F = ||E||_F^2 is:
        d^2 F / dtheta^2 |_GN = 2 * ||d(Y^T Y)/dtheta||_F^2
                              = 4 ||a_{r,b}||^2 ||dP_{r,b}||^2 + 4 (a_{r,b} . dP_{r,b})^2.
      And since a_{r,b} lies in span(P_r), when W_r is eliminated (Schur projection onto span(P_r)^perp),
      the cross term (a_{r,b} . dP_perp) = 0 IDENTICALLY!
      So the EXACT weight-eliminated Gauss-Newton second derivative of F = e2^2 (Ha^2) is:
        H_schur_F = 4 * ||a_{r,b}||^2 * ||Pi_{span(P_r)^perp} dP_{r,b}||_F^2
      Wait: in schur_fast.py, `ans = 2 * g2 * (norm - ||L^{-1} cross||^2)`, which equals 0.5 * d^2 F / dtheta^2,
      i.e., the exact quadratic coefficient c_k in:
        Delta(e2^2) ~ sum_k c_k * (delta_theta_k)^2 !!
      We verify this factor directly by finite differences!
    """
    r, b, c = w.shape
    if th is None:
        th = angles_from_u(u, edges)
    u_rec, du = forward_u_and_du(th, edges)
    # Match sign of u_rec to u if needed (projectors are sign-invariant)
    H_raw = np.empty((r, b, 75), dtype=np.float64)
    H_schur = np.empty((r, b, 75), dtype=np.float64)
    g2_all = np.empty((r, b), dtype=np.float64)
    group_stats = []
    for ri in range(r):
        ur = u_rec[ri]  # (B, N)
        wr = w[ri]      # (B, C)
        dur = du[ri]    # (B, 75, N)
        ov = ur @ ur.T  # (B, B)
        gram = ov * ov  # (B, B)
        eig_g = np.linalg.eigvalsh(gram)
        eig_u = np.linalg.eigvalsh(ov)
        L = np.linalg.cholesky(gram + 1e-13 * np.eye(b))
        G_wc = wr.T @ gram @ wr  # (C, C) = Y_r Y_r^T
        # ||a_{r,b}||^2 = (W_r G_wc W_r^T)_{bb}
        g2 = np.einsum("ic,cd,id->i", wr, G_wc, wr, optimize=True)
        g2_all[ri] = g2
        # ||Y_r^T Y_r||_F^2 = Tr(G_wc^2)
        yr_frob2 = float(np.sum(G_wc * G_wc))
        # Compute raw and schur curvatures
        # ||dP_{i,k}||_F^2 = 2 (||du||^2 ||u||^2 + (du.u)^2)
        du_norm2 = np.einsum("ikn,ikn->ik", dur, dur)
        du_u = np.einsum("ikn,in->ik", dur, ur)
        dp_norm2 = 2.0 * (du_norm2 + du_u * du_u)
        cross = 2.0 * (dur @ ur.T) * ov[:, None, :]  # (B, 75, B)
        a = solve_triangular(L, cross.reshape(-1, b).T, lower=True, check_finite=False)
        proj_norm2 = np.sum(a * a, axis=0).reshape(b, 75)
        orth_norm2 = np.maximum(dp_norm2 - proj_norm2, 0.0)
        # Quadratic coefficient in Delta(e2^2) = sum c_k (dtheta_k)^2:
        # c_k = 2 * g2 * ||dP_perp||^2  (exact match to schur_fast.py!)
        H_raw[ri] = 2.0 * g2[:, None] * dp_norm2
        H_schur[ri] = 2.0 * g2[:, None] * orth_norm2
        group_stats.append(dict(
            r=ri,
            gram_min_eig=float(eig_g[0]),
            gram_max_eig=float(eig_g[-1]),
            gram_cond=float(eig_g[-1] / max(eig_g[0], 1e-16)),
            u_rank_gt1e3=int(np.sum(eig_u > 1e-3)),
            yr_frob2=yr_frob2,
            sum_g2=float(np.sum(g2)),
            cancel_ratio=float(np.sum(g2) / max(yr_frob2, 1e-16)),
            w_frob2=float(np.sum(wr * wr)),
            abs_w_over_sum=float(np.sum(np.abs(wr)) / max(np.sum(np.abs(wr.sum(0))), 1e-12)),
            mean_absorb_frac=float(1.0 - np.sum(orth_norm2) / max(np.sum(dp_norm2), 1e-16)),
            w_weighted_absorb_frac=float(1.0 - np.sum(H_schur[ri]) / max(np.sum(H_raw[ri]), 1e-16)),
        ))
    return th, u_rec, H_raw, H_schur, g2_all, group_stats


def verify_finite_diff(M, u, w, edges):
    """Verify exact Taylor coefficient Delta(e2^2) vs H_schur * (dtheta)^2 on 8 angles."""
    th, u_rec, H_raw, H_schur, g2, _ = compute_curvatures(u, w, edges)
    r, b, c = w.shape
    P0 = pack_u(u_rec)
    Y0 = np.einsum("rbc,rbd->rcd", w, P0, optimize=True).reshape(r * c, D)
    E0 = M - Y0.T @ Y0
    f0 = float(np.sum(E0 * E0))
    # Pick 6 high-stiffness entries
    flat_idx = np.argsort(H_schur.ravel())[-6:]
    eps = 1e-4
    ratios_raw = []
    ratios_schur = []
    for idx in flat_idx:
        ri, bi, ki = np.unravel_index(idx, H_schur.shape)
        th_p = th.copy(); th_p[ri, bi, ki] += eps
        th_m = th.copy(); th_m[ri, bi, ki] -= eps
        up, _ = forward_u_and_du(th_p[ri:ri+1, bi:bi+1], edges)
        um, _ = forward_u_and_du(th_m[ri:ri+1, bi:bi+1], edges)
        # Fixed-W second difference: (f(+eps) + f(-eps) - 2 f0) / (2 eps^2)
        def eval_one(u_new, opt_w=False):
            ur = u_rec[ri].copy(); ur[bi] = u_new[0, 0]
            Pr = pack_u(ur)
            if not opt_w:
                Yr_new = w[ri].T @ Pr
            else:
                # Linearly optimal W_r keeping Y_r closest to Y0_r in D-space:
                # min_W ||W^T Pr - Y0_r||_F^2 -> W = (Pr Pr^T)^{-1} Pr Y0_r^T
                Gr = Pr @ Pr.T
                Yr0 = w[ri].T @ P0[ri]
                W_opt = np.linalg.solve(Gr + 1e-14 * np.eye(b), Pr @ Yr0.T)
                Yr_new = W_opt.T @ Pr
            Yr0 = w[ri].T @ P0[ri]
            dM = Yr_new.T @ Yr_new - Yr0.T @ Yr0
            En = E0 - dM
            return float(np.sum(En * En))
        fp = eval_one(up, False); fm = eval_one(um, False)
        c_emp_raw = (fp + fm - 2 * f0) / (2.0 * eps * eps)
        fps = eval_one(up, True); fms = eval_one(um, True)
        c_emp_schur = (fps + fms - 2 * f0) / (2.0 * eps * eps)
        ratios_raw.append(c_emp_raw / max(H_raw[ri, bi, ki], 1e-20))
        ratios_schur.append(c_emp_schur / max(H_schur[ri, bi, ki], 1e-20))
    return dict(
        raw_emp_over_pred=[round(x, 4) for x in ratios_raw],
        schur_emp_over_pred=[round(x, 4) for x in ratios_schur],
    )


def analyze_shape(label: str, path: pathlib.Path, M, tree_path: pathlib.Path = None, is_quantized: bool = False):
    with np.load(path, allow_pickle=False) as z:
        w = z["W"].astype(np.float64)
        r, b, c = w.shape
        if is_quantized:
            edges = z["tree_edges"].astype(np.int64)
            q = z["angle_words"][N:].astype(np.int64)
            th = (q.reshape(r, b, 75) * STEP).astype(np.float64)
            u, _ = forward_u_and_du(th, edges)
        else:
            u = z["U"].astype(np.float64)
            u = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-20)
            if tree_path is not None:
                if tree_path.suffix == ".json":
                    edges = np.array(json.loads(tree_path.read_text())["edges"], dtype=np.int64)
                else:
                    edges = np.load(tree_path).astype(np.int64)
            else:
                edges = np.load(R135 / "trees" / "T167_refined.npy").astype(np.int64)
            th = angles_from_u(u, edges)

    e2 = eval_e2_mha(M, u, w)
    th, u_rec, H_raw, H_schur, g2_all, gstats = compute_curvatures(u, w, edges, th)
    var_step = (STEP ** 2) / 12.0  # E[dtheta^2] for uniform 7-bit rounding

    # Bennett variances in mHa^2 (multiply Ha^2 by 1e6)
    bennett_raw_mha2 = float(np.sum(H_raw) * var_step * 1e6)
    bennett_schur_mha2 = float(np.sum(H_schur) * var_step * 1e6)

    # Exact realized immediate rounding error (if continuous)
    if not is_quantized:
        v = th / STEP
        dth = (np.rint(v) - v) * STEP
        pred_round_raw_mha2 = float(np.sum(H_raw * dth * dth) * 1e6)
        pred_round_schur_mha2 = float(np.sum(H_schur * dth * dth) * 1e6)
        u_q, _ = forward_u_and_du(np.rint(v) * STEP, edges)
        e2_round_fixedW = eval_e2_mha(M, u_q, w)
        # Optimal W_r projection onto quantized P_q (single-step linear least squares against Y_r)
        P0 = pack_u(u_rec)
        Pq = pack_u(u_q)
        w_lin = np.empty_like(w)
        for ri in range(r):
            Gr = Pq[ri] @ Pq[ri].T
            Yr0 = w[ri].T @ P0[ri]
            w_lin[ri] = np.linalg.solve(Gr + 1e-13 * np.eye(b), Pq[ri] @ Yr0.T)
        e2_round_linW = eval_e2_mha(M, u_q, w_lin)
    else:
        pred_round_raw_mha2 = None
        pred_round_schur_mha2 = None
        e2_round_fixedW = None
        e2_round_linW = None

    # Quantile breakdown of Schur Bennett variance
    hs_flat = np.sort(H_schur.ravel())[::-1] * var_step * 1e6
    cum = np.cumsum(hs_flat)
    n_ang = len(hs_flat)
    quantiles = {}
    for k_cnt in (100, 300, 606, 1280, 3927, 5706, 12048, 25438, n_ang):
        kk = min(k_cnt, n_ang)
        quantiles[f"top_{k_cnt}"] = round(float(cum[kk - 1]), 2)

    # Row-level participation ratio of g2 and of row Schur Bennett
    row_bennett = np.sum(H_schur, axis=2).ravel() * var_step * 1e6
    pr_row_bennett = float((row_bennett.sum() ** 2) / max(np.sum(row_bennett ** 2), 1e-30))
    g2_flat = g2_all.ravel()
    pr_g2 = float((g2_flat.sum() ** 2) / max(np.sum(g2_flat ** 2), 1e-30))
    grp_bennett = np.sum(H_schur, axis=(1, 2)) * var_step * 1e6
    pr_grp_bennett = float((grp_bennett.sum() ** 2) / max(np.sum(grp_bennett ** 2), 1e-30))

    # Edge-depth breakdown of Schur Bennett variance
    ed_depth, _ = tree_depths(edges)
    by_depth = {}
    for d in sorted(set(ed_depth.tolist())):
        mask = (ed_depth == d)
        by_depth[int(d)] = dict(
            n_edges=int(mask.sum()),
            bennett_schur_mha2=round(float(np.sum(H_schur[:, :, mask]) * var_step * 1e6), 2),
            bennett_raw_mha2=round(float(np.sum(H_raw[:, :, mask]) * var_step * 1e6), 2),
        )

    # Per-group summary
    mean_cond = float(np.median([x["gram_cond"] for x in gstats]))
    max_cond = float(np.max([x["gram_cond"] for x in gstats]))
    mean_absorb = float(np.mean([x["w_weighted_absorb_frac"] for x in gstats]))
    mean_raw_absorb = float(np.mean([x["mean_absorb_frac"] for x in gstats]))
    tot_sum_g2 = float(sum(x["sum_g2"] for x in gstats))
    tot_yr_frob2 = float(sum(x["yr_frob2"] for x in gstats))
    tot_w_frob2 = float(sum(x["w_frob2"] for x in gstats))

    return dict(
        label=label,
        shape=[r, b, c],
        n_rows=r * b,
        n_angles=n_ang,
        is_quantized=is_quantized,
        e2_mHa=round(e2, 4),
        e2_sq_mHa2=round(e2 * e2, 2),
        bennett_raw_mHa2=round(bennett_raw_mha2, 2),
        bennett_schur_mHa2=round(bennett_schur_mha2, 2),
        schur_absorb_frac_global=round(1.0 - bennett_schur_mha2 / max(bennett_raw_mha2, 1e-12), 4),
        unweighted_absorb_frac=round(mean_raw_absorb, 4),
        weighted_absorb_frac_mean_grp=round(mean_absorb, 4),
        tot_sum_g2=round(tot_sum_g2, 4),
        tot_yr_frob2=round(tot_yr_frob2, 4),
        cancel_ratio_global=round(tot_sum_g2 / max(tot_yr_frob2, 1e-12), 4),
        tot_w_frob2=round(tot_w_frob2, 4),
        gram_cond_median=round(mean_cond, 2),
        gram_cond_max=round(max_cond, 2),
        u_rank_min=int(min(x["u_rank_gt1e3"] for x in gstats)),
        u_rank_max=int(max(x["u_rank_gt1e3"] for x in gstats)),
        pr_row_bennett=round(pr_row_bennett, 1),
        pr_row_frac=round(pr_row_bennett / (r * b), 3),
        pr_g2=round(pr_g2, 1),
        pr_grp_bennett=round(pr_grp_bennett, 2),
        pr_grp_frac=round(pr_grp_bennett / r, 3),
        top10_row_share=round(float(np.sort(row_bennett)[-10:].sum() / row_bennett.sum()), 4),
        top100_row_share=round(float(np.sort(row_bennett)[-100:].sum() / row_bennett.sum()), 4),
        quantiles_mHa2=quantiles,
        by_depth=by_depth,
        pred_round_raw_mHa2=round(pred_round_raw_mha2, 2) if pred_round_raw_mha2 is not None else None,
        pred_round_schur_mHa2=round(pred_round_schur_mha2, 2) if pred_round_schur_mha2 is not None else None,
        e2_round_fixedW_mHa=round(e2_round_fixedW, 4) if e2_round_fixedW is not None else None,
        e2_round_linW_mHa=round(e2_round_linW, 4) if e2_round_linW is not None else None,
    )


def analyze_135_snapshots(tag: str, M):
    """Autopsy of #135 mid-lock snapshots: stages 50, 100, 150, 200, 240."""
    out = []
    # Also include input continuous seed
    with np.load(R135 / "inputs" / f"{tag}.npz", allow_pickle=False) as z:
        u0 = z["U"].astype(np.float64)
        w0 = z["W"].astype(np.float64)
    edges = np.array(json.loads((R135 / "runs" / f"{tag}.tree.json").read_text())["edges"], dtype=np.int64)
    th0 = angles_from_u(u0, edges)
    snaps = [(0, th0, w0, np.ones(th0.shape, dtype=bool))]
    for st in (50, 100, 150, 200):
        p = R135 / "runs" / f"{tag}_{st}.npz"
        if p.exists():
            with np.load(p, allow_pickle=False) as z:
                snaps.append((int(z["stage"]), z["theta"].reshape(*w0.shape[:2], 75), z["w"], z["active"].reshape(*w0.shape[:2], 75)))
    p_fin = R135 / "runs" / f"{tag}.npz"
    if p_fin.exists():
        with np.load(p_fin, allow_pickle=False) as z:
            snaps.append((int(z["stage"]), z["theta"].reshape(*w0.shape[:2], 75), z["w"], z["active"].reshape(*w0.shape[:2], 75)))

    var_step = (STEP ** 2) / 12.0
    ed_depth, _ = tree_depths(edges)

    for st, th, w, active in snaps:
        r, b, c = w.shape
        u, du = forward_u_and_du(th, edges)
        e2 = eval_e2_mha(M, u, w)
        _, _, H_raw, H_schur, g2_all, gstats = compute_curvatures(u, w, edges, th)
        locked = ~active
        # Compute exact gradient norm on free angles and W (pure two-body F = ||M - Y^T Y||_F^2)
        P = pack_u(u)
        Y = np.einsum("rbc,rbd->rcd", w, P, optimize=True)  # (R, C, D)
        Y_flat = Y.reshape(r * c, D)
        E = M - Y_flat.T @ Y_flat
        # dF/dY = -4 Y E
        gY = (-4.0 * (Y_flat @ E)).reshape(r, c, D)
        gW = np.einsum("rbd,rcd->rbc", P, gY, optimize=True)
        # gP = w @ gY -> (R, B, D)
        gP = np.einsum("rbc,rcd->rbd", w, gY, optimize=True)
        # dF/du_{r,b,i} = 2 sum_j (gP_sym)_{ij} u_{r,b,j}
        # Unpack gP to symmetric matrices in chunks
        g_th = np.empty((r, b, 75), dtype=np.float64)
        for ri in range(r):
            S = np.zeros((b, N, N), dtype=np.float64)
            S[:, I_IDX, J_IDX] = gP[ri] / SCALE[None, :]
            S[:, J_IDX, I_IDX] = gP[ri] / SCALE[None, :]
            gu = 2.0 * np.einsum("bij,bj->bi", S, u[ri])
            g_th[ri] = np.einsum("bkn,bn->bk", du[ri], gu)
        del E

        free_grad_norm = float(np.linalg.norm(g_th[active])) if active.any() else 0.0
        w_grad_norm = float(np.linalg.norm(gW))
        # Estimate first-order remaining continuous relaxability on free angles: sum g_th^2 / (4 H_schur)
        if active.any():
            h_safe = np.maximum(H_schur[active], 1e-12)
            # F(th + d) ~ F + g d + H d^2 -> min reduction = g^2 / (4 H)
            est_free_relax_mha2 = float(np.sum((g_th[active] ** 2) / (4.0 * h_safe)) * 1e6)
        else:
            est_free_relax_mha2 = 0.0

        # Remaining Bennett variance on STILL-FREE angles vs already-locked
        rem_bennett_schur = float(np.sum(H_schur[active]) * var_step * 1e6)
        locked_bennett_schur = float(np.sum(H_schur[locked]) * var_step * 1e6)
        # Mean distance of free angles from nearest grid point (check sin^2 pull!)
        if active.any():
            v_free = th[active] / STEP
            dist_free = np.abs(v_free - np.rint(v_free))
            mean_dist_free = float(np.mean(dist_free))
            # Weighted by H_schur
            w_free = H_schur[active]
            w_mean_dist_free = float(np.sum(w_free * dist_free) / max(np.sum(w_free), 1e-30))
            w_rms_dist_free = float(math.sqrt(np.sum(w_free * dist_free * dist_free) / max(np.sum(w_free), 1e-30)))
            pred_rem_actual_mha2 = float(np.sum(w_free * (dist_free * STEP) ** 2) * 1e6)
        else:
            mean_dist_free = w_mean_dist_free = w_rms_dist_free = pred_rem_actual_mha2 = 0.0

        # Mean depth of locked angles
        mean_locked_depth = float(np.mean(np.broadcast_to(ed_depth, locked.shape)[locked])) if locked.any() else 0.0
        # Fraction of locked angles at +/-32 or outside [-32, 31]
        if locked.any():
            q_locked = np.rint(th[locked] / STEP).astype(int)
            out_range = int(np.sum((q_locked < -32) | (q_locked > 31)))
        else:
            out_range = 0

        out.append(dict(
            stage=st,
            n_locked=int(locked.sum()),
            frac_locked=round(float(locked.mean()), 5),
            e2_mHa=round(e2, 4),
            e2_sq_mHa2=round(e2 * e2, 2),
            tot_bennett_schur_mHa2=round(rem_bennett_schur + locked_bennett_schur, 2),
            locked_bennett_schur_mHa2=round(locked_bennett_schur, 2),
            rem_bennett_schur_mHa2=round(rem_bennett_schur, 2),
            pred_rem_actual_mHa2=round(pred_rem_actual_mha2, 2),
            tot_sum_g2=round(float(sum(x["sum_g2"] for x in gstats)), 4),
            tot_w_frob2=round(float(sum(x["w_frob2"] for x in gstats)), 4),
            gram_cond_med=round(float(np.median([x["gram_cond"] for x in gstats])), 2),
            free_grad_norm=round(free_grad_norm, 6),
            w_grad_norm=round(w_grad_norm, 6),
            est_free_relax_mHa2=round(est_free_relax_mha2, 3),
            mean_dist_free=round(mean_dist_free, 4),
            w_mean_dist_free=round(w_mean_dist_free, 4),
            w_rms_dist_free=round(w_rms_dist_free, 4),
            mean_locked_depth=round(mean_locked_depth, 2),
            locked_outside_m32_31=out_range,
        ))
    return out


def main():
    M = load_M()
    print(f"Loaded mmap M.npy, RSS={peak_rss_mb():.1f} MB", flush=True)

    # 0. Verify finite difference factor on 24_63_24 continuous seed
    with np.load(R135 / "inputs" / "24_63_24.npz", allow_pickle=False) as z:
        u24, w24 = z["U"].astype(np.float64), z["W"].astype(np.float64)
    ed24 = np.array(json.loads((R135 / "runs" / "24_63_24.tree.json").read_text())["edges"], dtype=np.int64)
    fd_check = verify_finite_diff(M, u24, w24, ed24)
    print("Finite-diff verification (emp / pred, target ~1.0):", fd_check, flush=True)

    # 1. Cross-shape geometry comparison (B=63 vs B=95 vs B=111 vs B=127)
    targets = [
        ("24_63_24_cont_135", R135 / "inputs" / "24_63_24.npz", R135 / "runs" / "24_63_24.tree.json", False),
        ("24_63_24_cont_111", R111 / "checkpoints" / "24_63_24.npz", R135 / "runs" / "24_63_24.tree.json", False),
        ("26_63_20_cont_135", R135 / "inputs" / "26_63_20.npz", R135 / "runs" / "26_63_20.tree.json", False),
        ("24_63_22_cont_135", R135 / "inputs" / "24_63_22.npz", R135 / "runs" / "24_63_22.tree.json", False),
        ("15_95_29_cont_111", R111 / "checkpoints" / "15_95_29.npz", R135 / "trees" / "T167_refined.npy", False),
        ("24_63_24_q7_135",   R135 / "exports" / "24_63_24_repair_snap.npz", None, True),
        ("26_63_20_q7_135",   R135 / "exports" / "26_63_20_repair_snap.npz", None, True),
        ("24_63_22_q7_135",   R135 / "exports" / "24_63_22_repair_snap.npz", None, True),
        ("12_111_35_q7_04c",  RA100 / "job04c_winners" / "12_111_35" / "candidate.npz", None, True),
        ("11_127_35_q7_04c",  RA100 / "job04c_winners" / "11_127_35" / "candidate.npz", None, True),
        ("11_127_37_q7_04c",  RA100 / "job04c_winners" / "11_127_37" / "candidate.npz", None, True),
    ]
    shapes_report = {}
    print("\n=== CROSS-SHAPE QUANTIZATION GEOMETRY ===", flush=True)
    header = f"{'Label':20s} {'Shape':10s} {'e2':>7s} {'B_raw':>7s} {'B_sch':>7s} {'Absorb':>7s} {'SumG2':>8s} {'Cancel':>7s} {'CondMed':>8s} {'PR_row':>7s} {'Top100':>7s}"
    print(header, flush=True)
    for lbl, pth, tpth, is_q in targets:
        res = analyze_shape(lbl, pth, M, tpth, is_q)
        shapes_report[lbl] = res
        sh = "x".join(map(str, res["shape"]))
        print(
            f"{lbl:20s} {sh:10s} {res['e2_mHa']:7.3f} {res['bennett_raw_mHa2']:7.1f} {res['bennett_schur_mHa2']:7.1f} "
            f"{res['schur_absorb_frac_global']:7.3f} {res['tot_sum_g2']:8.2f} {res['cancel_ratio_global']:7.3f} "
            f"{res['gram_cond_median']:8.1f} {res['pr_row_frac']:7.3f} {res['top100_row_share']:7.3f}",
            flush=True,
        )

    # 2. Mid-lock snapshot autopsy on #135
    snap_report = {}
    for tag in ("24_63_24", "26_63_20", "24_63_22"):
        print(f"\n=== #135 MID-LOCK SNAPSHOT AUTOPSY: {tag} ===", flush=True)
        rows = analyze_135_snapshots(tag, M)
        snap_report[tag] = rows
        print(f"{'Stg':>3s} {'Locked':>7s} {'e2':>7s} {'e2^2':>7s} {'B_tot':>7s} {'B_lck':>7s} {'B_rem':>7s} {'ActRem':>7s} {'SumG2':>8s} {'W2':>7s} {'|g_fr|':>9s} {'Relx':>7s} {'wDist':>6s} {'wRMS':>6s} {'DpLck':>5s}", flush=True)
        for x in rows:
            print(
                f"{x['stage']:3d} {x['n_locked']:7d} {x['e2_mHa']:7.3f} {x['e2_sq_mHa2']:7.1f} "
                f"{x['tot_bennett_schur_mHa2']:7.1f} {x['locked_bennett_schur_mHa2']:7.1f} {x['rem_bennett_schur_mHa2']:7.1f} "
                f"{x['pred_rem_actual_mHa2']:7.1f} {x['tot_sum_g2']:8.2f} {x['tot_w_frob2']:7.1f} "
                f"{x['free_grad_norm']:9.5f} {x['est_free_relax_mHa2']:7.2f} "
                f"{x['w_mean_dist_free']:6.3f} {x['w_rms_dist_free']:6.3f} {x['mean_locked_depth']:5.2f}",
                flush=True,
            )

    out_data = dict(
        fd_check=fd_check,
        peak_rss_mb=round(peak_rss_mb(), 2),
        shapes=shapes_report,
        snapshots=snap_report,
    )
    (OUT / "phase1_forensics.json").write_text(json.dumps(out_data, indent=2) + "\n")
    print(f"\nSaved phase1_forensics.json | Peak RSS = {peak_rss_mb():.1f} MB", flush=True)


if __name__ == "__main__":
    main()
