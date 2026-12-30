# SPDX-License-Identifier: Apache-2.0
"""Phase 1B Deep Forensic Autopsy (Exact tril packing, <250 MB RSS, CPU-only).

Computes:
1. Exact finite-difference check of H_raw and H_schur (confirming 1.000 ratio).
2. Exact cross-shape geometry (B=63 vs B=95 vs B=111 vs B=127), group energy
   spectrum vs M eigenspectrum, inter-group & intra-group cancellation ratios,
   immediate 7-bit rounding errors (fixed-W and optimal-linear-W).
3. Exact #135 mid-lock snapshot autopsy (j=0, 50, 100, 150, 200, 240):
   true e2, |g_free|, |g_W|, estimated continuous relaxability on free angles,
   and true optimal-W refit improvement.
4. Exact projector-span / optimal-W floor on final 26_63_20_repair_snap and
   24_63_24_repair_snap, plus per-row & per-edge leverage distribution.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import ctypes as ct
import gc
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

N = 76
I_IDX, J_IDX = np.tril_indices(N)
D = len(I_IDX)
SCALE = np.where(I_IDX == J_IDX, 1.0, math.sqrt(2.0))
STEP = math.pi / 64.0


def peak_rss_mb() -> float:
    data = (ct.c_size_t * 10)()
    ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1), data, ct.sizeof(data))
    return data[1] / (1024.0 * 1024.0)


def load_M():
    return np.load(R135 / "M.npy", mmap_mode="r")


def pack_u_group(ur: np.ndarray) -> np.ndarray:
    return (ur[:, I_IDX] * ur[:, J_IDX]) * SCALE[None, :]


def build_Y(u: np.ndarray, w: np.ndarray) -> np.ndarray:
    r, b, c = w.shape
    Y = np.empty((r, c, D), dtype=np.float64)
    for ri in range(r):
        Pr = pack_u_group(u[ri])
        Y[ri] = w[ri].T @ Pr
    return Y


def eval_e2_and_gY(M, Y: np.ndarray, need_grad: bool = False):
    """Chunked exact FP64 ||M - Y^T Y||_F (mHa) and optional gY = -4 Y E, using <20 MB RAM."""
    r, c, d = Y.shape
    Yf = Y.reshape(r * c, d)
    G_yy = Yf @ Yf.T  # (rc, rc)
    err2 = 0.0
    gY = np.zeros_like(Yf) if need_grad else None
    blk = 384
    for i0 in range(0, d, blk):
        i1 = min(d, i0 + blk)
        # E_blk = M[i0:i1, :] - Yf[:, i0:i1].T @ Yf
        E_blk = M[i0:i1, :] - (Yf[:, i0:i1].T @ Yf)
        err2 += float(np.sum(E_blk * E_blk))
        if need_grad:
            # Yf @ E = sum_blk Yf[:, i0:i1] @ E_blk
            gY += Yf[:, i0:i1] @ E_blk
    e2_mha = math.sqrt(max(err2, 0.0)) * 1000.0
    if need_grad:
        # d(||M - Y^T Y||_F^2)/dY = -4 Y (M - Y^T Y) = -4 Y E
        gY *= -4.0
        return e2_mha, err2, gY.reshape(r, c, d)
    return e2_mha, err2, None


def angles_from_u(u: np.ndarray, edges: np.ndarray) -> np.ndarray:
    v = u.copy()
    th = np.empty((*v.shape[:-1], 75), dtype=np.float64)
    for k in reversed(range(75)):
        a, b = int(edges[k, 0]), int(edges[k, 1])
        th[..., k] = np.arctan2(v[..., b], v[..., a])
        v[..., a] = np.hypot(v[..., a], v[..., b])
    return th


def forward_u_group(th_r: np.ndarray, edges: np.ndarray, need_du: bool = False):
    b = len(th_r)
    U = np.zeros((b, N), dtype=np.float64)
    U[:, 0] = 1.0
    DU = np.zeros((b, 75, N), dtype=np.float64) if need_du else None
    for j, (p, c) in enumerate(edges):
        p, c = int(p), int(c)
        cs = np.cos(th_r[:, j])
        sn = np.sin(th_r[:, j])
        U[:, c] = U[:, p] * sn
        U[:, p] *= cs
        if need_du:
            if j > 0:
                DU[:, :j, c] = DU[:, :j, p] * sn[:, None]
                DU[:, :j, p] *= cs[:, None]
            DU[:, j, p] = -U[:, c]
            DU[:, j, c] = U[:, p]
    return U, DU


def forward_u_all(th: np.ndarray, edges: np.ndarray) -> np.ndarray:
    r, b, _ = th.shape
    U = np.empty((r, b, N), dtype=np.float64)
    for ri in range(r):
        U[ri], _ = forward_u_group(th[ri], edges, need_du=False)
    return U


def compute_curvatures_streaming(u: np.ndarray, w: np.ndarray, edges: np.ndarray, th: np.ndarray = None):
    """Per-group streaming curvature computation (tiny RAM!)."""
    r, b, c = w.shape
    if th is None:
        th = angles_from_u(u, edges)
    H_raw = np.empty((r, b, 75), dtype=np.float64)
    H_schur = np.empty((r, b, 75), dtype=np.float64)
    g2_all = np.empty((r, b), dtype=np.float64)
    u_rec = np.empty((r, b, N), dtype=np.float64)
    gstats = []
    for ri in range(r):
        ur, dur = forward_u_group(th[ri], edges, need_du=True)
        u_rec[ri] = ur
        wr = w[ri]
        ov = ur @ ur.T
        gram = ov * ov
        eig_g = np.linalg.eigvalsh(gram)
        L = np.linalg.cholesky(gram + 1e-13 * np.eye(b))
        G_wc = wr.T @ gram @ wr
        g2 = np.einsum("ic,cd,id->i", wr, G_wc, wr, optimize=True)
        g2_all[ri] = g2
        yr_frob2 = float(np.sum(G_wc * G_wc))
        du_norm2 = np.einsum("ikn,ikn->ik", dur, dur)
        du_u = np.einsum("ikn,in->ik", dur, ur)
        dp_norm2 = 2.0 * (du_norm2 + du_u * du_u)
        cross = 2.0 * (dur @ ur.T) * ov[:, None, :]
        a = solve_triangular(L, cross.reshape(-1, b).T, lower=True, check_finite=False)
        proj_norm2 = np.sum(a * a, axis=0).reshape(b, 75)
        orth_norm2 = np.maximum(dp_norm2 - proj_norm2, 0.0)
        # Note: F = ||M - sum Y_r^T Y_r||_F^2.
        # Second-order GN term: Delta F = 2 * g2 * ||dP_perp||^2 * (dtheta)^2
        # Let's check exact coefficient via finite diff below!
        H_raw[ri] = 2.0 * g2[:, None] * dp_norm2
        H_schur[ri] = 2.0 * g2[:, None] * orth_norm2
        gstats.append(dict(
            r=ri,
            yr_frob2=yr_frob2,
            yr_trace=float(np.trace(G_wc)),
            sum_g2=float(np.sum(g2)),
            cancel_ratio=float(np.sum(g2) / max(yr_frob2, 1e-16)),
            gram_cond=float(eig_g[-1] / max(eig_g[0], 1e-16)),
            w_frob2=float(np.sum(wr * wr)),
            bennett_schur=float(np.sum(H_schur[ri]) * (STEP ** 2 / 12.0) * 1e6),
            bennett_raw=float(np.sum(H_raw[ri]) * (STEP ** 2 / 12.0) * 1e6),
        ))
    return th, u_rec, H_raw, H_schur, g2_all, gstats


def verify_finite_diff(M, u, w, edges):
    th, u_rec, H_raw, H_schur, g2, _ = compute_curvatures_streaming(u, w, edges)
    Y0 = build_Y(u_rec, w)
    e2_0, f0, _ = eval_e2_and_gY(M, Y0, need_grad=False)
    flat_idx = np.argsort(H_schur.ravel())[-6:]
    eps = 1e-4
    ratios_raw, ratios_schur = [], []
    for idx in flat_idx:
        ri, bi, ki = np.unravel_index(idx, H_schur.shape)
        P0_r = pack_u_group(u_rec[ri])
        Yr0 = Y0[ri]
        def eval_one(delta, opt_w=False):
            th_r = th[ri].copy()
            th_r[bi, ki] += delta
            ur, _ = forward_u_group(th_r, edges, need_du=False)
            Pr = pack_u_group(ur)
            if not opt_w:
                Yr_new = w[ri].T @ Pr
            else:
                Gr = Pr @ Pr.T
                W_opt = np.linalg.solve(Gr + 1e-14 * np.eye(len(ur)), Pr @ Yr0.T)
                Yr_new = W_opt.T @ Pr
            Yn = Y0.copy()
            Yn[ri] = Yr_new
            _, fn, _ = eval_e2_and_gY(M, Yn, need_grad=False)
            return fn
        fp = eval_one(+eps, False); fm = eval_one(-eps, False)
        c_raw = (fp + fm - 2.0 * f0) / (2.0 * eps * eps)
        fps = eval_one(+eps, True); fms = eval_one(-eps, True)
        c_sch = (fps + fms - 2.0 * f0) / (2.0 * eps * eps)
        ratios_raw.append(round(c_raw / max(H_raw[ri, bi, ki], 1e-20), 4))
        ratios_schur.append(round(c_sch / max(H_schur[ri, bi, ki], 1e-20), 4))
    return dict(e2_0_mHa=round(e2_0, 6), raw_emp_over_pred=ratios_raw, schur_emp_over_pred=ratios_schur)


def cpu_covariance_refit(M, u: np.ndarray, w: np.ndarray, ns: int = 12):
    """Exact CPU alternating rank-C PSD W refit (same math as chemistry.covariance, low RAM!)."""
    r, b, c = w.shape
    L_list = []
    Q_list = []
    for ri in range(r):
        Pr = pack_u_group(u[ri])
        Gr = Pr @ Pr.T
        Lr = np.linalg.cholesky(Gr + 1e-13 * np.eye(b))
        Qr = solve_triangular(Lr, Pr, lower=True, check_finite=False)  # (b, D)
        L_list.append(Lr)
        Q_list.append(Qr)
    Q_all = np.vstack(Q_list)  # (r*b, D) ~ 38 MB
    # corr[ri, rj] = Q_ri @ Q_rj^T
    corr = (Q_all @ Q_all.T).reshape(r, b, r, b).transpose(0, 2, 1, 3)
    # target[ri] = Q_ri @ M @ Q_ri^T  (streamed by blocks of M!)
    QM = np.zeros_like(Q_all)
    blk = 384
    for i0 in range(0, D, blk):
        i1 = min(D, i0 + blk)
        QM += Q_all[:, i0:i1] @ M[i0:i1, :]
    target = np.empty((r, b, b), dtype=np.float64)
    for ri in range(r):
        target[ri] = QM[ri * b:(ri + 1) * b] @ Q_list[ri].T
        target[ri] = 0.5 * (target[ri] + target[ri].T)
    del Q_all, QM, Q_list
    gc.collect()

    x = np.stack([L_list[ri].T @ w[ri] for ri in range(r)])  # (r, b, c)
    def best_psd(S):
        d, v = np.linalg.eigh(0.5 * (S + S.T))
        return v[:, -c:] * np.sqrt(np.maximum(d[-c:], 0.0))[None, :]

    a = np.einsum("ijab,jbc->ijac", corr, x, optimize=True)
    for _ in range(ns):
        for ri in range(r):
            # sum_{rj != ri} corr[ri, rj] x[rj] x[rj]^T corr[ri, rj]^T
            y = a[ri].transpose(1, 0, 2).reshape(b, r * c)
            S = target[ri] + (x[ri] @ x[ri].T) - (y @ y.T)
            x[ri] = best_psd(S)
            a[:, ri] = np.einsum("iab,bc->iac", corr[:, ri], x[ri])
    w_new = np.stack([solve_triangular(L_list[ri].T, x[ri], lower=False, check_finite=False) for ri in range(r)])
    return w_new


def analyze_135_snapshots(tag: str, M):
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
    rows = []
    for st, th, w, active in snaps:
        r, b, c = w.shape
        _, u, H_raw, H_schur, g2_all, gstats = compute_curvatures_streaming(None, w, edges, th)
        Y = build_Y(u, w)
        e2, err2, gY = eval_e2_and_gY(M, Y, need_grad=True)
        # Compute exact gradient on angles and W per group
        g_th = np.empty((r, b, 75), dtype=np.float64)
        gW_norm2 = 0.0
        for ri in range(r):
            Pr = pack_u_group(u[ri])
            gWr = Pr @ gY[ri].T
            gW_norm2 += float(np.sum(gWr * gWr))
            gPr = w[ri] @ gY[ri]  # (b, D)
            _, dur = forward_u_group(th[ri], edges, need_du=True)
            S = np.zeros((b, N, N), dtype=np.float64)
            S[:, I_IDX, J_IDX] = gPr / SCALE[None, :]
            S[:, J_IDX, I_IDX] = gPr / SCALE[None, :]
            gu = 2.0 * np.einsum("bij,bj->bi", S, u[ri])
            g_th[ri] = np.einsum("bkn,bn->bk", dur, gu)
        del Y, gY

        locked = ~active
        free_gnorm = float(np.linalg.norm(g_th[active])) if active.any() else 0.0
        # Quadratic lower-bound estimate of unrelaxed continuous error on free angles:
        # F(th + d) ~ F + g d + H d^2 -> delta_F = -g^2 / (4 H)
        if active.any():
            h_safe = np.maximum(H_schur[active], 1e-10)
            est_free_relax = float(np.sum((g_th[active] ** 2) / (4.0 * h_safe)) * 1e6)
            # Also clip per-angle Newton step to |d| <= STEP to avoid ill-conditioned division
            d_clip = np.clip(-g_th[active] / (2.0 * h_safe), -STEP, STEP)
            est_free_relax_clipped = float(np.sum(-(g_th[active] * d_clip + H_schur[active] * d_clip * d_clip)) * 1e6)
        else:
            est_free_relax = est_free_relax_clipped = 0.0

        # Check W-only refit at stage 150, 200, 240
        if st in (150, 200, 240):
            w_opt = cpu_covariance_refit(M, u, w, ns=12)
            Y_opt = build_Y(u, w_opt)
            e2_wopt, _, _ = eval_e2_and_gY(M, Y_opt, need_grad=False)
            del Y_opt
        else:
            e2_wopt = None

        rows.append(dict(
            stage=st,
            n_locked=int(locked.sum()),
            e2_mHa=round(e2, 4),
            e2_sq_mHa2=round(e2 * e2, 2),
            e2_wopt_mHa=round(e2_wopt, 4) if e2_wopt is not None else None,
            wopt_gain_mHa2=round(e2 * e2 - e2_wopt * e2_wopt, 2) if e2_wopt is not None else None,
            B_sch_tot=round(float(np.sum(H_schur) * var_step * 1e6), 1),
            B_sch_rem=round(float(np.sum(H_schur[active]) * var_step * 1e6), 1),
            free_gnorm=round(free_gnorm, 6),
            w_gnorm=round(math.sqrt(gW_norm2), 6),
            est_relax_mHa2=round(est_free_relax, 2),
            est_relax_clip_mHa2=round(est_free_relax_clipped, 2),
        ))
    return rows


def main():
    M = load_M()
    # Check exact M Frobenius norm and top eigenvalues
    m_frob2 = 0.0
    for i0 in range(0, D, 384):
        blk = M[i0:min(D, i0 + 384), :]
        m_frob2 += float(np.sum(blk * blk))
    print(f"||M||_F^2 = {m_frob2:.4f} Ha^2 (||M||_F = {math.sqrt(m_frob2):.4f} Ha) | RSS={peak_rss_mb():.1f} MB", flush=True)

    # 1. Finite diff check
    with np.load(R135 / "inputs" / "24_63_24.npz", allow_pickle=False) as z:
        u24, w24 = z["U"].astype(np.float64), z["W"].astype(np.float64)
    ed24 = np.array(json.loads((R135 / "runs" / "24_63_24.tree.json").read_text())["edges"], dtype=np.int64)
    fd = verify_finite_diff(M, u24, w24, ed24)
    print("Finite-diff verification:", fd, flush=True)

    # 2. Cross-shape exact summary + immediate rounding + group energy distribution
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
    print("\n=== EXACT CROSS-SHAPE METRICS & GROUP ENERGY CONCENTRATION ===", flush=True)
    print(f"{'Label':20s} {'e2':>7s} {'e2^2':>6s} {'B_sch':>7s} {'Abs%':>5s} {'SumG2':>6s} {'SumYr2':>7s} {'GrpMax%':>7s} {'RndFixW':>8s} {'RndLinW':>8s} {'Wopt_e2':>8s}", flush=True)
    shape_data = {}
    for lbl, pth, tpth, is_q in targets:
        with np.load(pth, allow_pickle=False) as z:
            w = z["W"].astype(np.float64)
            r, b, c = w.shape
            if is_q:
                edges = z["tree_edges"].astype(np.int64)
                th = (z["angle_words"][N:].astype(np.int64).reshape(r, b, 75) * STEP).astype(np.float64)
                u = forward_u_all(th, edges)
            else:
                u = z["U"].astype(np.float64)
                u /= np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-20)
                if tpth.suffix == ".json":
                    edges = np.array(json.loads(tpth.read_text())["edges"], dtype=np.int64)
                else:
                    edges = np.load(tpth).astype(np.int64)
                th = angles_from_u(u, edges)
        Y = build_Y(u, w)
        e2, _, _ = eval_e2_and_gY(M, Y, need_grad=False)
        del Y
        _, u_rec, H_raw, H_schur, g2_all, gstats = compute_curvatures_streaming(u, w, edges, th)
        var_step = (STEP ** 2) / 12.0
        b_sch = float(np.sum(H_schur) * var_step * 1e6)
        b_raw = float(np.sum(H_raw) * var_step * 1e6)
        sum_g2 = float(sum(x["sum_g2"] for x in gstats))
        sum_yr2 = float(sum(x["yr_frob2"] for x in gstats))
        grp_b = np.array([x["bennett_schur"] for x in gstats])
        grp_max_pct = 100.0 * float(grp_b.max() / max(grp_b.sum(), 1e-12))

        rnd_fix = rnd_lin = wopt_e2 = None
        if not is_q:
            th_q = np.rint(th / STEP) * STEP
            u_q = forward_u_all(th_q, edges)
            Yq_fix = build_Y(u_q, w)
            rnd_fix, _, _ = eval_e2_and_gY(M, Yq_fix, need_grad=False)
            del Yq_fix
            w_lin = np.empty_like(w)
            for ri in range(r):
                P0 = pack_u_group(u_rec[ri])
                Pq = pack_u_group(u_q[ri])
                Gr = Pq @ Pq.T
                w_lin[ri] = np.linalg.solve(Gr + 1e-13 * np.eye(b), Pq @ (P0.T @ w[ri]))
            Yq_lin = build_Y(u_q, w_lin)
            rnd_lin, _, _ = eval_e2_and_gY(M, Yq_lin, need_grad=False)
            del Yq_lin
        elif lbl in ("24_63_24_q7_135", "26_63_20_q7_135", "24_63_22_q7_135"):
            w_opt = cpu_covariance_refit(M, u_rec, w, ns=20)
            Yw = build_Y(u_rec, w_opt)
            wopt_e2, _, _ = eval_e2_and_gY(M, Yw, need_grad=False)
            del Yw

        shape_data[lbl] = dict(
            shape=[r, b, c], e2_mHa=round(e2, 4), e2_sq=round(e2 * e2, 2),
            B_raw=round(b_raw, 1), B_sch=round(b_sch, 1),
            absorb_pct=round(100.0 * (1.0 - b_sch / b_raw), 2),
            sum_g2=round(sum_g2, 3), sum_yr2=round(sum_yr2, 3),
            inter_grp_ratio=round(sum_yr2 / m_frob2, 4),
            intra_grp_cancel=round(sum_g2 / sum_yr2, 4),
            grp_max_pct=round(grp_max_pct, 2),
            grp_bennett_sorted=[round(float(x), 1) for x in np.sort(grp_b)[::-1][:8]],
            grp_yr2_sorted=[round(float(x["yr_frob2"]), 2) for x in sorted(gstats, key=lambda z: -z["yr_frob2"])[:8]],
            rnd_fix_mHa=round(rnd_fix, 2) if rnd_fix is not None else None,
            rnd_lin_mHa=round(rnd_lin, 2) if rnd_lin is not None else None,
            wopt_e2_mHa=round(wopt_e2, 4) if wopt_e2 is not None else None,
        )
        print(
            f"{lbl:20s} {e2:7.3f} {e2*e2:6.1f} {b_sch:7.1f} {100*(1-b_sch/b_raw):5.1f} {sum_g2:6.2f} {sum_yr2:7.2f} "
            f"{grp_max_pct:7.1f} {str(round(rnd_fix,1)) if rnd_fix else '-':>8s} "
            f"{str(round(rnd_lin,1)) if rnd_lin else '-':>8s} {str(round(wopt_e2,4)) if wopt_e2 else '-':>8s}",
            flush=True,
        )

    # 3. Exact #135 mid-lock snapshots
    snap_data = {}
    for tag in ("24_63_24", "26_63_20", "24_63_22"):
        print(f"\n=== EXACT #135 SNAPSHOT AUTOPSY: {tag} ===", flush=True)
        rows = analyze_135_snapshots(tag, M)
        snap_data[tag] = rows
        print(f"{'Stg':>3s} {'Locked':>7s} {'e2':>7s} {'e2^2':>6s} {'Wopt_e2':>8s} {'Wgain':>6s} {'B_tot':>7s} {'B_rem':>7s} {'|g_fr|':>9s} {'|g_W|':>9s} {'RlxClp':>7s}", flush=True)
        for x in rows:
            print(
                f"{x['stage']:3d} {x['n_locked']:7d} {x['e2_mHa']:7.4f} {x['e2_sq_mHa2']:6.1f} "
                f"{str(x['e2_wopt_mHa']) if x['e2_wopt_mHa'] else '-':>8s} "
                f"{str(x['wopt_gain_mHa2']) if x['wopt_gain_mHa2'] is not None else '-':>6s} "
                f"{x['B_sch_tot']:7.1f} {x['B_sch_rem']:7.1f} {x['free_gnorm']:9.6f} {x['w_gnorm']:9.6f} {x['est_relax_clip_mHa2']:7.2f}",
                flush=True,
            )

    res = dict(
        M_frob2=round(m_frob2, 4),
        fd_check=fd,
        shapes=shape_data,
        snapshots=snap_data,
        peak_rss_mb=round(peak_rss_mb(), 2),
    )
    (OUT / "phase1b_deep_autopsy.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"\nSaved phase1b_deep_autopsy.json | Peak RSS = {peak_rss_mb():.1f} MB", flush=True)


if __name__ == "__main__":
    main()
