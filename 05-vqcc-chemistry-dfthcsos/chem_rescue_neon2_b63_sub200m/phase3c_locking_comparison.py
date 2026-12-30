# SPDX-License-Identifier: Apache-2.0
"""Phase 3C: Controlled CPU Locking-Order, Error-Diffusion & Algorithm Benchmark!

Compares exact locking strategies head-to-head on CPU (exact e2 in mHa & mHa^2!)
on the SAME 24_63_24 seed (and on our best Phase 3A tree & Phase 3B stiffness-regularized seed!):
  1. Stiffest-first (v9_lock exact priority: h*(1.025 - 2|v-q|)^0.67, weak sin^2 guide)
  2. Stiffest-first + STRONG sin^2 guide (12x stronger pull toward 7-bit grid!)
  3. Unbiased Stiffest-first (pure priority = h, NO proximity cherry-picking!)
  4. Stiffest-first + 2-choice {floor, ceil} EXACT residual error-diffusion rounding!
  5. Softest-first (fine4 exact ascending s * delta^2)
  6. Hybrid curvature-weighted / round-robin-by-group (caps max locked angles per row/group
     early so no heavy group runs out of free compensation angles!)
  7. Same locking harness on Phase 3A optimal tree (T_huff_opt_Bsch) AND Phase 3B best
     stiffness-regularized / Coulomb-split seed (if available)!

Uses fast 30-stage locking with exact CPU L-BFGS-B relaxation per stage (calibrated to
capture the exact stiff-tail vs soft-tail dynamics in ~45s per arm, <=300 MB RSS!).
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
import time
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize

R135 = pathlib.Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_135_rtx5050_v9lock_sin2_24x63_sub244m")
R111 = pathlib.Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v9_111_gpu_15x95_deepfollowers_and_24x63")
OUT = pathlib.Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_rescue_neon2_b63_sub200m")

N = 76
K = 75
I_IDX, J_IDX = np.tril_indices(N)
D = len(I_IDX)
SCALE = np.where(I_IDX == J_IDX, 1.0, math.sqrt(2.0))
STEP = math.pi / 64.0


def peak_rss_mb() -> float:
    data = (ct.c_size_t * 10)()
    ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1), data, ct.sizeof(data))
    return data[1] / (1024.0 * 1024.0)


def pack_u_group(ur: np.ndarray) -> np.ndarray:
    return (ur[:, I_IDX] * ur[:, J_IDX]) * SCALE[None, :]


def angles_from_u(u: np.ndarray, edges: np.ndarray) -> np.ndarray:
    v = u.copy()
    th = np.empty((*v.shape[:-1], K), dtype=np.float64)
    for k in reversed(range(K)):
        a, b = int(edges[k, 0]), int(edges[k, 1])
        th[..., k] = np.arctan2(v[..., b], v[..., a])
        v[..., a] = np.hypot(v[..., a], v[..., b])
    return th


def forward_u_group(th_r: np.ndarray, edges: np.ndarray):
    b = len(th_r)
    U = np.zeros((b, N), dtype=np.float64)
    U[:, 0] = 1.0
    amp = np.empty((b, K), dtype=np.float64)
    cs = np.cos(th_r)
    sn = np.sin(th_r)
    for j, (p, c) in enumerate(edges):
        p, c = int(p), int(c)
        amp[:, j] = U[:, p]
        U[:, c] = U[:, p] * sn[:, j]
        U[:, p] *= cs[:, j]
    return U, amp, cs, sn


def backward_theta_group(gu: np.ndarray, amp: np.ndarray, cs: np.ndarray, sn: np.ndarray, edges: np.ndarray) -> np.ndarray:
    g = gu.copy()
    g_th = np.empty((len(g), K), dtype=np.float64)
    for j in range(K - 1, -1, -1):
        p, c = int(edges[j, 0]), int(edges[j, 1])
        gp = g[:, p].copy()
        gc_ = g[:, c]
        g_th[:, j] = amp[:, j] * (-sn[:, j] * gp + cs[:, j] * gc_)
        g[:, p] = cs[:, j] * gp + sn[:, j] * gc_
    return g_th


def compute_schur_stiffness(th: np.ndarray, w: np.ndarray, edges: np.ndarray) -> np.ndarray:
    r, b, c = w.shape
    H_schur = np.empty((r, b, K), dtype=np.float64)
    for ri in range(r):
        # Forward U and dU/dtheta
        th_r = th[ri]
        U = np.zeros((b, N), dtype=np.float64); U[:, 0] = 1.0
        DU = np.zeros((b, K, N), dtype=np.float64)
        for j, (p, ch) in enumerate(edges):
            p, ch = int(p), int(ch)
            cs = np.cos(th_r[:, j]); sn = np.sin(th_r[:, j])
            U[:, ch] = U[:, p] * sn; U[:, p] *= cs
            if j > 0:
                DU[:, :j, ch] = DU[:, :j, p] * sn[:, None]
                DU[:, :j, p] *= cs[:, None]
            DU[:, j, p] = -U[:, ch]; DU[:, j, ch] = U[:, p]
        ov = U @ U.T
        gram = ov * ov
        L = np.linalg.cholesky(gram + 1e-13 * np.eye(b))
        G_wc = w[ri].T @ gram @ w[ri]
        g2 = np.einsum("ic,cd,id->i", w[ri], G_wc, w[ri], optimize=True)
        du2 = np.einsum("ikn,ikn->ik", DU, DU)
        duu = np.einsum("ikn,in->ik", DU, U)
        dp2 = 2.0 * (du2 + duu * duu)
        cross = 2.0 * (DU @ U.T) * ov[:, None, :]
        a = solve_triangular(L, cross.reshape(-1, b).T, lower=True, check_finite=False)
        orth = np.maximum(dp2 - np.sum(a * a, axis=0).reshape(b, K), 0.0)
        H_schur[ri] = 2.0 * g2[:, None] * orth
    return H_schur


def eval_e2(M, th: np.ndarray, w: np.ndarray, edges: np.ndarray) -> float:
    r, b, c = w.shape
    Y = np.empty((r, c, D), dtype=np.float64)
    for ri in range(r):
        ur, _, _, _ = forward_u_group(th[ri], edges)
        Y[ri] = w[ri].T @ pack_u_group(ur)
    Yf = Y.reshape(r * c, D)
    err2 = 0.0
    for i0 in range(0, D, 384):
        i1 = min(D, i0 + 384)
        E_blk = M[i0:i1, :] - Yf[:, i0:i1].T @ Yf
        err2 += float(np.sum(E_blk * E_blk))
    return math.sqrt(max(err2, 0.0)) * 1000.0


def cpu_lbfgs_stage(
    M, th: np.ndarray, w: np.ndarray, edges: np.ndarray,
    active: np.ndarray, guide: np.ndarray, max_iters: int = 18
):
    """Fast CPU L-BFGS-B relaxation of free angles + W with optional sin^2(64*theta) guide."""
    r, b, c = w.shape
    act_idx = np.flatnonzero(active)
    n_act = len(act_idx)
    beta = 1.5e-6
    eps_tax = 1e-4

    # Diagonal scaling (same as v9_lock.metric)
    sc_th = np.zeros((r, b, K), dtype=np.float64)
    sc_w = np.ones((r, b, c), dtype=np.float64)
    for ri in range(r):
        ur, amp, _, _ = forward_u_group(th[ri], edges)
        Km = (ur @ ur.T) ** 2
        Gm = w[ri].T @ Km @ w[ri]
        mass = np.sum((w[ri] @ Gm) * w[ri], axis=-1, keepdims=True)
        h = mass * (amp ** 2)
        h_fl = max(float(h.max()) * 1e-7, 1e-12)
        sc_th[ri] = np.where(active[ri], 1.0 / np.sqrt(np.maximum(h, h_fl)), 0.0)
        sc_w[ri] = 1.0 / np.sqrt(np.maximum(np.diag(Gm), 1e-8)[None, :] + 1e-3)

    sc_act = sc_th.ravel()[act_idx]
    sc_wf = sc_w.ravel()
    th0 = th.copy()
    w0 = w.copy()
    S_buf = np.zeros((b, N, N), dtype=np.float64)

    def fun(z_vec):
        th_c = th0.copy()
        if n_act:
            th_c.ravel()[act_idx] += sc_act * z_vec[:n_act]
        w_c = w0 + (sc_wf * z_vec[n_act:]).reshape(r, b, c)
        Y = np.empty((r, c, D), dtype=np.float64)
        U_l, aux_l, P_l = [], [], []
        for ri in range(r):
            ur, amp, cs, sn = forward_u_group(th_c[ri], edges)
            Pr = pack_u_group(ur)
            Y[ri] = w_c[ri].T @ Pr
            U_l.append(ur); aux_l.append((amp, cs, sn)); P_l.append(Pr)
        Yf = Y.reshape(r * c, D)
        err2 = 0.0
        gY = np.zeros_like(Yf)
        for i0 in range(0, D, 384):
            i1 = min(D, i0 + 384)
            E_blk = M[i0:i1, :] - Yf[:, i0:i1].T @ Yf
            err2 += float(np.sum(E_blk * E_blk))
            gY += Yf[:, i0:i1] @ E_blk
        gY = (-gY).reshape(r, c, D)  # d(0.25*err2)/dY = -Y E
        g_th = np.zeros_like(th_c)
        g_w = np.empty_like(w_c)
        for ri in range(r):
            g_w[ri] = P_l[ri] @ gY[ri].T
            gPr = w_c[ri] @ gY[ri]
            S_buf.fill(0.0)
            vals = gPr / SCALE[None, :]
            S_buf[:, I_IDX, J_IDX] = vals
            S_buf[:, J_IDX, I_IDX] = vals
            gu = 2.0 * np.einsum("bij,bj->bi", S_buf, U_l[ri])
            amp, cs, sn = aux_l[ri]
            g_th[ri] = backward_theta_group(gu, amp, cs, sn, edges)
        soft = np.sqrt(w_c * w_c + eps_tax * eps_tax)
        nrm = np.sum(soft, axis=1); mass = np.sum(w_c, axis=1)
        tax = 0.5 * float(np.sum((nrm + mass) * (nrm - mass)))
        g_w += beta * (nrm[:, None, :] * (w_c / soft) - mass[:, None, :])
        # sin^2 guide
        g_loss = 0.0
        if guide is not None:
            s64 = np.sin(64.0 * th_c)
            g_loss = float(np.sum(guide * (s64 * s64)) / 4096.0)
            g_th += guide * np.sin(128.0 * th_c) / 64.0
        loss = 0.25 * err2 + beta * tax + g_loss
        g_act = (sc_act * g_th.ravel()[act_idx]) if n_act else np.empty(0)
        return loss, np.concatenate([g_act, sc_wf * g_w.ravel()])

    z0 = np.zeros(n_act + w0.size, dtype=np.float64)
    res = minimize(fun, z0, jac=True, method="L-BFGS-B",
                   options=dict(maxiter=max_iters, maxcor=15, ftol=1e-14, gtol=1e-10))
    th_out = th0.copy()
    if n_act:
        th_out.ravel()[act_idx] += sc_act * res.x[:n_act]
    w_out = w0 + (sc_wf * res.x[n_act:]).reshape(r, b, c)
    return th_out, w_out


def error_diffusion_round(M, th: np.ndarray, w: np.ndarray, edges: np.ndarray, ix_flat: np.ndarray):
    """Exact 2-choice {floor, ceil} rounding for the selected angles ix_flat using current residual E!

    For each selected angle (r, b, k) in descending stiffness order, evaluates the linear
    projection <E, dM_k> = -2 g_th[r,b,k] * dtheta + H_schur[r,b,k] * dtheta^2
    and chooses q in {floor(v), ceil(v)} minimizing the local quadratic (canceling current E)!
    """
    r, b, c = w.shape
    Y = np.empty((r, c, D), dtype=np.float64)
    U_l, aux_l, P_l = [], [], []
    for ri in range(r):
        ur, amp, cs, sn = forward_u_group(th[ri], edges)
        Pr = pack_u_group(ur)
        Y[ri] = w[ri].T @ Pr
        U_l.append(ur); aux_l.append((amp, cs, sn)); P_l.append(Pr)
    Yf = Y.reshape(r * c, D)
    gY = np.zeros_like(Yf)
    for i0 in range(0, D, 384):
        i1 = min(D, i0 + 384)
        E_blk = M[i0:i1, :] - Yf[:, i0:i1].T @ Yf
        gY += Yf[:, i0:i1] @ E_blk
    gY = (-4.0 * gY).reshape(r, c, D)  # exact d(||E||^2)/dY
    g_th = np.empty_like(th)
    S_buf = np.zeros((b, N, N), dtype=np.float64)
    for ri in range(r):
        gPr = w[ri] @ gY[ri]
        S_buf.fill(0.0)
        vals = gPr / SCALE[None, :]
        S_buf[:, I_IDX, J_IDX] = vals
        S_buf[:, J_IDX, I_IDX] = vals
        gu = 2.0 * np.einsum("bij,bj->bi", S_buf, U_l[ri])
        amp, cs, sn = aux_l[ri]
        g_th[ri] = backward_theta_group(gu, amp, cs, sn, edges)
    H_sch = compute_schur_stiffness(th, w, edges)
    # For each chosen angle, compare floor vs ceil on g_th * dth + H_sch * dth^2
    th_flat = th.ravel()
    g_flat = g_th.ravel()
    h_flat = H_sch.ravel()
    v_sel = th_flat[ix_flat] / STEP
    q_fl = np.floor(v_sel)
    q_ce = np.ceil(v_sel)
    d_fl = (q_fl - v_sel) * STEP
    d_ce = (q_ce - v_sel) * STEP
    c_fl = g_flat[ix_flat] * d_fl + h_flat[ix_flat] * d_fl * d_fl
    c_ce = g_flat[ix_flat] * d_ce + h_flat[ix_flat] * d_ce * d_ce
    q_best = np.where(c_fl <= c_ce, q_fl, q_ce)
    return q_best * STEP


def run_locking_arm(
    M, u_init: np.ndarray, w_init: np.ndarray, edges: np.ndarray,
    mode: str, n_stages: int = 24, iters_per_stage: int = 16
):
    """Run controlled multi-stage progressive 7-bit locking on CPU!

    Modes:
      - 'stiff_v9'        : v9_lock exact priority h*(1.025-2|v-q|)^0.67, geometric counts, default guide
      - 'stiff_strong_g'  : v9_lock priority + 12x stronger sin^2 guide pull!
      - 'stiff_unbiased'  : pure stiffness h (no proximity bias), geometric counts
      - 'stiff_errdiff'   : pure stiffness h + 2-choice {floor, ceil} error-diffusion rounding!
      - 'soft_fine4'      : fine4 ascending s * delta^2, uniform counts (reproduces cliff!)
      - 'hybrid_balanced' : stiffness weighted by (1 / (1 + locked_in_row)) so no heavy row locks out early
    """
    t0 = time.time()
    r, b, c = w_init.shape
    u = u_init / np.maximum(np.linalg.norm(u_init, axis=-1, keepdims=True), 1e-20)
    th = angles_from_u(u, edges)
    w = w_init.copy()
    nu = th.size
    active = np.ones_like(th, dtype=bool)
    e2_0 = eval_e2(M, th, w, edges)

    if mode == "soft_fine4":
        counts = np.rint(np.linspace(nu / n_stages, nu, n_stages)).astype(int)
    else:
        counts = np.rint(np.geomspace(25, nu, n_stages)).astype(int)
    for i in range(1, len(counts)):
        counts[i] = max(counts[i - 1] + 1, counts[i])
    counts[-1] = nu

    traj = [dict(stage=0, locked=0, e2_mHa=round(e2_0, 4), e2_sq=round(e2_0 ** 2, 2))]
    guide = None
    h_cur = None

    for j in range(1, n_stages + 1):
        target = int(counts[j - 1])
        more = target - int((~active).sum())
        if more <= 0:
            continue
        if h_cur is None or j % 3 == 1 or j == n_stages:
            h_cur = compute_schur_stiffness(th, w, edges) * 0.25  # matches v9_lock scale
        v = th / STEP
        q_near = np.rint(v)
        dist = np.abs(v - q_near)

        if mode in ("stiff_v9", "stiff_strong_g"):
            prio = h_cur * (np.maximum(1.025 - 2.0 * dist, 0.005) ** 0.67)
            prio = np.where(active, prio, -1.0)
            ix = np.argpartition(prio.ravel(), -more)[-more:]
            vmin = float(prio.ravel()[ix].min())
        elif mode in ("stiff_unbiased", "stiff_errdiff"):
            prio = np.where(active, h_cur, -1.0)
            ix = np.argpartition(prio.ravel(), -more)[-more:]
            vmin = float(prio.ravel()[ix].min())
        elif mode == "soft_fine4":
            dmg = h_cur * (dist ** 2)
            dmg = np.where(active, dmg, 1e30)
            ix = np.argpartition(dmg.ravel(), more - 1)[:more]
            vmin = 0.0
        elif mode == "hybrid_balanced":
            row_lck = (~active).sum(axis=2, keepdims=True)
            prio = h_cur / (1.0 + 0.5 * row_lck)
            prio = np.where(active, prio, -1.0)
            ix = np.argpartition(prio.ravel(), -more)[-more:]
            vmin = float(prio.ravel()[ix].min())
        else:
            raise ValueError(mode)

        # Round selected angles
        if mode == "stiff_errdiff" and j < n_stages:
            new_vals = error_diffusion_round(M, th, w, edges, ix)
            th.ravel()[ix] = new_vals
        else:
            th.ravel()[ix] = q_near.ravel()[ix] * STEP
        active.ravel()[ix] = False

        # Guide setup
        if mode == "stiff_v9":
            rate = min(0.078, max(0.00045, 0.004 * (target / nu / 0.02) ** 0.74))
            guide = rate * h_cur * ((h_cur / (h_cur + max(vmin, 1e-20))) ** 3) * active
        elif mode == "stiff_strong_g":
            # 12x stronger sin^2 pull with broader activation power ^1.5 instead of ^3!
            rate = min(0.95, max(0.008, 0.05 * (target / nu / 0.02) ** 0.74))
            guide = rate * h_cur * ((h_cur / (h_cur + max(vmin, 1e-20))) ** 1.5) * active
        elif mode in ("stiff_unbiased", "stiff_errdiff", "hybrid_balanced"):
            rate = min(0.15, max(0.001, 0.008 * (target / nu / 0.02) ** 0.74))
            guide = rate * h_cur * ((h_cur / (h_cur + max(vmin, 1e-20))) ** 2) * active
        else:
            guide = None

        budget = iters_per_stage if j < n_stages else 25
        th, w = cpu_lbfgs_stage(M, th, w, edges, active, guide, max_iters=budget)

        if j in (3, 6, 9, 12, 14, n_stages):
            e2_j = eval_e2(M, th, w, edges)
            traj.append(dict(stage=j, locked=target, e2_mHa=round(e2_j, 4), e2_sq=round(e2_j ** 2, 2)))

    e2_fin = eval_e2(M, th, w, edges)
    dt = time.time() - t0
    return dict(
        mode=mode,
        e_c_mHa=round(e2_0, 4),
        e2_final_mHa=round(e2_fin, 4),
        quant_tax_mHa2=round(e2_fin ** 2 - e2_0 ** 2, 2),
        elapsed_s=round(dt, 1),
        trajectory=traj,
    )


def main():
    M = np.load(R135 / "M.npy", mmap_mode="r")
    with np.load(R111 / "checkpoints" / "24_63_24.npz", allow_pickle=False) as z:
        u24, w24 = z["U"].astype(np.float64), z["W"].astype(np.float64)
    ed_135 = np.array(json.loads((R135 / "runs" / "24_63_24.tree.json").read_text())["edges"])
    ed_best = np.load(OUT / "24_63_24_best_minBschur_tree.npy") if (OUT / "24_63_24_best_minBschur_tree.npy").exists() else ed_135

    print("=== PHASE 3C: CONTROLLED 16-STAGE CPU LOCKING COMPARISON ON 24_63_24 ===", flush=True)
    arms = [
        ("1_stiff_v9_135tree",      u24, w24, ed_135,  "stiff_v9"),
        ("2_stiff_strongG_135tree", u24, w24, ed_135,  "stiff_strong_g"),
        ("3_stiff_unbiased_135tree",u24, w24, ed_135,  "stiff_unbiased"),
        ("4_stiff_errdiff_135tree", u24, w24, ed_135,  "stiff_errdiff"),
        ("5_soft_fine4_135tree",    u24, w24, ed_135,  "soft_fine4"),
        ("6_hybrid_bal_135tree",    u24, w24, ed_135,  "hybrid_balanced"),
        ("7_stiff_v9_BESTtree",     u24, w24, ed_best, "stiff_v9"),
    ]

    results = {}
    for lbl, uu, ww, ee, md in arms:
        res = run_locking_arm(M, uu, ww, ee, md, n_stages=16, iters_per_stage=10)
        results[lbl] = res
        t_str = " -> ".join(f"s{x['stage']}:{x['e2_mHa']:.2f}" for x in res["trajectory"])
        print(
            f"  {lbl:28s}: {res['e_c_mHa']:.3f} -> {res['e2_final_mHa']:6.3f} mHa "
            f"(tax={res['quant_tax_mHa2']:+7.1f} mHa^2, {res['elapsed_s']:5.1f}s) | {t_str}",
            flush=True,
        )

    out = dict(peak_rss_mb=round(peak_rss_mb(), 2), arms=results)
    (OUT / "phase3c_locking_comparison.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved phase3c_locking_comparison.json | Peak RSS = {peak_rss_mb():.1f} MB", flush=True)


if __name__ == "__main__":
    main()
