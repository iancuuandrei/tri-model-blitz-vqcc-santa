# SPDX-License-Identifier: Apache-2.0
"""Phase 1C: Exact Cliff Mechanism Test & Unrelaxed Free-Angle Test on #135 Snapshots.

1. Full 26_63_20 trajectory from #135 events.jsonl with StageLM milestones highlighted.
2. Per-row lock-density histogram at stages 50, 100, 150, 200.
3. Direct CPU L-BFGS + exact W-refit relaxation test on #135's frozen-mask snapshots
   (24_63_24_100, 24_63_24_150, 26_63_20_100, 26_63_20_150): tests whether #135
   under-relaxed free angles (leaving recoverable mHa^2) vs hit a genuine frozen-angle floor!
4. Exact per-row & per-edge leverage audit of 26_63_20_repair_snap & 24_63_24_repair_snap,
   plus full rank-B PSD projector-span floor (upper C=63 vs actual C=20/24).

CPU-only, single-threaded, <=280 MB RSS.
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
import time
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize

R135 = pathlib.Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_135_rtx5050_v9lock_sin2_24x63_sub244m")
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


def forward_u_group(th_r: np.ndarray, edges: np.ndarray):
    b = len(th_r)
    U = np.zeros((b, N), dtype=np.float64)
    U[:, 0] = 1.0
    amp = np.empty((b, 75), dtype=np.float64)
    cs_arr = np.cos(th_r)
    sn_arr = np.sin(th_r)
    for j, (p, c) in enumerate(edges):
        p, c = int(p), int(c)
        amp[:, j] = U[:, p]
        U[:, c] = U[:, p] * sn_arr[:, j]
        U[:, p] *= cs_arr[:, j]
    return U, amp, cs_arr, sn_arr


def backward_theta_group(gu: np.ndarray, amp: np.ndarray, cs: np.ndarray, sn: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Exact O(B * 75) reverse-mode pull of gradient dF/du -> dF/dtheta!"""
    g = gu.copy()
    g_th = np.empty((len(g), 75), dtype=np.float64)
    for j in range(74, -1, -1):
        p, c = int(edges[j, 0]), int(edges[j, 1])
        gp = g[:, p].copy()
        gc_ = g[:, c]
        g_th[:, j] = amp[:, j] * (-sn[:, j] * gp + cs[:, j] * gc_)
        g[:, p] = cs[:, j] * gp + sn[:, j] * gc_
    return g_th


def eval_fg_theta_w(M, th: np.ndarray, w: np.ndarray, edges: np.ndarray, active: np.ndarray):
    """Exact F = ||M - Y^T Y||_F^2 (in Ha^2) and gradients (g_th masked by active, g_w)."""
    r, b, c = w.shape
    Y = np.empty((r, c, D), dtype=np.float64)
    U_list, aux_list, P_list = [], [], []
    for ri in range(r):
        ur, amp, cs, sn = forward_u_group(th[ri], edges)
        Pr = pack_u_group(ur)
        Y[ri] = w[ri].T @ Pr
        U_list.append(ur)
        aux_list.append((amp, cs, sn))
        P_list.append(Pr)
    Yf = Y.reshape(r * c, D)
    err2 = 0.0
    gY = np.zeros_like(Yf)
    blk = 384
    for i0 in range(0, D, blk):
        i1 = min(D, i0 + blk)
        E_blk = M[i0:i1, :] - (Yf[:, i0:i1].T @ Yf)
        err2 += float(np.sum(E_blk * E_blk))
        gY += Yf[:, i0:i1] @ E_blk
    gY = (-4.0 * gY).reshape(r, c, D)
    g_th = np.zeros_like(th)
    g_w = np.empty_like(w)
    S = np.zeros((b, N, N), dtype=np.float64)
    for ri in range(r):
        g_w[ri] = P_list[ri] @ gY[ri].T
        gPr = w[ri] @ gY[ri]
        S.fill(0.0)
        vals = gPr / SCALE[None, :]
        S[:, I_IDX, J_IDX] = vals
        S[:, J_IDX, I_IDX] = vals
        gu = 2.0 * np.einsum("bij,bj->bi", S, U_list[ri])
        amp, cs, sn = aux_list[ri]
        gt = backward_theta_group(gu, amp, cs, sn, edges)
        g_th[ri] = np.where(active[ri], gt, 0.0)
    return err2, g_th, g_w


def relax_snapshot_cpu(M, snap_path: pathlib.Path, max_iters: int = 80):
    """Run pure unconstrained L-BFGS-B on (free theta, W) with diagonal scaling on CPU."""
    with np.load(snap_path, allow_pickle=False) as z:
        w0 = z["w"].astype(np.float64)
        r, b, c = w0.shape
        th0 = z["theta"].astype(np.float64).reshape(r, b, 75)
        active = z["active"].astype(bool).reshape(r, b, 75)
        edges = z["edges"].astype(np.int64)
        stage = int(z["stage"])

    # Compute diagonal scale once (same as v9_lock.metric)
    sc_th = np.zeros((r, b, 75), dtype=np.float64)
    sc_w = np.ones((r, b, c), dtype=np.float64)
    for ri in range(r):
        ur, amp, _, _ = forward_u_group(th0[ri], edges)
        K = (ur @ ur.T) ** 2
        G = w0[ri].T @ K @ w0[ri]
        mass = np.sum((w0[ri] @ G) * w0[ri], axis=-1, keepdims=True)
        h = 4.0 * mass * (amp ** 2)
        h_floor = max(float(h.max()) * 1e-6, 1e-12)
        sc_th[ri] = np.where(active[ri], 1.0 / np.sqrt(np.maximum(h, h_floor)), 0.0)
        gdiag = np.maximum(np.diag(G), 1e-8)
        sc_w[ri] = 1.0 / np.sqrt(2.0 * gdiag[None, :] + 1e-4)

    act_idx = np.flatnonzero(active)
    n_act = len(act_idx)
    sc_act = sc_th.ravel()[act_idx]
    sc_wf = sc_w.ravel()

    f0, _, _ = eval_fg_theta_w(M, th0, w0, edges, active)
    e2_start = math.sqrt(f0) * 1000.0
    t0 = time.time()

    evals = [0]
    best = [f0]
    def fun(z_vec):
        evals[0] += 1
        th = th0.copy()
        th.ravel()[act_idx] += sc_act * z_vec[:n_act]
        w = w0 + (sc_wf * z_vec[n_act:]).reshape(r, b, c)
        f, gth, gw = eval_fg_theta_w(M, th, w, edges, active)
        if f < best[0]:
            best[0] = f
        grad = np.concatenate([sc_act * gth.ravel()[act_idx], sc_wf * gw.ravel()])
        return f, grad

    z0 = np.zeros(n_act + w0.size, dtype=np.float64)
    res = minimize(fun, z0, jac=True, method="L-BFGS-B",
                   options=dict(maxiter=max_iters, maxcor=20, ftol=1e-15, gtol=1e-12))
    e2_end = math.sqrt(best[0]) * 1000.0
    dt = time.time() - t0
    return dict(
        file=snap_path.name,
        stage=stage,
        n_locked=int((~active).sum()),
        n_free=n_act,
        e2_start_mHa=round(e2_start, 4),
        e2_end_mHa=round(e2_end, 4),
        drop_mHa2=round(e2_start * e2_start - e2_end * e2_end, 2),
        iters=int(res.nit),
        evals=int(evals[0]),
        elapsed_s=round(dt, 1),
        stop=str(res.message),
    )


def psd_rank_floor(M, path: pathlib.Path):
    """Compare optimal rank-C PSD W vs rank-B (full-rank PSD) per group at fixed quantized U!"""
    with np.load(path, allow_pickle=False) as z:
        w = z["W"].astype(np.float64)
        r, b, c = w.shape
        edges = z["tree_edges"].astype(np.int64)
        th = (z["angle_words"][N:].astype(np.int64).reshape(r, b, 75) * STEP).astype(np.float64)
    u = np.empty((r, b, N), dtype=np.float64)
    L_list, Q_list = [], []
    for ri in range(r):
        u[ri], _, _, _ = forward_u_group(th[ri], edges)
        Pr = pack_u_group(u[ri])
        Gr = Pr @ Pr.T
        Lr = np.linalg.cholesky(Gr + 1e-13 * np.eye(b))
        Qr = solve_triangular(Lr, Pr, lower=True, check_finite=False)
        L_list.append(Lr)
        Q_list.append(Qr)

    # Current e2
    Y0 = np.empty((r, c, D), dtype=np.float64)
    for ri in range(r):
        Y0[ri] = w[ri].T @ pack_u_group(u[ri])
    Yf0 = Y0.reshape(r * c, D)
    err0 = 0.0
    for i0 in range(0, D, 384):
        i1 = min(D, i0 + 384)
        E_blk = M[i0:i1, :] - Yf0[:, i0:i1].T @ Yf0
        err0 += float(np.sum(E_blk * E_blk))
    e2_cur = math.sqrt(err0) * 1000.0
    del Y0, Yf0

    Q_all = np.vstack(Q_list)
    corr = (Q_all @ Q_all.T).reshape(r, b, r, b).transpose(0, 2, 1, 3)
    QM = np.zeros_like(Q_all)
    for i0 in range(0, D, 384):
        i1 = min(D, i0 + 384)
        QM += Q_all[:, i0:i1] @ M[i0:i1, :]
    target = np.empty((r, b, b), dtype=np.float64)
    for ri in range(r):
        T = QM[ri * b:(ri + 1) * b] @ Q_list[ri].T
        target[ri] = 0.5 * (T + T.T)

    # Test rank cap = C (actual) and rank cap = B (full PSD in group span!)
    out = dict(file=path.name, shape=[r, b, c], e2_current_mHa=round(e2_cur, 4))
    for cap_name, cap in (("rank_C", c), ("rank_B_full_PSD", b)):
        x = np.zeros((r, b, cap), dtype=np.float64)
        for ri in range(r):
            x0 = L_list[ri].T @ w[ri]
            x[ri, :, :c] = x0
        def best_psd(S):
            d, v = np.linalg.eigh(0.5 * (S + S.T))
            return v[:, -cap:] * np.sqrt(np.maximum(d[-cap:], 0.0))[None, :]
        a = np.einsum("ijab,jbc->ijac", corr, x, optimize=True)
        for _ in range(20):
            for ri in range(r):
                y = a[ri].transpose(1, 0, 2).reshape(b, r * cap)
                S = target[ri] + (x[ri] @ x[ri].T) - (y @ y.T)
                x[ri] = best_psd(S)
                a[:, ri] = np.einsum("iab,bc->iac", corr[:, ri], x[ri])
        # Recompute exact error using Q_list: Y_r = x_r^T Q_r
        Y = np.empty((r, cap, D), dtype=np.float64)
        for ri in range(r):
            Y[ri] = x[ri].T @ Q_list[ri]
        Yf = Y.reshape(r * cap, D)
        err = 0.0
        for i0 in range(0, D, 384):
            i1 = min(D, i0 + 384)
            E_blk = M[i0:i1, :] - Yf[:, i0:i1].T @ Yf
            err += float(np.sum(E_blk * E_blk))
        e2_val = math.sqrt(max(err, 0.0)) * 1000.0
        out[cap_name + "_e2_mHa"] = round(e2_val, 4)
        out[cap_name + "_gain_mHa2"] = round(e2_cur * e2_cur - e2_val * e2_val, 2)
        del Y, Yf, a, x
    del Q_all, QM, Q_list, corr, target
    gc.collect()
    return out


def main():
    # 1. Print full 26_63_20 trajectory from #135 events.jsonl
    ev = [json.loads(l) for l in (R135 / "runs" / "events.jsonl").read_text().splitlines() if l.strip()]
    print("=== FULL 26_63_20 #135 LOCK TRAJECTORY (StageLM at j=1,40,80,120,160,192,216,239) ===", flush=True)
    for r in ev:
        if r.get("tag") == "26_63_20" and r.get("kind") in ("input", "lock"):
            if r["kind"] == "input":
                print(f"  INPUT: e2={r['e2']:.4f} e2^2={r['e2']**2:.2f}")
            else:
                j = r["j"]
                mark = " <--LM" if j in (1, 40, 80, 120, 160, 200, 220, 240) else ""
                print(f"  j={j:3d} locked={r['locked']:6d} e2={r['e2']:7.4f} e2^2={r['e2']**2:6.2f} lm={r['lm']:2d}{mark}")

    # 2. Per-row lock-density histogram at stages 50, 100, 150, 200
    print("\n=== LOCK DENSITY PER ROW (24_63_24 & 26_63_20) ===", flush=True)
    hist_data = {}
    for tag in ("24_63_24", "26_63_20"):
        hist_data[tag] = []
        for st in (50, 100, 150, 200):
            with np.load(R135 / "runs" / f"{tag}_{st}.npz", allow_pickle=False) as z:
                locked = ~z["active"].astype(bool)
            per_row = locked.sum(axis=1)
            rec = dict(
                stage=st,
                total_rows=len(per_row),
                rows_ge1=int((per_row >= 1).sum()),
                rows_ge5=int((per_row >= 5).sum()),
                rows_ge15=int((per_row >= 15).sum()),
                rows_ge30=int((per_row >= 30).sum()),
                max_locked_in_row=int(per_row.max()),
                median_locked_in_row=float(np.median(per_row)),
            )
            hist_data[tag].append(rec)
            print(f"  {tag} j={st:3d}: >=1:{rec['rows_ge1']:4d} >=5:{rec['rows_ge5']:4d} >=15:{rec['rows_ge15']:4d} >=30:{rec['rows_ge30']:4d} max={rec['max_locked_in_row']:2d} med={rec['median_locked_in_row']:.1f}", flush=True)

    M = load_M()

    # 3. Direct CPU continuous relaxation on #135 mid-lock snapshots!
    print("\n=== DIRECT CPU CONTINUOUS RELAXATION TEST ON #135 SNAPSHOTS (80 L-BFGS-B iters on free theta + W) ===", flush=True)
    relax_results = []
    for tag, st in (("24_63_24", 100), ("24_63_24", 150), ("26_63_20", 100), ("26_63_20", 150)):
        r_res = relax_snapshot_cpu(M, R135 / "runs" / f"{tag}_{st}.npz", max_iters=80)
        relax_results.append(r_res)
        print(
            f"  {r_res['file']:18s} (locked={r_res['n_locked']:5d}): "
            f"{r_res['e2_start_mHa']:.4f} -> {r_res['e2_end_mHa']:.4f} mHa "
            f"(gain = -{r_res['drop_mHa2']:.2f} mHa^2, it={r_res['iters']}, {r_res['elapsed_s']:.1f}s) | RSS={peak_rss_mb():.1f} MB",
            flush=True,
        )

    # 4. Exact PSD projector-span floor (rank C vs full rank B=63!)
    print("\n=== EXACT PROJECTOR-SPAN PSD FLOOR AT FIXED QUANTIZED U ===", flush=True)
    floor_results = []
    for name in ("26_63_20_repair_snap.npz", "24_63_24_repair_snap.npz", "24_63_22_repair_snap.npz"):
        f_res = psd_rank_floor(M, R135 / "exports" / name)
        floor_results.append(f_res)
        print(
            f"  {name:26s}: cur={f_res['e2_current_mHa']:.4f} | "
            f"opt_rankC={f_res['rank_C_e2_mHa']:.4f} (-{f_res['rank_C_gain_mHa2']:.2f} mHa^2) | "
            f"full_rankB63={f_res['rank_B_full_PSD_e2_mHa']:.4f} (-{f_res['rank_B_full_PSD_gain_mHa2']:.2f} mHa^2)",
            flush=True,
        )

    out = dict(
        lock_density=hist_data,
        relax_snapshots=relax_results,
        psd_floors=floor_results,
        peak_rss_mb=round(peak_rss_mb(), 2),
    )
    (OUT / "phase1c_cliff_and_relax.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved phase1c_cliff_and_relax.json | Peak RSS = {peak_rss_mb():.1f} MB", flush=True)


if __name__ == "__main__":
    main()
