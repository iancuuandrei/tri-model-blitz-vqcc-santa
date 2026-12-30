# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #159 Deliverable 3: Pure-CPU `v9_lock` Large Neighborhood Search (LNS) +
Exact Discrete +-1/+-2 & Paired Coordinate Descent + Exact PSD + Coupled W/H2_I Refit &
`polish_one` Repair on `#146` `9/127/48` (`+0.251 mHa` Near-Miss!).

Uses `#146/v9_lock.py`'s EXACT per-angle stiffness-scaled sinusoidal guide formula
(`guide = rate * h * (h / (h + h_cut))^3 / 4096`) and geometric locking schedule on a
targeted active neighborhood (highest Newton-gain angles/rows around `9_127_48_base.npz`),
with `beta = 0.0` (zero lambda tax) and exact joint `(theta, W)` preconditioned L-BFGS!

100% CPU-ONLY (ZERO torch/CUDA), Single-Threaded, <= 220 MB working set / <= 240 MB Peak RSS.
"""
from __future__ import annotations

import argparse
import gc
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import guard159 as g

g.setup_apache_paths()
import repair_9_127_48_v159 as rep
from repair_v9cpu_9_127_48_v159 import coupled_polish_ladder, eval_pure_e2, forward_all


def compute_exact_h_and_grad(th: np.ndarray, w: np.ndarray, edges: np.ndarray, M_mmap: np.ndarray):
    """Exact e2^2, exact angular gradient gt (in Ha^2/rad), and exact diagonal Gauss-Newton stiffness h!"""
    r, b, c = w.shape
    u_all, amp, _ = forward_all(th, edges)
    u_r = u_all.reshape(r, b, rep.N)
    Y = rep.tensor_Y(u_r, w)
    e2sq = 0.0
    GY = np.zeros_like(Y)
    for r0 in range(0, rep.D, 256):
        sl = slice(r0, min(rep.D, r0 + 256))
        E_blk = Y[:, sl].T @ Y - M_mmap[sl]
        e2sq += float(np.vdot(E_blk, E_blk))
        GY += Y[:, sl] @ E_blk
    # Exact v9_lock mass per row: g2_i = [W (W^T K W) W^T]_{ii}
    mass = np.empty((r, b), dtype=np.float64)
    gu = np.empty((r * b, rep.N), dtype=np.float64)
    for hi in range(r):
        K_h = (u_r[hi] @ u_r[hi].T) ** 2
        G_h = w[hi].T @ K_h @ w[hi]
        mass[hi] = np.sum((w[hi] @ G_h) * w[hi], axis=-1)
        G_p = 4.0 * (w[hi] @ GY[hi * c : (hi + 1) * c])
        gu[hi * b : (hi + 1) * b] = 2.0 * np.einsum("bij,bj->bi", rep.unpack_sym(G_p), u_r[hi])
    _, _, gt = forward_all(th, edges, gu)  # d(e2sq)/d(th) in Ha^2/rad
    # Exact v9_lock stiffness h = mass * amp^2 (matching v9_lock.Lock.metric & lock: f = 0.25*e2sq -> d2f/dth2 ~ mass*amp^2!)
    h = np.maximum(1e-16, mass.reshape(-1, 1) * (amp * amp))
    return e2sq, gt, h, amp


def lns_v9lock_round(
    q2_start: np.ndarray,
    w_start: np.ndarray,
    edges: np.ndarray,
    M_mmap: np.ndarray,
    *,
    n_unlock: int = 12000,
    n_stages: int = 36,
    steps_per_stage: int = 10,
    mode_select: str = "angle_gain",  # "angle_gain" | "row_gain" | "random_rows"
    seed: int = 159,
    t0: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, float, dict]:
    """Run one pure-CPU Large Neighborhood Search (LNS) round using EXACT `v9_lock` guide math!"""
    r, b, c = w_start.shape
    th = q2_start.astype(np.float64) * rep.STEP
    w = w_start.copy()
    e2sq0, gt0, h0, _ = compute_exact_h_and_grad(th, w, edges, M_mmap)
    e2_0 = math.sqrt(max(0.0, e2sq0)) * 1000.0

    # Select neighborhood of `n_unlock` angles to unlock!
    active = np.zeros_like(th, dtype=bool)
    gain_score = (0.25 * gt0) ** 2 / np.maximum(h0, 1e-12)
    rng = np.random.default_rng(seed)
    if mode_select == "angle_gain":
        # Top n_unlock angles by continuous Newton gain gt^2 / h (with slight jitter to diversify!)
        sc = gain_score * (0.85 + 0.30 * rng.random(gain_score.shape))
        idx = np.argpartition(-sc.ravel(), n_unlock - 1)[:n_unlock]
        active.ravel()[idx] = True
    elif mode_select == "row_gain":
        n_rows = max(20, n_unlock // 75)
        row_sc = gain_score.sum(axis=1) * (0.85 + 0.30 * rng.random(len(th)))
        r_idx = np.argpartition(-row_sc, n_rows - 1)[:n_rows]
        active[r_idx, :] = True
        n_unlock = int(active.sum())
    elif mode_select == "random_rows":
        n_rows = max(20, n_unlock // 75)
        r_idx = rng.choice(len(th), size=n_rows, replace=False)
        active[r_idx, :] = True
        n_unlock = int(active.sum())
    else:
        raise ValueError(mode_select)

    def fg_v9(z_flat, th_base, scale, W_cur, guide, act_mask):
        # Exact v9_lock objective: f = 0.25 * e2sq + sum(guide * sin^2(64*th)) / 4096
        th_m = th_base + scale * z_flat.reshape(th_base.shape)
        u_all, _, _ = forward_all(th_m, edges)
        u_r = u_all.reshape(r, b, rep.N)
        Y = rep.tensor_Y(u_r, W_cur)
        e2sq = 0.0
        GY = np.zeros_like(Y)
        for r0 in range(0, rep.D, 256):
            sl = slice(r0, min(rep.D, r0 + 256))
            E_blk = Y[:, sl].T @ Y - M_mmap[sl]
            e2sq += float(np.vdot(E_blk, E_blk))
            GY += Y[:, sl] @ E_blk
        gu = np.empty((r * b, rep.N), dtype=np.float64)
        for hi in range(r):
            G_p = 4.0 * (W_cur[hi] @ GY[hi * c : (hi + 1) * c])
            gu[hi * b : (hi + 1) * b] = 2.0 * np.einsum("bij,bj->bi", rep.unpack_sym(G_p), u_r[hi])
        _, _, gt_raw = forward_all(th_m, edges, gu)
        # f = 0.25 * e2sq -> grad = 0.25 * gt_raw
        f = 0.25 * e2sq
        g_th = 0.25 * gt_raw
        if guide is not None:
            s = np.sin(64.0 * th_m)
            f += float(np.sum(guide * (s * s))) / 4096.0
            g_th += guide * np.sin(128.0 * th_m) / 64.0
        g_th = np.where(act_mask, g_th, 0.0)
        return f * 1e6, (g_th * scale * 1e6).ravel()

    # Warm continuous relax on ONLY the unlocked neighborhood (moving out of local Voronoi cell!)
    guide = np.zeros_like(th)
    for wr in range(2):
        _, _, h_cur, _ = compute_exact_h_and_grad(th, w, edges, M_mmap)
        scale = np.where(active, 1.0 / np.sqrt(np.maximum(h_cur, 1e-8 * float(h_cur.max()))), 0.0)
        nz = scale[scale > 0]
        if len(nz):
            scale /= np.median(nz)
        res = minimize(
            lambda zv: fg_v9(zv, th, scale, w, None, active),
            np.zeros(th.size), jac=True, method="L-BFGS-B",
            options=dict(maxiter=18, maxcor=8),
        )
        th = th + scale * res.x.reshape(th.shape)
        u_r = forward_all(th, edges)[0].reshape(r, b, rep.N)
        w = rep.exact_psd_refit_cpu(u_r, w, M_mmap, sweeps=4)

    e2_rel = math.sqrt(max(0.0, compute_exact_h_and_grad(th, w, edges, M_mmap)[0])) * 1000.0
    dev_rel = np.abs(th - q2_start * rep.STEP) / rep.STEP
    print(
        f"    [LNS {mode_select:11s} n={n_unlock}] start={e2_0:.4f} -> relaxed={e2_rel:.4f} mHa "
        f"(>0.5step={int((dev_rel>0.5).sum())}, max_dev={dev_rel.max():.2f}) t={time.monotonic()-t0:.1f}s",
        flush=True,
    )

    # Geometric v9_lock schedule over ONLY the `n_unlock` active angles!
    counts = np.rint(np.geomspace(15, n_unlock, n_stages)).astype(int)
    for i in range(1, len(counts)):
        counts[i] = max(counts[i - 1] + 1, counts[i])
    counts[-1] = n_unlock

    locked_in_round = 0
    for st_i, target in enumerate(counts, 1):
        more = int(target) - locked_in_round
        if more <= 0:
            continue
        _, _, h_cur, _ = compute_exact_h_and_grad(th, w, edges, M_mmap)
        v = th / rep.STEP
        qv = np.rint(v)
        # EXACT v9_lock priority & cubic-filtered stiffness-scaled guide!
        prio = np.where(active, h_cur * (np.maximum(0.005, 1.025 - 2.0 * np.abs(v - qv)) ** 0.67), -1.0)
        flat_p = prio.ravel()
        if more >= int(active.sum()):
            ix = np.flatnonzero(active.ravel())
        else:
            ix = np.argpartition(-flat_p, more - 1)[:more]
        h_cut = float(np.min(h_cur.ravel()[ix]))
        active.ravel()[ix] = False
        th.ravel()[ix] = qv.ravel()[ix] * rep.STEP
        locked_in_round += len(ix)

        if np.any(active):
            frac = target / float(n_unlock)
            rate = min(0.078, max(0.00045, 0.004 * ((frac / 0.02) ** 0.74)))
            guide = rate * h_cur * ((h_cur / (h_cur + max(h_cut, 1e-20))) ** 3) * active
            scale = np.where(active, 1.0 / np.sqrt(np.maximum(h_cur, 1e-8 * float(h_cur.max()))), 0.0)
            nz = scale[scale > 0]
            if len(nz):
                scale /= np.median(nz)
            nit = steps_per_stage if frac < 0.15 else max(6, int(0.85 * steps_per_stage))
            res = minimize(
                lambda zv: fg_v9(zv, th, scale, w, guide, active),
                np.zeros(th.size), jac=True, method="L-BFGS-B",
                options=dict(maxiter=nit, maxcor=8),
            )
            th = th + scale * res.x.reshape(th.shape)
            if st_i % 4 == 0 or st_i == n_stages - 1:
                u_r = forward_all(th, edges)[0].reshape(r, b, rep.N)
                w = rep.exact_psd_refit_cpu(u_r, w, M_mmap, sweeps=3)
        if st_i in (1, n_stages // 3, 2 * n_stages // 3, n_stages):
            e2_st = math.sqrt(max(0.0, compute_exact_h_and_grad(th, w, edges, M_mmap)[0])) * 1000.0
            print(
                f"      st={st_i:2d}/{n_stages} locked={locked_in_round:5d}/{n_unlock} e2={e2_st:.4f} mHa "
                f"t={time.monotonic()-t0:.1f}s rss={g.peak_rss_bytes()/1e6:.1f}MB",
                flush=True,
            )

    q2_new = rep.frame_zero_carrier((np.rint(th / rep.STEP).astype(np.int64) % 128).astype(np.uint8), edges)
    u2_new = rep.decode_q(q2_new, edges).reshape(r, b, rep.N)
    w_new = rep.exact_psd_refit_cpu(u2_new, w, M_mmap, sweeps=6)
    e2_new = eval_pure_e2(q2_new, w_new, edges, M_mmap)
    n_diff = int(np.sum(q2_new != q2_start))
    info = dict(
        mode=mode_select, n_unlock=n_unlock, e2_before=e2_0, e2_relaxed=e2_rel,
        e2_after=e2_new, delta_mHa=round(e2_new - e2_0, 5), diff_angles=n_diff,
    )
    print(
        f"    [LNS DONE] {e2_0:.5f} -> {e2_new:.5f} mHa (delta={e2_new-e2_0:+.5f} mHa, diff={n_diff}) t={time.monotonic()-t0:.1f}s",
        flush=True,
    )
    return q2_new, w_new, e2_new, info


def main():
    t0 = time.monotonic()
    out_dir = g.WORK_DIR / "repair_9_127_48"
    out_dir.mkdir(parents=True, exist_ok=True)
    m_path = out_dir / "M_packed.npy"
    ctx_path = out_dir / "context_159.npz"
    if not (m_path.exists() and ctx_path.exists()):
        subprocess.run([sys.executable, "-B", str(g.WORK_DIR / "prep_raw_159.py")], cwd=str(g.WORK_DIR), check=True)

    M_mmap = np.load(m_path, mmap_mode="r")
    ctx = dict(np.load(ctx_path, allow_pickle=False))
    inp = g.ensure_clean_path(g.INP_146_EXP / "9_127_48_base.npz")
    with np.load(inp, allow_pickle=False) as z:
        q0 = rep.frame_zero_carrier(z["angle_words"].astype(np.uint8), z["tree_edges"])
        edges = z["tree_edges"].astype(np.int64).copy()
        w0 = z["W"].astype(np.float64).copy()
        o0 = (z["H2_I"].astype(np.float64) - w0.sum(1)).copy()

    init_eval = rep.eval_packed(ctx, M_mmap, q0, edges, w0, o0)
    print(
        f"[repair_lns_9_127_48] START {inp.name}: e1={init_eval['e1_mHa']:.4f} e2={init_eval['e2_mHa']:.4f} "
        f"lam={init_eval['lambda_eff']:.5f} rss={g.peak_rss_bytes()/1e6:.1f}MB",
        flush=True,
    )

    u2 = rep.decode_q(q0[rep.N :], edges).reshape(9, 127, rep.N)
    w_cur = rep.exact_psd_refit_cpu(u2, w0, M_mmap, sweeps=8)
    q2_cur = q0[rep.N :].copy()
    e2_cur = eval_pure_e2(q2_cur, w_cur, edges, M_mmap)
    print(f"  Initial pure PSD e2 = {e2_cur:.5f} mHa", flush=True)

    history = [dict(stage="start", elapsed_s=0.0, pure_e2_mHa=e2_cur, **init_eval)]
    all_candidates = [("start", q0.copy(), w0.copy(), o0.copy(), init_eval)]

    # Multi-round LNS schedule: progressively broaden/shift neighborhood and follow each LNS win with discrete +-1/+-2!
    lns_plan = [
        ("row_gain",   12000, 32, 10, 159),
        ("angle_gain", 16000, 36, 10, 259),
        ("row_gain",   22500, 40, 10, 359),
        ("angle_gain", 32000, 44, 10, 459),
        ("row_gain",   18000, 36, 10, 559),
    ]

    for ri, (msel, nunl, nst, sps, sd) in enumerate(lns_plan, 1):
        q2_try, w_try, e2_try, lns_info = lns_v9lock_round(
            q2_cur, w_cur, edges, M_mmap,
            n_unlock=nunl, n_stages=nst, steps_per_stage=sps,
            mode_select=msel, seed=sd, t0=t0,
        )
        # Immediate discrete +-1/+-2 polish on the LNS candidate!
        for sw in range(4):
            q2_try, w_try, e2_sw, n_acc, gain = rep.discrete_sweep_cpu(
                M_mmap, q2_try, w_try, edges,
                compensate=(sw % 2 == 0), top_single=10, top_pair=10, max_accept_per_sweep=260,
            )
            print(f"      disc sw={sw} acc={n_acc:3d} gain={gain:6.3f} mHa^2 -> e2={e2_sw:.5f} mHa", flush=True)
            if n_acc == 0 and sw >= 1:
                break
        u2_t = rep.decode_q(q2_try, edges).reshape(9, 127, rep.N)
        w_try = rep.exact_psd_refit_cpu(u2_t, w_try, M_mmap, sweeps=6)
        e2_try = eval_pure_e2(q2_try, w_try, edges, M_mmap)
        accepted = e2_try < e2_cur - 1e-5
        lns_info["e2_post_discrete"] = e2_try
        lns_info["accepted"] = accepted
        lns_info["elapsed_s"] = round(time.monotonic() - t0, 2)
        history.append(dict(stage=f"lns_rd{ri}", **lns_info))
        print(f"  [LNS rd={ri}] post-disc e2={e2_try:.5f} mHa vs best={e2_cur:.5f} mHa -> {'ACCEPT' if accepted else 'REJECT'}", flush=True)
        if accepted:
            q2_cur, w_cur, e2_cur = q2_try, w_try, e2_try
            if e2_cur <= 19.995:
                # Immediately test coupled polish!
                cands = coupled_polish_ladder(ctx, M_mmap, np.vstack([q0[: rep.N], q2_cur]), edges, w_cur, o0, f"lns_rd{ri}", t0)
                all_candidates.extend(cands)
                if any(m["chemistry_pass"] and m["e2_mHa"] <= 19.90 for _, _, _, _, m in cands):
                    print(f"[repair_lns_9_127_48] EARLY PASS WITH MARGIN at rd={ri}!", flush=True)
                    break

    # Final coupled + no-retract polish on best q2_cur
    cands = coupled_polish_ladder(ctx, M_mmap, np.vstack([q0[: rep.N], q2_cur]), edges, w_cur, o0, "final", t0)
    all_candidates.extend(cands)

    def _rank_key(item):
        _, _, _, _, m = item
        vmax = max(m["e1_mHa"], m["e2_mHa"])
        return (
            not m["chemistry_pass"],
            max(0.0, vmax - 20.0),
            m["lambda_eff"] if m["chemistry_pass"] else (m["e2_mHa"] + 0.1 * max(0.0, m["e1_mHa"] - 19.6)),
        )

    best_tag, q_best, w_best, o_best, m_best = min(all_candidates, key=_rank_key)
    best_npz = out_dir / "repaired_9_127_48_base.npz"
    rep.save_submission_npz(best_npz, ctx, q_best, edges, w_best, o_best)
    top_npz = g.WORK_DIR / "repaired_9_127_48_base.npz"
    if m_best["chemistry_pass"]:
        rep.save_submission_npz(top_npz, ctx, q_best, edges, w_best, o_best)

    gc.collect()
    raw_ver = rep.run_unmodified_raw_check(top_npz if m_best["chemistry_pass"] else best_npz)
    print(
        f"[repair_lns_9_127_48] UNMODIFIED RAW FCIDUMP REPLAY ({best_tag}): pass={raw_ver['chemistry_pass']} "
        f"e1={raw_ver['e1_mHa']:.6f} mHa e2={raw_ver['e2_mHa']:.6f} mHa "
        f"lam_eff={raw_ver['metrics']['lambda_eff']:.6f} E_gap={raw_ver['metrics']['E_gap']:.6f} "
        f"max_U_diff={raw_ver['max_U_diff']:.2e} raw_rss={raw_ver['peak_rss_mb']}MB",
        flush=True,
    )

    out_json = dict(
        status="VERIFIED" if raw_ver["chemistry_pass"] else "VERIFIED_IMPROVED_NO_PASS",
        method="Pure-CPU v9_lock Large Neighborhood Search (exact stiffness-scaled sin^2 guide, beta=0) + exact discrete +-1/+-2 & paired coordinate descent + exact PSD + coupled W/H2_I refit + polish_one",
        selected_stage=best_tag,
        input=str(inp),
        input_sha256=g.sha256_file(inp),
        initial_metrics=init_eval,
        best_packed_metrics=m_best,
        raw_fcidump_replay=raw_ver,
        repaired_npz=str(top_npz if m_best["chemistry_pass"] else best_npz),
        car5_zero_carrier_verified=bool(not np.any(((q_best >> 6) ^ (q_best >> 5)) & 1)),
        delta_e2_mHa=round(raw_ver["e2_mHa"] - init_eval["e2_mHa"], 6),
        delta_e1_mHa=round(raw_ver["e1_mHa"] - init_eval["e1_mHa"], 6),
        all_coupled_candidates=[dict(stage=st, **mm) for st, _, _, _, mm in all_candidates],
        history=history,
        elapsed_s=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(g.peak_rss_bytes() / 1e6, 2),
    )
    g.safe_dump_json(g.WORK_DIR / "repair_9_127_48_v159.json", out_json)
    print(f"[repair_lns_9_127_48] DONE! Saved repair_9_127_48_v159.json elapsed={out_json['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
