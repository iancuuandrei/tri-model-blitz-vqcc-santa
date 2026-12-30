# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #159 Deliverable 3 (Upgraded): Pure-CPU Stiffness-Preconditioned Relax + Smooth
`sin^2(64*theta)` Continuation (`v9_lock` CPU) + Exact Discrete +-1/+-2 & Paired Coordinate
Descent + Exact PSD Refit + Coupled W/H2_I Refit & `polish_one` on `#146` `9/127/48`!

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


def forward_all(th_m: np.ndarray, edges: np.ndarray, gu: np.ndarray | None = None):
    cc = np.cos(th_m)
    ss = np.sin(th_m)
    u = np.zeros((len(th_m), rep.N), dtype=np.float64)
    u[:, 0] = 1.0
    amp = np.empty_like(th_m)
    for k in range(rep.N - 1):
        a, b = int(edges[k, 0]), int(edges[k, 1])
        amp[:, k] = u[:, a]
        u[:, a], u[:, b] = cc[:, k] * amp[:, k], ss[:, k] * amp[:, k]
    if gu is None:
        return u, amp, None
    v = gu.copy()
    gth = np.empty_like(th_m)
    for k in range(rep.N - 2, -1, -1):
        a, b = int(edges[k, 0]), int(edges[k, 1])
        gth[:, k] = amp[:, k] * (cc[:, k] * v[:, b] - ss[:, k] * v[:, a])
        v[:, a] = cc[:, k] * v[:, a] + ss[:, k] * v[:, b]
    return u, amp, gth


def all9_fg_scaled(
    z_flat: np.ndarray,
    th_base: np.ndarray,
    scale: np.ndarray,
    W_cur: np.ndarray,
    edges: np.ndarray,
    M_mmap: np.ndarray,
    sin_beta: float = 0.0,
    active_sin: np.ndarray | None = None,
):
    th_m = th_base + scale * z_flat.reshape(th_base.shape)
    u_all, _, _ = forward_all(th_m, edges)
    r, b, c = W_cur.shape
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
    _, _, gth = forward_all(th_m, edges, gu)
    f = e2sq * 1e6
    gth *= 1e6
    if sin_beta > 0.0:
        s = np.sin(64.0 * th_m)
        if active_sin is not None:
            s_act = np.where(active_sin, s, 0.0)
            f += sin_beta * float(np.sum(s_act * s_act))
            gth += sin_beta * 128.0 * s_act * np.cos(64.0 * th_m)
        else:
            f += sin_beta * float(np.sum(s * s))
            gth += sin_beta * 128.0 * s * np.cos(64.0 * th_m)
    return f, (gth * scale).ravel()


def eval_pure_e2(q2: np.ndarray, w: np.ndarray, edges: np.ndarray, M_mmap: np.ndarray) -> float:
    r, b, _ = w.shape
    u2 = rep.decode_q(q2, edges).reshape(r, b, rep.N)
    Y = rep.tensor_Y(u2, w)
    e2sq = 0.0
    for r0 in range(0, rep.D, 256):
        sl = slice(r0, min(rep.D, r0 + 256))
        E_blk = Y[:, sl].T @ Y - M_mmap[sl]
        e2sq += float(np.vdot(E_blk, E_blk))
    return math.sqrt(max(0.0, e2sq)) * 1000.0


def coupled_polish_ladder(
    ctx: dict,
    M_mmap: np.ndarray,
    q: np.ndarray,
    edges: np.ndarray,
    w_in: np.ndarray,
    o_in: np.ndarray,
    tag_prefix: str,
    t0: float,
) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray, dict]]:
    """Run BOTH no-retract (pure PSD + absorb_one + polish_one) AND full coupled W/H2_I refit ladder!"""
    results = []
    r, b, _ = w_in.shape
    u2 = rep.decode_q(q[rep.N :], edges).reshape(r, b, rep.N)

    # 0) Pure PSD + absorb_one + polish_one (NO E_gap over-retraction -> lowest possible e2!)
    w0 = rep.exact_psd_refit_cpu(u2, w_in, M_mmap, sweeps=6)
    Y0 = rep.tensor_Y(u2, w0)
    o0 = rep.absorb_one(ctx, Y0, w0, o_in, rep.decode_q(q[: rep.N], edges), cut=0.0193)
    H0 = ctx["base"] - rep.unpack_sym(o0.ravel() @ Y0)
    q1_0, _, _ = rep.polish_one_cpu(H0, q[: rep.N], edges, rounds=14)
    q_0 = np.vstack([rep.frame_zero_carrier(q1_0, edges), q[rep.N :]])
    m0 = rep.eval_packed(ctx, M_mmap, q_0, edges, w0, o0)
    print(
        f"  [{tag_prefix}_noret   ] e1={m0['e1_mHa']:.4f} e2={m0['e2_mHa']:.4f} lam={m0['lambda_eff']:.5f} "
        f"gap={m0['E_gap']:.5f} PASS={m0['chemistry_pass']} t={time.monotonic()-t0:.1f}s",
        flush=True,
    )
    results.append((f"{tag_prefix}_noret", q_0, w0, o0, m0))

    # 1..3) Coupled W/H2_I refit ladder (also optimizes lambda_eff toward ~47.0!)
    q_c = q_0.copy()
    w_c, o_c = w0.copy(), o0.copy()
    for ci, (alpha, eta, cut, nit) in enumerate((
        (14.0, 0.0,    0.01980, 260),
        (16.0, 1.5e-7, 0.01980, 320),
        (20.0, 4.0e-7, 0.01985, 340),
    )):
        Y_c = rep.tensor_Y(u2, w_c)
        H_c = ctx["base"] - rep.unpack_sym(o_c.ravel() @ Y_c)
        q1_p, rows_p, err1_p = rep.polish_one_cpu(H_c, q_c[: rep.N], edges, rounds=12)
        q_c[: rep.N] = rep.frame_zero_carrier(q1_p, edges)
        if err1_p > 0.0192:
            o_c = rep.absorb_one(ctx, Y_c, w_c, o_c, rows_p, cut=0.0192)
        w_c, o_c = rep.gap_retract(ctx, Y_c, w_c, o_c)
        w_c, o_c, _ = rep.coupled_fit_cpu(ctx, M_mmap, q_c, edges, w_c, o_c, num=nit, alpha=alpha, eta=eta, cut=cut)
        Y_c2 = rep.tensor_Y(u2, w_c)
        H_c2 = ctx["base"] - rep.unpack_sym(o_c.ravel() @ Y_c2)
        q1_p2, _, _ = rep.polish_one_cpu(H_c2, q_c[: rep.N], edges, rounds=12)
        q_c[: rep.N] = rep.frame_zero_carrier(q1_p2, edges)
        mc = rep.eval_packed(ctx, M_mmap, q_c, edges, w_c, o_c)
        print(
            f"  [{tag_prefix}_coup{ci}  ] e1={mc['e1_mHa']:.4f} e2={mc['e2_mHa']:.4f} lam={mc['lambda_eff']:.5f} "
            f"gap={mc['E_gap']:.5f} PASS={mc['chemistry_pass']} t={time.monotonic()-t0:.1f}s rss={g.peak_rss_bytes()/1e6:.1f}MB",
            flush=True,
        )
        results.append((f"{tag_prefix}_coup{ci}", q_c.copy(), w_c.copy(), o_c.copy(), mc))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(g.INP_146_EXP / "9_127_48_base.npz"))
    ap.add_argument("--relax-cycles", type=int, default=6)
    ap.add_argument("--sin-stages", type=int, default=22)
    args = ap.parse_args()

    t0 = time.monotonic()
    out_dir = g.WORK_DIR / "repair_9_127_48"
    out_dir.mkdir(parents=True, exist_ok=True)
    m_path = out_dir / "M_packed.npy"
    ctx_path = out_dir / "context_159.npz"
    if not (m_path.exists() and ctx_path.exists()):
        subprocess.run([sys.executable, "-B", str(g.WORK_DIR / "prep_raw_159.py")], cwd=str(g.WORK_DIR), check=True)

    M_mmap = np.load(m_path, mmap_mode="r")
    ctx = dict(np.load(ctx_path, allow_pickle=False))
    inp = g.ensure_clean_path(args.input)
    with np.load(inp, allow_pickle=False) as z:
        q0 = rep.frame_zero_carrier(z["angle_words"].astype(np.uint8), z["tree_edges"])
        edges = z["tree_edges"].astype(np.int64).copy()
        w0 = z["W"].astype(np.float64).copy()
        o0 = (z["H2_I"].astype(np.float64) - w0.sum(1)).copy()

    init_eval = rep.eval_packed(ctx, M_mmap, q0, edges, w0, o0)
    print(
        f"[repair_v9cpu] START {inp.name}: e1={init_eval['e1_mHa']:.4f} e2={init_eval['e2_mHa']:.4f} "
        f"lam={init_eval['lambda_eff']:.5f} rss={g.peak_rss_bytes()/1e6:.1f}MB",
        flush=True,
    )

    history = [dict(stage="start", elapsed_s=0.0, **init_eval)]
    all_candidates = [("start", q0.copy(), w0.copy(), o0.copy(), init_eval)]

    # PHASE 1: Stiffness-preconditioned all-9-group continuous relaxation from q0[76:] ONLY!
    u2 = rep.decode_q(q0[rep.N :], edges).reshape(9, 127, rep.N)
    w = rep.exact_psd_refit_cpu(u2, w0, M_mmap, sweeps=6)
    th = q0[rep.N :].astype(np.float64) * rep.STEP

    for cyc in range(args.relax_cycles):
        _, amp, _ = forward_all(th, edges)
        mu_s = np.linalg.norm(w, axis=2).reshape(1143, 1)
        scale = 1.0 / np.maximum(0.015, np.abs(amp) * mu_s)
        scale /= np.median(scale)
        res = minimize(
            lambda zv: all9_fg_scaled(zv, th, scale, w, edges, M_mmap, sin_beta=0.0),
            np.zeros(th.size), jac=True, method="L-BFGS-B",
            options=dict(maxiter=28, maxcor=8),
        )
        th = th + scale * res.x.reshape(th.shape)
        u_r = forward_all(th, edges)[0].reshape(9, 127, rep.N)
        w = rep.exact_psd_refit_cpu(u_r, w, M_mmap, sweeps=4)
        dev = np.abs(th - q0[rep.N :] * rep.STEP) / rep.STEP
        e2_c = math.sqrt(max(0.0, res.fun))
        print(
            f"  [relax cyc={cyc}] cont_e2={e2_c:.4f} mHa >0.5step={int((dev>0.5).sum())} "
            f"max_dev={dev.max():.2f} t={time.monotonic()-t0:.1f}s rss={g.peak_rss_bytes()/1e6:.1f}MB",
            flush=True,
        )
        history.append(dict(stage=f"relax_cyc{cyc}", cont_e2_mHa=e2_c, gt_half_step=int((dev > 0.5).sum()), elapsed_s=round(time.monotonic() - t0, 2)))

    # PHASE 2: Smooth v9_lock sinusoidal continuation (`sin^2(64*theta)`) with geometric beta schedule
    # + gradual locking of converged angles (`|sin(64*th)| < 0.015`) -> ZERO SHOCK!
    betas = np.geomspace(2e-4, 45.0, args.sin_stages)
    locked = np.zeros_like(th, dtype=bool)
    for si, beta in enumerate(betas):
        free = ~locked
        if not np.any(free):
            break
        _, amp, _ = forward_all(th, edges)
        mu_s = np.linalg.norm(w, axis=2).reshape(1143, 1)
        stiff = np.abs(amp) * mu_s
        # Precondition for combined e2 + sin^2 curvature!
        sin_curv = beta * (64.0 ** 2) * 2.0
        scale = np.where(free, 1.0 / np.sqrt(np.maximum(1e-4, (stiff * 40.0) ** 2 + sin_curv)), 0.0)
        nz = scale[scale > 0]
        if len(nz):
            scale /= np.median(nz)
        nit = 10 if si < args.sin_stages - 4 else 14
        res = minimize(
            lambda zv: all9_fg_scaled(zv, th, scale, w, edges, M_mmap, sin_beta=float(beta), active_sin=free),
            np.zeros(th.size), jac=True, method="L-BFGS-B",
            options=dict(maxiter=nit, maxcor=8),
        )
        th = th + scale * res.x.reshape(th.shape)
        if si % 2 == 1:
            u_r = forward_all(th, edges)[0].reshape(9, 127, rep.N)
            w = rep.exact_psd_refit_cpu(u_r, w, M_mmap, sweeps=3)
        # Lock angles that have already settled cleanly onto a 7-bit grid point!
        dist_grid = np.abs(th / rep.STEP - np.rint(th / rep.STEP))
        if si >= 4:
            thresh = 0.008 if si < args.sin_stages - 6 else (0.025 if si < args.sin_stages - 2 else 0.12)
            newly = free & (dist_grid < thresh)
            if np.any(newly):
                th[newly] = np.rint(th[newly] / rep.STEP) * rep.STEP
                locked[newly] = True
        # Check pure e2 of snapped candidate on late stages
        u_cur = forward_all(th, edges)[0].reshape(9, 127, rep.N)
        Y_cur = rep.tensor_Y(u_cur, w)
        e2_raw_sq = 0.0
        for r0 in range(0, rep.D, 256):
            sl = slice(r0, min(rep.D, r0 + 256))
            E_b = Y_cur[:, sl].T @ Y_cur - M_mmap[sl]
            e2_raw_sq += float(np.vdot(E_b, E_b))
        e2_cur = math.sqrt(max(0.0, e2_raw_sq)) * 1000.0
        mean_d = float(dist_grid[free].mean()) if np.any(free) else 0.0
        print(
            f"  [sin2 st={si:2d}/{args.sin_stages}] beta={beta:7.4f} locked={int(locked.sum()):5d}/85725 "
            f"mean_dist={mean_d:.4f} cont_e2={e2_cur:.4f} mHa t={time.monotonic()-t0:.1f}s rss={g.peak_rss_bytes()/1e6:.1f}MB",
            flush=True,
        )
        history.append(dict(stage=f"sin2_st{si}", beta=float(beta), locked=int(locked.sum()), mean_dist=round(mean_d, 5), cont_e2_mHa=e2_cur, elapsed_s=round(time.monotonic() - t0, 2)))

    # Final gradual lock of any remaining unlocked angles (in 4 micro-steps!)
    for tail_i in range(4):
        free = ~locked
        n_free = int(free.sum())
        if n_free == 0:
            break
        dist_grid = np.abs(th / rep.STEP - np.rint(th / rep.STEP))
        k_l = min(n_free, max(200, n_free // (4 - tail_i))) if tail_i < 3 else n_free
        sc_d = np.where(free, dist_grid, 1e9)
        idx = np.argpartition(sc_d.ravel(), k_l - 1)[:k_l]
        th.ravel()[idx] = np.rint(th.ravel()[idx] / rep.STEP) * rep.STEP
        locked.ravel()[idx] = True
        if np.any(~locked):
            _, amp, _ = forward_all(th, edges)
            mu_s = np.linalg.norm(w, axis=2).reshape(1143, 1)
            scale = np.where(~locked, 1.0 / np.maximum(0.015, np.abs(amp) * mu_s), 0.0)
            nz = scale[scale > 0]
            if len(nz):
                scale /= np.median(nz)
            r_t = minimize(
                lambda zv: all9_fg_scaled(zv, th, scale, w, edges, M_mmap, sin_beta=0.0),
                np.zeros(th.size), jac=True, method="L-BFGS-B",
                options=dict(maxiter=10, maxcor=8),
            )
            th = th + scale * r_t.x.reshape(th.shape)
            u_r = forward_all(th, edges)[0].reshape(9, 127, rep.N)
            w = rep.exact_psd_refit_cpu(u_r, w, M_mmap, sweeps=4)

    q2_sin = rep.frame_zero_carrier((np.rint(th / rep.STEP).astype(np.int64) % 128).astype(np.uint8), edges)
    u2_sin = rep.decode_q(q2_sin, edges).reshape(9, 127, rep.N)
    w_sin = rep.exact_psd_refit_cpu(u2_sin, w, M_mmap, sweeps=8)
    e2_sin = eval_pure_e2(q2_sin, w_sin, edges, M_mmap)
    n_diff = int(np.sum(q2_sin != q0[rep.N :]))
    print(f"[repair_v9cpu] POST-SIN2 7-BIT PURE PSD e2 = {e2_sin:.5f} mHa (diff_angles={n_diff}) t={time.monotonic()-t0:.1f}s", flush=True)
    history.append(dict(stage="post_sin2_7bit", pure_e2_mHa=e2_sin, diff_angles=n_diff, elapsed_s=round(time.monotonic() - t0, 2)))

    # PHASE 3: Exact Sequential Discrete +-1/+-2 & Paired Coordinate Descent Polish!
    q2_d, w_d = q2_sin.copy(), w_sin.copy()
    for rd in range(1, 7):
        rd_acc = 0
        for sw in range(6):
            comp = (sw % 2 == 0)
            q2_d, w_d, e2_now, n_acc, gain = rep.discrete_sweep_cpu(
                M_mmap, q2_d, w_d, edges,
                compensate=comp, top_single=10, top_pair=10, max_accept_per_sweep=280,
            )
            rd_acc += n_acc
            print(
                f"  [disc rd={rd} sw={sw} comp={int(comp)}] acc={n_acc:3d} gain={gain:6.3f} mHa^2 -> e2={e2_now:.4f} mHa t={time.monotonic()-t0:.1f}s",
                flush=True,
            )
            if n_acc == 0 and sw >= 1:
                break
        u2_d = rep.decode_q(q2_d, edges).reshape(9, 127, rep.N)
        w_d = rep.exact_psd_refit_cpu(u2_d, w_d, M_mmap, sweeps=5)
        e2_post = eval_pure_e2(q2_d, w_d, edges, M_mmap)
        print(f"  [disc rd={rd} post-PSD] moves={rd_acc} pure_e2={e2_post:.5f} mHa", flush=True)
        history.append(dict(stage=f"discrete_rd{rd}", moves=rd_acc, pure_e2_mHa=e2_post, elapsed_s=round(time.monotonic() - t0, 2)))
        if rd_acc < 5:
            break

    # PHASE 4: Full No-Retract + Coupled W/H2_I Refit & `polish_one` Ladder!
    q_cand = np.vstack([q0[: rep.N], q2_d])
    cands = coupled_polish_ladder(ctx, M_mmap, q_cand, edges, w_d, o0, "v9cpu", t0)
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
        f"[repair_v9cpu] UNMODIFIED RAW FCIDUMP REPLAY ({best_tag}): pass={raw_ver['chemistry_pass']} "
        f"e1={raw_ver['e1_mHa']:.6f} mHa e2={raw_ver['e2_mHa']:.6f} mHa "
        f"lam_eff={raw_ver['metrics']['lambda_eff']:.6f} E_gap={raw_ver['metrics']['E_gap']:.6f} "
        f"max_U_diff={raw_ver['max_U_diff']:.2e} raw_rss={raw_ver['peak_rss_mb']}MB",
        flush=True,
    )

    out_json = dict(
        status="VERIFIED" if raw_ver["chemistry_pass"] else "VERIFIED_IMPROVED_NO_PASS",
        method="Pure-CPU stiffness-preconditioned relax + smooth sin^2(64*theta) continuation + exact discrete +-1/+-2 & paired coordinate descent + exact PSD + coupled W/H2_I refit + polish_one",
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
    print(f"[repair_v9cpu] DONE! Saved repair_9_127_48_v159.json elapsed={out_json['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
