# SPDX-License-Identifier: Apache-2.0
"""Fast Pareto + LNS-potential probe on our repaired 15/95/27 and 12/111/33 car5 states."""
from __future__ import annotations

import gc
import math
import time
import numpy as np
from scipy.optimize import minimize

import guard162 as g
import repair_162 as r162


def forward_all(th_m: np.ndarray, edges: np.ndarray, gu: np.ndarray | None = None):
    cc = np.cos(th_m)
    ss = np.sin(th_m)
    u = np.zeros((len(th_m), r162.N), dtype=np.float64)
    u[:, 0] = 1.0
    amp = np.empty_like(th_m)
    for k in range(r162.N - 1):
        a, b = int(edges[k, 0]), int(edges[k, 1])
        amp[:, k] = u[:, a]
        u[:, a], u[:, b] = cc[:, k] * amp[:, k], ss[:, k] * amp[:, k]
    if gu is None:
        return u, amp, None
    v = gu.copy()
    gth = np.empty_like(th_m)
    for k in range(r162.N - 2, -1, -1):
        a, b = int(edges[k, 0]), int(edges[k, 1])
        gth[:, k] = amp[:, k] * (cc[:, k] * v[:, b] - ss[:, k] * v[:, a])
        v[:, a] = cc[:, k] * v[:, a] + ss[:, k] * v[:, b]
    return u, amp, gth


def probe_pareto(tag: str, npz_path: Path, M_mmap, ctx, aims_etas):
    with np.load(npz_path, allow_pickle=False) as z:
        q = z["angle_words"].copy()
        e = z["tree_edges"].copy()
        w0 = z["W"].copy()
        o0 = (z["H2_I"] - w0.sum(1)).copy()
    car5_q1 = r162.car5_bits(q[:76]).copy()
    u2 = r162.decode_q(q[76:], e).reshape(*w0.shape[:2], 76)
    w_opt = r162.fit_w_global_cpu(u2, r162.exact_psd_refit_cpu(u2, w0, M_mmap, sweeps=3), M_mmap, maxiter=80)
    e2_opt = r162.eval_pure_e2(u2, w_opt, M_mmap)
    Y_opt = r162.tensor_Y(u2, w_opt)
    o_opt = r162.absorb_one(ctx, Y_opt, w_opt, o0.copy(), r162.decode_q(q[:76], e), cut=0.0190)
    H_opt = ctx["base"] - r162.unpack_sym(o_opt.ravel() @ Y_opt)
    q1_opt, _, _ = r162.polish_one_car5_cpu(H_opt, q[:76], car5_q1, e, rounds=12)
    w_opt, o_opt = r162.rotate_copy_space(w_opt, o_opt, iters=200)
    m_nr = r162.eval_packed(ctx, M_mmap, np.vstack([q1_opt, q[76:]]), e, w_opt, o_opt)
    print(f"\n=== [{tag}] PURE OPT FLOOR: e1={m_nr['e1_mHa']:.5f} e2={m_nr['e2_mHa']:.6f} gap={m_nr['E_gap']:.6f} lam={m_nr['lambda_eff']:.5f} ===", flush=True)

    for aim, eta, cut in aims_etas:
        w_s, o_s = r162.gap_retract(ctx, Y_opt, w_opt.copy(), o_opt.copy(), aim=aim)
        q_try = np.vstack([q1_opt.copy(), q[76:]])
        w_t, o_t, _ = r162.coupled_fit_cpu(
            ctx, M_mmap, q_try, e, w_s, o_s,
            num=260, alpha=16.0, eta=eta, cut=cut, aim=aim,
        )
        Y_t = r162.tensor_Y(u2, w_t)
        H_t = ctx["base"] - r162.unpack_sym(o_t.ravel() @ Y_t)
        q1_p, _, _ = r162.polish_one_car5_cpu(H_t, q_try[:76], car5_q1, e, rounds=10)
        q_try[:76] = q1_p
        w_t, o_t = r162.rotate_copy_space(w_t, o_t, iters=200)
        m = r162.eval_packed(ctx, M_mmap, q_try, e, w_t, o_t)
        print(
            f"  [{tag}] aim={aim:.6f} eta={eta:.1e} cut={cut*1000:.2f} -> "
            f"e1={m['e1_mHa']:.5f} e2={m['e2_mHa']:.6f} gap={m['E_gap']:.6f} "
            f"lam={m['lambda_eff']:.5f} Lam={m['Lambda']:.4f} PASS={m['chemistry_pass']}",
            flush=True,
        )
    del w_opt, Y_opt
    gc.collect()


def probe_lns_15(M_mmap):
    t0 = time.monotonic()
    p15 = g.OUTPUTS_DIR / "15_95_27_repaired_car5.npz"
    with np.load(p15, allow_pickle=False) as z:
        q2 = z["angle_words"][76:].copy()
        e = z["tree_edges"].copy()
        w = z["W"].copy()
    r, b, c = w.shape
    c5 = r162.car5_bits(q2)
    s0 = r162.signed_interior(q2, c5)
    # Continuous angles in their exact signed half-circle:
    # c5==0 -> s in [-32..31], th = s * STEP in [-32*STEP, 31*STEP]
    # c5==1 -> s in [-32..31], th = (64 + s) * STEP in [32*STEP, 95*STEP]
    lo = np.where(c5 == 0, -32.0, 32.0) * r162.STEP
    hi = np.where(c5 == 0, 31.0, 95.0) * r162.STEP
    th0 = np.where(c5 == 0, s0.astype(np.float64), (64 + s0).astype(np.float64)) * r162.STEP

    def fg_th(th_cur, W_cur):
        u_all, amp, _ = forward_all(th_cur, e)
        u_r = u_all.reshape(r, b, r162.N)
        Y = r162.tensor_Y(u_r, W_cur)
        e2sq = 0.0
        GY = np.zeros_like(Y)
        for r0 in range(0, r162.D, 128):
            sl = slice(r0, min(r162.D, r0 + 128))
            blk = Y[:, sl].T @ Y - M_mmap[sl]
            e2sq += float(np.vdot(blk, blk))
            GY += Y[:, sl] @ blk
        gu = np.empty((r * b, r162.N), dtype=np.float64)
        mass = np.empty((r, b), dtype=np.float64)
        for hi_i in range(r):
            K_h = (u_r[hi_i] @ u_r[hi_i].T) ** 2
            G_h = W_cur[hi_i].T @ K_h @ W_cur[hi_i]
            mass[hi_i] = np.sum((W_cur[hi_i] @ G_h) * W_cur[hi_i], axis=-1)
            G_p = 4.0 * (W_cur[hi_i] @ GY[hi_i * c : (hi_i + 1) * c])
            gu[hi_i * b : (hi_i + 1) * b] = 2.0 * np.einsum("bij,bj->bi", r162.unpack_sym(G_p), u_r[hi_i])
        _, _, gt = forward_all(th_cur, e, gu)
        h = np.maximum(1e-16, mass.reshape(-1, 1) * (amp * amp))
        return e2sq, gt, h

    e2sq0, gt0, h0 = fg_th(th0, w)
    # Check how many angles have continuous Newton step |step| > 0.5 ticks (while staying inside [lo, hi])!
    newton_step_ticks = -(0.25 * gt0) / (h0 * r162.STEP)
    clipped_target = np.clip(th0 + newton_step_ticks * r162.STEP, lo, hi)
    eff_ticks = np.abs(clipped_target - th0) / r162.STEP
    gain = (0.25 * gt0) ** 2 / np.maximum(h0, 1e-12)
    print(
        f"\n[LNS PROBE 15/95/27] e2={math.sqrt(e2sq0)*1000:.6f} mHa "
        f"|newton|>0.5tick: {int((eff_ticks > 0.5).sum())} |newton|>1.0tick: {int((eff_ticks > 1.0).sum())} "
        f"max_gain_mHa2={float(gain.max())*1e6:.4f} sum_top2000_gain_mHa2={float(np.sort(gain.ravel())[-2000:].sum())*1e6:.3f} "
        f"t={time.monotonic()-t0:.1f}s rss={g.peak_rss_bytes()/1e6:.1f}MB",
        flush=True,
    )


def main():
    M_mmap, ctx, _ = r162.load_verified_cache()
    probe_lns_15(M_mmap)
    probe_pareto(
        "15_95_27",
        g.OUTPUTS_DIR / "15_95_27_repaired_car5.npz",
        M_mmap,
        ctx,
        [
            (4.055000, 0.0, 0.01955),
            (4.040000, 0.0, 0.01955),
            (4.020000, 0.0, 0.01955),
            (4.040000, 2.0e-7, 0.01955),
            (4.025000, 2.0e-7, 0.01955),
        ],
    )
    probe_pareto(
        "12_111_33",
        g.OUTPUTS_DIR / "12_111_33_repaired_car5.npz",
        M_mmap,
        ctx,
        [
            (4.020000, 0.0, 0.01948),
            (3.980000, 0.0, 0.01948),
            (3.950000, 0.0, 0.01948),
            (3.914908, 0.0, 0.01950),
            (3.914908, 2.0e-7, 0.01950),
            (3.914908, 5.0e-7, 0.01950),
        ],
    )


if __name__ == "__main__":
    main()
