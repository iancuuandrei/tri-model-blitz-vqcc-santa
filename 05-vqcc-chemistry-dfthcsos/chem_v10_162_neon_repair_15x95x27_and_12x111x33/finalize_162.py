# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #162 Final Polish & Exact Unmodified Raw FCIDUMP Verification for 15/95/27 and 12/111/33."""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import guard162 as g
import repair_162 as r162


def optimize_o_fixed_W(
    ctx: dict,
    M_mmap: np.ndarray,
    q: np.ndarray,
    car5_q1: np.ndarray,
    edges: np.ndarray,
    w: np.ndarray,
    o_init: np.ndarray,
    *,
    cut_e1: float = 0.01945,
    weight_gap: float = 0.015,
    aim: float = 3.914908,
    rounds_outer: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Minimize E_gap (and lambda_eff via rotate_copy_space) at EXACTLY FIXED W (0.000000 mHa e2 tax!)."""
    q_cur = q.copy()
    o_cur = o_init.copy()
    u2 = r162.decode_q(q_cur[r162.N :], edges).reshape(*w.shape[:2], r162.N)
    Y = r162.tensor_Y(u2, w)

    for _ in range(rounds_outer):
        u1 = r162.decode_q(q_cur[: r162.N], edges)
        p1 = r162.proj_u(u1)

        def fg(z):
            H = ctx["base"] - r162.unpack_sym(z @ Y)
            err, ev, V, _, perm = r162.matched_h1(H, u1)
            e1 = float(np.linalg.norm(err))
            gap = float(ctx["g0"] + np.abs(ev).sum() - ev.sum() + 0.5 * (z @ z))
            ex_e1 = max(0.0, e1 - cut_e1)
            ex_g = max(0.0, gap - aim)
            under_g = max(0.0, aim - gap)
            alpha = 600.0
            loss = 0.5 * alpha * ex_e1 * ex_e1 + 0.5 * weight_gap * ex_g * ex_g + 50.0 * under_g * under_g
            adj = np.empty_like(ev)
            adj[perm] = p1 @ r162.pack_sym(err)
            w1 = alpha * ex_e1 / max(e1, 1e-14)
            g_gap_ev = (weight_gap * ex_g - 100.0 * under_g) * (np.sign(ev) - 1.0)
            dH = -w1 * err + (V * (w1 * adj + g_gap_ev)) @ V.T
            gz = -(Y @ r162.pack_sym(dH)) + (weight_gap * ex_g - 100.0 * under_g) * z
            return loss * 1e4, gz * 1e4

        res = minimize(
            fg, o_cur.ravel().copy(), jac=True, method="L-BFGS-B",
            options=dict(maxiter=240, ftol=1e-14, gtol=1e-9),
        )
        o_cur = res.x.reshape(o_cur.shape)
        H_new = ctx["base"] - r162.unpack_sym(o_cur.ravel() @ Y)
        q1_new, _, _ = r162.polish_one_car5_cpu(H_new, q_cur[: r162.N], car5_q1, edges, rounds=16)
        q_cur[: r162.N] = q1_new

    w_rot, o_rot = r162.rotate_copy_space(w, o_cur, iters=300)
    m = r162.eval_packed(ctx, M_mmap, q_cur, edges, w_rot, o_rot)
    return q_cur, w_rot, o_rot, m


def main():
    t0 = time.monotonic()
    M_mmap, ctx, cache_meta = r162.load_verified_cache()
    summary = {}

    # =========================================================================
    # TARGET 1: 15_95_27 -> outputs/15_95_27_repaired_car5.npz
    # =========================================================================
    inp15 = g.INPUTS_DIR / "15_95_27_base_car5.npz"
    cur15 = g.OUTPUTS_DIR / "15_95_27_repaired_car5.npz"
    with np.load(inp15, allow_pickle=False) as z0:
        car5_15 = r162.car5_bits(z0["angle_words"]).copy()
    with np.load(cur15, allow_pickle=False) as z:
        q15 = z["angle_words"].copy()
        e15 = z["tree_edges"].copy()
        w15 = z["W"].copy()
        o15 = (z["H2_I"] - w15.sum(1)).copy()

    u2_15 = r162.decode_q(q15[76:], e15).reshape(*w15.shape[:2], 76)
    w15 = r162.exact_psd_refit_cpu(u2_15, w15, M_mmap, sweeps=4)
    w15 = r162.fit_w_global_cpu(u2_15, w15, M_mmap, maxiter=160)
    q15_f, w15_f, o15_f, m15_f = optimize_o_fixed_W(
        ctx, M_mmap, q15, car5_15[:76], e15, w15, o15,
        cut_e1=0.01945, weight_gap=0.02, aim=3.914908, rounds_outer=2,
    )
    print(
        f"[15_95_27 FINAL noret_oopt] e1={m15_f['e1_mHa']:.6f} e2={m15_f['e2_mHa']:.6f} "
        f"gap={m15_f['E_gap']:.6f} lam={m15_f['lambda_eff']:.5f} PASS={m15_f['chemistry_pass']} "
        f"t={time.monotonic()-t0:.1f}s rss={g.peak_rss_bytes()/1e6:.1f}MB",
        flush=True,
    )
    r162.save_car5_npz(cur15, ctx, q15_f, car5_15, e15, w15_f, o15_f)
    gc.collect()
    raw15 = r162.run_raw_verify(cur15, inp15)
    print(
        f"[15_95_27 RAW VERIFY] PASS={raw15['chemistry_pass']} e1={raw15['e1_mHa']:.6f} "
        f"e2={raw15['e2_mHa']:.6f} lam={raw15['lambda_eff']:.6f} gap={raw15['E_gap']:.6f} "
        f"car5_diff={raw15['contract']['car5_diff_total']} max_U_diff={raw15['contract']['max_U_diff']:.2e} "
        f"raw_rss={raw15['peak_rss_mb']}MB",
        flush=True,
    )
    g.safe_dump_json(g.LOGS_DIR / "raw_output_15_95_27.json", raw15)
    summary["15_95_27"] = dict(packed=m15_f, raw=raw15)

    # =========================================================================
    # TARGET 2: 12_111_33 -> test noret_oopt (max e2 headroom) AND 2-pass low-lam!
    # =========================================================================
    inp12 = g.INPUTS_DIR / "12_111_33_base_car5.npz"
    cur12 = g.OUTPUTS_DIR / "12_111_33_repaired_car5.npz"
    lowlam12 = g.OUTPUTS_DIR / "12_111_33_repaired_lowlam_car5.npz"
    with np.load(inp12, allow_pickle=False) as z0:
        car5_12 = r162.car5_bits(z0["angle_words"]).copy()
    with np.load(cur12, allow_pickle=False) as z:
        q12 = z["angle_words"].copy()
        e12 = z["tree_edges"].copy()
        w12 = z["W"].copy()
        o12 = (z["H2_I"] - w12.sum(1)).copy()

    u2_12 = r162.decode_q(q12[76:], e12).reshape(*w12.shape[:2], 76)
    w12 = r162.exact_psd_refit_cpu(u2_12, w12, M_mmap, sweeps=4)
    w12 = r162.fit_w_global_cpu(u2_12, w12, M_mmap, maxiter=160)

    # Candidate A: Max e2 headroom (`noret_oopt`: e2 = 19.66240 mHa -> 13.39 mHa^2 headroom, +23.4% vs input!)
    q12_nr, w12_nr, o12_nr, m12_nr = optimize_o_fixed_W(
        ctx, M_mmap, q12, car5_12[:76], e12, w12, o12,
        cut_e1=0.01940, weight_gap=0.02, aim=3.914908, rounds_outer=2,
    )
    print(
        f"[12_111_33 CAND-A noret_oopt] e1={m12_nr['e1_mHa']:.6f} e2={m12_nr['e2_mHa']:.6f} "
        f"gap={m12_nr['E_gap']:.6f} lam={m12_nr['lambda_eff']:.5f} PASS={m12_nr['chemistry_pass']} "
        f"t={time.monotonic()-t0:.1f}s rss={g.peak_rss_bytes()/1e6:.1f}MB",
        flush=True,
    )

    # Candidate B: 2-pass coupled_fit at aim=3.914908 with post-polish_one warm re-opt (maximize e2 + lam!)
    Y12 = r162.tensor_Y(u2_12, w12_nr)
    w_s, o_s = r162.gap_retract(ctx, Y12, w12_nr.copy(), o12_nr.copy(), aim=3.914908)
    q_b = q12_nr.copy()
    best_b = None
    for tag_b, eta_b, cut_b in [
        ("p1_eta0", 0.0, 0.01950),
        ("p2_eta1.5e-7", 1.5e-7, 0.01950),
        ("p3_eta3.0e-7", 3.0e-7, 0.01950),
        ("p4_eta4.5e-7", 4.5e-7, 0.01950),
    ]:
        w_s, o_s, _ = r162.coupled_fit_cpu(
            ctx, M_mmap, q_b, e12, w_s, o_s,
            num=360, alpha=16.0, eta=eta_b, cut=cut_b, aim=3.914908,
        )
        Y_b = r162.tensor_Y(u2_12, w_s)
        H_b = ctx["base"] - r162.unpack_sym(o_s.ravel() @ Y_b)
        q1_b, _, _ = r162.polish_one_car5_cpu(H_b, q_b[:76], car5_12[:76], e12, rounds=14)
        q_b[:76] = q1_b
        w_s, o_s = r162.rotate_copy_space(w_s, o_s, iters=250)
        mb = r162.eval_packed(ctx, M_mmap, q_b, e12, w_s, o_s)
        print(
            f"  [12_111_33 CAND-B {tag_b:12s}] e1={mb['e1_mHa']:.6f} e2={mb['e2_mHa']:.6f} "
            f"gap={mb['E_gap']:.6f} lam={mb['lambda_eff']:.5f} PASS={mb['chemistry_pass']} t={time.monotonic()-t0:.1f}s",
            flush=True,
        )
        if mb["chemistry_pass"] and mb["e2_mHa"] < 19.726916 and mb["e1_mHa"] <= 19.50:
            if best_b is None or mb["lambda_eff"] < best_b[4]["lambda_eff"]:
                best_b = (tag_b, q_b.copy(), w_s.copy(), o_s.copy(), mb)

    # Primary output for job_04dc_v2: Candidate A (max e2 headroom: 19.66240 mHa -> 13.39 mHa^2!)
    r162.save_car5_npz(cur12, ctx, q12_nr, car5_12, e12, w12_nr, o12_nr)
    gc.collect()
    raw12 = r162.run_raw_verify(cur12, inp12)
    print(
        f"[12_111_33 PRIMARY RAW VERIFY] PASS={raw12['chemistry_pass']} e1={raw12['e1_mHa']:.6f} "
        f"e2={raw12['e2_mHa']:.6f} lam={raw12['lambda_eff']:.6f} gap={raw12['E_gap']:.6f} "
        f"car5_diff={raw12['contract']['car5_diff_total']} max_U_diff={raw12['contract']['max_U_diff']:.2e} "
        f"raw_rss={raw12['peak_rss_mb']}MB",
        flush=True,
    )
    g.safe_dump_json(g.LOGS_DIR / "raw_output_12_111_33.json", raw12)
    summary["12_111_33"] = dict(packed=m12_nr, raw=raw12)

    if best_b is not None:
        r162.save_car5_npz(lowlam12, ctx, best_b[1], car5_12, e12, best_b[2], best_b[3])
        gc.collect()
        raw12_ll = r162.run_raw_verify(lowlam12, inp12)
        print(
            f"[12_111_33 LOW-LAM ALT RAW VERIFY ({best_b[0]})] PASS={raw12_ll['chemistry_pass']} "
            f"e1={raw12_ll['e1_mHa']:.6f} e2={raw12_ll['e2_mHa']:.6f} lam={raw12_ll['lambda_eff']:.6f} "
            f"gap={raw12_ll['E_gap']:.6f} car5_diff={raw12_ll['contract']['car5_diff_total']} "
            f"max_U_diff={raw12_ll['contract']['max_U_diff']:.2e} raw_rss={raw12_ll['peak_rss_mb']}MB",
            flush=True,
        )
        g.safe_dump_json(g.LOGS_DIR / "raw_output_12_111_33_lowlam.json", raw12_ll)
        summary["12_111_33_lowlam_alt"] = dict(stage=best_b[0], packed=best_b[4], raw=raw12_ll)

    g.safe_dump_json(g.LOGS_DIR / "finalize_summary.json", summary)
    print(f"[finalize_162] ALL DONE in {time.monotonic()-t0:.1f}s peak_rss={g.peak_rss_bytes()/1e6:.2f}MB", flush=True)


if __name__ == "__main__":
    main()
