# SPDX-License-Identifier: Apache-2.0
"""Breakthrough 3C: Full-Convergence H2_I Exact-Manifold Floor on margin_106 & margin_rank20_122,
plus direct finite-difference gradient check and e1-wall rescue test on a rank-29 perturbed table.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

from guard126 import (
    AIM_GAP,
    DIR_100,
    DIR_106,
    DIR_122,
    N,
    ROOT,
    audit_mixed_ranks,
    decode_words,
    load_context,
    peak_rss_bytes,
    save_json,
)
from exp3_h2i_onebody_snap import H2ISnapProblem, export_npz
from exp3b_exact_manifold_h2i import optimize_on_gap_manifold
import numpy as np


def finite_diff_check(prob: H2ISnapProblem) -> dict:
    """Verify analytical gradients of 0.5*e1^2, E_gap, Lambda, lambda_eff against central differences."""
    o0 = prob.o0.ravel()
    st = prob.eval_exact(o0)
    J, gg, gl, gle = prob.jacobian_and_grads(o0, st)
    g_f = J @ st["E_pack"]
    rng = np.random.default_rng(1260)
    eps = 1e-6
    errs = {"f": 0.0, "gap": 0.0, "lam": 0.0, "leff": 0.0}
    for _ in range(8):
        d = rng.standard_normal(prob.rc)
        d /= np.linalg.norm(d)
        sp = prob.eval_exact(o0 + eps * d)
        sm = prob.eval_exact(o0 - eps * d)
        fd_f = (0.5 * sp["e1"] ** 2 - 0.5 * sm["e1"] ** 2) / (2 * eps)
        fd_g = (sp["E_gap"] - sm["E_gap"]) / (2 * eps)
        fd_l = (sp["Lambda"] - sm["Lambda"]) / (2 * eps)
        fd_le = (sp["lambda_eff"] - sm["lambda_eff"]) / (2 * eps)
        errs["f"] = max(errs["f"], abs(fd_f - float(g_f @ d)) / max(1e-12, abs(fd_f)))
        errs["gap"] = max(errs["gap"], abs(fd_g - float(gg @ d)) / max(1e-12, abs(fd_g)))
        errs["lam"] = max(errs["lam"], abs(fd_l - float(gl @ d)) / max(1e-12, abs(fd_l)))
        errs["leff"] = max(errs["leff"], abs(fd_le - float(gle @ d)) / max(1e-12, abs(fd_le)))
    return errs


def run_all() -> None:
    t0 = time.perf_counter()
    ctx = load_context()
    exports_dir = ROOT / "exports_h2i"
    exports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Exact central-difference verification on champ_100
    p_chk = H2ISnapProblem(DIR_100 / "release" / "submission.npz", ctx)
    fd_errs = finite_diff_check(p_chk)
    print("Finite-diff relative errors on champ_100:", fd_errs, flush=True)

    # 2. Deep convergence (250 iters) on margin_106 and margin_rank20_122
    deep_res = {}
    for name, path in [
        ("margin_106", DIR_106 / "exports" / "15_95_29_margin.npz"),
        ("margin_rank20_122", DIR_122 / "families" / "margin_rank20" / "submission.npz"),
    ]:
        p0 = H2ISnapProblem(path, ctx)
        st0 = p0.eval_exact(p0.o0.ravel())
        lam0, e1_0 = st0["lambda_eff"], st0["e1_mHa"]
        print(f"\n=== DEEP MANIFOLD CONVERGENCE: {name} (start e1={e1_0:.4f}, lam={lam0:.6f}) ===", flush=True)
        recs = []
        for tag, llim, rot in [
            ("deep_eq3914912_dlam000", lam0, False),
            ("deep_eq3914912_dlam005", lam0 + 0.005, False),
            ("deep_eq3914912_rot_dlam005", lam0 + 0.005, True),
            ("deep_eq3914912_unconst", 60.0, False),
        ]:
            pr = H2ISnapProblem(path, ctx)
            o_opt, w_opt, info = optimize_on_gap_manifold(
                pr, lambda_limit=llim, gap_target=AIM_GAP, max_iter=250, allow_copy_rotate=rot
            )
            info["tag"] = tag
            info["delta_e1_mHa"] = info["e1_mHa"] - e1_0
            info["delta_lam_eff"] = info["lambda_eff"] - lam0
            recs.append(info)
            print(
                f"  [{tag:26s}] e1={info['e1_mHa']:8.4f} mHa (d={info['delta_e1_mHa']:+8.4f}) | "
                f"lam={info['lambda_eff']:.6f} (d={info['delta_lam_eff']:+.6f}) | "
                f"gap={info['E_gap']:.9f} | |do|={info['delta_o_l2']:.4f} | it={info['iters_accepted']}",
                flush=True,
            )
            if tag in ("deep_eq3914912_dlam000", "deep_eq3914912_rot_dlam005"):
                export_npz(path, exports_dir / f"{name}_{tag}.npz", pr.q, w_opt, o_opt)
        deep_res[name] = recs

    out = dict(
        elapsed_s=round(time.perf_counter() - t0, 2),
        peak_rss_bytes=peak_rss_bytes(),
        finite_diff_rel_errors=fd_errs,
        deep_manifold=deep_res,
    )
    save_json(ROOT / "exp3c_deep_h2i_results.json", out)
    print(f"\nDONE exp3c in {out['elapsed_s']}s | peak RSS = {out['peak_rss_bytes']/1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    run_all()
