# SPDX-License-Identifier: Apache-2.0
"""Breakthrough 3B: Exact E_gap = 3.914912 Manifold Projection for H2_I One-Body Snapping.

Key mathematical insight discovered in exp3:
  d(lambda_eff)/d(E_gap) = (Lambda - E_gap)/lambda_eff ~= 5.955
  d(lambda_eff)/d(Lambda) = E_gap / lambda_eff         ~= 0.0833 (71.5x cheaper!)
By projecting EVERY candidate o step directly onto the exact smooth codimension-1 manifold
  M_gap = { o in R^{RC} : E_gap(o) = E_gap_target }
using fresh-gradient Newton-Raphson iterations (not stale gradient!), we eliminate 100% of
spurious E_gap inflation and spend the ENTIRE Delta lambda_eff budget on the 71.5x cheaper Lambda axis!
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
    E_GAP_FLOOR,
    ROOT,
    load_context,
    peak_rss_bytes,
    rotate_copies_cpu,
    save_json,
    sha256_file,
)
from exp3_h2i_onebody_snap import H2ISnapProblem, export_npz, solve_2const_qp
import numpy as np


def project_onto_gap_manifold(
    prob: H2ISnapProblem, o_init: np.ndarray, gap_target: float, tol: float = 1e-9, max_steps: int = 4
) -> tuple[np.ndarray, dict, bool]:
    """Exact Newton-Raphson projection onto {o : E_gap(o) = gap_target} using fresh gradients."""
    o = o_init.copy()
    for _ in range(max_steps):
        st = prob.eval_exact(o)
        dg = gap_target - st["E_gap"]
        if abs(dg) <= tol:
            return o, st, True
        _, gg, _, _ = prob.jacobian_and_grads(o, st)
        n2 = float(gg @ gg)
        if n2 < 1e-24:
            return o, st, False
        # Damped Newton step if dg is large
        step = (dg / n2) * gg
        sn = float(np.linalg.norm(step))
        if sn > 0.25:
            step *= 0.25 / sn
        o = o + step
    st = prob.eval_exact(o)
    return o, st, abs(st["E_gap"] - gap_target) <= 1e-8


def optimize_on_gap_manifold(
    prob: H2ISnapProblem,
    lambda_limit: float,
    gap_target: float = AIM_GAP,
    max_iter: int = 160,
    allow_copy_rotate: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Riemannian Projected Levenberg-Marquardt on the exact manifold E_gap(o) = gap_target."""
    o = prob.o0.ravel().copy()
    w_cur = prob.w.copy()
    o, st, ok = project_onto_gap_manifold(prob, o, gap_target)
    best_o = o.copy()
    best_w = w_cur.copy()
    best_st = st
    mu = 1e-4
    accepted_iters = 0
    rot_count = 0

    for it in range(max_iter):
        J, gg, gl, gle = prob.jacobian_and_grads(o, st)
        E = st["E_pack"]
        G = J @ J.T
        G.flat[:: prob.rc + 1] += mu
        g_obj = J @ E

        # Tangent equality: gg^T step = gap_target - st["E_gap"] (~0)
        # Inequality: gle^T step <= (lambda_limit - st["lambda_eff"])
        # When we're RIGHT AT lambda_limit, ask for a tiny inward safety margin (-1e-6 * mu_s)
        # so curved steps don't overshoot lambda_limit!
        slack = lambda_limit - st["lambda_eff"]
        rhs_gap = gap_target - st["E_gap"]
        step = solve_2const_qp(G, g_obj, gg, rhs_gap, True, gle, slack)
        snorm = float(np.linalg.norm(step))
        if snorm > 0.5:
            step *= 0.5 / snorm
            snorm = 0.5
        if snorm < 1e-11:
            break

        # If slack is near 0 and linear tangent step might curve slightly above lambda_limit,
        # also prepare a second-order curvature-corrected inward direction along -proj_tangent(gl)!
        gg_u = gg / max(float(np.linalg.norm(gg)), 1e-24)
        gl_tan = gl - float(gl @ gg_u) * gg_u
        gl_tan_norm = float(np.linalg.norm(gl_tan))

        accepted = False
        for alpha in (1.0, 0.5, 0.2, 0.07, 0.02, 0.005):
            for tilt in (0.0, 0.12) if slack < 1e-4 and gl_tan_norm > 1e-12 else (0.0,):
                d_try = alpha * step
                if tilt > 0.0:
                    d_try = d_try - (tilt * alpha * snorm / gl_tan_norm) * gl_tan
                o_proj, st_try, proj_ok = project_onto_gap_manifold(prob, o + d_try, gap_target)
                if not proj_ok:
                    continue
                if st_try["lambda_eff"] <= lambda_limit + 1e-11 and st_try["e1"] < st["e1"] - 1e-10:
                    o = o_proj
                    st = st_try
                    accepted = True
                    accepted_iters += 1
                    if alpha >= 0.5 and tilt == 0.0:
                        mu = max(1e-7, mu * 0.4)
                    elif alpha < 0.2:
                        mu = min(1e2, mu * 2.5)
                    break
            if accepted:
                break

        if accepted:
            if st["e1"] < best_st["e1"]:
                best_o = o.copy()
                best_w = w_cur.copy()
                best_st = st
        else:
            mu *= 8.0
            if mu > 5e2:
                if allow_copy_rotate and rot_count < 2:
                    w_rot, o_rot = rotate_copies_cpu(prob.w, o.reshape(prob.r, prob.c), steps=180)
                    prob.update_w_rotated(w_rot)
                    w_cur = w_rot.copy()
                    o, st, _ = project_onto_gap_manifold(prob, o_rot.ravel(), gap_target)
                    rot_count += 1
                    mu = 1e-3
                    if st["e1"] <= best_st["e1"] + 1e-12 and st["lambda_eff"] <= lambda_limit + 1e-11:
                        best_o = o.copy()
                        best_w = w_cur.copy()
                        best_st = st
                    continue
                break

        if allow_copy_rotate and (it + 1) % 25 == 0 and rot_count < 2:
            w_rot, o_rot = rotate_copies_cpu(prob.w, o.reshape(prob.r, prob.c), steps=150)
            prob.update_w_rotated(w_rot)
            w_cur = w_rot.copy()
            o, st, _ = project_onto_gap_manifold(prob, o_rot.ravel(), gap_target)
            rot_count += 1
            if st["e1"] <= best_st["e1"] + 1e-12 and st["lambda_eff"] <= lambda_limit + 1e-11:
                best_o = o.copy()
                best_w = w_cur.copy()
                best_st = st

    return best_o.reshape(prob.r, prob.c), best_w, dict(
        e1_mHa=best_st["e1_mHa"],
        E_gap=best_st["E_gap"],
        Lambda=best_st["Lambda"],
        lambda_eff=best_st["lambda_eff"],
        delta_o_l2=float(np.linalg.norm(best_o - prob.o0.ravel())),
        delta_o_linf=float(np.max(np.abs(best_o - prob.o0.ravel()))),
        iters_accepted=accepted_iters,
        copy_rotations=rot_count,
    )


def run_all() -> None:
    t0 = time.perf_counter()
    ctx = load_context()
    targets = {
        "champ_100": DIR_100 / "release" / "submission.npz",
        "margin_106": DIR_106 / "exports" / "15_95_29_margin.npz",
        "compressed_106": DIR_106 / "exports" / "15_95_29_compressed.npz",
        "margin_rank20_122": DIR_122 / "families" / "margin_rank20" / "submission.npz",
    }
    exports_dir = ROOT / "exports_h2i"
    exports_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    for name, path in targets.items():
        print(f"\n================ MANIFOLD {name} ================", flush=True)
        p0 = H2ISnapProblem(path, ctx)
        st0 = p0.eval_exact(p0.o0.ravel())
        lam0 = st0["lambda_eff"]
        e1_0 = st0["e1_mHa"]
        print(f"  START: e1={e1_0:.6f} mHa | lam={lam0:.6f} | gap={st0['E_gap']:.9f}", flush=True)

        runs = []
        configs = [
            ("eq3914912_dlam000", lam0, AIM_GAP, False),
            ("eq3914912_dlam001", lam0 + 0.001, AIM_GAP, False),
            ("eq3914912_dlam005", lam0 + 0.005, AIM_GAP, False),
            ("eq3914912_dlam010", lam0 + 0.010, AIM_GAP, False),
            ("eq3914912_rot_dlam000", lam0, AIM_GAP, True),
            ("eq3914912_rot_dlam005", lam0 + 0.005, AIM_GAP, True),
            ("eq3914900_dlam000", lam0, E_GAP_FLOOR + 2e-6, False),
            ("eq3914900_dlam005", lam0 + 0.005, E_GAP_FLOOR + 2e-6, False),
            ("eq3914912_unconst_lam", 60.0, AIM_GAP, False),
        ]
        for tag, llim, gtar, rot in configs:
            pr = H2ISnapProblem(path, ctx)
            o_opt, w_opt, info = optimize_on_gap_manifold(
                pr, lambda_limit=llim, gap_target=gtar, max_iter=55, allow_copy_rotate=rot
            )
            info["tag"] = tag
            info["gap_target"] = gtar
            info["lambda_limit"] = llim
            info["delta_e1_mHa"] = info["e1_mHa"] - e1_0
            info["delta_lam_eff"] = info["lambda_eff"] - lam0
            runs.append(info)
            print(
                f"  [{tag:22s}] e1={info['e1_mHa']:8.4f} mHa (d={info['delta_e1_mHa']:+8.4f}) | "
                f"lam={info['lambda_eff']:.6f} (d={info['delta_lam_eff']:+.6f}) | "
                f"gap={info['E_gap']:.9f} | |do|={info['delta_o_l2']:.4f} | it={info['iters_accepted']}",
                flush=True,
            )
            if tag in ("eq3914912_dlam000", "eq3914912_dlam005", "eq3914912_rot_dlam005", "eq3914900_dlam000"):
                export_npz(path, exports_dir / f"{name}_{tag}.npz", pr.q, w_opt, o_opt)

        results[name] = dict(
            source=str(path),
            start_e1_mHa=e1_0,
            start_lambda_eff=lam0,
            start_E_gap=st0["E_gap"],
            runs=runs,
        )

    out = dict(elapsed_s=round(time.perf_counter() - t0, 2), peak_rss_bytes=peak_rss_bytes(), targets=results)
    save_json(ROOT / "exp3b_manifold_h2i_results.json", out)
    print(f"\nDONE exp3b in {out['elapsed_s']}s | peak RSS = {out['peak_rss_bytes']/1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    run_all()
