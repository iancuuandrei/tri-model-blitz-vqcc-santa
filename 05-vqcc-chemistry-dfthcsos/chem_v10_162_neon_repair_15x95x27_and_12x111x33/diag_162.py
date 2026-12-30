# SPDX-License-Identifier: Apache-2.0
"""Quick diagnostic: fixed-W o-optimization Pareto curve on 15/95/27 + W-refit floor on 12/111/33."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

import guard162 as g
import repair_162 as r162


def opt_o_fixed_W(ctx, M_mmap, q, e, w, u1, p1, Y, o_init, weight_gap, cut_e1, aim=3.914908):
    def fg(z):
        H = ctx["base"] - r162.unpack_sym(z @ Y)
        err, ev, V, _, perm = r162.matched_h1(H, u1)
        e1 = float(np.linalg.norm(err))
        gap = float(ctx["g0"] + np.abs(ev).sum() - ev.sum() + 0.5 * (z @ z))
        ex_e1 = max(0.0, e1 - cut_e1)
        ex_g = max(0.0, gap - aim)
        under_g = max(0.0, aim - gap)
        alpha = 500.0
        loss = 0.5 * alpha * ex_e1 * ex_e1 + 0.5 * weight_gap * ex_g * ex_g + 50.0 * under_g * under_g
        adj = np.empty_like(ev)
        adj[perm] = p1 @ r162.pack_sym(err)
        w1 = alpha * ex_e1 / max(e1, 1e-14)
        g_gap_ev = (weight_gap * ex_g - 100.0 * under_g) * (np.sign(ev) - 1.0)
        dH = -w1 * err + (V * (w1 * adj + g_gap_ev)) @ V.T
        gz = -(Y @ r162.pack_sym(dH)) + (weight_gap * ex_g - 100.0 * under_g) * z
        return loss * 1e4, gz * 1e4

    res = minimize(
        fg, o_init.ravel().copy(), jac=True, method="L-BFGS-B",
        options=dict(maxiter=200, ftol=1e-14, gtol=1e-9),
    )
    o_new = res.x.reshape(o_init.shape)
    w_rot, o_rot = r162.rotate_copy_space(w, o_new, iters=120)
    m = r162.eval_packed(ctx, M_mmap, q, e, w_rot, o_rot)
    return w_rot, o_rot, m


def main():
    M_mmap, ctx, _ = r162.load_verified_cache()

    p15 = g.OUTPUTS_DIR / "15_95_27_repaired_car5.npz"
    with np.load(p15, allow_pickle=False) as z:
        q = z["angle_words"].copy()
        e = z["tree_edges"].copy()
        w = z["W"].copy()
        o = (z["H2_I"] - w.sum(1)).copy()

    u2 = r162.decode_q(q[76:], e).reshape(*w.shape[:2], 76)
    u1 = r162.decode_q(q[:76], e)
    p1 = r162.proj_u(u1)
    Y = r162.tensor_Y(u2, w)
    e2_fixed = r162.eval_pure_e2(u2, w, M_mmap)
    print(f"15/95/27 FIXED W: pure e2 = {e2_fixed:.6f} mHa", flush=True)

    for wg, cut in [
        (0.005, 0.0195),
        (0.02, 0.0195),
        (0.1, 0.0195),
        (0.5, 0.0196),
        (2.0, 0.0197),
        (10.0, 0.0199),
    ]:
        _, _, m = opt_o_fixed_W(ctx, M_mmap, q, e, w, u1, p1, Y, o, wg, cut)
        print(
            f"  wg={wg:6.3f} cut={cut*1000:.2f} -> e1={m['e1_mHa']:.5f} e2={m['e2_mHa']:.6f} "
            f"gap={m['E_gap']:.6f} lam_eff={m['lambda_eff']:.5f} PASS={m['chemistry_pass']}",
            flush=True,
        )

    p12 = g.INPUTS_DIR / "12_111_33_base_car5.npz"
    with np.load(p12, allow_pickle=False) as z:
        q12 = z["angle_words"].copy()
        e12 = z["tree_edges"].copy()
        w12 = z["W"].copy()
        o12 = (z["H2_I"] - w12.sum(1)).copy()
    m12_0 = r162.eval_packed(ctx, M_mmap, q12, e12, w12, o12)
    u12 = r162.decode_q(q12[76:], e12).reshape(*w12.shape[:2], 76)
    w12_p = r162.exact_psd_refit_cpu(u12, w12, M_mmap, sweeps=5)
    e12_p = r162.eval_pure_e2(u12, w12_p, M_mmap)
    w12_g = r162.fit_w_global_cpu(u12, w12_p, M_mmap, maxiter=100)
    e12_g = r162.eval_pure_e2(u12, w12_g, M_mmap)
    print(
        f"12/111/33 W-only refit: init={m12_0['e2_mHa']:.6f} -> psd={e12_p:.6f} -> "
        f"global_W={e12_g:.6f} mHa (delta={e12_g - m12_0['e2_mHa']:+.6f} mHa)",
        flush=True,
    )
    # Also test fixed-W o-opt on 12/111/33!
    u1_12 = r162.decode_q(q12[:76], e12)
    p1_12 = r162.proj_u(u1_12)
    Y12 = r162.tensor_Y(u12, w12_g)
    for wg, cut in [(0.02, 0.0195), (0.1, 0.0195), (1.0, 0.0196), (5.0, 0.0198)]:
        _, _, m = opt_o_fixed_W(ctx, M_mmap, q12, e12, w12_g, u1_12, p1_12, Y12, o12, wg, cut)
        print(
            f"  12/111/33 FIXED W wg={wg:5.2f} cut={cut*1000:.2f} -> e1={m['e1_mHa']:.5f} e2={m['e2_mHa']:.6f} "
            f"gap={m['E_gap']:.6f} lam_eff={m['lambda_eff']:.5f} PASS={m['chemistry_pass']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
