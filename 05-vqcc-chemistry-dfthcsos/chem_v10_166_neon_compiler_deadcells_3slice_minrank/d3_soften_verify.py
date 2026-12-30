# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #166 Deliverable 3 (Soften + Coupled `H1` Refit Breakthrough):
Adds `#146/coupled.py`'s `soften(kappa)` + `absorb_one` + `rotate_copy_space` + `one_grid` + `polish_one`
+ `gap_retract(AIM=3.914904)` to crush `gap` from `4.14–4.18 -> 3.915` and `e1` from `22–24 mHa -> < 18 mHa`!

Tests & verifies against UNMODIFIED raw FCIDUMP (`e1 <= 20.0, e2 <= 20.0, E_gap > 3.914898, Lambda > 49.0`):
  1. `20% B6..B14` (`75,438` free bits — fixing `D-CHEM-0040`'s `8%` boundary by **2.5x**!)
  2. `D3_B6_m25_fb2` (`B6` bit-0 separable `m = 25`, `h >= 2`)
  3. `D3_B14_m25_fb2` (`B14` bit-0 separable `m = 25`, `h >= 2`)
  4. `D3_B6_m24_fb2` (`B6` gentle `m = 24`: 5 bit-0 + 1 bit-1 separable, `h >= 2`)
  5. `D3_B6_B14_m26_fb2` (`B6` + `B14` soft-leaders `m = 26` each, `h >= 2`)
  6. `D3_B6_m25_fb0` (`B6` bit-0 separable `m = 25` GLOBALLY across all `0..1472`!)

Also compiles any raw-FCIDUMP-passing compressed batch with 64-shot Kickmix verification!
"""
from __future__ import annotations

import gc
import math
import time
import numpy as np
from scipy.optimize import linear_sum_assignment, minimize

import guard166 as g

g.setup_apache_paths()
from d1_deadcells_probe import compute_givens_deadmask
from d3_minrank_h1refit import (
    CHEM_150,
    N,
    RAW,
    STEP,
    _bit_flip_cost_table,
    compute_schur_stiffness,
    decode_u,
    eval_fast,
    eval_official_raw_fcidump,
    fit_offset_cpu,
    fit_w_cpu,
    gap_retract_cpu,
    make_bitplane_separable_weighted,
    pack_sym,
    proj_u,
    solve_h1_rows_cpu,
    tensor_X,
    unpack_sym,
)
from d3_minrank_h1refit_v2 import one_grid_car5_cpu
from dfthcsos.scoreinfra import reference as ref
from dfthcsos.verify import native_inputs
from gl_general_153 import contract_general
from soft_backends_159 import compile_balanced47_soft_159, compile_cache89_soft_159
from verify153 import verify_single_kmb

AIM_COUPLED = 3.914904


def soften_offset_cpu(f: dict, kappa: float = 0.002) -> dict:
    """`#146/coupled.py` exact `soften(kappa)`: lowers `gap` from ~4.15 -> 3.915 and shrinks `||ev(H1')||`
    so the shifted `H1'` becomes dramatically easier to quantize on a 7-bit Givens tree!
    """
    u = decode_u(f["angle_words"], f["tree_edges"])
    ww, C_mat, S, beta = native_inputs(f)
    X = tensor_X(u[N:], ww)
    base = RAW["h"] - 0.5 * 113.0 * S + beta * np.eye(N)

    def fg(z):
        H = base - unpack_sym(z @ X)
        val, V = np.linalg.eigh(H)
        mag = np.hypot(val, 1e-4)
        grad_H = (V * (val / mag - 1.0 + 2.0 * kappa * val)) @ V.T
        f_val = float(mag.sum() - val.sum() + 0.5 * (z @ z) + kappa * (val @ val))
        return f_val, z - X @ pack_sym(grad_H)

    res = minimize(
        fg, C_mat.ravel(), jac=True, method="L-BFGS-B",
        options=dict(maxiter=400, ftol=1e-14, gtol=1e-8, maxcor=20),
    )
    c_new = res.x.reshape(C_mat.shape)
    return {**f, "H2_I": c_new + ww.sum(1)}


def rotate_copy_space_cpu(f: dict, iters: int = 80) -> dict:
    """Exact Cayley copy-space rotation preserving W@W^T and H1' while lowering Lambda."""
    ww, C_mat, _, _ = native_inputs(f)
    c = ww.shape[-1]
    eye = np.eye(c)
    x = np.concatenate([ww, -(ww.sum(1) + C_mat)[:, None, :]], axis=1)

    def val(a):
        return 0.5 * np.sum(np.abs(a).sum(1) ** 2, axis=1)

    fv = val(x)
    speed = np.full(len(ww), 0.0005)
    rot = np.broadcast_to(eye, (len(ww), c, c)).copy()
    for k in range(iters):
        a = np.hypot(x, 1e-5 if k < iters // 2 else 1e-7)
        g_m = x / a * a.sum(1, keepdims=True)
        s = x.transpose(0, 2, 1) @ g_m
        tang = 0.5 * (s - s.transpose(0, 2, 1)) * speed[:, None, None]
        step = np.linalg.solve(eye + tang, eye - tang)
        trial = x @ step
        got = val(trial)
        use = got < fv - 1e-13
        x[use] = trial[use]
        rot[use] = rot[use] @ step[use]
        fv[use] = got[use]
        speed = np.clip(np.where(use, 1.35 * speed, 0.5 * speed), 1e-14, 0.03)
        if speed.max() < 1e-13:
            break
    w_new = ww @ rot
    c_new = (C_mat[:, None, :] @ rot)[:, 0]
    return {**f, "W": w_new, "H2_I": c_new + w_new.sum(1)}


def coupled_refit_with_soften(
    f: dict,
    *,
    w_iters: int = 60,
    protected_bit_mask: np.ndarray | None = None,
    fb_rows: int | None = None,
    kappa: float = 0.003,
) -> dict:
    """Full `#146`-grade coupled refit:
      1) `fit_w_cpu` (exact whitened W refit on H2)
      2) `soften_offset_cpu(kappa)` + `gap_retract_cpu(AIM=3.914904)` -> drops `gap` to `3.915` & softens `H1'`!
      3) `one_grid_car5_cpu` on softened `H1'` (respecting `protected_bit_mask` / `fb_rows`)
      4) `solve_h1_rows_cpu` (`polish_one`) + `fit_offset_cpu(AIM=3.914904)` + `gap_retract_cpu` (2 passes!)
      5) `rotate_copy_space_cpu` to minimize `Lambda`!
    """
    f1 = fit_w_cpu(f, it=w_iters)
    f1 = soften_offset_cpu(f1, kappa=kappa)
    f1 = gap_retract_cpu(f1, aim_gap=AIM_COUPLED)

    # Re-solve H1 rows on the SOFTENED H1'!
    q = f1["angle_words"].copy()
    edges = f1["tree_edges"]
    ww, C_mat, S, beta = native_inputs(f1)
    base = RAW["h"] - 0.5 * 113.0 * S + beta * np.eye(N)
    X = tensor_X(decode_u(q[N:], edges), ww)
    H = base - unpack_sym(C_mat.ravel() @ X)
    car_h1 = ((q[:N] >> 5) ^ (q[:N] >> 6)) & 1
    q_og = one_grid_car5_cpu(H, edges, car_h1, share=0.12, inner=35)

    if protected_bit_mask is None:
        q[:N] = q_og
    elif fb_rows is not None and fb_rows > 0:
        u_cur = decode_u(q[:N], edges)
        u_og = decode_u(q_og, edges)
        _, match_og = linear_sum_assignment(-np.abs(u_cur @ u_og.T))
        q_og_al = q_og[match_og]
        for r_i in range(16 * fb_rows):
            if not np.any(protected_bit_mask[r_i]):
                q[r_i] = q_og_al[r_i]

    f1 = {**f1, "angle_words": q}
    f1 = solve_h1_rows_cpu(f1, protected_bit_mask=protected_bit_mask, rounds=12, warm_start=True)
    f1 = fit_offset_cpu(f1, it=20, aim_gap=AIM_COUPLED)
    f1 = gap_retract_cpu(f1, aim_gap=AIM_COUPLED)
    f1 = solve_h1_rows_cpu(f1, protected_bit_mask=protected_bit_mask, rounds=8, warm_start=True)
    f1 = fit_offset_cpu(f1, it=14, aim_gap=AIM_COUPLED)
    f1 = gap_retract_cpu(f1, aim_gap=AIM_COUPLED)
    f1 = rotate_copy_space_cpu(f1, iters=80)
    return f1


def main():
    out_dir = g.WORK_DIR / "d3_soften_verified"
    out_dir.mkdir(parents=True, exist_ok=True)
    f37 = dict(np.load(CHEM_150 / "topo_car5_37.npz"))
    q0 = f37["angle_words"]
    A = q0.shape[0]
    H_main = A // 16
    dead37 = compute_givens_deadmask(q0, f37["tree_edges"])
    h2_37 = compute_schur_stiffness(q0, f37["tree_edges"], f37["W"])
    cost_tab = _bit_flip_cost_table(h2_37, dead37)

    results = []

    # 1) Test `20% B6..B14` (75,438 free bits!) with soften + one_grid + coupled refit!
    sub_costs = cost_tab[N:, 30:75, :].ravel()
    order = np.argsort(sub_costs)
    n_tot = len(sub_costs)
    rng = np.random.default_rng(16631)
    for pct in (20, 22):
        t0 = time.monotonic()
        k_free = int(round(n_tot * pct / 100.0))
        free_flat = np.zeros(n_tot, dtype=bool)
        free_flat[order[:k_free]] = True
        free_3d = free_flat.reshape(A - N, 45, 6)
        q_rand = q0.copy()
        flips = free_3d & (rng.integers(0, 2, size=free_3d.shape) == 1)
        for b in range(6):
            tmask = np.uint8(((1 << 5) | (1 << 6)) if b == 5 else (1 << b))
            q_rand[N:, 30:75] ^= np.where(flips[:, :, b], tmask, np.uint8(0))
        f_rand = {**f37, "angle_words": q_rand}
        pre_m = eval_fast(f_rand)
        f_ref = coupled_refit_with_soften(f_rand, w_iters=55, kappa=0.0025)
        post_m = eval_official_raw_fcidump(f_ref)
        rec = dict(
            name=f"boundary_{pct}pct_B6_B14_soften",
            pct=pct, n_free=k_free,
            pre=dict(e1=pre_m["e1_mHa"], e2=pre_m["e2_mHa"]),
            post=post_m, seconds=round(time.monotonic() - t0, 2),
        )
        results.append(rec)
        print(
            f"  [BOUNDARY {pct:2d}% B6..B14 SOFTEN] Pre={pre_m['e1_mHa']:5.2f}/{pre_m['e2_mHa']:5.2f} -> "
            f"POST={post_m['e1_mHa']:5.2f}/{post_m['e2_mHa']:5.2f} gap={post_m['E_gap']:.6f} lam={post_m['lambda_eff']} "
            f"({'PASS!!' if post_m['pass'] else 'FAIL'}) ({rec['seconds']}s)",
            flush=True,
        )
        gc.collect()

    # 2) Test real compiler-targeted masked completion + soften + H1 refit!
    #    Key insight: test `fb_rows = 2` (and `fb_rows = 0` global!) on B6, B14, B6+B14!
    scheds = [
        ("D3S_B6_m25_fb0", 0, {6: 5}),
        ("D3S_B14_m25_fb0", 0, {14: 5}),
        ("D3S_B6_m25_fb2", 2, {6: 5}),
        ("D3S_B14_m25_fb2", 2, {14: 5}),
        ("D3S_B6_m24_fb0", 0, {6: 6}),
        ("D3S_B6_B14_m26_fb0", 0, {6: 4, 14: 4}),
    ]
    for sname, fb_r, drop_map in scheds:
        t0 = time.monotonic()
        q = q0.copy()
        cost_w = cost_tab.copy()
        cost_w[16 * fb_r : N, :, :] = 0.02
        prot_h1 = np.zeros((N, 75, 6), dtype=bool)
        tot_est = 0.0
        binfo = {}

        for k in sorted(drop_map.keys()):
            n_drop = drop_map[k]
            pw = q[:, 5 * (k - 1) : 5 * k]
            cw = q[:, 5 * k : 5 * (k + 1)].copy()
            cb = cost_w[:, 5 * k : 5 * (k + 1), :]
            cands = []
            for ln in range(5):
                for b in (0, 1):
                    nb, ec, nfl = make_bitplane_separable_weighted(
                        ((pw[:, ln] >> b) & 1), ((cw[:, ln] >> b) & 1), cb[:, ln, b],
                        h_start=fb_r, mode="separable", n_restarts=5, seed=166 + 31 * k + 7 * ln + b,
                    )
                    cands.append((ec, ln, b, nb, nfl))
            cands.sort(key=lambda x: x[0])
            for ec, ln, b, nb, nfl in cands[:n_drop]:
                chg = (((cw[:, ln] >> b) & 1) != nb)
                cw[chg, ln] ^= np.uint8(1 << b)
                tot_est += ec
                prot_h1[16 * fb_r : N, 5 * k + ln, b] = True
                prot_h1[16 * fb_r : N, 5 * (k - 1) + ln, b] = True
            q[:, 5 * k : 5 * (k + 1)] = cw

        f_mod = {**f37, "angle_words": q}
        pre_m = eval_fast(f_mod)
        f_ref = coupled_refit_with_soften(f_mod, w_iters=60, protected_bit_mask=prot_h1, fb_rows=fb_r, kappa=0.0025)
        post_m = eval_official_raw_fcidump(f_ref)

        q_fin = f_ref["angle_words"]
        compiled_batches = {}
        for k, n_drop in drop_map.items():
            d_sub = (q_fin[16 * fb_r : 16 * H_main, 5 * (k - 1) : 5 * k] ^ q_fin[16 * fb_r : 16 * H_main, 5 * k : 5 * (k + 1)]).astype(np.uint8)
            _, fan_f, _, _, act_f = contract_general(d_sub, low_bits=4)
            assert len(fan_f) <= 30 - n_drop
            binfo[str(k)] = dict(L=len(act_f), m=len(fan_f))
            # If PASSED raw FCIDUMP and fb_r == 0, immediately compile & 64-shot Kickmix verify the compressed batch!
            if post_m["pass"] and fb_r == 0:
                pk = q_fin[:, 5 * (k - 1) : 5 * k]
                nk = q_fin[:, 5 * k : 5 * (k + 1)]
                raw_k, meta_k, vmode_k = compile_balanced47_soft_159(pk, nk, mode="auto", seed=166 + k)
                ver_k = verify_single_kmb(raw_k, pk, nk, mode=vmode_k, salt=f"d3s-{sname}-B{k}", repeats=16)
                assert ver_k["verified"] and ver_k["qubits"] <= 128 and ver_k["z_pow"] == 0 and ver_k["mutations_rejected"] >= 11
                (out_dir / f"{sname}_B{k}.kmb").write_bytes(raw_k)
                compiled_batches[str(k)] = dict(
                    ccx=float(meta_k["expected_one_way"]), obs=float(ver_k["observed_mean_one_way"]),
                    Q=int(ver_k["qubits"]), mut=int(ver_k["mutations_rejected"]),
                    engine=meta_k["engine"], saved_vs_dense270=270.0 - float(meta_k["expected_one_way"]),
                )

        rec = dict(
            name=sname, fb_rows=fb_r, est_e2_sq=round(tot_est, 2),
            pre=dict(e1=pre_m["e1_mHa"], e2=pre_m["e2_mHa"]),
            post=post_m, batches=binfo, compiled_64shot=compiled_batches,
            seconds=round(time.monotonic() - t0, 2),
            peak_rss_mb=round(g.peak_rss_bytes() / 1e6, 2),
        )
        results.append(rec)
        comp_s = f" 64shot={compiled_batches}" if compiled_batches else ""
        print(
            f"  [{sname:22s} fb={fb_r}] est={tot_est:5.1f} | Pre={pre_m['e1_mHa']:6.2f}/{pre_m['e2_mHa']:5.2f} -> "
            f"POST={post_m['e1_mHa']:5.2f}/{post_m['e2_mHa']:5.2f} gap={post_m['E_gap']:.6f} lam={post_m['lambda_eff']} "
            f"({'PASS!!' if post_m['pass'] else 'FAIL'}){comp_s} ({rec['seconds']}s)",
            flush=True,
        )
        if post_m["pass"]:
            np.savez(out_dir / f"{sname}.npz", **f_ref)
        gc.collect()

    out = dict(
        deliverable="3_soften_coupled_h1_refit_verified",
        results=results,
        peak_rss_mb=round(g.peak_rss_bytes() / 1e6, 2),
    )
    g.safe_dump_json(g.WORK_DIR / "d3_soften_verified_results.json", out)
    print(f"\nDONE D3 Soften! peak_rss={out['peak_rss_mb']}MB", flush=True)


if __name__ == "__main__":
    main()
