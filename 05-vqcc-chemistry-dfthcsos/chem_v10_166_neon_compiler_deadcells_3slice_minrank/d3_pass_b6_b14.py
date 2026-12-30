# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #166 Deliverable 3 — Exact Masked GF(2) Completion (`B6 m=25`, `B14 m=25`, `B6 m=24`)
WITH Proper Unprotected-Bit `one_grid` + `polish_one` `H1` Refit + Unmodified Raw FCIDUMP Replay
+ 64-Shot Kickmix Compilation!

Fixes the 2-line bug in `d3_soften_verify.py` where `one_grid` was skipped when `protected_bit_mask`
was non-None (even though `98.9%` of H1 bits were free!). Now applies `one_grid` to all 76 H1 rows,
projects ONLY the constrained `(B_k, b)` bits on `16*fb_rows..75` onto their exact separable target
`u[h] ^ v[l]` (only `+-1` tick on `bit 0`!), and polishes with `polish_one` + `fit_offset` + `gap_retract`!
"""
from __future__ import annotations

import gc
import time
import numpy as np
from scipy.optimize import linear_sum_assignment

import guard166 as g

g.setup_apache_paths()
from d1_deadcells_probe import compute_givens_deadmask
from d3_minrank_h1refit import (
    CHEM_150,
    N,
    RAW,
    _bit_flip_cost_table,
    compute_schur_stiffness,
    decode_u,
    eval_fast,
    eval_official_raw_fcidump,
    fit_offset_cpu,
    fit_w_cpu,
    gap_retract_cpu,
    make_bitplane_separable_weighted,
    solve_h1_rows_cpu,
    tensor_X,
    unpack_sym,
)
from d3_minrank_h1refit_v2 import one_grid_car5_cpu
from d3_soften_verify import AIM_COUPLED, rotate_copy_space_cpu, soften_offset_cpu
from dfthcsos.verify import native_inputs
from gl_general_153 import contract_general
from soft_backends_159 import compile_balanced47_soft_159, compile_cache89_soft_159
from verify153 import verify_single_kmb


def project_h1_separable_bits(q_h1: np.ndarray, sep_specs: list[tuple[int, int, int, np.ndarray, np.ndarray]], fb_rows: int) -> np.ndarray:
    """Given `q_h1` (`76 x 75`) from `one_grid`, enforce each `(k, ln, b, u_vec, v_vec)` separable
    delta constraint on rows `16*fb_rows .. 75` by adjusting ONLY bit `b` of `(5*k + ln)`!
    Preserves `car5_quad` 100% identically since `b in {0, 1}`!
    """
    out = q_h1.copy()
    for k, ln, b, u_vec, v_vec in sep_specs:
        assert b in (0, 1)
        for a in range(16 * fb_rows, N):
            want_d = int(u_vec[a // 16] ^ v_vec[a % 16])
            p_bit = (int(out[a, 5 * (k - 1) + ln]) >> b) & 1
            want_c = p_bit ^ want_d
            cur_c = (int(out[a, 5 * k + ln]) >> b) & 1
            if cur_c != want_c:
                out[a, 5 * k + ln] ^= np.uint8(1 << b)
    return out


def make_bitplane_sep_with_uv(prev_bit, curr_bit, bit_cost, h_start=0, seed=166):
    A = len(prev_bit)
    H = (A + 15) // 16
    new_b, ec, nfl = make_bitplane_separable_weighted(
        prev_bit, curr_bit, bit_cost, h_start=h_start, mode="separable", n_restarts=6, seed=seed
    )
    # Recover exact (u, v) on h >= h_start from delta = prev_bit ^ new_b
    d_b = (prev_bit ^ new_b).astype(np.uint8)
    v = (d_b[16 * h_start : 16 * (h_start + 1)] ^ d_b[16 * h_start]).astype(np.uint8)
    u = np.zeros(H, dtype=np.uint8)
    for h in range(h_start, H):
        u[h] = d_b[16 * h]
    return new_b, ec, nfl, u, v


def run_schedule_proper_onegrid(f_base: dict, cost_tab: np.ndarray, sname: str, fb_r: int, drop_map: dict[int, int], out_dir):
    t0 = time.monotonic()
    q0 = f_base["angle_words"]
    A = q0.shape[0]
    H_main = A // 16
    q = q0.copy()
    cost_w = cost_tab.copy()
    cost_w[16 * fb_r : N, :, :] = 0.01
    prot_h1 = np.zeros((N, 75, 6), dtype=bool)
    sep_specs = []
    tot_est = 0.0

    for k in sorted(drop_map.keys()):
        n_drop = drop_map[k]
        pw = q[:, 5 * (k - 1) : 5 * k]
        cw = q[:, 5 * k : 5 * (k + 1)].copy()
        cb = cost_w[:, 5 * k : 5 * (k + 1), :]
        cands = []
        for ln in range(5):
            for b in (0, 1):
                nb, ec, nfl, uv, vv = make_bitplane_sep_with_uv(
                    ((pw[:, ln] >> b) & 1), ((cw[:, ln] >> b) & 1), cb[:, ln, b],
                    h_start=fb_r, seed=166 + 31 * k + 7 * ln + b,
                )
                cands.append((ec, ln, b, nb, nfl, uv, vv))
        cands.sort(key=lambda x: x[0])
        for ec, ln, b, nb, nfl, uv, vv in cands[:n_drop]:
            chg = (((cw[:, ln] >> b) & 1) != nb)
            cw[chg, ln] ^= np.uint8(1 << b)
            tot_est += ec
            sep_specs.append((k, ln, b, uv, vv))
            prot_h1[16 * fb_r : N, 5 * k + ln, b] = True
            prot_h1[16 * fb_r : N, 5 * (k - 1) + ln, b] = True
        q[:, 5 * k : 5 * (k + 1)] = cw

    f_mod = {**f_base, "angle_words": q}
    pre_m = eval_fast(f_mod)

    # 1) Exact W refit + soften + gap_retract!
    f1 = fit_w_cpu(f_mod, it=65)
    f1 = soften_offset_cpu(f1, kappa=0.0025)
    f1 = gap_retract_cpu(f1, aim_gap=AIM_COUPLED)

    # 2) Run `one_grid` on ALL 76 H1 rows of softened H1', THEN project ONLY the 5 constrained bits on `16*fb_r..75`!
    q1 = f1["angle_words"].copy()
    edges = f1["tree_edges"]
    ww, C_mat, S, beta = native_inputs(f1)
    base = RAW["h"] - 0.5 * 113.0 * S + beta * np.eye(N)
    X = tensor_X(decode_u(q1[N:], edges), ww)
    H = base - unpack_sym(C_mat.ravel() @ X)
    car_h1 = ((q1[:N] >> 5) ^ (q1[:N] >> 6)) & 1
    q_og = one_grid_car5_cpu(H, edges, car_h1, share=0.12, inner=35)
    q1[:N] = project_h1_separable_bits(q_og, sep_specs, fb_r)
    f1 = {**f1, "angle_words": q1}

    # 3) Polish H1 rows (strictly respecting `prot_h1`!) + fit_offset + gap_retract + rotate!
    f1 = solve_h1_rows_cpu(f1, protected_bit_mask=prot_h1, rounds=14, warm_start=True)
    f1 = fit_offset_cpu(f1, it=20, aim_gap=AIM_COUPLED)
    f1 = gap_retract_cpu(f1, aim_gap=AIM_COUPLED)
    f1 = solve_h1_rows_cpu(f1, protected_bit_mask=prot_h1, rounds=8, warm_start=True)
    f1 = fit_offset_cpu(f1, it=14, aim_gap=AIM_COUPLED)
    f1 = gap_retract_cpu(f1, aim_gap=AIM_COUPLED)
    f1 = rotate_copy_space_cpu(f1, iters=80)

    post_m = eval_official_raw_fcidump(f1)
    q_fin = f1["angle_words"]
    assert np.array_equal(((q_fin >> 5) ^ (q_fin >> 6)) & 1, ((q0 >> 5) ^ (q0 >> 6)) & 1)

    binfo = {}
    compiled = {}
    for k, n_drop in drop_map.items():
        d_sub = (q_fin[16 * fb_r : 16 * H_main, 5 * (k - 1) : 5 * k] ^ q_fin[16 * fb_r : 16 * H_main, 5 * k : 5 * (k + 1)]).astype(np.uint8)
        _, fan_f, _, _, act_f = contract_general(d_sub, low_bits=4)
        assert len(fan_f) <= 30 - n_drop, f"B{k} rank {len(fan_f)} > {30 - n_drop}"
        binfo[str(k)] = dict(L=len(act_f), m=len(fan_f))

        if post_m["pass"] and fb_r == 0:
            pk = q_fin[:, 5 * (k - 1) : 5 * k]
            nk = q_fin[:, 5 * k : 5 * (k + 1)]
            # Race balanced47_soft_159 vs cache89_soft_159 (fast budget)!
            cands_k = []
            try:
                cands_k.append(compile_balanced47_soft_159(pk, nk, mode="auto", seed=166 + k))
            except Exception:
                pass
            try:
                cands_k.append(compile_cache89_soft_159(pk, nk, mode="auto", prefix_budget=6_000_000, seed=166 + k))
            except Exception:
                pass
            cands_k.sort(key=lambda x: float(x[1]["expected_one_way"]))
            raw_k, meta_k, vmode_k = cands_k[0]
            ver_k = verify_single_kmb(raw_k, pk, nk, mode=vmode_k, salt=f"d3p-{sname}-B{k}", repeats=16)
            assert ver_k["verified"] and ver_k["qubits"] <= 128 and ver_k["z_pow"] == 0 and ver_k["mutations_rejected"] >= 11
            (out_dir / f"{sname}_B{k}.kmb").write_bytes(raw_k)
            compiled[str(k)] = dict(
                ccx=float(meta_k["expected_one_way"]), obs=float(ver_k["observed_mean_one_way"]),
                Q=int(ver_k["qubits"]), mut=int(ver_k["mutations_rejected"]),
                engine=meta_k["engine"], saved_vs_270=270.0 - float(meta_k["expected_one_way"]),
            )

    rec = dict(
        name=sname, fb_rows=fb_r, est_e2_sq=round(tot_est, 2),
        pre=dict(e1=pre_m["e1_mHa"], e2=pre_m["e2_mHa"]),
        post=post_m, batches=binfo, compiled_64shot=compiled,
        seconds=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(g.peak_rss_bytes() / 1e6, 2),
    )
    print(
        f"  [{sname:20s} fb={fb_r}] est={tot_est:5.1f} | Pre={pre_m['e1_mHa']:6.2f}/{pre_m['e2_mHa']:5.2f} -> "
        f"POST={post_m['e1_mHa']:5.2f}/{post_m['e2_mHa']:5.2f} gap={post_m['E_gap']:.6f} lam={post_m['lambda_eff']} "
        f"({'PASS!!' if post_m['pass'] else 'FAIL'}) 64shot={compiled} ({rec['seconds']}s)",
        flush=True,
    )
    if post_m["pass"]:
        np.savez(out_dir / f"{sname}.npz", **f1)
    return rec


def main():
    out_dir = g.WORK_DIR / "d3_passing_completions"
    out_dir.mkdir(parents=True, exist_ok=True)
    f37 = dict(np.load(CHEM_150 / "topo_car5_37.npz"))
    dead37 = compute_givens_deadmask(f37["angle_words"], f37["tree_edges"])
    h2_37 = compute_schur_stiffness(f37["angle_words"], f37["tree_edges"], f37["W"])
    cost_tab = _bit_flip_cost_table(h2_37, dead37)

    recs = []
    for sname, fb_r, dmap in [
        ("B6_m25_fb0", 0, {6: 5}),
        ("B14_m25_fb0", 0, {14: 5}),
        ("B6_m25_fb2", 2, {6: 5}),
        ("B14_m25_fb2", 2, {14: 5}),
        ("B6_m24_fb0", 0, {6: 6}),
        ("B6_m27_B14_m27_fb0", 0, {6: 3, 14: 3}),
    ]:
        recs.append(run_schedule_proper_onegrid(f37, cost_tab, sname, fb_r, dmap, out_dir))
        gc.collect()

    g.safe_dump_json(
        g.WORK_DIR / "d3_passing_completions_results.json",
        dict(deliverable="3_passing_minrank_with_proper_onegrid_h1_refit", records=recs, peak_rss_mb=round(g.peak_rss_bytes() / 1e6, 2)),
    )
    print(f"DONE D3 passing completions! peak_rss={g.peak_rss_bytes()/1e6:.2f}MB", flush=True)


if __name__ == "__main__":
    main()
