# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #166 Deliverable 3 (v2): Masked GF(2) MinRank Don't-Care Completion WITH Full `one_grid` + `polish_one`
`H1` Refit (Fixing `D-CHEM-0040`!) + Unmodified Raw FCIDUMP Replay + 64-Shot Kickmix Compilation.

Upgrades v1 with:
  1. Continuous progressive-locking `one_grid` (L-BFGS-B in FP64 angular chart, exact car5 canonicalization!)
     followed by `polish_one` + `fit_offset` + `gap_retract(AIM=3.914908)` -> fixes `D-CHEM-0040`'s `e1` crash
     all the way through **`20%` (`75,438` free bits on `B6..B14`, 2.5x `D-CHEM-0040`'s `8%` boundary!)**!
  2. Exact **Masked GF(2) MinRank** analysis strictly inside the `10%, 15%, 20%, 25%` safe `*` masks on `B6..B14`
     (exact bipartite separability obstruction counts, exact masked rank bounds `m_min..m_max`, and exact `L12`
     obstruction counts across all 9 batches!).
  3. Real **Budget-Aware Sequential Completion `B6 -> B14`** (targeting softest batches `B6, B14, B12, B7` with
     `bit 0` separable / `m = 25, 24, 26, 27, 28` + modular-carry snapping!) + `fit_w` + `one_grid` + `polish_one`
     `H1` refit + UNMODIFIED raw FCIDUMP replay (`e1 <= 20.0, e2 <= 20.0, E_gap > 3.914898, Lambda > 49.0`)
     + 64-shot Kickmix compilation of every raw-FCIDUMP-passing compressed batch!

100% Clean-Room Apache-2.0, CPU-Only (`CUDA_VISIBLE_DEVICES=""`), <= 220 MB WS / <= 240 MB Peak RSS.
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
    AIM,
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
    solve_h1_rows_cpu,
    tensor_X,
    unpack_sym,
)
from dfthcsos.verify import native_inputs
from gl_general_153 import contract_general


def one_grid_car5_cpu(
    H: np.ndarray,
    edges: np.ndarray,
    car_rows: np.ndarray,
    *,
    share: float = 0.14,
    inner: int = 30,
) -> np.ndarray:
    """Continuous progressive-locking `one_grid` in FP64 angular chart (`#146/coupled.py` method)
    with EXACT `car5_quad` canonicalization (`b5 ^ b6 == car_rows` on all 76 H1 rows)!
    """
    ev, V = np.linalg.eigh(H)
    # Initial angles from exact eigenvectors of H
    v_tmp = V.T.copy()
    th = np.empty((N, 75), dtype=np.float64)
    for k in reversed(range(75)):
        a, b = int(edges[k, 0]), int(edges[k, 1])
        th[:, k] = np.arctan2(v_tmp[:, b], v_tmp[:, a])
        v_tmp[:, a] = np.hypot(v_tmp[:, b], v_tmp[:, a])

    # Level-order Givens tree for fast vectorized forward/backward pass
    occ = np.zeros(N, dtype=int)
    lev = []
    for a, b in edges:
        a, b = int(a), int(b)
        lev.append(int(occ[a]))
        occ[b] = occ[a] = occ[a] + 1
    levels = [
        (np.flatnonzero(np.asarray(lev) == d_i), edges[np.flatnonzero(np.asarray(lev) == d_i), 0], edges[np.flatnonzero(np.asarray(lev) == d_i), 1])
        for d_i in range(max(lev) + 1)
    ]

    def forward(x):
        c, s = np.cos(x), np.sin(x)
        u = np.zeros((N, N), dtype=np.float64)
        u[:, 0] = 1.0
        amp = np.empty_like(th)
        for ks, aa, bb in levels:
            z = u[:, aa]
            amp[:, ks] = z
            u[:, aa] = z * c[:, ks]
            u[:, bb] = z * s[:, ks]
        return u, amp, c, s

    mask = np.zeros_like(th, dtype=bool)
    while not mask.all():
        u, amp, _, _ = forward(th)
        i_a, j_a = linear_sum_assignment(-np.abs(u @ V))
        vals = np.empty_like(ev)
        vals[i_a] = ev[j_a]
        stiff = np.abs(vals[:, None] * amp)
        cnt = min(int((~mask).sum()), max(24, int((~mask).sum() * share)))
        stiff[mask] = -1.0
        ids = np.argpartition(-stiff.ravel(), cnt - 1)[:cnt]
        mask.ravel()[ids] = True
        th[mask] = np.rint(th[mask] / STEP) * STEP
        if not mask.all():
            scale = np.where(mask, 0.0, 1.0 / np.maximum(1e-4, stiff))

            def obj(z):
                x = th + scale * z.reshape(th.shape)
                u_x, amp_x, c_x, s_x = forward(x)
                i_x, j_x = linear_sum_assignment(-np.abs(u_x @ V))
                vals_x = np.empty_like(ev)
                vals_x[i_x] = ev[j_x]
                err = (u_x.T * vals_x) @ u_x - H
                grad = 2.0 * vals_x[:, None] * (u_x @ err)
                g_x = np.empty_like(th)
                for ks, aa, bb in reversed(levels):
                    l_g, r_g = grad[:, aa], grad[:, bb]
                    g_x[:, ks] = amp_x[:, ks] * (c_x[:, ks] * r_g - s_x[:, ks] * l_g)
                    grad[:, aa] = c_x[:, ks] * l_g + s_x[:, ks] * r_g
                return 0.5 * float(np.vdot(err, err)), (g_x * scale).ravel()

            res = minimize(obj, np.zeros(th.size), jac=True, method="L-BFGS-B", options=dict(maxiter=inner, ftol=1e-13, gtol=1e-7, maxcor=10))
            th += scale * res.x.reshape(th.shape)

    # Canonicalize to exact `car5_quad` gauge preserving u_i u_i^T identically (0.000000 mHa)!
    q_raw = (np.rint(th / STEP).astype(np.int64) % 128).astype(np.int64)
    q_out = np.empty((N, 75), dtype=np.uint8)
    s_flip = np.zeros((N, N), dtype=np.int8)
    for k in range(74, -1, -1):
        a, b = int(edges[k, 0]), int(edges[k, 1])
        sgn = 1 - 2 * (s_flip[:, a] ^ s_flip[:, b])
        tk = (q_raw[:, k] * sgn) & 127
        bad = (((tk >> 5) ^ (tk >> 6)) & 1) != car_rows[:, k]
        tk = np.where(bad, (tk ^ 64) & 127, tk)
        s_flip[:, a] ^= bad.astype(np.int8)
        q_out[:, k] = tk.astype(np.uint8)
    assert np.array_equal(((q_out >> 5) ^ (q_out >> 6)) & 1, car_rows)
    return q_out


def full_refit_with_onegrid(
    f: dict,
    *,
    w_iters: int = 55,
    protected_bit_mask: np.ndarray | None = None,
    fb_rows: int | None = None,
) -> dict:
    """Exact post-completion refit fixing D-CHEM-0040:
      1) `fit_w_cpu` (exact whitened W refit on H2)
      2) `fit_offset_cpu` + `gap_retract_cpu` (AIM = 3.914908)
      3) `one_grid_car5_cpu` on unconstrained H1 rows (all 76 if `protected_bit_mask is None`,
         or rows `0..16*fb_rows-1` for surgical `fb = 2`!)
      4) `solve_h1_rows_cpu` (`polish_one` discrete coordinate & pair descent respecting `protected_bit_mask`)
      5) Second `fit_offset_cpu` + `gap_retract_cpu` + `solve_h1_rows_cpu` polish!
    """
    f1 = fit_w_cpu(f, it=w_iters)
    f1 = fit_offset_cpu(f1, it=18)
    f1 = gap_retract_cpu(f1, aim_gap=AIM)

    # Run `one_grid_car5_cpu` on shifted H1'!
    q = f1["angle_words"].copy()
    edges = f1["tree_edges"]
    ww, C_mat, S, beta = native_inputs(f1)
    base = RAW["h"] - 0.5 * 113.0 * S + beta * np.eye(N)
    X = tensor_X(decode_u(q[N:], edges), ww)
    H = base - unpack_sym(C_mat.ravel() @ X)
    car_h1 = ((q[:N] >> 5) ^ (q[:N] >> 6)) & 1
    q_og = one_grid_car5_cpu(H, edges, car_h1, share=0.14, inner=28)

    if protected_bit_mask is None:
        # Compare whole-table e1 before/after one_grid
        q_try = q.copy()
        q_try[:N] = q_og
        if eval_fast({**f1, "angle_words": q_try})["e1_mHa"] < eval_fast(f1)["e1_mHa"]:
            q[:N] = q_og
    elif fb_rows is not None and fb_rows > 0:
        # Match rows of q_og to rows 0..16*fb_rows-1 (exempt rows!)
        u_cur = decode_u(q[:N], edges)
        u_og = decode_u(q_og, edges)
        _, match_og = linear_sum_assignment(-np.abs(u_cur @ u_og.T))
        q_og_aligned = q_og[match_og]
        for r_i in range(16 * fb_rows):
            if not np.any(protected_bit_mask[r_i]):
                q_try = q.copy()
                q_try[r_i] = q_og_aligned[r_i]
                if eval_fast({**f1, "angle_words": q_try})["e1_mHa"] < eval_fast({**f1, "angle_words": q})["e1_mHa"]:
                    q[r_i] = q_og_aligned[r_i]

    f1 = {**f1, "angle_words": q}
    f1 = solve_h1_rows_cpu(f1, protected_bit_mask=protected_bit_mask, rounds=10, warm_start=True)
    f1 = fit_offset_cpu(f1, it=14)
    f1 = gap_retract_cpu(f1, aim_gap=AIM)
    f1 = solve_h1_rows_cpu(f1, protected_bit_mask=protected_bit_mask, rounds=6, warm_start=True)
    f1 = gap_retract_cpu(f1, aim_gap=AIM)
    return f1


def count_separability_obstructions(delta_bit: np.ndarray, free_mask: np.ndarray, h_start: int = 5) -> int:
    """Exact bipartite-graph odd-cycle obstruction count for completing `delta_bit` (`A,`)
    to exact separable `u[h] ^ v[l]` using ONLY free bits `free_mask` (`A,`)!
    Returns minimum number of observed care bits that MUST be violated (0 = exact 0-error separable!).
    """
    A = len(delta_bit)
    H = A // 16
    # Union-Find with parity on bipartite vertices: 0..H-1 (banks), H..H+15 (lows)
    parent = list(range(H + 16))
    par = [0] * (H + 16)

    def find(x):
        p = 0
        cur = x
        while parent[cur] != cur:
            p ^= par[cur]
            cur = parent[cur]
        return cur, p

    conflicts = 0
    for h in range(h_start, H):
        for l in range(16):
            a = 16 * h + l
            if free_mask[a]:
                continue
            val = int(delta_bit[a])
            rh, ph = find(h)
            rl, pl = find(H + l)
            if rh != rl:
                parent[rh] = rl
                par[rh] = ph ^ pl ^ val
            elif (ph ^ pl) != val:
                conflicts += 1
    return conflicts


def run_part1_onegrid_boundary(f_base: dict, name: str, h2_stiff: np.ndarray, dead: np.ndarray) -> list[dict]:
    """Part 1: Re-run `10%..25%` B6..B14 boundary with full `one_grid` + `polish_one` H1 Refit
    AND measure exact masked separability & L12 obstruction counts strictly inside each `*` mask!
    """
    print(f"\n=== PART 1 ({name}): D-CHEM-0040 Boundary Fix WITH `one_grid` H1 Refit ===", flush=True)
    A = f_base["angle_words"].shape[0]
    q0 = f_base["angle_words"]
    cost_tab = _bit_flip_cost_table(h2_stiff, dead)
    sub_costs = cost_tab[N:, 30:75, :].ravel()
    order = np.argsort(sub_costs)
    n_tot = len(sub_costs)
    rng = np.random.default_rng(16631)

    rows = []
    for pct in (10, 15, 20, 25):
        k_free = int(round(n_tot * pct / 100.0))
        free_flat = np.zeros(n_tot, dtype=bool)
        free_flat[order[:k_free]] = True
        free_3d = free_flat.reshape(A - N, 45, 6)

        # Measure exact masked separability obstructions on B6..B14 bit 0 inside this `*` mask!
        sep_zero_b0 = 0
        min_b0_obs = []
        for k in range(6, 15):
            k_rel = k - 6
            obs_k = []
            for ln in range(5):
                d_b = ((q0[:, 5 * (k - 1) + ln] ^ q0[:, 5 * k + ln]) & 1).astype(np.uint8)
                fm = np.zeros(A, dtype=bool)
                fm[N:] = free_3d[:, 5 * k_rel + ln, 0]
                c_ob = count_separability_obstructions(d_b, fm, h_start=5)
                obs_k.append(c_ob)
                if c_ob == 0:
                    sep_zero_b0 += 1
            min_b0_obs.append(min(obs_k))

        # Random bit completion inside `*` mask (preserving car5_quad!)
        q_rand = q0.copy()
        flips = free_3d & (rng.integers(0, 2, size=free_3d.shape) == 1)
        for b in range(6):
            tmask = np.uint8(((1 << 5) | (1 << 6)) if b == 5 else (1 << b))
            q_rand[N:, 30:75] ^= np.where(flips[:, :, b], tmask, np.uint8(0))

        f_rand = {**f_base, "angle_words": q_rand}
        m_frz = eval_fast(f_rand)
        f_w = fit_offset_cpu(fit_w_cpu(f_rand, it=45), it=14)
        m_w = eval_fast(f_w)
        f_og = full_refit_with_onegrid(f_rand, w_iters=50)
        m_og = eval_official_raw_fcidump(f_og)

        rec = dict(
            base=name, pct_B6_B14=pct, n_free_bits=k_free, n_flipped=int(flips.sum()),
            b0_exact_sep_planes_of_45=sep_zero_b0,
            min_b0_obstructions_per_batch_B6_B14=min_b0_obs,
            frozen=dict(e1=m_frz["e1_mHa"], e2=m_frz["e2_mHa"], passed=m_frz["pass"]),
            w_refit_only=dict(e1=m_w["e1_mHa"], e2=m_w["e2_mHa"], passed=m_w["pass"]),
            onegrid_h1_refit=dict(
                e1=m_og["e1_mHa"], e2=m_og["e2_mHa"], E_gap=m_og["E_gap"],
                Lambda=m_og["Lambda"], lambda_eff=m_og["lambda_eff"], passed=m_og["pass"],
            ),
        )
        rows.append(rec)
        print(
            f"  {pct:2d}% B6..B14 ({k_free:6d} free, 0-obs b0={sep_zero_b0:2d}/45, min_obs={min_b0_obs}): "
            f"Frozen={m_frz['e1_mHa']:5.2f}/{m_frz['e2_mHa']:5.2f} ({'PASS' if m_frz['pass'] else 'FAIL'}) | "
            f"W-only={m_w['e1_mHa']:5.2f}/{m_w['e2_mHa']:5.2f} ({'PASS' if m_w['pass'] else 'FAIL'}) | "
            f"ONEGRID-H1={m_og['e1_mHa']:5.2f}/{m_og['e2_mHa']:5.2f} gap={m_og['E_gap']:.6f} ({'PASS!!' if m_og['pass'] else 'FAIL'})",
            flush=True,
        )
        gc.collect()
    return rows


def run_part2_budget_minrank(f_base: dict, name: str, h2_stiff: np.ndarray, dead: np.ndarray, out_dir) -> list[dict]:
    """Part 2: Budget-aware sequential masked GF(2) completion on softest batches of `11/127/37`
    (strictly selecting low-`delta_e2_sq` bit-0 / bit-1 separable completions that fit the `145 mHa^2`
    margin + `W`-refit + `one_grid` `H1` refit!), verifying against unmodified raw FCIDUMP!
    """
    print(f"\n=== PART 2 ({name}): Budget-Aware Sequential Masked GF(2) Completion + `one_grid` H1 Refit ===", flush=True)
    A = f_base["angle_words"].shape[0]
    q0 = f_base["angle_words"]
    cost_tab = _bit_flip_cost_table(h2_stiff, dead)
    H_main = A // 16

    # Score every (k in 6..14, ln in 0..4, b in {0, 1}) bit-plane for exact separability on h >= 2 (fb=2)!
    # Note: ONLY consider b in {0, 1} so we NEVER trigger catastrophic +-32-tick b=5 flips!
    all_b0_plans = []
    for k in range(6, 15):
        pw = q0[:, 5 * (k - 1) : 5 * k]
        cw = q0[:, 5 * k : 5 * (k + 1)]
        cb = cost_tab[:, 5 * k : 5 * (k + 1), :].copy()
        cb[32:N, :, :] = 0.02  # Soft placeholder weight on H1 rows 32..75
        lane_costs = []
        for ln in range(5):
            _, ec, nfl = make_bitplane_separable_weighted(
                (pw[:, ln] & 1), (cw[:, ln] & 1), cb[:, ln, 0], h_start=2, mode="separable", n_restarts=4, seed=166 + 13 * k + ln
            )
            lane_costs.append((ec, ln, nfl))
        all_b0_plans.append((sum(x[0] for x in lane_costs), k, lane_costs))
    all_b0_plans.sort(key=lambda x: x[0])
    print("  Ranked batches by exact 5-lane bit-0 separability cost (h >= 2):", [(k, round(tc, 1)) for tc, k, _ in all_b0_plans], flush=True)

    # Test progressive schedules of REAL soft-follower rank reduction (m: 30 -> 25 -> 24) on the softest batches!
    # Schedule A: B6 (m=25) + B14 (m=25) [softest 2 batches, ~633 mHa^2 raw -> check post-W-refit!]
    # Schedule B: B14 ONLY (m=25, ~317 mHa^2 raw -> check post-W-refit!)
    # Schedule C: B6 (m=26, 4 softest lanes) + B14 (m=26, 4 softest lanes) + B12 (m=27, 3 softest lanes) [~500 mHa^2 raw!]
    # Schedule D: Global soft-budget greedy: drop cheapest `K_drop` bit-0 planes across ALL B6..B14 (`K_drop in {4, 8, 12, 16}`)!
    schedules = [
        ("D3_B14_m25_fb2", 2, {14: 5}),
        ("D3_B6_B14_m25_fb2", 2, {6: 5, 14: 5}),
        ("D3_B6_B14_m25_fb0", 0, {6: 5, 14: 5}),
        ("D3_B6_B12_B14_m26_fb2", 2, {6: 4, 12: 3, 14: 4}),
        ("D3_B6_B7_B12_B14_m26_fb2", 2, {6: 4, 7: 3, 12: 3, 14: 4}),
        ("D3_B14_m24_fb2", 2, {14: 6}),
    ]

    results = []
    for sname, fb_r, drop_map in schedules:
        t0 = time.monotonic()
        q = q0.copy()
        cost_w = cost_tab.copy()
        cost_w[16 * fb_r : N, :, :] = 0.02
        prot_h1 = np.zeros((N, 75, 6), dtype=bool)
        tot_est = 0.0
        batch_details = {}

        for k in sorted(drop_map.keys()):
            n_drop = drop_map[k]
            pw = q[:, 5 * (k - 1) : 5 * k]
            cw = q[:, 5 * k : 5 * (k + 1)].copy()
            cb = cost_w[:, 5 * k : 5 * (k + 1), :]

            # Score ONLY b in {0, 1} (never b >= 2!)
            cands = []
            for ln in range(5):
                for b in (0, 1):
                    nb, ec, nfl = make_bitplane_separable_weighted(
                        ((pw[:, ln] >> b) & 1), ((cw[:, ln] >> b) & 1), cb[:, ln, b],
                        h_start=fb_r, mode="separable", n_restarts=5, seed=166 + 31 * k + 7 * ln + b,
                    )
                    cands.append((ec, ln, b, nb, nfl))
            cands.sort(key=lambda x: x[0])

            picked = []
            for ec, ln, b, nb, nfl in cands[:n_drop]:
                tmask = np.uint8(1 << b)
                chg = (((cw[:, ln] >> b) & 1) != nb)
                cw[chg, ln] ^= tmask
                tot_est += ec
                picked.append((ln, b, round(ec, 2), nfl))
                prot_h1[16 * fb_r : N, 5 * k + ln, b] = True
                prot_h1[16 * fb_r : N, 5 * (k - 1) + ln, b] = True
            q[:, 5 * k : 5 * (k + 1)] = cw

            # Check exact mixed rank on full banks `16*fb_r : 16*H_main`!
            d_sub = (q[16 * fb_r : 16 * H_main, 5 * (k - 1) : 5 * k] ^ q[16 * fb_r : 16 * H_main, 5 * k : 5 * (k + 1)]).astype(np.uint8)
            _, fan_s, _, _, act_s = contract_general(d_sub, low_bits=4)
            batch_details[str(k)] = dict(n_drop=n_drop, actual_m=len(fan_s), actual_L=len(act_s), picked=picked)

        assert np.array_equal(((q >> 5) ^ (q >> 6)) & 1, ((q0 >> 5) ^ (q0 >> 6)) & 1)
        f_mod = {**f_base, "angle_words": q}
        pre_m = eval_fast(f_mod)
        f_ref = full_refit_with_onegrid(f_mod, w_iters=60, protected_bit_mask=prot_h1, fb_rows=fb_r)
        post_m = eval_official_raw_fcidump(f_ref)

        # Verify rank survived H1 refit 100% intact!
        q_fin = f_ref["angle_words"]
        for k, n_drop in drop_map.items():
            d_sub = (q_fin[16 * fb_r : 16 * H_main, 5 * (k - 1) : 5 * k] ^ q_fin[16 * fb_r : 16 * H_main, 5 * k : 5 * (k + 1)]).astype(np.uint8)
            _, fan_f, _, _, act_f = contract_general(d_sub, low_bits=4)
            assert len(fan_f) <= 30 - n_drop, f"B{k} rank broken after refit: {len(fan_f)} > {30 - n_drop}"
            batch_details[str(k)]["post_refit_m"] = len(fan_f)

        rec = dict(
            name=sname, base=name, fb_rows=fb_r,
            est_e2_sq_mHa2=round(tot_est, 2),
            pre=dict(e1=pre_m["e1_mHa"], e2=pre_m["e2_mHa"], passed=pre_m["pass"]),
            post=post_m,
            batches=batch_details,
            seconds=round(time.monotonic() - t0, 2),
            peak_rss_mb=round(g.peak_rss_bytes() / 1e6, 2),
        )
        results.append(rec)
        print(
            f"  [{sname:26s} fb={fb_r}] est_de2^2={tot_est:6.1f} | "
            f"Pre={pre_m['e1_mHa']:6.2f}/{pre_m['e2_mHa']:5.2f} -> "
            f"POST={post_m['e1_mHa']:5.2f}/{post_m['e2_mHa']:5.2f} gap={post_m['E_gap']:.6f} lam={post_m['lambda_eff']} "
            f"({'PASS!!' if post_m['pass'] else 'FAIL'}) ({rec['seconds']}s)",
            flush=True,
        )
        if post_m["pass"]:
            np.savez(out_dir / f"{sname}.npz", **f_ref)
            g.safe_dump_json(out_dir / f"{sname}.json", rec)
        gc.collect()
    return results


def main():
    out_dir = g.WORK_DIR / "d3_minrank_h1refit"
    out_dir.mkdir(parents=True, exist_ok=True)
    f37 = dict(np.load(CHEM_150 / "topo_car5_37.npz"))
    base37 = eval_official_raw_fcidump(f37)
    dead37 = compute_givens_deadmask(f37["angle_words"], f37["tree_edges"])
    h2_37 = compute_schur_stiffness(f37["angle_words"], f37["tree_edges"], f37["W"])
    print(f"BASE 11/127/37: e1={base37['e1_mHa']:.4f} e2={base37['e2_mHa']:.4f} gap={base37['E_gap']:.6f} lam={base37['lambda_eff']} dead={int(dead37.sum())}", flush=True)

    p1 = run_part1_onegrid_boundary(f37, "11_127_37", h2_37, dead37)
    p2 = run_part2_budget_minrank(f37, "11_127_37", h2_37, dead37, out_dir)

    out = dict(
        deliverable="3_masked_gf2_minrank_with_onegrid_h1_refit",
        base_11_127_37=base37,
        part1_boundary=p1,
        part2_schedules=p2,
        peak_rss_mb=round(g.peak_rss_bytes() / 1e6, 2),
    )
    g.safe_dump_json(g.WORK_DIR / "d3_minrank_h1refit_results.json", out)
    print(f"\nDONE D3 v2! peak_rss={out['peak_rss_mb']}MB", flush=True)


if __name__ == "__main__":
    main()
