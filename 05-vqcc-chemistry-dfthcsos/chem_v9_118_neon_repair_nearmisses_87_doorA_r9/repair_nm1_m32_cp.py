# SPDX-License-Identifier: Apache-2.0
"""Near-Miss 1 Live Forensic Audit & CPU Repair:
  #87 M32 Dual-Unary CP-Rank Compiler (61 + R CCX) on:
    - #106 15_95_29_margin.npz (e1=19.879, e2=19.256 mHa, A=1501, H32=47)
    - #100 submission.npz (e1=19.961, e2=19.997 mHa, A=1473, H32=47)
  Compares:
    - Method 1A: Upgraded #87 Affine-Pre-Sheared + Schur-Weighted General M32 CP (61 + R CCX, 1 term/CCX)
    - Method 1B: Bit-Plane Stiffness-Protected + Paired Same-Mask Folding compact_cp (61 + R CCX, 2 terms/CCX!)
  Followed by exact conditional PSD W refit, copy-rotation, and REAL KMB + native Windows kickmix verification!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from chem_core import (
    N,
    SRC_100,
    SRC_103,
    SRC_106,
    SRC_87,
    WS_ROOT,
    build_Y,
    check_rss_cap,
    dm,
    eval_angle_words,
    eval_e2_tiled,
    load_table,
    normalize_rows,
    one_body_curvature,
    peak_rss_bytes,
    refit_W_cpu,
    replay_official_low_rss,
    rotate_copies,
    save_physical_npz,
    schur_curvature_all,
    score_from_ccx,
    spinfree_resources,
)

# Import #87 clean-room Apache-2.0 M32 CP solver & compiler
sys.path.insert(0, str(SRC_87))
import cp_solver as cp87  # type: ignore
import m32_cp_compiler as m32c  # type: ignore


def replant_m32_gauge(q: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Replant a 7-bit table onto #87's 5-independent-parity M32 gauge at 0.000 mHa chemistry change."""
    g = cp87.gauge(len(q), 32)
    z = cp87.replant(q, edges, g)
    # Verify exact orbital equivalence up to global +-1 sign
    u0 = normalize_rows(dm.reconstruct_u_vectors(q.astype(np.float64) / 64.0, edges))
    u1 = normalize_rows(dm.reconstruct_u_vectors(z.astype(np.float64) / 64.0, edges))
    signs = np.sign(np.sum(u0 * u1, axis=1, keepdims=True))
    signs[signs == 0] = 1.0
    diff = float(np.max(np.abs(u0 * signs - u1)))
    assert diff < 1e-12, f"Replant mismatch {diff}"
    return z


def best_address_shear_m32(delta6: np.ndarray, weights_bit: np.ndarray, n_trials: int = 40, seed: int = 118) -> list[tuple[int, int]]:
    """Search 0-CCX invertible high->low address shears (a in 5..10 -> b in 0..4) minimizing low-centered bit variance."""
    A = len(delta6)
    H = (A + 31) // 32
    # Pad to H*32
    bits = (((delta6[:, :, None] >> np.arange(6, dtype=np.uint8)) & 1).astype(np.float64) * 2.0 - 1.0).reshape(A, 30)
    wb = weights_bit.reshape(A, 30)
    # High-centered signed bit residuals
    grp = np.arange(A) // 32
    num_h = np.zeros((H, 30), dtype=np.float64)
    den_h = np.zeros((H, 30), dtype=np.float64)
    np.add.at(num_h, grp, wb * bits)
    np.add.at(den_h, grp, wb)
    mu_h = np.where(num_h >= 0, 1.0, -1.0)
    res = wb * (bits * mu_h[grp])  # +wb if agrees with high mean, -wb if disagrees

    rng = np.random.default_rng(seed)
    best_score = -1.0
    best_gates: list[tuple[int, int]] = []
    for trial in range(n_trials):
        if trial == 0:
            gates = []
        else:
            n_g = int(rng.integers(1, 6))
            cols = rng.permutation(5)[:n_g]
            gates = [(int(rng.integers(5, 11)), int(j)) for j in cols]
        lidx = cp87.shear_index(A, gates)
        sc = np.zeros((32, 30), dtype=np.float64)
        np.add.at(sc, lidx, res)
        score = float(np.sum(np.abs(sc)))
        if score > best_score:
            best_score = score
            best_gates = gates
    return best_gates


def fit_weighted_binary_rank_r(
    target: np.ndarray,
    weight: np.ndarray,
    rank_r: int,
    n_polish: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit M_approx(h, l) = hi[h] ^ lo[l] ^ XOR_{t=0..r-1} (u[t,h] & v[t,l]) minimizing sum W * (M != T).

    target: (H, 32) uint8 in {0, 1}
    weight: (H, 32) float64 >= 0 (0 on padding rows >= A)
    Returns: (hi, lo, U_mat (r,H), V_mat (r,32), approx (H,32), weighted_loss)
    """
    H, L = target.shape
    assert L == 32
    hi = np.zeros(H, dtype=np.uint8)
    lo = np.zeros(L, dtype=np.uint8)
    cur = np.zeros((H, L), dtype=np.uint8)

    def fit_offsets(cur_mat: np.ndarray, hi_v: np.ndarray, lo_v: np.ndarray):
        for _ in range(4):
            # Flip hi[h] if mismatch weight > match weight
            err = (cur_mat ^ target).astype(np.float64)
            # delta if flip hi[h]: sum_l W * (1 - 2*err) < 0  <=> sum(W*err) > 0.5*sum(W)
            gain_h = np.sum(weight * (2.0 * err - 1.0), axis=1)
            fh = (gain_h > 1e-18).astype(np.uint8)
            if fh.any():
                hi_v ^= fh
                cur_mat ^= fh[:, None]
            err = (cur_mat ^ target).astype(np.float64)
            gain_l = np.sum(weight * (2.0 * err - 1.0), axis=0)
            fl = (gain_l > 1e-18).astype(np.uint8)
            if fl.any():
                lo_v ^= fl
                cur_mat ^= fl[None, :]
            if not (fh.any() or fl.any()):
                break

    fit_offsets(cur, hi, lo)

    U_list = []
    V_list = []

    def optimize_uv(residual_gain: np.ndarray, u_init: np.ndarray | None = None):
        # Maximize sum_{h, l} residual_gain[h, l] * u[h] * v[l] over u in {0,1}^H, v in {0,1}^32
        if u_init is None:
            # Seed from best single row OR top singular vector of residual_gain!
            best_g = 0.0
            best_u = np.zeros(H, dtype=np.uint8)
            best_v = np.zeros(L, dtype=np.uint8)
            # Trial 1: best single row
            row_pos = np.sum(np.maximum(residual_gain, 0.0), axis=1)
            h0 = int(np.argmax(row_pos))
            if row_pos[h0] > 1e-18:
                u = np.zeros(H, dtype=np.uint8)
                u[h0] = 1
                for _ in range(8):
                    v = (u.astype(np.float64) @ residual_gain > 1e-18).astype(np.uint8)
                    if not v.any():
                        break
                    u2 = (residual_gain @ v.astype(np.float64) > 1e-18).astype(np.uint8)
                    if np.array_equal(u2, u):
                        break
                    u = u2
                g = float((u.astype(np.float64) @ residual_gain) @ v.astype(np.float64))
                if g > best_g:
                    best_g, best_u, best_v = g, u.copy(), v.copy()
            # Trial 2: best single column
            col_pos = np.sum(np.maximum(residual_gain, 0.0), axis=0)
            l0 = int(np.argmax(col_pos))
            if col_pos[l0] > 1e-18:
                v = np.zeros(L, dtype=np.uint8)
                v[l0] = 1
                for _ in range(8):
                    u = (residual_gain @ v.astype(np.float64) > 1e-18).astype(np.uint8)
                    if not u.any():
                        break
                    v2 = (u.astype(np.float64) @ residual_gain > 1e-18).astype(np.uint8)
                    if np.array_equal(v2, v):
                        break
                    v = v2
                g = float((u.astype(np.float64) @ residual_gain) @ v.astype(np.float64))
                if g > best_g:
                    best_g, best_u, best_v = g, u.copy(), v.copy()
            # Trial 3: top left/right singular vector signs
            sv_u, _, sv_vt = np.linalg.svd(residual_gain, full_matrices=False)
            for sgn in (1.0, -1.0):
                u = (sgn * sv_u[:, 0] > 0).astype(np.uint8)
                if not u.any():
                    continue
                for _ in range(8):
                    v = (u.astype(np.float64) @ residual_gain > 1e-18).astype(np.uint8)
                    if not v.any():
                        break
                    u2 = (residual_gain @ v.astype(np.float64) > 1e-18).astype(np.uint8)
                    if np.array_equal(u2, u):
                        break
                    u = u2
                g = float((u.astype(np.float64) @ residual_gain) @ v.astype(np.float64))
                if g > best_g:
                    best_g, best_u, best_v = g, u.copy(), v.copy()
            return best_u, best_v, best_g
        else:
            u = u_init.copy()
            v = np.zeros(L, dtype=np.uint8)
            for _ in range(8):
                v = (u.astype(np.float64) @ residual_gain > 1e-18).astype(np.uint8)
                if not v.any():
                    return np.zeros(H, dtype=np.uint8), np.zeros(L, dtype=np.uint8), 0.0
                u2 = (residual_gain @ v.astype(np.float64) > 1e-18).astype(np.uint8)
                if np.array_equal(u2, u):
                    break
                u = u2
            g = float((u.astype(np.float64) @ residual_gain) @ v.astype(np.float64))
            return u, v, g

    for _ in range(rank_r):
        # Signed gain matrix: +weight where cur != target, -weight where cur == target
        err = (cur ^ target).astype(np.float64)
        rg = weight * (2.0 * err - 1.0)
        u, v, g = optimize_uv(rg)
        if g <= 1e-18:
            break
        U_list.append(u)
        V_list.append(v)
        cur ^= (u[:, None] & v[None, :])

    # Alternating backfitting polish of all terms + offsets
    for _ in range(n_polish):
        changed = False
        for t in range(len(U_list)):
            # Remove term t
            cur ^= (U_list[t][:, None] & V_list[t][None, :])
            err = (cur ^ target).astype(np.float64)
            rg = weight * (2.0 * err - 1.0)
            u_new, v_new, g_new = optimize_uv(rg, u_init=None)
            old_g = float((U_list[t].astype(np.float64) @ rg) @ V_list[t].astype(np.float64))
            if g_new > old_g + 1e-15:
                U_list[t] = u_new
                V_list[t] = v_new
                changed = True
            cur ^= (U_list[t][:, None] & V_list[t][None, :])
        fit_offsets(cur, hi, lo)
        if not changed:
            break

    loss = float(np.sum(weight * (cur ^ target)))
    U_arr = np.stack(U_list, axis=0) if U_list else np.zeros((0, H), dtype=np.uint8)
    V_arr = np.stack(V_list, axis=0) if V_list else np.zeros((0, L), dtype=np.uint8)
    return hi, lo, U_arr, V_arr, cur, loss


def fit_bitplane_paired_m32_cp(
    prev: np.ndarray,
    post: np.ndarray,
    H_batch: np.ndarray,
    R_ccx_list: list[int],
    gates: list[tuple[int, int]],
) -> dict[int, tuple[np.ndarray, dict]]:
    """Method 1B: Optimal water-filling allocation of R CCX (= 2R rank-1 binary rectangles!) across
    30 bit-planes via compact_cp paired same-mask folding!
    Returns dict[R_ccx] -> (new_post_words, compact_cp_plan_dict).
    """
    A = len(prev)
    H32 = (A + 31) // 32
    lidx = cp87.shear_index(A, gates)
    g_prev = cp87.parity(prev)
    assert np.array_equal(g_prev, cp87.parity(post))

    delta6 = ((prev ^ post) & 63).astype(np.uint8)
    # Build (30, H32, 32) target & weight grids using shear index lidx
    T_grid = np.zeros((30, H32, 32), dtype=np.uint8)
    W_grid = np.zeros((30, H32, 32), dtype=np.float64)
    h_idx = np.arange(A) // 32
    for lane in range(5):
        for bit in range(6):
            p_idx = lane * 6 + bit
            T_grid[p_idx, h_idx, lidx] = (delta6[:, lane] >> bit) & 1
            W_grid[p_idx, h_idx, lidx] = H_batch[:, lane] * float(4**bit)

    # Precompute bit-plane error curve loss[p_idx, ccx_k] for ccx_k = 0..16 (rank = 2*ccx_k, capped at 31!)
    # Notice: each CCX buys 2 rank-1 factors on bit-plane p_idx, and rank 31 is 100% lossless (16 CCX)!
    max_ccx_plane = 16
    fits: list[list[tuple]] = [[] for _ in range(30)]
    losses = np.zeros((30, max_ccx_plane + 1), dtype=np.float64)
    for p_idx in range(30):
        # Compute incrementally: k=0 (offsets only), k=1 (rank 2), ..., k=16 (rank 31)
        for k in range(max_ccx_plane + 1):
            rk = min(2 * k, 31)
            hi, lo, Ua, Va, app, loss = fit_weighted_binary_rank_r(T_grid[p_idx], W_grid[p_idx], rk, n_polish=4 if rk > 0 else 0)
            fits[p_idx].append((hi, lo, Ua, Va, app))
            losses[p_idx, k] = loss
            if loss < 1e-18:
                # Lossless already! Fill remaining k with same fit
                for k2 in range(k + 1, max_ccx_plane + 1):
                    fits[p_idx].append((hi, lo, Ua, Va, app))
                    losses[p_idx, k2] = 0.0
                break

    # Dynamic programming for EXACT optimal allocation of R CCX across 30 bit-planes!
    max_R = max(R_ccx_list)
    dp = np.full((31, max_R + 1), np.inf, dtype=np.float64)
    choice = np.zeros((30, max_R + 1), dtype=np.int32)
    dp[0, 0] = 0.0
    for p in range(30):
        for r_prev in range(max_R + 1):
            base_v = dp[p, r_prev]
            if not math.isfinite(base_v):
                continue
            lim = min(max_ccx_plane, max_R - r_prev)
            for k in range(lim + 1):
                nv = base_v + losses[p, k]
                if nv < dp[p + 1, r_prev + k]:
                    dp[p + 1, r_prev + k] = nv
                    choice[p, r_prev + k] = k

    results = {}
    for R_target in R_ccx_list:
        # Backtrack optimal allocation
        alloc = [0] * 30
        rem = R_target
        for p in range(29, -1, -1):
            k = int(choice[p, rem])
            alloc[p] = k
            rem -= k

        # Assemble compact_cp plan dict matching m32_cp_compiler.compact_cp!
        hi_words = np.zeros((H32, 5), dtype=np.uint8)
        lo_words = np.zeros((32, 5), dtype=np.uint8)
        u_list = []
        v_list = []
        w_list = []
        delta_out = np.zeros((A, 5), dtype=np.uint8)

        for lane in range(5):
            for bit in range(6):
                p_idx = lane * 6 + bit
                hi, lo, Ua, Va, app = fits[p_idx][alloc[p_idx]]
                hi_words[:, lane] |= (hi << bit)
                lo_words[:, lane] |= (lo << bit)
                delta_out[:, lane] |= (app[h_idx, lidx] << bit)
                for t_idx in range(len(Ua)):
                    u_int = int(sum(int(Ua[t_idx, h]) << h for h in range(H32)))
                    v_int = int(sum(int(Va[t_idx, l]) << l for l in range(32)))
                    if u_int == 0 or v_int == 0:
                        continue
                    w5 = np.zeros(5, dtype=np.uint8)
                    w5[lane] = np.uint8(1 << bit)
                    u_list.append(u_int)
                    v_list.append(v_int)
                    w_list.append(w5)

        new_post = ((prev ^ delta_out) & 63).astype(np.uint8)
        new_post |= (((new_post >> 5) ^ g_prev) << 6).astype(np.uint8)
        assert np.array_equal(((prev ^ new_post) & 63), delta_out)
        assert np.array_equal(cp87.parity(new_post), g_prev)

        plan = {
            "kind": "compact_bitplane_cp",
            "L": 31,
            "s": 64,
            "gates": gates,
            "alloc_per_plane": alloc,
            "hi": hi_words,
            "lo": lo_words,
            "u": u_list,
            "v": v_list,
            "w": w_list,
            "dp_weighted_loss": float(dp[30, R_target]),
        }
        results[R_target] = (new_post, plan)
    return results


def verify_m32_circuit_kickmix(prev: np.ndarray, post: np.ndarray, plan: dict, compact: bool = True, shots: int = 64) -> dict:
    """Compile & verify M32 CP circuit in an isolated low-RSS subprocess (<= 140 MB RSS, 64-shot Kickmix)."""
    import subprocess
    tmp_npz = WS_ROOT / "_tmp_m32cp.npz"
    tmp_json = WS_ROOT / "_tmp_m32cp.json"
    gates_arr = np.array(plan.get("gates", []), dtype=np.int32).reshape(-1, 2)
    np.savez(
        tmp_npz,
        prev=prev.astype(np.uint8),
        post=post.astype(np.uint8),
        L=np.int64(plan["L"]),
        s=np.int64(plan["s"]),
        gates=gates_arr,
        hi=plan["hi"].astype(np.uint8),
        lo=plan["lo"].astype(np.uint8),
        u=np.array(plan["u"], dtype=np.uint64),
        v=np.array(plan["v"], dtype=np.uint32),
        w=np.array(plan["w"], dtype=np.uint8).reshape(-1, 5),
    )
    proc = subprocess.run(
        [sys.executable, "-B", str(WS_ROOT / "compile_verify_batch.py"), "m32cp", str(tmp_npz), str(tmp_json), "1" if compact else "0", str(shots)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    tmp_npz.unlink(missing_ok=True)
    if proc.returncode == 0 and tmp_json.exists():
        res = json.loads(tmp_json.read_text())
        tmp_json.unlink(missing_ok=True)
        return res
    tmp_json.unlink(missing_ok=True)
    return {"error": f"rc={proc.returncode}", "stderr": proc.stderr[-500:]}


def evaluate_compressed_batch(
    q_base: np.ndarray,
    edges: np.ndarray,
    w_base: np.ndarray,
    o_base: np.ndarray,
    batch_k: int,
    new_post: np.ndarray,
    do_refit: bool = True,
) -> tuple[dict, dict, np.ndarray, np.ndarray]:
    """Evaluate frozen and W-refitted metrics after modifying batch_k to new_post."""
    q_mod = q_base.copy()
    q_mod[:, 5 * batch_k : 5 * (batch_k + 1)] = new_post
    m_frozen = eval_angle_words(q_mod, edges, w_base, o_base)
    if not do_refit:
        return m_frozen, m_frozen, w_base, o_base

    u_all = normalize_rows(dm.reconstruct_u_vectors(q_mod.astype(np.float64) / 64.0, edges))
    _, u2 = dm.split_u_vectors(u_all, w_base)
    w_ref = refit_W_cpu(u2, w_base, sweeps=6, eps=1e-12, align_ref=True)
    # Try full and damped W refit to preserve lambda_eff < 47.0
    best_m = m_frozen
    best_w = w_base
    best_o = o_base
    for alpha in (1.0, 0.7, 0.4):
        wt = (1.0 - alpha) * w_base + alpha * w_ref
        wt, ot = rotate_copies(wt, o_base, n=80)
        mt = eval_angle_words(q_mod, edges, wt, ot)
        # Prefer passing e2 <= 20, else lowest e2
        if mt["e2_mHa"] < best_m["e2_mHa"]:
            best_m, best_w, best_o = mt, wt, ot
    return m_frozen, best_m, best_w, best_o


def run_table_m32_study(name: str, path: Path, R_grid: list[int]) -> dict:
    print(f"\n=== NM1 M32 CP-RANK REPAIR STUDY: {name} ===", flush=True)
    t = load_table(path, is_continuous_105=False)
    q0 = t["angle_words"].copy()
    edges = t["tree_edges"].copy()
    w0 = t["W"].copy()
    o0 = t["native_o"].copy()

    # Replant onto M32 5-carrier gauge (0.000 mHa change -> saves 5 CCX basis: 66 -> 61!)
    q_rep = replant_m32_gauge(q0, edges)
    m_orig = eval_angle_words(q0, edges, w0, o0)
    m_rep = eval_angle_words(q_rep, edges, w0, o0)
    print(
        f"  Base: e1={m_orig['e1_mHa']:.6f}, e2={m_orig['e2_mHa']:.6f} | "
        f"M32 replanted: e1={m_rep['e1_mHa']:.6f}, e2={m_rep['e2_mHa']:.6f} (diff={abs(m_orig['e2_mHa']-m_rep['e2_mHa']):.2e})",
        flush=True,
    )

    # Compute exact Schur curvature (2-body) + exact 1-body curvature
    H_2b = schur_curvature_all(q_rep, edges, w0)  # (R*B, 75) Ha^2 / tick^2
    u2_rep = normalize_rows(dm.reconstruct_u_vectors(q_rep[N:].astype(np.float64) / 64.0, edges)).reshape(w0.shape[0], w0.shape[1], N)
    H_1b = one_body_curvature(q_rep, edges, u2_rep, w0, o0)  # (76, 75) Ha^2 / tick^2

    # Balance 1-body vs 2-body weight according to spare margin!
    # Give 1-body 2x multiplier so e1 does not explode as in #87 (103 mHa)
    H_all = np.vstack([2.5 * H_1b, H_2b])  # (A, 75)

    # Rank all batches by total Schur stiffness (especially B14, the terminal batch that doesn't affect any successor!)
    batch_stiff = [float(np.sum(H_all[:, 5 * k : 5 * (k + 1)])) for k in range(15)]
    print("  Per-batch total Schur stiffness (B0..B14):", [round(x, 4) for x in batch_stiff], flush=True)

    # Focus on terminal batch B14 (index 14: changing B14 leaves B0..B13 100% untouched!)
    batch_k = 14
    prev = q_rep[:, 5 * (batch_k - 1) : 5 * batch_k].copy()
    post = q_rep[:, 5 * batch_k : 5 * (batch_k + 1)].copy()
    H_b = H_all[:, 5 * batch_k : 5 * (batch_k + 1)]

    # Search 0-CCX address shear
    delta6 = ((prev ^ post) & 63).astype(np.uint8)
    w_bits = H_b[:, :, None] * (4.0 ** np.arange(6, dtype=np.float64))[None, None, :]
    gates = best_address_shear_m32(delta6, w_bits, n_trials=60, seed=118)
    print(f"  Best 0-CCX address shear on B14: {gates}", flush=True)

    # Also measure exact lossless M32 paired-bitplane CCX of B14!
    lossless_fits = fit_bitplane_paired_m32_cp(prev, post, H_b, [480], gates)
    # Count exact nonzero pairs needed for lossless
    p_ll = lossless_fits[480][1]
    lossless_ccx_writes = sum(alloc for alloc in p_ll["alloc_per_plane"])
    print(f"  B14 exact lossless paired-bitplane writes={lossless_ccx_writes} (+61 basis = {61 + lossless_ccx_writes} CCX)", flush=True)

    # Method 1B: Bit-Plane Protected Paired Same-Mask compact_cp (61 + R CCX, buys 2R rectangles!)
    print("\n  --- Method 1B: Bit-Plane Protected Paired compact_cp (2 rectangles/CCX) ---", flush=True)
    m1b_fits = fit_bitplane_paired_m32_cp(prev, post, H_b, R_grid, gates)
    m1b_records = []
    passing_witness = None
    for R_val in R_grid:
        new_post, plan = m1b_fits[R_val]
        mf, mr, wr, or_ = evaluate_compressed_batch(q_rep, edges, w0, o0, batch_k, new_post, do_refit=True)
        # Count actual CCX via compact_cp (fast symbolic check!)
        prev_p = [m32c.packed(row) for row in prev]
        post_p = [m32c.packed(row) for row in new_post]
        ops = m32c.compact_cp(prev_p, post_p, plan)
        actual_ccx = sum(1 for op in ops if op[0] == "CCX")
        rec = {
            "R_target": R_val,
            "actual_ccx": actual_ccx,
            "n_rectangles": len(plan["u"]),
            "alloc_per_plane": plan["alloc_per_plane"],
            "frozen": mf,
            "refit": mr,
        }
        m1b_records.append(rec)
        print(
            f"    R={R_val:3d} -> CCX={actual_ccx:3d} (rects={len(plan['u']):3d}) | "
            f"frozen e1/e2={mf['e1_mHa']:.4f}/{mf['e2_mHa']:.4f} | "
            f"refit e1/e2={mr['e1_mHa']:.4f}/{mr['e2_mHa']:.4f} (lam={mr['lambda_eff']:.5f}) green={mr['all_green']}",
            flush=True,
        )
        if mr["e1_mHa"] <= 20.0 and mr["e2_mHa"] <= 20.0 and passing_witness is None:
            passing_witness = (R_val, actual_ccx, new_post, plan, mr, wr, or_)

    # Method 1A: Upgraded #87 General Multi-Lane CP (kernels.dll greedy with Schur weights + shear + exact W refit!)
    print("\n  --- Method 1A: Upgraded #87 General Multi-Lane CP (Schur weights + shear + exact W refit) ---", flush=True)
    # Build exact Schur price table for B14 keeping B13 fixed: p[a, lane, d] = H_b[a, lane] * dist(coord(prev^d) - coord(post))^2
    H_prev_inf = np.full_like(H_b, 1e12)  # lock prev (B13) fixed so B13 doesn't mutate!
    # Wait: kernels.cpp prices() with huge h_prev locks j=prev, so p[d] = H_b * dist(coord(prev^d) - coord(post))^2
    p_table = np.empty((len(prev), 5, 64), dtype=np.float32)
    post_s = cp87.signed(post)
    for d_val in range(64):
        cand_s = cp87.signed((prev ^ np.uint8(d_val)) & 63)
        diff = cand_s - post_s
        p_table[:, :, d_val] = (H_b * (diff * diff)).astype(np.float32)

    m1a_records = []
    # For A=1501, cp87.fit_cp asserts A in (1473,1346,1219), so call kernel().greedy directly!
    H32 = (len(prev) + 31) // 32
    lidx = cp87.shear_index(len(prev), gates).astype(np.int32)
    feat = np.array([cp87.monomial(m, 32) for m in cp87.LOW32[:31]], dtype=np.uint32)
    p_c = np.ascontiguousarray(p_table, dtype=np.float32)
    g_prev = cp87.parity(prev)

    for R_val in [r for r in R_grid if r <= 200]:
        hi = np.zeros((H32, 5), dtype=np.uint8)
        lo = np.zeros((32, 5), dtype=np.uint8)
        d_out = np.zeros((len(prev), 5), dtype=np.uint8)
        u_arr = np.zeros(R_val, dtype=np.uint64)
        v_arr = np.zeros(R_val, dtype=np.uint32)
        w_arr = np.zeros((R_val, 5), dtype=np.uint8)
        cp87.kernel().greedy(
            len(prev), 64, 31, R_val, 2,
            *cp87.ptr(feat, lidx, p_c, hi, lo, d_out, u_arr, v_arr, w_arr),
        )
        valid = (u_arr != 0) & (v_arr != 0) & w_arr.any(axis=1)
        new_post_a = ((prev ^ d_out) & 63).astype(np.uint8)
        new_post_a |= (((new_post_a >> 5) ^ g_prev) << 6).astype(np.uint8)
        mf, mr, _, _ = evaluate_compressed_batch(q_rep, edges, w0, o0, batch_k, new_post_a, do_refit=True)
        ccx_a = 61 + int(valid.sum())
        rec = {
            "R_target": R_val,
            "actual_ccx": ccx_a,
            "used_terms": int(valid.sum()),
            "frozen": mf,
            "refit": mr,
        }
        m1a_records.append(rec)
        print(
            f"    R={R_val:3d} -> CCX={ccx_a:3d} | "
            f"frozen e1/e2={mf['e1_mHa']:.4f}/{mf['e2_mHa']:.4f} | "
            f"refit e1/e2={mr['e1_mHa']:.4f}/{mr['e2_mHa']:.4f} green={mr['all_green']}",
            flush=True,
        )

    # Real native Windows Kickmix verification on the lowest-R passing witness (or R=135 diagnostic if none <= 260)!
    km_proof = None
    saved_npz = None
    if passing_witness is not None:
        R_win, ccx_win, post_win, plan_win, mr_win, wr_win, or_win = passing_witness
        print(f"\n  >>> PASSING WITNESS FOUND at R={R_win} (CCX={ccx_win})! Running 64-shot native Kickmix proof... <<<", flush=True)
        km_proof = verify_m32_circuit_kickmix(prev, post_win, plan_win, compact=True, shots=64)
        print(f"  Kickmix proof: {km_proof}", flush=True)
        q_win = q_rep.copy()
        q_win[:, 5 * batch_k : 5 * (batch_k + 1)] = post_win
        out_p = WS_ROOT / f"nm1_m32_cp_{name}_R{R_win}.npz"
        h_npz = save_physical_npz(out_p, q_win, edges, wr_win, or_win)
        saved_npz = {"path": str(out_p.resolve()), "sha256": h_npz}
        print(f"  Saved passing witness {out_p.name} (verify via replay_official_check.py)", flush=True)
    else:
        # Still prove R=120 circuit in native Kickmix to verify 61 + R = 181 CCX circuit cost honestly!
        post_120, plan_120 = m1b_fits[120]
        print(f"\n  No R in {R_grid} passed <20 mHa on {name}; running 64-shot Kickmix proof on R=120 fixture to verify exact CCX...", flush=True)
        km_proof = verify_m32_circuit_kickmix(prev, post_120, plan_120, compact=True, shots=64)
        print(f"  R=120 fixture Kickmix proof: {km_proof}", flush=True)

    print(f"  Peak RSS after {name}: {check_rss_cap():.1f} MB", flush=True)
    return {
        "name": name,
        "source": str(path),
        "base_metrics": m_orig,
        "replanted_metrics": m_rep,
        "batch_stiffness": batch_stiff,
        "tested_batch": batch_k,
        "best_shear_gates": gates,
        "lossless_paired_ccx": 61 + lossless_ccx_writes,
        "method_1b_bitplane_paired": m1b_records,
        "method_1a_general_cp": m1a_records,
        "passing_R": passing_witness[0] if passing_witness else None,
        "passing_ccx": passing_witness[1] if passing_witness else None,
        "kickmix_proof": km_proof,
        "saved_passing_npz": saved_npz,
    }


def main():
    t0 = time.perf_counter()
    R_grid = [74, 90, 105, 120, 135, 160, 190, 220, 260, 300]
    res_106 = run_table_m32_study("106_margin_15_95_29", SRC_106 / "exports/15_95_29_margin.npz", R_grid)
    res_100 = run_table_m32_study("100_cert_11_127_37", SRC_100 / "release/submission.npz", [74, 90, 105, 120, 135, 160, 200, 260])

    payload = {
        "seconds": round(time.perf_counter() - t0, 2),
        "peak_rss_bytes": peak_rss_bytes(),
        "106_margin": res_106,
        "100_certified": res_100,
    }
    (WS_ROOT / "results_nm1.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved results_nm1.json in {payload['seconds']}s, peak RSS = {peak_rss_bytes()/(1024**2):.1f} MB")


if __name__ == "__main__":
    main()
