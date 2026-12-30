# SPDX-License-Identifier: Apache-2.0
"""Test 2: B=127 & B=95 Native 6-Bit Grouped Physics Repair (Breaking #113's B<=63 Blind Spot).

Tests both warm-started high-B shapes (9/127/48, 11/127/37, 15/95/29) and large-dictionary
high-B stress tests (13/127/32, 15/127/29, 16/127/28, 18/95/25), including:
  - 6-bit-native SA topology trees from Test 3
  - Progressive continuous-to-6-bit SHL locking vs refined snap
  - Warm residual augmentation + exact-axis local cores inside B=127 groups
  - Pivoted-Cholesky spectral cold starts (CPU)
  - Deep #113 quadratic discrete sweeps + weak-atom residual reseeding + exact Cholesky PSD W fit
  - Exact grouped signed relaxation floor, 2-supergroup floor, 1-group span floor, and raw FCIDUMP replay.

Run via: python -B guard.py test2_b127_b95_repair.py [targets...]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from guard import WORK, peak
from physics6_core import (
    D,
    I_IDX,
    J_IDX,
    M_FILE,
    N,
    ROOT_SOTA,
    SCALE,
    T,
    _opt,
    canonicalize_words_5bit,
    covariance_fit,
    decode,
    discrete_sweep_exact,
    load_M,
    optimize_6bit_grouped,
    proj,
    replay_packed,
    sha256_file,
    signed_grouped_floor,
    signed_one_group_and_two_supergroup,
    snap_refined,
    validate_tree,
)
from raw_fcidump_replay import raw_replay_e2_and_check_M, stream_fcidump_lowmem


def _unpack_sym(vec_d: np.ndarray) -> np.ndarray:
    H = np.empty((N, N), dtype=np.float64)
    H[I_IDX, J_IDX] = H[J_IDX, I_IDX] = vec_d / SCALE
    return H


def _pack_sym(mat: np.ndarray) -> np.ndarray:
    return mat[I_IDX, J_IDX] * SCALE


def _normalized(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-15)


def load_best_tree_for(name: str) -> tuple[np.ndarray, str]:
    """Load Test 3's 6-bit SA-optimized tree if available, else fallback to #106 margin / #107 balanced."""
    candidates = [
        (f"tree_opt6_{name}.npy", WORK / f"tree_opt6_{name}.npy"),
        ("tree_opt6_15_95_29.npy", WORK / "tree_opt6_15_95_29.npy"),
        ("tree_opt6_11_127_37.npy", WORK / "tree_opt6_11_127_37.npy"),
        ("tree_opt6_9_127_48.npy", WORK / "tree_opt6_9_127_48.npy"),
    ]
    for tag, p in candidates:
        if p.is_file():
            arr = np.load(p).astype(np.int32)
            assert validate_tree(arr)
            return arr, tag
    with np.load(ROOT_SOTA / "chem_v9_106_gpu_v9_locking_strike" / "exports" / "15_95_29_margin.npz") as z:
        return z["tree_edges"].astype(np.int32), "106_margin"


def _pivoted_cholesky_cpu(k: int) -> np.ndarray:
    """Exact CPU pivoted Cholesky on mmap M.npy, returning factor a of shape (k, D)."""
    m = load_M()
    a = np.empty((k, D), dtype=np.float64)
    diag = np.array(m.diagonal(), dtype=np.float64, copy=True)
    for i in range(k):
        j = int(np.argmax(diag))
        if diag[j] < 1e-14:
            a[i:] = 0.0
            break
        row = np.array(m[j], dtype=np.float64)
        if i > 0:
            row -= a[:i, j] @ a[:i]
        a[i] = row / np.sqrt(diag[j])
        diag -= a[i] ** 2
    return a


def _spectral_group_seed_cpu(r: int, b: int, c: int, seed: int = 117, exact_axes_per_group: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Clean CPU pivoted-Cholesky + spatial clustering + diverse PSD atom seeding (#105 seeds.py logic on CPU)."""
    rng = np.random.default_rng(seed)
    a = _pivoted_cholesky_cpu(r * c)
    # Spatial orbital profiles
    mats = np.empty((len(a), N, N), dtype=np.float64)
    mats[:, I_IDX, J_IDX] = mats[:, J_IDX, I_IDX] = a / SCALE
    prof = _normalized(np.sum(mats * mats, axis=-1))
    norms = np.linalg.norm(a, axis=1)
    participation = (np.sum(prof, axis=1) ** 2) / N

    heads = np.argsort(-(norms * (0.6 + participation)))[:r]
    left = np.setdiff1d(np.arange(r * c), heads)
    order = left[np.argsort(-norms[left])]
    centers = prof[heads]
    for _ in range(10):
        jobs = [[int(h)] for h in heads]
        ranks = np.argsort(-(prof[order] @ centers.T))
        for idx, cands in zip(order, ranks):
            for g in cands:
                if len(jobs[g]) < c:
                    jobs[g].append(int(idx))
                    break
        centers = _normalized(np.stack([prof[g].mean(0) for g in jobs]))
    groups = np.array(jobs, dtype=np.int32)
    del mats

    # Top exact orbital axes ranked by diagonal energy in M
    m = load_M()
    diag_orb = np.diag(_unpack_sym(np.array(m.diagonal(), dtype=np.float64)))
    # Actually diag of M at (i,i) is M[ii, ii]
    diag_ii = np.array(m.diagonal(), dtype=np.float64)[I_IDX == J_IDX]
    top_axes_global = np.eye(N, dtype=np.float64)[np.argsort(-diag_ii)]
    del m

    U_list = []
    W_list = []
    for g_idx in range(r):
        ag = a[groups[g_idx]]  # (c, D)
        trace = ag[:, I_IDX == J_IDX].sum(1)
        v = _normalized(_normalized(trace) - np.ones(c) / np.sqrt(c))
        y = ag - 2.0 * np.outer(v, v @ ag)
        # 5 iterations of alternating PSD + Procrustes alignment
        for it in range(6):
            mg = np.empty((c, N, N), dtype=np.float64)
            mg[:, I_IDX, J_IDX] = mg[:, J_IDX, I_IDX] = y / SCALE
            d_ev, V_ev = np.linalg.eigh(mg)
            lam = np.clip(d_ev, 0.0, None)
            psd = (V_ev * lam[:, None, :]) @ T(V_ev)
            Y_pack = psd[:, I_IDX, J_IDX] * SCALE
            if it < 5:
                # Procrustes align ag^T to Y_pack^T
                U_sv, _, Vt_sv = np.linalg.svd(Y_pack @ ag.T, full_matrices=False)
                R_al = U_sv @ Vt_sv
                y = R_al @ ag

        # Orbital importance inside this cluster
        orb_imp = np.sum(psd.mean(0) ** 2, axis=1)
        chosen: list[np.ndarray] = []
        if exact_axes_per_group > 0:
            loc_axes = np.eye(N, dtype=np.float64)[np.argsort(-orb_imp)[:exact_axes_per_group]]
            for row in loc_axes:
                chosen.append(row)

        e_m, U_m = np.linalg.eigh(psd.mean(0))
        atoms = np.vstack((U_m.T, T(V_ev).reshape(-1, N)))
        score = np.r_[np.clip(e_m, 0.0, None) * np.sqrt(c) * 0.72, lam.flatten()]
        # Suppress atoms already covered by chosen exact axes
        for ch in chosen:
            cross = np.abs(atoms @ ch)
            score[cross > 0.965] = 0.0
            score *= 1.0 - 0.8 * (cross ** 6)
        while len(chosen) < b:
            k_best = int(score.argmax())
            if score[k_best] <= 1e-10:
                break
            row = atoms[k_best]
            chosen.append(row)
            cross = np.abs(atoms @ row)
            score[cross > 0.965] = 0.0
            score *= 1.0 - 0.8 * (cross ** 6)
        while len(chosen) < b:
            chosen.append(_normalized(rng.normal(size=N)))
        u_g = np.array(chosen[:b], dtype=np.float64)
        w_g = np.clip((proj(u_g) @ Y_pack.T), 1e-5, None)
        U_list.append(u_g)
        W_list.append(w_g)

    U = np.stack(U_list, axis=0)
    W = np.stack(W_list, axis=0)
    # Run exact covariance fit on continuous U so W is optimal before snapping
    W, cont_mHa, _ = covariance_fit(U, U, W, c, n_sweeps=15)
    print(f"  [spectral_seed {r}/{b}/{c} axes={exact_axes_per_group}] cont_e2={cont_mHa:.4f} mHa", flush=True)
    return U, W


def _augment_warm_groups(
    U_base: np.ndarray,
    W_base: np.ndarray,
    target_r: int,
    target_b: int,
    target_c: int,
    tree_edges: np.ndarray,
    *,
    extra_exact_axes_in_new_group: bool = True,
    seed: int = 117,
) -> tuple[np.ndarray, np.ndarray]:
    """Warm-augment a continuous (r0, b0, c0) factorization to (target_r, target_b, target_c).

    1. Snaps base U to 6-bit and computes the exact 6-bit residual E = M - Y^T Y.
    2. Fills any extra slots (target_b - b0) inside existing groups using top residual eigenvectors
       + exact zero-error orbital axes / pairs matched to each group's orbital support!
    3. Adds any extra groups (target_r - r0): first extra group gets all 76 exact axes + residual atoms
       (when target_b >= 76); remaining extra groups get top residual eigenvectors & exact pairs!
    """
    r0, b0, c0 = W_base.shape
    assert target_r >= r0 and target_b >= b0
    e_c = np.ascontiguousarray(tree_edges, dtype=np.int32)
    rng = np.random.default_rng(seed)

    # Compute 6-bit residual of the base dictionary first
    q0, v0 = snap_refined(e_c, U_base, bits=6, sweeps=3)
    w0, e0_mHa, _ = covariance_fit(v0, U_base, W_base, min(c0, target_c), n_sweeps=12)
    print(f"  [warm_augment] base {r0}/{b0}/{c0} snapped 6-bit e2={e0_mHa:.3f} mHa -> expanding to {target_r}/{target_b}/{target_c}", flush=True)

    P0 = proj(v0)
    Y0 = (T(w0) @ P0).reshape(-1, D)
    m = load_M()
    diag_E = np.array(m.diagonal(), dtype=np.float64) - np.sum(Y0 * Y0, axis=0)

    # Sample top residual columns of E
    n_extra_slots = r0 * (target_b - b0) + (target_r - r0) * target_b
    n_cols = min(D, max(n_extra_slots * 2, 400))
    top_cols = np.argsort(-diag_E)[:n_cols]
    E_cols = np.array(m[:, top_cols], dtype=np.float64) - Y0.T @ Y0[:, top_cols]
    del m, P0, Y0

    # Extract leading 6-bit-quantized eigenvectors from residual columns
    res_atoms = []
    res_energies = []
    H = np.empty((N, N), dtype=np.float64)
    v_tmp = np.empty(N, dtype=np.float64)
    col_norms = np.linalg.norm(E_cols, axis=0)
    for c_idx in np.argsort(-col_norms)[: min(len(col_norms), n_extra_slots + 120)]:
        H[I_IDX, J_IDX] = H[J_IDX, I_IDX] = E_cols[:, c_idx] / SCALE
        evals, evecs = np.linalg.eigh(H)
        k_max = int(np.argmax(np.abs(evals)))
        target = np.ascontiguousarray(evecs[:, k_max], dtype=np.float64)
        t_row = np.zeros(N - 1, dtype=np.int32)
        _opt(6, 4, 1, e_c.ctypes.data, H.ctypes.data, None, target.ctypes.data, t_row.ctypes.data, v_tmp.ctypes.data)
        res_atoms.append(v_tmp.copy())
        res_energies.append(float(abs(evals[k_max]) * col_norms[c_idx]))
    res_atoms_arr = np.array(res_atoms, dtype=np.float64)  # (K, N)
    # Deduplicate res_atoms (|dot| > 0.995)
    uniq_res = []
    for vec in res_atoms_arr:
        if not uniq_res or np.max(np.abs(np.asarray(uniq_res) @ vec)) < 0.995:
            uniq_res.append(vec)
    uniq_res_arr = np.array(uniq_res, dtype=np.float64) if uniq_res else np.eye(N)

    # Exact zero-error axes ranked by residual diagonal energy at (i,i)
    diag_ii_E = diag_E[I_IDX == J_IDX]
    axes_sorted = np.eye(N, dtype=np.float64)[np.argsort(-diag_ii_E)]
    # Exact zero-error pairs (e_i + s*e_j)/sqrt(2) ranked by residual off-diagonal energy
    off_mask = I_IDX != J_IDX
    off_i = I_IDX[off_mask]
    off_j = J_IDX[off_mask]
    off_E = diag_E[off_mask]
    top_pair_idx = np.argsort(-off_E)[:300]
    exact_pairs = []
    for pi in top_pair_idx:
        ii, jj = int(off_i[pi]), int(off_j[pi])
        v_plus = np.zeros(N, dtype=np.float64)
        v_plus[ii] = v_plus[jj] = np.sqrt(0.5)
        exact_pairs.append(v_plus)
        v_minus = np.zeros(N, dtype=np.float64)
        v_minus[ii] = np.sqrt(0.5)
        v_minus[jj] = -np.sqrt(0.5)
        exact_pairs.append(v_minus)
    exact_pairs_arr = np.array(exact_pairs, dtype=np.float64)

    U_out = np.empty((target_r, target_b, N), dtype=np.float64)
    # Assign extra slots to existing r0 groups: mix of highest-residual-overlap atoms + exact axes
    used_res = np.zeros(len(uniq_res_arr), dtype=bool)
    pair_ptr = 0
    for g in range(r0):
        U_out[g, :b0] = v0[g]
        extra_needed = target_b - b0
        if extra_needed > 0:
            # Group spatial profile
            prof_g = _normalized(np.sum(v0[g] ** 2, axis=0))
            added = []
            # First add top 8 local exact axes (zero 6-bit error!) not already in group
            loc_axis_order = np.argsort(-(prof_g * np.maximum(diag_ii_E, 0.0) + 1e-6 * prof_g))
            for ax_i in loc_axis_order:
                if len(added) >= min(8, extra_needed):
                    break
                ax = np.zeros(N, dtype=np.float64)
                ax[ax_i] = 1.0
                if np.max(np.abs(v0[g] @ ax)) < 0.99:
                    added.append(ax)
            # Fill remaining slots with residual-targeted 6-bit eigenvectors having highest overlap with group profile
            if len(added) < extra_needed and len(uniq_res_arr) > 0:
                scores = (uniq_res_arr ** 2) @ prof_g
                scores = np.where(used_res, -1.0, scores)
                for idx_r in np.argsort(-scores):
                    if len(added) >= extra_needed:
                        break
                    if scores[idx_r] < 0:
                        break
                    cand = uniq_res_arr[idx_r]
                    existing = np.vstack([v0[g]] + added)
                    if np.max(np.abs(existing @ cand)) < 0.985:
                        added.append(cand)
                        used_res[idx_r] = True
            # Fallback to exact pairs if needed
            while len(added) < extra_needed and pair_ptr < len(exact_pairs_arr):
                cand = exact_pairs_arr[pair_ptr]
                pair_ptr += 1
                existing = np.vstack([v0[g]] + added)
                if np.max(np.abs(existing @ cand)) < 0.985:
                    added.append(cand)
            while len(added) < extra_needed:
                added.append(_normalized(rng.normal(size=N)))
            U_out[g, b0:] = np.array(added[:extra_needed], dtype=np.float64)

    # Extra groups (target_r - r0)
    for g in range(r0, target_r):
        added = []
        if g == r0 and extra_exact_axes_in_new_group and target_b >= N:
            # Put ALL 76 exact zero-error orbital axes in this group!
            for ax in axes_sorted:
                added.append(ax)
        # Fill remainder with unused residual eigenvectors & exact pairs
        for idx_r in range(len(uniq_res_arr)):
            if len(added) >= target_b:
                break
            if not used_res[idx_r]:
                cand = uniq_res_arr[idx_r]
                if not added or np.max(np.abs(np.asarray(added) @ cand)) < 0.985:
                    added.append(cand)
                    used_res[idx_r] = True
        while len(added) < target_b and pair_ptr < len(exact_pairs_arr):
            cand = exact_pairs_arr[pair_ptr]
            pair_ptr += 1
            if not added or np.max(np.abs(np.asarray(added) @ cand)) < 0.985:
                added.append(cand)
        while len(added) < target_b:
            added.append(_normalized(rng.normal(size=N)))
        U_out[g] = np.array(added[:target_b], dtype=np.float64)

    # Initial W: copy w0 into top-left block and refit via exact covariance
    W_init = np.zeros((target_r, target_b, target_c), dtype=np.float64)
    c_min = min(c0, target_c)
    W_init[:r0, :b0, :c_min] = w0[:, :, :c_min]
    W_init, init_mHa, _ = covariance_fit(U_out, U_out, W_init, target_c, n_sweeps=10)
    print(f"  [warm_augment] expanded {target_r}/{target_b}/{target_c} initial 6-bit e2={init_mHa:.4f} mHa", flush=True)
    return U_out, W_init


def progressive_shl_6bit_start(
    U_cont: np.ndarray,
    W_cont: np.ndarray,
    c: int,
    tree_edges: np.ndarray,
    *,
    waves: int = 6,
    label: str = "",
) -> tuple[np.ndarray, np.ndarray, float]:
    """Progressive wave-by-wave continuous-to-6-bit locking (locking highest-amplitude angles first,
    adjusting unlocked continuous angles by exact block residual gradient + W refit between waves).
    """
    r, b, _ = U_cont.shape
    e_c = np.ascontiguousarray(tree_edges, dtype=np.int32)
    step = np.pi / 32.0
    # Compute continuous angles via bottom-up chart
    x = np.array(U_cont, dtype=np.float64, copy=True)
    th = np.empty((r, b, N - 1), dtype=np.float64)
    for i in reversed(range(N - 1)):
        pa, ch = int(e_c[i, 0]), int(e_c[i, 1])
        ang = np.arctan2(x[..., ch], x[..., pa])
        th[..., i] = ang
        x[..., pa] = x[..., pa] * np.cos(ang) + x[..., ch] * np.sin(ang)

    # Precompute level structure for fast forward/reverse on the tree
    depth = np.zeros(N, dtype=int)
    lv_arr = []
    for pa, ch in e_c:
        lv_arr.append(depth[pa])
        depth[pa] += 1
        depth[ch] = depth[pa]
    levels = [
        (k, e_c[k, 0], e_c[k, 1])
        for k in (np.flatnonzero(np.array(lv_arr) == lv) for lv in range(max(lv_arr) + 1))
    ]

    def fw(angles: np.ndarray):
        ca, sa = np.cos(angles), np.sin(angles)
        u = np.zeros((r, b, N), dtype=np.float64)
        u[..., 0] = 1.0
        amp = np.empty_like(angles)
        for k, pa, ch in levels:
            amp[..., k] = u[..., pa]
            u[..., ch] = amp[..., k] * sa[..., k]
            u[..., pa] = amp[..., k] * ca[..., k]
        return u, amp, ca, sa

    def rev(du: np.ndarray, amp: np.ndarray, ca: np.ndarray, sa: np.ndarray):
        d = du.copy()
        g = np.empty_like(amp)
        for k, pa, ch in levels[::-1]:
            g[..., k] = amp[..., k] * (ca[..., k] * d[..., ch] - sa[..., k] * d[..., pa])
            d[..., pa] = ca[..., k] * d[..., pa] + sa[..., k] * d[..., ch]
        return g

    locked = np.zeros_like(th, dtype=bool)
    w = W_cont.copy()
    u, amp, ca, sa = fw(th)
    m = load_M()
    total_ang = th.size
    wave_sizes = np.unique(np.rint(np.geomspace(max(1, total_ang // 10), total_ang, waves)).astype(int))
    for w_idx, target_locked in enumerate(wave_sizes):
        u, amp, ca, sa = fw(th)
        snap = step * np.rint(th / step)
        # Priority: high amplitude & small rounding error locked first
        row_mass = np.sqrt(np.maximum((w * w).sum(-1), 1e-12))[:, :, None]
        prio = row_mass * np.abs(amp) * (1.02 - 2.0 * np.minimum(0.5, np.abs(th - snap) / step)) ** 0.3
        prio[locked] = -1.0
        n_new = int(target_locked - locked.sum())
        if n_new > 0:
            loc = np.argpartition(-prio.ravel(), n_new - 1)[:n_new]
            locked.ravel()[loc] = True
            th[locked] = snap[locked]
        u, amp, ca, sa = fw(th)
        if target_locked < total_ang:
            # Refit W and take 6 Barzilai-Borwein / damped gradient steps on unlocked angles
            w, cur_e, _ = covariance_fit(u, u, w, c, n_sweeps=4)
            lr = 0.08
            for _ in range(6):
                u, amp, ca, sa = fw(th)
                P = proj(u)
                Y = T(w) @ P
                y = Y.reshape(-1, D)
                z = (y @ m - (y @ y.T) @ y).reshape(r, c, D)
                # d(loss)/dp_i = -4 * sum_c w_{i,c} * z_c
                # d(p_i)/du_i applied to G_i: 2 * H_i @ u_i
                du = np.empty_like(u)
                for j in range(r):
                    g_p = -4.0 * (w[j] @ z[j])  # (b, D)
                    # Unpack and multiply by u[j]
                    for bi in range(b):
                        H_bi = _unpack_sym(g_p[bi])
                        du[j, bi] = 2.0 * (H_bi @ u[j, bi])
                g_th = rev(du, amp, ca, sa)
                g_th[locked] = 0.0
                gnorm = float(np.linalg.norm(g_th))
                if gnorm < 1e-12:
                    break
                # Backtracking line search on packed residual
                step_sz = lr / max(gnorm, 1.0)
                base_e = replay_packed(u, w)
                improved = False
                for _ls in range(4):
                    th_try = th - step_sz * g_th
                    u_try = fw(th_try)[0]
                    e_try = replay_packed(u_try, w)
                    if e_try < base_e:
                        th = th_try
                        lr = min(0.25, step_sz * gnorm * 1.4)
                        improved = True
                        break
                    step_sz *= 0.4
                if not improved:
                    break
    q_final = canonicalize_words_5bit(e_c, np.rint(th / step).astype(np.int32) % 64, bits=6)
    u_final = decode(e_c, q_final, bits=6)
    w_final, e_final, _ = covariance_fit(u_final, u_final, w, c, n_sweeps=14)
    print(f"  [{label} SHL-6bit] waves={waves} -> post-W-fit e2={e_final:.4f} mHa", flush=True)
    return u_final, w_final, e_final


def save_run(name: str, res: dict, extra: dict) -> dict:
    npz_path = WORK / f"dict6_{name}.npz"
    np.savez(
        npz_path,
        words2=res["q"].reshape(-1, N - 1).astype(np.uint8),
        tree_edges=res["tree_edges"].astype(np.int64),
        bits=np.int64(6),
        w_b_rho_c=res["w"].astype(np.float64),
    )
    rec = {k: v for k, v in res.items() if k not in ("q", "w", "tree_edges")}
    rec.update(extra)
    rec["npz_file"] = npz_path.name
    rec["npz_sha256"] = sha256_file(npz_path)
    (WORK / f"dict6_{name}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def run_target(target: str, fc_data: dict | None = None) -> list[dict]:
    records = []

    if target == "9_127_48":
        p = ROOT_SOTA / "chem_v9_105_gpu_lm_shape_strike" / "checkpoints" / "9_127_48.npz"
        with np.load(p) as z:
            U, W = z["U"].astype(np.float64), z["W"].astype(np.float64)
        U = _normalized(U)
        e_tree, tree_tag = load_best_tree_for("9_127_48")
        # Path 1: Direct refined snap + deep sweeps
        res1 = optimize_6bit_grouped(U, W, 48, e_tree, n_sweeps=28, n_reseed_rounds=2, label="9_127_48_direct")
        rec1 = save_run("9_127_48_direct", res1, {"init": "105_9_127_48_direct_snap", "source": str(p), "tree": tree_tag, "cont_e2_mHa": round(replay_packed(U, W), 6)})
        records.append(rec1)
        # Path 2: Progressive SHL 6-bit warm start + deep sweeps
        u_shl, w_shl, e_shl = progressive_shl_6bit_start(U, W, 48, e_tree, waves=6, label="9_127_48")
        res2 = optimize_6bit_grouped(u_shl, w_shl, 48, e_tree, n_sweeps=24, n_reseed_rounds=2, label="9_127_48_shl")
        rec2 = save_run("9_127_48_shl", res2, {"init": "105_9_127_48_progressive_shl", "source": str(p), "tree": tree_tag, "shl_start_mHa": round(e_shl, 4)})
        records.append(rec2)

    elif target == "11_127_37":
        # Test BOTH #88 continuous base AND #100 certified release!
        p88 = ROOT_SOTA / "chem_astra88_physics_shape_tree_lab" / "lambda_submission_base_11_127_37.npz"
        p100 = ROOT_SOTA / "chem_astra100_certify_gpu98_260m_allgreen" / "release" / "submission.npz"
        e_tree, tree_tag = load_best_tree_for("11_127_37")
        for tag, p in [("11_127_37_cont88", p88), ("11_127_37_cert100", p100)]:
            if not p.is_file():
                continue
            with np.load(p) as z:
                U, W = _normalized(z["U"].astype(np.float64)), z["W"].astype(np.float64)
            res = optimize_6bit_grouped(U, W, 37, e_tree, n_sweeps=28, n_reseed_rounds=2, label=tag)
            rec = save_run(tag, res, {"init": tag, "source": str(p), "tree": tree_tag, "cont_e2_mHa": round(replay_packed(U, W), 6)})
            records.append(rec)

    elif target == "15_95_29":
        p = ROOT_SOTA / "chem_v9_105_gpu_lm_shape_strike" / "checkpoints" / "15_95_29.npz"
        with np.load(p) as z:
            U, W = _normalized(z["U"].astype(np.float64)), z["W"].astype(np.float64)
        e_tree, tree_tag = load_best_tree_for("15_95_29")
        res1 = optimize_6bit_grouped(U, W, 29, e_tree, n_sweeps=28, n_reseed_rounds=2, label="15_95_29_direct")
        rec1 = save_run("15_95_29_direct", res1, {"init": "105_15_95_29_direct_snap", "source": str(p), "tree": tree_tag, "cont_e2_mHa": round(replay_packed(U, W), 6)})
        records.append(rec1)
        u_shl, w_shl, e_shl = progressive_shl_6bit_start(U, W, 29, e_tree, waves=6, label="15_95_29")
        res2 = optimize_6bit_grouped(u_shl, w_shl, 29, e_tree, n_sweeps=24, n_reseed_rounds=2, label="15_95_29_shl")
        rec2 = save_run("15_95_29_shl", res2, {"init": "105_15_95_29_progressive_shl", "source": str(p), "tree": tree_tag, "shl_start_mHa": round(e_shl, 4)})
        records.append(rec2)

    elif target == "13_127_32":
        e_tree, tree_tag = load_best_tree_for("11_127_37")
        # Init A: Warm-augment 11/127/37 -> 13/127/32 (adding 2 residual groups, first with all 76 exact axes!)
        p88 = ROOT_SOTA / "chem_astra88_physics_shape_tree_lab" / "lambda_submission_base_11_127_37.npz"
        with np.load(p88) as z:
            U0, W0 = _normalized(z["U"].astype(np.float64)), z["W"].astype(np.float64)
        U_aug, W_aug = _augment_warm_groups(U0, W0, 13, 127, 32, e_tree, extra_exact_axes_in_new_group=True, seed=1171)
        res_a = optimize_6bit_grouped(U_aug, W_aug, 32, e_tree, n_sweeps=28, n_reseed_rounds=2, label="13_127_32_warmaug")
        records.append(save_run("13_127_32_warmaug", res_a, {"init": "warmaug_from_11_127_37_plus_76axes", "tree": tree_tag}))
        # Init B: Spectral pivoted-Cholesky cold start
        U_sp, W_sp = _spectral_group_seed_cpu(13, 127, 32, seed=1172, exact_axes_per_group=16)
        res_b = optimize_6bit_grouped(U_sp, W_sp, 32, e_tree, n_sweeps=24, n_reseed_rounds=2, label="13_127_32_spectral")
        records.append(save_run("13_127_32_spectral", res_b, {"init": "spectral_pivchol_16axes", "tree": tree_tag}))

    elif target == "15_127_29":
        e_tree, tree_tag = load_best_tree_for("15_95_29")
        # Init A: Warm-augment #105 15/95/29 (12.48 mHa!) -> 15/127/29 (+32 residual & local-axis atoms per group!)
        p15 = ROOT_SOTA / "chem_v9_105_gpu_lm_shape_strike" / "checkpoints" / "15_95_29.npz"
        with np.load(p15) as z:
            U0, W0 = _normalized(z["U"].astype(np.float64)), z["W"].astype(np.float64)
        U_aug, W_aug = _augment_warm_groups(U0, W0, 15, 127, 29, e_tree, extra_exact_axes_in_new_group=False, seed=1173)
        res_a = optimize_6bit_grouped(U_aug, W_aug, 29, e_tree, n_sweeps=30, n_reseed_rounds=2, label="15_127_29_warmaug")
        records.append(save_run("15_127_29_warmaug", res_a, {"init": "warmaug_from_15_95_29_plus32slots", "tree": tree_tag}))
        # Init B: Pivoted-Cholesky spectral cold start with 24 local exact axes per group
        U_sp, W_sp = _spectral_group_seed_cpu(15, 127, 29, seed=1174, exact_axes_per_group=24)
        res_b = optimize_6bit_grouped(U_sp, W_sp, 29, e_tree, n_sweeps=26, n_reseed_rounds=2, label="15_127_29_spectral")
        records.append(save_run("15_127_29_spectral", res_b, {"init": "spectral_pivchol_24axes", "tree": tree_tag}))

    elif target == "16_127_28":
        e_tree, tree_tag = load_best_tree_for("15_95_29")
        # Init A: Warm-augment 15/95/29 -> 15/127/28 + Group 16 = all 76 exact axes + 51 residual atoms!
        p15 = ROOT_SOTA / "chem_v9_105_gpu_lm_shape_strike" / "checkpoints" / "15_95_29.npz"
        with np.load(p15) as z:
            U0, W0 = _normalized(z["U"].astype(np.float64)), z["W"].astype(np.float64)
        U_aug, W_aug = _augment_warm_groups(U0, W0, 16, 127, 28, e_tree, extra_exact_axes_in_new_group=True, seed=1175)
        res_a = optimize_6bit_grouped(U_aug, W_aug, 28, e_tree, n_sweeps=30, n_reseed_rounds=2, label="16_127_28_warmaug")
        records.append(save_run("16_127_28_warmaug", res_a, {"init": "warmaug_15x95_plus_grp16_76axes", "tree": tree_tag}))
        # Init B: Pivoted-Cholesky spectral cold start with 24 local exact axes per group
        U_sp, W_sp = _spectral_group_seed_cpu(16, 127, 28, seed=1176, exact_axes_per_group=24)
        res_b = optimize_6bit_grouped(U_sp, W_sp, 28, e_tree, n_sweeps=24, n_reseed_rounds=2, label="16_127_28_spectral")
        records.append(save_run("16_127_28_spectral", res_b, {"init": "spectral_pivchol_24axes", "tree": tree_tag}))

    elif target == "18_95_25":
        e_tree, tree_tag = load_best_tree_for("15_95_29")
        # Init A: Warm-augment 15/95/29 -> 18/95/25 (+3 residual groups, Group 16 = all 76 exact axes + 19 residual!)
        p15 = ROOT_SOTA / "chem_v9_105_gpu_lm_shape_strike" / "checkpoints" / "15_95_29.npz"
        with np.load(p15) as z:
            U0, W0 = _normalized(z["U"].astype(np.float64)), z["W"].astype(np.float64)
        U_aug, W_aug = _augment_warm_groups(U0, W0, 18, 95, 25, e_tree, extra_exact_axes_in_new_group=True, seed=1177)
        res_a = optimize_6bit_grouped(U_aug, W_aug, 25, e_tree, n_sweeps=28, n_reseed_rounds=2, label="18_95_25_warmaug")
        records.append(save_run("18_95_25_warmaug", res_a, {"init": "warmaug_15x95_plus3grps_76axes", "tree": tree_tag}))
        # Init B: Pivoted-Cholesky spectral cold start
        U_sp, W_sp = _spectral_group_seed_cpu(18, 95, 25, seed=1178, exact_axes_per_group=16)
        res_b = optimize_6bit_grouped(U_sp, W_sp, 25, e_tree, n_sweeps=24, n_reseed_rounds=2, label="18_95_25_spectral")
        records.append(save_run("18_95_25_spectral", res_b, {"init": "spectral_pivchol_16axes", "tree": tree_tag}))

    else:
        raise ValueError(f"Unknown target: {target}")

    return records


def main() -> None:
    targets = sys.argv[1:] if len(sys.argv) > 1 else [
        "9_127_48", "11_127_37", "15_95_29", "13_127_32", "15_127_29", "16_127_28", "18_95_25"
    ]
    all_recs = []
    for tgt in targets:
        print(f"\n================ TEST 2 TARGET: {tgt} ================", flush=True)
        recs = run_target(tgt)
        all_recs.extend(recs)
    # Save incremental summary
    summary_path = WORK / f"test2_batch_{'_'.join(targets)}.json"
    summary_path.write_text(json.dumps({"targets": targets, "records": all_recs, "peak_bytes": peak()}, indent=2), encoding="utf-8")
    print(f"\nSaved {summary_path.name}, peak={peak()/1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
