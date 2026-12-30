# SPDX-License-Identifier: Apache-2.0
"""Neon Rescue #3 Discrete + Continuous Multi-Follower Near-Miss Reviver (Vectorized CPU Engine).

Implements all 5 zero-CCX algorithmic upgrades over #144:
  1. Exact 76x76 nonlinear multi-angle discrete coordinate descent on ALL free leader columns
     (full 64-bin exact trigonometric evaluation + multi-pass joint row updates).
  2. Vectorized exact 76x76 nonlinear coupled invariant-Delta multi-lane search across ALL
     follower chains (m20/m18/m22/omega/local), preserving every transition Delta_k identically.
  3. Re-optimization of L12 (omega) 4-row blocks + independent rows (l in {6,7,14,15} & tail
     singleton) + targeted multi-coset bank leader switching (s_h) + regular-chain bank
     syndrome H[h] re-optimization, all accepted via exact D x D joint_blocks.
  4. Full one-body (q[:76]) exact nonlinear search on ALL free columns (including non-prefix
     free batches like B4 in H6_5xL12!), vectorized coupled invariant-Delta lanes, regular
     cosets, and one-body L12 banks.
  5. Two-phase (W, o) continuation: Feasibility-First (eta ~ 1e-9, symmetric e1/e2 hinge) ->
     Lambda Compression (rising eta + rotate + Copies copy-scale).
"""
from __future__ import annotations

import copy
import ctypes as ct
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "-1")
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
from scipy.optimize import linear_sum_assignment

from core_neon3 import (
    AIM,
    D_TRI,
    GP16,
    HERE,
    N,
    SRC144,
    STEP,
    CompactRaw,
    _dlls,
    _GP_LOOKUP,
    chart_gradient,
    check_rss,
    continuation_opt,
    copy_scale_opt,
    decode,
    decode_fast,
    derive_and_verify_spec,
    digest,
    exact_refit,
    gap_retract,
    load_table,
    matched,
    pack,
    pack5,
    physical7,
    planted_shift,
    proj,
    project_regular,
    pure_check,
    rotate_copies,
    savejson,
    signed6,
    solve_trellis,
    splitmass,
    store_npz,
    unpack,
    unpack5,
    verify_partition,
    y_of,
)


def ptr(a):
    return None if a is None else ct.c_void_p(a.ctypes.data)


def get_free_cols(spec: list[dict]) -> np.ndarray:
    free = np.ones(75, dtype=bool)
    for ch in spec:
        free[5 * ch["start"] : 5 * ch["stop"]] = False
    return np.flatnonzero(free)


# ---------------------------------------------------------------------------
# Exact D x D acceptance kernels
# ---------------------------------------------------------------------------
def accept_joint_rows_order(q2, loc, turns, u, w, edges, y, res_m, rows, e1_mat, U1, perm1, z_vec, alpha, max_accept=120):
    """Exact D x D greedy acceptance returning ordered accepted (loc_idx, new_row) list for prefix bisection."""
    n = len(loc)
    if n == 0:
        return [], 0.0
    d = proj(decode(turns, edges)) - proj(u[loc])
    r, b, c_dim = w.shape
    C = np.zeros((n, r, c_dim), dtype=np.float64)
    C[np.arange(n), loc // b] = w.reshape(-1, c_dim)[loc]
    C = C.reshape(n, -1)
    a = C @ y
    cc = C @ C.T
    aa = a @ a.T
    ad = a @ d.T
    dd = d @ d.T
    rd = res_m @ d.T
    dr = d @ rd
    lin = np.einsum("ij,ji->i", a, rd)
    mu = cc.diagonal()
    norm = dd.diagonal()
    if alpha > 0.0:
        de = z_vec[loc, None] * (d - (d @ proj(U1.T[perm1]).T) @ proj(rows))
        rho = de @ de.T
        extra = alpha * (2.0 * (de @ pack(e1_mat)) + rho.diagonal())
    else:
        rho = None
        extra = np.zeros(n, dtype=np.float64)
    active = np.ones(n, dtype=bool)
    total = 0.0
    order_taken = []
    while np.any(active) and len(order_taken) < max_accept:
        r_d = ad.diagonal()
        f = (
            4.0 * lin
            + 2.0 * mu * dr.diagonal()
            + 2.0 * aa.diagonal() * norm
            + 2.0 * r_d * r_d
            + 4.0 * mu * r_d * norm
            + mu * mu * norm * norm
            + extra
        )
        f[~active] = np.inf
        j = int(f.argmin())
        if f[j] >= -1e-16:
            break
        total += float(f[j])
        active[j] = False
        order_taken.append(j)
        bv = dd[j]
        sv = ad[j].copy()
        tv = ad[:, j].copy()
        cross = cc[:, j]
        lin += aa[:, j] * bv + tv * (sv + mu[j] * bv)
        dr += np.outer(sv, bv) + np.outer(bv, sv + mu[j] * bv)
        lin += cross * dr[j]
        aa += np.outer(tv, cross) + np.outer(cross, tv + norm[j] * cross)
        ad += np.outer(cross, bv)
        if rho is not None:
            extra += 2.0 * alpha * rho[j]
    return order_taken, total


def _apply_prefix_with_guard(raw, q, w, o, edges, spec, loc, turns, order_taken, rows_old, e2_old, e1_old, alpha, use_tilt):
    """Apply longest legal prefix of order_taken that satisfies exact merit + tight e1 cap."""
    if not order_taken:
        return 0, 0.0
    e1_cap = (
        (max(e1_old + 0.0015, 0.0215) if e2_old > 0.0205 else max(e1_old + 0.00025, 0.02015))
        if alpha > 0.0 else 1.0
    )
    k = len(order_taken)
    while k >= 1:
        sub_ord = order_taken[:k]
        qc = q.copy()
        qc[N + loc[sub_ord]] = turns[sub_ord]
        verify_partition(qc, spec)
        y_new = y_of(decode(qc[N:], edges), w)
        res_new = raw.target_residual(y_new, use_tilt=use_tilt)
        e2_new = float(np.linalg.norm(res_new))
        del res_new
        e1_new = float(np.linalg.norm(matched(raw.base - unpack(o.ravel() @ y_new), rows_old)[0]))
        if e1_new <= e1_cap and e2_new * e2_new + alpha * e1_new * e1_new < e2_old * e2_old + alpha * e1_old * e1_old - 1e-14:
            q[N:] = qc[N:]
            return k, (e2_new - e2_old) * 1000.0
        k //= 2
    return 0, 0.0


def accept_joint_rows(q2, loc, turns, u, w, edges, y, res_m, rows, e1_mat, U1, perm1, z_vec, alpha, max_accept=120):
    order_taken, total = accept_joint_rows_order(
        q2, loc, turns, u, w, edges, y, res_m, rows, e1_mat, U1, perm1, z_vec, alpha, max_accept=max_accept
    )
    ans = q2.copy()
    if order_taken:
        ans[loc[order_taken]] = turns[order_taken]
    return ans, len(order_taken), total


def accept_joint_blocks_order(q2, alt, w, edges, loc, block, u, y, res_m, grad_one=None, max_blocks=50):
    if len(loc) == 0:
        return [], None, None, 0.0
    _, perm = np.unique(block, return_inverse=True)
    order = np.argsort(perm)
    loc = loc[order]
    perm = perm[order]
    start = np.r_[0, np.flatnonzero(np.diff(perm)) + 1]
    d = proj(decode(alt[loc], edges)) - proj(u[loc])
    r, b, c_dim = w.shape
    c = np.zeros((len(loc), r, c_dim), dtype=np.float64)
    c[np.arange(len(loc)), loc // b] = w.reshape(-1, c_dim)[loc]
    c = c.reshape(len(loc), -1)
    bv = c @ y
    for i0, i1 in zip(start, np.r_[start[1:], len(loc)]):
        bv[i0:i1] += 0.5 * (c[i0:i1] @ c[i0:i1].T) @ d[i0:i1]
    lin = 4.0 * np.einsum("ij,ij->i", bv, d @ res_m)
    bd = bv @ d.T
    gram = 2.0 * ((bv @ bv.T) * (d @ d.T) + bd * bd.T)
    if grad_one is not None:
        z_vec, rows, e1_mat, U1, match1, alpha = grad_one
        delta = z_vec[loc, None] * (d - (d @ proj(U1.T[match1]).T) @ proj(rows))
        lin += 2.0 * alpha * (delta @ pack(e1_mat))
        gram += alpha * (delta @ delta.T)
    linear = np.add.reduceat(lin, start)
    G = np.add.reduceat(np.add.reduceat(gram, start, axis=0), start, axis=1)
    gain = linear + G.diagonal()
    active = np.ones(len(start), dtype=bool)
    total = 0.0
    taken_blocks = []
    while active.any() and len(taken_blocks) < max_blocks:
        j = int(np.where(active, gain, np.inf).argmin())
        if gain[j] >= -1e-16:
            break
        total += float(gain[j])
        gain += 2.0 * G[j]
        active[j] = False
        taken_blocks.append(j)
    return taken_blocks, loc, perm, total


def accept_joint_blocks(q2, alt, w, edges, loc, block, u, y, res_m, grad_one=None, max_blocks=50):
    taken_blocks, loc_s, perm_s, total = accept_joint_blocks_order(
        q2, alt, w, edges, loc, block, u, y, res_m, grad_one=grad_one, max_blocks=max_blocks
    )
    after = q2.copy()
    if taken_blocks:
        mask_b = np.zeros(int(perm_s.max()) + 1, dtype=bool)
        mask_b[taken_blocks] = True
        change = loc_s[mask_b[perm_s]]
        after[change] = alt[change]
        return after, int(len(change)), total
    return after, 0, 0.0


# ---------------------------------------------------------------------------
# Derivatives + Vectorized 76x76 Exact-u' Nonlinear Oracle (Superpowers 1 & 2)
# ---------------------------------------------------------------------------
def compute_two_body_state(raw: CompactRaw, q: np.ndarray, w: np.ndarray, o: np.ndarray, edges: np.ndarray, alpha: float, use_tilt: bool = False):
    u2 = decode(q[N:], edges)
    rows = decode(q[:N], edges)
    y = y_of(u2, w)
    res = raw.target_residual(y, use_tilt=use_tilt)
    H1 = raw.base - unpack(o.ravel() @ y)
    e1_mat, ev1, U1, vals1, perm1 = matched(H1, rows)
    adj1 = np.empty_like(ev1)
    adj1[perm1] = proj(rows) @ pack(e1_mat)
    E1_eff = e1_mat - (U1 * adj1) @ U1.T
    z_vec = (w @ o[:, :, None]).reshape(-1)

    r, b, c_dim = w.shape
    gy = (y @ res).reshape(r, c_dim, -1)
    grad_u = np.empty((len(u2), N), dtype=np.float64)
    mass = np.empty(len(u2), dtype=np.float64)
    mu_arr = np.empty(len(u2), dtype=np.float64)
    for j in range(r):
        sl = slice(b * j, b * j + b)
        a_j = w[j] @ y[c_dim * j : c_dim * j + c_dim]
        q_j = w[j] @ gy[j]
        mass[sl] = (a_j * a_j).sum(1)
        mu_arr[sl] = (w[j] * w[j]).sum(1)
        grad_u[sl] = 2.0 * (unpack(q_j) @ u2[sl, :, None])[:, :, 0]
    if alpha > 0.0:
        grad_u += alpha * z_vec[:, None] * (u2 @ E1_eff)
    g, amp = chart_gradient(q[N:], edges, grad_u)
    g /= STEP
    h = mass[:, None] * (amp * amp)
    if alpha > 0.0:
        h += 0.5 * alpha * ((amp * z_vec[:, None]) ** 2)
    return dict(
        u2=u2, rows=rows, y=y, res=res, gy=gy, e1_mat=e1_mat, U1=U1, perm1=perm1,
        E1_eff=E1_eff, z_vec=z_vec, g=g, h=h, mass=mass, mu=mu_arr,
    )


def _batch_exact_u_oracle(U_cand, u0, Q_batch, A_batch, E1_eff, aa_vec, mu_vec, z_vec, alpha):
    """Vectorized exact-u' nonlinear objective over (M, K, 76) candidate unit vectors!"""
    # U_cand: (M, K, 76), u0: (M, 76), Q_batch/A_batch: (M, 76, 76)
    q0 = np.einsum("mi,mij,mj->m", u0, Q_batch, u0)
    a0 = np.einsum("mi,mij,mj->m", u0, A_batch, u0)
    dq = np.einsum("mki,mij,mkj->mk", U_cand, Q_batch, U_cand) - q0[:, None]
    da = np.einsum("mki,mij,mkj->mk", U_cand, A_batch, U_cand) - a0[:, None]
    dot = np.einsum("mki,mi->mk", U_cand, u0)
    ndp2 = np.maximum(0.0, 2.0 - 2.0 * dot * dot)
    val = (
        4.0 * dq
        + 2.0 * aa_vec[:, None] * ndp2
        + 2.0 * da * da
        + 4.0 * mu_vec[:, None] * da * ndp2
        + (mu_vec[:, None] ** 2) * ndp2 * ndp2
    )
    if alpha > 0.0:
        e0 = np.einsum("mi,ij,mj->m", u0, E1_eff, u0)
        de1 = np.einsum("mki,ij,mkj->mk", U_cand, E1_eff, U_cand) - e0[:, None]
        val += alpha * (2.0 * z_vec[:, None] * de1 + (z_vec[:, None] ** 2) * ndp2)
    return val


def _row_exact_u_oracle(U_cand, u0, Q_i, A_i, E1_eff, aa_i, mu_i, z_i, alpha):
    q0 = float(u0 @ (Q_i @ u0))
    a0 = float(u0 @ (A_i @ u0))
    dq = ((U_cand @ Q_i) * U_cand).sum(1) - q0
    da = ((U_cand @ A_i) * U_cand).sum(1) - a0
    dot = U_cand @ u0
    ndp2 = np.maximum(0.0, 2.0 - 2.0 * dot * dot)
    val = (
        4.0 * dq
        + 2.0 * aa_i * ndp2
        + 2.0 * da * da
        + 4.0 * mu_i * da * ndp2
        + (mu_i * mu_i) * ndp2 * ndp2
    )
    if alpha > 0.0 and z_i != 0.0:
        e0 = float(u0 @ (E1_eff @ u0))
        de1 = ((U_cand @ E1_eff) * U_cand).sum(1) - e0
        val += alpha * (2.0 * z_i * de1 + (z_i * z_i) * ndp2)
    return val


def _row_jacobians(q_row: np.ndarray, edges: np.ndarray):
    r = np.zeros(N, dtype=np.float64)
    r[0] = 1.0
    jac = np.zeros((75, N), dtype=np.float64)
    cc = np.cos(q_row.astype(np.float64) * STEP)
    ss = np.sin(q_row.astype(np.float64) * STEP)
    for k in range(75):
        a, b = int(edges[k, 0]), int(edges[k, 1])
        jac[:k, b] = ss[k] * jac[:k, a]
        jac[:k, a] *= cc[k]
        jac[k, a] = -ss[k] * r[a]
        jac[k, b] = cc[k] * r[a]
        ra = r[a]
        r[a] = cc[k] * ra
        r[b] = ss[k] * ra
    return r, jac


def super_free_and_invariant_sweep(
    raw: CompactRaw,
    q: np.ndarray,
    w: np.ndarray,
    o: np.ndarray,
    edges: np.ndarray,
    spec: list[dict],
    alpha: float,
    max_rows: int = 240,
    cd_rounds: int = 2,
    use_tilt: bool = True,
    max_accept: int = 80,
):
    """SUPERPOWERS 1 + 2 (Vectorized!): Exact 76x76 nonlinear free-leader + coupled invariant-Delta search!"""
    st = compute_two_body_state(raw, q, w, o, edges, alpha, use_tilt=use_tilt)
    u2, y, res = st["u2"], st["y"], st["res"]
    g, h = st["g"], st["h"]
    free_cols = get_free_cols(spec)
    n2 = len(u2)
    off2 = planted_shift(len(q))[N:]
    x2 = q[N:] ^ off2
    base2 = signed6(x2)

    inv_lanes: list[np.ndarray] = []
    for ch in spec:
        ids = np.arange(5 * ch["start"], 5 * ch["stop"])
        for lane in range(5):
            inv_lanes.append(ids[lane::5])

    row_score = np.zeros(n2, dtype=np.float64)
    c64 = np.arange(64, dtype=np.uint8)
    s64 = signed6(c64)

    if len(free_cols):
        d_free = s64[None, None, :] - base2[:, free_cols, None]
        val_free = d_free * (g[:, free_cols, None] + h[:, free_cols, None] * d_free)
        row_score += np.maximum(0.0, -val_free.min(axis=2)).sum(axis=1)

    top_lane_cands = []
    for jj in inv_lanes:
        val_d = signed6(x2[:, jj, None] ^ c64[None, None, :]) - base2[:, jj, None]
        obj_l = (val_d * (g[:, jj, None] + h[:, jj, None] * val_d)).sum(axis=1)
        row_score += np.maximum(0.0, -obj_l.min(axis=1))
        top8 = np.argpartition(obj_l, 8, axis=1)[:, :8]
        top_lane_cands.append((jj, top8))

    cand_rows = np.flatnonzero(row_score > 1e-18)
    if len(cand_rows) == 0:
        return 0, 0.0
    cand_rows = cand_rows[np.argsort(-row_score[cand_rows])[:max_rows]]
    M = len(cand_rows)

    sub = splitmass(edges)
    E1_eff = st["E1_eff"]
    r_dim, b_dim, c_dim = w.shape
    Q_batch = np.empty((M, N, N), dtype=np.float64)
    A_batch = np.empty((M, N, N), dtype=np.float64)
    for m_i, r_idx in enumerate(cand_rows):
        rr, bb = int(r_idx // b_dim), int(r_idx % b_dim)
        w_rb = w[rr, bb]
        Q_batch[m_i] = unpack(w_rb @ st["gy"][rr])
        A_batch[m_i] = unpack(w_rb @ y[c_dim * rr : c_dim * rr + c_dim])
    u0_batch = u2[cand_rows]
    aa_vec = st["mass"][cand_rows]
    mu_vec = st["mu"][cand_rows]
    z_vec = st["z_vec"][cand_rows]

    q_cur = q[N:][cand_rows].copy()
    x_cur = q_cur ^ off2[cand_rows]
    cur_val = np.zeros(M, dtype=np.float64)

    for rd in range(cd_rounds):
        any_improved = False
        # (A) Exact 64-bin coordinate descent over ALL free leader columns!
        if len(free_cols):
            for m_i in range(M):
                r_vec, jac = _row_jacobians(q_cur[m_i], edges)
                Q_i = Q_batch[m_i]
                A_i = A_batch[m_i]
                u0 = u0_batch[m_i]
                aa_i, mu_i, z_i = float(aa_vec[m_i]), float(mu_vec[m_i]), float(z_vec[m_i])
                for col in free_cols:
                    b0 = int(signed6(x_cur[m_i, col]))
                    valid_t = np.arange(-32 - b0, 32 - b0, dtype=np.int64)
                    p_v = sub[col] * r_vec
                    j_v = jac[col]
                    U_cand = (
                        r_vec[None, :]
                        + (np.cos(valid_t * STEP) - 1.0)[:, None] * p_v[None, :]
                        + np.sin(valid_t * STEP)[:, None] * j_v[None, :]
                    )
                    vals = _row_exact_u_oracle(U_cand, u0, Q_i, A_i, E1_eff, aa_i, mu_i, z_i, alpha)
                    best_k = int(vals.argmin())
                    if vals[best_k] < cur_val[m_i] - 1e-14:
                        t_step = int(valid_t[best_k])
                        if t_step != 0:
                            q_cur[m_i, col] = physical7((b0 + t_step) & 63, q_cur[m_i, col])
                            x_cur[m_i, col] = q_cur[m_i, col] ^ off2[cand_rows[m_i], col]
                            cur_val[m_i] = float(vals[best_k])
                            r_vec, jac = _row_jacobians(q_cur[m_i], edges)
                            any_improved = True

        # (B) VECTORIZED exact coupled invariant-Delta lane search (1 decode_fast call per lane!)
        K_s = 8
        for jj, top8 in top_lane_cands:
            shifts = top8[cand_rows]  # (M, 8)
            Q_all = np.repeat(q_cur[:, None, :], K_s, axis=1)  # (M, 8, 75)
            # Apply XOR shifts on lane columns jj
            x_lane = x_cur[:, None, jj] ^ shifts[:, :, None]  # (M, 8, len(jj))
            Q_all[:, :, jj] = physical7(x_lane, q_cur[:, None, jj])
            U_all = decode_fast(Q_all.reshape(M * K_s, 75), edges).reshape(M, K_s, N)
            vals = _batch_exact_u_oracle(U_all, u0_batch, Q_batch, A_batch, E1_eff, aa_vec, mu_vec, z_vec, alpha)
            best_k = vals.argmin(axis=1)
            best_v = vals[np.arange(M), best_k]
            win = best_v < cur_val - 1e-14
            if np.any(win):
                w_idx = np.flatnonzero(win)
                q_cur[w_idx] = Q_all[w_idx, best_k[w_idx]]
                x_cur[w_idx] = q_cur[w_idx] ^ off2[cand_rows[w_idx]]
                cur_val[w_idx] = best_v[w_idx]
                any_improved = True

        if not any_improved:
            break

    keep = cur_val < -1e-15
    if not np.any(keep):
        return 0, 0.0
    loc = cand_rows[keep]
    turns = q_cur[keep]
    del Q_batch, A_batch
    e2_old = float(np.linalg.norm(res))
    e1_old = float(np.linalg.norm(st["e1_mat"]))
    rows_old = st["rows"]
    order_taken, _ = accept_joint_rows_order(
        q[N:], loc, turns, u2, w, edges, y, res, rows_old, st["e1_mat"], st["U1"], st["perm1"], st["z_vec"], alpha,
        max_accept=max_accept,
    )
    del st, res, u2, y
    gc.collect()
    return _apply_prefix_with_guard(raw, q, w, o, edges, spec, loc, turns, order_taken, rows_old, e2_old, e1_old, alpha, use_tilt)


# ---------------------------------------------------------------------------
# Regular trellis step + Superpower 3 (L12 refresh/multi-coset + H[h] retag)
# ---------------------------------------------------------------------------
def step_regular_trellis(
    raw: CompactRaw,
    q: np.ndarray,
    w: np.ndarray,
    o: np.ndarray,
    edges: np.ndarray,
    spec: list[dict],
    alpha: float,
    margin: float = 1.003,
    limit: int = 220,
    use_tilt: bool = True,
    max_accept: int = 90,
):
    st = compute_two_body_state(raw, q, w, o, edges, alpha, use_tilt=use_tilt)
    u2, y, res = st["u2"], st["y"], st["res"]
    g, h = st["g"], st["h"]
    off2 = planted_shift(len(q))[N:]
    x = q[N:] ^ off2
    new_x = x.copy()
    base = signed6(x)
    groups = []
    free = np.ones(75, dtype=bool)
    for ch in spec:
        lo, hi, m = ch["start"], ch["stop"], ch["mode"]
        s = slice(5 * lo, 5 * hi)
        free[s] = False
        if isinstance(m, int):
            T = np.array(ch["tags"][N:], dtype=np.uint16)
            if m >= 20 or hi - lo > 2:
                new_x[:, s] = project_regular(x[:, s], g[:, s], h[:, s] * margin, ch, T, -1.0, radius=6)
            else:
                P = np.array(ch["P"] * 2, dtype=np.uint16)
                new_x[:, s] = solve_trellis(x[:, s], g[:, s], h[:, s] * margin, P, 30 - m, goals=T[:, 0], radius=3, floor=-1.0)[0]
            groups.append(list(range(s.start, s.stop)))
        else:
            c64 = np.arange(64, dtype=np.uint8)
            ids = np.arange(s.start, s.stop)
            for lane in range(5):
                jj = ids[lane::5]
                val = signed6(x[:, jj, None] ^ c64) - base[:, jj, None]
                obj = (val * (g[:, jj, None] + h[:, jj, None] * val * margin)).sum(1)
                new_x[:, jj] = physical7(x[:, jj] ^ c64[obj.argmin(1)][:, None], x[:, jj])
                groups.append(jj.tolist())
    a = np.flatnonzero(free)
    if len(a):
        move = np.rint(-g[:, a] / np.maximum(2.0 * margin * h[:, a], 1e-23)).clip(-3, 3)
        new_x[:, a] = ((base[:, a] + move).clip(-32, 31) % 128).astype(np.uint8)
        groups.extend([[int(i)] for i in a])
    delta = signed6(new_x) - base
    gain_mat = -delta * (g + h * delta)
    gain = np.stack([gain_mat[:, jj].sum(1) for jj in groups], axis=1)
    trial = new_x ^ off2

    block = gain.argmax(1)
    value = gain.max(1)
    loc = np.flatnonzero(value > 1e-18)
    if not len(loc):
        return 0
    loc = loc[np.argsort(-value[loc])[:limit]]
    alt = q[N:][loc].copy()
    for j in np.unique(block[loc]):
        sel = np.flatnonzero(block[loc] == j)
        idx_c = groups[j]
        alt[sel[:, None], idx_c] = trial[loc[sel, None], idx_c]

    e2_old = float(np.linalg.norm(res))
    e1_old = float(np.linalg.norm(st["e1_mat"]))
    rows_old = st["rows"]
    order_taken, _ = accept_joint_rows_order(
        q[N:], loc, alt, u2, w, edges, y, res, rows_old, st["e1_mat"], st["U1"], st["perm1"], st["z_vec"], alpha,
        max_accept=max_accept,
    )
    del st, res, u2, y
    gc.collect()
    n_acc, _ = _apply_prefix_with_guard(raw, q, w, o, edges, spec, loc, alt, order_taken, rows_old, e2_old, e1_old, alpha, use_tilt)
    return n_acc


def super_omega_refresh(
    raw: CompactRaw,
    q: np.ndarray,
    w: np.ndarray,
    o: np.ndarray,
    edges: np.ndarray,
    spec: list[dict],
    alpha: float,
    margin: float = 1.005,
    n_coset_options: int = 1,
    max_coset_banks: int = 24,
    use_tilt: bool = True,
    max_blocks: int = 40,
):
    omega_chains = [ch for ch in spec if ch["mode"] == "omega"]
    if not omega_chains:
        return 0
    _, _, cond98, coset93, bs82, codes, leaders = _dlls()
    st = compute_two_body_state(raw, q, w, o, edges, alpha, use_tilt=use_tilt)
    u2, y, res = st["u2"], st["y"], st["res"]
    g, h = st["g"], st["h"]
    grad_one = (st["z_vec"], st["rows"], st["e1_mat"], st["U1"], st["perm1"], alpha) if alpha > 0.0 else None

    opts = q[N:].copy()
    n2 = len(u2)
    tail_rem = (n2 + N) % 16
    sl = slice(4, n2 - tail_rem)
    n_sl = sl.stop - sl.start
    assert n_sl % 16 == 0
    n_bk = n_sl // 16

    for ch in omega_chains:
        s = slice(5 * ch["start"], 5 * ch["stop"])
        qs = np.ascontiguousarray(q[N:][sl, s], dtype=np.uint8)
        gs = np.ascontiguousarray(g[sl, s], dtype=np.float64)
        hs = np.ascontiguousarray(h[sl, s] * margin, dtype=np.float64)
        f = np.empty((n_sl, 5, 64), dtype=np.float32)
        root = np.empty(f.shape, dtype=np.uint8)
        cond98(n_sl, ptr(qs), ptr(gs), ptr(hs), ptr(f), ptr(root))
        old = pack5(qs[:, :5] ^ qs[:, 5:])
        out = old.copy()
        if n_coset_options <= 1:
            for i in range(0, n_sl, 16):
                z = coset93(1, 28, ptr(f[i:]), ptr(codes), ptr(old[i:]), ptr(out[i:]))
                assert np.isfinite(z)
        else:
            # Rank banks by current L12 excess cost above min(f), switch cosets on top max_coset_banks!
            lookup_gp = np.ascontiguousarray(_GP_LOOKUP, dtype=np.uint16)
            old_d = unpack5(old)
            cur_c = f[np.arange(n_sl)[:, None], np.arange(5), old_d].sum(axis=1) - f.min(axis=2).sum(axis=1)
            bank_gap = cur_c.reshape(n_bk, 16).sum(axis=1)
            top_banks = np.argsort(-bank_gap)[:max_coset_banks]
            for hb in top_banks:
                i = int(hb) * 16
                f64 = np.ascontiguousarray(f[i : i + 16], dtype=np.float64)
                mat = np.empty((16, 16384), dtype=np.float64)
                rc = bs82.prices82(16, 14, ptr(lookup_gp), ptr(f64), ptr(mat), None)
                assert rc == 0
                top_s = np.argsort(mat.sum(0))[:n_coset_options]
                best_z = coset93(1, 24, ptr(f[i:]), ptr(codes), ptr(old[i:]), ptr(out[i:]))
                cand_out = np.zeros(16, dtype=np.uint32)
                picks = np.ascontiguousarray(leaders[top_s], dtype=np.uint32)
                z_new = coset93(len(picks), 20, ptr(f[i:]), ptr(codes), ptr(picks), ptr(cand_out))
                if np.isfinite(z_new) and z_new < best_z - 1e-12:
                    out[i : i + 16] = cand_out
        d = unpack5(out)
        r_best = root[np.arange(n_sl)[:, None], np.arange(5), d]
        y_phys = physical7(np.column_stack((r_best, r_best ^ d)), qs)
        opts[sl, s] = y_phys

        if tail_rem == 1:
            row_t = n2 - 1
            off_t = planted_shift(len(q))[N + row_t, s]
            x_t = q[N + row_t, s] ^ off_t
            b_t = signed6(x_t)
            mv = np.rint(-g[row_t, s] / np.maximum(2.0 * margin * h[row_t, s], 1e-23)).clip(-4, 4)
            nx_t = ((b_t + mv).clip(-32, 31) % 128).astype(np.uint8)
            opts[row_t, s] = nx_t ^ off_t

    loc = np.flatnonzero(np.any(opts != q[N:], axis=1))
    if not len(loc):
        return 0
    if n_coset_options <= 1:
        grp = np.array([0, 0, 1, 1, 2, 2, 3, 4, 0, 0, 1, 1, 2, 2, 5, 6])
        block = ((loc + N) // 16) * 7 + grp[(loc + N) % 16]
    else:
        block = (loc + N) // 16
    e2_old = float(np.linalg.norm(res))
    e1_old = float(np.linalg.norm(st["e1_mat"]))
    rows_old = st["rows"]
    taken_blocks, loc_s, perm_s, _ = accept_joint_blocks_order(
        q[N:], opts, w, edges, loc, block, u2, y, res, grad_one, max_blocks=max_blocks
    )
    del st, res, u2, y, grad_one
    gc.collect()
    if taken_blocks:
        e1_cap = (
        (max(e1_old + 0.0015, 0.0215) if e2_old > 0.0205 else max(e1_old + 0.00025, 0.02015))
        if alpha > 0.0 else 1.0
    )
        k = len(taken_blocks)
        n_tot_b = int(perm_s.max()) + 1
        while k >= 1:
            mask_b = np.zeros(n_tot_b, dtype=bool)
            mask_b[taken_blocks[:k]] = True
            change = loc_s[mask_b[perm_s]]
            qc = q.copy()
            qc[N + change] = opts[change]
            verify_partition(qc, spec)
            y_new = y_of(decode(qc[N:], edges), w)
            res_new = raw.target_residual(y_new, use_tilt=use_tilt)
            e2_new = float(np.linalg.norm(res_new))
            del res_new
            e1_new = float(np.linalg.norm(matched(raw.base - unpack(o.ravel() @ y_new), rows_old)[0]))
            if e1_new <= e1_cap and e2_new * e2_new + alpha * e1_new * e1_new < e2_old * e2_old + alpha * e1_old * e1_old - 1e-14:
                q[N:] = qc[N:]
                return int(len(change))
            k //= 2
    return 0


def super_regular_bank_retag(
    raw: CompactRaw,
    q: np.ndarray,
    w: np.ndarray,
    o: np.ndarray,
    edges: np.ndarray,
    spec: list[dict],
    alpha: float,
    margin: float = 1.005,
    max_banks: int = 32,
    use_tilt: bool = True,
):
    """SUPERPOWER 3B: Re-optimize 16-row bank syndrome H[h] on regular m20/m18/m22 chains (0 CCX penalty!)."""
    reg_chains = [ch for ch in spec if isinstance(ch["mode"], int)]
    if not reg_chains:
        return 0
    st = compute_two_body_state(raw, q, w, o, edges, alpha, use_tilt=use_tilt)
    u2, y, res = st["u2"], st["y"], st["res"]
    g, h = st["g"], st["h"]
    grad_one = (st["z_vec"], st["rows"], st["e1_mat"], st["U1"], st["perm1"], alpha) if alpha > 0.0 else None
    off = planted_shift(len(q))
    n_tot = len(q)
    n_banks_full = n_tot // 16
    total_acc = 0

    for ch in reg_chains:
        lo, hi, m = ch["start"], ch["stop"], ch["mode"]
        k = 30 - m
        if k > 12:
            continue
        s = slice(5 * lo, 5 * hi)
        P = np.array(ch["P"], dtype=np.uint16)
        T = np.array(ch["tags"], dtype=np.uint16).copy()
        width = T.shape[1]
        opts = q[N:].copy()
        new_T = T.copy()
        x2 = q[N:, s] ^ off[N:, s]
        ar_s = np.arange(1 << k, dtype=np.uint16)

        # Rank full two-body banks h=5..n_banks_full-1 by unconstrained gradient improvement potential!
        bank_pot = np.zeros(n_banks_full, dtype=np.float64)
        for hb in range(5, n_banks_full):
            r0 = hb * 16 - N
            r1 = r0 + 16
            bank_pot[hb] = float((g[r0:r1, s] ** 2 / np.maximum(h[r0:r1, s], 1e-12)).sum())
        cand_banks = np.argsort(-bank_pot)[:max_banks]
        cand_banks = [int(hb) for hb in cand_banks if hb >= 5]

        if width == 1:
            L0 = T[:16, 0] ^ T[0, 0]
            P2 = np.vstack([P, P])
            for hb in cand_banks:
                r0 = hb * 16 - N
                r1 = r0 + 16
                prices = solve_trellis(x2[r0:r1], g[r0:r1, s], h[r0:r1, s] * margin, P2, k, goals=None, radius=63, floor=-1.0)
                bank_cost = np.zeros(1 << k, dtype=np.float64)
                for l_i in range(16):
                    bank_cost += prices[l_i, ar_s ^ L0[l_i]]
                best_H = int(bank_cost.argmin())
                cur_H = int(T[hb * 16, 0] ^ L0[0])
                if best_H != cur_H:
                    goals = (best_H ^ L0).astype(np.uint16)
                    new_T[hb * 16 : hb * 16 + 16, 0] = goals
                    sol_x = solve_trellis(x2[r0:r1], g[r0:r1, s], h[r0:r1, s] * margin, P2, k, goals=goals, radius=63, floor=-1.0)[0]
                    opts[r0:r1, s] = sol_x ^ off[hb * 16 : hb * 16 + 16, s]
        else:
            L_mat = T[:16] ^ T[0:1]
            for hb in cand_banks:
                r0 = hb * 16 - N
                r1 = r0 + 16
                node_prices = []
                for j in range(width):
                    kj = ch.get("first_k", k) if j == 0 else (ch.get("last_k", k) if (j == width - 1 and width >= 3) else k)
                    mask = (1 << kj) - 1
                    part = slice(5 * j, 5 * j + 5)
                    cur = solve_trellis(
                        x2[r0:r1, part],
                        g[r0:r1, s.start + 5 * j : s.start + 5 * j + 5],
                        h[r0:r1, s.start + 5 * j : s.start + 5 * j + 5] * margin,
                        P & mask, kj, radius=8, floor=-1.0,
                    )
                    node_prices.append((kj, mask, cur))
                H_cur = (T[hb * 16] ^ L_mat[0]).copy()

                def _bank_bill(H_vec):
                    tot = np.zeros((16, 1 << k), dtype=np.float64)
                    for j, (kj, mask, cur) in enumerate(node_prices):
                        tg = (H_vec[j] ^ L_mat[:, j]) & mask
                        tot += cur[np.arange(16)[:, None], (tg[:, None] ^ ar_s[None, :]) & mask]
                    return float(tot.min(axis=1).sum())

                best_cost = _bank_bill(H_cur)
                changed = False
                for j in range(1, width):
                    base_tot = np.zeros((16, 1 << k), dtype=np.float64)
                    for j2, (kj2, mask2, cur2) in enumerate(node_prices):
                        if j2 == j:
                            continue
                        tg2 = (H_cur[j2] ^ L_mat[:, j2]) & mask2
                        base_tot += cur2[np.arange(16)[:, None], (tg2[:, None] ^ ar_s[None, :]) & mask2]
                    kj, mask, cur_j = node_prices[j]
                    top_a = np.argpartition(base_tot, 12, axis=1)[:, :12]
                    cand_scores = np.zeros(1 << kj, dtype=np.float64)
                    for l_i in range(16):
                        aa = top_a[l_i]
                        ba = base_tot[l_i, aa]
                        idx_tbl = (aa[:, None] ^ ar_s[: (1 << kj)][None, :] ^ L_mat[l_i, j]) & mask
                        cand_scores += (ba[:, None] + cur_j[l_i, idx_tbl]).min(axis=0)
                    best_hj = int(cand_scores.argmin())
                    if best_hj != int(H_cur[j]):
                        H_try = H_cur.copy()
                        H_try[j] = best_hj
                        c_try = _bank_bill(H_try)
                        if c_try < best_cost - 1e-12:
                            H_cur = H_try
                            best_cost = c_try
                            changed = True
                if changed:
                    tg_mat = (H_cur[None, :] ^ L_mat).astype(np.uint16)
                    if "first_k" in ch:
                        tg_mat[:, 0] &= (1 << ch["first_k"]) - 1
                    if "last_k" in ch:
                        tg_mat[:, -1] &= (1 << ch["last_k"]) - 1
                    new_T[hb * 16 : hb * 16 + 16] = tg_mat
                    sol_x = project_regular(x2[r0:r1], g[r0:r1, s], h[r0:r1, s] * margin, ch, tg_mat, -1.0, radius=8)
                    opts[r0:r1, s] = sol_x ^ off[hb * 16 : hb * 16 + 16, s]

        loc = np.flatnonzero(np.any(opts != q[N:], axis=1))
        if not len(loc):
            continue
        block = (loc + N) // 16
        e2_old = float(np.linalg.norm(res))
        e1_old = float(np.linalg.norm(st["e1_mat"]))
        rows_old = st["rows"]
        taken_blocks, loc_s, perm_s, _ = accept_joint_blocks_order(
            q[N:], opts, w, edges, loc, block, u2, y, res, grad_one, max_blocks=16
        )
        del st, res, u2, y, grad_one
        gc.collect()
        if taken_blocks:
            e1_cap = (
        (max(e1_old + 0.0015, 0.0215) if e2_old > 0.0205 else max(e1_old + 0.00025, 0.02015))
        if alpha > 0.0 else 1.0
    )
            k_take = len(taken_blocks)
            n_tot_b = int(perm_s.max()) + 1
            old_tags = ch["tags"]
            while k_take >= 1:
                mask_b = np.zeros(n_tot_b, dtype=bool)
                mask_b[taken_blocks[:k_take]] = True
                change = loc_s[mask_b[perm_s]]
                qc = q.copy()
                qc[N + change] = opts[change]
                acc_banks = np.unique((change + N) // 16)
                T_upd = T.copy()
                for hb in acc_banks:
                    T_upd[hb * 16 : hb * 16 + 16] = new_T[hb * 16 : hb * 16 + 16]
                ch["tags"] = T_upd.tolist()
                verify_partition(qc, spec)
                y_new = y_of(decode(qc[N:], edges), w)
                res_new = raw.target_residual(y_new, use_tilt=use_tilt)
                e2_new = float(np.linalg.norm(res_new))
                del res_new
                e1_new = float(np.linalg.norm(matched(raw.base - unpack(o.ravel() @ y_new), rows_old)[0]))
                if e1_new <= e1_cap and e2_new * e2_new + alpha * e1_new * e1_new < e2_old * e2_old + alpha * e1_old * e1_old - 1e-14:
                    q[N:] = qc[N:]
                    total_acc += int(len(change))
                    break
                ch["tags"] = old_tags
                k_take //= 2
        # Recompute state for next chain if needed
        if ch is not reg_chains[-1]:
            st = compute_two_body_state(raw, q, w, o, edges, alpha, use_tilt=use_tilt)
            u2, y, res, g, h = st["u2"], st["y"], st["res"], st["g"], st["h"]
            grad_one = (st["z_vec"], st["rows"], st["e1_mat"], st["U1"], st["perm1"], alpha) if alpha > 0.0 else None
    return total_acc


# ---------------------------------------------------------------------------
# SUPERPOWER 4: Vectorized Full One-Body (q[:76]) Exact Nonlinear Search
# ---------------------------------------------------------------------------
def super_one_body_sweep(
    raw: CompactRaw,
    q: np.ndarray,
    w: np.ndarray,
    o: np.ndarray,
    edges: np.ndarray,
    spec: list[dict],
    rounds: int = 8,
):
    y = y_of(decode(q[N:], edges), w)
    H = raw.base - unpack(o.ravel() @ y)
    ev, V = np.linalg.eigh(H)

    q1 = q[:N].copy()
    off1 = planted_shift(len(q))[:N]
    free_cols = get_free_cols(spec)
    sub = splitmass(edges)
    inv_lanes = []
    for ch in spec:
        ids = np.arange(5 * ch["start"], 5 * ch["stop"])
        for lane in range(5):
            inv_lanes.append(ids[lane::5])

    rows = decode(q1, edges)

    def _eval_rows(rmat):
        i_a, j_a = linear_sum_assignment(-np.abs(rmat @ V))
        vals = np.empty_like(ev)
        vals[i_a] = ev[j_a]
        err = (rmat.T * vals) @ rmat - H
        return err, vals, float(np.vdot(err, err))

    err, vals, cost = _eval_rows(rows)
    rng = np.random.default_rng(411)
    c64 = np.arange(64, dtype=np.uint8)

    for rd in range(rounds):
        old_cost = cost
        # (A) Exact 64-bin free-column 1-angle AND 2-angle pair moves on ALL free_cols
        if len(free_cols):
            for i in rng.permutation(N):
                r_vec, jac = _row_jacobians(q1[i], edges)
                one_mat = vals[i] * (err - vals[i] * np.outer(r_vec, r_vec))
                x_i = q1[i] ^ off1[i]
                best_d = 0.0
                best_col = -1
                best_s = 0
                best_u = None
                for col in free_cols:
                    b0 = int(signed6(x_i[col]))
                    valid_t = np.arange(-32 - b0, 32 - b0, dtype=np.int64)
                    p_v = sub[col] * r_vec
                    j_v = jac[col]
                    d_mat = (np.cos(valid_t * STEP) - 1.0)[:, None] * p_v[None, :] + np.sin(valid_t * STEP)[:, None] * j_v[None, :]
                    prod = d_mat @ one_mat
                    delta = 2.0 * (2.0 * (prod @ r_vec) + (prod * d_mat).sum(1))
                    k_min = int(delta.argmin())
                    if delta[k_min] < best_d - 1e-14:
                        best_d = float(delta[k_min])
                        best_col = int(col)
                        best_s = b0 + int(valid_t[k_min])
                        best_u = r_vec + d_mat[k_min]
                if len(free_cols) >= 2:
                    t4 = np.repeat(np.array([-1, 1, -2, 2], dtype=np.int64), len(free_cols))
                    c4 = np.tile(free_cols, 4)
                    d4 = (np.cos(t4[:, None] * STEP) - 1.0) * (sub[c4] * r_vec[None, :]) + np.sin(t4[:, None] * STEP) * jac[c4]
                    p4 = d4 @ one_mat
                    del1 = 2.0 * (2.0 * (p4 @ r_vec) + (p4 * d4).sum(1))
                    new_b4 = signed6(x_i[c4]) + t4
                    bad = (new_b4 < -32) | (new_b4 > 31)
                    del1[bad] = np.inf
                    two = del1[:, None] + del1[None, :] + 4.0 * (p4 @ d4.T)
                    two[c4[:, None] == c4[None, :]] = np.inf
                    two[bad, :] = np.inf
                    two[:, bad] = np.inf
                    p_a, p_b = np.unravel_index(int(two.argmin()), two.shape)
                    if two[p_a, p_b] < best_d - 1e-14:
                        trial = q1[i].copy()
                        trial[c4[p_a]] = physical7(int(new_b4[p_a]) & 63, trial[c4[p_a]])
                        trial[c4[p_b]] = physical7(int(new_b4[p_b]) & 63, trial[c4[p_b]])
                        rows_try = rows.copy()
                        rows_try[i] = decode_fast(trial[None], edges)[0]
                        er_t, vl_t, c_t = _eval_rows(rows_try)
                        if c_t < cost - 1e-13:
                            q1[i] = trial
                            rows, err, vals, cost = rows_try, er_t, vl_t, c_t
                            continue
                if best_col >= 0:
                    trial = q1[i].copy()
                    trial[best_col] = physical7(best_s & 63, trial[best_col])
                    rows_try = rows.copy()
                    rows_try[i] = best_u / np.linalg.norm(best_u)
                    er_t, vl_t, c_t = _eval_rows(rows_try)
                    if c_t < cost - 1e-13:
                        q1[i] = trial
                        rows, err, vals, cost = rows_try, er_t, vl_t, c_t

        # (B) VECTORIZED 64-shift coupled invariant-Delta lane search across all 76 rows (1 decode per lane!)
        x1 = q1 ^ off1
        # Screen best shift per (row, lane) in batch!
        for jj in inv_lanes:
            Q_all = np.repeat(q1[:, None, :], 64, axis=1)  # (76, 64, 75)
            Q_all[:, :, jj] = physical7(x1[:, None, jj] ^ c64[None, :, None], q1[:, None, jj])
            U_all = decode_fast(Q_all.reshape(N * 64, 75), edges).reshape(N, 64, N)
            d_all = U_all - rows[:, None, :]  # (76, 64, 76)
            # Evaluate exact 1-row Delta_cost for all 76 rows x 64 shifts simultaneously!
            # one_mat_i = vals[i] * (err - vals[i] * r_i r_i^T)
            # d @ one_mat_i = vals[i] * (d @ err - vals[i] * (d @ r_i) r_i^T)
            de = np.einsum("nki,ij->nkj", d_all, err)
            dr = np.einsum("nki,ni->nk", d_all, rows)
            # prod @ r_i = vals[i] * (de @ r_i - vals[i] * dr)
            pr = vals[:, None] * (np.einsum("nki,ni->nk", de, rows) - vals[:, None] * dr)
            # (prod * d).sum(-1) = vals[i] * ((de * d).sum(-1) - vals[i] * dr^2)
            pd = vals[:, None] * (np.einsum("nki,nki->nk", de, d_all) - vals[:, None] * (dr * dr))
            delta = 2.0 * (2.0 * pr + pd)
            best_sh = delta.argmin(axis=1)
            best_dl = delta[np.arange(N), best_sh]
            order_r = np.argsort(best_dl)
            for i in order_r:
                if best_dl[i] >= -1e-13:
                    break
                if best_sh[i] == 0:
                    continue
                trial = Q_all[i, best_sh[i]]
                rows_try = rows.copy()
                rows_try[i] = U_all[i, best_sh[i]]
                er_t, vl_t, c_t = _eval_rows(rows_try)
                if c_t < cost - 1e-13:
                    q1[i] = trial
                    x1[i] = q1[i] ^ off1[i]
                    rows, err, vals, cost = rows_try, er_t, vl_t, c_t

        # (C) Regular chain trellis projection moves on q1
        g1, amp1 = chart_gradient(q1, edges, vals[:, None] * (rows @ err))
        g1 /= STEP
        h1 = 0.5 * (amp1 * vals[:, None]) ** 2
        x1 = q1 ^ off1
        for ch in spec:
            if not isinstance(ch["mode"], int):
                continue
            lo, hi, m = ch["start"], ch["stop"], ch["mode"]
            s = slice(5 * lo, 5 * hi)
            T1 = np.array(ch["tags"][:N], dtype=np.uint16)
            if m >= 20 or hi - lo > 2:
                nx = project_regular(x1[:, s], g1[:, s], h1[:, s] * 1.005, ch, T1, -1.0, radius=8)
            else:
                P2 = np.array(ch["P"] * 2, dtype=np.uint16)
                nx = solve_trellis(x1[:, s], g1[:, s], h1[:, s] * 1.005, P2, 30 - m, goals=T1[:, 0], radius=3, floor=-1.0)[0]
            cand = nx ^ off1[:, s]
            diff_rows = np.flatnonzero(np.any(cand != q1[:, s], axis=1))
            for i in diff_rows:
                trial = q1[i].copy()
                trial[s] = cand[i]
                rows_try = rows.copy()
                rows_try[i] = decode_fast(trial[None], edges)[0]
                er_t, vl_t, c_t = _eval_rows(rows_try)
                if c_t < cost - 1e-13:
                    q1[i] = trial
                    rows, err, vals, cost = rows_try, er_t, vl_t, c_t

        # (D) One-body L12 bank refresh on full banks 0..3 (rows 0..63)
        omega_chains = [ch for ch in spec if ch["mode"] == "omega"]
        if omega_chains and rd % 2 == 0:
            _, _, cond98, coset93, _, codes, _ = _dlls()
            g1, amp1 = chart_gradient(q1, edges, vals[:, None] * (rows @ err))
            g1 /= STEP
            h1 = 0.5 * (amp1 * vals[:, None]) ** 2
            for ch in omega_chains:
                s = slice(5 * ch["start"], 5 * ch["stop"])
                qs = np.ascontiguousarray(q1[:64, s], dtype=np.uint8)
                gs = np.ascontiguousarray(g1[:64, s], dtype=np.float64)
                hs = np.ascontiguousarray(h1[:64, s] * 1.005, dtype=np.float64)
                f = np.empty((64, 5, 64), dtype=np.float32)
                root = np.empty(f.shape, dtype=np.uint8)
                cond98(64, ptr(qs), ptr(gs), ptr(hs), ptr(f), ptr(root))
                old = pack5(qs[:, :5] ^ qs[:, 5:])
                out = old.copy()
                for hb in range(4):
                    coset93(1, 28, ptr(f[16 * hb :]), ptr(codes), ptr(old[16 * hb :]), ptr(out[16 * hb :]))
                d = unpack5(out)
                rb = root[np.arange(64)[:, None], np.arange(5), d]
                y_phys = physical7(np.column_stack((rb, rb ^ d)), qs)
                for hb in range(4):
                    base_r = 16 * hb
                    for grp_rows in ([0, 1, 8, 9], [2, 3, 10, 11], [4, 5, 12, 13], [6], [7], [14], [15]):
                        r_idx = [base_r + l_i for l_i in grp_rows]
                        if np.array_equal(y_phys[r_idx], q1[r_idx, s]):
                            continue
                        trial_q1 = q1.copy()
                        trial_q1[r_idx, s] = y_phys[r_idx]
                        rows_try = rows.copy()
                        rows_try[r_idx] = decode_fast(trial_q1[r_idx], edges)
                        er_t, vl_t, c_t = _eval_rows(rows_try)
                        if c_t < cost - 1e-13:
                            q1 = trial_q1
                            rows, err, vals, cost = rows_try, er_t, vl_t, c_t

        if old_cost - cost < 1e-12:
            break

    q[:N] = q1
    verify_partition(q, spec)
    return math.sqrt(cost) * 1000.0


# ---------------------------------------------------------------------------
# Master Reviver Pipeline
# ---------------------------------------------------------------------------
def select_score(m: dict) -> tuple:
    e1 = m["error_1"] * 1000.0
    e2 = m["error_2"] * 1000.0
    if m["passes"]:
        return (0, m["lambda_eff"], max(e1, e2))
    return (1, max(0.0, e2 - 20.0) + 1.2 * max(0.0, e1 - 20.0), e2 + 0.3 * e1)


def revive_target(
    label: str,
    start_npz: Path,
    cfg_path: Path,
    out_dir: Path,
    raw: CompactRaw,
    max_cycles: int = 12,
    time_budget_s: float = 420.0,
    compress_lambda: bool = True,
):
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    sp_path = cfg_path.parent / "selected_partition.json"
    spec = copy.deepcopy(json.loads(sp_path.read_text(encoding="utf-8")) if sp_path.exists() else cfg["chains"])

    q, w, o, edges = load_table(start_npz)
    derive_and_verify_spec(q, spec)
    m0 = raw.exact_metrics(q, w, o, edges)
    print(
        f"\n[REVIVE {label}] START ({start_npz.name}) | e1={m0['error_1']*1000:.4f} e2={m0['error_2']*1000:.4f} "
        f"lam={m0['lambda_eff']:.5f} Egap={m0['E_gap']:.6f} pass={m0['passes']} rss={check_rss(label+'_start'):.1f}MB",
        flush=True,
    )

    best_q, best_w, best_o, best_spec, best_m = q.copy(), w.copy(), o.copy(), copy.deepcopy(spec), dict(m0)
    history = [dict(stage="start", elapsed=0.0, **m0)]

    def _update_best(tag: str, qq, ww, oo, sp):
        nonlocal best_q, best_w, best_o, best_spec, best_m
        mm = raw.exact_metrics(qq, ww, oo, edges)
        history.append(dict(stage=tag, elapsed=round(time.monotonic() - t0, 1), **mm))
        if select_score(mm) < select_score(best_m):
            best_q, best_w, best_o, best_spec, best_m = qq.copy(), ww.copy(), oo.copy(), copy.deepcopy(sp), dict(mm)
            store_npz(raw, best_q, best_w, best_o, edges, out_dir / "best.npz")
            savejson(out_dir / "best_partition.json", dict(chains=best_spec))
        print(
            f"  [{label} {tag:14s}] t={time.monotonic()-t0:5.1f}s | e1={mm['error_1']*1000:.4f} "
            f"e2={mm['error_2']*1000:.4f} lam={mm['lambda_eff']:.5f} Egap={mm['E_gap']:.6f} "
            f"PASS={mm['passes']} | best=({best_m['error_1']*1000:.4f},{best_m['error_2']*1000:.4f},{best_m['lambda_eff']:.4f}) "
            f"rss={check_rss(tag):.1f}MB",
            flush=True,
        )
        return mm

    super_one_body_sweep(raw, q, w, o, edges, spec, rounds=8)
    m_cur = _update_best("one0", q, w, o, spec)

    for cyc in range(max_cycles):
        if time.monotonic() - t0 > time_budget_s:
            print(f"  [{label}] Time budget {time_budget_s}s reached.", flush=True)
            break
        if best_m["passes"] and best_m["error_1"] < 0.01995 and best_m["error_2"] < 0.01995:
            break
        if best_m["passes"] and cyc >= 3:
            break

        e1 = m_cur["error_1"] * 1000.0
        if e1 > 20.5:
            alpha = 0.25
        elif e1 > 20.0:
            alpha = 0.14
        elif e1 > 19.7:
            alpha = 0.08
        elif e1 > 19.2:
            alpha = 0.04
        else:
            alpha = 0.015

        tc0 = time.monotonic()
        n_super = 0
        for s_it in range(3):
            na, _ = super_free_and_invariant_sweep(
                raw, q, w, o, edges, spec, alpha=alpha * (0.7 if s_it == 2 else 1.0),
                max_rows=240, cd_rounds=2, use_tilt=True, max_accept=70,
            )
            n_super += na
            if na < 5:
                break
        t_sup = time.monotonic() - tc0

        tc1 = time.monotonic()
        n_om1 = super_omega_refresh(raw, q, w, o, edges, spec, alpha=alpha, n_coset_options=1, use_tilt=True, max_blocks=35)
        n_om2 = 0
        if cyc % 2 == 0:
            n_om2 = super_omega_refresh(raw, q, w, o, edges, spec, alpha=alpha, n_coset_options=4, max_coset_banks=16, use_tilt=True, max_blocks=8)
        t_om = time.monotonic() - tc1

        tc2 = time.monotonic()
        n_reg = 0
        for r_it in range(2):
            nr = step_regular_trellis(raw, q, w, o, edges, spec, alpha=alpha, limit=200, use_tilt=True, max_accept=70)
            n_reg += nr
            if nr < 5:
                break
        n_retag = 0
        if cyc % 2 == 0:
            n_retag = super_regular_bank_retag(raw, q, w, o, edges, spec, alpha=alpha, max_banks=16, use_tilt=True)
        t_reg = time.monotonic() - tc2

        tc3 = time.monotonic()
        super_one_body_sweep(raw, q, w, o, edges, spec, rounds=5)
        y_chk = y_of(decode(q[N:], edges), w)
        val_chk = np.linalg.eigvalsh(raw.base - unpack(o.ravel() @ y_chk))
        egap_chk = raw.g0 + float(np.abs(val_chk).sum() - val_chk.sum()) + 0.5 * float(np.vdot(o, o))
        if egap_chk <= 3.914900:
            w, o = gap_retract(raw, y_chk, w, o, aim=AIM)
        del y_chk
        t_one = time.monotonic() - tc3

        print(
            f"    moves(c{cyc}): super={n_super}({t_sup:.1f}s) om={n_om1}+{n_om2}({t_om:.1f}s) "
            f"reg={n_reg} retag={n_retag}({t_reg:.1f}s) one({t_one:.1f}s) rss={check_rss('moves'):.1f}MB",
            flush=True,
        )
        m_disc = _update_best(f"c{cyc}_disc", q, w, o, spec)
        if m_disc["passes"]:
            m_cur = m_disc
            if best_m["error_1"] < 0.01995 and best_m["error_2"] < 0.01995:
                break

        eta_c = [5e-9, 1e-9, 2e-8, 1e-9, 5e-9, 1e-9][cyc % 6]
        cut_c = 0.01992 if m_disc["error_2"] > 0.02015 else 0.01988
        w2_ex = 12.0 if m_disc["error_2"] > 0.02010 else 4.0
        w, o, _ = continuation_opt(
            raw, q, w, o, edges,
            alpha=18.0 if m_disc["error_1"] > 0.01995 else 12.0,
            eta=eta_c, cut=cut_c, maxiter=260, e2_cut=0.01990, w2_extra=w2_ex,
        )
        super_one_body_sweep(raw, q, w, o, edges, spec, rounds=5)
        m_cur = _update_best(f"c{cyc}_cont", q, w, o, spec)
        gc.collect()

        if not best_m["passes"] and cyc in (2, 6) and m_cur["error_2"] > 0.02030:
            w = exact_refit(decode(q[N:], edges), w, raw.M, sweeps=4)
            super_free_and_invariant_sweep(raw, q, w, o, edges, spec, alpha=0.0, max_rows=360, cd_rounds=2)
            super_omega_refresh(raw, q, w, o, edges, spec, alpha=0.0, n_coset_options=1)
            super_one_body_sweep(raw, q, w, o, edges, spec, rounds=6)
            w, o = gap_retract(raw, y_of(decode(q[N:], edges), w), w, o)
            w, o, _ = continuation_opt(raw, q, w, o, edges, alpha=20.0, eta=1e-9, cut=0.01992, maxiter=300, e2_cut=0.01990, w2_extra=15.0)
            super_one_body_sweep(raw, q, w, o, edges, spec, rounds=6)
            m_cur = _update_best(f"c{cyc}_kick", q, w, o, spec)

        if select_score(m_cur)[1] > select_score(best_m)[1] + 0.35 and not best_m["passes"]:
            q, w, o, spec = best_q.copy(), best_w.copy(), best_o.copy(), copy.deepcopy(best_spec)
            m_cur = dict(best_m)

    if best_m["passes"] and compress_lambda:
        print(f"  [{label}] PASSED! Running Phase B lambda_eff compression...", flush=True)
        q, w, o, spec = best_q.copy(), best_w.copy(), best_o.copy(), copy.deepcopy(best_spec)
        for b_i, eta_b in enumerate((1.5e-7, 4.0e-7, 8.0e-7)):
            if time.monotonic() - t0 > time_budget_s + 180.0:
                break
            w_try, o_try, _ = continuation_opt(
                raw, q, w, o, edges, alpha=25.0, eta=eta_b, cut=0.01995, maxiter=260,
                e2_cut=0.01995, w2_extra=25.0, lam_weight_select=0.005,
            )
            q_try = q.copy()
            super_one_body_sweep(raw, q_try, w_try, o_try, edges, spec, rounds=4)
            m_try = _update_best(f"lam_c{b_i}", q_try, w_try, o_try, spec)
            if m_try["passes"]:
                q, w, o = q_try, w_try, o_try
        q, w, o, spec = best_q.copy(), best_w.copy(), best_o.copy(), copy.deepcopy(best_spec)
        w_sc, o_sc, _ = copy_scale_opt(raw, q, w, o, edges, goal=3.914904)
        _update_best("copies_scale", q, w_sc, o_sc, spec)

    verify_partition(best_q, best_spec)
    store_npz(raw, best_q, best_w, best_o, edges, out_dir / "best.npz")
    savejson(out_dir / "best_partition.json", dict(chains=best_spec))
    summary = dict(
        label=label,
        source=str(start_npz),
        before=m0,
        after=best_m,
        elapsed_s=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(check_rss(label + "_done"), 2),
        history=history,
    )
    savejson(out_dir / "revive_summary.json", summary)
    print(
        f"[REVIVE {label}] DONE in {summary['elapsed_s']}s | "
        f"BEFORE=({m0['error_1']*1000:.3f},{m0['error_2']*1000:.3f},lam={m0['lambda_eff']:.4f}) -> "
        f"AFTER=({best_m['error_1']*1000:.3f},{best_m['error_2']*1000:.3f},lam={best_m['lambda_eff']:.4f}) "
        f"PASS={best_m['passes']} rss={summary['peak_rss_mb']}MB",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cycles", type=int, default=12)
    ap.add_argument("--budget", type=float, default=420.0)
    args = ap.parse_args()

    raw = CompactRaw()
    revive_target(
        args.label,
        Path(args.npz),
        Path(args.cfg),
        Path(args.out),
        raw,
        max_cycles=args.cycles,
        time_budget_s=args.budget,
    )
