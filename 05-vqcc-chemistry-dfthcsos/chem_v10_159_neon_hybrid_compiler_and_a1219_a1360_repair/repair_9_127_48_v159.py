# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #159 Deliverable 3: Pure-CPU Discrete +-1/+-2 Coordinate Swap + Paired Swap +
Exact Rank-1 W-Compensated Sequential Descent + Exact PSD Block Refit + Coupled W/H2_I Refit
& `polish_one` Repair on `#146` `9/127/48` (`+0.251 mHa` Near-Miss!).

Strict rules:
  - 100% CPU-ONLY (ZERO torch/CUDA), Single-Threaded, <= 220 MB working set / <= 240 MB Peak RSS.
  - Preserves exact `car5` canonicalization (`b6 == b5` zero-carrier, convertible losslessly to `car5_quad`!).
  - Verifies every passing candidate (`e1 <= 20.0 mHa, e2 <= 20.0 mHa`) via UNMODIFIED raw FCIDUMP replay!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg as la
from scipy.optimize import linear_sum_assignment, minimize

import guard159 as g

g.setup_apache_paths()
from dfthcsos.scoreinfra import dfthc_math as dm, reference as ref

N = 76
I, J = np.tril_indices(N)
D = len(I)
SC = np.sqrt(1.0 + (I != J))
STEP = np.pi / 64.0
AIM = 3.914912


def pack_sym(h: np.ndarray) -> np.ndarray:
    return h[..., I, J] * SC


def unpack_sym(z: np.ndarray) -> np.ndarray:
    h = np.empty(z.shape[:-1] + (N, N), dtype=np.float64)
    h[..., I, J] = h[..., J, I] = z / SC
    return h


def proj_u(u: np.ndarray) -> np.ndarray:
    return (u[..., I] * u[..., J]) * SC


def unit_vec(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(1e-30, np.linalg.norm(x, axis=-1, keepdims=True))


def decode_q(q: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return unit_vec(dm.reconstruct_u_vectors(q.astype(np.float64) / 64.0, edges))


def frame_zero_carrier(q: np.ndarray, tree: np.ndarray) -> np.ndarray:
    """Exact `#101/#146` zero-carrier sign-gauge canonicalization preserving u_i u_i^T to 1e-13."""
    q = np.asarray(q, dtype=np.uint8)
    one_d = q.ndim == 1
    if one_d:
        q = q[None, :]
    s = np.zeros((len(q), N), dtype=np.uint8)
    out = np.empty_like(q)
    for k in range(N - 2, -1, -1):
        p, c = int(tree[k, 0]), int(tree[k, 1])
        sgn = (1 - 2 * (s[:, p] ^ s[:, c]).astype(np.int16))
        t = (q[:, k].astype(np.int16) * sgn) & 127
        toggle = ((t >> 6) ^ ((t >> 5) & 1)).astype(np.uint8)
        out[:, k] = (t ^ (toggle << 6)).astype(np.uint8)
        s[:, p] ^= toggle
    return out[0] if one_d else out


def splitmass(edges: np.ndarray) -> np.ndarray:
    m = np.eye(N)
    sub = np.empty((N - 1, N))
    for k in reversed(range(N - 1)):
        a, b = int(edges[k, 0]), int(edges[k, 1])
        m[a] += m[b]
        sub[k] = m[a]
    return sub


def matched_h1(h: np.ndarray, rows: np.ndarray):
    ev, v = np.linalg.eigh(h)
    i, j = linear_sum_assignment(-np.abs(rows @ v))
    vals = np.empty_like(ev)
    vals[i] = ev[j]
    err = (rows.T * vals) @ rows - h
    return err, ev, v, vals, j


def tensor_Y(u: np.ndarray, w: np.ndarray) -> np.ndarray:
    r, b, c = w.shape
    out = np.empty((r * c, D), dtype=np.float64)
    for hi in range(r):
        out[hi * c : (hi + 1) * c] = w[hi].T @ proj_u(u[hi])
    return out


def compute_E(Y: np.ndarray, M_mmap: np.ndarray) -> np.ndarray:
    E = np.empty((D, D), dtype=np.float64)
    for r0 in range(0, D, 256):
        sl = slice(r0, min(D, r0 + 256))
        E[sl] = Y[:, sl].T @ Y - M_mmap[sl]
    return E


def eval_packed(ctx: dict, M_mmap: np.ndarray, q: np.ndarray, edges: np.ndarray, w: np.ndarray, o: np.ndarray) -> dict:
    r, b, c = w.shape
    u2 = decode_q(q[N:], edges).reshape(r, b, N)
    u1 = decode_q(q[:N], edges)
    Y = tensor_Y(u2, w)
    E = compute_E(Y, M_mmap)
    e2 = float(np.linalg.norm(E))
    del E
    h = ctx["base"] - unpack_sym(o.ravel() @ Y)
    err1, ev, _, _, _ = matched_h1(h, u1)
    e1 = float(np.linalg.norm(err1))
    lam = float(np.abs(ev).sum() + dm.lambda_h2(w, o))
    gap = float(ctx["g0"] + np.abs(ev).sum() - ev.sum() + 0.5 * np.sum(o * o))
    ok = bool(0.0 < gap <= 2.0 * lam)
    lam_eff = math.sqrt(gap * (2.0 * lam - gap)) if ok else float("nan")
    passed = bool(ok and e1 <= 0.020 and e2 <= 0.020 and lam > 49.0 and gap > 3.914898)
    return dict(
        e1_mHa=e1 * 1000.0,
        e2_mHa=e2 * 1000.0,
        Lambda=lam,
        E_gap=gap,
        lambda_eff=lam_eff,
        chemistry_pass=passed,
    )


def exact_psd_refit_cpu(u: np.ndarray, w: np.ndarray, M_mmap: np.ndarray, sweeps: int = 4) -> np.ndarray:
    """Exact rank-<=C PSD block refit per group rho (100% pure CPU, low memory!)."""
    r, b, c = w.shape
    w = w.copy()
    u_flat = u.reshape(-1, N)
    K = ((u_flat @ u_flat.T) ** 2).reshape(r, b, r, b).transpose(0, 2, 1, 3).copy()
    proj_M = np.empty((r, b, b), dtype=np.float64)
    for hi in range(r):
        Ph = proj_u(u[hi])
        # Chunked Ph @ M_mmap @ Ph.T to avoid big temporaries
        PM = np.zeros((b, D), dtype=np.float64)
        for c0 in range(0, D, 256):
            sl = slice(c0, min(D, c0 + 256))
            PM[:, sl] = Ph @ M_mmap[:, sl]
        proj_M[hi] = PM @ Ph.T
        del Ph, PM

    for _ in range(sweeps):
        for hi in range(r):
            a, V = np.linalg.eigh(K[hi, hi])
            live = a > max(a) * 1e-11
            B = V[:, live] / np.sqrt(a[live])
            cross = K[hi] @ w  # (r, b, c)
            cross[hi] = 0.0
            X = cross.transpose(1, 0, 2).reshape(b, -1)
            L = B.T @ (proj_M[hi] - X @ X.T) @ B
            d_ev, Z = np.linalg.eigh(0.5 * (L + L.T))
            new = B @ (Z[:, -c:] * np.sqrt(d_ev[-c:].clip(0.0)))
            if new.shape[1] < c:
                new = np.pad(new, ((0, 0), (0, c - new.shape[1])))
            l_u, _, rt = np.linalg.svd(new.T @ K[hi, hi] @ w[hi])
            w[hi] = new @ (l_u @ rt)
    return w


def rotate_copy_space(w: np.ndarray, o: np.ndarray, iters: int = 120):
    c = w.shape[-1]
    eye = np.eye(c)
    x = np.concatenate([w, -(w.sum(1) + o)[:, None, :]], axis=1)

    def val(a):
        return 0.5 * np.sum(np.abs(a).sum(1) ** 2, axis=1)

    f = val(x)
    speed = np.full(len(w), 0.0005)
    rotation = np.broadcast_to(eye, (len(w), c, c)).copy()
    for k in range(iters):
        a = np.hypot(x, 1e-5 if k < iters // 2 else 1e-7)
        g_mat = x / a * a.sum(1, keepdims=True)
        s = x.transpose(0, 2, 1) @ g_mat
        tangent = 0.5 * (s - s.transpose(0, 2, 1)) * speed[:, None, None]
        step = np.linalg.solve(eye + tangent, eye - tangent)
        trial = x @ step
        got = val(trial)
        use = got < f - 1e-13
        x[use] = trial[use]
        rotation[use] = rotation[use] @ step[use]
        f[use] = got[use]
        speed = np.clip(np.where(use, 1.35 * speed, 0.5 * speed), 1e-14, 0.03)
        if speed.max() < 1e-13:
            break
    return w @ rotation, (o[:, None, :] @ rotation)[:, 0]


def gap_retract(ctx: dict, Y: np.ndarray, w: np.ndarray, o: np.ndarray):
    val = np.linalg.eigvalsh(ctx["base"] - unpack_sym(o.ravel() @ Y))
    rest = ctx["g0"] + np.abs(val).sum() - val.sum()
    if rest >= AIM:
        return w, o
    ratio = math.sqrt(0.5 * np.vdot(o, o) / (AIM - rest))
    e = unit_vec(o)
    dw = (w @ e[:, :, None]) * e[:, None, :]
    return w + (ratio - 1.0) * dw, o / ratio


def absorb_one(ctx: dict, Y: np.ndarray, w: np.ndarray, o: np.ndarray, rows: np.ndarray, cut: float = 0.0193):
    gg = Y @ Y.T
    z = o.ravel().copy()
    for _ in range(5):
        h = ctx["base"] - unpack_sym(z @ Y)
        err, ev, v, _, order = matched_h1(h, rows)
        e = float(np.linalg.norm(err))
        if e <= cut:
            break
        p = proj_u(rows)
        j = Y - (Y @ proj_u(v.T[order]).T) @ p
        normal = j @ j.T
        rhs = j @ pack_sym(err)
        basegap = ctx["g0"] + np.abs(ev).sum() - ev.sum() + 0.5 * (z @ z)
        best = (e, z)
        for mu in (5.0, 1.0, 0.25, 0.04, 0.01):
            step = la.solve(normal + mu * gg + 1e-6 * np.eye(len(z)), rhs, assume_a="pos")
            trial = z - step
            er, eig, _, _, _ = matched_h1(ctx["base"] - unpack_sym(trial @ Y), rows)
            gap = ctx["g0"] + np.abs(eig).sum() - eig.sum() + 0.5 * (trial @ trial)
            if float(np.linalg.norm(er)) < best[0] and gap - basegap < 0.004:
                best = (float(np.linalg.norm(er)), trial)
            if best[0] < cut:
                break
        if best[0] >= e - 1e-9:
            break
        z = best[1]
    return z.reshape(o.shape)


def polish_one_cpu(h: np.ndarray, q_one: np.ndarray, edges: np.ndarray, rounds: int = 14) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact `#146` pure-CPU monotonic 1-body +-1/+-2 single + pair polish preserving zero-carrier."""
    gen = np.random.default_rng(411)
    q = q_one.copy()
    rows = decode_q(q, edges)
    err, _, _, vals, _ = matched_h1(h, rows)
    cost = float(np.vdot(err, err))
    below = splitmass(edges)
    turn = np.repeat(np.array([-1, 1, -2, 2]), 75)
    col = np.arange(300) % 75
    cs = np.cos(turn[:, None] * STEP) - 1.0
    sn = np.sin(turn[:, None] * STEP)
    for _ in range(rounds):
        old = cost
        for j in gen.permutation(N):
            r_v = np.zeros(N)
            r_v[0] = 1.0
            jac = np.zeros((75, N))
            cc = np.cos(q[j].astype(np.float64) * STEP)
            ss = np.sin(q[j].astype(np.float64) * STEP)
            for k, (a, b) in enumerate(edges):
                jac[:k, b] = ss[k] * jac[:k, a]
                jac[:k, a] *= cc[k]
                jac[k, a], jac[k, b] = -ss[k] * r_v[a], cc[k] * r_v[a]
                r_v[a], r_v[b] = cc[k] * r_v[a], ss[k] * r_v[a]
            d_v = cs * below[col] * r_v + sn * jac[col]
            one = vals[j] * (err - vals[j] * np.outer(r_v, r_v))
            prod = d_v @ one
            delta = 2.0 * (2.0 * (prod @ r_v) + (prod * d_v).sum(1))
            two = delta[:, None] + delta + 4.0 * (prod @ d_v.T)
            two[col[:, None] == col] = np.inf
            pair = np.unravel_index(two.argmin(), two.shape)
            moves = [pair, (int(delta.argmin()),)] if two[pair] < delta.min() else [(int(delta.argmin()),)]
            for move in moves:
                trial = q[j].astype(np.int64)
                for idx in move:
                    trial[col[idx]] += turn[idx]
                trial = frame_zero_carrier((trial % 128).astype(np.uint8), edges)
                updated = rows.copy()
                updated[j] = decode_q(trial[None], edges)[0]
                er, _, _, val, _ = matched_h1(h, updated)
                f = float(np.vdot(er, er))
                if f < cost - 1e-12:
                    rows, err, vals, cost = updated, er, val, f
                    q[j] = trial
                    break
        if old - cost < 1e-11:
            break
    return q, rows, math.sqrt(cost)


def coupled_fit_cpu(
    ctx: dict,
    M_mmap: np.ndarray,
    q: np.ndarray,
    edges: np.ndarray,
    w0: np.ndarray,
    o0: np.ndarray,
    num: int = 350,
    alpha: float = 14.0,
    eta: float = 2e-7,
    cut: float = 0.01975,
):
    """Exact pure-CPU `#146` coupled (W, o) refit (<= 165 MB RSS!)."""
    r, b, c = w0.shape
    u2 = decode_q(q[N:], edges).reshape(-1, N)
    one = decode_q(q[:N], edges)
    p1 = proj_u(one)
    vs = proj_u(u2)  # (1143, 2926) = 26.8 MB
    Y = (w0.transpose(0, 2, 1) @ vs.reshape(r, b, D)).reshape(-1, D)
    E = compute_E(Y, M_mmap)
    e02 = float(np.vdot(E, E))
    k_gram = ((u2 @ u2.T) ** 2).reshape(r, b, r, b).transpose(0, 2, 1, 3).copy()
    # Chunked lin = (p @ E) @ p.T
    lin = np.empty((r, b, b), dtype=np.float64)
    for hi in range(r):
        ph = vs[hi * b : (hi + 1) * b]
        lin[hi] = (ph @ E) @ ph.T
    del E, Y
    gc.collect()
    g0_mat = w0 @ w0.transpose(0, 2, 1)

    ker = k_gram[np.arange(r), np.arange(r)]
    K_c = w0.transpose(0, 2, 1) @ ker @ w0
    ev_l, L_m = np.linalg.eigh(ker)
    sp_r, R_m = np.linalg.eigh(K_c + alpha * o0[:, :, None] * o0[:, None, :])
    scale = 1.0 / np.sqrt(np.maximum(0.0, ev_l[:, :, None]) * np.maximum(0.0, sp_r[:, None, :]) + 0.0004)
    g_o, V_o = np.linalg.eigh(K_c)
    O_m = V_o / np.sqrt(alpha * np.maximum(0.0, g_o[:, None, :]) + 0.003)

    def decode_x(x):
        dx = x[: w0.size].reshape(w0.shape)
        raww = w0 + L_m @ (dx * scale) @ R_m.transpose(0, 2, 1)
        o = o0 + (O_m @ x[w0.size :].reshape(r, c, 1))[:, :, 0]
        return raww, o

    def evaluate(x, output=False):
        raww, o = decode_x(x)
        v = (raww @ o[:, :, None])[:, :, 0]
        base = ctx["base"] - unpack_sym(v.ravel() @ vs)
        e, ev, U_h, _, perm = matched_h1(base, one)
        err1 = float(np.linalg.norm(e))
        adj = np.empty_like(ev)
        adj[perm] = p1 @ pack_sym(e)
        sign = np.sign(ev)
        rem = AIM - ctx["g0"] - float(np.abs(ev).sum()) + float(ev.sum())
        if rem < 10.0:
            return 1e20, np.zeros_like(x)
        sq = (o * o).sum(axis=1, keepdims=True)
        a_v = o / sq
        rho = math.sqrt(0.5 * float(sq.sum()) / rem)
        wh = raww + (rho - 1.0) * v[:, :, None] * a_v[:, None, :]
        oh = o / rho
        delta = wh @ wh.transpose(0, 2, 1) - g0_mat
        cov = (k_gram @ delta[None] @ k_gram.transpose(0, 1, 3, 2)).sum(1)
        e2sq = e02 + float(np.sum((2.0 * lin + cov) * delta))
        gw = (lin + cov) @ wh
        if output:
            return wh, oh, dict(
                e1_mHa=err1 * 1000.0,
                e2_mHa=math.sqrt(max(0.0, e2sq)) * 1000.0,
                rho=rho,
                lambda_eff=math.sqrt(AIM * (2.0 * (float(np.abs(ev).sum()) + dm.lambda_h2(wh, oh)) - AIM)),
            )
        eps = 8e-6
        absw = np.hypot(wh, eps)
        b_s = wh.sum(1) + oh
        ab = np.hypot(b_s, eps)
        m_s = absw.sum(1) + ab
        gh = 0.5 * eta * m_s * b_s / ab
        gw += 0.5 * eta * m_s[:, None, :] * (wh / absw) + gh[:, None, :]
        lam_smooth = float(np.abs(ev).sum()) + 0.25 * float(np.sum(m_s * m_s))
        excess = max(0.0, err1 - cut)
        price = 0.25 * e2sq + 0.5 * alpha * excess * excess + eta * (lam_smooth - 283.0)
        ga = (gw.transpose(0, 2, 1) @ v[:, :, None])[:, :, 0]
        drho = float(np.sum(ga * a_v) - np.sum(gh * o) / (rho * rho))
        w1 = alpha * excess / max(err1, 1e-14)
        eig = -w1 * adj - eta * sign - drho * rho / (2.0 * rem) * (sign - 1.0)
        dv = (vs @ pack_sym(w1 * e + (U_h * eig) @ U_h.T)).reshape(v.shape)
        dv += (rho - 1.0) * (gw @ a_v[:, :, None])[:, :, 0]
        go = gh / rho + drho * rho * o / float(sq.sum()) + (raww.transpose(0, 2, 1) @ dv[:, :, None])[:, :, 0]
        go += (rho - 1.0) * (ga - 2.0 * a_v * (o * ga).sum(1, keepdims=True)) / sq
        gw += dv[:, :, None] * o[:, None, :]
        gx = (L_m.transpose(0, 2, 1) @ gw @ R_m) * scale
        gz = O_m.transpose(0, 2, 1) @ go[:, :, None]
        return float(price * 1e6), np.concatenate((gx.ravel(), gz.ravel())) * 1e6

    sol = minimize(
        evaluate, np.zeros(w0.size + o0.size), jac=True, method="L-BFGS-B",
        options=dict(maxiter=num, maxls=24, maxcor=14, ftol=1e-14, gtol=1e-9),
    )
    w_f, o_f, info = evaluate(sol.x, output=True)
    wt, ot = rotate_copy_space(w_f, o_f, iters=100)
    info.update(iterations=int(sol.nit), evals=int(sol.nfev))
    return wt, ot, info


def chart_jacobian_row(q_row: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact (u, J) where J[k] = du / d(theta_k) for a single 75-angle row."""
    th = q_row.astype(np.float64) * STEP
    cc = np.cos(th)
    ss = np.sin(th)
    u = np.zeros(N, dtype=np.float64)
    u[0] = 1.0
    jac = np.zeros((N - 1, N), dtype=np.float64)
    for k in range(N - 1):
        a, b = int(edges[k, 0]), int(edges[k, 1])
        jac[:k, b] = ss[k] * jac[:k, a]
        jac[:k, a] *= cc[k]
        jac[k, a] = -ss[k] * u[a]
        jac[k, b] = cc[k] * u[a]
        u[a], u[b] = cc[k] * u[a], ss[k] * u[a]
    return u, jac


def discrete_sweep_cpu(
    M_mmap: np.ndarray,
    q2: np.ndarray,
    w: np.ndarray,
    edges: np.ndarray,
    *,
    compensate: bool = True,
    top_single: int = 8,
    top_pair: int = 8,
    max_accept_per_sweep: int = 240,
) -> tuple[np.ndarray, np.ndarray, float, int, float]:
    """ONE EXACT SEQUENTIAL DISCRETE +-1/+-2 + PAIRED COORDINATE DESCENT SWEEP ON CPU!

    Uses exact rank-1/Schur gradient + Hessian ranking across all 1,143 rows x 75 angles,
    exact finite rank-2 projector delta with optional exact Sherman-Morrison group W-compensation,
    and LIVE sequential acceptance updating `E`, `Y`, `P`, `W`, `invK` in-place (strictly monotonic!).
    """
    r, b, c = w.shape
    q2 = q2.copy()
    w = w.copy()
    u2 = decode_q(q2, edges).reshape(r, b, N)
    P = np.empty((r, b, D), dtype=np.float64)
    for hi in range(r):
        P[hi] = proj_u(u2[hi])
    Y = np.empty((r, c, D), dtype=np.float64)
    for hi in range(r):
        Y[hi] = w[hi].T @ P[hi]
    E = compute_E(Y.reshape(-1, D), M_mmap)
    cost0 = float(np.vdot(E, E))
    cost = cost0

    below = splitmass(edges)  # (75, 76)
    turn_s = np.repeat(np.array([-1, 1, -2, 2], dtype=np.int64), 75)
    col_s = np.tile(np.arange(75, dtype=np.int64), 4)
    cs_s = np.cos(turn_s[:, None] * STEP) - 1.0
    sn_s = np.sin(turn_s[:, None] * STEP)

    # Phase 1: Propose top candidate moves per row across all r=0..8 groups (exact Schur ranking!)
    proposals: list[tuple[float, int, int, np.ndarray]] = []  # (pred_delta, hi, bi, q_cand_row)
    invK_list = []

    for hi in range(r):
        U_h = u2[hi]
        P_h = P[hi]
        W_h = w[hi]
        Y_h = Y[hi]
        K_h = (U_h @ U_h.T) ** 2
        invK_h = np.linalg.inv(K_h)
        invK_list.append(invK_h)

        A_h = W_h @ Y_h            # (127, 2926)
        mu_h = np.sum(W_h * W_h, axis=1)  # (127,)
        h_h = np.sum(A_h * A_h, axis=1)   # (127,)
        EA_h = A_h @ E             # (127, 2926) — 0.06s!
        if compensate:
            gp_h = EA_h - ((EA_h @ P_h.T) @ invK_h) @ P_h
        else:
            gp_h = EA_h

        for bi in range(b):
            row_idx = hi * b + bi
            u_b, jac_b = chart_jacobian_row(q2[row_idx], edges)
            # Exact angular gradient gt = 4 * STEP * <gp_mat @ u_b, jac_b>
            gp_mat = unpack_sym(gp_h[bi])
            gu = 2.0 * (gp_mat @ u_b)
            gt = (jac_b @ gu) * (4.0 * STEP)

            # Local quadratic diagonal + pairwise Hessian (exact Schur when compensate=True!)
            if compensate:
                # cross[k, j] = 2 * (jac_b[k] @ U_h[j]) * (u_b @ U_h[j])
                ov = u_b @ U_h.T
                cross = (2.0 * (jac_b @ U_h.T)) * ov[None, :]  # (75, 127)
                sub = (cross @ invK_h) @ cross.T
            else:
                sub = 0.0
            H_mat = (2.0 * (jac_b @ jac_b.T) - sub) * (2.0 * mu_h[bi] * STEP * STEP)
            H_diag = np.diag(H_mat)

            # Score all 300 singles (+-1, +-2)
            v_sing = turn_s * gt[col_s] + (turn_s * turn_s) * H_diag[col_s]
            idx_sing = np.argpartition(v_sing, top_single)[:top_single]
            cands = []
            for idx in idx_sing:
                if v_sing[idx] < 1e-4:
                    qc = q2[row_idx].astype(np.int64).copy()
                    qc[col_s[idx]] = (qc[col_s[idx]] + turn_s[idx]) % 128
                    cands.append(qc.astype(np.uint8))

            # Score top +-1 pairs (distinct angles k1 < k2)
            if top_pair > 0:
                # Focus on top 22 most sensitive angles by |gt| / sqrt(max(H_diag, 1e-12))
                imp = np.argsort(-(np.abs(gt) / np.sqrt(np.maximum(H_diag, 1e-12))))[:22]
                v_m1 = -gt[imp] + H_diag[imp]
                v_p1 = gt[imp] + H_diag[imp]
                H_sub = H_mat[np.ix_(imp, imp)]
                pair_scores = []
                for s1, v1 in ((-1, v_m1), (1, v_p1)):
                    for s2, v2 in ((-1, v_m1), (1, v_p1)):
                        pm = v1[:, None] + v2[None, :] + (2.0 * s1 * s2) * H_sub
                        pm[np.triu_indices(len(imp), k=0)] = 1e9
                        flat = pm.ravel()
                        k_pick = min(2, len(flat))
                        best_p = np.argpartition(flat, k_pick)[:k_pick]
                        for bp in best_p:
                            sc_p = float(flat[bp])
                            if sc_p < 0.0:
                                i1, i2 = divmod(int(bp), len(imp))
                                pair_scores.append((sc_p, int(imp[i1]), s1, int(imp[i2]), s2))
                pair_scores.sort(key=lambda t: t[0])
                for _, k1, s1, k2, s2 in pair_scores[:top_pair]:
                    qc = q2[row_idx].astype(np.int64).copy()
                    qc[k1] = (qc[k1] + s1) % 128
                    qc[k2] = (qc[k2] + s2) % 128
                    cands.append(qc.astype(np.uint8))

            if not cands:
                continue

            # Exact fast finite projector evaluation (excluding d^T E d first, then exact on top 2!)
            Q_arr = np.stack(cands, axis=0)
            U_c = decode_q(Q_arr, edges)
            P_c = proj_u(U_c)
            d_c = P_c - P_h[bi]
            if compensate:
                v_c = (d_c @ P_h.T) @ invK_h
                den_c = 1.0 + v_c[:, bi]
                ok_m = den_c > 0.15
                if not np.any(ok_m):
                    continue
                d_c = (d_c[ok_m] - v_c[ok_m] @ P_h) / den_c[ok_m, None]
                Q_arr = Q_arr[ok_m]
            lin_c = d_c @ EA_h[bi]
            ab_c = d_c @ A_h[bi]
            dd_c = np.sum(d_c * d_c, axis=1)
            approx_df = (
                4.0 * lin_c
                + 2.0 * h_h[bi] * dd_c
                + 2.0 * (ab_c + mu_h[bi] * dd_c) ** 2
                - (mu_h[bi] * dd_c) ** 2
            )
            best_i = int(np.argmin(approx_df))
            if approx_df[best_i] < -1e-11:
                # Compute EXACT 2*mu*(d^T E d) for the winner to confirm true sign!
                dv = d_c[best_i]
                exact_df = float(approx_df[best_i] + 2.0 * mu_h[bi] * float(dv @ (E @ dv)))
                if exact_df < -1e-12:
                    proposals.append((exact_df, hi, bi, Q_arr[best_i]))

    # Phase 2: Sequential Greedy Acceptance with LIVE EXACT E, Y, P, W, invK Update!
    proposals.sort(key=lambda t: t[0])
    accepted = 0
    for _, hi, bi, q_cand in proposals[:max_accept_per_sweep]:
        row_idx = hi * b + bi
        q_canon = frame_zero_carrier(q_cand, edges)
        u_new = decode_q(q_canon[None], edges)[0]
        p_new = proj_u(u_new)
        d_raw = p_new - P[hi, bi]
        if compensate:
            v_vec = (d_raw @ P[hi].T) @ invK_list[hi]
            den = float(1.0 + v_vec[bi])
            if den <= 0.15:
                continue
            d_eff = (d_raw - v_vec @ P[hi]) / den
        else:
            d_eff = d_raw
            v_vec = None
            den = 1.0

        a_vec = w[hi, bi] @ Y[hi]
        mu_val = float(np.dot(w[hi, bi], w[hi, bi]))
        h_val = float(np.dot(a_vec, a_vec))
        Ed = E @ d_eff
        lin = float(np.dot(Ed, a_vec))
        dEd = float(np.dot(d_eff, Ed))
        ab = float(np.dot(a_vec, d_eff))
        dd = float(np.dot(d_eff, d_eff))
        exact_df = 4.0 * lin + 2.0 * mu_val * dEd + 2.0 * h_val * dd + 2.0 * (ab + mu_val * dd) ** 2 - (mu_val * dd) ** 2
        if exact_df < -1e-12:
            # LIVE EXACT UPDATE!
            q2[row_idx] = q_canon
            u2[hi, bi] = u_new
            P[hi, bi] = p_new
            w_b_old = w[hi, bi].copy()
            if compensate:
                w[hi] -= np.outer(v_vec / den, w_b_old)
                K_h = (u2[hi] @ u2[hi].T) ** 2
                invK_list[hi] = np.linalg.inv(K_h)
            Y[hi] += np.outer(w_b_old, d_eff)
            # In-place symmetric rank-2 update of E (zero large allocations!)
            E += np.outer(a_vec, d_eff)
            E += np.outer(d_eff, a_vec)
            E += mu_val * np.outer(d_eff, d_eff)
            cost += exact_df
            accepted += 1

    # Verify numerical drift of live E vs true cost
    true_cost = float(np.vdot(E, E))
    return q2, w, math.sqrt(max(0.0, true_cost)) * 1000.0, accepted, (cost0 - true_cost) * 1e6


def run_unmodified_raw_check(npz_path: Path) -> dict:
    """Run exact unmodified `dfthcsos.scoreinfra.dfthc_math.evaluate_dfthc_angle_words`
    on the packaged FCIDUMP in a clean <= 220 MB guarded child process!
    """
    code = "\n".join([
        "import json, math, sys, numpy as np",
        "import guard159 as g; g.setup_apache_paths()",
        "from dfthcsos.scoreinfra import dfthc_math as dm, reference as ref",
        "from dfthcsos.verify import native_inputs, passes_accuracy",
        "p = ref.check_fcidump(); assert g.sha256_file(p) == ref.FCIDUMP_SHA256",
        "raw = ref.load_reference(p)",
        "path = sys.argv[1]",
        "with np.load(path, allow_pickle=False) as z:",
        "    q = z['angle_words']; e = z['tree_edges']; brot = int(z['brot'])",
        "    params = {k: z[k] for k in z.files}",
        "params.update(ref.load_fixed_shifts())",
        "w, W, S, beta = native_inputs(params)",
        "u_dec = dm.reconstruct_u_vectors(q[76:].astype(float)/64.0, e).reshape(*w.shape[:2], 76)",
        "u_dec /= np.linalg.norm(u_dec, axis=-1, keepdims=True)",
        "u_diff = float(np.max(np.abs(u_dec - params['U'])))",
        "m = dm.evaluate_dfthc_angle_words(q, w, W, S, beta, raw, brot=brot, tree_edges=e, energy_upper=ref.UPPER_ENERGY)",
        "out = dict(status='VERIFIED_RAW_FCIDUMP', fcidump_sha256=g.sha256_file(p), file_sha256=g.sha256_file(path), "
        "max_U_diff=u_diff, chemistry_pass=bool(passes_accuracy(m)), "
        "e1_mHa=float(m['error_1']*1000), e2_mHa=float(m['error_2']*1000), "
        "metrics={k: (bool(v) if k=='gap_in_domain' else float(v)) for k,v in m.items()}, "
        "peak_rss_mb=round(g.peak_rss_bytes()/1e6, 3))",
        "print(json.dumps(out))",
    ])
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code, str(npz_path)],
        cwd=str(g.WORK_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"raw_check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return json.loads(proc.stdout.strip().splitlines()[-1])


def save_submission_npz(path: Path, ctx: dict, q: np.ndarray, edges: np.ndarray, w: np.ndarray, o: np.ndarray) -> Path:
    r, b, _ = w.shape
    u2 = decode_q(q[N:], edges).reshape(r, b, N)
    assert not np.any(((q >> 6) ^ (q >> 5)) & 1), "car5 zero-carrier violated!"
    tmp = path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        brot=np.int64(7),
        angle_words=q.astype(np.uint8),
        tree_edges=edges.astype("<i8"),
        U=u2,
        W=w,
        H2_I=o + w.sum(1),
        H1_I=ctx["H1_I"],
        Hsym_lower=ctx["Hsym_lower"],
    )
    tmp.replace(path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(g.INP_146_EXP / "9_127_48_base.npz"))
    ap.add_argument("--outer-rounds", type=int, default=14)
    ap.add_argument("--inner-sweeps", type=int, default=6)
    ap.add_argument("--target-e2", type=float, default=19.85, help="Continue polishing until coupled passes with margin")
    args = ap.parse_args()

    t0 = time.monotonic()
    out_dir = g.WORK_DIR / "repair_9_127_48"
    out_dir.mkdir(parents=True, exist_ok=True)
    m_path = out_dir / "M_packed.npy"
    ctx_path = out_dir / "context_159.npz"
    if not (m_path.exists() and ctx_path.exists()):
        subprocess.run([sys.executable, "-B", str(g.WORK_DIR / "prep_raw_159.py")], cwd=str(g.WORK_DIR), check=True)

    M_mmap = np.load(m_path, mmap_mode="r")
    ctx = dict(np.load(ctx_path, allow_pickle=False))

    inp = g.ensure_clean_path(args.input)
    with np.load(inp, allow_pickle=False) as z:
        q = z["angle_words"].astype(np.uint8).copy()
        edges = z["tree_edges"].astype(np.int64).copy()
        w = z["W"].astype(np.float64).copy()
        o = (z["H2_I"].astype(np.float64) - w.sum(1)).copy()

    # Canonicalize q to exact zero-carrier (idempotent on #146 exports!)
    q = frame_zero_carrier(q, edges)
    assert not np.any(((q >> 6) ^ (q >> 5)) & 1)

    init_eval = eval_packed(ctx, M_mmap, q, edges, w, o)
    print(
        f"[repair_9_127_48] START input={inp.name} e1={init_eval['e1_mHa']:.4f} mHa "
        f"e2={init_eval['e2_mHa']:.4f} mHa lam_eff={init_eval['lambda_eff']:.5f} "
        f"rss={g.peak_rss_bytes()/1e6:.1f}MB",
        flush=True,
    )

    history = [dict(stage="start", elapsed_s=0.0, **init_eval)]
    best_coupled = None  # (key, q, w, o, metrics)

    def _consider(stage: str, q_c: np.ndarray, w_c: np.ndarray, o_c: np.ndarray):
        nonlocal best_coupled
        m = eval_packed(ctx, M_mmap, q_c, edges, w_c, o_c)
        vmax = max(m["e1_mHa"], m["e2_mHa"])
        key = (
            not m["chemistry_pass"],
            max(0.0, vmax - 20.0),
            m["e2_mHa"] + 0.15 * max(0.0, m["e1_mHa"] - 19.6) + 0.35 * max(0.0, m["lambda_eff"] - 46.96),
        )
        history.append(dict(stage=stage, elapsed_s=round(time.monotonic() - t0, 2), **m))
        print(
            f"  [{stage:18s}] e1={m['e1_mHa']:.4f} e2={m['e2_mHa']:.4f} lam={m['lambda_eff']:.5f} "
            f"gap={m['E_gap']:.6f} PASS={m['chemistry_pass']} t={time.monotonic()-t0:.1f}s rss={g.peak_rss_bytes()/1e6:.1f}MB",
            flush=True,
        )
        if best_coupled is None or key < best_coupled[0]:
            best_coupled = (key, q_c.copy(), w_c.copy(), o_c.copy(), m)
            save_submission_npz(out_dir / "best_so_far_9_127_48.npz", ctx, q_c, edges, w_c, o_c)
        return m

    _consider("init", q, w, o)

    # First check what pure exact PSD refit gives on the initial 2-body angles!
    u2 = decode_q(q[N:], edges).reshape(*w.shape[:2], N)
    w_work = exact_psd_refit_cpu(u2, w, M_mmap, sweeps=6)
    e2_refit0 = eval_packed(ctx, M_mmap, q, edges, w_work, o)["e2_mHa"]
    print(f"  [exact_psd_refit 0 ] pure e2 = {e2_refit0:.4f} mHa (was {init_eval['e2_mHa']:.4f} mHa)", flush=True)

    q2_work = q[N:].copy()
    best_e2_pure = e2_refit0

    for rd in range(1, args.outer_rounds + 1):
        round_moves = 0
        for sw in range(args.inner_sweeps):
            comp = (sw % 2 == 0)  # Alternate exact W-compensated and fixed-W sweeps!
            q2_work, w_work, e2_now, n_acc, gain_mha2 = discrete_sweep_cpu(
                M_mmap, q2_work, w_work, edges,
                compensate=comp,
                top_single=10,
                top_pair=10,
                max_accept_per_sweep=260,
            )
            round_moves += n_acc
            print(
                f"    rd={rd:2d} sw={sw} comp={int(comp)} acc={n_acc:3d} gain={gain_mha2:6.3f} mHa^2 "
                f"-> pure e2={e2_now:.4f} mHa t={time.monotonic()-t0:.1f}s rss={g.peak_rss_bytes()/1e6:.1f}MB",
                flush=True,
            )
            if n_acc == 0 and sw >= 1:
                break
        # Exact PSD block refit after discrete moves
        u2 = decode_q(q2_work, edges).reshape(*w.shape[:2], N)
        w_work = exact_psd_refit_cpu(u2, w_work, M_mmap, sweeps=5)
        e2_after = eval_packed(ctx, M_mmap, np.vstack([q[:N], q2_work]), edges, w_work, o)["e2_mHa"]
        print(f"  [rd={rd:2d} post-PSD ] moves={round_moves} pure e2={e2_after:.4f} mHa", flush=True)
        history.append(dict(
            stage=f"discrete_rd{rd}",
            moves=round_moves,
            pure_e2_mHa=e2_after,
            elapsed_s=round(time.monotonic() - t0, 2),
        ))
        best_e2_pure = min(best_e2_pure, e2_after)

        # Periodically (and whenever pure e2 drops below 19.995 mHa!) run full coupled W/H2_I refit + polish_one!
        should_couple = (e2_after <= 19.995) or (rd in (3, 6, 10, args.outer_rounds)) or (round_moves == 0)
        if should_couple:
            q_try = np.vstack([q[:N], q2_work])
            u2_t = decode_q(q2_work, edges).reshape(*w.shape[:2], N)
            w_t, o_t = w_work.copy(), o.copy()
            # Run polish_one + absorb_one + gap_retract + coupled_fit ladder
            for ci, (alpha, eta, cut, nit) in enumerate((
                (16.0, 2.0e-7, 0.01980, 320),
                (20.0, 5.0e-7, 0.01985, 360),
                (24.0, 1.0e-7, 0.01990, 360),
            )):
                Y_t = tensor_Y(u2_t, w_t)
                H_t = ctx["base"] - unpack_sym(o_t.ravel() @ Y_t)
                q1_new, rows_new, err1_new = polish_one_cpu(H_t, q_try[:N], edges, rounds=14)
                q_try[:N] = frame_zero_carrier(q1_new, edges)
                if err1_new > 0.0193:
                    o_t = absorb_one(ctx, Y_t, w_t, o_t, rows_new, cut=0.0193)
                w_t, o_t = gap_retract(ctx, Y_t, w_t, o_t)
                w_t, o_t, _ = coupled_fit_cpu(ctx, M_mmap, q_try, edges, w_t, o_t, num=nit, alpha=alpha, eta=eta, cut=cut)
                # Final polish_one after coupled_fit
                Y_t2 = tensor_Y(u2_t, w_t)
                H_t2 = ctx["base"] - unpack_sym(o_t.ravel() @ Y_t2)
                q1_p, _, _ = polish_one_cpu(H_t2, q_try[:N], edges, rounds=12)
                q_try[:N] = frame_zero_carrier(q1_p, edges)
                m_c = _consider(f"rd{rd}_coupled_{ci}", q_try, w_t, o_t)
                # Update o baseline for next rounds
                o = o_t.copy()
                q[:N] = q_try[:N].copy()
                if m_c["chemistry_pass"] and m_c["e2_mHa"] <= args.target_e2 and m_c["e1_mHa"] <= 19.85:
                    break
            if best_coupled[4]["chemistry_pass"] and best_coupled[4]["e2_mHa"] <= args.target_e2:
                print(f"[repair_9_127_48] TARGET REACHED! Passing with margin at rd={rd}!", flush=True)
                break
        if round_moves == 0 and e2_after <= 19.995:
            break
        if round_moves == 0 and rd >= 6:
            break

    # Finalize best candidate & run UNMODIFIED RAW FCIDUMP REPLAY!
    _, q_best, w_best, o_best, m_best = best_coupled
    best_npz = out_dir / "repaired_9_127_48_base.npz"
    save_submission_npz(best_npz, ctx, q_best, edges, w_best, o_best)
    # Also save top-level deliverable copy if passing!
    top_npz = g.WORK_DIR / "repaired_9_127_48_base.npz"
    if m_best["chemistry_pass"]:
        save_submission_npz(top_npz, ctx, q_best, edges, w_best, o_best)

    gc.collect()
    raw_ver = run_unmodified_raw_check(top_npz if m_best["chemistry_pass"] else best_npz)
    print(
        f"[repair_9_127_48] UNMODIFIED RAW FCIDUMP REPLAY: pass={raw_ver['chemistry_pass']} "
        f"e1={raw_ver['e1_mHa']:.6f} mHa e2={raw_ver['e2_mHa']:.6f} mHa "
        f"lam_eff={raw_ver['metrics']['lambda_eff']:.6f} E_gap={raw_ver['metrics']['E_gap']:.6f} "
        f"max_U_diff={raw_ver['max_U_diff']:.2e} raw_rss={raw_ver['peak_rss_mb']}MB",
        flush=True,
    )

    out_json = dict(
        status="VERIFIED" if raw_ver["chemistry_pass"] else "VERIFIED_IMPROVED_NO_PASS",
        input=str(inp),
        input_sha256=g.sha256_file(inp),
        initial_metrics=init_eval,
        best_packed_metrics=m_best,
        raw_fcidump_replay=raw_ver,
        repaired_npz=str(top_npz if m_best["chemistry_pass"] else best_npz),
        car5_zero_carrier_verified=bool(not np.any(((q_best >> 6) ^ (q_best >> 5)) & 1)),
        delta_e2_mHa=round(raw_ver["e2_mHa"] - init_eval["e2_mHa"], 6),
        delta_e1_mHa=round(raw_ver["e1_mHa"] - init_eval["e1_mHa"], 6),
        history=history,
        elapsed_s=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(g.peak_rss_bytes() / 1e6, 2),
    )
    g.safe_dump_json(g.WORK_DIR / "repair_9_127_48_v159.json", out_json)
    print(f"[repair_9_127_48] Saved repair_9_127_48_v159.json! elapsed={out_json['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
