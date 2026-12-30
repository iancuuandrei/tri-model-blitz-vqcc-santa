# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #162 Fast Surgical Pure-CPU `car5`-Preserving Repair Engine.

Targets:
  1. `inputs/15_95_27_base_car5.npz` -> `outputs/15_95_27_repaired_car5.npz`
  2. `inputs/12_111_33_base_car5.npz` -> `outputs/12_111_33_repaired_car5.npz`

Strict invariants:
  - 100% CPU-ONLY, single-threaded, `<= 220 MB` WS (`GetProcessWorkingSetSizeEx` verified),
    `<= 240 MB` peak RSS.
  - Preserves EXACT 8 NPZ keys (`U`, `W`, `H2_I`, `H1_I`, `Hsym_lower`, `tree_edges`,
    `angle_words`, `brot=7`), EXACT `car5` parity `(q >> 6) ^ ((q >> 5) & 1)` bit-for-bit
    on ALL rows `0..A-1` (0 changes to `car5`!), and `U` matching `decode(angle_words[76:])`
    to `< 1e-13`.
  - Reads `#159` packed FeMoCo76o113e cache (`M_packed.npy`, `context_159.npz`) strictly
    read-only after SHA-256 verification against `raw_cache_meta.json` and official FCIDUMP.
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

import guard162 as g

g.setup_verifier_path()
from dfthcsos.scoreinfra import dfthc_math as dm, reference as ref

N = 76
I, J = np.tril_indices(N)
D = len(I)
SC = np.sqrt(1.0 + (I != J))
STEP = np.pi / 64.0


def car5_bits(q: np.ndarray) -> np.ndarray:
    return ((q >> 6) ^ ((q >> 5) & 1)) & 1


def signed_interior(q: np.ndarray, c0: np.ndarray) -> np.ndarray:
    """Signed offset s in [-32..31] within each cell's fixed car5 half-circle."""
    qi = q.astype(np.int64)
    return np.where(c0 == 0, ((qi + 32) & 127) - 32, qi - 64)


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
    for r0 in range(0, D, 128):
        sl = slice(r0, min(D, r0 + 128))
        E[sl] = Y[:, sl].T @ Y - M_mmap[sl]
    return E


def eval_pure_e2(u2: np.ndarray, w: np.ndarray, M_mmap: np.ndarray) -> float:
    Y = tensor_Y(u2, w)
    e2sq = 0.0
    for r0 in range(0, D, 128):
        sl = slice(r0, min(D, r0 + 128))
        blk = Y[:, sl].T @ Y - M_mmap[sl]
        e2sq += float(np.vdot(blk, blk))
    return math.sqrt(max(0.0, e2sq)) * 1000.0


def eval_packed(ctx: dict, M_mmap: np.ndarray, q: np.ndarray, edges: np.ndarray, w: np.ndarray, o: np.ndarray) -> dict:
    r, b, _ = w.shape
    u2 = decode_q(q[N:], edges).reshape(r, b, N)
    u1 = decode_q(q[:N], edges)
    Y = tensor_Y(u2, w)
    e2sq = 0.0
    for r0 in range(0, D, 128):
        sl = slice(r0, min(D, r0 + 128))
        blk = Y[:, sl].T @ Y - M_mmap[sl]
        e2sq += float(np.vdot(blk, blk))
    e2 = math.sqrt(max(0.0, e2sq))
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
        gap_in_domain=ok,
        chemistry_pass=passed,
    )


def load_verified_cache():
    meta_path = g.PACKED_CACHE_DIR / "raw_cache_meta.json"
    m_path = g.PACKED_CACHE_DIR / "M_packed.npy"
    ctx_path = g.PACKED_CACHE_DIR / "context_159.npz"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    p_fci = ref.check_fcidump()
    assert g.sha256_file(p_fci) == ref.FCIDUMP_SHA256 == meta["fcidump_sha256"]
    assert g.sha256_file(m_path) == meta["M_packed_sha256"]
    assert g.sha256_file(ctx_path) == meta["context_sha256"]
    M_mmap = np.load(m_path, mmap_mode="r")
    ctx = dict(np.load(ctx_path, allow_pickle=False))
    return M_mmap, ctx, meta


def exact_psd_refit_cpu(u: np.ndarray, w: np.ndarray, M_mmap: np.ndarray, sweeps: int = 5) -> np.ndarray:
    """Exact rank-<=C PSD block refit per group (100% pure CPU, low memory)."""
    r, b, c = w.shape
    w = w.copy()
    u_flat = u.reshape(-1, N)
    K = ((u_flat @ u_flat.T) ** 2).reshape(r, b, r, b).transpose(0, 2, 1, 3).copy()
    proj_M = np.empty((r, b, b), dtype=np.float64)
    for hi in range(r):
        Ph = proj_u(u[hi])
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
            cross = K[hi] @ w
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


def _invroot_batch(M: np.ndarray, eps: float) -> np.ndarray:
    ev, U = np.linalg.eigh(M)
    return (U * (np.maximum(ev, eps) ** -0.5)[:, None, :]) @ U.transpose(0, 2, 1)


def fit_w_global_cpu(u: np.ndarray, w: np.ndarray, M_mmap: np.ndarray, maxiter: int = 100) -> np.ndarray:
    """Fast global simultaneous preconditioned L-BFGS-B over ALL groups W (adapted from #158/refit.py)."""
    r, b, c = w.shape
    u_flat = u.reshape(-1, N)
    n_tot = r * b
    K = (u_flat @ u_flat.T) ** 2  # (n_tot, n_tot) ~16 MB
    Z = np.empty((n_tot, D), dtype=np.float64)  # ~33 MB
    for a0 in range(0, n_tot, 64):
        Z[a0 : a0 + 64] = proj_u(u_flat[a0 : a0 + 64])
    T = np.empty((n_tot, n_tot), dtype=np.float64)  # ~16 MB
    for a0 in range(0, n_tot, 96):
        sl = slice(a0, min(n_tot, a0 + 96))
        ZM = np.empty((sl.stop - sl.start, D), dtype=np.float64)
        for c0 in range(0, D, 256):
            csl = slice(c0, min(D, c0 + 256))
            ZM[:, csl] = Z[sl] @ M_mmap[:, csl]
        T[sl] = ZM @ Z.T
        del ZM
    del Z
    gc.collect()

    Kb = K.reshape(r, b, -1)
    Tb = T.reshape(r, b, -1)
    group = K.reshape(r, b, r, b)[np.arange(r), :, np.arange(r), :]
    left = _invroot_batch(group, 2e-5)
    right = _invroot_batch(w.transpose(0, 2, 1) @ group @ w, 2e-6)

    def change(z: np.ndarray) -> np.ndarray:
        return left @ z.reshape(r, b, c) @ right

    def loss(z: np.ndarray):
        x = w + change(z)
        xt = x.transpose(0, 2, 1)
        A = (xt @ Kb).reshape(r * c, -1)
        B = (A.reshape(-1, r, b).transpose(1, 0, 2) @ x).transpose(1, 0, 2).reshape(r * c, r * c)
        v = xt @ Tb
        yy = v.reshape(r, c, r, b)[np.arange(r), :, np.arange(r), :]
        val = float(np.sum(B * B) - 2.0 * np.sum(xt * yy))
        grad = 4.0 * ((B @ A).reshape(r, c, r, b)[np.arange(r), :, np.arange(r), :] - yy).transpose(0, 2, 1)
        return val, change(grad).ravel()

    z0 = np.zeros(w.size, dtype=np.float64)
    ref0 = loss(z0)[0]

    def fun(z: np.ndarray):
        val, grad = loss(z)
        return (val - ref0) * 1000.0, grad * 1000.0

    res = minimize(
        fun, z0, method="L-BFGS-B", jac=True,
        options=dict(maxiter=maxiter, ftol=1e-14, gtol=1e-9, maxcor=10),
    )
    return w + change(res.x)


def rotate_copy_space(w: np.ndarray, o: np.ndarray, iters: int = 200):
    """Exact orthogonal copy-space rotation minimizing lambda_h2 at ZERO cost to (e1, e2, E_gap)."""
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


def gap_retract(ctx: dict, Y: np.ndarray, w: np.ndarray, o: np.ndarray, aim: float = 3.914908):
    val = np.linalg.eigvalsh(ctx["base"] - unpack_sym(o.ravel() @ Y))
    rest = ctx["g0"] + np.abs(val).sum() - val.sum()
    if rest >= aim:
        return w, o
    ratio = math.sqrt(0.5 * np.vdot(o, o) / (aim - rest))
    e = unit_vec(o)
    dw = (w @ e[:, :, None]) * e[:, None, :]
    return w + (ratio - 1.0) * dw, o / ratio


def absorb_one(ctx: dict, Y: np.ndarray, w: np.ndarray, o: np.ndarray, rows: np.ndarray, cut: float = 0.0191):
    gg = Y @ Y.T
    z = o.ravel().copy()
    for _ in range(6):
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


def polish_one_car5_cpu(
    h: np.ndarray,
    q_one: np.ndarray,
    car5_one: np.ndarray,
    edges: np.ndarray,
    rounds: int = 16,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact pure-CPU monotonic 1-body +-1/+-2 single + pair polish preserving EXACT car5 parity!"""
    gen = np.random.default_rng(411)
    q = q_one.copy()
    assert np.array_equal(car5_bits(q), car5_one)
    rows = decode_q(q, edges)
    err, _, _, vals, _ = matched_h1(h, rows)
    cost = float(np.vdot(err, err))
    below = splitmass(edges)
    turn = np.repeat(np.array([-1, 1, -2, 2], dtype=np.int64), 75)
    col = np.tile(np.arange(75, dtype=np.int64), 4)
    cs = np.cos(turn[:, None] * STEP) - 1.0
    sn = np.sin(turn[:, None] * STEP)

    for _ in range(rounds):
        old = cost
        for j in gen.permutation(N):
            s_row = signed_interior(q[j], car5_one[j])
            s_after = s_row[col] + turn
            legal = (s_after >= -32) & (s_after <= 31)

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
            delta = np.where(legal, delta, np.inf)
            two = delta[:, None] + delta[None, :] + 4.0 * (prod @ d_v.T)
            two[col[:, None] == col] = np.inf
            best_sing = int(np.argmin(delta))
            pair = np.unravel_index(int(np.argmin(two)), two.shape)
            moves = [pair, (best_sing,)] if two[pair] < delta[best_sing] else [(best_sing,)]
            for move in moves:
                if not all(bool(legal[idx]) for idx in move):
                    continue
                trial = q[j].astype(np.int64).copy()
                for idx in move:
                    trial[col[idx]] = (trial[col[idx]] + turn[idx]) & 127
                trial_u8 = trial.astype(np.uint8)
                if not np.array_equal(car5_bits(trial_u8), car5_one[j]):
                    continue
                updated = rows.copy()
                updated[j] = decode_q(trial_u8[None], edges)[0]
                er, _, _, val, _ = matched_h1(h, updated)
                f = float(np.vdot(er, er))
                if f < cost - 1e-12:
                    rows, err, vals, cost = updated, er, val, f
                    q[j] = trial_u8
                    break
        if old - cost < 1e-11:
            break
    assert np.array_equal(car5_bits(q), car5_one)
    return q, rows, math.sqrt(cost)


def coupled_fit_cpu(
    ctx: dict,
    M_mmap: np.ndarray,
    q: np.ndarray,
    edges: np.ndarray,
    w0: np.ndarray,
    o0: np.ndarray,
    *,
    num: int = 340,
    alpha: float = 18.0,
    eta: float = 1.5e-7,
    cut: float = 0.01945,
    aim: float = 3.914908,
):
    """Exact pure-CPU coupled (W, o) refit with configurable E_gap target `aim` and lambda weight `eta`."""
    r, b, c = w0.shape
    u2 = decode_q(q[N:], edges).reshape(-1, N)
    one = decode_q(q[:N], edges)
    p1 = proj_u(one)
    vs = proj_u(u2)
    Y = (w0.transpose(0, 2, 1) @ vs.reshape(r, b, D)).reshape(-1, D)
    E = compute_E(Y, M_mmap)
    e02 = float(np.vdot(E, E))
    k_gram = ((u2 @ u2.T) ** 2).reshape(r, b, r, b).transpose(0, 2, 1, 3).copy()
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
        rem = aim - ctx["g0"] - float(np.abs(ev).sum()) + float(ev.sum())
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
            lam_tot = float(np.abs(ev).sum()) + dm.lambda_h2(wh, oh)
            return wh, oh, dict(
                e1_mHa=err1 * 1000.0,
                e2_mHa=math.sqrt(max(0.0, e2sq)) * 1000.0,
                rho=rho,
                E_gap=aim,
                Lambda=lam_tot,
                lambda_eff=math.sqrt(aim * (2.0 * lam_tot - aim)),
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
    wt, ot = rotate_copy_space(w_f, o_f, iters=200)
    info.update(iterations=int(sol.nit), evals=int(sol.nfev))
    return wt, ot, info


def chart_jacobian_row(q_row: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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


def _safe_inv(K_h: np.ndarray) -> np.ndarray:
    try:
        return la.inv(K_h, check_finite=False)
    except la.LinAlgError:
        return la.pinv(K_h, rcond=1e-11)


def discrete_sweep_car5_cpu(
    M_mmap: np.ndarray,
    q2: np.ndarray,
    car5_q2: np.ndarray,
    w: np.ndarray,
    edges: np.ndarray,
    *,
    compensate: bool = True,
    top_single: int = 12,
    top_pair: int = 12,
    max_accept_per_sweep: int = 600,
) -> tuple[np.ndarray, np.ndarray, float, int, float]:
    """ONE EXACT SEQUENTIAL car5-PRESERVING DISCRETE +-1/+-2/+-3 & PAIRED COORDINATE DESCENT SWEEP!

    Strictly enforces `-32 <= s_new <= 31` inside each cell's fixed `car5` bit (0 changes to `car5`!),
    uses exact Schur-complement gradient+Hessian ranking, exact finite rank-2 projector delta with
    optional exact Sherman-Morrison group W-compensation, and LIVE monotonic sequential updates.
    """
    r, b, c = w.shape
    q2 = q2.copy()
    w = w.copy()
    assert np.array_equal(car5_bits(q2), car5_q2)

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

    turn_s = np.repeat(np.array([-1, 1, -2, 2, -3, 3], dtype=np.int64), 75)
    col_s = np.tile(np.arange(75, dtype=np.int64), 6)

    proposals: list[tuple[float, int, int, np.ndarray]] = []
    invK_list = []

    for hi in range(r):
        U_h = u2[hi]
        P_h = P[hi]
        W_h = w[hi]
        Y_h = Y[hi]
        K_h = (U_h @ U_h.T) ** 2
        invK_h = _safe_inv(K_h)
        invK_list.append(invK_h)

        A_h = W_h @ Y_h
        mu_h = np.sum(W_h * W_h, axis=1)
        h_h = np.sum(A_h * A_h, axis=1)
        EA_h = A_h @ E
        if compensate:
            gp_h = EA_h - ((EA_h @ P_h.T) @ invK_h) @ P_h
        else:
            gp_h = EA_h

        for bi in range(b):
            row_idx = hi * b + bi
            q_row = q2[row_idx]
            c_row = car5_q2[row_idx]
            s_row = signed_interior(q_row, c_row)

            u_b, jac_b = chart_jacobian_row(q_row, edges)
            gp_mat = unpack_sym(gp_h[bi])
            gu = 2.0 * (gp_mat @ u_b)
            gt = (jac_b @ gu) * (4.0 * STEP)

            if compensate:
                ov = u_b @ U_h.T
                cross = (2.0 * (jac_b @ U_h.T)) * ov[None, :]
                sub = (cross @ invK_h) @ cross.T
            else:
                sub = 0.0
            H_mat = (2.0 * (jac_b @ jac_b.T) - sub) * (2.0 * mu_h[bi] * STEP * STEP)
            H_diag = np.diag(H_mat)

            # Legal singles inside [-32..31] for fixed car5 bit
            s_after_s = s_row[col_s] + turn_s
            legal_s = (s_after_s >= -32) & (s_after_s <= 31)
            v_sing = np.where(legal_s, turn_s * gt[col_s] + (turn_s * turn_s) * H_diag[col_s], 1e12)
            idx_sing = np.argpartition(v_sing, top_single)[:top_single]
            cands = []
            for idx in idx_sing:
                if v_sing[idx] < 1e-4:
                    qc = q_row.astype(np.int64).copy()
                    qc[col_s[idx]] = (qc[col_s[idx]] + turn_s[idx]) & 127
                    cands.append(qc.astype(np.uint8))

            # Legal +-1 pairs inside [-32..31] for fixed car5 bit
            if top_pair > 0:
                imp = np.argsort(-(np.abs(gt) / np.sqrt(np.maximum(H_diag, 1e-12))))[:26]
                s_imp = s_row[imp]
                v_m1 = np.where(s_imp - 1 >= -32, -gt[imp] + H_diag[imp], 1e12)
                v_p1 = np.where(s_imp + 1 <= 31, gt[imp] + H_diag[imp], 1e12)
                H_sub = H_mat[np.ix_(imp, imp)]
                pair_scores = []
                for s1, v1 in ((-1, v_m1), (1, v_p1)):
                    for s2, v2 in ((-1, v_m1), (1, v_p1)):
                        pm = v1[:, None] + v2[None, :] + (2.0 * s1 * s2) * H_sub
                        pm[np.triu_indices(len(imp), k=0)] = 1e12
                        flat = pm.ravel()
                        k_pick = min(3, len(flat))
                        best_p = np.argpartition(flat, k_pick)[:k_pick]
                        for bp in best_p:
                            sc_p = float(flat[bp])
                            if sc_p < 0.0:
                                i1, i2 = divmod(int(bp), len(imp))
                                pair_scores.append((sc_p, int(imp[i1]), s1, int(imp[i2]), s2))
                pair_scores.sort(key=lambda t: t[0])
                for _, k1, s1, k2, s2 in pair_scores[:top_pair]:
                    qc = q_row.astype(np.int64).copy()
                    qc[k1] = (qc[k1] + s1) & 127
                    qc[k2] = (qc[k2] + s2) & 127
                    cands.append(qc.astype(np.uint8))

            if not cands:
                continue

            Q_arr = np.stack(cands, axis=0)
            # Hard car5 guard
            ok_c5 = np.all(car5_bits(Q_arr) == c_row[None, :], axis=1)
            if not np.any(ok_c5):
                continue
            Q_arr = Q_arr[ok_c5]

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
            order_c = np.argsort(approx_df)[:2]
            best_ex = 0.0
            best_q = None
            for ci in order_c:
                if approx_df[ci] >= -1e-11:
                    break
                dv = d_c[ci]
                ex_df = float(approx_df[ci] + 2.0 * mu_h[bi] * float(dv @ (E @ dv)))
                if ex_df < best_ex:
                    best_ex = ex_df
                    best_q = Q_arr[ci]
            if best_q is not None and best_ex < -1e-12:
                proposals.append((best_ex, hi, bi, best_q))

    # Phase 2: Sequential Greedy Acceptance with LIVE EXACT E, Y, P, W, invK Update!
    proposals.sort(key=lambda t: t[0])
    accepted = 0
    for _, hi, bi, q_cand in proposals[:max_accept_per_sweep]:
        row_idx = hi * b + bi
        if not np.array_equal(car5_bits(q_cand), car5_q2[row_idx]):
            continue
        u_new = decode_q(q_cand[None], edges)[0]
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
        exact_df = (
            4.0 * lin
            + 2.0 * mu_val * dEd
            + 2.0 * h_val * dd
            + 2.0 * (ab + mu_val * dd) ** 2
            - (mu_val * dd) ** 2
        )
        if exact_df < -1e-12:
            q2[row_idx] = q_cand
            u2[hi, bi] = u_new
            P[hi, bi] = p_new
            w_b_old = w[hi, bi].copy()
            if compensate:
                w[hi] -= np.outer(v_vec / den, w_b_old)
                K_h = (u2[hi] @ u2[hi].T) ** 2
                invK_list[hi] = _safe_inv(K_h)
            Y[hi] += np.outer(w_b_old, d_eff)
            E += np.outer(a_vec, d_eff)
            E += np.outer(d_eff, a_vec)
            E += mu_val * np.outer(d_eff, d_eff)
            cost += exact_df
            accepted += 1

    true_cost = float(np.vdot(E, E))
    del E, P, Y
    gc.collect()
    assert np.array_equal(car5_bits(q2), car5_q2)
    return q2, w, math.sqrt(max(0.0, true_cost)) * 1000.0, accepted, (cost0 - true_cost) * 1e6


def save_car5_npz(
    path: Path,
    ctx: dict,
    q: np.ndarray,
    car5_ref: np.ndarray,
    edges: np.ndarray,
    w: np.ndarray,
    o: np.ndarray,
) -> Path:
    r, b, _ = w.shape
    q_u8 = q.astype(np.uint8)
    assert np.array_equal(car5_bits(q_u8), car5_ref), "car5 parity mismatch on save!"
    u2 = decode_q(q_u8[N:], edges).reshape(r, b, N)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        U=u2,
        W=w.astype(np.float64),
        H2_I=(o + w.sum(1)).astype(np.float64),
        H1_I=ctx["H1_I"],
        Hsym_lower=ctx["Hsym_lower"],
        tree_edges=edges.astype("<i8"),
        angle_words=q_u8,
        brot=np.int64(7),
    )
    tmp.replace(path)
    return path


def run_raw_verify(npz_path: Path, ref_path: Path) -> dict:
    proc = subprocess.run(
        [sys.executable, "-B", str(g.WORK_DIR / "raw_check_162.py"), str(npz_path), "--ref", str(ref_path)],
        cwd=str(g.WORK_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"raw_check_162 failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return json.loads(proc.stdout.strip().splitlines()[-1])


def repair_target(
    tag: str,
    inp_path: Path,
    out_path: Path,
    *,
    outer_rounds: int = 4,
    sweeps_per_round: int = 3,
    target_e1: float = 19.50,
    target_lam: float = 47.05,
    aim_gap: float = 3.914908,
    eta_grid: tuple[float, ...] = (0.0, 1.0e-7, 2.2e-7, 3.8e-7),
    max_seconds: float = 360.0,
) -> dict:
    t0 = time.monotonic()
    M_mmap, ctx, cache_meta = load_verified_cache()
    inp_path = g.ensure_clean_path(inp_path)
    with np.load(inp_path, allow_pickle=False) as z:
        q0 = z["angle_words"].astype(np.uint8).copy()
        edges = z["tree_edges"].astype(np.int64).copy()
        w0 = z["W"].astype(np.float64).copy()
        o0 = (z["H2_I"].astype(np.float64) - w0.sum(1)).copy()

    car5_ref = car5_bits(q0).copy()
    car5_q1 = car5_ref[:N]
    car5_q2 = car5_ref[N:]

    init_eval = eval_packed(ctx, M_mmap, q0, edges, w0, o0)
    print(
        f"\n[{tag}] START {inp_path.name} shape={w0.shape}: "
        f"e1={init_eval['e1_mHa']:.6f} e2={init_eval['e2_mHa']:.6f} "
        f"lam={init_eval['lambda_eff']:.5f} gap={init_eval['E_gap']:.6f} "
        f"PASS={init_eval['chemistry_pass']} rss={g.peak_rss_bytes()/1e6:.1f}MB",
        flush=True,
    )
    history = [dict(stage="start", elapsed_s=0.0, **init_eval)]

    # Step 1: Pure W-only refit floor (exact PSD + global L-BFGS on W, NO E_gap over-retraction!)
    q2_work = q0[N:].copy()
    u2_work = decode_q(q2_work, edges).reshape(*w0.shape[:2], N)
    w_work = exact_psd_refit_cpu(u2_work, w0, M_mmap, sweeps=5)
    e2_psd0 = eval_pure_e2(u2_work, w_work, M_mmap)
    w_work = fit_w_global_cpu(u2_work, w_work, M_mmap, maxiter=100)
    e2_w0 = eval_pure_e2(u2_work, w_work, M_mmap)
    print(
        f"[{tag}] W-only refit floor: init={init_eval['e2_mHa']:.6f} -> psd={e2_psd0:.6f} -> global_W={e2_w0:.6f} mHa "
        f"(delta={e2_w0 - init_eval['e2_mHa']:+.6f} mHa) t={time.monotonic()-t0:.1f}s rss={g.peak_rss_bytes()/1e6:.1f}MB",
        flush=True,
    )
    history.append(dict(stage="w_refit_0", pure_e2_psd_mHa=e2_psd0, pure_e2_global_mHa=e2_w0, elapsed_s=round(time.monotonic() - t0, 2)))

    # Step 2: Fast alternating car5-preserving discrete +-1/+-2/+-3 & paired sweeps + global W refit!
    total_acc = 0
    for rd in range(1, outer_rounds + 1):
        if time.monotonic() - t0 > max_seconds * 0.65:
            print(f"[{tag}] Reached discrete time budget at rd={rd}; moving to coupled polish.", flush=True)
            break
        rd_acc = 0
        for sw in range(sweeps_per_round):
            comp = (sw % 2 == 0)
            q2_work, w_work, e2_sw, n_acc, gain = discrete_sweep_car5_cpu(
                M_mmap, q2_work, car5_q2, w_work, edges,
                compensate=comp, top_single=12, top_pair=12, max_accept_per_sweep=600,
            )
            rd_acc += n_acc
            total_acc += n_acc
            print(
                f"  [{tag} rd={rd} sw={sw} comp={int(comp)}] acc={n_acc:3d} gain={gain:7.3f} mHa^2 "
                f"-> pure_e2={e2_sw:.6f} mHa t={time.monotonic()-t0:.1f}s rss={g.peak_rss_bytes()/1e6:.1f}MB",
                flush=True,
            )
            history.append(dict(
                stage=f"disc_rd{rd}_sw{sw}",
                compensate=comp,
                accepted=n_acc,
                gain_mHa2=round(gain, 4),
                pure_e2_mHa=round(e2_sw, 6),
                elapsed_s=round(time.monotonic() - t0, 2),
            ))
            if n_acc == 0 and sw >= 1:
                break

        u2_work = decode_q(q2_work, edges).reshape(*w0.shape[:2], N)
        w_work = exact_psd_refit_cpu(u2_work, w_work, M_mmap, sweeps=3)
        w_work = fit_w_global_cpu(u2_work, w_work, M_mmap, maxiter=90)
        e2_rd = eval_pure_e2(u2_work, w_work, M_mmap)
        print(
            f"  [{tag} rd={rd} post-W-refit] rd_acc={rd_acc} total_acc={total_acc} "
            f"pure_e2={e2_rd:.6f} mHa t={time.monotonic()-t0:.1f}s rss={g.peak_rss_bytes()/1e6:.1f}MB",
            flush=True,
        )
        history.append(dict(
            stage=f"post_w_refit_rd{rd}",
            rd_acc=rd_acc,
            pure_e2_mHa=round(e2_rd, 6),
            elapsed_s=round(time.monotonic() - t0, 2),
        ))
        if rd_acc <= 3:
            break

    # Step 3: H1 polish + absorb_one + Pareto coupled_fit_cpu ladder (preserving EXACT car5!)
    q_base = np.vstack([q0[:N].copy(), q2_work])
    u2_f = decode_q(q2_work, edges).reshape(*w0.shape[:2], N)
    Y_f = tensor_Y(u2_f, w_work)

    # 3a) Pure no-retract candidate (absolute lowest e2 floor, higher E_gap/lam)
    o_nr = absorb_one(ctx, Y_f, w_work, o0.copy(), decode_q(q_base[:N], edges), cut=min(0.0191, target_e1 / 1000.0 - 0.0002))
    H_nr = ctx["base"] - unpack_sym(o_nr.ravel() @ Y_f)
    q1_nr, _, _ = polish_one_car5_cpu(H_nr, q_base[:N], car5_q1, edges, rounds=16)
    w_nr, o_nr = rotate_copy_space(w_work, o_nr, iters=200)
    q_nr = np.vstack([q1_nr, q2_work])
    m_nr = eval_packed(ctx, M_mmap, q_nr, edges, w_nr, o_nr)
    print(
        f"  [{tag} noret      ] e1={m_nr['e1_mHa']:.5f} e2={m_nr['e2_mHa']:.5f} "
        f"lam={m_nr['lambda_eff']:.5f} gap={m_nr['E_gap']:.6f} PASS={m_nr['chemistry_pass']} t={time.monotonic()-t0:.1f}s",
        flush=True,
    )
    candidates: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, dict]] = [
        ("noret", q_nr, w_nr, o_nr, m_nr)
    ]

    # 3b) Coupled W/H2_I refit Pareto ladder with E_gap = aim_gap (>= 3.914904) and varying eta
    w_seed, o_seed = gap_retract(ctx, Y_f, w_nr.copy(), o_nr.copy(), aim=aim_gap)
    q1_seed = q1_nr.copy()
    cut_val = (target_e1 - 0.06) / 1000.0

    for ci, eta_val in enumerate(eta_grid):
        q_try = np.vstack([q1_seed.copy(), q2_work])
        w_t, o_t, _ = coupled_fit_cpu(
            ctx, M_mmap, q_try, edges, w_seed, o_seed,
            num=320, alpha=20.0, eta=eta_val, cut=cut_val, aim=aim_gap,
        )
        Y_t = tensor_Y(u2_f, w_t)
        H_t = ctx["base"] - unpack_sym(o_t.ravel() @ Y_t)
        q1_p, _, _ = polish_one_car5_cpu(H_t, q_try[:N], car5_q1, edges, rounds=14)
        q_try[:N] = q1_p
        w_t, o_t = rotate_copy_space(w_t, o_t, iters=200)
        mc = eval_packed(ctx, M_mmap, q_try, edges, w_t, o_t)
        cname = f"coupled_eta{ci}_{eta_val:.1e}"
        print(
            f"  [{tag} {cname:18s}] e1={mc['e1_mHa']:.5f} e2={mc['e2_mHa']:.5f} "
            f"lam={mc['lambda_eff']:.5f} gap={mc['E_gap']:.6f} PASS={mc['chemistry_pass']} "
            f"t={time.monotonic()-t0:.1f}s rss={g.peak_rss_bytes()/1e6:.1f}MB",
            flush=True,
        )
        candidates.append((cname, q_try.copy(), w_t.copy(), o_t.copy(), mc))
        # Warm-start next eta from current solution for fast convergence!
        w_seed, o_seed, q1_seed = w_t.copy(), o_t.copy(), q1_p.copy()

    # Select best candidate:
    # 1. Must PASS chemistry with E_gap >= 3.914904
    # 2. Prefer meeting both e1 <= target_e1 AND lambda_eff <= target_lam; among those, minimize e2!
    # 3. Fallback: minimize soft penalty combining e2 + excess over target_e1 + excess over target_lam
    def _rank_key(item):
        _, _, _, _, m = item
        ok = bool(m["chemistry_pass"] and m["E_gap"] >= 3.914904)
        ex_e1 = max(0.0, m["e1_mHa"] - target_e1)
        ex_lam = max(0.0, m["lambda_eff"] - target_lam)
        meets_all = ok and (ex_e1 == 0.0) and (ex_lam == 0.0)
        return (
            not ok,
            not meets_all,
            m["e2_mHa"] + 2.0 * ex_e1 + 1.2 * ex_lam,
        )

    best_name, q_best, w_best, o_best, m_best = min(candidates, key=_rank_key)
    save_car5_npz(out_path, ctx, q_best, car5_ref, edges, w_best, o_best)
    # Also save all Pareto candidates? Save raw verification of best output!
    gc.collect()
    raw_ver = run_raw_verify(out_path, inp_path)
    print(
        f"[{tag}] FINAL SELECTED ({best_name}) UNMODIFIED RAW FCIDUMP REPLAY:\n"
        f"  PASS={raw_ver['chemistry_pass']} e1={raw_ver['e1_mHa']:.6f} mHa e2={raw_ver['e2_mHa']:.6f} mHa "
        f"lam_eff={raw_ver['lambda_eff']:.6f} E_gap={raw_ver['E_gap']:.6f} Lambda={raw_ver['Lambda']:.6f}\n"
        f"  car5_diff={raw_ver['contract']['car5_diff_total']} max_U_diff={raw_ver['contract']['max_U_diff']:.2e} "
        f"changed_h1={raw_ver['contract']['angle_words_changed_h1']} changed_h2={raw_ver['contract']['angle_words_changed_h2']} "
        f"raw_rss={raw_ver['peak_rss_mb']}MB",
        flush=True,
    )

    summary = dict(
        tag=tag,
        input_path=str(inp_path),
        input_sha256=g.sha256_file(inp_path),
        output_path=str(out_path),
        output_sha256=raw_ver["file_sha256"],
        selected_candidate=best_name,
        initial_packed_metrics=init_eval,
        selected_packed_metrics=m_best,
        raw_fcidump_replay=raw_ver,
        pareto_candidates=[dict(name=nm, **mm) for nm, _, _, _, mm in candidates],
        history=history,
        total_discrete_accepts=total_acc,
        elapsed_s=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(g.peak_rss_bytes() / 1e6, 3),
        ws_limit=g.ws_limit_info(),
    )
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["15_95_27", "12_111_33", "both"], default="both")
    ap.add_argument("--outer-rounds", type=int, default=4)
    ap.add_argument("--sweeps-per-round", type=int, default=3)
    ap.add_argument("--max-seconds", type=float, default=360.0)
    args = ap.parse_args()

    out_all = {}
    if args.target in ("15_95_27", "both"):
        res1 = repair_target(
            "15_95_27",
            g.INPUTS_DIR / "15_95_27_base_car5.npz",
            g.OUTPUTS_DIR / "15_95_27_repaired_car5.npz",
            outer_rounds=args.outer_rounds,
            sweeps_per_round=args.sweeps_per_round,
            target_e1=19.55,
            target_lam=47.05,
            aim_gap=3.914908,
            eta_grid=(0.0, 1.0e-7, 2.2e-7, 3.8e-7),
            max_seconds=args.max_seconds,
        )
        g.safe_dump_json(g.LOGS_DIR / "repair_15_95_27.json", res1)
        out_all["15_95_27"] = res1
        gc.collect()

    if args.target in ("12_111_33", "both"):
        res2 = repair_target(
            "12_111_33",
            g.INPUTS_DIR / "12_111_33_base_car5.npz",
            g.OUTPUTS_DIR / "12_111_33_repaired_car5.npz",
            outer_rounds=args.outer_rounds,
            sweeps_per_round=args.sweeps_per_round,
            target_e1=19.48,
            target_lam=47.05,
            aim_gap=3.914908,
            eta_grid=(0.0, 1.0e-7, 2.2e-7, 3.8e-7),
            max_seconds=args.max_seconds,
        )
        g.safe_dump_json(g.LOGS_DIR / "repair_12_111_33.json", res2)
        out_all["12_111_33"] = res2
        gc.collect()

    g.safe_dump_json(g.LOGS_DIR / "repair_run_latest.json", out_all)


if __name__ == "__main__":
    main()
