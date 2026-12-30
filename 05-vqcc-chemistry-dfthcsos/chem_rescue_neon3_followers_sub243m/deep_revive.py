# SPDX-License-Identifier: Apache-2.0
"""Neon Rescue #3 Deep Two-Stage Reviver (v2: Complete Rematch + Axis/Active-Offset + Prefix Bisection).

Stage 1: Deep Pure-2B Superpower Push (use_tilt=True, alpha=0.0) on relaxed.npz.
Stage 2: Complete Fresh One-Body Rebuild (q[76:] 100% FROZEN!) with exact regular+omega rematch
         via tags144.dll & quad96.dll + Superpower 4 one-body polish + absorb_one + active_offsets
         + axis96 target/adjust!
Stage 3: Precision Interleaved Coupled Polish (prefix bisection + dynamic per-microstep alpha).
Stage 4: Lambda Compression (eta ramp + rotate + Copies copy-scale).

100% Clean-Room Apache-2.0, CPU-only, single-threaded BLAS/OpenMP, <= 450 MB peak RSS.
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
from functools import lru_cache
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "-1")
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import scipy.linalg as la
from scipy.optimize import linear_sum_assignment, minimize

from core_neon3 import (
    AIM,
    D_TRI,
    G16,
    GP16,
    HERE,
    I_TRI,
    J_TRI,
    N,
    SC,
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
    dm,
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
    unit,
    unpack,
    unpack5,
    verify_partition,
    y_of,
)
from rescue_solver import (
    _row_jacobians,
    get_free_cols,
    ptr,
    select_score,
    step_regular_trellis,
    super_free_and_invariant_sweep,
    super_omega_refresh,
    super_one_body_sweep,
    super_regular_bank_retag,
)


@lru_cache(None)
def _rematch_dlls():
    tags = ct.CDLL(str(SRC144 / "tags144.dll"))
    for func, ints in [(tags.assign_chains, 5), (tags.tag_costs, 6)]:
        func.restype = None
        func.argtypes = [ct.c_int] * ints + [ct.c_void_p] * (9 - ints)

    quad = ct.CDLL(str(SRC144 / "quad96.dll")).quad93
    quad.restype = ct.c_double
    quad.argtypes = [ct.c_int] * 5 + [ct.c_void_p] * 4

    local = ct.CDLL(str(SRC144 / "local92.dll"))
    local.make_cost.restype = None
    local.make_cost.argtypes = [ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p]
    return tags, quad, local


# ---------------------------------------------------------------------------
# Memory-lean exact_refit using raw.target
# ---------------------------------------------------------------------------
def exact_refit_target(raw: CompactRaw, u: np.ndarray, w: np.ndarray, sweeps: int = 6, use_tilt: bool = True) -> np.ndarray:
    r, b, c = w.shape
    w = w.copy()
    us = u.reshape(r, b, N)
    K = (u @ u.T) ** 2
    K = K.reshape(r, b, r, b).transpose(0, 2, 1, 3)
    P = (us[:, :, I_TRI] * us[:, :, J_TRI] * SC).copy(order="C")
    P_flat = P.reshape(-1, D_TRI)
    PM_flat = P_flat @ raw.M
    if use_tilt and raw.tilt > 0.0:
        pd = P_flat @ raw.d
        PM_flat += np.outer(pd * (raw.tilt / raw.d_norm2), raw.d)
    pm = PM_flat.reshape(P.shape) @ P.transpose(0, 2, 1)
    del P, P_flat, PM_flat
    gc.collect()
    for _ in range(sweeps):
        for h in range(r):
            a, V = np.linalg.eigh(K[h, h])
            live = a > max(a) * 1e-11
            B = V[:, live] / np.sqrt(a[live])
            cross = K[h] @ w
            cross[h] = 0.0
            X = cross.transpose(1, 0, 2).reshape(b, -1)
            L = B.T @ (pm[h] - X @ X.T) @ B
            d, Z = np.linalg.eigh(0.5 * (L + L.T))
            new = B @ (Z[:, -c:] * np.sqrt(d[-c:].clip(0.0)))
            if new.shape[1] < c:
                new = np.pad(new, ((0, 0), (0, c - new.shape[1])))
            l_s, _, rt = np.linalg.svd(new.T @ K[h, h] @ w[h])
            w[h] = new @ (l_s @ rt)
    return w


# ---------------------------------------------------------------------------
# Clean-room One-Body Fresh Rebuild (complete regular + omega rematch!)
# ---------------------------------------------------------------------------
def _angles(u: np.ndarray, edges: np.ndarray) -> np.ndarray:
    v = u.copy()
    th = np.empty((len(v), N - 1), dtype=np.float64)
    for k in range(N - 2, -1, -1):
        a, b = int(edges[k, 0]), int(edges[k, 1])
        th[:, k] = np.arctan2(v[:, b], v[:, a])
        v[:, a] = np.hypot(v[:, b], v[:, a])
    return th


def _words(th: np.ndarray) -> np.ndarray:
    return (np.rint(th / STEP).astype(np.int64) % 128).astype(np.uint8)


def _colors16(n: int) -> np.ndarray:
    high = np.array([sum(((g >> h) & 1) << i for i, g in enumerate(G16)) for h in range((n + 15) // 16)])
    return high[np.arange(n) >> 4]


def _shift_color(c) -> np.ndarray:
    return (((np.array(c).reshape(-1, 1) >> (np.arange(75) % 5)) & 1) * 64).astype(np.uint8)


def _frame_sign_gauge(q: np.ndarray, edges: np.ndarray, offset: np.ndarray):
    s = np.zeros((len(q), N), dtype=np.uint8)
    d = np.empty(q.shape, dtype=np.int8)
    out = np.empty(q.shape, dtype=np.uint8)
    f = np.broadcast_to(offset, q.shape)
    for k in range(74, -1, -1):
        p, c = int(edges[k, 0]), int(edges[k, 1])
        d[:, k] = 1 - 2 * (s[:, p] ^ s[:, c]).astype(np.int8)
        t = (q[:, k].astype(np.int16) * d[:, k]) & 127
        toggle = ((t >> 6) ^ ((t >> 5) & 1) ^ (f[:, k] >> 6)).astype(np.uint8)
        out[:, k] = (t ^ (toggle << 6)).astype(np.uint8)
        s[:, p] ^= toggle
    return out, d


def _density_offsets(raw: CompactRaw, y: np.ndarray, w: np.ndarray, steps: int = 1800) -> np.ndarray:
    x = raw.d.copy()
    last, k, a = x, 0, pack(raw.base)
    for it in range(steps):
        d, v = np.linalg.eigh(unpack(x - (a + (y @ x) @ y) / 7.5))
        z = pack((v * d.clip(0.0, 2.0)) @ v.T)
        diff = z - last
        if float((x - z) @ diff) > 0.0:
            k = 0
        x, last, k = z + (k / (k + 3.0)) * diff, z, k + 1
        if it > 15 and np.linalg.norm(diff) < 1e-9:
            break
    return -(y @ last).reshape(w.shape[0], -1)


def _soften_o(raw: CompactRaw, y: np.ndarray, o0: np.ndarray, kappa: float) -> np.ndarray:
    def fg(z):
        h = raw.base - unpack(z @ y)
        val, v = np.linalg.eigh(h)
        mag = np.hypot(val, 1e-4)
        g = (v * (val / mag - 1.0 + 2.0 * kappa * val)) @ v.T
        f = float(mag.sum() - val.sum() + 0.5 * (z @ z) + kappa * (val @ val))
        return f, z - y @ pack(g)

    res = minimize(fg, o0.ravel(), jac=True, method="L-BFGS-B", options=dict(maxiter=1200, ftol=1e-15, gtol=1e-8, maxcor=24))
    return res.x.reshape(o0.shape)


def _one_grid(h: np.ndarray, edges: np.ndarray, share: float = 0.060, inner: int = 55) -> np.ndarray:
    ev, v = np.linalg.eigh(h)
    th = _angles(v.T, edges)
    mask = np.zeros_like(th, dtype=bool)
    occ = np.zeros(N, dtype=int)
    lev = []
    for a, b in edges:
        lev.append(int(occ[a]))
        occ[b] = occ[a] = occ[a] + 1
    levels = [(k, edges[k, 0], edges[k, 1]) for k in (np.flatnonzero(np.asarray(lev) == d) for d in range(max(lev) + 1))]

    def forward(x):
        c, s = np.cos(x), np.sin(x)
        u = np.zeros((N, N))
        u[:, 0] = 1.0
        amp = np.empty_like(th)
        for k, a, b in levels:
            z = u[:, a]
            amp[:, k] = z
            u[:, a], u[:, b] = z * c[:, k], z * s[:, k]
        return u, amp, c, s

    def objective(z):
        x = th + scale * z.reshape(th.shape)
        u, amp, c, s = forward(x)
        i_a, j_a = linear_sum_assignment(-np.abs(u @ v))
        vals = np.empty_like(ev)
        vals[i_a] = ev[j_a]
        err = (u.T * vals) @ u - h
        grad = 2.0 * vals[:, None] * (u @ err)
        g = np.empty_like(th)
        for k, a, b in reversed(levels):
            l, r = grad[:, a], grad[:, b]
            g[:, k] = amp[:, k] * (c[:, k] * r - s[:, k] * l)
            grad[:, a] = c[:, k] * l + s[:, k] * r
        return 0.5 * float(np.vdot(err, err)), (g * scale).ravel()

    while not mask.all():
        u, amp, _, _ = forward(th)
        _, _, _, vals, _ = matched(h, u)
        stiff = np.abs(vals[:, None] * amp)
        count = min(int((~mask).sum()), max(14, int((~mask).sum() * share)))
        stiff[mask] = -1.0
        ids = np.argpartition(-stiff.ravel(), count - 1)[:count]
        mask.ravel()[ids] = True
        th[mask] = np.rint(th[mask] / STEP) * STEP
        if not mask.all():
            scale = np.where(mask, 0.0, 1.0 / np.maximum(1e-4, stiff))
            res = minimize(objective, np.zeros(th.size), jac=True, method="L-BFGS-B", options=dict(maxiter=inner, ftol=1e-14, gtol=1e-8, maxcor=13))
            th += scale * res.x.reshape(th.shape)
    return _words(th)


def _polish_one_unconstrained(h: np.ndarray, q1: np.ndarray, edges: np.ndarray, rounds: int = 10) -> np.ndarray:
    gen = np.random.default_rng(411)
    q1 = q1.copy()
    rows = decode(q1, edges)
    err, ev, v, vals, _ = matched(h, rows)
    cost = float(np.vdot(err, err))
    below = splitmass(edges)
    turn = np.repeat(np.array([-1, 1, -2, 2]), 75)
    col = np.arange(300) % 75
    cs = np.cos(turn[:, None] * STEP) - 1.0
    sn = np.sin(turn[:, None] * STEP)
    for _ in range(rounds):
        old = cost
        for j in gen.permutation(N):
            r, jac = _row_jacobians(q1[j], edges)
            d = cs * below[col] * r + sn * jac[col]
            one = vals[j] * (err - vals[j] * np.outer(r, r))
            prod = d @ one
            delta = 2.0 * (2.0 * (prod @ r) + (prod * d).sum(1))
            two = delta[:, None] + delta + 4.0 * (prod @ d.T)
            two[col[:, None] == col] = np.inf
            pair = np.unravel_index(int(two.argmin()), two.shape)
            moves = [pair, (int(delta.argmin()),)] if two[pair] < delta.min() else [(int(delta.argmin()),)]
            for move in moves:
                trial = q1[j].astype(int)
                for idx in move:
                    trial[col[idx]] += int(turn[idx])
                trial = (trial % 128).astype(np.uint8)
                updated = rows.copy()
                updated[j] = decode_fast(trial[None], edges)[0]
                er, _, _, val, _ = matched(h, updated)
                f = float(np.vdot(er, er))
                if f < cost - 1e-12:
                    rows, err, vals, cost = updated, er, val, f
                    q1[j] = trial
                    break
        if old - cost < 1e-11:
            break
    return q1


def _absorb_one(raw: CompactRaw, y: np.ndarray, o: np.ndarray, rows: np.ndarray, cut: float = 0.01938) -> np.ndarray:
    gg = y @ y.T
    z = o.ravel().copy()
    for _ in range(5):
        h = raw.base - unpack(z @ y)
        err, ev, v, _, order = matched(h, rows)
        e = float(np.linalg.norm(err))
        if e <= cut:
            break
        p = proj(rows)
        j = y - (y @ proj(v.T[order]).T) @ p
        normal = j @ j.T
        rhs = j @ pack(err)
        basegap = raw.g0 + float(np.abs(ev).sum() - ev.sum() + 0.5 * (z @ z))
        best = (e, z)
        for mu in (5.0, 1.0, 0.25, 0.04, 0.01):
            step = la.solve(normal + mu * gg + 1e-6 * np.eye(len(z)), rhs, assume_a="pos")
            trial = z - step
            er, eig, _, _, _ = matched(raw.base - unpack(trial @ y), rows)
            gap = raw.g0 + float(np.abs(eig).sum() - eig.sum() + 0.5 * (trial @ trial))
            en = float(np.linalg.norm(er))
            if en < best[0] and gap - basegap < 0.004:
                best = (en, trial)
            if best[0] < cut:
                break
        if best[0] >= e - 1e-9:
            break
        z = best[1]
    return z.reshape(o.shape)


def _active_offsets(raw: CompactRaw, y: np.ndarray, w: np.ndarray, o: np.ndarray, rows: np.ndarray, cut: float = 0.01950) -> np.ndarray:
    z = o.ravel().copy()
    l1 = np.abs(w).sum(1).ravel()
    s = w.sum(1).ravel()

    def state(zv):
        h = raw.base - unpack(zv @ y)
        err, ev, v, vals, perm = matched(h, rows)
        e = float(np.linalg.norm(err))
        g = raw.g0 + float(np.abs(ev).sum() - ev.sum() + 0.5 * (zv @ zv))
        lam = float(np.abs(ev).sum()) + 0.25 * float(np.sum((l1 + np.abs(zv + s)) ** 2))
        root = math.sqrt(max(1e-20, g * (2.0 * lam - g)))
        de = np.empty_like(ev)
        de[perm] = np.einsum("ij,ij->i", rows @ err, rows)
        ge = y @ pack(err - (v * de) @ v.T) / max(e, 1e-15)
        gg = zv - y @ pack((v * (np.sign(ev) - 1.0)) @ v.T)
        gl = 0.5 * (l1 + np.abs(zv + s)) * np.sign(zv + s) - y @ pack((v * np.sign(ev)) @ v.T)
        gr = ((lam - g) * gg + g * gl) / root
        return e, g, root, ge, gg, gr

    def merit(d):
        return 2e5 * max(0.0, d[0] - cut) ** 2 + 300.0 * abs(d[1] - AIM) + d[2]

    d = state(z)
    for _ in range(80):
        e, g, root, ge, gg, gr = d
        mat = [gg]
        viol = [AIM - g]
        if e >= cut - 2e-5:
            mat.append(ge)
            viol.append(cut - 2e-5 - e)
        m = np.stack(mat)
        inv = m.T @ np.linalg.pinv(m @ m.T, rcond=1e-12)
        normal = inv @ np.asarray(viol)
        tangent = gr - inv @ (m @ gr)
        step = normal - tangent * (0.0001 / max(1e-7, float(np.linalg.norm(tangent))))
        if float(np.linalg.norm(step)) < 1e-11:
            break
        for j in range(10):
            trial = z + step * (2.0 ** (-j))
            td = state(trial)
            if merit(td) < merit(d):
                z, d = trial, td
                break
        else:
            break
    return z.reshape(o.shape)


def _axis_target(raw: CompactRaw, y: np.ndarray, w: np.ndarray, o: np.ndarray, rows: np.ndarray, cap: float = 46.94, cut: float = 0.01935, mu: float = 0.005):
    z = o.ravel()
    tax = float(dm.lambda_h2(w, o)) - 0.25 * float(z @ z)
    maxpos = cap * cap / AIM + raw.g0 - 2.0 * tax
    Q = y @ y.T
    d, R = np.linalg.eigh(Q)
    L = R / np.sqrt(np.maximum(0.0, d) + mu)
    ly = L.T @ y
    base = raw.base - unpack(z @ y)
    p = proj(rows)

    def fg(x):
        u = z + L @ x
        h = base - unpack(x @ ly)
        e, ev, v, vals, perm = matched(h, rows)
        e1 = float(np.linalg.norm(e))
        adj = np.empty_like(ev)
        adj[perm] = p @ pack(e)
        grad = ly @ pack(e - (v * adj) @ v.T) / max(e1, 1e-12)
        sign = np.clip(ev * 1e5, -1.0, 1.0)
        pos = 2.0 * float(ev.clip(min=0.0).sum())
        slope = -ly @ pack((v * (1.0 + sign)) @ v.T)
        gap = raw.g0 + float(np.abs(ev).sum() - ev.sum() + 0.5 * (u @ u))
        gdiff = L.T @ u - ly @ pack((v * (sign - 1.0)) @ v.T)
        a = max(e1 - cut, 0.0)
        b = max(pos - maxpos, 0.0)
        c = gap - AIM
        f = 0.5 * (1e6 * a * a + 1e3 * b * b + 60.0 * c * c + float(x @ x))
        return f, 1e6 * a * grad + 1e3 * b * slope + 60.0 * c * gdiff + x

    opt = minimize(fg, np.zeros(len(z)), jac=True, method="L-BFGS-B", options=dict(maxiter=300, ftol=1e-13, gtol=1e-9, maxcor=14, maxls=40))
    zz = (z + L @ opt.x).reshape(o.shape)
    return gap_retract(raw, y, w, zz, aim=AIM)


def _axis_adjust(raw: CompactRaw, edges: np.ndarray, q: np.ndarray, w: np.ndarray, o: np.ndarray, cap: float = 46.94, cut: float = 0.01938, mu: float = 0.0006, regular: float = 0.18):
    rows = decode(q[:N], edges)
    u = decode(q[N:], edges)
    r, b, c_dim = w.shape
    norms = np.linalg.norm(o, axis=1)
    z = proj(u).reshape(r, b, -1)
    v = (w @ o[:, :, None]).reshape(-1)
    base = raw.base - unpack(v @ z.reshape(r * b, -1))
    tax = float(dm.lambda_h2(w, o)) - 0.25 * float(np.vdot(o, o))
    maxpos = cap * cap / AIM + raw.g0 - 2.0 * tax
    Q = z @ z.transpose(0, 2, 1)
    d, R = np.linalg.eigh(Q)
    L = R / np.sqrt(np.maximum(0.0, d)[:, None, :] + mu)
    ly = (L.transpose(0, 2, 1) @ z).reshape(r * b, -1)
    del z
    p = proj(rows)

    def fg(x):
        h = base - unpack(x @ ly)
        e, ev, U, vals, perm = matched(h, rows)
        e1 = float(np.linalg.norm(e))
        adj = np.empty_like(ev)
        adj[perm] = p @ pack(e)
        s = np.sign(ev)
        a = max(e1 - cut, 0.0)
        b_v = max(2.0 * float(ev.clip(min=0.0).sum()) - maxpos, 0.0)
        c_v = raw.g0 + float(np.abs(ev).sum() - ev.sum() + 0.5 * np.vdot(o, o)) - AIM
        f = 0.5 * (250.0 * a * a + 2.0 * b_v * b_v + 6.0 * c_v * c_v + regular * float(x @ x))
        pull = -250.0 * a * adj / max(e1, 1e-12) - 2.0 * b_v * (1.0 + s) - 6.0 * c_v * (s - 1.0)
        grad = ly @ pack(250.0 * a * e / max(e1, 1e-12) + (U * pull) @ U.T) + regular * x
        return f * 1e6, grad * 1e6

    opt = minimize(fg, np.zeros(len(v)), jac=True, method="L-BFGS-B", options=dict(maxiter=120, ftol=1e-13, gtol=1e-8, maxcor=14, maxls=15))
    dv = L @ opt.x.reshape(r, b, 1)
    wf = w + dv * (o / (norms[:, None] ** 2))[:, None, :]
    yf = y_of(u, wf)
    return gap_retract(raw, yf, wf, o, aim=AIM)


def _rematch_one_body_full(q_full: np.ndarray, grid: np.ndarray, H: np.ndarray, edges: np.ndarray, spec: list[dict], b_size: int, seed: int = 966) -> np.ndarray:
    """Exact complete one-body rematching matching #144/one96.py: prices ALL regular + omega + local chains!"""
    off1 = planted_shift(len(q_full))[:N]
    V1 = _colors16(len(q_full))[:N]
    rows_g = decode(grid, edges)
    err_g, _, _, vals_g, _ = matched(H, rows_g)
    g1, amp1 = chart_gradient(grid, edges, vals_g[:, None] * (rows_g @ err_g))
    g1 /= STEP
    h1 = 0.5 * (amp1 * vals_g[:, None]) ** 2

    _, _, cond98, coset93, bs82, codes, leaders = _dlls()
    tags_dll, quad_dll, local_dll = _rematch_dlls()
    lookup_gp = np.ascontiguousarray(_GP_LOOKUP, dtype=np.uint16)

    post_g, _ = _frame_sign_gauge(grid, edges, off1)
    col_u, col_idx = np.unique(V1, return_inverse=True)
    col_idx_i4 = np.ascontiguousarray(col_idx, dtype=np.int32)

    regular = []
    omega = []
    local = []

    for ch in spec:
        lo, hi, m = ch["start"], ch["stop"], ch["mode"]
        s = slice(5 * lo, 5 * hi)
        if isinstance(m, int):
            k = 30 - m
            S = 1 << k
            P = np.array(ch["P"], dtype=np.uint16)
            nodes = hi - lo
            width = 1 if nodes == 2 else nodes
            if nodes == 2:
                P_use = np.vstack((P, P))
            else:
                P_use = P
            A_tab = np.empty((len(col_u), N, width, S), dtype=np.float32)
            cache = {}
            for ci, cv in enumerate(col_u):
                off_c = _shift_color([cv])
                z_c, d_c = _frame_sign_gauge(grid, edges, off_c)
                x_c = z_c ^ off_c
                for j in range(width):
                    seg = slice(5 * lo, 5 * hi) if nodes == 2 else slice((lo + j) * 5, (lo + j + 1) * 5)
                    key = (j, d_c[:, seg].tobytes())
                    if key in cache:
                        A_tab[ci, :, j] = A_tab[cache[key], :, j]
                    else:
                        kj = ch.get("first_k", k) if j == 0 else k
                        val = solve_trellis(x_c[:, seg], (d_c * g1)[:, seg], h1[:, seg], P_use & ((1 << kj) - 1), kj, radius=63, floor=0.02)
                        A_tab[ci, :, j] = val if kj == k else np.tile(val, (1, 1 << (k - kj)))
                        cache[key] = ci
            T1 = np.ascontiguousarray(np.array(ch["tags"][:N], dtype=np.uint16))
            regular.append((ch, A_tab, T1, k))
        else:
            prev = q_full[:N, s].reshape(N, 2, 5)
            delta = np.ascontiguousarray((prev[:, 0] ^ prev[:, 1]) & 63, dtype=np.int32)
            p_g = post_g[:, s].reshape(N, 2, 5)
            costs = np.empty((N, 5, 64), dtype=np.float32)
            tgt_s = np.ascontiguousarray(signed6(p_g), dtype=np.float64)
            h_s = np.ascontiguousarray(h1[:, s].reshape(N, 2, 5), dtype=np.float64)
            local_dll.make_cost(N, 1, ptr(tgt_s), ptr(h_s), ptr(costs))
            if m == "omega":
                f64 = np.ascontiguousarray(costs, dtype=np.float64)
                rank = np.empty((N, 16384), dtype=np.float64)
                assert bs82.prices82(N, 14, ptr(lookup_gp), ptr(f64), ptr(rank), None) == 0
                omega.append((p_g, costs, rank.astype(np.float32), delta))
            else:
                local.append((costs, delta))

    if omega:
        P_om = np.stack([r[0] for r in omega], axis=1)
        diff_om = np.ascontiguousarray((P_om[:, :, 0] ^ P_om[:, :, 1]) & 63, dtype=np.int32)
        costs_om = np.ascontiguousarray(np.stack([r[1] for r in omega], axis=1), dtype=np.float32)

    rng = np.random.default_rng(seed)
    order = np.ascontiguousarray(np.argsort(-np.abs(vals_g)), dtype=np.int32)
    best = None
    prev_z = None

    for it in range(7):
        M_mat = np.zeros((N, N), dtype=np.float64)
        for ch, A_tab, T1, k in regular:
            z_reg = np.zeros((N, N), dtype=np.float64)
            if T1.shape[1] == 1:
                z_reg[:] = A_tab[col_idx_i4[None, :], np.arange(N)[:, None], 0, T1[:, 0][None, :]]
            else:
                tags_dll.assign_chains(N, T1.shape[1], 1 << k, 0, T1.shape[1], ptr(A_tab), ptr(col_idx_i4), ptr(T1), ptr(z_reg))
            M_mat += z_reg.T
        for cost, delta in local:
            for a_i in range(5):
                M_mat += cost[:, a_i][:, delta[:, a_i]].T
        for p_g, cost, rank, delta in omega:
            for hb in range(4):
                sl = slice(16 * hb, 16 * hb + 16)
                besttag = int(rank[order[sl]].sum(0).argmin())
                M_mat[sl] += rank[:, besttag]
            for a_i in range(5):
                M_mat[64:] += cost[:, a_i][:, delta[64:, a_i]].T

        if it == 0 or not omega:
            order[:] = linear_sum_assignment(M_mat)[1].astype(np.int32)
        z_quad = 0.0
        if omega:
            rates = np.ascontiguousarray(M_mat, dtype=np.float32)
            z_quad = float(quad_dll(N, 5 * len(omega), int(b_size), 4, int(rng.integers(1 << 28)), ptr(order), ptr(diff_om), ptr(costs_om), ptr(rates)))
        z_tot = z_quad + float(M_mat[np.arange(N), order].sum())
        if best is None or z_tot < best[0]:
            best = (z_tot, order.copy(), [T1.copy() for _, _, T1, _ in regular])
        if it > 0 and prev_z is not None and abs(z_tot - prev_z) < 1e-12:
            break
        prev_z = z_tot

        # Re-optimize T1[:64, j] (banks 0..3) for EVERY column j of EVERY regular chain!
        for ch, A_tab, T1, k in regular:
            block = np.ascontiguousarray(A_tab[col_idx_i4, order], dtype=np.float32)
            S = 1 << k
            ar = np.arange(S)
            for j in rng.permutation(T1.shape[1]):
                if T1.shape[1] == 1:
                    v = block[:64, 0].astype(np.float64)
                else:
                    v = np.empty((64, S), dtype=np.float64)
                    tags_dll.tag_costs(64, T1.shape[1], S, 0, T1.shape[1], int(j), ptr(block), ptr(T1), ptr(v))
                xyz = v.reshape(4, 16, S)
                low = T1[:16, j] ^ T1[0, j]
                byhigh = sum(xyz[:, i_l, ar ^ int(f_l)] for i_l, f_l in enumerate(low))
                T1[:64, j] = (byhigh.argmin(1)[:, None] ^ low[None, :]).ravel().astype(np.uint16)

    _, order, best_tags = best
    out, d_sgn = _frame_sign_gauge(grid[order], edges, off1)
    g_ord = g1[order] * d_sgn
    h_ord = h1[order]

    for (ch, _, _, _), T1 in zip(regular, best_tags):
        ch["tags"][:N] = T1.tolist()
        s = slice(5 * ch["start"], 5 * ch["stop"])
        out[:, s] = project_regular(out[:, s] ^ off1[:, s], g_ord[:, s], h_ord[:, s], ch, T1, floor=0.02, radius=63) ^ off1[:, s]

    for ch in spec:
        if isinstance(ch["mode"], int):
            continue
        s = slice(5 * ch["start"], 5 * ch["stop"])
        qs = np.ascontiguousarray(out[:, s], dtype=np.uint8)
        gs = np.ascontiguousarray(g_ord[:, s], dtype=np.float64)
        hs = np.ascontiguousarray(h_ord[:, s], dtype=np.float64)
        f = np.empty((N, 5, 64), dtype=np.float32)
        rt = np.empty((N, 5, 64), dtype=np.uint8)
        cond98(N, ptr(qs), ptr(gs), ptr(hs), ptr(f), ptr(rt))
        old_d = pack5(q_full[:N, s][:, :5] ^ q_full[:N, s][:, 5:])
        out_d = old_d.copy()
        if ch["mode"] == "omega":
            for hb in range(4):
                sl = slice(16 * hb, 16 * hb + 16)
                f64 = np.ascontiguousarray(f[sl], dtype=np.float64)
                mat = np.empty((16, 16384), dtype=np.float64)
                assert bs82.prices82(16, 14, ptr(lookup_gp), ptr(f64), ptr(mat), None) == 0
                top_s = np.argsort(mat.sum(0))[:8]
                picks = np.ascontiguousarray(leaders[top_s], dtype=np.uint32)
                dst = np.zeros(16, dtype=np.uint32)
                z = coset93(len(picks), 36, ptr(f[16 * hb :]), ptr(codes), ptr(picks), ptr(dst))
                assert np.isfinite(z)
                out_d[sl] = dst
        d5 = unpack5(out_d)
        r_b = rt[np.arange(N)[:, None], np.arange(5), d5]
        out[:, s] = physical7(np.column_stack((r_b, r_b ^ d5)), qs)

    return out


def fresh_one_body_rebuild(raw: CompactRaw, q: np.ndarray, w: np.ndarray, edges: np.ndarray, spec: list[dict], kappas=(0.10, 0.145)):
    y0 = y_of(decode(q[N:], edges), w)
    o_base = _density_offsets(raw, y0, w)
    b_size = w.shape[1]
    best = None
    for idx_k, kappa in enumerate(kappas):
        q_try = q.copy()
        sp_try = copy.deepcopy(spec)
        o_soft = _soften_o(raw, y0, o_base, kappa)
        wh, oh = gap_retract(raw, y0, w, o_soft, aim=AIM)
        yh = y_of(decode(q_try[N:], edges), wh)
        H = raw.base - unpack(oh.ravel() @ yh)
        grid = _one_grid(H, edges, share=0.058 if kappa == 0.10 else 0.068, inner=55)
        grid = _polish_one_unconstrained(H, grid, edges, rounds=10)
        q_try[:N] = _rematch_one_body_full(q_try, grid, H, edges, sp_try, b_size=b_size, seed=966 + idx_k)
        verify_partition(q_try, sp_try)
        e1_pre = super_one_body_sweep(raw, q_try, wh, oh, edges, sp_try, rounds=10)
        rows = decode(q_try[:N], edges)
        if e1_pre > 19.38:
            oh = _absorb_one(raw, yh, oh, rows, cut=0.01938)
        oh = _active_offsets(raw, yh, wh, oh, rows, cut=0.01950)
        wh, oh = gap_retract(raw, yh, wh, oh, aim=AIM)
        wh, oh = rotate_copies(wh, oh, iters=200)
        e1_mid = super_one_body_sweep(raw, q_try, wh, oh, edges, sp_try, rounds=6)
        if e1_mid > 19.68:
            yh = y_of(decode(q_try[N:], edges), wh)
            wh, oh = _axis_target(raw, yh, wh, oh, decode(q_try[:N], edges), cap=46.94, cut=0.01925, mu=0.004)
            wh, oh = rotate_copies(wh, oh, iters=160)
            e1_mid = super_one_body_sweep(raw, q_try, wh, oh, edges, sp_try, rounds=6)
        if e1_mid > 19.68:
            wh, oh = _axis_adjust(raw, edges, q_try, wh, oh, cap=46.94, cut=0.01935, mu=0.0006, regular=0.18)
            wh, oh = rotate_copies(wh, oh, iters=160)
            e1_mid = super_one_body_sweep(raw, q_try, wh, oh, edges, sp_try, rounds=6)
        m = raw.exact_metrics(q_try, wh, oh, edges)
        print(
            f"    [fresh kappa={kappa:.3f}] pre={e1_pre:.3f} -> e1={m['error_1']*1000:.4f} e2={m['error_2']*1000:.4f} "
            f"lam={m['lambda_eff']:.5f} Egap={m['E_gap']:.6f} PASS={m['passes']} rss={check_rss('fresh'):.1f}MB",
            flush=True,
        )
        score_k = select_score(m)
        if best is None or score_k < best[0]:
            best = (score_k, q_try, wh, oh, sp_try, m)
        if m["passes"]:
            break
    return best[1], best[2], best[3], best[4], best[5]


# ---------------------------------------------------------------------------
# Master Deep Reviver
# ---------------------------------------------------------------------------
def deep_revive(
    label: str,
    start_npz: Path,
    cfg_path: Path,
    out_dir: Path,
    raw: CompactRaw,
    stage1_rounds: int = 8,
    stage3_cycles: int = 12,
    time_budget_s: float = 540.0,
    skip_s1: bool = False,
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
        f"\n[DEEP-REVIVE {label}] START ({start_npz.parent.name}/{start_npz.name}) | "
        f"e1={m0['error_1']*1000:.3f} e2={m0['error_2']*1000:.4f} lam={m0['lambda_eff']:.4f} "
        f"Egap={m0['E_gap']:.5f} rss={check_rss(label+'_s0'):.1f}MB",
        flush=True,
    )

    if not skip_s1 and stage1_rounds > 0:
        print(f"  [{label}] === STAGE 1: Deep Pure-2B Superpower Push ({stage1_rounds} rounds) ===", flush=True)
        for rd in range(stage1_rounds):
            if time.monotonic() - t0 > time_budget_s * 0.42:
                break
            w = exact_refit_target(raw, decode(q[N:], edges), w, sweeps=5, use_tilt=True)
            na1, _ = super_free_and_invariant_sweep(raw, q, w, o, edges, spec, alpha=0.0, max_rows=320, cd_rounds=2, use_tilt=True, max_accept=160)
            no1 = super_omega_refresh(raw, q, w, o, edges, spec, alpha=0.0, n_coset_options=1, use_tilt=True, max_blocks=70)
            no2 = 0
            if rd % 2 == 0:
                no2 = super_omega_refresh(raw, q, w, o, edges, spec, alpha=0.0, n_coset_options=5, max_coset_banks=20, use_tilt=True, max_blocks=16)
            nr1 = step_regular_trellis(raw, q, w, o, edges, spec, alpha=0.0, limit=240, use_tilt=True, max_accept=160)
            nrt = 0
            if rd % 2 == 1:
                nrt = super_regular_bank_retag(raw, q, w, o, edges, spec, alpha=0.0, max_banks=20, use_tilt=True)
            y_tmp = y_of(decode(q[N:], edges), w)
            e2_t = float(np.linalg.norm(raw.target_residual(y_tmp, use_tilt=True))) * 1000.0
            e2_m = float(np.linalg.norm(raw.target_residual(y_tmp, use_tilt=False))) * 1000.0
            del y_tmp
            print(
                f"    [S1 rd={rd}] t={time.monotonic()-t0:5.1f}s | e2_tgt={e2_t:.4f} e2_M={e2_m:.4f} | "
                f"moves super={na1} om={no1}+{no2} reg={nr1} retag={nrt} rss={check_rss('s1'):.1f}MB",
                flush=True,
            )
            if na1 + no1 + no2 + nr1 + nrt < 8:
                break
        w = exact_refit_target(raw, decode(q[N:], edges), w, sweeps=8, use_tilt=True)
        store_npz(raw, q, w, o, edges, out_dir / "stage1_relaxed.npz")

    print(f"  [{label}] === STAGE 2: Complete Fresh One-Body Rebuild (q[76:] frozen) ===", flush=True)
    q, w, o, spec, m_s2 = fresh_one_body_rebuild(raw, q, w, edges, spec, kappas=(0.10, 0.145))

    best_q, best_w, best_o, best_spec, best_m = q.copy(), w.copy(), o.copy(), copy.deepcopy(spec), dict(m_s2)
    history = [dict(stage="start", elapsed=0.0, **m0), dict(stage="stage2_fresh", elapsed=round(time.monotonic() - t0, 1), **m_s2)]
    store_npz(raw, best_q, best_w, best_o, edges, out_dir / "best.npz")
    savejson(out_dir / "best_partition.json", dict(chains=best_spec))

    def _record(tag: str, qq, ww, oo, sp):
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

    if not best_m["passes"]:
        w, o, _ = continuation_opt(raw, q, w, o, edges, alpha=10.0, eta=2e-8, cut=0.01988, maxiter=300, e2_cut=0.01988, w2_extra=12.0)
        super_one_body_sweep(raw, q, w, o, edges, spec, rounds=6)
        m_cur = _record("s2_cont", q, w, o, spec)
    else:
        m_cur = dict(best_m)

    if not best_m["passes"]:
        print(f"  [{label}] === STAGE 3: Precision Coupled Polish ===", flush=True)

        def _cur_e1():
            y_t = y_of(decode(q[N:], edges), w)
            return float(np.linalg.norm(matched(raw.base - unpack(o.ravel() @ y_t), decode(q[:N], edges))[0])) * 1000.0

        def _pick_alpha(e1_val: float) -> float:
            if e1_val > 20.8:
                return 0.08
            if e1_val > 20.1:
                return 0.035
            if e1_val > 19.7:
                return 0.014
            if e1_val > 19.1:
                return 0.005
            return 0.001

        for cyc in range(stage3_cycles):
            if time.monotonic() - t0 > time_budget_s:
                break
            if best_m["passes"] and best_m["error_1"] < 0.01995 and best_m["error_2"] < 0.01995:
                break
            if best_m["passes"] and cyc >= 2:
                break

            e1_now = _cur_e1()
            a1 = _pick_alpha(e1_now)
            na1, _ = super_free_and_invariant_sweep(raw, q, w, o, edges, spec, alpha=a1, max_rows=260, cd_rounds=2, use_tilt=True, max_accept=60)
            e1_now = _cur_e1()
            if e1_now > 20.15:
                super_one_body_sweep(raw, q, w, o, edges, spec, rounds=3)
                e1_now = _cur_e1()
            a2 = _pick_alpha(e1_now)
            no1 = super_omega_refresh(raw, q, w, o, edges, spec, alpha=a2, n_coset_options=1, use_tilt=True, max_blocks=35)
            e1_now = _cur_e1()
            a3 = _pick_alpha(e1_now)
            nr1 = step_regular_trellis(raw, q, w, o, edges, spec, alpha=a3, limit=200, use_tilt=True, max_accept=60)
            e1_now = _cur_e1()
            a4 = _pick_alpha(e1_now)
            na2, _ = super_free_and_invariant_sweep(raw, q, w, o, edges, spec, alpha=a4, max_rows=240, cd_rounds=2, use_tilt=True, max_accept=50)
            super_one_body_sweep(raw, q, w, o, edges, spec, rounds=5)
            m_d = _record(f"s3_c{cyc}_d", q, w, o, spec)
            print(f"    moves(c{cyc}): sup={na1}+{na2} om={no1} reg={nr1} a=({a1:.3f},{a2:.3f},{a3:.3f})", flush=True)
            if m_d["passes"] and m_d["error_1"] < 0.01995 and m_d["error_2"] < 0.01995:
                break

            eta_c = [1e-8, 2e-9, 5e-8, 1e-9, 1e-8, 1e-9][cyc % 6]
            cut_c = 0.01992 if m_d["error_2"] > 0.0201 else 0.01988
            w, o, _ = continuation_opt(
                raw, q, w, o, edges,
                alpha=16.0 if m_d["error_1"] > 0.01995 else 11.0,
                eta=eta_c, cut=cut_c, maxiter=280, e2_cut=0.01990, w2_extra=14.0,
            )
            super_one_body_sweep(raw, q, w, o, edges, spec, rounds=5)
            m_cur = _record(f"s3_c{cyc}_c", q, w, o, spec)
            gc.collect()

            if select_score(m_cur)[1] > select_score(best_m)[1] + 0.30 and not best_m["passes"]:
                q, w, o, spec = best_q.copy(), best_w.copy(), best_o.copy(), copy.deepcopy(best_spec)
                m_cur = dict(best_m)

    if best_m["passes"]:
        print(f"  [{label}] === PASSED! STAGE 4: Lambda Compression ===", flush=True)
        q, w, o, spec = best_q.copy(), best_w.copy(), best_o.copy(), copy.deepcopy(best_spec)
        for b_i, eta_b in enumerate((1.5e-7, 4.0e-7, 8.0e-7)):
            w_t, o_t, _ = continuation_opt(
                raw, q, w, o, edges, alpha=26.0, eta=eta_b, cut=0.01996, maxiter=260,
                e2_cut=0.01996, w2_extra=28.0, lam_weight_select=0.005,
            )
            q_t = q.copy()
            super_one_body_sweep(raw, q_t, w_t, o_t, edges, spec, rounds=4)
            m_t = _record(f"lam_c{b_i}", q_t, w_t, o_t, spec)
            if m_t["passes"]:
                q, w, o = q_t, w_t, o_t
        q, w, o, spec = best_q.copy(), best_w.copy(), best_o.copy(), copy.deepcopy(best_spec)
        w_sc, o_sc, _ = copy_scale_opt(raw, q, w, o, edges, goal=3.914904)
        _record("copies_scale", q, w_sc, o_sc, spec)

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
    savejson(out_dir / "deep_revive_summary.json", summary)
    print(
        f"[DEEP-REVIVE {label}] DONE in {summary['elapsed_s']}s | "
        f"AFTER=({best_m['error_1']*1000:.4f},{best_m['error_2']*1000:.4f},lam={best_m['lambda_eff']:.5f},Egap={best_m['E_gap']:.6f}) "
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
    ap.add_argument("--s1", type=int, default=8)
    ap.add_argument("--s3", type=int, default=12)
    ap.add_argument("--budget", type=float, default=540.0)
    ap.add_argument("--skip-s1", action="store_true")
    args = ap.parse_args()

    raw = CompactRaw()
    deep_revive(
        args.label,
        Path(args.npz),
        Path(args.cfg),
        Path(args.out),
        raw,
        stage1_rounds=args.s1,
        stage3_cycles=args.s3,
        time_budget_s=args.budget,
        skip_s1=args.skip_s1,
    )
