# SPDX-License-Identifier: Apache-2.0
"""Fast Low-RAM (<350 MB) CPU-only FP32-Anchored Global Progressive Re-Locker.
Exact CPU port of v9_lock.py's FP64-anchored FP32 residual + Barzilai-Borwein preconditioned L-BFGS,
with exact Schur stiffness, configurable beta & tilt, C++20 polish, 1-body solve_one, and coupled (W, o).
"""
import os
import sys
import gc
import math
import time
import json
import argparse
import ctypes as ct
from pathlib import Path

assert os.environ.get("CUDA_VISIBLE_DEVICES") == "-1", "Must run CPU-only"

import numpy as np
from scipy.linalg import blas

UPSTREAM = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_146_rtx5050_r9_r8_lowA_sub243m")
VERIFIER = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
OUT_DIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_rescue_neon1_9x127_48_45")
sys.path.insert(0, str(VERIFIER))
sys.path.insert(0, str(UPSTREAM))

from working_set import peak_rss
from dfthcsos.scoreinfra import dfthc_math as dm
from chemistry import Chemistry
from table import gauge
from joint_tree_1body import solve_one
from shared_residue import plan, parity
from lambda_floor_polish import polish as lam_polish
import coupled as co

N = 76
K = 75
I, J = np.tril_indices(N)
D = len(I)
SCALE = np.where(I == J, 1.0, np.sqrt(2.0))
STEP = np.pi / 64.0

dll = ct.CDLL(str(OUT_DIR / "rescue_core.dll"))
dll.fast_grad_u.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p]
dll.fast_decode_proj.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p]
dll.fast_decode_only.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p]
dll.fast_diff_proj_f32.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p]
dll.fast_chart_bwd.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p]
dll.fast_sym_mirror_from_fortran_lower.argtypes = [ct.c_void_p]
dll.anchor_add_f32.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p]
dll.anchor_add_f32.restype = ct.c_double


def decode_proj(th, edges_i32):
    m = len(th)
    u = np.empty((m, N), dtype=np.float64)
    P = np.empty((m, D), dtype=np.float64)
    th_c = np.ascontiguousarray(th, dtype=np.float64)
    dll.fast_decode_proj(m, th_c.ctypes.data, edges_i32.ctypes.data, u.ctypes.data, P.ctypes.data)
    return u, P


def decode_only(th, edges_i32):
    m = len(th)
    u = np.empty((m, N), dtype=np.float64)
    th_c = np.ascontiguousarray(th, dtype=np.float64)
    dll.fast_decode_only(m, th_c.ctypes.data, edges_i32.ctypes.data, u.ctypes.data)
    return u


def diff_proj_f32(u0, u):
    m = len(u)
    dp = np.empty((m, D), dtype=np.float32)
    dll.fast_diff_proj_f32(m, np.ascontiguousarray(u0, np.float64).ctypes.data,
                           np.ascontiguousarray(u, np.float64).ctypes.data, dp.ctypes.data)
    return dp


def grad_u(dP, u):
    m = len(u)
    du = np.empty((m, N), dtype=np.float64)
    dll.fast_grad_u(m, np.ascontiguousarray(dP, np.float64).ctypes.data,
                    np.ascontiguousarray(u, np.float64).ctypes.data, du.ctypes.data)
    return du


def chart_bwd(th, edges_i32, gu):
    m = len(th)
    gt = np.empty((m, K), dtype=np.float64)
    amp = np.empty((m, K), dtype=np.float64)
    dll.fast_chart_bwd(m, np.ascontiguousarray(th, np.float64).ctypes.data,
                       edges_i32.ctypes.data, np.ascontiguousarray(gu, np.float64).ctypes.data,
                       gt.ctypes.data, amp.ctypes.data)
    return gt, amp


def build_E_dsyrk(E_buf, M, Y, tilt_alpha=0.0, d_vec=None):
    """E_buf = Y^T Y - (M + tilt_alpha * d d^T) IN-PLACE."""
    np.copyto(E_buf, M)
    if tilt_alpha > 0.0 and d_vec is not None:
        # E_buf = M + tilt_alpha * d d^T via rank-1 dsyr!
        blas.dsyr(tilt_alpha, d_vec, a=E_buf, lower=1, overwrite_a=1)
    blas.dsyrk(1.0, Y.T, beta=-1.0, c=E_buf, trans=0, lower=1, overwrite_c=1)
    dll.fast_sym_mirror_from_fortran_lower(E_buf.ctypes.data)


def schur_stiffness_all(th, w, edges):
    """Exact W-eliminated Schur stiffness for all R groups (R*B, 75)."""
    r, b, c = w.shape
    out = np.empty((r, b, K), dtype=np.float64)
    th_r = th.reshape(r, b, K)
    for ri in range(r):
        tg = th_r[ri]
        wg = w[ri]
        cc, ss = np.cos(tg), np.sin(tg)
        u = np.zeros((b, N), dtype=np.float64)
        u[:, 0] = 1.0
        amp = np.empty_like(tg)
        for k, (a, bb) in enumerate(edges):
            amp[:, k] = u[:, a]
            u[:, a], u[:, bb] = cc[:, k] * amp[:, k], ss[:, k] * amp[:, k]
        a_eye = np.broadcast_to(np.eye(N), (b, N, N)).copy()
        Jmat = np.empty((b, K, N), dtype=np.float64)
        for k in range(K - 1, -1, -1):
            p, ch = edges[k]
            aa, bb = a_eye[:, p].copy(), a_eye[:, ch].copy()
            Jmat[:, k] = (cc[:, k, None] * bb - ss[:, k, None] * aa) * amp[:, k, None]
            a_eye[:, p] = cc[:, k, None] * aa + ss[:, k, None] * bb
        Kmat = u @ u.T
        G = Kmat * Kmat
        invG = np.linalg.inv(G)
        G_w = wg.T @ G @ wg
        mass = 4.0 * np.sum((wg @ G_w) * wg, axis=-1)
        cross = 2.0 * np.einsum("ikm,jm->ikj", Jmat, u) * Kmat[:, None, :]
        sub = np.einsum("ikj,jl,ikl->ik", cross, invG, cross)
        j2 = np.sum(Jmat * Jmat, axis=-1)
        out[ri] = np.maximum(0.0, (2.0 * j2 - sub) * mass[:, None]) * 0.25
    return out.reshape(r * b, K)


class LBFGSHistory:
    """Preconditioned L-BFGS with Barzilai-Borwein gamma scaling (exact match to continuation.py)."""
    def __init__(self, m=16):
        self.m = m
        self.s = []
        self.y = []
        self.rho = []
        self.scale = 1.0

    def clear(self):
        self.s.clear()
        self.y.clear()
        self.rho.clear()
        self.scale = 1.0

    def apply(self, g, pre_fn):
        q = g.copy()
        k = len(self.s)
        alpha = np.empty(k, dtype=np.float64)
        for i in range(k - 1, -1, -1):
            alpha[i] = self.rho[i] * float(np.dot(self.s[i], q))
            q -= alpha[i] * self.y[i]
        r = self.scale * pre_fn(q)
        for i in range(k):
            beta = self.rho[i] * float(np.dot(self.y[i], r))
            r += self.s[i] * (alpha[i] - beta)
        return r

    def insert(self, s_vec, y_vec, pre_fn):
        sy = float(np.dot(s_vec, y_vec))
        if sy <= 1e-24:
            return False
        ypy = float(np.dot(y_vec, pre_fn(y_vec)))
        self.scale = float(np.clip(sy / max(ypy, 1e-50), 1e-5, 20.0))
        if len(self.s) == self.m:
            self.s.pop(0)
            self.y.pop(0)
            self.rho.pop(0)
        self.s.append(s_vec.astype(np.float32))
        self.y.append(y_vec.astype(np.float32))
        self.rho.append(1.0 / sy)
        return True


class AnchoredCPULocker:
    def __init__(self, M, edges, th, w, active, beta=2.5e-7, tilt_frac=1.0):
        self.M = M
        self.edges = edges
        self.edges_i32 = np.ascontiguousarray(edges, dtype=np.int32)
        self.r, self.b, self.c = w.shape
        self.n = self.r * self.b
        self.nu = self.n * K
        self.th = th.astype(np.float64).copy()
        self.w = w.astype(np.float64).copy()
        self.active = active.astype(bool).copy()
        self.beta = beta
        self.eps = 1e-4
        self.guide = np.zeros_like(self.th)
        self.chem = Chemistry()
        self.tilt_alpha = float(tilt_frac * self.chem.tilt)
        self.d_vec = self.chem.d.copy()
        self.hist = LBFGSHistory(m=16)
        self.h_stiff = None
        self.prev_amp2 = None
        self.evals = 0
        self.steps_done = 0

        # Reusable buffers (strictly low RAM: 68.5 + 34.2 = 102.7 MB! In-place E_f32!)
        self.E0 = np.empty((D, D), dtype=np.float64, order="F")
        self.E_f32 = np.empty((D, D), dtype=np.float32, order="F")
        self.dp_f32 = np.empty((self.n, D), dtype=np.float32)
        self.proj_f32 = np.empty((self.r, self.b, D), dtype=np.float32)
        self.gP_f64 = np.empty((self.n, D), dtype=np.float64)
        self.anchor()
        print(
            f"  AnchoredCPULocker init: tilted_e2={self.anchor_e2:.6f} mHa, "
            f"beta={beta:.1e}, tilt_frac={tilt_frac}, RSS={peak_rss()/1e6:.1f} MB",
            flush=True,
        )

    def join(self, th, w):
        return np.concatenate([th.ravel(), w.ravel()])

    def split(self, x):
        return x[: self.nu].reshape(self.n, K), x[self.nu :].reshape(self.r, self.b, self.c)

    def anchor(self):
        u0, P0 = decode_proj(self.th, self.edges_i32)
        self.u0 = u0
        self.w0 = self.w.copy()
        self.P0_f32 = P0.reshape(self.r, self.b, D).astype(np.float32)
        Y0_f64 = np.ascontiguousarray((self.w.transpose(0, 2, 1) @ P0.reshape(self.r, self.b, D)).reshape(-1, D))
        del P0
        self.Y0_f32 = Y0_f64.astype(np.float32)
        build_E_dsyrk(self.E0, self.M, Y0_f64, tilt_alpha=self.tilt_alpha, d_vec=self.d_vec)
        del Y0_f64
        self.anchor_e2 = 1000.0 * math.sqrt(float(np.sum(self.E0 * self.E0)))

    def build_precond(self):
        _, amp = chart_bwd(self.th, self.edges_i32, np.zeros_like(self.u0))
        u_r = self.u0.reshape(self.r, self.b, N)
        Kmat = (u_r @ u_r.transpose(0, 2, 1)) ** 2
        Gmat = self.w.transpose(0, 2, 1) @ Kmat @ self.w
        mass = np.sum((self.w @ Gmat) * self.w, axis=-1).reshape(-1, 1)
        h = mass * (amp * amp)
        self.diag = np.where(self.active, 0.5 / np.maximum(h, 1e-8 * max(float(h.max()), 1e-12)), 0.0)
        self.Vl = np.empty((self.r, self.b, self.b), dtype=np.float64)
        self.Vg = np.empty((self.r, self.c, self.c), dtype=np.float64)
        self.wdiag = np.empty((self.r, self.b, self.c), dtype=np.float64)
        for ri in range(self.r):
            lv, Vl = np.linalg.eigh(Kmat[ri])
            gv, Vg = np.linalg.eigh(Gmat[ri])
            self.Vl[ri] = Vl
            self.Vg[ri] = Vg
            self.wdiag[ri] = 1.0 / (np.maximum(lv, 0.0)[:, None] * np.maximum(gv, 0.0)[None, :] + 0.00065)

    def pre(self, v):
        a, b = self.split(v)
        pa = self.diag * a
        pb = np.empty_like(b)
        for ri in range(self.r):
            pb[ri] = self.Vl[ri] @ ((self.Vl[ri].T @ b[ri] @ self.Vg[ri]) * self.wdiag[ri]) @ self.Vg[ri].T
        return self.join(pa, pb)

    def fg(self, x):
        self.evals += 1
        th, w = self.split(x)
        u = decode_only(th, self.edges_i32)
        dll.fast_diff_proj_f32(self.n, self.u0.ctypes.data, u.ctypes.data, self.dp_f32.ctypes.data)
        dp = self.dp_f32.reshape(self.r, self.b, D)
        np.add(self.P0_f32, dp, out=self.proj_f32)
        dw = (w - self.w0).astype(np.float32)
        w0_f32 = self.w0.astype(np.float32)
        dy = np.empty((self.r, self.c, D), dtype=np.float32)
        for ri in range(self.r):
            dy[ri] = dw[ri].T @ self.proj_f32[ri] + w0_f32[ri].T @ dp[ri]
        dy_2d = dy.reshape(-1, D)
        ymid = self.Y0_f32 + 0.5 * dy_2d
        # ssyr2k writes lower triangle into E_f32 IN-PLACE, then anchor_add_f32 adds E0 IN-PLACE!
        blas.ssyr2k(1.0, dy_2d.T, ymid.T, beta=0.0, c=self.E_f32, trans=0, lower=1, overwrite_c=1)
        err = dll.anchor_add_f32(self.E0.ctypes.data, self.E_f32.ctypes.data, self.E_f32.ctypes.data)

        ynew = self.Y0_f32 + dy_2d
        # ssymm(side=0, lower=1) uses Fortran-lower E_f32 directly with ZERO copy!
        gY = blas.ssymm(1.0, self.E_f32, ynew.T, side=0, lower=1).T.reshape(self.r, self.c, D)
        gw = np.empty_like(w)
        gP_r = self.gP_f64.reshape(self.r, self.b, D)
        w_f32 = w.astype(np.float32)
        for ri in range(self.r):
            gw[ri] = (self.proj_f32[ri] @ gY[ri].T).astype(np.float64)
            gP_r[ri] = (w_f32[ri] @ gY[ri]).astype(np.float64)
        du = grad_u(self.gP_f64, u)
        gt, _ = chart_bwd(th, self.edges_i32, du)

        tax = 0.0
        if self.beta > 0.0:
            soft = np.sqrt(w * w + self.eps * self.eps)
            norm = soft.sum(axis=1)
            mass = w.sum(axis=1)
            tax = 0.5 * float(np.sum((norm + mass) * (norm - mass)))
            gw += self.beta * (norm[:, None, :] * (w / soft) - mass[:, None, :])

        sin_pen = float(np.sum(self.guide * (np.sin(64.0 * th) ** 2))) / 4096.0
        gt = (gt + self.guide * np.sin(128.0 * th) / 64.0) * self.active
        f = 0.25 * err + self.beta * tax + sin_pen
        return f, self.join(gt, gw)

    def solve(self, steps):
        self.hist.clear()
        self.anchor()
        self.build_precond()
        x = self.join(self.th, self.w)
        f, g = self.fg(x)
        for k in range(steps):
            d = self.hist.apply(g, self.pre)
            slope = float(np.dot(d, g))
            if not math.isfinite(slope) or slope <= 0.0:
                self.hist.clear()
                d = self.pre(g)
                slope = float(np.dot(d, g))
                if slope <= 0.0:
                    break
            step_len = 1.0
            # Guard initial unscaled step so max angle step <= 0.25 rad
            if len(self.hist.s) == 0:
                max_dt = float(np.max(np.abs(d[: self.nu])))
                if max_dt > 0.25:
                    step_len = 0.25 / max_dt
            accepted = False
            for _ in range(12):
                xn = x - step_len * d
                fn, gn = self.fg(xn)
                if math.isfinite(fn) and fn < f - 1e-4 * step_len * slope:
                    accepted = True
                    break
                step_len *= 0.5
            if not accepted:
                break
            if not self.hist.insert(xn - x, gn - g, self.pre):
                self.hist.clear()
            x, f, g = xn, fn, gn
            self.steps_done += 1
            if k % 120 == 119:
                self.th, self.w = self.split(x)
                self.anchor()
                self.build_precond()
                f, g = self.fg(x)
        self.th, self.w = self.split(x)
        return k + 1

    def lock_stage(self, target, stage_idx):
        if self.h_stiff is None or stage_idx % 5 == 1:
            self.h_stiff = schur_stiffness_all(self.th, self.w, self.edges)
            u = decode_only(self.th, self.edges_i32)
            _, amp = chart_bwd(self.th, self.edges_i32, np.zeros_like(u))
            self.prev_amp2 = amp * amp
        u = decode_only(self.th, self.edges_i32)
        _, amp = chart_bwd(self.th, self.edges_i32, np.zeros_like(u))
        h = self.h_stiff * np.clip((amp * amp + 1e-15) / (self.prev_amp2 + 1e-15), 0.05, 20.0)
        v = self.th / STEP
        qv = np.rint(v)
        priority = np.where(self.active, h * np.maximum(0.005, 1.025 - 2.0 * np.abs(v - qv)) ** 0.67, -1.0)
        already = self.nu - int(self.active.sum())
        more = target - already
        if more > 0:
            ix = np.argpartition(-priority.ravel(), more - 1)[:more]
            self.active.ravel()[ix] = False
            self.th.ravel()[ix] = qv.ravel()[ix] * STEP
            cut_val = float(np.min(priority.ravel()[ix]))
        else:
            cut_val = 1e-20
        rate = min(0.078, max(0.00045, 0.004 * (target / self.nu / 0.02) ** 0.74))
        self.guide = rate * h * (h / np.maximum(h + cut_val, 1e-20)) ** 3 * self.active

    def _correct_from_P(self, P_r, w, iterations=450, spin=60, aim=3.914912):
        """Zero-copy chemistry gap correction reusing P_r (saves ~140 MB RSS vs chemistry.tensor)."""
        from common import density, full, lambda_h2
        from chemistry import normalized, rotate
        y = np.ascontiguousarray((w.transpose(0, 2, 1) @ P_r).reshape(-1, D))
        d = density(self.chem.base, lambda x: (y @ x) @ y, self.chem.d if self.chem.prev is None else self.chem.prev, n=iterations)
        self.chem.prev = d
        o = -(y @ d).reshape(len(w), -1)
        vals = np.linalg.eigvalsh(self.chem.base - full(o.ravel() @ y))
        fixedgap = self.chem.g0 - 2.0 * np.minimum(vals, 0.0).sum()
        if fixedgap < aim:
            direction = normalized(o)
            factor = math.sqrt(0.5 * float(np.sum(o * o)) / (aim - fixedgap))
            w = w + (factor - 1.0) * (w @ direction[..., None]) * direction[:, None, :]
            o = o / factor
        w, o = rotate(w, o, spin)
        y = np.ascontiguousarray((w.transpose(0, 2, 1) @ P_r).reshape(-1, D))
        vals = np.linalg.eigvalsh(self.chem.base - full(o.ravel() @ y))
        lam = float(np.abs(vals).sum() + lambda_h2(w, o))
        gap = float(self.chem.g0 - 2.0 * np.minimum(vals, 0.0).sum() + 0.5 * np.sum(o * o))
        return w, o, y, dict(E_gap=gap, Lambda=lam, lambda_eff=math.sqrt(gap * (2.0 * lam - gap)))

    def measure(self, full_chem=False):
        u, P = decode_proj(self.th, self.edges_i32)
        P_r = P.reshape(self.r, self.b, D)
        Y = np.ascontiguousarray((self.w.transpose(0, 2, 1) @ P_r).reshape(-1, D))
        build_E_dsyrk(self.E0, self.M, Y, tilt_alpha=0.0)
        raw_e2 = 1000.0 * math.sqrt(float(np.sum(self.E0 * self.E0)))
        out = dict(raw_e2=raw_e2)
        if full_chem:
            wc, oc, Yc, m = self._correct_from_P(P_r, self.w, iterations=450, spin=60)
            build_E_dsyrk(self.E0, self.M, Yc, tilt_alpha=0.0)
            out["corr_e2"] = 1000.0 * math.sqrt(float(np.sum(self.E0 * self.E0)))
            out.update(m)
        del u, P, P_r, Y
        return out


def finalize_and_export(tag, q2, w, edges, M, out_prefix, aim=3.914904):
    """Run canonical gauge, 1-body solve_one, and coupled (W, o) sweep!"""
    from common import density, full, lambda_h2
    from chemistry import normalized, rotate
    r, b, c = w.shape
    edges_i32 = np.ascontiguousarray(edges, dtype=np.int32)
    q2 = gauge(q2.astype("u1"), edges)
    assert not parity(q2).any()
    u_flat, P_flat = decode_proj(q2.astype(np.float64) * STEP, edges_i32)
    u = u_flat.reshape(r, b, N)
    P_r = P_flat.reshape(r, b, D)
    chem = Chemistry()
    # Zero-copy chem.correct reusing P_r
    Y = np.ascontiguousarray((w.transpose(0, 2, 1) @ P_r).reshape(-1, D))
    d_den = density(chem.base, lambda x: (Y @ x) @ Y, chem.d, n=1000)
    o = -(Y @ d_den).reshape(r, -1)
    vals = np.linalg.eigvalsh(chem.base - full(o.ravel() @ Y))
    fixedgap = chem.g0 - 2.0 * np.minimum(vals, 0.0).sum()
    if fixedgap < aim:
        direction = normalized(o)
        factor = math.sqrt(0.5 * float(np.sum(o * o)) / (aim - fixedgap))
        w = w + (factor - 1.0) * (w @ direction[..., None]) * direction[:, None, :]
        o = o / factor
    w, o = rotate(w, o, 140)
    w, o, _ = lam_polish(u, w, o, n=160)
    Y = np.ascontiguousarray((w.transpose(0, 2, 1) @ P_r).reshape(-1, D))
    H = chem.base - co.unpack(o.ravel() @ Y)
    one, o, info1 = solve_one(H, edges, np.zeros((N, 5), int), plan(0), w, o, Y, chem.g0, bits=7, seed=401, rounds=260, limit=47.04)
    q = np.vstack((one, q2)).astype("u1")
    assert not parity(q).any()
    print(f"  [FINALIZE] After solve_one: e1={info1['e1_mHa']:.4f}, leff={info1['lambda_eff']:.5f}, gap={info1['E_gap']:.7f}, RSS={peak_rss()/1e6:.1f} MB", flush=True)

    co.AIM = aim
    raw = Chemistry()
    raw.M = M
    raw.e = edges
    fixed_f = raw.fixed

    def screen_exact(q_cur, w_cur, o_cur):
        all_u = co.decode(q_cur, edges)
        ur = all_u[N:].reshape(r, b, N)
        Yr = (w_cur.transpose(0, 2, 1) @ co.proj(ur)).reshape(-1, D)
        info, H_cur = co.summary(raw, Yr, w_cur, o_cur, all_u[:N])
        E_tmp = np.empty((D, D), dtype=np.float64, order="F")
        build_E_dsyrk(E_tmp, M, np.ascontiguousarray(Yr))
        info["e2_mHa"] = 1000.0 * math.sqrt(float(np.sum(E_tmp * E_tmp)))
        del E_tmp
        return {k: float(v) for k, v in info.items()}

    def save_npz(suffix, q_s, w_s, o_s):
        u_s = dm.reconstruct_u_vectors(q_s[N:].astype(float) / 64.0, edges).reshape(r, b, N)
        u_s /= np.linalg.norm(u_s, axis=-1, keepdims=True)
        dest = OUT_DIR / f"{out_prefix}_{suffix}.npz"
        np.savez(
            dest,
            brot=np.int64(7),
            angle_words=q_s,
            tree_edges=edges.astype("<i8"),
            U=u_s,
            W=w_s,
            H2_I=o_s + w_s.sum(1),
            H1_I=fixed_f["H1_I"],
            Hsym_lower=fixed_f["Hsym_lower"],
        )
        return dest

    m_init = screen_exact(q, w, o)
    print(f"  [COUPLED start] e1={m_init['e1_mHa']:.5f}, e2={m_init['e2_mHa']:.5f}, gap={m_init['E_gap']:.7f}, leff={m_init['lambda_eff']:.5f}", flush=True)
    save_npz("one", q, w, o)
    best_rec = ("one", m_init, q.copy(), w.copy(), o.copy())

    configs = [
        ("fit0", 6e-7, 16.0, 0.01975, 320),
        ("fit1", 3e-7, 18.0, 0.01980, 340),
        ("fit2", 1e-7, 20.0, 0.01985, 360),
        ("fit3", 2e-8, 26.0, 0.01990, 380),
    ]
    for label, eta, alpha, cut, nit in configs:
        gc.collect()
        Yr = (w.transpose(0, 2, 1) @ P_r).reshape(-1, D)
        H_cur = raw.base - co.unpack(o.ravel() @ Yr)
        x1, rows1, err1 = co.polish_one(H_cur, q[:N], edges, rounds=14)
        q[:N] = gauge(x1, edges)
        if err1 > 0.0192:
            o = co.absorb_one(raw, Yr, w, o, rows1, cut=0.0192)
        w, o = co.gap_retract(raw, Yr, w, o)
        w, o, st = co.fit(raw, q, w, o, nit, alpha, eta, cut)
        mc = screen_exact(q, w, o)
        passed = max(mc["e1_mHa"], mc["e2_mHa"]) <= 20.0 and mc["E_gap"] > 3.914898 and mc["Lambda"] > 49.0
        print(
            f"  [COUPLED {label}] PASS={passed} e1={mc['e1_mHa']:.6f}, e2={mc['e2_mHa']:.6f}, "
            f"gap={mc['E_gap']:.8f}, leff={mc['lambda_eff']:.6f} (nit={st['iterations']})",
            flush=True,
        )
        save_npz(label, q, w, o)
        def key(m):
            ok = max(m["e1_mHa"], m["e2_mHa"]) <= 20.0 and m["E_gap"] > 3.914898 and m["Lambda"] > 49.0
            return (not ok, max(0.0, max(m["e1_mHa"], m["e2_mHa"]) - 20.0), m["lambda_eff"] if ok else max(m["e1_mHa"], m["e2_mHa"]))
        if key(mc) < key(best_rec[1]):
            best_rec = (label, mc, q.copy(), w.copy(), o.copy())

    dest_best = save_npz("best", best_rec[2], best_rec[3], best_rec[4])
    print(f"  BEST SAVED: {dest_best.name} ({best_rec[0]}) -> {best_rec[1]}", flush=True)
    return dest_best, best_rec[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--stages", type=int, default=80)
    ap.add_argument("--steps", type=int, default=55)
    ap.add_argument("--beta", type=float, default=2.0e-7)
    ap.add_argument("--tilt-frac", type=float, default=1.0)
    ap.add_argument("--warmup", type=int, default=60)
    ap.add_argument("--scout-only", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    M = np.load(UPSTREAM / "M.npy", mmap_mode="r")
    with np.load(args.ckpt, allow_pickle=False) as z:
        th = z["theta"].astype(np.float64).copy()
        w = z["w"].astype(np.float64).copy()
        act = z["active"].astype(bool).copy()
        edges = z["edges"].copy()

    nu = th.size
    n_locked0 = nu - int(act.sum())
    print(f"=== ANCHORED CPU RE-LOCK {args.tag} from {Path(args.ckpt).name}: locked={n_locked0}/{nu}, free={int(act.sum())} ===", flush=True)

    locker = AnchoredCPULocker(M, edges, th, w, act, beta=args.beta, tilt_frac=args.tilt_frac)
    m0 = locker.measure(full_chem=True)
    print(f"  Start: raw_e2={m0['raw_e2']:.6f}, corr_e2={m0['corr_e2']:.6f}, leff={m0['lambda_eff']:.5f}, gap={m0['E_gap']:.7f}", flush=True)

    if args.warmup > 0:
        tw = time.perf_counter()
        st_done = locker.solve(args.warmup)
        dt = time.perf_counter() - tw
        m_w = locker.measure(full_chem=True)
        print(
            f"  Warmup ({st_done} steps, {locker.evals} evals in {dt:.1f}s = {dt/max(1,locker.evals):.3f}s/eval): "
            f"raw_e2={m_w['raw_e2']:.6f}, corr_e2={m_w['corr_e2']:.6f}, leff={m_w['lambda_eff']:.5f}, "
            f"gain_corr={(m0['corr_e2']**2 - m_w['corr_e2']**2):+.3f} mHa^2, RSS={peak_rss()/1e6:.1f} MB",
            flush=True,
        )
    if args.scout_only:
        return

    counts = np.rint(np.geomspace(max(n_locked0 + 1, 15), nu, args.stages)).astype(int)
    for i in range(1, len(counts)):
        counts[i] = max(counts[i - 1] + 1, counts[i])
    counts[-1] = nu

    for st in range(1, args.stages + 1):
        target = int(counts[st - 1])
        locker.lock_stage(target, st)
        budget = args.steps if st < args.stages else max(120, args.steps * 2)
        locker.solve(budget)
        if st % 10 == 0 or st == 1 or st == args.stages:
            m_s = locker.measure(full_chem=(st % 20 == 0 or st == args.stages))
            extra = f", corr_e2={m_s['corr_e2']:.6f}, leff={m_s['lambda_eff']:.5f}" if "corr_e2" in m_s else ""
            print(
                f"  stage {st:3d}/{args.stages} locked={target:5d}/{nu} steps={locker.steps_done:5d} evals={locker.evals:5d} "
                f"[{time.perf_counter()-t0:6.1f}s]: raw_e2={m_s['raw_e2']:.6f}{extra}, RSS={peak_rss()/1e6:.1f} MB",
                flush=True,
            )
            np.savez(
                OUT_DIR / f"{args.out}_ckpt.npz",
                theta=locker.th,
                w=locker.w,
                active=locker.active,
                edges=edges,
                stage=st,
            )

    assert not locker.active.any()
    q2 = (np.rint(locker.th / STEP).astype(int) % 128).astype(np.uint8)
    w_final = locker.w.copy()
    del locker
    gc.collect()

    print(f"\n=== LOCK COMPLETE ({time.perf_counter()-t0:.1f}s) -> Finalizing 1-body + coupled (W, o) ===", flush=True)
    finalize_and_export(args.tag, q2, w_final, edges, M, args.out)
    print(f"ALL DONE in {time.perf_counter()-t0:.1f}s, Peak RSS = {peak_rss()/1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
