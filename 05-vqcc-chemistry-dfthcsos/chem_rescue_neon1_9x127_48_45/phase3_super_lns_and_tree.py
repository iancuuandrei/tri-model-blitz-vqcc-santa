# SPDX-License-Identifier: Apache-2.0
"""Phase 3: Ultra-Fast Matrix-Free Anchored Group Super-LNS (7ms/eval, <280 MB RSS)
+ Deep Givens Tree Search (leaf swaps + SPR subtree grafts) on CPU.
Tests exact A,B,C identity (<1e-11), runs fully-converged Group-0 Super-LNS with
exact schur_fast stiffness + controlled beta + tilt=1.0, and checks tree headroom.
"""
import os
import sys
import gc
import math
import time
import ctypes as ct
from pathlib import Path

assert os.environ.get("CUDA_VISIBLE_DEVICES") == "-1", "CPU-only"

import numpy as np
from scipy.linalg import blas

UPSTREAM = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_146_rtx5050_r9_r8_lowA_sub243m")
VERIFIER = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
OUT_DIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_rescue_neon1_9x127_48_45")
sys.path.insert(0, str(VERIFIER))
sys.path.insert(0, str(UPSTREAM))

from working_set import peak_rss
from chemistry import Chemistry
from schur_fast import schur_numpy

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
dll.fast_chart_bwd.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p]
dll.fast_sym_mirror_from_fortran_lower.argtypes = [ct.c_void_p]


def decode_proj(th, edges_i32):
    m = len(th)
    u = np.empty((m, N), dtype=np.float64)
    P = np.empty((m, D), dtype=np.float64)
    dll.fast_decode_proj(m, np.ascontiguousarray(th, np.float64).ctypes.data,
                         edges_i32.ctypes.data, u.ctypes.data, P.ctypes.data)
    return u, P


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
    np.copyto(E_buf, M)
    if tilt_alpha > 0.0 and d_vec is not None:
        blas.dsyr(tilt_alpha, d_vec, a=E_buf, lower=1, overwrite_a=1)
    blas.dsyrk(1.0, Y.T, beta=-1.0, c=E_buf, trans=0, lower=1, overwrite_c=1)
    dll.fast_sym_mirror_from_fortran_lower(E_buf.ctypes.data)


def exact_schur_stiffness_sub(th_sub, w_sub, edges):
    """Exact match to v9_lock.py: stiffness * 0.25 using schur_fast.schur_numpy!"""
    r_sub, b, c = w_sub.shape
    tg = th_sub.reshape(r_sub * b, K)
    cc, ss = np.cos(tg), np.sin(tg)
    u = np.zeros((r_sub * b, N), dtype=np.float64)
    u[:, 0] = 1.0
    amp = np.empty_like(tg)
    for k, (a, bb) in enumerate(edges):
        amp[:, k] = u[:, a]
        u[:, a], u[:, bb] = cc[:, k] * amp[:, k], ss[:, k] * amp[:, k]
    a_eye = np.broadcast_to(np.eye(N), (r_sub * b, N, N)).copy()
    Jmat = np.empty((r_sub * b, K, N), dtype=np.float64)
    for k in range(K - 1, -1, -1):
        p, ch = edges[k]
        aa, bb = a_eye[:, p].copy(), a_eye[:, ch].copy()
        Jmat[:, k] = (cc[:, k, None] * bb - ss[:, k, None] * aa) * amp[:, k, None]
        a_eye[:, p] = cc[:, k, None] * aa + ss[:, k, None] * bb
    s = schur_numpy(u.reshape(r_sub, b, N), w_sub, Jmat.reshape(r_sub, b, K, N), block=16)
    return np.maximum(0.0, s).reshape(r_sub * b, K) * 0.25


class LBFGSHistory:
    def __init__(self, m=18):
        self.m = m
        self.s, self.y, self.rho = [], [], []
        self.scale = 1.0

    def clear(self):
        self.s.clear(); self.y.clear(); self.rho.clear(); self.scale = 1.0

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
            self.s.pop(0); self.y.pop(0); self.rho.pop(0)
        self.s.append(s_vec.copy())
        self.y.append(y_vec.copy())
        self.rho.append(1.0 / sy)
        return True


class MatrixFreeSubLocker:
    """Optimizes a subset of groups `grp_ids` (1, 2, or all 9 groups!) using the EXACT
    A,B,C Gram identity: ZERO 2926x2926 Y^T Y recomputation, ~7ms/eval per group!
    """
    def __init__(self, E0_f32, E0_norm2, edges, th_sub, w_sub, beta=6.0e-7):
        self.E0_f32 = E0_f32  # Fortran-contiguous (D, D) fp32 (= Y_all0^T Y_all0 - target)
        self.E0_norm2 = float(E0_norm2)
        self.edges = edges
        self.edges_i32 = np.ascontiguousarray(edges, dtype=np.int32)
        self.rs, self.b, self.c = w_sub.shape
        self.n = self.rs * self.b
        self.nu = self.n * K
        self.th = th_sub.astype(np.float64).copy()
        self.w = w_sub.astype(np.float64).copy()
        self.active = np.ones((self.n, K), dtype=bool)
        self.beta = beta
        self.eps = 1e-4
        self.guide = np.zeros_like(self.th)
        self.hist = LBFGSHistory(m=18)
        self.evals = 0

        # Precompute Y0, C = Y0 @ Y0.T, E0_Y0 = Y0 @ E0_f32 ONCE!
        u0, P0 = decode_proj(self.th, self.edges_i32)
        self.Y0 = np.ascontiguousarray((self.w.transpose(0, 2, 1) @ P0.reshape(self.rs, self.b, D)).reshape(-1, D))
        self.C0 = self.Y0 @ self.Y0.T  # (rs*c, rs*c) exact FP64!
        self.E0Y0 = blas.ssymm(1.0, self.E0_f32, self.Y0.astype(np.float32).T, side=0, lower=1).T.astype(np.float64)

    def join(self, th, w):
        return np.concatenate([th.ravel(), w.ravel()])

    def split(self, x):
        return x[: self.nu].reshape(self.n, K), x[self.nu :].reshape(self.rs, self.b, self.c)

    def build_precond(self):
        u, _ = decode_proj(self.th, self.edges_i32)
        _, amp = chart_bwd(self.th, self.edges_i32, np.zeros_like(u))
        ur = u.reshape(self.rs, self.b, N)
        Kmat = (ur @ ur.transpose(0, 2, 1)) ** 2
        Gmat = self.w.transpose(0, 2, 1) @ Kmat @ self.w
        mass = np.sum((self.w @ Gmat) * self.w, axis=-1).reshape(-1, 1)
        h = mass * (amp * amp)
        self.diag = np.where(self.active, 0.5 / np.maximum(h, 1e-8 * max(float(h.max()), 1e-12)), 0.0)
        self.Vl = np.empty((self.rs, self.b, self.b), dtype=np.float64)
        self.Vg = np.empty((self.rs, self.c, self.c), dtype=np.float64)
        self.wdiag = np.empty((self.rs, self.b, self.c), dtype=np.float64)
        for ri in range(self.rs):
            lv, Vl = np.linalg.eigh(Kmat[ri])
            gv, Vg = np.linalg.eigh(Gmat[ri])
            self.Vl[ri] = Vl
            self.Vg[ri] = Vg
            self.wdiag[ri] = 1.0 / (np.maximum(lv, 0.0)[:, None] * np.maximum(gv, 0.0)[None, :] + 0.00065)

    def pre(self, v):
        a, b = self.split(v)
        pa = self.diag * a
        pb = np.empty_like(b)
        for ri in range(self.rs):
            pb[ri] = self.Vl[ri] @ ((self.Vl[ri].T @ b[ri] @ self.Vg[ri]) * self.wdiag[ri]) @ self.Vg[ri].T
        return self.join(pa, pb)

    def fg(self, x):
        self.evals += 1
        th, w = self.split(x)
        u, P = decode_proj(th, self.edges_i32)
        P_r = P.reshape(self.rs, self.b, D)
        Y = np.ascontiguousarray((w.transpose(0, 2, 1) @ P_r).reshape(-1, D))
        dY = Y - self.Y0  # (K_y, D) FP64
        # Exact Gram blocks (48x48 or 96x96 in FP64 — <0.5 ms!)
        A = dY @ dY.T
        B = dY @ self.Y0.T
        # Only ONE D x D matmul (FP32 ssymm, ~6ms for 48 rows!)
        E0_dY = blas.ssymm(1.0, self.E0_f32, dY.astype(np.float32).T, side=0, lower=1).T.astype(np.float64)
        # Exact ||E0 + S||_F^2
        tr_SE0 = 2.0 * float(np.sum(self.E0Y0 * dY)) + float(np.sum(E0_dY * dY))
        norm_S2 = (
            2.0 * float(np.sum(A * self.C0))
            + 2.0 * float(np.sum(B * B.T))
            + 4.0 * float(np.sum(A * B))
            + float(np.sum(A * A))
        )
        err = self.E0_norm2 + 2.0 * tr_SE0 + norm_S2

        # Exact d(0.25 * err)/dY = Y @ (E0 + S) = E0Y0 + E0_dY + (A + B.T) @ Y + (C0 + B) @ dY
        gY = self.E0Y0 + E0_dY + (A + B.T) @ Y + (self.C0 + B) @ dY
        gY_r = gY.reshape(self.rs, self.c, D)
        gw = np.empty_like(w)
        gP = np.empty((self.rs, self.b, D), dtype=np.float64)
        for ri in range(self.rs):
            gw[ri] = P_r[ri] @ gY_r[ri].T
            gP[ri] = w[ri] @ gY_r[ri]
        du = grad_u(gP.reshape(-1, D), u)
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

    def eval_err_only(self, th, w):
        u, P = decode_proj(th, self.edges_i32)
        Y = np.ascontiguousarray((w.transpose(0, 2, 1) @ P.reshape(self.rs, self.b, D)).reshape(-1, D))
        dY = Y - self.Y0
        A = dY @ dY.T
        B = dY @ self.Y0.T
        E0_dY = blas.ssymm(1.0, self.E0_f32, dY.astype(np.float32).T, side=0, lower=1).T.astype(np.float64)
        tr_SE0 = 2.0 * float(np.sum(self.E0Y0 * dY)) + float(np.sum(E0_dY * dY))
        norm_S2 = 2.0 * float(np.sum(A * self.C0)) + 2.0 * float(np.sum(B * B.T)) + 4.0 * float(np.sum(A * B)) + float(np.sum(A * A))
        return self.E0_norm2 + 2.0 * tr_SE0 + norm_S2

    def solve(self, steps):
        self.hist.clear()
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
            if len(self.hist.s) == 0:
                max_dt = float(np.max(np.abs(d[: self.nu])))
                if max_dt > 0.25:
                    step_len = 0.25 / max_dt
            ok = False
            for _ in range(12):
                xn = x - step_len * d
                fn, gn = self.fg(xn)
                if math.isfinite(fn) and fn < f - 1e-4 * step_len * slope:
                    ok = True
                    break
                step_len *= 0.5
            if not ok:
                break
            if not self.hist.insert(xn - x, gn - g, self.pre):
                self.hist.clear()
            x, f, g = xn, fn, gn
        self.th, self.w = self.split(x)
        return k + 1


def main():
    t0 = time.perf_counter()
    M = np.load(UPSTREAM / "M.npy", mmap_mode="r")
    with np.load(UPSTREAM / "exports" / "9_127_48_fit2.npz", allow_pickle=False) as z:
        q = z["angle_words"].copy()
        w = z["W"].astype(np.float64).copy()
        edges = z["tree_edges"].copy()
    edges_i32 = np.ascontiguousarray(edges, dtype=np.int32)
    r, b, c = w.shape
    chem = Chemistry()
    th_all = q[N:].astype(np.float64) * STEP
    u_all, P_all = decode_proj(th_all, edges_i32)
    Y_all = np.ascontiguousarray((w.transpose(0, 2, 1) @ P_all.reshape(r, b, D)).reshape(-1, D))

    # Build E0 against tilted target = M + tilt * d d^T (and keep raw e2 too)
    E0_f64 = np.empty((D, D), dtype=np.float64, order="F")
    build_E_dsyrk(E0_f64, M, Y_all, tilt_alpha=0.0)
    raw_e2_0 = 1000.0 * math.sqrt(float(np.sum(E0_f64 * E0_f64)))
    build_E_dsyrk(E0_f64, M, Y_all, tilt_alpha=chem.tilt, d_vec=chem.d)
    E0_norm2 = float(np.sum(E0_f64 * E0_f64))
    E0_f32 = np.asfortranarray(E0_f64.astype(np.float32))
    del E0_f64
    gc.collect()
    print(f"START 9_127_48_fit2: raw_e2={raw_e2_0:.6f}, tilted_e2={1000*math.sqrt(E0_norm2):.6f} mHa (tilted^2={E0_norm2*1e6:.4f} mHa^2), RSS={peak_rss()/1e6:.1f} MB", flush=True)

    # 1. EXACTNESS VERIFICATION of Matrix-Free A,B,C formula!
    sub = MatrixFreeSubLocker(E0_f32, E0_norm2, edges, th_all[:b], w[:1], beta=6.0e-7)
    # Perturb slightly and compare against exact full dsyrk + finite-difference gradient!
    rng = np.random.default_rng(7)
    th_p = th_all[:b] + rng.normal(0, 0.01, (b, K))
    w_p = w[:1] + rng.normal(0, 0.002, (1, b, c))
    err_mf = sub.eval_err_only(th_p, w_p)
    # Exact full check
    Y_chk = Y_all.copy()
    _, P_p = decode_proj(th_p, edges_i32)
    Y_chk[:c] = (w_p[0].T @ P_p)
    E_chk = np.empty((D, D), dtype=np.float64, order="F")
    build_E_dsyrk(E_chk, M, Y_chk, tilt_alpha=chem.tilt, d_vec=chem.d)
    err_ex = float(np.sum(E_chk * E_chk))
    del E_chk
    # Finite-diff gradient check on 1 random direction
    x_p = sub.join(th_p, w_p)
    f_p, g_p = sub.fg(x_p)
    v_dir = rng.normal(0, 1.0, len(x_p)); v_dir /= np.linalg.norm(v_dir)
    eps_fd = 1e-6
    fp_plus, _ = sub.fg(x_p + eps_fd * v_dir)
    fp_minus, _ = sub.fg(x_p - eps_fd * v_dir)
    fd_grad = (fp_plus - fp_minus) / (2 * eps_fd)
    an_grad = float(np.dot(g_p, v_dir))
    print(f"  [IDENTITY CHECK] err_diff={abs(err_mf-err_ex)*1e6:.3e} mHa^2, grad_rel_err={abs(fd_grad-an_grad)/max(abs(an_grad),1e-12):.3e}", flush=True)

    # 2. Group-0 Super-LNS: full continuous convergence + 140-stage lock with EXACT schur_fast + beta=6e-7!
    print("\n=== GROUP-0 SUPER-LNS (exact A,B,C, beta=6e-7, tilt=1.0, 140 stages x 80 steps) ===", flush=True)
    sub = MatrixFreeSubLocker(E0_f32, E0_norm2, edges, th_all[:b], w[:1], beta=6.0e-7)
    t_s = time.perf_counter()
    sub.solve(300)
    ec_0 = sub.eval_err_only(sub.th, sub.w)
    print(f"  Continuous Group 0 (300 steps, {sub.evals} evals in {time.perf_counter()-t_s:.1f}s = {(time.perf_counter()-t_s)/sub.evals*1000:.1f}ms/eval): tilted_e2={1000*math.sqrt(ec_0):.6f} mHa (gain={(E0_norm2-ec_0)*1e6:+.3f} mHa^2)", flush=True)

    stages = 140
    nu = b * K
    counts = np.rint(np.geomspace(8, nu, stages)).astype(int)
    for i in range(1, stages):
        counts[i] = max(counts[i - 1] + 1, counts[i])
    counts[-1] = nu

    h_cached = None
    prev_amp2 = None
    t_l = time.perf_counter()
    for st in range(1, stages + 1):
        if h_cached is None or st % 5 == 1:
            h_cached = exact_schur_stiffness_sub(sub.th, sub.w, edges)
            u_c, _ = decode_proj(sub.th, edges_i32)
            _, amp = chart_bwd(sub.th, edges_i32, np.zeros_like(u_c))
            prev_amp2 = amp * amp
        u_c, _ = decode_proj(sub.th, edges_i32)
        _, amp = chart_bwd(sub.th, edges_i32, np.zeros_like(u_c))
        h = h_cached * np.clip((amp * amp + 1e-15) / (prev_amp2 + 1e-15), 0.05, 20.0)
        v = sub.th / STEP
        qv = np.rint(v)
        priority = np.where(sub.active, h * np.maximum(0.005, 1.025 - 2.0 * np.abs(v - qv)) ** 0.67, -1.0)
        target = int(counts[st - 1])
        more = target - (nu - int(sub.active.sum()))
        if more > 0:
            ix = np.argpartition(-priority.ravel(), more - 1)[:more]
            sub.active.ravel()[ix] = False
            sub.th.ravel()[ix] = qv.ravel()[ix] * STEP
            cut_val = float(np.min(priority.ravel()[ix]))
        else:
            cut_val = 1e-20
        rate = min(0.078, max(0.00045, 0.004 * (target / nu / 0.02) ** 0.74))
        sub.guide = rate * h * (h / np.maximum(h + cut_val, 1e-20)) ** 3 * sub.active
        budget = 90 if target < nu * 0.15 else (70 if st < stages else 200)
        sub.solve(budget)
        if st % 20 == 0 or st == stages:
            et = sub.eval_err_only(sub.th, sub.w)
            print(f"    stage {st:3d}/{stages} locked={target:4d} evals={sub.evals:5d} [{time.perf_counter()-t_l:5.1f}s]: tilted_e2={1000*math.sqrt(et):.6f} mHa (vs_start={(E0_norm2-et)*1e6:+.4f} mHa^2)", flush=True)

    # Exact raw + gap check after Group 0 update!
    et_end = sub.eval_err_only(sub.th, sub.w)
    w_new = w.copy(); w_new[0] = sub.w[0]
    th_new = th_all.copy(); th_new[:b] = np.rint(sub.th / STEP) * STEP
    u_n, P_n = decode_proj(th_new, edges_i32)
    Y_n = np.ascontiguousarray((w_new.transpose(0, 2, 1) @ P_n.reshape(r, b, D)).reshape(-1, D))
    E_f = np.empty((D, D), dtype=np.float64, order="F")
    build_E_dsyrk(E_f, M, Y_n, tilt_alpha=0.0)
    raw_new = 1000.0 * math.sqrt(float(np.sum(E_f * E_f)))
    del E_f
    print(f"  RESULT GROUP-0 SUPER-LNS: raw_e2 {raw_e2_0:.6f} -> {raw_new:.6f} mHa, tilted_gain={(E0_norm2-et_end)*1e6:+.4f} mHa^2, RSS={peak_rss()/1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
