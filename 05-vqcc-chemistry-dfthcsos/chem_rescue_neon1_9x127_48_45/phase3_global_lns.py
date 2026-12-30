# SPDX-License-Identifier: Apache-2.0
"""Phase 3b: Multi-Operator Global Destroy-and-Repair LNS (All 9 Groups + All W!)
Uses the exact Matrix-Free A,B,C Gram Identity (~90ms/eval for ALL 9 groups, <400 MB RSS).
Operators:
  1) worst: unlock top-M angles by continuous release gain g_k^2 / (2*h_k) across all 9 groups.
  2) kick_flip: force-flip top-K worst angles by -sign(gt_k) and co-adapt M buffer angles + all W.
  3) row_lns: unlock ALL 75 angles of the top-R worst rows spread across all 9 groups + all W.
Saves best checkpoint immediately after every accepted improvement.
"""
import os
import sys
import gc
import math
import time
import argparse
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


def exact_schur_all(th, w, edges):
    r, b, c = w.shape
    cc, ss = np.cos(th), np.sin(th)
    u = np.zeros((r * b, N), dtype=np.float64)
    u[:, 0] = 1.0
    amp = np.empty_like(th)
    for k, (a, bb) in enumerate(edges):
        amp[:, k] = u[:, a]
        u[:, a], u[:, bb] = cc[:, k] * amp[:, k], ss[:, k] * amp[:, k]
    out = np.empty((r, b, K), dtype=np.float64)
    for ri in range(r):
        sl = slice(ri * b, (ri + 1) * b)
        a_eye = np.broadcast_to(np.eye(N), (b, N, N)).copy()
        Jmat = np.empty((b, K, N), dtype=np.float64)
        for k in range(K - 1, -1, -1):
            p, ch = edges[k]
            aa, bb = a_eye[:, p].copy(), a_eye[:, ch].copy()
            Jmat[:, k] = (cc[sl, k, None] * bb - ss[sl, k, None] * aa) * amp[sl, k, None]
            a_eye[:, p] = cc[sl, k, None] * aa + ss[sl, k, None] * bb
        s = schur_numpy(u[sl], w[ri], Jmat, block=16)
        out[ri] = np.maximum(0.0, s) * 0.25
    return out.reshape(r * b, K)


class LBFGSHistory:
    def __init__(self, m=16):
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
        self.s.append(s_vec.astype(np.float32))
        self.y.append(y_vec.astype(np.float32))
        self.rho.append(1.0 / sy)
        return True


class GlobalMatrixFreeLNS:
    def __init__(self, M, edges, th, w, beta=2.5e-7, tilt_frac=1.0):
        self.M = M
        self.edges = edges
        self.edges_i32 = np.ascontiguousarray(edges, dtype=np.int32)
        self.r, self.b, self.c = w.shape
        self.n = self.r * self.b
        self.nu = self.n * K
        self.th = th.astype(np.float64).copy()
        self.w = w.astype(np.float64).copy()
        self.active = np.zeros((self.n, K), dtype=bool)
        self.guide = np.zeros_like(self.th)
        self.beta = beta
        self.eps = 1e-4
        self.chem = Chemistry()
        self.tilt_alpha = float(tilt_frac * self.chem.tilt)
        self.d_vec = self.chem.d.copy()
        self.hist = LBFGSHistory(m=16)
        self.evals = 0
        self.E0_f32 = np.empty((D, D), dtype=np.float32, order="F")
        self.reanchor()

    def reanchor(self):
        u0, P0 = decode_proj(self.th, self.edges_i32)
        self.Y0 = np.ascontiguousarray((self.w.transpose(0, 2, 1) @ P0.reshape(self.r, self.b, D)).reshape(-1, D))
        del u0, P0
        E0_f64 = np.empty((D, D), dtype=np.float64, order="F")
        build_E_dsyrk(E0_f64, self.M, self.Y0, tilt_alpha=self.tilt_alpha, d_vec=self.d_vec)
        self.E0_norm2 = float(np.sum(E0_f64 * E0_f64))
        self.E0_f32[:] = E0_f64.astype(np.float32)
        del E0_f64
        self.C0 = self.Y0 @ self.Y0.T
        self.E0Y0 = blas.ssymm(1.0, self.E0_f32, self.Y0.astype(np.float32).T, side=0, lower=1).T.astype(np.float64)

    def join(self, th, w):
        return np.concatenate([th.ravel(), w.ravel()])

    def split(self, x):
        return x[: self.nu].reshape(self.n, K), x[self.nu :].reshape(self.r, self.b, self.c)

    def build_precond(self):
        u, _ = decode_proj(self.th, self.edges_i32)
        _, amp = chart_bwd(self.th, self.edges_i32, np.zeros_like(u))
        ur = u.reshape(self.r, self.b, N)
        Kmat = (ur @ ur.transpose(0, 2, 1)) ** 2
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
        u, P = decode_proj(th, self.edges_i32)
        P_r = P.reshape(self.r, self.b, D)
        Y = np.ascontiguousarray((w.transpose(0, 2, 1) @ P_r).reshape(-1, D))
        dY = Y - self.Y0
        A = dY @ dY.T
        B = dY @ self.Y0.T
        E0_dY = blas.ssymm(1.0, self.E0_f32, dY.astype(np.float32).T, side=0, lower=1).T.astype(np.float64)
        tr_SE0 = 2.0 * float(np.sum(self.E0Y0 * dY)) + float(np.sum(E0_dY * dY))
        norm_S2 = (
            2.0 * float(np.sum(A * self.C0))
            + 2.0 * float(np.sum(B * B.T))
            + 4.0 * float(np.sum(A * B))
            + float(np.sum(A * A))
        )
        err = self.E0_norm2 + 2.0 * tr_SE0 + norm_S2

        gY = self.E0Y0 + E0_dY + (A + B.T) @ Y + (self.C0 + B) @ dY
        gY_r = gY.reshape(self.r, self.c, D)
        gw = np.empty_like(w)
        gP = np.empty((self.r, self.b, D), dtype=np.float64)
        for ri in range(self.r):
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

    def eval_metrics(self, with_chem=False):
        from common import density, full, lambda_h2
        from chemistry import normalized, rotate
        u, P = decode_proj(self.th, self.edges_i32)
        P_r = P.reshape(self.r, self.b, D)
        Y = np.ascontiguousarray((self.w.transpose(0, 2, 1) @ P_r).reshape(-1, D))
        E_tmp = np.empty((D, D), dtype=np.float64, order="F")
        build_E_dsyrk(E_tmp, self.M, Y, tilt_alpha=0.0)
        raw_e2 = 1000.0 * math.sqrt(float(np.sum(E_tmp * E_tmp)))
        build_E_dsyrk(E_tmp, self.M, Y, tilt_alpha=self.tilt_alpha, d_vec=self.d_vec)
        tilt_e2 = 1000.0 * math.sqrt(float(np.sum(E_tmp * E_tmp)))
        corr_e2, leff = raw_e2, 0.0
        if with_chem:
            d = density(self.chem.base, lambda x: (Y @ x) @ Y, self.chem.d if self.chem.prev is None else self.chem.prev, n=400)
            self.chem.prev = d
            o = -(Y @ d).reshape(self.r, -1)
            vals = np.linalg.eigvalsh(self.chem.base - full(o.ravel() @ Y))
            fgap = self.chem.g0 - 2.0 * np.minimum(vals, 0.0).sum()
            wc, oc = self.w, o
            if fgap < 3.914912:
                dn = normalized(o)
                fac = math.sqrt(0.5 * float(np.sum(o * o)) / (3.914912 - fgap))
                wc = wc + (fac - 1.0) * (wc @ dn[..., None]) * dn[:, None, :]
                oc = oc / fac
            wc, oc = rotate(wc, oc, 60)
            Yc = np.ascontiguousarray((wc.transpose(0, 2, 1) @ P_r).reshape(-1, D))
            build_E_dsyrk(E_tmp, self.M, Yc, tilt_alpha=0.0)
            corr_e2 = 1000.0 * math.sqrt(float(np.sum(E_tmp * E_tmp)))
            vals = np.linalg.eigvalsh(self.chem.base - full(oc.ravel() @ Yc))
            lam = float(np.abs(vals).sum() + lambda_h2(wc, oc))
            gap = float(self.chem.g0 - 2.0 * np.minimum(vals, 0.0).sum() + 0.5 * np.sum(oc * oc))
            leff = math.sqrt(gap * (2.0 * lam - gap))
        del E_tmp, u, P, P_r, Y
        return raw_e2, tilt_e2, corr_e2, leff

    def solve(self, steps):
        self.hist.clear()
        self.reanchor()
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
            if k % 120 == 119:
                self.th, self.w = self.split(x)
                self.reanchor()
                self.build_precond()
                f, g = self.fg(x)
        self.th, self.w = self.split(x)
        return k + 1

    def score_angles(self):
        self.active[:] = True
        self.guide[:] = 0.0
        _, g = self.fg(self.join(self.th, self.w))
        gt = g[: self.nu].reshape(self.n, K)
        h = exact_schur_all(self.th, self.w, self.edges)
        self.active[:] = False
        score = (gt * gt) / np.maximum(2.0 * h, 1e-9 * h.max())
        return score, gt, h


def run_lns_round(eng, mode, n_unlock, stages, steps, k_kick=0, out_ckpt=None):
    raw0, tilt0, corr0, leff0 = eng.eval_metrics(with_chem=True)
    th_save, w_save = eng.th.copy(), eng.w.copy()
    score, gt, h_init = eng.score_angles()

    eng.active[:] = False
    if mode == "worst":
        ix_unlock = np.argpartition(-score.ravel(), n_unlock - 1)[:n_unlock]
        eng.active.ravel()[ix_unlock] = True
    elif mode == "kick_flip":
        # Pick top k_kick worst angles and force-flip them by -sign(gt), locking them in the new bin!
        # Unlock the next n_unlock worst angles as co-adaptation buffer!
        tot = k_kick + n_unlock
        ix_tot = np.argpartition(-score.ravel(), tot - 1)[:tot]
        order = ix_tot[np.argsort(-score.ravel()[ix_tot])]
        ix_kick = order[:k_kick]
        ix_buf = order[k_kick:]
        eng.th.ravel()[ix_kick] += np.where(gt.ravel()[ix_kick] > 0, -STEP, STEP)
        eng.active.ravel()[ix_buf] = True
    elif mode == "row_lns":
        # Unlock ALL 75 angles of top n_rows = n_unlock // 75 worst rows!
        n_rows = max(1, n_unlock // K)
        row_sc = score.sum(axis=1)
        top_r = np.argpartition(-row_sc, n_rows - 1)[:n_rows]
        eng.active[top_r, :] = True
        n_unlock = int(eng.active.sum())
    elif mode == "mid_stiff":
        h_cut = np.percentile(h_init.ravel(), 97.5)
        sc_m = np.where(h_init.ravel() <= h_cut, score.ravel(), -1.0)
        ix_unlock = np.argpartition(-sc_m, n_unlock - 1)[:n_unlock]
        eng.active.ravel()[ix_unlock] = True

    n_act = int(eng.active.sum())
    eng.guide[:] = 0.0
    t0 = time.perf_counter()
    eng.solve(max(35, steps))
    raw_c, tilt_c, _, _ = eng.eval_metrics(with_chem=False)
    print(
        f"  [LNS {mode} M={n_act} kick={k_kick}] start corr={corr0:.5f} tilt={tilt0:.5f} leff={leff0:.4f} -> "
        f"cont tilt={tilt_c:.5f} (gain={tilt0**2-tilt_c**2:+.3f} mHa^2) [{time.perf_counter()-t0:.1f}s]",
        flush=True,
    )

    counts = np.rint(np.geomspace(max(5, n_act // 120), n_act, stages)).astype(int)
    for i in range(1, stages):
        counts[i] = max(counts[i - 1] + 1, counts[i])
    counts[-1] = n_act
    already0 = eng.nu - n_act
    h_cached = None
    prev_amp2 = None

    for st in range(1, stages + 1):
        if h_cached is None or st % 6 == 1:
            h_cached = exact_schur_all(eng.th, eng.w, eng.edges)
            u_c, _ = decode_proj(eng.th, eng.edges_i32)
            _, amp = chart_bwd(eng.th, eng.edges_i32, np.zeros_like(u_c))
            prev_amp2 = amp * amp
        u_c, _ = decode_proj(eng.th, eng.edges_i32)
        _, amp = chart_bwd(eng.th, eng.edges_i32, np.zeros_like(u_c))
        h = h_cached * np.clip((amp * amp + 1e-15) / (prev_amp2 + 1e-15), 0.05, 20.0)
        v = eng.th / STEP
        qv = np.rint(v)
        priority = np.where(eng.active, h * np.maximum(0.005, 1.025 - 2.0 * np.abs(v - qv)) ** 0.67, -1.0)
        target_total = already0 + int(counts[st - 1])
        already_now = eng.nu - int(eng.active.sum())
        more = target_total - already_now
        if more > 0:
            ix = np.argpartition(-priority.ravel(), more - 1)[:more]
            eng.active.ravel()[ix] = False
            eng.th.ravel()[ix] = qv.ravel()[ix] * STEP
            cut_val = float(np.min(priority.ravel()[ix]))
        else:
            cut_val = 1e-20
        frac = counts[st - 1] / float(n_act)
        rate = min(0.10, max(0.002, 0.012 * (frac / 0.10) ** 0.74))
        eng.guide = rate * h * (h / np.maximum(h + cut_val, 1e-20)) ** 3 * eng.active
        eng.solve(steps if st < stages else max(60, steps * 2))
        if st % 8 == 0 or st == stages:
            rs, ts, _, _ = eng.eval_metrics(with_chem=False)
            print(f"    st {st:2d}/{stages} relocked={counts[st-1]:5d}/{n_act} [{time.perf_counter()-t0:5.1f}s]: raw={rs:.5f}, tilt={ts:.5f} (vs_start={tilt0**2-ts**2:+.4f} mHa^2)", flush=True)

    raw_e, tilt_e, corr_e, leff_e = eng.eval_metrics(with_chem=True)
    q_old = np.rint(th_save / STEP).astype(int) % 128
    q_new = np.rint(eng.th / STEP).astype(int) % 128
    flipped = int(np.sum(q_old != q_new))
    accepted = (tilt_e < tilt0 - 1e-6) and (leff_e <= 47.18)
    print(
        f"  -> END {mode}: flipped={flipped}, corr {corr0:.5f}->{corr_e:.5f}, tilt {tilt0:.5f}->{tilt_e:.5f} "
        f"(gain={tilt0**2-tilt_e**2:+.4f} mHa^2), leff={leff_e:.5f}, ACCEPT={accepted}, RSS={peak_rss()/1e6:.1f} MB",
        flush=True,
    )
    if accepted and out_ckpt is not None:
        np.savez(out_ckpt, theta=eng.th, w=eng.w, edges=eng.edges, corr_e2=corr_e, tilt_e2=tilt_e, leff=leff_e)
    elif not accepted:
        eng.th[:] = th_save
        eng.w[:] = w_save
        eng.reanchor()
    return accepted, corr_e, tilt_e, leff_e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(UPSTREAM / "exports" / "9_127_48_fit2.npz"))
    ap.add_argument("--beta", type=float, default=2.5e-7)
    ap.add_argument("--out", default="lns_9_127_48")
    args = ap.parse_args()

    t0 = time.perf_counter()
    M = np.load(UPSTREAM / "M.npy", mmap_mode="r")
    with np.load(args.src, allow_pickle=False) as z:
        q = z["angle_words"].copy()
        w = z["W"].astype(np.float64).copy()
        edges = z["tree_edges"].copy()
    th = q[N:].astype(np.float64) * STEP
    eng = GlobalMatrixFreeLNS(M, edges, th, w, beta=args.beta, tilt_frac=1.0)
    r0, t_init, c0, l0 = eng.eval_metrics(with_chem=True)
    print(f"INIT {Path(args.src).name}: raw={r0:.6f}, corr={c0:.6f}, tilt={t_init:.6f}, leff={l0:.5f}, beta={args.beta:.1e}, RSS={peak_rss()/1e6:.1f} MB", flush=True)

    out_ckpt = OUT_DIR / f"{args.out}_best.npz"
    # Test all 4 surgical LNS operators!
    run_lns_round(eng, "worst",     n_unlock=3000, stages=22, steps=22, out_ckpt=out_ckpt)
    run_lns_round(eng, "kick_flip", n_unlock=3500, stages=22, steps=22, k_kick=200, out_ckpt=out_ckpt)
    run_lns_round(eng, "row_lns",   n_unlock=4500, stages=22, steps=22, out_ckpt=out_ckpt)
    run_lns_round(eng, "mid_stiff", n_unlock=8000, stages=24, steps=22, out_ckpt=out_ckpt)
    print(f"ALL DONE in {time.perf_counter()-t0:.1f}s, Peak RSS = {peak_rss()/1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
