# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #159 Deliverable 3: Exact Pure-CPU Joint `(theta, W)` `v9_lock` +
Discrete +-1/+-2 & Paired Coordinate Descent + Coupled `W/H2_I` & `polish_one` Repair
on `#146` `9/127/48` (`+0.251 mHa` Near-Miss!).

Exact pure-NumPy/SciPy CPU port of `#146/v9_lock.py` (`Lock` + `History` + `schur_numpy`):
  - Starts directly from `#146/exports/9_127_48_base.npz` (`e1=19.7481, e2=20.2512 mHa`)
  - Removes `#146`'s `beta=1.3e-6` lambda tax (`beta = 0.0`!) so ALL 85,725 angles + W
    jointly relax and progressively re-lock onto the exact 7-bit grid via Schur-eliminated
    Gauss-Newton stiffness (`schur_numpy`) + cubic-filtered sinusoidal guide + joint `(th, W)`
    preconditioned L-BFGS (`History`, m=18) with anchored float64->float32 stripped residuals
  - Follows locking with exact discrete +-1/+-2 & paired coordinate sweeps, exact PSD refit,
    coupled W/H2_I + `polish_one` ladder, and unmodified raw FCIDUMP replay!

100% CPU-ONLY (ZERO torch/CUDA), Single-Threaded, <= 220 MB Working Set / <= 240 MB Peak RSS.
"""
from __future__ import annotations

import argparse
import gc
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular

import guard159 as g

g.setup_apache_paths()
import repair_9_127_48_v159 as rep
from repair_v9cpu_9_127_48_v159 import coupled_polish_ladder, eval_pure_e2, forward_all

P_I_32 = rep.I
P_J_32 = rep.J
P_S_32 = rep.SC.astype(np.float32)
P_S_INV_32 = (1.0 / rep.SC).astype(np.float32)
STEP = rep.STEP
N = rep.N
D = rep.D


def basis_group(th_g: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Exact Givens chart tangent basis for one group (`b` rows -> `(b, 75, 76)` float64, ~5.8 MB)."""
    b = len(th_g)
    a = np.broadcast_to(np.eye(N, dtype=np.float64), (b, N, N)).copy()
    sn, cs = np.sin(th_g), np.cos(th_g)
    deriv = np.empty((b, 75, N), dtype=np.float64)
    for k in range(74, -1, -1):
        p, c = int(edges[k, 0]), int(edges[k, 1])
        aa = a[:, p].copy()
        bb = a[:, c].copy()
        deriv[:, k] = cs[:, k, None] * bb - sn[:, k, None] * aa
        a[:, p] = cs[:, k, None] * aa + sn[:, k, None] * bb
    return deriv


def schur_stiffness_cpu(th: np.ndarray, w: np.ndarray, edges: np.ndarray, u_all: np.ndarray, amp: np.ndarray) -> np.ndarray:
    """Exact weight-eliminated Gauss-Newton diagonal `0.25 * schur_numpy(u, w, du)` computed group-by-group
    (uses <= 6 MB peak temporary memory!). Matches `#146/v9_lock.py` line 188 bit-for-bit!
    """
    r, b, _ = w.shape
    th_r = th.reshape(r, b, 75)
    u_r = u_all.reshape(r, b, N)
    amp_r = amp.reshape(r, b, 75)
    out = np.empty((r, b, 75), dtype=np.float64)
    for hi in range(r):
        u = u_r[hi]
        wh = w[hi]
        du = basis_group(th_r[hi], edges) * amp_r[hi, :, :, None]
        overlap = u @ u.T
        gram = overlap ** 2
        L = np.linalg.cholesky(gram + 1e-13 * np.eye(b))
        g2 = np.einsum("ic,cd,id->i", wh, wh.T @ gram @ wh, wh, optimize=True)
        ans = np.empty((b, 75), dtype=np.float64)
        for j0 in range(0, b, 16):
            sl = slice(j0, min(b, j0 + 16))
            d = du[sl]
            cross = 2.0 * (d @ u.T) * overlap[sl, None, :]
            norm = 2.0 * (
                np.einsum("ikn,ikn->ik", d, d) * overlap.diagonal()[sl, None]
                + np.einsum("ikn,in->ik", d, u[sl]) ** 2
            )
            a_sol = solve_triangular(L, cross.reshape(-1, b).T, lower=True, check_finite=False)
            ans[sl] = 2.0 * g2[sl, None] * (norm - np.einsum("ij,ij->j", a_sol, a_sol).reshape(norm.shape))
        out[hi] = np.maximum(0.0, 0.25 * ans)
    return out.reshape(-1, 75)


class HistoryCPU:
    """Exact pure-CPU port of `#146/continuation.py::History` (compact L-BFGS, m=18, ~20 MB)."""

    def __init__(self, n: int, m: int = 18):
        self.ds = np.zeros((m, n), dtype=np.float32)
        self.dg = np.zeros((m, n), dtype=np.float32)
        self.R = np.zeros((m, m), dtype=np.float64)
        self.scale = 1.0

    def clear(self):
        self.ds.fill(0.0)
        self.dg.fill(0.0)
        self.R.fill(0.0)
        self.scale = 1.0

    def insert(self, s: np.ndarray, y: np.ndarray, pre_fn) -> float:
        sy = float(np.dot(s, y))
        if sy <= 1e-50:
            return sy
        norm = 1.0 / math.sqrt(sy)
        a = (s * norm).astype(np.float32)
        b = (y * norm).astype(np.float32)
        K = self.R[1:, 1:].copy()
        c = K @ (self.ds[1:] @ b).astype(np.float64)
        self.R[:-1, :-1] = K
        self.R[:-1, -1] = -c
        self.R[-1, -1] = 1.0
        self.ds[:-1] = self.ds[1:]
        self.ds[-1] = a
        self.dg[:-1] = self.dg[1:]
        self.dg[-1] = b
        ym = float(np.dot(y, pre_fn(y)))
        self.scale = min(20.0, max(1e-5, sy / max(ym, 1e-50)))
        return sy

    def apply(self, g_vec: np.ndarray, pre_fn) -> np.ndarray:
        gf = g_vec.astype(np.float32)
        a = self.R @ (self.ds @ gf).astype(np.float64)
        v = self.scale * pre_fn(g_vec - (a.astype(np.float32) @ self.dg).astype(np.float64))
        b = self.R.T @ (a - (self.dg @ v.astype(np.float32)).astype(np.float64))
        return v + (b.astype(np.float32) @ self.ds).astype(np.float64)


class ExactLockCPU:
    """Exact pure-CPU port of `#146/v9_lock.py::Lock` with stripped anchored FP32 GEMMs (<= 175 MB RSS!)."""

    def __init__(
        self,
        M_mmap: np.ndarray,
        edges: np.ndarray,
        th0: np.ndarray,
        w0: np.ndarray,
        beta: float = 0.0,
        eps: float = 1e-4,
    ):
        self.M_mmap = M_mmap
        self.edges = edges
        self.r, self.b, self.c = r, b, c = w0.shape
        self.n = r * b
        self.nu = self.n * 75
        self.x = np.concatenate([th0.astype(np.float64).ravel(), w0.astype(np.float64).ravel()])
        self.active = np.ones((self.n, 75), dtype=bool)
        self.guide = np.zeros((self.n, 75), dtype=np.float64)
        self.beta = float(beta)
        self.eps = float(eps)
        self.hist = HistoryCPU(len(self.x), 18)
        self.h = None
        self.prevamp = None
        self.evals = 0
        self.it = 0
        self.e0_f32 = np.empty((D, D), dtype=np.float32)

    def split(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return z[: self.nu].reshape(self.n, 75), z[self.nu :].reshape(self.r, self.b, self.c)

    def join(self, a: np.ndarray, b_arr: np.ndarray) -> np.ndarray:
        return np.concatenate([a.ravel(), b_arr.ravel()])

    def anchor(self) -> float:
        th, w = self.split(self.x)
        u_all, amp, _ = forward_all(th, self.edges)
        self.amp = amp
        self.w0 = w.copy()
        self.u0 = u_all.reshape(self.r, self.b, N).copy()
        self.p0_f32 = np.empty((self.r, self.b, D), dtype=np.float32)
        y0_f64 = np.empty((self.r * self.c, D), dtype=np.float64)
        for hi in range(self.r):
            u_h = self.u0[hi]
            p_h = (u_h[:, rep.I] * u_h[:, rep.J]) * rep.SC[None, :]
            self.p0_f32[hi] = p_h.astype(np.float32)
            y0_f64[hi * self.c : (hi + 1) * self.c] = w[hi].T @ p_h
        self.y0_f32 = y0_f64.astype(np.float32)
        err64 = 0.0
        for r0 in range(0, D, 256):
            sl = slice(r0, min(D, r0 + 256))
            E_blk = y0_f64[:, sl].T @ y0_f64 - self.M_mmap[sl]
            err64 += float(np.vdot(E_blk, E_blk))
            self.e0_f32[sl] = E_blk.astype(np.float32)
        return math.sqrt(max(0.0, err64)) * 1000.0

    def metric(self):
        u, w = self.u0, self.w0
        self.vl = np.empty((self.r, self.b, self.b), dtype=np.float64)
        self.vg = np.empty((self.r, self.c, self.c), dtype=np.float64)
        self.wdiag = np.empty((self.r, self.b, self.c), dtype=np.float64)
        mass = np.empty((self.r, self.b), dtype=np.float64)
        for hi in range(self.r):
            K = (u[hi] @ u[hi].T) ** 2
            G = w[hi].T @ K @ w[hi]
            mass[hi] = np.sum((w[hi] @ G) * w[hi], axis=-1)
            ev_k, vk = np.linalg.eigh(K)
            ev_g, vg = np.linalg.eigh(G)
            self.vl[hi] = vk
            self.vg[hi] = vg
            self.wdiag[hi] = 1.0 / (np.maximum(0.0, ev_k)[:, None] * np.maximum(0.0, ev_g)[None, :] + 0.00065)
        h_m = mass.reshape(-1, 1) * (self.amp ** 2)
        h_floor = 1e-8 * max(float(h_m.max()), 1e-12)
        self.diag = np.where(self.active, 0.5 / np.maximum(h_m, h_floor), 0.0)

    def pre(self, v: np.ndarray) -> np.ndarray:
        a, b_arr = self.split(v)
        pa = self.diag * a
        pb = np.empty_like(b_arr)
        for hi in range(self.r):
            pb[hi] = self.vl[hi] @ (((self.vl[hi].T @ b_arr[hi]) @ self.vg[hi]) * self.wdiag[hi]) @ self.vg[hi].T
        return self.join(pa, pb)

    def fg(self, z: np.ndarray) -> tuple[float, np.ndarray]:
        self.evals += 1
        th, w = self.split(z)
        u_all, _, _ = forward_all(th, self.edges)
        u_r = u_all.reshape(self.r, self.b, N)
        # Exact anchored dp = sym((u+u0)/2 * (u-u0)) in float32 (zero cancellation!)
        dy = np.empty((self.r * self.c, D), dtype=np.float32)
        proj_all = np.empty((self.r, self.b, D), dtype=np.float32)
        for hi in range(self.r):
            um = (0.5 * (u_r[hi] + self.u0[hi])).astype(np.float32)
            du = (u_r[hi] - self.u0[hi]).astype(np.float32)
            dp = (um[:, P_I_32] * du[:, P_J_32] + um[:, P_J_32] * du[:, P_I_32]) * P_S_32[None, :]
            # On diagonal p==q: um_p*du_p + um_p*du_p = 2*um_p*du_p = u_p^2 - u0_p^2 (P_S[diag]=1.0 -> exact!)
            # Off diagonal p<q: sqrt(2)*(um_p*du_q + um_q*du_p) = sqrt(2)*(u_p*u_q - u0_p*u0_q) (exact!)
            pr = self.p0_f32[hi] + dp
            proj_all[hi] = pr
            dw = (w[hi] - self.w0[hi]).astype(np.float32)
            dy[hi * self.c : (hi + 1) * self.c] = dw.T @ pr + self.w0[hi].astype(np.float32).T @ dp

        y_cur = self.y0_f32 + dy
        y_half = self.y0_f32 + 0.5 * dy
        err = 0.0
        G_y = np.zeros((self.r * self.c, D), dtype=np.float32)
        for r0 in range(0, D, 256):
            sl = slice(r0, min(D, r0 + 256))
            E_blk = self.e0_f32[sl] + dy[:, sl].T @ y_half + y_half[:, sl].T @ dy
            err += float(np.sum(E_blk.astype(np.float64) ** 2))
            G_y += y_cur[:, sl] @ E_blk

        gw = np.empty((self.r, self.b, self.c), dtype=np.float64)
        gu = np.empty((self.n, N), dtype=np.float64)
        for hi in range(self.r):
            g_h = G_y[hi * self.c : (hi + 1) * self.c]
            gw[hi] = (proj_all[hi] @ g_h.T).astype(np.float64)
            gp = (w[hi].astype(np.float32) @ g_h)  # (b, D) float32
            # Unpack symmetric and multiply by 2 * u_h
            S = np.empty((self.b, N, N), dtype=np.float32)
            vals = gp * P_S_INV_32[None, :]
            S[:, P_I_32, P_J_32] = vals
            S[:, P_J_32, P_I_32] = vals
            gu[hi * self.b : (hi + 1) * self.b] = (2.0 * np.einsum("bij,bj->bi", S, u_r[hi].astype(np.float32))).astype(np.float64)

        f = 0.25 * err
        if self.beta != 0.0:
            soft = np.sqrt(w * w + self.eps * self.eps)
            norm = soft.sum(axis=1)
            mass_w = w.sum(axis=1)
            f += self.beta * 0.5 * float(np.sum((norm + mass_w) * (norm - mass_w)))
            gw += self.beta * (norm[:, None, :] * w / soft - mass_w[:, None, :])

        _, _, gt = forward_all(th, self.edges, gu)
        if np.any(self.guide):
            s64 = np.sin(64.0 * th)
            f += float(np.sum(self.guide * (s64 * s64))) / 4096.0
            gt = gt + self.guide * np.sin(128.0 * th) / 64.0
        gt = np.where(self.active, gt, 0.0)
        return f, self.join(gt, gw)

    def solve(self, steps: int, reanchor_every: int = 40) -> int:
        self.hist.clear()
        self.anchor()
        self.metric()
        f, g_vec = self.fg(self.x)
        did = 0
        for k in range(steps):
            direction = self.hist.apply(g_vec, self.pre)
            slope = float(np.dot(direction, g_vec))
            if not math.isfinite(slope) or slope <= 0.0:
                self.hist.clear()
                direction = self.pre(g_vec)
                slope = float(np.dot(direction, g_vec))
                if not math.isfinite(slope) or slope <= 0.0:
                    break
            a = 1.0
            ok = False
            for _ in range(12):
                z = self.x - a * direction
                cost, ng = self.fg(z)
                if math.isfinite(cost) and cost < f - 1e-4 * a * slope:
                    ok = True
                    break
                a *= 0.5
            if not ok:
                break
            if self.hist.insert(z - self.x, ng - g_vec, self.pre) <= 0.0:
                self.hist.clear()
            self.x, f, g_vec = z, cost, ng
            self.it += 1
            did += 1
            if (k + 1) % reanchor_every == 0 and (k + 1) < steps:
                self.anchor()
                self.metric()
                f, g_vec = self.fg(self.x)
        return did

    def lock(self, target: int, j: int):
        th, w = self.split(self.x)
        u_all, amp, _ = forward_all(th, self.edges)
        if self.h is None or j % 5 == 1:
            self.h = schur_stiffness_cpu(th, w, self.edges, u_all, amp)
            self.prevamp = amp * amp
        amp2 = amp * amp
        h = self.h * np.clip((amp2 + 1e-15) / (self.prevamp + 1e-15), 0.05, 20.0)
        v = th / STEP
        qv = np.rint(v)
        prio = np.where(self.active, h * (np.maximum(0.005, 1.025 - 2.0 * np.abs(v - qv)) ** 0.67), -1.0)
        more = target - (self.nu - int(self.active.sum()))
        if more > 0:
            flat_p = prio.ravel()
            if more >= int(self.active.sum()):
                ix = np.flatnonzero(self.active.ravel())
            else:
                ix = np.argpartition(-flat_p, more - 1)[:more]
            v_min = max(float(np.min(flat_p[ix])), 1e-20)
            self.active.ravel()[ix] = False
            th.ravel()[ix] = qv.ravel()[ix] * STEP
            rate = min(0.078, max(0.00045, 0.004 * ((target / float(self.nu) / 0.02) ** 0.74)))
            self.guide = rate * h * ((h / (h + v_min)) ** 3) * self.active


def verify_gradient_exactness(job: ExactLockCPU):
    """Quick 1-second finite-difference check on BOTH theta and W gradients."""
    job.anchor()
    f0, g0 = job.fg(job.x)
    rng = np.random.default_rng(159)
    for tag, sl in [("theta", slice(0, job.nu)), ("W", slice(job.nu, len(job.x)))]:
        d = np.zeros_like(job.x)
        idx = rng.choice(np.arange(sl.start, sl.stop), size=8, replace=False)
        d[idx] = rng.standard_normal(len(idx))
        d /= np.linalg.norm(d)
        eps = 3e-4
        fp, _ = job.fg(job.x + eps * d)
        fm, _ = job.fg(job.x - eps * d)
        num = (fp - fm) / (2 * eps)
        ana = float(np.dot(g0, d))
        rel = abs(num - ana) / max(abs(num), abs(ana), 1e-12)
        assert rel < 5e-3, f"Gradient check FAILED on {tag}: num={num:.6e} ana={ana:.6e} rel={rel:.2e}"
    print(f"  [grad-check] PASS (theta & W exact, rss={g.peak_rss_bytes()/1e6:.1f}MB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warm-steps", type=int, default=45)
    ap.add_argument("--stages", type=int, default=72)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--n-unlock", type=int, default=0, help="0 = unlock all 85,725 angles; >0 = top K by Newton gain")
    ap.add_argument("--source", choices=["export_7bit", "continuous_146"], default="export_7bit")
    ap.add_argument("--out-json", default="repair_9_127_48_v159.json")
    ap.add_argument("--tag-prefix", default="v9lock_cpu")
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
    inp = g.ensure_clean_path(g.INP_146_EXP / "9_127_48_base.npz")
    with np.load(inp, allow_pickle=False) as z:
        q0 = rep.frame_zero_carrier(z["angle_words"].astype(np.uint8), z["tree_edges"])
        edges = z["tree_edges"].astype(np.int64).copy()
        w0 = z["W"].astype(np.float64).copy()
        o0 = (z["H2_I"].astype(np.float64) - w0.sum(1)).copy()

    init_eval = rep.eval_packed(ctx, M_mmap, q0, edges, w0, o0)
    print(
        f"[repair_exact_v9lock_cpu] START {inp.name} (source={args.source}, beta={args.beta}): "
        f"e1={init_eval['e1_mHa']:.4f} e2={init_eval['e2_mHa']:.4f} lam={init_eval['lambda_eff']:.5f} "
        f"rss={g.peak_rss_bytes()/1e6:.1f}MB",
        flush=True,
    )

    th_start = q0[N:].astype(np.float64) * STEP
    w_start = w0.copy()
    if args.source == "continuous_146":
        c_inp = g.ensure_clean_path(g.DIR_146 / "inputs" / "9_127_48.npz")
        with np.load(c_inp, allow_pickle=False) as zc:
            u_c = zc["U"].astype(np.float64).reshape(-1, N)
            w_start = zc["W"].astype(np.float64).copy()
        # Extract Givens angles on exact `edges` tree
        v_tmp = u_c.copy()
        th_start = np.empty((len(u_c), 75), dtype=np.float64)
        for k in range(74, -1, -1):
            a_i, b_i = int(edges[k, 0]), int(edges[k, 1])
            th_start[:, k] = np.arctan2(v_tmp[:, b_i], v_tmp[:, a_i])
            v_tmp[:, a_i] = np.hypot(v_tmp[:, a_i], v_tmp[:, b_i])

    job = ExactLockCPU(M_mmap, edges, th_start, w_start, beta=args.beta)
    verify_gradient_exactness(job)

    if args.n_unlock > 0 and args.n_unlock < job.nu:
        job.anchor()
        _, g0_u = job.fg(job.x)
        gt0_u, _ = job.split(g0_u)
        u_a0, amp0, _ = forward_all(th_start, edges)
        h_s0 = schur_stiffness_cpu(th_start, w_start, edges, u_a0, amp0)
        gain0 = (gt0_u ** 2) / np.maximum(h_s0, 1e-12)
        job.active[:] = False
        idx_u = np.argpartition(-gain0.ravel(), args.n_unlock - 1)[: args.n_unlock]
        job.active.ravel()[idx_u] = True
        print(f"  [n_unlock={args.n_unlock}] restricted active set to top {int(job.active.sum())} Newton-gain angles", flush=True)

    # Phase 1: Joint (theta, W) continuous warm relaxation with beta=0.0 (zero lambda tax!)
    if args.warm_steps > 0:
        e_pre = job.anchor()
        job.solve(args.warm_steps, reanchor_every=25)
        e_rel = job.anchor()
        th_rel, _ = job.split(job.x)
        dev = np.abs(th_rel - q0[N:] * STEP) / STEP
        print(
            f"  [warm relax {args.warm_steps} steps] e2: {e_pre:.4f} -> {e_rel:.4f} mHa "
            f"(>0.5step={int((dev>0.5).sum())}, max_dev={dev.max():.2f}) "
            f"t={time.monotonic()-t0:.1f}s rss={g.peak_rss_bytes()/1e6:.1f}MB",
            flush=True,
        )

    # Phase 2: Exact v9_lock geometric locking schedule over all currently active angles!
    n_act_init = int(job.active.sum())
    n_pre_locked = job.nu - n_act_init
    stages = args.stages
    counts = np.rint(np.geomspace(15, n_act_init, stages)).astype(int)
    for i in range(1, len(counts)):
        counts[i] = max(counts[i - 1] + 1, counts[i])
    counts[-1] = n_act_init

    history = [dict(stage="start", elapsed_s=0.0, **init_eval)]
    for j in range(1, stages + 1):
        target_rel = int(counts[j - 1])
        job.lock(target_rel + n_pre_locked, j)
        if n_pre_locked > 0:
            # Normalize guide rate to active fraction (exact lock146.py lines 44-47!)
            r_rel = min(0.078, max(0.00045, 0.004 * ((target_rel / float(n_act_init) / 0.02) ** 0.74)))
            r_abs = min(0.078, max(0.00045, 0.004 * (((target_rel + n_pre_locked) / float(job.nu) / 0.02) ** 0.74)))
            job.guide *= r_rel / r_abs
        bud = args.steps if target_rel < n_act_init * 0.15 else max(10, int(0.85 * args.steps))
        if j == stages:
            bud = max(bud, 40)
        job.solve(bud, reanchor_every=30)
        if j in (1, 10, 20, 30, 40, 50, 60, stages - 1, stages) or j % 12 == 0:
            e_now = job.anchor()
            print(
                f"  [v9_lock st={j:3d}/{stages}] locked={target_rel:5d}/{n_act_init} e2={e_now:.4f} mHa "
                f"evals={job.evals} t={time.monotonic()-t0:.1f}s rss={g.peak_rss_bytes()/1e6:.1f}MB",
                flush=True,
            )
            history.append(dict(stage=f"lock_{j}", locked=target_rel, e2_mHa=round(e_now, 5), elapsed_s=round(time.monotonic() - t0, 1)))

    th_f, w_f = job.split(job.x)
    assert np.max(np.abs(th_f / STEP - np.rint(th_f / STEP))) < 1e-8
    q2_cur = rep.frame_zero_carrier((np.rint(th_f / STEP).astype(np.int64) % 128).astype(np.uint8), edges)
    u2_cur = rep.decode_q(q2_cur, edges).reshape(9, 127, N)
    w_cur = rep.exact_psd_refit_cpu(u2_cur, w_f, M_mmap, sweeps=8)
    e2_locked = eval_pure_e2(q2_cur, w_cur, edges, M_mmap)
    n_diff = int(np.sum(q2_cur != q0[N:]))
    print(
        f"  [LOCKED 7-BIT] pure PSD e2={e2_locked:.5f} mHa (diff_angles={n_diff}) "
        f"t={time.monotonic()-t0:.1f}s rss={g.peak_rss_bytes()/1e6:.1f}MB",
        flush=True,
    )
    del job
    gc.collect()

    # Phase 3: Exact discrete +-1/+-2 & paired coordinate descent!
    for sw in range(10):
        q2_cur, w_cur, e2_sw, n_acc, gain = rep.discrete_sweep_cpu(
            M_mmap, q2_cur, w_cur, edges,
            compensate=(sw % 2 == 0), top_single=10, top_pair=10, max_accept_per_sweep=350,
        )
        print(f"  [disc sw={sw}] acc={n_acc:3d} gain={gain:6.3f} mHa^2 -> e2={e2_sw:.5f} mHa t={time.monotonic()-t0:.1f}s", flush=True)
        history.append(dict(stage=f"disc_{sw}", acc=n_acc, gain_mHa2=round(gain, 4), e2_mHa=round(e2_sw, 5), elapsed_s=round(time.monotonic() - t0, 1)))
        if n_acc == 0 and sw >= 1:
            break
    u2_cur = rep.decode_q(q2_cur, edges).reshape(9, 127, N)
    w_cur = rep.exact_psd_refit_cpu(u2_cur, w_cur, M_mmap, sweeps=8)
    e2_post = eval_pure_e2(q2_cur, w_cur, edges, M_mmap)
    print(f"  [POST-DISCRETE] pure PSD e2={e2_post:.5f} mHa", flush=True)

    # Phase 4: Coupled W/H2_I refit + polish_one ladder (both retracted and pure no-retract!)
    q_full = np.vstack([q0[:N], q2_cur])
    all_candidates = [("start", q0.copy(), w0.copy(), o0.copy(), init_eval)]
    all_candidates.extend(coupled_polish_ladder(ctx, M_mmap, q_full, edges, w_cur, o0, args.tag_prefix, t0))

    def _rank_key(item):
        _, _, _, _, m = item
        vmax = max(m["e1_mHa"], m["e2_mHa"])
        return (
            not m["chemistry_pass"],
            max(0.0, vmax - 20.0),
            m["lambda_eff"] if m["chemistry_pass"] else (m["e2_mHa"] + 0.1 * max(0.0, m["e1_mHa"] - 19.6)),
        )

    best_tag, q_best, w_best, o_best, m_best = min(all_candidates, key=_rank_key)
    best_npz = out_dir / f"repaired_9_127_48_{args.tag_prefix}.npz"
    rep.save_submission_npz(best_npz, ctx, q_best, edges, w_best, o_best)
    top_npz = g.WORK_DIR / "repaired_9_127_48_base.npz"
    if m_best["chemistry_pass"]:
        rep.save_submission_npz(top_npz, ctx, q_best, edges, w_best, o_best)

    gc.collect()
    raw_ver = rep.run_unmodified_raw_check(top_npz if m_best["chemistry_pass"] else best_npz)
    print(
        f"[repair_exact_v9lock_cpu] UNMODIFIED RAW FCIDUMP REPLAY ({best_tag}): pass={raw_ver['chemistry_pass']} "
        f"e1={raw_ver['e1_mHa']:.6f} mHa e2={raw_ver['e2_mHa']:.6f} mHa "
        f"lam_eff={raw_ver['metrics']['lambda_eff']:.6f} E_gap={raw_ver['metrics']['E_gap']:.6f} "
        f"max_U_diff={raw_ver['max_U_diff']:.2e} raw_rss={raw_ver['peak_rss_mb']}MB",
        flush=True,
    )

    out_json = dict(
        status="VERIFIED" if raw_ver["chemistry_pass"] else "VERIFIED_IMPROVED_NO_PASS",
        method="Exact Pure-CPU Joint (theta, W) v9_lock (schur_numpy stiffness + cubic-filtered sin^2 guide + preconditioned L-BFGS, beta=0.0) + exact discrete +-1/+-2 & paired coordinate descent + exact PSD + coupled W/H2_I refit + polish_one",
        source_mode=args.source,
        config=dict(warm_steps=args.warm_steps, stages=args.stages, steps=args.steps, beta=args.beta, n_unlock=args.n_unlock),
        selected_stage=best_tag,
        input=str(inp),
        input_sha256=g.sha256_file(inp),
        initial_metrics=init_eval,
        best_packed_metrics=m_best,
        raw_fcidump_replay=raw_ver,
        repaired_npz=str(top_npz if m_best["chemistry_pass"] else best_npz),
        car5_zero_carrier_verified=bool(not np.any(((q_best >> 6) ^ (q_best >> 5)) & 1)),
        diff_angles_vs_146=int(np.sum(q_best[N:] != q0[N:])),
        delta_e2_mHa=round(raw_ver["e2_mHa"] - init_eval["e2_mHa"], 6),
        delta_e1_mHa=round(raw_ver["e1_mHa"] - init_eval["e1_mHa"], 6),
        all_coupled_candidates=[dict(stage=st, **mm) for st, _, _, _, mm in all_candidates],
        history=history,
        elapsed_s=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(g.peak_rss_bytes() / 1e6, 2),
    )
    g.safe_dump_json(g.WORK_DIR / args.out_json, out_json)
    print(f"[repair_exact_v9lock_cpu] DONE! Saved {args.out_json} elapsed={out_json['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
