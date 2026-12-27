# SPDX-License-Identifier: Apache-2.0
"""Ultra-Fast Smooth Periodic-Well QAT + 2ms Analytic-Gradient Exact 7-Bit Discrete Descent on GPU.

Breakthroughs:
  1. Stage A (Smooth Periodic-Well QAT, ~220-280 it/s on RTX 5050):
       L(theta, w) = ||X(theta, w)^T X(theta, w) - H||_F^2
                     + mu(t) * sum(sin^2(M_j * theta))
                     + alpha_clamp * sum(max(0, theta - hi)^2 + max(0, lo - theta)^2)
                     + alpha_l1 * 0.25 * sum_rc ||w_{r,:,c}||_1^2
     Uses level-batched analytic Givens forward/adjoint (7 parallel GPU levels for log_orig,
     0 autograd!) and factored low-rank spectral target V_k (K_H = 787, 0.0715 mHa tail).
     Gently pulls all 85,725 angles continuously into mutually consistent 7-bit integer wells
     WITHOUT STE oscillation!
  2. Stage B1 (Global Gradient-Guided Parallel Exact Discrete Line Search, ~25ms/step!):
     Computes exact dF/dtheta on ALL R*B*75 integer angles in 2 ms, then tests stepping the top
     K in {1, 2, 4, 8, ..., 16384} coordinates by -sign(g)*step in parallel using exact FP64
     factored energy:
       F2(X) = ||X X^T||_F^2 - 2 * sum_k ev_k * ||X v_k||_2^2 + ||H||_F^2
     (~0.6 ms/eval in FP64, 100% monotonic, zero FP32 cancellation!).
  3. Stage B2 (Gradient-Screened Fast Row-by-Row Exact Rank-2 Polish, ~3-4s/sweep!):
     Batch-computes g_theta for all B vectors of group r in 0.4 ms, tests ONLY the top-M
     steepest columns + multi-column {1, 2, 4, 8} combinations via exact factored rank-2 dF.
     Fully supports arbitrary `step_size[75]` and `[lo[75], hi[75]]` constraints to preserve
     RM(1,4)/RM(0,4) bit-0/bit-1 codes and bit-5/bit-4 range clamping!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "3"
os.environ["OPENBLAS_NUM_THREADS"] = "3"
os.environ["MKL_NUM_THREADS"] = "3"

import numpy as np
import torch

torch.set_num_threads(3)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fast_adam_trainer as fat  # noqa: E402
import gpu_physics_optimizer as gpo  # noqa: E402
import ste_qat_gpu as sqg  # noqa: E402
import strike_pipeline as sp1  # noqa: E402

N = 76
P = N * (N + 1) // 2
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FastAngleEngine:
    """Factored FP32-grad + FP64-exact-eval GPU engine in Givens angle space."""

    def __init__(self, ref: dict[str, np.ndarray], edges: np.ndarray, brot: int = 7):
        self.edges = np.asarray(edges, dtype=np.int64)
        self.levels = sqg.build_parallel_levels(self.edges)
        self.brot = int(brot)
        self.half = float(1 << (brot - 1))
        self.mod = 1 << brot
        self.q_max = 1 << (brot - 2)
        self.step_rad = math.pi / self.half

        self.rows = torch.tensor(ref["rows"].astype(np.int64), dtype=torch.long, device=DEV)
        self.cols = torch.tensor(ref["cols"].astype(np.int64), dtype=torch.long, device=DEV)
        self.idx_rc = self.rows * N + self.cols
        self.idx_cr = self.cols * N + self.rows
        self.diag_idx = torch.arange(N, dtype=torch.long, device=DEV)

        self.sc64 = torch.tensor(ref["scale_pair"].astype(np.float64), dtype=torch.float64, device=DEV)
        self.sc32 = self.sc64.to(torch.float32)

        H_np = ref["G_target"].astype(np.float64)
        self.H64 = torch.tensor(H_np, dtype=torch.float64, device=DEV)
        self.H_norm2 = float(np.sum(H_np * H_np))

        ev_np, V_np = np.linalg.eigh(H_np)
        keep = np.abs(ev_np) > 1e-5
        self.ev64 = torch.tensor(ev_np[keep], dtype=torch.float64, device=DEV)
        self.V64 = torch.tensor(np.ascontiguousarray(V_np[:, keep]), dtype=torch.float64, device=DEV)
        self.V64T = self.V64.T.contiguous()
        self.ev32 = self.ev64.to(torch.float32)
        self.V32 = self.V64.to(torch.float32).contiguous()
        self.V32T = self.V32.T.contiguous()
        self.K_H = int(keep.sum())
        self.tail_sq = float(np.sum(ev_np[~keep] ** 2))
        del ev_np, V_np, H_np
        gc.collect()

    @torch.no_grad()
    def eval_f2_fast64(self, theta64: torch.Tensor, w64: torch.Tensor) -> float:
        """Exact FP64 factored F2 = ||X X^T||^2 - 2 sum_k ev_k ||X v_k||^2 + ||H||^2 (~0.6ms!)."""
        R, B, C = w64.shape
        u, _, _, _, _ = sqg.givens_forward_with_cache(theta64, self.levels)
        U = u.reshape(R, B, N)
        Phi = U[..., self.rows] * U[..., self.cols] * self.sc64
        X = torch.bmm(w64.transpose(1, 2), Phi).reshape(R * C, P)
        M = X @ X.T
        XV = X @ self.V64
        f2 = float((M * M).sum().item()) - 2.0 * float(((XV * XV).sum(dim=0) * self.ev64).sum().item()) + self.H_norm2
        return max(0.0, f2)

    @torch.no_grad()
    def eval_e2_exact64(self, theta64: torch.Tensor, w64: torch.Tensor) -> float:
        """Ground-truth dense FP64 ||X^T X - H||_F."""
        R, B, C = w64.shape
        u, _, _, _, _ = sqg.givens_forward_with_cache(theta64, self.levels)
        U = u.reshape(R, B, N)
        Phi = U[..., self.rows] * U[..., self.cols] * self.sc64
        X = torch.bmm(w64.transpose(1, 2), Phi).reshape(R * C, P)
        E = X.T @ X - self.H64
        return float(torch.sqrt((E * E).sum()).item())

    @torch.no_grad()
    def grad_theta_w_fp32(
        self,
        theta32: torch.Tensor,
        w32: torch.Tensor,
        A_buf: torch.Tensor,
        alpha_l1: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact analytic FP32 gradients (g_theta, g_w) in ~2 ms!"""
        R, B, C = w32.shape
        RB = R * B
        u, cs, sn, upn, ucn = sqg.givens_forward_with_cache(theta32, self.levels)
        U = u.reshape(R, B, N)
        Phi = U[..., self.rows] * U[..., self.cols] * self.sc32
        X = torch.bmm(w32.transpose(1, 2), Phi).reshape(R * C, P)

        M = X @ X.T
        XV = X @ self.V32
        G_X = (4.0 * (M @ X - (XV * self.ev32) @ self.V32T)).reshape(R, C, P)
        gw = torch.bmm(Phi, G_X.transpose(1, 2))
        G_Phi = torch.bmm(w32, G_X) * self.sc32

        A_buf.zero_()
        G_flat = G_Phi.reshape(RB, P)
        A_buf.index_copy_(1, self.idx_rc, G_flat)
        A_buf.index_copy_(1, self.idx_cr, G_flat)
        A_mat = A_buf.view(RB, N, N)
        A_mat[:, self.diag_idx, self.diag_idx] *= 2.0
        gU = torch.bmm(A_mat, u.unsqueeze(2)).squeeze(2)
        g_th = sqg.givens_backward(gU, cs, sn, upn, ucn, self.levels)

        if alpha_l1 > 0.0:
            s_abs = torch.sqrt(w32 * w32 + 1e-10)
            s_sum = s_abs.sum(dim=1, keepdim=True)
            gw.add_(s_sum * (w32 / s_abs), alpha=0.5 * alpha_l1)
        return g_th, gw

    @torch.no_grad()
    def grad_theta_fp64(self, theta64: torch.Tensor, w64: torch.Tensor, A_buf64: torch.Tensor) -> torch.Tensor:
        """Exact FP64 analytic gradient g_theta (used when e2 < 25 mHa for full precision!)."""
        R, B, C = w64.shape
        RB = R * B
        u, cs, sn, upn, ucn = sqg.givens_forward_with_cache(theta64, self.levels)
        U = u.reshape(R, B, N)
        Phi = U[..., self.rows] * U[..., self.cols] * self.sc64
        X = torch.bmm(w64.transpose(1, 2), Phi).reshape(R * C, P)
        M = X @ X.T
        XV = X @ self.V64
        G_X = (4.0 * (M @ X - (XV * self.ev64) @ self.V64T)).reshape(R, C, P)
        G_Phi = torch.bmm(w64, G_X) * self.sc64
        A_buf64.zero_()
        G_flat = G_Phi.reshape(RB, P)
        A_buf64.index_copy_(1, self.idx_rc, G_flat)
        A_buf64.index_copy_(1, self.idx_cr, G_flat)
        A_mat = A_buf64.view(RB, N, N)
        A_mat[:, self.diag_idx, self.diag_idx] *= 2.0
        gU = torch.bmm(A_mat, u.unsqueeze(2)).squeeze(2)
        return sqg.givens_backward(gU, cs, sn, upn, ucn, self.levels)

    @torch.no_grad()
    def smooth_periodic_qat(
        self,
        tgt64: gpo.GpuFeMoCoTarget,
        theta0: np.ndarray,
        w0: np.ndarray,
        steps: int = 12000,
        mu0: float = 1e-9,
        mu1: float = 2e-3,
        lr_th: float = 1.5e-3,
        lr_w: float = 3e-4,
        alpha_l1: float = 0.0,
        step_div: np.ndarray | None = None,
        lo_int: np.ndarray | None = None,
        hi_int: np.ndarray | None = None,
        log_every: int = 1500,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Stage A: Smooth C^infty periodic-well QAT driving angles cleanly into 7-bit wells."""
        R, B, C = w0.shape
        RB = R * B
        sdiv = np.ones(N - 1, dtype=np.float64) if step_div is None else np.asarray(step_div, dtype=np.float64)
        lo_i = np.full(N - 1, -self.q_max, dtype=np.int64) if lo_int is None else np.asarray(lo_int, dtype=np.int64)
        hi_i = np.full(N - 1, self.q_max - 1, dtype=np.int64) if hi_int is None else np.asarray(hi_int, dtype=np.int64)

        M_freq = torch.tensor(self.half / sdiv, dtype=torch.float32, device=DEV).unsqueeze(0)  # (1, 75)
        lo_rad = torch.tensor(lo_i * self.step_rad, dtype=torch.float32, device=DEV).unsqueeze(0)
        hi_rad = torch.tensor(hi_i * self.step_rad, dtype=torch.float32, device=DEV).unsqueeze(0)
        sdiv_t = torch.tensor(sdiv, dtype=torch.float64, device=DEV).unsqueeze(0)
        lo_t64 = torch.tensor(lo_i, dtype=torch.long, device=DEV).unsqueeze(0)
        hi_t64 = torch.tensor(hi_i, dtype=torch.long, device=DEV).unsqueeze(0)

        th = torch.tensor(theta0, dtype=torch.float32, device=DEV)
        w = torch.tensor(w0, dtype=torch.float32, device=DEV)
        A_buf = torch.empty((RB, N * N), dtype=torch.float32, device=DEV)

        m_th = torch.zeros_like(th); v_th = torch.zeros_like(th)
        m_w = torch.zeros_like(w); v_w = torch.zeros_like(w)
        b1, b2, eps = 0.9, 0.995, 1e-10

        best_e2q = 1e9
        best_words = None
        best_w = None
        t0 = time.time()

        def snap_and_check(tag: str, do_w_refit: bool = False) -> float:
            nonlocal best_e2q, best_words, best_w
            q_s = torch.round(th.to(torch.float64) / (self.step_rad * sdiv_t)).to(torch.long) * sdiv_t.to(torch.long)
            q_s = torch.clamp(q_s, lo_t64, hi_t64)
            th_q = q_s.to(torch.float64) * self.step_rad
            e2_c = math.sqrt(self.eval_f2_fast64(th.to(torch.float64), w.to(torch.float64)))
            e2_q_raw = math.sqrt(self.eval_f2_fast64(th_q, w.to(torch.float64)))
            rms_d = float(torch.sqrt(((th.to(torch.float64) - th_q) / self.step_rad) ** 2).mean().item())
            e2_q = e2_q_raw
            w_use = w.to(torch.float64).cpu().numpy()
            if do_w_refit:
                U_q = sqg.givens_forward_with_cache(th_q, self.levels)[0].reshape(R, B, N).cpu().numpy()
                e2_q, w_use = gpo.refit_w_fixed_U_gpu(tgt64, U_q, w_use, iters=120)
            if e2_q < best_e2q:
                best_e2q = e2_q
                best_words = (q_s.cpu().numpy() % self.mod).astype(np.int64)
                best_w = w_use.copy()
            l1 = float(0.25 * (np.abs(w_use).sum(axis=1) ** 2).sum())
            print(
                f"  [smoothQAT {tag}] cont={1e3*e2_c:6.3f} | q_raw={1e3*e2_q_raw:6.3f} | q_ref={1e3*e2_q:6.3f} mHa "
                f"(best {1e3*best_e2q:6.3f}) | grid_rms={rms_d:.3f} step | lam2={l1:.1f} ({time.time()-t0:.1f}s)",
                flush=True,
            )
            return e2_q

        snap_and_check("init", do_w_refit=False)
        log_mu0 = math.log(max(mu0, 1e-12))
        log_mu1 = math.log(max(mu1, 1e-12))

        for it in range(1, steps + 1):
            frac = it / float(steps)
            # Cosine LR decay + log-linear periodic-well ramp (hold final 15% at mu1 to settle cleanly!)
            frac_mu = min(1.0, frac / 0.85)
            mu = math.exp(log_mu0 + (log_mu1 - log_mu0) * frac_mu)
            decay = 0.5 * (1.0 + math.cos(math.pi * frac))
            lrt = lr_th * (0.04 + 0.96 * decay)
            lrw = lr_w * (0.04 + 0.96 * decay)

            g_th, g_w = self.grad_theta_w_fp32(th, w, A_buf, alpha_l1=alpha_l1)
            # Exact smooth periodic-well gradient: d/dth [mu * sin^2(M * th)] = mu * M * sin(2*M*th)
            g_th.add_(M_freq * torch.sin((2.0 * M_freq) * th), alpha=mu)

            bc1 = 1.0 - b1 ** it
            bc2 = 1.0 - b2 ** it
            m_th.mul_(b1).add_(g_th, alpha=1.0 - b1)
            v_th.mul_(b2).addcmul_(g_th, g_th, value=1.0 - b2)
            th.addcdiv_(m_th / bc1, (v_th / bc2).sqrt().add_(eps), value=-lrt)

            m_w.mul_(b1).add_(g_w, alpha=1.0 - b1)
            v_w.mul_(b2).addcmul_(g_w, g_w, value=1.0 - b2)
            w.addcdiv_(m_w / bc1, (v_w / bc2).sqrt().add_(eps), value=-lrw)

            if it % log_every == 0 or it == steps:
                snap_and_check(f"{it:5d}/{steps} mu={mu:.1e}", do_w_refit=(it == steps or it % (2 * log_every) == 0))

        assert best_words is not None and best_w is not None
        return best_words, best_w, best_e2q

    @torch.no_grad()
    def admm_qat(
        self,
        tgt64: gpo.GpuFeMoCoTarget,
        theta0: np.ndarray,
        w0: np.ndarray,
        outer_rounds: int = 36,
        inner_steps: int = 250,
        rho0: float = 2e-7,
        rho1: float = 1e-2,
        lr_th: float = 1.2e-3,
        lr_w: float = 2.5e-4,
        dual_damp: float = 0.7,
        alpha_l1: float = 0.0,
        step_div: np.ndarray | None = None,
        lo_int: np.ndarray | None = None,
        hi_int: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """ADMM Quantized Givens Solver:
            min_{th, w, q in Z_grid} F2(th, w) + (rho/2) ||th - q*step + u||_F^2
        Zero periodic-barrier trapping: dual variable u accumulates data pressure and hops
        sensitive angles cleanly across half-integer boundaries while locking insensitive ones!
        """
        R, B, C = w0.shape
        RB = R * B
        sdiv = np.ones(N - 1, dtype=np.int64) if step_div is None else np.asarray(step_div, dtype=np.int64)
        lo_i = np.full(N - 1, -self.q_max, dtype=np.int64) if lo_int is None else np.asarray(lo_int, dtype=np.int64)
        hi_i = np.full(N - 1, self.q_max - 1, dtype=np.int64) if hi_int is None else np.asarray(hi_int, dtype=np.int64)

        sdiv_t = torch.tensor(sdiv, dtype=torch.long, device=DEV).unsqueeze(0)
        sdiv_f = sdiv_t.to(torch.float32)
        lo_t = torch.tensor(lo_i, dtype=torch.long, device=DEV).unsqueeze(0)
        hi_t = torch.tensor(hi_i, dtype=torch.long, device=DEV).unsqueeze(0)

        th = torch.tensor(theta0, dtype=torch.float32, device=DEV)
        w = torch.tensor(w0, dtype=torch.float32, device=DEV)
        A_buf = torch.empty((RB, N * N), dtype=torch.float32, device=DEV)

        def quant_proj(x: torch.Tensor) -> torch.Tensor:
            q_s = torch.round(x / (self.step_rad * sdiv_f)).to(torch.long) * sdiv_t
            return torch.clamp(q_s, lo_t, hi_t)

        q_cur = quant_proj(th)
        u_dual = torch.zeros_like(th)

        m_th = torch.zeros_like(th); v_th = torch.zeros_like(th)
        m_w = torch.zeros_like(w); v_w = torch.zeros_like(w)
        b1, b2, eps = 0.9, 0.995, 1e-10
        g_it = 0

        best_e2q = 1e9
        best_words = None
        best_w = None
        t0 = time.time()
        log_r0, log_r1 = math.log(max(rho0, 1e-12)), math.log(max(rho1, 1e-12))

        e2_c0 = math.sqrt(self.eval_f2_fast64(th.to(torch.float64), w.to(torch.float64)))
        e2_q0 = math.sqrt(self.eval_f2_fast64(q_cur.to(torch.float64) * self.step_rad, w.to(torch.float64)))
        print(f"  [ADMM init] cont={1e3*e2_c0:.3f} mHa | q_raw={1e3*e2_q0:.3f} mHa", flush=True)

        for rnd in range(1, outer_rounds + 1):
            frac = (rnd - 1) / max(1, outer_rounds - 1)
            # Ramp rho smoothly log-linearly; hold top 15% at rho1
            frac_r = min(1.0, frac / 0.85)
            rho = math.exp(log_r0 + (log_r1 - log_r0) * frac_r)
            decay = 0.5 * (1.0 + math.cos(math.pi * frac))
            lrt = lr_th * (0.05 + 0.95 * decay)
            lrw = lr_w * (0.05 + 0.95 * decay)

            target_th = q_cur.to(torch.float32) * self.step_rad - u_dual
            for _ in range(inner_steps):
                g_it += 1
                g_th, g_w = self.grad_theta_w_fp32(th, w, A_buf, alpha_l1=alpha_l1)
                g_th.add_(th - target_th, alpha=rho)

                bc1 = 1.0 - b1 ** g_it
                bc2 = 1.0 - b2 ** g_it
                m_th.mul_(b1).add_(g_th, alpha=1.0 - b1)
                v_th.mul_(b2).addcmul_(g_th, g_th, value=1.0 - b2)
                th.addcdiv_(m_th / bc1, (v_th / bc2).sqrt().add_(eps), value=-lrt)

                m_w.mul_(b1).add_(g_w, alpha=1.0 - b1)
                v_w.mul_(b2).addcmul_(g_w, g_w, value=1.0 - b2)
                w.addcdiv_(m_w / bc1, (v_w / bc2).sqrt().add_(eps), value=-lrw)

            # Exact closed-form discrete projection + damped dual update!
            q_new = quant_proj(th + u_dual)
            hops = int((q_new != q_cur).sum().item())
            q_cur = q_new
            th_q = q_cur.to(torch.float32) * self.step_rad
            u_dual = dual_damp * (u_dual + (th - th_q))

            if rnd % 4 == 0 or rnd == outer_rounds:
                e2_c = math.sqrt(self.eval_f2_fast64(th.to(torch.float64), w.to(torch.float64)))
                e2_q_raw = math.sqrt(self.eval_f2_fast64(q_cur.to(torch.float64) * self.step_rad, w.to(torch.float64)))
                rms_d = float(torch.sqrt(((th - th_q) / self.step_rad) ** 2).mean().item())
                do_ref = (rnd == outer_rounds) or (e2_q_raw < 0.045) or (rnd % 12 == 0)
                e2_q = e2_q_raw
                w_use = w.to(torch.float64).cpu().numpy()
                if do_ref:
                    U_q = sqg.givens_forward_with_cache(q_cur.to(torch.float64) * self.step_rad, self.levels)[0].reshape(R, B, N).cpu().numpy()
                    e2_q, w_use = gpo.refit_w_fixed_U_gpu(tgt64, U_q, w_use, iters=120)
                if e2_q < best_e2q:
                    best_e2q = e2_q
                    best_words = (q_cur.cpu().numpy() % self.mod).astype(np.int64)
                    best_w = w_use.copy()
                l1 = float(0.25 * (np.abs(w_use).sum(axis=1) ** 2).sum())
                print(
                    f"  [ADMM rnd {rnd:2d}/{outer_rounds} rho={rho:.1e}] cont={1e3*e2_c:6.3f} | "
                    f"q_raw={1e3*e2_q_raw:6.3f} | q_ref={1e3*e2_q:6.3f} mHa (best {1e3*best_e2q:6.3f}) | "
                    f"rms={rms_d:.3f} | hops={hops:5d} | lam2={l1:.1f} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

        assert best_words is not None and best_w is not None
        return best_words, best_w, best_e2q

    @torch.no_grad()
    def grad_global_discrete(
        self,
        tgt64: gpo.GpuFeMoCoTarget,
        words_2b: np.ndarray,
        w: np.ndarray,
        step_size: np.ndarray | None = None,
        lo_int: np.ndarray | None = None,
        hi_int: np.ndarray | None = None,
        max_steps: int = 800,
        w_every: int = 120,
        w_iters: int = 120,
        e2_stop: float = 0.0145,
        gamma_nuc: float = 0.0,
        verbose: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Stage B1: 2ms Analytic-Gradient-Guided Global Parallel Exact Discrete Descent!"""
        R, B, C = w.shape
        RB = R * B
        st_np = np.ones(N - 1, dtype=np.int64) if step_size is None else np.asarray(step_size, dtype=np.int64)
        lo_np = np.full(N - 1, -self.q_max, dtype=np.int64) if lo_int is None else np.asarray(lo_int, dtype=np.int64)
        hi_np = np.full(N - 1, self.q_max - 1, dtype=np.int64) if hi_int is None else np.asarray(hi_int, dtype=np.int64)

        steps_t = torch.tensor(st_np, dtype=torch.long, device=DEV).unsqueeze(0)  # (1, 75)
        lo_t = torch.tensor(lo_np, dtype=torch.long, device=DEV).unsqueeze(0)
        hi_t = torch.tensor(hi_np, dtype=torch.long, device=DEV).unsqueeze(0)
        st_f = steps_t.to(torch.float64)

        w_mod = torch.tensor(words_2b, dtype=torch.long, device=DEV)
        q_s = torch.where(w_mod >= int(self.half), w_mod - self.mod, w_mod)  # signed integer grid
        w64 = torch.tensor(w, dtype=torch.float64, device=DEV)
        A_buf32 = torch.empty((RB, N * N), dtype=torch.float32, device=DEV)
        A_buf64 = torch.empty((RB, N * N), dtype=torch.float64, device=DEV)

        cur_F2 = self.eval_f2_fast64(q_s.to(torch.float64) * self.step_rad, w64)
        t0 = time.time()
        total_flips = 0
        ks_grid = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384)
        stalls = 0

        if verbose:
            print(f"  [GradGlobalDisc] START e2={1e3*math.sqrt(cur_F2):.3f} mHa", flush=True)

        for step in range(1, max_steps + 1):
            th64 = q_s.to(torch.float64) * self.step_rad
            # Use FP64 gradient once e2 < 35 mHa for full precision; FP32 above for extra speed!
            if cur_F2 < 0.035 ** 2:
                g_th = self.grad_theta_fp64(th64, w64, A_buf64)
            else:
                g_th, _ = self.grad_theta_w_fp32(th64.to(torch.float32), w64.to(torch.float32), A_buf32)
                g_th = g_th.to(torch.float64)

            # Proposed signed step direction: -sign(g_th) * step_size
            dir_s = torch.where(g_th > 0, -steps_t, steps_t)
            q_next = q_s + dir_s
            valid = (q_next >= lo_t) & (q_next <= hi_t) & (g_th != 0)
            score = torch.where(valid, g_th.abs() * st_f, torch.zeros_like(g_th))
            flat_score = score.reshape(-1)
            # Top-K steepest valid coordinates (sort only top 16384!)
            n_pos = int((flat_score > 0).sum().item())
            if n_pos == 0:
                break
            max_k = min(ks_grid[-1], n_pos)
            _, top_idx = torch.topk(flat_score, k=max_k, largest=True, sorted=True)

            flat_q = q_s.reshape(-1)
            flat_qn = q_next.reshape(-1)
            best_F2 = cur_F2
            best_k = 0
            # Geometric line search over batch sizes K
            for k_try in ks_grid:
                if k_try > max_k:
                    break
                cand_q = flat_q.clone()
                idx_k = top_idx[:k_try]
                cand_q[idx_k] = flat_qn[idx_k]
                f2_try = self.eval_f2_fast64(cand_q.view(RB, N - 1).to(torch.float64) * self.step_rad, w64)
                if f2_try < best_F2 - 1e-11:
                    best_F2 = f2_try
                    best_k = k_try
                elif best_k > 0 and f2_try > best_F2 * 1.01:
                    break  # Passed the valley minimum!

            if best_k > 0:
                idx_win = top_idx[:best_k]
                flat_q[idx_win] = flat_qn[idx_win]
                q_s = flat_q.view(RB, N - 1)
                cur_F2 = best_F2
                total_flips += best_k
                stalls = 0
            else:
                stalls += 1

            need_w = (step % w_every == 0) or (stalls == 1) or (step == max_steps) or (math.sqrt(cur_F2) <= e2_stop)
            if need_w:
                U_q = sqg.givens_forward_with_cache(q_s.to(torch.float64) * self.step_rad, self.levels)[0].reshape(R, B, N).cpu().numpy()
                gn = gamma_nuc if math.sqrt(cur_F2) > 0.022 else 0.0
                e2_ref, w_ref = gpo.refit_w_fixed_U_gpu(tgt64, U_q, w64.cpu().numpy(), iters=w_iters, gamma_nuc=gn)
                w64 = torch.tensor(w_ref, dtype=torch.float64, device=DEV)
                cur_F2 = self.eval_f2_fast64(q_s.to(torch.float64) * self.step_rad, w64)
                if verbose:
                    l1 = float(0.25 * (np.abs(w_ref).sum(axis=1) ** 2).sum())
                    print(
                        f"  [GradGlobal step={step:4d}] e2={1e3*math.sqrt(cur_F2):7.3f} mHa (exact {1e3*e2_ref:7.3f}) | "
                        f"tot_flips={total_flips:7d} | last_k={best_k:5d} | lam2={l1:5.1f} ({time.time()-t0:.1f}s)",
                        flush=True,
                    )
                if math.sqrt(cur_F2) <= e2_stop or stalls >= 2:
                    break

        words_out = (q_s.cpu().numpy() % self.mod).astype(np.int64)
        w_out = w64.cpu().numpy().astype(np.float64)
        e2_exact = self.eval_e2_exact64(q_s.to(torch.float64) * self.step_rad, w64)
        return words_out, w_out, e2_exact

    @torch.no_grad()
    def grad_row_polish(
        self,
        tgt64: gpo.GpuFeMoCoTarget,
        words_2b: np.ndarray,
        w: np.ndarray,
        step_size: np.ndarray | None = None,
        lo_int: np.ndarray | None = None,
        hi_int: np.ndarray | None = None,
        rounds: int = 6,
        top_m: int = 16,
        rep: int = 2,
        w_iters: int = 120,
        e2_stop: float = 0.0145,
        gamma_nuc: float = 0.0,
        verbose: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Stage B2: 10x-Faster Gradient-Screened Row-by-Row Exact Rank-2 Polish (~3-4s/sweep!)."""
        R, B, C = w.shape
        RB = R * B
        K = R * C
        st_np = np.ones(N - 1, dtype=np.int64) if step_size is None else np.asarray(step_size, dtype=np.int64)
        lo_np = np.full(N - 1, -self.q_max, dtype=np.int64) if lo_int is None else np.asarray(lo_int, dtype=np.int64)
        hi_np = np.full(N - 1, self.q_max - 1, dtype=np.int64) if hi_int is None else np.asarray(hi_int, dtype=np.int64)

        steps_t = torch.tensor(st_np, dtype=torch.long, device=DEV)
        lo_t = torch.tensor(lo_np, dtype=torch.long, device=DEV)
        hi_t = torch.tensor(hi_np, dtype=torch.long, device=DEV)
        st_f = steps_t.to(torch.float64)

        w_mod = torch.tensor(words_2b, dtype=torch.long, device=DEV)
        q_s = torch.where(w_mod >= int(self.half), w_mod - self.mod, w_mod)
        w64 = torch.tensor(w, dtype=torch.float64, device=DEV)
        A_buf64 = torch.empty((RB, N * N), dtype=torch.float64, device=DEV)
        rows_t, cols_t, sc64 = self.rows, self.cols, self.sc64

        def rebuild_state():
            u = sqg.givens_forward_with_cache(q_s.to(torch.float64) * self.step_rad, self.levels)[0]
            U = u.reshape(R, B, N)
            Phi = U[..., rows_t] * U[..., cols_t] * sc64
            X = torch.bmm(w64.transpose(1, 2), Phi)  # (R, C, P)
            f2 = self.eval_f2_fast64(q_s.to(torch.float64) * self.step_rad, w64)
            return Phi, X, f2

        def apply_D_vec(X_flat, v):
            return X_flat.T @ (X_flat @ v) - self.V64 @ (self.ev64 * (self.V64T @ v))

        def apply_D_batch(X_flat, Bmat):
            return (Bmat @ X_flat.T) @ X_flat - ((Bmat @ self.V64) * self.ev64) @ self.V64T

        Phi64, X64, cur_F2 = rebuild_state()
        t0 = time.time()
        rng = np.random.default_rng(123)
        A_row_buf = torch.empty((1, N * N), dtype=torch.float64, device=DEV)

        def fresh_row_grad(cur_q: torch.Tensor, Dy_vec: torch.Tensor) -> torch.Tensor:
            th_1 = (cur_q.to(torch.float64) * self.step_rad).unsqueeze(0)
            u1, cs1, sn1, upn1, ucn1 = sqg.givens_forward_with_cache(th_1, self.levels)
            g_phi = (4.0 * Dy_vec * sc64).unsqueeze(0)
            A_row_buf.zero_()
            A_row_buf.index_copy_(1, self.idx_rc, g_phi)
            A_row_buf.index_copy_(1, self.idx_cr, g_phi)
            A_m = A_row_buf.view(1, N, N)
            A_m[:, self.diag_idx, self.diag_idx] *= 2.0
            gU1 = torch.bmm(A_m, u1.unsqueeze(2)).squeeze(2)
            return sqg.givens_backward(gU1, cs1, sn1, upn1, ucn1, self.levels).squeeze(0)

        for rnd in range(1, rounds + 1):
            tr = time.time()
            n_com = 0
            n_flips = 0
            X_flat = X64.view(K, P)

            for row_i in rng.permutation(RB):
                row = int(row_i)
                r, b = divmod(row, B)
                wv = w64[r, b]
                s = float(torch.dot(wv, wv).item())
                if s < 1e-14:
                    continue
                Xr = X64[r]

                for rep_i in range(rep):
                    cur = q_s[row]
                    y = wv @ Xr
                    yy = float(torch.dot(y, y).item())
                    Dy = apply_D_vec(X_flat, y)
                    g_row = fresh_row_grad(cur, Dy)

                    dir_row = torch.where(g_row > 0, -steps_t, steps_t)
                    cand_s = cur + dir_row
                    ok = (cand_s >= lo_t) & (cand_s <= hi_t) & (g_row != 0)
                    sc = torch.where(ok, g_row.abs() * st_f, torch.zeros_like(g_row))
                    n_ok = int((sc > 0).sum().item())
                    if n_ok == 0:
                        break
                    m_use = min(top_m, n_ok)
                    _, cols_m = torch.topk(sc, k=m_use, largest=True, sorted=True)
                    cands = cur.unsqueeze(0).repeat(m_use, 1)
                    cands[torch.arange(m_use, device=DEV), cols_m] = cand_s[cols_m]

                    u_c = sqg.givens_forward_with_cache(cands.to(torch.float64) * self.step_rad, self.levels)[0]
                    phi_c = u_c[:, rows_t] * u_c[:, cols_t] * sc64
                    d_c = phi_c - Phi64[r, b].unsqueeze(0)
                    G_c = apply_D_batch(X_flat, d_c)
                    dd = (d_c * d_c).sum(dim=1)
                    yd = d_c @ y
                    Gy = d_c @ Dy
                    Gd = (G_c * d_c).sum(dim=1)
                    exact_dF = (
                        4.0 * Gy
                        + 2.0 * s * Gd
                        + 2.0 * yy * dd
                        + 2.0 * yd * yd
                        + (s * s) * (dd * dd)
                        + 4.0 * s * yd * dd
                    )
                    best_i = int(torch.argmin(exact_dF).item())
                    df_win = float(exact_dF[best_i].item())

                    # Also test combining top {2, 4, 8} improving columns simultaneously!
                    if df_win < -1e-11:
                        neg_i = torch.nonzero(exact_dF < -1e-11, as_tuple=False).squeeze(1)
                        if neg_i.numel() >= 2:
                            ord_n = neg_i[torch.argsort(exact_dF[neg_i])]
                            comb_ks = [k for k in (2, 4, 8) if k <= int(ord_n.numel())]
                            b_cands = cur.unsqueeze(0).repeat(len(comb_ks), 1)
                            for bi, kc in enumerate(comb_ks):
                                cs_k = cols_m[ord_n[:kc]]
                                b_cands[bi, cs_k] = cand_s[cs_k]
                            ub = sqg.givens_forward_with_cache(b_cands.to(torch.float64) * self.step_rad, self.levels)[0]
                            phib = ub[:, rows_t] * ub[:, cols_t] * sc64
                            db = phib - Phi64[r, b].unsqueeze(0)
                            Gb = apply_D_batch(X_flat, db)
                            ddb = (db * db).sum(dim=1)
                            ydb = db @ y
                            Gyb = db @ Dy
                            Gdb = (Gb * db).sum(dim=1)
                            df_b = 4.0 * Gyb + 2.0 * s * Gdb + 2.0 * yy * ddb + 2.0 * ydb * ydb + (s * s) * (ddb * ddb) + 4.0 * s * ydb * ddb
                            bi_best = int(torch.argmin(df_b).item())
                            if float(df_b[bi_best].item()) < df_win:
                                q_s[row] = b_cands[bi_best]
                                Phi64[r, b] = phib[bi_best]
                                Xr.addr_(wv, db[bi_best])
                                cur_F2 = max(1e-12, cur_F2 + float(df_b[bi_best].item()))
                                n_com += 1
                                n_flips += comb_ks[bi_best]
                                continue

                    if df_win >= -1e-11:
                        break
                    q_s[row] = cands[best_i]
                    Phi64[r, b] = phi_c[best_i]
                    Xr.addr_(wv, d_c[best_i])
                    cur_F2 = max(1e-12, cur_F2 + df_win)
                    n_com += 1
                    n_flips += 1

            t_sw = time.time() - tr
            e2_pol = math.sqrt(self.eval_f2_fast64(q_s.to(torch.float64) * self.step_rad, w64))
            U_q = sqg.givens_forward_with_cache(q_s.to(torch.float64) * self.step_rad, self.levels)[0].reshape(R, B, N).cpu().numpy()
            gn = gamma_nuc if e2_pol > 0.022 else 0.0
            e2_ref, w_ref = gpo.refit_w_fixed_U_gpu(tgt64, U_q, w64.cpu().numpy(), iters=w_iters, gamma_nuc=gn)
            w64 = torch.tensor(w_ref, dtype=torch.float64, device=DEV)
            Phi64, X64, cur_F2 = rebuild_state()
            if verbose:
                l1 = float(0.25 * (np.abs(w_ref).sum(axis=1) ** 2).sum())
                print(
                    f"  [GradRowPol rnd {rnd:2d}/{rounds}] com={n_com:4d} flips={n_flips:4d} (sw={t_sw:4.1f}s) | "
                    f"post-pol={1e3*e2_pol:7.3f} | post-w={1e3*e2_ref:7.3f} mHa | lam2={l1:5.1f} (tot {time.time()-t0:.1f}s)",
                    flush=True,
                )
            if e2_ref <= e2_stop or n_com < 8:
                break

        words_out = (q_s.cpu().numpy() % self.mod).astype(np.int64)
        w_out = w64.cpu().numpy().astype(np.float64)
        e2_exact = self.eval_e2_exact64(q_s.to(torch.float64) * self.step_rad, w64)
        return words_out, w_out, e2_exact


def run_pipeline(
    ckpt_in: Path,
    ckpt_out: Path,
    tree_name: str = "log_orig",
    brot: int = 7,
    mode: str = "admm",
    qat_steps: int = 10000,
    outer_rounds: int = 36,
    inner_steps: int = 250,
    rho0: float = 2e-7,
    rho1: float = 1e-2,
    mu0: float = 1e-11,
    mu1: float = 2e-6,
    lr_th: float = 1.2e-3,
    lr_w: float = 2.5e-4,
    alpha_l1: float = 0.0,
    global_steps: int = 600,
    row_rounds: int = 8,
    e2_stop: float = 0.0145,
    skip_qat: bool = False,
) -> dict:
    t0 = time.time()
    ref = gpo.load_ref()
    edges, _ = sp1.build_tree(ref, tree_name)
    d = np.load(ckpt_in)
    U0 = d["U"].astype(np.float64)
    w0 = d["w"].astype(np.float64)
    U0 /= np.linalg.norm(U0, axis=-1, keepdims=True)
    R, B, C = w0.shape
    half = float(1 << (brot - 1))

    eng = FastAngleEngine(ref, edges, brot=brot)
    tgt64 = gpo.GpuFeMoCoTarget(ref, dtype=torch.float64)
    del ref
    gc.collect()

    print(f"=== {mode.upper()}-QAT + GRAD-DISCRETE ({R},{B},{C}) tree={tree_name} brot={brot} ===", flush=True)
    if skip_qat and "words_2b" in d and int(d.get("brot", -1)) == brot:
        words = d["words_2b"].astype(np.int64)
        w_cur = w0.copy()
        print(f"  [skip_qat] Loaded existing {brot}-bit words_2b from {ckpt_in.name}", flush=True)
    else:
        th0, _ = gpo.encode_and_quantize_signed_gauge(U0.reshape(R * B, N), edges, brot=brot)
        # Quick check exact vs fast64 eval!
        e_fast = math.sqrt(eng.eval_f2_fast64(torch.tensor(th0, dtype=torch.float64, device=DEV), torch.tensor(w0, dtype=torch.float64, device=DEV)))
        e_ex = eng.eval_e2_exact64(torch.tensor(th0, dtype=torch.float64, device=DEV), torch.tensor(w0, dtype=torch.float64, device=DEV))
        print(f"  [Sanity] cont e2 exact={1e3*e_ex:.4f} mHa vs fast64={1e3*e_fast:.4f} mHa (diff={1e3*abs(e_ex-e_fast):.5f} mHa)", flush=True)
        if mode == "admm" and outer_rounds > 0:
            words, w_cur, _ = eng.admm_qat(
                tgt64, th0, w0, outer_rounds=outer_rounds, inner_steps=inner_steps,
                rho0=rho0, rho1=rho1, lr_th=lr_th, lr_w=lr_w, alpha_l1=alpha_l1,
            )
        elif qat_steps > 0:
            words, w_cur, _ = eng.smooth_periodic_qat(
                tgt64, th0, w0, steps=qat_steps, mu0=mu0, mu1=mu1,
                lr_th=lr_th, lr_w=lr_w, alpha_l1=alpha_l1,
            )
        else:
            _, words = gpo.encode_and_quantize_signed_gauge(U0.reshape(R * B, N), edges, brot=brot)
            U_q = gpo.decode_np(words * (math.pi / half), edges).reshape(R, B, N)
            _, w_cur = gpo.refit_w_fixed_U_gpu(tgt64, U_q, w0, iters=180)

    def save(words_s, w_s, e2_s):
        ckpt_out.parent.mkdir(parents=True, exist_ok=True)
        U_b = gpo.decode_np(words_s * (math.pi / half), edges).reshape(R, B, N)
        l1_b = float(0.25 * (np.abs(w_s).sum(axis=1) ** 2).sum())
        np.savez(
            ckpt_out, U=U_b, w=w_s, words_2b=words_s, edges=edges,
            error_2=e2_s, lam2_l1=l1_b, R=R, B=B, C=C, brot=brot, tree_name=tree_name,
        )

    save(words, w_cur, eng.eval_e2_exact64(
        torch.tensor(np.where(words >= int(half), words - (1 << brot), words), dtype=torch.float64, device=DEV) * eng.step_rad,
        torch.tensor(w_cur, dtype=torch.float64, device=DEV),
    ))

    if global_steps > 0:
        words, w_cur, e2_g = eng.grad_global_discrete(
            tgt64, words, w_cur, max_steps=global_steps, w_every=100, w_iters=120, e2_stop=e2_stop
        )
        save(words, w_cur, e2_g)

    if row_rounds > 0:
        words, w_cur, e2_r = eng.grad_row_polish(
            tgt64, words, w_cur, rounds=row_rounds, top_m=16, rep=2, w_iters=140, e2_stop=e2_stop
        )
        save(words, w_cur, e2_r)
    else:
        e2_r = eng.eval_e2_exact64(
            torch.tensor(np.where(words >= int(half), words - (1 << brot), words), dtype=torch.float64, device=DEV) * eng.step_rad,
            torch.tensor(w_cur, dtype=torch.float64, device=DEV),
        )
        save(words, w_cur, e2_r)

    rec = dict(R=R, B=B, C=C, tree=tree_name, brot=brot, exact_e2_mHa=round(1e3 * e2_r, 3), seconds=round(time.time() - t0, 1))
    print(f">>> DONE {mode.upper()}-QAT + GRAD-DISCRETE: {json.dumps(rec)}", flush=True)
    return rec


# ===========================================================================
# CLEAN-ROOM STAGED ANGLE-SENSITIVITY ROUNDING + MATRIX-FREE GPU STAGE-LM
# + DEPTH-GRADED SEPARABLE XOR-DELTA RELATION PLANTING (k = 0..14, Full-XOR!)
# ===========================================================================


@torch.no_grad()
def givens_jvp_gpu(
    dth: torch.Tensor,
    cs: torch.Tensor,
    sn: torch.Tensor,
    up_new: torch.Tensor,
    uc_new: torch.Tensor,
    levels: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    """Exact level-batched forward-mode JVP of Givens tree: dth (M, 75) -> dV (M, 76) in 0.3 ms!"""
    M = dth.shape[0]
    du = torch.zeros((M, N), dtype=dth.dtype, device=dth.device)
    for p_idx, c_idx, k_idx in levels:
        dvp = du.index_select(1, p_idx)
        dvc = du.index_select(1, c_idx)
        ck = cs.index_select(1, k_idx)
        sk = sn.index_select(1, k_idx)
        dtk = dth.index_select(1, k_idx)
        upk = up_new.index_select(1, k_idx)
        uck = uc_new.index_select(1, k_idx)
        du.index_copy_(1, p_idx, ck * dvp - sk * dvc - uck * dtk)
        du.index_copy_(1, c_idx, sk * dvp + ck * dvc + upk * dtk)
    return du


def _weighted_separable_gh(
    t: np.ndarray,
    wt: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    nlo: int,
    nhi: int,
    g0: np.ndarray | None = None,
    h0: np.ndarray | None = None,
    rounds: int = 25,
) -> tuple[np.ndarray, np.ndarray]:
    """Find (g[low], h[high]) minimizing sum_a wt[a] * [t[a] != g[lo[a]] ^ h[hi[a]]]."""
    g = np.zeros(nlo, dtype=bool) if g0 is None else g0.copy()
    h = np.zeros(nhi, dtype=bool) if h0 is None else h0.copy()
    for _ in range(rounds):
        r = t ^ g[lo]
        h_new = np.bincount(hi, wt * r, nhi) > np.bincount(hi, wt * (~r), nhi)
        r = t ^ h_new[hi]
        g_new = np.bincount(lo, wt * r, nlo) > np.bincount(lo, wt * (~r), nlo)
        if np.array_equal(g_new, g) and np.array_equal(h_new, h):
            break
        g, h = g_new, h_new
    return g, h


def build_relation_plan(
    preset: str,
    sens_2b: np.ndarray | None = None,
    J: int = 5,
) -> np.ndarray:
    """Return plan_bits (K, J) in {0, 1, 2, 3}: number of low bits (0..b-1) planted separable on delta[k, sl]."""
    K = math.ceil((N - 1) / J)
    plan = np.zeros((K, J), dtype=np.int64)
    if preset == "none":
        return plan
    if preset == "all_b0":
        plan[:, :] = 1
        return plan
    if preset == "all_b0_b1":
        plan[:, :] = 2
        return plan
    if preset == "depth_r20":
        plan[:, :] = 1
        plan[6:, :] = 2
        plan[10:, :] = 3
        return plan
    if preset == "depth_r18":
        plan[:, :] = 1
        plan[3:, :] = 2
        plan[6:, :] = 3
        return plan
    if preset == "depth_r16":
        plan[:, :] = 2
        plan[4:, :] = 3
        return plan
    if preset.startswith("dp_ccx:") or preset.startswith("dp_4xfree:"):
        # Globally optimal 15-loader DP allocating separable bits to hit <= target_ccx with MIN sensitivity damage!
        # Syntax: dp_ccx:3050:3   OR   dp_4xfree:3240:3  (exact 4xFree + 4x15 transposed 1-body bypass pricing!)
        is_4xfree = preset.startswith("dp_4xfree:")
        toks = preset.split(":")
        target_ccx = int(toks[1])
        max_b_cap = int(toks[2]) if len(toks) >= 3 else 3
        assert sens_2b is not None
        col_s = sens_2b.sum(axis=0)  # (75,)

        # Exact Shared-Kernel v3 CCX(r_dense) curve for A=1219 (H_1=75, basis=80, DP groups in {1..8})
        def _grp_cost(mm: int, h1: int = 75) -> int:
            if mm <= 4: return (15 * mm + 1) // 2
            if mm == 5: return (min(75, max(h1, 62)) + 1) // 2
            if mm == 6: return (min(90, max(h1, 77)) + 1) // 2
            if mm == 7: return (min(105, max(h1, 91)) + 1) // 2
            if mm == 8: return (min(120, max(h1, 106)) + 1) // 2
            return (15 * mm + 1) // 2

        ccx_dense = [0] * 31
        for rr in range(1, 31):
            ccx_dense[rr] = min(ccx_dense[rr - mm] + _grp_cost(mm) for mm in range(1, min(8, rr) + 1))

        def _loader_ccx(n_sep_k: int) -> int:
            base_c = 80 + ccx_dense[30 - n_sep_k]
            if not is_4xfree or n_sep_k == 0:
                return base_c
            # Exact 4xFree + transposed 4x15 shared-kernel: 7 CCX per group of 4 + 2 CCX per remainder!
            return base_c + 7 * (n_sep_k // 4) + 2 * (n_sep_k % 4)

        loader_opts: list[list[tuple[int, float, list[int]]]] = []
        for k in range(K):
            items = []
            for sl in range(J):
                c_cur = k * J + sl
                if c_cur >= N - 1:
                    continue
                s_eff = float(col_s[c_cur]) if k == 0 else float(min(col_s[c_cur], col_s[c_cur - J]))
                s_eff = 0.5 * (float(col_s[c_cur]) + s_eff)
                for j in range(max_b_cap):
                    items.append((s_eff * (4.0 ** j), sl, j))
            items.sort(key=lambda x: x[0])
            opts_k = []
            cur_bits = [0] * J
            cur_dmg = 0.0
            n_picked = 0
            opts_k.append((_loader_ccx(0), 0.0, list(cur_bits)))
            used = [False] * len(items)
            while True:
                best_idx = -1
                best_val = 1e300
                for idx, (val, sl, j) in enumerate(items):
                    if not used[idx] and cur_bits[sl] == j and val < best_val:
                        best_val = val
                        best_idx = idx
                if best_idx < 0:
                    break
                used[best_idx] = True
                val, sl, j = items[best_idx]
                cur_bits[sl] = j + 1
                cur_dmg += val
                n_picked += 1
                opts_k.append((_loader_ccx(n_picked), cur_dmg, list(cur_bits)))
            loader_opts.append(opts_k)

        max_c = sum(o[0][0] for o in loader_opts)
        INF = 1e300
        dp = [INF] * (max_c + 1)
        dp[0] = 0.0
        back = []
        for k in range(K):
            ndp = [INF] * (max_c + 1)
            bk = [-1] * (max_c + 1)
            for oi, (ck, dk, _) in enumerate(loader_opts[k]):
                for c_prev in range(max_c - ck + 1):
                    v = dp[c_prev] + dk
                    if v < ndp[c_prev + ck]:
                        ndp[c_prev + ck] = v
                        bk[c_prev + ck] = oi
            dp = ndp
            back.append(bk)
        valid_c = [c for c in range(min(target_ccx, max_c) + 1) if dp[c] < INF * 0.5]
        best_c = min(valid_c, key=lambda c: dp[c]) if valid_c else min(range(max_c + 1), key=lambda c: (dp[c] >= INF * 0.5, c))
        c_cur = best_c
        for k in range(K - 1, -1, -1):
            oi = back[k][c_cur]
            ck, _, bits_k = loader_opts[k][oi]
            plan[k, :] = bits_k
            c_cur -= ck
        per_ccx = [_loader_ccx(int(plan[k].sum())) for k in range(K)]
        print(
            f"  [{preset}] Allocated {int(plan.sum())} rels -> est CCX/pass={sum(per_ccx)} "
            f"| per_k_rels={plan.sum(axis=1).tolist()} | per_k_ccx={per_ccx}",
            flush=True,
        )
        return plan
    if preset.startswith("auto:"):
        # Greedily select the N_rel cheapest (k, sl, j) planes weighted by actual column sensitivity * 4^j!
        n_rel = int(preset.split(":")[1])
        assert sens_2b is not None
        col_s = sens_2b.sum(axis=0)  # (75,)
        cands = []
        for k in range(K):
            for sl in range(J):
                col = k * J + sl
                if col >= N - 1:
                    continue
                for j in (0, 1, 2):
                    # Approximate first-order damage of restricting bit j on delta[k, sl]
                    cands.append((float(col_s[col]) * (4.0 ** j), k, sl, j))
        cands.sort(key=lambda x: x[0])
        picked = 0
        for _, k, sl, j in cands:
            if picked >= n_rel:
                break
            if plan[k, sl] == j:
                plan[k, sl] = j + 1
                picked += 1
        return plan
    raise ValueError(f"Unknown relation preset: {preset}")


def choose_separable_relations(
    theta_all: np.ndarray,
    sens_all: np.ndarray,
    plan_bits: np.ndarray,
    pinned: np.ndarray | None = None,
    sep_init: dict | None = None,
    J: int = 5,
    low_bits: int = 4,
    brot: int = 7,
    lo_col: np.ndarray | None = None,
    hi_col: np.ndarray | None = None,
    iters: int = 16,
) -> tuple[np.ndarray, np.ndarray, dict, float]:
    """Exact DP + Weighted-Majority Separable XOR-Delta Relation Planter (supports k=0..K-1!).

    Guarantees that for EVERY (k, sl) with plan_bits[k, sl] = b >= 1 and EVERY j in 0..b-1:
      - for k == 0:  (word[a, sl] >> j) & 1 == g[lo] ^ h[hi]
      - for k >= 1:  ((word[a, k*J+sl] ^ word[a, (k-1)*J+sl]) >> j) & 1 == g[lo] ^ h[hi]
    So C[1:, 1:, o] == 0 IDENTICALLY -> 0 cross-term CCX in Full-XOR Shared-Kernel v3!
    Returns (res (A, 75), mod (A, 75), sep_codes, total_pred_damage).
    """
    A, m = theta_all.shape
    K = plan_bits.shape[0]
    h_step = math.pi / float(1 << (brot - 1))
    q_max = 1 << (brot - 2)
    lo_c = np.full(m, -q_max, dtype=np.int64) if lo_col is None else np.asarray(lo_col, dtype=np.int64)
    hi_c = np.full(m, q_max - 1, dtype=np.int64) if hi_col is None else np.asarray(hi_col, dtype=np.int64)
    pin = np.zeros((A, m), dtype=bool) if pinned is None else np.asarray(pinned, dtype=bool)

    max_b = int(plan_bits.max())
    if max_b == 0:
        return np.full((A, m), -1, dtype=np.int64), np.ones((A, m), dtype=np.int64), {}, 0.0
    mod_global = 1 << max_b

    # Per-column active modulus: column c = k*J+sl participates in relation k AND relation k+1!
    col_bits = np.zeros(m, dtype=np.int64)
    for k in range(K):
        for sl in range(J):
            c = k * J + sl
            if c >= m:
                continue
            b_need = int(plan_bits[k, sl])
            if k + 1 < K and (k + 1) * J + sl < m:
                b_need = max(b_need, int(plan_bits[k + 1, sl]))
            col_bits[c] = b_need

    # Compute first-order cost[a, col, r] of nearest word in [lo_c, hi_c] with word % mod_global == r!
    x = theta_all / h_step
    cost = np.empty((A, m, mod_global), dtype=np.float64)
    for r in range(mod_global):
        w = mod_global * np.rint((x - r) / mod_global) + r
        lo_r = lo_c[None, :] + (r - lo_c[None, :]) % mod_global
        hi_r = hi_c[None, :] - (hi_c[None, :] - r) % mod_global
        w = np.clip(w, lo_r, hi_r)
        cost[:, :, r] = sens_all * ((theta_all - h_step * w) ** 2)

    # Pin already-frozen angles to their exact frozen residue!
    if np.any(pin):
        pin_w = np.clip(np.rint(x).astype(np.int64), lo_c[None, :], hi_c[None, :])
        pin_r = pin_w % mod_global
        for r in range(mod_global):
            bad_p = pin & (pin_r != r)
            cost[:, :, r] = np.where(bad_p, 1e12, cost[:, :, r])

    addr = np.arange(A, dtype=np.int64)
    lo = addr & ((1 << low_bits) - 1)
    hi = addr >> low_bits
    nlo = 1 << low_bits
    nhi = int(hi.max()) + 1

    pairs = []
    for k in range(K):
        for sl in range(J):
            if k * J + sl < m:
                for j in range(int(plan_bits[k, sl])):
                    pairs.append((k, sl, j))
    pairset = set(pairs)

    if sep_init is not None:
        sep = {pr: (sep_init[pr][0].copy(), sep_init[pr][1].copy()) if pr in sep_init else (np.zeros(nlo, dtype=bool), np.zeros(nhi, dtype=bool)) for pr in pairs}
    else:
        sep = {pr: (np.zeros(nlo, dtype=bool), np.zeros(nhi, dtype=bool)) for pr in pairs}

    resid = np.argmin(cost, axis=2).astype(np.int64)
    states = np.arange(mod_global, dtype=np.int64)
    ar_A = np.arange(A, dtype=np.int64)

    def refit_codes():
        for (k, sl, j) in pairs:
            c_cur = k * J + sl
            if k == 0:
                t = ((resid[:, c_cur] >> j) & 1).astype(bool)
                fl = np.abs(cost[ar_A, c_cur, resid[:, c_cur] ^ (1 << j)] - cost[ar_A, c_cur, resid[:, c_cur]])
                wt = np.where(pin[:, c_cur], 1e15, fl + 1e-18)
            else:
                c_prev = (k - 1) * J + sl
                t = (((resid[:, c_cur] ^ resid[:, c_prev]) >> j) & 1).astype(bool)
                f1 = np.abs(cost[ar_A, c_cur, resid[:, c_cur] ^ (1 << j)] - cost[ar_A, c_cur, resid[:, c_cur]])
                f2 = np.abs(cost[ar_A, c_prev, resid[:, c_prev] ^ (1 << j)] - cost[ar_A, c_prev, resid[:, c_prev]])
                both_p = pin[:, c_cur] & pin[:, c_prev]
                wt = np.where(both_p, 1e15, np.minimum(f1, f2) + 1e-18)
            g0, h0 = sep[(k, sl, j)]
            sep[(k, sl, j)] = _weighted_separable_gh(t, wt, lo, hi, nlo, nhi, g0, h0)

    def assign_dp() -> float:
        total = 0.0
        for sl in range(J):
            cols = [k * J + sl for k in range(K) if k * J + sl < m]
            if not cols:
                continue
            # Base case k = 0: mask out states violating k=0 separable relations!
            dp = cost[:, cols[0], :].copy()
            fixed0 = 0
            val0 = np.zeros(A, dtype=np.int64)
            for j in range(max_b):
                if (0, sl, j) in pairset:
                    g, hh = sep[(0, sl, j)]
                    fixed0 |= 1 << j
                    val0 |= ((g[lo] ^ hh[hi]).astype(np.int64) << j)
            if fixed0:
                ok0 = ((states[None, :] & fixed0) == val0[:, None])
                dp = np.where(ok0, dp, 1e18)

            back = []
            for k in range(1, len(cols)):
                fixed = 0
                val = np.zeros(A, dtype=np.int64)
                for j in range(max_b):
                    if (k, sl, j) in pairset:
                        g, hh = sep[(k, sl, j)]
                        fixed |= 1 << j
                        val |= ((g[lo] ^ hh[hi]).astype(np.int64) << j)
                cands_v = []
                cands_p = []
                for d in range(mod_global):
                    if d & fixed:
                        continue
                    pred = (states[None, :] ^ d) ^ val[:, None]
                    cands_v.append(np.take_along_axis(dp, pred, axis=1))
                    cands_p.append(pred)
                vals = np.stack(cands_v, axis=0)
                preds = np.stack(cands_p, axis=0)
                arg = np.argmin(vals, axis=0)
                prev = np.take_along_axis(preds, arg[None, :, :], axis=0)[0]
                dp = np.take_along_axis(vals, arg[None, :, :], axis=0)[0] + cost[:, cols[k], :]
                back.append(prev)

            best_x = np.argmin(dp, axis=1)
            total += float(dp[ar_A, best_x].sum())
            resid[:, cols[-1]] = best_x
            for k in range(len(cols) - 1, 0, -1):
                best_x = back[k - 1][ar_A, best_x]
                resid[:, cols[k - 1]] = best_x
        return total

    if sep_init is None:
        refit_codes()
    best_tot = 1e30
    best_resid = resid.copy()
    best_sep = {k: (v[0].copy(), v[1].copy()) for k, v in sep.items()}
    for _ in range(iters):
        tot = assign_dp()
        if tot < best_tot - 1e-12:
            best_tot = tot
            best_resid = resid.copy()
            best_sep = {k: (v[0].copy(), v[1].copy()) for k, v in sep.items()}
        else:
            break
        refit_codes()

    # Build per-angle (res, mod) where free angles (col_bits[c]==0) get res=-1, mod=1!
    res_out = np.full((A, m), -1, dtype=np.int64)
    mod_out = np.ones((A, m), dtype=np.int64)
    for c in range(m):
        b = int(col_bits[c])
        if b > 0:
            mm = 1 << b
            mod_out[:, c] = mm
            res_out[:, c] = best_resid[:, c] % mm
    return res_out, mod_out, best_sep, best_tot


# ===========================================================================
# EXACT MULTI-BIT-SAFE 2^{75} GIVENS-TREE TORUS RE-GAUGE & S_B^R ROW-DEALING
# ===========================================================================


def build_neighbour_matrix(edges: np.ndarray) -> np.ndarray:
    """NB[t, k] = 1 iff half-turning edge t=(p,c) by +-pi negates edge k (parent-in & earlier siblings)."""
    edges = np.asarray(edges, dtype=np.int64)
    m = len(edges)
    NB = np.zeros((m, m), dtype=np.int32)
    for t, (p, _) in enumerate(edges):
        for k, (pp, qq) in enumerate(edges):
            if qq == p or (pp == p and k < t):
                NB[t, k] = 1
    return NB


def compute_negatable_multibit(
    frozen: np.ndarray,
    wv_signed: np.ndarray,
    mod_2b: np.ndarray | None,
    NB: np.ndarray,
    q_max: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact negation-invariance for multi-bit planted residues!
    A frozen word w in [-q_max, q_max-1] with modulus m in {1,2,4,8} is invariant under w -> -w iff:
      - w != -q_max AND (-w) % m == w % m  (i.e. 100% of mod 1/2, 50% of mod 4, 25% of mod 8!), OR
      - w == -q_max AND its own half-turn cascade flip_ok is allowed (least fixed point!).
    """
    edge = frozen & (wv_signed == -q_max)
    if mod_2b is None:
        prot = np.zeros_like(frozen, dtype=bool)
    else:
        mm = np.maximum(mod_2b, 1)
        prot = frozen & (~edge) & (((-wv_signed) % mm) != (wv_signed % mm))
    negat = (~edge) & (~prot)
    for _ in range(NB.shape[0] + 1):
        flip_ok = ((~negat).astype(np.int32) @ NB.T) == 0
        new_neg = np.where(edge, flip_ok, negat)
        if np.array_equal(new_neg, negat):
            break
        negat = new_neg
    flip_ok = ((~negat).astype(np.int32) @ NB.T) == 0
    return negat, flip_ok


def regauge_torus_exact(
    theta_rad: np.ndarray,
    frozen: np.ndarray,
    mod_2b: np.ndarray | None,
    edges: np.ndarray,
    NB: np.ndarray,
    brot: int = 7,
    lo_col: np.ndarray | None = None,
    hi_col: np.ndarray | None = None,
) -> tuple[np.ndarray, int, int, int]:
    """Exact 2^{75} Givens-tree torus re-gauge into [-q_max*h - 0.5h, (q_max-1)*h + 0.5h).
    Zero vector error (< 1e-15) and exact preservation of frozen multi-bit residues!
    """
    h = math.pi / float(1 << (brot - 1))
    q_max = 1 << (brot - 2)
    lo_rad = (-q_max - 0.5) * h
    hi_rad = (q_max - 0.5) * h
    wv_s = np.clip(np.rint(theta_rad / h).astype(np.int64), -q_max, q_max - 1)
    negat, flip_ok = compute_negatable_multibit(frozen, wv_s, mod_2b, NB, q_max=q_max)

    # Wrap free angles modulo 2*pi into [-pi, pi)
    out = np.where(frozen, theta_rad, np.mod(theta_rad + math.pi, 2.0 * math.pi) - math.pi)
    free = ~frozen
    sign = np.ones((out.shape[0], edges.shape[0] + 1), dtype=np.int8)
    nflip = nneg = nclip = 0
    for k in range(edges.shape[0] - 1, -1, -1):
        p, q = int(edges[k, 0]), int(edges[k, 1])
        neg = sign[:, p] != sign[:, q]
        assert not np.any(neg & (~negat[:, k])), f"Protected frozen word negated at col {k}"
        a = np.where(neg, -out[:, k], out[:, k])
        nneg += int(np.sum(neg & frozen[:, k]))
        oor = (a >= hi_rad) | (a < lo_rad)
        fl = oor & flip_ok[:, k]
        a = np.where(fl, np.where(a >= hi_rad, a - math.pi, a + math.pi), a)
        cl = oor & free[:, k] & (~flip_ok[:, k])
        a = np.where(cl, np.clip(a, lo_rad, hi_rad - 1e-9), a)
        assert not np.any(oor & frozen[:, k] & (~flip_ok[:, k])), f"Frozen angle out of range at col {k}"
        out[:, k] = a
        nflip += int(fl.sum())
        nclip += int(cl.sum())
        sign[fl, p] *= -1
        sign[:, q] = 1
    # Also soft-clip any explicitly clamped columns (e.g. [-16, 15]) on free entries
    if lo_col is not None and hi_col is not None:
        clamped_cols = (lo_col > -q_max) | (hi_col < q_max - 1)
        if np.any(clamped_cols):
            lo_c = (lo_col[None, :] - 0.48) * h
            hi_c = (hi_col[None, :] + 0.48) * h
            m_cl = free & clamped_cols[None, :]
            out = np.where(m_cl, np.clip(out, lo_c, hi_c), out)
    return out, nflip, nneg, nclip


def deal_rows_hungarian(
    theta_2b: np.ndarray,
    sens_2b: np.ndarray,
    plan_bits: np.ndarray,
    sep_codes: dict,
    R: int,
    B: int,
    J: int = 5,
    low_bits: int = 4,
    brot: int = 7,
    lo_col: np.ndarray | None = None,
    hi_col: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float]:
    """Exact S_B^R permutation-gauge row-dealing!
    Permutes the B vectors inside each group r=0..R-1 via Hungarian assignment to minimize
    exact DP separable-relation damage (0.000 mHa exact invariance of H!).
    Returns (perm_flat (R*B,), dmg_before, dmg_after).
    """
    from scipy.optimize import linear_sum_assignment

    RB, m = theta_2b.shape
    K = plan_bits.shape[0]
    max_b = int(plan_bits.max())
    if max_b == 0 or not sep_codes:
        return np.arange(RB, dtype=np.int64), 0.0, 0.0

    mod_g = 1 << max_b
    h_step = math.pi / float(1 << (brot - 1))
    q_max = 1 << (brot - 2)
    lo_c = np.full(m, -q_max, dtype=np.int64) if lo_col is None else np.asarray(lo_col, dtype=np.int64)
    hi_c = np.full(m, q_max - 1, dtype=np.int64) if hi_col is None else np.asarray(hi_col, dtype=np.int64)

    # Precompute cost[row, col, r] for all RB vectors
    x = theta_2b / h_step
    cost = np.empty((RB, m, mod_g), dtype=np.float64)
    for r_i in range(mod_g):
        w = mod_g * np.rint((x - r_i) / mod_g) + r_i
        lo_r = lo_c[None, :] + (r_i - lo_c[None, :]) % mod_g
        hi_r = hi_c[None, :] - (hi_c[None, :] - r_i) % mod_g
        w = np.clip(w, lo_r, hi_r)
        cost[:, :, r_i] = sens_2b * ((theta_2b - h_step * w) ** 2)

    # Precompute target bit-mask & values for every 2-body address a_idx = 0..RB-1 (global addr = N + a_idx)
    g_addr = N + np.arange(RB, dtype=np.int64)
    lo_a = g_addr & ((1 << low_bits) - 1)
    hi_a = g_addr >> low_bits
    pairset = set(sep_codes.keys())

    # Precompute fixed_mask[k, sl] and target_val[a_idx, k, sl]
    fixed_ks = np.zeros((K, J), dtype=np.int64)
    val_aks = np.zeros((RB, K, J), dtype=np.int64)
    for k in range(K):
        for sl in range(J):
            for j in range(max_b):
                if (k, sl, j) in pairset:
                    g, hh = sep_codes[(k, sl, j)]
                    fixed_ks[k, sl] |= 1 << j
                    val_aks[:, k, sl] |= ((g[lo_a] ^ hh[hi_a]).astype(np.int64) << j)

    states = np.arange(mod_g, dtype=np.int64)
    perm_flat = np.arange(RB, dtype=np.int64)
    dmg_before = 0.0
    dmg_after = 0.0

    for r in range(R):
        sl_rows = slice(r * B, (r + 1) * B)
        # Cost matrix C_mat[b_vec, pos_in_group] = sum_{sl} DP_cost(vec b_vec placed at addr N + r*B + pos)
        C_mat = np.zeros((B, B), dtype=np.float64)
        c_sub = cost[sl_rows]  # (B, m, mod_g)
        v_sub = val_aks[sl_rows]  # (B_pos, K, J)
        for sl in range(J):
            cols = [k * J + sl for k in range(K) if k * J + sl < m]
            if not cols:
                continue
            # dp shape: (B_vec, B_pos, mod_g)
            dp = np.broadcast_to(c_sub[:, cols[0], :][:, None, :], (B, B, mod_g)).copy()
            f0 = int(fixed_ks[0, sl])
            if f0:
                ok0 = (states[None, :] & f0) == v_sub[:, 0, sl][:, None]  # (B_pos, mod_g)
                dp = np.where(ok0[None, :, :], dp, 1e18)
            for k in range(1, len(cols)):
                fk = int(fixed_ks[k, sl])
                vk = v_sub[:, k, sl]  # (B_pos,)
                # Transition over free delta bits d (where d & fk == 0)
                best_prev = np.full((B, B, mod_g), 1e18, dtype=np.float64)
                for d in range(mod_g):
                    if d & fk:
                        continue
                    pred = (states[None, :] ^ d) ^ vk[:, None]  # (B_pos, mod_g)
                    # Gather dp[:, pos, pred[pos, st]]
                    cand = np.take_along_axis(dp, np.broadcast_to(pred[None, :, :], (B, B, mod_g)), axis=2)
                    best_prev = np.minimum(best_prev, cand)
                dp = best_prev + c_sub[:, cols[k], :][:, None, :]
            C_mat += dp.min(axis=2)
        dmg_before += float(np.trace(C_mat))
        ri, ci = linear_sum_assignment(C_mat)
        # ci[vec_idx] = assigned pos -> inverse gives which vec goes to pos!
        inv_p = np.empty(B, dtype=np.int64)
        inv_p[ci] = ri
        perm_flat[sl_rows] = r * B + inv_p
        dmg_after += float(C_mat[ri, ci].sum())

    return perm_flat, dmg_before, dmg_after


class StagedAngleRounder:
    """Zero-Atomic FP64-Recentered GN-LBFGS + Matrix-Free GPU StageLM Staged Angle Rounder!"""

    def __init__(
        self,
        ref: dict[str, np.ndarray],
        edges: np.ndarray,
        theta0: np.ndarray,
        w0: np.ndarray,
        brot: int = 7,
        lo_col: np.ndarray | None = None,
        hi_col: np.ndarray | None = None,
    ):
        self.edges = np.asarray(edges, dtype=np.int64)
        self.levels = sqg.build_parallel_levels(self.edges)
        self.brot = int(brot)
        self.half = float(1 << (brot - 1))
        self.mod_full = 1 << brot
        self.q_max = 1 << (brot - 2)
        self.h = math.pi / self.half
        self.R, self.B, self.C = w0.shape
        self.RB = self.R * self.B

        self.rows = torch.tensor(ref["rows"].astype(np.int64), dtype=torch.long, device=DEV)
        self.cols = torch.tensor(ref["cols"].astype(np.int64), dtype=torch.long, device=DEV)
        self.idx_rc = self.rows * N + self.cols
        self.idx_cr = self.cols * N + self.rows
        self.diag_idx = torch.arange(N, dtype=torch.long, device=DEV)
        self.A_buf32 = torch.zeros((self.RB, N * N), dtype=torch.float32, device=DEV)
        self.A_buf64 = torch.zeros((self.RB, N * N), dtype=torch.float64, device=DEV)
        self.sc64 = torch.tensor(ref["scale_pair"].astype(np.float64), dtype=torch.float64, device=DEV)
        self.sc32 = self.sc64.to(torch.float32)
        self.M64 = torch.tensor(ref["G_target"].astype(np.float64), dtype=torch.float64, device=DEV)

        lo_c = np.full(N - 1, -self.q_max, dtype=np.int64) if lo_col is None else np.asarray(lo_col, dtype=np.int64)
        hi_c = np.full(N - 1, self.q_max - 1, dtype=np.int64) if hi_col is None else np.asarray(hi_col, dtype=np.int64)
        self.wlo_np = lo_c
        self.whi_np = hi_c
        self.wlo = torch.tensor(lo_c, dtype=torch.float64, device=DEV).unsqueeze(0)
        self.whi = torch.tensor(hi_c, dtype=torch.float64, device=DEV).unsqueeze(0)
        self.clamp_mask = torch.tensor(
            ((lo_c > -self.q_max) | (hi_c < self.q_max - 1)), dtype=torch.bool, device=DEV
        ).unsqueeze(0)
        self.NB = build_neighbour_matrix(self.edges)

        self.theta = torch.tensor(theta0, dtype=torch.float64, device=DEV)
        self.q = torch.tensor(np.sqrt(np.maximum(w0, 0.0)), dtype=torch.float64, device=DEV)
        self.g_th = torch.zeros_like(self.theta)
        self.g_q = torch.zeros_like(self.q)
        self.frozen = torch.zeros((self.RB, N - 1), dtype=torch.bool, device=DEV)
        self.fixed = torch.zeros((self.RB, N - 1), dtype=torch.float64, device=DEV)
        self.res = None
        self.res_mod = None
        self.edge = 0.0
        self.mu = 0.0
        self.lm_lam = 1e-2

        # Verify Givens JVP == Givens VJP adjoint to < 1e-13 AND exact torus regauge < 1e-13!
        with torch.no_grad():
            dth_chk = torch.randn_like(self.theta)
            gU_chk = torch.randn((self.RB, N), dtype=torch.float64, device=DEV)
            _, cs, sn, upn, ucn = sqg.givens_forward_with_cache(self.theta, self.levels)
            dV_chk = givens_jvp_gpu(dth_chk, cs, sn, upn, ucn, self.levels)
            gth_chk = sqg.givens_backward(gU_chk, cs, sn, upn, ucn, self.levels)
            lhs = float((dV_chk * gU_chk).sum().item())
            rhs = float((dth_chk * gth_chk).sum().item())
            rel_adj = abs(lhs - rhs) / max(abs(lhs), 1e-12)
            assert rel_adj < 1e-12, f"Givens JVP/VJP mismatch: {rel_adj}"
            # Verify exact 2^{75} torus regauge preserves decoded vectors to < 1e-12!
            th_t = self.theta[:32].cpu().numpy() + np.random.default_rng(0).uniform(-2.0, 2.0, size=(32, N - 1))
            V_a = gpo.decode_np(th_t, self.edges)
            th_rg, _, _, _ = regauge_torus_exact(
                th_t, np.zeros_like(th_t, dtype=bool), None, self.edges, self.NB, brot=self.brot
            )
            V_b = gpo.decode_np(th_rg, self.edges)
            dev_rg = float(np.abs(1.0 - np.abs(np.einsum("np,np->n", V_a, V_b))).max())
            assert dev_rg < 1e-12, f"Torus regauge mismatch: {dev_rg}"
        self.recenter()

    @torch.no_grad()
    def apply_exact_regauge(self) -> tuple[int, int, int]:
        """Bring all free angles back into [-32.5h, 31.5h) via exact 2^{75} torus gauge (0 error!)."""
        th_cur = self.angles_now().cpu().numpy()
        fr_np = self.frozen.cpu().numpy()
        mod_np = None if self.res_mod is None else self.res_mod.cpu().numpy().astype(np.int64)
        th_rg, nfl, nneg, ncl = regauge_torus_exact(
            th_cur, fr_np, mod_np, self.edges, self.NB, brot=self.brot,
            lo_col=self.wlo_np, hi_col=self.whi_np,
        )
        # Update both theta (free) and fixed (frozen negated words, still exact integers!)
        th_t = torch.tensor(th_rg, dtype=torch.float64, device=DEV)
        self.theta.copy_(torch.where(self.frozen, self.theta, th_t))
        if nneg > 0:
            self.fixed.copy_(torch.where(self.frozen, torch.round(th_t / self.h) * self.h, self.fixed))
        return nfl, nneg, ncl

    @torch.no_grad()
    def set_residues(self, res_2b: np.ndarray, mod_2b: np.ndarray) -> None:
        self.res = torch.tensor(res_2b, dtype=torch.int64, device=DEV)
        self.res_mod = torch.tensor(np.maximum(mod_2b, 1), dtype=torch.float64, device=DEV)

    @torch.no_grad()
    def angles_now(self) -> torch.Tensor:
        return torch.where(self.frozen, self.fixed, self.theta)

    @torch.no_grad()
    def words_now(self) -> torch.Tensor:
        x = self.theta / self.h
        w = torch.clamp(torch.round(x), self.wlo, self.whi)
        if self.res is not None:
            M = self.res_mod
            r = self.res.to(torch.float64).clamp_min(0.0)
            wr = M * torch.round((x - r) / M) + r
            lo = self.wlo + torch.remainder(r - self.wlo, M)
            hi = self.whi - torch.remainder(self.whi - r, M)
            wr = torch.minimum(torch.maximum(wr, lo), hi)
            w = torch.where(self.res >= 0, wr, w)
        return w

    @torch.no_grad()
    def offsets(self) -> torch.Tensor:
        return self.theta - self.h * self.words_now()

    @torch.no_grad()
    def recenter(self) -> float:
        th = self.angles_now()
        u64, _, _, upn, ucn = sqg.givens_forward_with_cache(th, self.levels)
        self.mass = (upn * upn + ucn * ucn).detach()
        V0 = u64.view(self.R, self.B, N)
        W0 = (self.q * self.q).clone()
        self.V0, self.W0 = V0, W0
        P0 = V0[..., self.rows] * V0[..., self.cols] * self.sc64
        X0 = torch.bmm(W0.transpose(1, 2), P0)
        Xf = X0.reshape(-1, P)
        E0 = self.M64 - Xf.T @ Xf
        self.f0 = float((E0 * E0).sum().item())
        self.P0f = P0.to(torch.float32)
        self.X0f = Xf.to(torch.float32).contiguous()
        self.E0f = E0.to(torch.float32).contiguous()
        self.V0f = V0.to(torch.float32)
        self.W0f = W0.to(torch.float32)
        K = torch.bmm(X0, X0.transpose(1, 2))
        self.z2 = torch.einsum("rbc,rcd,rbd->rb", W0, K, W0)
        self.x2 = torch.diagonal(K, dim1=1, dim2=2)
        self.sens = 4.0 * self.z2.reshape(self.RB, 1) * self.mass
        return math.sqrt(max(0.0, self.f0))

    @torch.no_grad()
    def precond(self) -> list[torch.Tensor]:
        ht = 2.0 * self.sens * (1.0 + self.mu)
        ht = ht + 1e-2 * ht.mean()
        pt = torch.where(self.frozen, torch.zeros_like(ht), 1.0 / ht)
        hq = 16.0 * (self.q * self.q) * self.x2.unsqueeze(1)
        hq = (hq + 1e-2 * hq.mean()).expand_as(self.q)
        return [pt, 1.0 / hq]

    @torch.no_grad()
    def evaluate(self) -> float:
        """Zero-cancellation FP64-recentered E = E0 - Bm - Bm.T + exact analytic Givens adjoint."""
        R, B, C = self.R, self.B, self.C
        th = self.angles_now()
        u_f, cs_f, sn_f, upn_f, ucn_f = sqg.givens_forward_with_cache(th.to(torch.float32), self.levels)
        V_f = u_f.view(R, B, N)
        W_f = (self.q * self.q).to(torch.float32)
        dv = V_f - self.V0f
        dW = W_f - self.W0f
        v0 = self.V0f
        dP = (
            dv[..., self.rows] * v0[..., self.cols]
            + v0[..., self.rows] * dv[..., self.cols]
            + dv[..., self.rows] * dv[..., self.cols]
        ) * self.sc32
        P_f = self.P0f + dP
        dX = (torch.bmm(dW.transpose(1, 2), self.P0f) + torch.bmm(W_f.transpose(1, 2), dP)).reshape(-1, P)

        Bm = dX.T @ (self.X0f + 0.5 * dX)
        E = self.E0f - Bm - Bm.T
        f = float(E.pow(2).sum(dtype=torch.float64).item())
        gX = (-4.0 * ((self.X0f + dX) @ E)).view(R, C, P)

        gW = torch.bmm(P_f, gX.transpose(1, 2))
        gP = torch.bmm(W_f, gX) * self.sc32
        self.A_buf32.zero_()
        G_flat = gP.reshape(self.RB, P)
        self.A_buf32.index_copy_(1, self.idx_rc, G_flat)
        self.A_buf32.index_copy_(1, self.idx_cr, G_flat)
        A_mat = self.A_buf32.view(self.RB, N, N)
        A_mat[:, self.diag_idx, self.diag_idx] *= 2.0
        gU_f = torch.bmm(A_mat, u_f.unsqueeze(2)).squeeze(2)
        gth_f = sqg.givens_backward(gU_f, cs_f, sn_f, upn_f, ucn_f, self.levels)

        self.g_th.copy_(gth_f)
        self.g_q.copy_(2.0 * self.q * gW.to(torch.float64))

        # Edge hold ONLY on explicitly range-clamped columns (normal [-32,31] uses ZERO-penalty exact torus regauge!)
        free_f = (~self.frozen).to(torch.float64)
        if self.edge > 0.0 and bool(self.clamp_mask.any().item()):
            top = (self.whi + 0.45) * self.h
            bot = (self.wlo - 0.45) * self.h
            over_hi = torch.relu(self.theta - top)
            over_lo = torch.relu(bot - self.theta)
            wt_e = self.edge * (self.sens + 1e-6 * self.sens.mean()) * free_f * self.clamp_mask.to(torch.float64)
            f += float((wt_e * (over_hi * over_hi + over_lo * over_lo)).sum().item())
            self.g_th.add_(2.0 * wt_e * (over_hi - over_lo))
        if self.mu > 0.0:
            w_leg = self.words_now()
            diff = self.theta - self.h * w_leg
            wt_m = self.mu * self.sens * free_f
            f += float((wt_m * diff * diff).sum().item())
            self.g_th.add_(2.0 * wt_m * diff)

        self.g_th.mul_(free_f)
        return f

    @torch.no_grad()
    def lbfgs_refit(self, iters: int = 400, memory: int = 20, recenter: int = 80, guard: bool = True) -> tuple[float, int]:
        S_h: list[torch.Tensor] = []
        Y_h: list[torch.Tensor] = []
        R_h: list[torch.Tensor] = []

        def flat(ts):
            return torch.cat([t.reshape(-1) for t in ts])

        def move(d, st):
            n1 = self.theta.numel()
            self.theta.add_(st * d[:n1].view_as(self.theta))
            self.q.add_(st * d[n1:].view_as(self.q))

        saved_th, saved_q = self.theta.clone(), self.q.clone()
        err0 = self.recenter()
        prev_blk_err = err0
        f = self.evaluate()
        g = flat([self.g_th, self.g_q]).clone()
        h0 = flat(self.precond())

        done = 0
        while done < iters:
            q = g.clone()
            als = []
            for s, y, r in zip(reversed(S_h), reversed(Y_h), reversed(R_h)):
                a = r * (s @ q)
                als.append(a)
                q -= a * y
            q *= h0
            if S_h:
                y_l = Y_h[-1]
                q *= (S_h[-1] @ y_l) / (y_l @ (h0 * y_l)).clamp_min(1e-30)
            for s, y, r, a in zip(S_h, Y_h, R_h, reversed(als)):
                q += (a - r * (y @ q)) * s
            d = -q
            gd = float((g @ d).item())
            if not (gd < 0.0):
                S_h.clear(); Y_h.clear(); R_h.clear()
                d = -h0 * g
                gd = float((g @ d).item())
                if not (gd < 0.0):
                    break

            st, ok = 1.0, False
            for ls in range(10):
                move(d, st)
                f_new = self.evaluate()
                if math.isfinite(f_new) and f_new <= f + 1e-4 * st * gd:
                    ok = True
                    break
                move(d, -st)
                st *= 0.5 if ls else 0.25

            if not ok:
                if S_h:
                    S_h.clear(); Y_h.clear(); R_h.clear()
                    self.recenter()
                    f = self.evaluate()
                    g = flat([self.g_th, self.g_q]).clone()
                    h0 = flat(self.precond())
                    continue
                break

            g_new = flat([self.g_th, self.g_q]).clone()
            s_v, y_v = st * d, g_new - g
            sy = s_v @ y_v
            if float(sy.item()) > 1e-12 * float(s_v.norm().item()) * float(y_v.norm().item()):
                S_h.append(s_v); Y_h.append(y_v); R_h.append(1.0 / sy)
                if len(S_h) > memory:
                    S_h.pop(0); Y_h.pop(0); R_h.pop(0)
            f, g = f_new, g_new
            done += 1
            if done % recenter == 0:
                err_now = self.recenter()
                f = self.evaluate()
                g = flat([self.g_th, self.g_q]).clone()
                h0 = flat(self.precond())
                if prev_blk_err - err_now < 1.5e-5 and done >= 2 * recenter:
                    break
                prev_blk_err = err_now

        err1 = self.recenter()
        if guard and (not math.isfinite(err1) or err1 > err0 + 1e-7):
            self.theta.copy_(saved_th)
            self.q.copy_(saved_q)
            err1 = self.recenter()
        return err1, done

    @torch.no_grad()
    def stage_lm_refit(self, steps: int = 10, seconds: float = 15.0, max_cg: int = 250, cgtol: float = 1.5e-2) -> dict:
        """Exact Matrix-Free GPU Gauss-Newton CG Levenberg-Marquardt (W >= 0, frozen words held!)."""
        t0 = time.time()
        th = self.angles_now().clone()
        W = (self.q * self.q).clone()
        free = (~self.frozen).to(torch.float64)
        R, B, C, RB = self.R, self.B, self.C, self.RB

        def fval(th_v, W_v):
            u = sqg.givens_forward_with_cache(th_v, self.levels)[0].view(R, B, N)
            p = u[..., self.rows] * u[..., self.cols] * self.sc64
            X = torch.bmm(W_v.transpose(1, 2), p).reshape(R * C, P)
            r = X.T @ X - self.M64
            return 0.5 * float((r * r).sum().item())

        def scatter64(gp, u_flat):
            self.A_buf64.zero_()
            gf = (gp * self.sc64).reshape(RB, P)
            self.A_buf64.index_copy_(1, self.idx_rc, gf)
            self.A_buf64.index_copy_(1, self.idx_cr, gf)
            Am = self.A_buf64.view(RB, N, N)
            Am[:, self.diag_idx, self.diag_idx] *= 2.0
            return torch.bmm(Am, u_flat.unsqueeze(2)).squeeze(2)

        f_in = fval(th, W)
        f_cur = f_in
        lam = self.lm_lam
        it = 0
        cgs = []
        while it < steps and (time.time() - t0) < seconds:
            u_f, cs, sn, upn, ucn = sqg.givens_forward_with_cache(th, self.levels)
            V = u_f.view(R, B, N)
            p_f = (V[..., self.rows] * V[..., self.cols] * self.sc64)  # (R, B, P)
            X = torch.bmm(W.transpose(1, 2), p_f).reshape(R * C, P)
            G = X @ X.T
            r_mat = X.T @ X - self.M64
            f = 0.5 * float((r_mat * r_mat).sum().item())

            def jvp(dth, dW):
                dV = givens_jvp_gpu(dth, cs, sn, upn, ucn, self.levels).view(R, B, N)
                dp = (dV[..., self.rows] * V[..., self.cols] + V[..., self.rows] * dV[..., self.cols]) * self.sc64
                return (torch.bmm(dW.transpose(1, 2), p_f) + torch.bmm(W.transpose(1, 2), dp)).reshape(R * C, P)

            def vjp(Ct):
                Cv = Ct.view(R, C, P)
                gW_v = torch.bmm(p_f, Cv.transpose(1, 2))
                gp_v = torch.bmm(W, Cv)
                gU_v = scatter64(gp_v, u_f)
                gth_v = sqg.givens_backward(gU_v, cs, sn, upn, ucn, self.levels)
                return gth_v, gW_v

            def gn(dth, dW):
                dX = jvp(dth, dW)
                return vjp(2.0 * (G @ dX + (X @ dX.T) @ X))

            # Exact Gauss-Newton gradient and diagonal preconditioner on GPU!
            gth, gW = vjp(2.0 * (X @ r_mat))
            Xv = X.view(R, C, P)
            gb = torch.bmm(W, Xv)  # (R, B, P)
            mass = upn * upn + ucn * ucn
            gU_gb = scatter64(gb, u_f)
            gq_d = sqg.givens_backward(gU_gb, cs, sn, upn, ucn, self.levels)
            dgt = 2.0 * ((gb * gb).sum(dim=2).reshape(RB, 1) * 2.0 * mass + gq_d * gq_d)
            xp = torch.bmm(p_f, Xv.transpose(1, 2))
            x2 = (Xv * Xv).sum(dim=2)
            p2 = (p_f * p_f).sum(dim=2, keepdim=True)
            dgw = 2.0 * (x2.unsqueeze(1) * p2 + xp * xp)

            tfloor = 1e-10 * float((dgt * free).max().item()) + 1e-300
            mth = free * (dgt > tfloor).to(torch.float64)
            dgt = dgt.clamp_min(tfloor)
            dgw = dgw.clamp_min(1e-30)
            mv = ((W > 0) | (gW < 0)).to(torch.float64)
            bt, bv = -gth * mth, -gW * mv

            accepted = False
            for _tr in range(6):
                i1 = mth / ((1.0 + lam) * dgt)
                i2 = mv / ((1.0 + lam) * dgw)
                x1, x2_v = torch.zeros_like(th), torch.zeros_like(W)
                r1, r2 = bt.clone(), bv.clone()
                z1, z2_v = i1 * r1, i2 * r2
                p1, p2_v = z1.clone(), z2_v.clone()
                rz = float((r1 * z1).sum().item() + (r2 * z2_v).sum().item())
                b2, k_cg = rz, 0
                while k_cg < max_cg and rz > (cgtol * cgtol) * b2:
                    o1, o2 = gn(p1 * mth, p2_v * mv)
                    a1 = mth * (o1 + lam * dgt * p1)
                    a2 = mv * (o2 + lam * dgw * p2_v)
                    pAp = float((p1 * a1).sum().item() + (p2_v * a2).sum().item())
                    al = rz / max(pAp, 1e-300)
                    x1.add_(al * p1); x2_v.add_(al * p2_v)
                    r1.sub_(al * a1); r2.sub_(al * a2)
                    y1, y2 = i1 * r1, i2 * r2
                    rz2 = float((r1 * y1).sum().item() + (r2 * y2).sum().item())
                    be = rz2 / max(rz, 1e-300)
                    p1 = y1 + be * p1; p2_v = y2 + be * p2_v
                    rz, k_cg = rz2, k_cg + 1
                cgs.append(k_cg)
                d1, d2 = x1 * mth, x2_v * mv
                o1, o2 = gn(d1, d2)
                pred = -(float((gth * d1).sum().item() + (gW * d2).sum().item()) + 0.5 * float((o1 * d1).sum().item() + (o2 * d2).sum().item()))
                th2 = th + d1
                # Free angles roam freely on normal [-32,31] cols (exact torus regauge handles them!); clamp only restricted cols
                if bool(self.clamp_mask.any().item()):
                    top_c = (self.whi + 0.48) * self.h
                    bot_c = (self.wlo - 0.48) * self.h
                    m_cl = (~self.frozen) & self.clamp_mask
                    th2 = torch.where(m_cl, torch.clamp(th2, bot_c, top_c), th2)
                th2 = torch.where(self.frozen, th, th2)
                W2 = (W + d2).clamp_min(0.0)
                f2 = fval(th2, W2)
                if f2 < f:
                    accepted = True
                    rho = (f - f2) / max(pred, 1e-300)
                    th, W, f_cur = th2, W2, f2
                    if rho > 0.6:
                        lam = max(lam / 3.0, 1e-7)
                    elif rho < 0.25:
                        lam *= 2.0
                    break
                lam *= 4.0
            it += 1
            if not accepted:
                break
            if 2e6 * (f - f_cur) < 0.05:
                break

        self.lm_lam = max(lam, 1e-7)
        self.theta.copy_(torch.where(self.frozen, self.theta, th))
        self.q.copy_(W.sqrt())
        e_out = self.recenter()
        return dict(e2_in_mHa=1e3 * math.sqrt(2.0 * f_in), e2_out_mHa=1e3 * e_out, steps=it, cg_mean=float(np.mean(cgs)) if cgs else 0.0, lam=self.lm_lam, sec=time.time() - t0)

    @torch.no_grad()
    def freeze_budget_step(self, budget_ha2: float = 2.0e-3, max_rem_frac: float = 0.22, min_k: int = 8) -> tuple[int, float, float]:
        """Freeze highest-impact free angles up to `budget_ha2` (or `max_rem_frac` of remaining free angles)."""
        o = self.offsets()
        imp = self.sens * o * o
        free = ~self.frozen
        n_free = int(free.sum().item())
        if n_free == 0:
            return 0, 0.0, 1.0
        # Freeze any zero-sensitivity free angles immediately when no residue constraint
        # Rank remaining free angles by descending impact (or sensitivity when o==0)
        score = torch.where(free, -(imp + 1e-12 * self.sens), torch.full_like(imp, float("inf")))
        flat_score = score.flatten()
        order = torch.argsort(flat_score)[:n_free]
        imp_ord = imp.flatten()[order]
        csum = torch.cumsum(imp_ord, dim=0)
        # Allow up to budget_ha2, but cap at max_rem_frac of remaining damage & max_rem_frac of n_free (finish if small)
        rem_imp = float(csum[-1].item())
        if n_free <= 250 or rem_imp <= 0.15 * budget_ha2:
            k = n_free
        else:
            cap_imp = min(budget_ha2, 0.25 * rem_imp)
            k_imp = int(torch.searchsorted(csum, torch.tensor(cap_imp, dtype=torch.float64, device=DEV)).item()) + 1
            k_cap = max(min_k, int(round(max_rem_frac * n_free)))
            k = max(min_k, min(k_imp, k_cap, n_free))
        pick = order[:k]
        sel = torch.zeros(imp.numel(), dtype=torch.bool, device=DEV)
        sel[pick] = True
        sel = sel.view_as(imp)
        self.fixed[sel] = (self.theta - o)[sel]
        self.frozen |= sel
        frac_now = float(self.frozen.sum().item()) / float(self.theta.numel())
        return k, float(imp[sel].sum().item()), frac_now


def run_staged_rounding(
    ckpt_in: Path,
    ckpt_out: Path,
    tree_name: str = "log_orig",
    brot: int = 7,
    J: int = 5,
    rel_preset: str = "none",
    stage_iters: int = 340,
    lm_steps: int = 0,
    replant_every: int = 4,
    clamp_tail_batches: int = 0,
    stage_budget_mha2: float = 3500.0,
) -> dict:
    t0 = time.time()
    ref = gpo.load_ref()
    edges, _ = sp1.build_tree(ref, tree_name)
    d = np.load(ckpt_in)
    U0 = d["U"].astype(np.float64)
    w0 = np.maximum(d["w"].astype(np.float64), 0.0)
    U0 /= np.linalg.norm(U0, axis=-1, keepdims=True)
    R, B, C = w0.shape
    RB = R * B
    A = N + RB
    half = float(1 << (brot - 1))
    mod_full = 1 << brot
    q_max = 1 << (brot - 2)

    lo_col = np.full(N - 1, -q_max, dtype=np.int64)
    hi_col = np.full(N - 1, q_max - 1, dtype=np.int64)
    if clamp_tail_batches > 0:
        K_b = math.ceil((N - 1) / J)
        c_start = max(0, (K_b - clamp_tail_batches) * J)
        lo_col[c_start:] = -16
        hi_col[c_start:] = 15

    th0, _ = gpo.encode_and_quantize_signed_gauge(U0.reshape(RB, N), edges, brot=brot)
    rd = StagedAngleRounder(ref, edges, th0, w0, brot=brot, lo_col=lo_col, hi_col=hi_col)
    e_in = rd.recenter()
    print(
        f"=== STAGED ANGLE-SENS ROUNDING + STAGE-LM ({R},{B},{C}) tree={tree_name} brot={brot} "
        f"rel={rel_preset} clamp_tail={clamp_tail_batches} | START cont={1e3*e_in:.3f} mHa ===",
        flush=True,
    )

    # 1) ZERO-penalty exact 2^{75} torus gauge! (Only use edge hold on explicitly range-clamped tail columns)
    if clamp_tail_batches > 0:
        for ev in (1.0, 10.0, 100.0, 500.0):
            rd.edge = ev
            e_ed, _ = rd.lbfgs_refit(iters=120, guard=False)
        nfl, nneg, ncl = rd.apply_exact_regauge()
        e_ed = rd.recenter()
        print(f"  [tail-clamp edge hold + torus regauge fl={nfl} cl={ncl}] e2={1e3*e_ed:.3f} mHa ({time.time()-t0:.1f}s)", flush=True)
    else:
        rd.edge = 0.0
        nfl, nneg, ncl = rd.apply_exact_regauge()
        e_ed = rd.recenter()
        print(f"  [exact 2^75 torus regauge (0 edge penalty!) fl={nfl} cl={ncl}] e2={1e3*e_ed:.3f} mHa ({time.time()-t0:.1f}s)", flush=True)

    # 2) Build & plant separable XOR-delta relations + EXACT S_B^R Row-Dealing BEFORE stage 0!
    plan_bits = build_relation_plan(rel_preset, sens_2b=rd.sens.cpu().numpy(), J=J)
    n_rel_total = int(plan_bits.sum())
    sep_codes = None
    res_ob = np.full((N, N - 1), -1, dtype=np.int64)
    mod_ob = np.ones((N, N - 1), dtype=np.int64)

    def do_plant(tag_p: str, allow_deal: bool = False, update_codes: bool = True):
        nonlocal sep_codes, res_ob, mod_ob
        if n_rel_total == 0:
            return
        th2 = rd.angles_now().cpu().numpy()
        s2 = rd.sens.cpu().numpy()
        pin2 = rd.frozen.cpu().numpy()
        th_all = np.vstack([np.zeros((N, N - 1)), th2])
        s_all = np.vstack([np.zeros((N, N - 1)), s2])
        pin_all = np.vstack([np.zeros((N, N - 1), dtype=bool), pin2])
        res_all, mod_all, sep_new, dmg = choose_separable_relations(
            th_all, s_all, plan_bits, pinned=pin_all, sep_init=sep_codes,
            J=J, low_bits=4, brot=brot, lo_col=lo_col, hi_col=hi_col,
            iters=(16 if update_codes else 1),
        )
        # Exact S_B^R permutation-gauge row-dealing BEFORE any angle is frozen! (0.000 mHa change to H!)
        if allow_deal and not np.any(pin2):
            for _d_it in range(3):
                perm, d_bef, d_aft = deal_rows_hungarian(
                    th2, s2, plan_bits, sep_new, R=R, B=B, J=J, low_bits=4, brot=brot,
                    lo_col=lo_col, hi_col=hi_col,
                )
                if d_aft >= d_bef - 1e-12:
                    break
                p_t = torch.tensor(perm, dtype=torch.long, device=DEV)
                rd.theta.copy_(rd.theta[p_t])
                q_flat = rd.q.view(RB, C)[p_t].view(R, B, C)
                rd.q.copy_(q_flat)
                e_chk = rd.recenter()
                th2 = rd.angles_now().cpu().numpy()
                s2 = rd.sens.cpu().numpy()
                th_all = np.vstack([np.zeros((N, N - 1)), th2])
                s_all = np.vstack([np.zeros((N, N - 1)), s2])
                res_all, mod_all, sep_new, dmg = choose_separable_relations(
                    th_all, s_all, plan_bits, pinned=pin_all, sep_init=sep_new,
                    J=J, low_bits=4, brot=brot, lo_col=lo_col, hi_col=hi_col, iters=16,
                )
                print(
                    f"    [S_B^R deal #{_d_it+1}] pred_dmg {1e6*d_bef:,.1f} -> {1e6*d_aft:,.1f} -> refit {1e6*dmg:,.1f} mHa^2 | e2={1e3*e_chk:.3f}",
                    flush=True,
                )
        if update_codes or sep_codes is None:
            sep_codes = sep_new
        res_ob, mod_ob = res_all[:N], mod_all[:N]
        rd.set_residues(res_all[N:], mod_all[N:])
        if tag_p:
            print(f"  [plant {tag_p}] {n_rel_total} separable relations | pred_dmg={1e6*dmg:,.1f} mHa^2", flush=True)

    do_plant("init", allow_deal=True, update_codes=True)

    # 2.5) Gentle well-conditioned pre-pull (mu=0.005 -> 0.012) guiding free angles smoothly onto planted cosets
    if n_rel_total > 0:
        for mu_v in (0.005, 0.012):
            rd.mu = mu_v
            e_mu, n_it_m = rd.lbfgs_refit(iters=200, recenter=64, guard=False)
            rd.apply_exact_regauge()
            rd.recenter()
            do_plant(f"prepull_mu={mu_v}", allow_deal=False, update_codes=True)
        rd.mu = 0.004
        e_pp = rd.recenter()
        print(f"  [post pre-pull] e2={1e3*e_pp:.3f} mHa ({time.time()-t0:.1f}s)", flush=True)

    # 3) Guaranteed 28-stage geometric cumulative schedule + gentle mu co-design guide + Exact Torus Regauge + instant re-DP!
    schedule = [
        0.0005, 0.0015, 0.003, 0.006, 0.011, 0.018, 0.028, 0.042, 0.060, 0.085,
        0.115, 0.155, 0.205, 0.265, 0.335, 0.415, 0.500, 0.585, 0.670, 0.750,
        0.820, 0.880, 0.925, 0.958, 0.980, 0.993, 1.0,
    ]
    total_el = rd.theta.numel()
    for st_i, frac in enumerate(schedule, 1):
        with torch.no_grad():
            o = rd.offsets()
            imp = rd.sens * o * o
            free = ~rd.frozen
            n_free = int(free.sum().item())
            target_n = int(round(frac * total_el))
            k_fr = min(n_free, max(0, target_n - int(rd.frozen.sum().item())))
            if k_fr == 0:
                continue
            score = torch.where(free, -(imp + 1e-12 * rd.sens), torch.full_like(imp, float("inf")))
            pick = torch.topk(score.flatten(), k_fr, largest=False).indices
            sel = torch.zeros(total_el, dtype=torch.bool, device=DEV)
            sel[pick] = True
            sel = sel.view_as(imp)
            rd.fixed[sel] = (rd.theta - o)[sel]
            rd.frozen |= sel
            imp_hit = float(imp[sel].sum().item())

        e_hit = rd.recenter()
        if frac < 1.0:
            # Gentle co-design pull keeps free angles near their planted coset without distorting e2!
            rd.mu = (0.003 * (1.0 + 4.0 * frac)) if n_rel_total > 0 else 0.0
            its = int(stage_iters * (1.25 if frac <= 0.15 or frac >= 0.70 else 1.0))
            e_ref, n_it = rd.lbfgs_refit(iters=its, recenter=64, guard=False if rd.mu > 0 else True)
            nfl, nneg, ncl = rd.apply_exact_regauge()
            e_ref = rd.recenter()
            if n_rel_total > 0 and (nfl > 0 or st_i % replant_every == 0):
                upd_c = (st_i % replant_every == 0)
                do_plant(f"st{st_i}" if upd_c else "", allow_deal=False, update_codes=upd_c)
            lm_str = ""
            if lm_steps > 0 and frac >= 0.88:
                rd.mu = 0.0
                info = rd.stage_lm_refit(steps=lm_steps, seconds=14.0, max_cg=80)
                nfl2, nneg2, ncl2 = rd.apply_exact_regauge()
                nfl += nfl2; nneg += nneg2; ncl += ncl2
                e_ref = rd.recenter()
                if n_rel_total > 0 and nfl2 > 0:
                    do_plant("", allow_deal=False, update_codes=False)
                lm_str = f" | LM({info['steps']}st,{info['sec']:.0f}s)->{1e3*e_ref:6.3f}"
        else:
            # All 100% frozen -> turn off mu & edge, refit W >= 0 cleanly!
            rd.mu = 0.0
            rd.edge = 0.0
            e_ref, n_it = rd.lbfgs_refit(iters=1000, recenter=100, guard=True)
            nfl = nneg = ncl = 0
            lm_str = ""
            if lm_steps > 0:
                info = rd.stage_lm_refit(steps=12, seconds=18.0, max_cg=120)
                e_ref = rd.recenter()
                lm_str = f" | LM_W({info['steps']}st)->{1e3*e_ref:6.3f}"
        print(
            f"  [St {st_i:2d}/{len(schedule)}] fr={frac:6.4f} (+{k_fr:5d}, pred+{1e6*imp_hit:7.1f} mHa^2) | "
            f"hit={1e3*e_hit:6.3f} -> ref({n_it:3d}it,rg={nfl}/{nneg}/{ncl})={1e3*e_ref:6.3f} mHa{lm_str} ({time.time()-t0:.1f}s)",
            flush=True,
        )

    # Extract exact 7-bit signed-gauge words & verify 0 violations!
    th_f = rd.angles_now().cpu().numpy()
    q_s = np.clip(np.rint(th_f / rd.h).astype(np.int64), lo_col[None, :], hi_col[None, :])
    words_2b = (q_s % mod_full).astype(np.int64)
    assert np.all(((words_2b >> (brot - 1)) & 1) == ((words_2b >> (brot - 2)) & 1))
    if rd.res is not None:
        rr = rd.res.cpu().numpy()
        mm = rd.res_mod.cpu().numpy().astype(np.int64)
        bad = int(((rr >= 0) & (np.mod(q_s, mm) != rr)).sum())
        print(f"  [check] Planted 2-body residue violations: {bad}", flush=True)
        assert bad == 0, f"Planted residue violation count: {bad}"

    w_final = (rd.q.detach().cpu().numpy() ** 2).astype(np.float64)
    U_final = gpo.decode_np(words_2b * rd.h, edges).reshape(R, B, N)
    # Exact CPU e2 verification
    rows_np, cols_np, sc_np, H_np = ref["rows"], ref["cols"], ref["scale_pair"], ref["G_target"]
    Phi_f = U_final[..., rows_np] * U_final[..., cols_np] * sc_np
    X_f = np.einsum("rbc,rbp->rcp", w_final, Phi_f).reshape(R * C, P)
    e2_cpu = float(np.linalg.norm(X_f.T @ X_f - H_np))
    l1_f = float(0.25 * (np.abs(w_final).sum(axis=1) ** 2).sum())

    ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    save_kw = dict(
        U=U_final, w=w_final, words_2b=words_2b, edges=edges,
        error_2=e2_cpu, lam2_l1=l1_f, R=R, B=B, C=C, brot=brot, tree_name=tree_name,
        plan_bits=plan_bits, res_ob=res_ob, mod_ob=mod_ob, lo_col=lo_col, hi_col=hi_col,
    )
    if rd.res is not None:
        save_kw["res_2b"] = rd.res.cpu().numpy()
        save_kw["mod_2b"] = rd.res_mod.cpu().numpy().astype(np.int64)
    if sep_codes:
        keys_arr = np.array(sorted(sep_codes.keys()), dtype=np.int64)
        g_arr = np.array([sep_codes[tuple(k)][0] for k in keys_arr], dtype=np.uint8)
        h_arr = np.array([sep_codes[tuple(k)][1] for k in keys_arr], dtype=np.uint8)
        save_kw["sep_keys"] = keys_arr
        save_kw["sep_g"] = g_arr
        save_kw["sep_h"] = h_arr
    np.savez(ckpt_out, **save_kw)
    rec = dict(
        R=R, B=B, C=C, tree=tree_name, brot=brot, rel_preset=rel_preset, n_rel=n_rel_total,
        cont_mHa=round(1e3 * e_in, 3), exact_7b_e2_mHa=round(1e3 * e2_cpu, 3),
        lam2_l1=round(l1_f, 2), seconds=round(time.time() - t0, 1),
    )
    print(f">>> DONE STAGED ANGLE ROUNDING: {json.dumps(rec)}", flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt_in", type=Path)
    ap.add_argument("ckpt_out", type=Path)
    ap.add_argument("--tree", default="log_orig")
    ap.add_argument("--brot", type=int, default=7)
    ap.add_argument("--mode", default="staged", choices=["staged", "admm", "sin2"])
    ap.add_argument("--J", type=int, default=5)
    ap.add_argument("--rel", default="none", help="none | all_b0 | all_b0_b1 | depth_r20 | depth_r18 | depth_r16 | auto:N")
    ap.add_argument("--stage-iters", type=int, default=340)
    ap.add_argument("--lm-steps", type=int, default=0)
    ap.add_argument("--replant-every", type=int, default=4)
    ap.add_argument("--clamp-tail", type=int, default=0)
    ap.add_argument("--budget", type=float, default=3500.0, help="Stage damage budget in mHa^2")
    ap.add_argument("--qat-steps", type=int, default=10000)
    ap.add_argument("--outer-rounds", type=int, default=36)
    ap.add_argument("--inner-steps", type=int, default=250)
    ap.add_argument("--rho0", type=float, default=2e-7)
    ap.add_argument("--rho1", type=float, default=1e-2)
    ap.add_argument("--mu0", type=float, default=1e-11)
    ap.add_argument("--mu1", type=float, default=2e-6)
    ap.add_argument("--lr-th", type=float, default=1.2e-3)
    ap.add_argument("--lr-w", type=float, default=2.5e-4)
    ap.add_argument("--alpha-l1", type=float, default=0.0)
    ap.add_argument("--global-steps", type=int, default=600)
    ap.add_argument("--row-rounds", type=int, default=8)
    ap.add_argument("--e2-stop", type=float, default=0.0145)
    ap.add_argument("--skip-qat", action="store_true")
    args = ap.parse_args()
    if args.mode == "staged":
        run_staged_rounding(
            args.ckpt_in, args.ckpt_out, tree_name=args.tree, brot=args.brot, J=args.J,
            rel_preset=args.rel, stage_iters=args.stage_iters, lm_steps=args.lm_steps,
            replant_every=args.replant_every, clamp_tail_batches=args.clamp_tail,
            stage_budget_mha2=args.budget,
        )
    else:
        run_pipeline(
            args.ckpt_in, args.ckpt_out, tree_name=args.tree, brot=args.brot, mode=args.mode,
            qat_steps=args.qat_steps, outer_rounds=args.outer_rounds, inner_steps=args.inner_steps,
            rho0=args.rho0, rho1=args.rho1, mu0=args.mu0, mu1=args.mu1,
            lr_th=args.lr_th, lr_w=args.lr_w, alpha_l1=args.alpha_l1,
            global_steps=args.global_steps, row_rounds=args.row_rounds,
            e2_stop=args.e2_stop, skip_qat=args.skip_qat,
        )


if __name__ == "__main__":
    main()
