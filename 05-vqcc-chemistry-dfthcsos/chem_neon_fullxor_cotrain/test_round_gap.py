#!/usr/bin/env python3
# Copyright 2026 Moonshot Research Lab #3 (Arena FeMoCo #4)
# SPDX-License-Identifier: Apache-2.0
"""2-minute controlled experiment to close the 1%-frozen rounding gap (16.11 mHa -> ~13.9 mHa)."""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "3"

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(3)
torch.backends.cuda.matmul.allow_tf32 = False
torch.set_float32_matmul_precision("highest")

STRIKE_DIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_fullxor_cotrain")
sys.path.insert(0, str(STRIKE_DIR))
import cotrain_femoco_sota as cs  # noqa: E402
import angle_lbfgs_round as alr  # noqa: E402

N = cs.N
NP = cs.NP


def exact_schur_stiffness_f64_cpu(V: np.ndarray, W: np.ndarray, th: np.ndarray, tree: np.ndarray) -> np.ndarray:
    """Exact float64 Schur stiffness S_kk = H_kk - H_kw H_ww^-1 H_wk (matches round_gpu.py to 1e-10!)."""
    t0 = time.time()
    R, B, C = W.shape
    m = N - 1
    T_np, V_np = cs.givens_tangents(th, tree)
    T_all = T_np.reshape(R, B, m, N)
    V_all = V_np.reshape(R, B, N)
    dev = torch.device("cuda")
    I = torch.tensor(cs.TRIL_R, device=dev)
    J_i = torch.tensor(cs.TRIL_C, device=dev)
    s_t = torch.tensor(cs.PACKW, dtype=torch.float64, device=dev)
    out = np.zeros((R * B, m), dtype=np.float64)
    with torch.no_grad():
        for r in range(R):
            Tr = torch.tensor(T_all[r], dtype=torch.float64, device=dev)
            ur = torch.tensor(V_all[r], dtype=torch.float64, device=dev)
            wr = torch.tensor(W[r], dtype=torch.float64, device=dev)
            p = ur[:, I] * ur[:, J_i] * s_t
            q = ((Tr[:, :, I] * ur[:, None, J_i] + ur[:, None, I] * Tr[:, :, J_i]) * s_t).reshape(B * m, NP)
            x = wr.T @ p
            g = wr @ x
            bk = torch.arange(B, device=dev).repeat_interleave(m)
            Qg = q @ g.T
            qg = Qg[torch.arange(B * m, device=dev), bk]
            hkk = 2.0 * ((g * g).sum(1)[bk] * (q * q).sum(1) + qg * qg)
            Gqp, Gqx = q @ p.T, q @ x.T
            del q
            Ggp, Ggx = g @ p.T, g @ x.T
            Gpp, Gxx, Gxp = p @ p.T, x @ x.T, x @ p.T
            wb = torch.arange(B, device=dev).repeat_interleave(C)
            wc = torch.arange(C, device=dev).repeat(B)
            Hww = 2.0 * (Gxx[wc][:, wc] * Gpp[wb][:, wb] + Gxp[wc][:, wb] * Gxp[wc][:, wb].T)
            Hww.diagonal().add_(1e-10 * Hww.trace() / (B * C))
            L = torch.linalg.cholesky(Hww)
            del Hww
            Haw = 2.0 * (Ggx[bk][:, wc] * Gqp[:, wb] + Ggp[bk][:, wb] * Gqx[:, wc])
            Y = torch.linalg.solve_triangular(L, Haw.T, upper=False)
            del Haw, L
            sd = (hkk - (Y * Y).sum(0)).clamp_min(0.0)
            del Y
            out[r * B : (r + 1) * B] = sd.view(B, m).cpu().numpy()
        torch.cuda.empty_cache()
    print(f"  [SCHUR-F64] computed in {time.time()-t0:.1f}s | sum={out.sum():.2f} max={out.max():.3f}", flush=True)
    return out


def main() -> None:
    ctx = cs.load_femoco_ctx()
    z = np.load(STRIKE_DIR / "boost_9_127_48_pos.npz", allow_pickle=False)
    V_cont, W_cont = z["V"].astype(np.float64), np.maximum(z["W"].astype(np.float64), 0.0)
    R, B, C = W_cont.shape
    tree = cs.build_priority_topo_tree(ctx["sample_tree"], V_cont, W_cont)
    th0 = cs.encode_any(V_cont.reshape(R * B, N), tree)

    # Compare FP32-noTF32 vs exact FP64 Schur stiffness!
    s_f64 = exact_schur_stiffness_f64_cpu(V_cont, W_cont, th0, tree)
    s_f32 = cs.compute_schur_stiffness(V_cont, W_cont, th0, tree)
    corr = float(np.corrcoef(s_f64.ravel(), s_f32.ravel())[0, 1])
    top1_overlap = len(set(np.argsort(-s_f64.ravel())[:850]) & set(np.argsort(-s_f32.ravel())[:850])) / 850.0
    print(f"[CMP] s_f64 vs s_f32: corr={corr:.6f}, top-1% overlap={100*top1_overlap:.1f}%, max_rel={np.max(np.abs(s_f64-s_f32))/s_f64.max():.3e}", flush=True)

    # Test IEEE-FP32 (allow_tf32=False) + fine2 stages up to 1.0% frozen (16 stages, 1500 iters/stage)!
    rd = alr.AngleLBFGSRounder(th0, W_cont, ctx["M"], tree, bits=7, signed_range=False, use_tf32=False)
    shares = [f for f in alr.get_stage_shares("fine2") if f <= 0.0101]
    t0 = time.time()
    sch = s_f64
    for si, frac in enumerate(shares):
        if si > 0 and si % 4 == 0:
            th_np = rd.angles_now().detach().cpu().numpy()
            W_np = (rd.q * rd.q).cpu().numpy()
            V_np = cs.decode_theta(th_np, tree).reshape(R, B, N)
            sch = exact_schur_stiffness_f64_cpu(V_np, W_np, th_np, tree)
        rd.freeze_to_target(int(round(frac * th0.size)), sch, has_codes=False)
        e_hit = rd.recenter()
        err, uit = rd.run_lbfgs(steps=1800, recenter_every=100, mem=25, stop_ha=5e-7)
        print(f"  [fine2-ieee] st {si+1:2d}/{len(shares)} frz={100*float(rd.frozen.float().mean()):5.2f}% hit={1e3*e_hit:6.2f} -> err2={1e3*err:6.3f} mHa ({uit:4d} it, {time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
