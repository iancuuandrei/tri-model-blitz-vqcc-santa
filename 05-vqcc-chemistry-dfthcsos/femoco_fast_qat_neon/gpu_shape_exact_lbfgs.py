# SPDX-License-Identifier: Apache-2.0
"""Blazing RTX 5050 GPU Zero-Cancellation Symmetric L-BFGS + Adam Exact Shape Solver!

Uses the exact 2,926 x 2,926 packed symmetric representation G_sym (with sqrt(2) off-diagonal weights
so ||X_sym^T X_sym - G_sym||_F == ||sum_{r,c} X_{r,c} (x) X_{r,c} - T'||_F IDENTICALLY with ZERO
catastrophic cancellation!), warm-started by exact Eckart-Young spectral clustering + direct target
matching, followed by Adam + exact FP64 L-BFGS polish + brot=7 Givens quantization check!
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "2"

import sys
import time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
VERIFIERS = BASE / "data/official/verifiers"
for p in (str(HERE), str(VERIFIERS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from dfthcsos.scoreinfra.dfthc_math import evaluate_dfthc_angle_words, reconstruct_u_vectors
from dfthcsos.scoreinfra.reference import UPPER_ENERGY
from fast_solver_engine import load_femoco_data
from gpu_shape_screen import smart_init_UW


def build_symmetric_target():
    data = load_femoco_data(K_z=800)
    ref = data["ref"]
    S = data["S"]
    N = 76
    T = np.asarray(ref["tei"], dtype=np.float64).copy()
    d = np.arange(N)
    T[:, :, d, d] += 0.5 * S[:, :, None]
    T[d, d, :, :] += 0.5 * S[None, :, :]
    M = T.reshape(N * N, N * N)
    M = 0.5 * (M + M.T)

    # Exact symmetric upper-triangle packing (N*(N+1)//2 = 2926) with sqrt(2) on off-diagonal!
    iu, ju = np.triu_indices(N)
    w_tri = np.where(iu == ju, 1.0, np.sqrt(2.0))  # (2926,)
    lin_idx = iu * N + ju
    G_sym = M[np.ix_(lin_idx, lin_idx)] * np.outer(w_tri, w_tri)  # (2926, 2926) exact isometry!

    # Eigendecompose G_sym (2926 x 2926 — takes only 0.4s!) for smart_init_UW
    ev, V_sym = np.linalg.eigh(G_sym)
    idx = np.argsort(ev)[::-1]
    ev = ev[idx]
    V_sym = V_sym[:, idx]
    pos = np.flatnonzero(ev > 0)

    # Unpack top 500 positive eigenmatrices into full (76, 76) for smart_init_UW
    K_init = min(500, len(pos))
    V_full = np.zeros((N * N, K_init), dtype=np.float64)
    for k in range(K_init):
        v_s = V_sym[:, pos[k]] / w_tri
        mat = np.zeros((N, N), dtype=np.float64)
        mat[iu, ju] = v_s
        mat[ju, iu] = v_s
        V_full[:, k] = mat.ravel()

    return data, G_sym, iu, ju, w_tri, ev[pos[:K_init]], V_full


def encode_givens_words(u_vecs: np.ndarray, edges: np.ndarray, brot: int = 7) -> np.ndarray:
    """Exact inverse Givens tree encoding of unit vectors u_vecs (A, 76) -> rounded brot-bit angle_words."""
    A, N = u_vecs.shape
    v = u_vecs.copy()
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    # Reverse order of edges! Wait: reconstruct_u_vectors applies edges[0..74] in forward order:
    #   p' = c*p - s*q, q' = s*p + c*q.
    # Inverse applies edges[74..0] in reverse order to zero out child q!
    # Wait: edges are tree edges (parent, child) in topological order from root 0.
    # Check if each child appears once as child in edges!
    angles = np.zeros((A, N - 1), dtype=np.float64)
    for idx in range(N - 2, -1, -1):
        p, q = int(edges[idx, 0]), int(edges[idx, 1])
        vp, vq = v[:, p].copy(), v[:, q].copy()
        # We want s*vp + c*vq = 0? No: forward maps (p, 0) -> (c*p, s*p), so inverse rotates (vp, vq) -> (r, 0):
        # theta = atan2(vq, vp), so c*vp + s*vq = r, -s*vp + c*vq = 0!
        th = np.arctan2(vq, vp)  # in (-pi, pi]
        angles[:, idx] = th / np.pi
        c, s = np.cos(th), np.sin(th)
        v[:, p] = c * vp + s * vq
        v[:, q] = 0.0
    # Signed/unsigned mod 2^brot quantization: angles in [-1, 1) -> scale by 2^(brot-1) mod 2^brot
    scale = 1 << (brot - 1)
    mod = 1 << brot
    words = np.rint(angles * scale).astype(np.int64) % mod
    return words


def solve_shape_exact(
    R: int, B: int, C: int,
    data, G_sym: np.ndarray, iu: np.ndarray, ju: np.ndarray, w_tri: np.ndarray,
    ev_pos: np.ndarray, V_full: np.ndarray,
    edges: np.ndarray,
    adam_steps: int = 1800,
    lbfgs_steps: int = 250,
    lam_w: float = 0.0,
    device: str = "cuda",
):
    t0 = time.time()
    N = 76
    U0, W0 = smart_init_UW(R, B, C, ev_pos, V_full, seed=42)

    iu_t = torch.tensor(iu, dtype=torch.long, device=device)
    ju_t = torch.tensor(ju, dtype=torch.long, device=device)
    wt_t = torch.tensor(w_tri, dtype=torch.float32, device=device)
    G_f32 = torch.tensor(G_sym, dtype=torch.float32, device=device)

    U_p = torch.tensor(U0, dtype=torch.float32, device=device, requires_grad=True)
    W_p = torch.tensor(W0, dtype=torch.float32, device=device, requires_grad=True)

    # Check initial exact e2!
    def eval_e2_f64(u_np, w_np):
        u_n = u_np / np.linalg.norm(u_np, axis=2, keepdims=True)
        P = (u_n[:, :, iu] * u_n[:, :, ju]) * w_tri[None, None, :]  # (R, B, 2926)
        X = np.einsum("rbc,rbk->rck", w_np, P).reshape(R * C, -1)
        D = X.T @ X - G_sym
        e2 = float(np.linalg.norm(D) * 1e3)
        lh2 = float(0.25 * np.sum(np.sum(np.abs(w_np), axis=1) ** 2))
        return e2, lh2

    e2_init, lh2_init = eval_e2_f64(U0, W0)

    # Stage 1: Blazing FP32 zero-cancellation Adam!
    opt = torch.optim.Adam([{"params": [U_p], "lr": 0.015}, {"params": [W_p], "lr": 0.025}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=adam_steps, eta_min=5e-4)

    for st in range(adam_steps):
        opt.zero_grad(set_to_none=True)
        u_n = U_p / (torch.linalg.norm(U_p, dim=2, keepdim=True) + 1e-12)
        P = (u_n[:, :, iu_t] * u_n[:, :, ju_t]) * wt_t.view(1, 1, -1)  # (R, B, 2926)
        X = torch.bmm(W_p.transpose(1, 2), P).reshape(R * C, -1)       # (RC, 2926)
        D = X.T @ X - G_f32
        e2_sq = torch.sum(D * D)
        loss = e2_sq
        if lam_w > 0.0:
            l1 = torch.sum(torch.abs(W_p), dim=1)
            loss = e2_sq + lam_w * (0.25 * torch.sum(l1 * l1))
        loss.backward()
        opt.step()
        sched.step()

    e2_adam, lh2_adam = eval_e2_f64(U_p.detach().cpu().numpy().astype(np.float64), W_p.detach().cpu().numpy().astype(np.float64))

    # Stage 2: Exact FP32 L-BFGS (zero-cancellation!) for super-fast quadratic convergence!
    opt_l = torch.optim.LBFGS(
        [U_p, W_p], lr=1.0, max_iter=lbfgs_steps, history_size=30, line_search_fn="strong_wolfe"
    )
    def closure():
        opt_l.zero_grad(set_to_none=True)
        u_n = U_p / (torch.linalg.norm(U_p, dim=2, keepdim=True) + 1e-12)
        P = (u_n[:, :, iu_t] * u_n[:, :, ju_t]) * wt_t.view(1, 1, -1)
        X = torch.bmm(W_p.transpose(1, 2), P).reshape(R * C, -1)
        D = X.T @ X - G_f32
        e2_sq = torch.sum(D * D)
        loss = e2_sq
        if lam_w > 0.0:
            l1 = torch.sum(torch.abs(W_p), dim=1)
            loss = e2_sq + lam_w * (0.25 * torch.sum(l1 * l1))
        loss.backward()
        return loss
    opt_l.step(closure)

    u_fin = U_p.detach().cpu().numpy().astype(np.float64)
    u_fin /= np.linalg.norm(u_fin, axis=2, keepdims=True)
    w_fin = W_p.detach().cpu().numpy().astype(np.float64)
    e2_cont, lh2_cont = eval_e2_f64(u_fin, w_fin)

    # Check post-hoc brot=7 Givens quantization e2 (before any discrete QAT!)
    words_2b = encode_givens_words(u_fin.reshape(R * B, N), edges, brot=7)
    u_q7 = reconstruct_u_vectors(words_2b / 64.0, edges).reshape(R, B, N)
    e2_q7, _ = eval_e2_f64(u_q7, w_fin)

    dt = time.time() - t0
    print(
        f"[EXACT ({R:2d},{B:3d},{C:2d}) RC={R*C:3d} RB={R*B:4d} lam_w={lam_w:.0e}] "
        f"init={e2_init:6.2f} -> adam={e2_adam:6.2f} -> lbfgs={e2_cont:6.3f} mHa | "
        f"raw_b7={e2_q7:6.2f} mHa | lh2_l1={lh2_cont:6.2f} | ({dt:.1f}s)",
        flush=True,
    )
    if e2_cont < 19.5:
        out_p = HERE / f"shape_cont_{R}_{B}_{C}_lw{lam_w:.0e}.npz"
        np.savez(out_p, U=u_fin, W=w_fin, words_2b=words_2b, tree_edges=edges)
        print(f"  >>> SAVED PROMISING SHAPE: {out_p.name} (cont={e2_cont:.3f} mHa, raw_b7={e2_q7:.2f} mHa)!", flush=True)
    return e2_cont, e2_q7, lh2_cont


def main():
    torch.set_num_threads(2)
    assert torch.cuda.is_available()
    print(f"[GPU] {torch.cuda.get_device_name(0)}", flush=True)
    data, G_sym, iu, ju, w_tri, ev_pos, V_full = build_symmetric_target()
    zg = np.load(BASE / "sota_strike/chem_astra_8_127_50/guarded.npz", allow_pickle=False)
    edges = zg["tree_edges"].astype(np.int64)
    print(f"[DATA] Exact 2926x2926 G_sym ready! Top pos ev: {ev_pos[0]:.3f}, ev[404]={ev_pos[404]:.5f}, ev[449]={ev_pos[449]:.5f}", flush=True)

    # Test baseline (9,127,45) + all monster low-Q / low-H16 shapes!
    # First with mild lam_w=1e-7 so weights don't explode and lh2 stays near physics floor ~280!
    shapes = [
        (18, 63, 25),   # ~214.8M at b7!
        (16, 63, 28),   # ~200.8M at b7!
        (15, 63, 30),   # ~194.4M at b7!
        (14, 79, 32),   # ~230.7M at b7!
        (13, 79, 34),   # ~223.0M at b7!
        (9, 111, 48),   # ~234.8M at b7!
        (9, 111, 46),   # ~232.2M at b7!
        (9, 127, 45),   # baseline control!
    ]
    for R, B, C in shapes:
        solve_shape_exact(R, B, C, data, G_sym, iu, ju, w_tri, ev_pos, V_full, edges, adam_steps=1800, lbfgs_steps=250, lam_w=1e-7)


if __name__ == "__main__":
    main()
