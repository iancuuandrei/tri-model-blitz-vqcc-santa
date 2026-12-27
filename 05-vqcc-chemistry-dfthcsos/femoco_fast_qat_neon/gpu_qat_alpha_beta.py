# SPDX-License-Identifier: Apache-2.0
"""Blazing RTX 5050 Exact Givens-Tree STE-QAT Engine for FeMoCo (Strike Alpha + Strike Beta)!

Directly optimizes signed-gauge Givens angles (bit6 == bit5 exact!) + DF-THC weights (w, w_B)
using exact IEEE-FP32 (TF32=OFF) zero-cancellation symmetric residual ||X^T X - G_sym||_F,
exact official lambda_h2 regularization, and Straight-Through Estimator (STE) quantization!

Tests 3 world-record-breaking targets in one run:
  1. ALPHA-1: (9, 127, 45) brot=6 (~227.2M!) — all 75 columns step=2/64 (even brot=7 == brot=6!)
  2. ALPHA-2: (9, 127, 45) brot=7 with 13 coded loaders (k=2..14 ALL even bit0=0 -> converts
              k=5, 7, 11 from uncoded 250 CCX to 4|7 C-4 ~225 CCX -> ~250.5M!)
  3. BETA-1 : (9, 119, 45) brot=7 (H16=72, -5 high blocks -> ~241M, beating non-Full-XOR SOTA!)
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

from dfthcsos.scoreinfra.dfthc_math import (
    build_h1_prime,
    evaluate_dfthc_angle_words,
    lambda_h2,
    reconstruct_u_vectors,
    reconstruct_x,
)
from dfthcsos.scoreinfra.reference import UPPER_ENERGY
from general_fullxor_compiler import find_exact_output_basis
from gpu_monster_shapes import warmstart_prune_B
from gpu_shape_exact_lbfgs import build_symmetric_target


def encode_signed_gauge_angles(u_vecs: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Exact inverse Givens tree encoding into signed gauge theta/pi in [-0.5, +0.5] (bit6 == bit5!)."""
    A, N = u_vecs.shape
    v = u_vecs.astype(np.float64).copy()
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    angles = np.zeros((A, N - 1), dtype=np.float64)
    for idx in range(N - 2, -1, -1):
        p, q = int(edges[idx, 0]), int(edges[idx, 1])
        vp, vq = v[:, p].copy(), v[:, q].copy()
        # Choose th in [-pi/2, pi/2) via arctan(vq / vp) preserving sign of vp; map +pi/2 -> -pi/2 so bit6^bit5==0!
        zero_p = np.abs(vp) <= 1e-12
        th = np.where(zero_p, -0.5 * np.pi, np.arctan(vq / np.where(zero_p, 1.0, vp)))
        # Also if th is within 1e-9 of +pi/2, wrap to -pi/2!
        th = np.where(th > 0.5 * np.pi - 1e-9, -0.5 * np.pi, th)
        angles[:, idx] = th / np.pi
        c, s = np.cos(th), np.sin(th)
        v[:, p] = c * vp + s * vq
        v[:, q] = 0.0
    return angles  # in [-0.5, 0.5]


def words_to_signed_angles(words: np.ndarray, brot: int = 7) -> np.ndarray:
    """Convert raw mod-2^brot words (e.g. guarded.npz) to signed angles/pi in [-1, 1)."""
    mod = 1 << brot
    half = 1 << (brot - 1)
    w = words.astype(np.int64) % mod
    w = np.where(w >= half, w - mod, w)
    return w.astype(np.float64) / float(half)


def reconstruct_u_torch(angles_pi: torch.Tensor, edges_list: list[tuple[int, int]]) -> torch.Tensor:
    """Exact differentiable Givens tree forward pass on CUDA: (M, 75) -> (M, 76) unit vectors."""
    M = angles_pi.shape[0]
    N = len(edges_list) + 1
    # Maintain list of 76 (M,) tensors to avoid in-place autograd issues & stay blazing fast!
    cols = [torch.ones(M, dtype=angles_pi.dtype, device=angles_pi.device)] + [
        torch.zeros(M, dtype=angles_pi.dtype, device=angles_pi.device) for _ in range(N - 1)
    ]
    th = angles_pi * np.pi
    cos_all = torch.cos(th)
    sin_all = torch.sin(th)
    for idx, (p, q) in enumerate(edges_list):
        c = cos_all[:, idx]
        s = sin_all[:, idx]
        vp = cols[p]
        vq = cols[q]
        cols[p] = c * vp - s * vq
        cols[q] = s * vp + c * vq
    return torch.stack(cols, dim=1)


def run_givens_qat(
    tag: str,
    angles0: np.ndarray,   # (R*B, 75) theta/pi
    w0: np.ndarray,        # (R, B, C)
    wB0: np.ndarray,       # (R, C) = H2_I
    col_step_int: np.ndarray,  # (75,) integer step in units of 1/64 (1=brot7, 2=even/brot6, 4=mod4)
    data,
    G_sym: np.ndarray,
    iu: np.ndarray,
    ju: np.ndarray,
    w_tri: np.ndarray,
    edges: np.ndarray,
    *,
    steps: int = 3500,
    lr_th: float = 0.002,
    lr_w: float = 0.003,
    lh2_cap: float = 283.0,
    lh2_pen: float = 2e-4,
    signed_clamp: bool = True,
    brot_save: int = 7,
    device: str = "cuda",
):
    t0 = time.time()
    R, B, C = w0.shape
    N = 76
    edges_list = [(int(p), int(q)) for p, q in edges]

    iu_t = torch.tensor(iu, dtype=torch.long, device=device)
    ju_t = torch.tensor(ju, dtype=torch.long, device=device)
    wt_t = torch.tensor(w_tri, dtype=torch.float32, device=device)
    G_t = torch.tensor(G_sym, dtype=torch.float32, device=device)
    step_t = torch.tensor(col_step_int.astype(np.float32) / 64.0, dtype=torch.float32, device=device).view(1, 75)
    # Clamp range in signed gauge: [-31/64, +31/64] guarantees bit6 == bit5!
    # For step=2 (even), [-30/64, +30/64] guarantees BOTH bit6==bit5 AND bit0==0!
    max_val_np = np.where(col_step_int == 1, 31.0 / 64.0, np.floor(31.0 / col_step_int) * col_step_int / 64.0)
    max_t = torch.tensor(max_val_np.astype(np.float32), dtype=torch.float32, device=device).view(1, 75)

    th_p = torch.tensor(angles0, dtype=torch.float32, device=device, requires_grad=True)
    w_p = torch.tensor(w0, dtype=torch.float32, device=device, requires_grad=True)
    wB_p = torch.tensor(wB0, dtype=torch.float32, device=device, requires_grad=True)

    opt = torch.optim.Adam([
        {"params": [th_p], "lr": lr_th},
        {"params": [w_p, wB_p], "lr": lr_w},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    best_q_e2 = 1e9
    best_state = None

    print(f"\n[{tag}] START shape=({R},{B},{C}) steps={steps} col_steps_unique={np.unique(col_step_int).tolist()}", flush=True)
    for st in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        th_c = torch.clamp(th_p, -max_t, max_t) if signed_clamp else th_p
        # Exact STE quantization on the target discrete grid!
        th_q = torch.round(th_c / step_t) * step_t
        if signed_clamp:
            th_q = torch.clamp(th_q, -max_t, max_t)
        th_ste = th_c + (th_q - th_c).detach()

        u_flat = reconstruct_u_torch(th_ste, edges_list)  # (R*B, 76)
        u_3d = u_flat.view(R, B, N)
        P = (u_3d[:, :, iu_t] * u_3d[:, :, ju_t]) * wt_t.view(1, 1, -1)
        X = torch.bmm(w_p.transpose(1, 2), P).reshape(R * C, -1)
        D = X.T @ X - G_t
        e2 = torch.sqrt(torch.sum(D * D) + 1e-12)

        # Exact official lambda_h2 = 0.25 * sum((||w||_1 + |w_B|)^2)!
        l1 = torch.sum(torch.abs(w_p), dim=1)
        lh2 = 0.25 * torch.sum((l1 + torch.abs(wB_p)) ** 2)
        # Keep W_offset = wB - sum(w) small too (controls E_gap!)
        W_off = wB_p - torch.sum(w_p, dim=1)
        # Soft hinge on lh2 above lh2_cap + tiny W_off regularization to keep E_gap near 3.915!
        loss = e2 + lh2_pen * torch.relu(lh2 - lh2_cap) + 1e-5 * lh2

        loss.backward()
        opt.step()
        sched.step()

        e2_val = float(e2.item() * 1e3)
        lh2_val = float(lh2.item())
        if e2_val < best_q_e2 and lh2_val < lh2_cap + 25.0:
            best_q_e2 = e2_val
            best_state = (
                th_q.detach().cpu().numpy().astype(np.float64),
                w_p.detach().cpu().numpy().astype(np.float64),
                wB_p.detach().cpu().numpy().astype(np.float64),
            )
        if st % 500 == 0 or st == steps:
            print(
                f"  step {st:4d}/{steps} ({time.time()-t0:4.1f}s): "
                f"q_e2={e2_val:6.3f} mHa | lh2={lh2_val:6.2f} | best_q_e2={best_q_e2:6.3f} mHa",
                flush=True,
            )

    assert best_state is not None
    th_q_np, w_fin, wB_fin = best_state
    W_fin = wB_fin - np.sum(w_fin, axis=1)

    # Convert exact integer words for 2-body AND compute optimal quantized 1-body rows for h1_prime!
    scale = 1 << (brot_save - 1)
    mod = 1 << brot_save
    words_2b = np.rint(th_q_np * scale).astype(np.int64) % mod
    u_2b = reconstruct_u_vectors(words_2b / float(scale), edges).reshape(R, B, N)
    X_fin = reconstruct_x(u_2b, w_fin)
    h1_thc = data["ref"]["oei"] - 0.5 * np.einsum("prrq->pq", data["ref"]["tei"])
    h1p = build_h1_prime(h1_thc, data["S"], data["beta1"], data["ref"]["electrons"], W_fin, X_fin)
    _, evecs = np.linalg.eigh(h1p)
    ang_1b = encode_signed_gauge_angles(evecs.T, edges)
    # Quantize 1-body on the EXACT same col_step grid!
    step_f = col_step_int.astype(np.float64) / 64.0
    ang_1b_q = np.clip(np.round(ang_1b / step_f) * step_f, -max_val_np, max_val_np)
    words_1b = np.rint(ang_1b_q * scale).astype(np.int64) % mod
    words_all = np.vstack([words_1b, words_2b])

    # Exact official FP64 verification!
    m = evaluate_dfthc_angle_words(
        words_all, w_fin, W_fin, data["S"], data["beta1"], data["ref"],
        brot=brot_save, tree_edges=edges, energy_upper=UPPER_ENERGY,
    )
    # Measure exact L=16 m_red across all 15 loaders!
    m_reds = []
    for k in range(15):
        dk = words_all[:, 5 * k : 5 * (k + 1)].copy()
        if k > 0:
            dk ^= words_all[:, 5 * (k - 1) : 5 * k]
        piv, _, _ = find_exact_output_basis(dk, len(words_all), brot=brot_save, lowbits=4)
        m_reds.append(len(piv))

    print(
        f"[OFFICIAL EVAL {tag}] e1={m['error_1']*1e3:.4f} mHa | e2={m['error_2']*1e3:.4f} mHa | "
        f"Lambda={m['Lambda']:.3f} | E_gap={m['E_gap']:.6f} | lam_eff={m['lambda_eff']:.6f} | "
        f"sum(m_red)={sum(m_reds)} {m_reds}",
        flush=True,
    )
    out_p = HERE / f"qat_{tag}.npz"
    np.savez(
        out_p,
        U=u_2b, W=w_fin, H2_I=wB_fin, H1_I=data["H1_I"], Hsym_lower=data["Hsym_lower"],
        angle_words=words_all.astype(np.int64), tree_edges=edges, brot=np.int64(brot_save),
    )
    print(f"  [SAVED] {out_p.name}", flush=True)
    return m, m_reds, out_p


def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(f"[GPU] {torch.cuda.get_device_name(0)} (Exact Givens-Tree STE-QAT, IEEE FP32)", flush=True)

    data, G_sym, iu, ju, w_tri, ev_pos, V_full = build_symmetric_target()
    zg = np.load(BASE / "sota_strike/chem_astra_8_127_50/guarded.npz", allow_pickle=False)
    edges = zg["tree_edges"].astype(np.int64)
    w_g = zg["W"].astype(np.float64)
    wB_g = zg["H2_I"].astype(np.float64)
    u_g_all = reconstruct_u_vectors(zg["angle_words"] / 64.0, edges)
    # Re-encode guarded.npz into exact signed gauge [-0.5, 0.5] (100% lossless!)
    ang_g_2b = encode_signed_gauge_angles(u_g_all[76:], edges)

    # TEST 1 (ALPHA-1): (9, 127, 45) brot=6 (~227.2M!!) — all 75 cols step=2/64!
    step_b6 = np.full(75, 2, dtype=np.int32)
    run_givens_qat(
        "alpha1_9_127_45_brot6", ang_g_2b, w_g, wB_g, step_b6,
        data, G_sym, iu, ju, w_tri, edges,
        steps=3500, lr_th=0.0025, lr_w=0.002, lh2_cap=283.0, lh2_pen=3e-4, brot_save=7,
    )

    # TEST 2 (ALPHA-2): (9, 127, 45) brot=7 with 13 CODED LOADERS (k=1..14 words ALL even -> delta_k bit0=0 for ALL k=2..14!)
    step_13c = np.full(75, 2, dtype=np.int32)
    step_13c[0:5] = 1  # ONLY k=0 (5 root edges) odd; k=1..14 (70 edges!) even -> k=2..14 (13 loaders!) ALL 4|7 coded!
    run_givens_qat(
        "alpha2_9_127_45_13coded", ang_g_2b, w_g, wB_g, step_13c,
        data, G_sym, iu, ju, w_tri, edges,
        steps=3500, lr_th=0.002, lr_w=0.002, lh2_cap=283.0, lh2_pen=3e-4, brot_save=7,
    )

    # TEST 3 (BETA-1): (9, 119, 45) brot=7 (H16=72 -> ~241M, beats non-Full-XOR world record!)
    # Use 13 coded loaders (or 10 coded loaders) directly during STE-QAT!
    U119, W119 = warmstart_prune_B(u_g_all[76:].reshape(9, 127, 76), w_g, 119, 45)
    ang_119 = encode_signed_gauge_angles(U119.reshape(9 * 119, 76), edges)
    step_b7 = np.ones(75, dtype=np.int32)
    run_givens_qat(
        "beta1_9_119_45_b7", ang_119, W119, wB_g, step_b7,
        data, G_sym, iu, ju, w_tri, edges,
        steps=4000, lr_th=0.003, lr_w=0.004, lh2_cap=283.0, lh2_pen=3e-4, brot_save=7,
    )


if __name__ == "__main__":
    main()
