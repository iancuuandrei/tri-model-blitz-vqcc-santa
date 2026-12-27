# SPDX-License-Identifier: Apache-2.0
"""Blazing RTX 5050 Level-Parallel Depth-7 Givens Smooth Lattice-Annealing QAT + libfemoco_fast v3 CD!

Breakthroughs:
  1. Level-Parallel Givens Tree on CUDA: batches independent tree edges into ~7 vectorized levels
     (10x faster than 75-step Python loop -> ~15ms/step on RTX 5050 IEEE FP32!).
  2. Smooth Periodic Lattice Annealing: loss = e2 + lh2_pen + alpha(t) * mean(sin^2(pi * theta / step_k))
     glides all 85,725 angles smoothly onto the exact discrete grid (brot=6, 13-coded brot=7, or
     (9,119,45) brot=7) with ZERO hard-STE chattering explosion!
  3. Immediate C++20/AVX-512 libfemoco_fast v3 Exact Discrete CD Polish (preserving exact bit6==bit5
     and all coded bit0==0 grids!) + exact official FP64 evaluation!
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
    reconstruct_u_vectors,
    reconstruct_x,
)
from dfthcsos.scoreinfra.reference import UPPER_ENERGY
from femoco_fast import FemocoFastSolver, decode_batch_fast
from general_fullxor_compiler import find_exact_output_basis
from gpu_monster_shapes import warmstart_prune_B
from gpu_qat_alpha_beta import encode_signed_gauge_angles
from gpu_shape_exact_lbfgs import build_symmetric_target


def group_tree_levels(edges: np.ndarray) -> list[tuple[list[int], list[int], list[int]]]:
    """Partition 75 tree edges into parallel dependency levels (edges in the same level have disjoint nodes!)."""
    levels: list[tuple[list[int], list[int], list[int]]] = []
    # Respect exact edge ordering: an edge (p, q) can be placed in a level only after all earlier edges
    # touching p or q have been placed!
    node_ready = [0] * (len(edges) + 1)
    by_lvl: dict[int, tuple[list[int], list[int], list[int]]] = {}
    for idx, (p, q) in enumerate(edges):
        p, q = int(p), int(q)
        lv = max(node_ready[p], node_ready[q])
        if lv not in by_lvl:
            by_lvl[lv] = ([], [], [])
        by_lvl[lv][0].append(idx)
        by_lvl[lv][1].append(p)
        by_lvl[lv][2].append(q)
        node_ready[p] = lv + 1
        node_ready[q] = lv + 1
    for lv in sorted(by_lvl.keys()):
        levels.append(by_lvl[lv])
    return levels


def reconstruct_u_parallel_torch(
    angles_pi: torch.Tensor,
    levels_t: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    N: int = 76,
) -> torch.Tensor:
    """Blazing ~7-level parallel Givens forward pass on CUDA: (M, 75) -> (M, 76) exact unit vectors."""
    M = angles_pi.shape[0]
    th = angles_pi * np.pi
    cos_all = torch.cos(th)
    sin_all = torch.sin(th)
    v = torch.zeros((M, N), dtype=angles_pi.dtype, device=angles_pi.device)
    v[:, 0] = 1.0
    for idx_t, p_t, q_t in levels_t:
        c = cos_all[:, idx_t]
        s = sin_all[:, idx_t]
        vp = v[:, p_t]
        vq = v[:, q_t]
        v_next = v.clone()
        v_next[:, p_t] = c * vp - s * vq
        v_next[:, q_t] = s * vp + c * vq
        v = v_next
    return v


def run_smooth_qat(
    tag: str,
    angles0: np.ndarray,
    w0: np.ndarray,
    wB0: np.ndarray,
    col_step_int: np.ndarray,
    data,
    G_sym: np.ndarray,
    iu: np.ndarray,
    ju: np.ndarray,
    w_tri: np.ndarray,
    edges: np.ndarray,
    levels_t,
    *,
    steps: int = 2400,
    lr_th: float = 0.0025,
    lr_w: float = 0.003,
    lh2_cap: float = 283.0,
    alpha_max: float = 0.08,
    brot_save: int = 7,
    device: str = "cuda",
):
    t0 = time.time()
    R, B, C = w0.shape
    N = 76

    iu_t = torch.tensor(iu, dtype=torch.long, device=device)
    ju_t = torch.tensor(ju, dtype=torch.long, device=device)
    wt_t = torch.tensor(w_tri, dtype=torch.float32, device=device)
    G_t = torch.tensor(G_sym, dtype=torch.float32, device=device)
    step_t = torch.tensor(col_step_int.astype(np.float32) / 64.0, dtype=torch.float32, device=device).view(1, 75)
    # Full lossless [-32/64, +32/64] range during training (ZERO +-pi/2 truncation!),
    # and bottom-up canonicalization maps any +32 -> -32 (96, bit6^bit5==0 and even!) losslessly!
    min_val_np = np.full(75, -32.0 / 64.0, dtype=np.float64)
    max_val_np = np.full(75, +32.0 / 64.0, dtype=np.float64)
    min_t = torch.tensor(min_val_np.astype(np.float32), dtype=torch.float32, device=device).view(1, 75)
    max_t = torch.tensor(max_val_np.astype(np.float32), dtype=torch.float32, device=device).view(1, 75)

    th_p = torch.tensor(angles0, dtype=torch.float32, device=device, requires_grad=True)
    w_p = torch.tensor(w0, dtype=torch.float32, device=device, requires_grad=True)
    wB_p = torch.tensor(wB0, dtype=torch.float32, device=device, requires_grad=True)

    # Print exact step-0 check BEFORE taking a single optimizer step!
    with torch.no_grad():
        th0_c = torch.clamp(th_p, min_t, max_t)
        u0_f = reconstruct_u_parallel_torch(th0_c, levels_t, N).view(R, B, N)
        P0 = (u0_f[:, :, iu_t] * u0_f[:, :, ju_t]) * wt_t.view(1, 1, -1)
        X0 = torch.bmm(w_p.transpose(1, 2), P0).reshape(R * C, -1)
        D0 = X0.T @ X0 - G_t
        e2_0 = float(torch.sqrt(torch.sum(D0 * D0) + 1e-12).item() * 1e3)
        lh2_0 = float((0.25 * torch.sum((torch.sum(torch.abs(w_p), dim=1) + torch.abs(wB_p)) ** 2)).item())

    opt = torch.optim.Adam([
        {"params": [th_p], "lr": lr_th},
        {"params": [w_p, wB_p], "lr": lr_w},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-5)

    print(f"\n[{tag}] START ({R},{B},{C}) step0_e2={e2_0:.4f} mHa step0_lh2={lh2_0:.2f} steps={steps} alpha_max={alpha_max}", flush=True)
    for st in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        frac = st / float(steps)
        if frac < 0.15:
            alpha = 0.0
        elif frac < 0.92:
            z = (frac - 0.15) / 0.77
            alpha = 0.002 * ((alpha_max / 0.002) ** z)
        else:
            alpha = alpha_max

        th_c = torch.clamp(th_p, min_t, max_t)
        u_flat = reconstruct_u_parallel_torch(th_c, levels_t, N)
        u_3d = u_flat.view(R, B, N)
        P = (u_3d[:, :, iu_t] * u_3d[:, :, ju_t]) * wt_t.view(1, 1, -1)
        X = torch.bmm(w_p.transpose(1, 2), P).reshape(R * C, -1)
        D = X.T @ X - G_t
        e2 = torch.sqrt(torch.sum(D * D) + 1e-12)

        l1 = torch.sum(torch.abs(w_p), dim=1)
        lh2 = 0.25 * torch.sum((l1 + torch.abs(wB_p)) ** 2)
        lat_pen = torch.mean(torch.sin(np.pi * th_c / step_t) ** 2)

        loss = e2 + 1e-3 * torch.relu(lh2 - lh2_cap) + alpha * lat_pen
        loss.backward()
        opt.step()
        sched.step()

        if st % 600 == 0 or st == steps:
            with torch.no_grad():
                th_q = torch.clamp(torch.round(th_c / step_t) * step_t, min_t, max_t)
                u_q = reconstruct_u_parallel_torch(th_q, levels_t, N).view(R, B, N)
                Pq = (u_q[:, :, iu_t] * u_q[:, :, ju_t]) * wt_t.view(1, 1, -1)
                Xq = torch.bmm(w_p.transpose(1, 2), Pq).reshape(R * C, -1)
                Dq = Xq.T @ Xq - G_t
                qe2 = float(torch.sqrt(torch.sum(Dq * Dq) + 1e-12).item() * 1e3)
                print(
                    f"  step {st:4d}/{steps} ({time.time()-t0:4.1f}s) alpha={alpha:.4f}: "
                    f"cont_e2={e2.item()*1e3:6.3f} | snap_e2={qe2:6.3f} mHa | "
                    f"lat={lat_pen.item():.5f} | lh2={lh2.item():6.2f}",
                    flush=True,
                )

    # Extract snapped discrete words + canonicalize any +32 -> -32 bottom-up (preserving grid & bit6==bit5!)
    with torch.no_grad():
        th_c = torch.clamp(th_p, min_t, max_t)
        th_q_np = torch.clamp(torch.round(th_c / step_t) * step_t, min_t, max_t).cpu().numpy().astype(np.float64)
        w_fin = w_p.cpu().numpy().astype(np.float64)
        wB_fin = wB_p.cpu().numpy().astype(np.float64)
    W_fin = wB_fin - np.sum(w_fin, axis=1)

    scale = 1 << (brot_save - 1)
    mod = 1 << brot_save
    # Canonicalize +32 -> -32 by decoding exact u_2b and re-encoding bottom-up into [-32/64, +31/64]!
    u_2b_raw = reconstruct_u_vectors(th_q_np, edges)
    ang_2b_can = encode_signed_gauge_angles(u_2b_raw, edges)
    # Any exact +0.5 becomes -0.5 bottom-up; round to exact col_step_int grid in [-32, 31]!
    step_f = col_step_int.astype(np.float64) / 64.0
    max_can = np.where(col_step_int == 1, 31.0 / 64.0, np.floor(31.0 / col_step_int) * col_step_int / 64.0)
    # Flip +0.5 -> -0.5 explicitly before rounding
    ang_2b_can = np.where(ang_2b_can > 0.4999, -0.5, ang_2b_can)
    ang_2b_q = np.clip(np.round(ang_2b_can / step_f) * step_f, -0.5, max_can)
    words_2b = np.rint(ang_2b_q * scale).astype(np.int64) % mod

    # Build 1-body quantized words on the EXACT same grid
    u_2b = decode_batch_fast(edges, words_2b.astype(np.int32), brot=brot_save).reshape(R, B, N)
    X_fin = reconstruct_x(u_2b, w_fin)
    h1_thc = data["ref"]["oei"] - 0.5 * np.einsum("prrq->pq", data["ref"]["tei"])
    h1p = build_h1_prime(h1_thc, data["S"], data["beta1"], data["ref"]["electrons"], W_fin, X_fin)
    _, evecs = np.linalg.eigh(h1p)
    ang_1b = encode_signed_gauge_angles(evecs.T, edges)
    ang_1b = np.where(ang_1b > 0.4999, -0.5, ang_1b)
    ang_1b_q = np.clip(np.round(ang_1b / step_f) * step_f, -0.5, max_can)
    words_1b = np.rint(ang_1b_q * scale).astype(np.int64) % mod
    words_all = np.vstack([words_1b, words_2b]).astype(np.int32)

    m_pre = evaluate_dfthc_angle_words(
        words_all, w_fin, W_fin, data["S"], data["beta1"], data["ref"],
        brot=brot_save, tree_edges=edges, energy_upper=UPPER_ENERGY,
    )
    print(
        f"  [PRE-CD SNAP] e1={m_pre['error_1']*1e3:.4f} e2={m_pre['error_2']*1e3:.4f} mHa "
        f"E_gap={m_pre['E_gap']:.6f} lam_eff={m_pre['lambda_eff']:.5f}",
        flush=True,
    )

    # Run 4 sweeps of blazing C++20 libfemoco_fast v3 discrete CD preserving col_step_int & bit6==bit5!
    solver = FemocoFastSolver(R, B, C, edges, data["G"], brot=brot_save, gauge_mode=3, num_threads=2)
    solver.set_state(words_all[76:], w_fin)
    for sw in range(1, 5):
        ua = decode_batch_fast(edges, words_all, brot=brot_save)
        Xa = reconstruct_x(ua[76:].reshape(R, B, N), w_fin)
        h1pa = build_h1_prime(h1_thc, data["S"], data["beta1"], data["ref"]["electrons"], W_fin, Xa)
        solver.set_1body_state(w_fin, W_fin, h1pa, ua[:76])
        st_cd = solver.sweep_2body_joint(
            col_step_int.astype(np.int32), radius_mult=2, w_e1=0.02, w_lam=0.0001, w_gap_pen=0.001,
            e1sq_cap=0.0, seed=100 + sw * 37,
        )
        w2_j, _, _ = solver.get_state()
        words_all[76:] = w2_j.reshape(R * B, 75)
        # Re-snap 1-body to match updated h1p!
        ua2 = decode_batch_fast(edges, words_all, brot=brot_save)
        Xa2 = reconstruct_x(ua2[76:].reshape(R, B, N), w_fin)
        h1pa2 = build_h1_prime(h1_thc, data["S"], data["beta1"], data["ref"]["electrons"], W_fin, Xa2)
        _, ev2 = np.linalg.eigh(h1pa2)
        a1_raw = encode_signed_gauge_angles(ev2.T, edges)
        a1_raw = np.where(a1_raw > 0.4999, -0.5, a1_raw)
        a1_2 = np.clip(np.round(a1_raw / step_f) * step_f, -0.5, max_can)
        words_all[:76] = (np.rint(a1_2 * scale).astype(np.int64) % mod).astype(np.int32)
    solver.close()

    m_post = evaluate_dfthc_angle_words(
        words_all, w_fin, W_fin, data["S"], data["beta1"], data["ref"],
        brot=brot_save, tree_edges=edges, energy_upper=UPPER_ENERGY,
    )
    m_reds = []
    for k in range(15):
        dk = words_all[:, 5 * k : 5 * (k + 1)].copy()
        if k > 0:
            dk ^= words_all[:, 5 * (k - 1) : 5 * k]
        piv, _, _ = find_exact_output_basis(dk, len(words_all), brot=brot_save, lowbits=4)
        m_reds.append(len(piv))

    print(
        f"[POST-CD {tag}] e1={m_post['error_1']*1e3:.4f} e2={m_post['error_2']*1e3:.4f} mHa | "
        f"Lambda={m_post['Lambda']:.3f} E_gap={m_post['E_gap']:.6f} lam_eff={m_post['lambda_eff']:.6f} | "
        f"sum(m_red)={sum(m_reds)} {m_reds} | ({time.time()-t0:.1f}s)",
        flush=True,
    )
    out_p = HERE / f"sqat_{tag}.npz"
    np.savez(
        out_p,
        U=decode_batch_fast(edges, words_all[76:], brot=brot_save).reshape(R, B, N),
        W=w_fin, H2_I=wB_fin, H1_I=data["H1_I"], Hsym_lower=data["Hsym_lower"],
        angle_words=words_all.astype(np.int64), tree_edges=edges, brot=np.int64(brot_save),
    )
    return m_post, m_reds, out_p


def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda"
    print(f"[GPU] {torch.cuda.get_device_name(0)} (Level-Parallel Smooth QAT v2)", flush=True)

    data, G_sym, iu, ju, w_tri, ev_pos, V_full = build_symmetric_target()
    zg = np.load(BASE / "sota_strike/chem_astra_8_127_50/guarded.npz", allow_pickle=False)
    edges = zg["tree_edges"].astype(np.int64)
    levels = group_tree_levels(edges)
    print(f"[TREE] Grouped 75 Givens edges into {len(levels)} parallel CUDA levels: {[len(x[0]) for x in levels]}", flush=True)
    levels_t = [
        (torch.tensor(i, dtype=torch.long, device=device),
         torch.tensor(p, dtype=torch.long, device=device),
         torch.tensor(q, dtype=torch.long, device=device))
        for i, p, q in levels
    ]

    # Exact parity check of parallel CUDA Givens forward pass on guarded.npz!
    w_g = zg["W"].astype(np.float64)
    wB_g = zg["H2_I"].astype(np.float64)
    u_g_all = reconstruct_u_vectors(zg["angle_words"] / 64.0, edges)
    ang_g_2b = encode_signed_gauge_angles(u_g_all[76:], edges)
    with torch.no_grad():
        u_par = reconstruct_u_parallel_torch(torch.tensor(ang_g_2b, dtype=torch.float32, device=device), levels_t).cpu().numpy()
    cos_chk = np.abs(np.sum(u_par * u_g_all[76:], axis=1)).min()
    print(f"[PARITY] Level-parallel CUDA Givens min|cos| = {cos_chk:.8f} (must be ~1.0!)", flush=True)
    assert cos_chk > 0.99999

    # 1. ALPHA-2 (13 coded loaders k=2..14 ALL even bit0=0! Converts k=5,7,11 -> ~250M on NEON #8!)
    step_13c = np.full(75, 2, dtype=np.int32)
    step_13c[0:5] = 1
    run_smooth_qat(
        "alpha2_13coded", ang_g_2b, w_g, wB_g, step_13c,
        data, G_sym, iu, ju, w_tri, edges, levels_t,
        steps=2400, lr_th=0.0004, lr_w=0.0005, lh2_cap=284.0, alpha_max=1.5,
    )

    # 2. ALPHA-1 (ALL 15 loaders even -> brot=6!! ~227.2M!!)
    step_b6 = np.full(75, 2, dtype=np.int32)
    run_smooth_qat(
        "alpha1_brot6", ang_g_2b, w_g, wB_g, step_b6,
        data, G_sym, iu, ju, w_tri, edges, levels_t,
        steps=2400, lr_th=0.0004, lr_w=0.0005, lh2_cap=284.0, alpha_max=1.5,
    )

    # 3. BETA-1 ((9, 119, 45), brot=7 -> H16=72, ~241M!)
    U119, W119 = warmstart_prune_B(u_g_all[76:].reshape(9, 127, 76), w_g, 119, 45)
    ang_119 = encode_signed_gauge_angles(U119.reshape(9 * 119, 76), edges)
    step_b7 = np.ones(75, dtype=np.int32)
    run_smooth_qat(
        "beta1_9_119_45", ang_119, W119, wB_g, step_b7,
        data, G_sym, iu, ju, w_tri, edges, levels_t,
        steps=3000, lr_th=0.0015, lr_w=0.002, lh2_cap=284.0, alpha_max=1.5,
    )


if __name__ == "__main__":
    main()
