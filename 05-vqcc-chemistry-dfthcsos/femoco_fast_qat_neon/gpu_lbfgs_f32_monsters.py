# SPDX-License-Identifier: Apache-2.0
"""RTX 5050 GPU Full-IEEE FP32 (TF32=OFF!) L-BFGS + Givens-Tree brot=7 QAT Monster-Shape Solver!
Uses strictly 1 CPU thread + RTX 5050 GPU!
Tests true continuous + brot=7 quantized floors of:
  - (9, 127, 42)  [250.1M @ 3498]
  - (9, 127, 40)  [247.1M @ 3498]
  - (9, 127, 38)  [244.1M @ 3498]
  - (9, 119, 45)  [245.7M, H16=72]
  - (9, 111, 46)  [232.2M! B=111 CLIFF, H16=68, RC=414]
  - (9, 111, 44)  [229.5M! B=111 CLIFF, H16=68, RC=396]
  - (10, 111, 40) [242.1M! B=111 CLIFF, R=10, 1110 vecs]
  - (12, 95, 38)  [244.4M! B=95 DOUBLE CLIFF, R=12, 1140 vecs]
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import sys, time
from pathlib import Path
import numpy as np
import torch

torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
VERIFIERS = BASE / "data/official/verifiers"
for _p in (str(HERE), str(VERIFIERS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from femoco_fast import decode_batch_fast
from gpu_shape_exact_lbfgs import build_symmetric_target
from gpu_qat_alpha_beta import encode_signed_gauge_angles
from gpu_smooth_qat_v2 import group_tree_levels, reconstruct_u_parallel_torch
from gpu_monster_shapes import warmstart_prune_B
from gpu_shape_screen import smart_init_UW

_, G_sym, iu, ju, w_tri, ev_pos, V_pos = build_symmetric_target()

zg = np.load(BASE / "sota_strike/chem_astra_8_127_50/guarded.npz", allow_pickle=False)
edges = zg["tree_edges"].astype(np.int64)
U_g = decode_batch_fast(edges, zg["angle_words"].astype(np.int32), brot=7)[76:].reshape(9, 127, 76)
W_g = zg["W"].astype(np.float64)

device = "cuda"
levels_t = [
    (
        torch.tensor(idx, dtype=torch.long, device=device),
        torch.tensor(p, dtype=torch.long, device=device),
        torch.tensor(q, dtype=torch.long, device=device),
    )
    for idx, p, q in group_tree_levels(edges)
]
iu_t = torch.tensor(iu, dtype=torch.long, device=device)
ju_t = torch.tensor(ju, dtype=torch.long, device=device)
wt_t = torch.tensor(w_tri, dtype=torch.float32, device=device)
G_t = torch.tensor(G_sym, dtype=torch.float32, device=device)


def eval_f64(u_np, w_np):
    R, B, N = u_np.shape
    C = w_np.shape[2]
    u_n = u_np / np.linalg.norm(u_np, axis=2, keepdims=True)
    P = (u_n[:, :, iu] * u_n[:, :, ju]) * w_tri[None, None, :]
    X = np.einsum("rbc,rbk->rck", w_np, P).reshape(R * C, -1)
    D = X.T @ X - G_sym
    e2 = float(np.linalg.norm(D) * 1e3)
    lh2 = float(0.25 * np.sum(np.sum(np.abs(w_np), axis=1) ** 2))
    return e2, lh2


def crack_shape(tag, R, B, C, U0, W0, adam_steps=1200, lbfgs_steps=350, qat_steps=800):
    t0 = time.time()
    e2_0, lh2_0 = eval_f64(U0, W0)
    print(f"\n[{tag} ({R:2d},{B:3d},{C:2d}) RC={R*C:3d}] START e2={e2_0:.3f} mHa lh2={lh2_0:.2f}", flush=True)

    # Stage 1: Fast Adam warmup on unit-sphere U + W with soft hinge on lh2 <= 286
    U_p = torch.tensor(U0, dtype=torch.float32, device=device, requires_grad=True)
    W_p = torch.tensor(W0, dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam([{"params": [U_p], "lr": 4e-3}, {"params": [W_p], "lr": 8e-3}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=adam_steps, eta_min=2e-4)
    for st in range(1, adam_steps + 1):
        opt.zero_grad(set_to_none=True)
        u_n = U_p / (torch.linalg.norm(U_p, dim=2, keepdim=True) + 1e-12)
        P = (u_n[:, :, iu_t] * u_n[:, :, ju_t]) * wt_t.view(1, 1, -1)
        X = torch.bmm(W_p.transpose(1, 2), P).reshape(R * C, -1)
        D = X.T @ X - G_t
        e2 = torch.sqrt(torch.sum(D * D) + 1e-12)
        lh2 = 0.25 * torch.sum(torch.sum(torch.abs(W_p), dim=1) ** 2)
        loss = e2 + 2e-4 * torch.relu(lh2 - 290.0)
        loss.backward()
        opt.step()
        sched.step()

    e2_a, lh2_a = eval_f64(U_p.detach().cpu().numpy().astype(np.float64), W_p.detach().cpu().numpy().astype(np.float64))
    print(f"  Stage1 Adam ({time.time()-t0:4.1f}s): e2={e2_a:.3f} mHa lh2={lh2_a:.2f}", flush=True)

    # Stage 2: Full-IEEE FP32 L-BFGS (20x sharper convergence than Adam!)
    lbfgs = torch.optim.LBFGS(
        [U_p, W_p], lr=1.0, max_iter=lbfgs_steps, history_size=40,
        tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn="strong_wolfe",
    )
    it_cnt = [0]

    def closure():
        lbfgs.zero_grad(set_to_none=True)
        u_n = U_p / (torch.linalg.norm(U_p, dim=2, keepdim=True) + 1e-12)
        P = (u_n[:, :, iu_t] * u_n[:, :, ju_t]) * wt_t.view(1, 1, -1)
        X = torch.bmm(W_p.transpose(1, 2), P).reshape(R * C, -1)
        D = X.T @ X - G_t
        e2_sq = torch.sum(D * D)
        lh2 = 0.25 * torch.sum(torch.sum(torch.sqrt(W_p * W_p + 1e-10), dim=1) ** 2)
        # Smooth L2^2 + smooth hinge on lh2 <= 292
        pen_lh = torch.relu(lh2 - 292.0)
        loss = e2_sq + 2e-7 * (pen_lh * pen_lh) + 5e-9 * lh2
        loss.backward()
        it_cnt[0] += 1
        return loss

    lbfgs.step(closure)
    u_c = U_p.detach().cpu().numpy().astype(np.float64)
    u_c /= np.linalg.norm(u_c, axis=2, keepdims=True)
    w_c = W_p.detach().cpu().numpy().astype(np.float64)
    e2_c, lh2_c = eval_f64(u_c, w_c)

    # Encode exact lossless signed-gauge Givens angles and check brot=7 & brot=6 raw snap!
    th_init = encode_signed_gauge_angles(u_c.reshape(R * B, 76), edges)  # in [-0.5, 0.5)
    words_b7 = (np.round(th_init * 64.0).astype(np.int64) & 127).astype(np.int32)
    u_b7 = decode_batch_fast(edges, words_b7, brot=7).reshape(R, B, 76)
    e2_b7_raw, _ = eval_f64(u_b7, w_c)

    words_b6 = (np.round(th_init * 32.0).astype(np.int64) & 63).astype(np.int32)
    u_b6 = decode_batch_fast(edges, words_b6, brot=6).reshape(R, B, 76)
    e2_b6_raw, _ = eval_f64(u_b6, w_c)

    print(
        f"  Stage2 L-BFGS ({time.time()-t0:4.1f}s, {it_cnt[0]} evals): "
        f"CONT e2={e2_c:.3f} mHa lh2={lh2_c:.2f} | "
        f"RAW brot=7 e2={e2_b7_raw:.3f} mHa | RAW brot=6 e2={e2_b6_raw:.3f} mHa",
        flush=True,
    )

    # Stage 3: If continuous e2 < 17.5 mHa, run fast brot=7 STE/Smooth QAT in Givens-angle space!
    best_e2_b7 = e2_b7_raw
    best_words = words_b7
    best_w = w_c
    if e2_c < 17.5 and qat_steps > 0:
        th_p = torch.tensor(th_init, dtype=torch.float32, device=device, requires_grad=True)
        W_q = torch.tensor(w_c, dtype=torch.float32, device=device, requires_grad=True)
        opt_q = torch.optim.Adam([{"params": [th_p], "lr": 1.2e-3}, {"params": [W_q], "lr": 2.5e-3}])
        sched_q = torch.optim.lr_scheduler.CosineAnnealingLR(opt_q, T_max=qat_steps, eta_min=1e-4)
        for st in range(1, qat_steps + 1):
            opt_q.zero_grad(set_to_none=True)
            frac = st / qat_steps
            # Straight-through estimator with exact 1/64 grid + signed gauge [-32/64, 31/64]
            th_cl = torch.clamp(th_p, -32.0 / 64.0, 31.0 / 64.0)
            th_q = torch.round(th_cl * 64.0) / 64.0
            th_eff = th_cl + (th_q - th_cl).detach() * min(1.0, 0.3 + 0.7 * frac)
            u_q = reconstruct_u_parallel_torch(th_eff, levels_t, N=76).view(R, B, 76)
            P = (u_q[:, :, iu_t] * u_q[:, :, ju_t]) * wt_t.view(1, 1, -1)
            X = torch.bmm(W_q.transpose(1, 2), P).reshape(R * C, -1)
            D = X.T @ X - G_t
            e2 = torch.sqrt(torch.sum(D * D) + 1e-12)
            lh2 = 0.25 * torch.sum(torch.sum(torch.abs(W_q), dim=1) ** 2)
            loss = e2 + 5e-4 * torch.relu(lh2 - 288.0)
            loss.backward()
            opt_q.step()
            sched_q.step()
            if st % 200 == 0 or st == qat_steps:
                th_np = np.clip(th_p.detach().cpu().numpy().astype(np.float64), -32.0 / 64.0, 31.0 / 64.0)
                w_np = W_q.detach().cpu().numpy().astype(np.float64)
                wq_np = (np.round(th_np * 64.0).astype(np.int64) & 127).astype(np.int32)
                uq_np = decode_batch_fast(edges, wq_np, brot=7).reshape(R, B, 76)
                e2q, lh2q = eval_f64(uq_np, w_np)
                if e2q < best_e2_b7:
                    best_e2_b7 = e2q
                    best_words = wq_np
                    best_w = w_np
        print(f"  Stage3 brot=7 STE-QAT ({time.time()-t0:4.1f}s): BEST brot=7 e2={best_e2_b7:.3f} mHa (lh2={eval_f64(decode_batch_fast(edges, best_words, brot=7).reshape(R,B,76), best_w)[1]:.2f})", flush=True)

    if best_e2_b7 < 23.0 or e2_c < 16.5:
        out_p = HERE / f"gpu_crack_{tag}_{R}_{B}_{C}.npz"
        np.savez(
            out_p,
            U_cont=u_c,
            W_cont=w_c,
            words_2b=best_words.astype(np.int16),
            W_b7=best_w,
            tree_edges=edges,
            e2_cont=np.float64(e2_c),
            e2_b7=np.float64(best_e2_b7),
        )
        print(f"  >>> SAVED {out_p.name} (cont={e2_c:.3f}, brot7={best_e2_b7:.3f} mHa) <<<", flush=True)


# 1. Warm-start (9, 111, 46) — B=111 CLIFF -> ~232.2M!!
u1, w1 = warmstart_prune_B(U_g, W_g, 111, 46, seed=11)
crack_shape("b111_c46", 9, 111, 46, u1, w1, adam_steps=1200, lbfgs_steps=350, qat_steps=800)

# 2. Warm-start (9, 111, 44) — B=111 CLIFF -> ~229.5M!!
u2, w2 = warmstart_prune_B(U_g, W_g, 111, 44, seed=12)
crack_shape("b111_c44", 9, 111, 44, u2, w2, adam_steps=1200, lbfgs_steps=350, qat_steps=800)

# 3. Warm-start (9, 119, 45) — H16=72 -> ~245.7M!!
u3, w3 = warmstart_prune_B(U_g, W_g, 119, 45, seed=13)
crack_shape("b119_c45", 9, 119, 45, u3, w3, adam_steps=1200, lbfgs_steps=350, qat_steps=800)

# 4. Warm-start (9, 119, 42) — H16=72 + C42 -> ~241.2M!!
u4, w4 = warmstart_prune_B(U_g, W_g, 119, 42, seed=14)
crack_shape("b119_c42", 9, 119, 42, u4, w4, adam_steps=1200, lbfgs_steps=350, qat_steps=800)

# 5. Fresh smart init (10, 111, 40) — B=111 CLIFF + R=10 -> ~242.1M!!
u5, w5 = smart_init_UW(10, 111, 40, ev_pos, V_pos, seed=15)
crack_shape("r10_b111_c40", 10, 111, 40, u5, w5, adam_steps=1800, lbfgs_steps=400, qat_steps=800)

# 6. Fresh smart init (12, 95, 38) — B=95 DOUBLE CLIFF -> ~244.4M!!
u6, w6 = smart_init_UW(12, 95, 38, ev_pos, V_pos, seed=16)
crack_shape("r12_b95_c38", 12, 95, 38, u6, w6, adam_steps=1800, lbfgs_steps=400, qat_steps=800)
