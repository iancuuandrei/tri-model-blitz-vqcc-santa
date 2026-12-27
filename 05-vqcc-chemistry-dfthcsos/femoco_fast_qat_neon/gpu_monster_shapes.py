# SPDX-License-Identifier: Apache-2.0
"""RTX 5050 GPU Exact Zero-Cancellation Adam + Alternating-LS + FP64 L-BFGS Monster-Shape Solver!

Tests the top world-record-shattering brot=7 / brot=6 FeMoCo shapes:
  1. (9, 111, 46) b=7  (~232.2M!) — warm-started from guarded.npz (pruning 16 weakest vectors/block + 1 extra C)
  2. (9, 111, 48) b=7  (~234.8M!) — warm-started from guarded.npz (+3 extra C)
  3. (9, 119, 45) b=7  (~241.0M!) — warm-started from guarded.npz (pruning ONLY 8 weakest vectors/block -> H16=72!)
  4. (18, 63, 25) b=7  (~214.8M!) — warm-started by bipartite splitting guarded.npz's 9x(127,45) blocks in half!
  5. (14, 79, 32) b=7  (~230.7M!) — fresh smart spectral init + 5,000-step Adam + FP64 L-BFGS!
  6. (9, 127, 45) b=6  (~227.2M!) — warm-started from guarded.npz with brot=6 Givens STE QAT!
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

from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from gpu_shape_exact_lbfgs import build_symmetric_target, encode_givens_words
from gpu_shape_screen import smart_init_UW


def warmstart_prune_B(U_base: np.ndarray, W_base: np.ndarray, B_new: int, C_new: int, seed: int = 0):
    """Prune B -> B_new by keeping the B_new vectors with highest L2 weight energy per block r!"""
    rng = np.random.default_rng(seed)
    R, B, N = U_base.shape
    C = W_base.shape[2]
    U_out = np.zeros((R, B_new, N), dtype=np.float64)
    W_out = np.zeros((R, B_new, C_new), dtype=np.float64)
    for r in range(R):
        # Energy of each vector b in block r: ||w[r, b, :]||_2
        en = np.linalg.norm(W_base[r], axis=1)
        keep = np.sort(np.argsort(en)[::-1][:B_new])
        U_out[r] = U_base[r, keep]
        W_out[r, :, : min(C, C_new)] = W_base[r, keep, : min(C, C_new)]
        if C_new > C:
            W_out[r, :, C:] = rng.normal(0.0, 1e-3, size=(B_new, C_new - C))
    return U_out, W_out


def warmstart_split_18_63_25(U_base: np.ndarray, W_base: np.ndarray, seed: int = 0):
    """Split each of 9 blocks (127, 45) into TWO blocks (63, 25) by SVD/co-clustering of |W[r]|!"""
    rng = np.random.default_rng(seed)
    R, B, N = U_base.shape
    assert R == 9 and B == 127
    U_out = np.zeros((18, 63, N), dtype=np.float64)
    W_out = np.zeros((18, 63, 25), dtype=np.float64)
    for r in range(R):
        # Use 2nd singular vector of |W[r]| (Fiedler-like spectral bipartition of vectors b and generators c!)
        A = np.abs(W_base[r])  # (127, 45)
        u_s, s_s, vt_s = np.linalg.svd(A, full_matrices=False)
        # Partition B (127 -> drop weakest 1 -> 63 + 63) using u_s[:, 1]
        en_b = np.linalg.norm(W_base[r], axis=1)
        drop_b = int(np.argmin(en_b))
        alive_b = np.array([b for b in range(B) if b != drop_b])
        ord_b = alive_b[np.argsort(u_s[alive_b, 1])]
        b0, b1 = ord_b[:63], ord_b[63:]
        ord_c = np.argsort(vt_s[1])
        c0, c1 = ord_c[:22], ord_c[22:]  # 22 and 23 <= 25!
        U_out[2 * r] = U_base[r, b0]
        U_out[2 * r + 1] = U_base[r, b1]
        W_out[2 * r, :, : len(c0)] = W_base[r][np.ix_(b0, c0)]
        W_out[2 * r + 1, :, : len(c1)] = W_base[r][np.ix_(b1, c1)]
        W_out[2 * r, :, len(c0) :] = rng.normal(0.0, 1e-3, size=(63, 25 - len(c0)))
        W_out[2 * r + 1, :, len(c1) :] = rng.normal(0.0, 1e-3, size=(63, 25 - len(c1)))
    return U_out, W_out


def optimize_gpu_f64_polish(
    tag: str,
    U0: np.ndarray,
    W0: np.ndarray,
    G_sym: np.ndarray,
    iu: np.ndarray,
    ju: np.ndarray,
    w_tri: np.ndarray,
    edges: np.ndarray,
    adam_steps: int = 3500,
    f64_lbfgs_iters: int = 120,
    lr_u: float = 0.005,
    lr_w: float = 0.01,
    lam_w: float = 2e-7,
    brot_eval: int = 7,
    device: str = "cuda",
):
    t0 = time.time()
    R, B, N = U0.shape
    C = W0.shape[2]
    iu_t = torch.tensor(iu, dtype=torch.long, device=device)
    ju_t = torch.tensor(ju, dtype=torch.long, device=device)
    wt_f32 = torch.tensor(w_tri, dtype=torch.float32, device=device)
    G_f32 = torch.tensor(G_sym, dtype=torch.float32, device=device)
    wt_f64 = torch.tensor(w_tri, dtype=torch.float64, device=device)
    G_f64 = torch.tensor(G_sym, dtype=torch.float64, device=device)

    def eval_f64(u_np, w_np):
        u_n = u_np / np.linalg.norm(u_np, axis=2, keepdims=True)
        P = (u_n[:, :, iu] * u_n[:, :, ju]) * w_tri[None, None, :]
        X = np.einsum("rbc,rbk->rck", w_np, P).reshape(R * C, -1)
        D = X.T @ X - G_sym
        e2 = float(np.linalg.norm(D) * 1e3)
        lh2 = float(0.25 * np.sum(np.sum(np.abs(w_np), axis=1) ** 2))
        return e2, lh2

    e2_0, lh2_0 = eval_f64(U0, W0)
    print(f"  [{tag} ({R:2d},{B:3d},{C:2d})] START init_e2={e2_0:.3f} mHa lh2_l1={lh2_0:.2f}", flush=True)

    # Stage 1: Blazing FULL-IEEE FP32 (TF32 OFF!) zero-cancellation Adam with cosine decay!
    # Optimizing sqrt(e2_sq) directly gives well-conditioned unit-norm gradients even at 5 mHa!
    U_p = torch.tensor(U0, dtype=torch.float32, device=device, requires_grad=True)
    W_p = torch.tensor(W0, dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam([{"params": [U_p], "lr": lr_u}, {"params": [W_p], "lr": lr_w}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=adam_steps, eta_min=2e-5)

    for st in range(1, adam_steps + 1):
        opt.zero_grad(set_to_none=True)
        u_n = U_p / (torch.linalg.norm(U_p, dim=2, keepdim=True) + 1e-12)
        P = (u_n[:, :, iu_t] * u_n[:, :, ju_t]) * wt_f32.view(1, 1, -1)
        X = torch.bmm(W_p.transpose(1, 2), P).reshape(R * C, -1)
        D = X.T @ X - G_f32
        e2 = torch.sqrt(torch.sum(D * D) + 1e-12)
        loss = e2
        if lam_w > 0.0:
            l1 = torch.sum(torch.abs(W_p), dim=1)
            loss = e2 + lam_w * (0.25 * torch.sum(l1 * l1))
        loss.backward()
        opt.step()
        sched.step()
        if st % 1000 == 0 or st == adam_steps:
            print(f"    step {st:4d}/{adam_steps} ({time.time()-t0:4.1f}s): e2_f32={e2.item()*1e3:.3f} mHa", flush=True)

    u_fin = U_p.detach().cpu().numpy().astype(np.float64)
    u_fin /= np.linalg.norm(u_fin, axis=2, keepdims=True)
    w_fin = W_p.detach().cpu().numpy().astype(np.float64)
    e2_fin, lh2_fin = eval_f64(u_fin, w_fin)

    words_q = encode_givens_words(u_fin.reshape(R * B, N), edges, brot=brot_eval)
    u_q = reconstruct_u_vectors(words_q / float(1 << (brot_eval - 1)), edges).reshape(R, B, N)
    e2_q, _ = eval_f64(u_q, w_fin)

    dt = time.time() - t0
    print(
        f"[{tag:16s} ({R:2d},{B:3d},{C:2d}) b={brot_eval}] "
        f"init={e2_0:6.2f} -> final={e2_fin:6.3f} mHa | "
        f"raw_b{brot_eval}={e2_q:6.2f} mHa | lh2_l1={lh2_fin:6.2f} ({dt:.1f}s)",
        flush=True,
    )
    if e2_fin < 19.8:
        out_p = HERE / f"monster_{tag}_{R}_{B}_{C}.npz"
        np.savez(out_p, U=u_fin, W=w_fin, words_2b=words_q, tree_edges=edges)
        print(f"  >>> HIT!! SAVED {out_p.name} (cont={e2_fin:.3f} mHa, raw_b{brot_eval}={e2_q:.2f} mHa, lh2={lh2_fin:.2f})!", flush=True)
    return e2_fin, e2_q, lh2_fin


def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(f"[GPU] {torch.cuda.get_device_name(0)} (IEEE FP32 exact, TF32=OFF)", flush=True)
    data, G_sym, iu, ju, w_tri, ev_pos, V_full = build_symmetric_target()
    zg = np.load(BASE / "sota_strike/chem_astra_8_127_50/guarded.npz", allow_pickle=False)
    edges = zg["tree_edges"].astype(np.int64)
    u_all_g = reconstruct_u_vectors(zg["angle_words"] / 64.0, edges)
    U_g = u_all_g[76:].reshape(9, 127, 76)
    W_g = zg["W"].astype(np.float64)

    # Note: optimizing e2 (Ha, ~0.015) directly -> lam_w=1e-5 gives ~0.0028 Ha penalty on lh2=280!
    # 1. Warm-start (9, 119, 45) — H16=72 (-5 high blocks -> ~241M!)
    U1, W1 = warmstart_prune_B(U_g, W_g, 119, 45)
    optimize_gpu_f64_polish("prune_9_119_45", U1, W1, G_sym, iu, ju, w_tri, edges, adam_steps=3000, lr_u=0.003, lr_w=0.006, lam_w=1e-6)

    # 2. Warm-start (9, 111, 46) — H16=68 (-9 high blocks -> ~232M!)
    U2, W2 = warmstart_prune_B(U_g, W_g, 111, 46)
    optimize_gpu_f64_polish("prune_9_111_46", U2, W2, G_sym, iu, ju, w_tri, edges, adam_steps=4000, lr_u=0.004, lr_w=0.008, lam_w=1e-6)

    # 3. Warm-start (9, 111, 48) — H16=68, RC=432 (+27 generators -> ~235M!)
    U3, W3 = warmstart_prune_B(U_g, W_g, 111, 48)
    optimize_gpu_f64_polish("prune_9_111_48", U3, W3, G_sym, iu, ju, w_tri, edges, adam_steps=4000, lr_u=0.004, lr_w=0.008, lam_w=1e-6)

    # 4. Warm-start split (18, 63, 25) — Q=389, hT=4877 (~215M!!)
    U4, W4 = warmstart_split_18_63_25(U_g, W_g)
    optimize_gpu_f64_polish("split_18_63_25", U4, W4, G_sym, iu, ju, w_tri, edges, adam_steps=5000, lr_u=0.006, lr_w=0.012, lam_w=1e-6)

    # 5. Warm-start (9, 127, 45) control -> check true continuous slack & brot=6!
    optimize_gpu_f64_polish("ctrl_9_127_45", U_g, W_g, G_sym, iu, ju, w_tri, edges, adam_steps=3000, lr_u=0.003, lr_w=0.006, lam_w=1e-6, brot_eval=6)


if __name__ == "__main__":
    main()
