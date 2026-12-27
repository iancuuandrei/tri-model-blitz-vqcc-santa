# SPDX-License-Identifier: Apache-2.0
"""Continuation trainer: drives clean low-lam2_l1 checkpoint from ~35 mHa down below 10-14 mHa!

Also supports SVD copy-rank compression (e.g. C=54 -> C=50) and multi-shape continuation.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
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
REF_CACHE = HERE / "ref_femoco.npz"
N = 76
P = N * (N + 1) // 2
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def continue_train(
    ckpt_in: Path,
    ckpt_out: Path,
    adam_steps: int = 24000,
    lr_start: float = 2.0e-3,
    lr_end: float = 8.0e-5,
    lb32_iters: int = 2000,
    lb64_iters: int = 500,
    target_C: int | None = None,
    alpha_l1: float = 0.0,
) -> dict:
    t0 = time.time()
    with np.load(REF_CACHE) as d:
        rows_t = torch.tensor(d["rows"].astype(np.int64), dtype=torch.long, device=DEV)
        cols_t = torch.tensor(d["cols"].astype(np.int64), dtype=torch.long, device=DEV)
        sc64 = torch.tensor(d["scale_pair"].astype(np.float64), dtype=torch.float64, device=DEV)
        sc32 = sc64.to(torch.float32)
        H64 = torch.tensor(d["G_target"].astype(np.float64), dtype=torch.float64, device=DEV)
        H32 = H64.to(torch.float32)
        rows_np, cols_np, sc_np = d["rows"].astype(np.int64), d["cols"].astype(np.int64), d["scale_pair"].astype(np.float64)
    gc.collect()

    with np.load(ckpt_in) as ck:
        U0 = ck["U"].astype(np.float64)
        w0 = ck["w"].astype(np.float64)
    R, B, C = w0.shape

    # Optional exact per-group SVD copy compression C -> target_C!
    if target_C is not None and target_C < C:
        Phi_np = U0[..., rows_np] * U0[..., cols_np] * sc_np
        X_np = np.einsum("rbc,rbp->rcp", w0, Phi_np)
        w_new = np.zeros((R, B, target_C), dtype=np.float64)
        for r in range(R):
            U_svd, _, _ = np.linalg.svd(X_np[r], full_matrices=False)
            w_new[r] = w0[r] @ U_svd[:, :target_C]
        w0 = w_new
        C = target_C
        print(f"  [compress] SVD-compressed C -> {C}", flush=True)

    tag = f"cont_R{R}_B{B}_C{C}"
    U = torch.tensor(U0, dtype=torch.float32, device=DEV, requires_grad=True)
    w = torch.tensor(w0, dtype=torch.float32, device=DEV, requires_grad=True)

    @torch.no_grad()
    def exact_eval(U_t: torch.Tensor, w_t: torch.Tensor) -> tuple[float, float]:
        U64 = U_t.detach().to(torch.float64)
        U64 = U64 / U64.norm(dim=-1, keepdim=True)
        Phi = U64[..., rows_t] * U64[..., cols_t] * sc64
        w64 = w_t.detach().to(torch.float64)
        X = torch.einsum("rbc,rbp->rcp", w64, Phi).reshape(-1, P)
        E = X.T @ X - H64
        e2 = float(torch.sqrt((E * E).sum()).item())
        lam2_l1 = float(0.25 * (w64.abs().sum(dim=1) ** 2).sum().item())
        return e2, lam2_l1

    best_e2, best_l1 = exact_eval(U, w)
    best_U, best_w = U0.copy(), w0.copy()
    print(f"=== {tag} START: e2={1e3*best_e2:.3f} mHa | lam2_l1={best_l1:.2f} ===", flush=True)

    def save():
        ckpt_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(ckpt_out, U=best_U, w=best_w, error_2=best_e2, lam2_l1=best_l1, R=R, B=B, C=C)

    # Phase 1: Smooth zero-reset cosine Adam with warmup!
    if adam_steps > 0:
        opt = torch.optim.Adam([{"params": [U], "lr": lr_start}, {"params": [w], "lr": lr_start}])
        warmup = min(500, adam_steps // 10)

        def lr_lambda(step: int) -> float:
            if step < warmup:
                return (step + 1) / max(1, warmup)
            prog = (step - warmup) / max(1, adam_steps - warmup)
            return (lr_end / lr_start) + 0.5 * (1.0 - lr_end / lr_start) * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        for step in range(1, adam_steps + 1):
            opt.zero_grad()
            Un = U / U.norm(dim=-1, keepdim=True)
            Phi = Un[..., rows_t] * Un[..., cols_t] * sc32
            X = torch.einsum("rbc,rbp->rcp", w, Phi).reshape(-1, P)
            E = X.T @ X - H32
            L = torch.sqrt((E * E).sum() + 1e-12)
            if alpha_l1 > 0.0:
                l1 = torch.sqrt(w * w + 1e-8).sum(dim=1)
                L = L + alpha_l1 * 0.25 * (l1 * l1).sum()
            L.backward()
            torch.nn.utils.clip_grad_norm_([U, w], max_norm=2.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                U.div_(U.norm(dim=-1, keepdim=True))

            if step % 2000 == 0 or step == adam_steps:
                e2_v, l1_v = exact_eval(U, w)
                if e2_v < best_e2:
                    best_e2, best_l1 = e2_v, l1_v
                    best_U = U.detach().cpu().numpy().astype(np.float64)
                    best_w = w.detach().cpu().numpy().astype(np.float64)
                    save()
                print(
                    f"  [{tag}:adam] step {step:5d}/{adam_steps}: e2={1e3*e2_v:6.3f} mHa "
                    f"(best {1e3*best_e2:6.3f}) | lam2_l1={l1_v:6.1f} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

    # Phase 2: Scaled IEEE-FP32 L-BFGS (history=50)
    if lb32_iters > 0:
        U = torch.tensor(best_U, dtype=torch.float32, device=DEV, requires_grad=True)
        w = torch.tensor(best_w, dtype=torch.float32, device=DEV, requires_grad=True)
        opt32 = torch.optim.LBFGS(
            [U, w], lr=1.0, max_iter=50, history_size=50,
            line_search_fn="strong_wolfe", tolerance_grad=1e-13, tolerance_change=1e-16,
        )
        SCALE32 = 1e5

        def cl32():
            opt32.zero_grad()
            nrm = U.norm(dim=-1, keepdim=True)
            Un = U / nrm
            Phi = Un[..., rows_t] * Un[..., cols_t] * sc32
            X = torch.einsum("rbc,rbp->rcp", w, Phi).reshape(-1, P)
            E = X.T @ X - H32
            L = (E * E).sum() + 1e-5 * ((nrm - 1.0) ** 2).sum()
            tot = SCALE32 * L
            tot.backward()
            return tot

        n_out32 = max(1, lb32_iters // 50)
        for k in range(n_out32):
            opt32.step(cl32)
            if (k + 1) % 4 == 0 or k == n_out32 - 1:
                e2_v, l1_v = exact_eval(U, w)
                if e2_v < best_e2:
                    best_e2, best_l1 = e2_v, l1_v
                    with torch.no_grad():
                        best_U = (U / U.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float64)
                        best_w = w.detach().cpu().numpy().astype(np.float64)
                    save()
                print(
                    f"  [{tag}:lb32] iter {(k+1)*50:4d}/{lb32_iters}: e2={1e3*e2_v:6.3f} mHa "
                    f"(best {1e3*best_e2:6.3f}) | lam2_l1={l1_v:6.1f} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

    # Phase 3: Exact FP64 L-BFGS polish (history=50)
    if lb64_iters > 0:
        del U, w, H32, sc32
        torch.cuda.empty_cache()
        U64 = torch.tensor(best_U, dtype=torch.float64, device=DEV, requires_grad=True)
        w64 = torch.tensor(best_w, dtype=torch.float64, device=DEV, requires_grad=True)
        opt64 = torch.optim.LBFGS(
            [U64, w64], lr=1.0, max_iter=50, history_size=50,
            line_search_fn="strong_wolfe", tolerance_grad=1e-14, tolerance_change=1e-16,
        )
        SCALE64 = 1e6

        def cl64():
            opt64.zero_grad()
            nrm = U64.norm(dim=-1, keepdim=True)
            Un = U64 / nrm
            Phi = Un[..., rows_t] * Un[..., cols_t] * sc64
            X = torch.einsum("rbc,rbp->rcp", w64, Phi).reshape(-1, P)
            E = X.T @ X - H64
            L = (E * E).sum() + 1e-6 * ((nrm - 1.0) ** 2).sum()
            tot = SCALE64 * L
            tot.backward()
            return tot

        n_out64 = max(1, lb64_iters // 50)
        for k in range(n_out64):
            opt64.step(cl64)
            if (k + 1) % 2 == 0 or k == n_out64 - 1:
                e2_v, l1_v = exact_eval(U64, w64)
                if e2_v < best_e2:
                    best_e2, best_l1 = e2_v, l1_v
                    with torch.no_grad():
                        best_U = (U64 / U64.norm(dim=-1, keepdim=True)).cpu().numpy()
                        best_w = w64.detach().cpu().numpy()
                    save()
                print(
                    f"  [{tag}:lb64] iter {(k+1)*50:4d}/{lb64_iters}: e2={1e3*e2_v:6.3f} mHa "
                    f"(best {1e3*best_e2:6.3f}) | lam2_l1={l1_v:6.1f} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

    save()
    rec = dict(R=R, B=B, C=C, e2_mHa=round(1e3 * best_e2, 3), lam2_l1=round(best_l1, 2), seconds=round(time.time() - t0, 1))
    print(f">>> DONE {tag}: {json.dumps(rec)}", flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt_in", type=Path)
    ap.add_argument("ckpt_out", type=Path)
    ap.add_argument("--adam", type=int, default=20000)
    ap.add_argument("--lr-start", type=float, default=1.5e-3)
    ap.add_argument("--lr-end", type=float, default=5.0e-5)
    ap.add_argument("--lb32", type=int, default=2000)
    ap.add_argument("--lb64", type=int, default=500)
    ap.add_argument("--target-C", type=int, default=None)
    ap.add_argument("--alpha-l1", type=float, default=0.0)
    args = ap.parse_args()
    continue_train(
        args.ckpt_in, args.ckpt_out, adam_steps=args.adam, lr_start=args.lr_start,
        lr_end=args.lr_end, lb32_iters=args.lb32, lb64_iters=args.lb64,
        target_C=args.target_C, alpha_l1=args.alpha_l1,
    )


if __name__ == "__main__":
    main()
