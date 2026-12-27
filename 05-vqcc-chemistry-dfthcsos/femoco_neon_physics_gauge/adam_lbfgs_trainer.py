# SPDX-License-Identifier: Apache-2.0
"""Ultra-low-RAM (<600 MB CPU) IEEE-FP32 Adam + Gauge-Fixed L-BFGS + FP64 Polish GPU Trainer.

Minimizes `error_2 = sqrt(||X^T X - G||_F^2)` with Adam (constant O(1) gradient scale across
5 orders of magnitude!) + gentle nuclear-norm L1^2 steering (`gamma_nuc`) to land directly
in a low-Lambda_H2 physical basin, then switches to gauge-fixed scaled L-BFGS (history=30)
and exact FP64 polish! Checkpoints every phase so zero compute is ever lost.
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
REF_CACHE = HERE / "ref_femoco.npz"
N = 76
P = N * (N + 1) // 2
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_minimal_init_and_gpu_target(R: int, B: int, C: int, seed: int = 42, init_ckpt: Path | None = None):
    """Load ONLY required arrays from ref_femoco.npz, push H to GPU, free host RAM immediately."""
    with np.load(REF_CACHE) as d:
        rows_np = d["rows"].astype(np.int64)
        cols_np = d["cols"].astype(np.int64)
        sc_np = d["scale_pair"].astype(np.float64)
        H64_np = d["G_target"].astype(np.float64)
        if init_ckpt is None:
            K = R * C
            evals = d["evals"][:K].astype(np.float64)
            evecs = d["evecs"][:, :K].astype(np.float64)

    if init_ckpt is not None:
        with np.load(init_ckpt) as ck:
            U0 = ck["U"].astype(np.float64)
            w0 = ck["w"].astype(np.float64)
    else:
        rng = np.random.default_rng(seed)
        sig = np.maximum(evals, 0.0)
        V_pk = (np.sqrt(sig)[None, :] * evecs).T  # (K, P)
        del evals, evecs
        U0 = rng.standard_normal((R, B, N))
        for r in range(R):
            for b in range(min(B, N)):
                U0[r, b, b] += 1.0
        U0 /= np.linalg.norm(U0, axis=2, keepdims=True)
        w0 = np.zeros((R, B, C), dtype=np.float64)
        for r in range(R):
            modes_r = V_pk[r::R][:C]
            Phi_r = U0[r][:, rows_np] * U0[r][:, cols_np] * sc_np
            w0[r] = np.linalg.solve(Phi_r @ Phi_r.T + 1e-2 * np.eye(B), Phi_r @ modes_r.T)
        del V_pk

    H64 = torch.tensor(H64_np, dtype=torch.float64, device=DEV)
    H32 = H64.to(torch.float32)
    rows_t = torch.tensor(rows_np, dtype=torch.long, device=DEV)
    cols_t = torch.tensor(cols_np, dtype=torch.long, device=DEV)
    sc64 = torch.tensor(sc_np, dtype=torch.float64, device=DEV)
    sc32 = sc64.to(torch.float32)
    del H64_np, rows_np, cols_np, sc_np
    gc.collect()
    return U0, w0, H32, H64, rows_t, cols_t, sc32, sc64


def train_shape(
    R: int,
    B: int,
    C: int,
    adam_steps: int = 3000,
    lb32_iters: int = 2500,
    lb64_iters: int = 300,
    gamma_nuc: float = 1e-7,
    seed: int = 42,
    init_ckpt: Path | None = None,
    out_path: Path | None = None,
) -> dict:
    tag = f"R{R}_B{B}_C{C}"
    t0 = time.time()
    print(f"\n================ {tag} (RC={R*C}, A={N+R*B}, sel={(N+R*B-1).bit_length()}, gamma={gamma_nuc:.1e}) ================", flush=True)
    U0, w0, H32, H64, rows_t, cols_t, sc32, sc64 = load_minimal_init_and_gpu_target(R, B, C, seed=seed, init_ckpt=init_ckpt)

    @torch.no_grad()
    def exact_e2(U_t: torch.Tensor, w_t: torch.Tensor) -> float:
        U64 = U_t.detach().to(torch.float64)
        U64 = U64 / U64.norm(dim=-1, keepdim=True)
        Phi = U64[..., rows_t] * U64[..., cols_t] * sc64
        X = torch.einsum("rbc,rbp->rcp", w_t.detach().to(torch.float64), Phi).reshape(-1, P)
        E = X.T @ X - H64
        return float(torch.sqrt((E * E).sum()).item())

    def loss32_e2sq(U_t: torch.Tensor, w_t: torch.Tensor) -> torch.Tensor:
        Phi = U_t[..., rows_t] * U_t[..., cols_t] * sc32
        X = torch.einsum("rbc,rbp->rcp", w_t, Phi).reshape(-1, P)
        E = X.T @ X - H32
        return (E * E).sum()

    U = torch.tensor(U0, dtype=torch.float32, device=DEV, requires_grad=True)
    w = torch.tensor(w0, dtype=torch.float32, device=DEV, requires_grad=True)
    best_e2 = exact_e2(U, w)
    best_U = U0.copy()
    best_w = w0.copy()
    print(f"  [{tag}] start: e2={1e3*best_e2:.3f} mHa ({time.time()-t0:.1f}s)", flush=True)

    def save_ckpt():
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(out_path, U=best_U, w=best_w, error_2=best_e2, R=R, B=B, C=C)

    # Phase 1: Adam on error_2 (O(1) gradient magnitude!)
    if adam_steps > 0:
        opt = torch.optim.Adam([{"params": [U], "lr": 1.5e-2}, {"params": [w], "lr": 8e-3}])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=adam_steps, eta_min=1e-3)
        for step in range(1, adam_steps + 1):
            opt.zero_grad()
            Un = U / U.norm(dim=-1, keepdim=True)
            e2sq = loss32_e2sq(Un, w)
            L = torch.sqrt(e2sq + 1e-12)
            if gamma_nuc > 0.0:
                l1 = torch.sqrt(w * w + 1e-8).sum(dim=1)
                # Scale nuclear reg relative to e2 (not e2^2)
                L = L + (gamma_nuc * 50.0) * 0.25 * (l1 * l1).sum()
            L.backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                U.div_(U.norm(dim=-1, keepdim=True))
            if step % 500 == 0 or step == adam_steps:
                e2 = exact_e2(U, w)
                if e2 < best_e2:
                    best_e2 = e2
                    best_U = U.detach().cpu().numpy().astype(np.float64)
                    best_w = w.detach().cpu().numpy().astype(np.float64)
                    save_ckpt()
                lam2_l1 = float(0.25 * np.sum(np.sum(np.abs(best_w), axis=1) ** 2))
                print(
                    f"  [{tag}:adam] step {step:4d}/{adam_steps}: e2={1e3*e2:6.3f} mHa "
                    f"(best {1e3*best_e2:6.3f}) lam2_l1={lam2_l1:6.1f} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

    # Phase 2: Scaled IEEE-FP32 L-BFGS (history=30, unit-norm gauge fixed!)
    if lb32_iters > 0:
        U = torch.tensor(best_U, dtype=torch.float32, device=DEV, requires_grad=True)
        w = torch.tensor(best_w, dtype=torch.float32, device=DEV, requires_grad=True)
        opt_lb = torch.optim.LBFGS(
            [U, w], lr=1.0, max_iter=50, history_size=30,
            line_search_fn="strong_wolfe", tolerance_grad=1e-12, tolerance_change=1e-16,
        )
        SCALE = 1e4

        def closure32():
            opt_lb.zero_grad()
            nrm = U.norm(dim=-1, keepdim=True)
            Un = U / nrm
            L = loss32_e2sq(Un, w)
            gauge = 1e-4 * ((nrm - 1.0) ** 2).sum()
            if gamma_nuc > 0.0:
                l1 = torch.sqrt(w * w + 1e-8).sum(dim=1)
                L = L + gamma_nuc * 0.25 * (l1 * l1).sum()
            tot = SCALE * (L + gauge)
            tot.backward()
            return tot

        n_out = max(1, lb32_iters // 50)
        for k in range(n_out):
            opt_lb.step(closure32)
            if (k + 1) % 5 == 0 or k == n_out - 1:
                e2 = exact_e2(U, w)
                if e2 < best_e2:
                    best_e2 = e2
                    with torch.no_grad():
                        best_U = (U / U.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float64)
                        best_w = w.detach().cpu().numpy().astype(np.float64)
                    save_ckpt()
                lam2_l1 = float(0.25 * np.sum(np.sum(np.abs(best_w), axis=1) ** 2))
                print(
                    f"  [{tag}:lb32] iter {(k+1)*50:4d}/{lb32_iters}: e2={1e3*e2:6.3f} mHa "
                    f"(best {1e3*best_e2:6.3f}) lam2_l1={lam2_l1:6.1f} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

    # Phase 3: Exact FP64 L-BFGS polish!
    if lb64_iters > 0:
        del U, w, H32, sc32
        torch.cuda.empty_cache()
        U64 = torch.tensor(best_U, dtype=torch.float64, device=DEV, requires_grad=True)
        w64 = torch.tensor(best_w, dtype=torch.float64, device=DEV, requires_grad=True)
        opt64 = torch.optim.LBFGS(
            [U64, w64], lr=1.0, max_iter=50, history_size=30,
            line_search_fn="strong_wolfe", tolerance_grad=1e-13, tolerance_change=1e-16,
        )
        SCALE64 = 1e5

        def closure64():
            opt64.zero_grad()
            nrm = U64.norm(dim=-1, keepdim=True)
            Un = U64 / nrm
            Phi = Un[..., rows_t] * Un[..., cols_t] * sc64
            X = torch.einsum("rbc,rbp->rcp", w64, Phi).reshape(-1, P)
            E = X.T @ X - H64
            L = (E * E).sum()
            gauge = 1e-5 * ((nrm - 1.0) ** 2).sum()
            if gamma_nuc > 0.0:
                l1 = torch.sqrt(w64 * w64 + 1e-10).sum(dim=1)
                L = L + gamma_nuc * 0.25 * (l1 * l1).sum()
            tot = SCALE64 * (L + gauge)
            tot.backward()
            return tot

        n_out64 = max(1, lb64_iters // 50)
        for k in range(n_out64):
            opt64.step(closure64)
            e2 = exact_e2(U64, w64)
            if e2 < best_e2:
                best_e2 = e2
                with torch.no_grad():
                    best_U = (U64 / U64.norm(dim=-1, keepdim=True)).cpu().numpy()
                    best_w = w64.detach().cpu().numpy()
                save_ckpt()
            lam2_l1 = float(0.25 * np.sum(np.sum(np.abs(best_w), axis=1) ** 2))
            print(
                f"  [{tag}:lb64] iter {(k+1)*50:4d}/{lb64_iters}: e2={1e3*e2:6.3f} mHa "
                f"(best {1e3*best_e2:6.3f}) lam2_l1={lam2_l1:6.1f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    save_ckpt()
    rec = dict(
        R=R, B=B, C=C, RC=R * C, A=N + R * B, sel=(N + R * B - 1).bit_length(),
        e2_mHa=round(1e3 * best_e2, 3),
        lam2_l1=round(float(0.25 * np.sum(np.sum(np.abs(best_w), axis=1) ** 2)), 2),
        seconds=round(time.time() - t0, 1),
    )
    print(f"  >>> FINISHED {tag}: {json.dumps(rec)}", flush=True)
    del H64, rows_t, cols_t, sc64
    torch.cuda.empty_cache()
    gc.collect()
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", nargs="+", default=["8,127,54", "8,118,54", "7,127,62"])
    ap.add_argument("--adam", type=int, default=2500)
    ap.add_argument("--lb32", type=int, default=2500)
    ap.add_argument("--lb64", type=int, default=300)
    ap.add_argument("--gamma-nuc", type=float, default=1e-7)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--init-ckpt", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=HERE / "adam_runs")
    args = ap.parse_args()

    summary = []
    for sh in args.shapes:
        R, B, C = map(int, sh.split(","))
        out_p = args.out_dir / f"R{R}_B{B}_C{C}_g{args.gamma_nuc:.0e}.npz"
        rec = train_shape(
            R, B, C, adam_steps=args.adam, lb32_iters=args.lb32, lb64_iters=args.lb64,
            gamma_nuc=args.gamma_nuc, seed=args.seed, init_ckpt=args.init_ckpt, out_path=out_p,
        )
        summary.append(rec)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
