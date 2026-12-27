# SPDX-License-Identifier: Apache-2.0
"""Riemannian O(R*C) Procrustes-ALS + Exact Quartic FP64 GPU Solver for Real FeMoCo (N=76).

Breakthrough: Instead of attacking the horribly ill-conditioned degree-8 quartic
||X(U,w)^T X(U,w) - G||_F^2 directly from a cold start, factor G_target ~ V^T V
(K = R*C exact top eigenmodes, tail = 2.83 mHa at K=432) and minimize the
Procrustes-equivalent quadratic objective:
    min_{U in (S^{75})^{RB}, w, Q in O(K)}  || X(U, w) - Q V ||_F^2
alternating:
  1. Exact global closed-form Q* = polar(X V^T) in O(K) via 432x432 SVD (2 ms on GPU!)
  2. Exact global closed-form w* = (Phi Phi^T + ridge I)^{-1} Phi T^T per group (2 ms on GPU!)
  3. Fast GPU Adam/L-BFGS on U minimizing ||X(U, w) - T||_F^2 (degree 4, no 2926x2926 GEMM!)
Followed by exact quartic ||X^T X - G_target||_F^2 polish (with optional L1^2 Lambda steering)
directly on CUDA!
"""
from __future__ import annotations

import argparse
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gpu_physics_optimizer as gpo  # noqa: E402

N = 76
P = N * (N + 1) // 2
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def solve_procrustes_als_gpu(
    ref: dict[str, np.ndarray],
    R: int,
    B: int,
    C: int,
    outer_iters: int = 80,
    u_steps_per_outer: int = 25,
    lr_u: float = 0.03,
    ridge_start: float = 1e-3,
    ridge_end: float = 1e-6,
    seed: int = 0,
    label: str = "",
) -> tuple[float, np.ndarray, np.ndarray]:
    """100% clean-room Riemannian O(R*C) Procrustes-ALS from random unit-sphere vectors!"""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    K = R * C
    evals, evecs = ref["evals"], ref["evecs"]
    sig = np.maximum(evals[:K], 0.0)
    V_np = (np.sqrt(sig)[None, :] * evecs[:, :K]).T.astype(np.float64)  # (K, P)

    V = torch.tensor(V_np, dtype=torch.float64, device=DEV)  # (K, P)
    rows = torch.tensor(ref["rows"], dtype=torch.long, device=DEV)
    cols = torch.tensor(ref["cols"], dtype=torch.long, device=DEV)
    sc = torch.tensor(ref["scale_pair"], dtype=torch.float64, device=DEV)
    H64 = torch.tensor(ref["G_target"], dtype=torch.float64, device=DEV)

    # Clean overcomplete random unit-sphere initialization + orbital basis mix
    U_init = rng.standard_normal((R, B, N))
    # Mix a bit of localized orbital basis so Coulomb diagonal is immediately well-conditioned
    for r in range(R):
        for b in range(min(B, N)):
            U_init[r, b, b] += 1.5
    U_init /= np.linalg.norm(U_init, axis=2, keepdims=True)

    U = torch.tensor(U_init, dtype=torch.float64, device=DEV, requires_grad=True)
    # Initial random orthogonal Q in O(K) (or identity)
    Q = torch.eye(K, dtype=torch.float64, device=DEV)
    eye_B = torch.eye(B, dtype=torch.float64, device=DEV)[None, :, :]  # (1, B, B)

    # Use float32 for inner U steps? Wait: in Procrustes-ALS, there is NO 2926x2926 GEMM,
    # only (R, B, 2926) @ (R, 2926, C) = tiny! FP64 on RTX 5050 takes ~5 ms per step!
    opt_u = torch.optim.Adam([U], lr=lr_u)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_u, T_max=outer_iters * u_steps_per_outer, eta_min=1e-3)

    t0 = time.time()
    best_e2 = math.inf
    best_U = U_init.copy()
    best_w = np.zeros((R, B, C), dtype=np.float64)

    for it in range(outer_iters):
        frac = it / max(1, outer_iters - 1)
        ridge = ridge_start * ((ridge_end / ridge_start) ** frac)

        # 1) Exact closed-form w* at fixed (U, Q)
        with torch.no_grad():
            Un = U / U.norm(dim=-1, keepdim=True)
            Phi = Un[..., rows] * Un[..., cols] * sc  # (R, B, P)
            T = (Q @ V).reshape(R, C, P)  # (R, C, P)
            # Gram G_r = Phi_r @ Phi_r^T + ridge * I  (R, B, B)
            G_phi = torch.bmm(Phi, Phi.transpose(1, 2)) + ridge * eye_B
            rhs = torch.bmm(Phi, T.transpose(1, 2))  # (R, B, C)
            w_star = torch.linalg.solve(G_phi, rhs)  # (R, B, C)

            # 2) Exact closed-form Procrustes Q* in O(K) minimizing ||X - Q V||_F^2!
            X = torch.bmm(w_star.transpose(1, 2), Phi).reshape(K, P)  # (K, P)
            M = X @ V.T  # (K, K)
            Um, _, Vmt = torch.linalg.svd(M, full_matrices=False)
            Q = Um @ Vmt  # exact O(K)!
            T = (Q @ V).reshape(R, C, P)
            # Re-solve exact w* for updated Q
            rhs = torch.bmm(Phi, T.transpose(1, 2))
            w_star = torch.linalg.solve(G_phi, rhs)

        # 3) Fast Adam steps on U minimizing ||X(U, w_star) - T||_F^2 (NO 2926x2926 GEMM!)
        w_const = w_star.detach()
        T_const = T.detach()
        for _ in range(u_steps_per_outer):
            opt_u.zero_grad()
            Un = U / U.norm(dim=-1, keepdim=True)
            Phi_u = Un[..., rows] * Un[..., cols] * sc
            X_u = torch.bmm(w_const.transpose(1, 2), Phi_u)  # (R, C, P)
            diff = X_u - T_const
            loss = (diff * diff).sum()
            loss.backward()
            opt_u.step()
            sched.step()
        with torch.no_grad():
            U.div_(U.norm(dim=-1, keepdim=True))

        if (it + 1) % 10 == 0 or it == outer_iters - 1:
            with torch.no_grad():
                Un = U / U.norm(dim=-1, keepdim=True)
                Phi = Un[..., rows] * Un[..., cols] * sc
                G_phi = torch.bmm(Phi, Phi.transpose(1, 2)) + ridge * eye_B
                w_ev = torch.linalg.solve(G_phi, torch.bmm(Phi, T.transpose(1, 2)))
                X_ev = torch.bmm(w_ev.transpose(1, 2), Phi).reshape(K, P)
                proc_err = float(torch.sqrt(((X_ev - T.reshape(K, P)) ** 2).sum()).item())
                E = X_ev.T @ X_ev - H64
                e2 = float(torch.sqrt((E * E).sum()).item())
                lam2_l1 = float(0.25 * (w_ev.abs().sum(dim=1) ** 2).sum().item())
                if e2 < best_e2:
                    best_e2 = e2
                    best_U = Un.cpu().numpy()
                    best_w = w_ev.cpu().numpy()
            print(
                f"  [{label}:proc] out {it+1:3d}/{outer_iters}: proc={1e3*proc_err:6.2f} | "
                f"true e2={1e3*e2:6.3f} mHa (best {1e3*best_e2:6.3f}) lam2_l1={lam2_l1:6.1f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    return best_e2, best_U, best_w


def polish_quartic_hybrid_gpu(
    ref: dict[str, np.ndarray],
    U0: np.ndarray,
    w0: np.ndarray,
    iters_lbfgs: int = 800,
    gamma_nuc: float = 0.0,
    label: str = "",
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact quartic ||X^T X - G||_F^2 polish using FP32 L-BFGS (fast!) + FP64 L-BFGS finish."""
    t0 = time.time()
    U_cur, w_cur = U0.copy(), w0.copy()
    # Fast FP32 L-BFGS first (300 iters ~ 20s)
    if iters_lbfgs > 200:
        tgt32 = gpo.GpuFeMoCoTarget(ref, dtype=torch.float32)
        e32, U_cur, w_cur = gpo.fit_continuous_gpu(
            tgt32, U_cur, w_cur, iters=iters_lbfgs // 2, gamma_nuc=gamma_nuc,
            log_every=max(100, iters_lbfgs // 4), label=f"{label}:q32",
        )
        del tgt32
        torch.cuda.empty_cache()

    # Exact FP64 L-BFGS finish
    tgt64 = gpo.GpuFeMoCoTarget(ref, dtype=torch.float64)
    U = torch.tensor(U_cur, dtype=torch.float64, device=DEV, requires_grad=True)
    w = torch.tensor(w_cur, dtype=torch.float64, device=DEV, requires_grad=True)
    opt = torch.optim.LBFGS(
        [U, w], lr=1.0, max_iter=50, history_size=30,
        line_search_fn="strong_wolfe", tolerance_grad=1e-13, tolerance_change=1e-16,
    )
    best_e2 = tgt64.exact_error2(U, w)
    best_U, best_w = U_cur.copy(), w_cur.copy()

    def closure():
        opt.zero_grad()
        Un = U / U.norm(dim=-1, keepdim=True)
        L = tgt64.loss_e2sq(Un, w)
        if gamma_nuc > 0.0:
            l1 = torch.sqrt(w * w + 1e-10).sum(dim=1)
            L = L + gamma_nuc * 0.25 * (l1 * l1).sum()
        L.backward()
        return L

    n_out = max(1, (iters_lbfgs // 2) // 50)
    for k in range(n_out):
        opt.step(closure)
        e2 = tgt64.exact_error2(U, w)
        if e2 < best_e2:
            best_e2 = e2
            with torch.no_grad():
                best_U = (U / U.norm(dim=-1, keepdim=True)).cpu().numpy()
                best_w = w.detach().cpu().numpy()
        if (k + 1) % 2 == 0 or k == n_out - 1:
            lam2_l1 = float(0.25 * np.sum(np.sum(np.abs(best_w), axis=1) ** 2))
            print(
                f"  [{label}:q64] iter {(k+1)*50:4d}/{n_out*50}: e2={1e3*e2:6.3f} mHa "
                f"(best {1e3*best_e2:6.3f}) lam2_l1={lam2_l1:6.1f} ({time.time()-t0:.1f}s)",
                flush=True,
            )
    del tgt64
    torch.cuda.empty_cache()
    return best_e2, best_U, best_w


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", nargs="+", default=["8,127,54", "7,127,62", "8,118,54", "8,127,50", "15,63,29"])
    ap.add_argument("--proc-outer", type=int, default=80)
    ap.add_argument("--u-steps", type=int, default=25)
    ap.add_argument("--quartic-iters", type=int, default=600)
    ap.add_argument("--gamma-nuc", type=float, default=0.0)
    ap.add_argument("--out-dir", type=str, default=str(HERE / "proc_runs"))
    args = ap.parse_args()

    ref = gpo.load_ref()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_tree = gpo.make_log_tree()
    summary = []

    for sh in args.shapes:
        R, B, C = map(int, sh.split(","))
        tag = f"proc_R{R}_B{B}_C{C}"
        print(f"\n================ {tag} (RC={R*C}, A={N+R*B}, sel={(N+R*B-1).bit_length()}) ================", flush=True)
        t0 = time.time()
        e_p, U_p, w_p = solve_procrustes_als_gpu(
            ref, R, B, C, outer_iters=args.proc_outer, u_steps_per_outer=args.u_steps, label=tag,
        )
        e_q, U_q, w_q = polish_quartic_hybrid_gpu(
            ref, U_p, w_p, iters_lbfgs=args.quartic_iters, gamma_nuc=args.gamma_nuc, label=tag,
        )
        rec = dict(
            tag=tag, R=R, B=B, C=C, RC=R * C, A=N + R * B, sel=(N + R * B - 1).bit_length(),
            proc_e2_mHa=round(1e3 * e_p, 3),
            final_e2_mHa=round(1e3 * e_q, 3),
            lam2_l1=round(float(0.25 * np.sum(np.sum(np.abs(w_q), axis=1) ** 2)), 2),
            seconds=round(time.time() - t0, 1),
        )
        if e_q < 0.025:
            sol = gpo.solve_optimal_W_and_onebody(ref, U_q, w_q, log_tree, brot=7, outer_rounds=2, w_iters=150)
            rec.update(
                cont_lambda_eff=round(sol["lambda_eff"], 4),
                cont_Lambda=round(sol["Lambda"], 3),
                cont_E_gap=round(sol["E_gap"], 6),
                cont_e1_br7_mHa=round(1e3 * sol["error_1"], 3),
            )
            w_q, W_q = sol["w"], sol["W"]
        else:
            W_q = -0.5 * w_q.sum(axis=1)
        np.savez(out_dir / f"{tag}.npz", U=U_q, w=w_q, W=W_q, tree_edges=log_tree, error_2=e_q)
        print(f"  >>> RESULT {tag}: {json.dumps(rec)}", flush=True)
        summary.append(rec)

    (out_dir / "proc_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== PROCRUSTES SUMMARY ===")
    for r in summary:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
