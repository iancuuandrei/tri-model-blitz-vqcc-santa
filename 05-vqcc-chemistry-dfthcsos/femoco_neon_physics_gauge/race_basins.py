# SPDX-License-Identifier: Apache-2.0
"""Fast 3-Way Quantum-Physics Basin Race on RTX 5050 for (8, 127, 54).

Tests why cancelling-weight ridge init got stuck at lam2_l1=489 / 49 mHa, comparing:
  1. 'small_w_fresh': random unit-sphere U + tiny w ~ N(0, 0.01) (zero initial cancellation!)
  2. 'coulomb_split': orbital-localized U (Coulomb basis e_0..e_75 + FeMoCo mode evecs) + tiny w
  3. 'loc_sample_u': localized U sampled from official Apache-2.0 sample + tiny w (no ridge blowup!)
Runs pure IEEE-FP32 Adam (80 steps/sec -> 6000 steps in 75s!) with exact FP64 eval!
"""
from __future__ import annotations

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
PROJECT = HERE.parents[1]
REF_CACHE = HERE / "ref_femoco.npz"
SAMPLE_NPZ = PROJECT / "data/official/sample_submission/dfthcsos/submission.npz"
N = 76
P = N * (N + 1) // 2
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_race_one(name: str, U0: np.ndarray, w0: np.ndarray, H32, H64, rows_t, cols_t, sc32, sc64,
                 steps: int = 6000, lr: float = 1e-2, gamma_l1: float = 0.0) -> tuple[float, np.ndarray, np.ndarray]:
    t0 = time.time()
    U = torch.tensor(U0, dtype=torch.float32, device=DEV, requires_grad=True)
    w = torch.tensor(w0, dtype=torch.float32, device=DEV, requires_grad=True)
    opt = torch.optim.Adam([{"params": [U], "lr": lr}, {"params": [w], "lr": lr}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.02)

    @torch.no_grad()
    def exact_e2():
        U64 = U.detach().to(torch.float64)
        U64 = U64 / U64.norm(dim=-1, keepdim=True)
        Phi = U64[..., rows_t] * U64[..., cols_t] * sc64
        X = torch.einsum("rbc,rbp->rcp", w.detach().to(torch.float64), Phi).reshape(-1, P)
        E = X.T @ X - H64
        return float(torch.sqrt((E * E).sum()).item())

    best_e2 = math.inf
    best_U, best_w = U0.copy(), w0.copy()
    for step in range(1, steps + 1):
        opt.zero_grad()
        Un = U / U.norm(dim=-1, keepdim=True)
        Phi = Un[..., rows_t] * Un[..., cols_t] * sc32
        X = torch.einsum("rbc,rbp->rcp", w, Phi).reshape(-1, P)
        E = X.T @ X - H32
        # Minimize e2^2 directly (smooth!) or e2
        L = (E * E).sum()
        if gamma_l1 > 0.0:
            l1 = torch.sqrt(w * w + 1e-8).sum(dim=1)
            L = L + gamma_l1 * 0.25 * (l1 * l1).sum()
        L.backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            U.div_(U.norm(dim=-1, keepdim=True))
        if step % 1000 == 0 or step == steps:
            e2 = exact_e2()
            if e2 < best_e2:
                best_e2 = e2
                best_U = U.detach().cpu().numpy().astype(np.float64)
                best_w = w.detach().cpu().numpy().astype(np.float64)
            lam2_l1 = float(0.25 * np.sum(np.sum(np.abs(best_w), axis=1) ** 2))
            print(f"  [{name:15s}] step {step:4d}/{steps}: e2={1e3*e2:7.3f} mHa | lam2_l1={lam2_l1:6.1f} ({time.time()-t0:.1f}s)", flush=True)
    return best_e2, best_U, best_w


def main() -> None:
    R, B, C = 8, 127, 54
    with np.load(REF_CACHE) as d:
        rows_t = torch.tensor(d["rows"].astype(np.int64), dtype=torch.long, device=DEV)
        cols_t = torch.tensor(d["cols"].astype(np.int64), dtype=torch.long, device=DEV)
        sc64 = torch.tensor(d["scale_pair"].astype(np.float64), dtype=torch.float64, device=DEV)
        sc32 = sc64.to(torch.float32)
        H64 = torch.tensor(d["G_target"].astype(np.float64), dtype=torch.float64, device=DEV)
        H32 = H64.to(torch.float32)
    gc.collect()

    rng = np.random.default_rng(123)
    out_dir = HERE / "race_runs"
    out_dir.mkdir(exist_ok=True)

    # 1) Fresh random unit sphere + tiny w ~ N(0, 0.02)
    U1 = rng.standard_normal((R, B, N))
    U1 /= np.linalg.norm(U1, axis=2, keepdims=True)
    w1 = rng.standard_normal((R, B, C)) * 0.02
    e1, Ub1, wb1 = run_race_one("small_w_fresh", U1, w1, H32, H64, rows_t, cols_t, sc32, sc64, steps=6000, lr=1.5e-2)
    np.savez(out_dir / "small_w_fresh.npz", U=Ub1, w=wb1, error_2=e1)

    # 2) Coulomb-anchored localized U + tiny w + mild L1^2 steering!
    U2 = rng.standard_normal((R, B, N)) * 0.35
    for r in range(R):
        for b in range(N):
            U2[r, b, b] += 1.0
    U2 /= np.linalg.norm(U2, axis=2, keepdims=True)
    w2 = rng.standard_normal((R, B, C)) * 0.02
    e2, Ub2, wb2 = run_race_one("coulomb_tinyw", U2, w2, H32, H64, rows_t, cols_t, sc32, sc64, steps=6000, lr=1.5e-2, gamma_l1=5e-7)
    np.savez(out_dir / "coulomb_tinyw.npz", U=Ub2, w=wb2, error_2=e2)

    # 3) Localized U sampled from Google's official sample + tiny w
    with np.load(SAMPLE_NPZ) as s:
        Us = s["U"].astype(np.float64)
        Us /= np.linalg.norm(Us, axis=2, keepdims=True)
        ws = s["W"].astype(np.float64)
        imp = np.linalg.norm(ws, axis=2).ravel()
        Us_flat = Us.reshape(-1, N)
    top_idx = np.argsort(-imp)[: R * B]
    rng.shuffle(top_idx)
    U3 = Us_flat[top_idx].reshape(R, B, N)
    w3 = rng.standard_normal((R, B, C)) * 0.02
    e3, Ub3, wb3 = run_race_one("loc_sample_u", U3, w3, H32, H64, rows_t, cols_t, sc32, sc64, steps=6000, lr=1.5e-2, gamma_l1=5e-7)
    np.savez(out_dir / "loc_sample_u.npz", U=Ub3, w=wb3, error_2=e3)

    print("\nRACE COMPLETE:", dict(fresh=round(1e3*e1, 3), coulomb=round(1e3*e2, 3), loc=round(1e3*e3, 3)), flush=True)


if __name__ == "__main__":
    main()
