# SPDX-License-Identifier: Apache-2.0
"""GPU-Accelerated Exact FP64 SciPy L-BFGS-B (More-Thuente Strong-Wolfe) for DF-THC!

Combines:
  - SciPy's rock-solid Fortran L-BFGS-B (More-Thuente strong-Wolfe line search, maxcor=60, SCALE=1e6)
  - Our analytic-gradient FP64 GPU evaluator FastDFTHC64 (never forms 2926x2926 E, K_H=787 tail 0.07 mHa!)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "3"
os.environ["OPENBLAS_NUM_THREADS"] = "3"
os.environ["MKL_NUM_THREADS"] = "3"

import numpy as np
from scipy.optimize import minimize
import torch

torch.set_num_threads(3)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fast_fp64_lbfgs as ff64  # noqa: E402

N = 76
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_gpu_lbfgsb(
    ckpt_in: Path,
    ckpt_out: Path,
    maxiter: int = 4000,
    maxcor: int = 60,
    scale: float = 1e6,
    alpha_l1: float = 0.0,
    exact_H: bool = False,
    e2_stop: float = 0.0105,
) -> dict:
    t0 = time.time()
    ck = np.load(ckpt_in)
    U0 = ck["U"].astype(np.float64)
    w0 = ck["w"].astype(np.float64)
    U0 /= np.linalg.norm(U0, axis=-1, keepdims=True)
    R, B, C = w0.shape
    nU = R * B * N
    tag = f"lbfgsb64_R{R}_B{B}_C{C}"

    prob = ff64.FastDFTHC64(R, B, C, alpha_l1=alpha_l1, use_exact_H=exact_H)
    x0 = np.concatenate([U0.ravel(), w0.ravel()])

    state = {"nfev": 0, "nit": 0, "best_e2": 1e9, "best_l1": 0.0, "best_x": x0.copy()}

    def save():
        ckpt_out.parent.mkdir(parents=True, exist_ok=True)
        bx = state["best_x"]
        Ub = bx[:nU].reshape(R, B, N).copy()
        Ub /= np.linalg.norm(Ub, axis=-1, keepdims=True)
        wb = bx[nU:].reshape(R, B, C).copy()
        np.savez(ckpt_out, U=Ub, w=wb, error_2=state["best_e2"], lam2_l1=state["best_l1"], R=R, B=B, C=C)

    # Initial exact check
    e2_0, l1_0 = prob.exact_full_e2(
        torch.tensor(U0, dtype=torch.float64, device=DEV),
        torch.tensor(w0, dtype=torch.float64, device=DEV),
    )
    state["best_e2"], state["best_l1"] = e2_0, l1_0
    print(f"=== {tag} START: exact e2={1e3*e2_0:.3f} mHa | lam2_l1={l1_0:.2f} | maxcor={maxcor} ===", flush=True)

    def fun(x: np.ndarray) -> tuple[float, np.ndarray]:
        state["nfev"] += 1
        xt = torch.from_numpy(np.ascontiguousarray(x)).to(DEV)
        Ut = xt[:nU].reshape(R, B, N)
        wt = xt[nU:].reshape(R, B, C)
        f, gU, gw, e2, l1 = prob.val_and_grad(Ut, wt)
        g = torch.cat([gU.reshape(-1), gw.reshape(-1)]).cpu().numpy()
        return scale * f, scale * g

    class EarlyStop(Exception):
        pass

    def cb(xk: np.ndarray) -> None:
        state["nit"] += 1
        nit = state["nit"]
        if nit in (25, 50) or nit % 100 == 0:
            xt = torch.from_numpy(np.ascontiguousarray(xk)).to(DEV)
            ex_e2, ex_l1 = prob.exact_full_e2(xt[:nU].reshape(R, B, N), xt[nU:].reshape(R, B, C))
            if ex_e2 < state["best_e2"]:
                state["best_e2"], state["best_l1"] = ex_e2, ex_l1
                state["best_x"] = xk.copy()
                save()
            print(
                f"  [{tag}] iter {nit:4d}/{maxiter} (nfev={state['nfev']:5d}): "
                f"e2={1e3*ex_e2:6.3f} mHa (best {1e3*state['best_e2']:6.3f}) | "
                f"lam2_l1={ex_l1:6.1f} ({time.time()-t0:.1f}s)",
                flush=True,
            )
            if ex_e2 <= e2_stop:
                raise EarlyStop()

    try:
        res = minimize(
            fun, x0, jac=True, method="L-BFGS-B", callback=cb,
            options=dict(maxiter=maxiter, maxcor=maxcor, ftol=1e-14, gtol=1e-8, maxls=30),
        )
        xt = torch.from_numpy(np.ascontiguousarray(res.x)).to(DEV)
        ex_e2, ex_l1 = prob.exact_full_e2(xt[:nU].reshape(R, B, N), xt[nU:].reshape(R, B, C))
        if ex_e2 < state["best_e2"]:
            state["best_e2"], state["best_l1"] = ex_e2, ex_l1
            state["best_x"] = res.x.copy()
        print(f"  [{tag}] L-BFGS-B status: {res.message}", flush=True)
    except EarlyStop:
        print(f"  >>> EARLY STOP at e2={1e3*state['best_e2']:.3f} mHa <= {1e3*e2_stop:.1f} mHa!", flush=True)

    save()
    rec = dict(
        R=R, B=B, C=C, e2_mHa=round(1e3 * state["best_e2"], 3),
        lam2_l1=round(state["best_l1"], 2), nit=state["nit"],
        nfev=state["nfev"], seconds=round(time.time() - t0, 1),
    )
    print(f">>> DONE {tag}: {json.dumps(rec)}", flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt_in", type=Path)
    ap.add_argument("ckpt_out", type=Path)
    ap.add_argument("--maxiter", type=int, default=4000)
    ap.add_argument("--maxcor", type=int, default=60)
    ap.add_argument("--alpha-l1", type=float, default=0.0)
    ap.add_argument("--exact-H", action="store_true")
    ap.add_argument("--e2-stop", type=float, default=0.0110)
    args = ap.parse_args()
    run_gpu_lbfgsb(
        args.ckpt_in, args.ckpt_out, maxiter=args.maxiter, maxcor=args.maxcor,
        alpha_l1=args.alpha_l1, exact_H=args.exact_H, e2_stop=args.e2_stop,
    )


if __name__ == "__main__":
    main()
