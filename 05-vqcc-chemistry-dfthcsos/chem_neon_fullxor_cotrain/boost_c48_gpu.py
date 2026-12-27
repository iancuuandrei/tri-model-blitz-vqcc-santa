#!/usr/bin/env python3
# Copyright 2026 Moonshot Research Lab #3 (Arena FeMoCo #4)
# SPDX-License-Identifier: Apache-2.0
"""Residual-Boost C: 45 -> 48 (ZERO extra qubits: Q_total=405, X_o=508<=512!) from converged 14.28 mHa (9,127,45).

Adds +add_c new positive-cone squares per group initialized directly from the top positive
eigenmodes of the exact residual E = M - X^T X, then polishes with zero-sync turbo L-BFGS!
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "3"

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

STRIKE_DIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_fullxor_cotrain")
sys.path.insert(0, str(STRIKE_DIR))
import cotrain_femoco_sota as cs  # noqa: E402
from fade_shrink_turbo import turbo_lbfgs_fit  # noqa: E402

N = cs.N
NP = cs.NP
TRIL_R = cs.TRIL_R
TRIL_C = cs.TRIL_C
PACKW = cs.PACKW


def residual_boost_addc(V: np.ndarray, W: np.ndarray, M: np.ndarray, add_c: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    R, B, C = W.shape
    Vn = V / np.maximum(np.linalg.norm(V, axis=2, keepdims=True), 1e-12)
    P = Vn[:, :, TRIL_R] * Vn[:, :, TRIL_C] * PACKW[None, None, :]  # (R, B, NP)
    X = np.matmul(W.transpose(0, 2, 1), P).reshape(R * C, NP)
    E = M - X.T @ X
    e0 = float(np.linalg.norm(E))

    # Top positive eigenmodes of the exact residual E = M - X^T X
    evals, evecs = np.linalg.eigh(0.5 * (E + E.T))
    ord_e = np.argsort(-evals)
    K_new = R * add_c
    pos_idx = [int(i) for i in ord_e if evals[i] > 1e-10][:K_new]
    print(
        f"[BOOST] start err2={1e3*e0:.4f} mHa | top-{len(pos_idx)} pos residual evals: "
        f"max={1e3*evals[pos_idx[0]]:.4f} mHa, min={1e3*evals[pos_idx[-1]]:.4f} mHa, "
        f"sum_sq={1e6*float(np.sum(evals[pos_idx]**2)):.1f} mHa^2",
        flush=True,
    )

    # Match each residual eigenmode to the group whose positive cone {P[r]} best aligns with it
    gens = []
    for i in pos_idx:
        g = math.sqrt(float(evals[i])) * evecs[:, i]
        # Flip sign so sum of positive projections is maximized
        if float(np.sum(np.maximum(P @ g, 0.0))) < float(np.sum(np.maximum(P @ (-g), 0.0))):
            g = -g
        gens.append(g)
    while len(gens) < K_new:
        g = rng.standard_normal(NP) * 1e-4
        gens.append(g)
    G_arr = np.asarray(gens, dtype=np.float64)  # (K_new, NP)

    # Score (K_new, R) by positive projection norm onto group r's basis P[r]
    scores = np.zeros((K_new, R), dtype=np.float64)
    for r in range(R):
        proj = np.maximum(P[r] @ G_arr.T, 0.0)  # (B, K_new)
        scores[:, r] = np.linalg.norm(proj, axis=0)

    groups: list[list[int]] = [[] for _ in range(R)]
    for ki in range(K_new):
        for r in np.argsort(-scores[ki]):
            if len(groups[r]) < add_c:
                groups[r].append(ki)
                break

    W_new = np.zeros((R, B, C + add_c), dtype=np.float64)
    W_new[:, :, :C] = W
    for r in range(R):
        Pr = P[r]  # (B, NP)
        for j_c, ki in enumerate(groups[r]):
            gk = G_arr[ki]
            # Solve damped positive projection + optimal 1D step along E!
            w_col = np.maximum(Pr @ gk, 0.0) + 1e-4 * np.abs(rng.standard_normal(B))
            xr = w_col @ Pr  # (NP,)
            x2 = float(np.dot(xr, xr))
            xEx = float(xr @ (E @ xr))
            if xEx > 0.0 and x2 > 1e-18:
                alpha = math.sqrt(min(xEx / (x2 * x2), 1.0))
                w_col *= alpha
            else:
                w_col *= 1e-3 / max(math.sqrt(x2), 1e-6)
            W_new[r, :, C + j_c] = w_col

    e_after = cs.exact_error2(Vn, W_new, M)
    print(f"[BOOST] ({R},{B},{C}) -> ({R},{B},{C+add_c}): step-0 err2 = {1e3*e_after:.4f} mHa ({time.time()-t0:.1f}s)", flush=True)
    return Vn, W_new


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--resume", type=Path, default=STRIKE_DIR / "polish_9_127_45_pos.npz")
    ap.add_argument("--add-c", type=int, default=3)
    ap.add_argument("--steps", type=int, default=18000)
    ap.add_argument("--out", type=Path, default=STRIKE_DIR / "boost_9_127_48_pos.npz")
    args = ap.parse_args()

    ctx = cs.load_femoco_ctx()
    M = ctx["M"]
    z = np.load(args.resume, allow_pickle=False)
    V0, W0 = z["V"].astype(np.float64), z["W"].astype(np.float64)
    V, W = residual_boost_addc(V0, W0, M, add_c=args.add_c)
    R, B, C = W.shape

    tf_steps = max(2000, args.steps - 4000)
    V, W, err = turbo_lbfgs_fit(
        V, W, M, steps=tf_steps, recenter=200, mem=60, report=2000, use_tf32=True,
        signed=False, tag=f"boost_tf32_{R}_{B}_{C}", ckpt_path=args.out,
    )
    V, W, err = turbo_lbfgs_fit(
        V, W, M, steps=4000, recenter=200, mem=60, report=1000, use_tf32=False,
        signed=False, tag=f"boost_ieee_{R}_{B}_{C}", ckpt_path=args.out,
    )
    np.savez(args.out, V=V, W=W, err2=err)
    print(f"\n[DONE] Saved {args.out}: exact_err2 = {1e3*err:.4f} mHa", flush=True)


if __name__ == "__main__":
    main()
