#!/usr/bin/env python3
# Copyright 2026 Moonshot Research Lab #3 (Arena FeMoCo #4)
# SPDX-License-Identifier: Apache-2.0
"""Deep IEEE-FP32 mem=80 + Priced-Mixed-Sign Tunneling Polish on fade_9_127_45.npz."""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "3"

import argparse
import math
import sys
from pathlib import Path

import numpy as np

STRIKE_DIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_fullxor_cotrain")
sys.path.insert(0, str(STRIKE_DIR))
import cotrain_femoco_sota as cs  # noqa: E402
from fade_shrink_turbo import turbo_lbfgs_fit  # noqa: E402


def dlambda_mixed(W: np.ndarray, coff: float = 1.465) -> float:
    a = np.abs(W).sum(axis=1)
    s = np.abs(W.sum(axis=1))
    return float(0.25 * np.sum((a + (coff - 1.0) * s) ** 2 - (coff * s) ** 2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", type=Path, default=STRIKE_DIR / "fade_9_127_45.npz")
    ap.add_argument("--race-steps", type=int, default=4000)
    ap.add_argument("--deep-steps", type=int, default=26000)
    ap.add_argument("--mem", type=int, default=80)
    args = ap.parse_args()

    ctx = cs.load_femoco_ctx()
    M = ctx["M"]
    z = np.load(args.resume, allow_pickle=False)
    V0, W0 = z["V"].astype(np.float64), z["W"].astype(np.float64)
    e0 = cs.exact_error2(V0, W0, M)
    zero_frac = float(np.mean(np.abs(W0) < 1e-5))
    tiny_frac = float(np.mean(np.abs(W0) < 1e-3))
    print(f"[START] {args.resume} shape={W0.shape} err2={1e3*e0:.4f} mHa | W<1e-5: {100*zero_frac:.1f}% | W<1e-3: {100*tiny_frac:.1f}%", flush=True)

    # Branch A: Pure positive W=q^2 with deep L-BFGS memory (mem=80, recenter=200, TF32+auto-IEEE)
    print("\n=== BRANCH A: Pure Positive W=q^2 (mem=80, TF32+auto-IEEE) ===", flush=True)
    Va, Wa, ea = turbo_lbfgs_fit(
        V0, W0, M, steps=args.race_steps, recenter=200, mem=args.mem, use_tf32=True,
        signed=False, tag="pos_m80", report=1000,
        ckpt_path=STRIKE_DIR / "polish_9_127_45_pos.npz",
    )

    # Branch B: Priced Mixed-Sign Tunneling (kappa=6.6e-6 -> eliminates q=0 saddle traps!)
    print("\n=== BRANCH B: Priced Mixed-Sign (kappa=6.6e-6, mem=80, TF32+auto-IEEE) ===", flush=True)
    Vb, Wb, eb = turbo_lbfgs_fit(
        V0, W0, M, steps=args.race_steps, recenter=200, mem=args.mem, use_tf32=True,
        signed=True, kappa=6.6e-6, tag="sgn_k66", report=1000, verify_grad=True,
        ckpt_path=STRIKE_DIR / "polish_9_127_45_sgn.npz",
    )
    dl_b = dlambda_mixed(Wb)
    n_mixed = int(np.sum((Wb.min(axis=1) < -1e-6) & (Wb.max(axis=1) > 1e-6)))
    print(f"[RACE RESULT] Branch A (pos): {1e3*ea:.4f} mHa (dLam=0.000) | Branch B (sgn): {1e3*eb:.4f} mHa (dLam={dl_b:.4f} Ha, mixed_sq={n_mixed})", flush=True)

    # Continue the winning branch deep!
    if eb < ea - 0.00015 and dl_b < 0.5:
        print(f"\n=== DEEP POLISH ON WINNER: Branch B (signed, kappa=6.6e-6) for {args.deep_steps} steps ===", flush=True)
        Vb, Wb, eb = turbo_lbfgs_fit(
            Vb, Wb, M, steps=args.deep_steps, recenter=200, mem=args.mem, use_tf32=True,
            signed=True, kappa=6.6e-6, tag="deep_sgn", report=2000,
            ckpt_path=STRIKE_DIR / "polish_9_127_45_sgn.npz",
        )
        print(f"[DEEP SGN DONE] err2={1e3*eb:.4f} mHa | dLam={dlambda_mixed(Wb):.4f} Ha", flush=True)
        # Also test gentle kappa-annealed projection back to pure positive cone!
        print("\n=== ANNEALING SIGNED BACK TO PURE POSITIVE CONE (for 0.000 dLam comparison) ===", flush=True)
        Vp, Wp = Vb.copy(), Wb.copy()
        for kp in (1e-4, 1e-3, 1e-2):
            Vp, Wp, ep = turbo_lbfgs_fit(
                Vp, Wp, M, steps=1000, recenter=200, mem=args.mem, use_tf32=True,
                signed=True, kappa=kp, tag=f"ann_k{kp:g}", report=1000,
            )
            print(f"  after kappa={kp:g}: err2={1e3*ep:.4f} mHa, dLam={dlambda_mixed(Wp):.5f} Ha", flush=True)
        # Align each square's majority sign to + before projecting to pure positive cone!
        sgn_sq = np.where(Wp.sum(axis=1, keepdims=True) < 0.0, -1.0, 1.0)
        Wp_pos = np.maximum(Wp * sgn_sq, 0.0)
        Vp, Wp, ep = turbo_lbfgs_fit(
            Vp, Wp_pos, M, steps=6000, recenter=200, mem=args.mem, use_tf32=False,
            signed=False, tag="ann_pos_fin", report=1000,
            ckpt_path=STRIKE_DIR / "polish_9_127_45_annpos.npz",
        )
        print(f"[ANNEALED POS DONE] err2={1e3*ep:.4f} mHa (dLam=0.000)", flush=True)
    else:
        print(f"\n=== DEEP POLISH ON WINNER: Branch A (pure positive) for {args.deep_steps} steps ===", flush=True)
        Va, Wa, ea = turbo_lbfgs_fit(
            Va, Wa, M, steps=args.deep_steps - 4000, recenter=200, mem=args.mem, use_tf32=True,
            signed=False, tag="deep_pos_tf32", report=2000,
            ckpt_path=STRIKE_DIR / "polish_9_127_45_pos.npz",
        )
        Va, Wa, ea = turbo_lbfgs_fit(
            Va, Wa, M, steps=4000, recenter=200, mem=args.mem, use_tf32=False,
            signed=False, tag="deep_pos_ieee", report=1000,
            ckpt_path=STRIKE_DIR / "polish_9_127_45_pos.npz",
        )
        print(f"[DEEP POS DONE] err2={1e3*ea:.4f} mHa", flush=True)


if __name__ == "__main__":
    main()
