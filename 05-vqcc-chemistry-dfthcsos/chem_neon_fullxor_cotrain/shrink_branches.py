#!/usr/bin/env python3
# Copyright 2026 Moonshot Research Lab #3 (Arena FeMoCo #4)
# SPDX-License-Identifier: Apache-2.0
"""Fast Targeted Shrink from Saved Overparam Checkpoints to (9,127,46) [243.2M] & (9,127,48) [246.2M] & (8,127,54) [240.2M]."""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "3"

import argparse
import sys
from pathlib import Path

import numpy as np

STRIKE_DIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_fullxor_cotrain")
sys.path.insert(0, str(STRIKE_DIR))
import cotrain_femoco_sota as cs  # noqa: E402
from fade_shrink_gpu import exact_drop_masks  # noqa: E402
from fade_shrink_turbo import turbo_lbfgs_fit  # noqa: E402


def shrink_to_target(src_npz: Path, Bt: int, Ct: int, out_npz: Path, M: np.ndarray, final_steps: int = 22000) -> float:
    z = np.load(src_npz, allow_pickle=False)
    V, W = z["V"].astype(np.float64), z["W"].astype(np.float64)
    R, Bc, Cc = W.shape
    err = cs.exact_error2(V, W, M)
    print(f"\n=== TARGET ({R},{Bt},{Ct}) FROM {src_npz.name} ({R},{Bc},{Cc}) start={1e3*err:.3f} mHa ===", flush=True)

    # First polish at source slightly if needed, then fade-drop (Bc->Bt, Cc->Ct) smoothly!
    if Bc > Bt or Cc > Ct:
        drop_b, drop_c = exact_drop_masks(V, W, M, Bt, Ct)
        for mu in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
            V, W, err = turbo_lbfgs_fit(
                V, W, M, steps=250, recenter=125, mem=40, report=250, use_tf32=True,
                fade_b_mask=drop_b, fade_c_mask=drop_c, fade_mu=mu,
                tag=f"fade_{R}_{Bt}_{Ct}_mu{mu:g}",
            )
        Vn = np.zeros((R, Bt, cs.N), dtype=np.float64)
        Wn = np.zeros((R, Bt, Ct), dtype=np.float64)
        for r in range(R):
            kb = ~drop_b[r]
            kc = ~drop_c[r]
            Vn[r] = V[r, kb]
            Wn[r] = W[r][np.ix_(kb, kc)]
        err_cut = cs.exact_error2(Vn, Wn, M)
        print(f"  [EXCISE] ({R},{Bt},{Ct}) post-cut exact_err2 = {1e3*err_cut:.3f} mHa (jump={1e3*(err_cut-err):+.3f} mHa)", flush=True)
        V, W = Vn, Wn

    V, W, err = turbo_lbfgs_fit(
        V, W, M, steps=final_steps - 4000, recenter=200, mem=60, report=2000, use_tf32=True,
        tag=f"tf32_{R}_{Bt}_{Ct}", ckpt_path=out_npz,
    )
    V, W, err = turbo_lbfgs_fit(
        V, W, M, steps=4000, recenter=200, mem=60, report=1000, use_tf32=False,
        tag=f"ieee_{R}_{Bt}_{Ct}", ckpt_path=out_npz,
    )
    np.savez(out_npz, V=V, W=W, err2=err)
    print(f"[DONE] Saved {out_npz}: exact_err2 = {1e3*err:.4f} mHa", flush=True)
    return err


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--B", type=int, default=127)
    ap.add_argument("--C", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=22000)
    args = ap.parse_args()
    ctx = cs.load_femoco_ctx()
    shrink_to_target(args.src, args.B, args.C, args.out, ctx["M"], final_steps=args.steps)


if __name__ == "__main__":
    main()
