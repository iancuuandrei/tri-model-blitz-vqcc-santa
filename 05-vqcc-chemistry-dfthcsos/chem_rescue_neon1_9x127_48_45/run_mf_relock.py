# SPDX-License-Identifier: Apache-2.0
"""Bug-Fixed Ultra-Fast Matrix-Free Global Re-Locker (strictly CPU-only, <= 420 MB RSS).
Uses exact A,B,C Gram identity (~90ms/eval for ALL 9 groups), exact schur_fast stiffness,
controlled beta (no W blowup), tilt_frac=1.0, optional C++20 exact 1/2/3-opt polish,
1-body solve_one, and coupled (W, o) refinement with AIM=3.914904.
"""
import os
import sys
import gc
import math
import time
import argparse
import ctypes as ct
from pathlib import Path

assert os.environ.get("CUDA_VISIBLE_DEVICES") == "-1", "CPU-only"

import numpy as np
from scipy.linalg import blas

UPSTREAM = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_146_rtx5050_r9_r8_lowA_sub243m")
VERIFIER = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
OUT_DIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_rescue_neon1_9x127_48_45")
sys.path.insert(0, str(VERIFIER))
sys.path.insert(0, str(UPSTREAM))

from working_set import peak_rss
from phase3_global_lns import GlobalMatrixFreeLNS, exact_schur_all, decode_proj, chart_bwd, build_E_dsyrk, STEP, N, K, D
from cpu_relock import finalize_and_export


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--stages", type=int, default=75)
    ap.add_argument("--steps", type=int, default=65)
    ap.add_argument("--beta", type=float, default=4.0e-7)
    ap.add_argument("--tilt-frac", type=float, default=1.0)
    ap.add_argument("--warmup", type=int, default=60)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    M = np.load(UPSTREAM / "M.npy", mmap_mode="r")
    with np.load(args.ckpt, allow_pickle=False) as z:
        th = z["theta"].astype(np.float64).copy()
        w = z["w"].astype(np.float64).copy()
        act = z["active"].astype(bool).copy()
        edges = z["edges"].copy()

    nu = th.size
    n_locked0 = nu - int(act.sum())
    print(f"=== MATRIX-FREE RE-LOCK {args.tag} from {Path(args.ckpt).name}: locked={n_locked0}/{nu}, free={int(act.sum())}, beta={args.beta:.1e} ===", flush=True)

    eng = GlobalMatrixFreeLNS(M, edges, th, w, beta=args.beta, tilt_frac=args.tilt_frac)
    eng.active[:] = act
    r0, t0_e, c0, l0 = eng.eval_metrics(with_chem=True)
    print(f"  Start: raw={r0:.6f}, corr={c0:.6f}, tilt={t0_e:.6f}, leff={l0:.5f}, RSS={peak_rss()/1e6:.1f} MB", flush=True)

    if args.warmup > 0:
        eng.guide[:] = 0.0
        eng.solve(args.warmup)
        rw, tw, cw, lw = eng.eval_metrics(with_chem=True)
        print(f"  Warmup ({args.warmup} steps, {eng.evals} evals, {time.perf_counter()-t0:.1f}s): raw={rw:.6f}, corr={cw:.6f}, tilt={tw:.6f}, leff={lw:.5f}, RSS={peak_rss()/1e6:.1f} MB", flush=True)

    counts = np.rint(np.geomspace(max(n_locked0 + 1, 15), nu, args.stages)).astype(int)
    for i in range(1, len(counts)):
        counts[i] = max(counts[i - 1] + 1, counts[i])
    counts[-1] = nu

    h_cached = None
    prev_amp2 = None
    for st in range(1, args.stages + 1):
        if h_cached is None or st % 5 == 1:
            h_cached = exact_schur_all(eng.th, eng.w, eng.edges)
            u_c, _ = decode_proj(eng.th, eng.edges_i32)
            _, amp = chart_bwd(eng.th, eng.edges_i32, np.zeros_like(u_c))
            prev_amp2 = amp * amp
        u_c, _ = decode_proj(eng.th, eng.edges_i32)
        _, amp = chart_bwd(eng.th, eng.edges_i32, np.zeros_like(u_c))
        h = h_cached * np.clip((amp * amp + 1e-15) / (prev_amp2 + 1e-15), 0.05, 20.0)
        v = eng.th / STEP
        qv = np.rint(v)
        priority = np.where(eng.active, h * np.maximum(0.005, 1.025 - 2.0 * np.abs(v - qv)) ** 0.67, -1.0)
        target = int(counts[st - 1])
        already = nu - int(eng.active.sum())
        more = target - already
        if more > 0:
            ix = np.argpartition(-priority.ravel(), more - 1)[:more]
            eng.active.ravel()[ix] = False
            eng.th.ravel()[ix] = qv.ravel()[ix] * STEP
            cut_val = float(np.min(priority.ravel()[ix]))
        else:
            cut_val = 1e-20
        rate = min(0.078, max(0.00045, 0.004 * (target / nu / 0.02) ** 0.74))
        eng.guide = rate * h * (h / np.maximum(h + cut_val, 1e-20)) ** 3 * eng.active

        budget = args.steps if st < args.stages else max(180, args.steps * 3)
        eng.solve(budget)

        if st % 10 == 0 or st == 1 or st == args.stages:
            full_c = (st % 15 == 0 or st == args.stages)
            rs, ts, cs, ls = eng.eval_metrics(with_chem=full_c)
            extra = f", corr={cs:.6f}, leff={ls:.5f}" if full_c else ""
            print(
                f"  stage {st:3d}/{args.stages} locked={target:5d}/{nu} evals={eng.evals:5d} "
                f"[{time.perf_counter()-t0:6.1f}s]: raw={rs:.6f}, tilt={ts:.6f}{extra}, RSS={peak_rss()/1e6:.1f} MB",
                flush=True,
            )
            np.savez(
                OUT_DIR / f"{args.out}_ckpt.npz",
                theta=eng.th,
                w=eng.w,
                active=eng.active,
                edges=edges,
                stage=st,
            )

    assert not eng.active.any()
    q2 = (np.rint(eng.th / STEP).astype(int) % 128).astype(np.uint8)
    w_final = eng.w.copy()
    del eng
    gc.collect()

    print(f"\n=== LOCK DONE ({time.perf_counter()-t0:.1f}s) -> Finalizing 1-body + coupled (W, o) ===", flush=True)
    finalize_and_export(args.tag, q2, w_final, edges, M, args.out, aim=3.914904)
    print(f"ALL DONE in {time.perf_counter()-t0:.1f}s, Peak RSS = {peak_rss()/1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
