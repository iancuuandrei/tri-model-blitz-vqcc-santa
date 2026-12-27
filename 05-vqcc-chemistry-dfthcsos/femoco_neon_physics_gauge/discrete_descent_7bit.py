# SPDX-License-Identifier: Apache-2.0
"""Exact Monotonic Rank-2 Discrete Word Descent + GPU FP64 w-Refit (7-bit Signed Gauge!).

Starts from any continuous checkpoint (U, w):
  1. Exact sign-propagating 7-bit snap + exact FP64 GPU w-refit.
  2. Alternating rounds of:
       - FastWordPricer.polish_2body_preserve_bits (exact monotonic rank-2 BLAS dger single-word descent!)
       - Fast GPU FP64 SciPy L-BFGS-B w-refit!
  3. Zero oscillation: EVERY single accepted word move strictly decreases exact error_2^2!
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
sys.path.insert(0, str(HERE))
import gpu_physics_optimizer as gpo  # noqa: E402
import rm_block_coder as rmb  # noqa: E402
import strike_pipeline as sp1  # noqa: E402

N = 76


def run_discrete_descent(
    ckpt_in: Path,
    ckpt_out: Path,
    tree_name: str = "log_orig",
    brot: int = 7,
    rounds: int = 12,
    rep: int = 4,
    w_iters: int = 200,
    e2_stop: float = 0.0170,
) -> dict:
    t0 = time.time()
    ref = gpo.load_ref()
    edges, _ = sp1.build_tree(ref, tree_name)
    d = np.load(ckpt_in)
    U0 = d["U"].astype(np.float64)
    w0 = d["w"].astype(np.float64)
    U0 /= np.linalg.norm(U0, axis=-1, keepdims=True)
    R, B, C = w0.shape
    half = float(1 << (brot - 1))

    # Snap to exact signed-gauge brot-bit words
    if "words_2b" in d and int(d.get("brot", -1)) == brot and np.array_equal(d.get("edges"), edges):
        words_2b = d["words_2b"].astype(np.int64)
        print(f"  [resume] Loaded existing {brot}-bit words_2b from {ckpt_in.name}", flush=True)
    else:
        _, words_2b = gpo.encode_and_quantize_signed_gauge(U0.reshape(R * B, N), edges, brot=brot)

    tgt64 = gpo.GpuFeMoCoTarget(ref, dtype=torch.float64)
    U_q = gpo.decode_np(words_2b * (math.pi / half), edges).reshape(R, B, N)
    e2_0, w_cur = gpo.refit_w_fixed_U_gpu(tgt64, U_q, w0, iters=250)
    print(f"=== DISCRETE {brot}b DESCENT ({R},{B},{C}) tree={tree_name} START: snap+w={1e3*e2_0:.3f} mHa ({time.time()-t0:.1f}s) ===", flush=True)

    # Dummy 1-body words (we optimize 1-body cleanly after 2-body converges!)
    words_1b = np.zeros((N, N - 1), dtype=np.int64)
    words_all = np.vstack([words_1b, words_2b])
    W_dummy = np.zeros((R, C), dtype=np.float64)
    pricer = rmb.FastWordPricer(ref, words_all, w_cur, W_dummy, edges, brot=brot)

    steps = np.ones(N - 1, dtype=np.int64)
    best_e2 = pricer.error_2
    best_words_2b = pricer.words[N:].copy()
    best_w = pricer.w.copy()

    def save():
        ckpt_out.parent.mkdir(parents=True, exist_ok=True)
        U_b = gpo.decode_np(best_words_2b * (math.pi / half), edges).reshape(R, B, N)
        l1_b = float(0.25 * (np.abs(best_w).sum(axis=1) ** 2).sum())
        np.savez(
            ckpt_out, U=U_b, w=best_w, words_2b=best_words_2b, edges=edges,
            error_2=best_e2, lam2_l1=l1_b, R=R, B=B, C=C, brot=brot, tree_name=tree_name,
        )

    for rnd in range(1, rounds + 1):
        tr = time.time()
        acc = pricer.polish_2body_preserve_bits(steps, sweeps=1, rep=rep, seed=rnd)
        e2_pol = pricer.error_2
        U_tmp = gpo.decode_np(pricer.words[N:] * (math.pi / half), edges).reshape(R, B, N)
        e2_ref, w_ref = gpo.refit_w_fixed_U_gpu(tgt64, U_tmp, pricer.w, iters=w_iters)
        pricer.w = w_ref
        pricer.rebuild()
        l1_v = float(0.25 * (np.abs(pricer.w).sum(axis=1) ** 2).sum())
        if pricer.error_2 < best_e2:
            best_e2 = pricer.error_2
            best_words_2b = pricer.words[N:].copy()
            best_w = pricer.w.copy()
            save()
        print(
            f"  [rnd {rnd:2d}/{rounds}] acc={acc:4d} | post-polish={1e3*e2_pol:7.3f} mHa | "
            f"post-wrefit={1e3*pricer.error_2:7.3f} mHa (best {1e3*best_e2:7.3f}) | "
            f"lam2_l1={l1_v:5.1f} ({time.time()-tr:.1f}s / tot {time.time()-t0:.1f}s)",
            flush=True,
        )
        if best_e2 <= e2_stop or acc == 0:
            break

    save()
    rec = dict(R=R, B=B, C=C, tree=tree_name, brot=brot, best_e2_mHa=round(1e3 * best_e2, 3), seconds=round(time.time() - t0, 1))
    print(f">>> DONE DISCRETE DESCENT: {json.dumps(rec)}", flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt_in", type=Path)
    ap.add_argument("ckpt_out", type=Path)
    ap.add_argument("--tree", default="log_orig")
    ap.add_argument("--brot", type=int, default=7)
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--rep", type=int, default=4)
    ap.add_argument("--w-iters", type=int, default=200)
    ap.add_argument("--e2-stop", type=float, default=0.0170)
    args = ap.parse_args()
    run_discrete_descent(
        args.ckpt_in, args.ckpt_out, tree_name=args.tree, brot=args.brot,
        rounds=args.rounds, rep=args.rep, w_iters=args.w_iters, e2_stop=args.e2_stop,
    )


if __name__ == "__main__":
    main()
