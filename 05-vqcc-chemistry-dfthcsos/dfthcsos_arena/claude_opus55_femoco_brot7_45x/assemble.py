# Copyright 2026 The claude_opus55_femoco_brot7_45x authors.
# SPDX-License-Identifier: Apache-2.0
"""Assemble a full solution from a quantized two-body fit.

Usage: python assemble.py TWO_BODY.npz OUT_SOLUTION.npz [--gap 3.9152] [--w-polish 0]

TWO_BODY.npz: words (R*B, 75) brot-bit two-body words, w (R, B, C), tree_edges, brot.
Steps: decode two-body rows -> exact error_2; optimize W for lambda_eff with
E_gap just above the floor; build one-body words (eigenvectors of the final
h1_prime) with coordinate descent; report all official metrics (via the
official dfthc_math functions) and write OUT_SOLUTION.npz for make_submission.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import femoco_core as fc  # noqa: E402
import givens as gv  # noqa: E402
import onebody as ob  # noqa: E402
from dfthcsos.scoreinfra.dfthc_math import evaluate_dfthc_angle_words  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("two_body")
    ap.add_argument("out")
    ap.add_argument("--gap", type=float, default=3.9152)
    ap.add_argument("--W-init", type=str, default=None, help="npz with W (R,C) to start from")
    ap.add_argument("--official-check", action="store_true", help="also run the official N^4 evaluator")
    a = ap.parse_args()
    ctx = fc.Ctx()
    d = np.load(a.two_body)
    words2 = np.asarray(d["words"], dtype=np.int64)
    w = np.asarray(d["w"], dtype=np.float64)
    edges = np.asarray(d["tree_edges"], dtype=np.int64)
    brot = int(d["brot"])
    R, B, C = w.shape
    U2 = gv.decode(gv.words_to_theta(words2, brot), edges).reshape(R, B, 76)
    X = ctx.X_full(U2, w)
    Xf = X.reshape(R * C, 76, 76)
    e2 = ctx.error2((X[:, :, ctx.rows, ctx.cols] * ctx.sc).reshape(R * C, -1))
    print(f"two-body error_2 (decoded words) = {1e3 * e2:.4f} mHa", flush=True)
    if a.W_init:
        W0 = np.load(a.W_init)["W"]
    else:
        # start from W = -sum_b w (w_B = 0), a neutral offset
        W0 = -w.sum(axis=1)
    W = ob.optimize_W(ctx, Xf, w, W0, gap_target=a.gap, iters=400)
    parts = ob.lam_eff_parts(ctx, Xf, w, W)
    print(f"W-opt: Lambda={parts['Lambda']:.4f} E_gap={parts['E_gap']:.6f} lambda_eff={parts['lambda_eff']:.5f}", flush=True)
    # ensure strict floor with margin by a tiny bisection along W -> scaled
    if parts["E_gap"] <= 3.914898 + 2e-5:
        raise SystemExit(f"E_gap {parts['E_gap']} too close to floor")
    h1p = ctx.h1_base - np.tensordot(W.ravel(), Xf, axes=(0, 0))
    h1p = 0.5 * (h1p + h1p.T)
    words1, V1, e1 = ob.onebody_words(ctx, h1p, edges, brot, sweeps=6)
    print(f"one-body error_1 = {1e3 * e1:.4f} mHa", flush=True)
    words = np.vstack([words1, words2])
    m = ctx.metrics(gv.decode(gv.words_to_theta(words1, brot), edges), U2, w, W)
    print("fast official-formula metrics:", json.dumps(m), flush=True)
    if a.official_check:
        tei = np.load(HERE / "runs" / "tei_official_f32.npy").astype(np.float64)
        ref = dict(oei=np.load(HERE / "ref_cache.npz")["oei"], tei=tei, electrons=ctx.eta, ecore=ctx.ecore)
        mo = evaluate_dfthc_angle_words(words, w, W, ctx.S, ctx.beta_1, ref, brot=brot, tree_edges=edges,
                                        energy_upper=fc.UPPER_ENERGY)
        print("official evaluate_dfthc_angle_words:", json.dumps(mo), flush=True)
        m = mo
    dc = np.zeros_like(words, dtype=bool)
    if "dc" in d.files:
        dc[76:] = d["dc"]
    np.savez(a.out, words=words, brot=brot, w=w, W=W, tree_edges=edges, dc=dc,
             metrics=json.dumps(m))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
