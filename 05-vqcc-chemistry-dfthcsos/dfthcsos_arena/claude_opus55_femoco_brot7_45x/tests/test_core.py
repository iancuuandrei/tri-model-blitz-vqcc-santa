# Copyright 2026 The claude_opus55_femoco_brot7_45x authors.
# SPDX-License-Identifier: Apache-2.0
"""Cross-check the fast pair-space metrics against the official dfthc_math code.

Run:  python tests/test_core.py   (Windows or WSL python with numpy+scipy)
Uses the Google sample submission (12-bit words); the official receipt for it
is error_1=0.0031851950317977845, error_2=0.018639570630974028,
Lambda=308.45593973309445, E_gap=3.965477244291833, lambda_eff=49.30136925057439.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import femoco_core as fc  # noqa: E402
from dfthcsos.scoreinfra.dfthc_math import evaluate_dfthc_angle_words  # noqa: E402

OFFICIAL = dict(error_1=0.0031851950317977845, error_2=0.018639570630974028,
                Lambda=308.45593973309445, E_gap=3.965477244291833,
                lambda_eff=49.30136925057439)


def test_against_official_receipt_and_code():
    ctx = fc.Ctx()
    s = fc.load_sample()
    w = s["W"].astype(np.float64)
    W = s["H2_I"].astype(np.float64) - w.sum(axis=1)
    words, edges = s["angle_words"], s["tree_edges"]
    R, B, C = w.shape
    vec = fc.decode_words(words, edges, 12)
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    U1, U = vec[:76], vec[76:].reshape(R, B, 76)
    m = ctx.metrics(U1, U, w, W)
    for k, v in OFFICIAL.items():
        assert abs(m[k] - v) <= 1e-9 * max(1.0, abs(v)), (k, m[k], v)
    print("fast metrics == official receipt:", {k: m[k] for k in OFFICIAL})
    # direct (P x P) error_2 agrees with the Gram-trick value
    Xpk = ctx.xpk(U, w)
    assert abs(ctx.error2_direct(Xpk) - m["error_2"]) < 1e-10
    # and the official N^4 code path (full tei) agrees too, if the tei dump exists
    tei_path = HERE / "runs" / "tei_official_f32.npy"
    if tei_path.exists():
        tei = np.load(tei_path).astype(np.float64)
        ref = dict(oei=np.load(HERE / "ref_cache.npz")["oei"], tei=tei, electrons=ctx.eta, ecore=ctx.ecore)
        mo = evaluate_dfthc_angle_words(words, w, W, ctx.S, ctx.beta_1, ref, brot=12, tree_edges=edges,
                                        energy_upper=fc.UPPER_ENERGY)
        for k, v in OFFICIAL.items():
            assert abs(mo[k] - v) <= 1e-9 * max(1.0, abs(v)), (k, mo[k], v)
        print("official N^4 code path == receipt")


if __name__ == "__main__":
    test_against_official_receipt_and_code()
    print("OK")
