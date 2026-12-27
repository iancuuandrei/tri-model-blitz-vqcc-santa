# SPDX-License-Identifier: Apache-2.0
"""Independent NumPy/float64 verifier for compact DF-THC factorizations (U, w, W).

This file deliberately shares no code with the optimizer: it re-derives every metric from
the definitions, forming the full 2926 x 2926 residual explicitly (no cancellation tricks).

    python verify_compact.py file.npz [file2.npz ...]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent
REF_CACHE = PROJECT / "dfthcsos_arena/island_neon_real_femoco/femoco_ref_cache.npz"
BASELINE = PROJECT / "data/official/sample_submission/dfthcsos/submission.npz"
E_UPPER = -22140.27335
ETA = 113
N = 76

_REF = None


def load_ref() -> dict:
    global _REF
    if _REF is None:
        with np.load(REF_CACHE, allow_pickle=False) as d:
            _REF = {k: np.array(d[k]) for k in
                    ("H2_mat", "h1_thc", "S", "beta_1", "ecore", "rows", "cols", "scale_pair")}
        _REF["h1_base"] = (_REF["h1_thc"] - 0.5 * ETA * _REF["S"]
                           + float(_REF["beta_1"]) * np.eye(N))
    return _REF


def evaluate(U: np.ndarray, w: np.ndarray, W: np.ndarray) -> dict:
    """Exact metrics of (U, w, W). U: (R,B,76), w: (R,B,C), W: (R,C)."""
    ref = load_ref()
    U = np.asarray(U, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    R, B, C = w.shape
    assert U.shape == (R, B, N) and W.shape == (R, C)
    assert np.all(np.isfinite(U)) and np.all(np.isfinite(w)) and np.all(np.isfinite(W))
    norms = np.linalg.norm(U, axis=2)
    norm_dev = float(np.max(np.abs(norms - 1.0)))
    rows, cols, scale = ref["rows"], ref["cols"], ref["scale_pair"]

    # sum_rc v v^T, accumulated one group at a time from explicit 76x76 matrices
    residual = -ref["H2_mat"].copy()
    wx = np.zeros((N, N))
    for r in range(R):
        X = np.einsum("bp,bq,bc->cpq", U[r], U[r], w[r], optimize=True)
        X = 0.5 * (X + np.swapaxes(X, 1, 2))
        v = X[:, rows, cols] * scale[None, :]
        residual += v.T @ v
        wx += np.einsum("c,cpq->pq", W[r], X)
    error_2 = float(np.linalg.norm(residual))

    h1p = ref["h1_base"] - wx
    h1p = 0.5 * (h1p + h1p.T)
    ev = np.linalg.eigvalsh(h1p)
    lam1 = float(np.sum(np.abs(ev)))
    w_id = W + w.sum(axis=1)
    lam2 = float(0.25 * np.sum((np.abs(w_id) + np.abs(w).sum(axis=1)) ** 2))
    Lam = lam1 + lam2
    const = E_UPPER - float(ref["ecore"]) + ETA * float(ref["beta_1"])
    egap = const + (lam1 - float(np.sum(ev))) + 0.5 * float(np.sum(W ** 2))
    rad = egap * (2.0 * Lam - egap)
    return {
        "R": R, "B": B, "C": C, "RB": R * B, "RBC": R * B * C, "RC": R * C,
        "error_2": error_2, "Lambda_1": lam1, "Lambda_2": lam2, "Lambda": Lam,
        "E_gap": egap, "lambda_eff": float(np.sqrt(rad)) if rad > 0 else float("nan"),
        "U_zero_frac": float(np.mean(U == 0.0)), "w_zero_frac": float(np.mean(w == 0.0)),
        "max_unit_norm_dev": norm_dev,
        "feasible": bool(error_2 <= 0.0170 and Lam > 49.5 and egap > 3.920 and norm_dev < 1e-9),
    }


def load_factorization(path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as d:
        if "w" in d.files:                       # this project's layout
            return np.array(d["U"]), np.array(d["w"]), np.array(d["W"])
        U = np.array(d["U"], dtype=np.float64)   # official layout: W=(R,B,C) weights, H2_I=W+sum w
        w = np.array(d["W"], dtype=np.float64)
        W = np.array(d["H2_I"], dtype=np.float64) - w.sum(axis=1)
        U = U / np.linalg.norm(U, axis=2, keepdims=True)
        return U, w, W


def main(argv: list[str]) -> int:
    paths = argv or [str(BASELINE)]
    out = {}
    for p in paths:
        m = evaluate(*load_factorization(p))
        out[Path(p).name] = m
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
