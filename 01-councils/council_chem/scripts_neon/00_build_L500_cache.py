"""Build a compact 12 MB exact spectral cache (L500 + tail_frob2 + 1-body constants)
from femoco_packed_cache.npz so all downstream scripts run in < 70 MB RAM and < 15 seconds!
"""
from __future__ import annotations

import gc
import math
from pathlib import Path
import numpy as np

CACHE_IN = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem\scripts_neon\femoco_packed_cache.npz")
CACHE_OUT = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem\scripts_neon\femoco_L500_cache.npz")
N = 76


def pair_idx(i: int, j: int) -> int:
    hi, lo = (i, j) if i >= j else (j, i)
    return hi * (hi + 1) // 2 + lo


def main() -> None:
    with np.load(CACHE_IN, allow_pickle=False) as d:
        h2_lower = np.array(d["h2_lower"])
        oei = np.array(d["oei"])
        h1_thc = np.array(d["h1_thc"])
        S = np.array(d["S"])
        beta_1 = np.array(d["beta_1"])
        ecore = np.array(d["ecore"])

    rows, cols = np.tril_indices(N)
    mu = np.where(rows == cols, 1.0, math.sqrt(2.0))
    diag_pairs = np.array([pair_idx(i, i) for i in range(N)], dtype=np.int64)
    s_lower = S[rows, cols]

    M = h2_lower.astype(np.float64)
    del h2_lower
    gc.collect()
    M[:, diag_pairs] += 0.5 * s_lower[:, None]
    M[diag_pairs, :] += 0.5 * s_lower[None, :]
    M *= mu[:, None]
    M *= mu[None, :]
    frob_M2 = float(np.sum(M * M))

    evals, evecs = np.linalg.eigh(M)
    del M
    gc.collect()
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]

    K = 500
    L500 = evecs[:, :K] * np.sqrt(np.maximum(evals[:K], 0.0))[None, :]
    tail_sq = float(np.sum(evals[K:] ** 2))
    print(f"Built L500 ({L500.nbytes/1e6:.2f} MB), frob_M={math.sqrt(frob_M2):.6f} Ha, tail_500={math.sqrt(tail_sq)*1e3:.4f} mHa")

    np.savez(
        CACHE_OUT,
        L500=L500,
        evals=evals,
        frob_M2=np.array(frob_M2),
        tail_sq=np.array(tail_sq),
        oei=oei,
        h1_thc=h1_thc,
        S=S,
        beta_1=beta_1,
        ecore=ecore,
    )
    print(f"Saved {CACHE_OUT} ({CACHE_OUT.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
