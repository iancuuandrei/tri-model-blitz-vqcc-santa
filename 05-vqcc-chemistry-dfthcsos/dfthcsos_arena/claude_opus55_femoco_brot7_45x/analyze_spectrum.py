# Copyright 2026 The claude_opus55_femoco_brot7_45x authors.
# SPDX-License-Identifier: Apache-2.0
"""Spectral structure of the FeMoCo pair-space target (from ref_cache.npz).

Reports Eckart-Young tails, the Coulomb/exchange block split, the Schur
complement split, and per-mode matrix ranks needed for DF-style truncation.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def tail(evals: np.ndarray, L: int) -> float:
    pos = np.sort(np.clip(evals, 0, None))[::-1]
    neg = np.clip(evals, None, 0)
    return float(np.sqrt(np.sum(pos[L:] ** 2) + np.sum(neg ** 2)))


def main() -> None:
    d = np.load(HERE / "ref_cache.npz")
    H = d["H2_mat"]
    rows, cols, sc = d["rows"], d["cols"], d["scale_pair"]
    n = 76
    t = time.time()
    ev, V = np.linalg.eigh(H)
    order = np.argsort(ev)[::-1]
    ev, V = ev[order], V[:, order]
    print(f"eigh {time.time() - t:.1f}s; ||H||_F={np.linalg.norm(H):.6f}; min ev={ev[-1]:.3e}")
    np.savez(HERE / "runs" / "H_eigh.npz", ev=ev, V=V.astype(np.float64))
    res = {"tails_mHa": {}}
    for L in (76, 100, 150, 200, 250, 280, 290, 300, 320, 350, 400, 450, 500, 600, 800):
        res["tails_mHa"][L] = 1e3 * tail(ev, L)
    print("EY tails (mHa):", {k: round(v, 3) for k, v in res["tails_mHa"].items()})
    diag = rows == cols
    Jb = H[np.ix_(diag, diag)]
    Bb = H[np.ix_(~diag, diag)]
    Ob = H[np.ix_(~diag, ~diag)]
    res["norm_J"] = float(np.linalg.norm(Jb))
    res["norm_cross"] = float(np.sqrt(2) * np.linalg.norm(Bb))
    res["norm_O"] = float(np.linalg.norm(Ob))
    print(f"||J||={res['norm_J']:.4f} ||cross||(both)={res['norm_cross']:.4f} ||O||={res['norm_O']:.4f}")
    evJ = np.linalg.eigvalsh(Jb)
    print(f"J eig min/max = {evJ[0]:.5f} / {evJ[-1]:.4f}")
    evO, VO = np.linalg.eigh(Ob)
    print(f"O eig min/max = {evO[0]:.3e} / {evO[-1]:.4f}; #>1e-3: {(evO > 1e-3).sum()}")
    # EY tails of O alone
    res["O_tails_mHa"] = {L: 1e3 * tail(evO, L) for L in (50, 100, 150, 200, 250, 300, 400)}
    print("O tails:", {k: round(v, 3) for k, v in res["O_tails_mHa"].items()})
    # Schur split with pseudo-inverse thresholds
    for thr in (1e-6, 1e-4, 1e-3):
        keep = evO > thr
        Oinv = (VO[:, keep] / evO[keep]) @ VO[:, keep].T
        SJ = Jb - Bb.T @ Oinv @ Bb
        evS = np.linalg.eigvalsh(SJ)
        Goff = H.copy()
        Goff[np.ix_(diag, diag)] -= SJ
        evG = np.linalg.eigvalsh(Goff)
        print(f"thr={thr:g}: S_J eig min/max={evS[0]:.4e}/{evS[-1]:.4f} ||S_J||={np.linalg.norm(SJ):.4f}; "
              f"G_off min ev={evG[0]:.3e}; G_off tails "
              + ", ".join(f"L{L}:{1e3 * tail(evG, L):.2f}" for L in (100, 150, 200, 250, 300)))
    # Per-mode matrix rank for DF truncation (eigenvectors of H as N x N matrices)
    def to_mat(v):
        M = np.zeros((n, n))
        M[rows, cols] = v / sc
        M[cols, rows] = v / sc
        return M
    ranks = []
    for k in range(400):
        Mk = to_mat(V[:, k]) * np.sqrt(max(ev[k], 0))
        e = np.linalg.eigvalsh(Mk)
        a = np.sort(np.abs(e))[::-1]
        # smallest r with tail <= 1 mHa (Frobenius, as X (x) X error ~ 2|X| tail)
        cum = np.sqrt(np.cumsum((a ** 2)[::-1]))[::-1]
        r1 = int(np.argmax(cum <= 1e-3)) if np.any(cum <= 1e-3) else n
        ranks.append(r1)
    ranks = np.array(ranks)
    res["mode_rank_1mHa_quantiles"] = {q: float(np.quantile(ranks, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)}
    print("per-mode rank (tail<=1mHa) quantiles:", res["mode_rank_1mHa_quantiles"])
    print("first 40 mode ranks:", ranks[:40].tolist())
    (HERE / "runs" / "spectrum.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
