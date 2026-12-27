# SPDX-License-Identifier: Apache-2.0
"""FeMoCo76o113e reference data in packed pair coordinates.

Reads the packaged FCIDUMP and fixed shifts through the official (read-only)
``dfthcsos.scoreinfra.reference`` loaders and stores, in ``cache/ref.npz``:

* ``G``     (P, P) packed two-body target with the fixed S shift folded in, so
            that ``error_2 = || V V^T - G ||_F`` for the packed copy matrix ``V``.
* ``h``     (N, N) fixed part of h1_prime: ``H1_THC - eta/2 S + beta_1 I``.
* ``const`` scalar with ``E_gap = const + (sum|lam| - sum lam) + 0.5 sum W^2``.

Packing: index ``k`` <-> lower pair ``(i_k, j_k)``, scale ``sqrt 2`` off-diagonal,
an isometry for symmetric matrices (Frobenius norms agree with the N^4 tensor).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # chem_wave6 work dir (cache/ lives there)
PROJECT = ROOT.parents[1]
VERIFIERS = PROJECT / "data" / "official" / "verifiers"
CACHE = ROOT / "cache"
N = 76
ETA = 113
E_UPPER = -22140.27335
E_GAP_FLOOR = 3.914898
LAMBDA_FLOOR = 49.0
I_IDX, J_IDX = np.tril_indices(N)
P = len(I_IDX)
SCALE = np.where(I_IDX == J_IDX, 1.0, np.sqrt(2.0))
PAIR = np.empty((N, N), np.int64)
PAIR[I_IDX, J_IDX] = np.arange(P)
PAIR[J_IDX, I_IDX] = np.arange(P)


def _official():
    if str(VERIFIERS) not in sys.path:
        sys.path.insert(0, str(VERIFIERS))
    from dfthcsos.scoreinfra import reference as R  # noqa: E402
    from dfthcsos.scoreinfra.dfthc_math import symmetric_from_lower  # noqa: E402
    return R, symmetric_from_lower


def build(path: Path = CACHE / "ref.npz") -> Path:
    R, symmetric_from_lower = _official()
    ref = R.load_reference(R.check_fcidump())
    shifts = R.load_fixed_shifts()
    S = np.asarray(symmetric_from_lower(shifts["Hsym_lower"], N), dtype=np.float64)
    beta_1 = float(shifts["H1_I"]) - 0.5 * float(np.trace(S))
    tei = np.asarray(ref["tei"], dtype=np.float64)
    M = tei[I_IDX[:, None], J_IDX[:, None], I_IDX[None, :], J_IDX[None, :]]
    # X (x) X - (S (x) I + I (x) S)/2 - tei; the identity parts sit on diagonal pairs.
    diag = (I_IDX == J_IDX).astype(np.float64)
    Sp = S[I_IDX, J_IDX]
    shift = 0.5 * (np.outer(Sp, diag) + np.outer(diag, Sp))
    G = (M + shift) * SCALE[:, None] * SCALE[None, :]
    h1_thc = np.asarray(ref["h1_thc"], dtype=np.float64)
    h = h1_thc - 0.5 * ETA * S + beta_1 * np.eye(N)
    const = E_UPPER - float(ref["ecore"]) + ETA * beta_1
    CACHE.mkdir(exist_ok=True)
    np.savez(path, G=G, h=h, const=const, S=S, beta_1=beta_1, ecore=float(ref["ecore"]),
             h1_thc=h1_thc, oei=np.asarray(ref["oei"], dtype=np.float64))
    return path


def load(path: Path = CACHE / "ref.npz") -> dict:
    if not path.exists():
        build(path)
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def pack(u: np.ndarray) -> np.ndarray:
    """Packed projector p(u) = vec_lower(u u^T) * scale for rows u (..., N)."""
    return u[..., I_IDX] * u[..., J_IDX] * SCALE


def unpack(x: np.ndarray) -> np.ndarray:
    """Packed symmetric vector(s) (..., P) -> matrices (..., N, N)."""
    return (x / SCALE)[..., PAIR]


if __name__ == "__main__":
    out = build()
    d = load(out)
    G = d["G"]
    print("G norm", np.linalg.norm(G), "h norm", np.linalg.norm(d["h"]), "const", float(d["const"]))
