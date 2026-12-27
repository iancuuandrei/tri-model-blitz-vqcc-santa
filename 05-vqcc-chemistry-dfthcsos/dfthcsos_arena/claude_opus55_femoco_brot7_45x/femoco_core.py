# Copyright 2026 The claude_opus55_femoco_brot7_45x authors.
# SPDX-License-Identifier: Apache-2.0
"""Fast, verifier-anchored DF-THC metrics in packed pair space.

Everything here is cross-checked against ``dfthcsos.scoreinfra.dfthc_math``
(see ``tests/test_core.py``):

* ``error_2 = || Xpk^T Xpk - H2_mat ||_F``  (== official N^4 Frobenius norm)
* ``error_1``, ``Lambda``, ``E_SOS``, ``E_gap``, ``lambda_eff`` use the official
  functions / formulas on the decoded vectors.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
_VER = str(BASE / "data" / "official" / "verifiers")
if _VER not in sys.path:
    sys.path.insert(0, _VER)

from dfthcsos.scoreinfra.dfthc_math import (  # noqa: E402
    build_h1_prime,
    h1_thc_reconstruction_error,
    lambda_h2,
    reconstruct_u_vectors,
)
from dfthcsos.scoreinfra.reference import UPPER_ENERGY  # noqa: E402

N = 76
SAMPLE_NPZ = BASE / "data" / "official" / "sample_submission" / "dfthcsos" / "submission.npz"


class Ctx:
    def __init__(self, path: Path | None = None):
        d = np.load(path or (HERE / "ref_cache.npz"))
        self.H = np.ascontiguousarray(d["H2_mat"])
        self.Hn2 = float(np.sum(self.H * self.H))
        self.rows = d["rows"]
        self.cols = d["cols"]
        self.sc = d["scale_pair"]
        self.h1_thc = d["h1_thc"]
        self.S = d["S"]
        self.beta_1 = float(d["beta_1"])
        self.ecore = float(d["ecore"])
        self.eta = int(d["electrons"])
        self.H1_I = d["H1_I"]
        self.Hsym_lower = d["Hsym_lower"]
        self.h1_base = self.h1_thc - 0.5 * self.eta * self.S + self.beta_1 * np.eye(N)
        self.diag_mask = self.rows == self.cols

    # ---- pair-space helpers -------------------------------------------------
    def phi(self, U: np.ndarray) -> np.ndarray:
        """(..., N) unit rows -> (..., P) vec_pk(u u^T)."""
        return U[..., self.rows] * U[..., self.cols] * self.sc

    def xpk(self, U: np.ndarray, w: np.ndarray) -> np.ndarray:
        """U (R,B,N) unit, w (R,B,C) -> Xpk (R*C, P)."""
        Phi = self.phi(U)  # (R,B,P)
        X = np.einsum("rbc,rbp->rcp", w, Phi, optimize=True)
        return X.reshape(-1, X.shape[-1])

    def error2(self, Xpk: np.ndarray) -> float:
        G = Xpk @ Xpk.T
        Y = Xpk @ self.H
        val = float(np.sum(G * G) - 2.0 * np.sum(Y * Xpk) + self.Hn2)
        return float(np.sqrt(max(val, 0.0)))

    def error2_direct(self, Xpk: np.ndarray) -> float:
        return float(np.linalg.norm(Xpk.T @ Xpk - self.H))

    def X_full(self, U: np.ndarray, w: np.ndarray) -> np.ndarray:
        """(R, C, N, N) symmetric X from unit U and w (official lower-tri symmetrization)."""
        X = np.einsum("rbp,rbq,rbc->rcpq", U, U, w, optimize=True)
        return np.tril(X) + np.swapaxes(np.tril(X, k=-1), -1, -2)

    # ---- full metrics -------------------------------------------------------
    def metrics(self, U1: np.ndarray, U: np.ndarray, w: np.ndarray, W: np.ndarray,
                with_err1: bool = True) -> dict:
        """U1 (N,N) one-body rows, U (R,B,N) two-body unit rows, w (R,B,C), W (R,C)."""
        U = U / np.linalg.norm(U, axis=-1, keepdims=True)
        X = self.X_full(U, w)
        h1p = build_h1_prime(self.h1_thc, self.S, self.beta_1, self.eta, W, X)
        ev = np.linalg.eigvalsh(h1p)
        lam1 = float(np.sum(np.abs(ev)))
        Lam = lam1 + lambda_h2(w, W)
        e_sos = float(self.ecore - self.eta * self.beta_1 - (lam1 - np.sum(ev)) - 0.5 * np.sum(W ** 2))
        e_gap = float(UPPER_ENERGY - e_sos)
        lam_eff = float(np.sqrt(e_gap * (2 * Lam - e_gap))) if 0 < e_gap < 2 * Lam else float("nan")
        Xpk = (X[:, :, self.rows, self.cols] * self.sc).reshape(-1, len(self.rows))
        out = dict(error_2=self.error2(Xpk), Lambda=Lam, E_SOS=e_sos, E_gap=e_gap, lambda_eff=lam_eff)
        if with_err1 and U1 is not None:
            U1 = U1 / np.linalg.norm(U1, axis=-1, keepdims=True)
            out["error_1"] = float(h1_thc_reconstruction_error(U1, self.h1_thc, self.S, self.beta_1,
                                                                self.eta, W, X))
        return out

    def h1_prime(self, U: np.ndarray, w: np.ndarray, W: np.ndarray) -> np.ndarray:
        U = U / np.linalg.norm(U, axis=-1, keepdims=True)
        X = self.X_full(U, w)
        return build_h1_prime(self.h1_thc, self.S, self.beta_1, self.eta, W, X)


def decode_words(words: np.ndarray, tree_edges: np.ndarray, brot: int) -> np.ndarray:
    return reconstruct_u_vectors(np.asarray(words) / (1 << (brot - 1)), tree_edges)


def load_sample():
    with np.load(SAMPLE_NPZ, allow_pickle=False) as d:
        return {k: np.array(d[k]) for k in d.files}
