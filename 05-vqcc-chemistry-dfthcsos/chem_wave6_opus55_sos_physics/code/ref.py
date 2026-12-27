# SPDX-License-Identifier: Apache-2.0
"""FeMoCo76o113e reference data and exact (official-equivalent) metric decomposition.

Everything here is derived from the packaged FCIDUMP and fixed-shift file through the
official read-only loaders (``data/official/verifiers/dfthcsos/scoreinfra``).

cache/ref.npz holds (packed lower-pair coordinates, sqrt(2) off-diagonal scale):
  G      (P, P)  two-body target incl. the fixed S shift: error_2 = ||V V^T - G||_F
  h      (N, N)  fixed part of h1_prime = H1_THC - eta/2 S + beta_1 I
  const  scalar  E_gap = const + (sum|lam| - sum lam) + 0.5 sum W^2
"""
from __future__ import annotations

import os
import sys
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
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


def official():
    if str(VERIFIERS) not in sys.path:
        sys.path.insert(0, str(VERIFIERS))
    import dfthcsos.verify as V  # noqa: E402
    return V


def build(path: Path = CACHE / "ref.npz") -> Path:
    """Build cache/ref.npz from the packaged FCIDUMP (SHA-checked) and fixed shifts.

    Uses only the official numpy loaders (no kickmix needed).
    """
    if str(VERIFIERS) not in sys.path:
        sys.path.insert(0, str(VERIFIERS))
    from dfthcsos.scoreinfra import reference as R
    from dfthcsos.scoreinfra.dfthc_math import symmetric_from_lower
    ref = R.load_reference(R.check_fcidump())
    shifts = R.load_fixed_shifts()
    S = np.asarray(symmetric_from_lower(shifts["Hsym_lower"], N), dtype=np.float64)
    beta_1 = float(shifts["H1_I"]) - 0.5 * float(np.trace(S))
    tei = np.asarray(ref["tei"], dtype=np.float64)
    M = tei[I_IDX[:, None], J_IDX[:, None], I_IDX[None, :], J_IDX[None, :]]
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
    return u[..., I_IDX] * u[..., J_IDX] * SCALE


def unpack(x: np.ndarray) -> np.ndarray:
    return (x / SCALE)[..., PAIR]


def decode(theta_over_pi: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Official reconstruct_u_vectors (float64)."""
    angles = np.asarray(theta_over_pi, dtype=np.float64)
    nv = angles.shape[0]
    v = np.zeros((nv, N))
    v[:, 0] = 1.0
    for k, (p, c) in enumerate(np.asarray(edges)):
        pv = v[:, p].copy()
        cv = v[:, c].copy()
        th = np.pi * angles[:, k]
        co, si = np.cos(th), np.sin(th)
        v[:, p] = co * pv - si * cv
        v[:, c] = si * pv + co * cv
    return v


def load_submission(npz_path):
    """(w, W, edges, words, brot) from a submission.npz (native W = H2_I - sum_b w)."""
    d = np.load(npz_path)
    w = np.asarray(d["W"], dtype=np.float64)
    Wid = np.asarray(d["H2_I"], dtype=np.float64) - w.sum(axis=1)
    edges = np.asarray(d["tree_edges"], dtype=np.int64)
    words = np.asarray(d["angle_words"]) if "angle_words" in d.files else None
    return w, Wid, edges, words


def metrics(u_all, w, Wid, ref=None, detail=False):
    """Exact float64 reimplementation of evaluate_dfthc_vectors (+ decomposition)."""
    from scipy.optimize import linear_sum_assignment
    ref = load() if ref is None else ref
    R_, B_, C_ = w.shape
    u_all = u_all / np.linalg.norm(u_all, axis=1, keepdims=True)
    ob = u_all[:N]
    u = u_all[N:].reshape(R_, B_, N)
    X = np.einsum("rbp,rbq,rbc->rcpq", u, u, w, optimize=True)
    X = np.tril(X) + np.swapaxes(np.tril(X, k=-1), -1, -2)
    h1p = ref["h"] - np.einsum("rc,rcpq->pq", Wid, X)
    lam, vecs = np.linalg.eigh(h1p)
    ov = np.abs(ob @ vecs)
    qi, ii = linear_sum_assignment(-ov)
    ml = np.empty_like(lam)
    ml[qi] = lam[ii]
    h1q = np.einsum("j,jp,jq->pq", ml, ob, ob)
    e1 = float(np.linalg.norm(h1q - h1p))
    Xp = (X.reshape(R_ * C_, N, N)[:, I_IDX, J_IDX] * SCALE).T  # (P, R*C)
    Fm = Xp @ Xp.T - ref["G"]
    e2 = float(np.linalg.norm(Fm))
    lam1 = float(np.abs(lam).sum())
    wB = Wid + w.sum(axis=1)
    l1 = np.abs(w).sum(axis=1)
    lam2 = float(0.25 * np.sum((l1 + np.abs(wB)) ** 2))
    Lam = lam1 + lam2
    neg = float(np.abs(lam).sum() - lam.sum())
    Egap = float(ref["const"] + neg + 0.5 * np.sum(Wid ** 2))
    leff = float(np.sqrt(Egap * (2 * Lam - Egap))) if 0 < Egap < 2 * Lam else float("nan")
    out = dict(error_1=e1, error_2=e2, Lambda=Lam, Lambda_1=lam1, Lambda_2=lam2,
               E_gap=Egap, neg_term=neg, W2_term=float(0.5 * np.sum(Wid ** 2)), lambda_eff=leff)
    if detail:
        out.update(lam=lam, X=X, h1p=h1p, wB=wB, l1=l1)
    return out
