"""Shared helpers for the block-Schur / block-THC study (claude_sonnet56_nla_schur).

Voigt convention: row-major lower triangle (p >= q), scale 1 on p == q and sqrt(2)
off the diagonal, so that <vec(A), vec(B)> == <A, B>_F for symmetric A, B.
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import json
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc")
CACHE = ROOT / "moonshot_dfthcsos"
SAMPLE_NPZ = ROOT / "data/official/sample_submission/dfthcsos/submission.npz"
VERIFIERS = ROOT / "data/official/verifiers"
WORK = ROOT / "dfthcsos_arena" / "claude_sonnet56_nla_schur"

N = 76
M_PAIRS = N * (N + 1) // 2  # 2926
ETA = 113
UPPER_ENERGY = -22140.27335

ROWS, COLS = np.tril_indices(N)
VSCALE = np.where(ROWS == COLS, 1.0, np.sqrt(2.0))
DIAG_IDX = np.flatnonzero(ROWS == COLS)  # voigt indices of (p,p), ordered by p
OFF_IDX = np.flatnonzero(ROWS != COLS)


def load_problem() -> dict:
    c = np.load(CACHE / "femoco_cache.npz", allow_pickle=False)
    e = np.load(CACHE / "femoco_eigh.npz", allow_pickle=False)
    h1_thc = np.array(c["h1_thc"])
    S = np.array(c["S"])
    beta_1 = float(c["beta_1"])
    ecore = float(c["ecore"])
    return {
        "G": np.array(e["G_target"]),
        "h1_thc": h1_thc,
        "S": S,
        "beta_1": beta_1,
        "ecore": ecore,
        "h1_base": h1_thc - 0.5 * ETA * S + beta_1 * np.eye(N),
        "C0_gap": float(UPPER_ENERGY - ecore + ETA * beta_1),
    }


def load_eig() -> tuple[np.ndarray, np.ndarray]:
    e = np.load(CACHE / "femoco_eigh.npz", allow_pickle=False)
    return np.array(e["evals_desc"]), np.array(e["evecs_desc"])


def low_rank_target(K: int) -> tuple[np.ndarray, float]:
    """Y (M_PAIRS x K) with Y Y^T ~= G, plus ||G - Y Y^T||_F (exact)."""
    lam, V = load_eig()
    lamK = np.maximum(lam[:K], 0.0)
    Y = V[:, :K] * np.sqrt(lamK)
    tail = float(np.sqrt(max(0.0, np.sum(lam**2) - np.sum(lamK**2))))
    return Y, tail


def phi(U: np.ndarray) -> np.ndarray:
    """voigt(u u^T) for every row u of U (M x N) -> M x M_PAIRS."""
    return U[:, ROWS] * U[:, COLS] * VSCALE


def voigt_to_mats(V: np.ndarray) -> np.ndarray:
    """(M x M_PAIRS) voigt rows -> (M x N x N) symmetric matrices S with <v, vec(uu^T)> = u^T S u."""
    M = V.shape[0]
    out = np.zeros((M, N, N))
    vals = V / VSCALE
    out[:, ROWS, COLS] = vals
    out[:, COLS, ROWS] = vals
    return out


def X_to_voigt(X: np.ndarray) -> np.ndarray:
    return X[..., ROWS, COLS] * VSCALE


def unit_rows(U: np.ndarray) -> np.ndarray:
    return U / np.maximum(np.linalg.norm(U, axis=-1, keepdims=True), 1e-300)


def dump_json(path: Path, obj) -> None:
    def default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    Path(path).write_text(json.dumps(obj, indent=2, default=default))
