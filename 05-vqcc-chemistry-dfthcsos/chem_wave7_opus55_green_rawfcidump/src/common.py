# Copyright 2026 chem_wave7_opus55_green_rawfcidump authors
# SPDX-License-Identifier: Apache-2.0
"""Constants, paths and the FeMoCo76o113e reference built from the raw official FCIDUMP.

The only numerical inputs of the whole pipeline are the two official files
``FeMoCo76o113e.fcidump`` and ``FeMoCo76o113e.fixed_shifts.npz``.  They are read with
Google's own (unmodified, read-only) loaders in ``verifiers/dfthcsos/scoreinfra`` after
their SHA-256 checks.

reference.npz (packed lower-pair coordinates, sqrt(2) off-diagonal weight, so that
Frobenius norms of symmetric (pq) x (rs) tensors equal Euclidean norms here):
  G      (P, P)  two-body target incl. the fixed S shift:  error_2 = ||V V^T - G||_F
  h      (N, N)  fixed part of h1_prime = H1_THC - eta/2 S + beta_1 I
  const  scalar  E_gap = const + (sum|lam| - sum lam) + 0.5 sum W^2
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np

N = 76
ETA = 113
E_UPPER = -22140.27335
E_GAP_FLOOR = 3.914898
LAMBDA_FLOOR = 49.0
THRESH = 0.020
I_IDX, J_IDX = np.tril_indices(N)
P = len(I_IDX)
SCALE = np.where(I_IDX == J_IDX, 1.0, np.sqrt(2.0))
PAIR = np.empty((N, N), np.int64)
PAIR[I_IDX, J_IDX] = np.arange(P)
PAIR[J_IDX, I_IDX] = np.arange(P)

FCIDUMP_SHA256 = "e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd"
FIXED_SHIFTS_SHA256 = "7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87"


def verifier_dir() -> Path:
    """Directory that contains the official ``dfthcsos`` package (env DFTHCSOS_VERIFIERS)."""
    env = os.environ.get("DFTHCSOS_VERIFIERS")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "data" / "official" / "verifiers"
        if (cand / "dfthcsos" / "verify.py").is_file():
            return cand
    raise FileNotFoundError("set DFTHCSOS_VERIFIERS to the official verifiers/ directory")


def official_modules():
    vd = verifier_dir()
    if str(vd) not in sys.path:
        sys.path.insert(0, str(vd))
    from dfthcsos.scoreinfra import reference as R  # noqa: E402
    from dfthcsos.scoreinfra import dfthc_math as D  # noqa: E402
    return R, D


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def build_reference(out: Path) -> Path:
    """Read the raw FCIDUMP + fixed shifts with the official loaders and write reference.npz."""
    R, D = official_modules()
    fcid = R.check_fcidump()
    assert sha256_file(fcid) == FCIDUMP_SHA256
    assert sha256_file(R.PACKAGED_FIXED_SHIFTS) == FIXED_SHIFTS_SHA256
    ref = R.load_reference(fcid)
    shifts = R.load_fixed_shifts()
    S = np.asarray(D.symmetric_from_lower(shifts["Hsym_lower"], N), dtype=np.float64)
    beta_1 = float(shifts["H1_I"]) - 0.5 * float(np.trace(S))
    tei = np.asarray(ref["tei"], dtype=np.float64)
    M = tei[I_IDX[:, None], J_IDX[:, None], I_IDX[None, :], J_IDX[None, :]]
    del tei
    diag = (I_IDX == J_IDX).astype(np.float64)
    Sp = S[I_IDX, J_IDX]
    shift = 0.5 * (np.outer(Sp, diag) + np.outer(diag, Sp))
    G = (M + shift) * SCALE[:, None] * SCALE[None, :]
    h1_thc = np.asarray(ref["h1_thc"], dtype=np.float64)
    h = h1_thc - 0.5 * ETA * S + beta_1 * np.eye(N)
    const = E_UPPER - float(ref["ecore"]) + ETA * beta_1
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, G=G, h=h, const=np.float64(const), S=S, beta_1=np.float64(beta_1),
             ecore=np.float64(ref["ecore"]), h1_thc=h1_thc,
             oei=np.asarray(ref["oei"], dtype=np.float64))
    return out


def load_reference(path) -> dict:
    path = Path(path)
    if not path.exists():
        build_reference(path)
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def pack(u: np.ndarray) -> np.ndarray:
    return u[..., I_IDX] * u[..., J_IDX] * SCALE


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


if __name__ == "__main__":
    import time
    t = time.time()
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "work" / "reference.npz"
    build_reference(out)
    print("built", out, sha256_file(out), f"{time.time()-t:.1f}s", flush=True)
