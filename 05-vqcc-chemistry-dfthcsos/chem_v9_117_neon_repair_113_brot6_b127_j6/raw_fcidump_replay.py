# SPDX-License-Identifier: Apache-2.0
"""Independent low-memory raw FCIDUMP streaming replay (< 180 MB RSS).

Streams FeMoCo76o113e.fcidump directly (after official check_fcidump SHA-256 verification),
builds float32 packed h2_lower (34 MB) + exact float64 oei & h1_thc WITHOUT allocating
the 267 MB (76,76,76,76) tensor, verifies zero discrepancy against M.npy, and evaluates
exact official error_2 (and error_1 when 1-body vectors are supplied).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from guard import WORK, peak

VERIFIER_ROOT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
if str(VERIFIER_ROOT) not in sys.path:
    sys.path.insert(0, str(VERIFIER_ROOT))

from dfthcsos.scoreinfra import dfthc_math as dm  # type: ignore
from dfthcsos.scoreinfra import reference as ref_mod  # type: ignore

N = 76
I_IDX, J_IDX = np.tril_indices(N)
SCALE = np.where(I_IDX == J_IDX, 1.0, np.sqrt(2.0))
D = len(I_IDX)


def stream_fcidump_lowmem() -> dict:
    """Stream official FeMoCo76o113e.fcidump into packed float32 h2_lower (34 MB), oei, h1_thc, ecore."""
    fcidump_path = ref_mod.check_fcidump()
    shifts = ref_mod.load_fixed_shifts()
    S_mat = dm.symmetric_from_lower(shifts["Hsym_lower"], N).astype(np.float64)
    beta_1 = float(shifts["H1_I"]) - 0.5 * float(np.trace(S_mat))

    oei = np.zeros((N, N), dtype=np.float64)
    h2_lower = np.zeros((D, D), dtype=np.float32)
    pair_idx = np.zeros((N + 1, N + 1), dtype=np.int32)
    pair_idx[I_IDX + 1, J_IDX + 1] = pair_idx[J_IDX + 1, I_IDX + 1] = np.arange(D, dtype=np.int32)
    ecore = 0.0
    n_two = 0

    with fcidump_path.open("rb") as fh:
        for line in fh:
            if b"&END" in line:
                break
        for line in fh:
            toks = line.split()
            if not toks:
                continue
            val = float(toks[0])
            i, j, k, l = int(toks[1]), int(toks[2]), int(toks[3]), int(toks[4])
            if k != 0 or l != 0:
                a = pair_idx[i, j]
                b = pair_idx[k, l]
                h2_lower[a, b] = h2_lower[b, a] = val
                n_two += 1
            elif i != 0 or j != 0:
                oei[i - 1, j - 1] = oei[j - 1, i - 1] = val
            else:
                ecore = val

    assert n_two == D * (D + 1) // 2, f"Expected {D*(D+1)//2} 2e records, got {n_two}"

    # Compute exact H1_THC[p, q] = oei[p, q] - 0.5 * sum_r tei[p, r, r, q] from float32 h2_lower
    # (matches reference.load_reference's exact float32 rounding before contraction!)
    p_map = pair_idx[1:, 1:]  # (N, N) -> [0..D-1]
    exch = np.zeros((N, N), dtype=np.float64)
    for r in range(N):
        # tei[p, r, r, q] = h2_lower[pair(p, r), pair(r, q)]
        idx_r = p_map[:, r]  # length N
        exch += h2_lower[np.ix_(idx_r, idx_r)].astype(np.float64)
    h1_thc = oei - 0.5 * exch

    return {
        "fcidump_path": str(fcidump_path),
        "fcidump_sha256": ref_mod.FCIDUMP_SHA256,
        "fixed_shifts_sha256": ref_mod.FIXED_SHIFTS_SHA256,
        "ecore": ecore,
        "electrons": ref_mod.ELECTRONS,
        "energy_upper": ref_mod.UPPER_ENERGY,
        "oei": oei,
        "h1_thc": h1_thc,
        "h2_lower_f32": h2_lower,
        "S": S_mat,
        "beta_1": beta_1,
        "n_two_records": n_two,
    }


def raw_replay_e2_and_check_M(
    fc_data: dict,
    words2: np.ndarray,
    tree_edges: np.ndarray,
    w_b_rho_c: np.ndarray,
    bits: int = 6,
    m_path: Path | None = None,
) -> dict:
    """Exact raw FCIDUMP tiled FP64 replay using unmodified official dfthc_math.reconstruct_u_vectors."""
    words2 = np.asarray(words2, dtype=np.int64)
    e = np.asarray(tree_edges, dtype=np.int64)
    w = np.asarray(w_b_rho_c, dtype=np.float64)
    r, b, c = w.shape
    assert words2.shape == (r * b, N - 1)
    assert words2.min() >= 0 and words2.max() < (1 << bits)

    # Official unmodified decoder!
    v = dm.reconstruct_u_vectors(words2 / (1 << (bits - 1)), e)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    u = v.reshape(r, b, N)

    # Build packed Y = sum_b w_{r,b,c} proj(u_{r,b}) of shape (R*C, D)
    P = np.empty((r, b, D), dtype=np.float64)
    for j in range(r):
        uj = u[j]
        P[j] = uj[:, I_IDX] * uj[:, J_IDX] * SCALE
    Y = np.einsum("rbc,rbd->rcd", w, P).reshape(-1, D)
    del P

    S_vec = fc_data["S"][I_IDX, J_IDX] * SCALE
    raw = fc_data["h2_lower_f32"]
    diag = np.flatnonzero(I_IDX == J_IDX)
    m_ref = np.load(m_path, mmap_mode="r") if m_path is not None else None
    max_M_diff = 0.0
    loss = 0.0
    for j0 in range(0, D, 64):
        j1 = min(D, j0 + 64)
        h = raw[j0:j1].astype(np.float64)
        h *= SCALE[j0:j1, None]
        h *= SCALE[None, :]
        for k in diag:
            if j0 <= k < j1:
                h[k - j0] += 0.5 * S_vec
            h[:, k] += 0.5 * S_vec[j0:j1]
        if m_ref is not None:
            max_M_diff = max(max_M_diff, float(np.max(np.abs(h - m_ref[j0:j1]))))
        h -= Y[:, j0:j1].T @ Y
        loss += float(np.vdot(h, h))
    e2_mHa = float(1000.0 * np.sqrt(max(0.0, loss)))
    return {
        "raw_fcidump_e2_mHa": e2_mHa,
        "max_abs_diff_vs_M_npy": max_M_diff,
        "fcidump_sha256": fc_data["fcidump_sha256"],
        "n_two_records": fc_data["n_two_records"],
    }


def build_h1_prime_from_decoded(
    fc_data: dict,
    u_two: np.ndarray,
    w_b_rho_c: np.ndarray,
    W_rho_c: np.ndarray,
) -> np.ndarray:
    """Build exact official h1_prime using unmodified dfthc_math.reconstruct_x and build_h1_prime."""
    X = dm.reconstruct_x(u_two, w_b_rho_c)
    X = np.tril(X) + np.swapaxes(np.tril(X, k=-1), -1, -2)
    return dm.build_h1_prime(
        fc_data["h1_thc"],
        fc_data["S"],
        fc_data["beta_1"],
        fc_data["electrons"],
        W_rho_c,
        X,
    )
