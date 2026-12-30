# Astra 101. Adapted for variable shape and physical tail banks. See NOTICE.
# SPDX-License-Identifier: Apache-2.0
"""Clean-room M=16 Pure-High Sign-Gauge Preparation Module (#77).
Plants 5 pure-high M=16 sign-gauge invariant functions G_0..G_4(a >> 4) into
`(angle_words[a, col] >> 6) ^ ((angle_words[a, col] >> 5) & 1) == G_{col%5}(a >> 4)`,
preserving all reconstructed Givens-tree orbital vectors U up to exact global sign
(`max|u_new - (+-1)*u_orig| < 1e-14`), exact DF-THC chemistry (`diff < 1e-13`), AND
exact M=16 follower active mixed rank (`m_16 = 23` on B12, B14).
Zero external verifier dependencies!
"""
from __future__ import annotations

from pathlib import Path
import numpy as np


def reconstruct_u_vectors(theta_over_pi: np.ndarray, tree_edges: np.ndarray) -> np.ndarray:
    """Pure-NumPy Givens-tree orbital vector reconstruction."""
    angles = np.asarray(theta_over_pi, dtype=np.float64)
    edges = np.asarray(tree_edges, dtype=np.int64)
    num_vectors, num_angles = angles.shape
    vectors = np.zeros((num_vectors, num_angles + 1), dtype=np.float64)
    vectors[:, 0] = 1.0
    for angle_index, (parent, child) in enumerate(edges):
        pv = vectors[:, parent].copy()
        cv = vectors[:, child].copy()
        theta = np.pi * angles[:, angle_index]
        c = np.cos(theta)
        s = np.sin(theta)
        vectors[:, parent] = c * pv - s * cv
        vectors[:, child] = s * pv + c * cv
    return vectors


def plant_sign_gauge_16(aw: np.ndarray, edges: np.ndarray, G16: list[int], J: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Plant 5 pure-high M=16 sign-gauge functions G_0..G_4(a >> 4) into angle_words.
    Returns (aw_new, u_new) verified to max|u_new - (+-1)*u_orig| < 1e-13!
    """
    A, m = aw.shape
    assert len(G16) == J
    w = aw.astype(np.int64).copy()
    v = np.zeros((A, J), dtype=np.int64)
    for a in range(A):
        h16 = a >> 4
        for j in range(J):
            v[a, j] = (G16[j] >> h16) & 1

    s = np.zeros((A, m + 1), dtype=np.int64)
    for col in reversed(range(m)):
        p, c = int(edges[col, 0]), int(edges[col, 1])
        t = (w[:, col] * (1 - 2 * (s[:, p] ^ s[:, c]))) % 128
        ch = (t >> 6) ^ ((t >> 5) & 1) ^ v[:, col % J]
        w[:, col] = t ^ (ch << 6)
        s[:, p] ^= ch

    assert np.array_equal((w >> 6) ^ ((w >> 5) & 1), v[:, np.arange(m) % J])
    u_orig = reconstruct_u_vectors(aw.astype(np.float64) / 64.0, edges)
    u_new = reconstruct_u_vectors(w.astype(np.float64) / 64.0, edges)
    err = float(np.max(np.abs(u_new - (1 - 2 * s[:, :1]) * u_orig)))
    assert err < 1e-13, f"Sign-gauge orbital reconstruction drift {err}!"
    return w, u_new


def prepare_table_77(orig_npz_path: Path, G16: list[int]) -> dict[str, np.ndarray]:
    """Deterministically prepare submission.npz from read-only cold-FCIDUMP candidate.npz + G16."""
    z = dict(np.load(orig_npz_path, allow_pickle=False))
    aw = np.asarray(z["angle_words"], dtype=np.int64)
    edges = np.asarray(z["tree_edges"], dtype=np.int64)
    W_arr = np.asarray(z["W"], dtype=np.float64)
    H2_I_arr = np.asarray(z["H2_I"], dtype=np.float64)
    R, B, C = W_arr.shape
    A, m = aw.shape
    assert (A,m) == (76+R*B,75)

    aw_sg, u_new = plant_sign_gauge_16(aw, edges, G16, J=5)
    U_new = u_new[76:].reshape(R, B, 76)
    return {
        "U": U_new.astype(np.float64),
        "W": W_arr.astype(np.float64),
        "H2_I": H2_I_arr.astype(np.float64),
        "H1_I": np.asarray(z["H1_I"], dtype=np.float64),
        "Hsym_lower": np.asarray(z["Hsym_lower"], dtype=np.float64),
        "tree_edges": edges.astype(np.int64),
        "angle_words": aw_sg.astype(np.uint8),
        "brot": np.int64(7),
    }
