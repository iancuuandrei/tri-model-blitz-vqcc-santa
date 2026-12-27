# SPDX-License-Identifier: Apache-2.0
"""FeMoCo search in the Frobenius-isometric lower-triangular AO pair basis."""

import os
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra import reference as ref
from dfthcsos.scoreinfra.dfthc_math import symmetric_from_lower, reconstruct_u_vectors

HERE = Path(__file__).resolve().parent
SAMPLE = Path(
    os.environ.get("SAMPLE", HERE.parents[1] / "data/official/sample_submission/dfthcsos")
)
N = ref.ORBITALS
P, Q = np.tril_indices(N)
D = np.where(P == Q, 1.0, np.sqrt(2.0))


def pack(x):
    return x[..., P, Q] * D


def unpack(x):
    out = np.empty(x.shape[:-1] + (N, N))
    out[..., P, Q] = out[..., Q, P] = x / D
    return out


def normalize(u):
    return u / np.linalg.norm(u, axis=-1, keepdims=True)


def get_reference():
    f = HERE / ".cache" / (ref.FCIDUMP_SHA256 + ".npz")
    fixed = ref.load_fixed_shifts()
    s = symmetric_from_lower(fixed["Hsym_lower"], N).astype(float)
    beta = float(fixed["H1_I"]) - np.trace(s) * 0.5
    if not f.exists():
        r = ref.load_reference(ref.check_fcidump())
        h0 = r["h1_thc"] - r["electrons"] * 0.5 * s + np.eye(N) * beta
        t = r["tei"][P[:, None], Q[:, None], P, Q] * D[:, None] * D
        shift = np.outer(pack(s), pack(np.eye(N)))
        t += (shift + shift.T) * 0.5
        g0 = ref.UPPER_ENERGY - r["ecore"] + r["electrons"] * beta
        f.parent.mkdir(exist_ok=True)
        np.savez(f, target=t, h0=h0, g0=g0)
    with np.load(f) as contents:
        return contents["target"], contents["h0"], float(contents["g0"])


def load_sample():
    with np.load(SAMPLE / "submission.npz") as data:
        return (
            normalize(data["U"].astype(float)),
            data["W"].astype(float),
            data["H2_I"].astype(float),
            data["tree_edges"],
        )


def encode(u, edges, bits, signed=False):
    v = u.astype(float).reshape(-1, N).copy()
    words = np.empty((len(v), N - 1), dtype=np.int64)
    for k in reversed(range(N - 1)):
        a, b = edges[k]
        x, y = v[:, a], v[:, b]
        sg = np.where(x < 0.0, -1.0, 1.0) if signed else 1.0
        angle = np.arctan2(y * sg, x * sg)
        words[:, k] = np.rint((2 ** (bits - 1) / np.pi) * angle).astype(np.int64) % (1 << bits)
        v[:, a] = sg * np.hypot(x, y)
    return words


def decode(words, edges, bits):
    return reconstruct_u_vectors(words / (1 << (bits - 1)), edges)


def projectors(u):
    return (u[..., P] * u[..., Q]) * D


def factors(u, w):
    return (w.swapaxes(1, 2) @ projectors(u)).reshape(-1, len(P))


def approx_error(t, u, w):
    x = factors(u, w)
    return np.linalg.norm(x.T @ x - t)


def energy(h0, g0, u, w, h):
    offset = h - w.sum(1)
    coeff = (w @ offset[..., None]).reshape(-1)
    a = u.reshape(-1, N)
    mat = h0 - a.T @ (a * coeff[:, None])
    e, v = np.linalg.eigh(mat)
    gap = g0 + abs(e).sum() - e.sum() + 0.5 * np.square(offset).sum()
    lam = abs(e).sum() + 0.25 * np.square(abs(w).sum(1) + abs(h)).sum()
    return float(gap), float(lam), e, v.T


def summary(t, h0, g0, u, w, h, tree, bits, words=None):
    if words is None:
        words = encode(u, tree, bits)
    dec = decode(words, tree, bits).reshape(u.shape)
    gap, lam, e, v = energy(h0, g0, dec, w, h)
    one = encode(v, tree, bits)
    a = decode(one, tree, bits)
    e1 = np.linalg.norm(a.T @ (a * e[:, None]) - v.T @ (v * e[:, None]))
    e2 = approx_error(t, dec, w)
    print(
        "shape",
        w.shape,
        "bits",
        bits,
        "eps1/2",
        round(e1, 8),
        round(e2, 8),
        "g",
        round(gap, 7),
        "L",
        round(lam, 6),
        "eff",
        round(np.sqrt(abs(gap * (2 * lam - gap))), 5),
        flush=True,
    )


if __name__ == "__main__":
    import time

    start = time.time()
    t, h0, g0 = get_reference()
    u, w, h, tree = load_sample()
    print("cache time", time.time() - start, "g0", g0, "norm", np.linalg.norm(t))
    print("unrounded", approx_error(t, u, w), energy(h0, g0, u, w, h)[:2], flush=True)
    words = np.load(SAMPLE / "submission.npz")["angle_words"][N:]
    for bits in (12, 11, 10, 9, 8, 7):
        start = time.time()
        summary(t, h0, g0, u, w, h, tree, bits)
        print("elapsed", time.time() - start, flush=True)
    summary(t, h0, g0, u, w, h, tree, 12, words)
    print(
        "row norm quantiles min per group",
        np.quantile(np.linalg.norm(w, axis=2).min(1), [0, 0.25, 0.5, 0.75, 1]),
    )
    print("R leverage", np.sort(np.linalg.norm(w, axis=(1, 2))))
