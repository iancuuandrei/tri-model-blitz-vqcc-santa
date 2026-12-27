# SPDX-License-Identifier: Apache-2.0
"""Isometric packed-pair representation and integer rotations for FeMoCo."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from audit_data import HERE, SAMPLE, CACHE

N = 76
GOOGLE = 3355599588.3155375
UPPER = -22140.27335
I, J = np.tril_indices(N)
D = len(I)
SCALE = np.where(I == J, 1., np.sqrt(2.))


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def unit(u):
    return u / np.linalg.norm(u, axis=-1, keepdims=True)


def pack(a):
    return a[..., I, J] * SCALE


def unpack(a):
    x = np.empty(a.shape[:-1] + (N, N), dtype=a.dtype)
    x[..., I, J] = x[..., J, I] = a / SCALE
    return x


def phi(u):
    u = unit(u)
    return u[..., I] * u[..., J] * SCALE


def factors(u, w):
    return w.swapaxes(1, 2) @ phi(u)


def err(x, h):
    y = x.reshape(-1, D)
    return float(np.linalg.norm(y.T @ y - h))


def encode(u, edges, bits):
    # Reverse the rotations. A half-turn can instead change the signed
    # amplitude passed up to the parent. The root sign drops out of uu^T.
    z = u.copy().reshape(-1, N)
    scale = 1 << (bits - 1)
    result = np.empty((len(z), N - 1), dtype=np.int64)
    for k in reversed(range(N - 1)):
        p, q = edges[k]
        a, b = z[:, p].copy(), z[:, q].copy()
        t = np.rint(np.arctan2(b, a) * (scale / np.pi)).astype(np.int64)
        result[:, k] = t % scale
        z[:, p] = np.where(t & scale, -1, 1) * np.hypot(a, b)
    return result.reshape(u.shape[:-1] + (N - 1,))


def decode(words, edges, bits, amplitude=False):
    a = words * (np.pi / (1 << (bits - 1)))
    c, s = np.cos(a), np.sin(a)
    out = np.zeros(a.shape[:-1] + (N,))
    out[..., 0] = 1.
    amp = np.empty_like(a) if amplitude else None
    for k, (p, q) in enumerate(edges):
        parent = out[..., p].copy()
        if amplitude:
            amp[..., k] = parent
        out[..., p] = parent * c[..., k]
        out[..., q] = parent * s[..., k]
    return (out, amp) if amplitude else out


def match(h, u):
    val, v = np.linalg.eigh(h)
    ri, ci = linear_sum_assignment(-np.abs(u @ v))
    lam = np.empty_like(val)
    lam[ri] = val[ci]
    return lam, (u.T * lam) @ u - h


class Reference:
    def __init__(self):
        with np.load(CACHE / "femoco_ref_cache.npz") as d:
            self.h = d["H2_mat"]
            assert np.array_equal(I, d["rows"]) and np.array_equal(J, d["cols"])
            np.testing.assert_allclose(SCALE, d["scale_pair"], atol=1e-14)
            self.base = pack(d["h1_thc"] - 0.5 * int(d["electrons"]) * d["S"]
                             + float(d["beta_1"]) * np.eye(N))
            self.g0 = float(UPPER - float(d["ecore"]) + int(d["electrons"]) * float(d["beta_1"]))
            self.shifts = {k: d[k] for k in ("H1_I", "Hsym_lower")}
        with np.load(SAMPLE) as f:
            self.edges = f["tree_edges"].astype(int)

    def one(self, x, off):
        return unpack(self.base - off.ravel() @ x.reshape(-1, D))

    def metrics(self, x, w, off, one=None):
        h = self.one(x, off)
        ev = np.linalg.eigvalsh(h)
        gap = self.g0 + 0.5 * np.sum(off**2) + np.sum(np.abs(ev) - ev)
        lam = np.abs(ev).sum() + 0.25 * np.sum((np.abs(w).sum(1) + np.abs(off + w.sum(1)))**2)
        out = dict(error_2=err(x, self.h), E_gap=float(gap), Lambda=float(lam),
                   lambda_eff=float(np.sqrt(gap * (2 * lam - gap))) if 0 < gap < 2 * lam else None)
        if one is not None:
            out["error_1"] = float(np.linalg.norm(match(h, one)[1]))
        return out


def seed(source, ref):
    paths = {"sample": SAMPLE, "refined": HERE.parent / "island_astra_v2_sparseframe/refined.npz",
             "rank34": HERE.parent / "island_astra_v2_sparseframe/rank_34_0.npz",
             "c24": HERE.parent / "island_astra_v2_qubitcliff/ready24.npz",
             "c26": HERE.parent / "island_astra_v2_qubitcliff/ready26.npz"}
    with np.load(paths[source]) as f:
        assert np.array_equal(ref.edges, f["tree_edges"])
        w = f["W"].astype(float)
        off = f["H2_I"].astype(float) - w.sum(1)
        if source == "sample":
            u = unit(f["U"].astype(float))
            words = encode(u, ref.edges, 10)
        else:
            words = f["angle_words"][N:].reshape(*w.shape[:2], -1).astype(int)
            u = decode(words, ref.edges, 10)
        return u, w, off, words


def project(p, target, center=None, reg=1.e-7):
    # Minimize ||P^T w - X^T||^2 + reg ||w - center||^2.
    g = p @ p.swapaxes(-1, -2)
    b = p @ target.swapaxes(-1, -2)
    if center is not None:
        b += reg * center
    return np.linalg.solve(g + reg * np.eye(p.shape[1]), b)
