# SPDX-License-Identifier: Apache-2.0
"""Packed-space FeMoCo76o113e tensors and metrics, built from the two official inputs.

Symmetric matrices are stored as 2926-vectors with off-diagonals scaled by sqrt(2), so
Frobenius inner products are ordinary dot products. The two-body residual is then
    error_2 = || Y^T Y - M ||_F,   Y_(rho c) = sum_b w_(rho b c) pack(u_b u_b^T).
"""
import guard  # noqa: F401  (must precede numpy)

import json

import numpy as np
from dfthcsos.scoreinfra import dfthc_math as dm
from dfthcsos.scoreinfra import reference as ref
from scipy.optimize import linear_sum_assignment

N = 76
ROWS, COLS = np.tril_indices(N)
FAC = np.sqrt(2.0 - (ROWS == COLS))
DIM = len(FAC)
WORK = guard.WORK


def pack(x):
    return x[..., ROWS, COLS] * FAC


def unpack(v):
    m = np.zeros(v.shape[:-1] + (N, N), dtype=v.dtype)
    m[..., ROWS, COLS] = m[..., COLS, ROWS] = v / FAC.astype(v.dtype)
    return m


def shifts():
    """(S, beta_1) exactly as verify.native_inputs derives them."""
    fixed = ref.load_fixed_shifts()
    S = np.asarray(dm.symmetric_from_lower(fixed["Hsym_lower"], N), dtype=np.float64)
    return S, float(fixed["H1_I"]) - 0.5 * float(np.trace(S))


def build():
    """Write M, its eigenpairs, and the one-body base matrix to work/."""
    t = ref.load_reference(ref.check_fcidump())
    S, beta = shifts()
    tei = np.asarray(t["tei"], dtype=np.float64)
    h1 = np.asarray(t["oei"], np.float64) - 0.5 * np.einsum("prrq->pq", tei)
    base = h1 - 0.5 * t["electrons"] * S + beta * np.eye(N)
    M = tei[ROWS, COLS][:, ROWS, COLS] * FAC * FAC[:, None]
    asym = float(abs(M - M.T).max())
    s, eye = pack(S), pack(np.eye(N))
    M += 0.5 * (np.outer(s, eye) + np.outer(eye, s))
    ecore = float(t["ecore"])
    electrons = int(t["electrons"])
    del tei, t
    d, p = np.linalg.eigh(M)
    order = np.argsort(d)[::-1]
    np.save(WORK / "M.npy", M)
    np.save(WORK / "M32.npy", M.astype(np.float32))
    np.save(WORK / "eigval.npy", d[order])
    np.save(WORK / "eigvec32.npy", p[:, order].astype(np.float32))
    np.save(WORK / "base.npy", base)
    meta = dict(ecore=ecore, electrons=electrons, beta_1=beta, energy_upper=float(ref.UPPER_ENERGY),
                M_norm=float(np.linalg.norm(M)), asymmetry=asym)
    (WORK / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


class Ref:
    def __init__(self, dtype=np.float64):
        self.M = np.load(WORK / ("M.npy" if dtype == np.float64 else "M32.npy"))
        self.base = np.load(WORK / "base.npy")
        self.meta = json.loads((WORK / "meta.json").read_text())
        self.g0 = self.meta["energy_upper"] - self.meta["ecore"] + self.meta["electrons"] * self.meta["beta_1"]


def unit(u):
    return u / np.linalg.norm(u, axis=-1, keepdims=True)


def projectors(u):
    return u[..., ROWS] * u[..., COLS] * FAC.astype(u.dtype)


def make_y(u, w):
    """(R*C, 2926) stacked factors from unit rows u (R,B,N) and weights w (R,B,C)."""
    return np.concatenate([w[r].T @ projectors(u[r]) for r in range(len(u))])


def one_body(R, y, W):
    return R.base - unpack(W.ravel() @ y)


def rows_error(h, rows):
    ev, vec = np.linalg.eigh(h)
    rows = unit(rows)
    i, j = linear_sum_assignment(-abs(rows @ vec))
    val = np.empty_like(ev)
    val[i] = ev[j]
    return float(np.linalg.norm(rows.T @ (rows * val[:, None]) - h))


def metrics(R, u, w, W, rows=None, e2=None):
    """Fast float64 equivalent of dfthc_math.evaluate_dfthc_vectors."""
    y = make_y(unit(np.asarray(u, float)), np.asarray(w, float))
    h = one_body(R, y, W)
    ev = np.linalg.eigvalsh(h)
    l1 = abs(ev).sum()
    lam = l1 + dm.lambda_h2(w, W)
    gap = R.g0 + l1 - ev.sum() + 0.5 * np.sum(W**2)
    if e2 is None:
        e2 = float(np.linalg.norm(y.T @ y - R.M))
    return dict(error_1=rows_error(h, rows) if rows is not None else 0.0, error_2=e2, Lambda=float(lam),
                lambda_h1=float(l1), E_gap=float(gap), lambda_eff=float(np.sqrt(gap * (2 * lam - gap))))


def decode(words, edges, brot):
    return dm.reconstruct_u_vectors(np.asarray(words) / (1 << (brot - 1)), edges)


def angles_of(u, edges):
    """Continuous tree angles (radians) of unit rows: exact inverse of the ordered Givens tree.

    Undo the rotations last to first. The child is folded into its parent as a
    nonnegative radius unless it is the parent's first rotation to be applied last.
    """
    v = np.array(u, dtype=float)
    th = np.zeros((len(v), len(edges)))
    for k in range(len(edges) - 1, -1, -1):
        p, c = edges[k]
        rad = np.hypot(v[:, p], v[:, c])
        th[:, k] = np.arctan2(v[:, c], v[:, p])
        v[:, p], v[:, c] = rad, 0.0
    neg = v[:, 0] < 0
    th[neg, 0] += np.pi
    return th


def amplitudes(u, edges):
    """a_k: amplitude entering rotation k. d(u)/d(theta_k) has norm a_k and the columns are orthogonal."""
    mass = np.array(u, dtype=float) ** 2
    out = np.zeros((len(mass), len(edges)))
    for k in range(len(edges) - 1, -1, -1):
        p, c = edges[k]
        mass[:, p] += mass[:, c]
        mass[:, c] = 0.0
        out[:, k] = mass[:, p]
    return np.sqrt(out)


def split_depth(edges):
    """Number of rotations each orbital's amplitude passes through (binary-tree leaf depth)."""
    depth = np.zeros(N, int)
    for p, c in edges:
        depth[p] += 1
        depth[c] = depth[p]
    return depth


def load_table(path):
    """A quantized table: words, weights, native offsets W, tree, brot, decoded rows."""
    f = np.load(path)
    w = np.asarray(f["W"], np.float64)
    W = np.asarray(f["H2_I"], np.float64) - w.sum(1)
    words = np.asarray(f["angle_words"])
    edges = np.asarray(f["tree_edges"])
    brot = int(f["brot"]) if "brot" in f.files else int(np.ceil(np.log2(words.max() + 1)))
    rows = decode(words, edges, brot)
    return dict(words=words, w=w, W=W, edges=edges, brot=brot, one=rows[:N],
                u=rows[N:].reshape(w.shape[0], w.shape[1], N), shape=w.shape)


def official(tab):
    """The unmodified dfthc_math.evaluate_dfthc_angle_words on a table dict."""
    S, beta = shifts()
    t = ref.load_reference(ref.check_fcidump())
    return dm.evaluate_dfthc_angle_words(tab["words"], tab["w"], tab["W"], S, beta, t, brot=tab["brot"],
                                         tree_edges=tab["edges"], energy_upper=ref.UPPER_ENERGY)


SIB = guard.ROOT.parent
TABLES = {
    "guarded": SIB / "chem_astra_wave10_depth3_fullxor" / "B" / "guarded.npz",
    "cold43": SIB / "chem_astra_wave10_cold_brot7_admm" / "work" / "clean160-best.npz",
    "cold43_c45": SIB / "chem_astra_wave10_cold_brot7_admm" / "work" / "fin45-joint.npz",
    "cold43_b170": SIB / "chem_astra_wave10_cold_brot7_admm" / "work" / "reheat170-joint.npz",
    "cold43_b200": SIB / "chem_astra_wave10_cold_brot7_admm" / "work" / "b1-joint.npz",
}

if __name__ == "__main__":
    print(build())
