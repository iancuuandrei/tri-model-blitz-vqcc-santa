"""Shared lightweight tools for the FeMoCo76o113e DF-THC capacity research.

CPU only, <= 2 BLAS threads, peak RAM well under 600 MB.

M_pack convention (identical to the verifier's error_2, see dfthc_math.evaluate_dfthc_vectors):
    T[p,q,r,s] = (pq|rs) + (S_pq d_rs + d_pq S_rs)/2          (N^4 chemist tensor)
    pair(p,q)  = p(p+1)/2 + q,  p >= q                        (row-major lower triangle)
    M_pack[i,j] = c_i c_j T[pair_i, pair_j],  c = 1 (p==q) or sqrt(2) (p!=q)
so that ||T||_F (all N^4 entries) == ||M_pack||_F, and
    X (x) X  <->  x x^T,  x = pack(X),  pack(u u^T)[pair(p,q)] = c_pq u_p u_q,
    <pack(u u^T), pack(v v^T)> = (u.v)^2.
The model of the verifier is  M_approx = sum_rho P_rho^T G_rho P_rho,  G_rho = w_rho w_rho^T (B x B, rank <= C).
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                      # 04-google-quantum-vqcc
OFFICIAL = ROOT / "data" / "official" / "verifiers" / "dfthcsos"
FCIDUMP = OFFICIAL / "FeMoCo76o113e.fcidump"
FIXED_SHIFTS = OFFICIAL / "FeMoCo76o113e.fixed_shifts.npz"
CACHE = HERE / "cache"
CACHE.mkdir(exist_ok=True)

N = 76
NPAIR = N * (N + 1) // 2                     # 2926
ELECTRONS = 113
UPPER_ENERGY = -22140.27335
FCIDUMP_SHA256 = "e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd"
FIXED_SHIFTS_SHA256 = "7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87"

TRIL_P, TRIL_Q = np.tril_indices(N)          # row-major lower triangle == pair index order
PAIR_SCALE = np.where(TRIL_P == TRIL_Q, 1.0, np.sqrt(2.0))
DIAG_PAIRS = np.flatnonzero(TRIL_P == TRIL_Q)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def symmetric_from_lower(lower: np.ndarray, n: int = N) -> np.ndarray:
    """Verbatim semantics of dfthc_math.symmetric_from_lower (float32 rounding kept)."""
    m = np.zeros((n, n), dtype=np.float32)
    r, c = np.tril_indices(n)
    m[r, c] = np.asarray(lower).astype(np.float32)
    return m + m.T - np.diag(np.diag(m))


def parse_fcidump_fast(path: Path = FCIDUMP):
    """Vectorised re-implementation of reference.load_reference (same float32 rounding of the ERIs).

    Returns (h2_lower float32 (2926,2926), oei float64 (76,76), ecore).  The official parser assigns
    h2_lower[pair(a,b), pair(c,d)] for a Mulliken line 'coef a b c d'; its eightfold canonicalisation
    never changes the unordered pair {pair(a,b), pair(c,d)}, so the vectorised assignment is identical.
    """
    assert sha256_file(path) == FCIDUMP_SHA256, "FCIDUMP checksum mismatch"
    h2 = np.zeros((NPAIR, NPAIR), dtype=np.float32)
    oei = np.zeros((N, N))
    ecore = 0.0
    with open(path, "r", encoding="utf-8") as fh:
        line = fh.readline()
        assert line.strip().startswith("&FCI")
        while not line.strip().endswith("&END"):
            line = fh.readline()
        while True:
            block = np.loadtxt(fh, max_rows=400_000, ndmin=2)
            if block.size == 0:
                break
            coef = block[:, 0]
            idx = block[:, 1:5].astype(np.int64)
            nz = (idx != 0).sum(axis=1)
            two = nz == 4
            a, b, c, d = (idx[two] - 1).T
            ii = np.maximum(a, b) * (np.maximum(a, b) + 1) // 2 + np.minimum(a, b)
            jj = np.maximum(c, d) * (np.maximum(c, d) + 1) // 2 + np.minimum(c, d)
            v = coef[two].astype(np.float32)
            h2[ii, jj] = v
            h2[jj, ii] = v
            one = nz == 2
            for row, cf in zip(idx[one], coef[one]):
                i, j = sorted(int(t) - 1 for t in row if t != 0)
                oei[i, j] = cf
                oei[j, i] = cf
            for cf in coef[nz == 0]:
                ecore = float(cf)
            if block.shape[0] < 400_000:
                break
    return h2, oei, ecore


def load_fixed_shift():
    raw = FIXED_SHIFTS.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == FIXED_SHIFTS_SHA256
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        h1_i = float(np.array(z["H1_I"]).reshape(()))
        s = symmetric_from_lower(np.array(z["Hsym_lower"])).astype(np.float64)
    beta_1 = h1_i - 0.5 * float(np.trace(s))
    return s, beta_1


def build_mpack(force: bool = False) -> np.ndarray:
    """M_pack (2926 x 2926, float64) from the official FCIDUMP + fixed shift; cached on disk."""
    f = CACHE / "M_pack.npy"
    if f.exists() and not force:
        return np.load(f)
    t0 = time.time()
    h2, oei, ecore = parse_fcidump_fast()
    s, beta_1 = load_fixed_shift()
    m = h2.astype(np.float64)
    del h2
    s_pack = s[TRIL_P, TRIL_Q]
    m[:, DIAG_PAIRS] += 0.5 * s_pack[:, None]
    m[DIAG_PAIRS, :] += 0.5 * s_pack[None, :]
    m *= PAIR_SCALE[:, None]
    m *= PAIR_SCALE[None, :]
    np.save(f, m)
    np.savez(CACHE / "one_body.npz", oei=oei, ecore=ecore, S=s, beta_1=beta_1)
    print(f"[build_mpack] built in {time.time() - t0:.1f}s  ||M||_F = {np.linalg.norm(m):.12f}")
    return m


def eig_mpack(m: np.ndarray | None = None):
    """Eigen-decomposition of M_pack (ascending eigenvalues), cached (vectors as float32)."""
    fv, fw = CACHE / "M_eigvec32.npy", CACHE / "M_eigval.npy"
    if fv.exists() and fw.exists():
        return np.load(fw), np.load(fv)
    if m is None:
        m = build_mpack()
    w, v = np.linalg.eigh(m)
    np.save(fw, w)
    np.save(fv, v.astype(np.float32))
    return w, v.astype(np.float32)


def pack(u: np.ndarray) -> np.ndarray:
    """Rows u (..., 76) -> packed rank-one projectors (..., 2926) (rows are normalised first)."""
    u = np.asarray(u, dtype=np.float64)
    u = u / np.linalg.norm(u, axis=-1, keepdims=True)
    return u[..., TRIL_P] * u[..., TRIL_Q] * PAIR_SCALE


def unit(u: np.ndarray) -> np.ndarray:
    u = np.asarray(u, dtype=np.float64)
    return u / np.linalg.norm(u, axis=-1, keepdims=True)


def model_matrix(u: np.ndarray, w: np.ndarray) -> np.ndarray:
    """M_approx = sum_rho (w_rho^T P_rho)^T (w_rho^T P_rho); u (R,B,76), w (R,B,C)."""
    out = np.zeros((NPAIR, NPAIR))
    for r in range(u.shape[0]):
        y = w[r].T @ pack(u[r])               # (C, 2926)
        out += y.T @ y
    return out


def e2_of(m: np.ndarray, u: np.ndarray, w: np.ndarray) -> float:
    """||M - M_approx||_F in Hartree (== verifier error_2 for exact vectors)."""
    return float(np.linalg.norm(m - model_matrix(u, w)))


def reconstruct_u_vectors(theta_over_pi: np.ndarray, tree_edges: np.ndarray) -> np.ndarray:
    """Verbatim dfthc_math.reconstruct_u_vectors."""
    angles = np.asarray(theta_over_pi, dtype=np.float64)
    edges = np.asarray(tree_edges, dtype=np.int64)
    nv, na = angles.shape
    vec = np.zeros((nv, na + 1))
    vec[:, 0] = 1.0
    for k, (parent, child) in enumerate(edges):
        pv = vec[:, parent].copy()
        cv = vec[:, child].copy()
        th = np.pi * angles[:, k]
        c, s = np.cos(th), np.sin(th)
        vec[:, parent] = c * pv - s * cv
        vec[:, child] = s * pv + c * cv
    return vec


def angles_from_vectors(u: np.ndarray, tree_edges: np.ndarray) -> np.ndarray:
    """Inverse of reconstruct_u_vectors: theta (radians), shape (n, N-1), for unit rows u.

    Processing the edges in reverse, the pair (parent, child) is un-rotated so that the child
    amplitude returns to zero:  theta = atan2(child, parent)  (parent amplitude becomes the signed
    radius; a negative radius is absorbed by theta -> theta + pi at the root only, harmless for u u^T).
    """
    v = unit(u).copy()
    edges = np.asarray(tree_edges, dtype=np.int64)
    th = np.zeros((v.shape[0], edges.shape[0]))
    for k in range(edges.shape[0] - 1, -1, -1):
        parent, child = edges[k]
        a, b = v[:, parent].copy(), v[:, child].copy()
        t = np.arctan2(b, a)
        th[:, k] = t
        v[:, parent] = np.cos(t) * a + np.sin(t) * b
        v[:, child] = 0.0
    return th


def dump_json(path: Path, obj) -> None:
    def default(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    Path(path).write_text(json.dumps(obj, indent=1, default=default), encoding="utf-8")
