"""DFTHC coefficients in the spin-free E_pq E_rs convention of arXiv:2610.23832v2."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

N, ETA, E_UPPER, LIMIT = 76, 113, -22140.27335, .020
I = np.eye(N)
P, Q = np.triu_indices(N)
D = len(P)
MULT = np.where(P == Q, 1., np.sqrt(2.))


def pack(a):
    """Frobenius isometry on symmetric matrices, including off-diagonal multiplicity."""
    return a[..., P, Q] * MULT


def unpack(x):
    a = np.empty((*x.shape[:-1], N, N))
    a[..., P, Q] = a[..., Q, P] = x / MULT
    return a


def shift(S):
    v = np.outer(pack(S), pack(I))
    return (v + v.T) * .5


@dataclass
class Factors:
    u: np.ndarray  # [R,B,N]
    w: np.ndarray  # [R,C,B]
    W: np.ndarray  # [R,C], before adding sum(w)

    @property
    def ranks(self):
        r, c, b = self.w.shape
        return r, b, c

    def matrices(self):
        return (self.w @ pack(self.u[..., :, None] * self.u[..., None, :])).reshape(-1, D)

    def validate(self):
        r, b, c = self.ranks
        if min(r, b, c) < 1 or self.u.shape != (r, b, N) or self.W.shape != (r, c):
            raise ValueError("Expected u[R,B,76], w[R,C,B], W[R,C]")
        if (not all(np.isfinite(a).all() for a in (self.u, self.w, self.W)) or
                np.max(abs(np.linalg.norm(self.u, axis=-1)-1)) > 1e-8):
            raise ValueError("Need finite coefficients and unit vectors")


@dataclass
class Problem:
    h1: np.ndarray
    h2: np.ndarray  # unshifted, isometric pair basis
    S0: np.ndarray
    beta1_0: float
    core: float = 0.

    def __post_init__(self):
        for a, n in [(self.h1, N), (self.h2, D), (self.S0, N)]:
            if a.shape != (n, n) or not np.isfinite(a).all() or np.max(abs(a - a.T)) > 1e-10:
                raise ValueError("Bad shape, nonfinite or nonsymmetric Hamiltonian")
        if not np.isfinite([self.beta1_0, self.core]).all():
            raise ValueError("Nonfinite shift/core")
        self.base = self.h1 - ETA/2*self.S0 + self.beta1_0*I
        self.target = self.h2 + shift(self.S0)

    def one(self, X, W):
        return self.base - unpack(W.ravel() @ X)

    def eps2(self, X):
        # Direct difference, no subtraction of almost equal norm squares.
        residual = X.T @ X
        residual -= self.target
        return float(np.linalg.norm(residual))


def spectrum(problem, f, X):
    h = problem.one(X, f.W)
    lam, V = np.linalg.eigh(h)
    l1 = abs(lam).sum()
    l2 = .25 * np.sum((abs(f.W + f.w.sum(-1)) + abs(f.w).sum(-1))**2)
    L = float(l1 + l2)
    sos = float(problem.core - ETA*problem.beta1_0 - (l1 - np.trace(h)) - .5*np.sum(f.W**2))
    gap = E_UPPER - sos
    valid = np.isfinite([L, gap]).all() and L > 49 and 3.914898 < gap < 2*L
    eff = float(np.sqrt(gap*(2*L-gap))) if valid else None
    return lam, V.T, dict(Lambda_1=float(l1), Lambda_2=float(l2), Lambda=L,
                          E_SOS=sos, E_gap=gap, lambda_eff=eff)


def evaluate(problem, f, one_vectors):
    """Compute both residuals from the actual decoded vectors."""
    f.validate()
    X = f.matrices()
    lam, ref, m = spectrum(problem, f, X)
    if one_vectors.shape != (N, N) or not np.allclose(
            np.linalg.norm(one_vectors, axis=1), 1., atol=1e-10, rtol=0):
        raise ValueError("Bad one-body vectors")
    i, j = linear_sum_assignment(-abs(ref @ one_vectors.T))
    aligned = one_vectors[j]
    h_rec = (aligned.T * lam[i]) @ aligned
    m["eps_1"] = float(np.linalg.norm(h_rec - problem.one(X, f.W)))
    m["eps_2"] = problem.eps2(X)
    m["min_one_body_overlap"] = float(np.min(abs(np.sum(ref * aligned, axis=1))))
    if m["lambda_eff"] is None or not all(np.isfinite(list(m.values()))) or max(m["eps_1"], m["eps_2"]) > LIMIT:
        raise ValueError(f"Rejected at published thresholds: {m}")
    return m


def fixture(seed=76113):
    """Dense-tailed, spatially local synthetic Hamiltonian, with known Slater bound."""
    rng = np.random.default_rng(seed)
    R, B, C = 15, 64, 32
    # Eight centres, arranged in four adjacent pairs of 19 orbitals.
    group = np.repeat(np.arange(8), [10, 9]*4)
    centres = np.stack([rng.permutation(np.arange(B) % 8) for _ in range(R)])
    broad = rng.random((R, B)) < .12
    envelope = np.where(centres[..., None] == group, 1.,
                        np.where((centres[..., None] ^ 1) == group, .0008, .00015))
    envelope[broad] = np.where((centres[broad, None] // 2) == (group // 2), 1., .08)
    u = rng.normal(size=(R, B, N)) * envelope
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    # Continuous spectra. Weak columns and copies have small, nonzero weight.
    w = rng.normal(size=(R, C, B))
    w -= w.mean(-1, keepdims=True)
    w *= np.geomspace(1., .04, C)[None, :, None]
    for g in range(R):
        w[g, :, rng.choice(B, 5, replace=False)] *= .04
        w[g] = np.linalg.qr(rng.normal(size=(C, C)))[0] @ w[g]
    w *= np.geomspace(1., .12, R)[:, None, None]
    w *= 30.5 / np.linalg.norm(np.abs(w).sum(-1))
    X = Factors(u, w, np.zeros((R, C))).matrices()
    # Doubly occupy 56 orbitals, singly occupy the next one. Calibrate only
    # the energy origin so the expectation of the *raw* problem is E_UPPER.
    basis = np.linalg.qr(rng.normal(size=(N, N)))[0]
    occ = ETA // 2
    h_diag = np.r_[np.linspace(-.71, -.03, occ), 0., np.linspace(.035, .46, N-occ-1)]
    h_free = (basis*h_diag) @ basis.T
    rotated = basis.T @ unpack(X) @ basis
    density = np.r_[np.full(occ, 2.), 1., np.zeros(N-occ-1)]
    fit = -(np.diagonal(rotated, axis1=1, axis2=2) @ density)
    variance = sum(np.sum(rotated[:, :k, k:]**2) for k in (occ, occ+1))
    offset = (density@h_diag + .5*(variance - fit@fit) - E_UPPER) / ETA
    S = -.003 * I
    raw = h_free + unpack(fit @ X) - offset*I + ETA/2*S
    h2 = X.T @ X - shift(S)
    problem = Problem(raw, h2, S, offset)
    return problem, Factors(u, w, -w.sum(-1))


def dense_to_pairs(a):
    if a.shape == (N*N, N*N):
        a = a.reshape(N, N, N, N)
    if a.shape != (N, N, N, N):
        raise ValueError("h2 must be [76,76,76,76] or [5776,5776] in (pq),(rs) order")
    for p in range(N):
        if (np.max(abs(a[p] - a[:, p])) > 1e-10 or
                np.max(abs(a[p] - a[p].swapaxes(-1,-2))) > 1e-10):
            raise ValueError("h2 missing p/q or r/s symmetry")
    return a[P[:, None], Q[:, None], P, Q] * MULT[:, None] * MULT


def read_arrays(path, names=None):
    """Read only explicitly named numeric arrays, never unpickle data."""
    keys = ('h1', 'h2', 'h2_pairs', 'S0', 'beta1_0', 'core', 'u', 'w', 'W', 'N', 'eta', 'E_upper')
    names = names or {}
    if set(names) - set(keys):
        raise ValueError("Unknown schema key")
    path = Path(path)
    if path.suffix.lower() in (".h5", ".hdf5"):
        import h5py
        file = h5py.File(path, "r")
    elif path.suffix.lower() == ".npz":
        file = np.load(path, allow_pickle=False)
    else:
        raise ValueError("Use HDF5 or NPZ")
    with file as f:
        out = {}
        for k in keys:
            name = names.get(k, k)
            if name in f:
                a = np.asarray(f[name])
                if a.dtype.kind not in 'iuf':
                    raise ValueError(f"Expected real numeric data in {name}")
                out[k] = a.astype(float, copy=False)
    return out


def load(path, seed_path=None, names=None):
    a = read_arrays(path, names)
    if seed_path:
        other = read_arrays(seed_path, names)
        if set(a).intersection(other):
            for k in set(a).intersection(other):
                if not np.array_equal(a[k], other[k]):
                    raise ValueError(f"Conflicting arrays for {k}")
        a.update(other)
    for k, expected in (("N", N), ("eta", ETA), ("E_upper", E_UPPER)):
        if k in a and a[k].item() != expected:
            raise ValueError(f"Unexpected {k}")
    if ("h2" in a) == ("h2_pairs" in a):
        raise ValueError("Supply exactly one of h2 and h2_pairs")
    h2 = a.pop("h2_pairs") if "h2_pairs" in a else dense_to_pairs(a.pop("h2"))
    problem = Problem(a["h1"], h2, a["S0"], a["beta1_0"].item(), a.get("core", np.array(0.)).item())
    if not any(k in a for k in ("u", "w", "W")):
        return problem, None
    f = Factors(a["u"], a["w"], a["W"])
    f.validate()
    return problem, f


def double_factorize(problem, budget=.012):
    """No seed supplied. Use ordinary double factorization (C=1), expensive at full rank."""
    d, U = np.linalg.eigh(problem.target)
    tail = np.cumsum(d**2)
    if not 0 < budget < LIMIT or np.linalg.norm(d[d < 0]) > budget:
        raise ValueError("PSD approximation infeasible at requested budget")
    start = int(np.searchsorted(tail, budget**2, side='right'))
    if start == len(d):
        raise ValueError("Empty retained spectrum")
    x = unpack(U[:, start:].T * np.sqrt(d[start:])[:, None])
    w, V = np.linalg.eigh(x)
    return Factors(V.transpose(0, 2, 1), w[:, None, :], -w.sum(1, keepdims=True))
