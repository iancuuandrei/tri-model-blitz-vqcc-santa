# SPDX-License-Identifier: Apache-2.0
"""Clean-room CPU-only core for Neon Rescue #3 (Multi-Follower Near-Miss Reviver).

Strictly CPU-only (zero torch/CUDA imports), single-threaded BLAS/OpenMP, <= 450 MB RSS,
unmodified dfthcsos official verifier, exact follower constraint verification, and
continuous (W, o) solvers.
"""
from __future__ import annotations

import ctypes as ct
import gc
import hashlib
import json
import math
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

assert os.environ.get("CUDA_VISIBLE_DEVICES", "") in ("-1", ""), (
    f"Unsafe CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
)
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "torch" not in sys.modules, "torch must never be imported!"

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize

HERE = Path(__file__).resolve().parent
SRC144 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_144_rtx5050_bank98_on_15m96_17m20_12x111")
SRC143 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_143_neon_car5quad_cache89_priority66_compiler")
OFFICIAL_PARENT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")

if str(OFFICIAL_PARENT) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_PARENT))

from dfthcsos.scoreinfra import dfthc_math as dm, reference as ref

N = 76
I_TRI, J_TRI = np.tril_indices(N)
D_TRI = len(I_TRI)
SC = np.sqrt(1.0 + (I_TRI != J_TRI))
STEP = np.pi / 64.0
AIM = 3.914904
MAX_RSS_BYTES = 450_000_000

PINS = {
    "FCIDUMP": "e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd",
    "shifts": "7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87",
    "checker": "ae82898d47a7a86b96378fb906e0f8a9f46003065cf19c7c09952a123b5b5af8",
    "reference": "a2d5a63191d655729e29f0fde1e85fe4630bf896a91a63bb894d8d7daf71ed39",
}

G16 = [
    0x091408FEE18E91B818E3F3E8,
    0x15D5246F1AA370047292DDF8,
    0x00C3D5E1DD5F1DA363F79E7E,
    0x1D657DDFF1A1977E5D02EB16,
    0x129EE798A204DB88FC6DBB84,
]


class _MemCounters(ct.Structure):
    _fields_ = [
        ("size", ct.c_uint32),
        ("faults", ct.c_uint32),
        ("peak", ct.c_size_t),
        ("other", ct.c_size_t * 7),
    ]


def peak_rss_bytes() -> int:
    buf = _MemCounters()
    buf.size = ct.sizeof(buf)
    if not ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1), ct.byref(buf), buf.size):
        raise ct.WinError()
    return int(buf.peak)


def check_rss(label: str = "") -> float:
    rss = peak_rss_bytes()
    mb = rss / 1e6
    assert rss <= MAX_RSS_BYTES, f"RSS cap 450 MB exceeded at {label}: {mb:.2f} MB"
    return mb


def digest(path: Path | str) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_pins() -> None:
    got = {
        "FCIDUMP": digest(ref.PACKAGED_FCIDUMP),
        "shifts": digest(ref.PACKAGED_FIXED_SHIFTS),
        "checker": digest(dm.__file__),
        "reference": digest(ref.__file__),
    }
    assert got == PINS, f"Pin mismatch: {got}"


def savejson(path: Path, obj: dict) -> None:
    def _default(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x))

    path.write_text(json.dumps(obj, indent=2, default=_default, allow_nan=False) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Basic tensor / Givens / sign-gauge helpers
# ---------------------------------------------------------------------------
def pack(h: np.ndarray) -> np.ndarray:
    return h[..., I_TRI, J_TRI] * SC


def unpack(z: np.ndarray) -> np.ndarray:
    h = np.empty(z.shape[:-1] + (N, N), dtype=np.float64)
    h[..., I_TRI, J_TRI] = h[..., J_TRI, I_TRI] = z / SC
    return h


def proj(u: np.ndarray) -> np.ndarray:
    return u[..., I_TRI] * u[..., J_TRI] * SC


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(1e-30, np.linalg.norm(x, axis=-1, keepdims=True))


def decode(q: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return unit(dm.reconstruct_u_vectors(q.astype(np.float64) / 64.0, edges))


def decode_fast(q: np.ndarray, edges: np.ndarray) -> np.ndarray:
    th = q.astype(np.float64) * STEP
    c = np.cos(th)
    s = np.sin(th)
    u = np.zeros((len(q), N), dtype=np.float64)
    u[:, 0] = 1.0
    for k in range(N - 1):
        a, b = int(edges[k, 0]), int(edges[k, 1])
        ua = u[:, a].copy()
        u[:, a] = ua * c[:, k]
        u[:, b] = ua * s[:, k]
    return unit(u)


def y_of(u: np.ndarray, w: np.ndarray) -> np.ndarray:
    r, b, c = w.shape
    return (w.transpose(0, 2, 1) @ proj(u).reshape(r, b, -1)).reshape(r * c, -1)


def matched(h: np.ndarray, rows: np.ndarray):
    ev, v = np.linalg.eigh(h)
    i, j = linear_sum_assignment(-np.abs(rows @ v))
    vals = np.empty_like(ev)
    vals[i] = ev[j]
    err = (rows.T * vals) @ rows - h
    return err, ev, v, vals, j


def chart_gradient(q: np.ndarray, edges: np.ndarray, gu: np.ndarray):
    th = q.astype(np.float64) * STEP
    c, s = np.cos(th), np.sin(th)
    u = np.zeros((len(q), N), dtype=np.float64)
    u[:, 0] = 1.0
    amp = np.empty_like(th)
    for k in range(N - 1):
        a, b = int(edges[k, 0]), int(edges[k, 1])
        amp[:, k] = u[:, a]
        u[:, a] = c[:, k] * amp[:, k]
        u[:, b] = s[:, k] * amp[:, k]
    v = gu.copy()
    g = np.empty_like(th)
    for k in range(N - 2, -1, -1):
        a, b = int(edges[k, 0]), int(edges[k, 1])
        g[:, k] = amp[:, k] * (c[:, k] * v[:, b] - s[:, k] * v[:, a])
        v[:, a] = c[:, k] * v[:, a] + s[:, k] * v[:, b]
    return g, amp


def splitmass(edges: np.ndarray) -> np.ndarray:
    m = np.eye(N)
    sub = np.empty((N - 1, N))
    for k in range(N - 2, -1, -1):
        a, b = int(edges[k, 0]), int(edges[k, 1])
        m[a] += m[b]
        sub[k] = m[a]
    return sub


def planted_shift(n: int) -> np.ndarray:
    high = np.array([sum(((g >> h) & 1) << i for i, g in enumerate(G16)) for h in range((n + 15) // 16)])
    c = high[np.arange(n) >> 4]
    return (((c.reshape(-1, 1) >> (np.arange(75) % 5)) & 1) * 64).astype(np.uint8)


def pure_check(q: np.ndarray) -> None:
    v = (q >> 6) ^ ((q >> 5) & 1)
    assert np.array_equal(v, planted_shift(len(q)) >> 6), "Sign gauge violation!"


def signed6(q: np.ndarray) -> np.ndarray:
    return ((np.asarray(q, dtype=np.int64) + 32) % 64) - 32


def physical7(x: np.ndarray, ref_q: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.uint8) & 63
    ref_q = np.asarray(ref_q, dtype=np.uint8)
    g = (ref_q >> 6) ^ ((ref_q >> 5) & 1)
    return (x | (((x >> 5) ^ g) << 6)).astype(np.uint8)


def pack5(x: np.ndarray) -> np.ndarray:
    return ((np.asarray(x, dtype=np.uint32) & 63) @ (1 << np.arange(0, 30, 6, dtype=np.uint32))).astype(np.uint32)


def unpack5(d: np.ndarray) -> np.ndarray:
    return ((np.asarray(d, dtype=np.uint32)[..., None] >> np.arange(0, 30, 6, dtype=np.uint32)) & 63).astype(np.uint8)


# ---------------------------------------------------------------------------
# Compact Chemistry Reference (keeps peak RSS ~180-250 MB!)
# ---------------------------------------------------------------------------
def _density(base: np.ndarray, apply_fn, start=None, steps: int = 2200, tol: float = 1e-9) -> np.ndarray:
    x = pack(1.5 * np.eye(N)) if start is None else start.copy()
    last, k, a = x, 0, pack(base)
    for it in range(steps):
        d, v = np.linalg.eigh(unpack(x - (a + apply_fn(x)) / 7.5))
        z = pack((v * d.clip(0.0, 2.0)) @ v.T)
        diff = z - last
        if float((x - z) @ diff) > 0.0:
            k = 0
        x, last, k = z + (k / (k + 3.0)) * diff, z, k + 1
        if it > 15 and np.linalg.norm(diff) < tol:
            break
    return last


class CompactRaw:
    """Memory-lean FeMoCo reference (loads cached 68 MB M matrix, zero 267 MB tei in solver)."""

    def __init__(self, cache_path: Path | None = None):
        verify_pins()
        if cache_path is None:
            cache_path = HERE / "ref_compact.npz"
        self.fixed = ref.load_fixed_shifts()
        self.S = dm.symmetric_from_lower(self.fixed["Hsym_lower"], N).astype(np.float64)
        self.beta = float(self.fixed["H1_I"].item()) - float(np.trace(self.S)) / 2.0
        if not cache_path.exists():
            fci_dir = SRC144 / "fci_cache"
            if (fci_dir / "receipt.json").exists():
                z_rc = json.loads((fci_dir / "receipt.json").read_text(encoding="utf-8"))
                assert z_rc["source"] == PINS["FCIDUMP"] and z_rc["loader"] == PINS["reference"]
                h1 = np.load(fci_dir / "h1_thc.npy", allow_pickle=False)
                ecore = float(np.load(fci_dir / "ecore.npy", allow_pickle=False).item())
                elec = float(np.load(fci_dir / "electrons.npy", allow_pickle=False).item())
                tei = np.load(fci_dir / "tei.npy", allow_pickle=False, mmap_mode="r")
            else:
                v = ref.load_reference(ref.check_fcidump())
                h1, ecore, elec, tei = v["h1_thc"], float(v["ecore"]), float(v["electrons"]), v["tei"]
            base = h1 - 0.5 * elec * self.S + self.beta * np.eye(N)
            g0 = float(ref.UPPER_ENERGY - ecore + elec * self.beta)
            M = np.empty((D_TRI, D_TRI), dtype=np.float64)
            for idx in range(D_TRI):
                a, b = int(I_TRI[idx]), int(J_TRI[idx])
                M[idx] = tei[a, b, I_TRI, J_TRI] * (SC[idx] * SC)
            del tei
            gc.collect()
            h_outer = np.outer(pack(self.S), pack(np.eye(N)))
            M += 0.5 * (h_outer + h_outer.T)
            del h_outer
            d = _density(base, lambda z: M @ z)
            h_dual = base + unpack(M @ d)
            gap = g0 - 2.0 * float(np.minimum(np.linalg.eigvalsh(h_dual), 0.0).sum()) + 0.5 * float(d @ (M @ d))
            tilt = max(0.0, 2.0 * (gap - AIM) / float(d @ d))
            np.savez(
                cache_path,
                base=base,
                g0=np.float64(g0),
                M=M,
                d=d,
                gap=np.float64(gap),
                tilt=np.float64(tilt),
            )
            gc.collect()
        with np.load(cache_path, allow_pickle=False) as z:
            self.base = z["base"]
            self.g0 = float(z["g0"].item())
            self.M = z["M"]
            self.d = z["d"]
            self.gap = float(z["gap"].item())
            self.tilt = float(z["tilt"].item())
        gc.collect()
        self.d_norm2 = float(self.d @ self.d)
        self.e = None

    def apply_target(self, x: np.ndarray) -> np.ndarray:
        c = self.tilt / self.d_norm2
        if x.ndim == 1:
            return self.M @ x + (c * float(self.d @ x)) * self.d
        return self.M @ x + np.outer(self.d, c * (self.d @ x))

    def target_residual(self, y: np.ndarray, use_tilt: bool = False) -> np.ndarray:
        """Return y.T @ y - M (or - target if use_tilt=True) with zero 68 MB temporary copies."""
        res = y.T @ y
        res -= self.M
        if use_tilt and self.tilt > 0.0:
            c = self.tilt / self.d_norm2
            cd = c * self.d
            for r0 in range(0, D_TRI, 256):
                r1 = min(D_TRI, r0 + 256)
                res[r0:r1] -= cd[r0:r1, None] * self.d[None, :]
        return res

    def exact_metrics(self, q: np.ndarray, w: np.ndarray, o: np.ndarray, edges: np.ndarray) -> dict:
        u = decode(q, edges)
        y = y_of(u[N:], w)
        h = self.base - unpack(o.ravel() @ y)
        err1, ev, _, _, _ = matched(h, u[:N])
        e1 = float(np.linalg.norm(err1))
        res_m = y.T @ y
        res_m -= self.M
        e2 = float(np.linalg.norm(res_m))
        del res_m
        lam_h2 = float(dm.lambda_h2(w, o))
        lam_tot = float(np.abs(ev).sum()) + lam_h2
        egap = float(self.g0 + np.abs(ev).sum() - ev.sum() + 0.5 * np.vdot(o, o))
        gap_ok = bool(3.914898 < egap <= 2.0 * lam_tot)
        lam_eff = math.sqrt(max(0.0, egap * (2.0 * lam_tot - egap)))
        passes = bool(gap_ok and lam_tot > 49.0 and e1 <= 0.020 and e2 <= 0.020)
        return dict(
            error_1=e1,
            error_2=e2,
            Lambda=lam_tot,
            E_gap=egap,
            lambda_eff=lam_eff,
            gap_in_domain=gap_ok,
            passes=passes,
        )


def store_npz(raw: CompactRaw, q: np.ndarray, w: np.ndarray, o: np.ndarray, edges: np.ndarray, dest: Path) -> None:
    u2 = decode(q[N:], edges).reshape(*w.shape[:2], N)
    np.savez(
        dest,
        brot=np.int64(7),
        angle_words=q.astype(np.uint8),
        tree_edges=edges.astype("<i8"),
        U=u2.astype("<f8"),
        W=w.astype("<f8"),
        H2_I=(o + w.sum(1)).astype("<f8"),
        H1_I=np.asarray(raw.fixed["H1_I"], "<f8"),
        Hsym_lower=np.asarray(raw.fixed["Hsym_lower"], "<f8"),
    )


def load_table(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        q = z["angle_words"].astype(np.uint8)
        w = z["W"].astype(np.float64)
        o = z["H2_I"].astype(np.float64) - w.sum(1)
        e = z["tree_edges"].astype(np.int64)
    return q, w, o, e


# ---------------------------------------------------------------------------
# Follower constraint verification & read-only native DLL wrappers (from #144)
# ---------------------------------------------------------------------------
def _gf2_null(A: np.ndarray) -> np.ndarray:
    a = np.asarray(A, dtype=np.uint8).copy() & 1
    piv = []
    for j in range(a.shape[1]):
        k = len(piv)
        cands = np.flatnonzero(a[k:, j])
        if not len(cands):
            continue
        i = k + int(cands[0])
        a[[i, k]] = a[[k, i]]
        rows = a[:, j].astype(bool)
        rows[k] = False
        a[rows] ^= a[k]
        piv.append(j)
    free = np.setdiff1d(np.arange(a.shape[1]), piv)
    v = np.eye(a.shape[1], dtype=np.uint8)[free]
    if piv:
        v[:, piv] = a[: len(piv), free].T
    return v


def _output_basis(m: int, seed: int = 87) -> np.ndarray:
    rng = np.random.default_rng(seed)
    k = 30 - m
    while True:
        H = rng.integers(0, 2, (k, 30), dtype=np.uint8)
        if k >= 6:
            for j in range(5):
                x = H[:, j * 6 : j * 6 + 6]
                while len(_gf2_null(x)):
                    x[:] = rng.integers(0, 2, x.shape, dtype=np.uint8)
        P = _gf2_null(H)
        if len(P) == m:
            return P


GP16 = _output_basis(16, 87)


def _lookup_P_u2(P: np.ndarray) -> np.ndarray:
    P = np.asarray(P, dtype=np.uint16)
    bits = (np.arange(64)[:, None] >> np.arange(6)) & 1
    return np.bitwise_xor.reduce((bits[None, :, :] * P[:, None, :]).astype(np.uint16), axis=2)


def parity_u2(q: np.ndarray, P: np.ndarray) -> np.ndarray:
    return np.bitwise_xor.reduce(_lookup_P_u2(P)[np.arange(q.shape[1]), q & 63], axis=1)


def _lookup_GP(P: np.ndarray) -> np.ndarray:
    h = _gf2_null(P)
    v = (np.arange(64)[:, None] >> np.arange(6)) & 1
    chk = (h.T @ (1 << np.arange(len(h)))).reshape(5, 6)
    return np.bitwise_xor.reduce((v[None] * chk[:, None]).astype(np.uint16), axis=2).copy()


_GP_LOOKUP = _lookup_GP(GP16)


def gp_syndrome(x: np.ndarray) -> np.ndarray:
    return np.bitwise_xor.reduce(_GP_LOOKUP[np.arange(5), np.asarray(x) & 63], axis=-1)


def _combos(v: np.ndarray) -> np.ndarray:
    x = np.array([0], dtype=np.uint32)
    for s in v:
        x = np.r_[x, x ^ np.uint32(s)]
    return np.ascontiguousarray(x, dtype=np.uint32)


def verify_L12_delta(delta_u4: np.ndarray) -> None:
    n = len(delta_u4)
    d5 = unpack5(delta_u4)
    syn = gp_syndrome(d5)
    for st in range(0, n, 16):
        s_bank = syn[st : st + 16]
        assert np.all(s_bank == s_bank[0]), f"L12 syndrome break in bank {st // 16}"
    n_full = (n // 16) * 16
    b = delta_u4[:n_full].reshape(-1, 16)
    for q4 in ((0, 1, 8, 9), (2, 3, 10, 11), (4, 5, 12, 13)):
        chk = b[:, q4[0]] ^ b[:, q4[1]] ^ b[:, q4[2]] ^ b[:, q4[3]]
        assert not np.any(chk), f"L12 4-row parity break on quad {q4}"


def derive_and_verify_spec(q: np.ndarray, spec: list[dict]) -> None:
    pure_check(q)
    n = len(q)
    a = np.arange(n)
    for ch in spec:
        lo, hi, m = ch["start"], ch["stop"], ch["mode"]
        z = q[:, 5 * lo : 5 * hi].reshape(n, hi - lo, 5)
        if m == "omega":
            verify_L12_delta(pack5(z[:, 0] ^ z[:, 1]))
        elif m == "local":
            assert np.all(((z[:, 0] ^ z[:, 1]) >> 6) == (((z[:, 0] ^ z[:, 1]) >> 5) & 1))
        else:
            P = np.array(ch["P"], dtype=np.uint16)
            ref_t = parity_u2(q[:, 5 * lo : 5 * lo + 5], P)
            tags = np.array([parity_u2(q[:, 5 * k : 5 * k + 5], P) ^ ref_t for k in range(lo, hi)]).T
            if "first_k" in ch:
                tags = tags ^ tags[:, 1:2]
                tags[:, 0] &= (1 << ch["first_k"]) - 1
            T = (tags[:, 1:] if tags.shape[1] == 2 else tags).astype(np.uint16)
            assert not np.any(T ^ T[a % 16] ^ T[(a // 16) * 16] ^ T[0]), f"Tag separability failed on chain {lo}..{hi}"
            ch["tags"] = T.tolist()
            for j in range(1, hi - lo):
                pt = parity_u2(z[:, j - 1] ^ z[:, j], P)
                mask = (1 << ch.get("first_k", 30 - m)) - 1 if j == 1 else (1 << (30 - m)) - 1
                want = (T[:, 0] if hi - lo == 2 else (T[:, j] ^ T[:, j - 1])) & mask
                assert np.array_equal(pt & mask, want), f"Regular chain parity mismatch on {lo}..{hi} j={j}"


def verify_partition(q: np.ndarray, spec: list[dict]) -> None:
    pure_check(q)
    n = len(q)
    a = np.arange(n)
    for ch in spec:
        lo, hi, m = ch["start"], ch["stop"], ch["mode"]
        z = q[:, 5 * lo : 5 * hi].reshape(n, hi - lo, 5)
        if m == "omega":
            verify_L12_delta(pack5(z[:, 0] ^ z[:, 1]))
        elif m == "local":
            assert np.all(((z[:, 0] ^ z[:, 1]) >> 6) == (((z[:, 0] ^ z[:, 1]) >> 5) & 1))
        else:
            P = np.array(ch["P"], dtype=np.uint16)
            T = np.array(ch["tags"], dtype=np.uint16)
            assert not np.any(T ^ T[a % 16] ^ T[(a // 16) * 16] ^ T[0])
            for j in range(1, hi - lo):
                pt = parity_u2(z[:, j - 1] ^ z[:, j], P)
                mask = (1 << ch.get("first_k", 30 - m)) - 1 if j == 1 else (1 << (30 - m)) - 1
                want = (T[:, 0] if hi - lo == 2 else (T[:, j] ^ T[:, j - 1])) & mask
                assert np.array_equal(pt & mask, want)


@lru_cache(None)
def _dlls():
    trellis = ct.CDLL(str(SRC144 / "trellis96.dll"))
    trellis.project.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 7 + [ct.c_int, ct.c_double]
    trellis.project.restype = ct.c_int

    pair96 = ct.CDLL(str(SRC144 / "pair96.dll"))
    pair96.ten.argtypes = [ct.c_int] * 2 + [ct.c_void_p] * 7 + [ct.c_int, ct.c_double]
    pair96.ten.restype = ct.c_int

    bank98 = ct.CDLL(str(SRC144 / "bank98.dll")).conditional98
    bank98.restype = None
    bank98.argtypes = [ct.c_int] + [ct.c_void_p] * 5

    coset93 = ct.CDLL(str(SRC144 / "coset93.dll")).coset93
    coset93.argtypes = [ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p]
    coset93.restype = ct.c_double

    bs82 = ct.CDLL(str(SRC144 / "bank_solver82_v2.dll"))
    bs82.prices82.argtypes = [ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p]
    bs82.prices82.restype = ct.c_int

    codes = _combos(GP16.astype(np.uint32) @ (np.uint32(1) << np.arange(30, dtype=np.uint32)))
    H_gp = _gf2_null(GP16)
    pp = [int(np.flatnonzero(row & (H_gp.sum(0) == 1))[0]) for row in H_gp]
    leaders = _combos(np.uint32(1) << np.array(pp, dtype=np.uint32))
    return trellis, pair96, bank98, coset93, bs82, codes, leaders


def solve_trellis(q, g, h, P, k, goals=None, radius=6, floor=0.03):
    trellis, pair96, _, _, _, _, _ = _dlls()
    q = np.ascontiguousarray(q, dtype=np.uint8)
    g = np.ascontiguousarray(g, dtype=np.float64)
    h = np.ascontiguousarray(h, dtype=np.float64)
    n, m = q.shape
    if m == 10 and np.array_equal(P[:5], P[5:]):
        tbl = np.ascontiguousarray(_lookup_P_u2(P[:5]), dtype=np.uint16)
        out = np.empty_like(q)
        price = np.empty((n, 1 << k) if goals is None else n, dtype=np.float64)
        g_ptr = None
        if goals is not None:
            goals = np.ascontiguousarray(goals, dtype=np.uint16)
            g_ptr = goals.ctypes.data
        code = pair96.ten(
            n, k, q.ctypes.data, g.ctypes.data, h.ctypes.data, tbl.ctypes.data,
            price.ctypes.data, g_ptr, out.ctypes.data, radius, floor,
        )
        if code or (goals is None and price.max() > 1e90):
            if radius != 63:
                return solve_trellis(q, g, h, P, k, goals, 63, floor)
            raise ValueError(f"pair96 infeasible code={code}")
        return price if goals is None else (out, price)

    L = np.ascontiguousarray(_lookup_P_u2(P), dtype=np.uint16)
    price = np.empty((n, 1 << k), dtype=np.float64)
    new = np.empty_like(q)
    g_ptr = None
    if goals is not None:
        goals = np.ascontiguousarray(goals, dtype=np.uint16)
        g_ptr = goals.ctypes.data
    code = trellis.project(
        n, m, k, q.ctypes.data, g.ctypes.data, h.ctypes.data, L.ctypes.data,
        price.ctypes.data, g_ptr, new.ctypes.data, radius, floor,
    )
    if code or (goals is None and price.max() > 1e90):
        if radius != 63:
            return solve_trellis(q, g, h, P, k, goals, 63, floor)
        raise ValueError(f"trellis infeasible code={code}")
    if goals is None:
        return price
    return new, price[np.arange(n), goals]


def project_regular(x, g, h, ch, T, floor=0.02, radius=63):
    k = 30 - ch["mode"]
    P = np.array(ch["P"], dtype=np.uint16)
    if T.shape[1] == 1:
        return solve_trellis(x, g, h, np.vstack([P, P]), k, goals=T[:, 0], radius=radius, floor=floor)[0]
    n = len(x)
    s = 1 << k
    if n > 256 and k > 10:
        return np.concatenate(
            [
                project_regular(x[i : i + 256], g[i : i + 256], h[i : i + 256], ch, T[i : i + 256], floor, radius=radius)
                for i in range(0, n, 256)
            ]
        )
    a = np.arange(n)
    bills = np.zeros((n, s), dtype=np.float64)
    w_len = T.shape[1]
    for j in range(w_len):
        kj = ch.get("first_k", k) if j == 0 else (ch.get("last_k", k) if (j == w_len - 1 and w_len >= 3) else k)
        mask = (1 << kj) - 1
        part = slice(5 * j, 5 * j + 5)
        cur = solve_trellis(x[:, part], g[:, part], h[:, part], P & mask, kj, radius=radius, floor=floor)
        bills += cur[a[:, None], (T[:, j, None] ^ np.arange(s)) & mask]
    anchor = bills.argmin(1)
    out = x.copy()
    for j in range(w_len):
        kj = ch.get("first_k", k) if j == 0 else (ch.get("last_k", k) if (j == w_len - 1 and w_len >= 3) else k)
        mask = (1 << kj) - 1
        part = slice(5 * j, 5 * j + 5)
        out[:, part] = solve_trellis(x[:, part], g[:, part], h[:, part], P & mask, kj, (anchor ^ T[:, j]) & mask, radius, floor)[0]
    return out


# ---------------------------------------------------------------------------
# Continuous (W, o) optimizers
# ---------------------------------------------------------------------------
def exact_refit(u: np.ndarray, w: np.ndarray, M: np.ndarray, sweeps: int = 4) -> np.ndarray:
    r, b, c = w.shape
    w = w.copy()
    us = u.reshape(r, b, N)
    K = (u @ u.T) ** 2
    K = K.reshape(r, b, r, b).transpose(0, 2, 1, 3)
    P = (us[:, :, I_TRI] * us[:, :, J_TRI] * SC).copy(order="C")
    pm = (P.reshape(-1, D_TRI) @ M).reshape(P.shape) @ P.transpose(0, 2, 1)
    del P
    for _ in range(sweeps):
        for h in range(r):
            a, V = np.linalg.eigh(K[h, h])
            live = a > max(a) * 1e-11
            B = V[:, live] / np.sqrt(a[live])
            cross = K[h] @ w
            cross[h] = 0.0
            X = cross.transpose(1, 0, 2).reshape(b, -1)
            L = B.T @ (pm[h] - X @ X.T) @ B
            d, Z = np.linalg.eigh(0.5 * (L + L.T))
            new = B @ (Z[:, -c:] * np.sqrt(d[-c:].clip(0.0)))
            if new.shape[1] < c:
                new = np.pad(new, ((0, 0), (0, c - new.shape[1])))
            l_s, _, rt = np.linalg.svd(new.T @ K[h, h] @ w[h])
            w[h] = new @ (l_s @ rt)
    return w


def gap_retract(raw: CompactRaw, y: np.ndarray, w: np.ndarray, o: np.ndarray, aim: float = AIM):
    val = np.linalg.eigvalsh(raw.base - unpack(o.ravel() @ y))
    rest = raw.g0 + float(np.abs(val).sum() - val.sum())
    if rest >= aim:
        return w, o
    ratio = math.sqrt(0.5 * float(np.vdot(o, o)) / (aim - rest))
    e = unit(o)
    dw = (w @ e[:, :, None]) * e[:, None, :]
    return w + (ratio - 1.0) * dw, o / ratio


def rotate_copies(w: np.ndarray, o: np.ndarray, iters: int = 140):
    c = w.shape[-1]
    eye = np.eye(c)
    x = np.concatenate([w, -(w.sum(1) + o)[:, None, :]], axis=1)

    def val(a):
        return 0.5 * np.sum(np.abs(a).sum(1) ** 2, axis=1)

    f = val(x)
    speed = np.full(len(w), 0.0005)
    rot = np.broadcast_to(eye, (len(w), c, c)).copy()
    for k in range(iters):
        a = np.hypot(x, 1e-5 if k < iters // 2 else 1e-7)
        g = x / a * a.sum(1, keepdims=True)
        s = x.transpose(0, 2, 1) @ g
        tangent = 0.5 * (s - s.transpose(0, 2, 1)) * speed[:, None, None]
        step = np.linalg.solve(eye + tangent, eye - tangent)
        trial = x @ step
        got = val(trial)
        use = got < f - 1e-13
        x[use] = trial[use]
        rot[use] = rot[use] @ step[use]
        f[use] = got[use]
        speed = np.clip(np.where(use, 1.35 * speed, 0.5 * speed), 1e-14, 0.03)
        if speed.max() < 1e-13:
            break
    assert np.max(np.abs(rot.transpose(0, 2, 1) @ rot - eye)) < 2e-11
    return w @ rot, (o[:, None, :] @ rot)[:, 0]


class FixedAssignmentModel:
    """Exact FP64 coupled (W, o) model with fixed Hungarian assignment and exact gap retraction."""

    def __init__(self, raw: CompactRaw, q: np.ndarray, w: np.ndarray, o: np.ndarray, edges: np.ndarray, aim: float = AIM):
        self.raw = raw
        self.aim = aim
        self.w0 = w.copy()
        self.o0 = o.copy()
        self.r, self.b, self.c = w.shape
        u2 = decode(q[N:], edges)
        self.one = decode(q[:N], edges)
        self.p1 = proj(self.one)
        self.vs = proj(u2)
        y = (w.transpose(0, 2, 1) @ self.vs.reshape(self.r, self.b, -1)).reshape(-1, D_TRI)
        e = y.T @ y
        e -= raw.M
        self.e02 = float(np.vdot(e, e))
        self.k = (self.vs @ self.vs.T).reshape(self.r, self.b, self.r, self.b).transpose(0, 2, 1, 3).copy()
        p3 = self.vs.reshape(self.r, self.b, -1)
        self.lin = (p3 @ e) @ p3.transpose(0, 2, 1)
        del e, y
        gc.collect()
        self.g0 = w @ w.transpose(0, 2, 1)
        self.ker = self.k[np.arange(self.r), np.arange(self.r)]
        self.K = self.w0.transpose(0, 2, 1) @ self.ker @ self.w0
        self.x0 = np.zeros(self.w0.size + self.o0.size, dtype=np.float64)
        h = raw.base - unpack(((self.w0 @ self.o0[:, :, None])[:, :, 0]).ravel() @ self.vs)
        self.keep = matched(h, self.one)[-1]
        self.switches = 0
        self.last = None

    def metric(self, alpha: float, damp: float = 0.0004) -> None:
        ev, L = np.linalg.eigh(self.ker)
        sp, R = np.linalg.eigh(self.K + alpha * self.o0[:, :, None] * self.o0[:, None, :])
        self.L = L
        self.R = R
        self.scale = 1.0 / np.sqrt(np.maximum(0.0, ev[:, :, None]) * np.maximum(0.0, sp[:, None, :]) + damp)
        g, V = np.linalg.eigh(self.K)
        self.O = V / np.sqrt(alpha * np.maximum(0.0, g[:, None, :]) + 0.003)

    def decode_vars(self, x: np.ndarray):
        dx = x[: self.w0.size].reshape(self.w0.shape)
        raww = self.w0 + self.L @ (dx * self.scale) @ self.R.transpose(0, 2, 1)
        o = self.o0 + (self.O @ x[self.w0.size :].reshape(self.r, self.c, 1))[:, :, 0]
        return raww, o

    def evaluate(
        self,
        x: np.ndarray,
        weight: float = 12.0,
        cut: float = 0.01990,
        eta: float = 1e-8,
        eps: float = 8e-6,
        output: bool = False,
        e2_cut: float | None = None,
        w2_extra: float = 0.0,
    ):
        raww, o = self.decode_vars(x)
        v = (raww @ o[:, :, None])[:, :, 0]
        base = self.raw.base - unpack(v.ravel() @ self.vs)
        e, ev, U, vals, perm = matched(base, self.one)
        real1 = float(np.linalg.norm(e))
        if not np.array_equal(perm, self.keep):
            self.switches += 1
            perm = self.keep
            e = (self.one.T * ev[perm]) @ self.one - base
        err1 = float(np.linalg.norm(e))
        adj = np.empty_like(ev)
        adj[perm] = self.p1 @ pack(e)
        sign = np.sign(ev)
        rem = self.aim - self.raw.g0 - float(np.abs(ev).sum() - ev.sum())
        if rem < 10.0:
            return 1e20, np.zeros_like(x)
        sq = (o * o).sum(axis=1, keepdims=True)
        a = o / sq
        rho = math.sqrt(0.5 * float(sq.sum()) / rem)
        wh = raww + (rho - 1.0) * v[:, :, None] * a[:, None, :]
        oh = o / rho
        delta = wh @ wh.transpose(0, 2, 1) - self.g0
        cov = (self.k @ delta[None] @ self.k.transpose(0, 1, 3, 2)).sum(1)
        e2sq = self.e02 + float(np.sum((2.0 * self.lin + cov) * delta))
        e2 = math.sqrt(max(0.0, e2sq))
        lam_eff = math.sqrt(
            max(0.0, self.aim * (2.0 * (float(np.abs(ev).sum()) + float(dm.lambda_h2(wh, oh))) - self.aim))
        )
        self.last = (real1, e2, lam_eff)
        if output:
            return wh, oh, dict(e1=real1 * 1000.0, e2=e2 * 1000.0, rho=rho, lam=lam_eff)
        e2_mult = 1.0
        price_e2 = 0.25 * e2sq
        if e2_cut is not None and w2_extra > 0.0 and e2 > e2_cut:
            ex2 = e2 - e2_cut
            price_e2 += 0.5 * w2_extra * ex2 * ex2
            e2_mult += 2.0 * w2_extra * ex2 / max(e2, 1e-14)
        gw = e2_mult * ((self.lin + cov) @ wh)
        absw = np.hypot(wh, eps)
        b = wh.sum(1) + oh
        ab = np.hypot(b, eps)
        m = absw.sum(1) + ab
        gh = 0.5 * eta * m * b / ab
        gw += 0.5 * eta * m[:, None, :] * (wh / absw) + gh[:, None, :]
        lam_smooth = float(np.abs(ev).sum()) + 0.25 * float(np.sum(m * m))
        excess = max(0.0, err1 - cut)
        price = price_e2 + 0.5 * weight * excess * excess + eta * (lam_smooth - 283.0)
        ga = (gw.transpose(0, 2, 1) @ v[:, :, None])[:, :, 0]
        drho = float(np.sum(ga * a) - np.sum(gh * o) / (rho * rho))
        w1 = weight * excess / max(err1, 1e-14)
        eig = -w1 * adj - eta * sign - drho * rho / (2.0 * rem) * (sign - 1.0)
        dv = (self.vs @ pack(w1 * e + (U * eig) @ U.T)).reshape(v.shape)
        dv += (rho - 1.0) * (gw @ a[:, :, None])[:, :, 0]
        go = gh / rho + drho * rho * o / float(sq.sum()) + (raww.transpose(0, 2, 1) @ dv[:, :, None])[:, :, 0]
        go += (rho - 1.0) * (ga - 2.0 * a * (o * ga).sum(1, keepdims=True)) / sq
        gw += dv[:, :, None] * o[:, None, :]
        gx = (self.L.transpose(0, 2, 1) @ gw @ self.R) * self.scale
        gz = self.O.transpose(0, 2, 1) @ go[:, :, None]
        return float(price * 1e6), np.concatenate((gx.ravel(), gz.ravel())) * 1e6


def continuation_opt(
    raw: CompactRaw,
    q: np.ndarray,
    w: np.ndarray,
    o: np.ndarray,
    edges: np.ndarray,
    alpha: float = 16.0,
    eta: float = 1e-8,
    cut: float = 0.01992,
    maxiter: int = 350,
    aim: float = AIM,
    lam_weight_select: float = 0.0005,
    e2_cut: float | None = None,
    w2_extra: float = 0.0,
):
    model = FixedAssignmentModel(raw, q, w, o, edges, aim=aim)
    model.metric(alpha, 0.0004)
    best = None

    def fg(t):
        nonlocal best
        val, grad = model.evaluate(t, alpha, cut, eta, 8e-6, e2_cut=e2_cut, w2_extra=w2_extra)
        if model.last is not None:
            e1, e2, lam = model.last
            if e1 <= 0.019990 and e2 <= 0.019990:
                merit = -10.0 + lam * 0.01 + max(e1, e2)
            else:
                merit = (
                    max(0.0, e1 - 0.019985) * 40.0
                    + max(0.0, e2 - 0.019985) * 40.0
                    + e2
                    + lam_weight_select * max(lam - 46.94, 0.0)
                )
            if best is None or merit < best[0]:
                best = (merit, t.copy(), [e1 * 1000.0, e2 * 1000.0, lam])
        return val, grad

    opt = minimize(
        fg,
        model.x0,
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=maxiter, maxls=36, maxcor=24, ftol=1e-15, gtol=1e-10),
    )
    wf, of, _ = model.evaluate(best[1], output=True)
    wt, ot = rotate_copies(wf, of, iters=140)
    return wt, ot, dict(nit=int(opt.nit), nfev=int(opt.nfev), switches=int(model.switches), best=best[2])


def copy_scale_opt(
    raw: CompactRaw, q: np.ndarray, w: np.ndarray, o: np.ndarray, edges: np.ndarray, goal: float = 3.914904
):
    """Exact Copies (scale96) lambda_eff compressor with angle_words strictly frozen."""
    u = decode(q, edges)
    rows = u[:N]
    p1 = proj(rows)
    y = y_of(u[N:], w)
    K = (y @ y.T) ** 2
    e_mat = y.T @ y
    e_mat -= raw.M
    err0 = float(np.vdot(e_mat, e_mat))
    R = ((y @ e_mat) * y).sum(1)
    del e_mat
    gc.collect()
    L_abs = np.abs(w).sum(1).ravel()
    s_sum = w.sum(1).ravel()
    o_flat = o.ravel().copy()
    sd = 1.0 / np.sqrt(K.diagonal() + 1e-4)
    sz = 1.0 / np.sqrt(np.diag(y @ y.T) + 0.003)

    def val(t, mu, eps=1e-7, ret=False):
        r_len = len(o_flat)
        b = 1.0 + t[:r_len] * sd
        z = o_flat + t[r_len:] * sz
        h = raw.base - unpack(z @ y)
        er, eig, V, vals, perm = matched(h, rows)
        E1 = float(np.vdot(er, er))
        rest = goal - raw.g0 - float(np.sum(np.abs(eig) - eig))
        if rest < 1.0 or b.min() <= 0.05:
            return 1e30, np.zeros_like(t)
        rho = 0.5 * float(np.sum(z * z / b)) / rest
        a = b * rho
        d = a - 1.0
        E2 = err0 + 2.0 * float(d @ R) + float(d @ (K @ d))
        if ret:
            wn = w * np.sqrt(a.reshape(w.shape[0], -1))[:, None, :]
            on = (z / np.sqrt(a)).reshape(w.shape[0], -1)
            return wn, on, a
        u_v = z + a * s_sum
        v_v = np.hypot(u_v, eps)
        l_v = a * L_abs + v_v
        obj = float(np.abs(eig).sum()) + 0.25 * float(np.sum(l_v * l_v / a))
        ga = 0.5 * l_v * (L_abs + u_v / v_v * s_sum) / a - 0.25 * (l_v / a) ** 2
        gz = 0.5 * l_v * u_v / v_v / a
        p1_ex = max(0.0, E1 - 0.019975**2)
        p2_ex = max(0.0, E2 - 0.019975**2)
        obj += mu * (p1_ex * p1_ex + p2_ex * p2_ex)
        ga += 4.0 * mu * p2_ex * (R + K @ d)
        adj = np.empty_like(eig)
        adj[perm] = p1 @ pack(er)
        scale_v = float(b @ ga)
        norm = np.sign(eig) + scale_v * rho / rest * (np.sign(eig) - 1.0)
        gz += y @ pack(4.0 * mu * p1_ex * er - (V * (norm + 4.0 * mu * p1_ex * adj)) @ V.T)
        gz += scale_v * z / (b * rest)
        gb = rho * ga - 0.5 * scale_v * (z / b) ** 2 / rest
        return obj, np.r_[sd * gb, sz * gz]

    t = np.zeros(2 * len(o_flat), dtype=np.float64)
    best_out = (w, o, raw.exact_metrics(q, w, o, edges))
    for mu, sm, maxit in [(4e6, 1e-5, 260), (4e7, 2e-6, 260), (5e8, 5e-7, 360), (5e9, 1e-7, 420)]:
        sol = minimize(
            lambda x: val(x, mu, sm),
            t,
            method="L-BFGS-B",
            jac=True,
            options=dict(ftol=5e-16, gtol=1e-10, maxiter=maxit, maxcor=24, maxls=40),
        )
        t = sol.x
        wn, on, _ = val(t, mu, sm, ret=True)
        m = raw.exact_metrics(q, wn, on, edges)
        if m["passes"] and (not best_out[2]["passes"] or m["lambda_eff"] < best_out[2]["lambda_eff"]):
            best_out = (wn, on, m)
    return best_out


if __name__ == "__main__":
    t0 = time.monotonic()
    raw = CompactRaw()
    print(f"CompactRaw ready in {time.monotonic()-t0:.2f}s, peak RSS = {check_rss('init'):.2f} MB")
