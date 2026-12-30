# Modified for #129 Windows dispatch, chart or resource bounds.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only, hard-RSS-capped (<=255 MB) clean-room runtime for V10 #126."""
from __future__ import annotations

import ctypes as ct
import hashlib
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOTA = ROOT.parent
REPO = SOTA.parent
VERIFIER_DIR = REPO / "data" / "official" / "verifiers"
KICKMIX_DIR = REPO.parent / "00-alphaevolve-arena" / "council_invsqrt_v2" / "scripts_astra" / "_km"
DIR_100 = SOTA / "chem_astra100_certify_gpu98_260m_allgreen"
DIR_105 = SOTA / "chem_v9_105_gpu_lm_shape_strike"
DIR_106 = SOTA / "chem_v9_106_gpu_v9_locking_strike"
DIR_112 = SOTA / "chem_v9_112_hybrid_compiler_a1501"
DIR_122 = SOTA / "chem_v9_122_zero_loss_bank_clustering_and_topo_batching"
DIR_V6 = SOTA / "chem_astra_v6apex_rtx5050_allgreen"
FCI_CACHE = SOTA / "chem_astra_gpu101_r10_r9_shape_cliff_sub250m" / "fci_cache"

sys.dont_write_bytecode = True
os.environ.update(
    CUDA_VISIBLE_DEVICES=os.getenv("CUDA_VISIBLE_DEVICES",""),
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    NUMEXPR_NUM_THREADS="1",
    TEMP=str(ROOT),
    TMP=str(ROOT),
)


def set_rss_cap(cap_bytes: int = 250_000_000) -> int:
    """Enforce Windows hard working-set limit strictly <= 260 MB."""
    assert 32_000_000 <= cap_bytes <= 258_000_000, f"cap out of range: {cap_bytes}"
    if sys.platform == "win32":
        k32 = ct.WinDLL("kernel32", use_last_error=True)
        handle = ct.c_void_p(-1)
        if not k32.SetProcessWorkingSetSizeEx(
            handle, ct.c_size_t(1024 * 1024), ct.c_size_t(cap_bytes), 4
        ):
            raise ct.WinError(ct.get_last_error())
        lo, hi, flags = ct.c_size_t(), ct.c_size_t(), ct.c_ulong()
        assert k32.GetProcessWorkingSetSizeEx(handle, ct.byref(lo), ct.byref(hi), ct.byref(flags))
        assert hi.value <= cap_bytes + 4096 and (flags.value & 4)
    return cap_bytes


CAP_BYTES = int(os.getenv("RSS126", "220000000"))
if os.getenv("STRIKE_GPU")!="1":set_rss_cap(CAP_BYTES)

if os.getenv("STRIKE_GPU")!="1":import psutil

if os.getenv("STRIKE_GPU")!="1":_PROC=psutil.Process()


def peak_rss_bytes() -> int:
    val = int(_PROC.memory_info().peak_wset)
    assert val <= 260_000_000, f"RSS cap violated: {val} > 260000000"
    return val


def cur_rss_bytes() -> int:
    return int(_PROC.memory_info().rss)


for p in (str(VERIFIER_DIR), str(KICKMIX_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
from dfthcsos.scoreinfra import dfthc_math as dm, reference as ref, costs_prepare as cp  # noqa: E402

N = 76
TRIL_I, TRIL_J = np.tril_indices(N)
D = len(TRIL_I)  # 2926
SCALE = np.where(TRIL_I == TRIL_J, 1.0, np.sqrt(2.0))
STEP = np.pi / 64.0
AIM_GAP = 3.914912
E_GAP_FLOOR = 3.914898


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path: Path | str, obj: object) -> None:
    p = Path(path).resolve()
    assert p.is_relative_to(ROOT), f"Refusing write outside workspace: {p}"
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, allow_nan=False, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v))
        + "\n",
        encoding="utf-8",
    )
    tmp.replace(p)


def pack_sym(h: np.ndarray) -> np.ndarray:
    return h[..., TRIL_I, TRIL_J] * SCALE


def unpack_sym(z: np.ndarray) -> np.ndarray:
    h = np.empty(z.shape[:-1] + (N, N), dtype=np.float64)
    h[..., TRIL_I, TRIL_J] = h[..., TRIL_J, TRIL_I] = z / SCALE
    return h


def pack_proj(u: np.ndarray) -> np.ndarray:
    return u[..., TRIL_I] * u[..., TRIL_J] * SCALE


def load_M_mmap() -> np.ndarray:
    """Memory-map #106 M.npy read-only (zero full-copy RSS spike)."""
    path = DIR_106 / "M.npy"
    pins = json.loads((DIR_106 / "inputs.json").read_text(encoding="utf-8"))
    assert sha256_file(path) == pins["packed_sha256"], "M.npy digest mismatch"
    M = np.load(path, mmap_mode="r")
    assert M.shape == (D, D) and M.dtype == np.float64
    return M


def load_context() -> dict[str, np.ndarray]:
    path = DIR_106 / "context.npz"
    pins = json.loads((DIR_106 / "inputs.json").read_text(encoding="utf-8"))
    assert sha256_file(path) == pins["context_sha256"], "context.npz digest mismatch"
    with np.load(path, allow_pickle=False) as z:
        out = {k: np.array(z[k], dtype=np.float64) for k in ("base", "d", "g0", "gap")}
    out["g0"] = float(out["g0"])
    out["gap"] = float(out["gap"])
    return out


def load_h1_thc() -> np.ndarray:
    path = FCI_CACHE / "h1_thc.npy"
    receipt = json.loads((FCI_CACHE / "receipt.json").read_text(encoding="utf-8"))
    assert sha256_file(path) == receipt["arrays"]["h1_thc"], "h1_thc.npy digest mismatch"
    return np.load(path).astype(np.float64)


def load_fixed_shifts() -> tuple[dict, np.ndarray, float]:
    f = ref.load_fixed_shifts()
    S = dm.symmetric_from_lower(f["Hsym_lower"], N).astype(np.float64)
    beta_1 = float(f["H1_I"].item()) - 0.5 * float(np.trace(S))
    return f, S, beta_1


def validate_tree(edges: np.ndarray) -> np.ndarray:
    e = np.asarray(edges, dtype=np.int64)
    assert e.shape == (N - 1, 2), f"bad tree shape {e.shape}"
    seen = {0}
    for p, c in e:
        pi, ci = int(p), int(c)
        assert pi in seen and ci not in seen and 0 <= ci < N, f"invalid edge ({pi},{ci})"
        seen.add(ci)
    return e


def encode_canonical_angles(u: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inverse Givens transform in canonical zero-carrier chart theta in [-pi/2, pi/2].

    Returns:
      theta: (..., 75) radians in [-pi/2, pi/2]
      amp2:  (..., 75) incoming squared amplitude a^2 + b^2 at each split
    """
    e = validate_tree(edges)
    v = np.array(u, dtype=np.float64, copy=True)
    th = np.empty(v.shape[:-1] + (N - 1,), dtype=np.float64)
    amp2 = np.empty_like(th)
    for k in range(N - 2, -1, -1):
        p, c = int(e[k, 0]), int(e[k, 1])
        a, b = v[..., p], v[..., c]
        r = np.hypot(a, b)
        sgn = np.where(a < 0.0, -1.0, 1.0)
        th[..., k] = np.arctan2(sgn * b, np.abs(a))
        amp2[..., k] = r * r
        v[..., p] = r * sgn
    return th, amp2


def theta_to_canonical_words(theta: np.ndarray) -> np.ndarray:
    """Round theta in [-pi/2, pi/2] to canonical 7-bit words (bit6 == bit5, signed in [-32, 31])."""
    q_signed = np.clip(np.rint(theta / STEP).astype(np.int64), -32, 31)
    return (q_signed % 128).astype(np.uint8)


def words_to_signed(q: np.ndarray) -> np.ndarray:
    q_int = np.asarray(q, dtype=np.int64)
    return np.where(q_int >= 64, q_int - 128, q_int)


def decode_words(q: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return dm.reconstruct_u_vectors(np.asarray(q, dtype=np.float64) / 64.0, edges)


def gf2_rank(mat_u8: np.ndarray) -> int:
    rows = np.ascontiguousarray(mat_u8, dtype=np.uint8)
    basis: dict[int, int] = {}
    for col in rows.T:
        x = int.from_bytes(np.packbits(col, bitorder="little").tobytes(), "little")
        while x:
            y = x.bit_length() - 1
            if y not in basis:
                basis[y] = x
                break
            x ^= basis[y]
    return len(basis)


def audit_mixed_ranks(q: np.ndarray) -> dict:
    q = np.asarray(q, dtype=np.uint8)
    assert q.ndim == 2 and q.shape[1] == 75 and q.max() < 128
    A = len(q)
    ix = np.arange(A)
    carrier = ((q >> 5) ^ (q >> 6)) & 1
    pure_cols = int(np.all(carrier == carrier[ix // 16 * 16], axis=0).sum())
    same_lane = bool(np.all(carrier == np.tile(carrier[:, :5], (1, 15))))
    data = q.reshape(A, 15, 5)
    delta = data ^ np.concatenate((np.zeros_like(data[:, :1]), data[:, :14]), axis=1)
    bits = (((delta[:, :, :, None] >> np.arange(7)) & 1).astype(np.uint8)).reshape(A, 15, 35)
    stripped = bits.copy()
    stripped[:, :, 6::7] ^= stripped[:, :, 5::7]
    active = [int(np.any(v, axis=0).sum()) for v in stripped.transpose(1, 0, 2)]

    def ranks(x: np.ndarray) -> list[int]:
        return [gf2_rank(v) for v in x.transpose(1, 0, 2)]

    def mix(m: int) -> np.ndarray:
        return bits ^ bits[ix % m] ^ bits[ix // m * m] ^ bits[0]

    m16 = ranks(mix(16))
    m8 = ranks(mix(8))
    return dict(
        A=A,
        pure_columns=pure_cols,
        same_lane_carriers=same_lane,
        active_after_carrier_cx=active,
        raw=ranks(bits),
        M16=m16,
        M8=m8,
        sum_M16=int(sum(m16)),
        sum_M8=int(sum(m8)),
    )


def build_Y_flat(u: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Build Y_flat of shape (R*C, D) group-by-group with ~2 MB peak temp memory."""
    r, b, c = w.shape
    Y = np.empty((r, c, D), dtype=np.float64)
    for g in range(r):
        ug = u[g]  # (B, N)
        Pg = (ug[:, TRIL_I] * ug[:, TRIL_J]) * SCALE[None, :]  # (B, D), ~2.2 MB
        Y[g] = w[g].T @ Pg
    return Y.reshape(r * c, D)


def fast_e2_mHa(u: np.ndarray, w: np.ndarray, M_mmap: np.ndarray, M_norm2: float) -> float:
    """Exact two-body Frobenius error ||sum X (x) X - M||_F in mHa using M.npy mmap (low RSS)."""
    Y = build_Y_flat(u, w)
    ym_dot = 0.0
    chunk = 256
    for s in range(0, D, chunk):
        e = min(D, s + chunk)
        blk = M_mmap[s:e, :]
        ym_s = Y @ blk.T
        ym_dot += float(np.sum(ym_s * Y[:, s:e]))
    gram = Y @ Y.T
    val = M_norm2 - 2.0 * ym_dot + float(np.sum(gram * gram))
    return 1000.0 * math.sqrt(max(0.0, val))


def M_frobenius_sq(M_mmap: np.ndarray) -> float:
    acc = 0.0
    for s in range(0, D, 256):
        blk = np.asarray(M_mmap[s : min(D, s + 256), :], dtype=np.float64)
        acc += float(np.sum(blk * blk))
    return acc


def cpu_psd_refit(u: np.ndarray, w: np.ndarray, M_mmap: np.ndarray, sweeps: int = 8) -> np.ndarray:
    """Exact conditional block-coordinate PSD refit of W on CPU using M.npy mmap (low RSS)."""
    r, b, c = w.shape
    L = np.empty((r, b, b), dtype=np.float64)
    Q = np.empty((r, b, D), dtype=np.float64)
    for g in range(r):
        ug = u[g]
        Pg = (ug[:, TRIL_I] * ug[:, TRIL_J]) * SCALE[None, :]
        Lg = np.linalg.cholesky(Pg @ Pg.T + 1e-13 * np.eye(b))
        L[g] = Lg
        Q[g] = np.linalg.solve(Lg, Pg)
    Q_flat = Q.reshape(r * b, D)
    corr = (Q_flat @ Q_flat.T).reshape(r, b, r, b).transpose(0, 2, 1, 3)
    target = np.empty((r, b, b), dtype=np.float64)
    for g in range(r):
        Qg = Q[g]
        QM = np.zeros_like(Qg)
        for s in range(0, D, 256):
            e = min(D, s + 256)
            QM[:, s:e] = Qg @ M_mmap[:, s:e]
        tg = QM @ Qg.T
        target[g] = 0.5 * (tg + tg.T)
    del Q, Q_flat
    z = np.einsum("rji,rjc->ric", L, w)
    ref_z = z.copy()
    x = z.copy()
    a = np.einsum("pqij,qjc->pqic", corr, x)
    for _ in range(sweeps):
        for j in range(r):
            y = a[j].transpose(1, 0, 2).reshape(b, r * c)
            S_mat = target[j] + x[j] @ x[j].T - y @ y.T
            S_mat = 0.5 * (S_mat + S_mat.T)
            vals, vecs = np.linalg.eigh(S_mat)
            x[j] = vecs[:, -c:] * np.sqrt(np.maximum(vals[-c:], 0.0))[None, :]
            a[:, j] = np.einsum("pij,jc->pic", corr[:, j], x[j])
    aligned = np.empty_like(x)
    for j in range(r):
        U_svd, _, Vt_svd = np.linalg.svd(x[j].T @ ref_z[j], full_matrices=False)
        aligned[j] = x[j] @ (U_svd @ Vt_svd)
    w_new = np.linalg.solve(L.swapaxes(-1, -2), aligned)
    return w_new


def rotate_copies_cpu(w: np.ndarray, o: np.ndarray, steps: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Orthogonal copy rotations leaving X(x)X, o@X, e1, e2, E_gap identically invariant while lowering Lambda."""
    x = np.concatenate((w, (o + w.sum(1))[:, None, :]), axis=1)
    r, _, c = x.shape
    eye = np.eye(c)
    rate = np.full(r, 0.002)

    def energy(arr: np.ndarray) -> np.ndarray:
        return np.sum(np.abs(arr).sum(axis=1) ** 2, axis=1)

    val = energy(x)
    for it in range(steps):
        eps = 10.0 ** (-4.0 - 4.0 * it / steps)
        q = np.sqrt(x * x + eps * eps)
        g = x.swapaxes(-1, -2) @ ((x / q) * q.sum(axis=1, keepdims=True))
        skew = rate[:, None, None] * (g - g.swapaxes(-1, -2))
        z = x @ np.linalg.solve(eye + skew, eye - skew)
        f = energy(z)
        take = f < val
        x[take] = z[take]
        val[take] = f[take]
        rate = np.where(take, np.minimum(0.05, 1.3 * rate), 0.48 * rate)
        if float(np.max(rate)) < 1e-14:
            break
    return x[:, :-1], x[:, -1] - x[:, :-1].sum(1)


def fista_density_correct(
    u: np.ndarray, w: np.ndarray, ctx: dict, iterations: int = 650, spin: int = 160
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Exact #105/#106 density-dual offset + gap rescaling + copy rotation on CPU."""
    base, d_seed, g0 = ctx["base"], ctx["d"], ctx["g0"]
    Y = build_Y_flat(u, w)
    p = old = d_seed.copy()
    h = pack_sym(base)
    age = 0
    for i in range(iterations):
        op_p = (Y @ p) @ Y
        vals, vecs = np.linalg.eigh(unpack_sym(p - (op_p + h) / 7.5))
        x = pack_sym((vecs * np.clip(vals, 0.0, 2.0)) @ vecs.T)
        dx = x - old
        if float(dx @ dx) < 1e-18 and i > 15:
            break
        if float((p - x) @ dx) > 0.0:
            age = 0
        p = x + (age / (age + 3.0)) * dx
        old = x
        age += 1
    o = -(Y @ x).reshape(len(w), -1)
    h1p = base - unpack_sym(o.ravel() @ Y)
    vals = np.linalg.eigvalsh(h1p)
    fixedgap = g0 - 2.0 * float(np.minimum(vals, 0.0).sum())
    if fixedgap < AIM_GAP:
        norms = np.maximum(np.linalg.norm(o, axis=-1, keepdims=True), 1e-20)
        direction = o / norms
        factor = math.sqrt(0.5 * float(np.sum(o * o)) / (AIM_GAP - fixedgap))
        w = w + (factor - 1.0) * (w @ direction[..., None]) * direction[:, None, :]
        o = o / factor
    w, o = rotate_copies_cpu(w, o, steps=spin)
    Y = build_Y_flat(u, w)
    h1p = base - unpack_sym(o.ravel() @ Y)
    vals = np.linalg.eigvalsh(h1p)
    lam = float(np.abs(vals).sum()) + dm.lambda_h2(w, o)
    gap = g0 - 2.0 * float(np.minimum(vals, 0.0).sum()) + 0.5 * float(np.sum(o * o))
    leff = math.sqrt(max(0.0, gap * (2.0 * lam - gap)))
    return w, o, dict(E_gap=gap, Lambda=lam, lambda_eff=leff)


def fast_metrics_from_h1p(
    q_onebody: np.ndarray, edges: np.ndarray, w: np.ndarray, o: np.ndarray, Y_flat: np.ndarray, ctx: dict
) -> dict:
    """Fast exact 1-body metrics (e1, E_gap, Lambda, lambda_eff) given precomputed Y_flat=(RC, D)."""
    from scipy.optimize import linear_sum_assignment

    h1p = ctx["base"] - unpack_sym(o.ravel() @ Y_flat)
    ev, V = np.linalg.eigh(h1p)
    rows = decode_words(q_onebody, edges)
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    _, col_idx = linear_sum_assignment(-np.abs(rows @ V))
    matched_ev = ev[col_idx]
    h1p_q = (rows.T * matched_ev) @ rows
    e1 = float(np.linalg.norm(h1p_q - h1p))
    lam_h1 = float(np.abs(ev).sum())
    lam = lam_h1 + dm.lambda_h2(w, o)
    gap = ctx["g0"] - 2.0 * float(np.minimum(ev, 0.0).sum()) + 0.5 * float(np.sum(o * o))
    leff = math.sqrt(gap * (2.0 * lam - gap)) if 0.0 < gap < 2.0 * lam else float("nan")
    return dict(
        e1_mHa=1000.0 * e1,
        E_gap=gap,
        Lambda=lam,
        lambda_eff=leff,
        gap_in_domain=bool(0.0 < gap < 2.0 * lam),
    )


def load_checkpoint_11_127_37_cont() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load clean-room continuous 11/127/37 checkpoint (12.522 mHa) from #v6apex runs/D."""
    d = DIR_V6 / "runs" / "D" / "continuous" / "gap_corrected"
    u = np.load(d / "u.npy").reshape(11, 127, N).astype(np.float64)
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    w = np.load(d / "w.npy").astype(np.float64)
    o = np.load(d / "o.npy").astype(np.float64)
    return u, w, o


