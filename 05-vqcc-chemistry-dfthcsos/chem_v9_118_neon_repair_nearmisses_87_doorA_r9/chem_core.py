# SPDX-License-Identifier: Apache-2.0
"""Clean-room low-RSS FP64 chemistry, Schur curvature, exact rank-1 delta, and verifier helpers."""
from __future__ import annotations

import ctypes as ct
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

# Enforce CPU-only and single-threaded BLAS/OpenMP before importing NumPy/SciPy
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh, eigvalsh, solve_triangular
from scipy.optimize import linear_sum_assignment

WS_ROOT = Path(__file__).resolve().parent
SOTA_ROOT = WS_ROOT.parent
REPO_ROOT = SOTA_ROOT.parent
VERIFIER_ROOT = REPO_ROOT / "data/official/verifiers"
KM_WIN_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt_v2\scripts_astra\_km")

if str(VERIFIER_ROOT) not in sys.path:
    sys.path.insert(0, str(VERIFIER_ROOT))
if KM_WIN_DIR.is_dir() and str(KM_WIN_DIR) not in sys.path:
    sys.path.insert(0, str(KM_WIN_DIR))

from dfthcsos.scoreinfra import costs_prepare as cp
from dfthcsos.scoreinfra import dfthc_math as dm
from dfthcsos.scoreinfra import reference as ref

SRC_105 = SOTA_ROOT / "chem_v9_105_gpu_lm_shape_strike"
SRC_106 = SOTA_ROOT / "chem_v9_106_gpu_v9_locking_strike"
SRC_100 = SOTA_ROOT / "chem_astra100_certify_gpu98_260m_allgreen"
SRC_101 = SOTA_ROOT / "chem_astra_gpu101_r10_r9_shape_cliff_sub250m"
SRC_90 = SOTA_ROOT / "chem_astra_gpu90_r10_r9_leafcure"
SRC_87 = SOTA_ROOT / "chem_astra87_m32_cptensor_compiler"
SRC_103 = SOTA_ROOT / "chem_v9_103_dynamic38_compiler"
SRC_110 = SOTA_ROOT / "chem_v9_110_colab_v9_and_1body_turbo"
SRC_112 = SOTA_ROOT / "chem_v9_112_hybrid_compiler_a1501"
SRC_DOORA = SOTA_ROOT / "chem_v4_council/door_a_dontcare_compiler"

M_PATH = SRC_105 / "M.npy"
CTX_PATH = SRC_105 / "context.npz"

N = 76
TRIL_I, TRIL_J = np.tril_indices(N)
D = len(TRIL_I)
DIAG_IDX = np.flatnonzero(TRIL_I == TRIL_J)
PAIR_SCALE = np.where(TRIL_I == TRIL_J, 1.0, np.sqrt(2.0))
AIM_GAP = 3.914912
NE = 113
UPPER_ENERGY = ref.UPPER_ENERGY

_M_MMAP = None
_CTX_CACHE = None
_FIXED_CACHE = None
_M_NORM_SQ = None


def peak_rss_bytes() -> int:
    """Return peak Windows process working set in bytes."""
    data = (ct.c_size_t * 12)()
    data[0] = ct.sizeof(data)
    ok = ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1), ct.byref(data), ct.sizeof(data))
    if not ok:
        raise ct.WinError()
    return int(data[1])


def current_rss_bytes() -> int:
    """Return current Windows process working set in bytes."""
    data = (ct.c_size_t * 12)()
    data[0] = ct.sizeof(data)
    ok = ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1), ct.byref(data), ct.sizeof(data))
    if not ok:
        raise ct.WinError()
    return int(data[3])


def check_rss_cap(cap_mb: float = 300.0) -> float:
    pk = peak_rss_bytes() / (1024.0 * 1024.0)
    if pk > cap_mb:
        raise MemoryError(f"Peak RSS {pk:.1f} MB exceeded {cap_mb:.1f} MB cap!")
    return pk


def sha256_file(path: str | Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get_M() -> np.ndarray:
    global _M_MMAP
    if _M_MMAP is None:
        _M_MMAP = np.load(M_PATH, mmap_mode="r")
    return _M_MMAP


def get_M_norm_sq() -> float:
    global _M_NORM_SQ
    if _M_NORM_SQ is None:
        M = get_M()
        s = 0.0
        for k in range(0, D, 192):
            blk = M[k : k + 192]
            s += float(np.vdot(blk, blk))
        _M_NORM_SQ = s
    return _M_NORM_SQ


def get_ctx() -> dict[str, Any]:
    global _CTX_CACHE
    if _CTX_CACHE is None:
        with np.load(CTX_PATH, allow_pickle=False) as z:
            _CTX_CACHE = {
                "base": z["base"].astype(np.float64),
                "g0": float(z["g0"]),
                "d": z["d"].astype(np.float64),
                "gap": float(z["gap"]),
            }
    return _CTX_CACHE


def get_fixed_shifts():
    global _FIXED_CACHE
    if _FIXED_CACHE is None:
        f = ref.load_fixed_shifts()
        S = dm.symmetric_from_lower(f["Hsym_lower"], N).astype(np.float64)
        beta = float(f["H1_I"].item()) - 0.5 * float(np.trace(S))
        ctx = get_ctx()
        h1_thc = ctx["base"] + 0.5 * NE * S - beta * np.eye(N)
        ecore = UPPER_ENERGY + NE * beta - ctx["g0"]
        _FIXED_CACHE = (f, S, beta, h1_thc, ecore)
    return _FIXED_CACHE


def pack_sym(h: np.ndarray) -> np.ndarray:
    return h[..., TRIL_I, TRIL_J] * PAIR_SCALE


def unpack_sym(z: np.ndarray) -> np.ndarray:
    h = np.empty(z.shape[:-1] + (N, N), dtype=np.float64)
    h[..., TRIL_I, TRIL_J] = z / PAIR_SCALE
    h[..., TRIL_J, TRIL_I] = z / PAIR_SCALE
    return h


def normalize_rows(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-30)


def pack_u(u: np.ndarray) -> np.ndarray:
    """Pack rank-1 projectors u u^T into isometric lower-triangle vector of len D=2926."""
    shape = u.shape[:-1]
    x = u.reshape(-1, N)
    out = np.empty((len(x), D), dtype=np.float64)
    for k in range(0, len(x), 128):
        blk = x[k : k + 128]
        out[k : k + 128] = blk[:, TRIL_I] * blk[:, TRIL_J] * PAIR_SCALE
    return out.reshape(shape + (D,))


def pack_sym_outer(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Pack symmetric outer product (u v^T + v u^T) into isometric vector."""
    return (u[..., TRIL_I] * v[..., TRIL_J] + v[..., TRIL_I] * u[..., TRIL_J]) * PAIR_SCALE


def build_Y(u: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Build packed two-body factor stack Y of shape (R*C, D). u:(R,B,N), w:(R,B,C)."""
    u_n = normalize_rows(u)
    R, B, C = w.shape
    Y = np.empty((R, C, D), dtype=np.float64)
    for r in range(R):
        P_r = pack_u(u_n[r])  # (B, D)
        Y[r] = w[r].T @ P_r
    return Y.reshape(R * C, D)


def tiled_matmul_M(A: np.ndarray, tile: int = 192) -> np.ndarray:
    """Compute A @ M where M is mmap'd (D, D) without copying M into RAM."""
    M = get_M()
    out = np.zeros_like(A, dtype=np.float64)
    for k in range(0, D, tile):
        sl = slice(k, k + tile)
        out += A[:, sl] @ M[sl]
    return out


def eval_e2_tiled(Y: np.ndarray, tile: int = 192) -> float:
    """Exact FP64 ||Y^T Y - M||_F in Hartree (tiled, zero catastrophic cancellation)."""
    M = get_M()
    s = 0.0
    for k in range(0, D, tile):
        sl = slice(k, k + tile)
        E_blk = Y[:, sl].T @ Y - M[sl]
        s += float(np.vdot(E_blk, E_blk))
    return math.sqrt(max(0.0, s))


def eval_metrics_from_u(
    u1: np.ndarray | None,
    u2: np.ndarray,
    w: np.ndarray,
    native_o: np.ndarray,
) -> dict[str, Any]:
    """Exact tiled FP64 metrics matching dfthcsos.scoreinfra.dfthc_math."""
    u2_n = normalize_rows(u2)
    Y = build_Y(u2_n, w)
    e2 = eval_e2_tiled(Y)

    ctx = get_ctx()
    _, S, beta, h1_thc, ecore = get_fixed_shifts()
    h1_prime = ctx["base"] - unpack_sym(native_o.ravel() @ Y)
    ev, V = np.linalg.eigh(h1_prime)

    if u1 is None:
        e1 = 0.0
    else:
        u1_n = normalize_rows(u1)
        overlaps = np.abs(u1_n @ V)
        ri, ci = linear_sum_assignment(-overlaps)
        matched = np.empty_like(ev)
        matched[ri] = ev[ci]
        h1_rec = np.einsum("j,jp,jq->pq", matched, u1_n, u1_n, optimize=True)
        e1 = float(np.linalg.norm(h1_rec - h1_prime))

    lam_h1 = float(np.sum(np.abs(ev)))
    lam_h2 = float(dm.lambda_h2(w, native_o))
    Lambda = lam_h1 + lam_h2
    e_sos = float(ecore - NE * beta - (lam_h1 - float(np.sum(ev))) - 0.5 * float(np.sum(native_o**2)))
    e_gap = float(UPPER_ENERGY - e_sos)
    gap_ok = 0.0 < e_gap <= 2.0 * Lambda
    lam_eff = math.sqrt(e_gap * (2.0 * Lambda - e_gap)) if gap_ok else float("nan")
    exact_eff = dm._exact_lambda_eff(ev, w, native_o, beta, ecore, NE, UPPER_ENERGY) if gap_ok else None
    if exact_eff is None or not math.isclose(lam_eff, exact_eff, rel_tol=1e-6):
        gap_ok = False
        lam_eff = float("nan")

    all_green = bool(
        gap_ok
        and e1 * 1e3 <= 20.0
        and e2 * 1e3 <= 20.0
        and e_gap > 3.914898
        and Lambda > 49.0
        and lam_eff < 47.0
    )
    return {
        "e1_mHa": e1 * 1e3,
        "e2_mHa": e2 * 1e3,
        "Lambda": Lambda,
        "E_SOS": e_sos,
        "E_gap": e_gap,
        "lambda_eff": lam_eff,
        "gap_in_domain": gap_ok,
        "all_green": all_green,
    }


def eval_angle_words(angle_words: np.ndarray, tree_edges: np.ndarray, w: np.ndarray, native_o: np.ndarray) -> dict[str, Any]:
    u_all = dm.reconstruct_u_vectors(angle_words.astype(np.float64) / 64.0, tree_edges)
    u1, u2 = dm.split_u_vectors(u_all, w)
    return eval_metrics_from_u(u1, u2, w, native_o)


def load_table(path: str | Path, is_continuous_105: bool = False) -> dict[str, Any]:
    """Load an .npz checkpoint, carefully handling H2_I native-offset convention."""
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    w = d["W"].astype(np.float64)
    h2_i = d["H2_I"].astype(np.float64)
    native_o = h2_i.copy() if is_continuous_105 else (h2_i - w.sum(axis=1))
    out = {
        "path": str(Path(path).resolve()),
        "sha256": sha256_file(path),
        "W": w,
        "native_o": native_o,
        "H2_I": h2_i,
        "U": d["U"].astype(np.float64),
    }
    if "angle_words" in d:
        out["angle_words"] = d["angle_words"].astype(np.uint8)
        out["tree_edges"] = d["tree_edges"].astype(np.int64)
        out["brot"] = int(d["brot"])
    return out


def save_physical_npz(
    path: str | Path,
    angle_words: np.ndarray,
    tree_edges: np.ndarray,
    w: np.ndarray,
    native_o: np.ndarray,
) -> str:
    """Save canonical 8-array physical 7-bit .npz table."""
    f, _, _, _, _ = get_fixed_shifts()
    u_all = dm.reconstruct_u_vectors(angle_words.astype(np.float64) / 64.0, tree_edges)
    u_all = normalize_rows(u_all)
    _, u2 = dm.split_u_vectors(u_all, w)
    h2_i = native_o + w.sum(axis=1)
    np.savez(
        path,
        brot=np.int64(7),
        tree_edges=tree_edges.astype(np.int64),
        angle_words=angle_words.astype(np.uint8),
        U=u2.astype(np.float64),
        W=w.astype(np.float64),
        H2_I=h2_i.astype(np.float64),
        H1_I=f["H1_I"],
        Hsym_lower=f["Hsym_lower"],
    )
    return sha256_file(path)


def spinfree_resources(shape: tuple[int, int, int], lambda_eff: float) -> dict[str, Any]:
    r, b, c = shape
    g = cp.SpinFreeData_V1(N=N, R=r, B=b, C=c, chi=10, beta=7)
    a = N + r * b
    costs = [g.outer_state_prep_qubit_cost(), g.inner_state_prep_qubit_cost()]
    persistent = 35 + sum(int(z["persistent"]) for z in costs)
    temp = max(128 - 35 - (a - 1).bit_length(), *(int(z["temporary"]) for z in costs))
    Q = persistent + temp
    outer = int(g.outer_state_prep())
    inner = int(g.inner_state_prep())
    givens = int(g.givens_rotations())
    T_nl = outer + inner + givens
    return {
        "shape": [r, b, c],
        "A": a,
        "H8": (a + 7) // 8,
        "H16": (a + 15) // 16,
        "H32": (a + 31) // 32,
        "Q": Q,
        "T_nl": T_nl,
        "outer": outer,
        "inner": inner,
        "givens": givens,
        "score_fn_coeff": float(lambda_eff * Q),
        "ccx_per_pass_for_200M": math.ceil(0.5 * (200e6 / (lambda_eff * Q) - T_nl)) - 1,
        "ccx_per_pass_for_235M": math.ceil(0.5 * (235e6 / (lambda_eff * Q) - T_nl)) - 1,
        "ccx_per_pass_for_244M": math.ceil(0.5 * (244e6 / (lambda_eff * Q) - T_nl)) - 1,
    }


def score_from_ccx(shape: tuple[int, int, int], lambda_eff: float, pass_ccx: int) -> float:
    res = spinfree_resources(shape, lambda_eff)
    return float(lambda_eff * res["Q"] * (res["T_nl"] + 2 * pass_ccx))


def rotate_copies(w: np.ndarray, o: np.ndarray, n: int = 160) -> tuple[np.ndarray, np.ndarray]:
    """Orthogonal copy-space rotations reducing lambda_h2 while preserving W W^T and o^T Y."""
    x = np.concatenate((w, (o + w.sum(1))[:, None, :]), axis=1)

    def energy(arr):
        return np.sum(np.abs(arr).sum(axis=1) ** 2, axis=1)

    rate = np.full(len(x), 0.001)
    eye = np.eye(w.shape[-1])
    val = energy(x)
    for it in range(n):
        eps = 10.0 ** (-4.0 - 4.0 * it / n)
        q = np.sqrt(x * x + eps * eps)
        g = x.swapaxes(-1, -2) @ (x / q * q.sum(axis=1, keepdims=True))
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


def solve_density_fista(base: np.ndarray, Y: np.ndarray, seed: np.ndarray | None = None, n: int = 1200) -> np.ndarray:
    """FISTA for the convex occupation-matrix dual on spectral box [0, 2]."""
    p = old = (pack_sym(1.5 * np.eye(N)) if seed is None else seed.copy())
    h = pack_sym(base)
    age = 0
    for i in range(n):
        grad = (Y @ p) @ Y + h
        vals, vecs = np.linalg.eigh(unpack_sym(p - grad / 7.5))
        x = pack_sym((vecs * vals.clip(0.0, 2.0)) @ vecs.T)
        dx = x - old
        if float(dx @ dx) < 1e-18 and i > 15:
            break
        if float((p - x) @ dx) > 0:
            age = 0
        p = x + (age / (age + 3.0)) * dx
        old = x
        age += 1
    return x


def correct_offsets_and_rotate(
    u2: np.ndarray,
    w: np.ndarray,
    iterations: int = 600,
    spin: int = 120,
    aim_gap: float = AIM_GAP,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Optimal gap-enforcing offsets + copy rotations minimizing lambda_eff (continuous 1-body)."""
    ctx = get_ctx()
    Y = build_Y(u2, w)
    d = solve_density_fista(ctx["base"], Y, ctx["d"], n=iterations)
    o = -(Y @ d).reshape(len(w), -1)
    vals = np.linalg.eigvalsh(ctx["base"] - unpack_sym(o.ravel() @ Y))
    fixedgap = ctx["g0"] - 2.0 * float(np.minimum(vals, 0.0).sum())
    if fixedgap < aim_gap:
        direction = normalize_rows(o)
        factor = math.sqrt(0.5 * float(np.sum(o * o)) / (aim_gap - fixedgap))
        w = w + (factor - 1.0) * (w @ direction[..., None]) * direction[:, None, :]
        o = o / factor
    w, o = rotate_copies(w, o, spin)
    Y = build_Y(u2, w)
    vals = np.linalg.eigvalsh(ctx["base"] - unpack_sym(o.ravel() @ Y))
    lam = float(np.abs(vals).sum()) + float(dm.lambda_h2(w, o))
    gap = ctx["g0"] - 2.0 * float(np.minimum(vals, 0.0).sum()) + 0.5 * float(np.sum(o * o))
    eff = math.sqrt(gap * (2.0 * lam - gap)) if 0 < gap <= 2 * lam else float("nan")
    return w, o, {"E_gap": gap, "Lambda": lam, "lambda_eff": eff}


def polish_offsets_for_e1_and_gap(
    u1: np.ndarray,
    u2: np.ndarray,
    w: np.ndarray,
    o_init: np.ndarray,
    maxiter: int = 60,
    aim_gap: float = AIM_GAP,
    lam_cap: float = 46.975,
) -> tuple[np.ndarray, np.ndarray]:
    """Optimize ONLY native offsets o (leaving e2 100.000% invariant!) to minimize e1^2
    while pinning E_gap >= aim_gap and lambda_eff <= lam_cap, followed by copy rotations.
    """
    from scipy.optimize import minimize

    ctx = get_ctx()
    u1_n = normalize_rows(u1)
    Y = build_Y(u2, w)  # (RC, D)
    R, B, C = w.shape
    w_sum = w.sum(axis=1)  # (R, C)
    w_l1 = np.sum(np.abs(w), axis=1)  # (R, C)
    base = ctx["base"]
    g0 = ctx["g0"]

    # Determine initial matching once (re-checked at end)
    h1_0 = base - unpack_sym(o_init.ravel() @ Y)
    ev0, V0 = np.linalg.eigh(h1_0)
    ri, ci = linear_sum_assignment(-np.abs(u1_n @ V0))
    # Map ideal eigenindex k -> submitted row index inv_map[k]
    inv_map = np.empty(N, dtype=int)
    inv_map[ci] = ri
    P_u1 = pack_u(u1_n[inv_map])  # (N, D) so matched sum_k ev[k] * P_u1[k] is packed H1_rec!
    # Wait: pack_sym(h1_prime) = sum_k ev[k] * pack_sym(v_k v_k^T)
    # Using exact analytic Hellmann-Feynman gradient d(ev_k)/d(o) = -Y @ pack_sym(v_k v_k^T)!

    def fg(x: np.ndarray):
        o = x.reshape(R, C)
        h1p = base - unpack_sym(o.ravel() @ Y)
        ev, V = np.linalg.eigh(h1p)
        # Re-match if needed (fast 76x76 Hungarian)
        ri_c, ci_c = linear_sum_assignment(-np.abs(u1_n @ V))
        matched_u1 = np.empty_like(u1_n)
        matched_u1[ci_c] = u1_n[ri_c]
        # H1_rec - h1p = sum_k ev[k] (u1_k u1_k^T - v_k v_k^T)
        h1_rec = np.einsum("k,kp,kq->pq", ev, matched_u1, matched_u1, optimize=True)
        diff = h1_rec - h1p  # symmetric (N, N)
        e1_sq = float(np.vdot(diff, diff))

        # Exact gradient of e1_sq w.r.t. h1p:
        # d(e1_sq)/d(h1p) = -2*diff + sum_k (2 * <diff, u1_k u1_k^T>) * (v_k v_k^T)
        coeff_ev = 2.0 * np.einsum("kp,pq,kq->k", matched_u1, diff, matched_u1)
        g_h1p = -2.0 * diff + np.einsum("k,pk,qk->pq", coeff_ev, V, V, optimize=True)

        # Gap and Lambda terms
        abs_ev = np.abs(ev)
        lam_h1 = float(abs_ev.sum())
        w_B = o + w_sum
        s_rc = w_l1 + np.abs(w_B)
        lam_h2 = 0.25 * float(np.sum(s_rc * s_rc))
        Lambda = lam_h1 + lam_h2
        neg_sum = float(np.minimum(ev, 0.0).sum())
        gap = g0 - 2.0 * neg_sum + 0.5 * float(np.sum(o * o))
        lam_eff = math.sqrt(max(1e-12, gap * (2.0 * Lambda - gap)))

        # Penalties: keep gap >= aim_gap (and pull lam_eff strictly <= lam_cap!)
        val = e1_sq
        gap_def = max(0.0, aim_gap + 2e-6 - gap)
        lam_exc = max(0.0, lam_eff - lam_cap)
        w_gap = 500.0
        w_lam = 2.0
        val += w_gap * (gap_def ** 2) + w_lam * (lam_exc ** 2)

        # Accumulate gradient w.r.t. o via d(h1p)/d(o_rc) = -X_rc -> g_o = -(Y @ pack_sym(g_h1p))
        # First add gap & lam_eff derivatives w.r.t. ev and o:
        g_ev = np.zeros(N, dtype=np.float64)
        g_o_direct = np.zeros((R, C), dtype=np.float64)

        if gap_def > 0.0:
            dg = -2.0 * w_gap * gap_def
            g_ev += dg * np.where(ev < 0.0, -2.0, 0.0)
            g_o_direct += dg * o
        if lam_exc > 0.0:
            dl = 2.0 * w_lam * lam_exc
            # d(lam_eff)/d(Lambda) = gap / lam_eff; d(lam_eff)/d(gap) = (Lambda - gap) / lam_eff
            d_Lam = dl * (gap / lam_eff)
            d_gap = dl * ((Lambda - gap) / lam_eff)
            g_ev += d_Lam * np.sign(ev) + d_gap * np.where(ev < 0.0, -2.0, 0.0)
            g_o_direct += d_Lam * (0.5 * s_rc * np.sign(w_B)) + d_gap * o

        g_h1p_total = g_h1p + np.einsum("k,pk,qk->pq", g_ev, V, V, optimize=True)
        g_o = -(Y @ pack_sym(g_h1p_total)).reshape(R, C) + g_o_direct
        return float(val), g_o.ravel()

    x0 = o_init.ravel().copy()
    bounds = [(float(v) - 0.06, float(v) + 0.06) for v in x0]
    res = minimize(fg, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": maxiter, "ftol": 1e-13})
    o_new = res.x.reshape(R, C)
    w_rot, o_rot = rotate_copies(w, o_new, n=100)
    return w_rot, o_rot


def refit_W_cpu(
    u2: np.ndarray,
    w: np.ndarray,
    sweeps: int = 6,
    eps: float = 1e-12,
    damp: float = 1.0,
    align_ref: bool = True,
) -> np.ndarray:
    """Exact conditional PSD block-Cholesky W refit on CPU using mmap'd M.npy."""
    u_n = normalize_rows(u2)
    R, B, C = w.shape
    Q_list = []
    L_list = []
    for r in range(R):
        P_r = pack_u(u_n[r])  # (B, D)
        G_rr = P_r @ P_r.T
        if eps > 0:
            G_rr = G_rr + eps * np.eye(B)
        L_r = np.linalg.cholesky(G_rr)
        Q_r = solve_triangular(L_r, P_r, lower=True, check_finite=False)
        L_list.append(L_r)
        Q_list.append(Q_r)

    Q_all = np.stack(Q_list, axis=0)  # (R, B, D)
    Q_flat = Q_all.reshape(R * B, D)
    corr = (Q_flat @ Q_flat.T).reshape(R, B, R, B).transpose(0, 2, 1, 3)  # (R, R, B, B)

    target = np.empty((R, B, B), dtype=np.float64)
    for r in range(R):
        QM = tiled_matmul_M(Q_all[r])
        target[r] = QM @ Q_all[r].T
    del Q_flat, Q_all, Q_list

    z = np.stack([L_list[r].T @ w[r] for r in range(R)], axis=0)  # (R, B, C)
    z_ref = z.copy()
    a = np.einsum("rsij,sjc->rsic", corr, z, optimize=True)  # (R, R, B, C)

    for _ in range(sweeps):
        for r in range(R):
            # Sum over all s != r of (corr[r,s] @ z[s]) (corr[r,s] @ z[s])^T
            # Note a[r, r] == z[r] since corr[r, r] == I
            Y_all = a[r].transpose(1, 0, 2).reshape(B, R * C)
            S_r = target[r] + z[r] @ z[r].T - Y_all @ Y_all.T
            S_r = 0.5 * (S_r + S_r.T)
            vals, vecs = np.linalg.eigh(S_r)
            z_new = vecs[:, -C:] * np.sqrt(np.clip(vals[-C:], 0.0, None))[None, :]
            if align_ref:
                U_p, _, Vt_p = np.linalg.svd(z_new.T @ z[r], full_matrices=False)
                z_new = z_new @ (U_p @ Vt_p)
            if damp < 1.0:
                z_new = (1.0 - damp) * z[r] + damp * z_new
            z[r] = z_new
            a[:, r] = np.einsum("sij,jc->sic", corr[:, r], z[r], optimize=True)

    w_out = np.empty_like(w)
    for r in range(R):
        zr = z[r]
        if align_ref:
            U_p, _, Vt_p = np.linalg.svd(zr.T @ z_ref[r], full_matrices=False)
            zr = zr @ (U_p @ Vt_p)
        w_out[r] = solve_triangular(L_list[r].T, zr, lower=False, check_finite=False)
    return w_out


def schur_curvature_all(angle_words: np.ndarray, tree_edges: np.ndarray, w: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Compute #104 local weight-eliminated Schur curvature (in Ha^2 / rad^2) for all two-body (R*B, 75) angles."""
    R, B, C = w.shape
    theta = angle_words[N:].astype(np.float64) * (np.pi / 64.0)
    U = np.zeros((R * B, N), dtype=np.float64)
    U[:, 0] = 1.0
    D_tan = np.zeros((R * B, N - 1, N), dtype=np.float64)
    for k, (p, c) in enumerate(tree_edges):
        cs = np.cos(theta[:, k])
        sn = np.sin(theta[:, k])
        up = U[:, p].copy()
        uc = U[:, c].copy()
        U[:, p] = cs * up - sn * uc
        U[:, c] = sn * up + cs * uc
        # Wait: for a rooted tree, child c is initially 0 before edge k!
        # Using exact forward recurrence matching dm.reconstruct_u_vectors:
        dp = D_tan[:, :k, p].copy()
        dc = D_tan[:, :k, c].copy()
        D_tan[:, :k, p] = cs[:, None] * dp - sn[:, None] * dc
        D_tan[:, :k, c] = sn[:, None] * dp + cs[:, None] * dc
        D_tan[:, k, p] = -sn * up - cs * uc
        D_tan[:, k, c] = cs * up - sn * uc

    U = U.reshape(R, B, N)
    D_tan = D_tan.reshape(R, B, N - 1, N)
    out = np.empty((R, B, N - 1), dtype=np.float64)
    for r in range(R):
        u_r = U[r]
        w_r = w[r]
        ov = u_r @ u_r.T
        gram = ov * ov
        L = np.linalg.cholesky(gram + eps * np.eye(B))
        g2 = np.einsum("ic,cd,id->i", w_r, w_r.T @ gram @ w_r, w_r, optimize=True)
        for j in range(0, B, 16):
            sl = slice(j, j + 16)
            d = D_tan[r, sl]
            cross = 2.0 * (d @ u_r.T) * ov[sl, None, :]
            nrm = 2.0 * (
                np.einsum("ikn,ikn->ik", d, d) * ov.diagonal()[sl, None]
                + np.einsum("ikn,in->ik", d, u_r[sl]) ** 2
            )
            a = solve_triangular(L, cross.reshape(-1, B).T, lower=True, check_finite=False)
            proj = np.einsum("ij,ij->j", a, a).reshape(nrm.shape)
            out[r, sl] = 2.0 * g2[sl, None] * np.maximum(0.0, nrm - proj)
    # Convert from rad^-2 to tick^-2 (1 tick = pi/64 rad)
    return out.reshape(R * B, N - 1) * ((np.pi / 64.0) ** 2)


def one_body_curvature(angle_words: np.ndarray, tree_edges: np.ndarray, u2: np.ndarray, w: np.ndarray, native_o: np.ndarray) -> np.ndarray:
    """Compute exact linearized 1-body squared-error curvature (Ha^2 / tick^2) for the first 76 rows."""
    ctx = get_ctx()
    Y = build_Y(u2, w)
    h1_prime = ctx["base"] - unpack_sym(native_o.ravel() @ Y)
    ev, V = np.linalg.eigh(h1_prime)
    u1 = dm.reconstruct_u_vectors(angle_words[:N].astype(np.float64) / 64.0, tree_edges)
    u1 = normalize_rows(u1)
    ri, ci = linear_sum_assignment(-np.abs(u1 @ V))
    lam_sq = np.empty(N, dtype=np.float64)
    lam_sq[ri] = ev[ci] ** 2

    amp = np.zeros((N, N), dtype=np.float64)
    amp[:, 0] = 1.0
    H = np.empty((N, N - 1), dtype=np.float64)
    theta = angle_words[:N].astype(np.float64) * (np.pi / 64.0)
    for k, (p, c) in enumerate(tree_edges):
        H[:, k] = 2.0 * lam_sq * amp[:, p] * ((np.pi / 64.0) ** 2)
        s2 = np.sin(theta[:, k]) ** 2
        amp[:, c] = amp[:, p] * s2
        amp[:, p] -= amp[:, c]
    return H


def mixed_rank_and_anf(angle_words: np.ndarray, batch_k: int) -> dict[str, Any]:
    """Compute exact M16 (4|7), M8 (3|8) mixed GF(2) ranks and M16 ANF {9,11,13} nonzeros for batch k."""
    A = len(angle_words)
    prev = np.zeros((A, 5), dtype=np.uint8) if batch_k == 0 else angle_words[:, 5 * (batch_k - 1) : 5 * batch_k]
    post = angle_words[:, 5 * batch_k : 5 * (batch_k + 1)]
    delta = (prev ^ post).astype(np.uint8)
    bits35 = np.unpackbits(delta[..., None], axis=-1, bitorder="little")[:, :, :7].reshape(A, 35)

    def gf2_rank(mat: np.ndarray) -> int:
        # mat: (rows, cols <= 35) uint8
        basis: dict[int, int] = {}
        # Pack columns as Python ints? Faster: pack rows as ints (<=35 bits)!
        packed = (mat.astype(np.uint64) @ (np.uint64(1) << np.arange(mat.shape[1], dtype=np.uint64))).tolist()
        for v in packed:
            v = int(v)
            while v:
                b = v.bit_length() - 1
                if b not in basis:
                    basis[b] = v
                    break
                v ^= basis[b]
        return len(basis)

    res = {}
    for M, name in ((16, "M16"), (8, "M8"), (32, "M32")):
        idx = np.arange(A)
        mixed = bits35 ^ bits35[idx % M] ^ bits35[(idx // M) * M] ^ bits35[0]
        res[f"rank_{name}"] = gf2_rank(mixed)

    # Check M16 ANF coefficients for masks 9, 11, 13 on complete banks (and partial bank check)
    H16_full = A // 16
    b16 = bits35[: H16_full * 16].reshape(H16_full, 16, 35)
    # Mobius transform over l in 0..15
    anf = b16.copy()
    for bit in range(4):
        step = 1 << bit
        for l in range(16):
            if l & step:
                anf[:, l, :] ^= anf[:, l ^ step, :]
    nz_9_11_13 = int(np.count_nonzero(anf[:, [9, 11, 13], :]))
    res["anf_9_11_13_nz"] = nz_9_11_13
    return res


def replay_official_low_rss(
    angle_words: np.ndarray | None,
    tree_edges: np.ndarray | None,
    u_all: np.ndarray | None,
    w: np.ndarray,
    native_o: np.ndarray,
    raw_fcidump: bool = False,
) -> dict[str, Any]:
    """Run unmodified dfthcsos.scoreinfra.dfthc_math evaluator under strict <=300 MB RSS.

    If raw_fcidump=False, builds a file-backed memmap TEI from verified M.npy (like #110, ~160 MB RSS).
    If raw_fcidump=True, parses the packaged FeMoCo76o113e.fcidump in a clean streaming pass into a
    file-backed float64 memmap so unmodified dfthc_math.evaluate_dfthc_* runs with RSS <= 300 MB!
    """
    _, S, beta, h1_thc, ecore = get_fixed_shifts()
    tei_file = WS_ROOT / ("_cache_raw_tei_f64.npy" if raw_fcidump else "_cache_m_tei_f64.npy")
    oei_file = WS_ROOT / ("_cache_raw_oei_f64.npy" if raw_fcidump else "_cache_m_oei_f64.npy")

    if not (tei_file.exists() and oei_file.exists()):
        if raw_fcidump:
            # Parse packaged FCIDUMP directly using official reader's format into memmap float64
            fcidump_path = ref.check_fcidump()
            assert sha256_file(fcidump_path) == ref.FCIDUMP_SHA256
            arr = np.lib.format.open_memmap(WS_ROOT / "_tmp_tei.npy", mode="w+", dtype=np.float64, shape=(N, N, N, N))
            arr[:] = 0.0
            oei = np.zeros((N, N), dtype=np.float64)
            ecore_f = 0.0
            in_header = True
            with open(fcidump_path, "r", encoding="utf-8") as fp:
                for line in fp:
                    s = line.strip()
                    if not s:
                        continue
                    if in_header:
                        if "&END" in s.upper() or "/" in s:
                            in_header = False
                        continue
                    parts = s.split()
                    val = float(parts[0])
                    p, q, r, t = int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])
                    if p == 0 and q == 0 and r == 0 and t == 0:
                        ecore_f = val
                    elif r == 0 and t == 0:
                        oei[p - 1, q - 1] = val
                        oei[q - 1, p - 1] = val
                    else:
                        # 8-fold chemist symmetry; store float32-rounded value matching official reference.py!
                        v32 = np.float64(np.float32(val))
                        i0, j0, k0, l0 = p - 1, q - 1, r - 1, t - 1
                        arr[i0, j0, k0, l0] = v32
                        arr[j0, i0, k0, l0] = v32
                        arr[i0, j0, l0, k0] = v32
                        arr[j0, i0, l0, k0] = v32
                        arr[k0, l0, i0, j0] = v32
                        arr[l0, k0, i0, j0] = v32
                        arr[k0, l0, j0, i0] = v32
                        arr[l0, k0, j0, i0] = v32
            arr.flush()
            del arr
            (WS_ROOT / "_tmp_tei.npy").replace(tei_file)
            np.save(oei_file, oei)
            assert abs(ecore_f - ecore) < 1e-9, f"ecore mismatch {ecore_f} vs {ecore}"
        else:
            M = get_M()
            arr = np.lib.format.open_memmap(WS_ROOT / "_tmp_tei.npy", mode="w+", dtype=np.float64, shape=(N, N, N, N))
            diag = np.arange(N)
            for k in range(0, D, 32):
                sl = slice(k, k + 32)
                x = unpack_sym(M[sl] / PAIR_SCALE[sl, None])
                x -= 0.5 * (TRIL_I[sl] == TRIL_J[sl])[:, None, None] * S
                x[:, diag, diag] -= 0.5 * S[TRIL_I[sl], TRIL_J[sl], None]
                arr[TRIL_I[sl], TRIL_J[sl]] = x
                arr[TRIL_J[sl], TRIL_I[sl]] = x
            arr.flush()
            del arr
            (WS_ROOT / "_tmp_tei.npy").replace(tei_file)
            tei_ro = np.load(tei_file, mmap_mode="r")
            oei = h1_thc + 0.5 * np.einsum("prrq->pq", tei_ro)
            np.save(oei_file, oei)
            del tei_ro

    tei_ro = np.load(tei_file, mmap_mode="r")
    oei = np.load(oei_file)
    ref_dict = {"oei": oei, "tei": tei_ro, "electrons": NE, "ecore": ecore}
    if angle_words is not None:
        assert tree_edges is not None
        res = dm.evaluate_dfthc_angle_words(
            angle_words, w, native_o, S, beta, ref_dict, brot=7, tree_edges=tree_edges, energy_upper=UPPER_ENERGY
        )
    else:
        assert u_all is not None
        res = dm.evaluate_dfthc_vectors(u_all, w, native_o, S, beta, ref_dict, energy_upper=UPPER_ENERGY)
    del tei_ro
    return res
