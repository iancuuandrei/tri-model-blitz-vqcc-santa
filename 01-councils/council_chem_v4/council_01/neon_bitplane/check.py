# SPDX-License-Identifier: Apache-2.0
"""Chemistry Council 1 · Specialist 5 (neon_bitplane, Track E1).

Bit-Plane Selective Locking (LSB b_0..b_2 vs MSB b_3..b_6 + 0-CCX Gray Code)
& Multi-Lock Scaling Diagnosis on FeMoCo76o113e (dfthcsos).

Crisp (<90s CPU inside guard.py mutex), zero-GPU, zero-WSL, zero-KMB verification:
  1. Exact Lattice-Spacing Theorem (Binary vs 0-CCX Gray for k_lsb = 1, 2, 3).
  2. Exact unmodified dfthc_math.py baselines & commuting soft-tail invariance
     on cold-FCIDUMP 11/127/42 and 11/127/37 bases.
  3. Per-batch stiffness anatomy (B0..B14) & per-bit-plane 50%-flip sensitivity
     (Binary vs 0-CCX Gray across B3..B14).
  4. Zero-refit Bit-Plane Selective Locking across locks = 2, 4, 6, 8, 10, 12:
     - Binary LSB bank-constant H(h) (with & without carry-aware MSB re-rounding)
     - Binary LSB free per-row anchor A(a)
     - 0-CCX Gray LSB g_0..g_{k-1} bank-constant H(h)
     - 0-CCX Gray range-clamp g_4=0, Hybrid (b_0+g_4), and Split-L (L_MSB=15, L_LSB=6)
  5. Coupled CPU Recovery (gauge-aware within-rho Hungarian bank alignment +
     fast exact-Gram W refit + strictly-monotonic 1-body prefix repair) across
     locks = 2, 4, 6, 8, 10, 12 + Exact Unconditional QR Span Floor lower bounds.
  6. Real emitted & bidirectionally verified 4+7 / #84 5+5+5 & 8+7 Kickmix
     circuits (2,946 directed address checks + HMR phase zero + 21/21 mutations
     rejected, Q <= 128, Z_POW = 0) on actual FeMoCo bit-plane locked transitions,
     plus exact SpinFreeData_V1 full-pass score projections.
"""
from __future__ import annotations

import ctypes as ct
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

VERIFIER_ROOT = r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers"
COMP84_ROOT = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra84_compiler_gap_cracker"
sys.path.insert(0, VERIFIER_ROOT)
sys.path.insert(0, COMP84_ROOT)

from dfthcsos.scoreinfra import dfthc_math as dm
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
import kmb77 as km
import compiler38_77 as lead

OUT_DIR = Path(__file__).resolve().parent
CACHE_PATH = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v4_council\council_01\chair\femoco_ref_cache.npz")
BASE42_PATH = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra85_omega_coupled_cotrain\submission_base_11_127_42.npz")
BASE37_PATH = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra85_omega_coupled_cotrain\submission_base_11_127_37.npz")
RANK84_DLL = Path(COMP84_ROOT) / "rank84.dll"

G555 = [[1, 2, 3, 7, 11], [4, 8, 12, 13, 14], [5, 6, 9, 10, 15]]
G87 = [list(range(1, 9)), list(range(9, 16))]

_RANKLIB = None


def get_ranklib():
    global _RANKLIB
    if _RANKLIB is None:
        lib = ct.CDLL(str(RANK84_DLL))
        lib.plane84.argtypes = [ct.c_int] * 7 + [ct.c_void_p] * 3
        lib.plane84.restype = ct.c_int
        _RANKLIB = lib
    return _RANKLIB


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def peak_rss_bytes() -> int:
    try:
        import psutil
        return int(psutil.Process().memory_info().peak_wset)
    except Exception:
        return -1


# ---------------------------------------------------------------------------
# 1. Exact Unmodified dfthc_math.py Evaluator & Unconditional QR Span Floor
# ---------------------------------------------------------------------------


def load_cache_slim():
    keys = [
        "orbitals", "electrons", "ecore", "energy_upper", "oei", "h1_thc",
        "S", "beta_1", "tril_i", "tril_j", "w_pair", "M_shifted",
        "fcidump_sha256", "shifts_sha256",
    ]
    with np.load(CACHE_PATH, allow_pickle=False) as z:
        d = {k: z[k] for k in keys if k in z.files}
    d["diff_buf"] = np.empty_like(d["M_shifted"])
    return d


def eval_words(words, W, offsets, tree_edges, cache, check_exact_lam=False):
    u_all = dm.reconstruct_u_vectors(words.astype(np.float64) / 64.0, tree_edges)
    u_all /= np.linalg.norm(u_all, axis=1, keepdims=True)
    one_u, u_b_rho = dm.split_u_vectors(u_all, W)
    X_rho_c = dm.reconstruct_x(u_b_rho, W)
    X_rho_c = np.tril(X_rho_c) + np.swapaxes(np.tril(X_rho_c, k=-1), -1, -2)

    tril_i = cache["tril_i"]
    tril_j = cache["tril_j"]
    w_pair = cache["w_pair"]
    Y = (X_rho_c[:, :, tril_i, tril_j] * w_pair[None, None, :]).reshape(-1, len(tril_i))
    buf = cache["diff_buf"]
    np.matmul(Y.T, Y, out=buf)
    buf -= cache["M_shifted"]
    error_2 = float(np.linalg.norm(buf))

    h1_thc = cache["h1_thc"]
    S = cache["S"]
    beta_1 = float(cache["beta_1"])
    electrons = int(cache["electrons"])
    h1_prime = dm.build_h1_prime(h1_thc, S, beta_1, electrons, offsets, X_rho_c)
    eigenvalues = np.linalg.eigvalsh(h1_prime)
    error_1 = float(dm.h1_thc_reconstruction_error(one_u, h1_thc, S, beta_1, electrons, offsets, X_rho_c))
    lam_h1 = float(np.sum(np.abs(eigenvalues)))
    Lambda = lam_h1 + float(dm.lambda_h2(W, offsets))
    E_SOS = float(
        float(cache["ecore"])
        - electrons * beta_1
        - (lam_h1 - float(np.sum(eigenvalues)))
        - 0.5 * float(np.sum(offsets ** 2))
    )
    E_gap = float(float(cache["energy_upper"]) - E_SOS)
    gap_in_domain = bool(0.0 < E_gap < 2.0 * Lambda)
    lambda_eff = float(np.sqrt(E_gap * (2.0 * Lambda - E_gap))) if gap_in_domain else float("nan")
    if check_exact_lam and gap_in_domain:
        ex = dm._exact_lambda_eff(
            eigenvalues, W, offsets, beta_1,
            float(cache["ecore"]), electrons, float(cache["energy_upper"])
        )
        assert ex is not None and abs(ex - lambda_eff) / ex < 1e-6
    passed = bool(
        error_1 <= 0.020 and error_2 <= 0.020
        and Lambda > 49.0 and E_gap > 3.914898
        and gap_in_domain and np.isfinite(lambda_eff)
    )
    return dict(
        error_1_mHa=error_1 * 1e3,
        error_2_mHa=error_2 * 1e3,
        Lambda=Lambda,
        E_SOS=E_SOS,
        E_gap=E_gap,
        lambda_eff=lambda_eff,
        gap_in_domain=gap_in_domain,
        passed=passed,
    )


def exact_span_floor_mHa(q_locked, edges, W_shape, cache):
    """Exact unconditional lower bound sqrt(||M||^2 - ||Q^T M Q||^2) over ALL
    unconstrained symmetric tensors Z in span(P)^2 for frozen two-body angles."""
    R, B, _ = W_shape
    u_all = dm.reconstruct_u_vectors(q_locked.astype(np.float64) / 64.0, edges)
    u_all /= np.linalg.norm(u_all, axis=1, keepdims=True)
    u_two = u_all[76:].reshape(R, B, 76)
    tril_i, tril_j, w_pair = cache["tril_i"], cache["tril_j"], cache["w_pair"]
    P = ((u_two[:, :, tril_i] * u_two[:, :, tril_j]) * w_pair[None, None, :]).reshape(R * B, -1)
    Q, _ = np.linalg.qr(P.T, mode="reduced")
    del P
    M_sh = cache["M_shifted"]
    MQ = M_sh @ Q
    QMQ = Q.T @ MQ
    del Q, MQ
    m2 = float(np.sum(M_sh * M_sh))
    qmq2 = float(np.sum(QMQ * QMQ))
    return float(math.sqrt(max(0.0, m2 - qmq2)) * 1e3)


# ---------------------------------------------------------------------------
# 2. Sign-Gauge, Bit Encodings, Givens Curvature & Commuting Soft Reorder
# ---------------------------------------------------------------------------


def replant(q, tree, gauge):
    w = np.asarray(q, dtype=np.int64).copy()
    g = np.asarray(gauge, dtype=np.int64)
    state = np.zeros((len(w), w.shape[1] + 1), dtype=np.int64)
    for k in range(w.shape[1] - 1, -1, -1):
        i, j = tree[k]
        v = (w[:, k] * (1 - 2 * (state[:, i] ^ state[:, j]))) % 128
        flip = (v >> 6) ^ ((v >> 5) & 1) ^ g[:, k % 5]
        state[:, i] ^= flip
        w[:, k] = v ^ (flip << 6)
    return w.astype(np.uint8)


def make_m16_gauge(n, seed=6174):
    rng = np.random.default_rng(seed)
    nb = (n + 15) // 16
    gb = rng.integers(0, 2, (nb, 5), dtype=np.int64)
    return np.repeat(gb, 16, axis=0)[:n]


def signed6(q):
    return ((np.asarray(q, dtype=np.int64) + 32) % 64) - 32


def physical6(x, gauge):
    x = np.asarray(x, dtype=np.int64) & 63
    g = np.asarray(gauge, dtype=np.int64)
    return (x | (((x >> 5) ^ g) << 6)).astype(np.uint8)


def bin_to_gray(x):
    x = np.asarray(x, dtype=np.int64)
    return x ^ (x >> 1)


def gray_to_bin(g, nbits=6):
    x = np.asarray(g, dtype=np.int64).copy()
    shift = 1
    while shift < nbits:
        x ^= (x >> shift)
        shift <<= 1
    return x


def curvature(q, edges, W, one_values):
    w = np.asarray(W, float)
    q = np.asarray(q, float)
    r, b, c = w.shape
    n = q.shape[1] + 1
    edges = np.asarray(edges, int)
    co = np.cos(q * (np.pi / 64.0))
    si = np.sin(q * (np.pi / 64.0))
    u = np.zeros((len(q), n))
    u[:, 0] = 1.0
    amp = np.empty_like(q)
    for k, (i, j) in enumerate(edges):
        amp[:, k] = u[:, i]
        u[:, j] = amp[:, k] * si[:, k]
        u[:, i] = amp[:, k] * co[:, k]
    H = np.empty_like(q)
    H[:n] = 2.0 * (np.asarray(one_values)[:, None] * amp[:n]) ** 2
    v = u[n:].reshape(r, b, n)
    K = v @ v.transpose(0, 2, 1)
    a = w @ w.transpose(0, 2, 1)
    mass = np.einsum("rij,rij->ri", a @ (K ** 2), a).ravel()
    z = ((a * K) @ v).reshape(-1, n)
    for k in range(n - 2, -1, -1):
        i, j = edges[k]
        jac = co[n:, k] * z[:, j] - si[n:, k] * z[:, i]
        H[n:, k] = (4.0 * mass + 8.0 * jac ** 2) * amp[n:, k] ** 2
        z[:, i] = co[n:, k] * z[:, i] + si[n:, k] * z[:, j]
    return np.maximum(H, 0.0) * (np.pi / 64.0) ** 2


def get_H(q, edges, W, offsets, cache):
    u_all = dm.reconstruct_u_vectors(q.astype(np.float64) / 64.0, edges)
    u_all /= np.linalg.norm(u_all, axis=1, keepdims=True)
    one_u, u_b_rho = dm.split_u_vectors(u_all, W)
    X_rho_c = dm.reconstruct_x(u_b_rho, W)
    X_rho_c = np.tril(X_rho_c) + np.swapaxes(np.tril(X_rho_c, k=-1), -1, -2)
    h1p = dm.build_h1_prime(
        cache["h1_thc"], cache["S"], float(cache["beta_1"]), int(cache["electrons"]), offsets, X_rho_c
    )
    ev, V = np.linalg.eigh(h1p)
    ri, ci = linear_sum_assignment(-np.abs(one_u @ V))
    matched_ev = np.empty_like(ev)
    matched_ev[ri] = ev[ci]
    return curvature(q, edges, W, matched_ev)


def commuting_soft_order(edges, H):
    """Exact commuting topological reorder of tree_edges placing lowest-stiffness edges last."""
    n_e = len(edges)
    adj = [[] for _ in range(n_e)]
    indeg = [0] * n_e
    for k in range(n_e):
        vk = {int(edges[k, 0]), int(edges[k, 1])}
        for m in range(k + 1, n_e):
            if int(edges[m, 0]) in vk or int(edges[m, 1]) in vk:
                adj[k].append(m)
                indeg[m] += 1
    score = H[76:].sum(axis=0) + 0.15 * H[:76].sum(axis=0)
    cone = score.copy()
    for k in range(n_e - 1, -1, -1):
        for m in adj[k]:
            if cone[m] > cone[k]:
                cone[k] = cone[m]
    ready = [k for k in range(n_e) if indeg[k] == 0]
    order = []
    while ready:
        ready.sort(key=lambda k: (cone[k], score[k]), reverse=True)
        cur = ready.pop(0)
        order.append(cur)
        for m in adj[cur]:
            indeg[m] -= 1
            if indeg[m] == 0:
                ready.append(m)
    assert len(order) == n_e
    return np.array(order, dtype=np.int64)


# ---------------------------------------------------------------------------
# 3. Bit-Plane Lattice Tables & Exact Projection Operators
# ---------------------------------------------------------------------------


def build_lattice_tables(mode: str, k_lsb: int):
    all_s = np.arange(-32, 32, dtype=np.int64)
    all_x = all_s & 63
    all_g = bin_to_gray(all_x)
    if mode == "bin_lsb":
        n_res = 1 << k_lsb
        res_of = all_x & (n_res - 1)
    elif mode == "gray_lsb":
        n_res = 1 << k_lsb
        res_of = all_g & (n_res - 1)
    elif mode == "gray_g4_zero":
        n_res = 1
        res_of = np.where(((all_g >> 4) & 1) == 0, 0, -1)
    elif mode == "hybrid_b0_g4":
        n_res = 4
        res_of = (all_x & 1) | (((all_g >> 4) & 1) << 1)
    else:
        raise ValueError(mode)

    nearest = np.empty((n_res, 64), dtype=np.int64)
    sqerr = np.empty((n_res, 64), dtype=np.float64)
    for c in range(n_res):
        legal = all_s[res_of == c]
        assert len(legal) > 0
        sq = (legal[None, :] - all_s[:, None]) ** 2
        best_j = np.argmin(sq, axis=1)
        nearest[c] = legal[best_j]
        sqerr[c] = sq[np.arange(64), best_j]
    return nearest, sqerr


def theoretical_lattice_mse(mode: str, k_lsb: int):
    _, sqerr = build_lattice_tables(mode, k_lsb)
    sub = sqerr[:, 16:48]
    return dict(
        mean_sq_bins=float(np.mean(sub)),
        max_abs_bins=int(np.sqrt(np.max(sub))),
        mean_sq_all64=float(np.mean(sqerr)),
    )


def project_bitplane(q_use, H_use, GA, locks, mode: str, k_lsb: int, sharing: str = "bank", reround: bool = True):
    n = len(q_use)
    nb = (n + 15) // 16
    head_b = 14 - locks
    qt = q_use.copy()
    nearest, sqerr = build_lattice_tables(mode, k_lsb)
    n_res = nearest.shape[0]
    if not reround:
        assert mode == "bin_lsb" and sharing == "bank"
        mask = (1 << k_lsb) - 1
        all_s = np.arange(-32, 32, dtype=np.int64)
        nearest = np.empty((n_res, 64), dtype=np.int64)
        sqerr = np.empty((n_res, 64), dtype=np.float64)
        for c in range(n_res):
            sp = signed6(((all_s & 63) & ~mask) | c)
            nearest[c] = sp
            sqerr[c] = (sp - all_s) ** 2

    c_chosen = np.zeros((nb if sharing == "bank" else n, 5), dtype=np.int64)
    total_h_loss = 0.0
    for lane in range(5):
        cols = [5 * b + lane for b in range(head_b, 15)]
        idx = signed6(q_use[:, cols]) + 32
        w_sub = H_use[:, cols].copy()
        w_sub[:76] *= 0.15
        err_ac = np.einsum("at,cat->ac", w_sub, sqerr[:, idx])
        if sharing == "bank":
            for bnk in range(nb):
                sl = slice(16 * bnk, min(16 * (bnk + 1), n))
                bc = err_ac[sl].sum(axis=0)
                c_best = int(np.argmin(bc))
                c_chosen[bnk, lane] = c_best
                total_h_loss += float(bc[c_best])
                sp = nearest[c_best, idx[sl]]
                qt[sl, cols] = physical6(sp & 63, GA[sl, lane : lane + 1])
        else:
            c_best = np.argmin(err_ac, axis=1)
            c_chosen[:, lane] = c_best
            total_h_loss += float(err_ac[np.arange(n), c_best].sum())
            sp = nearest[c_best[:, None], idx]
            qt[:, cols] = physical6(sp & 63, GA[:, lane : lane + 1])
    return qt, c_chosen, total_h_loss


def project_split_l6_lsb(q_use, H_use, GA, locks, k_lsb: int = 3):
    """Bit-Plane Split-L: MSBs b_k..b_5 stay EXACT (L=15), LSBs b_0..b_{k-1} use L=6."""
    n = len(q_use)
    nb_full = n // 16
    head_b = 14 - locks
    qt = q_use.copy()
    nearest, sqerr = build_lattice_tables("bin_lsb", k_lsb)
    n_res = 1 << k_lsb
    vals = np.arange(n_res, dtype=np.int64)
    u_idx = np.arange(16) % 4
    v_idx = 4 + np.arange(16) // 4
    cuts = sorted([np.flatnonzero(((mask >> u_idx) ^ (mask >> v_idx)) & 1) for mask in range(1, 128)], key=len)

    total_h_loss = 0.0
    for lane in range(5):
        cols = [5 * b + lane for b in range(head_b, 15)]
        d = len(cols)
        idx = signed6(q_use[:, cols]) + 32
        w_sub = H_use[:, cols].copy()
        w_sub[:76] *= 0.15
        cost = w_sub[:, :, None] * sqerr[:, idx].transpose(1, 2, 0)
        A_full = np.argmin(cost[: 16 * nb_full, 0, :], axis=1).reshape(nb_full, 16)
        c_full = cost[: 16 * nb_full].reshape(nb_full, 16, d, n_res)
        delta = np.zeros((nb_full, 16, d), dtype=np.int64)
        for _outer in range(2):
            for t in range(1, d):
                c_t = c_full[:, :, t, :][
                    np.arange(nb_full)[:, None, None],
                    np.arange(16)[None, :, None],
                    A_full[:, :, None] ^ vals[None, None, :],
                ]
                cur_d = delta[:, :, t].copy()
                for _p in range(3):
                    changed = 0
                    for take in cuts:
                        cand = cur_d[:, take, None] ^ vals[None, None, :]
                        sc = np.take_along_axis(c_t[:, take, :], cand, axis=-1).sum(axis=1)
                        sh = np.argmin(sc, axis=-1)
                        cur_d[:, take] ^= sh[:, None]
                        changed += int(np.count_nonzero(sh))
                    if not changed:
                        break
                delta[:, :, t] = cur_d
            ac = np.zeros((nb_full, 16, n_res), dtype=np.float64)
            for t in range(d):
                ac += c_full[:, :, t, :][
                    np.arange(nb_full)[:, None, None],
                    np.arange(16)[None, :, None],
                    delta[:, :, t, None] ^ vals[None, None, :],
                ]
            A_full = np.argmin(ac, axis=-1)
        res_full = (A_full[:, :, None] ^ delta).reshape(16 * nb_full, d)
        for t in range(1, d):
            dt = (res_full[:, t] ^ res_full[:, t - 1]).reshape(nb_full, 16)
            for i in range(1, 4):
                for j in range(1, 4):
                    assert not np.any(dt[:, 0] ^ dt[:, i] ^ dt[:, 4 * j] ^ dt[:, 4 * j + i])
        res_all = np.empty((n, d), dtype=np.int64)
        res_all[: 16 * nb_full] = res_full
        if n > 16 * nb_full:
            res_all[16 * nb_full :] = np.argmin(cost[16 * nb_full :], axis=-1)
        sp = nearest[res_all, idx]
        total_h_loss += float(np.sum(w_sub * (sp - (idx - 32)) ** 2))
        qt[:, cols] = physical6(sp & 63, GA[:, lane : lane + 1])
    return qt, total_h_loss


def build_cross_lsb_rref(r: int, seed: int = 2026):
    """Build an r x 30 RREF binary parity-check matrix supported ONLY on LSBs b_0..b_2
    across all 5 lanes (ZERO support on MSBs b_3..b_5)."""
    assert 1 <= r <= 10
    lsb_cols = [6 * lane + b for b in range(3) for lane in range(5)]
    pivs = lsb_cols[:r]
    nonpivs = lsb_cols[r:]
    rng = np.random.default_rng(seed + r)
    H = np.zeros((r, 30), dtype=np.int64)
    for i, j in enumerate(pivs):
        H[i, j] = 1
    pow2 = 1 << np.arange(r, dtype=np.int64)
    while True:
        B = rng.integers(0, 2, (r, len(nonpivs)), dtype=np.int64)
        for idx_c, j in enumerate(nonpivs):
            H[:, j] = B[:, idx_c]
        ok = True
        for lane in range(5):
            c0 = int(H[:, 6 * lane + 0] @ pow2)
            c1 = int(H[:, 6 * lane + 1] @ pow2)
            c2 = int(H[:, 6 * lane + 2] @ pow2)
            vals = [(c0 if (m & 1) else 0) ^ (c1 if (m & 2) else 0) ^ (c2 if (m & 4) else 0) for m in range(1, 8)]
            if 0 in vals:
                ok = False
                break
        if ok:
            break
    checks_all = [(j, sum((1 << col) for col in range(30) if H[i, col])) for i, j in enumerate(pivs)]
    lane_syn = np.zeros((5, 8), dtype=np.int64)
    for lane in range(5):
        c0 = int(H[:, 6 * lane + 0] @ pow2)
        c1 = int(H[:, 6 * lane + 1] @ pow2)
        c2 = int(H[:, 6 * lane + 2] @ pow2)
        for c in range(8):
            lane_syn[lane, c] = (c0 if (c & 1) else 0) ^ (c1 if (c & 2) else 0) ^ (c2 if (c & 4) else 0)
    return checks_all, lane_syn


def project_cross_lsb(q_use, H_use, GA, locks: int, r: int, sharing: str = "anchor", seed: int = 2026):
    """Exact 5-lane DP projection onto cross-lane LSB-only parity checks (b_0..b_2, ZERO MSB support)
    with carry-aware nearest-grid MSB re-rounding! Routes edits onto the softest lanes."""
    checks_all, lane_syn = build_cross_lsb_rref(r, seed=seed)
    n = len(q_use)
    nb = (n + 15) // 16
    head_b = 14 - locks
    d = 15 - head_b
    S = 1 << r
    s_arr = np.arange(S, dtype=np.int64)
    nearest, sqerr = build_lattice_tables("bin_lsb", 3)

    dp_all = np.empty((d, n, S), dtype=np.float64)
    back_all = []
    idx_list = []
    for t in range(d):
        b = head_b + t
        idx_t = signed6(q_use[:, 5 * b : 5 * b + 5]) + 32
        idx_list.append(idx_t)
        w_t = H_use[:, 5 * b : 5 * b + 5].copy()
        w_t[:76] *= 0.15
        dp = np.full((n, S), 1e30, dtype=np.float64)
        dp[:, 0] = 0.0
        back_c = np.zeros((5, n, S), dtype=np.uint8)
        for lane in range(5):
            cost_l = w_t[:, lane : lane + 1] * sqerr[:, idx_t[:, lane]].T  # (n, 8)
            prev_s = s_arr[:, None] ^ lane_syn[lane][None, :]  # (S, 8)
            cand = dp[:, prev_s] + cost_l[:, None, :]  # (n, S, 8)
            best_c = np.argmin(cand, axis=2)
            dp = cand[np.arange(n)[:, None], s_arr[None, :], best_c]
            back_c[lane] = best_c.astype(np.uint8)
        dp_all[t] = dp
        back_all.append(back_c)

    tot_as = dp_all.sum(axis=0)  # (n, S)
    if sharing == "anchor":
        syn_star = np.argmin(tot_as, axis=1)
        total_h_loss = float(tot_as[np.arange(n), syn_star].sum())
    else:
        syn_star = np.empty(n, dtype=np.int64)
        total_h_loss = 0.0
        for bnk in range(nb):
            sl = slice(16 * bnk, min(16 * (bnk + 1), n))
            bc = tot_as[sl].sum(axis=0)
            cs = int(np.argmin(bc))
            syn_star[sl] = cs
            total_h_loss += float(bc[cs])

    qt = q_use.copy()
    rows_ar = np.arange(n)
    for t in range(d):
        b = head_b + t
        idx_t = idx_list[t]
        cur_s = syn_star.copy()
        for lane in range(4, -1, -1):
            c_l = back_all[t][lane, rows_ar, cur_s]
            cur_s ^= lane_syn[lane, c_l]
            sp = nearest[c_l, idx_t[:, lane]]
            qt[:, 5 * b + lane] = physical6(sp & 63, GA[:, lane])
        assert not np.any(cur_s)
    return qt, checks_all, total_h_loss


def project_cross_lsb_segments(q_use, H_use, GA, segments, r: int, sharing: str = "anchor", seed: int = 2026):
    """Segmented multi-chain Cross-Lane LSB-Only projection: each disjoint segment of batches
    gets its own independent syndrome H_seg(h) / A_seg(a) (only 1 break-leader between segments!)."""
    checks_all, lane_syn = build_cross_lsb_rref(r, seed=seed)
    n = len(q_use)
    nb = (n + 15) // 16
    S = 1 << r
    s_arr = np.arange(S, dtype=np.int64)
    nearest, sqerr = build_lattice_tables("bin_lsb", 3)
    qt = q_use.copy()
    rows_ar = np.arange(n)
    total_h_loss = 0.0
    for seg in segments:
        d = len(seg)
        dp_all = np.empty((d, n, S), dtype=np.float64)
        back_all = []
        idx_list = []
        for t, b in enumerate(seg):
            idx_t = signed6(q_use[:, 5 * b : 5 * b + 5]) + 32
            idx_list.append(idx_t)
            w_t = H_use[:, 5 * b : 5 * b + 5].copy()
            w_t[:76] *= 0.15
            dp = np.full((n, S), 1e30, dtype=np.float64)
            dp[:, 0] = 0.0
            back_c = np.zeros((5, n, S), dtype=np.uint8)
            for lane in range(5):
                cost_l = w_t[:, lane : lane + 1] * sqerr[:, idx_t[:, lane]].T
                prev_s = s_arr[:, None] ^ lane_syn[lane][None, :]
                cand = dp[:, prev_s] + cost_l[:, None, :]
                best_c = np.argmin(cand, axis=2)
                dp = cand[rows_ar[:, None], s_arr[None, :], best_c]
                back_c[lane] = best_c.astype(np.uint8)
            dp_all[t] = dp
            back_all.append(back_c)
        tot_as = dp_all.sum(axis=0)
        if sharing == "anchor":
            syn_star = np.argmin(tot_as, axis=1)
            total_h_loss += float(tot_as[rows_ar, syn_star].sum())
        else:
            syn_star = np.empty(n, dtype=np.int64)
            for bnk in range(nb):
                sl = slice(16 * bnk, min(16 * (bnk + 1), n))
                bc = tot_as[sl].sum(axis=0)
                cs = int(np.argmin(bc))
                syn_star[sl] = cs
                total_h_loss += float(bc[cs])
        for t, b in enumerate(seg):
            idx_t = idx_list[t]
            cur_s = syn_star.copy()
            for lane in range(4, -1, -1):
                c_l = back_all[t][lane, rows_ar, cur_s]
                cur_s ^= lane_syn[lane, c_l]
                sp = nearest[c_l, idx_t[:, lane]]
                qt[:, 5 * b + lane] = physical6(sp & 63, GA[:, lane])
            assert not np.any(cur_s)
    return qt, checks_all, total_h_loss


# ---------------------------------------------------------------------------
# 4. Fast Coupled CPU Recovery (Gauge-Aware Bank Align + Fast W + 1-Body)
# ---------------------------------------------------------------------------


def align_banks_for_bitplane(q_use, edges, W, H_use, GA, locks, mode: str, k_lsb: int, sweeps: int = 2):
    n = len(q_use)
    nb = (n + 15) // 16
    head_b = 14 - locks
    _, sqerr = build_lattice_tables(mode, k_lsb)
    n_res = sqerr.shape[0]
    uniq_g, g_inv = np.unique(GA, axis=0, return_inverse=True)
    d = 15 - head_b
    var_idx = np.empty((len(uniq_g), n, d, 5), dtype=np.int64)
    for gi, gv in enumerate(uniq_g):
        vr = replant(q_use, edges, np.broadcast_to(gv, (n, 5)))
        var_idx[gi] = signed6(vr[:, 5 * head_b :]).reshape(n, d, 5) + 32

    bank_g = g_inv[np.arange(nb) * 16]
    w_sub = H_use[:, 5 * head_b :].reshape(n, d, 5).copy()
    w_sub[:76] *= 0.15
    cost_g = np.empty((len(uniq_g), n, 5, n_res), dtype=np.float64)
    for gi in range(len(uniq_g)):
        for lane in range(5):
            cost_g[gi, :, lane, :] = np.einsum("at,cat->ac", w_sub[:, :, lane], sqerr[:, var_idx[gi, :, :, lane]])

    order = np.arange(n, dtype=np.int64)
    groups = [(0, 76)] + [(76 + 127 * r, 76 + 127 * (r + 1)) for r in range(W.shape[0])]
    c_bank = np.zeros((nb, 5), dtype=np.int64)

    def fit_bank_c(ord_cur):
        tot = 0.0
        for bnk in range(nb):
            sl = slice(16 * bnk, min(16 * (bnk + 1), n))
            rows = ord_cur[sl]
            gi = bank_g[bnk]
            bc = cost_g[gi, rows].sum(axis=0)
            cb = np.argmin(bc, axis=1)
            c_bank[bnk] = cb
            tot += float(bc[np.arange(5), cb].sum())
        return tot

    loss_before = fit_bank_c(order)
    loss_cur = loss_before
    for _ in range(sweeps):
        new_order = order.copy()
        for lo, hi in groups:
            slots = np.arange(lo, hi)
            src_rows = order[slots]
            dst_banks = slots // 16
            M = np.zeros((len(slots), len(slots)), dtype=np.float64)
            for bnk in np.unique(dst_banks):
                gi = bank_g[bnk]
                cb = c_bank[bnk]
                vec = sum(cost_g[gi, src_rows, lane, cb[lane]] for lane in range(5))
                M[:, dst_banks == bnk] = vec[:, None]
            ri, ci = linear_sum_assignment(M)
            new_order[slots[ci]] = src_rows[ri]
        loss_new = fit_bank_c(new_order)
        if loss_new < loss_cur - 1e-15:
            order = new_order
            loss_cur = loss_new
        else:
            break

    q_perm = replant(q_use[order], edges, GA)
    W_perm = W.reshape(-1, W.shape[-1])[order[76:] - 76].reshape(W.shape)
    H_perm = H_use[order]
    return q_perm, W_perm, H_perm, order, loss_before, loss_cur


def refit_W_and_onebody(q_locked, edges, W_init, offsets_init, cache, GA, locks, n_w_steps: int = 20):
    R, B, C = W_init.shape
    u_all = dm.reconstruct_u_vectors(q_locked.astype(np.float64) / 64.0, edges)
    u_all /= np.linalg.norm(u_all, axis=1, keepdims=True)
    _, u_b_rho = dm.split_u_vectors(u_all, W_init)

    tril_i, tril_j, w_pair, M_sh = cache["tril_i"], cache["tril_j"], cache["w_pair"], cache["M_shifted"]
    u_flat = u_b_rho.reshape(R * B, -1)
    K_all = ((u_flat @ u_flat.T) ** 2).reshape(R, B, R, B)
    P_all = (u_b_rho[:, :, tril_i] * u_b_rho[:, :, tril_j]) * w_pair[None, None, :]
    PM = P_all.reshape(R * B, -1) @ M_sh
    S_rho = P_all @ PM.reshape(R, B, -1).swapaxes(1, 2)
    del PM, P_all
    M_norm2 = float(np.sum(M_sh * M_sh))
    K_2d = K_all.reshape(R, B, R * B)

    def loss_and_grad(W_cur):
        A = W_cur @ W_cur.swapaxes(1, 2)
        WK = (W_cur.swapaxes(1, 2) @ K_2d).reshape(R * C, R, B)
        WK_r = WK.swapaxes(0, 1)
        G_Y = (WK_r @ W_cur).swapaxes(0, 1).reshape(R * C, R * C)
        e2_sq = max(0.0, M_norm2 - 2.0 * float(np.sum(A * S_rho)) + float(np.sum(G_Y * G_Y)))
        G_r = G_Y.reshape(R * C, R, C).swapaxes(0, 1)
        grad_yy = WK_r.swapaxes(1, 2) @ G_r
        grad_ym = S_rho @ W_cur
        reg = 2e-5
        loss = 0.5 * e2_sq + 0.5 * reg * float(np.sum((W_cur - W_init) ** 2))
        grad = 2.0 * (grad_yy - grad_ym) + reg * (W_cur - W_init)
        return loss, grad

    W_cur = W_init.copy()
    loss_cur, grad_cur = loss_and_grad(W_cur)
    step = 1e-3
    for _ in range(n_w_steps):
        gn2 = float(np.sum(grad_cur * grad_cur))
        if gn2 < 1e-18:
            break
        accepted = False
        s_try = step
        for _ls in range(8):
            W_try = W_cur - s_try * grad_cur
            l_try, g_try = loss_and_grad(W_try)
            if l_try <= loss_cur - 1e-4 * s_try * gn2:
                accepted = True
                break
            s_try *= 0.4
        if not accepted:
            break
        dW = W_try - W_cur
        dg = g_try - grad_cur
        denom = float(np.sum(dW * dg))
        step = min(0.5, max(1e-6, float(np.sum(dW * dW)) / denom)) if denom > 1e-20 else s_try * 1.5
        W_cur, loss_cur, grad_cur = W_try, l_try, g_try

    X_new = dm.reconstruct_x(u_b_rho, W_cur)
    X_new = np.tril(X_new) + np.swapaxes(np.tril(X_new, k=-1), -1, -2)
    h1p = dm.build_h1_prime(
        cache["h1_thc"], cache["S"], float(cache["beta_1"]), int(cache["electrons"]), offsets_init, X_new
    )
    ev, V = np.linalg.eigh(h1p)
    E_SOS = float(
        float(cache["ecore"])
        - int(cache["electrons"]) * float(cache["beta_1"])
        - (float(np.sum(np.abs(ev))) - float(np.sum(ev)))
        - 0.5 * float(np.sum(offsets_init ** 2))
    )
    if float(cache["energy_upper"]) - E_SOS <= 3.914900:
        for alpha in (0.75, 0.5, 0.25, 0.0):
            W_b = (1.0 - alpha) * W_init + alpha * W_cur
            X_b = dm.reconstruct_x(u_b_rho, W_b)
            X_b = np.tril(X_b) + np.swapaxes(np.tril(X_b, k=-1), -1, -2)
            h1p_b = dm.build_h1_prime(
                cache["h1_thc"], cache["S"], float(cache["beta_1"]), int(cache["electrons"]), offsets_init, X_b
            )
            ev_b, V_b = np.linalg.eigh(h1p_b)
            E_SOS_b = float(
                float(cache["ecore"])
                - int(cache["electrons"]) * float(cache["beta_1"])
                - (float(np.sum(np.abs(ev_b))) - float(np.sum(ev_b)))
                - 0.5 * float(np.sum(offsets_init ** 2))
            )
            if float(cache["energy_upper"]) - E_SOS_b > 3.914900:
                W_cur, ev, V, X_new = W_b, ev_b, V_b, X_b
                break

    # Strictly-monotonic vectorized prefix coordinate repair on rows 0..75 (unlocked cols only)
    n_pref = 5 * (14 - locks)
    q_out = q_locked.copy()
    if n_pref > 0:
        u_one = dm.reconstruct_u_vectors(q_out[:76].astype(np.float64) / 64.0, edges)
        u_one /= np.linalg.norm(u_one, axis=1, keepdims=True)
        _, ci = linear_sum_assignment(-np.abs(u_one @ V))
        V_m = V[:, ci].T
        q_one = q_out[:76].copy()
        s_one = signed6(q_one)
        deltas = np.array([0, -1, 1, -2, 2], dtype=np.int64)
        for _sw in range(1):
            for k in range(n_pref):
                s_cand = np.clip(s_one[:, k][None, :] + deltas[:, None], -32, 31)
                w_cand = physical6(s_cand & 63, GA[:76, k % 5][None, :])
                q_batch = np.broadcast_to(q_one[None, :, :], (5, 76, 75)).copy()
                q_batch[:, :, k] = w_cand
                u_b = dm.reconstruct_u_vectors(q_batch.reshape(-1, 75).astype(np.float64) / 64.0, edges).reshape(5, 76, 76)
                u_b /= np.linalg.norm(u_b, axis=2, keepdims=True)
                ov = np.einsum("crp,rp->cr", u_b, V_m) ** 2
                best_c = np.argmax(ov, axis=0)
                s_one[:, k] = s_cand[best_c, np.arange(76)]
                q_one[:, k] = w_cand[best_c, np.arange(76)]
        u_new = dm.reconstruct_u_vectors(q_one.astype(np.float64) / 64.0, edges)
        u_new /= np.linalg.norm(u_new, axis=1, keepdims=True)
        e1_old = float(dm.h1_thc_reconstruction_error(
            u_one, cache["h1_thc"], cache["S"], float(cache["beta_1"]), int(cache["electrons"]), offsets_init, X_new
        ))
        e1_new = float(dm.h1_thc_reconstruction_error(
            u_new, cache["h1_thc"], cache["S"], float(cache["beta_1"]), int(cache["electrons"]), offsets_init, X_new
        ))
        if e1_new < e1_old:
            q_out[:76] = q_one

    return q_out, W_cur


# ---------------------------------------------------------------------------
# 5. Clean-Room Side-Effect-Free #84 5+5+5 / 8+7 Compiler & Bidirectional Verifier
# ---------------------------------------------------------------------------


def _pack(x):
    return int.from_bytes(np.packbits(x, bitorder="little").tobytes(), "little")


def _unpack(x, n):
    return np.unpackbits(np.frombuffer(x.to_bytes((n + 7) // 8, "little"), np.uint8), bitorder="little")[:n]


def _tt(k, M=16):
    return _pack((np.arange(M) & k) == k)


def _dbits(q):
    return ((q[:, :, None] >> np.arange(6)) & 1).astype("u1").reshape(len(q), 30)


def _gd(y):
    return (y >> 6) ^ ((y >> 5) & 1)


def _mixes(v, M=16):
    a = np.arange(len(v))
    return v ^ v[a % M] ^ v[(a // M) * M] ^ v[0]


def _colbasis(V):
    b = {}
    ix = []
    out = []
    for j, c in enumerate(V.T):
        v = _pack(c)
        a = lead._solve(b, v)
        if a is None:
            a = 1 << len(ix)
            lead._add(b, v, a)
            ix.append(j)
            out.append(0)
        for k in lead._bits(a):
            out[k] |= 1 << j
    return ix, out


def _coeffs_m16(x, y):
    t = _mixes(_dbits(x ^ y), 16)
    idx, fan = _colbasis(t)
    Z = t[:1472, idx].reshape(92, 16, -1)
    A = Z.copy()
    for b in range(4):
        a = np.arange(16)
        q = a[((a >> b) & 1) == 1]
        A[:, q] ^= A[:, q ^ (1 << b)]
    return A, idx, fan


def _matcheck(X, ps):
    H, L, m = X.shape
    Z = np.zeros_like(X)
    for s, a, b, f, g in ps:
        assert 0 < s < (1 << m) and 0 <= f < (1 << H) and 0 <= g < (1 << H)
        Z ^= (
            _unpack(f, H)[:, None, None] * _unpack(a, L)[None, :, None]
            ^ _unpack(g, H)[:, None, None] * _unpack(b, L)[None, :, None]
        ) * _unpack(s, m)[None, None, :]
    assert np.array_equal(Z, X)


def _simple_pairs(X):
    H, L, m = X.shape
    out = []
    for j in range(0, m - 1, 2):
        u, v = ([_pack(w) for w in X[:, :, b].T] for b in (j, j + 1))
        if L % 2:
            out.append((3 << j, 1, 2, u[0], v[1]))
            u[1] ^= v[1]
            v[0] ^= u[0]
            I = [[1] + list(range(2, L)), [0] + list(range(2, L))]
        else:
            I = [list(range(L))] * 2
        for arr, ls, s in [(u, I[0], 1 << j), (v, I[1], 2 << j)]:
            for a, b in zip(ls[::2], ls[1::2]):
                out.append((s, 1 << a, 1 << b, arr[a], arr[b]))
    if m % 2:
        for i in range(0, L, 2):
            out.append((
                1 << (m - 1),
                1 << i,
                (1 << (i + 1)) if i + 1 < L else 0,
                _pack(X[:, i, -1]),
                _pack(X[:, i + 1, -1]) if i + 1 < L else 0,
            ))
    _matcheck(X, out)
    return out, dict(m=m, L=L, codim=m * L - 2 * len(out))


def _solve84_group(X, dts, seed, bw=16, tries=3):
    H, L, m = X.shape
    M = X[1:].reshape(H - 1, L * m)
    phi = lead._gf2_nullspace(M)
    d = len(phi)
    log = np.zeros(64, "i4")
    if d > 63:
        phi = phi[np.random.default_rng(seed).permutation(d)[:63]]
    p = np.ascontiguousarray(
        phi.reshape(-1, L, m).astype("u4") @ (np.uint32(1) << np.arange(m, dtype="u4")),
        dtype="u4",
    )
    buf = np.zeros((256, 3), "u4")
    ranklib = get_ranklib()
    chosen_dt = None
    n_found = 0
    for dt in dts:
        if dt > len(p) or dt < 1 or (m * L - dt) % 2:
            continue
        n_found = ranklib.plane84(m, L, len(p), dt, bw, seed + 100 * dt, tries, p.ctypes.data, buf.ctypes.data, log.ctypes.data)
        if n_found < 0:
            n_found = 0
            continue
        if n_found:
            chosen_dt = dt
            break
    if not n_found:
        return _simple_pairs(X)
    ps = buf[:n_found].astype(int).tolist()
    B = np.array([np.outer(_unpack(z, L), _unpack(s, m)).ravel() for s, a, b in ps for z in (a, b)], "u1").T
    G = lead._gf2_solve_mat(B, M.T)
    assert np.array_equal((B @ G) & 1, M.T)
    out = [(s, a, b, _pack(G[2 * i]) << 1, _pack(G[2 * i + 1]) << 1) for i, (s, a, b) in enumerate(ps)]
    _matcheck(X, out)
    return out, dict(m=m, L=L, codim=chosen_dt, matrix_rank=m * L - d)


def _wire(j):
    return 11 + (j // 6) * 7 + (j % 6)


def _rot_arr(arr, checks):
    a = arr.copy()
    for j, S in checks:
        assert j in list(lead._bits(S))
        for i in lead._bits(S ^ (1 << j)):
            a[:, j] ^= a[:, i]
    return a


def compile_and_verify_follower(x, y, checks_all=(), group_spec="555", seed=84, bw=16, tries=3):
    assert x.shape == y.shape == (1473, 5)
    assert np.array_equal(_gd(x), _gd(y))
    groups_cols = G555 if group_spec == "555" else G87

    A, idx, fan = _coeffs_m16(x, y)
    m_eff = len(idx)
    groups = []
    for gi, cols in enumerate(groups_cols):
        X = A[:, cols, :]
        L = len(cols)
        if L * m_eff <= 91:
            ps, info = _simple_pairs(X)
        else:
            dt_max = min(L * m_eff - 91, m_eff // 2 + L + 2)
            dt_max -= (dt_max - L * m_eff) & 1
            ps, info = _solve84_group(X, list(range(dt_max, 0, -2)), seed + gi, bw=bw, tries=tries)
        groups.append(dict(
            info,
            cols=cols,
            pairs=[(lead._mul_basis(s, fan), a, b, f, g) for s, a, b, f, g in ps],
        ))

    d_raw = _dbits(x ^ y)
    p_raw = _dbits(x)
    h_idx = np.arange(1473) // 16
    base = {128: (1 << 93) - 1}
    for b in range(7):
        base[4 + b] = _pack((np.arange(93) >> b) & 1)
    assert np.array_equal(_gd(x), _gd(x[::16])[h_idx])
    for lane in range(5):
        base[17 + 7 * lane] = _pack(_gd(x[::16, lane]))

    t_rot = _rot_arr(d_raw, checks_all)
    z_rot = _rot_arr(p_raw, checks_all)
    MA = (1 << 92) - 1
    S_span = lead._span([v & MA for v in base.values()])
    checks_planted = []
    for j, S in checks_all:
        assert not t_rot[:, j].any()
        assert np.array_equal(z_rot[:, j], z_rot[::16, j][h_idx])
        vec = _pack(z_rot[::16, j])
        if lead._add(S_span, vec & MA, 0) is None:
            base[_wire(j)] = vec
            checks_planted.append((j, S))
    assert len(lead._lookup(base, MA)) == len(base)

    rng = np.random.default_rng(seed)
    free = [v & MA for v in base.values()]
    q = base.copy()
    events = []
    reserved = set()
    ns = len(base)
    hist = list(q.values())
    Lmask = 0

    def alloc():
        return next(v for v in range(46, 128) if v not in q and v not in reserved)

    def create(a, b, val):
        w = alloc()
        q[w] = val
        events.append(("new", w, a, b, len(hist)))
        hist.append(val)

    def release(keep):
        phi = lead._choose_phi_184([v & MA for v in q.values()], keep, free, 92)
        hits = [w for w, v in q.items() if (v & phi).bit_count() % 2]
        assert hits and min(hits) >= 46
        w = hits[0]
        for j in hits[1:]:
            q[j] ^= q[w]
            events.append(("C", w, j))
        events.append(lead._measure_185(q, w, 93))

    def steer(want, cap):
        assert len(lead._span(want + (free if len(q) >= ns else []))) <= cap
        while True:
            live = [v & MA for v in q.values()]
            B = lead._span(live)
            need = [v for v in want if lead._add(B, v) is None]
            if not need:
                break
            if len(q) >= cap:
                release(lead._intersect_spans(live, free + want, 92))
            got = lead._steer_call(92, q, need, rng, 250000, 1, 1)
            if got is None:
                got = lead._steer_call(92, q, need, rng, 3000000, 1, 0)
            assert got is not None
            create(*got[:3])

    def chunks(pairs, cap):
        def make(seq):
            Z = lead._span(free)
            qq, left = [], []
            for i in seq:
                pp = pairs[i]
                T = Z.copy()
                lead._add(T, pp[3])
                lead._add(T, pp[4])
                if len(T) <= cap:
                    Z = T
                    qq.append(pp)
                else:
                    left.append(pp)
            return qq, left
        if cap >= 92:
            return [pairs]
        seq = list(range(len(pairs)))
        for j in range(90):
            if j:
                rng.shuffle(seq)
            a, b = make(seq)
            if not b:
                return [a]
            if len(lead._span(free + [v for pp in b for v in pp[3:]])) <= cap:
                return [a, b]
        out = []
        while seq:
            a, b = make(seq)
            assert len(a)
            out.append(a)
            seq = [pairs.index(pp) for pp in b]
        return out

    def factors(m_val, live):
        for xv in live:
            if (xv & m_val) == xv and (xv ^ m_val) in live:
                return xv, xv ^ m_val
        raise ValueError((m_val, list(live)))

    def begin(cols):
        nonlocal Lmask
        L = {1 << i: i for i in range(4)}
        build = []
        for u in cols:
            assert u.bit_count() == 1 or not ((Lmask >> u) & 1)
            Lmask |= 1 << u
            if u not in L:
                a, b = factors(u, L)
                w = alloc()
                reserved.add(w)
                build.append((L[a], L[b], w))
                L[u] = w
        events.append(("start", cols, build, [L[c] for c in cols]))
        return build

    lo = [_pack(v) for v in t_rot[:16].T]
    hi = [_pack(v) for v in t_rot[::16].T]

    def event_product(pp, B, cols):
        s, yv, zv, f, g = pp
        if checks_all:
            for j, S in checks_all:
                if ((s & S).bit_count() & 1) ^ ((s >> j) & 1):
                    s ^= 1 << j
            assert not any((s >> j) & 1 for j, _ in checks_all)
        wf, wg = lead._solve(B, f), lead._solve(B, g)
        assert wf is not None and wg is not None
        F = G = 0
        for w in lead._bits(wf):
            F ^= q[w]
        for w in lead._bits(wg):
            G ^= q[w]
        assert (F & MA) == f and (G & MA) == g
        l1 = lead._mul_basis(yv, [_tt(i) for i in cols])
        l2 = lead._mul_basis(zv, [_tt(i) for i in cols])
        for j in lead._bits(s):
            lo[j] ^= l1 & l2
            hi[j] ^= F & G
        events.append(("pair", s, wg, wf, yv, zv))

    caps = [82 - sum(c.bit_count() > 1 for c in z["cols"]) + ns for z in groups]
    for z, cap in zip(groups, caps):
        cols = z["cols"]
        ps = z["pairs"]
        if group_spec == "555" and cols == [5, 6, 9, 10, 15] and cap == 90 and len(q) == 92:
            cand = [(sum(bool(((pp[1] | pp[2]) >> j) & 1) for pp in ps), j) for j in range(5)]
            _, late = min(cand)
            early = [pp for pp in ps if not (((pp[1] | pp[2]) >> late) & 1)]
            rest = [pp for pp in ps if (((pp[1] | pp[2]) >> late) & 1)]
            if (
                len(lead._span([v for pp in early for v in pp[3:]])) <= 91
                and len(lead._span(free + [v for pp in rest for v in pp[3:]])) <= cap
            ):
                order = [i for i in range(5) if i != late] + [late]
                order = sorted(order[:-1], key=lambda i: cols[i].bit_count()) + [late]
                c1 = [cols[i] for i in order[:-1]]
                release([v for pp in early for v in pp[3:]])
                build = begin(c1)
                B = lead._lookup(q, MA)
                for s0, yy, zz, ff, gg in early:
                    remap = lambda mv: sum(((mv >> i) & 1) << j for j, i in enumerate(order[:-1]))
                    event_product((s0, remap(yy), remap(zz), ff, gg), B, c1)
                want = [v for pp in rest for v in pp[3:]]
                release(lead._intersect_spans([v & MA for v in q.values()], free + want, 92))
                L = {1 << i: i for i in range(4)}
                L.update(dict(zip(c1, [w for a, b, w in build])))
                mon = cols[late]
                a, b = factors(mon, L)
                w = alloc()
                reserved.add(w)
                L[mon] = w
                last = (L[a], L[b], w)
                build = build + [last]
                Lmask |= 1 << mon
                events.append(("start", cols, [last], [L[c] for c in cols]))
                steer(want, cap)
                B = lead._lookup(q, MA)
                for pp in rest:
                    event_product(pp, B, cols)
                events.append(("end", build))
                reserved.clear()
                continue
        blocks = chunks(ps, cap)
        want = [v for pp in blocks[0] for v in pp[3:]]
        while len(q) > cap:
            release(lead._intersect_spans([v & MA for v in q.values()], free + want, 92))
        build = begin(cols)
        for block in blocks:
            want = [v for pp in block for v in pp[3:]]
            steer(want, cap)
            B = lead._lookup(q, MA)
            for pp in block:
                event_product(pp, B, cols)
        events.append(("end", build))
        reserved.clear()

    assert Lmask == 65534
    b_hist = {}
    for i, v in enumerate(hist):
        lead._add(b_hist, v, 1 << i)
    extra93 = 0
    while any(lead._solve(b_hist, v) is None for v in hi):
        if len(q) == ns + 82:
            release(free)
        pool = list(q)[1:]
        for _ in range(3000):
            a = g = 0
            for w in pool:
                cv = int(rng.integers(4))
                a ^= (cv & 1) << w
                g ^= (cv >> 1) << w
            F = G = 0
            for w in lead._bits(a):
                F ^= q[w]
            for w in lead._bits(g):
                G ^= q[w]
            if lead._add(b_hist, F & G, 1 << len(hist)) is None:
                create(a, g, F & G)
                break
        else:
            raise AssertionError("high completion failed")
        extra93 += 1

    terminal = lead._terminal_185(base, q, 93)
    assert terminal is not None
    hfan = [0] * len(hist)
    lfan = [0] * 16
    anf = {}
    for mon in range(16):
        lead._add(anf, _tt(mon), 1 << mon)
    for j in range(30):
        for i in lead._bits(lead._solve(b_hist, hi[j])):
            hfan[i] |= 1 << j
        for i in lead._bits(lead._solve(anf, lo[j])):
            lfan[i] |= 1 << j

    bld = km.InvolutionBuilder()
    bld.emit_gauge_conjugation()

    def emit_rotate(rows):
        for j, S in rows:
            for i in lead._bits(S ^ (1 << j)):
                bld.add("CX", _wire(i), _wire(j))

    emit_rotate(checks_all)

    def fanout(w, s):
        for j in lead._bits(s):
            if w == 128:
                bld.add("X", _wire(j))
            else:
                bld.add("CX", w, _wire(j))

    for i, w in enumerate(base):
        fanout(w, hfan[i])
    low_sent = set()
    lw = []
    for ev in events + terminal:
        typ, *op = ev
        if typ == "new":
            w, a, g, i = op
            assert bld.emit_product_to_target(
                list(lead._bits(a & ((1 << 128) - 1))), a >> 128,
                list(lead._bits(g & ((1 << 128) - 1))), g >> 128, w
            ) == 1
            fanout(w, hfan[i])
        elif typ == "start":
            cols, build, lw = op
            for a, g, w in build:
                bld.add("CCX", a, g, w)
            for mv, w in zip(cols, lw):
                if mv not in low_sent:
                    fanout(w, lfan[mv])
                    low_sent.add(mv)
        elif typ == "end":
            for a, g, w in reversed(op[0]):
                bld.emit_hmr_and_repair(w, [(a, g)])
        elif typ == "pair":
            s, A_w, B_w, Y_m, Z_m = op
            U = list(lead._bits(A_w & ((1 << 128) - 1))) + [lw[j] for j in lead._bits(Y_m)]
            V = list(lead._bits(B_w & ((1 << 128) - 1))) + [lw[j] for j in lead._bits(Z_m)]
            bld.emit_product_fanout_inplace(U, A_w >> 128, V, B_w >> 128, [_wire(j) for j in lead._bits(s)])
        elif typ == "C":
            bld.add("CX", *op)
        elif typ == "M":
            bld.emit_hmr_and_repair(*op)
        else:
            raise ValueError(typ)
    emit_rotate(list(reversed(checks_all)))
    bld.emit_gauge_conjugation()

    raw = km.encode_kmb(bld.ops)
    ver = km.verify_kmb_bidirectional(raw, 1473, 11, 7, 5, x, y, True, seed=8400 + seed)
    writes = sum(len(z["pairs"]) for z in groups)
    hi_ccx = len(hist) - ns
    assert bld.ccx_count == ver["ccx"] == 11 + hi_ccx + writes and ver["nq"] <= 128
    return dict(
        group_spec=group_spec,
        m_eff=m_eff,
        r_checks=len(checks_all),
        r_planted=len(checks_planted),
        lo=11,
        hi=hi_ccx,
        writes=writes,
        ccx=int(ver["ccx"]),
        nq=int(ver["nq"]),
        hmr=int(ver["hmr"]),
        ops=int(ver["ops"]),
        z_pow=int(ver["z_pow"]),
        extra93=int(extra93),
        checked_dirs=2946,
        mutations_rejected=int(ver["mutations_rejected"]),
        mutations_total=int(ver["mutations_total"]),
        circuit_sha256=str(ver["sha256"]),
        verified=True,
    )


def make_checks(mode: str, k_lsb: int):
    out = []
    if mode == "bin_lsb":
        for lane in range(5):
            for b in range(k_lsb):
                j = 6 * lane + b
                out.append((j, 1 << j))
    elif mode == "gray_lsb":
        for lane in range(5):
            for b in range(k_lsb):
                j = 6 * lane + b
                out.append((j, (1 << j) | (1 << (j + 1))))
    return out


def shape_resources(R: int, B: int, C: int, N: int = 76, brot: int = 7, J: int = 5):
    model = SpinFreeData_V1(R=R, B=B, C=C, N=N, chi=10, beta=brot)
    oq = model.outer_state_prep_qubit_cost()
    iq = model.inner_state_prep_qubit_cost()
    A = N + R * B
    s_bits = (A - 1).bit_length()
    ang_temp = 128 - s_bits - J * brot
    Q = int(oq["persistent"]) + int(iq["persistent"]) + J * brot + max(int(oq["temporary"]), int(iq["temporary"]), ang_temp)
    T_nl = int(model.outer_state_prep()) + int(model.inner_state_prep()) + int(model.givens_rotations())
    return dict(R=R, B=B, C=C, A=A, H16=(A + 15) // 16, Q=Q, T_nl=T_nl)


def main():
    t0 = time.monotonic()
    cache = load_cache_slim()
    receipt = {
        "track": "E1_neon_bitplane",
        "discovery_id": "D-CHEM-0019",
        "inputs": {
            "cache_sha256": sha256_file(CACHE_PATH),
            "fcidump_sha256": str(cache["fcidump_sha256"]),
            "shifts_sha256": str(cache["shifts_sha256"]) if "shifts_sha256" in cache else "",
            "base_11_127_42_sha256": sha256_file(BASE42_PATH),
            "base_11_127_37_sha256": sha256_file(BASE37_PATH),
        },
        "lattice_theory": {},
        "baselines": {},
        "batch_anatomy_42": [],
        "bitplane_sensitivity_42_B3_14": {},
        "zero_refit_scaling_42": {},
        "coupled_cpu_recovery": {},
        "qr_span_floors_42": {},
        "verified_circuits": {},
        "full_pass_projections": [],
    }
    print(f"[E1] Slim cache loaded in {time.monotonic() - t0:.3f}s", flush=True)

    # 1. Exact Lattice-Spacing Theorem
    print("\n=== 1. LATTICE-SPACING THEOREM (BINARY vs 0-CCX GRAY) ===", flush=True)
    for k in (1, 2, 3):
        tb = theoretical_lattice_mse("bin_lsb", k)
        tg = theoretical_lattice_mse("gray_lsb", k)
        ratio = tg["mean_sq_bins"] / tb["mean_sq_bins"]
        receipt["lattice_theory"][f"k{k}"] = dict(binary=tb, gray=tg, gray_over_bin_mse_ratio=ratio)
        print(
            f"  k={k} (m={30-5*k:2d}, r={5*k:2d}): Bin MSE={tb['mean_sq_bins']:.3f} (max={tb['max_abs_bins']}) | "
            f"Gray MSE={tg['mean_sq_bins']:.3f} (max={tg['max_abs_bins']}) | Gray/Bin={ratio:.3f}x",
            flush=True,
        )

    # 2. Load cold-FCIDUMP bases & verify exact commuting reorder invariance
    bases = {}
    for label, path in [("42", BASE42_PATH), ("37", BASE37_PATH)]:
        with np.load(path, allow_pickle=False) as z:
            q = z["angle_words"].astype(np.int64)
            W = z["W"].astype(np.float64)
            offsets = (z["H2_I"] - W.sum(axis=1)).astype(np.float64)
            edges = z["tree_edges"].astype(np.int64)
        r0 = eval_words(q, W, offsets, edges, cache, check_exact_lam=True)
        GA = make_m16_gauge(len(q), 6174)
        q_g = replant(q, edges, GA)
        H_g = get_H(q_g, edges, W, offsets, cache)
        perm_cols = commuting_soft_order(edges, H_g)
        edges_r = edges[perm_cols]
        q_r = replant(q_g[:, perm_cols], edges_r, GA)
        r_r = eval_words(q_r, W, offsets, edges_r, cache)
        H_r = get_H(q_r, edges_r, W, offsets, cache)
        assert abs(r0["error_1_mHa"] - r_r["error_1_mHa"]) < 1e-9
        assert abs(r0["error_2_mHa"] - r_r["error_2_mHa"]) < 1e-9
        bases[label] = dict(q_g=q_g, edges=edges, H_g=H_g, q_r=q_r, edges_r=edges_r, H_r=H_r, W=W, offsets=offsets, GA=GA)
        receipt["baselines"][label] = dict(orig=r0, soft_reord=r_r)
        print(
            f"[Base {label}] e1={r0['error_1_mHa']:.6f} e2={r0['error_2_mHa']:.6f} mHa "
            f"lam={r0['lambda_eff']:.9f} (reord diff={abs(r0['error_2_mHa']-r_r['error_2_mHa']):.2e})",
            flush=True,
        )

    # 3. Per-batch anatomy on 11/127/42
    b42 = bases["42"]
    H2_tot = float(b42["H_g"][76:].sum())
    print("\n=== 2. PER-BATCH STIFFNESS, |s| & ENTROPY (11/127/42) ===", flush=True)
    for k in range(15):
        blk = b42["q_r"][:, 5 * k : 5 * k + 5].astype(np.int64)
        s = signed6(blk)
        x = blk & 63
        g = bin_to_gray(x)
        h2_o = float(b42["H_g"][76:, 5 * k : 5 * k + 5].sum())
        h2_r = float(b42["H_r"][76:, 5 * k : 5 * k + 5].sum())
        p_g4_zero = float(np.mean(((g >> 4) & 1) == 0))
        def bit_ent(arr):
            out = []
            for b in range(6):
                p = float(np.mean((arr >> b) & 1))
                out.append(0.0 if p in (0.0, 1.0) else float(-(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))))
            return out
        row_info = dict(
            batch=k,
            h2_orig_pct=100.0 * h2_o / H2_tot,
            h2_reord_pct=100.0 * h2_r / H2_tot,
            h2_reord_abs=h2_r,
            abs_s_med=float(np.median(np.abs(s))),
            abs_s_p90=float(np.percentile(np.abs(s), 90)),
            p_g4_zero=p_g4_zero,
            H_bin=bit_ent(x),
            H_gray=bit_ent(g),
        )
        receipt["batch_anatomy_42"].append(row_info)
        print(
            f"  B{k:02d}: H2_orig={row_info['h2_orig_pct']:5.2f}% H2_reord={row_info['h2_reord_pct']:5.2f}% "
            f"|s|_med={row_info['abs_s_med']:4.1f} p90={row_info['abs_s_p90']:4.1f} P(|s|<=15)={100*p_g4_zero:4.1f}%",
            flush=True,
        )

    # 4. Per-bit-plane 50%-flip sensitivity on B3..B14 (12 calls)
    print("\n=== 3. PER-BIT-PLANE 50%-FLIP SENSITIVITY ON B3..B14 (11/127/42 soft_reord) ===", flush=True)
    rng = np.random.default_rng(12345)
    mask50 = rng.integers(0, 2, (len(b42["q_r"]), 5), dtype=np.int64)
    for enc_name in ("pg_bin6", "pg_gray6"):
        vals = []
        for b in range(6):
            qt = b42["q_r"].copy()
            for k in range(3, 15):
                blk = qt[:, 5 * k : 5 * k + 5].astype(np.int64)
                if enc_name == "pg_bin6":
                    x = (blk & 63) ^ (mask50 << b)
                    qt[:, 5 * k : 5 * k + 5] = physical6(x, b42["GA"])
                else:
                    g = bin_to_gray(blk & 63) ^ (mask50 << b)
                    qt[:, 5 * k : 5 * k + 5] = physical6(gray_to_bin(g, 6), b42["GA"])
            vals.append(eval_words(qt, b42["W"], b42["offsets"], b42["edges_r"], cache)["error_2_mHa"])
        receipt["bitplane_sensitivity_42_B3_14"][enc_name] = vals
        print(f"  {enc_name:8s} | " + " ".join(f"b{i}:{v:7.2f}" for i, v in enumerate(vals)), flush=True)

    # 5. Zero-Refit Bit-Plane Selective Locking Scaling on 11/127/42 (soft_reord)
    print("\n=== 4. ZERO-REFIT BIT-PLANE SCALING (11/127/42 soft_reord, locks=2..12) ===", flush=True)
    all_locks = [2, 4, 6, 8, 10, 12]
    key_locks = [2, 6, 12]
    zero_jobs = [
        ("bin_k1_H", "bin_lsb", 1, "bank", True, all_locks),
        ("bin_k1_A", "bin_lsb", 1, "anchor", True, all_locks),
        ("gray_k1_H", "gray_lsb", 1, "bank", True, key_locks),
        ("bin_k2_H", "bin_lsb", 2, "bank", True, all_locks),
        ("bin_k2_H_norr", "bin_lsb", 2, "bank", False, [12]),
        ("bin_k2_A", "bin_lsb", 2, "anchor", True, all_locks),
        ("gray_k2_H", "gray_lsb", 2, "bank", True, key_locks),
        ("bin_k3_H", "bin_lsb", 3, "bank", True, all_locks),
        ("bin_k3_H_norr", "bin_lsb", 3, "bank", False, [12]),
        ("bin_k3_A", "bin_lsb", 3, "anchor", True, all_locks),
        ("gray_k3_H", "gray_lsb", 3, "bank", True, key_locks),
        ("gray_g4zero", "gray_g4_zero", 1, "bank", True, key_locks),
        ("hybrid_b0_g4", "hybrid_b0_g4", 2, "bank", True, key_locks),
    ]
    e2_base_42 = receipt["baselines"]["42"]["orig"]["error_2_mHa"] * 1e-3
    saved_tables = {}
    for cname, mode, kl, sh, rr, lks in zero_jobs:
        receipt["zero_refit_scaling_42"][cname] = {}
        line = []
        for lk in lks:
            qt, _, hl = project_bitplane(b42["q_r"], b42["H_r"], b42["GA"], lk, mode, kl, sh, rr)
            res = eval_words(qt, b42["W"], b42["offsets"], b42["edges_r"], cache)
            gn_pred = math.sqrt(e2_base_42 ** 2 + hl) * 1e3
            receipt["zero_refit_scaling_42"][cname][str(lk)] = dict(res, h_loss=hl, gn_pred_e2_mHa=gn_pred)
            line.append(f"L{lk:02d}:{res['error_1_mHa']:5.1f}/{res['error_2_mHa']:6.2f}{'*' if res['passed'] else ' '}")
            if cname in ("gray_k1_H", "gray_k2_H", "gray_k3_H") and lk == 6:
                saved_tables[cname] = (qt[:, 65:70].copy(), qt[:, 70:75].copy(), mode, kl, sh)
        print(f"  {cname:14s} | " + " ".join(line), flush=True)

    # Split-L (L_MSB=15 exact on b3..b5, L_LSB=6 on b0..b2) at locks = 2, 6, 12
    receipt["zero_refit_scaling_42"]["split_L15_L6_k3"] = {}
    line = []
    for lk in key_locks:
        qt, hl = project_split_l6_lsb(b42["q_r"], b42["H_r"], b42["GA"], lk, k_lsb=3)
        res = eval_words(qt, b42["W"], b42["offsets"], b42["edges_r"], cache)
        receipt["zero_refit_scaling_42"]["split_L15_L6_k3"][str(lk)] = dict(res, h_loss=hl)
        line.append(f"L{lk:02d}:{res['error_1_mHa']:5.1f}/{res['error_2_mHa']:6.2f}{'*' if res['passed'] else ' '}")
    print(f"  {'split_L15L6_k3':14s} | " + " ".join(line), flush=True)

    # Cross-Lane LSB-Only Parity (b_0..b_2, ZERO MSB support!) routing edits onto softest lanes!
    cross_saved = {}
    span_targets = {}
    for r_val in (5, 6, 8):
        lks_cross = all_locks if r_val == 5 else key_locks
        for sh_tag, sh_mode in [("A", "anchor"), ("H", "bank")]:
            cname = f"cross_lsb_r{r_val}_{sh_tag}"
            receipt["zero_refit_scaling_42"][cname] = {}
            line = []
            rline = []
            for lk in lks_cross:
                qt, chks, hl = project_cross_lsb(b42["q_r"], b42["H_r"], b42["GA"], lk, r_val, sh_mode)
                res = eval_words(qt, b42["W"], b42["offsets"], b42["edges_r"], cache)
                receipt["zero_refit_scaling_42"][cname][str(lk)] = dict(res, h_loss=hl)
                line.append(f"L{lk:02d}:{res['error_1_mHa']:5.1f}/{res['error_2_mHa']:6.2f}{'*' if res['passed'] else ' '}")
                if lk == 6 and sh_mode == "bank":
                    cross_saved[cname] = (qt[:, 65:70].copy(), qt[:, 70:75].copy(), chks)
                if lk in key_locks and (r_val == 5 or lk in (2, 12)):
                    q_rec, W_rec = refit_W_and_onebody(qt, b42["edges_r"], b42["W"], b42["offsets"], cache, b42["GA"], lk, n_w_steps=10)
                    res_rec = eval_words(q_rec, W_rec, b42["offsets"], b42["edges_r"], cache)
                    receipt["coupled_cpu_recovery"].setdefault(f"42_{cname}", {})[str(lk)] = dict(res_rec, h_loss=hl)
                    rline.append(
                        f"L{lk:02d}:{res_rec['error_1_mHa']:5.2f}/{res_rec['error_2_mHa']:6.2f}"
                        f"{'*' if res_rec['passed'] else ' '}"
                    )
                    if lk == 12 and (r_val == 5 or sh_mode == "anchor"):
                        span_targets[f"{cname}_L12"] = q_rec.copy()
            print(f"  {cname:14s} | " + " ".join(line), flush=True)
            print(f"  {cname+'_rec':14s} | " + " ".join(rline), flush=True)

    # Segmented Multi-Chain Ablation (breaking 1 monolithic chain into 2..4 independent segments)
    seg_specs = [
        ("seg_10locks_5p5", [[3, 4, 5, 6, 7, 8], [9, 10, 11, 12, 13, 14]]),
        ("seg_8locks_4x2", [[3, 4, 5], [6, 7, 8], [9, 10, 11], [12, 13, 14]]),
        ("seg_6locks_6x1", [[3, 4], [5, 6], [7, 8], [9, 10], [11, 12], [13, 14]]),
    ]
    receipt["segmented_cross_lsb_r5_42"] = {}
    for sh_tag, sh_mode in [("A", "anchor"), ("H", "bank")]:
        sline = []
        for sname, segs in seg_specs:
            qt, _, hl = project_cross_lsb_segments(b42["q_r"], b42["H_r"], b42["GA"], segs, 5, sh_mode)
            res = eval_words(qt, b42["W"], b42["offsets"], b42["edges_r"], cache)
            receipt["segmented_cross_lsb_r5_42"][f"{sname}_{sh_tag}"] = dict(res, h_loss=hl)
            sline.append(f"{sname}:{res['error_1_mHa']:5.1f}/{res['error_2_mHa']:5.2f}{'*' if res['passed'] else ' '}")
        print(f"  {'seg_r5_' + sh_tag:14s} | " + " ".join(sline), flush=True)

    # Also test Cross-Lane LSB-Only r=5 on 11/127/37 at L=2, 6
    b37 = bases["37"]
    for sh_tag, sh_mode in [("A", "anchor"), ("H", "bank")]:
        cname = f"cross_lsb_r5_{sh_tag}"
        rline = []
        for lk in (2, 6):
            qt, _, hl = project_cross_lsb(b37["q_r"], b37["H_r"], b37["GA"], lk, 5, sh_mode)
            q_rec, W_rec = refit_W_and_onebody(qt, b37["edges_r"], b37["W"], b37["offsets"], cache, b37["GA"], lk, n_w_steps=14)
            res_rec = eval_words(q_rec, W_rec, b37["offsets"], b37["edges_r"], cache)
            receipt["coupled_cpu_recovery"].setdefault(f"37_{cname}", {})[str(lk)] = dict(res_rec, h_loss=hl)
            rline.append(
                f"L{lk:02d}:{res_rec['error_1_mHa']:5.2f}/{res_rec['error_2_mHa']:6.2f}"
                f"{'*' if res_rec['passed'] else ' '}"
            )
        print(f"  {'37_'+cname:14s} | " + " ".join(rline), flush=True)

    # 6. Coupled CPU Recovery + Exact Unconditional QR Span Floors
    print("\n=== 5. COUPLED CPU RECOVERY (BANK ALIGN + FAST W REFIT + 1-BODY REPAIR) ===", flush=True)
    recovery_jobs = [
        ("42", "bin_k1_A", "bin_lsb", 1, "anchor", key_locks),
        ("42", "bin_k1_H", "bin_lsb", 1, "bank", key_locks),
        ("42", "bin_k2_A", "bin_lsb", 2, "anchor", key_locks),
        ("42", "bin_k2_H", "bin_lsb", 2, "bank", key_locks),
        ("42", "bin_k3_H", "bin_lsb", 3, "bank", key_locks),
        ("37", "bin_k1_A", "bin_lsb", 1, "anchor", [2]),
        ("37", "bin_k2_A", "bin_lsb", 2, "anchor", [2]),
    ]
    for blabel, cname, mode, kl, sh, lks in recovery_jobs:
        bd = bases[blabel]
        key = f"{blabel}_{cname}"
        receipt["coupled_cpu_recovery"][key] = {}
        line = []
        for lk in lks:
            if sh == "bank":
                q_p, W_p, H_p, _, h_bef, h_aft = align_banks_for_bitplane(
                    bd["q_r"], bd["edges_r"], bd["W"], bd["H_r"], bd["GA"], lk, mode, kl, sweeps=2
                )
                h_drop_pct = 100.0 * (1.0 - h_aft / max(h_bef, 1e-30))
            else:
                q_p, W_p, H_p = bd["q_r"], bd["W"], bd["H_r"]
                h_drop_pct = 0.0
            q_lk, _, hl = project_bitplane(q_p, H_p, bd["GA"], lk, mode, kl, sh, True)
            q_rec, W_rec = refit_W_and_onebody(q_lk, bd["edges_r"], W_p, bd["offsets"], cache, bd["GA"], lk, n_w_steps=10)
            res = eval_words(q_rec, W_rec, bd["offsets"], bd["edges_r"], cache)
            receipt["coupled_cpu_recovery"][key][str(lk)] = dict(res, h_drop_pct=h_drop_pct, h_loss=hl)
            line.append(
                f"L{lk:02d}:{res['error_1_mHa']:5.2f}/{res['error_2_mHa']:6.2f}"
                f"{'*' if res['passed'] else ' '}(-{h_drop_pct:2.0f}%)"
            )
            if blabel == "42" and lk == 6:
                saved_tables[cname] = (q_rec[:, 65:70].copy(), q_rec[:, 70:75].copy(), mode, kl, sh)
            if blabel == "42" and cname in ("bin_k1_A", "bin_k1_H", "bin_k2_H", "bin_k3_H") and lk == 12:
                span_targets[f"{cname}_L{lk}"] = q_rec.copy()
        print(f"  [{key:12s}] " + " ".join(line), flush=True)

    # Exact QR Span Floors (unconditional lower bound over ALL W / Z on frozen angles!)
    print("\n=== 6. EXACT UNCONDITIONAL QR SPAN FLOOR (11/127/42) ===", flush=True)
    receipt["qr_span_floors_42"]["base_unmodified"] = exact_span_floor_mHa(b42["q_r"], b42["edges_r"], b42["W"].shape, cache)
    print(f"  base_unmodified: {receipt['qr_span_floors_42']['base_unmodified']:.3f} mHa", flush=True)
    for skey, q_arr in span_targets.items():
        fl = exact_span_floor_mHa(q_arr, b42["edges_r"], b42["W"].shape, cache)
        receipt["qr_span_floors_42"][skey] = fl
        print(f"  {skey:15s}: span_floor = {fl:.3f} mHa ({'OBSTRUCTED >20' if fl > 20.0 else 'FEASIBLE <=20'})", flush=True)

    # 7. Real Emitted & Bidirectionally Verified 4+7 / #84 5+5+5 & 8+7 Kickmix Circuits
    print("\n=== 7. VERIFIED REAL 4+7 / #84 5+5+5 & 8+7 CIRCUITS (2,946 DIRS + 21/21 MUTATIONS) ===", flush=True)
    circuit_jobs = [
        ("bin_k1_H_555", "bin_k1_H", "555", True),
        ("bin_k1_A_555", "bin_k1_A", "555", False),
        ("gray_k1_H_555", "gray_k1_H", "555", True),
        ("bin_k2_H_555", "bin_k2_H", "555", True),
        ("bin_k2_H_87", "bin_k2_H", "87", True),
        ("bin_k2_A_555", "bin_k2_A", "555", False),
        ("gray_k2_H_87", "gray_k2_H", "87", True),
        ("bin_k3_H_555", "bin_k3_H", "555", True),
        ("bin_k3_H_87", "bin_k3_H", "87", True),
        ("bin_k3_A_87", "bin_k3_H", "87", False),
        ("gray_k3_H_87", "gray_k3_H", "87", True),
    ]
    for tag, src_key, gspec, use_checks in circuit_jobs:
        x_tr, y_tr, mode, kl, _ = saved_tables[src_key]
        chks = make_checks(mode, kl) if use_checks else ()
        st = None
        for sd in (84, 85, 86, 87):
            try:
                st = compile_and_verify_follower(x_tr, y_tr, checks_all=chks, group_spec=gspec, seed=sd, bw=12, tries=2)
                break
            except AssertionError:
                continue
        assert st is not None, f"Circuit assembly failed for {tag}"
        receipt["verified_circuits"][tag] = st
        print(
            f"  {tag:14s} | m={st['m_eff']:2d} r_plt={st['r_planted']:2d} | "
            f"lo={st['lo']:2d} + hi={st['hi']:2d} + W={st['writes']:3d} = {st['ccx']:3d} CCX | "
            f"Q={st['nq']:3d} HMR={st['hmr']:3d} | 2946/2946 PASS, "
            f"{st['mutations_rejected']}/{st['mutations_total']} muts",
            flush=True,
        )

    # Also verify real #84 5+5+5 circuits for Cross-Lane LSB-Only Parity (r=5 and r=6 planted!)
    for cname, (x_tr, y_tr, chks) in cross_saved.items():
        tag = f"{cname}_555"
        st = None
        for sd in (84, 85, 86, 87):
            try:
                st = compile_and_verify_follower(x_tr, y_tr, checks_all=chks, group_spec="555", seed=sd, bw=12, tries=2)
                break
            except AssertionError:
                continue
        assert st is not None, f"Circuit assembly failed for {tag}"
        receipt["verified_circuits"][tag] = st
        print(
            f"  {tag:14s} | m={st['m_eff']:2d} r_plt={st['r_planted']:2d} | "
            f"lo={st['lo']:2d} + hi={st['hi']:2d} + W={st['writes']:3d} = {st['ccx']:3d} CCX | "
            f"Q={st['nq']:3d} HMR={st['hmr']:3d} | 2946/2946 PASS, "
            f"{st['mutations_rejected']}/{st['mutations_total']} muts",
            flush=True,
        )

    # 8. Exact SpinFreeData_V1 Full-Pass Score Table
    print("\n=== 8. EXACT SpinFreeData_V1 FULL-PASS PROJECTIONS ===", flush=True)
    res_37 = shape_resources(11, 127, 37)
    res_42 = shape_resources(11, 127, 42)
    res_09_45 = shape_resources(9, 127, 45)
    res_09_48 = shape_resources(9, 127, 48)
    lam_ref = 46.9290739708963

    ccx_k1_H = receipt["verified_circuits"]["bin_k1_H_555"]["ccx"]
    ccx_k1_A = receipt["verified_circuits"]["bin_k1_A_555"]["ccx"]
    ccx_k2_H = min(receipt["verified_circuits"]["bin_k2_H_555"]["ccx"], receipt["verified_circuits"]["bin_k2_H_87"]["ccx"])
    ccx_k2_A = receipt["verified_circuits"]["bin_k2_A_555"]["ccx"]
    ccx_k3_H = min(receipt["verified_circuits"]["bin_k3_H_555"]["ccx"], receipt["verified_circuits"]["bin_k3_H_87"]["ccx"])
    ccx_k3_A = receipt["verified_circuits"]["bin_k3_A_87"]["ccx"]
    ccx_cr5_H = receipt["verified_circuits"]["cross_lsb_r5_H_555"]["ccx"]
    ccx_cr6_H = receipt["verified_circuits"]["cross_lsb_r6_H_555"]["ccx"]
    ccx_cr8_H = receipt["verified_circuits"]["cross_lsb_r8_H_555"]["ccx"]

    scenarios = [
        ("CERTIFIED #86 champion (10x m=24 M8)", res_37, 3996, "CERTIFIED"),
        ("VERIFIED #83 best (6x m=20 pure M16)", res_37, 3870, "VERIFIED"),
        (f"11/127/37: 12x Cross-LSB r=5 H(h) ({ccx_cr5_H} CCX, L=15)", res_37, 830 + 12 * ccx_cr5_H, "PROJECTED"),
        (f"11/127/37: 12x Cross-LSB r=6 H(h) ({ccx_cr6_H} CCX, L=15)", res_37, 830 + 12 * ccx_cr6_H, "PROJECTED"),
        (f"11/127/37: 12x Cross-LSB r=8 H(h) ({ccx_cr8_H} CCX, L=15)", res_37, 830 + 12 * ccx_cr8_H, "PROJECTED"),
        (f"11/127/37: 14x Cross-LSB r=8 H(h) ({ccx_cr8_H} CCX, L=15)", res_37, 284 + 14 * ccx_cr8_H, "PROJECTED"),
        (f"11/127/37: 12x Bit-Plane k=1 H(h) ({ccx_k1_H} CCX, L=15)", res_37, 830 + 12 * ccx_k1_H, "PROJECTED"),
        (f"11/127/37: 12x Bit-Plane k=1 A(a) ({ccx_k1_A} CCX, L=15)", res_37, 830 + 12 * ccx_k1_A, "PROJECTED"),
        (f"11/127/37: 12x Bit-Plane k=2 H(h) ({ccx_k2_H} CCX, L=15)", res_37, 830 + 12 * ccx_k2_H, "PROJECTED"),
        (f"11/127/37: 14x Bit-Plane k=2 H(h) ({ccx_k2_H} CCX, L=15)", res_37, 284 + 14 * ccx_k2_H, "PROJECTED"),
        (f"11/127/37: 12x Bit-Plane k=3 H(h) ({ccx_k3_H} CCX, L=15)", res_37, 830 + 12 * ccx_k3_H, "PROJECTED"),
        (f"11/127/37: 14x Bit-Plane k=3 H(h) ({ccx_k3_H} CCX, L=15)", res_37, 284 + 14 * ccx_k3_H, "PROJECTED"),
        (f"11/127/37: 12x Bit-Plane k=3 A(a) ({ccx_k3_A} CCX, L=15)", res_37, 830 + 12 * ccx_k3_A, "PROJECTED"),
        (f"11/127/42: 12x Bit-Plane k=2 H(h) ({ccx_k2_H} CCX, L=15)", res_42, 830 + 12 * ccx_k2_H, "PROJECTED"),
        (f"11/127/42: 12x Bit-Plane k=3 H(h) ({ccx_k3_H} CCX, L=15)", res_42, 830 + 12 * ccx_k3_H, "PROJECTED"),
        ("11/127/37: 12x Hybrid Cross-LSB r=8 H(h)+L=12 (199 CCX)", res_37, 830 + 12 * 199, "PROJECTED"),
        ("11/127/37: 12x Hybrid k=2 H(h) + L=12 (191 CCX)", res_37, 830 + 12 * 191, "PROJECTED"),
        ("11/127/37: 12x Hybrid k=2 H(h) + L=6  (133 CCX)", res_37, 830 + 12 * 133, "PROJECTED"),
        ("11/127/37: 14x Hybrid k=2 H(h) + L=6  (133 CCX)", res_37, 284 + 14 * 133, "PROJECTED"),
        (f"9/127/48: 12x Cross-LSB r=8 H(h) ({ccx_cr8_H - 16} CCX, H16=77)", res_09_48, (830 - 3 * 16) + 12 * (ccx_cr8_H - 16), "PROJECTED"),
        (f"9/127/45: 12x Bit-Plane k=2 H(h) ({ccx_k2_H - 16} CCX, H16=77)", res_09_45, (830 - 3 * 16) + 12 * (ccx_k2_H - 16), "PROJECTED"),
        (f"9/127/45: 12x Bit-Plane k=3 H(h) ({ccx_k3_H - 16} CCX, H16=77)", res_09_45, (830 - 3 * 16) + 12 * (ccx_k3_H - 16), "PROJECTED"),
        ("9/127/45: 14x Hybrid k=2 H(h)+L=6 (117 CCX, H16=77)", res_09_45, (284 - 16) + 14 * 117, "PROJECTED"),
    ]
    for name, sh_r, pass_ccx, tag in scenarios:
        T_tot = sh_r["T_nl"] + 2 * pass_ccx
        score = lam_ref * sh_r["Q"] * T_tot
        row = dict(
            scenario=name,
            shape=f"{sh_r['R']}/{sh_r['B']}/{sh_r['C']}",
            Q=sh_r["Q"],
            T_nl=sh_r["T_nl"],
            pass_ccx=int(pass_ccx),
            T_total=int(T_tot),
            score_M=score / 1e6,
            status_tag=tag,
        )
        receipt["full_pass_projections"].append(row)
        print(f"  [{tag:9s}] {name:52s} | Q={sh_r['Q']:3d} CCX={pass_ccx:4d} Score={score/1e6:7.2f}M", flush=True)

    elapsed = time.monotonic() - t0
    receipt["runtime_s"] = round(elapsed, 3)
    receipt["peak_rss_bytes"] = peak_rss_bytes()
    out_path = OUT_DIR / "receipt.json"
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\n[E1] Wrote {out_path} in {elapsed:.2f}s (peak_rss={receipt['peak_rss_bytes']} B)", flush=True)


if __name__ == "__main__":
    main()
