# SPDX-License-Identifier: Apache-2.0
"""V9-TITAN #116 clean-room core physics, Givens decode/grad, and exact FP64 evaluators.

Strictly CPU-only, single-threaded BLAS/OpenMP, hard working-set cap <= 280 MB,
read-only mmap on M.npy, and tiled FP64 residuals matching the official dfthcsos verifier.
"""
from __future__ import annotations

import ctypes as ct
import hashlib
import json
import math
import os
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _v in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_v] = "1"

# Enforce hard Windows working-set ceiling (275 MB, strictly < 300 MB)
assert ct.windll.kernel32.SetProcessWorkingSetSizeEx(
    ct.c_void_p(-1), 2**20, 275_000_000, 4
)

import numpy as np
from scipy.linalg import eigh, eigvalsh
from scipy.optimize import linear_sum_assignment

T0 = time.perf_counter()
WORK_DIR = Path(__file__).resolve().parent
SOTA_DIR = WORK_DIR.parent
DIR_105 = SOTA_DIR / "chem_v9_105_gpu_lm_shape_strike"
DIR_106 = SOTA_DIR / "chem_v9_106_gpu_v9_locking_strike"
INP_15 = DIR_106 / "exports" / "15_95_29_margin.npz"
INP_24 = DIR_105 / "checkpoints" / "24_63_24.npz"
INP_24_7B = DIR_106 / "checks" / "b2joint_3.npz"

N = 76
TRIL_I, TRIL_J = np.tril_indices(N)
D = len(TRIL_I)  # 2926
SC = np.where(TRIL_I == TRIL_J, 1.0, math.sqrt(2.0))

M_MMAP = np.load(DIR_105 / "M.npy", mmap_mode="r")
_CTX = np.load(DIR_105 / "context.npz")
BASE_H1 = _CTX["base"].astype(np.float64)
DIAG_D = _CTX["d"].astype(np.float64)
G0 = float(_CTX["g0"])
M2 = float(np.einsum("ij,ij->", M_MMAP, M_MMAP))


def peak_rss_bytes() -> int:
    v = (ct.c_size_t * 11)()
    assert ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1), v, ct.sizeof(v))
    assert v[1] < 300_000_000, f"Peak RSS {v[1]} exceeded 300 MB cap!"
    return int(v[1])


def sha256_file(path: str | Path) -> str:
    with open(path, "rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def T(x: np.ndarray) -> np.ndarray:
    return x.swapaxes(-1, -2)


def norm_rows(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-30)


def pack_sym(x: np.ndarray) -> np.ndarray:
    return x[..., TRIL_I, TRIL_J] * SC


def unpack_sym(x: np.ndarray) -> np.ndarray:
    a = np.empty(x.shape[:-1] + (N, N), dtype=np.float64)
    a[..., TRIL_I, TRIL_J] = a[..., TRIL_J, TRIL_I] = x / SC
    return a


def proj_P(u: np.ndarray) -> np.ndarray:
    a = np.empty(u.shape[:-1] + (D,), dtype=np.float64)
    x = u.reshape(-1, N)
    out = a.reshape(-1, D)
    for k in range(0, len(x), 80):
        y = x[k : k + 80]
        out[k : k + 80] = y[:, TRIL_I] * y[:, TRIL_J] * SC
    return a


def build_Y(u: np.ndarray, w: np.ndarray) -> np.ndarray:
    return (T(w) @ proj_P(u)).reshape(-1, D)


def err_e2_mha(y: np.ndarray) -> float:
    s = 0.0
    for k in range(0, D, 192):
        e = y[:, k : k + 192].T @ y - M_MMAP[k : k + 192]
        s += float(np.vdot(e, e))
    return math.sqrt(max(0.0, s)) * 1e3


def cov_psd_sweeps(u: np.ndarray, w: np.ndarray, sweeps: int = 8) -> np.ndarray:
    """Exact block-conditional PSD Gauss-Seidel sweeps on W with fixed U."""
    r, b, c = w.shape
    pp = proj_P(u)  # (r, b, D)
    # Build orthonormal block bases robustly via eigendecomposition (handles near-duplicate vectors)
    Q_list = []
    T_list = []
    Tinv_list = []
    for k in range(r):
        G = (u[k] @ u[k].T) ** 2
        ev, V = eigh(G)
        cut = max(1e-12 * float(ev[-1]), 1e-15)
        keep = ev > cut
        ev_k = ev[keep]
        V_k = V[:, keep]
        # Q_k = diag(ev_k^-0.5) V_k^T P_k  (m_k x D), orthonormal rows!
        inv_s = 1.0 / np.sqrt(ev_k)
        s = np.sqrt(ev_k)
        Q_k = (V_k * inv_s[None, :]).T @ pp[k]
        Q_list.append(Q_k)
        # z_k = diag(s) V_k^T w_k  =>  w_k = V_k diag(inv_s) z_k
        T_list.append((V_k * s[None, :]).T)
        Tinv_list.append(V_k * inv_s[None, :])
    del pp
    dims = [q.shape[0] for q in Q_list]
    offs = np.cumsum([0] + dims)
    tot_m = int(offs[-1])
    Qt = np.vstack(Q_list)  # (tot_m, D)
    gram_all = Qt @ Qt.T  # (tot_m, tot_m)
    mt = [None] * r
    for k in range(r):
        mt[k] = (Q_list[k] @ M_MMAP) @ Q_list[k].T
    del Qt, Q_list

    z = [T_list[k] @ w[k] for k in range(r)]  # each (m_k, c)
    # Maintain A_k = sum_j G_{k,j} z_j  as list of blocks or flat
    # Pre-slice gram blocks
    G_blk = [
        [gram_all[offs[k] : offs[k + 1], offs[j] : offs[j + 1]] for j in range(r)]
        for k in range(r)
    ]
    A_blk = [[G_blk[k][j] @ z[j] for j in range(r)] for k in range(r)]
    for _ in range(sweeps):
        for k in range(r):
            mk = dims[k]
            # S_k = sum_{j != k} A_{k,j} A_{k,j}^T
            sk = np.hstack([A_blk[k][j] for j in range(r) if j != k])
            Bmat = mt[k] - sk @ sk.T
            ev, V = eigh(Bmat)
            top = min(c, mk)
            zk = np.zeros((mk, c), dtype=np.float64)
            zk[:, :top] = V[:, -top:] * np.sqrt(np.clip(ev[-top:], 0.0, None))[None, :]
            z[k] = zk
            for i in range(r):
                A_blk[i][k] = G_blk[i][k] @ zk
    w_out = np.empty_like(w)
    for k in range(r):
        w_out[k] = Tinv_list[k] @ z[k]
    return w_out


def relax_psd_span(u_vecs: np.ndarray, rank_rc: int) -> tuple[float, float, int]:
    """Exact unrestricted PSD and rank-RC PSD error (mHa) over span{P(u_i)}.

    Robust to duplicate/collinear projectors via eigendecomposition cutoff.
    Returns (err_all_psd_mha, err_rank_rc_psd_mha, effective_proj_rank).
    """
    x = norm_rows(u_vecs.reshape(-1, N))
    B = (x @ x.T) ** 2
    ev_b, V_b = eigh(B)
    del B
    cut = max(1e-11 * float(ev_b[-1]), 1e-14)
    keep = ev_b > cut
    rk = int(np.sum(keep))
    T_mat = V_b[:, keep] * (1.0 / np.sqrt(ev_b[keep]))[None, :]  # (n, rk)
    del V_b, ev_b
    # Build orthonormal Q = T_mat^T @ P(x) in tiles to keep RSS low
    Q = np.zeros((rk, D), dtype=np.float64)
    n = len(x)
    for a in range(0, n, 128):
        pa = proj_P(x[a : a + 128])
        Q += T_mat[a : a + 128].T @ pa
    del T_mat
    Z = np.empty((rk, rk), dtype=np.float64)
    for a in range(0, rk, 112):
        Z[a : a + 112] = (Q[a : a + 112] @ M_MMAP) @ Q.T
    del Q
    Z = 0.5 * (Z + Z.T)
    ev = eigvalsh(Z).clip(0.0)
    del Z
    err_all = 1e3 * math.sqrt(max(0.0, M2 - float(ev @ ev)))
    ev_rc = ev[-rank_rc:] if len(ev) > rank_rc else ev
    err_rc = 1e3 * math.sqrt(max(0.0, M2 - float(ev_rc @ ev_rc)))
    return err_all, err_rc, rk


def grad_u_w(u: np.ndarray, w: np.ndarray):
    """Exact objective 1/4 ||Y^T Y - M||_F^2 and gradients wrt U, W, plus diagonal H_u."""
    r, b, c = w.shape
    y = build_Y(u, w)  # (r*c, D)
    a = y @ y.T
    f = y @ M_MMAP
    val = 0.25 * (M2 + float(np.vdot(a, a)) - 2.0 * float(np.vdot(y, f)))
    f *= -1.0
    f += a @ y
    g = f.reshape(r, c, D)
    gw = np.empty_like(w)
    gu = np.empty_like(u)
    hu = np.empty((r, b), dtype=np.float64)
    for k in range(r):
        h = w[k] @ g[k]  # (b, D)
        gw[k] = proj_P(u[k]) @ g[k].T
        gu[k] = 2.0 * (unpack_sym(h) @ u[k, :, :, None])[..., 0]
        hu[k] = 2.0 * np.sum((w[k] @ a[k * c : (k + 1) * c, k * c : (k + 1) * c]) * w[k], axis=-1)
    return val, gu, gw, hu, a


def decode_angles(theta: np.ndarray, edges: np.ndarray, return_amp: bool = False):
    """Decode continuous angles theta (in radians, shape (..., 75)) on Givens tree."""
    orig_shape = theta.shape[:-1]
    th = theta.reshape(-1, N - 1)
    u = np.zeros((len(th), N), dtype=np.float64)
    u[:, 0] = 1.0
    amp = np.empty_like(th) if return_amp else None
    co = np.cos(th)
    si = np.sin(th)
    for k, (p, c) in enumerate(edges):
        up = u[:, p].copy()
        if return_amp:
            amp[:, k] = up
        u[:, c] = up * si[:, k]
        u[:, p] = up * co[:, k]
    u = norm_rows(u).reshape(orig_shape + (N,))
    if return_amp:
        return u, amp.reshape(orig_shape + (N - 1,))
    return u


def decode_words(q: np.ndarray, edges: np.ndarray, return_amp: bool = False):
    """Decode 7-bit integer angle words q in [0, 127] (theta = q * pi / 64)."""
    return decode_angles(q.astype(np.float64) * (math.pi / 64.0), edges, return_amp=return_amp)


def encode_angles(u_vecs: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Exact inverse Givens tree encoding: unit vectors -> continuous angles in [-pi/2, pi/2)."""
    x = norm_rows(u_vecs.reshape(-1, N)).copy()
    th = np.empty((len(x), N - 1), dtype=np.float64)
    for t in range(N - 2, -1, -1):
        p, c = edges[t]
        ang = np.arctan2(x[:, c], x[:, p])
        ang = (ang + math.pi / 2.0) % math.pi - math.pi / 2.0
        th[:, t] = ang
        x[:, p] = x[:, p] * np.cos(ang) + x[:, c] * np.sin(ang)
    return th.reshape(u_vecs.shape[:-1] + (N - 1,))


def encode_words(u_vecs: np.ndarray, edges: np.ndarray) -> np.ndarray:
    th = encode_angles(u_vecs, edges)
    q = np.clip(np.rint(th * (64.0 / math.pi)), -32, 31).astype(np.int64) % 128
    return q.astype(np.uint8)


def backprop_theta(theta: np.ndarray, edges: np.ndarray, gu: np.ndarray, amp: np.ndarray, hu: np.ndarray | None = None):
    """Exact reverse-mode gradient dL/dtheta (radians) from dL/du and tree amplitudes."""
    th = theta.reshape(-1, N - 1)
    z = gu.reshape(-1, N).copy()
    a = amp.reshape(-1, N - 1)
    gt = np.empty_like(th)
    co = np.cos(th)
    si = np.sin(th)
    for k in range(N - 2, -1, -1):
        p, c = edges[k]
        gt[:, k] = a[:, k] * (co[:, k] * z[:, c] - si[:, k] * z[:, p])
        z[:, p] = co[:, k] * z[:, p] + si[:, k] * z[:, c]
    gt = gt.reshape(theta.shape)
    if hu is None:
        return gt
    ht = np.maximum(1e-18, hu.reshape(-1, 1) * (a ** 2)).reshape(theta.shape)
    return gt, ht


def fit_offsets(y: np.ndarray, v_onebody: np.ndarray) -> np.ndarray:
    """Damped least-squares one-body identity offsets o (shape R*C)."""
    o = -y @ DIAG_D
    vp = proj_P(v_onebody)
    yy = y @ y.T
    ridge = 1e-5

    def one(ov):
        h = BASE_H1 - unpack_sym(ov @ y)
        vals, V = np.linalg.eigh(h)
        _, col = linear_sum_assignment(-np.abs(v_onebody @ V))
        E = pack_sym(h) - vals[col] @ vp
        return E, V[:, col].T

    for _ in range(5):
        E, U1 = one(o)
        a = y @ proj_P(U1).T
        l = y @ vp.T
        f = a @ l.T
        H = yy - f - f.T + (a @ (vp @ vp.T)) @ a.T
        do = np.linalg.solve(H + np.eye(len(H)) * ridge, y @ E - a @ (vp @ E))
        for step in (1.0, 0.45, 0.16, 0.03):
            r = o + step * do
            en, _ = one(r)
            if float(en @ en) < float(E @ E):
                o = r
                break
        else:
            break
    return o


def eval_metrics(u_2b: np.ndarray, w: np.ndarray, v_1b: np.ndarray, o: np.ndarray | None = None) -> tuple[dict, np.ndarray]:
    """Exact cached FP64 metrics matching official dfthcsos verifier."""
    y = build_Y(u_2b, w)
    if o is None:
        o = fit_offsets(y, v_1b).reshape(w.shape[0], w.shape[2])
    h = BASE_H1 - unpack_sym(o.ravel() @ y)
    vals, V = np.linalg.eigh(h)
    _, col = linear_sum_assignment(-np.abs(v_1b @ V))
    E = v_1b.T @ (v_1b * vals[col, None]) - h
    e1 = float(np.linalg.norm(E) * 1e3)
    e2 = err_e2_mha(y)
    gap = float(G0 - 2.0 * float(vals.clip(max=0.0).sum()) + 0.5 * float(np.vdot(o, o)))
    lam = float(np.abs(vals).sum() + 0.25 * np.sum((np.abs(w).sum(1) + np.abs(o + w.sum(1))) ** 2))
    leff = float(math.sqrt(gap * (2.0 * lam - gap))) if 0.0 < gap < 2.0 * lam else None
    return (
        dict(e1_mha=e1, e2_mha=e2, gap=gap, Lambda=lam, lambda_eff=leff),
        o,
    )


def load_baseline(shape_tag: str):
    """Load baseline (u_1b, u_2b, w, o, edges, q_init) for '15_95_29' or '24_63_24'."""
    if shape_tag == "15_95_29":
        z = np.load(INP_15)
        edges = z["tree_edges"].astype(np.int64)
        q = z["angle_words"].astype(np.uint8)
        w = z["W"].astype(np.float64)
        o = z["H2_I"].astype(np.float64) - w.sum(axis=1)
        u_all = decode_words(q, edges)
        return u_all[:N], u_all[N:].reshape(w.shape[0], w.shape[1], N), w, o, edges, q
    elif shape_tag == "24_63_24":
        z = np.load(INP_24)
        zb = np.load(INP_24_7B)
        edges = zb["tree_edges"].astype(np.int64)
        u_2b = norm_rows(z["U"].astype(np.float64))
        w = z["W"].astype(np.float64)
        # In #105 continuous checkpoint 24_63_24.npz, H2_I stores o directly (see #114 core.py)
        o = z["H2_I"].astype(np.float64)
        y = build_Y(u_2b, w)
        h = BASE_H1 - unpack_sym(o.ravel() @ y)
        _, V = np.linalg.eigh(h)
        u_1b = V.T.copy()
        q = encode_words(np.vstack([u_1b, u_2b.reshape(-1, N)]), edges)
        return u_1b, u_2b, w, o, edges, q
    elif shape_tag == "24_63_24_7b":
        zb = np.load(INP_24_7B)
        edges = zb["tree_edges"].astype(np.int64)
        q = zb["angle_words"].astype(np.uint8)
        w = zb["W"].astype(np.float64)
        o = zb["H2_I"].astype(np.float64) - w.sum(axis=1)
        u_all = decode_words(q, edges)
        return u_all[:N], u_all[N:].reshape(w.shape[0], w.shape[1], N), w, o, edges, q
    else:
        raise ValueError(shape_tag)


def make_pi_map(H16: int, K: int, mode: str = "mod") -> np.ndarray:
    """Build bank donor mapping pi[h] in {0..K-1} for two-body banks h in {0..H16-1}.

    Modes:
      - 'mod': pi(h) = h % K (for K=32,64 this is pure bit truncation h & (K-1))
      - 'twist': pi(h) = h for h < K; for h >= K, assigns a GF-twisted donor in {0..K-1}
        so that all colliding pairs (h, pi(h)) have distinct XOR differences h ^ pi(h),
        enabling all 7 affine high masks A_0..A_6 to act independently!
    """
    pi = np.arange(H16, dtype=np.int64)
    if mode == "mod":
        return pi % K
    elif mode == "twist":
        for h in range(K, H16):
            # Coprime stride + XOR scramble inside 0..K-1 so h ^ pi[h] varies cleanly
            # Pick stride relatively prime to K (e.g. 13 for K=32,48,64; 13 for K=74)
            idx = h - K
            d = ((idx * 13 + 7) ^ ((idx >> 2) * 3)) % K
            pi[h] = d
        return pi
    else:
        raise ValueError(mode)


def arrange_balanced_donors(u_2b: np.ndarray, w: np.ndarray, K: int, pi: np.ndarray):
    """Permute orbitals within each rho-sector so strongest vectors sit on balanced donor banks.

    Returns (u_ord, w_ord, order_2b, donor_bank_for_class, is_donor_bank).
    This is an exact chemistry isomorphism (0.000 mHa change) before bank-sharing!
    """
    r, b, c = w.shape
    n_2b = r * b
    a = np.arange(N, N + n_2b, dtype=np.int64)
    h_idx = a // 16
    H16 = int(h_idx.max()) + 1
    g_idx = np.arange(n_2b, dtype=np.int64) // b

    # Compute orbital importance weights exactly as in #114 alias.py
    y = build_Y(u_2b, w).reshape(r, c, D)
    yy = y @ T(y)  # (r, c, c)
    weight = np.sqrt(np.maximum(np.sum((w @ yy) * w, axis=2), 1e-16)).ravel()

    # Map each residue class d in 0..K-1 to the two-body banks h in 4..H16-1 mapping to d
    banks_by_class = [[] for _ in range(K)]
    for h in range(4, H16):
        banks_by_class[int(pi[h])].append(h)

    # Compute group counts per bank
    bank_gcounts = np.zeros((H16, r), dtype=np.int64)
    for h in range(4, H16):
        rows = np.flatnonzero(h_idx == h)
        if len(rows):
            bank_gcounts[h] = np.bincount(g_idx[rows], minlength=r)

    # Choose 1 donor bank per class balancing recipient load across all R groups
    is_donor_bank = np.zeros(H16, dtype=bool)
    donor_bank_for_class = np.full(K, -1, dtype=np.int64)
    recv_counts = np.zeros(r, dtype=np.int64)

    # First lock singleton classes
    multi = []
    for d in range(K):
        bks = banks_by_class[d]
        if len(bks) == 1:
            is_donor_bank[bks[0]] = True
            donor_bank_for_class[d] = bks[0]
        elif len(bks) > 1:
            multi.append((d, bks))

    # Greedily assign multi-bank classes to minimize sum(recv_counts^2) (balanced across groups)
    for d, bks in multi:
        best_h = None
        best_cost = None
        tot_gc = sum(bank_gcounts[h] for h in bks)
        for h_cand in bks:
            add_recv = tot_gc - bank_gcounts[h_cand]
            nc = recv_counts + add_recv
            # Strongly penalize overloading any single group (and keep h=4 partial bank cheap)
            cost = float(np.sum(nc ** 3)) - 0.1 * float(bank_gcounts[h_cand].sum())
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_h = h_cand
        is_donor_bank[best_h] = True
        donor_bank_for_class[d] = best_h
        recv_counts += tot_gc - bank_gcounts[best_h]

    # Within each group rho, assign weakest orbitals to recipient slots (~is_donor_bank)
    is_recv_row = ~is_donor_bank[h_idx]
    order_2b = np.arange(n_2b, dtype=np.int64)
    for rho in range(r):
        sl = np.arange(rho * b, (rho + 1) * b, dtype=np.int64)
        ranked = sl[np.argsort(weight[sl])]  # ascending: weakest first
        n_rec = int(np.sum(is_recv_row[sl]))
        recv_pos = sl[is_recv_row[sl]]
        don_pos = sl[~is_recv_row[sl]]
        order_2b[recv_pos] = ranked[:n_rec]
        order_2b[don_pos] = ranked[n_rec:]

    u_ord = u_2b.reshape(n_2b, N)[order_2b].reshape(r, b, N)
    w_ord = w.reshape(n_2b, c)[order_2b].reshape(r, b, c)
    return u_ord, w_ord, order_2b, donor_bank_for_class, is_donor_bank


def verify_raw_fcidump(u_1b: np.ndarray, u_2b: np.ndarray, w: np.ndarray, o: np.ndarray) -> dict:
    """Run official raw FCIDUMP evaluator (dfthcsos.scoreinfra.dfthc_math) on vectors."""
    import sys
    vroot = r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers"
    if vroot not in sys.path:
        sys.path.insert(0, vroot)
    from dfthcsos.scoreinfra.reference import load_reference, check_fcidump, load_fixed_shifts, UPPER_ENERGY
    from dfthcsos.scoreinfra.dfthc_math import evaluate_dfthc_vectors, symmetric_from_lower

    shifts = load_fixed_shifts()
    S = np.asarray(symmetric_from_lower(shifts["Hsym_lower"], N), dtype=np.float64)
    beta_1 = float(shifts["H1_I"]) - 0.5 * float(np.trace(S))
    ref = load_reference(check_fcidump())
    u_all = np.vstack([u_1b, u_2b.reshape(-1, N)])
    res = evaluate_dfthc_vectors(u_all, w, o, S, beta_1, ref, energy_upper=UPPER_ENERGY)
    return {k: (float(v) if isinstance(v, (float, np.floating)) else bool(v)) for k, v in res.items()}


if __name__ == "__main__":
    for tag in ("15_95_29", "24_63_24", "24_63_24_7b"):
        u1, u2, w, o, e, q = load_baseline(tag)
        m, _ = eval_metrics(u2, w, u1, o)
        r_all, r_rc, rk = relax_psd_span(u2, w.shape[0] * w.shape[2])
        print(
            tag,
            f"e1={m['e1_mha']:.4f} e2={m['e2_mha']:.4f} leff={m['lambda_eff']:.4f} "
            f"relax_all={r_all:.4f} relax_rc={r_rc:.4f} rk={rk} rss={peak_rss_bytes()/1e6:.1f}MB",
            flush=True,
        )
