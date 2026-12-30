# SPDX-License-Identifier: Apache-2.0
"""Core low-memory FP64 physics & discrete 6-bit optimization library for V9-TITAN #117.

All operations run strictly on CPU (single-threaded BLAS), mmap M.npy, and keep peak RSS < 300 MB.
"""
from __future__ import annotations

import ctypes as ct
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from guard import WORK, peak

ROOT_SOTA = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike")
M_FILE = ROOT_SOTA / "chem_v9_105_gpu_lm_shape_strike" / "M.npy"
EXPECTED_M_SHA256 = "2d00d701075aa8e1ef9c32d0cbe5a20534386c4ff3027b9f2e4287843d750d6e"

N = 76
I_IDX, J_IDX = np.tril_indices(N)
SCALE = np.where(I_IDX == J_IDX, 1.0, np.sqrt(2.0))
D = len(I_IDX)  # 2926


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


assert sha256_file(M_FILE) == EXPECTED_M_SHA256, "M.npy SHA-256 mismatch!"


def load_M() -> np.ndarray:
    return np.load(M_FILE, mmap_mode="r")


def T(x: np.ndarray) -> np.ndarray:
    return x.swapaxes(-1, -2)


# Load native C++ library givens6.dll
_DLL = ct.CDLL(str(WORK / "givens6.dll"))
_opt = _DLL.optimize
_opt.argtypes = [ct.c_int, ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p]
_opt.restype = ct.c_int

_eval_tree_loss = _DLL.eval_tree_loss
_eval_tree_loss.argtypes = [ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p]
_eval_tree_loss.restype = ct.c_double

_eval_tree_loss_ref = _DLL.eval_tree_loss_refined
_eval_tree_loss_ref.argtypes = [ct.c_int, ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p]
_eval_tree_loss_ref.restype = ct.c_double

_snap_ref = _DLL.snap_refined
_snap_ref.argtypes = [ct.c_int, ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p]
_snap_ref.restype = None


def validate_tree(e: np.ndarray) -> bool:
    e = np.asarray(e)
    if e.shape != (N - 1, 2):
        return False
    seen = {0}
    for p, ch in e:
        p, ch = int(p), int(ch)
        if p < 0 or p >= N or ch < 0 or ch >= N:
            return False
        if p not in seen or ch in seen:
            return False
        seen.add(ch)
    return len(seen) == N


def decode(e: np.ndarray, q: np.ndarray, bits: int = 6) -> np.ndarray:
    u = np.zeros((*q.shape[:-1], N), dtype=np.float64)
    u[..., 0] = 1.0
    step = np.pi / (1 << (bits - 1))
    for i, (a, b) in enumerate(e):
        z = q[..., i] * step
        u[..., b] = u[..., a] * np.sin(z)
        u[..., a] *= np.cos(z)
    return u


def encode(e: np.ndarray, u: np.ndarray, bits: int = 6) -> np.ndarray:
    x = np.array(u, dtype=np.float64, copy=True)
    half = 1 << (bits - 1)
    inv_step = half / np.pi
    step = np.pi / half
    q = np.empty((*x.shape[:-1], N - 1), dtype=np.int32)
    for i in reversed(range(N - 1)):
        a, b = int(e[i, 0]), int(e[i, 1])
        qi = np.rint(np.arctan2(x[..., b], x[..., a]) * inv_step).astype(np.int32) % half
        q[..., i] = qi
        t = qi * step
        x[..., a] = x[..., a] * np.cos(t) + x[..., b] * np.sin(t)
    return q


def canonicalize_words_5bit(e: np.ndarray, q: np.ndarray, bits: int = 6) -> np.ndarray:
    """Propagate subtree sign flips bottom-up so every word lies in [0, 2^(bits-1)-1] (leaves u u^T invariant)."""
    half = 1 << (bits - 1)
    mask_full = (1 << bits) - 1
    qq = np.array(q, dtype=np.int32, copy=True) & mask_full
    # Decode then re-encode bottom-up cleanly preserves exact vector up to +/-1 sign!
    v = decode(e, qq, bits=bits)
    q_can = encode(e, v, bits=bits)
    return q_can


def snap_refined(e: np.ndarray, u: np.ndarray, bits: int = 6, sweeps: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Bottom-up encode + exact C++ coordinate sweeps maximizing |u . v|, then canonicalize to [0, 2^(bits-1))."""
    orig_shape = u.shape[:-1]
    u2 = np.ascontiguousarray(u.reshape(-1, N), dtype=np.float64)
    u2 /= np.maximum(np.linalg.norm(u2, axis=1, keepdims=True), 1e-15)
    e_c = np.ascontiguousarray(e, dtype=np.int32)
    M = u2.shape[0]
    q_out = np.empty((M, N - 1), dtype=np.int32)
    v_out = np.empty((M, N), dtype=np.float64)
    _snap_ref(int(bits), int(M), int(sweeps), e_c.ctypes.data, u2.ctypes.data, q_out.ctypes.data, v_out.ctypes.data)
    q_can = canonicalize_words_5bit(e_c, q_out, bits=bits)
    v_can = decode(e_c, q_can, bits=bits)
    return q_can.reshape(*orig_shape, N - 1), v_can.reshape(*orig_shape, N)


def eval_tree_loss_fast(e: np.ndarray, u: np.ndarray, weights: np.ndarray, bits: int = 6, sweeps: int = 0) -> float:
    u2 = np.ascontiguousarray(u.reshape(-1, N), dtype=np.float64)
    w2 = np.ascontiguousarray(weights.reshape(-1), dtype=np.float64)
    e_c = np.ascontiguousarray(e, dtype=np.int32)
    if sweeps <= 0:
        return float(_eval_tree_loss(int(bits), int(len(w2)), e_c.ctypes.data, u2.ctypes.data, w2.ctypes.data))
    return float(_eval_tree_loss_ref(int(bits), int(len(w2)), int(sweeps), e_c.ctypes.data, u2.ctypes.data, w2.ctypes.data))


def proj(u: np.ndarray) -> np.ndarray:
    v = u.reshape(-1, N)
    p = np.empty((len(v), D), dtype=np.float64)
    for j in range(0, len(v), 96):
        z = v[j : j + 96]
        p[j : j + 96] = z[:, I_IDX] * z[:, J_IDX] * SCALE
    return p.reshape(*u.shape[:-1], D)


def replay_packed(u: np.ndarray, w: np.ndarray) -> float:
    """Exact tiled FP64 packed residual in mHa against M.npy."""
    y = (T(w) @ proj(u)).reshape(-1, D)
    m = load_M()
    loss = 0.0
    for j in range(0, D, 96):
        h = y[:, j : j + 96].T @ y - m[j : j + 96]
        loss += float(np.vdot(h, h))
    return float(1000.0 * np.sqrt(max(0.0, loss)))


def whiten_block(u_r: np.ndarray, rcond: float = 1e-11) -> tuple[np.ndarray, int]:
    """Orthonormalize a single group's projectors P_r using Cholesky if well-conditioned else eigendecomposition.
    Returns (inv_r of shape (k, B), k) such that Q_r = inv_r @ P_r has orthonormal rows Q_r Q_r^T = I_k.
    """
    G = (u_r @ u_r.T) ** 2
    try:
        L = np.linalg.cholesky(G)
        inv = np.linalg.inv(L)
        if np.isfinite(inv).all() and np.max(np.abs(inv)) < 1e7:
            return inv, len(u_r)
    except np.linalg.LinAlgError:
        pass
    d, V = np.linalg.eigh(0.5 * (G + G.T))
    keep = d > max(rcond * float(d[-1]), 1e-13)
    dk = d[keep]
    Vk = V[:, keep]
    inv = (Vk / np.sqrt(dk)[None, :]).T  # shape (k, B)
    return inv, int(keep.sum())


def geometry_safe(u: np.ndarray):
    """Build whitened block Gram G, block projections H, and whitening transforms (handles near-duplicates safely!)."""
    r, b, _ = u.shape
    invs = []
    q_blocks = []
    offsets = [0]
    p_all = proj(u)
    m = load_M()
    norm = float(np.vdot(m, m))
    H_blocks = []
    for j in range(r):
        inv_j, k_j = whiten_block(u[j])
        invs.append(inv_j)
        qj = inv_j @ p_all[j]
        q_blocks.append(qj)
        Hj = (qj @ m) @ qj.T
        H_blocks.append(0.5 * (Hj + Hj.T))
        offsets.append(offsets[-1] + k_j)
    del p_all, m
    flat = np.vstack(q_blocks)
    G = flat @ flat.T
    return G, H_blocks, invs, offsets, norm, q_blocks


def _action_blocks(G: np.ndarray, K_blocks: list[np.ndarray], offsets: list[int], j: int) -> np.ndarray:
    a0, a1 = offsets[j], offsets[j + 1]
    out = np.zeros((a1 - a0, a1 - a0), dtype=np.float64)
    for s in range(len(K_blocks)):
        b0, b1 = offsets[s], offsets[s + 1]
        G_js = G[a0:a1, b0:b1]
        out += (G_js @ K_blocks[s]) @ G_js.T
    return out


def _err_blocks(G: np.ndarray, H_blocks: list[np.ndarray], K_blocks: list[np.ndarray], offsets: list[int], norm: float) -> float:
    acc = 0.0
    for j in range(len(K_blocks)):
        act = _action_blocks(G, K_blocks, offsets, j)
        acc += float(np.vdot(K_blocks[j], 2.0 * H_blocks[j] - act))
    return float(1000.0 * np.sqrt(max(0.0, norm - acc)))


def covariance_fit(
    u: np.ndarray,
    old_u: np.ndarray | None,
    w: np.ndarray | None,
    c: int,
    n_sweeps: int = 12,
    order: list[int] | None = None,
) -> tuple[np.ndarray, float, float]:
    """Exact conditional grouped PSD W fit via block eigensolve (safe on any rank, fast on full rank)."""
    r, b, _ = u.shape
    # Fast path when all blocks have full rank B
    try:
        invs = np.linalg.inv(np.linalg.cholesky((u @ T(u)) ** 2))
        if np.isfinite(invs).all() and np.max(np.abs(invs)) < 1e7:
            q = proj(u)
            for j in range(r):
                q[j] = invs[j] @ q[j]
            m = load_M()
            H = np.empty((r, b, b), dtype=np.float64)
            for j in range(r):
                Hj = (q[j] @ m) @ q[j].T
                H[j] = 0.5 * (Hj + Hj.T)
            norm = float(np.vdot(m, m))
            del m
            flat = q.reshape(-1, D)
            G = flat @ flat.T
            del q, flat
            if w is not None and old_u is not None:
                X = invs @ ((u @ T(old_u)) ** 2) @ w
                K = X @ T(X)
            else:
                K = np.zeros((r, b, b), dtype=np.float64)
            root = np.empty((r, b, c), dtype=np.float64)

            def act_fast(g_row: np.ndarray, K_arr: np.ndarray) -> np.ndarray:
                return g_row @ (K_arr @ g_row.T.reshape(r, b, b)).reshape(r * b, b)

            def err_fast() -> float:
                tot = 0.0
                for j in range(r):
                    aj = act_fast(G[j * b : (j + 1) * b], K)
                    tot += float(np.vdot(K[j], 2.0 * H[j] - aj))
                return float(1000.0 * np.sqrt(max(0.0, norm - tot)))

            first_val = None
            seq = range(r) if order is None else order
            for step in range(n_sweeps):
                for j in seq:
                    a = H[j] + K[j] - act_fast(G[j * b : (j + 1) * b], K)
                    d, V = np.linalg.eigh(0.5 * (a + a.T))
                    if c <= b:
                        root[j] = V[:, -c:] * np.sqrt(np.clip(d[-c:], 0.0, None))
                    else:
                        root[j, :, :b] = V * np.sqrt(np.clip(d, 0.0, None))
                        root[j, :, b:] = 0.0
                    K[j] = root[j] @ root[j].T
                if step == 0:
                    first_val = err_fast()
            final_val = err_fast()
            return T(invs) @ root, final_val, float(first_val if first_val is not None else final_val)
    except np.linalg.LinAlgError:
        pass

    # Safe path for rank-deficient blocks
    G, H_blocks, invs, offsets, norm, _ = geometry_safe(u)
    K_blocks = []
    for j in range(r):
        kj = invs[j].shape[0]
        if w is not None and old_u is not None:
            Xj = invs[j] @ ((u[j] @ old_u[j].T) ** 2) @ w[j]
            K_blocks.append(Xj @ Xj.T)
        else:
            K_blocks.append(np.zeros((kj, kj), dtype=np.float64))
    roots = [np.zeros((invs[j].shape[0], c), dtype=np.float64) for j in range(r)]
    seq = range(r) if order is None else order
    first_val = None
    for step in range(n_sweeps):
        for j in seq:
            a = H_blocks[j] + K_blocks[j] - _action_blocks(G, K_blocks, offsets, j)
            d, V = np.linalg.eigh(0.5 * (a + a.T))
            kj = len(d)
            take = min(c, kj)
            rj = np.zeros((kj, c), dtype=np.float64)
            rj[:, :take] = V[:, -take:] * np.sqrt(np.clip(d[-take:], 0.0, None))
            roots[j] = rj
            K_blocks[j] = rj @ rj.T
        if step == 0:
            first_val = _err_blocks(G, H_blocks, K_blocks, offsets, norm)
    final_val = _err_blocks(G, H_blocks, K_blocks, offsets, norm)
    W_out = np.stack([invs[j].T @ roots[j] for j in range(r)], axis=0)
    return W_out, final_val, float(first_val if first_val is not None else final_val)


def signed_grouped_floor(u: np.ndarray, steps: int = 350, tol: float = 2e-11) -> dict:
    """Exact grouped signed relaxation lower bound (unlimited copy rank, arbitrary signed symmetric K_r)."""
    G, H_blocks, invs, offsets, norm, q_blocks = geometry_safe(u)
    r = len(H_blocks)
    K = [np.zeros_like(h) for h in H_blocks]
    res = [h.copy() for h in H_blocks]
    p = [h.copy() for h in H_blocks]
    rr = sum(float(np.vdot(x, x)) for x in res)
    iters = 0
    for it in range(steps):
        iters = it + 1
        Ap = [_action_blocks(G, p, offsets, j) for j in range(r)]
        pAp = sum(float(np.vdot(a, b)) for a, b in zip(Ap, p))
        if pAp <= 1e-30:
            break
        alpha = rr / pAp
        for j in range(r):
            K[j] += alpha * p[j]
            res[j] -= alpha * Ap[j]
        rr_new = sum(float(np.vdot(x, x)) for x in res)
        if rr_new < tol * tol:
            rr = rr_new
            break
        beta = rr_new / rr
        for j in range(r):
            p[j] = res[j] + beta * p[j]
        rr = rr_new
    gram_mHa = _err_blocks(G, H_blocks, K, offsets, norm)
    normal_res = float(np.sqrt(max(0.0, rr)))
    del G, H_blocks, res, p
    # Independent packed evaluation on M.npy
    F = np.vstack(q_blocks)
    m = load_M()
    loss = 0.0
    for j0 in range(0, D, 96):
        j1 = min(D, j0 + 96)
        parts = [K[s] @ q_blocks[s][:, j0:j1] for s in range(r)]
        A_sl = np.vstack(parts)
        h = A_sl.T @ F - m[j0:j1]
        loss += float(np.vdot(h, h))
    return {
        "signed_grouped_mHa": float(1000.0 * np.sqrt(max(0.0, loss))),
        "gram_mHa": gram_mHa,
        "normal_residual_Ha": normal_res,
        "cg_iterations": iters,
        "whitened_dims": [int(q.shape[0]) for q in q_blocks],
    }


def _orthonormal_basis_rows(P: np.ndarray, rcond: float = 1e-11) -> np.ndarray:
    """Return orthonormal basis Q (k x D) for row span of P (m x D) via eigendecomposition of P P^T."""
    G = P @ P.T
    d, V = np.linalg.eigh(0.5 * (G + G.T))
    keep = d > max(rcond * float(d[-1]), 1e-13)
    inv = (V[:, keep] / np.sqrt(d[keep])[None, :]).T
    Q = inv @ P
    # Second Gram-Schmidt pass for machine-precision orthonormality
    G2 = Q @ Q.T
    d2, V2 = np.linalg.eigh(0.5 * (G2 + G2.T))
    keep2 = d2 > 1e-10
    Q = ((V2[:, keep2] / np.sqrt(d2[keep2])[None, :]).T) @ Q
    return Q


def signed_one_group_and_two_supergroup(u: np.ndarray) -> dict:
    """Compute exact 1-group unrestricted span floor AND exact 2-supergroup signed floor (#107/#113 bound)."""
    r, b, _ = u.shape
    m = load_M()
    norm = float(np.vdot(m, m))

    # 1-group unrestricted span
    P_all = proj(u).reshape(-1, D)
    Q_all = _orthonormal_basis_rows(P_all)
    H_all = (Q_all @ m) @ Q_all.T
    one_group_mHa = float(1000.0 * np.sqrt(max(0.0, norm - float(np.vdot(H_all, H_all)))))
    rank_all = int(Q_all.shape[0])
    del Q_all, H_all

    # 2-supergroup signed bound (first r//2 vs rest)
    mid = r // 2
    Q1 = _orthonormal_basis_rows(P_all[: mid * b])
    Q2 = _orthonormal_basis_rows(P_all[mid * b :])
    del P_all
    U_sv, sig, Vt_sv = np.linalg.svd(Q1 @ Q2.T, full_matrices=True)
    B1 = U_sv.T @ Q1
    B2 = Vt_sv @ Q2
    del Q1, Q2
    H1 = (B1 @ m) @ B1.T
    H2 = (B2 @ m) @ B2.T
    del B1, B2, m

    k1, k2 = H1.shape[0], H2.shape[0]
    s_pad1 = np.zeros(k1, dtype=np.float64)
    s_pad2 = np.zeros(k2, dtype=np.float64)
    ns = len(sig)
    s_pad1[:ns] = np.clip(sig, 0.0, 1.0)
    s_pad2[:ns] = np.clip(sig, 0.0, 1.0)

    # Exact closed-form two-supergroup projection energy:
    # ||H2||^2 + sum_{i,j: t_ij < 1-1e-10} (H1_ij - t_ij H2_ij)^2 / (1 - t_ij^2), where t_ij = s_i s_j
    e2_energy = float(np.vdot(H2, H2))
    t_mat = np.outer(s_pad1, s_pad1)
    H2_sub = np.zeros((k1, k1), dtype=np.float64)
    m_min = min(k1, k2)
    H2_sub[:m_min, :m_min] = H2[:m_min, :m_min]
    denom = 1.0 - t_mat * t_mat
    valid = denom > 1e-10
    diff = H1 - t_mat * H2_sub
    extra = float(np.sum((diff[valid] ** 2) / denom[valid]))
    two_sg_mHa = float(1000.0 * np.sqrt(max(0.0, norm - (e2_energy + extra))))

    return {
        "one_group_span_mHa": one_group_mHa,
        "one_group_rank": rank_all,
        "two_supergroup_mHa": two_sg_mHa,
        "supergroup_ranks": [k1, k2],
    }


def discrete_sweep_exact(
    e: np.ndarray,
    q: np.ndarray,
    u: np.ndarray,
    w: np.ndarray,
    scale: float,
    bits: int = 6,
    cpp_sweeps: int = 3,
    comp: bool = False,
) -> tuple[np.ndarray, int, int]:
    """Enhanced #113 quadratic discrete proposal + exact rank-2 cost filter + cross-term greedy batch selection."""
    r, b, c = w.shape
    e_c = np.ascontiguousarray(e, dtype=np.int32)
    P = proj(u)
    Y = T(w) @ P
    y = Y.reshape(-1, D)
    m = load_M()
    z = y @ m
    z -= (y @ y.T) @ y
    z = z.reshape(r, c, D)

    q1 = np.array(q, dtype=np.int32, copy=True)
    H = np.empty((N, N), dtype=np.float64)
    v_tmp = np.empty(N, dtype=np.float64)
    for j in range(r):
        g = w[j] @ z[j]
        if comp:
            Gj = P[j] @ P[j].T
            try:
                g = g - np.linalg.solve(Gj + 1e-12 * np.eye(b), P[j] @ g.T).T @ P[j]
            except np.linalg.LinAlgError:
                pass
        h = ((w[j] @ (Y[j] @ Y[j].T)) * w[j]).sum(-1)
        h = np.maximum(h, 1.25 * np.linalg.norm(g, axis=1))
        g += P[j] * (scale * h[:, None])
        for a_vec, t_row in zip(g, q1[j]):
            H[I_IDX, J_IDX] = H[J_IDX, I_IDX] = a_vec / SCALE
            _opt(int(bits), int(cpp_sweeps), 0, e_c.ctypes.data, H.ctypes.data, None, None, t_row.ctypes.data, v_tmp.ctypes.data)

    v = decode(e_c, q1, bits=bits)
    A = w @ Y
    delta = proj(v)
    delta -= P
    del P
    d = delta.reshape(-1, D)
    lin = np.einsum("ijk,ijk->ij", delta, w @ z)
    mu = (w * w).sum(-1)
    dot_Ad = np.einsum("ijk,ijk->ij", A, delta)
    h_AA = np.einsum("ijk,ijk->ij", A, A)
    dd = np.einsum("ijk,ijk->ij", delta, delta)
    del A, z

    # Exact rank-2 quadratic residual change per proposed atom (memory-tiled for large D!)
    quad_flat = np.empty(len(d), dtype=np.float64)
    for j0 in range(0, len(d), 256):
        dj = d[j0 : j0 + 256]
        quad_flat[j0 : j0 + 256] = np.einsum("ij,ij->i", dj, dj @ m) - ((dj @ y.T) ** 2).sum(-1)
    quad = quad_flat.reshape(r, b)
    costs = -4.0 * lin - 2.0 * mu * quad + 2.0 * h_AA * dd + 2.0 * (dot_Ad + mu * dd) ** 2 - (mu * dd) ** 2
    take = costs < -1e-16
    q1[~take] = q[~take]
    count = int(take.sum())

    ix = np.flatnonzero(take)
    if count > 0:
        a_sel = (w @ Y).reshape(-1, D)[ix]
        dd_sel = d[ix]
        a_sel = a_sel + 0.5 * mu.ravel()[ix, None] * dd_sel
        dx = dd_sel @ a_sel.T
        corr = 4.0 * ((dd_sel @ dd_sel.T) * (a_sel @ a_sel.T) + dx * dx.T)
        np.fill_diagonal(corr, 0.0)
        local = costs.ravel()[ix].copy()
        keep = np.zeros(count, dtype=bool)
        order = local.argsort()
        for _ in range(3):
            for i_ord in order:
                if keep[i_ord] != (local[i_ord] < 0.0):
                    keep[i_ord] = not keep[i_ord]
                    local += corr[i_ord] if keep[i_ord] else -corr[i_ord]
        take.ravel()[ix] = keep
        q1[~take] = q[~take]
    q1 = canonicalize_words_5bit(e_c, q1, bits=bits)
    return q1, count, int(take.sum())


def residual_reseed_weak_atoms(
    e: np.ndarray,
    q: np.ndarray,
    u: np.ndarray,
    w: np.ndarray,
    n_replace_per_group: int = 4,
    bits: int = 6,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, int]:
    """Replace the weakest atoms in each group with fresh 6-bit atoms maximizing |v^T E_mode v| on current residual."""
    r, b, c = w.shape
    e_c = np.ascontiguousarray(e, dtype=np.int32)
    P = proj(u)
    Y = T(w) @ P
    y = Y.reshape(-1, D)
    m = load_M()
    # Compute residual diagonal energy and leading residual columns via randomized SVD / top diagonal pivots
    # Low-memory exact residual column sampling: compute residual diagonal diag(E) = diag(M) - sum_k y_k^2
    diag_E = m.diagonal() - np.sum(y * y, axis=0)
    # Pick top R * n_replace_per_group residual columns
    n_tot = min(D, max(r * n_replace_per_group * 2, 64))
    top_cols = np.argsort(-diag_E)[:n_tot]
    # Build residual columns E[:, top_cols] = M[:, top_cols] - y^T (y[:, top_cols])
    E_cols = np.array(m[:, top_cols], dtype=np.float64) - y.T @ y[:, top_cols]  # shape (D, n_tot)
    col_norms = np.linalg.norm(E_cols, axis=0)
    order_cols = np.argsort(-col_norms)

    # Identify weakest atoms per group via exact marginal deletion price
    q_new = np.array(q, dtype=np.int32, copy=True)
    H = np.empty((N, N), dtype=np.float64)
    v_tmp = np.empty(N, dtype=np.float64)
    col_ptr = 0
    replaced = 0
    for j in range(r):
        Gj = (u[j] @ u[j].T) ** 2
        try:
            invG = np.linalg.inv(Gj + 1e-11 * np.eye(b))
            A_loc = w[j] @ (T(w[j]) @ Gj @ w[j])
            price = (w[j] * A_loc).sum(-1) / np.maximum(np.diag(invG), 1e-12)
        except np.linalg.LinAlgError:
            price = (w[j] * w[j]).sum(-1)
        weak_idx = np.argsort(price)[:n_replace_per_group]
        for wi in weak_idx:
            if col_ptr >= len(order_cols):
                break
            c_idx = order_cols[col_ptr]
            col_ptr += 1
            vec_d = E_cols[:, c_idx]
            H[I_IDX, J_IDX] = H[J_IDX, I_IDX] = vec_d / SCALE
            # Initialize from leading absolute eigenvector of H
            evals, evecs = np.linalg.eigh(H)
            k_best = int(np.argmax(np.abs(evals)))
            target = np.ascontiguousarray(evecs[:, k_best], dtype=np.float64)
            t_row = np.zeros(N - 1, dtype=np.int32)
            _opt(int(bits), 4, 1, e_c.ctypes.data, H.ctypes.data, None, target.ctypes.data, t_row.ctypes.data, v_tmp.ctypes.data)
            q_new[j, wi] = t_row
            replaced += 1
    q_new = canonicalize_words_5bit(e_c, q_new, bits=bits)
    return q_new, replaced


def optimize_6bit_grouped(
    u_init: np.ndarray,
    w_init: np.ndarray | None,
    c: int,
    tree_edges: np.ndarray,
    *,
    n_sweeps: int = 24,
    n_reseed_rounds: int = 2,
    bits: int = 6,
    label: str = "",
    snap_sweeps: int = 3,
    cpp_sweeps: int = 3,
) -> dict:
    """Full grouped 6-bit optimization pipeline: refined snap -> W baseline -> exact quadratic sweeps -> weak-atom reseed -> polish."""
    t0 = time.monotonic()
    e_c = np.ascontiguousarray(tree_edges, dtype=np.int32)
    assert validate_tree(e_c), "Invalid Givens tree!"
    r, b, _ = u_init.shape
    q, v = snap_refined(e_c, u_init, bits=bits, sweeps=snap_sweeps)
    round_mHa = replay_packed(v, w_init) if w_init is not None else float("nan")
    w, val, first_val = covariance_fit(v, u_init if w_init is not None else None, w_init, c, n_sweeps=14)
    u = v
    init_mHa = val
    hist = [{"phase": "init", "round_mHa": round_mHa, "first_fit_mHa": first_val, "baseline_mHa": val, "s": round(time.monotonic() - t0, 2)}]
    print(f"[{label}] init: round={round_mHa:.3f} first={first_val:.3f} base={val:.3f} mHa (peak={peak()/1e6:.1f} MB)", flush=True)

    scales = [1.6, 1.15, 0.9, 0.65, 1.35, 0.45, 0.8, 0.35]
    n_acc = 0
    for step in range(n_sweeps):
        sc = scales[step % len(scales)]
        comp = (step % 5 == 4)
        trial_q, n_cand, n_kept = discrete_sweep_exact(e_c, q, u, w, sc, bits=bits, cpp_sweeps=cpp_sweeps, comp=comp)
        trial_v = decode(e_c, trial_q, bits=bits)
        g, cand_val, _ = covariance_fit(trial_v, u, w, c, n_sweeps=5)
        ok = cand_val < val - 1e-7
        if ok:
            q, u, w, val = trial_q, trial_v, g, cand_val
            n_acc += 1
        else:
            w, val, _ = covariance_fit(u, u, w, c, n_sweeps=4)
        if step in (0, 3, 7, 11, 15, 19, n_sweeps - 1) or ok:
            hist.append({
                "phase": "sweep", "step": step, "scale": sc, "comp": comp,
                "cand": n_cand, "kept": n_kept, "acc": ok, "mHa": round(val, 6),
                "s": round(time.monotonic() - t0, 2),
            })
        if (step + 1) % 6 == 0 or step == n_sweeps - 1:
            print(f"[{label}] sweep {step+1}/{n_sweeps}: mHa={val:.4f} (acc={n_acc}, cand={n_cand}, kept={n_kept}) [{time.monotonic()-t0:.1f}s]", flush=True)

    # Weak-atom residual reseeding rounds + follow-up sweeps
    for rr_idx in range(n_reseed_rounds):
        trial_q, n_rep = residual_reseed_weak_atoms(e_c, q, u, w, n_replace_per_group=4, bits=bits)
        trial_v = decode(e_c, trial_q, bits=bits)
        g, cand_val, _ = covariance_fit(trial_v, u, w, c, n_sweeps=10)
        ok = cand_val < val - 1e-7
        if ok:
            q, u, w, val = trial_q, trial_v, g, cand_val
            # Follow up with 4 refinement sweeps after accepted reseed
            for sub in range(4):
                sc = [1.2, 0.8, 0.55, 0.4][sub]
                tq2, nc2, nk2 = discrete_sweep_exact(e_c, q, u, w, sc, bits=bits, cpp_sweeps=cpp_sweeps)
                tv2 = decode(e_c, tq2, bits=bits)
                g2, cv2, _ = covariance_fit(tv2, u, w, c, n_sweeps=5)
                if cv2 < val - 1e-7:
                    q, u, w, val = tq2, tv2, g2, cv2
        hist.append({
            "phase": "reseed", "round": rr_idx, "replaced": n_rep, "acc": ok,
            "mHa": round(val, 6), "s": round(time.monotonic() - t0, 2),
        })
        print(f"[{label}] reseed {rr_idx+1}/{n_reseed_rounds}: acc={ok} mHa={val:.4f} [{time.monotonic()-t0:.1f}s]", flush=True)

    # Final exact W polish
    w, gram_val, _ = covariance_fit(u, u, w, c, n_sweeps=60)
    exact_mHa = replay_packed(decode(e_c, q, bits=bits), w)
    assert abs(exact_mHa - gram_val) < 1e-4, f"Mismatch exact={exact_mHa} vs gram={gram_val}"

    # Compute exact relaxation lower bounds on final 6-bit dictionary
    sg_info = signed_grouped_floor(u)
    span_info = signed_one_group_and_two_supergroup(u)

    print(
        f"[{label}] DONE: PSD={exact_mHa:.4f} | signed_grp={sg_info['signed_grouped_mHa']:.4f} "
        f"| 2sg={span_info['two_supergroup_mHa']:.4f} | 1grp_span={span_info['one_group_span_mHa']:.4f} mHa "
        f"[{time.monotonic()-t0:.1f}s, peak={peak()/1e6:.1f} MB]",
        flush=True,
    )
    return {
        "label": label,
        "shape": [r, b, c],
        "bits": bits,
        "round_mHa": round_mHa,
        "baseline_mHa": init_mHa,
        "final_psd_mHa": exact_mHa,
        "final_gram_mHa": gram_val,
        "signed_grouped": sg_info,
        "span_bounds": span_info,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "peak_bytes": peak(),
        "history": hist,
        "q": q,
        "w": w,
        "tree_edges": e_c,
    }
