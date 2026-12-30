# SPDX-License-Identifier: Apache-2.0
"""Clean-room FP64 chemistry evaluator, Givens tree backprop, and raw FCIDUMP replay."""
from __future__ import annotations

import math
import sys
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment

from guard125 import (
    DIR_105,
    INP_15_MARGIN,
    INP_24_7B,
    INP_24_CONT,
    VERIFIER_DIR,
    peak_rss_bytes,
)

N = 76
TRIL_I, TRIL_J = np.tril_indices(N)
D = len(TRIL_I)  # 2926
SC = np.where(TRIL_I == TRIL_J, 1.0, math.sqrt(2.0))
STEP_RAD = math.pi / 64.0

M_MMAP = np.load(DIR_105 / "M.npy", mmap_mode="r")
_CTX = np.load(DIR_105 / "context.npz")
BASE_H1 = _CTX["base"].astype(np.float64)
DIAG_D = _CTX["d"].astype(np.float64)
G0 = float(_CTX["g0"])
M2 = float(np.einsum("ij,ij->", M_MMAP, M_MMAP))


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
    r, b, c = w.shape
    out = np.empty((r, c, D), dtype=np.float64)
    for k in range(r):
        out[k] = w[k].T @ proj_P(u[k])
    return out.reshape(-1, D)


def err_e2_mha(y: np.ndarray) -> float:
    s = 0.0
    for k in range(0, D, 192):
        e = y[:, k : k + 192].T @ y - M_MMAP[k : k + 192]
        s += float(np.vdot(e, e))
    return math.sqrt(max(0.0, s)) * 1e3


def cov_psd_sweeps(u: np.ndarray, w: np.ndarray, sweeps: int = 8) -> np.ndarray:
    """Exact block-conditional PSD Gauss-Seidel sweeps on W with fixed U (low-RSS tiled)."""
    r, b, c = w.shape
    Q_list, T_list, Tinv_list = [], [], []
    for k in range(r):
        G = (u[k] @ u[k].T) ** 2
        ev, V = eigh(G)
        cut = max(1e-12 * float(ev[-1]), 1e-15)
        keep = ev > cut
        ev_k, V_k = ev[keep], V[:, keep]
        inv_s = 1.0 / np.sqrt(ev_k)
        s = np.sqrt(ev_k)
        pk = proj_P(u[k])
        Q_list.append((V_k * inv_s[None, :]).T @ pk)
        del pk
        T_list.append((V_k * s[None, :]).T)
        Tinv_list.append(V_k * inv_s[None, :])
    dims = [q.shape[0] for q in Q_list]
    offs = np.cumsum([0] + dims)
    mt = [np.zeros((dims[k], dims[k]), dtype=np.float64) for k in range(r)]
    for col0 in range(0, D, 384):
        col1 = min(D, col0 + 384)
        M_blk = np.ascontiguousarray(M_MMAP[:, col0:col1])
        for k in range(r):
            mt[k] += (Q_list[k] @ M_blk) @ Q_list[k][:, col0:col1].T
        del M_blk
    for k in range(r):
        mt[k] = 0.5 * (mt[k] + mt[k].T)
    G_blk = [[None] * r for _ in range(r)]
    for k in range(r):
        for j in range(k, r):
            g_kj = Q_list[k] @ Q_list[j].T
            G_blk[k][j] = g_kj
            if j != k:
                G_blk[j][k] = g_kj.T
    del Q_list

    z = [T_list[k] @ w[k] for k in range(r)]
    A_blk = [[G_blk[k][j] @ z[j] for j in range(r)] for k in range(r)]
    for _ in range(sweeps):
        for k in range(r):
            mk = dims[k]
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


def grad_u_w(u: np.ndarray, w: np.ndarray):
    r, b, c = w.shape
    y = build_Y(u, w)
    a = y @ y.T
    f = y @ M_MMAP
    val = 0.25 * (M2 + float(np.vdot(a, a)) - 2.0 * float(np.vdot(y, f)))
    f *= -1.0
    f += a @ y
    g = f.reshape(r, c, D)
    gu = np.empty_like(u)
    hu = np.empty((r, b), dtype=np.float64)
    for k in range(r):
        h = w[k] @ g[k]
        gu[k] = 2.0 * (unpack_sym(h) @ u[k, :, :, None])[..., 0]
        hu[k] = 2.0 * np.sum(
            (w[k] @ a[k * c : (k + 1) * c, k * c : (k + 1) * c]) * w[k], axis=-1
        )
    return val, gu, hu


def decode_words(q: np.ndarray, edges: np.ndarray, return_amp: bool = False):
    th = q.astype(np.float64) * STEP_RAD
    orig = th.shape[:-1]
    th2 = th.reshape(-1, N - 1)
    u = np.zeros((len(th2), N), dtype=np.float64)
    u[:, 0] = 1.0
    amp = np.empty_like(th2) if return_amp else None
    co, si = np.cos(th2), np.sin(th2)
    for k, (p, c) in enumerate(edges):
        up = u[:, p].copy()
        if return_amp:
            amp[:, k] = up
        u[:, c] = up * si[:, k]
        u[:, p] = up * co[:, k]
    u = norm_rows(u).reshape(orig + (N,))
    if return_amp:
        return u, amp.reshape(orig + (N - 1,))
    return u


def tangent_words(q_2b: np.ndarray, edges: np.ndarray, w: np.ndarray):
    """Exact molecular objective, gradient, and diagonal Hessian wrt signed integer words q_2b."""
    u, amp = decode_words(q_2b, edges, return_amp=True)
    val, gu, hu = grad_u_w(u.reshape(*w.shape[:2], N), w)
    z = gu.reshape(-1, N).copy()
    gt = np.empty_like(amp)
    th = q_2b.astype(np.float64) * STEP_RAD
    co, si = np.cos(th), np.sin(th)
    for k in range(N - 2, -1, -1):
        a, b = edges[k]
        gt[:, k] = STEP_RAD * amp[:, k] * (co[:, k] * z[:, b] - si[:, k] * z[:, a])
        z[:, a] = co[:, k] * z[:, a] + si[:, k] * z[:, b]
    ht = np.maximum(1e-20, hu.reshape(-1, 1) * (amp ** 2) * (STEP_RAD ** 2))
    return val, gt, ht


def signed6(q: np.ndarray) -> np.ndarray:
    return ((q.astype(np.int64) + 32) % 64 - 32).astype(np.float64)


def curvature(q: np.ndarray, edges: np.ndarray, w: np.ndarray, o: np.ndarray, w_1b_mult: float = 0.07) -> np.ndarray:
    """Exact diagonal curvature weights matching #114 lock.py::curvature (configurable 1b weight)."""
    u, amp = decode_words(q, edges, return_amp=True)
    U = u[N:].reshape(*w.shape[:2], N)
    a = T(w) @ ((U @ T(U)) ** 2) @ w
    mu = np.sum((w @ a) * w, axis=-1).ravel()
    h = BASE_H1 - unpack_sym(o.ravel() @ build_Y(U, w))
    val, v = np.linalg.eigh(h)
    _, col = linear_sum_assignment(-np.abs(u[:N] @ v))
    return np.maximum(
        1e-19,
        (STEP_RAD ** 2) * (amp ** 2) * np.r_[w_1b_mult * (val[col] ** 2), 4.0 * mu][:, None],
    )


def fit_offsets(y: np.ndarray, v_1b: np.ndarray) -> np.ndarray:
    o = -y @ DIAG_D
    vp = proj_P(v_1b)
    yy = y @ y.T
    ridge = 1e-5

    def one(ov):
        h = BASE_H1 - unpack_sym(ov @ y)
        vals, V = np.linalg.eigh(h)
        _, col = linear_sum_assignment(-np.abs(v_1b @ V))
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


def eval_table(q: np.ndarray, edges: np.ndarray, w: np.ndarray, o: np.ndarray | None = None):
    u = decode_words(q, edges)
    U = u[N:].reshape(*w.shape[:2], N)
    y = build_Y(U, w)
    if o is None:
        o = fit_offsets(y, u[:N]).reshape(w.shape[0], w.shape[2])
    h = BASE_H1 - unpack_sym(o.ravel() @ y)
    vals, V = np.linalg.eigh(h)
    _, col = linear_sum_assignment(-np.abs(u[:N] @ V))
    E = u[:N].T @ (u[:N] * vals[col, None]) - h
    e1 = float(np.linalg.norm(E) * 1e3)
    e2 = err_e2_mha(y)
    gap = float(G0 - 2.0 * float(vals.clip(max=0.0).sum()) + 0.5 * float(np.vdot(o, o)))
    lam = float(
        np.abs(vals).sum()
        + 0.25 * np.sum((np.abs(w).sum(1) + np.abs(o + w.sum(1))) ** 2)
    )
    leff = float(math.sqrt(gap * (2.0 * lam - gap))) if 0.0 < gap < 2.0 * lam else None
    return dict(e1_mha=e1, e2_mha=e2, gap=gap, Lambda=lam, lambda_eff=leff), o


def load_shape(tag: str):
    """Load (q, edges, w, o) for '15_95_29' or '24_63_24_7b'."""
    if tag == "15_95_29":
        z = np.load(INP_15_MARGIN)
    elif tag == "24_63_24_7b":
        z = np.load(INP_24_7B)
    else:
        raise ValueError(tag)
    q = z["angle_words"].astype(np.uint8).copy()
    edges = z["tree_edges"].astype(np.int64).copy()
    w = z["W"].astype(np.float64).copy()
    o = (z["H2_I"].astype(np.float64) - w.sum(axis=1)).copy()
    return q, edges, w, o


def verify_raw_fcidump_words(q: np.ndarray, edges: np.ndarray, w: np.ndarray, o: np.ndarray) -> dict:
    """Official raw FCIDUMP replay using dfthcsos.scoreinfra.dfthc_math."""
    if str(VERIFIER_DIR) not in sys.path:
        sys.path.insert(0, str(VERIFIER_DIR))
    from dfthcsos.scoreinfra.reference import (
        load_reference,
        check_fcidump,
        load_fixed_shifts,
        UPPER_ENERGY,
    )
    from dfthcsos.scoreinfra.dfthc_math import evaluate_dfthc_vectors, symmetric_from_lower

    shifts = load_fixed_shifts()
    S = np.asarray(symmetric_from_lower(shifts["Hsym_lower"], N), dtype=np.float64)
    beta_1 = float(shifts["H1_I"]) - 0.5 * float(np.trace(S))
    ref = load_reference(check_fcidump())
    u_all = decode_words(q, edges)
    res = evaluate_dfthc_vectors(u_all, w, o, S, beta_1, ref, energy_upper=UPPER_ENERGY)
    return {
        k: (float(v) if isinstance(v, (float, np.floating)) else bool(v))
        for k, v in res.items()
    }


def audit_gl11_l12(
    q: np.ndarray,
    locked_batches: list[int],
    batch_maps: dict[int, tuple[np.ndarray, int]],
    m16_check: bool = False,
) -> dict:
    """Exact algebraic audit: verifies L12 (omitted masks 9, 11, 13 in rotated M_k basis)
    AND exact mixed rank m16(Delta_tilde_k) on EVERY locked batch k!
    """
    from gl11_ops import apply_affine_vec

    assert np.all((q >> 6) == ((q >> 5) & 1)), "Not sign-paired 7-bit words!"
    A = len(q)
    addrs = np.arange(A, dtype=np.int64)
    ranks = {}
    h_effs = {}
    for k in locked_batches:
        M_k, c_k = batch_maps[k]
        ap = apply_affine_vec(M_k, c_k, addrs)
        hp = ap >> 4
        lp = ap & 15
        uniq_h = np.unique(hp)
        H_eff = int(len(uniq_h))
        h_effs[k] = H_eff
        max_h = int(hp.max()) + 1
        wk = q[:, 5 * k : 5 * (k + 1)]
        wp = q[:, 5 * (k - 1) : 5 * k] if k > 0 else np.zeros_like(wk)
        dk = wk ^ wp

        # Build rotated table with exact don't-care completion on incomplete quads!
        bank_map = np.full((max_h, 16), -1, dtype=np.int64)
        bank_map[hp, lp] = addrs

        # Verify every full legal quad in locked cosets has exact XOR == 0
        for h in uniq_h:
            b = bank_map[h]
            for cs in ((0, 1, 8, 9), (2, 3, 10, 11), (4, 5, 12, 13)):
                if all(b[l] >= 0 for l in cs):
                    xv = np.bitwise_xor.reduce(dk[[b[l] for l in cs]], axis=0)
                    assert np.all(xv == 0), f"L12 violation batch={k} h={h} coset={cs}"

        # Compute exact mixed rank on legal pairs in rotated (h', l') basis
        # Build rotated delta array (completed on illegal slots to check linear-hash m16)
        rot = np.zeros((max_h, 16, 5), dtype=np.uint8)
        rot[hp, lp] = dk
        # If m16_check, verify hash(dk) is constant within each bank h' across all legal l'!
        if m16_check:
            for h in uniq_h:
                b = bank_map[h]
                legal_l = [l for l in range(16) if b[l] >= 0]
                for lane in range(5):
                    mod_h = 4 if lane == 0 else 8
                    vals = [
                        ((int(dk[b[l], lane]) & 63) ^ ((int(dk[b[l], lane]) & 63) >> 3) ^ (((int(dk[b[l], lane]) & 63) >> 5) * 3)) & (mod_h - 1)
                        for l in legal_l
                    ]
                    assert len(set(vals)) <= 1, f"M16 hash violation batch={k} h={h} lane={lane}: {set(vals)}"
            # Complete illegal slots so ANF[9,11,13]==0 AND hash constancy holds
            for h in uniq_h:
                b = bank_map[h]
                # Find any legal ref for hash constancy
                l_ref = next(l for l in range(16) if b[l] >= 0)
                ref_word = rot[h, l_ref].copy()
                for l in range(16):
                    if b[l] < 0:
                        rot[h, l] = ref_word
                # Fix any partial quad with 1..3 illegal slots
                for cs in ((0, 1, 8, 9), (2, 3, 10, 11), (4, 5, 12, 13)):
                    ill = [l for l in cs if b[l] < 0]
                    if 0 < len(ill) < 4:
                        # XOR of all 4 currently has hash == 0 (since all 4 have same hash!),
                        # so XORing that into ill[0] preserves hash constancy AND kills quad XOR!
                        rot[h, ill[0]] ^= np.bitwise_xor.reduce(rot[h, list(cs)], axis=0)

        # Compute GF(2) mixed rank of legal rows
        # Use bit expansion (30 active bits) of mixed(h, l) = rot[h, l] ^ rot[h, 0] ^ rot[0, l] ^ rot[0, 0]
        # (for non-m16, fill illegal slots in partial quads so ANF check is exact too)
        if not m16_check:
            for h in uniq_h:
                b = bank_map[h]
                for cs in ((0, 1, 8, 9), (2, 3, 10, 11), (4, 5, 12, 13)):
                    ill = [l for l in cs if b[l] < 0]
                    if 0 < len(ill) < 4:
                        rot[h, ill[0]] ^= np.bitwise_xor.reduce(rot[h, list(cs)], axis=0)
        # Verify ANF masks 9, 11, 13 == 0 on ALL occupied banks h'!
        anf = rot[uniq_h].copy()
        for step in (1, 2, 4, 8):
            idx_hi = np.arange(16)
            idx_hi = idx_hi[(idx_hi & step) != 0]
            anf[:, idx_hi] ^= anf[:, idx_hi ^ step]
        assert not anf[:, [9, 11, 13]].any(), f"ANF[9,11,13] nonzero on batch {k}!"

        # Compute mixed rank over occupied banks
        mix = rot[uniq_h] ^ rot[uniq_h, :1] ^ rot[:1, :] ^ rot[:1, :1]
        # Only rank on 6-bit words (bit 6 == bit 5 -> 30 bits)
        basis = {}
        for row in mix.reshape(-1, 5):
            v = 0
            for j in range(5):
                v |= (int(row[j]) & 63) << (6 * j)
            while v:
                p = v.bit_length()
                if p not in basis:
                    basis[p] = v
                    break
                v ^= basis[p]
        ranks[k] = len(basis)
        if m16_check:
            assert ranks[k] <= 16, f"M16 rank {ranks[k]} > 16 on batch {k}!"
    return dict(ranks=ranks, h_effs=h_effs)


if __name__ == "__main__":
    for tag in ("15_95_29", "24_63_24_7b"):
        q, e, w, o = load_shape(tag)
        m, _ = eval_table(q, e, w, o)
        print(tag, m, f"rss={peak_rss_bytes()/1e6:.1f}MB", flush=True)
