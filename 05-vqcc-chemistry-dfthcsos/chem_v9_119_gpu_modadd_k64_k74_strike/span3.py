# SPDX-License-Identifier: Apache-2.0
# Adapted by #119 from #116 for the CUDA workspace, no GPU use here.
from common import *
from scipy.linalg import eigh,eigvalsh
TRIL_I,TRIL_J,SC=I,J,SCALE
M_MMAP=np.load(SRC/'M.npy',mmap_mode='r')
M2=float(np.einsum("ij,ij->", M_MMAP,M_MMAP))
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
    for h in range(5, H16):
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



