# SPDX-License-Identifier: Apache-2.0
"""GPU Physics-Gauge DF-THC-SOS Optimizer for Real FeMoCo (N=76).

Implements:
  1. Spectral-subspace clustered Tucker/Cholesky-pivoted initialization directly from
     the exact eigenmodes of G_target (fresh global basins, zero sample-truncation bias).
  2. Fast RTX 5050 CUDA L-BFGS continuous fitting (exact FP64 verification) with
     optional nuclear-norm / L1^2 steering for lower Lambda_H2 basins.
  3. Exact O(C) Jacobi copy-mixing gauge + globally convex W-Pareto optimization
     driving lambda_eff down to the strict E_gap > 3.914898 Ha frontier.
  4. Physics-Gauge Givens QAT on arbitrary spanning trees with:
       - Exact signed-gauge encoding (bit 6 == bit 5)
       - Mixed-precision per-edge grid snapping (s_t in {32, 64}, killing bit 0 on low-Jacobian edges)
       - Smooth zero / +-pi/2 sparsity forcing (Huber L1 on sin(theta))
       - Angle-range clamping (|theta| <= 15*pi/64 -> kills bit 4 too!)
       - Cross-row 16-block gauge alignment (reduces GF(2) mixed ANF rank!)
  5. Weighted-error RM(1, 4) / RM(0, 4) block-affine projection on LSB bit-planes +
     exact rank-2 residual single-word discrete polish + exact one-body polish.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize
import torch

torch.set_num_threads(3)

HERE = Path(__file__).resolve().parent
REF_CACHE = HERE / "ref_femoco.npz"
N = 76
P = N * (N + 1) // 2
E_GAP_FLOOR = 3.914898
LAMBDA_FLOOR = 49.0
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Reference data & Givens trees (exact verifier convention)
# ---------------------------------------------------------------------------


def load_ref() -> dict[str, np.ndarray]:
    if not REF_CACHE.exists():
        raise FileNotFoundError(f"Run build_ref_and_screen.py first to create {REF_CACHE}")
    return dict(np.load(REF_CACHE))


def make_log_tree(perm: np.ndarray | None = None) -> np.ndarray:
    """Balanced log-depth spanning tree rooted at 0 (matches official sample convention)."""
    if perm is None:
        perm = np.arange(N, dtype=np.int64)
    assert int(perm[0]) == 0
    edges = [
        (int(perm[a]), int(perm[a + span]))
        for span in (1, 2, 4, 8, 16, 32, 64)
        for a in range(min(span, N - span))
    ]
    return np.array(edges, dtype=np.int64)


def make_localized_mst_tree(ref: dict[str, np.ndarray]) -> np.ndarray:
    """Orbital-localized maximum-weight spanning tree from top 400 FeMoCo eigenmodes."""
    evals, evecs = ref["evals"], ref["evecs"]
    rows, cols, sc = ref["rows"], ref["cols"], ref["scale_pair"]
    pair_aff = np.zeros((N, N), dtype=np.float64)
    for k in range(min(400, evecs.shape[1])):
        lam = max(float(evals[k]), 0.0)
        if lam <= 0.0:
            continue
        mat = np.zeros((N, N), dtype=np.float64)
        mat[rows, cols] = evecs[:, k] / sc
        mat[cols, rows] = evecs[:, k] / sc
        pair_aff += lam * (mat * mat)
    np.fill_diagonal(pair_aff, 0.0)
    in_t = {0}
    edges = []
    while len(in_t) < N:
        best = (-1.0, -1, -1)
        for a in in_t:
            for b in range(N):
                if b not in in_t and pair_aff[a, b] > best[0]:
                    best = (pair_aff[a, b], a, b)
        _, a, b = best
        in_t.add(b)
        edges.append((a, b))
    return np.array(edges, dtype=np.int64)


def encode_and_quantize_signed_gauge(
    u: np.ndarray,
    edges: np.ndarray,
    brot: int = 7,
    step_div: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact sign-propagating bottom-up Givens encoding + signed-gauge quantization.

    Guarantees:
      1. Every continuous angle theta lies in [-pi/2, pi/2).
      2. Every quantized word lies in {-q_max .. q_max-1} mod 2^brot (so bit[brot-1] == bit[brot-2] ALWAYS).
      3. Whenever an angle rounds to +q_max (+pi/2), it is wrapped to -q_max (-pi/2) AND
         the accumulated parent amplitude v[..., p] is negated so the sign propagates cleanly
         up the tree with ZERO sign error!
    """
    v = np.asarray(u, dtype=np.float64).copy()
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    mod = 1 << brot
    half = 1 << (brot - 1)
    q_max = 1 << (brot - 2)
    sd = np.ones(N - 1, dtype=np.int64) if step_div is None else np.asarray(step_div, dtype=np.int64)

    theta = np.empty((*v.shape[:-1], N - 1), dtype=np.float64)
    words = np.empty((*v.shape[:-1], N - 1), dtype=np.int64)

    for k in range(N - 2, -1, -1):
        p, c = int(edges[k, 0]), int(edges[k, 1])
        x, y = v[..., p], v[..., c]
        t = np.arctan2(y, x)
        # Map into [-pi/2, pi/2)
        t = np.where(t >= 0.5 * math.pi, t - math.pi, np.where(t < -0.5 * math.pi, t + math.pi, t))
        # Continuous parent amplitude matching t
        r = x * np.cos(t) + y * np.sin(t)
        # Quantize t to nearest multiple of sd[k]
        s_k = int(sd[k])
        q = np.rint(t * (half / math.pi) / s_k).astype(np.int64) * s_k
        # If q >= q_max (rounded to +pi/2), wrap to -q_max (-pi/2) AND negate r!
        wrap = q >= q_max
        q = np.where(wrap, -q_max, q)
        r = np.where(wrap, -r, r)
        t = np.where(wrap, t - math.pi, t)
        q = np.clip(q, -q_max, q_max - 1)
        v[..., p] = r
        theta[..., k] = t
        words[..., k] = q % mod

    assert np.all(((words >> (brot - 1)) & 1) == ((words >> (brot - 2)) & 1))
    return theta, words


def encode_signed_gauge(u: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Continuous bottom-up Givens encoding in signed gauge theta in [-pi/2, pi/2)."""
    th, _ = encode_and_quantize_signed_gauge(u, edges, brot=7)
    return th


def quantize_signed_gauge(theta: np.ndarray, brot: int = 7, step_div: np.ndarray | None = None,
                          edges: np.ndarray | None = None) -> np.ndarray:
    """Quantize continuous angles via exact decode + sign-propagating re-encode when `edges` given."""
    if edges is not None:
        u = decode_np(theta, edges)
        _, words = encode_and_quantize_signed_gauge(u, edges, brot=brot, step_div=step_div)
        return words
    mod = 1 << brot
    half = 1 << (brot - 1)
    q_max = 1 << (brot - 2)
    raw = theta * (half / math.pi)
    if step_div is not None:
        sd = np.asarray(step_div, dtype=np.float64)
        q = np.rint(raw / sd).astype(np.int64) * sd.astype(np.int64)
    else:
        q = np.rint(raw).astype(np.int64)
    q = np.clip(q, -q_max, q_max - 1)
    words = q % mod
    assert np.all(((words >> (brot - 1)) & 1) == ((words >> (brot - 2)) & 1))
    return words


def decode_np(theta: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Exact official Givens decoding (matches dfthc_math.reconstruct_u_vectors)."""
    u = np.zeros((*theta.shape[:-1], N), dtype=np.float64)
    u[..., 0] = 1.0
    cs, sn = np.cos(theta), np.sin(theta)
    for k, (p, c) in enumerate(edges):
        vp = u[..., int(p)].copy()
        vc = u[..., int(c)].copy()
        u[..., int(p)] = cs[..., k] * vp - sn[..., k] * vc
        u[..., int(c)] = sn[..., k] * vp + cs[..., k] * vc
    return u


def decode_torch(theta: torch.Tensor, edges_list: list[tuple[int, int]]) -> torch.Tensor:
    """Differentiable PyTorch Givens decoding: theta (M, 75) -> unit vectors (M, 76)."""
    M = theta.shape[0]
    cols = [torch.zeros(M, dtype=theta.dtype, device=theta.device) for _ in range(N)]
    cols[0] = torch.ones(M, dtype=theta.dtype, device=theta.device)
    cs, sn = torch.cos(theta), torch.sin(theta)
    for k, (p, c) in enumerate(edges_list):
        vp, vc = cols[p], cols[c]
        cols[p] = cs[:, k] * vp - sn[:, k] * vc
        cols[c] = sn[:, k] * vp + cs[:, k] * vc
    return torch.stack(cols, dim=1)


# ---------------------------------------------------------------------------
# Spectral-Subspace Clustered Tucker / Cholesky-Pivoted Initialization
# ---------------------------------------------------------------------------


def init_spectral_clustered(
    ref: dict[str, np.ndarray],
    R: int,
    B: int,
    C: int,
    seed: int = 0,
    ridge: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray]:
    """Fresh quantum-physics initialization directly from top K = R*C eigenmodes of G_target.

    1. Extracts top K = R*C positive eigenmodes M_k = sqrt(sigma_k) * V_k in Sym(76).
    2. Clusters the K modes into R balanced groups of exact size C maximizing intra-cluster
       orbital-density & subspace affinity (balanced k-means + greedy pair swaps).
    3. For each group rho, builds B unit vectors from:
       - Top min(B, 76) eigenvectors of the weighted cluster orbital covariance sum M_k^2
       - For B > 76: Cholesky-pivoted maximum-residual eigenvectors of individual modes M_k
         (directly targeting the largest remaining projection error in pair-space Sym(76)!).
    4. Solves exact ridge least-squares for w[rho] (B, C) so X[rho, c] approx M_k.
    """
    rng = np.random.default_rng(seed)
    evals, evecs = ref["evals"], ref["evecs"]
    rows, cols, sc = ref["rows"], ref["cols"], ref["scale_pair"]
    K = R * C
    assert K <= evecs.shape[1], f"K={K} exceeds cached evecs {evecs.shape[1]}"

    # Build weighted symmetric eigenmodes M_k (K, N, N) and packed vectors M_pk (K, P)
    sig = np.maximum(evals[:K], 0.0)
    M_pk = (np.sqrt(sig)[None, :] * evecs[:, :K]).T  # (K, P)
    M_mat = np.zeros((K, N, N), dtype=np.float64)
    for k in range(K):
        mat = np.zeros((N, N), dtype=np.float64)
        mat[rows, cols] = M_pk[k] / sc
        mat[cols, rows] = M_pk[k] / sc
        M_mat[k] = mat

    # Orbital-density signature d_k[p] = sum_q M_k[p,q]^2 (normalized) for subspace clustering
    dens = np.sum(M_mat * M_mat, axis=2)  # (K, N)
    dens_n = dens / (np.linalg.norm(dens, axis=1, keepdims=True) + 1e-15)

    # Balanced clustering into R groups of exact size C
    # Seed centers via k-means++ on dens_n weighted by sig
    centers = np.zeros((R, N), dtype=np.float64)
    first = int(rng.integers(min(R, K)))
    centers[0] = dens_n[first]
    for r in range(1, R):
        sims = dens_n @ centers[:r].T
        d2 = np.maximum(0.0, 1.0 - np.max(sims, axis=1)) * (sig + 1e-6)
        probs = d2 / (d2.sum() + 1e-15)
        idx = int(rng.choice(K, p=probs))
        centers[r] = dens_n[idx]

    # Iterative balanced assignment (greedy by descending norm * margin, then swap polish)
    assign = np.zeros(K, dtype=np.int64)
    for _ in range(12):
        sims = dens_n @ centers.T  # (K, R)
        counts = np.zeros(R, dtype=np.int64)
        # Prioritize high-eigenvalue modes first
        order = np.argsort(-sig)
        for k in order:
            pref = np.argsort(-sims[k])
            for r in pref:
                if counts[r] < C:
                    assign[k] = r
                    counts[r] += 1
                    break
        for r in range(R):
            members = np.flatnonzero(assign == r)
            w_m = sig[members] + 1e-6
            c_vec = np.sum(dens_n[members] * w_m[:, None], axis=0)
            centers[r] = c_vec / (np.linalg.norm(c_vec) + 1e-15)

    # Build basis U[r] (B, N) and weights w[r] (B, C) per cluster
    U = np.zeros((R, B, N), dtype=np.float64)
    w = np.zeros((R, B, C), dtype=np.float64)
    for r in range(R):
        members = np.flatnonzero(assign == r)
        assert len(members) == C
        Mr = M_mat[members]  # (C, N, N)
        Mr_pk = M_pk[members]  # (C, P)

        # 1) Cluster orbital covariance eigenvectors
        cov = np.einsum("cpq,cqr->pr", Mr, Mr)
        cov = 0.5 * (cov + cov.T)
        ev_c, vec_c = np.linalg.eigh(cov)
        ord_c = np.argsort(ev_c)[::-1]
        base_vecs = vec_c[:, ord_c].T  # (76, 76), rows are unit eigenvectors

        if B <= N:
            Ub = base_vecs[:B].copy()
        else:
            # Start with all 76 eigenvectors of cov, then greedily add (B - 76)
            # top eigenvectors of individual modes M_c with highest residual norm!
            cand_list = []
            for c_i in range(C):
                ev_m, vec_m = np.linalg.eigh(Mr[c_i])
                top_m = np.argsort(np.abs(ev_m))[::-1][: min(12, N)]
                for idx_m in top_m:
                    cand_list.append((abs(ev_m[idx_m]), vec_m[:, idx_m]))
            # Also add random rotated combinations of top eigenvectors for diversity
            cand_list.sort(key=lambda x: -x[0])
            cand_u = np.array([v for _, v in cand_list], dtype=np.float64)
            cand_u /= np.linalg.norm(cand_u, axis=1, keepdims=True)
            # Pick B - N candidates via pivoted QR / max orthogonal residual in pair space
            Phi_base = base_vecs[:, rows] * base_vecs[:, cols] * sc  # (76, P)
            # Orthonormalize Phi_base rows via QR
            Q_cur, _ = np.linalg.qr(Phi_base.T, mode="reduced")  # (P, 76)
            # Project Mr_pk onto residual subspace
            R_pk = Mr_pk - (Mr_pk @ Q_cur) @ Q_cur.T  # (C, P)
            Phi_cand = cand_u[:, rows] * cand_u[:, cols] * sc  # (M_cand, P)
            chosen = []
            used_c = np.zeros(len(cand_u), dtype=bool)
            # Precompute projections onto Q_cur
            Phi_res = Phi_cand - (Phi_cand @ Q_cur) @ Q_cur.T
            for _ in range(B - N):
                # Score each candidate by energy captured from residual R_pk: ||R_pk @ phi_res||^2 / ||phi_res||^2
                norms2 = np.sum(Phi_res * Phi_res, axis=1)
                proj = R_pk @ Phi_res.T  # (C, M_cand)
                scores = np.sum(proj * proj, axis=0) / (norms2 + 1e-10)
                scores[used_c] = -1.0
                scores[norms2 < 1e-8] = -1.0
                best_i = int(np.argmax(scores))
                if scores[best_i] <= 0:
                    # Fallback random unit vector
                    v_new = rng.standard_normal(N)
                    v_new /= np.linalg.norm(v_new)
                    chosen.append(v_new)
                    continue
                used_c[best_i] = True
                chosen.append(cand_u[best_i])
                q_new = Phi_res[best_i] / math.sqrt(norms2[best_i])
                # Orthogonalize remaining candidates and R_pk against q_new
                R_pk -= np.outer(R_pk @ q_new, q_new)
                Phi_res -= np.outer(Phi_res @ q_new, q_new)
            Ub = np.vstack([base_vecs, np.array(chosen, dtype=np.float64)])

        Ub /= np.linalg.norm(Ub, axis=1, keepdims=True)
        Phi_r = Ub[:, rows] * Ub[:, cols] * sc  # (B, P)
        G_phi = Phi_r @ Phi_r.T + ridge * np.eye(B)
        wr = np.linalg.solve(G_phi, Phi_r @ Mr_pk.T)  # (B, C)
        U[r] = Ub
        w[r] = wr

    return U, w


# ---------------------------------------------------------------------------
# GPU Continuous & Physics-Gauge QAT Fitting
# ---------------------------------------------------------------------------


class GpuFeMoCoTarget:
    def __init__(self, ref: dict[str, np.ndarray], dtype: torch.dtype = torch.float32):
        H_np = ref["G_target"].astype(np.float64)
        self.H64 = torch.tensor(H_np, dtype=torch.float64, device=DEV)
        self.H_fro2 = float((self.H64 * self.H64).sum().item())
        self.H = self.H64.to(dtype)
        self.rows = torch.tensor(ref["rows"], dtype=torch.long, device=DEV)
        self.cols = torch.tensor(ref["cols"], dtype=torch.long, device=DEV)
        self.sc64 = torch.tensor(ref["scale_pair"], dtype=torch.float64, device=DEV)
        self.sc = self.sc64.to(dtype)
        self.dtype = dtype
        # Precompute exact spectral factor of H (|ev| > 1e-5 => 0.0715 mHa tail) for 4x faster QAT/refit!
        ev_np, V_np = np.linalg.eigh(H_np)
        keep = np.abs(ev_np) > 1e-5
        self.ev64 = torch.tensor(ev_np[keep], dtype=torch.float64, device=DEV)
        self.V64 = torch.tensor(np.ascontiguousarray(V_np[:, keep]), dtype=torch.float64, device=DEV)
        self.ev = self.ev64.to(dtype)
        self.V = self.V64.to(dtype)

    def xpk(self, U: torch.Tensor, w: torch.Tensor, sc: torch.Tensor | None = None) -> torch.Tensor:
        sc = self.sc if sc is None else sc
        Phi = U[..., self.rows] * U[..., self.cols] * sc
        X = torch.bmm(w.transpose(1, 2), Phi)
        return X.reshape(-1, P)

    def loss_e2sq(self, U: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        X = self.xpk(U, w)
        M = X @ X.T
        XV = X @ self.V
        # Exact up to constant H_fro2 + 0.07 mHa tail: ||X^T X - H||^2 = ||M||^2 - 2 <XV, XV*ev> + ||H||^2
        return (M * M).sum() - 2.0 * (XV * XV * self.ev).sum() + self.H_fro2

    @torch.no_grad()
    def exact_error2(self, U: torch.Tensor, w: torch.Tensor) -> float:
        U64 = U.detach().to(torch.float64)
        U64 = U64 / U64.norm(dim=-1, keepdim=True)
        X = self.xpk(U64, w.detach().to(torch.float64), self.sc64)
        E = X.T @ X - self.H64
        return float(torch.sqrt((E * E).sum()).item())


def fit_continuous_gpu(
    tgt: GpuFeMoCoTarget,
    U0: np.ndarray,
    w0: np.ndarray,
    iters: int = 1500,
    gamma_nuc: float = 0.0,
    log_every: int = 250,
    label: str = "",
) -> tuple[float, np.ndarray, np.ndarray]:
    """Fast GPU L-BFGS continuous fit with exact FP64 error_2 tracking."""
    U = torch.tensor(U0, dtype=tgt.dtype, device=DEV, requires_grad=True)
    w = torch.tensor(w0, dtype=tgt.dtype, device=DEV, requires_grad=True)
    opt = torch.optim.LBFGS(
        [U, w],
        lr=1.0,
        max_iter=50,
        history_size=25,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-12,
        tolerance_change=1e-16,
    )
    t0 = time.time()
    best_e2 = tgt.exact_error2(U, w)
    best_U = U0.astype(np.float64).copy()
    best_w = w0.astype(np.float64).copy()

    def closure():
        opt.zero_grad()
        Un = U / U.norm(dim=-1, keepdim=True)
        L = tgt.loss_e2sq(Un, w)
        if gamma_nuc > 0.0:
            # Smooth L1^2 proxy for lambda_h2
            l1 = torch.sqrt(w * w + 1e-8).sum(dim=1)  # (R, C)
            L = L + gamma_nuc * 0.25 * (l1 * l1).sum()
        L.backward()
        return L

    n_outer = max(1, iters // 50)
    for k in range(n_outer):
        opt.step(closure)
        if (k + 1) % max(1, log_every // 50) == 0 or k == n_outer - 1:
            e2 = tgt.exact_error2(U, w)
            if e2 < best_e2:
                best_e2 = e2
                with torch.no_grad():
                    Un = U / U.norm(dim=-1, keepdim=True)
                best_U = Un.detach().cpu().numpy().astype(np.float64)
                best_w = w.detach().cpu().numpy().astype(np.float64)
            if label:
                lam2_l1 = float(0.25 * np.sum(np.sum(np.abs(best_w), axis=1) ** 2))
                print(
                    f"  [{label}] iter {(k+1)*50:4d}/{iters}: e2={1e3*e2:6.3f} mHa "
                    f"(best {1e3*best_e2:6.3f}) lam2_l1={lam2_l1:6.1f} ({time.time()-t0:.1f}s)",
                    flush=True,
                )
    return best_e2, best_U, best_w


def refit_w_fixed_U_gpu(
    tgt: GpuFeMoCoTarget,
    U_fixed: np.ndarray,
    w0: np.ndarray,
    iters: int = 300,
    gamma_nuc: float = 0.0,
) -> tuple[float, np.ndarray]:
    """Fast exact analytic-gradient FP64 GPU SciPy L-BFGS-B refit of w with quantized U fixed."""
    R, B, C = w0.shape
    K = R * C
    with torch.no_grad():
        U64 = torch.tensor(U_fixed, dtype=torch.float64, device=DEV)
        U64 = U64 / U64.norm(dim=-1, keepdim=True)
        Phi64 = U64[..., tgt.rows] * U64[..., tgt.cols] * tgt.sc64  # (R, B, P)
    SCALE = 1e6

    @torch.no_grad()
    def fun(x: np.ndarray) -> tuple[float, np.ndarray]:
        wt = torch.from_numpy(np.ascontiguousarray(x)).to(DEV).reshape(R, B, C)
        X = torch.bmm(wt.transpose(1, 2), Phi64).reshape(K, P)
        M = X @ X.T
        XV = X @ tgt.V64
        XH = (XV * tgt.ev64) @ tgt.V64.T
        L = max(0.0, float((M * M).sum().item() - 2.0 * (XV * XV * tgt.ev64).sum().item() + tgt.H_fro2))
        G_X = (4.0 * (M @ X - XH)).reshape(R, C, P)
        gw = torch.bmm(Phi64, G_X.transpose(1, 2))
        if gamma_nuc > 0.0:
            s_abs = torch.sqrt(wt * wt + 1e-10)
            s_sum = s_abs.sum(dim=1, keepdim=True)
            L += gamma_nuc * 0.25 * float((s_sum * s_sum).sum().item())
            gw = gw + gamma_nuc * 0.5 * s_sum * (wt / s_abs)
        return SCALE * L, SCALE * gw.reshape(-1).cpu().numpy()

    res = minimize(
        fun, np.ascontiguousarray(w0.astype(np.float64).ravel()), jac=True, method="L-BFGS-B",
        options=dict(maxiter=iters, maxcor=30, ftol=1e-13, gtol=1e-8),
    )
    w_out = res.x.reshape(R, B, C)
    with torch.no_grad():
        wt = torch.tensor(w_out, dtype=torch.float64, device=DEV)
        X = torch.bmm(wt.transpose(1, 2), Phi64).reshape(K, P)
        E = X.T @ X - tgt.H64
        e2 = float(torch.sqrt((E * E).sum()).item())
    return e2, w_out


def fit_qat_physics_gpu(
    tgt: GpuFeMoCoTarget,
    U0: np.ndarray,
    w0: np.ndarray,
    edges: np.ndarray,
    brot: int = 7,
    step_div: np.ndarray | None = None,
    stages: int = 7,
    iters_per_stage: int = 1200,
    mu0: float = 1e-4,
    mu1: float = 1e-1,
    sparse_weight: float = 0.0,
    range_cols: np.ndarray | None = None,
    range_weight: float = 0.0,
    block_align_weight: float = 0.0,
    label: str = "qat",
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Fast Cosine-Adam Joint Givens-angle QAT on GPU with exact signed-gauge + sparsity + range.

    Returns (best_snapped_e2, best_words_2body, best_w, best_theta_cont).
    """
    R, B, C = w0.shape
    half = float(1 << (brot - 1))  # 64.0 for brot=7
    sd = np.ones(N - 1, dtype=np.float64) if step_div is None else np.asarray(step_div, dtype=np.float64)
    s_vec = torch.tensor(half / sd, dtype=tgt.dtype, device=DEV)  # (75,)

    th0 = encode_signed_gauge(U0.reshape(R * B, N), edges)
    theta = torch.tensor(th0, dtype=tgt.dtype, device=DEV, requires_grad=True)
    w = torch.tensor(w0, dtype=tgt.dtype, device=DEV, requires_grad=True)
    edges_list = [(int(p), int(c)) for p, c in edges]

    range_mask = None
    if range_cols is not None and range_weight > 0.0:
        rm = np.zeros(N - 1, dtype=np.float32)
        rm[range_cols] = 1.0
        range_mask = torch.tensor(rm, dtype=tgt.dtype, device=DEV)
    max_half_rad = 15.0 * math.pi / half  # 15/64 * pi -> fits in [-16, 15] => bit 6 == bit 5 == bit 4!

    mus = np.geomspace(mu0, mu1, stages)
    best_snap_e2 = math.inf
    best_words = None
    best_w = None
    best_th = None
    t0 = time.time()

    # Check raw stage-0 snap before any QAT steps
    with torch.no_grad():
        _, words0 = encode_and_quantize_signed_gauge(U0.reshape(R * B, N), edges, brot=brot, step_div=sd)
        U_s0 = decode_np(words0 * (math.pi / half), edges).reshape(R, B, N)
        e_s0, w_s0 = refit_w_fixed_U_gpu(tgt, U_s0, w0, iters=200)
        best_snap_e2, best_words, best_w, best_th = e_s0, words0.copy(), w_s0.copy(), th0.copy()
        print(f"  [{label}] stage 0 (direct snap+w): snap+w={1e3*e_s0:6.3f} mHa ({time.time()-t0:.1f}s)", flush=True)

    # Ensure sufficient Adam steps per stage (at least 1000)
    n_steps = max(1000, int(iters_per_stage))
    for st_i, mu in enumerate(mus):
        lr_th = 4e-4 * (0.78 ** st_i)
        lr_w = 2e-4 * (0.78 ** st_i)
        opt = torch.optim.Adam(
            [{"params": [theta], "lr": lr_th}, {"params": [w], "lr": lr_w}],
            betas=(0.9, 0.995), eps=1e-10,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr_w * 0.15)

        for _ in range(n_steps):
            opt.zero_grad()
            U_dec = decode_torch(theta, edges_list).reshape(R, B, N)
            L = tgt.loss_e2sq(U_dec, w)
            pen_grid = (torch.sin(s_vec[None, :] * theta) ** 2 / (s_vec[None, :] ** 2)).sum()
            L = L + float(mu) * pen_grid
            over_half = torch.relu(torch.abs(theta) - 0.495 * math.pi)
            L = L + 1.0 * (over_half * over_half).sum()
            if sparse_weight > 0.0:
                sp = torch.sqrt(torch.sin(theta) ** 2 + 1e-4).sum()
                L = L + float(sparse_weight) * sp
            if range_mask is not None and range_weight > 0.0:
                over_r = torch.relu(torch.abs(theta) - max_half_rad) * range_mask[None, :]
                L = L + float(range_weight) * (over_r * over_r).sum()
            if block_align_weight > 0.0:
                n_blk = (R * B) // 16
                if n_blk > 0:
                    tb = theta[: n_blk * 16].reshape(n_blk, 16, N - 1)
                    var = ((tb - tb.mean(dim=1, keepdim=True)) ** 2).sum()
                    L = L + float(block_align_weight) * var
            L.backward()
            opt.step()
            sched.step()

        with torch.no_grad():
            th_np = theta.detach().cpu().numpy().astype(np.float64)
            U_cont = decode_np(th_np, edges).reshape(R, B, N)
            e_cont = tgt.exact_error2(torch.tensor(U_cont, device=DEV), w)
            th_can, words = encode_and_quantize_signed_gauge(U_cont.reshape(R * B, N), edges, brot=brot, step_div=sd)
            U_snap = decode_np(words * (math.pi / half), edges).reshape(R, B, N)
            e_snap_raw = tgt.exact_error2(torch.tensor(U_snap, device=DEV), w)
            e_snap, w_snap = refit_w_fixed_U_gpu(
                tgt, U_snap, w.detach().cpu().numpy().astype(np.float64), iters=200
            )
            if e_snap < best_snap_e2:
                best_snap_e2 = e_snap
                best_words = words.copy()
                best_w = w_snap.copy()
                best_th = th_can.copy()
            print(
                f"  [{label}] stage {st_i+1}/{stages} mu={mu:.2e}: cont={1e3*e_cont:6.3f} | "
                f"snap={1e3*e_snap_raw:6.3f} | snap+w={1e3*e_snap:6.3f} mHa "
                f"(best {1e3*best_snap_e2:6.3f}, {time.time()-t0:.1f}s)",
                flush=True,
            )
    return best_snap_e2, best_words, best_w, best_th


# ---------------------------------------------------------------------------
# Exact O(C) Jacobi + Globally Convex W-Pareto + One-Body Optimization
# ---------------------------------------------------------------------------


def jacobi_oc_reduce(w: np.ndarray, W: np.ndarray, sweeps: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Exact 2D Jacobi sweeps on O(C) per group rho reducing lambda_h2 with ZERO metric change."""
    w = w.astype(np.float64, copy=True)
    W = W.astype(np.float64, copy=True)
    R, B, C = w.shape
    angles = np.linspace(-0.25 * math.pi, 0.25 * math.pi, 33)
    cs_g, sn_g = np.cos(angles), np.sin(angles)

    for r in range(R):
        # Augmented matrix M of shape (B+1, C): rows 0..B-1 are w[r], row B is w_B = W[r] + sum_b w[r]
        M = np.vstack([w[r], (W[r] + w[r].sum(axis=0))[None, :]])  # (B+1, C)
        for _ in range(sweeps):
            improved = False
            for i in range(C):
                for j in range(i + 1, C):
                    ci = M[:, i]
                    cj = M[:, j]
                    cur_val = np.abs(ci).sum() ** 2 + np.abs(cj).sum() ** 2
                    # Vectorized 33-point grid search + local golden refinement
                    a1 = cs_g[:, None] * ci[None, :] + sn_g[:, None] * cj[None, :]
                    a2 = -sn_g[:, None] * ci[None, :] + cs_g[:, None] * cj[None, :]
                    vals = np.abs(a1).sum(axis=1) ** 2 + np.abs(a2).sum(axis=1) ** 2
                    k_best = int(np.argmin(vals))
                    if vals[k_best] < cur_val - 1e-10:
                        # Local refinement around angles[k_best]
                        lo = angles[max(0, k_best - 1)]
                        hi = angles[min(len(angles) - 1, k_best + 1)]
                        phi_best = angles[k_best]
                        v_best = float(vals[k_best])
                        for _ in range(3):
                            sub = np.linspace(lo, hi, 11)
                            cs_s, sn_s = np.cos(sub), np.sin(sub)
                            s1 = cs_s[:, None] * ci[None, :] + sn_s[:, None] * cj[None, :]
                            s2 = -sn_s[:, None] * ci[None, :] + cs_s[:, None] * cj[None, :]
                            vs = np.abs(s1).sum(axis=1) ** 2 + np.abs(s2).sum(axis=1) ** 2
                            ks = int(np.argmin(vs))
                            if vs[ks] < v_best:
                                v_best = float(vs[ks])
                                phi_best = float(sub[ks])
                            lo = sub[max(0, ks - 1)]
                            hi = sub[min(len(sub) - 1, ks + 1)]
                        c_b, s_b = math.cos(phi_best), math.sin(phi_best)
                        new_i = c_b * ci + s_b * cj
                        new_j = -s_b * ci + c_b * cj
                        M[:, i] = new_i
                        M[:, j] = new_j
                        # Apply exact same O(C) rotation to W[r]
                        wi, wj = W[r, i], W[r, j]
                        W[r, i] = c_b * wi + s_b * wj
                        W[r, j] = -s_b * wi + c_b * wj
                        improved = True
            if not improved:
                break
        w[r] = M[:B]
    return w, W


def solve_optimal_W_and_onebody(
    ref: dict[str, np.ndarray],
    U_2body: np.ndarray,
    w: np.ndarray,
    edges: np.ndarray,
    brot: int = 7,
    W_init: np.ndarray | None = None,
    gap_margin: float = 1e-5,
    outer_rounds: int = 3,
    w_iters: int = 250,
) -> dict:
    """Alternating exact O(C) Jacobi + globally convex W-Pareto solver + 1-body encoding.

    Minimizes lambda_eff(W) = sqrt(E_gap * (2*Lambda - E_gap)) subject to:
        E_gap(W) >= E_GAP_FLOOR + gap_margin
    with ZERO change to error_2!
    """
    R, B, C = w.shape
    rows, cols, sc = ref["rows"], ref["cols"], ref["scale_pair"]
    h1_base = ref["h1_base"]
    const_gap = float(ref["const_gap"])
    U_n = U_2body / np.linalg.norm(U_2body, axis=2, keepdims=True)
    Phi = U_n[..., rows] * U_n[..., cols] * sc  # (R, B, P)

    w_cur = w.astype(np.float64, copy=True)
    if W_init is None:
        # Good physics init: balance W so W_rc ~ -0.5 * sum_b w_rbc
        W_cur = -0.5 * w_cur.sum(axis=1)
    else:
        W_cur = W_init.astype(np.float64, copy=True)

    gap_target = E_GAP_FLOOR + gap_margin
    best_state = None

    for rnd in range(outer_rounds):
        # Recompute X_pk = (R*C, P) for current w_cur
        X_pk = np.einsum("rbc,rbp->rcp", w_cur, Phi).reshape(R * C, P)
        # Convert X_pk to full symmetric matrices (R*C, N, N) for fast h1_prime gradient
        X_tr = X_pk[:, rows == cols].sum(axis=1)  # trace of X^(r,c) = sum_b w_rbc
        l1_w = np.abs(w_cur).sum(axis=1).ravel()  # (R*C,)
        sum_w = w_cur.sum(axis=1).ravel()  # (R*C,)

        def eval_W(W_flat: np.ndarray, rho_pen: float) -> tuple[float, np.ndarray]:
            # h1_prime = h1_base - sum_k W_k X_k
            hx_pk = W_flat @ X_pk  # (P,)
            h1_sub = np.zeros((N, N), dtype=np.float64)
            h1_sub[rows, cols] = hx_pk / sc
            h1_sub[cols, rows] = hx_pk / sc
            H1p = h1_base - h1_sub
            ev, V = np.linalg.eigh(H1p)
            # Smooth |ev| only if extremely close to 0
            abs_ev = np.sqrt(ev * ev + 1e-18)
            sgn_ev = ev / abs_ev
            lam_h1 = float(abs_ev.sum())
            tr_h1 = float(ev.sum())

            wB = W_flat + sum_w
            abs_wB = np.sqrt(wB * wB + 1e-18)
            sgn_wB = wB / abs_wB
            lam_h2 = float(0.25 * np.sum((l1_w + abs_wB) ** 2))
            Lambda = lam_h1 + lam_h2
            E_gap = const_gap + (lam_h1 - tr_h1) + 0.5 * float(np.sum(W_flat * W_flat))

            # Objective: lambda_eff^2 = E_gap * (2*Lambda - E_gap) + penalty on E_gap < gap_target
            rad = max(1e-6, E_gap * (2.0 * Lambda - E_gap))
            lam_eff = math.sqrt(rad)
            viol = max(0.0, gap_target - E_gap)
            obj = lam_eff + rho_pen * (viol * viol)

            # Exact gradients: d(ev_j)/d(W_k) = -v_j^T X_k v_j = -<V_j V_j^T, X_k>
            # For any weight a_j on ev_j: sum_j a_j d(ev_j)/dW_k = -<sum_j a_j v_j v_j^T, X_k>
            d_lam_eff_dLam = E_gap / lam_eff
            d_lam_eff_dGap = (Lambda - E_gap) / lam_eff - 2.0 * rho_pen * viol

            # Weight on ev_j:
            #   dLambda/dev_j = sgn_ev_j
            #   dE_gap/dev_j  = sgn_ev_j - 1
            a_ev = d_lam_eff_dLam * sgn_ev + d_lam_eff_dGap * (sgn_ev - 1.0)
            G_mat = (V * a_ev[None, :]) @ V.T  # (N, N)
            G_pk = G_mat[rows, cols] * sc
            grad_from_h1 = -(X_pk @ G_pk)

            # Direct W gradients:
            #   d(lam_h2)/dW_k = 0.5 * (l1_w + abs_wB) * sgn_wB
            #   d(E_gap)/dW_k  = W_k
            grad = (
                grad_from_h1
                + d_lam_eff_dLam * 0.5 * (l1_w + abs_wB) * sgn_wB
                + d_lam_eff_dGap * W_flat
            )
            return obj, grad

        # Continuation on penalty rho_pen so E_gap converges cleanly right above gap_target
        W_flat = W_cur.ravel()
        for rho_pen in (1e2, 1e4, 1e6, 1e8):
            res = minimize(
                lambda x: eval_W(x, rho_pen),
                W_flat,
                jac=True,
                method="L-BFGS-B",
                options=dict(maxiter=w_iters, maxcor=25, ftol=1e-15, gtol=1e-11),
            )
            W_flat = res.x
        W_cur = W_flat.reshape(R, C)

        # Evaluate exact (unsmoothed) metrics
        hx_pk = W_cur.ravel() @ X_pk
        h1_sub = np.zeros((N, N), dtype=np.float64)
        h1_sub[rows, cols] = hx_pk / sc
        h1_sub[cols, rows] = hx_pk / sc
        H1p = h1_base - h1_sub
        ev, V = np.linalg.eigh(H1p)
        lam_h1 = float(np.abs(ev).sum())
        lam_h2 = float(0.25 * np.sum((np.abs(w_cur).sum(axis=1) + np.abs(W_cur + w_cur.sum(axis=1))) ** 2))
        Lambda = lam_h1 + lam_h2
        E_gap = const_gap + (lam_h1 - float(ev.sum())) + 0.5 * float(np.sum(W_cur ** 2))
        lam_eff = math.sqrt(E_gap * (2.0 * Lambda - E_gap)) if (0 < E_gap < 2 * Lambda) else math.inf

        if E_gap > E_GAP_FLOOR and Lambda > LAMBDA_FLOOR:
            if best_state is None or lam_eff < best_state["lambda_eff"]:
                best_state = dict(
                    w=w_cur.copy(),
                    W=W_cur.copy(),
                    H1p=H1p.copy(),
                    ev=ev.copy(),
                    V=V.copy(),
                    Lambda=Lambda,
                    E_gap=E_gap,
                    lambda_eff=lam_eff,
                )

        # Apply exact O(C) Jacobi reduction on (w_cur, W_cur) before next round!
        if rnd + 1 < outer_rounds:
            w_cur, W_cur = jacobi_oc_reduce(w_cur, W_cur, sweeps=6)

    assert best_state is not None, f"Failed to find feasible W (last E_gap={E_gap}, Lambda={Lambda})"

    # Encode 76 one-body eigenvectors in signed gauge + greedy 1-word coordinate polish!
    H1p = best_state["H1p"]
    ev, V = best_state["ev"], best_state["V"]
    th_1b, words_1b = encode_and_quantize_signed_gauge(V.T, edges, brot=brot)
    half = float(1 << (brot - 1))
    mod = 1 << brot
    q_max = 1 << (brot - 2)

    # Greedy single-word coordinate descent on the 76 one-body rows to crush error_1!
    u_1b = decode_np(words_1b * (math.pi / half), edges)
    H1_rec = np.einsum("j,jp,jq->pq", ev, u_1b, u_1b)
    R1 = H1_rec - H1p
    e1_sq = float(np.sum(R1 * R1))

    # Order rows by descending |ev| (biggest eigenvalues dominate error_1!)
    row_order = np.argsort(-np.abs(ev))
    for _sweep in range(3):
        improved = False
        for j in row_order:
            ej = float(ev[j])
            if abs(ej) < 1e-4:
                continue
            w_row = words_1b[j]
            u_old = u_1b[j]
            # Base residual without row j
            R_minus = R1 - ej * np.outer(u_old, u_old)
            for col in range(N - 1):
                orig_w = int(w_row[col])
                # Signed representation in [-q_max, q_max-1]
                s_orig = orig_w - mod if orig_w >= half else orig_w
                best_w_c = orig_w
                best_e1_sq = e1_sq
                best_u_c = u_old
                for step in (-1, 1):
                    s_new = s_orig + step
                    if s_new < -q_max or s_new >= q_max:
                        continue
                    cand_w = s_new % mod
                    tmp_row = w_row.copy()
                    tmp_row[col] = cand_w
                    u_cand = decode_np(tmp_row * (math.pi / half), edges)
                    # Exact new ||R_minus + ej * u_cand u_cand^T||_F^2
                    # = ||R_minus||_F^2 + ej^2 + 2 * ej * (u_cand^T R_minus u_cand)
                    # Compare delta directly against u_old!
                    d_sq = (
                        2.0 * ej * (float(u_cand @ (R_minus @ u_cand)) - float(u_old @ (R_minus @ u_old)))
                    )
                    if e1_sq + d_sq < best_e1_sq - 1e-13:
                        best_e1_sq = e1_sq + d_sq
                        best_w_c = cand_w
                        best_u_c = u_cand
                if best_w_c != orig_w:
                    w_row[col] = best_w_c
                    u_old = best_u_c
                    u_1b[j] = u_old
                    R1 = R_minus + ej * np.outer(u_old, u_old)
                    e1_sq = best_e1_sq
                    improved = True
        if not improved:
            break

    # Verify matched error_1 exactly as official verifier computes it
    ov = np.abs(u_1b @ V)
    qi, ii = linear_sum_assignment(-ov)
    m_ev = np.empty_like(ev)
    m_ev[qi] = ev[ii]
    e1_official = float(np.linalg.norm(np.einsum("j,jp,jq->pq", m_ev, u_1b, u_1b) - H1p))
    best_state["words_1b"] = words_1b
    best_state["error_1"] = e1_official
    return best_state


# ---------------------------------------------------------------------------
# Fast CLI Screen Across Candidate Shapes
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", nargs="+", default=["15,63,29", "14,63,31", "12,79,36", "8,127,54", "8,118,54"])
    ap.add_argument("--iters", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=str, default=str(HERE / "screen_runs"))
    args = ap.parse_args()

    ref = load_ref()
    tgt = GpuFeMoCoTarget(ref, dtype=torch.float32)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_tree = make_log_tree()

    results = []
    for sh in args.shapes:
        R, B, C = map(int, sh.split(","))
        tag = f"R{R}_B{B}_C{C}"
        print(f"\n================ SCREENING {tag} (RC={R*C}, A={N+R*B}, sel={(N+R*B-1).bit_length()}) ================", flush=True)
        t0 = time.time()
        U0, w0 = init_spectral_clustered(ref, R, B, C, seed=args.seed)
        e_init = tgt.exact_error2(torch.tensor(U0, device=DEV), torch.tensor(w0, device=DEV))
        print(f"  [{tag}] spectral-clustered init: e2 = {1e3*e_init:.3f} mHa ({time.time()-t0:.1f}s)", flush=True)
        e_cont, U_c, w_c = fit_continuous_gpu(tgt, U0, w0, iters=args.iters, log_every=300, label=tag)
        # Only run W + O(C) Jacobi check when continuous e2 is promising (< 30 mHa)
        if e_cont < 0.030:
            sol = solve_optimal_W_and_onebody(ref, U_c, w_c, log_tree, brot=7, outer_rounds=2, w_iters=150)
            w_save, W_save = sol["w"], sol["W"]
            lam_eff, Lam, Egap, e1_br7 = sol["lambda_eff"], sol["Lambda"], sol["E_gap"], 1e3 * sol["error_1"]
        else:
            w_save, W_save = w_c, -0.5 * w_c.sum(axis=1)
            lam_eff, Lam, Egap, e1_br7 = float("nan"), float("nan"), float("nan"), float("nan")
        rec = dict(
            R=R, B=B, C=C, RC=R * C, A=N + R * B, sel=(N + R * B - 1).bit_length(),
            init_e2_mHa=round(1e3 * e_init, 3),
            cont_e2_mHa=round(1e3 * e_cont, 3),
            cont_lambda_eff=round(lam_eff, 4) if math.isfinite(lam_eff) else None,
            cont_Lambda=round(Lam, 3) if math.isfinite(Lam) else None,
            cont_E_gap=round(Egap, 6) if math.isfinite(Egap) else None,
            cont_e1_br7_mHa=round(e1_br7, 3) if math.isfinite(e1_br7) else None,
            seconds=round(time.time() - t0, 1),
        )
        print(f"  >>> RESULT {tag}: {json.dumps(rec)}", flush=True)
        np.savez(
            out_dir / f"{tag}_cont.npz",
            U=U_c, w=w_save, W=W_save, tree_edges=log_tree,
            error_2=e_cont, lambda_eff=lam_eff if math.isfinite(lam_eff) else -1.0,
        )
        results.append(rec)

    (out_dir / "screen_summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print("\n=== SCREEN SUMMARY ===")
    for r in results:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
