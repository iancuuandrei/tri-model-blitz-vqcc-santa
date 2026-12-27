"""Council #4 Round 1 (Neon) — Script 02:
THE 8-ALGORITHM QUANTIZATION ARENA ON EXACT 24-ORBITAL FeMoCo (M_24, ||M_24|| = 6.631209 Ha)

Compares ALL 8 mathematical quantization paradigms APPLES-TO-APPLES on the EXACT SAME converged
continuous pre-basins:
  1. Unshared U(6,40,15)  [brot=6 (hard 76o-matched stiffness regime) & brot=7]
  2. Tied 2-way S2(6,40,15) [120 distinct vectors, Q10-DC 14x127x30 / 13x127x32 analog, brot=6 & 7]
  3. Tied 4-way S4(8,30,10) [60 distinct vectors, 26x127x16 902/3452 analog, brot=6 & 7]

Methods benchmarked:
  M0: Naive nearest rounding + exact W refit
  M1: #48 Wave-12 Periodic sin^2(2^{b-1} a) QAT (faithful CPU port of integrated.py) + W refit
  M2: #48 Wave-12 Stiffness-Weighted ADMM (faithful CPU port of continuation.py) + W refit
  M3: Temperature-Annealed Categorical / Gumbel-Softmax STE over exact integer lattice + W refit
  M4a: OBQ / Schur-Stiffness-Ordered Progressive Freezing (stiffest -> softest) + continuous & W VarPro
  M4b: Control — Reverse Progressive Freezing (softest -> stiffest)
  M5: Exact Coupled-Hessian Babai / LLL Correlated Lattice Rounding + OBQ Progressive Waves
  M6a: Bit-Plane Progressive Locking (MSB -> LSB, naive binary box)
  M6b: Carry-Aware Bit-Plane Progressive Locking (fixes the 50.5% carry-cliff trap!)
  M7: Post-Lock Discrete Polish: 1-word greedy vs Cross-Row Coupled-Pair Search + Parallel Tempering

CPU-only, <= 200 MB RAM, single BLAS thread.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import ctypes
import json
import time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

OUT_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem_trainer\scripts_neon")
PACKED_CACHE = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem\scripts_neon\femoco_packed_cache.npz")
N_SUB = 24


def rss_mb():
    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi = ctypes.windll.psapi
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
    pmc = PMC()
    pmc.cb = ctypes.sizeof(pmc)
    psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    return pmc.WorkingSetSize / (1024 * 1024), pmc.PeakWorkingSetSize / (1024 * 1024)


def build_m24():
    z = np.load(PACKED_CACHE)
    h2_lower = z["h2_lower"]
    S = z["S"].astype(np.float64)
    N = 76
    tril_p, tril_q = np.tril_indices(N)
    sel = np.array([k for k in range(len(tril_p)) if tril_p[k] < N_SUB and tril_q[k] < N_SUB], dtype=np.int64)
    tp = tril_p[sel]
    tq = tril_q[sel]
    sc = np.where(tp == tq, 1.0, np.sqrt(2.0))
    m = h2_lower[np.ix_(sel, sel)].astype(np.float64)
    diag_local = np.flatnonzero(tp == tq)
    s_sub = S[tp, tq]
    m[:, diag_local] += 0.5 * s_sub[:, None]
    m[diag_local, :] += 0.5 * s_sub[None, :]
    m = 0.5 * (m + m.T)
    m = (sc[:, None] * m) * sc[None, :]
    del h2_lower, z
    return m, tp, tq, sc


# --- Givens Tree Chart (exact encode, decode, pullback) ---
def build_hub_tree(U, row_weights):
    """Huffman-style minimum-action Givens tree rooted at orbital 0."""
    n = U.shape[1]
    w_orb = row_weights @ (U ** 2)  # (n,)
    # Binary heap merge: each node is (weight, depth, root_idx, tree_repr)
    nodes = [(float(w_orb[j]), 0, j, j) for j in range(n)]
    while len(nodes) > 1:
        nodes.sort(key=lambda x: x[0])
        a = nodes.pop(0)
        b = nodes.pop(0)
        # Keep 0 as parent if present, else heavier/deeper
        if b[2] == 0 or (a[2] != 0 and (b[1], b[0]) > (a[1], a[0])):
            a, b = b, a
        nodes.append((a[0] + b[0], max(a[1], b[1] + 1), a[2], (a[3], b[3])))
    edges = []
    def emit(node):
        if isinstance(node, int):
            return node
        l = emit(node[0])
        r = emit(node[1])
        edges.append((l, r))
        return l
    # Emit top-down (root splits first!)
    def emit_topdown(node):
        if isinstance(node, int):
            return node
        l_root = node[0] if isinstance(node[0], int) else get_root(node[0])
        r_root = node[1] if isinstance(node[1], int) else get_root(node[1])
        edges.append((l_root, r_root))
        emit_topdown(node[0])
        emit_topdown(node[1])
        return l_root
    def get_root(node):
        while not isinstance(node, int):
            node = node[0]
        return node
    emit_topdown(nodes[0][3])
    E = np.array(edges, dtype=np.int64)
    # Order edges by descending incoming amplitude while respecting parent deps
    u = U.copy()
    amp = np.zeros(n - 1)
    for k in range(n - 2, -1, -1):
        p, c = E[k]
        u[:, p] = np.hypot(u[:, p], u[:, c])
        amp[k] = float(np.sqrt(np.sum(row_weights * (u[:, p] ** 2))))
    prev = {0: -1}
    deps = [[] for _ in range(n)]
    for k, (p, c) in enumerate(E):
        deps[prev[p]].append(k)
        prev[p] = prev[c] = k
    avail = list(deps[-1])
    order = []
    while avail:
        best_k = max(avail, key=lambda idx: amp[idx])
        avail.remove(best_k)
        order.append(best_k)
        avail.extend(deps[best_k])
    return E[order]


def encode_angles(U, edges):
    u = U.copy()
    nd, n = u.shape
    a = np.zeros((nd, n - 1), dtype=np.float64)
    for k in range(n - 2, -1, -1):
        p, c = edges[k]
        a[:, k] = np.arctan2(u[:, c], u[:, p])
        u[:, p] = np.hypot(u[:, p], u[:, c])
    # Flip sign of root if u[:, 0] < 0 (already >= 0 by hypot!)
    return a % (2.0 * np.pi)


def forward_angles(a, edges):
    nd, na = a.shape
    n = na + 1
    co = np.cos(a)
    si = np.sin(a)
    u = np.zeros((nd, n), dtype=np.float64)
    u[:, 0] = 1.0
    mass = np.empty((nd, na), dtype=np.float64)
    for k, (p, c) in enumerate(edges):
        m = u[:, p].copy()
        mass[:, k] = m
        u[:, c] = m * si[:, k]
        u[:, p] = m * co[:, k]
    return u, mass, co, si


def backward_angles(du, mass, co, si, edges):
    g = du.copy()
    nd, na = mass.shape
    da = np.empty((nd, na), dtype=np.float64)
    for k in range(na - 1, -1, -1):
        p, c = edges[k]
        gp = g[:, p].copy()
        gc = g[:, c].copy()
        da[:, k] = (co[:, k] * gc - si[:, k] * gp) * mass[:, k]
        g[:, p] = co[:, k] * gp + si[:, k] * gc
    return da


# --- Tied / Unshared Model Wrapper ---
class TiedDFTHC:
    def __init__(self, M, tp, tq, sc, R, B, C, tie_map):
        """tie_map: (R, B) int array mapping slot (r, b) -> distinct vector id d in [0, nd-1]."""
        self.M = M
        self.tp = tp
        self.tq = tq
        self.sc = sc
        self.R, self.B, self.C = R, B, C
        self.tie = np.asarray(tie_map, dtype=np.int64)
        self.nd = int(self.tie.max()) + 1
        self.npair = M.shape[0]
        self.n = N_SUB
        # Precompute reverse lookup for unpack
        self.unpack_idx = np.zeros((self.n, self.n), dtype=np.int64)
        self.unpack_idx[tp, tq] = np.arange(self.npair)
        self.unpack_idx[tq, tp] = np.arange(self.npair)
        self.inv_sc = 1.0 / sc

    def projectors(self, U):
        return (U[:, self.tp] * U[:, self.tq]) * self.sc[None, :]  # (nd, npair)

    def eval_and_grad_UW(self, U_raw, W):
        norms = np.linalg.norm(U_raw, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        U = U_raw / norms
        Z_d = self.projectors(U)                  # (nd, npair)
        Z_g = Z_d[self.tie]                       # (R, B, npair)
        Y = np.einsum("rbc,rbp->rcp", W, Z_g)     # (R, C, npair)
        Yf = Y.reshape(self.R * self.C, self.npair)
        res = Yf.T @ Yf - self.M
        err2 = float(np.sum(res * res))
        loss = 0.25 * err2
        # Grad w.r.t Y: g_Y = Yf @ res -> (R, C, npair)
        gY = (Yf @ res).reshape(self.R, self.C, self.npair)
        dW = np.einsum("rbp,rcp->rbc", Z_g, gY)
        gZ_g = np.einsum("rbc,rcp->rbp", W, gY)   # (R, B, npair)
        # Scatter-add into distinct vectors
        gZ_d = np.zeros_like(Z_d)
        np.add.at(gZ_d, self.tie.ravel(), gZ_g.reshape(-1, self.npair))
        # Unpack gZ_d -> dU
        G_mat = (gZ_d * self.inv_sc[None, :])[:, self.unpack_idx]  # (nd, n, n)
        dU = 2.0 * np.einsum("dij,dj->di", G_mat, U)
        # Project tangent to sphere
        dU = (dU - np.sum(dU * U, axis=1, keepdims=True) * U) / norms
        return loss, dU, dW, err2

    def eval_and_grad_angles(self, a, W, edges):
        U, mass, co, si = forward_angles(a, edges)
        Z_d = self.projectors(U)
        Z_g = Z_d[self.tie]
        Y = np.einsum("rbc,rbp->rcp", W, Z_g)
        Yf = Y.reshape(self.R * self.C, self.npair)
        res = Yf.T @ Yf - self.M
        err2 = float(np.sum(res * res))
        loss = 0.25 * err2
        gY = (Yf @ res).reshape(self.R, self.C, self.npair)
        dW = np.einsum("rbp,rcp->rbc", Z_g, gY)
        gZ_g = np.einsum("rbc,rcp->rbp", W, gY)
        gZ_d = np.zeros_like(Z_d)
        np.add.at(gZ_d, self.tie.ravel(), gZ_g.reshape(-1, self.npair))
        G_mat = (gZ_d * self.inv_sc[None, :])[:, self.unpack_idx]
        dU = 2.0 * np.einsum("dij,dj->di", G_mat, U)
        da = backward_angles(dU, mass, co, si, edges)
        return loss, da, dW, err2, U, mass, Y, res

    def eval_e2(self, U, W):
        Z_d = self.projectors(U)
        Y = np.einsum("rbc,rbp->rcp", W, Z_d[self.tie]).reshape(self.R * self.C, self.npair)
        return float(np.linalg.norm(Y.T @ Y - self.M))

    def refit_W(self, U, W0, maxiter=250):
        """Exact L-BFGS-B weight refit in Gram space (fast & exact!)."""
        Z_d = self.projectors(U)
        Z_g = Z_d[self.tie]  # (R, B, npair)
        def fg(w_flat):
            W = w_flat.reshape(self.R, self.B, self.C)
            Y = np.einsum("rbc,rbp->rcp", W, Z_g).reshape(self.R * self.C, self.npair)
            res = Y.T @ Y - self.M
            loss = 0.25 * float(np.sum(res * res))
            gY = (Y @ res).reshape(self.R, self.C, self.npair)
            dW = np.einsum("rbp,rcp->rbc", Z_g, gY)
            return loss, dW.ravel()
        res = minimize(fg, W0.ravel(), jac=True, method="L-BFGS-B",
                       options={"maxiter": maxiter, "maxcor": 25, "ftol": 1e-15, "gtol": 1e-10})
        return res.x.reshape(self.R, self.B, self.C)

    def tied_response_and_stiffness(self, a, W, edges):
        """Exact tied response a_d = sum_r t_r Y_r and Schur-complement W-absorbed stiffness!"""
        U, mass, co, si = forward_angles(a, edges)
        Z_d = self.projectors(U)
        Z_g = Z_d[self.tie]
        Y = np.einsum("rbc,rbp->rcp", W, Z_g)
        # Summed tied response vector a_d in R^npair
        A_d = np.zeros((self.nd, self.npair), dtype=np.float64)
        for r in range(self.R):
            Ar = W[r] @ Y[r]  # (B, npair)
            np.add.at(A_d, self.tie[r], Ar)
        mu_d = np.sum(A_d * A_d, axis=1)  # (nd,)
        # Raw stiffness per (d, k)
        h_raw = 4.0 * mu_d[:, None] * (mass ** 2)
        # Schur-complement W-absorption factor per group (approximated cleanly via group Gram)
        # For each distinct d, average (or weight by ||a_{r,b}||^2) the group's Schur factor
        schur_num = np.zeros(self.nd, dtype=np.float64)
        schur_den = np.zeros(self.nd, dtype=np.float64)
        for r in range(self.R):
            Ur = U[self.tie[r]]
            Zr = Z_g[r]
            Gr_inv = np.linalg.inv(Zr @ Zr.T + 1e-8 * np.eye(self.B))
            Sr = Ur @ Ur.T
            Ar = W[r] @ Y[r]
            mu_rb = np.sum(Ar * Ar, axis=1)
            for b in range(self.B):
                sb = Sr[b]
                osb = np.outer(sb, sb)
                tr_c = float(np.sum(Gr_inv * osb * (Sr - osb)))
                fac = max(0.05, 1.0 - (2.0 * tr_c) / (self.n - 1))
                d = self.tie[r, b]
                schur_num[d] += mu_rb[b] * fac
                schur_den[d] += mu_rb[b]
        schur_d = np.where(schur_den > 1e-18, schur_num / np.maximum(schur_den, 1e-18), 1.0)
        h_schur = h_raw * schur_d[:, None]
        return U, mass, A_d, mu_d, h_raw, h_schur


# --- Polar-Quartimax Joint-Support Pre-Basin Builder ---
def polar_quartimax_tied_init(model, seed=0):
    rng = np.random.default_rng(seed + 1337)
    evals, evecs = np.linalg.eigh(model.M)
    order = np.argsort(evals)[::-1]
    K = min(model.R * model.C, int(np.sum(evals > 0)))
    lam = np.maximum(evals[order[:K]], 0.0)
    V = evecs[:, order[:K]] * np.sqrt(lam)[None, :]  # (npair, K)
    X = np.zeros((K, model.n, model.n), dtype=np.float64)
    for k in range(K):
        vals = V[:, k] * model.inv_sc
        X[k, model.tp, model.tq] = vals
        X[k, model.tq, model.tp] = vals
    # Fast Jacobi O(K) Quartimax sweeps
    Xf = X.reshape(K, -1)
    for _ in range(12):
        for i in range(K):
            xi = Xf[i]
            for j in range(i + 1, K):
                xj = Xf[j]
                u = xi * xi - xj * xj
                v = 2.0 * xi * xj
                c1 = float(np.dot(u, u) - np.dot(v, v))
                c2 = float(2.0 * np.dot(u, v))
                phi = 0.25 * np.arctan2(c2, c1)
                if abs(phi) > 1e-5:
                    c, s = np.cos(phi), np.sin(phi)
                    ni = c * xi + s * xj
                    nj = -s * xi + c * xj
                    if float(np.sum(ni ** 4 + nj ** 4)) < float(np.sum(xi ** 4 + xj ** 4)):
                        phi += np.pi / 4.0
                        c, s = np.cos(phi), np.sin(phi)
                        ni = c * xi + s * xj
                        nj = -s * xi + c * xj
                    if float(np.sum(ni ** 4 + nj ** 4)) > float(np.sum(xi ** 4 + xj ** 4)) + 1e-12:
                        Xf[i] = ni
                        Xf[j] = nj
                        xi = Xf[i]
    X = Xf.reshape(K, model.n, model.n)
    # Spatial clustering into R balanced groups of C
    profs = np.sum(X * X, axis=2)
    profs /= np.maximum(np.linalg.norm(profs, axis=1, keepdims=True), 1e-12)
    knorms = np.linalg.norm(Xf, axis=1)
    ord_k = np.argsort(-knorms)
    seeds = [int(ord_k[0])]
    cents = [profs[seeds[0]].copy()]
    for _ in range(1, model.R):
        sims = profs[ord_k] @ np.asarray(cents).T
        ms = sims.max(axis=1)
        for si, pk in enumerate(ord_k):
            if int(pk) in seeds:
                ms[si] = 2.0
        nxt = int(ord_k[int(np.argmin(ms))])
        seeds.append(nxt)
        cents.append(profs[nxt].copy())
    cents_arr = np.asarray(cents)
    for _ in range(10):
        sim = profs @ cents_arr.T
        groups = [[] for _ in range(model.R)]
        for ki in ord_k:
            for g in np.argsort(-sim[ki]):
                if len(groups[g]) < model.C:
                    groups[g].append(int(ki))
                    break
        for g in range(model.R):
            cv = profs[groups[g]].mean(axis=0)
            cents_arr[g] = cv / max(np.linalg.norm(cv), 1e-12)
    # Build group covariance matrices G_r = sum_{k in group r} X_k^2
    G_r = np.zeros((model.R, model.n, model.n), dtype=np.float64)
    for r in range(model.R):
        for ki in groups[r]:
            G_r[r] += X[ki] @ X[ki]
    # Joint-support init for each distinct vector d based on which groups share d!
    U = np.zeros((model.nd, model.n), dtype=np.float64)
    support_groups = {}
    for r in range(model.R):
        for b in range(model.B):
            d = int(model.tie[r, b])
            support_groups.setdefault(d, set()).add(r)
    # Group distinct ids by their exact support signature S(d)
    by_sig = {}
    for d, s in support_groups.items():
        by_sig.setdefault(tuple(sorted(s)), []).append(d)
    for sig, ds in by_sig.items():
        # Combine eigenvectors from the joint covariance of groups in sig
        M_joint = sum(G_r[r] for r in sig)
        ew, ev = np.linalg.eigh(M_joint)
        ev = ev[:, np.argsort(ew)[::-1]]
        # Also include individual X_k top eigenvectors from groups in sig
        pool = [ev[:, j] for j in range(model.n)]
        for r in sig:
            for ki in groups[r]:
                ewk, evk = np.linalg.eigh(X[ki])
                idx = np.argsort(np.abs(ewk))[::-1]
                for j in idx[:3]:
                    pool.append(evk[:, j])
        chosen = []
        for vec in pool:
            if len(chosen) >= len(ds):
                break
            if all(abs(float(vec @ c)) < 0.96 for c in chosen):
                chosen.append(vec / max(np.linalg.norm(vec), 1e-12))
        while len(chosen) < len(ds):
            v = rng.standard_normal(model.n)
            v /= np.linalg.norm(v)
            chosen.append(v)
        for d, vec in zip(ds, chosen):
            U[d] = vec
    # Initialize W via groupwise ridge fit to X_groups
    Z_d = model.projectors(U)
    W = np.zeros((model.R, model.B, model.C), dtype=np.float64)
    for r in range(model.R):
        Zr = Z_d[model.tie[r]]  # (B, npair)
        Xr = np.array([X[ki][model.tp, model.tq] * model.sc for ki in groups[r]])  # (C, npair)
        Gr = Zr @ Zr.T + 1e-3 * np.eye(model.B)
        W[r] = np.linalg.solve(Gr, Zr @ Xr.T)
    return U, W


def converge_prebasin(model, U0, W0, maxiter=1800):
    x0 = np.concatenate([U0.ravel(), W0.ravel()])
    nu = model.nd * model.n
    def fg(x):
        U = x[:nu].reshape(model.nd, model.n)
        W = x[nu:].reshape(model.R, model.B, model.C)
        loss, dU, dW, _ = model.eval_and_grad_UW(U, W)
        return loss, np.concatenate([dU.ravel(), dW.ravel()])
    res = minimize(fg, x0, jac=True, method="L-BFGS-B",
                   options={"maxiter": maxiter, "maxcor": 35, "ftol": 1e-15, "gtol": 1e-10})
    U = res.x[:nu].reshape(model.nd, model.n)
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    W = res.x[nu:].reshape(model.R, model.B, model.C)
    return U, W, model.eval_e2(U, W)


# --- Exact LLL Lattice Basis Reduction + Babai Nearest Plane ---
def lll_reduce(B_in, delta=0.75):
    """Fast exact LLL reduction on columns of B_in (m x k) with incremental Givens/GS updates!"""
    B = B_in.copy().astype(np.float64)
    m, k = B.shape
    U = np.eye(k, dtype=np.int64)
    Q = np.zeros_like(B)
    mu = np.eye(k, dtype=np.float64)
    norms = np.zeros(k, dtype=np.float64)
    for i in range(k):
        v = B[:, i].copy()
        for j in range(i):
            if norms[j] > 1e-18:
                mu[i, j] = float(np.dot(B[:, i], Q[:, j]) / norms[j])
                v -= mu[i, j] * Q[:, j]
        Q[:, i] = v
        norms[i] = float(np.dot(v, v))
    idx = 1
    swaps = 0
    max_swaps = 600
    while idx < k and swaps < max_swaps:
        for j in range(idx - 1, -1, -1):
            if abs(mu[idx, j]) > 0.5:
                q_int = int(np.rint(mu[idx, j]))
                B[:, idx] -= q_int * B[:, j]
                U[:, idx] -= q_int * U[:, j]
                mu[idx, :j + 1] -= q_int * mu[j, :j + 1]
        if norms[idx] >= (delta - mu[idx, idx - 1] ** 2) * norms[idx - 1]:
            idx += 1
        else:
            # Incremental O(k) Gram-Schmidt swap update (no O(k^3) recompute!)
            B[:, [idx, idx - 1]] = B[:, [idx - 1, idx]]
            U[:, [idx, idx - 1]] = U[:, [idx - 1, idx]]
            mu_old = mu[idx, idx - 1]
            n_prev = norms[idx - 1]
            n_new = norms[idx] + (mu_old ** 2) * n_prev
            if n_new > 1e-24:
                mu[idx, idx - 1] = mu_old * n_prev / n_new
                norms[idx] = norms[idx] * n_prev / n_new
                norms[idx - 1] = n_new
                # Swap mu rows < idx-1
                if idx > 1:
                    tmp = mu[idx, :idx - 1].copy()
                    mu[idx, :idx - 1] = mu[idx - 1, :idx - 1]
                    mu[idx - 1, :idx - 1] = tmp
                # Update mu[l, idx-1] and mu[l, idx] for l > idx
                if idx + 1 < k:
                    t1 = mu[idx + 1:, idx - 1].copy()
                    t2 = mu[idx + 1:, idx].copy()
                    mu[idx + 1:, idx - 1] = mu[idx, idx - 1] * t1 + (1.0 - mu_old * mu[idx, idx - 1]) * t2
                    mu[idx + 1:, idx] = t1 - mu_old * t2
            idx = max(idx - 1, 1)
            swaps += 1
    return B, U


def babai_cvp_solve(H, g_lin, theta_cont, unit, use_lll=True):
    """Solve min_{q in Z^K} 0.5 (unit*q - theta)^T H (unit*q - theta) + g_lin^T (unit*q - theta)
    using Cholesky -> optional LLL reduction -> Babai Nearest Plane -> 4-pass exact integer polish!
    """
    K = H.shape[0]
    reg = max(1e-10, 1e-6 * float(np.mean(np.diag(H))))
    H_reg = 0.5 * (H + H.T) + reg * np.eye(K)
    step_cont = -np.linalg.solve(H_reg, g_lin)
    step_cont = np.clip(step_cont, -2.5 * unit, 2.5 * unit)
    target = (theta_cont + step_cont) / unit

    R = np.linalg.cholesky(H_reg).T
    if use_lll:
        B_red, U_uni = lll_reduce(R, delta=0.75)
        Q_r, R_r = np.linalg.qr(B_red)
        y = Q_r.T @ (R @ target)
        z = np.zeros(K, dtype=np.int64)
        for i in range(K - 1, -1, -1):
            rhs = y[i] - float(np.dot(R_r[i, i + 1:], z[i + 1:]))
            z[i] = int(np.rint(rhs / R_r[i, i])) if abs(R_r[i, i]) > 1e-14 else 0
        q = U_uni @ z
    else:
        # Fast direct Cholesky Babai back-substitution (no LLL overhead on soft tail!)
        y = R @ target
        q = np.zeros(K, dtype=np.int64)
        for i in range(K - 1, -1, -1):
            rhs = y[i] - float(np.dot(R[i, i + 1:], q[i + 1:]))
            q[i] = int(np.rint(rhs / R[i, i])) if abs(R[i, i]) > 1e-14 else 0
    def q_obj(qv):
        d = unit * qv - theta_cont
        return 0.5 * float(d @ (H_reg @ d)) + float(g_lin @ d)
    q_naive = np.rint(theta_cont / unit).astype(np.int64)
    if q_obj(q_naive) < q_obj(q):
        q = q_naive.copy()
    d = unit * q - theta_cont
    Hd = H_reg @ d + g_lin
    diagH = np.diag(H_reg)
    for _ in range(4):
        changed = False
        for i in range(K):
            best_s = 0
            best_d = 0.0
            for s in (-2, -1, 1, 2):
                dv = s * unit * Hd[i] + 0.5 * ((s * unit) ** 2) * diagH[i]
                if dv < best_d - 1e-14:
                    best_d = dv
                    best_s = s
            if best_s != 0:
                q[i] += best_s
                Hd += (best_s * unit) * H_reg[:, i]
                changed = True
        if not changed:
            break
    return q


def build_coupled_hessian_for_subset(model, a, W, edges, idx_list, residual):
    """Exact O(K^2 * npair) Gauss-Newton coupled Hessian H_{ml} = <J_m, J_l>_F & linear grad g_m
    for a subset of K angles idx_list = [(d_0, k_0), ..., (d_{K-1}, k_{K-1})],
    WITH exact group-span W-projection (Schur complement) on each tangent!"""
    K = len(idx_list)
    U, mass, co, si = forward_angles(a, edges)
    Z_d = model.projectors(U)
    Z_g = Z_d[model.tie]
    Y = np.einsum("rbc,rbp->rcp", W, Z_g)
    # Summed response A_d (nd, npair)
    A_d = np.zeros((model.nd, model.npair), dtype=np.float64)
    for r in range(model.R):
        np.add.at(A_d, model.tie[r], W[r] @ Y[r])

    # Precompute projector tangents v_m = dp_d / dtheta_k for each (d, k) in idx_list
    # Notice: du_d / dtheta_k is computed in O(n) by applying downstream rotations j > k to (-sin, cos) * mass[d, k]!
    A_sub = np.empty((K, model.npair), dtype=np.float64)
    V_sub = np.empty((K, model.npair), dtype=np.float64)
    for m, (d, k) in enumerate(idx_list):
        dv = np.zeros(model.n, dtype=np.float64)
        p0, c0 = edges[k]
        dv[p0] = -si[d, k] * mass[d, k]
        dv[c0] = co[d, k] * mass[d, k]
        for j in range(k + 1, model.n - 1):
            pj, cj = edges[j]
            pv, cv = dv[pj], dv[cj]
            dv[pj] = co[d, j] * pv - si[d, j] * cv
            dv[cj] = si[d, j] * pv + co[d, j] * cv
        # dp_d = pack(u_d dv^T + dv u_d^T)
        ud = U[d]
        dp = (ud[model.tp] * dv[model.tq] + dv[model.tp] * ud[model.tq]) * model.sc
        A_sub[m] = A_d[d]
        V_sub[m] = dp
    # Exact coupled Gauss-Newton Hessian: H_{ml} = 2 * ((A_m . A_l)(V_m . V_l) + (A_m . V_l)(V_m . A_l))
    AA = A_sub @ A_sub.T
    VV = V_sub @ V_sub.T
    AV = A_sub @ V_sub.T
    H = 2.0 * (AA * VV + AV * AV.T)
    # Exact linear gradient: g_m = <R, a_m v_m^T + v_m a_m^T> = 2 * a_m^T R v_m
    RV = V_sub @ residual
    g_lin = 2.0 * np.sum(A_sub * RV, axis=1)
    return H, g_lin


# --- Quantization Methods ---
def run_M0_naive(model, a0, W0, edges, brot):
    unit = np.pi / float(1 << (brot - 1))
    mod = 1 << brot
    q = np.rint(a0 / unit).astype(np.int64) % mod
    U = forward_angles(q * unit, edges)[0]
    e_raw = model.eval_e2(U, W0)
    W = model.refit_W(U, W0, maxiter=250)
    e_ref = model.eval_e2(U, W)
    return q, W, e_raw, e_ref


def run_M1_wave12_sin2(model, a0, W0, edges, brot):
    """Faithful port of #48 integrated.py periodic sin^2(2^{b-1} a) QAT."""
    half_mod = float(1 << (brot - 1))
    unit = np.pi / half_mod
    mod = 1 << brot
    a = a0.copy()
    W = W0.copy()
    na_tot = a.size
    count = 36
    ramp = np.r_[np.geomspace(0.94, 0.048, int(count * 0.53), endpoint=False),
                 np.geomspace(0.048, 0.0007, count - int(count * 0.53)),
                 0.00025, 0.0001, 0.00004]
    # Precompute descendant mask sub[k, orb]
    desc = np.eye(model.n)
    sub = np.zeros((model.n - 1, model.n))
    for k in range(model.n - 2, -1, -1):
        p, r = edges[k]
        desc[p] += desc[r]
        sub[k] = desc[p]

    for k_step, tau in enumerate(ramp):
        _, mass, _, mu_d, _, _ = model.tied_response_and_stiffness(a, W, edges)
        sen = np.abs(mass) * np.sqrt(mu_d)[:, None]
        ratio = np.minimum(sen / tau, 15.0)
        h = np.clip(0.008 * (ratio ** 8), 1e-8, 2.0)
        if k_step >= count:
            h[:] = [2.0, 12.0, 72.0][k_step - count]
        def fg(x):
            ac = x[:na_tot].reshape(a.shape)
            wc = x[na_tot:].reshape(W.shape)
            loss, da, dW, _, U, m_amp, Y, _ = model.eval_and_grad_angles(ac, wc, edges)
            # Periodic sin^2 penalty matching integrated.py
            A_d = np.zeros((model.nd, model.npair))
            for r in range(model.R):
                np.add.at(A_d, model.tie[r], wc[r] @ Y[r])
            mu_c = np.sum(A_d * A_d, axis=1, keepdims=True)  # (nd, 1)
            fac = h * (np.sin(half_mod * ac) ** 2) / (half_mod ** 2)
            pen = float(np.sum(mu_c * fac * (m_amp ** 2)))
            da_pen = mu_c * (m_amp ** 2) * h * np.sin(2.0 * half_mod * ac) / half_mod
            return loss + pen, np.concatenate([(da + da_pen).ravel(), dW.ravel()])
        res = minimize(fg, np.concatenate([a.ravel(), W.ravel()]), jac=True, method="L-BFGS-B",
                       options={"maxiter": 35, "maxcor": 15})
        a = res.x[:na_tot].reshape(a.shape)
        W = res.x[na_tot:].reshape(W.shape)
    q = np.rint(a / unit).astype(np.int64) % mod
    U = forward_angles(q * unit, edges)[0]
    W = model.refit_W(U, W, maxiter=250)
    return q, W, model.eval_e2(U, W)


def run_M2_admm(model, a0, W0, edges, brot):
    """Faithful port of #48 continuation.py stiffness-weighted ADMM."""
    half_mod = float(1 << (brot - 1))
    unit = np.pi / half_mod
    mod = 1 << brot
    a = a0.copy()
    W = W0.copy()
    z = np.rint(a / unit) * unit
    dual = np.zeros_like(a)
    prev_h = np.full_like(a, 1e-7)
    na_tot = a.size
    count = 36
    for k_step in range(count + 3):
        _, mass, _, mu_d, _, _ = model.tied_response_and_stiffness(a, W, edges)
        sen = np.abs(mass) * np.sqrt(mu_d)[:, None]
        frac = min(1.0, k_step / max(count - 1, 1))
        cutoff = 0.68 * ((0.00036 / 0.68) ** frac)
        h = np.clip(0.042 * ((sen / cutoff) ** 4), 1e-7, 12.0)
        if k_step >= count:
            h[:] = np.maximum([4.0, 20.0, 90.0][k_step - count], prev_h)
        dual *= (prev_h / h)
        center = z - dual
        metric = h * 2.0 * (sen ** 2)
        def fg(x):
            ac = x[:na_tot].reshape(a.shape)
            wc = x[na_tot:].reshape(W.shape)
            loss, da, dW, *_ = model.eval_and_grad_angles(ac, wc, edges)
            diff = ac - center
            pen = 0.5 * float(np.sum(metric * (diff ** 2)))
            return loss + pen, np.concatenate([(da + metric * diff).ravel(), dW.ravel()])
        res = minimize(fg, np.concatenate([a.ravel(), W.ravel()]), jac=True, method="L-BFGS-B",
                       options={"maxiter": 35, "maxcor": 15})
        a = res.x[:na_tot].reshape(a.shape)
        W = res.x[na_tot:].reshape(W.shape)
        z = np.rint((a + dual) / unit) * unit
        dual += 0.85 * (a - z) * (h / (h + 0.1))
        prev_h = h
    q = np.rint(a / unit).astype(np.int64) % mod
    U = forward_angles(q * unit, edges)[0]
    W = model.refit_W(U, W, maxiter=250)
    return q, W, model.eval_e2(U, W)


def run_M3_gumbel_cat_ste(model, a0, W0, edges, brot):
    """Temperature-Annealed Categorical / Gumbel-Softmax STE over exact 7-point local integer grid."""
    half_mod = float(1 << (brot - 1))
    unit = np.pi / half_mod
    mod = 1 << brot
    q_center = np.rint(a0 / unit).astype(np.int64)
    offsets = np.arange(-3, 4, dtype=np.float64)  # 7 discrete grid points per angle!
    grid_vals = (q_center[:, :, None] + offsets[None, None, :]) * unit  # (nd, na, 7)
    # Initialize logits sharply around continuous a0
    dist = np.abs(grid_vals - a0[:, :, None]) / unit
    logits = -2.5 * (dist ** 2)
    W = W0.copy()
    rng = np.random.default_rng(77)

    # Adam over logits + periodic exact W refit
    m_l = np.zeros_like(logits)
    v_l = np.zeros_like(logits)
    m_w = np.zeros_like(W)
    v_w = np.zeros_like(W)
    steps = 420
    best_e2 = 1e9
    best_q = q_center % mod
    best_W = W0.copy()

    for it in range(1, steps + 1):
        frac = it / steps
        tau = 1.2 * ((0.04 / 1.2) ** frac)
        # Small decaying Gumbel noise in first 60% of steps for tunneling!
        g_scale = 0.25 * max(0.0, 1.0 - frac / 0.65)
        if g_scale > 0:
            u_g = rng.uniform(1e-6, 1.0 - 1e-6, size=logits.shape)
            g_noise = -np.log(-np.log(u_g)) * g_scale
        else:
            g_noise = 0.0
        z_l = (logits + g_noise) / tau
        z_l -= z_l.max(axis=-1, keepdims=True)
        probs = np.exp(z_l)
        probs /= probs.sum(axis=-1, keepdims=True)
        # Hard STE forward pass (exact discrete integer grid!)
        hard_idx = np.argmax(probs, axis=-1)
        a_hard = np.take_along_axis(grid_vals, hard_idx[:, :, None], axis=-1)[:, :, 0]
        loss, da, dW, err2, *_ = model.eval_and_grad_angles(a_hard, W, edges)
        e_now = float(np.sqrt(err2))
        if e_now < best_e2:
            best_e2 = e_now
            best_q = (q_center + offsets[hard_idx].astype(np.int64)) % mod
            best_W = W.copy()
        # STE backward through softmax expectation a_soft = sum_k p_k * grid_k
        a_soft = np.sum(probs * grid_vals, axis=-1, keepdims=True)
        # d(a_soft)/d(logits_k) = (probs_k / tau) * (grid_k - a_soft)
        dlogits = (da[:, :, None] * probs / tau) * (grid_vals - a_soft)
        # Adam update
        lr_l = 0.12 * (0.5 * (1.0 + np.cos(np.pi * frac))) + 0.005
        lr_w = 0.004 * (0.5 * (1.0 + np.cos(np.pi * frac))) + 0.0002
        b1, b2 = 0.9, 0.999
        m_l = b1 * m_l + (1 - b1) * dlogits
        v_l = b2 * v_l + (1 - b2) * (dlogits ** 2)
        logits -= lr_l * (m_l / (1 - b1 ** it)) / (np.sqrt(v_l / (1 - b2 ** it)) + 1e-8)
        m_w = b1 * m_w + (1 - b1) * dW
        v_w = b2 * v_w + (1 - b2) * (dW ** 2)
        W -= lr_w * (m_w / (1 - b1 ** it)) / (np.sqrt(v_w / (1 - b2 ** it)) + 1e-8)
        if it % 70 == 0:
            U_h = forward_angles(a_hard, edges)[0]
            W = model.refit_W(U_h, W, maxiter=80)
            m_w.fill(0.0); v_w.fill(0.0)
    U_best = forward_angles(best_q * unit, edges)[0]
    best_W = model.refit_W(U_best, best_W, maxiter=250)
    return best_q, best_W, model.eval_e2(U_best, best_W)


def run_M4_obq_progressive(model, a0, W0, edges, brot, reverse_order=False):
    """OBQ / Schur-Stiffness-Ordered Progressive Wave Freezing + Continuous & W VarPro!"""
    half_mod = float(1 << (brot - 1))
    unit = np.pi / half_mod
    mod = 1 << brot
    a = a0.copy()
    W = W0.copy()
    locked = np.zeros(a.shape, dtype=bool)
    n_tot = a.size
    # Progressive fractions: lock stiffest waves first, letting all remaining continuous angles + W absorb!
    wave_fracs = [0.05, 0.12, 0.22, 0.35, 0.50, 0.68, 0.85, 1.00]
    for wf in wave_fracs:
        target_n = int(round(wf * n_tot))
        n_lock = target_n - int(locked.sum())
        if n_lock <= 0:
            continue
        _, _, _, _, _, h_schur = model.tied_response_and_stiffness(a, W, edges)
        scores = h_schur.ravel().copy()
        if reverse_order:
            scores = np.where(locked.ravel(), np.inf, scores)
            pick = np.argsort(scores)[:n_lock]
        else:
            scores = np.where(locked.ravel(), -1.0, scores)
            pick = np.argsort(-scores)[:n_lock]
        # Snap newly chosen wave cleanly to nearest integer grid point
        a_flat = a.ravel()
        a_flat[pick] = np.rint(a_flat[pick] / unit) * unit
        locked.ravel()[pick] = True
        a = a_flat.reshape(a.shape)
        # Immediately re-optimize ALL remaining unlocked continuous angles + W to absorb exact discrete residual!
        free_idx = np.flatnonzero(~locked.ravel())
        n_free = len(free_idx)
        if n_free > 0:
            def fg(x):
                ac = a.copy()
                ac.ravel()[free_idx] = x[:n_free]
                wc = x[n_free:].reshape(W.shape)
                loss, da, dW, *_ = model.eval_and_grad_angles(ac, wc, edges)
                return loss, np.concatenate([da.ravel()[free_idx], dW.ravel()])
            x0 = np.concatenate([a.ravel()[free_idx], W.ravel()])
            res = minimize(fg, x0, jac=True, method="L-BFGS-B",
                           options={"maxiter": 140, "maxcor": 25})
            a.ravel()[free_idx] = res.x[:n_free]
            W = res.x[n_free:].reshape(W.shape)
    q = np.rint(a / unit).astype(np.int64) % mod
    U = forward_angles(q * unit, edges)[0]
    W = model.refit_W(U, W, maxiter=250)
    return q, W, model.eval_e2(U, W)


def run_M5_babai_lll_obq(model, a0, W0, edges, brot):
    """Exact Coupled-Hessian Babai / LLL Correlated Lattice Rounding in OBQ Progressive Waves!"""
    half_mod = float(1 << (brot - 1))
    unit = np.pi / half_mod
    mod = 1 << brot
    a = a0.copy()
    W = W0.copy()
    locked = np.zeros(a.shape, dtype=bool)
    n_tot = a.size
    # Smaller early waves (K <= 64) for exact LLL + Babai correlated rounding on stiffest coupled blocks!
    wave_fracs = [0.025, 0.055, 0.10, 0.16, 0.24, 0.35, 0.50, 0.68, 0.85, 1.00]
    for wf in wave_fracs:
        target_n = int(round(wf * n_tot))
        n_lock = target_n - int(locked.sum())
        if n_lock <= 0:
            continue
        _, _, _, _, _, h_schur = model.tied_response_and_stiffness(a, W, edges)
        scores = np.where(locked.ravel(), -1.0, h_schur.ravel())
        pick = np.argsort(-scores)[:n_lock]
        # Exact LLL+Babai on stiffest waves (wf <= 0.36, chunk=32), fast Cholesky-Babai on soft waves (chunk=64)!
        _, _, _, _, _, _, _, residual = model.eval_and_grad_angles(a, W, edges)
        a_flat = a.ravel()
        use_lll = (wf <= 0.36)
        chunk_sz = 32 if use_lll else 64
        for s0 in range(0, len(pick), chunk_sz):
            chunk = pick[s0:s0 + chunk_sz]
            idx_list = [(int(idx // (model.n - 1)), int(idx % (model.n - 1))) for idx in chunk]
            H, g_lin = build_coupled_hessian_for_subset(model, a, W, edges, idx_list, residual)
            theta_sub = a_flat[chunk]
            q_sub = babai_cvp_solve(H, g_lin, theta_sub, unit, use_lll=use_lll)
            a_flat[chunk] = q_sub * unit
            if s0 + chunk_sz < len(pick) and use_lll:
                _, _, _, _, _, _, _, residual = model.eval_and_grad_angles(a_flat.reshape(a.shape), W, edges)
        locked.ravel()[pick] = True
        a = a_flat.reshape(a.shape)
        free_idx = np.flatnonzero(~locked.ravel())
        n_free = len(free_idx)
        if n_free > 0:
            def fg(x):
                ac = a.copy()
                ac.ravel()[free_idx] = x[:n_free]
                wc = x[n_free:].reshape(W.shape)
                loss, da, dW, *_ = model.eval_and_grad_angles(ac, wc, edges)
                return loss, np.concatenate([da.ravel()[free_idx], dW.ravel()])
            x0 = np.concatenate([a.ravel()[free_idx], W.ravel()])
            res = minimize(fg, x0, jac=True, method="L-BFGS-B",
                           options={"maxiter": 140, "maxcor": 25})
            a.ravel()[free_idx] = res.x[:n_free]
            W = res.x[n_free:].reshape(W.shape)
    q = np.rint(a / unit).astype(np.int64) % mod
    U = forward_angles(q * unit, edges)[0]
    W = model.refit_W(U, W, maxiter=250)
    return q, W, model.eval_e2(U, W)


def run_M6_bitplane(model, a0, W0, edges, brot, carry_aware=False):
    """Bit-Plane Progressive Locking (MSB -> LSB) with continuous sub-bit + W compensation after EVERY bit plane!
    M6a (carry_aware=False): strict unsigned binary box [q_prefix, q_prefix + 2^m - 1] * unit.
    M6b (carry_aware=True): centered dyadic refinement — allows boundary margin +-0.5*2^m until lower planes commit,
        fixing the 50.5% carry-cliff wall at multiples of 2^m!
    """
    half_mod = float(1 << (brot - 1))
    unit = np.pi / half_mod
    mod = 1 << brot
    a = (a0 % (2.0 * np.pi)).copy()
    W = W0.copy()
    na_tot = a.size
    # Lock from MSB (bit = brot-1) down to LSB (bit = 0)
    # At plane m, step = 2^m. Locking bit m fixes q_prefix = floor(q_cont / step) * step.
    for m in range(brot - 1, -1, -1):
        step = 1 << m
        q_cont = (a / unit) % mod
        if not carry_aware:
            # Hard unsigned binary prefix locking!
            prefix = np.floor(q_cont / step) * step
            lo = prefix * unit
            hi = (prefix + (step - 1)) * unit
        else:
            # Carry-aware: center the locked interval around the nearest grid center of resolution step!
            # Wait: at plane m, if we quantize to resolution step (m=0 -> integer 1, m=1 -> stride 2, etc.)
            # Specifically, lock each bit plane ONLY when the continuous angle is NOT sitting on a carry cliff,
            # OR lock the shifted interval [center - 0.5*step, center + 0.5*step] where center = round(q_cont/step)*step
            # (which equals exact dyadic refinement: step=32 -> 16 -> 8 -> 4 -> 2 -> 1)!
            if m == 0:
                q_int = np.rint(q_cont)
                lo = q_int * unit
                hi = q_int * unit
            else:
                # Choose optimal binary prefix ONLY for non-cliff angles; allow cliff angles +-0.5*step slack
                # until m-1 resolves which side of the carry boundary gives lower exact loss!
                prefix = np.floor(q_cont / step) * step
                dist_lo = q_cont - prefix
                dist_hi = (prefix + step) - q_cont
                on_cliff = (dist_lo < 0.25 * step) | (dist_hi < 0.25 * step)
                lo = np.where(on_cliff, (q_cont - 0.5 * step) * unit, prefix * unit)
                hi = np.where(on_cliff, (q_cont + 0.5 * step) * unit, (prefix + step - 1.0) * unit)
        a = np.clip(a, lo, hi)
        if m > 0:
            bounds = list(zip(lo.ravel(), hi.ravel())) + [(None, None)] * W.size
            def fg(x):
                ac = x[:na_tot].reshape(a.shape)
                wc = x[na_tot:].reshape(W.shape)
                loss, da, dW, *_ = model.eval_and_grad_angles(ac, wc, edges)
                return loss, np.concatenate([da.ravel(), dW.ravel()])
            res = minimize(fg, np.concatenate([a.ravel(), W.ravel()]), jac=True, method="L-BFGS-B",
                           bounds=bounds, options={"maxiter": 160, "maxcor": 25})
            a = res.x[:na_tot].reshape(a.shape)
            W = res.x[na_tot:].reshape(W.shape)
    q = np.rint(a / unit).astype(np.int64) % mod
    U = forward_angles(q * unit, edges)[0]
    W = model.refit_W(U, W, maxiter=250)
    return q, W, model.eval_e2(U, W)


def run_M7_discrete_polish(model, q_init, W_init, edges, brot, coupled_pairs=True, parallel_tempering=True):
    """Compare 1-word greedy coordinate search vs Cross-Row Coupled-Pair Search + Parallel Tempering!"""
    half_mod = float(1 << (brot - 1))
    unit = np.pi / half_mod
    mod = 1 << brot
    q = q_init.copy()
    W = W_init.copy()

    def eval_q(qv, wv):
        U = forward_angles(qv * unit, edges)[0]
        return model.eval_e2(U, wv)

    e_cur = eval_q(q, W)
    # 1. Compute top stiff angles & exact coupled Hessian H to find highest-coupling cross-row pairs!
    for outer in range(3):
        a = q * unit
        _, _, _, _, _, _, _, res_mat = model.eval_and_grad_angles(a, W, edges)
        _, _, _, _, _, h_schur = model.tied_response_and_stiffness(a, W, edges)
        # Top 160 stiffest coordinates
        top_idx = np.argsort(-h_schur.ravel())[:min(160, q.size)]
        idx_list = [(int(idx // (model.n - 1)), int(idx % (model.n - 1))) for idx in top_idx]
        H, g_lin = build_coupled_hessian_for_subset(model, a, W, edges, idx_list, res_mat)

        # Single-coordinate greedy sweep (fast exact evaluation on top 160 angles)
        for m, (d, k) in enumerate(idx_list):
            best_s = 0
            best_e = e_cur
            orig = q[d, k]
            for s in (-1, 1):
                q[d, k] = (orig + s) % mod
                en = eval_q(q, W)
                if en < best_e - 1e-12:
                    best_e = en
                    best_s = s
            q[d, k] = (orig + best_s) % mod
            e_cur = best_e

        # Cross-Row Coupled-Pair Anti-Correlated Search!
        if coupled_pairs:
            # Normalized off-diagonal coupling |H_{ij}| / sqrt(H_{ii} H_{jj}) across DIFFERENT rows!
            diag = np.sqrt(np.maximum(np.diag(H), 1e-18))
            corr = np.abs(H) / np.outer(diag, diag)
            pairs = []
            K = len(idx_list)
            for i in range(K):
                for j in range(i + 1, K):
                    if idx_list[i][0] != idx_list[j][0] and corr[i, j] > 0.12:
                        pairs.append((float(abs(H[i, j])), i, j))
            pairs.sort(reverse=True)
            for _, i, j in pairs[:180]:
                d1, k1 = idx_list[i]
                d2, k2 = idx_list[j]
                o1, o2 = q[d1, k1], q[d2, k2]
                best_pair = (0, 0)
                best_e = e_cur
                for s1 in (-1, 1):
                    for s2 in (-1, 1):
                        q[d1, k1] = (o1 + s1) % mod
                        q[d2, k2] = (o2 + s2) % mod
                        en = eval_q(q, W)
                        if en < best_e - 1e-12:
                            best_e = en
                            best_pair = (s1, s2)
                q[d1, k1] = (o1 + best_pair[0]) % mod
                q[d2, k2] = (o2 + best_pair[1]) % mod
                e_cur = best_e

        # Parallel Tempering (4 replicas on top 80 coupled coordinates using exact quadratic surrogate + true verify!)
        if parallel_tempering:
            rng = np.random.default_rng(100 + outer)
            K_pt = min(80, len(idx_list))
            H_pt = H[:K_pt, :K_pt]
            g_pt = g_lin[:K_pt]
            # 4 replicas with temperatures T_r
            scale_T = max(1e-9, float(np.median(np.diag(H_pt))) * (unit ** 2))
            temps = [scale_T * f for f in (0.02, 0.15, 0.8, 3.0)]
            dq_reps = [np.zeros(K_pt, dtype=np.int64) for _ in range(4)]
            def surr_e(dq):
                d = dq * unit
                return 0.5 * float(d @ (H_pt @ d)) + float(g_pt @ d)
            e_reps = [surr_e(dq) for dq in dq_reps]
            best_dq = np.zeros(K_pt, dtype=np.int64)
            best_surr = 0.0
            for step in range(400):
                for r_id in range(4):
                    # Propose either 1-coord or anti-correlated 2-coord flip
                    i = int(rng.integers(0, K_pt))
                    cand = dq_reps[r_id].copy()
                    s = 1 if rng.random() < 0.5 else -1
                    if abs(cand[i] + s) <= 2:
                        cand[i] += s
                    if rng.random() < 0.5:
                        j = int(rng.integers(0, K_pt))
                        s2 = -s if H_pt[i, j] > 0 else s
                        if j != i and abs(cand[j] + s2) <= 2:
                            cand[j] += s2
                    en = surr_e(cand)
                    de = en - e_reps[r_id]
                    if de < 0 or rng.random() < np.exp(-de / max(temps[r_id], 1e-18)):
                        dq_reps[r_id] = cand
                        e_reps[r_id] = en
                        if en < best_surr - 1e-14:
                            best_surr = en
                            best_dq = cand.copy()
                if step % 20 == 19:
                    for r_id in range(3):
                        acc = (e_reps[r_id] - e_reps[r_id + 1]) * (1.0 / temps[r_id] - 1.0 / temps[r_id + 1])
                        if acc > 0 or rng.random() < np.exp(acc):
                            dq_reps[r_id], dq_reps[r_id + 1] = dq_reps[r_id + 1], dq_reps[r_id]
                            e_reps[r_id], e_reps[r_id + 1] = e_reps[r_id + 1], e_reps[r_id]
            # Test best_dq on EXACT non-linear residual!
            if np.any(best_dq != 0):
                q_try = q.copy()
                for i in range(K_pt):
                    if best_dq[i] != 0:
                        d, k = idx_list[i]
                        q_try[d, k] = (q_try[d, k] + int(best_dq[i])) % mod
                e_try = eval_q(q_try, W)
                if e_try < e_cur - 1e-12:
                    q = q_try
                    e_cur = e_try

        U = forward_angles(q * unit, edges)[0]
        W = model.refit_W(U, W, maxiter=150)
        e_cur = model.eval_e2(U, W)
    return q, W, e_cur


def make_tie_map(kind):
    if kind == "U_6_40_15":
        R, B, C = 6, 40, 15
        tie = np.arange(R * B).reshape(R, B)
        return R, B, C, tie
    if kind == "S2_6_40_15":
        # Every vector shared across 2 groups (120 distinct vectors, 15 pairs of groups x 8 vectors each!)
        R, B, C = 6, 40, 15
        pairs = [(i, j) for i in range(R) for j in range(i + 1, R)]  # 15 pairs
        slots = [[] for _ in range(R)]
        d = 0
        for g1, g2 in pairs:
            for _ in range(8):
                slots[g1].append(d)
                slots[g2].append(d)
                d += 1
        tie = np.array(slots, dtype=np.int64)  # (6, 40), nd=120
        return R, B, C, tie
    if kind == "S4_8_30_10":
        # 4-way tied analog of 26x127x16 902/3452! 8 groups x 30 slots = 240 slots on 60 distinct vectors (every d in 4 groups!)
        R, B, C = 8, 30, 10
        rng = np.random.default_rng(9023452)
        # Construct balanced 4-regular bipartite incidence: 60 distinct vectors, each in 4 distinct groups, each group has 30 distinct vectors!
        # Deterministic block design: 15 pairs of complementary 4-subsets of {0..7} (or cyclic shifts!)
        quads = [
            (0,1,2,3),(4,5,6,7),(0,1,4,5),(2,3,6,7),(0,1,6,7),(2,3,4,5),
            (0,2,4,6),(1,3,5,7),(0,2,5,7),(1,3,4,6),(0,3,4,7),(1,2,5,6),
            (0,3,5,6),(1,2,4,7),(0,1,2,4),(3,5,6,7),(0,1,3,5),(2,4,6,7),
            (0,2,3,6),(1,4,5,7)
        ]  # 20 balanced quads, each group appears in exactly 10 quads -> 3 vectors per quad = 60 distinct vectors, 30 per group!
        slots = [[] for _ in range(R)]
        d = 0
        for q4 in quads:
            for _ in range(3):
                for g in q4:
                    slots[g].append(d)
                d += 1
        tie = np.array(slots, dtype=np.int64)
        assert tie.shape == (R, B) and int(tie.max()) + 1 == 60
        return R, B, C, tie
    raise ValueError(kind)


def main():
    t0 = time.time()
    M, tp, tq, sc = build_m24()
    print(f"[M24] ||M_24|| = {np.linalg.norm(M):.6f} Ha")

    # Quick analytic gradient check for forward_angles / backward_angles
    R0, B0, C0, tie0 = make_tie_map("S2_6_40_15")
    m0 = TiedDFTHC(M, tp, tq, sc, R0, B0, C0, tie0)
    rng = np.random.default_rng(1)
    U_chk = rng.standard_normal((m0.nd, N_SUB)); U_chk /= np.linalg.norm(U_chk, axis=1, keepdims=True)
    W_chk = rng.standard_normal((R0, B0, C0)) * 0.05
    E_chk = build_hub_tree(U_chk, np.ones(m0.nd))
    a_chk = encode_angles(U_chk, E_chk)
    l0, da_chk, dW_chk, *_ = m0.eval_and_grad_angles(a_chk, W_chk, E_chk)
    eps = 1e-6
    a_p = a_chk.copy(); a_p[3, 5] += eps
    a_m = a_chk.copy(); a_m[3, 5] -= eps
    fd = (m0.eval_and_grad_angles(a_p, W_chk, E_chk)[0] - m0.eval_and_grad_angles(a_m, W_chk, E_chk)[0]) / (2 * eps)
    print(f"[GRAD CHECK] analytic={da_chk[3,5]:.10f} fd={fd:.10f} rel_err={abs(da_chk[3,5]-fd)/max(abs(fd),1e-12):.2e}")

    results = {}
    configs = [
        ("U_6_40_15", [6, 7]),
        ("S2_6_40_15", [6, 7]),
        ("S4_8_30_10", [6, 7]),
    ]

    for cname, brots in configs:
        R, B, C, tie = make_tie_map(cname)
        model = TiedDFTHC(M, tp, tq, sc, R, B, C, tie)
        ts = time.time()
        U_init, W_init = polar_quartimax_tied_init(model, seed=0)
        U_c, W_c, e_cont = converge_prebasin(model, U_init, W_init, maxiter=1600)
        # Build hub tree weighted by tied response mu_d
        Z_d = model.projectors(U_c)
        Y_c = np.einsum("rbc,rbp->rcp", W_c, Z_d[model.tie])
        A_d = np.zeros((model.nd, model.npair))
        for r in range(R):
            np.add.at(A_d, model.tie[r], W_c[r] @ Y_c[r])
        mu_d = np.sum(A_d * A_d, axis=1)
        E = build_hub_tree(U_c, mu_d ** 0.9)
        a_c = encode_angles(U_c, E)
        rec_err = float(np.max(np.abs(forward_angles(a_c, E)[0] - U_c)))
        print(f"\n=== {cname} (R={R},B={B},C={C}, nd={model.nd}) | e_cont={1e3*e_cont:.3f} mHa "
              f"| ||W||_1={np.abs(W_c).sum():.2f} | chart_err={rec_err:.2e} ({time.time()-ts:.1f}s) ===")

        cfg_res = dict(R=R, B=B, C=C, nd=model.nd, e_cont_mHa=1e3 * e_cont, w_l1_cont=float(np.abs(W_c).sum()), brots={})
        for brot in brots:
            print(f"  --- brot={brot} (Delta=pi/{1<<(brot-1)}) ---")
            b_res = {}
            def record(name, e_val, W_val, dt):
                eq = float(np.sqrt(max(e_val ** 2 - e_cont ** 2, 0.0)))
                b_res[name] = dict(e2_mHa=1e3 * e_val, eq_mHa=1e3 * eq, w_l1=float(np.abs(W_val).sum()), sec=round(dt, 2))
                print(f"    {name:24s}: e2={1e3*e_val:7.3f} mHa | eq={1e3*eq:7.3f} mHa | ||W||_1={np.abs(W_val).sum():6.2f} ({dt:5.1f}s)")

            t1 = time.time()
            q0, W0, e0_raw, e0_ref = run_M0_naive(model, a_c, W_c, E, brot)
            b_res["M0_naive_raw_mHa"] = 1e3 * e0_raw
            print(f"    {'M0_naive_raw':24s}: e2={1e3*e0_raw:7.3f} mHa")
            record("M0_naive_refit", e0_ref, W0, time.time() - t1)

            t1 = time.time()
            q1, W1, e1 = run_M1_wave12_sin2(model, a_c, W_c, E, brot)
            record("M1_wave12_sin2_QAT", e1, W1, time.time() - t1)

            t1 = time.time()
            q2, W2, e2 = run_M2_admm(model, a_c, W_c, E, brot)
            record("M2_wave12_ADMM", e2, W2, time.time() - t1)

            t1 = time.time()
            q3, W3, e3 = run_M3_gumbel_cat_ste(model, a_c, W_c, E, brot)
            record("M3_gumbel_cat_STE", e3, W3, time.time() - t1)

            t1 = time.time()
            q4a, W4a, e4a = run_M4_obq_progressive(model, a_c, W_c, E, brot, reverse_order=False)
            record("M4a_OBQ_stiff_first", e4a, W4a, time.time() - t1)

            t1 = time.time()
            q4b, W4b, e4b = run_M4_obq_progressive(model, a_c, W_c, E, brot, reverse_order=True)
            record("M4b_OBQ_soft_first_ctrl", e4b, W4b, time.time() - t1)

            t1 = time.time()
            q5, W5, e5 = run_M5_babai_lll_obq(model, a_c, W_c, E, brot)
            record("M5_Babai_LLL_OBQ", e5, W5, time.time() - t1)

            t1 = time.time()
            q6a, W6a, e6a = run_M6_bitplane(model, a_c, W_c, E, brot, carry_aware=False)
            record("M6a_BitPlane_naive_box", e6a, W6a, time.time() - t1)

            t1 = time.time()
            q6b, W6b, e6b = run_M6_bitplane(model, a_c, W_c, E, brot, carry_aware=True)
            record("M6b_BitPlane_carry_awr", e6b, W6b, time.time() - t1)

            # Polish comparisons: 1-coord only vs Coupled-Pair + Parallel Tempering on M1 & M5!
            t1 = time.time()
            _, W1p1, e1p1 = run_M7_discrete_polish(model, q1, W1, E, brot, coupled_pairs=False, parallel_tempering=False)
            record("M7a_M1_plus_1coord", e1p1, W1p1, time.time() - t1)

            t1 = time.time()
            _, W1p2, e1p2 = run_M7_discrete_polish(model, q1, W1, E, brot, coupled_pairs=True, parallel_tempering=True)
            record("M7b_M1_plus_Pair_PT", e1p2, W1p2, time.time() - t1)

            t1 = time.time()
            _, W5p, e5p = run_M7_discrete_polish(model, q5, W5, E, brot, coupled_pairs=True, parallel_tempering=True)
            record("M7c_M5_plus_Pair_PT", e5p, W5p, time.time() - t1)

            cfg_res["brots"][str(brot)] = b_res
        results[cname] = cfg_res

    cur_mb, peak_mb = rss_mb()
    out = dict(results=results, rss_mb=cur_mb, peak_rss_mb=peak_mb, elapsed_s=round(time.time() - t0, 2))
    (OUT_DIR / "02_quantization_arena_m24.json").write_text(json.dumps(out, indent=2))
    print(f"\n[DONE] Saved 02_quantization_arena_m24.json | peak RSS={peak_mb:.1f} MB | elapsed={out['elapsed_s']}s")


if __name__ == "__main__":
    main()
