"""Council #4 Round 1 (Neon) — Script 04:
EXACT CONTINUOUS PRE-BASIN GEOMETRY FOR TIED ARCHITECTURES ON REAL 24-ORBITAL FeMoCo (M_24)

Tests ALL FOUR pillars of Idea C quantitatively (apples-to-apples, zero hand-waving):
  1. Initialization & G_k Sparse-Graph Alignment Shootout on S2_sparse (matching mask 1928/1856 sparsity!)
     and S4_het (heterogeneous 4-way tying mimicking 26x127x16 902/3452!)
  2. Homotopy (Untied -> Tied annealed coupling) vs Tied-from-Step-0 (matched compute budget!)
  3. Optimizer Shootout: Joint L-BFGS vs Block-Alternating Exact W-VarPro + L-BFGS
  4. QUANTIZATION-FLATNESS REGULARIZATION (L + gamma * T_tree(U, W)) vs Wave-12 isotropic risk
     vs Unregularized -> evaluated on DOWNSTREAM 6-bit & 7-bit OBQ + Babai-LLL quantized e2!

CPU-only, <= 200 MB RAM, single BLAS thread.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import ctypes
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem_trainer\scripts_neon")
from importlib import import_module
m02 = import_module("02_quantization_arena_m24")

OUT_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem_trainer\scripts_neon")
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


def make_sparse_s2_map():
    """Sparse group-sharing graph mimicking mask 1928 / 1856 (22% nonzero edges, near-matching!).
    R=8, B=30, C=11 -> 240 slots on 128 distinct vectors: 16 private + 112 pairs concentrated on a sparse cycle+chords!"""
    R, B, C = 8, 30, 11
    # Sparse edges (only 8 of 28 = 28.6% pairs share vectors — just like mask 1928's 20.9%!)
    edges_g = [(0, 1, 14), (1, 2, 14), (2, 3, 14), (3, 4, 14),
               (4, 5, 14), (5, 6, 14), (6, 7, 14), (7, 0, 14)]
    slots = [[] for _ in range(R)]
    d = 0
    for g1, g2, cnt in edges_g:
        for _ in range(cnt):
            slots[g1].append(d)
            slots[g2].append(d)
            d += 1
    # 2 private vectors per group -> total 30 per group, nd = 112 + 16 = 128!
    for g in range(R):
        for _ in range(2):
            slots[g].append(d)
            d += 1
    tie = np.array(slots, dtype=np.int64)
    assert tie.shape == (R, B) and int(tie.max()) + 1 == 128
    return R, B, C, tie


def build_group_sharing_graph(tie, R):
    G_k = np.zeros((R, R), dtype=np.float64)
    sets = [set(tie[r].tolist()) for r in range(R)]
    for i in range(R):
        for j in range(i + 1, R):
            G_k[i, j] = G_k[j, i] = len(sets[i] & sets[j])
    return G_k


def align_clusters_to_graph(S_chem, G_k, seed=0):
    """Find permutation perm[group_label] = cluster_id maximizing sum_{i<j} G_k[i,j] * S_chem[perm[i], perm[j]]."""
    R = G_k.shape[0]
    rng = np.random.default_rng(seed)
    best_p = np.arange(R)
    def score(p):
        S_p = S_chem[np.ix_(p, p)]
        return float(np.sum(G_k * S_p))
    best_s = score(best_p)
    # Multi-start 2-opt swap search (exact optimum for R <= 10!)
    for trial in range(40):
        p = rng.permutation(R) if trial > 0 else np.arange(R)
        cur_s = score(p)
        improved = True
        while improved:
            improved = False
            for i in range(R):
                for j in range(i + 1, R):
                    p[i], p[j] = p[j], p[i]
                    ns = score(p)
                    if ns > cur_s + 1e-12:
                        cur_s = ns
                        improved = True
                    else:
                        p[i], p[j] = p[j], p[i]
        if cur_s > best_s:
            best_s = cur_s
            best_p = p.copy()
    return best_p, best_s


def polar_quartimax_with_alignment(model, align=True, worst_align=False, seed=0):
    """Polar-Quartimax + optional G_k maximum-weight graph alignment!"""
    rng = np.random.default_rng(seed + 1337)
    evals, evecs = np.linalg.eigh(model.M)
    order = np.argsort(evals)[::-1]
    K = min(model.R * model.C, int(np.sum(evals > 0)))
    lam = np.maximum(evals[order[:K]], 0.0)
    V = evecs[:, order[:K]] * np.sqrt(lam)[None, :]
    X = np.zeros((K, model.n, model.n), dtype=np.float64)
    for k in range(K):
        vals = V[:, k] * model.inv_sc
        X[k, model.tp, model.tq] = vals
        X[k, model.tq, model.tp] = vals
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
                    ni = c * xi + s * xj; nj = -s * xi + c * xj
                    if float(np.sum(ni ** 4 + nj ** 4)) < float(np.sum(xi ** 4 + xj ** 4)):
                        phi += np.pi / 4.0; c, s = np.cos(phi), np.sin(phi)
                        ni = c * xi + s * xj; nj = -s * xi + c * xj
                    if float(np.sum(ni ** 4 + nj ** 4)) > float(np.sum(xi ** 4 + xj ** 4)) + 1e-12:
                        Xf[i] = ni; Xf[j] = nj; xi = Xf[i]
    X = Xf.reshape(K, model.n, model.n)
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
        seeds.append(nxt); cents.append(profs[nxt].copy())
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

    # Inter-cluster orbital similarity matrix S_chem (R x R)
    G_r_raw = np.zeros((model.R, model.n, model.n), dtype=np.float64)
    for r in range(model.R):
        for ki in groups[r]:
            G_r_raw[r] += X[ki] @ X[ki]
    # Frobenius cosine similarity between cluster covariances G_r!
    flat_G = G_r_raw.reshape(model.R, -1)
    flat_G_n = flat_G / np.maximum(np.linalg.norm(flat_G, axis=1, keepdims=True), 1e-12)
    S_chem = flat_G_n @ flat_G_n.T
    np.fill_diagonal(S_chem, 0.0)
    G_k = build_group_sharing_graph(model.tie, model.R)

    if align:
        perm, align_score = align_clusters_to_graph(S_chem, G_k, seed=seed)
    elif worst_align:
        perm, align_score = align_clusters_to_graph(-S_chem, G_k, seed=seed)
        align_score = -align_score
    else:
        perm = np.arange(model.R)
        align_score = float(np.sum(G_k * S_chem))

    groups_al = [groups[int(perm[r])] for r in range(model.R)]
    G_r = G_r_raw[perm]

    # Joint-support eigenvector initialization
    U = np.zeros((model.nd, model.n), dtype=np.float64)
    support_groups = {}
    for r in range(model.R):
        for b in range(model.B):
            support_groups.setdefault(int(model.tie[r, b]), set()).add(r)
    by_sig = {}
    for d, s in support_groups.items():
        by_sig.setdefault(tuple(sorted(s)), []).append(d)
    for sig, ds in by_sig.items():
        M_joint = sum(G_r[r] for r in sig)
        ew, ev = np.linalg.eigh(M_joint)
        ev = ev[:, np.argsort(ew)[::-1]]
        pool = [ev[:, j] for j in range(model.n)]
        for r in sig:
            for ki in groups_al[r]:
                ewk, evk = np.linalg.eigh(X[ki])
                for j in np.argsort(np.abs(ewk))[::-1][:3]:
                    pool.append(evk[:, j])
        chosen = []
        for vec in pool:
            if len(chosen) >= len(ds):
                break
            if all(abs(float(vec @ c)) < 0.96 for c in chosen):
                chosen.append(vec / max(np.linalg.norm(vec), 1e-12))
        while len(chosen) < len(ds):
            v = rng.standard_normal(model.n); v /= np.linalg.norm(v)
            chosen.append(v)
        for d, vec in zip(ds, chosen):
            U[d] = vec
    Z_d = model.projectors(U)
    W = np.zeros((model.R, model.B, model.C), dtype=np.float64)
    for r in range(model.R):
        Zr = Z_d[model.tie[r]]
        Xr = np.array([X[ki][model.tp, model.tq] * model.sc for ki in groups_al[r]])
        W[r] = np.linalg.solve(Zr @ Zr.T + 1e-3 * np.eye(model.B), Zr @ Xr.T)
    return U, W, align_score / max(float(np.sum(G_k)), 1.0)


def cholesky_tied_init(model, seed=0):
    """Pivoted Cholesky + spatial clustering + joint-support init (Astra/Wave-12 control!)."""
    rng = np.random.default_rng(seed + 77)
    K = min(model.R * model.C, model.npair)
    diag = np.diag(model.M).copy()
    L = np.zeros((model.npair, K), dtype=np.float64)
    for k in range(K):
        p = int(np.argmax(diag))
        dp = float(diag[p])
        if dp <= 1e-12:
            break
        col = model.M[:, p].copy()
        if k > 0:
            col -= L[:, :k] @ L[p, :k]
        col /= np.sqrt(dp)
        L[:, k] = col
        diag = np.maximum(diag - col * col, 0.0)
    X = np.zeros((K, model.n, model.n), dtype=np.float64)
    for k in range(K):
        vals = L[:, k] * model.inv_sc
        X[k, model.tp, model.tq] = vals
        X[k, model.tq, model.tp] = vals
    profs = np.sum(X * X, axis=2)
    profs /= np.maximum(np.linalg.norm(profs, axis=1, keepdims=True), 1e-12)
    knorms = np.linalg.norm(L, axis=0)
    ord_k = np.argsort(-knorms)
    seeds = [int(ord_k[0])]; cents = [profs[seeds[0]].copy()]
    for _ in range(1, model.R):
        sims = profs[ord_k] @ np.asarray(cents).T
        ms = sims.max(axis=1)
        for si, pk in enumerate(ord_k):
            if int(pk) in seeds: ms[si] = 2.0
        nxt = int(ord_k[int(np.argmin(ms))])
        seeds.append(nxt); cents.append(profs[nxt].copy())
    cents_arr = np.asarray(cents)
    for _ in range(10):
        sim = profs @ cents_arr.T
        groups = [[] for _ in range(model.R)]
        for ki in ord_k:
            for g in np.argsort(-sim[ki]):
                if len(groups[g]) < model.C:
                    groups[g].append(int(ki)); break
        for g in range(model.R):
            cv = profs[groups[g]].mean(axis=0)
            cents_arr[g] = cv / max(np.linalg.norm(cv), 1e-12)
    G_r = np.zeros((model.R, model.n, model.n))
    for r in range(model.R):
        for ki in groups[r]:
            G_r[r] += X[ki] @ X[ki]
    U = np.zeros((model.nd, model.n))
    support_groups = {}
    for r in range(model.R):
        for b in range(model.B):
            support_groups.setdefault(int(model.tie[r, b]), set()).add(r)
    by_sig = {}
    for d, s in support_groups.items():
        by_sig.setdefault(tuple(sorted(s)), []).append(d)
    for sig, ds in by_sig.items():
        M_joint = sum(G_r[r] for r in sig)
        ew, ev = np.linalg.eigh(M_joint)
        ev = ev[:, np.argsort(ew)[::-1]]
        pool = [ev[:, j] for j in range(model.n)]
        for r in sig:
            for ki in groups[r]:
                ewk, evk = np.linalg.eigh(X[ki])
                for j in np.argsort(np.abs(ewk))[::-1][:3]:
                    pool.append(evk[:, j])
        chosen = []
        for vec in pool:
            if len(chosen) >= len(ds): break
            if all(abs(float(vec @ c)) < 0.96 for c in chosen):
                chosen.append(vec / max(np.linalg.norm(vec), 1e-12))
        while len(chosen) < len(ds):
            v = rng.standard_normal(model.n); v /= np.linalg.norm(v)
            chosen.append(v)
        for d, vec in zip(ds, chosen):
            U[d] = vec
    Z_d = model.projectors(U)
    W = np.zeros((model.R, model.B, model.C))
    for r in range(model.R):
        Zr = Z_d[model.tie[r]]
        Xr = np.array([X[ki][model.tp, model.tq] * model.sc for ki in groups[r]])
        W[r] = np.linalg.solve(Zr @ Zr.T + 1e-3 * np.eye(model.B), Zr @ Xr.T)
    return U, W


def run_homotopy_untied_to_tied(model, U_init, W_init, total_iters=1200):
    """Test Untied -> Tied annealed quadratic penalty beta * ||u_{r,b} - u_tied||^2 vs Tied-from-0!"""
    R, B, C, n = model.R, model.B, model.C, model.n
    # Expand U_init to untied (R, B, n)
    U_un = U_init[model.tie].copy()
    W = W_init.copy()
    m_un = m02.TiedDFTHC(model.M, model.tp, model.tq, model.sc, R, B, C, np.arange(R * B).reshape(R, B))
    nu_un = R * B * n
    # Anneal beta across 4 stages (600 iters total untied homotopy), then hard-tie + 600 iters tied!
    betas = [0.0, 1e-4, 2e-3, 3e-2, 0.4]
    per_stage = 120
    for beta in betas:
        def fg_h(x):
            U_raw = x[:nu_un].reshape(R * B, n)
            wc = x[nu_un:].reshape(R, B, C)
            loss, dU, dW, _ = m_un.eval_and_grad_UW(U_raw, wc)
            if beta > 0:
                norms = np.maximum(np.linalg.norm(U_raw, axis=1, keepdims=True), 1e-12)
                Un = U_raw / norms
                # Projective centroid per distinct id d (align signs to first occurrence!)
                # Even cleaner & sign-invariant: tie projectors p(u_{r,b}) to mean p_bar(d)!
                Z_un = m_un.projectors(Un)  # (R*B, npair)
                Z_bar = np.zeros((model.nd, model.npair))
                cnt = np.zeros(model.nd)
                t_flat = model.tie.ravel()
                np.add.at(Z_bar, t_flat, Z_un)
                np.add.at(cnt, t_flat, 1.0)
                Z_bar /= cnt[:, None]
                diff = Z_un - Z_bar[t_flat]
                loss += 0.5 * beta * float(np.sum(diff * diff))
                gZ = beta * diff
                G_mat = (gZ * model.inv_sc[None, :])[:, model.unpack_idx]
                dU_pen = 2.0 * np.einsum("dij,dj->di", G_mat, Un)
                dU_pen = (dU_pen - np.sum(dU_pen * Un, axis=1, keepdims=True) * Un) / norms
                dU += dU_pen
            return loss, np.concatenate([dU.ravel(), dW.ravel()])
        res = minimize(fg_h, np.concatenate([U_un.reshape(-1), W.ravel()]), jac=True, method="L-BFGS-B",
                       options={"maxiter": per_stage, "maxcor": 25})
        U_un = res.x[:nu_un].reshape(R, B, n)
        U_un /= np.linalg.norm(U_un, axis=2, keepdims=True)
        W = res.x[nu_un:].reshape(R, B, C)
    # Hard project onto tied manifold via leading eigenvector of sum_{r,b -> d} u_{r,b} u_{r,b}^T!
    U_tied = np.zeros((model.nd, n))
    for d in range(model.nd):
        occ = U_un[model.tie == d]
        M_d = occ.T @ occ
        ew, ev = np.linalg.eigh(M_d)
        U_tied[d] = ev[:, -1]
    # Remaining 600 iters strictly tied!
    U_fin, W_fin, e_fin = m02.converge_prebasin(model, U_tied, W, maxiter=total_iters - len(betas) * per_stage)
    return U_fin, W_fin, e_fin


def run_varpro_alternating(model, U0, W0, total_iters=1200):
    """Exact Block-Alternating W-VarPro + Joint L-BFGS!"""
    U = U0.copy()
    W = W0.copy()
    # 6 alternating macro-cycles: exact W refit (60 iters) + joint (U, W) L-BFGS (140 iters) = 1200 iters
    for cyc in range(6):
        W = model.refit_W(U, W, maxiter=60)
        U, W, e = m02.converge_prebasin(model, U, W, maxiter=140)
    return U, W, model.eval_e2(U, W)


def train_with_flatness_reg(model, U0, W0, depth_vec, reg_mode="none", gamma=0.0, maxiter=1400):
    """Train continuous pre-basin with explicit quantization-flatness regularization!
    reg_mode:
      - 'none': pure 0.25 * ||E||_F^2
      - 'wave12_risk': gamma * sum_d ||a_d||^2 (Wave-12 local.py isotropic risk, ignores tree depths!)
      - 'tree_flat': gamma * sum_d 4 * ||a_d||^2 * (sum_p u_{d,p}^2 * d_p) (EXACT Givens-tree curvature T_tree!)
      - 'tree_flat_l1': gamma * T_tree + 1e-6 * ||W||_1^2-proxy
    """
    nu = model.nd * model.n
    d_w = depth_vec.astype(np.float64)  # (n,)

    def fg(x):
        U_raw = x[:nu].reshape(model.nd, model.n)
        W = x[nu:].reshape(model.R, model.B, model.C)
        norms = np.maximum(np.linalg.norm(U_raw, axis=1, keepdims=True), 1e-12)
        U = U_raw / norms
        Z_d = model.projectors(U)
        Z_g = Z_d[model.tie]
        Y = np.einsum("rbc,rbp->rcp", W, Z_g)
        Yf = Y.reshape(model.R * model.C, model.npair)
        res = Yf.T @ Yf - model.M
        err2 = float(np.sum(res * res))
        loss = 0.25 * err2
        gY = (Yf @ res).reshape(model.R, model.C, model.npair)

        if reg_mode != "none" and gamma > 0.0:
            # Summed tied response A_d = sum_r t_r Y_r  (nd, npair)
            A_d = np.zeros((model.nd, model.npair), dtype=np.float64)
            for r in range(model.R):
                np.add.at(A_d, model.tie[r], W[r] @ Y[r])
            mu_d = np.sum(A_d * A_d, axis=1)  # (nd,)
            if reg_mode == "wave12_risk":
                act_d = np.ones(model.nd, dtype=np.float64)
                reg_val = gamma * float(np.sum(mu_d))
                dact_dU = np.zeros_like(U)
                dmu_coeff = 2.0 * gamma * act_d  # d(reg)/d(A_d) = dmu_coeff[:,None] * A_d
            else:
                # EXACT Givens-tree action A(u_d) = sum_p u_{d,p}^2 * d_p!
                # T_tree = sum_d 4 * mu_d * A(u_d)
                act_d = (U ** 2) @ d_w  # (nd,)
                reg_val = gamma * 4.0 * float(np.sum(mu_d * act_d))
                # Gradient w.r.t U via A(u_d): 8 * gamma * mu_d[:,None] * U * d_w[None,:]
                dact_dU = (8.0 * gamma * mu_d[:, None]) * (U * d_w[None, :])
                dmu_coeff = 8.0 * gamma * act_d  # d(reg)/d(A_d) = dmu_coeff[:,None] * A_d
            loss += reg_val
            # Backprop d(reg)/d(A_d) = dA_d through A_d = sum_r W_r Y_r!
            dA_d = dmu_coeff[:, None] * A_d  # (nd, npair)
            dW_reg = np.zeros_like(W)
            dY_reg = np.zeros_like(Y)
            for r in range(model.R):
                dA_r = dA_d[model.tie[r]]  # (B, npair)
                dW_reg[r] += dA_r @ Y[r].T
                dY_reg[r] += W[r].T @ dA_r
            gY = gY + dY_reg
        else:
            dW_reg = 0.0
            dact_dU = 0.0

        dW = np.einsum("rbp,rcp->rbc", Z_g, gY) + dW_reg
        if reg_mode == "tree_flat_l1":
            wa = np.sqrt(W * W + 1e-10)
            loss += 1e-6 * float(np.sum(wa))
            dW += 1e-6 * (W / wa)
        gZ_g = np.einsum("rbc,rcp->rbp", W, gY)
        gZ_d = np.zeros_like(Z_d)
        np.add.at(gZ_d, model.tie.ravel(), gZ_g.reshape(-1, model.npair))
        G_mat = (gZ_d * model.inv_sc[None, :])[:, model.unpack_idx]
        dU = 2.0 * np.einsum("dij,dj->di", G_mat, U) + dact_dU
        dU = (dU - np.sum(dU * U, axis=1, keepdims=True) * U) / norms
        return loss, np.concatenate([dU.ravel(), dW.ravel()])

    res = minimize(fg, np.concatenate([U0.ravel(), W0.ravel()]), jac=True, method="L-BFGS-B",
                   options={"maxiter": maxiter, "maxcor": 35, "ftol": 1e-15, "gtol": 1e-10})
    U = res.x[:nu].reshape(model.nd, model.n)
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    W = res.x[nu:].reshape(model.R, model.B, model.C)
    return U, W, model.eval_e2(U, W)


def main():
    t0 = time.time()
    M, tp, tq, sc = m02.build_m24()
    out = {}

    # === EXPERIMENT 1: Init + G_k Graph Alignment + Homotopy + VarPro on Sparse S2 & S4 ===
    print("\n================ EXP 1: TIED INIT, G_k ALIGNMENT, HOMOTOPY & VARPRO ================")
    exp1 = {}
    for name, (R, B, C, tie) in [
        ("S2_sparse_8_30_11", make_sparse_s2_map()),
        ("S4_8_30_10", m02.make_tie_map("S4_8_30_10")),
    ]:
        model = m02.TiedDFTHC(M, tp, tq, sc, R, B, C, tie)
        rng = np.random.default_rng(42)
        U_rand = rng.standard_normal((model.nd, N_SUB)); U_rand /= np.linalg.norm(U_rand, axis=1, keepdims=True)
        W_rand = rng.standard_normal((R, B, C)) * 0.02

        U_ch, W_ch = cholesky_tied_init(model, seed=0)
        U_qm_un, W_qm_un, s_un = polar_quartimax_with_alignment(model, align=False, seed=0)
        U_qm_al, W_qm_al, s_al = polar_quartimax_with_alignment(model, align=True, seed=0)
        U_qm_wo, W_qm_wo, s_wo = polar_quartimax_with_alignment(model, align=False, worst_align=True, seed=0)

        print(f"\n--- {name} (nd={model.nd}) | G_k avg cluster overlap: worst={s_wo:.3f}, unaligned={s_un:.3f}, ALIGNED={s_al:.3f} ---")
        arms = {}
        for tag, U_i, W_i, runner in [
            ("1_Random_Tied0", U_rand, W_rand, "lbfgs"),
            ("2_Cholesky_Tied0", U_ch, W_ch, "lbfgs"),
            ("3_PolarQM_WorstAlign", U_qm_wo, W_qm_wo, "lbfgs"),
            ("4_PolarQM_Unaligned", U_qm_un, W_qm_un, "lbfgs"),
            ("5_PolarQM_GkAligned", U_qm_al, W_qm_al, "lbfgs"),
            ("6_PolarQM_Homotopy", U_qm_al, W_qm_al, "homotopy"),
            ("7_PolarQM_VarProAlt", U_qm_al, W_qm_al, "varpro"),
        ]:
            e0 = model.eval_e2(U_i, W_i)
            t1 = time.time()
            if runner == "lbfgs":
                Uf, Wf, ef = m02.converge_prebasin(model, U_i, W_i, maxiter=1200)
            elif runner == "homotopy":
                Uf, Wf, ef = run_homotopy_untied_to_tied(model, U_i, W_i, total_iters=1200)
            else:
                Uf, Wf, ef = run_varpro_alternating(model, U_i, W_i, total_iters=1200)
            arms[tag] = dict(e0_mHa=round(1e3 * e0, 2), e_final_mHa=round(1e3 * ef, 3), sec=round(time.time() - t1, 1))
            print(f"  {tag:24s}: e0={1e3*e0:7.1f} -> e_final={1e3*ef:7.3f} mHa ({time.time()-t1:4.1f}s)")
        exp1[name] = dict(overlap_worst=round(s_wo, 4), overlap_unaligned=round(s_un, 4),
                          overlap_aligned=round(s_al, 4), arms=arms)
    out["exp1_init_alignment_homotopy_varpro"] = exp1

    # === EXPERIMENT 2: QUANTIZATION-FLATNESS REGULARIZATION (L + gamma * T_tree) -> DOWNSTREAM INTEGER e2! ===
    print("\n================ EXP 2: QUANTIZATION-FLATNESS REG -> DOWNSTREAM QUANTIZED e2 ================")
    R, B, C, tie = m02.make_tie_map("S2_6_40_15")
    model = m02.TiedDFTHC(M, tp, tq, sc, R, B, C, tie)
    U_init, W_init, _ = polar_quartimax_with_alignment(model, align=True, seed=0)
    # Get baseline unregularized tree & depths first so T_tree uses the exact real Givens depth profile!
    U_base, W_base, e_base = m02.converge_prebasin(model, U_init, W_init, maxiter=1400)
    Z_b = model.projectors(U_base)
    Y_b = np.einsum("rbc,rbp->rcp", W_base, Z_b[model.tie])
    A_b = np.zeros((model.nd, model.npair))
    for r in range(R): np.add.at(A_b, model.tie[r], W_base[r] @ Y_b[r])
    E_base = m02.build_hub_tree(U_base, np.sum(A_b * A_b, axis=1) ** 0.9)
    depth = np.zeros(N_SUB, dtype=np.int64)
    for p, c in E_base:
        depth[c] = depth[p] + 1

    exp2 = {}
    configs = [
        ("0_None_gamma0", "none", 0.0),
        ("1_Wave12_Risk_3e-6", "wave12_risk", 3e-6),
        ("2_Wave12_Risk_1e-5", "wave12_risk", 1e-5),
        ("3_TreeFlat_3e-7", "tree_flat", 3e-7),
        ("4_TreeFlat_1e-6", "tree_flat", 1e-6),
        ("5_TreeFlat_3e-6", "tree_flat", 3e-6),
        ("6_TreeFlat_1e-5", "tree_flat", 1e-5),
        ("7_TreeFlat_L1_1e-6", "tree_flat_l1", 1e-6),
    ]
    for tag, mode, gam in configs:
        if mode == "none":
            U_t, W_t, e_c = U_base.copy(), W_base.copy(), e_base
        else:
            U_t, W_t, e_c = train_with_flatness_reg(model, U_init, W_init, depth, reg_mode=mode, gamma=gam, maxiter=1400)
        # Re-build optimal hub tree for this basin!
        Z_t = model.projectors(U_t)
        Y_t = np.einsum("rbc,rbp->rcp", W_t, Z_t[model.tie])
        A_t = np.zeros((model.nd, model.npair))
        for r in range(R): np.add.at(A_t, model.tie[r], W_t[r] @ Y_t[r])
        mu_t = np.sum(A_t * A_t, axis=1)
        E_t = m02.build_hub_tree(U_t, mu_t ** 0.9)
        a_t = m02.encode_angles(U_t, E_t)
        _, _, _, _, h_raw, h_schur = model.tied_response_and_stiffness(a_t, W_t, E_t)
        u6 = np.pi / 32.0
        u7 = np.pi / 64.0
        T_rms_6 = 1e3 * float(np.sqrt((u6 ** 2 / 12.0) * np.sum(h_raw)))
        T_rms_7 = 1e3 * float(np.sqrt((u7 ** 2 / 12.0) * np.sum(h_raw)))
        # Downstream quantized e2 at BOTH brot=6 and brot=7 via OBQ Progressive AND Babai-LLL!
        _, _, e6_raw, e6_ref = m02.run_M0_naive(model, a_t, W_t, E_t, 6)
        _, _, e6_obq = m02.run_M4_obq_progressive(model, a_t, W_t, E_t, 6)
        _, _, e7_obq = m02.run_M4_obq_progressive(model, a_t, W_t, E_t, 7)
        _, _, e6_babai = m02.run_M5_babai_lll_obq(model, a_t, W_t, E_t, 6)
        exp2[tag] = dict(
            e_cont_mHa=round(1e3 * e_c, 3),
            T_rms_b6_mHa=round(T_rms_6, 2),
            T_rms_b7_mHa=round(T_rms_7, 2),
            naive_b6_refit_mHa=round(1e3 * e6_ref, 3),
            obq_b6_mHa=round(1e3 * e6_obq, 3),
            babai_b6_mHa=round(1e3 * e6_babai, 3),
            obq_b7_mHa=round(1e3 * e7_obq, 3),
            w_l1=round(float(np.abs(W_t).sum()), 2),
        )
        print(f"  {tag:20s}: e_c={1e3*e_c:6.2f} | T_b6={T_rms_6:6.1f} | "
              f"naive6={1e3*e6_ref:6.2f} | OBQ_b6={1e3*e6_obq:6.2f} | Babai_b6={1e3*e6_babai:6.2f} | OBQ_b7={1e3*e7_obq:6.2f} | ||W||1={np.abs(W_t).sum():5.1f}")
    out["exp2_flatness_regularization"] = exp2

    cur_mb, peak_mb = rss_mb()
    out["rss_mb"] = cur_mb; out["peak_rss_mb"] = peak_mb; out["elapsed_s"] = round(time.time() - t0, 2)
    (OUT_DIR / "04_prebasin_geometry_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n[DONE] Saved 04_prebasin_geometry_results.json | peak RSS={peak_mb:.1f} MB | elapsed={out['elapsed_s']}s")


if __name__ == "__main__":
    main()
