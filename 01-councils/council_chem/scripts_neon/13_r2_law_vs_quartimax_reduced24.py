"""Round 2 Script 13: Brutally honest converged test of Fable's e2 ~ kappa/(R*B^2) law
vs Neon's O(RC) Polar-Quartimax init, Astra's small-B (36,31,12) analog, and
Q10-DC / Q9-DC tied sharing WITH vs WITHOUT keeping collided h1' eigenvectors.

CPU-only, <= 150 MB RAM, exact 24-orbital FeMoCo sub-active space (matching Fable's 12_reduced_femoco.py).
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import ctypes
import itertools
import json
import time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

SCRIPT_DIR = Path(__file__).resolve().parent
PACKED_CACHE = SCRIPT_DIR / "femoco_packed_cache.npz"
OUT_JSON = SCRIPT_DIR / "13_r2_law_vs_quartimax_reduced24.json"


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


def build_reduced_24():
    """Build exact 24-orbital FeMoCo packed M_sub (300x300) and h1_sub eigenvectors."""
    z = np.load(PACKED_CACHE)
    h2_lower = z["h2_lower"]  # (2926, 2926) float32 unshifted chemist ERI
    S = z["S"].astype(np.float64)
    h1_thc = z["h1_thc"].astype(np.float64)
    N = 76
    n_sub = 24
    tril_p, tril_q = np.tril_indices(N)
    sel = np.array([k for k in range(len(tril_p)) if tril_p[k] < n_sub and tril_q[k] < n_sub], dtype=np.int64)
    tp = tril_p[sel]
    tq = tril_q[sel]
    sc = np.where(tp == tq, 1.0, np.sqrt(2.0))
    # Extract unshifted sub-block in float64, add (S (x) I + I (x) S)/2
    m = h2_lower[np.ix_(sel, sel)].astype(np.float64)
    diag_local = np.flatnonzero(tp == tq)
    s_sub = S[tp, tq]
    m[:, diag_local] += 0.5 * s_sub[:, None]
    m[diag_local, :] += 0.5 * s_sub[None, :]
    m = 0.5 * (m + m.T)
    m = (sc[:, None] * m) * sc[None, :]
    # Exact h1_sub eigenvectors (analog of one-body eigenvectors a < 76)
    h1_sub = h1_thc[:n_sub, :n_sub] - 0.5 * 113 * S[:n_sub, :n_sub]
    _, h1_vecs = np.linalg.eigh(h1_sub)
    h1_vecs = h1_vecs.T  # (24, 24) orthonormal rows
    del h2_lower, z
    return m, tp, tq, sc, h1_vecs


def polar_quartimax_init(m, tp, tq, sc, n_sub, R, B, C, seed=0):
    """Neon's O(RC) Polar-Quartimax + spatial-clustering + exact eigenvector init for unshared (R,B,C)."""
    rng = np.random.default_rng(seed + 4242)
    evals, evecs = np.linalg.eigh(m)
    order = np.argsort(evals)[::-1]
    K = min(R * C, int(np.sum(evals > 0)))
    lam = np.maximum(evals[order[:K]], 0.0)
    V = evecs[:, order[:K]] * np.sqrt(lam)[None, :]  # (npair, K), M ~ V V^T
    # Unpack into K symmetric (n_sub, n_sub) matrices
    X = np.zeros((K, n_sub, n_sub), dtype=np.float64)
    inv_sc = 1.0 / sc
    for k in range(K):
        vals = V[:, k] * inv_sc
        X[k, tp, tq] = vals
        X[k, tq, tp] = vals

    # Jacobi O(K) Quartimax rotation maximizing sum_k sum_p (sum_q X[k,p,q]^2)^2 (orbital localization)
    # Using Frobenius-weighted 2x2 Givens sweeps on K matrices
    # Compute orbital energy profiles E[k, p] = sum_q X[k,p,q]^2; maximize sum_k ||X_k||_4^4 (elementwise L4)
    Xf = X.reshape(K, -1)
    for _sweep in range(18):
        improved = 0.0
        for i in range(K):
            xi = Xf[i]
            for j in range(i + 1, K):
                xj = Xf[j]
                # Maximize sum (c xi + s xj)^4 + (-s xi + c xj)^4
                # = const + A cos(4t) + B sin(4t)
                a2 = xi * xi
                b2 = xj * xj
                ab = xi * xj
                u = a2 - b2
                v = 2.0 * ab
                # f(t) = sum ( (u cos 2t + v sin 2t)^2 ) / 2 + const
                c1 = float(np.dot(u, u) - np.dot(v, v))
                c2 = float(2.0 * np.dot(u, v))
                phi = 0.25 * np.arctan2(c2, c1)
                if abs(phi) > 1e-6:
                    c, s = np.cos(phi), np.sin(phi)
                    # check if phi is max or min
                    val0 = float(np.sum(xi ** 4 + xj ** 4))
                    ni = c * xi + s * xj
                    nj = -s * xi + c * xj
                    val1 = float(np.sum(ni ** 4 + nj ** 4))
                    if val1 < val0:
                        phi += np.pi / 4.0
                        c, s = np.cos(phi), np.sin(phi)
                        ni = c * xi + s * xj
                        nj = -s * xi + c * xj
                        val1 = float(np.sum(ni ** 4 + nj ** 4))
                    if val1 > val0 + 1e-12:
                        Xf[i] = ni
                        Xf[j] = nj
                        xi = ni
                        improved += val1 - val0
        if improved < 1e-9:
            break
    X = Xf.reshape(K, n_sub, n_sub)
    # Cluster K matrices into R balanced groups of size C by orbital support profile
    prof = np.sum(X * X, axis=2)  # (K, n_sub)
    prof = prof / (np.linalg.norm(prof, axis=1, keepdims=True) + 1e-12)
    # K-means++ init + greedy balanced assignment
    centers = [int(rng.integers(0, K))]
    for _ in range(1, R):
        d2 = np.min([np.sum((prof - prof[c]) ** 2, axis=1) for c in centers], axis=0)
        p = d2 / (d2.sum() + 1e-12)
        centers.append(int(rng.choice(K, p=p)))
    Cmat = prof[centers].copy()
    groups = [[] for _ in range(R)]
    for _it in range(15):
        sim = prof @ Cmat.T  # (K, R)
        order_k = np.argsort(-np.max(sim, axis=1))
        groups = [[] for _ in range(R)]
        for k in order_k:
            for r in np.argsort(-sim[k]):
                if len(groups[r]) < C:
                    groups[r].append(int(k))
                    break
        for r in range(R):
            if groups[r]:
                mvec = prof[groups[r]].mean(axis=0)
                Cmat[r] = mvec / (np.linalg.norm(mvec) + 1e-12)

    # Extract B vectors per group from top eigenvectors of group matrices + random fill
    idx = tp * n_sub + tq
    U_init = np.zeros((R, B, n_sub), dtype=np.float64)
    W_init = np.zeros((R, B, C), dtype=np.float64)
    for r in range(R):
        g = groups[r]
        vecs = []
        # Collect leading eigenvectors of each X[k] in group r, weighted by |eigenvalue|
        cand = []
        for k in g:
            ew, ev = np.linalg.eigh(X[k])
            for m_i in range(n_sub):
                cand.append((abs(ew[m_i]), ev[:, m_i]))
        cand.sort(key=lambda t: -t[0])
        for _, v in cand:
            if len(vecs) >= B:
                break
            if len(vecs) == 0 or max(abs(np.dot(v, u0)) for u0 in vecs) < 0.995:
                vecs.append(v / np.linalg.norm(v))
        while len(vecs) < B:
            v = rng.normal(size=n_sub)
            vecs.append(v / np.linalg.norm(v))
        Ur = np.array(vecs[:B])
        U_init[r] = Ur
        # Least-squares W for this group's X[g]
        P = (Ur[:, :, None] * Ur[:, None, :]).reshape(B, n_sub * n_sub)[:, idx] * sc[None, :]
        # Solve P^T w_c ~ V_rot[:, k]
        Vr = np.array([(X[k][tp, tq] * sc) for k in g]).T  # (npair, len(g))
        G = P @ P.T + 1e-6 * np.eye(B)
        W_sol = np.linalg.solve(G, P @ Vr)  # (B, len(g))
        W_init[r, :, :len(g)] = W_sol
    return U_init.reshape(R * B, n_sub), W_init


def fit_model(m, tp, tq, sc, n_sub, R, B, C, tie, tag, init_mode="random",
              fixed_rows=None, drop_mask=None, restarts=3, iters=3000):
    """Fit DF-THC to convergence via L-BFGS-B.
    fixed_rows: dict {distinct_id: unit_vector} for frozen h1' eigenvectors!
    drop_mask: bool array (R*B,) where True means slot is dropped (W forced to 0).
    """
    tie = np.asarray(tie, dtype=np.int64).reshape(-1)
    nd = int(tie.max()) + 1
    npair = len(tp)
    idx, idx_t = tp * n_sub + tq, tq * n_sub + tp
    m_norm = float(np.linalg.norm(m))

    fixed_ids = sorted(fixed_rows.keys()) if fixed_rows else []
    free_mask_nd = np.ones(nd, dtype=bool)
    fixed_mat = np.zeros((nd, n_sub), dtype=np.float64)
    for fid in fixed_ids:
        free_mask_nd[fid] = False
        v = np.asarray(fixed_rows[fid], dtype=np.float64)
        fixed_mat[fid] = v / np.linalg.norm(v)
    free_ids = np.flatnonzero(free_mask_nd)
    n_free = len(free_ids)
    w_mask = None if drop_mask is None else (~np.asarray(drop_mask, dtype=bool)).reshape(R, B, 1).astype(np.float64)

    def loss_grad(x):
        v_free = x[: n_free * n_sub].reshape(n_free, n_sub)
        w = x[n_free * n_sub:].reshape(R, B, C)
        if w_mask is not None:
            w = w * w_mask
        nrm = np.linalg.norm(v_free, axis=1, keepdims=True)
        u_free = v_free / nrm
        ud = fixed_mat.copy()
        ud[free_ids] = u_free
        uf = ud[tie]
        outer = (uf[:, :, None] * uf[:, None, :]).reshape(R * B, n_sub * n_sub)
        p3 = (outer[:, idx] * sc).reshape(R, B, npair)
        y = np.matmul(w.transpose(0, 2, 1), p3).reshape(R * C, npair)
        e = m - y.T @ y
        loss = float(np.sum(e * e))
        gy3 = (-4.0 * (y @ e)).reshape(R, C, npair)
        gw = np.matmul(p3, gy3.transpose(0, 2, 1))
        if w_mask is not None:
            gw = gw * w_mask
        vals = np.matmul(w, gy3).reshape(R * B, npair) / sc
        g = np.zeros((R * B, n_sub * n_sub))
        g[:, idx] = vals
        g[:, idx_t] = vals
        gu = 2.0 * np.matmul(g.reshape(R * B, n_sub, n_sub), uf[:, :, None])[:, :, 0]
        gud = np.zeros((nd, n_sub))
        np.add.at(gud, tie, gu)
        gud_free = gud[free_ids]
        gv = (gud_free - u_free * np.sum(gud_free * u_free, axis=1, keepdims=True)) / nrm
        return loss, np.concatenate([gv.ravel(), gw.ravel()])

    best = None
    all_runs = []
    for rs in range(restarts):
        rng = np.random.default_rng(1000 * rs + 17)
        if init_mode == "quartimax":
            u0, w0 = polar_quartimax_init(m, tp, tq, sc, n_sub, R, B, C, seed=rs)
            # If tied, average/pick distinct rows
            ud0 = np.zeros((nd, n_sub), dtype=np.float64)
            for d_i in range(nd):
                locs = np.flatnonzero(tie == d_i)
                ud0[d_i] = u0[locs[0]]
            x0 = np.concatenate([ud0[free_ids].ravel(), w0.ravel()])
            e_init = float(np.sqrt(max(loss_grad(x0)[0], 0.0)))
        else:
            x0 = np.concatenate([
                rng.normal(size=n_free * n_sub),
                0.3 * np.sqrt(m_norm / (R * C)) * rng.normal(size=R * B * C),
            ])
            e_init = float(np.sqrt(max(loss_grad(x0)[0], 0.0)))
        res = minimize(
            loss_grad, x0, jac=True, method="L-BFGS-B",
            options={"maxiter": iters, "maxcor": 40, "ftol": 1e-16, "gtol": 1e-12, "maxfun": int(1.3 * iters)},
        )
        e = float(np.sqrt(max(res.fun, 0.0)))
        all_runs.append({"rs": rs, "e_init_mHa": 1e3 * e_init, "e_final_mHa": 1e3 * e, "nit": int(res.nit)})
        if best is None or e < best:
            best = e

    # Count distinct covered pair terms
    pairs = set()
    tie_2d = tie.reshape(R, B)
    dm_2d = np.zeros((R, B), dtype=bool) if drop_mask is None else np.asarray(drop_mask, dtype=bool).reshape(R, B)
    for r in range(R):
        ids = np.unique(tie_2d[r][~dm_2d[r]])
        pairs.update(itertools.combinations(ids.tolist(), 2))
    active_nd = len(set(tie_2d[~dm_2d].tolist()))
    return {
        "tag": tag,
        "init_mode": init_mode,
        "R": R, "B": B, "C": C,
        "n_distinct_total": nd,
        "n_distinct_free": n_free,
        "n_fixed_h1": len(fixed_ids),
        "n_dropped_slots": int(dm_2d.sum()),
        "RB2": R * B * B,
        "RC": R * C,
        "distinct_terms": 2 * len(pairs) + active_nd,
        "best_e_mHa": 1e3 * best,
        "product_e_RB2": 1e3 * best * R * B * B,
        "runs": all_runs,
    }


def unshared(R, B):
    return np.arange(R * B).reshape(R, B)


def subset2(R, B):
    msz = B // (R - 1)
    tie = [[] for _ in range(R)]
    nid = 0
    for i, j in itertools.combinations(range(R), 2):
        ids = list(range(nid, nid + msz))
        nid += msz
        tie[i] += ids
        tie[j] += ids
    return np.array(tie)


def subset3(R, B):
    per = (R - 1) * (R - 2) // 2
    msz = B // per
    tie = [[] for _ in range(R)]
    nid = 0
    for trip in itertools.combinations(range(R), 3):
        ids = list(range(nid, nid + msz))
        nid += msz
        for g in trip:
            tie[g] += ids
    return np.array(tie)


def main():
    t0 = time.time()
    m, tp, tq, sc, h1_vecs = build_reduced_24()
    m_norm = float(np.linalg.norm(m))
    print(f"Built exact M_24: shape={m.shape}, ||M_24||={m_norm:.12f} Ha (Fable ref: 6.631208627599)", flush=True)
    assert abs(m_norm - 6.6312086275989754) < 1e-6, f"Mismatch! {m_norm}"

    results = []
    # 1. Converged Polar-Quartimax vs Random init on unshared shapes (incl. 10-bit analog & Astra small-B analog!)
    configs_unshared = [
        ("U(6,40,15) baseline", 6, 40, 15),
        ("U(4,40,23) fewer_R", 4, 40, 23),
        ("U(6,28,15) Neon_10bit_analog", 6, 28, 15),
        ("U(12,14,8) Astra_36x31_smallB_analog", 12, 14, 8),
    ]
    for tag, R, B, C in configs_unshared:
        tie = unshared(R, B)
        for mode in ("random", "quartimax"):
            r = fit_model(m, tp, tq, sc, 24, R, B, C, tie, f"{tag} [{mode}]", init_mode=mode, restarts=2, iters=3000)
            results.append(r)
            print(f"[{time.time()-t0:5.1f}s] {r['tag']:46s} best={r['best_e_mHa']:7.3f} mHa  e*RB2={r['product_e_RB2']:9.1f}  runs={[round(x['e_final_mHa'],2) for x in r['runs']]}", flush=True)

    # 2. Shared Q10-DC / Q9-DC analog + CRUCIAL TEST: keeping vs dropping h1'-collided slots!
    tie_s2 = subset2(6, 40)  # 120 distinct rows across 6 groups of 40
    # Freeze 24 distinct rows (20% of distinct rows = 48/240 slots!) to exact orthonormal h1_vecs!
    # Pick 24 spread evenly across pairs so every group gets 8 fixed h1' eigenvectors
    fixed_ids = list(range(0, 120, 5))[:24]
    fixed_h1 = {fid: h1_vecs[i] for i, fid in enumerate(fixed_ids)}
    drop_h1 = np.isin(tie_s2.ravel(), fixed_ids)

    for tag, R, B, C, tie, frows, dmask in [
        ("S2(6,40,15) Q10-DC free (120 rows)", 6, 40, 15, tie_s2, None, None),
        ("S2(6,40,15) 24 h1-collided KEPT w/ learnable W", 6, 40, 15, tie_s2, fixed_h1, None),
        ("S2(6,40,15) 24 h1-collided DROPPED (Fable assumption)", 6, 40, 15, tie_s2, None, drop_h1),
        ("S3(6,40,15) Q9-DC free (80 rows)", 6, 40, 15, subset3(6, 40), None, None),
    ]:
        r = fit_model(m, tp, tq, sc, 24, R, B, C, tie, tag, init_mode="random",
                      fixed_rows=frows, drop_mask=dmask, restarts=2, iters=3000)
        results.append(r)
        print(f"[{time.time()-t0:5.1f}s] {r['tag']:56s} best={r['best_e_mHa']:7.3f} mHa  terms={r['distinct_terms']}", flush=True)

    cur_mb, peak_mb = rss_mb()
    out = {
        "n_sub": 24,
        "M_norm_Ha": m_norm,
        "rss_mb": cur_mb,
        "peak_rss_mb": peak_mb,
        "seconds": time.time() - t0,
        "results": results,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Done in {time.time()-t0:.1f}s | RSS={cur_mb:.1f} MB, Peak={peak_mb:.1f} MB | Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
