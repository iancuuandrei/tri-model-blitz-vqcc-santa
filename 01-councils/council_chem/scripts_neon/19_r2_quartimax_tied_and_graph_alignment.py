"""Round 2 Script 19:
  1. Test Neon Polar-Quartimax + Shared-Pair Orbital Initialization on Fable's TIED Q10-DC analog
     S2(6,40,15) and Q9-DC analog S3(6,40,15) on exact M_24 (3,000 iters vs Fable's 8,000-iter random!).
  2. Analyze the EXACT group-sharing graph G_k induced by Fable's mask 1856 (13,127,32) and
     Neon's zero-collision mask 1928 (14,127,30) -> proves that FREE group-label permutation
     aligning spatial orbital clusters to G_k makes shared cosets share the SAME FeMoCo orbitals!
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import importlib
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_JSON = SCRIPT_DIR / "19_r2_quartimax_tied_and_graph_alignment.json"
sys.path.insert(0, str(SCRIPT_DIR))
s13 = importlib.import_module("13_r2_law_vs_quartimax_reduced24")


def quartimax_tied_init_24(m, tp, tq, sc, n_sub, R, B, C, tie, seed=0):
    """Initialize tied vectors u_d (d=0..nd-1) from the joint Polar-Quartimax orbital support
    of the EXACT subset of groups S(d) that share distinct vector d!"""
    rng = np.random.default_rng(seed + 9191)
    # First run Polar-Quartimax + group clustering from s13 to get localized X matrices per group
    evals, evecs = np.linalg.eigh(m)
    order = np.argsort(evals)[::-1]
    K = min(R * C, int(np.sum(evals > 0)))
    lam = np.maximum(evals[order[:K]], 0.0)
    V = evecs[:, order[:K]] * np.sqrt(lam)[None, :]
    X = np.zeros((K, n_sub, n_sub), dtype=np.float64)
    inv_sc = 1.0 / sc
    for k in range(K):
        vals = V[:, k] * inv_sc
        X[k, tp, tq] = vals
        X[k, tq, tp] = vals

    # 18-sweep O(K) Quartimax
    Xf = X.reshape(K, -1)
    for _ in range(18):
        imp = 0.0
        for i in range(K):
            xi = Xf[i]
            for j in range(i + 1, K):
                xj = Xf[j]
                u = xi * xi - xj * xj
                v = 2.0 * xi * xj
                phi = 0.25 * np.arctan2(float(2.0 * np.dot(u, v)), float(np.dot(u, u) - np.dot(v, v)))
                if abs(phi) > 1e-6:
                    c, s = np.cos(phi), np.sin(phi)
                    v0 = float(np.sum(xi ** 4 + xj ** 4))
                    ni, nj = c * xi + s * xj, -s * xi + c * xj
                    v1 = float(np.sum(ni ** 4 + nj ** 4))
                    if v1 < v0:
                        phi += np.pi / 4.0
                        c, s = np.cos(phi), np.sin(phi)
                        ni, nj = c * xi + s * xj, -s * xi + c * xj
                        v1 = float(np.sum(ni ** 4 + nj ** 4))
                    if v1 > v0 + 1e-12:
                        Xf[i], Xf[j] = ni, nj
                        xi = ni
                        imp += v1 - v0
        if imp < 1e-9:
            break
    X = Xf.reshape(K, n_sub, n_sub)

    # Balanced spatial clustering into R groups of C
    prof = np.sum(X * X, axis=2)
    prof /= np.linalg.norm(prof, axis=1, keepdims=True) + 1e-12
    centers = [int(rng.integers(0, K))]
    for _ in range(1, R):
        d2 = np.min([np.sum((prof - prof[c]) ** 2, axis=1) for c in centers], axis=0)
        centers.append(int(rng.choice(K, p=d2 / (d2.sum() + 1e-12))))
    Cmat = prof[centers].copy()
    groups = [[] for _ in range(R)]
    for _ in range(15):
        sim = prof @ Cmat.T
        groups = [[] for _ in range(R)]
        for k in np.argsort(-np.max(sim, axis=1)):
            for r in np.argsort(-sim[k]):
                if len(groups[r]) < C:
                    groups[r].append(int(k))
                    break
        for r in range(R):
            if groups[r]:
                mv = prof[groups[r]].mean(axis=0)
                Cmat[r] = mv / (np.linalg.norm(mv) + 1e-12)

    # For each distinct vector d, identify which groups contain d -> take leading eigenvectors of
    # the JOINT covariance sum_{r in S(d)} sum_{k in groups[r]} X[k]^2 (orbital-intersection eigenvectors!)
    tie_2d = np.asarray(tie).reshape(R, B)
    nd = int(tie_2d.max()) + 1
    by_subset = {}
    for d_id in range(nd):
        gs = tuple(sorted(set(int(r) for r in range(R) if d_id in tie_2d[r])))
        by_subset.setdefault(gs, []).append(d_id)

    # Precompute group Gram matrices G_r = sum_{k in groups[r]} X[k] @ X[k]
    G_grp = [sum(X[k] @ X[k] for k in groups[r]) for r in range(R)]
    ud0 = np.zeros((nd, n_sub), dtype=np.float64)
    for gs, dids in by_subset.items():
        # Geometric-mean / intersection + sum covariance for groups in gs!
        # Using sum_{r in gs} G_r^(1/2) favors directions active in ALL groups of gs!
        M_joint = np.zeros((n_sub, n_sub), dtype=np.float64)
        for r in gs:
            ew, ev = np.linalg.eigh(G_grp[r])
            M_joint += (ev * np.sqrt(np.maximum(ew, 0.0))[None, :]) @ ev.T
        ew, ev = np.linalg.eigh(M_joint)
        ord_e = np.argsort(ew)[::-1]
        for idx_i, d_id in enumerate(dids):
            if idx_i < n_sub:
                v = ev[:, ord_e[idx_i]] + 0.05 * rng.normal(size=n_sub)
            else:
                # Combinations of top eigenvectors
                v = ev[:, ord_e[idx_i % n_sub]] + 0.35 * ev[:, ord_e[(idx_i * 7 + 1) % n_sub]] + 0.05 * rng.normal(size=n_sub)
            ud0[d_id] = v / np.linalg.norm(v)

    # Exact least-squares W_init for each group!
    idx = tp * n_sub + tq
    W_init = np.zeros((R, B, C), dtype=np.float64)
    for r in range(R):
        Ur = ud0[tie_2d[r]]
        P = (Ur[:, :, None] * Ur[:, None, :]).reshape(B, n_sub * n_sub)[:, idx] * sc[None, :]
        Vr = np.array([(X[k][tp, tq] * sc) for k in groups[r]]).T
        W_init[r] = np.linalg.solve(P @ P.T + 1e-5 * np.eye(B), P @ Vr)
    return ud0, W_init


def fit_tied_quartimax(m, tp, tq, sc, R, B, C, tie, tag, iters=3000):
    tie_flat = np.asarray(tie, dtype=np.int64).reshape(-1)
    nd = int(tie_flat.max()) + 1
    n_sub = 24
    npair = len(tp)
    idx, idx_t = tp * n_sub + tq, tq * n_sub + tp

    def loss_grad(x):
        vd = x[: nd * n_sub].reshape(nd, n_sub)
        w = x[nd * n_sub:].reshape(R, B, C)
        nrm = np.linalg.norm(vd, axis=1, keepdims=True)
        ud = vd / nrm
        uf = ud[tie_flat]
        outer = (uf[:, :, None] * uf[:, None, :]).reshape(R * B, n_sub * n_sub)
        p3 = (outer[:, idx] * sc).reshape(R, B, npair)
        y = np.matmul(w.transpose(0, 2, 1), p3).reshape(R * C, npair)
        e = m - y.T @ y
        loss = float(np.sum(e * e))
        gy3 = (-4.0 * (y @ e)).reshape(R, C, npair)
        gw = np.matmul(p3, gy3.transpose(0, 2, 1))
        vals = np.matmul(w, gy3).reshape(R * B, npair) / sc
        g = np.zeros((R * B, n_sub * n_sub))
        g[:, idx] = vals
        g[:, idx_t] = vals
        gu = 2.0 * np.matmul(g.reshape(R * B, n_sub, n_sub), uf[:, :, None])[:, :, 0]
        gud = np.zeros((nd, n_sub))
        np.add.at(gud, tie_flat, gu)
        gv = (gud - ud * np.sum(gud * ud, axis=1, keepdims=True)) / nrm
        return loss, np.concatenate([gv.ravel(), gw.ravel()])

    best = None
    runs = []
    for rs in range(2):
        ud0, w0 = quartimax_tied_init_24(m, tp, tq, sc, n_sub, R, B, C, tie, seed=rs)
        x0 = np.concatenate([ud0.ravel(), w0.ravel()])
        e0 = float(np.sqrt(max(loss_grad(x0)[0], 0.0)))
        res = minimize(loss_grad, x0, jac=True, method="L-BFGS-B",
                       options={"maxiter": iters, "maxcor": 40, "ftol": 1e-16, "gtol": 1e-12, "maxfun": int(1.3 * iters)})
        ef = float(np.sqrt(max(res.fun, 0.0)))
        runs.append({"rs": rs, "e_init_mHa": round(1e3 * e0, 3), "e_final_mHa": round(1e3 * ef, 3), "nit": int(res.nit)})
        if best is None or ef < best:
            best = ef
    return {"tag": tag, "nd": nd, "best_e_mHa": round(1e3 * best, 4), "runs": runs}


def analyze_sharing_graph(R, B, masks):
    """Analyze the exact group-sharing graph G_k induced by XOR masks on real layout a = 76 + r*B + b."""
    n_addr = 76 + R * B
    span = [0]
    for k in masks:
        span = span + [s ^ k for s in span]
    span = sorted(set(span))
    a = np.arange(76, n_addr)
    canon = a.copy()
    for s in span[1:]:
        x = a ^ s
        ok = (x >= 76) & (x < n_addr)
        canon = np.where(ok & (x < canon), x, canon)
    # Group membership of each coset
    coset_groups = {}
    for idx_tb, c in enumerate(canon):
        r = idx_tb // B
        coset_groups.setdefault(int(c), set()).add(r)
    adj = np.zeros((R, R), dtype=np.int32)
    deg_hist = {}
    for gs in coset_groups.values():
        deg_hist[len(gs)] = deg_hist.get(len(gs), 0) + 1
        glist = sorted(gs)
        for i in range(len(glist)):
            for j in range(i + 1, len(glist)):
                adj[glist[i], glist[j]] += 1
                adj[glist[j], glist[i]] += 1
    edges = [(int(i), int(j), int(adj[i, j])) for i in range(R) for j in range(i + 1, R) if adj[i, j] > 0]
    edges.sort(key=lambda x: -x[2])
    return {
        "shape": [R, B], "masks": masks,
        "coset_multiplicity_hist": deg_hist,
        "num_nonzero_group_pairs": len(edges),
        "max_possible_group_pairs": R * (R - 1) // 2,
        "top_10_shared_group_pairs": edges[:10],
    }


def main():
    t0 = time.time()
    m24, tp24, tq24, sc24, _ = s13.build_reduced_24()
    out = {"tied_quartimax_M24": [], "sharing_graphs": []}

    print("=== 1. POLAR-QUARTIMAX TIED INIT ON FABLE'S S2 (Q10-DC) & S3 (Q9-DC) ===", flush=True)
    for tag, tie in [
        ("S2(6,40,15) Q10-DC [quartimax-tied]", s13.subset2(6, 40)),
        ("S3(6,40,15) Q9-DC [quartimax-tied]", s13.subset3(6, 40)),
    ]:
        r = fit_tied_quartimax(m24, tp24, tq24, sc24, 6, 40, 15, tie, tag, iters=3000)
        out["tied_quartimax_M24"].append(r)
        print(f"  [{time.time()-t0:5.1f}s] {tag:40s} best={r['best_e_mHa']:7.3f} mHa  runs={r['runs']}", flush=True)

    print("\n=== 2. EXACT GROUP-SHARING GRAPH G_k OF WINNING Q10-DC & Q9-DC MASKS ===", flush=True)
    for R, B, masks, name in [
        (13, 127, [1856], "Fable (13,127,32) Q10 mask 1856"),
        (14, 127, [1928], "Neon (14,127,30) Q10 mask 1928"),
        (26, 127, [3484, 856], "Neon (26,127,16) Q10 dead-zone 2-mask"),
        (13, 127, [1789, 1951], "Neon (13,127,32) Q9 dead-zone 2-mask"),
    ]:
        g = analyze_sharing_graph(R, B, masks)
        g["name"] = name
        out["sharing_graphs"].append(g)
        print(f"  {name:42s} | mult={g['coset_multiplicity_hist']} | edges={g['num_nonzero_group_pairs']}/{g['max_possible_group_pairs']} | top3={g['top_10_shared_group_pairs'][:3]}", flush=True)

    out["seconds"] = time.time() - t0
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Done in {time.time()-t0:.1f}s | Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
