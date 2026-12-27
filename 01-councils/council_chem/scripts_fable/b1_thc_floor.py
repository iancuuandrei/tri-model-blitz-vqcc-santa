"""Row-budget floor on the REAL tensor: the best ordinary THC error reachable with n distinct two-body rows.

For any shared-frame design with n distinct vectors, every model lies in span{p_i (x) p_j}, so
        e2  >=  e_out(U) = || M - Pi_U M Pi_U ||_F          (Pi_U = projector on the span of the n projectors)
whatever the grouping, masks, ranks and weights.  min_U e_out(U) is therefore a floor for the row budget:
        n = 436  <->  512 rows (9-bit ids),      n = 948  <->  1,024 rows (10-bit ids).
This script minimises e_out^2 directly over the n unit vectors (exact gradient -4 G^-1 Z M Pi M (I - Pi),
L-BFGS), starting from a pivoted selection of trained vectors.  The value it reaches is an UPPER estimate of the
floor (a better optimiser can only lower it); if even this value is far above the 20 mHa gate the budget is dead.

usage: python b1_thc_floor.py n [iters] [source]      source: cold13 (default) | public
RAM: 180 MB (n = 436), 290 MB (n = 948).
"""
import importlib
import sys
import time

import _paths
import fx_common as fx
import numpy as np
from scipy.optimize import minimize

n = int(sys.argv[1])
iters = int(sys.argv[2]) if len(sys.argv) > 2 else 400
source = sys.argv[3] if len(sys.argv) > 3 else "cold13"

m = fx.build_mpack()
m_norm2 = float(np.sum(m * m))
IDX = fx.TRIL_P * fx.N + fx.TRIL_Q
IDX_T = fx.TRIL_Q * fx.N + fx.TRIL_P
evals = [0]


def e_out2_grad(x):
    evals[0] += 1
    v = x.reshape(n, fx.N)
    nrm = np.linalg.norm(v, axis=1, keepdims=True)
    u = v / nrm
    z = u[:, fx.TRIL_P] * u[:, fx.TRIL_Q] * fx.PAIR_SCALE          # (n, 2926)
    g = z @ z.T
    g += 1e-10 * np.trace(g) / n * np.eye(n)
    zm = z @ m
    s = zm @ z.T
    ginv_s = np.linalg.solve(g, s)
    f_in = float(np.sum(ginv_s * ginv_s.T))
    a1 = np.linalg.solve(g, z)
    w1 = np.linalg.solve(g, zm)
    del zm
    w1 -= (w1 @ z.T) @ a1                                          # G^-1 Z M (I - Pi)
    del a1
    gz = -4.0 * (ginv_s @ w1)
    del w1
    full = np.zeros((n, fx.N * fx.N))
    vals = gz / fx.PAIR_SCALE
    full[:, IDX] = vals
    full[:, IDX_T] = vals
    gu = 2.0 * np.matmul(full.reshape(n, fx.N, fx.N), u[:, :, None])[:, :, 0]
    gv = (gu - u * np.sum(gu * u, axis=1, keepdims=True)) / nrm
    return m_norm2 - f_in, gv.ravel()


def pivoted_selection(u, weight, k):
    """Greedy pivoted Cholesky on the weighted Gram of the packed projectors: k well-spread, important rows."""
    s = (u @ u.T) ** 2 * np.outer(weight, weight)
    d = np.diag(s).copy()
    chosen, l = [], np.zeros((k, s.shape[0]))
    for j in range(k):
        i = int(np.argmax(d))
        chosen.append(i)
        l[j] = (s[i] - l[:j].T @ l[:j, i]) / np.sqrt(d[i])
        d -= l[j] ** 2
        d[chosen] = -np.inf
    return np.array(chosen)


if source.startswith("prune:"):                              # pivoted subset of a saved (larger) optimised set
    u_all = np.load(source[6:])
    w_all = np.ones((u_all.shape[0], 1))
    source = "pruned"
elif source.endswith(".npy"):                                # continue from saved vectors
    u_all = np.load(source)
    w_all = np.ones((u_all.shape[0], 1))
    tag = "cont"
elif source == "s9_105":                                     # the trained (9,105,45) screen frames, all 945 vectors
    diag = importlib.import_module("03_checkpoint_diagnostics")
    _e, _f = diag.best_screen("s9_105_45")
    _u, _w = diag.load_ckpt(_f)
    u_all = fx.unit(_u).reshape(-1, fx.N)
    w_all = np.ones((u_all.shape[0], 1))
    assert u_all.shape[0] == n, "use n = 945 with this start"
elif source == "factors":                                    # independent start: rank-one terms of the eigen-matrices of M
    ev, evec = fx.eig_mpack(m)
    ev, evec = ev[::-1], evec[:, ::-1]
    cands, scores = [], []
    for k in range(40):
        full = np.zeros((fx.N, fx.N))
        vals = evec[:, k].astype(np.float64) / fx.PAIR_SCALE
        full[fx.TRIL_P, fx.TRIL_Q] = vals
        full[fx.TRIL_Q, fx.TRIL_P] = vals
        mu, vv = np.linalg.eigh(full)
        for i in range(fx.N):
            cands.append(vv[:, i])
            scores.append(ev[k] * mu[i] ** 2)
    order = np.argsort(scores)[::-1]
    chosen = []
    for i in order:
        if all(abs(float(cands[i] @ c)) < 0.97 for c in chosen[-200:]):
            chosen.append(cands[i])
        if len(chosen) == n:
            break
    u_all = np.array(chosen)
    w_all = np.ones((u_all.shape[0], 1))
elif source == "public":
    zf = np.load(_paths.PUBLIC_COMPARATOR)
    words, edges = np.array(zf["angle_words"]), np.array(zf["tree_edges"])
    u_all = fx.reconstruct_u_vectors(words[fx.N:] / 64.0, edges)
    w_all = np.array(zf["W"]).reshape(u_all.shape[0], -1)
else:
    qt = importlib.import_module("05_quant_theory")
    u3, w3, _ = qt.load_basin("w12_13x127x33")
    u_all, w_all = u3.reshape(-1, fx.N), w3.reshape(u3.shape[0] * u3.shape[1], -1)
weight = np.linalg.norm(w_all, axis=1)
if source.endswith(".npy"):
    sel = np.arange(n)
    source = "continued"
elif source in ("factors", "s9_105"):
    sel = np.arange(n)
else:
    sel = pivoted_selection(fx.unit(u_all), weight / weight.max(), n)
x0 = fx.unit(u_all[sel]).ravel()
f0, _ = e_out2_grad(x0)
t0 = time.time()
print(f"n = {n}: start (pivoted subset of {u_all.shape[0]} trained vectors) e_out = {1e3 * np.sqrt(max(f0, 0)):.3f} mHa", flush=True)
curve = [{"evals": 0, "e_out_mHa": 1e3 * float(np.sqrt(max(f0, 0)))}]
x = x0
chunk = 100
done = 0
while done < iters:
    res = minimize(e_out2_grad, x, jac=True, method="L-BFGS-B",
                   options={"maxiter": chunk, "maxcor": 12, "ftol": 1e-15, "gtol": 1e-12, "maxfun": int(1.3 * chunk)})
    x = res.x
    done += chunk
    curve.append({"evals": evals[0], "iters": done, "e_out_mHa": 1e3 * float(np.sqrt(max(res.fun, 0))), "seconds": time.time() - t0})
    print(curve[-1], flush=True)
    fx.dump_json(_paths.RESULTS / f"b1_thc_floor_n{n}_{source}.json",
                 {"n_distinct_two_body_rows": n, "rows_total": n + fx.N, "source": source, "curve": curve,
                  "note": "upper estimate of min_U e_out(U); every shared-frame design with these n rows has e2 >= e_out(U) of its own vectors"})
np.save(_paths.RESULTS / f"b1_thc_floor_n{n}_{source}_vectors.npy", fx.unit(x.reshape(n, fx.N)))
