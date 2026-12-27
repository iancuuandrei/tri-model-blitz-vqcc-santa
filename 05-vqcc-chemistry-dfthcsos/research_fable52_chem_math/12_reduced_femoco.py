"""Converged small-scale laboratory: DF-THC on a sub-active-space of the real FeMoCo tensor.

Take n_sub of the 76 orbitals; the pair block of M_pack restricted to those orbitals is the (shifted) ERI
tensor of that sub-active space -- real FeMoCo Coulomb structure, small enough that every fit below is run
to convergence with several restarts in seconds.  Two questions:

  (L) capacity law:  is e2 ~ kappa / (R B^2) at fixed n_sub when R C is large enough?
  (S) vector sharing: nominal (R, B) with every vector used in r groups (covering design).  Does capacity
      follow the number of DISTINCT covered pair terms (2*pairs + n), the number of distinct vectors, or
      the nominal R B^2?

usage: python 12_reduced_femoco.py [n_sub] [seed] [restarts] [iters]
"""
import itertools
import sys
import time

import fx_common as fx                    # must come first: caps BLAS threads at 2 before numpy loads

import numpy as np
from scipy.optimize import minimize

n_sub = int(sys.argv[1]) if len(sys.argv) > 1 else 28
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
restarts = int(sys.argv[3]) if len(sys.argv) > 3 else 3
iters = int(sys.argv[4]) if len(sys.argv) > 4 else 2500

m_full = fx.build_mpack()
rng0 = np.random.default_rng(seed)
orbs = np.sort(rng0.choice(fx.N, n_sub, replace=False)) if seed else np.arange(n_sub)
pos = {int(o): i for i, o in enumerate(orbs)}
sel = [k for k, (p, q) in enumerate(zip(fx.TRIL_P, fx.TRIL_Q)) if int(p) in pos and int(q) in pos]
m = m_full[np.ix_(sel, sel)].copy()
del m_full
tp = np.array([pos[int(fx.TRIL_P[k])] for k in sel])
tq = np.array([pos[int(fx.TRIL_Q[k])] for k in sel])
sc = np.where(tp == tq, 1.0, np.sqrt(2.0))
npair = len(sel)
idx, idx_t = tp * n_sub + tq, tq * n_sub + tp
m_norm = float(np.linalg.norm(m))
ev = np.linalg.eigvalsh(m)[::-1]
ey = lambda k: float(np.sqrt(np.sum(np.minimum(ev[k:], np.inf) ** 2))) if k < len(ev) else 0.0


def loss_grad(x, R, B, C, tie, nd):
    vd = x[: nd * n_sub].reshape(nd, n_sub)
    w = x[nd * n_sub:].reshape(R, B, C)
    nrm = np.linalg.norm(vd, axis=1, keepdims=True)
    ud = vd / nrm
    uf = ud[tie]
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
    np.add.at(gud, tie, gu)
    gv = (gud - ud * np.sum(gud * ud, axis=1, keepdims=True)) / nrm
    return loss, np.concatenate([gv.ravel(), gw.ravel()])


def fit(R, B, C, tie, tag):
    tie = np.asarray(tie).reshape(-1)
    nd = int(tie.max()) + 1
    best = None
    for rs in range(restarts):
        rng = np.random.default_rng(1000 * rs + 17)
        x0 = np.concatenate([rng.normal(size=nd * n_sub), 0.3 * np.sqrt(m_norm / (R * C)) * rng.normal(size=R * B * C)])
        res = minimize(loss_grad, x0, args=(R, B, C, tie, nd), jac=True, method="L-BFGS-B",
                       options={"maxiter": iters, "maxcor": 40, "ftol": 1e-16, "gtol": 1e-12, "maxfun": int(1.3 * iters)})
        e = float(np.sqrt(max(res.fun, 0.0)))
        if best is None or e < best:
            best = e
    pairs = set()
    for r in range(R):
        ids = np.unique(tie.reshape(R, B)[r])
        pairs.update(itertools.combinations(ids.tolist(), 2))
    return {"tag": tag, "R": R, "B": B, "C": C, "n_distinct": nd, "RB2": R * B * B, "RC": R * C,
            "distinct_terms": 2 * len(pairs) + nd, "e_mHa": 1e3 * best, "e_rel": best / m_norm,
            "ey_floor_RC_mHa": 1e3 * ey(min(R * C, nd))}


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
    """every vector in exactly 3 groups (classes = triples of groups); B = C(R-1,2) * m."""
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
    out = {"n_sub": n_sub, "orbitals": orbs.tolist(), "pairs": npair, "M_norm_Ha": m_norm,
           "ey_floor_mHa": {str(k): 1e3 * ey(k) for k in (20, 40, 60, 80, 100, 120, 160)}, "law": [], "sharing": []}
    print(f"n_sub {n_sub} pairs {npair} ||M|| {m_norm:.4f} Ha  EY floors {out['ey_floor_mHa']}", flush=True)
    b0 = max(10, int(round(1.67 * n_sub / 10.0)) * 10)             # ~ same over-completeness as 127/76, divisible by 10
    cc = lambda R, B: min(B, max(6, int(np.ceil(0.3 * npair / R))))   # R*C ~ 0.3 * pairs  (ample rank)
    law_shapes = [(4, b0), (6, b0), (9, b0), (6, (7 * b0) // 10), (6, (14 * b0) // 10), (3, 2 * b0), (2, 3 * b0)]
    # sharing: nominal (6, B6) with B6 divisible by 5 (pairs design) and by 10 (triples design)
    b6 = b0
    c6 = cc(6, b6)
    tests = [("U(6,B) unshared", 6, b6, unshared(6, b6)),
             ("S2(6,B) every vector in 2 groups", 6, b6, subset2(6, b6)),
             ("S3(6,B) every vector in 3 groups", 6, b6, subset3(6, b6)),
             ("U(3,B) unshared, same #distinct as S2", 3, b6, unshared(3, b6)),
             ("U(2,B) unshared, same #distinct as S3", 2, b6, unshared(2, b6))]
    for tag, R, B, tie in tests:
        r = fit(R, B, cc(R, B) if not tag.startswith("S") else c6, tie, tag)
        r["product_e_RB2"] = r["e_mHa"] * r["RB2"]
        r["product_e_distinct_terms"] = r["e_mHa"] * r["distinct_terms"]
        out["sharing"].append(r)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, f"{time.time() - t0:.0f}s", flush=True)
        fx.dump_json(fx.HERE / "results" / f"12_reduced_n{n_sub}_s{seed}.json", out)
    for R, B in law_shapes:
        r = fit(R, B, cc(R, B), unshared(R, B), f"U({R},{B})")
        r["product_e_RB2"] = r["e_mHa"] * r["RB2"]
        out["law"].append(r)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, f"{time.time() - t0:.0f}s", flush=True)
        fx.dump_json(fx.HERE / "results" / f"12_reduced_n{n_sub}_s{seed}.json", out)


main()
