"""Real-scale test of vector sharing on a trained basin: tie near-parallel vectors of DIFFERENT groups.

Step 1 (natural sharability): for every two-body vector, the largest |cos| to a vector of another group.
Step 2 (tie): greedily tie the m most parallel cross-group pairs (each vector tied at most `mult-1` times,
        never two slots of one group), replace each class by its sign-aligned mean direction.
Step 3 (exact weights): rank-C block-coordinate re-solve for the tied frames (no frame motion).
Step 4 (polish): tied L-BFGS on (distinct vectors, weights) + exact weight step.

Reports e2 against the number of DISTINCT rows the ANGLE loader would have to produce.

usage: python 09_tie_basin.py basin m1,m2,... [polish_iters] [mult]
   basin: guarded_relaxed | w12_13x127x33 | @name=path(.npz with V/W or U/W)
"""
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np

import fx_common as fx
import fx_train
from fx_frame import Frames

qt = importlib.import_module("05_quant_theory")
diag = importlib.import_module("03_checkpoint_diagnostics")


def similarity_stats(u):
    R, B, _ = u.shape
    uf = u.reshape(R * B, fx.N)
    g = np.abs(uf @ uf.T)
    grp = np.repeat(np.arange(R), B)
    same = grp[:, None] == grp[None, :]
    cross = np.where(same, 0.0, g)
    best = cross.max(axis=1)
    within = np.where(same, g, 0.0)
    np.fill_diagonal(within, 0.0)
    out = {"cross_group_best_cos_quantiles": {str(q): float(np.quantile(best, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)},
           "count_best_cos_ge": {str(t): int((best >= t).sum()) for t in (0.5, 0.7, 0.8, 0.9, 0.95, 0.99)},
           "within_group_best_cos_median": float(np.median(within.max(axis=1)))}
    return out, cross, grp


def tie_pairs(cross, grp, m, mult=2):
    """Greedy: tie the m most parallel cross-group pairs into classes of size <= mult (distinct groups)."""
    n = cross.shape[0]
    iu, ju = np.triu_indices(n, 1)
    vals = cross[iu, ju]
    order = np.argsort(vals)[::-1]
    cls = np.arange(n)                       # class representative
    members = {i: [i] for i in range(n)}
    tied = 0
    used_cos = []
    for idx in order:
        if tied >= m:
            break
        i, j = int(iu[idx]), int(ju[idx])
        if vals[idx] <= 0:
            break
        ci, cj = cls[i], cls[j]
        if ci == cj:
            continue
        mi, mj = members[ci], members[cj]
        if len(mi) + len(mj) > mult:
            continue
        if set(grp[mi].tolist()) & set(grp[mj].tolist()):
            continue
        for x in mj:
            cls[x] = ci
        members[ci] = mi + mj
        del members[cj]
        tied += 1
        used_cos.append(float(vals[idx]))
    ids = np.unique(cls, return_inverse=True)[1]
    return ids, tied, used_cos


def main():
    basin = sys.argv[1]
    ms = [int(t) for t in sys.argv[2].split(",")]
    polish = int(sys.argv[3]) if len(sys.argv) > 3 else 150
    mult = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    m = fx.build_mpack()
    if basin.startswith("@"):
        name, p = basin[1:].split("=", 1)
        u, w = diag.load_ckpt(Path(p))
        u = fx.unit(u)
    else:
        name = basin
        u, w, _ = qt.load_basin(basin)
    R, B, C = w.shape
    e0 = 1e3 * fx.e2_of(m, u, w)
    sim, cross, grp = similarity_stats(u)
    print(f"[{name}] ({R},{B},{C}) e2 = {e0:.4f} mHa; similarity {sim}", flush=True)
    resfile = fx.HERE / "results" / f"09_tie_{name}_mult{mult}.json"
    res = {"basin": name, "shape": [R, B, C], "e_untied_mHa": e0, "similarity": sim, "mult": mult, "runs": []}
    tgt = fx_train.LowRankTarget(800)
    uf = u.reshape(R * B, fx.N)
    for mm in ms:
        t0 = time.time()
        ids, tied, cosines = tie_pairs(cross, grp, mm, mult)
        n = int(ids.max()) + 1
        vd = np.zeros((n, fx.N))
        for k in range(n):
            mem = np.flatnonzero(ids == k)
            ref = uf[mem[0]]
            acc = sum(np.sign(float(uf[x] @ ref)) * uf[x] for x in mem)
            vd[k] = acc / np.linalg.norm(acc)
        tie = ids.reshape(R, B)
        ut = vd[ids].reshape(R, B, fx.N)
        e_tied_raw = 1e3 * fx.e2_of(m, ut, w)
        fr = Frames(m, ut)
        h0 = [fr.l[r].T @ (w[r] @ w[r].T) @ fr.l[r] for r in range(R)]
        hc, hist = fr.bcd(rank=C, init=h0, sweeps=80)
        w1 = fr.weights_from(hc, C)
        e_w = 1e3 * fx.e2_of(m, ut, w1)
        del fr
        row = {"tied_pairs": tied, "n_distinct": n, "rows_total_with_onebody": n + fx.N,
               "min_cos_tied": min(cosines) if cosines else 1.0,
               "e_tied_no_refit_mHa": e_tied_raw, "e_tied_exact_weights_mHa": e_w}
        print(f"[{name}] m={mm}: distinct {n}  min cos {row['min_cos_tied']:.3f}  raw {e_tied_raw:.3f}  exact-w {e_w:.3f} mHa ({time.time() - t0:.0f}s)", flush=True)
        if polish > 0:
            v2, w2, hist2 = fx_train.train(m, vd, w1 if e_w < e_tied_raw else w, iters=polish, rounds=1, tag=f"{name}-m{mm}",
                                           target=tgt, tie=tie, log=lambda s: print(s, flush=True))
            row["e_tied_polished_mHa"] = 1e3 * fx.e2_of(m, v2[ids].reshape(R, B, fx.N), w2)
            row["polish_iters"] = polish
            (fx.HERE / "ckpt").mkdir(exist_ok=True)
            np.savez(fx.HERE / "ckpt" / f"tied_{name}_m{mm}_mult{mult}.npz", Vd=v2, W=w2, tie=tie, err2=row["e_tied_polished_mHa"] * 1e-3)
        row["seconds"] = time.time() - t0
        res["runs"].append(row)
        fx.dump_json(resfile, res)
        print(row, flush=True)


if __name__ == "__main__":
    main()
