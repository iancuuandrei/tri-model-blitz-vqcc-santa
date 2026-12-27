"""Shared-frame DF-THC: the same unit vector may sit in several (rho, b) slots.

Why this is legal and what it buys
----------------------------------
The verifier only sees an (N + R*B) x (N-1) word table, weights w (R,B,C), W (R,C).  Nothing requires the
R*B two-body rows to be distinct.  T_heur and Q are computed from the NOMINAL (R, B, C); the ANGLE loader,
however, only has to produce n_distinct different rows, and if slot -> row is a GF(2)-linear map of the
address bits (rows shared along cosets  a ^ K) that map is a free CNOT network in front of the loader.

What limits it (proved in the dossier): rank(M_approx) <= n_distinct (Eckart-Young with rank n), and each
group still contributes a PSD block inside its own B-dimensional span, so a covering design is NOT a full
n x n THC core.  Capacity therefore has to be measured: this script trains tied models on the real M_pack.

designs
  unshared(R,B)            n = R*B
  subset2(R,B)             every vector in exactly 2 groups (classes = pairs of groups), B = (R-1)*m
  xor(R,B,masks)           rows shared along cosets of span(masks) on the real address a = 76 + rho*B + b

usage: python 07_shared_frames.py name:R,B,C:design[:args][:iters[:rounds]] ...
   e.g. U10:10,63,32:unshared:1200:2   S10:10,63,32:subset2:1200:2   X9:9,127,45:xor:1877+346:1500:2
"""
import itertools
import json
import sys
import time

import numpy as np
from scipy.sparse.linalg import eigsh

import fx_common as fx
import fx_train
from fx_frame import Frames


def design_unshared(R, B):
    return np.arange(R * B).reshape(R, B)


def design_subset2(R, B):
    assert B % (R - 1) == 0, "subset2 needs B divisible by R-1"
    m = B // (R - 1)
    tie = [[] for _ in range(R)]
    nid = 0
    for i, j in itertools.combinations(range(R), 2):
        ids = list(range(nid, nid + m))
        nid += m
        tie[i] += ids
        tie[j] += ids
    return np.array(tie)


def design_xor(R, B, masks):
    """Share rows along cosets of the GF(2) span of `masks` on the flat address a = 76 + rho*B + b."""
    n_addr = fx.N + R * B
    span = {0}
    for k in masks:
        span |= {s ^ k for s in span}
    rep = {}
    tie = np.zeros(R * B, dtype=np.int64)
    for a in range(fx.N, n_addr):
        members = sorted(x for x in (a ^ s for s in span) if fx.N <= x < n_addr)
        key = members[0]
        if key not in rep:
            rep[key] = len(rep)
        tie[a - fx.N] = rep[key]
    return tie.reshape(R, B)


def design_stats(tie):
    R, B = tie.shape
    n = int(tie.max()) + 1
    pairs = set()
    dup_slots = 0
    for r in range(R):
        ids = np.unique(tie[r])
        dup_slots += B - ids.size
        for x, y in itertools.combinations(ids.tolist(), 2):
            pairs.add((x, y))
    mult = np.bincount(tie.ravel(), minlength=n)
    return {"n_distinct": n, "slots": R * B, "distinct_pairs": len(pairs), "unshared_pairs": R * B * (B - 1) // 2,
            "pair_efficiency": len(pairs) / (R * B * (B - 1) / 2), "duplicate_slots_inside_groups": int(dup_slots),
            "multiplicity_hist": np.bincount(mult).tolist(), "terms_2pairs_plus_n": 2 * len(pairs) + n}


def unpack(y):
    out = np.zeros((fx.N, fx.N))
    vals = y / fx.PAIR_SCALE
    out[fx.TRIL_P, fx.TRIL_Q] = vals
    out[fx.TRIL_Q, fx.TRIL_P] = vals
    return out


def greedy_init_tied(m, tie, C):
    """Greedy spectral deflation that respects sharing: vectors fixed by earlier groups are kept."""
    R, B = tie.shape
    n = int(tie.max()) + 1
    vd = np.zeros((n, fx.N))
    done = np.zeros(n, dtype=bool)
    w = np.zeros((R, B, C))
    e = m.copy()
    nt = max(3, int(np.ceil(2.0 * B / fx.N)) + 1)
    rng = np.random.default_rng(7)
    for r in range(R):
        ids = tie[r]
        new = [i for i in dict.fromkeys(ids.tolist()) if not done[i]]
        if new:
            lam, vec = eigsh(e, k=nt, which="LA")
            cands, scores = [], []
            for c in range(nt):
                mu, ev = np.linalg.eigh(unpack(vec[:, c]))
                for i in range(fx.N):
                    cands.append(ev[:, i])
                    scores.append(lam[c] * mu[i] ** 2)
            have = [vd[i] for i in dict.fromkeys(ids.tolist()) if done[i]]
            for idx in np.argsort(scores)[::-1]:
                if not new:
                    break
                cand = cands[idx]
                if all(abs(float(cand @ h)) < 0.98 for h in have):
                    i = new.pop(0)
                    vd[i] = cand
                    done[i] = True
                    have.append(cand)
            for i in new:                                   # pool exhausted: random directions
                vd[i] = fx.unit(rng.normal(size=fx.N))
                done[i] = True
        vr = vd[ids]
        p = fx.pack(vr)
        s = p @ p.T
        sev, svec = np.linalg.eigh(s)
        keep = sev > 1e-9 * sev[-1]
        q = (svec[:, keep] / np.sqrt(sev[keep])).T @ p
        tgt = q @ e @ q.T
        tev, tvec = np.linalg.eigh(0.5 * (tgt + tgt.T))
        tev = np.maximum(tev, 0.0)
        tev[: max(len(tev) - C, 0)] = 0.0
        root = (tvec * np.sqrt(tev))[:, ::-1][:, :C]
        e -= q.T @ (root @ root.T) @ q
        wr = np.linalg.pinv(svec[:, keep] * np.sqrt(sev[keep])).T @ root
        w[r, :, : wr.shape[1]] = wr
    return vd, w, 1e3 * float(np.linalg.norm(e))


def run(m, tgt, name, R, B, C, tie, iters, rounds):
    t0 = time.time()
    st = design_stats(tie)
    print(f"[{name}] design {st}", flush=True)
    vd, w0, e_init = greedy_init_tied(m, tie, C)
    rng = np.random.default_rng(99)
    w0 = w0 + 1e-4 * np.abs(w0).mean() * rng.normal(size=w0.shape)
    print(f"[{name}] greedy tied init {e_init:.3f} mHa ({time.time() - t0:.0f}s)", flush=True)
    v, w, hist = fx_train.train(m, vd, w0, iters=iters, rounds=rounds, tag=name, target=tgt, tie=tie,
                                log=lambda s: print(s, flush=True))
    e_fin = 1e3 * fx.e2_of(m, v[tie.ravel()].reshape(R, B, fx.N), w)
    out = {"name": name, "shape": [R, B, C], "design": st, "e_init_mHa": e_init, "e_final_mHa": e_fin,
           "product_e_terms": e_fin * st["terms_2pairs_plus_n"], "product_e_RB2": e_fin * R * B * B,
           "history": hist, "seconds": time.time() - t0}
    (fx.HERE / "ckpt").mkdir(exist_ok=True)
    np.savez(fx.HERE / "ckpt" / f"shared_{name}.npz", Vd=v, W=w, tie=tie, err2=e_fin * 1e-3)
    return out


def main():
    m = fx.build_mpack()
    tgt = fx_train.LowRankTarget(800)
    resfile = fx.HERE / "results" / "07_shared_frames.json"
    res = json.loads(resfile.read_text()) if resfile.exists() else []
    for spec in sys.argv[1:]:
        parts = spec.split(":")
        name = parts[0]
        R, B, C = (int(t) for t in parts[1].split(","))
        kind = parts[2]
        rest = parts[3:]
        if kind == "unshared":
            tie = design_unshared(R, B)
        elif kind == "subset2":
            tie = design_subset2(R, B)
        elif kind == "xor":
            tie = design_xor(R, B, [int(t) for t in rest[0].split("+")])
            rest = rest[1:]
        else:
            raise SystemExit("unknown design " + kind)
        iters = int(rest[0]) if rest else 1200
        rounds = int(rest[1]) if len(rest) > 1 else 2
        out = run(m, tgt, name, R, B, C, tie, iters, rounds)
        res.append(out)
        fx.dump_json(resfile, res)
        print({k: v for k, v in out.items() if k != "history"}, flush=True)


if __name__ == "__main__":
    main()
