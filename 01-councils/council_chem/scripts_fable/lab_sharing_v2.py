"""Sharing capacity in the 24-orbital lab, redone with STRONG initialisations (Round 2 correction).

Round 1 used random starts.  Set A of lab_round2.py showed that an eigen-factor initialisation reaches much
better optima for low-R shapes (31.3 instead of 44.9 mHa at (3,40,30)), so every Round 1 'gap recovery' number
compared local optima of different quality.  Here every model gets its best of
    * eigen-factor initialisation (unshared models),
    * 'tie the converged unshared optimum' with an optimal-transport style pairing: for every pair of groups the
      coset design prescribes how many rows they share; the most parallel vectors are tied first (tied models),
    * two random starts.
Design: miniature of the real layout, a = 24 + rho*31 + b, one XOR mask (224): 104 distinct rows instead of 186,
no one-body collision, no duplicate inside a group -- the analogue of (13,127,32) + mask 1856.
Unshared competitors with the SAME 104-105 rows: (2,52,45), (3,35,30), (4,26,23).

usage: python lab_sharing_v2.py [iters=8000]
"""
import json
import sys
import time

import _paths
import fx_common as fx
import numpy as np

from lab_core import Lab, coset_design, design_stats, unshared

iters = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
lab = Lab(24)
out_file = _paths.RESULTS / "lab_sharing_v2.json"
out = {"meta": {"n_sub": 24, "pairs": lab.npair, "iters": iters}, "fits": []}
t0 = time.time()


def record(row):
    out["fits"].append(row)
    fx.dump_json(out_file, out)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, f"{time.time() - t0:.0f}s", flush=True)


def best_unshared(R, B, C):
    lf = lab.factors(R * C)
    v0, w0 = lab.init_from_factors(lf, R, B, C)
    e1, v1, w1 = lab.fit(R, B, C, unshared(R, B), init=(v0, w0), iters=iters)
    e2, v2, w2 = lab.fit(R, B, C, unshared(R, B), restarts=2, iters=iters)
    if e1 <= e2:
        return e1, v1, w1, {"e_factor_init_mHa": 1e3 * e1, "e_random_mHa": 1e3 * e2}
    return e2, v2, w2, {"e_factor_init_mHa": 1e3 * e1, "e_random_mHa": 1e3 * e2}


def tie_from_optimum(v, w, tie):
    """v (R*B, n) unshared optimum, w (R,B,C); tie (R,B) ids.  Returns (vd, w_tied)."""
    R, B = tie.shape
    n_id = int(tie.max()) + 1
    slots = {i: [] for i in range(n_id)}
    for r in range(R):
        for b in range(B):
            slots[int(tie[r, b])].append((r, b))
    quota = {}
    for i, sl in slots.items():
        if len(sl) == 2:
            key = tuple(sorted((sl[0][0], sl[1][0])))
            quota.setdefault(key, []).append(i)
    vg = v.reshape(R, B, -1)
    free = [set(range(B)) for _ in range(R)]
    assign = {}                                           # id -> list of (group, vector index)
    cand = []
    for (r, s), ids in quota.items():
        cos = np.abs(vg[r] @ vg[s].T)
        order = np.dstack(np.unravel_index(np.argsort(-cos, axis=None), cos.shape))[0]
        cand.append(((r, s), ids, order))
    for (r, s), ids, order in cand:
        ids = list(ids)
        for i, j in order:
            if not ids:
                break
            if i in free[r] and j in free[s]:
                assign[ids.pop()] = [(r, int(i)), (s, int(j))]
                free[r].discard(int(i))
                free[s].discard(int(j))
    for i, sl in slots.items():
        if i not in assign:
            assign[i] = []
            for (r, _b) in sl:
                assign[i].append((r, free[r].pop()))
    vd = np.zeros((n_id, lab.n))
    w_t = np.zeros_like(w)
    for i, sl in slots.items():
        members = assign[i]
        ref = vg[members[0][0], members[0][1]]
        acc = sum(np.sign(float(vg[g, k] @ ref)) * vg[g, k] for g, k in members)
        vd[i] = acc / np.linalg.norm(acc)
        for (r, b), (g, k) in zip(sorted(sl), sorted(members)):
            w_t[r, b] = w[g, k]
    return vd, w_t


R, B, n1 = 6, 31, 24
C = 15
eU, vU, wU, info = best_unshared(R, B, C)
record({"tag": "U(6,31,15) unshared nominal", **design_stats(unshared(R, B)), "e_mHa": 1e3 * eU, **info})
tie, forced = coset_design(R, B, n1, [224])
vd0, w0 = tie_from_optimum(vU, wU, tie)
e_tie_init = lab.e2(vd0, w0, tie)
e_a, _, _ = lab.fit(R, B, C, tie, init=(vd0, w0), iters=iters)
e_b, _, _ = lab.fit(R, B, C, tie, restarts=2, iters=iters)
record({"tag": "X1 coset mask 224, nominal (6,31,15)", **design_stats(tie), "forced": forced, "e_mHa": 1e3 * min(e_a, e_b),
        "e_tied_from_optimum_start_mHa": 1e3 * e_tie_init, "e_tied_from_optimum_converged_mHa": 1e3 * e_a, "e_random_mHa": 1e3 * e_b})
for (Rr, Bb, Cc) in [(2, 52, 45), (3, 35, 30), (4, 26, 23), (4, 31, 23), (3, 31, 30)]:
    e, _, _, info = best_unshared(Rr, Bb, Cc)
    record({"tag": f"U({Rr},{Bb},{Cc}) unshared", **design_stats(unshared(Rr, Bb)), "e_mHa": 1e3 * e, **info})
print("done", f"{time.time() - t0:.0f}s", flush=True)
