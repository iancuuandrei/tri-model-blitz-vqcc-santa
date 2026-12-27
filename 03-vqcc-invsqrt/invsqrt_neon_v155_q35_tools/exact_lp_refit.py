#!/usr/bin/env python3
"""Exact 3,133,452-input HiGHS cutting-plane LP angle refitter for ANY invsqrt .kmb circuit!
Pure Python + NumPy + SciPy HiGHS (uses invsqrt_pp_sim + kmb + dqi_int_kmbw).
Usage: python exact_lp_refit.py IN.kmb OUT.kmb [--drop idx1,idx2]
"""
import math
import os
import sys
import time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"
TOOLS = WORK / "v155_src/tools"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(SRC))

import kmb
import dqi_int_kmbw as kw
import invsqrt_pp_sim as sim
import invsqrt_fc_gen as G


def refit_kmb(in_kmb, out_kmb, drop_rots=()):
    t0 = time.time()
    k = kmb.read(str(in_kmb))
    zidx = np.flatnonzero((np.asarray(k.ops) & 0x7F) == 0x13).tolist()
    row = {i: n for n, i in enumerate(zidx)}
    w1 = {i: int(k.angles[row[i]][1]) for i in zidx}

    def kind(i):
        a = w1[i]
        if a % (1 << 62) == 0:
            return "clifford"
        if a % (1 << 61) == 0:
            return "t"
        return "rot"

    rot_ops = [i for i in zidx if kind(i) == "rot"]
    fixed_ops = [i for i in zidx if kind(i) != "rot"]
    print(f"Loaded {in_kmb}: {k.num_qubits} qubits, {len(k.ops)} ops, {len(rot_ops)} fine rots, {len(fixed_ops)} Clifford/T Z_POWs", flush=True)

    C = sim.load(str(in_kmb))
    nx = sim.NX
    fire_rot = []
    fixed_acc = np.zeros(nx, dtype=np.uint64)
    rot_map = {oi: idx for idx, oi in enumerate(rot_ops)}
    fire_arr = np.zeros((len(rot_ops), nx), dtype=np.uint8)

    def hook(i, S, P, bits, act):
        if i in row and act:
            v = np.unpackbits(S[C.qs[i][0]].view(np.uint8), bitorder="little")[:nx]
            if i in rot_map:
                fire_arr[rot_map[i]] = v
            else:
                fixed_acc[:] += v.astype(np.uint64) * np.uint64(w1[i])

    S, P, _, _ = sim.run(C, hook=hook)
    # Add sign phase P (bit 0/1 -> 1<<63 turn units!)
    P_bits = np.unpackbits(P.view(np.uint8), bitorder="little")[:nx]
    fixed_acc[:] += P_bits.astype(np.uint64) * np.uint64(1 << 63)

    # Check state restoration!
    x_init = sim.x_lanes()
    x_ok = all(np.array_equal(S[C.xw[b]], x_init[b]) for b in range(22))
    anc_ok = all(not S[q].any() for q in range(C.nq) if q not in C.xw)
    print(f"Simulated all {nx} inputs in {time.time()-t0:.1f}s: x_restored={x_ok} ancillas_clean={anc_ok}", flush=True)
    assert x_ok and anc_ok, f"Circuit failed restoration! x_ok={x_ok} anc_ok={anc_ok}"

    # Drop specified rotation indices if requested
    drop_set = set(drop_rots)
    keep_idx = [j for j in range(len(rot_ops)) if j not in drop_set]
    cur_ang = np.array([w1[rot_ops[j]] for j in keep_idx], dtype=np.uint64)
    fire = fire_arr[keep_idx]

    # Compute/load exact target and tolerance (verifier integers!) from m6_full_cache.npz (0.05s vs 60s!)
    cache_p = WORK / "m6_full_cache.npz"
    if cache_p.exists():
        zc = np.load(cache_p)
        tgt = zc["tgt"].astype(np.uint64)
        tol = zc["tol"].astype(np.float64)
    else:
        xs = np.arange(1, nx + 1, dtype=np.int64)
        tgt, tol = G.target_tol(xs)

    # Initial total phase with current angles
    tot = fixed_acc.copy()
    for a_, f_ in zip(cur_ang, fire):
        tot += np.where(f_ == 1, a_, np.uint64(0))
    err = (tot - tgt).view(np.int64).astype(np.float64)
    m_init = float((tol - np.abs(err)).min())
    print(f"Initial margin = {m_init:.0f} units (worst_err/tol = {float((np.abs(err)/tol).max()):.6f})", flush=True)

    # Cutting-plane HiGHS LP (exact c0 = 0 for official verifier, single fast pass!)
    K = fire.shape[0]
    m0 = tol - np.abs(err)
    start = add = 5000
    act = np.unique(np.argpartition(m0, start)[:start])
    best_m0 = -1e30
    best_dv0 = np.zeros(K, dtype=np.int64)
    for rnd in range(120):
        Bm = fire[:, act].T.astype(np.float64)
        A = np.vstack([
            np.hstack([Bm, np.ones((len(act), 1))]),
            np.hstack([-Bm, np.ones((len(act), 1))]),
        ])
        b = np.concatenate([tol[act] - err[act], tol[act] + err[act]])
        cvec = np.zeros(K + 1)
        cvec[-1] = -1.0
        bnds = [(-2.0 ** 50, 2.0 ** 50)] * K + [(None, None)]
        res = linprog(cvec, A_ub=A, b_ub=b, bounds=bnds, method="highs")
        if res.status != 0:
            print(f"  LP status {res.status} at round {rnd}: {res.message}", flush=True)
            break
        bound = float(res.x[-1])
        dv = np.round(res.x[:K]).astype(np.int64)
        e = err.copy()
        for j in range(K):
            if dv[j]:
                e += float(dv[j]) * fire[j]
        marg = tol - np.abs(e)
        mmin = float(marg.min())
        if mmin > best_m0:
            best_m0 = mmin
            best_dv0 = dv.copy()
        if rnd % 5 == 0 or mmin >= bound - 2 * K:
            print(f"  round {rnd:2d}: act={len(act):5d} bound={bound:12.1f} exact_min={mmin:12.1f}", flush=True)
        if mmin >= bound - 2 * K:
            break
        cand = np.argpartition(marg, add)[:add]
        cand = cand[marg[cand] < bound - 2 * K]
        new = np.setdiff1d(cand, act, assume_unique=False)
        if len(new) == 0:
            break
        act = np.concatenate([act, new])

    new_ang = [(int(cur_ang[j]) + int(best_dv0[j])) % (1 << 64) for j in range(K)]
    # Exact uint64 check
    tot2 = fixed_acc.copy()
    for a_, f_ in zip(new_ang, fire):
        tot2 += np.where(f_ == 1, np.uint64(a_), np.uint64(0))
    err2 = (tot2 - tgt).view(np.int64).astype(np.float64)
    m_final = float((tol - np.abs(err2)).min())
    worst_rat = float((np.abs(err2) / tol).max())
    eps = math.pi * max(m_final, 1.0) / (2.0 ** 64) / K
    req = K * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0 if m_final > 0 else float("inf")
    print(f"FINAL (c0=0, K={K}): margin={m_final:.0f} worst_err/tol={worst_rat:.6f} rot_eq={req:.3f} (total {time.time()-t0:.1f}s)", flush=True)

    # Write updated kmb!
    k.angles = np.array(k.angles, dtype="<u8", copy=True)
    for j in range(K):
        k.angles[row[rot_ops[keep_idx[j]]], 1] = np.uint64(new_ang[j])
    if drop_set:
        drop_op_ids = {rot_ops[j] for j in drop_set}
        k = kw.edit(k, drop_op_ids, {})
    kw.write(str(out_kmb), k)
    print(f"Wrote {out_kmb}", flush=True)
    return m_final, worst_rat, req


if __name__ == "__main__":
    drops = tuple(int(z) for z in sys.argv[4].split(",")) if len(sys.argv) > 4 and sys.argv[3] == "--drop" else ()
    refit_kmb(sys.argv[1], sys.argv[2], drops)
