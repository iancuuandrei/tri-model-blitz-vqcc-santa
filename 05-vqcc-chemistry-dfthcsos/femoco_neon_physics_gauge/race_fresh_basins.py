# SPDX-License-Identifier: Apache-2.0
"""Race 3 distinct clean-room quantum-chemistry initializations on RTX 5050 (~2 min each!):
  1. d10_eigen_R9_B127_C45: Round-robin top R*C eigenmodes of G_target (James Barlow d10 cold init)
  2. orbcluster_R9_B127_C45: Disjoint 9-cluster orbital-affinity partition of FeMoCo (localized ~16 orbs/group!)
  3. orbcluster_R8_B127_C54: Disjoint 8-cluster orbital-affinity partition on Q=404 (8,127,54)!
  4. orbcluster_R9_B127_C48: Disjoint 9-cluster on Q=405 (9,127,48) (RC=432)!
"""
from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "3"
os.environ["OPENBLAS_NUM_THREADS"] = "3"
os.environ["MKL_NUM_THREADS"] = "3"

import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
import torch

torch.set_num_threads(3)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fast_adam_trainer as fat  # noqa: E402

N = 76
P = N * (N + 1) // 2


def make_d10_init(ref_d: dict, R: int, B: int, C: int) -> tuple[np.ndarray, np.ndarray]:
    evals, evecs = ref_d["evals"], ref_d["evecs"]
    rows, cols, sc = ref_d["rows"].astype(np.int64), ref_d["cols"].astype(np.int64), ref_d["scale_pair"].astype(np.float64)
    K = R * C
    gens = []
    for k in range(K):
        M = np.zeros((N, N), dtype=np.float64)
        v = math.sqrt(max(float(evals[k]), 0.0)) * evecs[:, k]
        M[rows, cols] = v / sc
        M[cols, rows] = v / sc
        gens.append(M)
    U = np.zeros((R, B, N), dtype=np.float64)
    w = np.zeros((R, B, C), dtype=np.float64)
    rng = np.random.default_rng(11)
    for r in range(R):
        gi = [r + R * c for c in range(C)]
        cand = []
        for k in gi:
            ev, evec = np.linalg.eigh(gens[k])
            for i in range(N):
                cand.append((abs(float(ev[i])), evec[:, i]))
        cand.sort(key=lambda t: -t[0])
        chosen = []
        for _, v in cand:
            if not chosen or float(np.max(np.abs(np.asarray(chosen) @ v))) < 0.98:
                chosen.append(v)
            if len(chosen) == B:
                break
        while len(chosen) < B:
            v = rng.standard_normal(N); chosen.append(v / np.linalg.norm(v))
        U[r] = np.asarray(chosen, dtype=np.float64)
        U[r] /= np.linalg.norm(U[r], axis=1, keepdims=True)
        Phi_r = U[r][:, rows] * U[r][:, cols] * sc[None, :]  # (B, P)
        # Solve ridge LS for w[r] against packed gens
        T_r = np.array([math.sqrt(max(float(evals[k]), 0.0)) * evecs[:, k] for k in gi])  # (C, P)
        Gr = Phi_r @ Phi_r.T + 1e-4 * np.eye(B)
        w[r] = np.linalg.solve(Gr, Phi_r @ T_r.T)
    return U, w


def make_orbcluster_init(ref_d: dict, R: int, B: int, C: int, seed: int = 17) -> tuple[np.ndarray, np.ndarray]:
    """Quantum-chemistry spatial orbital-cluster initialization:
      Partition the 76 FeMoCo orbitals into R strongly-coupled clusters via pair affinity,
      giving each group r a localized active orbital window of ~18 orbitals!"""
    evals, evecs = ref_d["evals"], ref_d["evecs"]
    rows, cols, sc = ref_d["rows"].astype(np.int64), ref_d["cols"].astype(np.int64), ref_d["scale_pair"].astype(np.float64)
    aff = np.zeros((N, N), dtype=np.float64)
    for k in range(min(400, evecs.shape[1])):
        lam = max(float(evals[k]), 0.0)
        if lam <= 0: continue
        M = np.zeros((N, N), dtype=np.float64)
        M[rows, cols] = evecs[:, k] / sc
        M[cols, rows] = M[rows, cols]
        aff += lam * (M * M)
    aff_n = aff / np.maximum(np.linalg.norm(aff, axis=1, keepdims=True), 1e-15)
    Z = linkage(aff_n, method="ward")
    lab = fcluster(Z, t=R, criterion="maxclust") - 1

    rng = np.random.default_rng(seed)
    U = np.zeros((R, B, N), dtype=np.float64)
    for r in range(R):
        core = np.where(lab == r)[0]
        # Score all 76 orbitals by total coupling to core cluster r
        scores = aff[core].sum(axis=0)
        top_orbs = np.argsort(-scores)[:20]
        # Build B vectors strongly supported on top_orbs (with gentle 0.05 global tail so gradients flow!)
        Ur = rng.standard_normal((B, N)) * 0.05
        # Single-orbital basis on top_orbs
        idx = 0
        for o in top_orbs:
            if idx < B:
                Ur[idx, o] += 1.0
                idx += 1
        # Pairwise +- combinations of top_orbs (spans Sym(16) rank-1 basis!)
        for i in range(len(top_orbs)):
            for j in range(i + 1, len(top_orbs)):
                if idx >= B:
                    break
                Ur[idx, top_orbs[i]] += 0.7
                Ur[idx, top_orbs[j]] += 0.7 if (idx % 2 == 0) else -0.7
                idx += 1
        while idx < B:
            sub = rng.choice(top_orbs, size=min(4, len(top_orbs)), replace=False)
            Ur[idx, sub] += rng.standard_normal(len(sub)) * 0.7
            idx += 1
        Ur /= np.linalg.norm(Ur, axis=1, keepdims=True)
        U[r] = Ur
    w = rng.standard_normal((R, B, C)) * 0.015
    return U, w


def main() -> None:
    with np.load(HERE / "ref_femoco.npz") as d:
        ref_d = {k: d[k] for k in ("evals", "evecs", "rows", "cols", "scale_pair")}
    ref_gpu = fat.FastRefGPU(use_exact_H=False)

    jobs = [
        ("d10_R9_B127_C45", 9, 127, 45, "d10"),
        ("orbcl_R9_B127_C45", 9, 127, 45, "orbcl"),
        ("orbcl_R9_B127_C48", 9, 127, 48, "orbcl"),
        ("orbcl_R8_B127_C54", 8, 127, 54, "orbcl"),
    ]
    results = []
    for name, R, B, C, kind in jobs:
        if kind == "d10":
            U0, w0 = make_d10_init(ref_d, R, B, C)
            stages = [
                (15000, 1.5e-3, 3.0e-4, 2.0e-5),
                (25000, 4.0e-4, 4.0e-5, 1.0e-6),
                (25000, 8.0e-5, 8.0e-6, 0.0),
            ]
        else:
            U0, w0 = make_orbcluster_init(ref_d, R, B, C)
            stages = [
                (12000, 5.0e-3, 1.5e-3, 8.0e-5),
                (18000, 1.5e-3, 3.0e-4, 1.0e-5),
                (20000, 3.5e-4, 5.0e-5, 5.0e-7),
                (20000, 8.0e-5, 8.0e-6, 0.0),
            ]
        init_p = HERE / f"nuc_runs/init_{name}.npz"
        np.savez(init_p, U=U0, w=w0, R=R, B=B, C=C)
        out_p = HERE / f"nuc_runs/{name}.npz"
        rec = fat.run_fast_adam(
            ref_gpu, R, B, C, out_path=out_p, init_ckpt=init_p,
            stages=stages, lr_u_mult=1.8, beta1=0.92, beta2=0.996,
            e2_stop=0.0110, tag=name,
        )
        results.append(rec)
    (HERE / "nuc_runs/fresh_race_summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print("\n=== FRESH BASIN RACE SUMMARY ===", flush=True)
    for r in results:
        print(" ", r, flush=True)


if __name__ == "__main__":
    main()
