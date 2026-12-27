# SPDX-License-Identifier: Apache-2.0
"""15-second exact GPU diagnostic: compare 7-bit direct snap + w-refit across trees AND brot=7 vs brot=8!"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "3"
os.environ["OPENBLAS_NUM_THREADS"] = "3"
os.environ["MKL_NUM_THREADS"] = "3"

import numpy as np
from scipy.cluster.hierarchy import linkage, leaves_list
import torch

torch.set_num_threads(3)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gpu_physics_optimizer as gpo  # noqa: E402
import strike_pipeline as sp1  # noqa: E402

N = 76


def make_affinity_log_tree(ref: dict) -> np.ndarray:
    """Balanced log-depth binary tree with orbitals ordered by Ward hierarchical affinity clustering!
    Root 0 is fixed at index 0; remaining 75 orbitals ordered by spatial locality."""
    evals, evecs = ref["evals"], ref["evecs"]
    rows, cols, sc = ref["rows"].astype(np.int64), ref["cols"].astype(np.int64), ref["scale_pair"].astype(np.float64)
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
    order = list(leaves_list(Z))
    # Rotate order so orbital 0 is at position 0!
    idx0 = order.index(0)
    perm = np.array(order[idx0:] + order[:idx0], dtype=np.int64)
    return gpo.make_log_tree(perm)


def main() -> None:
    ref = gpo.load_ref()
    tgt = gpo.GpuFeMoCoTarget(ref, dtype=torch.float64)

    trees = {
        "log_orig": gpo.make_log_tree(),
        "log_affinity": make_affinity_log_tree(ref),
        "hub_8_tail": sp1.build_tree(ref, "hub_8_tail")[0],
    }

    for ck_name in ("fadam_R9_B127_C45_sub13.npz", "orbcl_R9_B127_C48.npz", "orbcl_R9_B127_C45.npz"):
        ck_p = HERE / "nuc_runs" / ck_name
        if not ck_p.exists():
            continue
        d = np.load(ck_p)
        U0, w0 = d["U"].astype(np.float64), d["w"].astype(np.float64)
        U0 /= np.linalg.norm(U0, axis=-1, keepdims=True)
        R, B, C = w0.shape
        e_cont = float(d["error_2"])
        print(f"\n=== {ck_name} ({R},{B},{C}) cont e2 = {1e3*e_cont:.3f} mHa ===")
        for tname, edges in trees.items():
            # Verify continuous roundtrip first!
            th_c = gpo.encode_signed_gauge(U0.reshape(R * B, N), edges)
            U_rt = gpo.decode_np(th_c, edges).reshape(R, B, N)
            rt_err = float(np.max(np.minimum(np.max(np.abs(U_rt - U0), axis=2), np.max(np.abs(U_rt + U0), axis=2))))
            for brot in (7, 8):
                half = float(1 << (brot - 1))
                _, words = gpo.encode_and_quantize_signed_gauge(U0.reshape(R * B, N), edges, brot=brot)
                U_q = gpo.decode_np(words * (math.pi / half), edges).reshape(R, B, N)
                u_rms = float(np.sqrt(np.mean(np.minimum(np.sum((U_q - U0) ** 2, axis=2), np.sum((U_q + U0) ** 2, axis=2)))))
                e_raw = tgt.exact_error2(torch.tensor(U_q, device=gpo.DEV), torch.tensor(w0, device=gpo.DEV))
                e_ref, _ = gpo.refit_w_fixed_U_gpu(tgt, U_q, w0, iters=200)
                print(
                    f"  {tname:13s} brot={brot} (rt={rt_err:.1e}): u_rms={u_rms:.4f} | "
                    f"raw={1e3*e_raw:6.2f} mHa | snap+w={1e3*e_ref:6.2f} mHa"
                )


if __name__ == "__main__":
    main()
