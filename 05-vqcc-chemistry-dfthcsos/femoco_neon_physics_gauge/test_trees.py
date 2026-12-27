# SPDX-License-Identifier: Apache-2.0
"""Fast exact test of sign-propagating signed gauge across spanning trees on real FeMoCo h1_prime."""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "3"
os.environ["OPENBLAS_NUM_THREADS"] = "3"
os.environ["MKL_NUM_THREADS"] = "3"

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gpu_physics_optimizer as opt  # noqa: E402

N = 76


def main() -> None:
    ref = opt.load_ref()
    samp = np.load(HERE.parents[1] / "data/official/sample_submission/dfthcsos/submission.npz")
    U_s = samp["U"].astype(np.float64)
    U_s /= np.linalg.norm(U_s, axis=2, keepdims=True)
    w_s = samp["W"].astype(np.float64)
    W_s = samp["H2_I"].astype(np.float64) - w_s.sum(axis=1)
    rows, cols, sc = ref["rows"], ref["cols"], ref["scale_pair"]
    Phi_s = U_s[..., rows] * U_s[..., cols] * sc
    X_s = np.einsum("rbc,rbp->rcp", w_s, Phi_s)
    h1_p_vec = np.einsum("rc,rcp->p", W_s, X_s)
    h1_p_mat = np.zeros((N, N), dtype=np.float64)
    h1_p_mat[rows, cols] = h1_p_vec / sc
    h1_p_mat[cols, rows] = h1_p_vec / sc
    h1_prime = ref["h1_base"] - h1_p_mat
    ev1, vec1 = np.linalg.eigh(h1_prime)

    # Orbital energy for star/path ordering
    evals, evecs = ref["evals"], ref["evecs"]
    pair_aff = np.zeros((N, N), dtype=np.float64)
    for k in range(400):
        mat = np.zeros((N, N), dtype=np.float64)
        mat[rows, cols] = evecs[:, k] / sc
        mat[cols, rows] = evecs[:, k] / sc
        pair_aff += max(float(evals[k]), 0.0) * (mat * mat)
    orb_e = np.diag(pair_aff).copy()
    ord_asc = [0] + sorted(range(1, N), key=lambda o: orb_e[o])
    ord_desc = [0] + sorted(range(1, N), key=lambda o: -orb_e[o])

    trees = [
        ("log_tree", opt.make_log_tree()),
        ("mst_tree", opt.make_localized_mst_tree(ref)),
        ("star_asc", np.array([(0, c) for c in ord_asc[1:]], dtype=np.int64)),
        ("star_desc", np.array([(0, c) for c in ord_desc[1:]], dtype=np.int64)),
        ("path_asc", np.array([(ord_asc[k], ord_asc[k + 1]) for k in range(N - 1)], dtype=np.int64)),
    ]

    for name, tree in trees:
        # First verify continuous roundtrip is exact (< 1e-13)
        th_c, _ = opt.encode_and_quantize_signed_gauge(vec1.T, tree, brot=7)
        u_rt = opt.decode_np(th_c, tree)
        rt_err = float(np.max(np.abs(np.einsum("jp,jq->jpq", u_rt, u_rt) - np.einsum("jp,jq->jpq", vec1.T, vec1.T))))
        assert rt_err < 1e-12, f"{name} roundtrip failed: {rt_err}"

        res = {}
        for brot in (6, 7, 8):
            _, words = opt.encode_and_quantize_signed_gauge(vec1.T, tree, brot=brot)
            half = float(1 << (brot - 1))
            u_dec = opt.decode_np(words * (math.pi / half), tree)
            e1 = float(np.linalg.norm(np.einsum("j,jp,jq->pq", ev1, u_dec, u_dec) - h1_prime))
            res[brot] = 1e3 * e1
            if brot == 7:
                # Signed integers in [-32, 31]
                s_w = np.where(words >= 64, words - 128, words)
                # Count how many of the 75 columns have bit5==bit4 (i.e. all values in [-16, 15] -> 5 bits!)
                cols_5b = int(np.sum((s_w.min(axis=0) >= -16) & (s_w.max(axis=0) <= 15)))
                cols_4b = int(np.sum((s_w.min(axis=0) >= -8) & (s_w.max(axis=0) <= 7)))
                frac_zero = float(np.mean(s_w == 0))
                frac_in16 = float(np.mean((s_w >= -16) & (s_w <= 15)))
                frac_in8 = float(np.mean((s_w >= -8) & (s_w <= 7)))
        print(
            f"{name:10s}: e1(mHa) br6={res[6]:6.2f} br7={res[7]:6.2f} br8={res[8]:5.2f} | "
            f"br7: zero={100*frac_zero:4.1f}% <=pi/4={100*frac_in16:5.1f}% <=pi/8={100*frac_in8:5.1f}% "
            f"cols<=pi/4={cols_5b:2d}/75 cols<=pi/8={cols_4b:2d}/75"
        )


if __name__ == "__main__":
    main()
