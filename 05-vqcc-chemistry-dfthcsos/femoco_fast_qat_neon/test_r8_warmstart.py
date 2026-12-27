# SPDX-License-Identifier: Apache-2.0
"""Fast 60-second RTX 5050 GPU GO/NO-GO feasibility test for (8, 127, 54) & (8, 127, 50)
warm-started directly from guarded.npz ((9, 127, 45)) by redistributing weakest group r=8 into r=0..7!"""
import math, os, sys, time
from pathlib import Path
import numpy as np
import scipy.linalg
import torch

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(BASE / "data/official/verifiers"))

from dfthcsos.scoreinfra.dfthc_math import reconstruct_x
from gpu_qat_crack import (
    DEV, GpuTarget, M_PAIRS, N, TRIL_I, TRIL_J, VOIGT_SC,
    gpu_fit_continuous, gpu_qat_progressive_depth7, cpp_discrete_crack,
    load_femoco_data, priority_perm, encode_signed_gauge, signed_theta_to_words,
)
from femoco_fast import balanced_depth7_tree, optimize_1body_fast
from dfthcsos.scoreinfra.dfthc_math import evaluate_dfthc_angle_words
from dfthcsos.scoreinfra.reference import UPPER_ENERGY


def warmstart_r9_to_r8(data: dict, guarded_path: Path, C_target: int = 54) -> tuple[np.ndarray, np.ndarray]:
    """Redistribute weakest group r=8 of guarded.npz (9, 127, 45) into the best-aligned of r=0..7!"""
    z = np.load(guarded_path, allow_pickle=False)
    U9 = np.asarray(z["U"], dtype=np.float64)
    U9 /= np.linalg.norm(U9, axis=2, keepdims=True)
    w9 = np.asarray(z["W"], dtype=np.float64)
    Phi9 = U9[:, :, TRIL_I] * U9[:, :, TRIL_J] * VOIGT_SC[None, None, :]
    X9 = np.einsum("rbc,rbm->rcm", w9, Phi9)  # (9, 45, 2926)
    grp_e = np.sum(X9 * X9, axis=(1, 2))
    r_drop = int(np.argmin(grp_e))
    keep = [r for r in range(9) if r != r_drop]
    R, B = 8, 127

    U8 = U9[keep].copy()  # (8, 127, 76)
    w8 = np.zeros((R, B, C_target), dtype=np.float64)
    w8[:, :, :45] = w9[keep]

    # Project each of r_drop's 45 copies onto each of the 8 surviving groups' Phi_r spans!
    X_drop = X9[r_drop]  # (45, 2926)
    # Precompute orthonormal basis / projection residual for each group r in 0..7
    proj_sols = []
    proj_errs = np.zeros((45, R), dtype=np.float64)
    for r in range(R):
        Ur = U8[r]
        Ph = Ur[:, TRIL_I] * Ur[:, TRIL_J] * VOIGT_SC[None, :]  # (127, 2926)
        # Solve (Ph Ph^T + 1e-6 I) ww = Ph X_drop^T -> (127, 45)
        ww = scipy.linalg.solve(Ph @ Ph.T + 1e-6 * np.eye(B), Ph @ X_drop.T, assume_a="pos")
        rec = ww.T @ Ph  # (45, 2926)
        proj_errs[:, r] = np.linalg.norm(rec - X_drop, axis=1)
        proj_sols.append(ww)

    # Assign each copy c_d of r_drop (sorted by descending energy) to the group with lowest projection error & free slot!
    slots_free = [C_target - 45] * R
    ord_c = np.argsort(-np.linalg.norm(X_drop, axis=1))
    assigned = 0
    for cd in ord_c:
        for r in np.argsort(proj_errs[cd]):
            if slots_free[int(r)] > 0:
                slot = C_target - slots_free[int(r)]
                w8[int(r), :, slot] = proj_sols[int(r)][:, cd]
                slots_free[int(r)] -= 1
                assigned += 1
                break
    print(f"[WARMSTART 9->8 C={C_target}] dropped r={r_drop}, redistributed {assigned}/45 copies!", flush=True)
    return U8, w8


def main():
    data = load_femoco_data()
    tgt = GpuTarget(data["G"])
    guarded = BASE / "sota_strike/chem_astra_8_127_50/guarded.npz"
    ckpt_dir = HERE / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for C_tgt in (54, 50):
        print("=" * 90)
        print(f"[R=8 WARMSTART FEASIBILITY] (8, 127, {C_tgt}) from guarded.npz")
        print("=" * 90, flush=True)
        U0, w0 = warmstart_r9_to_r8(data, guarded, C_target=C_tgt)
        e0 = tgt.exact_error2(torch.tensor(U0, device=DEV), torch.tensor(w0, device=DEV))
        lh0 = tgt.exact_lam_h2_proxy(torch.tensor(w0, device=DEV))
        print(f"  Init (8,127,{C_tgt}): e2={e0*1e3:.3f} mHa | lam_h2~{lh0:.1f}", flush=True)
        # First 2000 iters pure error_2 (lam_reg=0) to see the TRUE continuous lower bound of (8, 127, C_tgt)!
        U_c, w_c, e2_c = gpu_fit_continuous(
            tgt, U0, w0, iters=2000, lam_reg=5e-9, tag=f"ws_8_127_{C_tgt}", fp64_polish=150
        )
        np.savez(ckpt_dir / f"ws_R8_B127_C{C_tgt}_cont.npz", U=U_c, w=w_c, error2=e2_c)
        print(f"  >>> CONTINUOUS RESULT (8,127,{C_tgt}): e2={e2_c*1e3:.4f} mHa <<<", flush=True)
        if e2_c * 1e3 < 17.5:
            # IT BROKE THROUGH!! Immediately QAT + C++ discrete crack to brot=7!
            perm = priority_perm(data["G"])
            edges = balanced_depth7_tree(perm)
            w2_q, U_q, w_q, e2_q = gpu_qat_progressive_depth7(
                tgt, U_c, w_c, perm, edges, brot=7, gauge="signed", lam_reg=5e-9,
                anneal_iters=200, pq_iters=200, tag=f"ws_8_127_{C_tgt}",
            )
            save_p = ckpt_dir / f"ws_R8_B127_C{C_tgt}_b7.npz"
            w2_f, U_f, w_f, e2_f = cpp_discrete_crack(
                tgt, data["G"], w2_q, w_q, edges, brot=7, gauge="signed", rounds=12,
                lam_reg=0.0, tag=f"ws_8_127_{C_tgt}", save_path=save_p,
            )
            print(f"  >>> DISCRETE brot=7 RESULT (8,127,{C_tgt}): e2={e2_f*1e3:.4f} mHa <<<", flush=True)
        else:
            print(f"  [VERDICT] (8,127,{C_tgt}) continuous={e2_c*1e3:.2f} mHa (>17.5 mHa) — moving on!", flush=True)


if __name__ == "__main__":
    main()
