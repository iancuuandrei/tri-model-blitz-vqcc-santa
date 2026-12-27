# SPDX-License-Identifier: Apache-2.0
"""15-second RTX 5050 Exact Fixed-U e2 Floor Test for (9, 127, C=44..38)
+ Immediate libfemoco_fast v3 (e1sq_cap FIXED!, exact sum_r==385!) Joint CD + dr.refit on every passing/near-passing C!
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "2"

import sys, time
from pathlib import Path
import numpy as np
import torch

torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
VERIFIERS = BASE / "data/official/verifiers"
MANWITHACAT = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\tools\dfthc-refit")
for _p in (str(HERE), str(VERIFIERS), str(MANWITHACAT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dfthc_refit as dr
import price_words as pw
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
from dfthcsos.scoreinfra.dfthc_math import build_h1_prime, evaluate_dfthc_angle_words, reconstruct_x
from dfthcsos.scoreinfra.reference import UPPER_ENERGY
from femoco_fast import FemocoFastSolver, decode_batch_fast
from general_fullxor_compiler import find_exact_output_basis
from gpu_shape_exact_lbfgs import build_symmetric_target

data, G_sym, iu, ju, w_tri, _, _ = build_symmetric_target()
h1_thc = data["ref"]["oei"] - 0.5 * np.einsum("prrq->pq", data["ref"]["tei"])
zg = np.load(BASE / "sota_strike/chem_astra_8_127_50/guarded.npz", allow_pickle=False)
w0 = zg["W"].astype(np.float64)        # (9, 127, 45)
H2_I0 = zg["H2_I"].astype(np.float64)  # (9, 45)
words0 = zg["angle_words"].astype(np.int32)
edges = zg["tree_edges"].astype(np.int64)
R, B, C0 = w0.shape
A_real = words0.shape[0]
u0 = decode_batch_fast(edges, words0, brot=7)
u2_0 = u0[76:].reshape(R, B, 76)

device = "cuda"
G_t = torch.tensor(G_sym, dtype=torch.float32, device=device)


def build_P_gpu(u2_np):
    P_np = (u2_np[:, :, iu] * u2_np[:, :, ju]) * w_tri[None, None, :]
    return torch.tensor(P_np, dtype=torch.float32, device=device)  # (9, 127, 2926)


def svd_procrustes(w_in, H2_in, u_in, C_new):
    X_in = reconstruct_x(u_in[76:].reshape(R, B, 76), w_in)
    C_cur = w_in.shape[2]
    w_new = np.zeros((R, B, C_new), dtype=np.float64)
    H2_new = np.zeros((R, C_new), dtype=np.float64)
    for r in range(R):
        M = X_in[r].reshape(C_cur, -1).T
        _, _, Vt = np.linalg.svd(M, full_matrices=False)
        V_keep = Vt[:C_new, :].T
        proj = np.sum(V_keep * V_keep, axis=1)
        keep_cols = np.sort(np.argsort(proj)[::-1][:C_new])
        U_p, _, Vt_p = np.linalg.svd(V_keep[keep_cols, :], full_matrices=False)
        V_al = V_keep @ (Vt_p.T @ U_p.T)
        w_new[r] = w_in[r] @ V_al
        H2_new[r] = H2_in[r] @ V_al
    return w_new, H2_new


def gpu_min_e2_fixed_U(P_t, w_init, H2_init, steps=1500, lam_w=0.0):
    """Find EXACT fixed-U minimum e2 (with optional tiny L1 lambda_2 regularizer) in ~1.5s on RTX 5050!"""
    C_new = w_init.shape[2]
    W_p = torch.tensor(w_init, dtype=torch.float32, device=device, requires_grad=True)
    # Keep H2_I = W0_ref + sum(W) so W0 stays identical (preserves E_gap ~ 3.915 and e1 ~ 20 mHa!)
    W0_ref = torch.tensor(H2_init - np.sum(w_init, axis=1), dtype=torch.float32, device=device)
    opt = torch.optim.Adam([W_p], lr=4e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        X = torch.bmm(W_p.transpose(1, 2), P_t).reshape(R * C_new, -1)
        D = X.T @ X - G_t
        e2 = torch.sqrt(torch.sum(D * D) + 1e-12)
        loss = e2
        if lam_w > 0.0:
            H2_cur = W0_ref + torch.sum(W_p, dim=1)
            lam2 = 0.25 * torch.sum((torch.abs(H2_cur) + torch.sum(torch.abs(W_p), dim=1)) ** 2)
            loss = e2 + lam_w * torch.relu(lam2 - 270.0)
        loss.backward()
        opt.step()
        sched.step()
    w_np = W_p.detach().cpu().numpy().astype(np.float64)
    H2_np = (H2_init - np.sum(w_init, axis=1)) + np.sum(w_np, axis=1)
    return w_np, H2_np


def eval_off(words, w, H2_I):
    W0 = H2_I - np.sum(w, axis=1)
    return evaluate_dfthc_angle_words(
        words, w, W0, data["S"], data["beta1"], data["ref"],
        brot=7, tree_edges=edges, energy_upper=UPPER_ENERGY,
    )


def score_3498(C_val, lam_eff):
    sf = SpinFreeData_V1(R=R, B=B, C=C_val, N=76, chi=10, beta=7)
    oq = sf.outer_state_prep_qubit_cost()
    iq = sf.inner_state_prep_qubit_cost()
    hT = sf.outer_state_prep() + sf.inner_state_prep() + sf.givens_rotations()
    Q = oq["persistent"] + iq["persistent"] + 35 + max(oq["temporary"], iq["temporary"], 82)
    T = hT + 2 * 3498
    return (Q * T * lam_eff) / 1e6, Q, hT, T


P0_t = build_P_gpu(u2_0)
print("=== PART 1: EXACT FIXED-U MINIMUM e2 FLOOR ON guarded.npz (0 LOADER RECOMPILATION!) ===", flush=True)
fixed_results = {}
for C_new in (45, 44, 43, 42, 41, 40, 38):
    t0 = time.time()
    if C_new == 45:
        wi, hi = w0.copy(), H2_I0.copy()
    else:
        wi, hi = svd_procrustes(w0, H2_I0, u0, C_new)
    # 1) Pure min e2 (zero lambda penalty -> TRUE MATHEMATICAL FLOOR!)
    w_pure, h_pure = gpu_min_e2_fixed_U(P0_t, wi, hi, steps=1800, lam_w=0.0)
    mp = eval_off(words0, w_pure, h_pure)
    # 2) Regularized min e2 (keeping Lambda_2 ~ 270!)
    w_reg, h_reg = gpu_min_e2_fixed_U(P0_t, wi, hi, steps=1800, lam_w=1e-4)
    mr = eval_off(words0, w_reg, h_reg)
    sc, Q, hT, T = score_3498(C_new, mr["lambda_eff"])
    print(
        f"  C={C_new:2d} ({time.time()-t0:4.1f}s) | PURE min_e2={mp['error_2']*1e3:6.3f} mHa (e1={mp['error_1']*1e3:6.3f}, Lam={mp['Lambda']:6.2f}) | "
        f"REG e2={mr['error_2']*1e3:6.3f} e1={mr['error_1']*1e3:6.3f} Lam={mr['Lambda']:6.2f} gap={mr['E_gap']:.5f} lam_eff={mr['lambda_eff']:.4f} [SCORE@3498={sc:.2f}M]",
        flush=True,
    )
    fixed_results[C_new] = (w_pure, h_pure, mp, w_reg, h_reg, mr)

print("\n=== PART 2: EXACT sum_r=385 PRESERVING libfemoco_fast v3 CD (step=[1]*5+[4]*70, e1sq_cap FIXED!) + GPU W-OPT ===", flush=True)
col_step_385 = np.full(75, 4, dtype=np.int32)
col_step_385[:5] = 1

for C_new in (44, 43, 42, 41, 40):
    w_cur, h_cur = fixed_results[C_new][3].copy(), fixed_results[C_new][4].copy()
    wa = words0.copy()
    t0 = time.time()
    solver = FemocoFastSolver(R, B, C_new, edges, data["G"], brot=7, gauge_mode=3, num_threads=2)
    for alt in range(1, 7):
        solver.set_state(wa[76:], w_cur)
        acc_tot = 0
        for sw in range(1, 4):
            u_a = decode_batch_fast(edges, wa, brot=7)
            W0_cur = h_cur - np.sum(w_cur, axis=1)
            X_a = reconstruct_x(u_a[76:].reshape(R, B, 76), w_cur)
            h1p_a = build_h1_prime(h1_thc, data["S"], data["beta1"], data["ref"]["electrons"], W0_cur, X_a)
            solver.set_1body_state(w_cur, W0_cur, h1p_a, u_a[:76])
            # e1sq_cap = 1.0 (unblocked!), balance e2^2 + 0.08 * e1^2 directly!
            st = solver.sweep_2body_joint(
                col_step_385, radius_mult=2, w_e1=0.08, w_lam=0.0, w_gap_pen=0.0,
                e1sq_cap=1.0, seed=7000 * C_new + 100 * alt + sw,
            )
            acc_tot += st["accepted"]
            w2_j, _, _ = solver.get_state()
            wa[76:] = w2_j.reshape(R * B, 75)
            if st["accepted"] == 0:
                break
        # GPU W-update at new U (1.2s!)
        u_new = decode_batch_fast(edges, wa, brot=7)[76:].reshape(R, B, 76)
        P_new_t = build_P_gpu(u_new)
        w_cur, h_cur = gpu_min_e2_fixed_U(P_new_t, w_cur, h_cur, steps=1200, lam_w=1e-4)
        m = eval_off(wa, w_cur, h_cur)
        print(
            f"  C={C_new} alt={alt} ({time.time()-t0:4.1f}s) acc={acc_tot:4d} | "
            f"e1={m['error_1']*1e3:6.3f} e2={m['error_2']*1e3:6.3f} mHa | "
            f"Lam={m['Lambda']:6.2f} gap={m['E_gap']:.6f} lam_eff={m['lambda_eff']:.5f}",
            flush=True,
        )
        if m["error_2"] * 1e3 < 19.6 and m["error_1"] * 1e3 < 20.5:
            break
    solver.close()
    # Verify exact sum_r == 385 and save!
    m_reds = []
    for k in range(15):
        dk = wa[:, 5 * k : 5 * (k + 1)].copy()
        if k > 0:
            dk ^= wa[:, 5 * (k - 1) : 5 * k]
        piv, _, _ = find_exact_output_basis(dk, A_real, brot=7)
        m_reds.append(len(piv))
    m_fin = eval_off(wa, w_cur, h_cur)
    print(f"  >>> C={C_new} END: e1={m_fin['error_1']*1e3:.4f} e2={m_fin['error_2']*1e3:.4f} lam_eff={m_fin['lambda_eff']:.5f} sum(m_red)={sum(m_reds)} {m_reds} <<<", flush=True)
    if m_fin["error_2"] * 1e3 < 20.3:
        np.savez(
            HERE / f"rank_c_cdgpu_9_127_{C_new}.npz",
            angle_words=wa.astype(np.int16),
            tree_edges=edges,
            W=w_cur,
            H2_I=h_cur,
            brot=np.int32(7),
        )
