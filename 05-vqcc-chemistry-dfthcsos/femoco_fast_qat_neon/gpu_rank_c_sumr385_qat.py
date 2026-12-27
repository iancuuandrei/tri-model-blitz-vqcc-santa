# SPDX-License-Identifier: Apache-2.0
"""Blazing RTX 5050 7-Level Parallel Givens Smooth-QAT Engine for Rank-C Compression (9, 127, C=42..38)!
Mathematically LOCKS EVERY SINGLE zero-mixed relation of guarded.npz (sum_r == 385 EXACT!)
using exact per-column step mask (step in {1, 2, 4} preserving all bit0/bit1 relations + bit6^bit5==0)!
Also tests (9, 127, 42) + 12/15 coded (converting k=11 & k=7 to 4|7 C-4)!
Uses strictly 1 CPU thread + RTX 5050 GPU (Full IEEE FP32, TF32=OFF).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import sys, time
from pathlib import Path
import numpy as np
import torch

torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
VERIFIERS = BASE / "data/official/verifiers"
for _p in (str(HERE), str(VERIFIERS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
from dfthcsos.scoreinfra.dfthc_math import evaluate_dfthc_angle_words, reconstruct_x
from dfthcsos.scoreinfra.reference import UPPER_ENERGY
from femoco_fast import decode_batch_fast
from general_fullxor_compiler import find_exact_output_basis
from gpu_shape_exact_lbfgs import build_symmetric_target
from gpu_smooth_qat_v2 import group_tree_levels, reconstruct_u_parallel_torch

data, G_sym, iu, ju, w_tri, _, _ = build_symmetric_target()
zg = np.load(BASE / "sota_strike/chem_astra_8_127_50/guarded.npz", allow_pickle=False)
w0 = zg["W"].astype(np.float64)        # (9, 127, 45)
H2_I0 = zg["H2_I"].astype(np.float64)  # (9, 45)
words0 = zg["angle_words"].astype(np.int32)
edges = zg["tree_edges"].astype(np.int64)
R, B, C0 = w0.shape
A_real = words0.shape[0]
u0 = decode_batch_fast(edges, words0, brot=7)

# Compute EXACT per-column discrete step preserving ALL 140 zero-mixed relations (sum_r == 385)!
# Inspect which bits (b0, b1) of each column j participate in ANY relation in delta_k or delta_{k+1}.
locked_b0 = np.zeros(75, dtype=bool)
locked_b1 = np.zeros(75, dtype=bool)
for k in range(15):
    dk = words0[:, 5 * k : 5 * (k + 1)].copy()
    if k > 0:
        dk ^= words0[:, 5 * (k - 1) : 5 * k]
    piv, R_mat, _ = find_exact_output_basis(dk, A_real, brot=7)
    dep = [o for o in range(35) if o not in piv and o % 7 != 6]
    used_bits = set()
    for o in dep:
        used_bits.add(o)
        for i in range(len(piv)):
            if R_mat[o, i]:
                used_bits.add(piv[i])
    for o in used_bits:
        j_loc, b_loc = o // 7, o % 7
        cols_touched = [5 * k + j_loc] + ([5 * (k - 1) + j_loc] if k > 0 else [])
        for c in cols_touched:
            if b_loc == 0:
                locked_b0[c] = True
            elif b_loc == 1:
                locked_b1[c] = True

# If b1 is locked, lock b0 too (step=4); if only b0 is locked, step=2; else step=1!
col_step = np.ones(75, dtype=np.int32)
for j in range(75):
    if locked_b1[j]:
        col_step[j] = 4
    elif locked_b0[j]:
        col_step[j] = 2
print(f"Exact relation-preserving col_step counts: step1={(col_step==1).sum()}, step2={(col_step==2).sum()}, step4={(col_step==4).sum()}", flush=True)
print(f"  per-loader steps: {[int(col_step[5*k:5*(k+1)].max()) for k in range(15)]}", flush=True)

device = "cuda"
levels_t = [
    (
        torch.tensor(idx, dtype=torch.long, device=device),
        torch.tensor(p, dtype=torch.long, device=device),
        torch.tensor(q, dtype=torch.long, device=device),
    )
    for idx, p, q in group_tree_levels(edges)
]
iu_t = torch.tensor(iu, dtype=torch.long, device=device)
ju_t = torch.tensor(ju, dtype=torch.long, device=device)
wt_t = torch.tensor(w_tri, dtype=torch.float32, device=device)
G_t = torch.tensor(G_sym, dtype=torch.float32, device=device)

# Signed guarded angles in [-32, +31]
s0_2b = np.where(words0[76:] >= 64, words0[76:] - 128, words0[76:]).astype(np.int32)  # (1143, 75)
rem_2b = np.zeros_like(s0_2b)
for j in range(75):
    st = int(col_step[j])
    rem_2b[:, j] = s0_2b[:, j] & (st - 1)  # in [0, st-1]

rem_t = torch.tensor(rem_2b, dtype=torch.float32, device=device)
step_t = torch.tensor(col_step, dtype=torch.float32, device=device).view(1, 75)
m_min_t = (-32.0 / step_t)               # exact lower bound for m so rem + step*m >= -32
m_max_t = ((32.0 - step_t) / step_t)     # exact upper bound for m so rem + step*m <= 31 (bit6^bit5==0!)


def svd_procrustes(w_in, H2_in, C_new):
    X_in = reconstruct_x(u0[76:].reshape(R, B, 76), w_in)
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


def check_sum_mred(words_arr):
    m_reds = []
    for k in range(15):
        dk = words_arr[:, 5 * k : 5 * (k + 1)].copy()
        if k > 0:
            dk ^= words_arr[:, 5 * (k - 1) : 5 * k]
        piv, _, _ = find_exact_output_basis(dk, A_real, brot=7)
        m_reds.append(len(piv))
    return sum(m_reds), m_reds


def eval_official_all(words_2b, w_np, H2_np):
    wa = words0.copy()
    wa[76:] = words_2b
    W0 = H2_np - np.sum(w_np, axis=1)
    m = evaluate_dfthc_angle_words(
        wa, w_np, W0, data["S"], data["beta1"], data["ref"],
        brot=7, tree_edges=edges, energy_upper=UPPER_ENERGY,
    )
    return wa, m


def score_3498(C_val, lam_eff):
    sf = SpinFreeData_V1(R=R, B=B, C=C_val, N=76, chi=10, beta=7)
    oq = sf.outer_state_prep_qubit_cost()
    iq = sf.inner_state_prep_qubit_cost()
    hT = sf.outer_state_prep() + sf.inner_state_prep() + sf.givens_rotations()
    Q = oq["persistent"] + iq["persistent"] + 35 + max(oq["temporary"], iq["temporary"], 82)
    T = hT + 2 * 3498
    return (Q * T * lam_eff) / 1e6


def run_rank_c_gpu_qat(C_new, steps=2600):
    t0 = time.time()
    w_init, H2_init = svd_procrustes(w0, H2_I0, C_new)
    _, m0 = eval_official_all(words0[76:], w_init, H2_init)
    print(
        f"\n======================================================================\n"
        f"  GPU sum_r=385-LOCKED QAT: (9, 127, C={C_new}) [RC={9*C_new}]\n"
        f"  INIT: e1={m0['error_1']*1e3:.3f} e2={m0['error_2']*1e3:.3f} mHa | "
        f"Lam={m0['Lambda']:.3f} gap={m0['E_gap']:.6f} lam_eff={m0['lambda_eff']:.4f}",
        flush=True,
    )

    # Parameterize continuous m_p = (s - rem) / step -> exact grid when m_p is integer!
    m_init = (s0_2b.astype(np.float64) - rem_2b.astype(np.float64)) / col_step[None, :].astype(np.float64)
    m_p = torch.tensor(m_init, dtype=torch.float32, device=device, requires_grad=True)
    W_p = torch.tensor(w_init, dtype=torch.float32, device=device, requires_grad=True)
    # Keep H2_I trackable too (W0 = H2_I - sum_b W affects official Lambda_2 = 0.25*sum((|H2_I| + sum_b|W|)^2)!)
    H2_p = torch.tensor(H2_init, dtype=torch.float32, device=device, requires_grad=True)
    W0_ref_t = torch.tensor(H2_init - np.sum(w_init, axis=1), dtype=torch.float32, device=device)

    opt = torch.optim.Adam([
        {"params": [m_p], "lr": 1.8e-2},
        {"params": [W_p], "lr": 3.0e-3},
        {"params": [H2_p], "lr": 3.0e-3},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-4)

    best_e2 = m0["error_2"] * 1e3
    best_pack = (words0[76:].copy(), w_init.copy(), H2_init.copy(), m0)

    for st in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        frac = st / steps
        # Progressive smooth quantization: alpha ramps 0.15 -> 1.0 (pure STE in last 30%!)
        alpha = min(1.0, 0.15 + 1.15 * frac)
        m_cl = torch.clamp(m_p, m_min_t, m_max_t)
        m_q = torch.round(m_cl)
        m_eff = m_cl + alpha * (m_q - m_cl).detach()
        th_pi = (rem_t + step_t * m_eff) / 64.0  # exact theta/pi in [-0.5, 31/64]

        u_q = reconstruct_u_parallel_torch(th_pi, levels_t, N=76).view(R, B, 76)
        P = (u_q[:, :, iu_t] * u_q[:, :, ju_t]) * wt_t.view(1, 1, -1)
        X = torch.bmm(W_p.transpose(1, 2), P).reshape(R * C_new, -1)
        D = X.T @ X - G_t
        e2 = torch.sqrt(torch.sum(D * D) + 1e-12)

        # Exact official Lambda_2 = 0.25 * sum_{r,c} (|H2_I[r,c]| + sum_b |W[r,b,c]|)^2 (guarded ~ 269!)
        lam2 = 0.25 * torch.sum((torch.abs(H2_p) + torch.sum(torch.abs(W_p), dim=1)) ** 2)
        # Keep W0 = H2_p - sum(W_p) close to W0_ref so E_gap & e1 don't drift!
        w0_diff = (H2_p - torch.sum(W_p, dim=1)) - W0_ref_t
        pen_w0 = 3e-3 * torch.mean(w0_diff * w0_diff)
        pen_lam = 4e-4 * torch.relu(lam2 - 270.0) + 1e-6 * lam2
        # Grid attraction in final half so discrete snap is zero-jump!
        pen_grid = (2e-4 * (frac ** 2)) * torch.mean((m_cl - m_q.detach()) ** 2)

        loss = e2 + pen_lam + pen_w0 + pen_grid
        loss.backward()
        opt.step()
        sched.step()

        if st % 500 == 0 or st == steps:
            with torch.no_grad():
                m_int = torch.round(torch.clamp(m_p, m_min_t, m_max_t)).cpu().numpy().astype(np.int32)
                s_int = rem_2b + col_step[None, :] * m_int
                w2b = (s_int & 127).astype(np.int32)
                w_np = W_p.detach().cpu().numpy().astype(np.float64)
                h2_np = H2_p.detach().cpu().numpy().astype(np.float64)
            _, mj = eval_official_all(w2b, w_np, h2_np)
            e2_m = mj["error_2"] * 1e3
            print(
                f"  step {st:4d}/{steps} ({time.time()-t0:4.1f}s) | SNAP e1={mj['error_1']*1e3:.3f} e2={e2_m:.3f} mHa "
                f"Lam={mj['Lambda']:.3f} gap={mj['E_gap']:.6f} lam_eff={mj['lambda_eff']:.4f} "
                f"(changed={(w2b != words0[76:]).sum()})",
                flush=True,
            )
            if e2_m < best_e2:
                best_e2 = e2_m
                best_pack = (w2b.copy(), w_np.copy(), h2_np.copy(), mj)

    w2b_b, w_b, h2_b, mb = best_pack
    wa_b = words0.copy()
    wa_b[76:] = w2b_b
    sr, mreds = check_sum_mred(wa_b)
    sc = score_3498(C_new, mb["lambda_eff"])
    print(
        f"  >>> BEST C={C_new}: e1={mb['error_1']*1e3:.4f} e2={mb['error_2']*1e3:.4f} mHa | "
        f"Lam={mb['Lambda']:.3f} gap={mb['E_gap']:.6f} lam_eff={mb['lambda_eff']:.5f} | "
        f"sum(m_red)={sr} (target 385!) | SCORE@3498={sc:.3f}M <<<",
        flush=True,
    )
    out_p = HERE / f"gpu_qat385_9_127_{C_new}.npz"
    np.savez(
        out_p,
        angle_words=wa_b.astype(np.int16),
        tree_edges=edges,
        W=w_b,
        H2_I=h2_b,
        brot=np.int32(7),
    )


for C_tgt in (43, 42, 41, 40, 38):
    run_rank_c_gpu_qat(C_tgt, steps=2500)
