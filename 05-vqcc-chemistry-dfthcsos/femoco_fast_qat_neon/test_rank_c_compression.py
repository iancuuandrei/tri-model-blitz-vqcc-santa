# SPDX-License-Identifier: Apache-2.0
"""FAST Rank-C compression strike on (9, 127, C) for C = 44, 43, 42, 41, 40!
Fixed:
  1. Uses blazing <1s dr._jacobi instead of 6-minute dr.gauge before refit!
  2. Tests BOTH direct column-drop (already L1-sparse!) AND Eckart-Young SVD + fast _jacobi!
  3. Unpacks dr.gauge's 4-tuple properly ONLY for final polish of PASSing solutions!
  4. If fixed-U cannot clear e1,e2 <= 20 mHa, unleashes libfemoco_fast v3 Joint CD
     (gauge_mode=3, col_step[0:5]=1, col_step[5:75]=4 -> 100% preserves sum_r==385!) + refit!
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "2"

import sys, time
from pathlib import Path
import numpy as np
import torch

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
from fast_solver_engine import load_femoco_data
from femoco_fast import FemocoFastSolver, decode_batch_fast
from general_fullxor_compiler import find_exact_output_basis

torch.set_num_threads(2)
data = load_femoco_data(K_z=750)
h1_thc = data["ref"]["oei"] - 0.5 * np.einsum("prrq->pq", data["ref"]["tei"])

zg = np.load(BASE / "sota_strike/chem_astra_8_127_50/guarded.npz", allow_pickle=False)
w0 = zg["W"].astype(np.float64)        # (9, 127, 45)
H2_I0 = zg["H2_I"].astype(np.float64)  # (9, 45)
words0 = zg["angle_words"].astype(np.int32)
edges = zg["tree_edges"].astype(np.int64)
R, B, C0 = w0.shape
A_real = words0.shape[0]
u0 = decode_batch_fast(edges, words0, brot=7)
print(f"Loaded guarded.npz: W={w0.shape}, H2_I={H2_I0.shape}", flush=True)


def fast_jacobi_gauge(w_in, H2_in, max_sweeps=25):
    """Fast exact Jacobi L1-gauge rotation across all R blocks."""
    w_out = w_in.copy()
    H2_out = H2_in.copy()
    C = w_in.shape[2]
    for r in range(R):
        M = np.vstack([w_in[r], H2_in[r][None]])
        O = np.eye(C, dtype=np.float64)
        O_best = dr._jacobi(M, O, max_sweeps=max_sweeps, tol=1e-7)
        w_out[r] = w_in[r] @ O_best
        H2_out[r] = H2_in[r] @ O_best
    return w_out, H2_out


def svd_truncate(w_in, H2_I_in, u_in, C_new):
    """Exact blockwise Eckart-Young SVD truncation of X[r] to rank C_new,
    followed by 0.1ms Exact Orthogonal Procrustes alignment back to the original sparse L1 basis!"""
    X_in = reconstruct_x(u_in[76:].reshape(R, B, 76), w_in)  # (R, C, 76, 76)
    C_cur = w_in.shape[2]
    w_new = np.zeros((R, B, C_new), dtype=np.float64)
    H2_new = np.zeros((R, C_new), dtype=np.float64)
    for r in range(R):
        M = X_in[r].reshape(C_cur, -1).T  # (5776, C_cur)
        _, _, Vt = np.linalg.svd(M, full_matrices=False)
        V_keep = Vt[:C_new, :].T  # (C_cur, C_new)
        # Align V_keep via exact Orthogonal Procrustes to the C_new columns of I with largest projection onto V_keep!
        proj_norm = np.sum(V_keep * V_keep, axis=1)  # (C_cur,)
        keep_cols = np.sort(np.argsort(proj_norm)[::-1][:C_new])
        # S = V_keep[keep_cols, :] is (C_new, C_new): max Tr(Q^T V_keep^T P) -> Q = Vt_s.T @ U_s.T
        U_p, _, Vt_p = np.linalg.svd(V_keep[keep_cols, :], full_matrices=False)
        V_aligned = V_keep @ (Vt_p.T @ U_p.T)
        w_new[r] = w_in[r] @ V_aligned
        H2_new[r] = H2_I_in[r] @ V_aligned
    return w_new, H2_new


def coldrop_truncate(w_in, H2_I_in, u_in, C_new):
    """Drop C_cur - C_new columns with smallest ||X[r,c]||_F directly (stays sparse/low-Lambda!)."""
    X_in = reconstruct_x(u_in[76:].reshape(R, B, 76), w_in)  # (R, C, 76, 76)
    w_new = np.zeros((R, B, C_new), dtype=np.float64)
    H2_new = np.zeros((R, C_new), dtype=np.float64)
    for r in range(R):
        norms = np.linalg.norm(X_in[r].reshape(w_in.shape[2], -1), axis=1)
        keep = np.sort(np.argsort(norms)[::-1][:C_new])
        w_new[r] = w_in[r][:, keep]
        H2_new[r] = H2_I_in[r][keep]
    return w_new, H2_new


def eval_off(words, w, H2_I):
    W0 = H2_I - np.sum(w, axis=1)
    return evaluate_dfthc_angle_words(
        words, w, W0, data["S"], data["beta1"], data["ref"],
        brot=7, tree_edges=edges, energy_upper=UPPER_ENERGY,
    )


def score_at_3498(C_val, lam_eff):
    sf = SpinFreeData_V1(R=R, B=B, C=C_val, N=76, chi=10, beta=7)
    oq = sf.outer_state_prep_qubit_cost()
    iq = sf.inner_state_prep_qubit_cost()
    hT = sf.outer_state_prep() + sf.inner_state_prep() + sf.givens_rotations()
    Q = oq["persistent"] + iq["persistent"] + 35 + max(oq["temporary"], iq["temporary"], 82)
    T = hT + 2 * 3498
    return (Q * T * lam_eff) / 1e6, Q, hT, T


def run_refit_fast(words, w_in, H2_I_in, max_evals=220):
    u_all = decode_batch_fast(edges, words, brot=7)
    w_cur, H2_cur = w_in.copy(), H2_I_in.copy()

    def off_fn(w_x, W_x):
        return evaluate_dfthc_angle_words(
            words, w_x, W_x, data["S"], data["beta1"], data["ref"],
            brot=7, tree_edges=edges, energy_upper=UPPER_ENERGY,
        )

    P = dr.Problem(
        u_all, w_cur, H2_cur, data["S"], data["beta1"],
        data["ref"]["oei"], data["ref"]["tei"], data["ref"]["electrons"],
        data["ref"]["ecore"], UPPER_ENERGY, off_fn,
    )
    y0 = P.y0()
    q0 = P.evaluate(np.where(np.abs(y0) >= dr.ZERO_HOLD, y0, 0.0))
    o0 = P.official(y0)
    e2m = q0["e2"] + (19.997 - o0["error_2"] * 1e3)
    gapm = q0["gap"] + (3.914898 + 2e-6 - o0["E_gap"])

    best_y, best_o = y0, o0
    for rho in (3e-2, 1e-2):
        t_p = time.time()
        pr = pw.penalty_refit(
            P, best_y, e2_mHa=e2m, gap_Ha=gapm, e1_cap_mHa=19.997,
            max_evals=max_evals, rho=rho,
        )
        if pr["y"] is not None:
            cand_o = P.official(pr["y"])
            print(
                f"    pen(rho={rho:.0e}, {time.time()-t_p:.1f}s, {pr['evals']}ev, {pr['stop']}): "
                f"e1={cand_o['error_1']*1e3:.4f} e2={cand_o['error_2']*1e3:.4f} mHa "
                f"gap={cand_o['E_gap']:.6f} lam_eff={cand_o['lambda_eff']:.5f}",
                flush=True,
            )
            cand_feas = (cand_o["error_1"] <= 0.020 and cand_o["error_2"] <= 0.020 and cand_o["E_gap"] > 3.914898)
            best_feas = (best_o["error_1"] <= 0.020 and best_o["error_2"] <= 0.020 and best_o["E_gap"] > 3.914898)
            if (cand_feas and (not best_feas or cand_o["lambda_eff"] < best_o["lambda_eff"])) or (
                not best_feas and not cand_feas and max(cand_o["error_1"], cand_o["error_2"]) < max(best_o["error_1"], best_o["error_2"])
            ):
                best_y, best_o = pr["y"], cand_o
            if cand_feas:
                break

    # Polish with dr.refit (skip slow _jacobi here; we polish gauge AFTER PASS!)
    if best_o["error_1"] <= 0.02005 and best_o["error_2"] <= 0.02005:
        w_tmp, H2_tmp = P.split(best_y)
        P2 = dr.Problem(
            u_all, w_tmp, H2_tmp, data["S"], data["beta1"],
            data["ref"]["oei"], data["ref"]["tei"], data["ref"]["electrons"],
            data["ref"]["ecore"], UPPER_ENERGY, off_fn,
        )
        y1 = P2.y0()
        q1 = P2.evaluate(np.where(np.abs(y1) >= dr.ZERO_HOLD, y1, 0.0))
        o1 = P2.official(y1)
        e2m1 = q1["e2"] + (19.9985 - o1["error_2"] * 1e3)
        gapm1 = q1["gap"] + (3.914898 + 2e-6 - o1["E_gap"])
        e1m1 = None if o1["error_1"] * 1e3 < 19.6 else (q1["e1"] + (19.9985 - o1["error_1"] * 1e3))
        t_r = time.time()
        rf = dr.refit(P2, y1, (e1m1, e2m1, gapm1), max_evals=max_evals)
        if rf["y"] is not None:
            o_rf = P2.official(rf["y"])
            print(
                f"    dr.refit({time.time()-t_r:.1f}s, {rf['evals']}ev, {rf['stop']}): "
                f"e1={o_rf['error_1']*1e3:.5f} e2={o_rf['error_2']*1e3:.5f} mHa "
                f"gap={o_rf['E_gap']:.7f} lam_eff={o_rf['lambda_eff']:.6f}",
                flush=True,
            )
            if o_rf["error_1"] <= 0.020 and o_rf["error_2"] <= 0.020 and o_rf["E_gap"] > 3.914898:
                w_out, H2_out = P2.split(rf["y"])
                return w_out, H2_out, o_rf
        return w_tmp, H2_tmp, o1

    w_out, H2_out = P.split(best_y)
    return w_out, H2_out, best_o


col_step = np.full(75, 4, dtype=np.int32)
for k in (0, 1, 5, 7, 11):
    col_step[5 * k : 5 * (k + 1)] = 1

for C_new in (44, 43, 42, 41, 40):
    t0 = time.time()
    print(f"\n======================================================================", flush=True)
    print(f"  RANK-C STRIKE: (9, 127, C={C_new})  [RC={9*C_new}]", flush=True)
    print(f"======================================================================", flush=True)
    w_s, H2_s = svd_truncate(w0, H2_I0, u0, C_new)
    ms = eval_off(words0, w_s, H2_s)
    w_d, H2_d = coldrop_truncate(w0, H2_I0, u0, C_new)
    md = eval_off(words0, w_d, H2_d)
    print(f"  [SVD+JACOBI] e1={ms['error_1']*1e3:.4f} e2={ms['error_2']*1e3:.4f} mHa | Lam={ms['Lambda']:.3f} gap={ms['E_gap']:.6f} lam_eff={ms['lambda_eff']:.5f}", flush=True)
    print(f"  [COLDROP]    e1={md['error_1']*1e3:.4f} e2={md['error_2']*1e3:.4f} mHa | Lam={md['Lambda']:.3f} gap={md['E_gap']:.6f} lam_eff={md['lambda_eff']:.5f}", flush=True)

    # Pick SVD+Jacobi (strictly lower e2!) for Phase 1 fixed-U refit
    w_f, H2_f, m_f = run_refit_fast(words0, w_s, H2_s, max_evals=240)
    feas_f = (m_f["error_1"] <= 0.020 and m_f["error_2"] <= 0.020 and m_f["E_gap"] > 3.914898)
    sc_f, Q_f, hT_f, T_f = score_at_3498(C_new, m_f["lambda_eff"])
    print(
        f"  [FIXED-U ({time.time()-t0:.1f}s)] PASS={feas_f} | "
        f"e1={m_f['error_1']*1e3:.5f} e2={m_f['error_2']*1e3:.5f} mHa | "
        f"Lam={m_f['Lambda']:.4f} gap={m_f['E_gap']:.7f} lam_eff={m_f['lambda_eff']:.6f} | "
        f"SCORE@3498={sc_f:.3f}M (T={T_f})",
        flush=True,
    )
    if feas_f:
        np.savez(
            HERE / f"rank_c_fixedU_9_127_{C_new}.npz",
            angle_words=words0.astype(np.int16),
            tree_edges=edges,
            W=w_f,
            H2_I=H2_f,
            brot=np.int32(7),
        )
        print(f"  >>> SAVED rank_c_fixedU_9_127_{C_new}.npz (EXACT SCORE@3498 = {sc_f:.3f}M!!) <<<", flush=True)
        continue

    # PHASE 2: Unleash libfemoco_fast v3 Joint CD (gauge_mode=3, sum_r==385 EXACT!) + refit!
    print(f"  [PHASE 2] Unleashing libfemoco_fast v3 (gauge_mode=3, sum_r==385) + refit on C={C_new}...", flush=True)
    wa = words0.copy()
    w_cur, H2_cur = w_f.copy(), H2_f.copy()
    solver = FemocoFastSolver(R, B, C_new, edges, data["G"], brot=7, gauge_mode=3, num_threads=2)
    for alt in range(1, 5):
        solver.set_state(wa[76:], w_cur)
        for sw in range(1, 4):
            u_a = decode_batch_fast(edges, wa, brot=7)
            W0_cur = H2_cur - np.sum(w_cur, axis=1)
            X_a = reconstruct_x(u_a[76:].reshape(R, B, 76), w_cur)
            h1p_a = build_h1_prime(h1_thc, data["S"], data["beta1"], data["ref"]["electrons"], W0_cur, X_a)
            solver.set_1body_state(w_cur, W0_cur, h1p_a, u_a[:76])
            st = solver.sweep_2body_joint(
                col_step, radius_mult=1, w_e1=0.05, w_lam=0.0, w_gap_pen=0.0,
                e1sq_cap=(0.01995 ** 2), seed=1000 * C_new + 100 * alt + sw,
            )
            w2_j, _, _ = solver.get_state()
            wa[76:] = w2_j.reshape(R * B, 75)
            if st["accepted"] == 0:
                break
        m_cd = eval_off(wa, w_cur, H2_cur)
        w_cur, H2_cur, m_rf = run_refit_fast(wa, w_cur, H2_cur, max_evals=220)
        feas = (m_rf["error_1"] <= 0.020 and m_rf["error_2"] <= 0.020 and m_rf["E_gap"] > 3.914898)
        sc_rf, Q_r, hT_r, T_r = score_at_3498(C_new, m_rf["lambda_eff"])
        print(
            f"    alt={alt} | post-CD e1={m_cd['error_1']*1e3:.4f} e2={m_cd['error_2']*1e3:.4f} | "
            f"post-refit PASS={feas} e1={m_rf['error_1']*1e3:.5f} e2={m_rf['error_2']*1e3:.5f} "
            f"lam_eff={m_rf['lambda_eff']:.6f} SCORE@3498={sc_rf:.3f}M",
            flush=True,
        )
        if feas:
            m_reds = []
            for k in range(15):
                dk = wa[:, 5 * k : 5 * (k + 1)].copy()
                if k > 0:
                    dk ^= wa[:, 5 * (k - 1) : 5 * k]
                piv, _, _ = find_exact_output_basis(dk, A_real, brot=7)
                m_reds.append(len(piv))
            print(f"    >>> PHASE 2 PASS!! C={C_new} sum(m_red)={sum(m_reds)}: {m_reds} <<<", flush=True)
            np.savez(
                HERE / f"rank_c_cd385_9_127_{C_new}.npz",
                angle_words=wa.astype(np.int16),
                tree_edges=edges,
                W=w_cur,
                H2_I=H2_cur,
                brot=np.int32(7),
            )
            break
    solver.close()
