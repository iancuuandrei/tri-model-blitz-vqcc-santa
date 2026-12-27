# SPDX-License-Identifier: Apache-2.0
"""Fast Exact-FP64 Rank-C Test on (9, 127, 44), (9, 127, 43), (9, 127, 42):
  Mode A: bit0-locked (col_step = [1]*5 + [2]*70) -> ALL 10 coded loaders stay 4|7 C-4 (m_red=25)!
  Mode B: unconstrained brot=7 (col_step = [1]*75) -> exact brot=7 feasibility floor!
Uses libfemoco_fast v3 Joint CD (gauge_mode=3, e1sq_cap=1.0) + exact FP64 dr.Problem L-BFGS + dr.refit!
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "3"

import sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
VERIFIERS = BASE / "data/official/verifiers"
MANWITHACAT = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\tools\dfthc-refit")
for _p in (str(HERE), str(VERIFIERS), str(MANWITHACAT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dfthc_refit as dr
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
from dfthcsos.scoreinfra.dfthc_math import build_h1_prime, evaluate_dfthc_angle_words, reconstruct_x
from dfthcsos.scoreinfra.reference import UPPER_ENERGY
from fast_solver_engine import load_femoco_data
from femoco_fast import FemocoFastSolver, decode_batch_fast
from general_fullxor_compiler import find_exact_output_basis

data = load_femoco_data(K_z=750)
h1_thc = data["ref"]["oei"] - 0.5 * np.einsum("prrq->pq", data["ref"]["tei"])

zg = np.load(BASE / "sota_strike/chem_astra_8_127_50/guarded.npz", allow_pickle=False)
w0 = zg["W"].astype(np.float64)
H2_I0 = zg["H2_I"].astype(np.float64)
words0 = zg["angle_words"].astype(np.int32)
edges = zg["tree_edges"].astype(np.int64)
R, B, C0 = w0.shape
A_real = words0.shape[0]
u0 = decode_batch_fast(edges, words0, brot=7)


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


def score_3498(C_val, lam_eff):
    sf = SpinFreeData_V1(R=R, B=B, C=C_val, N=76, chi=10, beta=7)
    oq = sf.outer_state_prep_qubit_cost()
    iq = sf.inner_state_prep_qubit_cost()
    hT = sf.outer_state_prep() + sf.inner_state_prep() + sf.givens_rotations()
    Q = oq["persistent"] + iq["persistent"] + 35 + max(oq["temporary"], iq["temporary"], 82)
    T = hT + 2 * 3498
    return (Q * T * lam_eff) / 1e6, Q, hT, T


def make_problem(words, w_in, H2_in):
    u_all = decode_batch_fast(edges, words, brot=7)
    def off_fn(w_x, W_x):
        return evaluate_dfthc_angle_words(
            words, w_x, W_x, data["S"], data["beta1"], data["ref"],
            brot=7, tree_edges=edges, energy_upper=UPPER_ENERGY,
        )
    return dr.Problem(
        u_all, w_in, H2_in, data["S"], data["beta1"],
        data["ref"]["oei"], data["ref"]["tei"], data["ref"]["electrons"],
        data["ref"]["ecore"], UPPER_ENERGY, off_fn,
    )


def exact_lbfgs_feasible(P, y_start, max_evals=120, w_obj=0.05, e2_tgt=19.995, e1_tgt=19.995, gap_tgt=3.914905):
    y0 = np.asarray(y_start, np.float64)
    q0 = P.evaluate(y0)
    o0 = P.official(y0)
    e2_m = q0["e2"] + (e2_tgt - o0["error_2"] * 1e3)
    e1_m = q0["e1"] + (e1_tgt - o0["error_1"] * 1e3)
    gp_m = q0["gap"] + (gap_tgt - o0["E_gap"])
    best = [float("inf"), y0.copy()]
    best_feas = [float("inf"), None]

    def f(x):
        q = P.evaluate(x)
        v2 = max(0.0, q["e2"] - e2_m)
        v1 = max(0.0, q["e1"] - e1_m)
        vg = max(0.0, gp_m - q["gap"])
        if w_obj == 0.0:
            val = q["e2"] + 0.5 * v1 * v1 + 500.0 * vg * vg
            g = (5e5 / max(q["e2"], 1e-6)) * q["g"][2]
            if v1 > 0.0:
                g = g + v1 * (5e5 / max(q["e1"], 1e-6)) * q["g"][1]
            if vg > 0.0:
                g = g - 1000.0 * vg * q["g"][3]
        else:
            val = w_obj * q["obj"] + 2.0 * v2 * v2 + 2.0 * v1 * v1 + 2000.0 * vg * vg
            g = w_obj * q["g"][0].copy()
            if v2 > 0.0:
                g += 4.0 * v2 * (5e5 / max(q["e2"], 1e-6)) * q["g"][2]
            if v1 > 0.0:
                g += 4.0 * v1 * (5e5 / max(q["e1"], 1e-6)) * q["g"][1]
            if vg > 0.0:
                g -= 4000.0 * vg * q["g"][3]
        if val < best[0]:
            best[0], best[1] = val, x.copy()
        if v2 == 0.0 and v1 == 0.0 and vg == 0.0 and q["obj"] < best_feas[0]:
            best_feas[0], best_feas[1] = q["obj"], x.copy()
        return val, g

    minimize(f, y0, jac=True, method="L-BFGS-B", options=dict(maxfun=max_evals, maxiter=max_evals, maxcor=25, ftol=1e-14))
    y_pick = best_feas[1] if best_feas[1] is not None else best[1]
    return y_pick, P.official(y_pick)


def run_mode(tag, C_new, col_step, max_alts=7):
    t0 = time.time()
    print(f"\n=== [{tag}] (9, 127, C={C_new}) [RC={9*C_new}] ===", flush=True)
    w_cur, H2_cur = svd_procrustes(w0, H2_I0, u0, C_new)
    wa = words0.copy()
    # Initial quick W fit
    P0 = make_problem(wa, w_cur, H2_cur)
    y_cur, m_cur = exact_lbfgs_feasible(P0, P0.y0(), max_evals=60, w_obj=0.0)
    w_cur, H2_cur = P0.split(y_cur)
    print(f"  alt=0 ({time.time()-t0:4.1f}s) | e1={m_cur['error_1']*1e3:.4f} e2={m_cur['error_2']*1e3:.4f} mHa | Lam={m_cur['Lambda']:.2f} gap={m_cur['E_gap']:.5f} lam_eff={m_cur['lambda_eff']:.4f}", flush=True)

    solver = FemocoFastSolver(R, B, C_new, edges, data["G"], brot=7, gauge_mode=3, num_threads=3)
    passed = False
    for alt in range(1, max_alts + 1):
        solver.set_state(wa[76:], w_cur)
        acc_tot = 0
        for sw in range(1, 5):
            u_a = decode_batch_fast(edges, wa, brot=7)
            W0_cur = H2_cur - np.sum(w_cur, axis=1)
            X_a = reconstruct_x(u_a[76:].reshape(R, B, 76), w_cur)
            h1p_a = build_h1_prime(h1_thc, data["S"], data["beta1"], data["ref"]["electrons"], W0_cur, X_a)
            solver.set_1body_state(w_cur, W0_cur, h1p_a, u_a[:76])
            st = solver.sweep_2body_joint(
                col_step, radius_mult=2, w_e1=0.04, w_lam=0.0, w_gap_pen=0.0,
                e1sq_cap=1.0, seed=9000 * C_new + 100 * alt + sw,
            )
            acc_tot += st["accepted"]
            w2_j, _, _ = solver.get_state()
            wa[76:] = w2_j.reshape(R * B, 75)
            if st["accepted"] == 0:
                break
        Pa = make_problem(wa, w_cur, H2_cur)
        y_a, m_a = exact_lbfgs_feasible(Pa, Pa.y0(), max_evals=70, w_obj=0.0)
        w_cur, H2_cur = Pa.split(y_a)
        print(
            f"  alt={alt} ({time.time()-t0:4.1f}s) acc={acc_tot:4d} | "
            f"e1={m_a['error_1']*1e3:.4f} e2={m_a['error_2']*1e3:.4f} mHa | "
            f"Lam={m_a['Lambda']:.2f} gap={m_a['E_gap']:.6f} lam_eff={m_a['lambda_eff']:.5f}",
            flush=True,
        )
        if m_a["error_2"] * 1e3 < 19.85 and m_a["error_1"] * 1e3 < 20.0:
            # Polish lambda_eff with exact dr.refit!
            y_p, m_p = exact_lbfgs_feasible(Pa, y_a, max_evals=160, w_obj=0.025, e2_tgt=19.997, e1_tgt=19.997)
            q_p = Pa.evaluate(y_p)
            e2m = q_p["e2"] + (19.9985 - m_p["error_2"] * 1e3)
            gpm = q_p["gap"] + (3.914898 + 2e-6 - m_p["E_gap"])
            e1m = None if m_p["error_1"] * 1e3 < 19.7 else (q_p["e1"] + (19.9985 - m_p["error_1"] * 1e3))
            rf = dr.refit(Pa, y_p, (e1m, e2m, gpm), max_evals=220)
            if rf["y"] is not None:
                m_rf = Pa.official(rf["y"])
                if m_rf["error_1"] <= 0.020 and m_rf["error_2"] <= 0.020 and m_rf["E_gap"] > 3.914898:
                    y_p, m_p = rf["y"], m_rf
            feas = (m_p["error_1"] <= 0.020 and m_p["error_2"] <= 0.020 and m_p["E_gap"] > 3.914898)
            m_reds = []
            for k in range(15):
                dk = wa[:, 5 * k : 5 * (k + 1)].copy()
                if k > 0:
                    dk ^= wa[:, 5 * (k - 1) : 5 * k]
                piv, _, _ = find_exact_output_basis(dk, A_real, brot=7)
                m_reds.append(len(piv))
            sc, Q, hT, T = score_3498(C_new, m_p["lambda_eff"])
            print(
                f"  >>> [{tag}] PASS={feas} C={C_new}: e1={m_p['error_1']*1e3:.6f} e2={m_p['error_2']*1e3:.6f} mHa | "
                f"Lam={m_p['Lambda']:.3f} gap={m_p['E_gap']:.7f} lam_eff={m_p['lambda_eff']:.6f} | "
                f"sum_r={sum(m_reds)} {m_reds} | SCORE@3498={sc:.3f}M <<<",
                flush=True,
            )
            if feas:
                w_f, H2_f = Pa.split(y_p)
                np.savez(
                    HERE / f"rank_c_{tag}_9_127_{C_new}.npz",
                    angle_words=wa.astype(np.int16),
                    tree_edges=edges,
                    W=w_f,
                    H2_I=H2_f,
                    brot=np.int32(7),
                )
                passed = True
                break
    solver.close()
    return passed


step2 = np.full(75, 2, dtype=np.int32)
step2[:5] = 1
step1 = np.ones(75, dtype=np.int32)

# Priority 1: bit0-locked (ALL 10 coded loaders stay 4|7 C-4 at m_red=25!) on C=44, 43, 42!
for C_t in (44, 43, 42):
    ok = run_mode("step2_bit0lock", C_t, step2, max_alts=6)
    if not ok:
        # Check unconstrained step=1 immediately to know true brot=7 limit!
        run_mode("step1_free", C_t, step1, max_alts=6)
        break
