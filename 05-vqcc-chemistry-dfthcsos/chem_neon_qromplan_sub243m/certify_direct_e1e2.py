"""BREAKTHROUGH: DIRECT e1-MINIMIZING (W, o) ANCHORING + 4-GATE OFFICIAL CERTIFIER!
Key mathematical identity:
    e1 = || sum_j mu_j q_j q_j^T - (h - square(o @ X)) ||_F = || o @ X - pack(h - sum_j mu_j q_j q_j^T) ||_2 !
By replacing v0 = o0@X0 with v_exact = pack(h - sum_j mu_j q_j q_j^T) (recomputed via eigh(h1p)
each outer iteration!), solving o + Kronecker-preconditioned W directly minimizes (e2^2 + beta * e1^2)!
Tests r=384 (slot 13), r=383 (slots 13 & 9), r=382 (slots 13, 9, 8) and certifies ALL 4 OFFICIAL GATES!
"""
import sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment, minimize
import torch

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m")
ASTRA = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_8_127_50")
VDIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
REFIT_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\tools\dfthc-refit")
sys.path.insert(0, str(ASTRA))
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(REFIT_DIR))

import chem
from train import D
import coded_qat_gpu as cq
import pareto_exact_gpu as peg
import pareto_super_gpu as psg
import pareto_joint_e1e2 as pje
import certify_r384_r383_gates as crg
import run_pi_onebody_sa as rpsa
import dfthc_refit as dr

g = np.load(ASTRA / "guarded.npz")
ref = dict(np.load(ASTRA / "reference.npz"))
w_guard = g["angle_words"].astype(np.int64)
edges = g["tree_edges"].astype(np.int64)
W0 = g["W"].astype(np.float64)
H2_0 = g["H2_I"].astype(np.float64)
o0 = H2_0 - W0.sum(1)


def pack_mat(M):
    return M[chem.i, chem.j] * chem.scale


def direct_e1_e2_refit(w_u7, W_init, o_init, mod_slot, tag, beta=1.0, rounds=3):
    """Alternate:
      (a) Compute exact v_exact = pack(h - U1^T diag(mu) U1) at current (W, o)
      (b) Optimize (W, o) minimizing 0.25*e2^2 + 0.5*beta*||o@X - v_exact||^2 + tiny ridge on ||o - o0||^2
      (c) Fast 3s coded one-body descent on w_u7[:76] at new (W, o)
    Then hand straight to official dfthc_refit + Jacobi!
    """
    t0 = time.time()
    w_cur = w_u7.copy()
    W_cur = W_init.copy()
    o_cur = o_init.copy()
    u2 = chem.decode((w_cur[76:] * chem.step).reshape(9, 127, 75), edges)
    p_np = u2[..., chem.i] * u2[..., chem.j] * chem.scale
    p_64 = torch.as_tensor(p_np, device=D, dtype=torch.float64)
    G_64 = torch.as_tensor(ref["G"], device=D, dtype=torch.float64)

    a_e, q_np = np.linalg.eigh(p_np @ p_np.transpose(0, 2, 1))
    b_e, v_np = np.linalg.eigh((W_cur.transpose(0, 2, 1) @ p_np) @ (W_cur.transpose(0, 2, 1) @ p_np).transpose(0, 2, 1))
    s_np = (np.maximum(a_e[..., None] * b_e[:, None, :], 0.0) + 2e-5) ** (-0.5)
    q_64 = torch.as_tensor(q_np, device=D, dtype=torch.float64)
    v_64 = torch.as_tensor(v_np, device=D, dtype=torch.float64)
    s_64 = torch.as_tensor(s_np, device=D, dtype=torch.float64)

    for rnd in range(rounds):
        # 1. Exact v_exact = pack(h - sum_j mu_j q_j q_j^T) at current (W_cur, o_cur)
        Xc = chem.factors(u2, W_cur)
        h1p = ref["h"] - chem.square(o_cur.ravel() @ Xc)
        ev, Q = np.linalg.eigh(h1p)
        u1 = chem.decode((w_cur[:76] * chem.step), edges)
        aa, bb = linear_sum_assignment(-np.abs(u1 @ Q))
        mu = np.empty_like(ev); mu[aa] = ev[bb]
        v_exact = pack_mat(ref["h"] - u1.T @ (mu[:, None] * u1))

        # 2. Ridge-regularized closed-form o minimizing ||o@Xc - v_exact||^2 + lam_r * ||o - o0||^2
        # Keep ||o||_1 close to ||o0||_1 so lambda_eff doesn't blow up!
        lam_r = 1e-6
        A_sys = Xc @ Xc.T + lam_r * np.eye(Xc.shape[0])
        rhs_sys = Xc @ v_exact + lam_r * o0.ravel()
        o_cur = np.linalg.solve(A_sys, rhs_sys).reshape(9, 45)

        # 3. Kronecker-preconditioned W step minimizing 0.25*e2^2 + 0.5*beta*||o@X - v_exact||^2
        o_t = torch.as_tensor(o_cur.reshape(-1), device=D, dtype=torch.float64)
        vt_64 = torch.as_tensor(v_exact, device=D, dtype=torch.float64)
        W_base = torch.as_tensor(W_cur, device=D, dtype=torch.float64)

        def vg(z_np):
            dw = torch.as_tensor(z_np, device=D, dtype=torch.float64).reshape(9, 127, 45)
            W = W_base + q_64 @ (dw * s_64) @ v_64.mT
            y = (W.mT @ p_64).reshape(-1, chem.P)
            res = y.T @ y - G_64
            dv = o_t @ y - vt_64
            loss = 0.25 * float((res * res).sum().item()) + 0.5 * beta * float((dv * dv).sum().item())
            g_y = y @ res + beta * torch.outer(o_t, dv)
            g_W = p_64 @ g_y.reshape(9, 45, chem.P).mT
            g_dw = (q_64.mT @ g_W @ v_64) * s_64
            return loss, g_dw.reshape(-1).cpu().numpy()

        r_opt = minimize(vg, np.zeros(W_cur.size), method="L-BFGS-B", jac=True, options={"maxiter": 35})
        dw_t = torch.as_tensor(r_opt.x, device=D, dtype=torch.float64).reshape(9, 127, 45)
        W_cur = (W_base + q_64 @ (dw_t * s_64) @ v_64.mT).cpu().numpy()

        # Re-solve o closed-form after W update
        Xc = chem.factors(u2, W_cur)
        o_cur = np.linalg.solve(Xc @ Xc.T + lam_r * np.eye(Xc.shape[0]), Xc @ v_exact + lam_r * o0.ravel()).reshape(9, 45)

        # 4. Fast 3s coded one-body descent on w_cur[:76]!
        w_cur, e1_now = crg.polish_onebody_fast(w_cur, W_cur, o_cur, mod_slot)
        e2_now = chem.exact(u2, W_cur, ref["G"]) * 1e3
        print(f"  [{tag} rnd={rnd}] ({time.time()-t0:.1f}s) e1={e1_now*1e3:.4f} mHa | e2={e2_now:.4f} mHa | ||o||_1={np.abs(o_cur).sum():.2f}", flush=True)

    # Check official metrics and run dfthc_refit + Jacobi!
    H2_cur = o_cur + W_cur.sum(1)
    res_ref, m_ref = rpsa.certify_with_refit(tag, w_cur, W_init=W_cur, H2_init=H2_cur, max_evals=350)
    return res_ref, m_ref, w_cur, W_cur, H2_cur


def main():
    w_lin = peg.u7_to_lin(w_guard).copy()
    cur_w = w_lin.copy()
    cur_W = W0.copy()
    cur_o = o0.copy()
    cur_mod = np.full(15, 4, dtype=np.int64)
    cur_mod[0] = 1

    # Chain: slot 13 (r=23->22), slot 9 (r=23->22), slot 8 (r=24->23), slot 14 (r=23->22)!
    for step_i, (sk, m_best, tag) in enumerate([
        (13, 31, "direct_r384_s13"),
        (9, 31, "direct_r383_s13_s9"),
        (8, 31, "direct_r382_s13_s9_s8"),
        (14, 31, "direct_r381_s13_s9_s8_s14"),
    ]):
        print(f"\n================ STEP {step_i+1}: {tag} (slot {sk}) ================", flush=True)
        res = pje.try_plant_b2_joint(cur_w, cur_W, cur_o, sk, m_best, alpha_ob=50.0)
        wn = res[0]
        new_mod = cur_mod.copy()
        new_mod[sk] = 8
        if sk > 0:
            new_mod[sk - 1] = max(new_mod[sk - 1], 8)
        # First GPU polish e2 down to ~19.75 mHa!
        w_pol, W_p, e2_p = psg.full_polish(wn, cur_W, new_mod, rounds=3)
        print(f"  After GPU 2b polish: e2={e2_p:.4f} mHa", flush=True)
        if e2_p > 20.15:
            print("  e2 > 20.15, stopping.", flush=True)
            break
        # Direct e1+e2 refit + official dfthc_refit!
        ref_res, m_res, w_u7_best, _, _ = direct_e1_e2_refit(w_pol & 127, W_p, cur_o, new_mod, tag, beta=1.0, rounds=3)
        if ref_res is not None and m_res["error_1"] <= 0.02 and m_res["error_2"] <= 0.02 and m_res["E_gap"] > 3.914898:
            W_opt, H2_opt = ref_res
            cur_w = peg.u7_to_lin(w_u7_best)
            cur_W = W_opt
            cur_o = H2_opt - W_opt.sum(1)
            cur_mod = new_mod
            print(f"  *** {tag} CERTIFIED ALL 4 GATES PASS! leff={m_res['lambda_eff']:.6f} ***", flush=True)
        else:
            print(f"  {tag} failed 4-gate refit; stopping chain.", flush=True)
            break


if __name__ == "__main__":
    main()
