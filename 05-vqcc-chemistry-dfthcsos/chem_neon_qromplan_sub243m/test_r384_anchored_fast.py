"""15s diagnostic + certification test for r384_s13 (slot 13 m=11111):
1. First run psg.full_polish (proven e2 = 19.71 mHa in 15s!) on our joint-planted slot 13 m=11111.
2. Check EXACT e2, ||o_ls@X - v0||, e1 at (W_pol, o_ls), and try gentle anchored beta in (0.1, 0.5, 2.0) starting from (W_pol, o_ls)!
3. Run 3s polish_onebody_fast + dfthc_refit directly!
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
from train import Objective, arr, D
import coded_qat_gpu as cq
import pareto_exact_gpu as peg
import pareto_super_gpu as psg
import pareto_joint_e1e2 as pje
import certify_r384_r383_gates as crg
import run_pi_onebody_sa as rpsa
import dfthc_refit as dr

g = np.load(ASTRA / "guarded.npz")
ref = dict(np.load(ASTRA / "reference.npz"))
w0 = g["angle_words"].astype(np.int64)
edges = g["tree_edges"].astype(np.int64)
W0 = g["W"].astype(np.float64)
H2_0 = g["H2_I"].astype(np.float64)
o0 = H2_0 - W0.sum(1)
u2_0 = chem.decode((w0[76:] * chem.step).reshape(9, 127, 75), edges)
v0 = o0.ravel() @ chem.factors(u2_0, W0)

# 1. Joint-plant slot 13 m=11111 (e1_fixed=20.467, e2=20.658)
w_lin = peg.u7_to_lin(w0).copy()
res = pje.try_plant_b2_joint(w_lin, W0, o0, 13, 31, alpha_ob=50.0)
wn = res[0]
mod_slot = np.full(15, 4, dtype=np.int64); mod_slot[0] = 1; mod_slot[12] = 8; mod_slot[13] = 8

# 2. Proven GPU polish on e2 (NO beta interference!)
t0 = time.time()
w_pol, W_p, e2_p = psg.full_polish(wn, W0, mod_slot, rounds=3)
print(f"[1] Proven psg.full_polish ({time.time()-t0:.1f}s): e2 = {e2_p:.4f} mHa", flush=True)

# 3. Check o_ls and gentle anchored refinement of (W, o) starting from (W_p, o_ls)
u2_p = chem.decode(((w_pol[76:] & 127) * chem.step).reshape(9, 127, 75), edges)
Xp = chem.factors(u2_p, W_p)
o_ls, _, _, _ = np.linalg.lstsq(Xp.T, v0, rcond=None)
o_ls = o_ls.reshape(9, 45)
dh1_ls = float(np.linalg.norm(chem.square(o_ls.ravel() @ Xp - v0))) * 1e3
print(f"[2] o_ls on W_p: ||o_ls@Xp - v0|| = {dh1_ls:.3f} mHa", flush=True)

# Check why beta=40 blew up: test gradient check on fit_W_o_h1p_anchored with beta=0.5!
p_np = u2_p[..., chem.i] * u2_p[..., chem.j] * chem.scale
p_64 = torch.as_tensor(p_np, device=D, dtype=torch.float64)
G_64 = torch.as_tensor(ref["G"], device=D, dtype=torch.float64)
vt_64 = torch.as_tensor(v0, device=D, dtype=torch.float64)
W_init = W_p.copy(); o_init = o_ls.copy()
a_e, q_np = np.linalg.eigh(p_np @ p_np.transpose(0, 2, 1))
b_e, v_np = np.linalg.eigh((W_init.transpose(0,2,1)@p_np) @ (W_init.transpose(0,2,1)@p_np).transpose(0, 2, 1))
s_np = (np.maximum(a_e[..., None] * b_e[:, None, :], 0.0) + 2e-5) ** (-0.5)
q_64 = torch.as_tensor(q_np, device=D, dtype=torch.float64)
v_64 = torch.as_tensor(v_np, device=D, dtype=torch.float64)
s_64 = torch.as_tensor(s_np, device=D, dtype=torch.float64)
W0_64 = torch.as_tensor(W_init, device=D, dtype=torch.float64)

# WAIT: Optimize W ONLY (with o solved CLOSED-FORM or held fixed at o_ls, alternating!) — much cleaner!
for beta in (0.5, 2.0, 10.0):
    o_cur = o_init.copy()
    W_cur = W_init.copy()
    for alt in range(3):
        o_t = torch.as_tensor(o_cur.reshape(-1), device=D, dtype=torch.float64)
        W_base = torch.as_tensor(W_cur, device=D, dtype=torch.float64)
        def vg(z_np):
            dw = torch.as_tensor(z_np, device=D, dtype=torch.float64).reshape(9, 127, 45)
            W = W_base + q_64 @ (dw * s_64) @ v_64.mT
            y = (W.mT @ p_64).reshape(-1, chem.P)
            res = y.T @ y - G_64
            dv = o_t @ y - vt_64
            loss = 0.25 * float((res * res).sum().item()) + 0.5 * beta * float((dv * dv).sum().item())
            # Note: y.shape=(405,P), g_y = y @ res + beta * outer(o_t, dv) -> WAIT!
            # Check: x3 = W.mT @ p_64 -> x3[r, a, p] = sum_b W[r, b, a] * p[r, b, p]
            # So dL/dW[r, b, a] = sum_p p[r, b, p] * g_x3[r, a, p] = (p_64 @ g_x3.mT)[r, b, a] !!
            g_y = y @ res + beta * torch.outer(o_t, dv)
            g_W = p_64 @ g_y.reshape(9, 45, chem.P).mT
            g_dw = (q_64.mT @ g_W @ v_64) * s_64
            return loss, g_dw.reshape(-1).cpu().numpy()
        r_opt = minimize(vg, np.zeros(W_cur.size), method="L-BFGS-B", jac=True, options={"maxiter": 40})
        dw_t = torch.as_tensor(r_opt.x, device=D, dtype=torch.float64).reshape(9, 127, 45)
        W_cur = (W_base + q_64 @ (dw_t * s_64) @ v_64.mT).cpu().numpy()
        Xc = chem.factors(u2_p, W_cur)
        o_cur, _, _, _ = np.linalg.lstsq(Xc.T, v0, rcond=None)
        o_cur = o_cur.reshape(9, 45)
    e2_c = chem.exact(u2_p, W_cur, ref["G"]) * 1e3
    dh1_c = float(np.linalg.norm(chem.square(o_cur.ravel() @ chem.factors(u2_p, W_cur) - v0))) * 1e3
    print(f"  [beta={beta:4.1f}] e2={e2_c:.4f} mHa, ||o@X - v0||={dh1_c:.4f} mHa, ||o||_1={np.abs(o_cur).sum():.2f}, ||W||_1={np.abs(W_cur).sum():.2f}", flush=True)
    if e2_c < 19.95 and dh1_c < 2.0:
        w_u7 = (w_pol & 127).copy()
        w_u7, e1_d = crg.polish_onebody_fast(w_u7, W_cur, o_cur, mod_slot)
        print(f"    -> after 3s one-body descent: e1={e1_d*1e3:.4f} mHa", flush=True)
        if e1_d * 1e3 > 19.95:
            w_u7, sa_i = rpsa.run_sa_on_table(f"r384_b{int(beta*10)}", w_u7, W_cur, o_cur, sweeps=1500, t0=3e-6, t1=1e-10, seed=55)
        H2_c = o_cur + W_cur.sum(1)
        rpsa.certify_with_refit(f"r384_b{int(beta*10)}", w_u7, W_init=W_cur, H2_init=H2_c, max_evals=300)
        break
