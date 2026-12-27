"""Definitive 90s Go/No-Go test for r=384 (slot 13 m=11111):
1. Start from GPU-polished w_pol (e2=19.759 mHa) + beta=0.25 gentle e1+e2 polish (keeps e2 <= 19.90!).
2. Run C++ pi_onebody_sa (sweeps=1500 ~ 45s) at that (W, o) to see if e1 drops < 19.98 mHa!
3. Run official dfthc_refit + Jacobi -> check PASS AND exact lambda_eff (need <= 46.90 to beat 385 net score!).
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

g = np.load(ASTRA / "guarded.npz")
ref = dict(np.load(ASTRA / "reference.npz"))
w0 = g["angle_words"].astype(np.int64)
edges = g["tree_edges"].astype(np.int64)
W0 = g["W"].astype(np.float64)
H2_0 = g["H2_I"].astype(np.float64)
o0 = H2_0 - W0.sum(1)

def pack_mat(M):
    return M[chem.i, chem.j] * chem.scale

# 1. Joint-plant slot 13 m=11111 + proven GPU polish (e2=19.759)
w_lin = peg.u7_to_lin(w0).copy()
wn = pje.try_plant_b2_joint(w_lin, W0, o0, 13, 31, alpha_ob=50.0)[0]
mod_slot = np.full(15, 4, dtype=np.int64); mod_slot[0] = 1; mod_slot[12] = 8; mod_slot[13] = 8
w_pol, W_p, e2_p = psg.full_polish(wn, W0, mod_slot, rounds=3)
print(f"[1] GPU polish: e2={e2_p:.4f} mHa", flush=True)

# 2. Gentle beta=0.25 alternating W + regularized o (keeping o close to o0 so E_gap stays ~3.92!)
u2 = chem.decode(((w_pol[76:] & 127) * chem.step).reshape(9, 127, 75), edges)
p_np = u2[..., chem.i] * u2[..., chem.j] * chem.scale
p_64 = torch.as_tensor(p_np, device=D, dtype=torch.float64)
G_64 = torch.as_tensor(ref["G"], device=D, dtype=torch.float64)
a_e, q_np = np.linalg.eigh(p_np @ p_np.transpose(0, 2, 1))
b_e, v_np = np.linalg.eigh((W_p.transpose(0,2,1)@p_np) @ (W_p.transpose(0,2,1)@p_np).transpose(0, 2, 1))
s_np = (np.maximum(a_e[..., None] * b_e[:, None, :], 0.0) + 2e-5) ** (-0.5)
q_64 = torch.as_tensor(q_np, device=D, dtype=torch.float64)
v_64 = torch.as_tensor(v_np, device=D, dtype=torch.float64)
s_64 = torch.as_tensor(s_np, device=D, dtype=torch.float64)

w_cur = (w_pol & 127).copy()
W_cur = W_p.copy()
o_cur = o0.copy()
beta = 0.25
for rnd in range(2):
    Xc = chem.factors(u2, W_cur)
    h1p = ref["h"] - chem.square(o_cur.ravel() @ Xc)
    ev, Q = np.linalg.eigh(h1p)
    u1 = chem.decode(w_cur[:76] * chem.step, edges)
    aa, bb = linear_sum_assignment(-np.abs(u1 @ Q))
    mu = np.empty_like(ev); mu[aa] = ev[bb]
    v_exact = pack_mat(ref["h"] - u1.T @ (mu[:, None] * u1))
    # Stronger ridge on o - o0 (1e-4) to prevent E_gap blowup!
    o_cur = np.linalg.solve(Xc @ Xc.T + 1e-4 * np.eye(Xc.shape[0]), Xc @ v_exact + 1e-4 * o0.ravel()).reshape(9, 45)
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
    r_opt = minimize(vg, np.zeros(W_cur.size), method="L-BFGS-B", jac=True, options={"maxiter": 30})
    W_cur = (W_base + q_64 @ (torch.as_tensor(r_opt.x, device=D, dtype=torch.float64).reshape(9, 127, 45) * s_64) @ v_64.mT).cpu().numpy()
    Xc = chem.factors(u2, W_cur)
    o_cur = np.linalg.solve(Xc @ Xc.T + 1e-4 * np.eye(Xc.shape[0]), Xc @ v_exact + 1e-4 * o0.ravel()).reshape(9, 45)
    w_cur, e1_now = crg.polish_onebody_fast(w_cur, W_cur, o_cur, mod_slot)
    e2_now = chem.exact(u2, W_cur, ref["G"]) * 1e3
    print(f"[2 rnd={rnd}] e1={e1_now*1e3:.4f} mHa | e2={e2_now:.4f} mHa", flush=True)

# 3. C++ pi_onebody_sa (1500 sweeps ~ 50s) to push e1 as low as possible!
w_cur, sa_i = rpsa.run_sa_on_table("gonogo_r384_s13", w_cur, W_cur, o_cur, sweeps=1500, t0=3e-6, t1=1e-10, seed=42)

# 4. Official dfthc_refit + Jacobi!
H2_cur = o_cur + W_cur.sum(1)
rpsa.certify_with_refit("gonogo_r384_s13", w_cur, W_init=W_cur, H2_init=H2_cur, max_evals=350)
