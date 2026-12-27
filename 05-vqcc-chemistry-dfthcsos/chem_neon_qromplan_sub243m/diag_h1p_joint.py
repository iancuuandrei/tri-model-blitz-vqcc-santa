"""Quick 10s check: on guarded.npz, what is the EXACT e1 when planting b2 on slot 13
evaluated at FIXED guarded h1p_0 (separating one-body word damage from two-body h1p drift!)
AND how accurately does solving linear least-squares for o match h1p_0 on super_pareto_r384.npz?"""
import sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m")
ASTRA = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_8_127_50")
VDIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
REFIT_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\tools\dfthc-refit")
sys.path.insert(0, str(ASTRA))
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(REFIT_DIR))

import chem
import pareto_exact_gpu as peg
import pareto_joint_e1e2 as pje
import dfthc_refit as dr

g = np.load(ASTRA / "guarded.npz")
ref = dict(np.load(ASTRA / "reference.npz"))
w0 = g["angle_words"].astype(np.int64)
edges = g["tree_edges"].astype(np.int64)
W0 = g["W"].astype(np.float64)
H2_0 = g["H2_I"].astype(np.float64)
o0 = H2_0 - W0.sum(1)

u2_0 = chem.decode((w0[76:] * chem.step).reshape(9, 127, 75), edges)
X0 = chem.factors(u2_0, W0)
v0 = o0.ravel() @ X0
h1p_0 = ref["h"] - chem.square(v0)
ev0, Q0 = np.linalg.eigh(h1p_0)

def eval_e1_at(w1_u7, h1p):
    ev, Q = np.linalg.eigh(h1p)
    u1 = chem.decode(w1_u7 * chem.step, edges)
    aa, bb = linear_sum_assignment(-np.abs(u1 @ Q))
    mu = np.empty_like(ev); mu[aa] = ev[bb]
    return float(np.linalg.norm(u1.T @ (mu[:, None] * u1) - h1p)) * 1e3

print(f"Baseline e1(w0, h1p_0) = {eval_e1_at(w0[:76], h1p_0):.4f} mHa")

# 1. Check how much o-matching fixes h1p on super_pareto_r384.npz!
d = np.load(WORK / "super_pareto_r384.npz")
w384 = d["angle_words"].astype(np.int64)
W384 = d["W"].astype(np.float64)
u2_n = chem.decode((w384[76:] * chem.step).reshape(9, 127, 75), edges)
Xn = chem.factors(u2_n, W384)  # (405, P)
print(f"super_pareto_r384: ||o0@Xn - o0@X0|| = {np.linalg.norm(chem.square(o0.ravel()@Xn - v0))*1e3:.3f} mHa")
o_ls, _, _, _ = np.linalg.lstsq(Xn.T, v0, rcond=None)
o_ls = o_ls.reshape(9, 45)
h1p_ls = ref["h"] - chem.square(o_ls.ravel() @ Xn)
print(f"  After lstsq o_ls: ||o_ls@Xn - o0@X0|| = {np.linalg.norm(chem.square(o_ls.ravel()@Xn - v0))*1e3:.3f} mHa")
print(f"  e1(w0[:76], h1p_ls) = {eval_e1_at(w0[:76], h1p_ls):.4f} mHa (at UNCHANGED one-body words!)")
print(f"  ||o_ls||_1 = {np.abs(o_ls).sum():.4f} vs ||o0||_1 = {np.abs(o0).sum():.4f}")

# 2. Check ACTUAL one-body damage when planting b2 on slot 13/9/8/14 AT FIXED h1p_0!
w_lin = peg.u7_to_lin(w0)
g1, d1 = pje.compute_exact_pm4_costs_1b(w_lin, W0, o0)
g2, d2 = pje.compute_exact_pm4_costs_2b(w_lin, W0)
for sk in [13, 9, 8, 14, 12, 3]:
    for mb in [31, 30]:
        for alpha in [20.0, 200.0, 2000.0]:
            res = pje.try_plant_b2_joint(w_lin, W0, o0, sk, mb, alpha_ob=alpha, g1_cache=(g1, d1), g2_cache=(g2, d2))
            wn, e1_drift, e2n, fl1, fl2, L, H = res
            e1_fixed = eval_e1_at((wn & 127)[:76], h1p_0)
            if alpha in (20.0, 2000.0):
                print(f"  slot {sk:2d} m={mb:05b} alpha={alpha:6.1f}: e1(h1p_0)={e1_fixed:.3f} mHa (drift={e1_drift:.3f}) fl1={fl1:2d} | e2={e2n:.3f} fl2={fl2:3d}")
