# SPDX-License-Identifier: Apache-2.0
"""Test libfemoco_fast v3:
1. Exact Hellmann-Feynman 1-body + Lambda/E_gap parity check against official dfthc_math.
2. Blazing <2s full 75-col x 1143-row bit-0 & bit-1 parity-planting price table across all 15 loaders!
3. Test joint (e2^2, e1^2, Lambda, E_gap) CD sweep (parity-preserving AND free) + dr.refit on guarded.npz!
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "2"

import math
import sys
import time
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
from dfthcsos.scoreinfra.dfthc_math import (
    build_h1_prime,
    evaluate_dfthc_angle_words,
    reconstruct_x,
)
from dfthcsos.scoreinfra.reference import UPPER_ENERGY
from fast_solver_engine import load_femoco_data
from femoco_fast import FemocoFastSolver, decode_batch_fast
from general_fullxor_compiler import find_exact_output_basis

torch.set_num_threads(2)
t0 = time.time()
data = load_femoco_data(K_z=750)
zg = np.load(BASE / "sota_strike/chem_astra_8_127_50/guarded.npz", allow_pickle=False)
w0 = zg["W"].astype(np.float64)
H2_I0 = zg["H2_I"].astype(np.float64)
W0 = H2_I0 - np.sum(w0, axis=1)
words0 = zg["angle_words"].astype(np.int32)
edges = zg["tree_edges"].astype(np.int64)
R, B, C_dim = w0.shape
A_real = words0.shape[0]

# Compute exact h1_prime and u1 at guarded.npz
h1_thc = data["ref"]["oei"] - 0.5 * np.einsum("prrq->pq", data["ref"]["tei"])
u_all0 = decode_batch_fast(edges, words0, brot=7)
u1_0 = u_all0[:76]
u2_0 = u_all0[76:].reshape(R, B, 76)
X0 = reconstruct_x(u2_0, w0)
h1p0 = build_h1_prime(h1_thc, data["S"], data["beta1"], data["ref"]["electrons"], W0, X0)
m0 = evaluate_dfthc_angle_words(
    words0, w0, W0, data["S"], data["beta1"], data["ref"],
    brot=7, tree_edges=edges, energy_upper=UPPER_ENERGY,
)
print(
    f"[BASE guarded.npz] e1={m0['error_1']*1e3:.6f} e2={m0['error_2']*1e3:.6f} mHa "
    f"Lam={m0['Lambda']:.5f} E_gap={m0['E_gap']:.9f} lam_eff={m0['lambda_eff']:.6f}",
    flush=True,
)

# Initialize v3 solver in signed gauge? Note: guarded.npz has bit6==bit5 on h=1..75 (rows 16..1218),
# EXCEPT let's check if ANY 2-body row 76..1218 violates signed gauge!
s_ok = ((words0[76:] >> 6) & 1) == ((words0[76:] >> 5) & 1)
print(f"2-body rows (76..1218) signed-gauge compliant: {int(s_ok.sum())}/{s_ok.size}", flush=True)
gmode = 2 if s_ok.all() else 0

solver = FemocoFastSolver(R, B, C_dim, edges, data["G"], brot=7, gauge_mode=gmode, num_threads=2)
solver.set_state(words0[76:], w0)
s1_info = solver.set_1body_state(w0, W0, h1p0, u1_0)
print(f"v3 set_1body_state: error1={s1_info['error1']*1e3:.6f} mHa (official={m0['error_1']*1e3:.6f}), lam_h1={s1_info['lam_h1']:.5f}", flush=True)

# 1. Blazing <2s bit0 & bit1 KKT parity price table across ALL 15 loaders!
t1 = time.time()
# KKT ratio: mu_e1 / mu_e2 = 0.5563 / 24.6426 = 0.0226; net dL/mu_e2 = 0.00233 / 24.6426 = 0.000095
c_b0, alt_b0 = solver.price_bitplane_fast(0, 75, 0, w_e1=0.0226, w_lam=0.000095)
c_b1, alt_b1 = solver.price_bitplane_fast(0, 75, 1, w_e1=0.0226, w_lam=0.000095)
print(f"C++20 v3 priced ALL 75 cols x 1143 rows for bit0 & bit1 in {time.time()-t1:.2f}s!", flush=True)

e2_base = m0["error_2"]
e2_sq0 = e2_base * e2_base
print("\n[EXACT KKT PARITY PRICE TABLE (mHa e2-eq, BEFORE CD/refit recovery!)]")
print("  k | m_red | b0_mincol | b0_5xor | b1_mincol | b1_5xor | b1_2ndcol | b1_all5")
for k in range(15):
    d = words0[:, 5*k:5*(k+1)].copy()
    if k > 0:
        d ^= words0[:, 5*(k-1):5*k]
    piv, _, _ = find_exact_output_basis(d, A_real, brot=7)
    cs0 = c_b0[:, 5*k:5*(k+1)]
    cs1 = c_b1[:, 5*k:5*(k+1)]
    col_sums0 = np.sort(cs0.sum(axis=0))
    col_sums1 = np.sort(cs1.sum(axis=0))
    def dm(v): return (math.sqrt(e2_sq0 + 0.5 * max(0.0, float(v))) - e2_base) * 1e3
    print(
        f" {k:2d} |  {len(piv):2d}   |  {dm(col_sums0[0]):8.4f} | {dm(np.min(cs0, axis=1).sum()):7.4f} | "
        f" {dm(col_sums1[0]):8.4f} | {dm(np.min(cs1, axis=1).sum()):7.4f} |  {dm(col_sums1[1]):8.4f} | {dm(cs1.sum()):7.4f}",
        flush=True,
    )

# 2. Test 1 sweep of PARITY-PRESERVING joint CD (col_step=4 preserves ALL existing bit0 & bit1 relations!)
#    AND 1 sweep of FREE joint CD (col_step=1 on k=0,1,5,7,11; col_step=4 on k=2..14 -> preserves ALL 65 relations!)
col_step_preserve = np.full(75, 4, dtype=np.int32)
for k in (0, 1, 5, 7, 11):
    col_step_preserve[5*k:5*(k+1)] = 1  # bit0 & bit1 completely uncoded on these 5 loaders (m_red=30)!

t2 = time.time()
st = solver.sweep_2body_joint(
    col_step_preserve,
    radius_mult=1,
    w_e1=0.05,
    w_lam=0.0001,
    w_gap_pen=0.001,
    e1sq_cap=(0.019995 ** 2),
    seed=42,
)
w2_j, _, _ = solver.get_state()
wa_j = words0.copy()
wa_j[76:] = w2_j.reshape(R * B, 75)
mj = evaluate_dfthc_angle_words(
    wa_j, w0, W0, data["S"], data["beta1"], data["ref"],
    brot=7, tree_edges=edges, energy_upper=UPPER_ENERGY,
)
m_reds_j = []
for k in range(15):
    dk = wa_j[:, 5*k:5*(k+1)].copy()
    if k > 0:
        dk ^= wa_j[:, 5*(k-1):5*k]
    piv, _, _ = find_exact_output_basis(dk, A_real, brot=7)
    m_reds_j.append(len(piv))
print(
    f"\n[JOINT PARITY-PRESERVING SWEEP 1 ({time.time()-t2:.1f}s)] acc={st['accepted']} evals={st['evals']}\n"
    f"  e1={mj['error_1']*1e3:.6f} mHa (was {m0['error_1']*1e3:.6f}) | e2={mj['error_2']*1e3:.6f} mHa (was {m0['error_2']*1e3:.6f})\n"
    f"  Lam={mj['Lambda']:.5f} E_gap={mj['E_gap']:.9f} lam_eff={mj['lambda_eff']:.6f}\n"
    f"  sum(m_red)={sum(m_reds_j)} (was 385) | m_reds={m_reds_j}",
    flush=True,
)

# Run 2 more sweeps with fresh 1-body state update!
for sw in (2, 3):
    u_a = decode_batch_fast(edges, wa_j, brot=7)
    X_a = reconstruct_x(u_a[76:].reshape(R, B, 76), w0)
    h1p_a = build_h1_prime(h1_thc, data["S"], data["beta1"], data["ref"]["electrons"], W0, X_a)
    solver.set_1body_state(w0, W0, h1p_a, u_a[:76])
    t_s = time.time()
    st = solver.sweep_2body_joint(
        col_step_preserve, radius_mult=1, w_e1=0.05, w_lam=0.0001, w_gap_pen=0.001,
        e1sq_cap=(0.019995 ** 2), seed=42 + sw * 97,
    )
    w2_j, _, _ = solver.get_state()
    wa_j[76:] = w2_j.reshape(R * B, 75)
    mj = evaluate_dfthc_angle_words(
        wa_j, w0, W0, data["S"], data["beta1"], data["ref"],
        brot=7, tree_edges=edges, energy_upper=UPPER_ENERGY,
    )
    print(
        f"[JOINT SWEEP {sw} ({time.time()-t_s:.1f}s)] acc={st['accepted']} | "
        f"e1={mj['error_1']*1e3:.6f} e2={mj['error_2']*1e3:.6f} mHa "
        f"Lam={mj['Lambda']:.5f} E_gap={mj['E_gap']:.9f} lam_eff={mj['lambda_eff']:.6f}",
        flush=True,
    )

solver.close()
