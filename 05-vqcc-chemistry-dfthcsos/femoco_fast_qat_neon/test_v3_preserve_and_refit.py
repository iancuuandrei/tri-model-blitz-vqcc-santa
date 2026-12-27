# SPDX-License-Identifier: Apache-2.0
"""Test gauge_mode=3 (100% preserves all 65 zero-mixed relations -> sum(m_red)==385!)
with libfemoco_fast v3 joint (e2^2, e1^2, Lambda, E_gap) CD + dr.refit on guarded.npz!
Also dumps the EXACT existing bit-1 zero-mixed relations on k=0..14!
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
from dfthcsos.scoreinfra.dfthc_math import build_h1_prime, evaluate_dfthc_angle_words, reconstruct_x
from dfthcsos.scoreinfra.reference import UPPER_ENERGY
from fast_solver_engine import load_femoco_data
from femoco_fast import FemocoFastSolver, decode_batch_fast
from general_fullxor_compiler import find_exact_output_basis

torch.set_num_threads(2)
data = load_femoco_data(K_z=750)
h1_thc = data["ref"]["oei"] - 0.5 * np.einsum("prrq->pq", data["ref"]["tei"])
zg = np.load(BASE / "sota_strike/chem_astra_8_127_50/guarded.npz", allow_pickle=False)
w0 = zg["W"].astype(np.float64)
H2_I0 = zg["H2_I"].astype(np.float64)
W0 = H2_I0 - np.sum(w0, axis=1)
words0 = zg["angle_words"].astype(np.int32)
edges = zg["tree_edges"].astype(np.int64)
R, B, C_dim = w0.shape
A_real = words0.shape[0]

# Print EXACT non-pivot relations per loader on guarded.npz!
print("=== EXACT EXISTING ZERO-MIXED RELATIONS ON guarded.npz ===")
for k in range(15):
    dk = words0[:, 5*k:5*(k+1)].copy()
    if k > 0:
        dk ^= words0[:, 5*(k-1):5*k]
    piv, R_mat, _ = find_exact_output_basis(dk, A_real, brot=7)
    dep = [o for o in range(35) if o not in piv and o % 7 != 6]
    rels = []
    for o in dep:
        supp = [piv[i] for i in range(len(piv)) if R_mat[o, i]]
        all_o = sorted(supp + [o])
        rels.append("+".join(f"j{x//7}b{x%7}" for x in all_o))
    print(f"  k={k:2d} (m={len(piv):2d}): {rels}")

# Now test gauge_mode=3 joint CD preserving sum(m_red) == 385!
col_step = np.full(75, 4, dtype=np.int32)
for k in (0, 1, 5, 7, 11):
    col_step[5*k:5*(k+1)] = 1

solver = FemocoFastSolver(R, B, C_dim, edges, data["G"], brot=7, gauge_mode=3, num_threads=2)
solver.set_state(words0[76:], w0)
wa = words0.copy()

# Run 4 joint sweeps with exact KKT weight w_e1=0.0226 (and gently pushing e2 down!)
for sw in range(1, 5):
    u_a = decode_batch_fast(edges, wa, brot=7)
    X_a = reconstruct_x(u_a[76:].reshape(R, B, 76), w0)
    h1p_a = build_h1_prime(h1_thc, data["S"], data["beta1"], data["ref"]["electrons"], W0, X_a)
    solver.set_1body_state(w0, W0, h1p_a, u_a[:76])
    t_s = time.time()
    w_e1_val = 0.0226 if sw <= 2 else 0.015
    st = solver.sweep_2body_joint(
        col_step, radius_mult=1, w_e1=w_e1_val, w_lam=0.0001, w_gap_pen=0.0,
        e1sq_cap=(0.01999 ** 2), seed=100 + sw * 73,
    )
    w2_j, _, _ = solver.get_state()
    wa[76:] = w2_j.reshape(R * B, 75)
    mj = evaluate_dfthc_angle_words(
        wa, w0, W0, data["S"], data["beta1"], data["ref"],
        brot=7, tree_edges=edges, energy_upper=UPPER_ENERGY,
    )
    print(
        f"[PRESERVE-385 JOINT SWEEP {sw} ({time.time()-t_s:.1f}s)] acc={st['accepted']:4d} | "
        f"e1={mj['error_1']*1e3:.6f} e2={mj['error_2']*1e3:.6f} mHa | "
        f"Lam={mj['Lambda']:.5f} E_gap={mj['E_gap']:.9f} lam_eff={mj['lambda_eff']:.6f}",
        flush=True,
    )

solver.close()

m_reds = []
for k in range(15):
    dk = wa[:, 5*k:5*(k+1)].copy()
    if k > 0:
        dk ^= wa[:, 5*(k-1):5*k]
    piv, _, _ = find_exact_output_basis(dk, A_real, brot=7)
    m_reds.append(len(piv))
print(f"CHECK sum(m_red) = {sum(m_reds)} (must be 385!): {m_reds}", flush=True)

# Now run dr.refit on wa to measure EXACT post-refit lambda_eff drop!
u_all = decode_batch_fast(edges, wa, brot=7)
def off_fn(w_in, W_in):
    return evaluate_dfthc_angle_words(
        wa, w_in, W_in, data["S"], data["beta1"], data["ref"],
        brot=7, tree_edges=edges, energy_upper=UPPER_ENERGY,
    )
P = dr.Problem(
    u_all, w0, H2_I0, data["S"], data["beta1"],
    data["ref"]["oei"], data["ref"]["tei"], data["ref"]["electrons"],
    data["ref"]["ecore"], UPPER_ENERGY, off_fn,
)
y0 = P.y0()
q0 = P.evaluate(np.where(np.abs(y0) >= dr.ZERO_HOLD, y0, 0.0))
o0 = P.official(y0)
e2m = q0["e2"] + (19.998 - o0["error_2"] * 1e3)
gapm = q0["gap"] + (3.914898 + 1e-6 - o0["E_gap"])
e1m = None if o0["error_1"] * 1e3 < 19.5 else (q0["e1"] + (19.998 - o0["error_1"] * 1e3))

t_r = time.time()
rf = dr.refit(P, y0, (e1m, e2m, gapm), max_evals=350)
y_best = rf["y"]
stop_s = rf["stop"]
if y_best is None:
    pr = pw.penalty_refit(P, y0, e2_mHa=e2m, gap_Ha=gapm, e1_cap_mHa=19.998, max_evals=350, rho=1e-2)
    y_best = pr["y"]
    stop_s = f"pen:{pr['stop']}"
w_r, wB_r = P.split(y_best)
W_r = wB_r - np.sum(w_r, axis=1)
mr = off_fn(w_r, W_r)
print(
    f">>> AFTER dr.refit ({time.time()-t_r:.1f}s, stop={stop_s}): "
    f"e1={mr['error_1']*1e3:.6f} e2={mr['error_2']*1e3:.6f} mHa | "
    f"Lam={mr['Lambda']:.5f} E_gap={mr['E_gap']:.9f} lam_eff={mr['lambda_eff']:.6f} "
    f"(delta={mr['lambda_eff']-46.862097:+.6f}) <<<",
    flush=True,
)
