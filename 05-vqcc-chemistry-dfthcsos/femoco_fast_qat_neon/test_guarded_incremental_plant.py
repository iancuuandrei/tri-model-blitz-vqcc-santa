# SPDX-License-Identifier: Apache-2.0
"""Test TWO critical things directly on guarded.npz (preserving ALL 65 existing zero-mixed relations!):
  1. How much NEW error_2 slack does libfemoco_fast_v2 stepped CD unlock on guarded.npz
     WITHOUT breaking a SINGLE ONE of its 65 existing zero-mixed relations (sum(m_red)=385)?
  2. Exact cost of planting NEW zero-mixed parities on top of guarded.npz:
     - b0: P=1,2,3,4 on k=0, 1, 5, 7, 11 (currently m_red=30 -> biggest CCX hogs!)
     - b1: +1/+2 extra parities on k=2, 3, 4, 6, 8, 9, 10, 12, 13, 14 (currently m_red=23..24!)
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "2"

import math, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
VERIFIERS = BASE / "data" / "official" / "verifiers"
for _p in (str(HERE), str(VERIFIERS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dfthcsos.scoreinfra.dfthc_math import evaluate_dfthc_angle_words
from dfthcsos.scoreinfra.reference import UPPER_ENERGY
from fast_solver_engine import load_femoco_data, w_refit_fp64
from femoco_fast import FemocoFastSolver, decode_batch_fast
from femoco_parity_planter import A_REAL, PARITY_H, solve_best_g_for_parity
from general_fullxor_compiler import find_exact_output_basis

data = load_femoco_data(K_z=750)
zg = np.load(BASE / "sota_strike/chem_astra_8_127_50/guarded.npz", allow_pickle=False)
w0 = zg["W"].astype(np.float64)
H2_I0 = zg["H2_I"].astype(np.float64)
W0 = H2_I0 - np.sum(w0, axis=1)
words0 = zg["angle_words"].astype(np.int32)
edges = zg["tree_edges"].astype(np.int64)
R, B, C = w0.shape

def get_m_reds(wa):
    batches = wa.reshape(A_REAL, 15, 5).transpose(1, 0, 2)
    deltas = batches.copy()
    deltas[1:] ^= batches[:-1]
    return [len(find_exact_output_basis(deltas[k], A_REAL, brot=7, lowbits=4)[0]) for k in range(15)]

print(f"[BASE guarded.npz] m_reds={get_m_reds(words0)} (sum={sum(get_m_reds(words0))})", flush=True)

# 1. Test exact parity-preserving stepped CD on guarded.npz (gauge_mode=0: keep bit6^bit5 unchanged by step=4?
# Wait: in two's complement, w+4 can flip bit5 without flipping bit6 unless we stay inside same bit6^bit5 half!
# Check: on guarded.npz, what is the bit6^bit5 pattern?
b65 = ((words0 >> 6) ^ (words0 >> 5)) & 1
# Check how many words in guarded.npz have bit6^bit5 == 0 vs 1!
print(f"guarded bit6^bit5 == 1 count: {int(b65.sum())}/{words0.size}", flush=True)
# Check exact b0: P=1,2,3,4,5 pricing on k=0, 1, 5, 7, 11 DIRECTLY on guarded.npz!
# Use gauge_mode=0 (free 0..127) and price +/-1 moves that preserve bit6^bit5!
solver = FemocoFastSolver(R, B, C, edges, data["G"], brot=7, gauge_mode=0, num_threads=2)
solver.set_state(words0[76:], w0)
e2_0 = solver.exact_resync_error2()
f2_0 = e2_0 * e2_0
print(f"Solver base e2={e2_0*1e3:.6f} mHa", flush=True)

batches = words0.reshape(A_REAL, 15, 5).transpose(1, 0, 2)
deltas = batches.copy()
deltas[1:] ^= batches[:-1]

print("\n[NEW b0 PARITIES on k=0, 1, 5, 7, 11 (currently m_red=30)]:", flush=True)
print("  k  |  b0:P=1   P=2     P=3     P=4     P=5   |  b1:P=1   P=2", flush=True)
for k in [0, 1, 5, 7, 11]:
    c0_2b, a0_2b = solver.price_bitplane_batch(5 * k, 5 * k + 5, 0)
    c0 = np.full((A_REAL, 5), 2e-6, dtype=np.float64)
    c0[76:] = c0_2b
    c1_2b, a1_2b = solver.price_bitplane_batch(5 * k, 5 * k + 5, 1)
    c1 = np.full((A_REAL, 5), 8e-6, dtype=np.float64)
    c1[76:] = c1_2b
    dk = deltas[k]
    b0s = []
    for P in range(1, 6):
        dc, _, _, _ = solve_best_g_for_parity(((dk >> 0) & 1).astype(np.uint8), c0, P, n_restarts=8, n_iters=15, seed=k + P * 10)
        b0s.append((math.sqrt(f2_0 + dc) - e2_0) * 1e3)
    b1s = []
    for P in range(1, 3):
        dc, _, _, _ = solve_best_g_for_parity(((dk >> 1) & 1).astype(np.uint8), c1, P, n_restarts=8, n_iters=15, seed=k + P * 50)
        b1s.append((math.sqrt(f2_0 + dc) - e2_0) * 1e3)
    print(f" k={k:2d} | {b0s[0]:7.4f} {b0s[1]:7.4f} {b0s[2]:7.4f} {b0s[3]:7.4f} {b0s[4]:7.4f} | {b1s[0]:7.4f} {b1s[1]:7.4f}", flush=True)

# 2. Check how much e2 drops on guarded.npz when we ONLY allow step=4 on all 75 cols (gauge_mode=0)
# Wait: does step=4 preserve bit6^bit5? Check! If we do stepped CD with step=4 ONLY when b65 doesn't change,
# let's test step=1 on k=0 ONLY (leaves k=1..14 deltas' bit0/bit1 100% untouched because k=1 has no b0/b1 parities!)
col_step = np.zeros(75, dtype=np.int32)
col_step[0:5] = 1   # k=0 is 100% FREE on bit 0..4!
st = solver.sweep_2body_stepped(col_step, radius_mult=1, seed=42)
w2_after, _, _ = solver.get_state()
wa_after = words0.copy()
wa_after[76:] = w2_after.reshape(R * B, 75)
# Restore any entry where bit6^bit5 flipped!
bad_b65 = (((wa_after >> 6) ^ (wa_after >> 5)) & 1) != b65
if bad_b65.any():
    wa_after[bad_b65] = words0[bad_b65]
solver.set_state(wa_after[76:], w0)
e2_k0 = solver.exact_resync_error2()
print(f"\n[k=0 FREE CD] acc={st['accepted']} (bad_b65={int(bad_b65.sum())}) e2: {e2_0*1e3:.5f} -> {e2_k0*1e3:.5f} mHa | m_reds={get_m_reds(wa_after)}", flush=True)

# Now also test step=4 on ALL 75 cols (restoring any bit6^bit5 flip)!
col_step[:] = 4
st4 = solver.sweep_2body_stepped(col_step, radius_mult=1, seed=99)
w2_4, _, _ = solver.get_state()
wa4 = wa_after.copy()
wa4[76:] = w2_4.reshape(R * B, 75)
bad4 = (((wa4 >> 6) ^ (wa4 >> 5)) & 1) != b65
if bad4.any():
    wa4[bad4] = wa_after[bad4]
solver.set_state(wa4[76:], w0)
e2_4 = solver.exact_resync_error2()
print(f"[ALL-75 step=4 CD] acc={st4['accepted']} (bad_b65={int(bad4.sum())}) e2: {e2_k0*1e3:.5f} -> {e2_4*1e3:.5f} mHa | m_reds={get_m_reds(wa4)}", flush=True)
solver.close()
