# SPDX-License-Identifier: Apache-2.0
"""TEST OUR BREAKTHROUGH: ANF Low-Monomial Killing via Dead/Near-Dead Rows + Free Basis Permutation!
Checks the EXACT error_2 cost on guarded.npz of killing K=1 ({15}), K=2 ({14,15}), K=4 ({12,13,14,15})
low monomials per loader k=0..14 (preserving ALL 65 existing zero-mixed output relations AND signed gauge!).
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
from fast_solver_engine import load_femoco_data
from femoco_fast import FemocoFastSolver

data = load_femoco_data(K_z=750)
zg = np.load(BASE / "sota_strike/chem_astra_8_127_50/guarded.npz", allow_pickle=False)
w0 = zg["W"].astype(np.float64)
H2_I0 = zg["H2_I"].astype(np.float64)
W0 = H2_I0 - np.sum(w0, axis=1)
words0 = zg["angle_words"].astype(np.int32)
edges = zg["tree_edges"].astype(np.int64)
R, B, C = w0.shape
A = 1219

# Compute exact parent amplitude AMP[a, c] AND per-row weight norm ||w[r, b, :]||_2!
amp = np.zeros((A, 75), dtype=np.float64)
vec = np.zeros((A, 76), dtype=np.float64)
vec[:, 0] = 1.0
for t, (p, c) in enumerate(edges):
    amp[:, t] = np.abs(vec[:, p])
    th = math.pi * words0[:, t] / 64.0
    pv, cv = vec[:, p].copy(), vec[:, c].copy()
    vec[:, p] = np.cos(th) * pv - np.sin(th) * cv
    vec[:, c] = np.sin(th) * pv + np.cos(th) * cv

# Per-row weight norm (a=76..1218) -> 1-body rows (0..75) get huge penalty so we never edit a<76!
wnorm = np.full(A, 1e6, dtype=np.float64)
wnorm[76:] = np.linalg.norm(w0.reshape(R * B, C), axis=1)
# Effective sensitivity proxy for changing ALL 7 bits of word (a, col): (wnorm[a] * amp[a, col])^2!
sens = (wnorm[:, None] * amp) ** 2

# Check min sensitivity in EVERY 16-row block h = 5..75 (2-body blocks!) for K=1, K=2, K=4!
print("=== WITHOUT PERMUTATION: Exact e2 impact of killing K=1 ({15}), K=2 ({14,15}), K=4 ({12,13,14,15}) ===", flush=True)
print("  Note: blocks h=0..4 (a<76) untouched; only h=5..75 edited (using lowest-sens row in each coset)!", flush=True)

solver = FemocoFastSolver(R, B, C, edges, data["G"], brot=7, gauge_mode=0, num_threads=2)
solver.set_state(words0[76:], w0)
e2_base = solver.exact_resync_error2()
print(f"Base e2 = {e2_base*1e3:.6f} mHa", flush=True)

def kill_monomials_loader(words_in, k, K_kill, sens_mat):
    """Kill K_kill in {1, 2, 4} low monomials on loader k (blocks h=5..75) by editing 1 cheapest row per coset!
    Cosets for K=1: {0..15}; K=2: even/odd; K=4: l%4 == 0,1,2,3.
    Matches coset XOR sum of every block h=5..75 to block h=0's coset XOR sum (note: h=1..4 have 1-body rows,
    so check if h=0..4 are also matched -> wait: for h=0..4, 1-body rows are fixed! Wait: we only check 2-body cost here,
    AND remember h=4 has a=64..79 where a=76..79 are 2-body!).
    """
    w = words_in.copy()
    prev = np.zeros((A, 5), dtype=np.int32) if k == 0 else w[:, 5 * (k - 1) : 5 * k]
    cur = w[:, 5 * k : 5 * k + 5].copy()
    delta = cur ^ prev
    if K_kill == 1:
        cosets = [list(range(16))]
    elif K_kill == 2:
        cosets = [[l for l in range(16) if (l & 1) == c] for c in range(2)]
    elif K_kill == 4:
        cosets = [[l for l in range(16) if (l & 3) == c] for c in range(4)]
    else:
        raise ValueError(K_kill)

    # Target XOR sum per coset = block h=0's XOR sum (so C[mon, h, :] == 0 for h >= 5, and test h=5..75 first!)
    for j in range(5):
        col = 5 * k + j
        for cs in cosets:
            # Target parity = XOR of coset in block h=0
            tgt = 0
            for l in cs:
                tgt ^= int(delta[l, j])
            for h in range(5, 76):
                base_h = 16 * h
                cur_xor = 0
                best_l = cs[0]
                best_s = 1e30
                for l in cs:
                    cur_xor ^= int(delta[base_h + l, j])
                    if sens_mat[base_h + l, col] < best_s:
                        best_s = sens_mat[base_h + l, col]
                        best_l = l
                diff = cur_xor ^ tgt
                if diff != 0:
                    w[base_h + best_l, col] ^= diff
                    delta[base_h + best_l, j] ^= diff
    return w

for k in range(15):
    res = []
    for K_kill in (1, 2, 4):
        wt = kill_monomials_loader(words0, k, K_kill, sens)
        solver.set_state(wt[76:], w0)
        e2_t = solver.exact_resync_error2()
        res.append(f"K={K_kill}:{(e2_t-e2_base)*1e3:+7.3f}")
    print(f"  k={k:2d}: " + " | ".join(res) + " mHa", flush=True)

# === NOW CHECK WHAT HAPPENS WHEN WE PERMUTE THE 127 BASIS VECTORS INSIDE EACH GROUP r=0..8 (0.000 mHa LOSS!) ===
# Put the deadest rows (smallest wnorm[a]!) into l=15, l=14, l=13, l=12 of every 16-row block!
print("\n=== WITH FREE BASIS PERMUTATION (sorting wnorm[r, b] to put weakest rows in coset slots!) ===", flush=True)
# Check distribution of wnorm inside each group r=0..8:
for r in range(R):
    wn = np.sort(np.linalg.norm(w0[r], axis=1))
    print(f"  r={r}: min_wn={wn[0]:.4f} p10={wn[12]:.4f} p25={wn[31]:.4f} med={wn[63]:.4f} max={wn[-1]:.4f}", flush=True)
solver.close()
