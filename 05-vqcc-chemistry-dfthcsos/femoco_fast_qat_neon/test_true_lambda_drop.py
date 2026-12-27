# SPDX-License-Identifier: Apache-2.0
"""Test TRUE lambda_eff drop below 46.862 using libfemoco_fast + dfthc_refit.refit
STARTING FROM guarded.npz's EXACT (w0, W0, words1_0) manifold (never leaving feasibility!).
Tests BOTH:
  (A) Parity-PRESERVING stepped CD on guarded.npz (keeps ALL 65 zero-mixed relations intact!)
  (B) Free signed-gauge CD on guarded.npz (deep_slack_9_127_45.npz words2 with w0, W0, words1_0!)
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
VERIFIERS = BASE / "data" / "official" / "verifiers"
MANWITHACAT = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\tools\dfthc-refit")
for _p in (str(HERE), str(VERIFIERS), str(MANWITHACAT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dfthc_refit as dr
import price_words as pw
from dfthcsos.scoreinfra.dfthc_math import evaluate_dfthc_angle_words
from dfthcsos.scoreinfra.reference import UPPER_ENERGY
from fast_solver_engine import load_femoco_data
from femoco_fast import FemocoFastSolver, decode_batch_fast
from general_fullxor_compiler import find_exact_output_basis

torch.set_num_threads(2)
data = load_femoco_data(K_z=750)
zg = np.load(BASE / "sota_strike/chem_astra_8_127_50/guarded.npz", allow_pickle=False)
w0 = zg["W"].astype(np.float64)
H2_I0 = zg["H2_I"].astype(np.float64)
W0 = H2_I0 - np.sum(w0, axis=1)
words0 = zg["angle_words"].astype(np.int32)
edges = zg["tree_edges"].astype(np.int64)
R, B, C = w0.shape

def check_m_reds(wa):
    batches = wa.reshape(1219, 15, 5).transpose(1, 0, 2)
    deltas = batches.copy()
    deltas[1:] ^= batches[:-1]
    return [len(find_exact_output_basis(deltas[k], 1219, brot=7, lowbits=4)[0]) for k in range(15)]

# === TEST A: Parity-preserving stepped CD DIRECTLY on guarded.npz (gauge_mode=0, preserving bit6^bit5 & all 65 relations!) ===
# Wait: on guarded.npz, k=0 is FREE on step=1 (bit6^bit5 preserved if we only flip bits 0..4, i.e. ±1 without crossing 31/32!).
# Even simpler: check step=4 on ALL 75 columns (and step=1 on k=0!) with gauge_mode=0!
# Actually, let's check how much e2 drops on guarded.npz at FIXED w0 when we ONLY move words inside their same signed-gauge half!
print("=== TEST A: Check guarded.npz + deep_slack words2 with GUARDED (w0, W0, words1_0) ===", flush=True)
zd = np.load(HERE / "deep_slack_9_127_45.npz", allow_pickle=False)
w_all_d = np.vstack([zd["words1"], zd["words2"]]).astype(np.int32)
m_d_at_w0 = evaluate_dfthc_angle_words(
    w_all_d, w0, W0, data["S"], data["beta1"], data["ref"],
    brot=7, tree_edges=edges, energy_upper=UPPER_ENERGY,
)
print(
    f"deep_slack words2 @ guarded (w0,W0): e1={m_d_at_w0['error_1']*1e3:.4f} e2={m_d_at_w0['error_2']*1e3:.4f} "
    f"Lam={m_d_at_w0['Lambda']:.3f} E_gap={m_d_at_w0['E_gap']:.7f} lam_eff={m_d_at_w0['lambda_eff']:.6f}",
    flush=True,
)

# Run dr.refit on deep_slack words2 starting from guarded (w0, W0)!
u_all = decode_batch_fast(edges, w_all_d, brot=7)
def off_fn(w_in, W_in):
    return evaluate_dfthc_angle_words(
        w_all_d, w_in, W_in, data["S"], data["beta1"], data["ref"],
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
e1m = q0["e1"] + (19.995 - o0["error_1"] * 1e3)
e2m = q0["e2"] + (19.995 - o0["error_2"] * 1e3)
gapm = q0["gap"] + (3.914898 + 2e-6 - o0["E_gap"])
print(f"Running dr.refit (max_evals=300) from guarded (w0, W0)...", flush=True)
t0 = time.time()
rf = dr.refit(P, y0, (e1m, e2m, gapm), max_evals=300)
print(f"dr.refit stop={rf['stop']} evals={rf['evals']} ({time.time()-t0:.1f}s)", flush=True)
if rf["y"] is not None:
    w_r, wB_r = P.split(rf["y"])
    W_r = wB_r - np.sum(w_r, axis=1)
    mr = off_fn(w_r, W_r)
    print(
        f">>> REFIT RESULT: e1={mr['error_1']*1e3:.6f} e2={mr['error_2']*1e3:.6f} "
        f"Lam={mr['Lambda']:.4f} E_gap={mr['E_gap']:.9f} lam_eff={mr['lambda_eff']:.6f} <<<",
        flush=True,
    )
    np.savez(
        HERE / "deep_slack_refit_clean.npz",
        U=decode_batch_fast(edges, w_all_d[76:], brot=7).reshape(R, B, 76),
        W=w_r, H2_I=wB_r, H1_I=data["H1_I"], Hsym_lower=data["Hsym_lower"],
        tree_edges=edges, angle_words=w_all_d.astype(np.int64),
        words1=w_all_d[:76], words2=w_all_d[76:], brot=np.int64(7), gauge="signed",
    )
else:
    print("dr.refit returned None; trying penalty_refit with rho=5e-3 (max_evals=300)...", flush=True)
    pr = pw.penalty_refit(P, y0, e2_mHa=e2m, gap_Ha=gapm, e1_cap_mHa=e1m, max_evals=300, rho=5e-3)
    w_r, wB_r = P.split(pr["y"])
    W_r = wB_r - np.sum(w_r, axis=1)
    mr = off_fn(w_r, W_r)
    print(
        f">>> PENALTY RESULT: stop={pr['stop']} e1={mr['error_1']*1e3:.6f} e2={mr['error_2']*1e3:.6f} "
        f"Lam={mr['Lambda']:.4f} E_gap={mr['E_gap']:.9f} lam_eff={mr['lambda_eff']:.6f} <<<",
        flush=True,
    )
