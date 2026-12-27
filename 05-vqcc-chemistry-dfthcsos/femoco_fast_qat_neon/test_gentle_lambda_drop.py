# SPDX-License-Identifier: Apache-2.0
"""Test TRUE lambda_eff drop below 46.862 when starting from guarded.npz and doing
gentle libfemoco_fast CD (keeping X close to W0 so e1 stays <= 20.0 mHa!) followed by dr.refit!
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
from dfthcsos.scoreinfra.dfthc_math import evaluate_dfthc_angle_words, reconstruct_u_vectors
from dfthcsos.scoreinfra.reference import UPPER_ENERGY
from fast_solver_engine import encode_signed_gauge, load_femoco_data, signed_theta_to_words
from femoco_fast import FemocoFastSolver, decode_batch_fast

torch.set_num_threads(2)
data = load_femoco_data(K_z=750)
zg = np.load(BASE / "sota_strike/chem_astra_8_127_50/guarded.npz", allow_pickle=False)
w0 = zg["W"].astype(np.float64)
H2_I0 = zg["H2_I"].astype(np.float64)
W0 = H2_I0 - np.sum(w0, axis=1)
words0 = zg["angle_words"].astype(np.int32)
edges = zg["tree_edges"].astype(np.int64)
R, B, C = w0.shape

# Convert to exact signed gauge (0.000000 mHa change!)
u_orig = reconstruct_u_vectors(words0 / 64.0, edges)
th_sg, _ = encode_signed_gauge(u_orig, edges)
w_sg = signed_theta_to_words(th_sg, brot=7).astype(np.int32)

# Run JUST 1 round of libfemoco_fast CD at FIXED w0 (no unconstrained w_refit!)
solver = FemocoFastSolver(R, B, C, edges, data["G"], brot=7, gauge_mode=2, num_threads=2)
solver.set_state(w_sg[76:], w0)
st = solver.sweep_2body(radius=1, temp=0.0, max_edge_nnz=3000, seed=42)
w2_1, _, _ = solver.get_state()
solver.close()

wa1 = w_sg.copy()
wa1[76:] = w2_1.reshape(R * B, 75)
m1 = evaluate_dfthc_angle_words(
    wa1, w0, W0, data["S"], data["beta1"], data["ref"],
    brot=7, tree_edges=edges, energy_upper=UPPER_ENERGY,
)
print(
    f"[AFTER 1 CD SWEEP @ FIXED w0] acc={st['accepted']} | e1={m1['error_1']*1e3:.6f} e2={m1['error_2']*1e3:.6f} mHa "
    f"Lam={m1['Lambda']:.4f} E_gap={m1['E_gap']:.7f} lam_eff={m1['lambda_eff']:.6f}",
    flush=True,
)

# Now run dr.refit + penalty_refit from (w0, H2_I0) targeting e1<=19.998, e2<=19.998, gap>=3.914899!
u_all = decode_batch_fast(edges, wa1, brot=7)
def off_fn(w_in, W_in):
    return evaluate_dfthc_angle_words(
        wa1, w_in, W_in, data["S"], data["beta1"], data["ref"],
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
e1m = q0["e1"] + (19.998 - o0["error_1"] * 1e3)
e2m = q0["e2"] + (19.998 - o0["error_2"] * 1e3)
gapm = q0["gap"] + (3.914898 + 1e-6 - o0["E_gap"])

t0 = time.time()
rf = dr.refit(P, y0, (e1m, e2m, gapm), max_evals=300)
print(f"dr.refit stop={rf['stop']} evals={rf['evals']} ({time.time()-t0:.1f}s)", flush=True)
y_best = rf["y"]
if y_best is None:
    pr = pw.penalty_refit(P, y0, e2_mHa=e2m, gap_Ha=gapm, e1_cap_mHa=e1m, max_evals=400, rho=2e-2)
    y_best = pr["y"]
    print(f"penalty_refit stop={pr['stop']} evals={pr['evals']}", flush=True)

w_r, wB_r = P.split(y_best)
W_r = wB_r - np.sum(w_r, axis=1)
mr = off_fn(w_r, W_r)
ok = (mr["error_1"] <= 0.020 and mr["error_2"] <= 0.020 and mr["E_gap"] > 3.914898)
print(
    f">>> FINAL REFIT: ok={ok} e1={mr['error_1']*1e3:.6f} e2={mr['error_2']*1e3:.6f} "
    f"Lam={mr['Lambda']:.4f} E_gap={mr['E_gap']:.9f} lam_eff={mr['lambda_eff']:.6f} (delta={mr['lambda_eff']-46.862097:+.6f}) <<<",
    flush=True,
)
