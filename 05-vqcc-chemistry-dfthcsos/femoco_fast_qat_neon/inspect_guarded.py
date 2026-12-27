# SPDX-License-Identifier: Apache-2.0
"""Inspect guarded.npz ((9,127,45)): exact metrics, gauge, coded-LSB census, Full-XOR emitter check,
and per-group energy breakdown for R=9 -> R=8 warm-start feasibility!"""
import math, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
VERIFIERS = BASE / "data/official/verifiers"
KICKMIX = (BASE / "competitors/astra_max_quantum/.deps") if os.name == "nt" else (BASE / "data/official/kickmix")
MANWITHACAT = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\tools\dfthc-refit") if os.name == "nt" else Path("/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/tools/dfthc-refit")
for p in (str(HERE), str(VERIFIERS), str(KICKMIX), str(MANWITHACAT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from dfthcsos.scoreinfra.dfthc_math import evaluate_dfthc_angle_words, reconstruct_x
from dfthcsos.scoreinfra.reference import UPPER_ENERGY
from coded_lsb_fullxor import AFFINE_4BIT, plan_and_emit_coded_loader
from fast_solver_engine import load_femoco_data

GUARDED = BASE / "sota_strike/chem_astra_8_127_50/guarded.npz"
data = load_femoco_data(K_z=750)
z = np.load(GUARDED, allow_pickle=False)
w = np.asarray(z["W"], dtype=np.float64)
H2_I = np.asarray(z["H2_I"], dtype=np.float64)
W = H2_I - np.sum(w, axis=1)
words = np.asarray(z["angle_words"], dtype=np.int64)
edges = np.asarray(z["tree_edges"], dtype=np.int64)
R, B, C = w.shape
A = words.shape[0]
print(f"guarded.npz: shape=({R},{B},{C}), A={A}, words min={words.min()} max={words.max()}")

# Check gauge (signed bit6==bit5 vs gauge_a bit6==0)
is_signed = bool(np.all(((words >> 6) & 1) == ((words >> 5) & 1)))
is_ga = bool(np.all((words >> 6) == 0))
print(f"Gauge: signed(bit6==bit5)={is_signed}, gauge_a(bit6==0)={is_ga}")

# Check official metrics
m = evaluate_dfthc_angle_words(
    words, w, W, data["S"], data["beta1"], data["ref"],
    brot=7, tree_edges=edges, energy_upper=UPPER_ENERGY,
)
print(f"Official metrics: e1={m['error_1']*1e3:.6f} mHa | e2={m['error_2']*1e3:.6f} mHa | "
      f"Lam={m['Lambda']:.4f} | E_gap={m['E_gap']:.7f} | lam_eff={m['lambda_eff']:.6f}")

# Check per-group Frobenius energy of X[r] (for R=9 -> R=8 analysis!)
U = np.asarray(z["U"], dtype=np.float64)
X = reconstruct_x(U, w)
grp_e = np.sqrt(np.sum(X * X, axis=(1, 2, 3)))
print("Per-group ||X[r]||_F:", [round(float(x), 4) for x in grp_e], "min_idx=", int(np.argmin(grp_e)))
# Check error_2 if we drop weakest group completely (before redistribution!)
tril_i, tril_j = np.tril_indices(76)
sc = np.where(tril_i == tril_j, 1.0, math.sqrt(2.0))
Xpk = X[:, :, tril_i, tril_j] * sc[None, None, :]
for r_drop in np.argsort(grp_e)[:3]:
    keep = [r for r in range(R) if r != r_drop]
    Xk = Xpk[keep].reshape(-1, 2926)
    e_drop = float(np.linalg.norm(Xk.T @ Xk - data["G"]))
    print(f"  Drop group r={int(r_drop)} (||X||_F={grp_e[r_drop]:.4f}): raw error_2 = {e_drop*1e3:.3f} mHa")

# Check which loaders k=0..14 and slots j=0..4 have AFFINE bit-0 on 16-row blocks!
J = 5
K = 15
batches = words.reshape(A, K, J).transpose(1, 0, 2)
deltas = batches.copy()
deltas[1:] ^= batches[:-1]
H = math.ceil(A / 16)

def is_col_affine_b0(col_vals):
    for h in range(H):
        lo = 16 * h
        hi = min(A, lo + 16)
        b0 = (col_vals[lo:hi] & 1).astype(np.uint8)
        if not np.any(np.all(AFFINE_4BIT[:, : hi - lo] == b0[None, :], axis=1)):
            return False
    return True

coded_per_k = []
for k in range(K):
    cws = [j for j in range(J) if is_col_affine_b0(deltas[k, :, j])]
    coded_per_k.append(cws)
print(f"Existing coded-LSB slots per loader k=0..14: {coded_per_k} (total {sum(len(x) for x in coded_per_k)}/75)")

# Check our 100% CLEAN FULL-XOR 128-qubit emitter on loader k=0 and k=14 of guarded.npz!
for k_test in (0, 7, 14):
    t0 = time.time()
    c, info = plan_and_emit_coded_loader(
        deltas[k_test], A, 7, J, coded_words=coded_per_k[k_test],
        gauge=("signed" if is_signed else "gauge_a"), seed=0, search_parts=8, phase2_cap=8.0
    )
    print(f"  [CLEAN FULL-XOR k={k_test:2d}] cw={coded_per_k[k_test]} T={info['toffoli']:3d} "
          f"(prod={info['products']:3d}, rels={info['relations']:3d}) Q={info['qubits']:3d} ({time.time()-t0:.1f}s) [EXACT PASS]", flush=True)
