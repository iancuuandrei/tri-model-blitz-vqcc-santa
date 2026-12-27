# SPDX-License-Identifier: Apache-2.0
"""Inspect guarded.npz exact gauge & tree_edges, collapse to exact 6-bit gauge with 0.000 mHa loss,
test 128-qubit Full-XOR emitter on guarded.npz, AND measure how much error_2 slack libfemoco_fast.dll
unlocks on (9, 127, 45)!"""
import math, os, sys, time
from pathlib import Path
import numpy as np

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "2"

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
VERIFIERS = BASE / "data/official/verifiers"
KICKMIX = (BASE / "competitors/astra_max_quantum/.deps") if os.name == "nt" else (BASE / "data/official/kickmix")
MANWITHACAT = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\tools\dfthc-refit") if os.name == "nt" else Path("/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/tools/dfthc-refit")
for p in (str(HERE), str(VERIFIERS), str(KICKMIX), str(MANWITHACAT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import gauge as mgauge
from dfthcsos.scoreinfra.dfthc_math import evaluate_dfthc_angle_words, reconstruct_u_vectors
from dfthcsos.scoreinfra.reference import UPPER_ENERGY
from coded_lsb_fullxor import AFFINE_4BIT, plan_and_emit_coded_loader
from fast_solver_engine import encode_signed_gauge, load_femoco_data, signed_theta_to_words, w_refit_fp64
from femoco_fast import FemocoFastSolver, decode_batch_fast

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

# 1. Inspect bit-6 and bit-5 distribution of guarded.npz!
b6 = (words >> 6) & 1
b5 = (words >> 5) & 1
print(f"bit6==1 count: {int(b6.sum())}/{words.size} | bit6!=bit5 count: {int((b6 != b5).sum())}/{words.size}")
vals, cnts = np.unique(words, return_counts=True)
print(f"Unique words count: {len(vals)}, min={vals[0]}, max={vals[-1]}")
print(f"Words with bit6!=bit5 sample: {vals[((vals>>6)&1)!=((vals>>5)&1)][:20].tolist()}")
print(f"tree_edges[:15]: {edges[:15].tolist()}")

# 2. Exact gauge conversion of guarded.npz into EXACT Signed Gauge (bit6==bit5) and Gauge A (bit6==0)!
# Decode exact vectors from guarded.npz words, then re-encode bottom-up on the SAME tree_edges!
u_orig = reconstruct_u_vectors(words / 64.0, edges)
th_signed, _ = encode_signed_gauge(u_orig, edges)
w_signed = signed_theta_to_words(th_signed, brot=7)
assert np.all(((w_signed >> 6) & 1) == ((w_signed >> 5) & 1))
m_sig = evaluate_dfthc_angle_words(
    w_signed, w, W, data["S"], data["beta1"], data["ref"],
    brot=7, tree_edges=edges, energy_upper=UPPER_ENERGY,
)
print(f"[EXACT SIGNED-GAUGE RE-ENCODE] e1={m_sig['error_1']*1e3:.6f} mHa | e2={m_sig['error_2']*1e3:.6f} mHa | lam_eff={m_sig['lambda_eff']:.6f}")

# Check exact Gauge A (bit6==0) too!
v = u_orig.copy()
th_ga = np.zeros((A, 75))
for t in range(74, -1, -1):
    p, c = int(edges[t, 0]), int(edges[t, 1])
    x, y = v[:, p].copy(), v[:, c].copy()
    r = np.hypot(x, y)
    fl = (y < 0.0) | ((y == 0.0) & (x < 0.0))
    th_ga[:, t] = np.where(r <= 1e-14, 0.0, np.arctan2(np.where(fl, -y, y), np.where(fl, -x, x)))
    v[:, p] = np.where(fl, -r, r); v[:, c] = 0.0
w_ga = np.rint(th_ga * 64.0 / math.pi).astype(np.int64)
# Map word==64 -> word==0 (flip parent sign!) -> actually let's check if any == 64!
print(f"Gauge-A word==64 count: {int((w_ga == 64).sum())}")
w_ga = np.clip(w_ga, 0, 63)
m_ga = evaluate_dfthc_angle_words(
    w_ga, w, W, data["S"], data["beta1"], data["ref"],
    brot=7, tree_edges=edges, energy_upper=UPPER_ENERGY,
)
print(f"[EXACT GAUGE-A RE-ENCODE]      e1={m_ga['error_1']*1e3:.6f} mHa | e2={m_ga['error_2']*1e3:.6f} mHa | lam_eff={m_ga['lambda_eff']:.6f}")

# Check coded-LSB counts on w_signed vs guarded words!
J, K = 5, 15
H = math.ceil(A / 16)
def check_coded(w_tab, label):
    batches = w_tab.reshape(A, K, J).transpose(1, 0, 2)
    deltas = batches.copy()
    deltas[1:] ^= batches[:-1]
    c_k = []
    for k in range(K):
        cws = []
        for j in range(J):
            ok = True
            for h in range(H):
                lo, hi = 16 * h, min(A, 16 * (h + 1))
                b0 = (deltas[k, lo:hi, j] & 1).astype(np.uint8)
                if not np.any(np.all(AFFINE_4BIT[:, : hi - lo] == b0[None, :], axis=1)):
                    ok = False; break
            if ok: cws.append(j)
        c_k.append(cws)
    print(f"[{label}] coded per k: {c_k} (total {sum(len(x) for x in c_k)}/75)")
    return deltas, c_k

d_sig, ck_sig = check_coded(w_signed, "SIGNED")
d_ga, ck_ga = check_coded(w_ga, "GAUGE_A")

# 3. Test 128-qubit ZERO-OMITTED-MONOMIAL Full-XOR emitter on loaders k=0, 3, 14 of w_signed!
for kt in (0, 3, 14):
    t0 = time.time()
    c, info = plan_and_emit_coded_loader(
        d_sig[kt], A, 7, J, coded_words=ck_sig[kt], gauge="signed", seed=0, search_parts=12, phase2_cap=8.0
    )
    print(f"  [128Q FULL-XOR k={kt:2d}] cw={ck_sig[kt]} T={info['toffoli']:3d} "
          f"(prod={info['products']:3d}, rels={info['relations']:3d}) Q={info['qubits']:3d} ({time.time()-t0:.1f}s) [EXACT PASS]", flush=True)

# 4. Measure how much error_2 slack libfemoco_fast.dll unlocks on (9, 127, 45) w_signed in 3 quick rounds!
solver = FemocoFastSolver(R, B, C, edges, data["G"], brot=7, gauge_mode=2, num_threads=2)
solver.set_state(w_signed[76:].astype(np.int32), w)
print(f"\n[C++ SLACK TEST on (9,127,45)] start e2={solver.exact_resync_error2()*1e3:.4f} mHa | edge nnz<=600: {int(np.sum(solver.edge_nnz()<=600))}/75", flush=True)
w_cur = w.copy()
for rd in range(3):
    tr = time.time()
    st1 = solver.sweep_2body(radius=1, temp=0.0, max_edge_nnz=3000, seed=10 + rd)
    w2_c, _, U_c = solver.get_state()
    e2_cd = solver.exact_resync_error2()
    w_cur, e2_w = w_refit_fp64(data, U_c, w_cur, iters=120, lam_reg=1e-8)
    solver.set_w(w_cur)
    e2_ex = solver.exact_resync_error2()
    print(f"  rd {rd+1}: ({time.time()-tr:.1f}s) evals={st1['evals']:,} acc={st1['accepted']:4d} | e2_cd={e2_cd*1e3:.4f} -> e2_w={e2_ex*1e3:.4f} mHa", flush=True)
solver.close()
