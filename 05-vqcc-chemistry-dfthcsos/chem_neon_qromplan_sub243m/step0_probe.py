"""Step 0 Probe: Measure exact (9, 127, 45) error_2 slack & lambda_eff headroom on RTX 5050."""
import sys
import time
from pathlib import Path
import numpy as np
import torch

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m")
ASTRA = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_8_127_50")
GUARDED = ASTRA / "guarded.npz"
REF = ASTRA / "reference.npz"
VERIF = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")

sys.path.insert(0, str(ASTRA))
import chem  # noqa: E402
from train import Objective, cpu  # noqa: E402

torch.set_num_threads(2)

d = np.load(GUARDED)
aw = d["angle_words"].astype(np.int64)
te = d["tree_edges"].astype(np.int64)
W0 = d["W"].astype(np.float64)
H2_I0 = d["H2_I"].astype(np.float64)
o0 = H2_I0 - W0.sum(axis=1)
ref = dict(np.load(REF))
G_np = ref["G"].astype(np.float64)
G_gpu = torch.as_tensor(G_np, device="cuda", dtype=torch.float32)

# Check pi-gauge pattern difference
off = ((aw >> 6) ^ ((aw >> 5) & 1)).astype(np.uint8)
same_as_col0 = np.all(off == off[:, :1])
unique_l = [np.unique(off[np.arange(len(aw)) % 16 == l, 0]).tolist() for l in range(16)]
print(f"All 75 cols have identical off-signed mask? {same_as_col0}")
print(f"off[:, 0] by (a % 16): {unique_l}")

def eval_exact(u_all, W, o):
    X = chem.factors(u_all[76:].reshape(9, 127, 76), W)
    e2 = float(np.linalg.norm(X.T @ X - G_np))
    h1p = ref["h"] - chem.square(o.ravel() @ X)
    ev, Q = np.linalg.eigh(h1p)
    from scipy.optimize import linear_sum_assignment
    aa, bb = linear_sum_assignment(-np.abs(u_all[:76] @ Q))
    matched = np.zeros_like(ev); matched[aa] = ev[bb]
    e1 = float(np.linalg.norm(h1p - u_all[:76].T @ (matched[:, None] * u_all[:76])))
    gap = float(ref["const"]) + float(np.abs(ev).sum() - ev.sum()) + 0.5 * float(np.sum(o ** 2))
    lam = float(np.abs(ev).sum()) + 0.25 * float(np.sum((np.abs(o + W.sum(1)) + np.abs(W).sum(1)) ** 2))
    leff = float(np.sqrt(gap * (2.0 * lam - gap)))
    return dict(e1_mHa=e1*1e3, e2_mHa=e2*1e3, E_gap=gap, Lambda=lam, lambda_eff=leff)

u0 = chem.decode(aw * chem.step, te)
print("\n[0] Baseline guarded.npz:", eval_exact(u0, W0, o0), flush=True)

# 1. Fixed angle_words, free W (unregularized) -> exact (9, 127, 45) W-only error_2 floor!
t0 = time.time()
t2 = (aw[76:] * chem.step).reshape(9, 127, 75)
obj_w = Objective(G_gpu, t2, W0, te, free=np.zeros_like(t2), penalty=0.0, reg=0.0)
_, W_wonly, it1, _ = obj_w.fit(120)
print(f"[1] Fixed words, free W ({it1} steps, {time.time()-t0:.1f}s):", eval_exact(u0, W_wonly, o0), flush=True)

# 2. Free continuous (theta, W), light Lambda reg -> exact continuous (9, 127, 45) floor!
t0 = time.time()
obj_free = Objective(G_gpu, t2, W0, te, free=np.ones_like(t2), penalty=0.0, reg=1e-7)
t_free, W_free, it2, _ = obj_free.fit(150)
u_free = u0.copy()
u_free[76:] = chem.decode(t_free.reshape(-1, 75), te)
print(f"[2] Free continuous (theta, W), reg=1e-7 ({it2} steps, {time.time()-t0:.1f}s):", eval_exact(u_free, W_free, o0), flush=True)

# 3. Free continuous (theta, W), reg=0 -> pure continuous capacity floor!
t0 = time.time()
obj_free0 = Objective(G_gpu, t_free, W_free, te, free=np.ones_like(t2), penalty=0.0, reg=0.0)
t_free0, W_free0, it3, _ = obj_free0.fit(150)
u_free0 = u0.copy()
u_free0[76:] = chem.decode(t_free0.reshape(-1, 75), te)
print(f"[3] Free continuous (theta, W), reg=0 ({it3} steps, {time.time()-t0:.1f}s):", eval_exact(u_free0, W_free0, o0), flush=True)

# 4. Also check rounding continuous t_free directly to 7-bit signed gauge!
u_tmp = chem.decode(t_free.reshape(-1, 75), te)
def encode_signed_gauge(vecs, edges):
    v = vecs.copy()
    z = np.empty((len(v), 75), dtype=np.int64)
    for k in reversed(range(75)):
        a, b = edges[k]
        x, y = v[:, a].copy(), v[:, b].copy()
        n = np.rint(np.arctan2(y, x) / chem.step).astype(np.int64)
        q = (n % 64) ^ (((n >> 5) & 1) << 6)
        z[:, k] = q
        v[:, a] = np.hypot(x, y) * np.where(((n - q) % 128) == 0, 1.0, -1.0)
    return z

aw_q = encode_signed_gauge(u_tmp, te)
u_q = u0.copy(); u_q[76:] = chem.decode(aw_q * chem.step, te)
print(f"[4] 7-bit signed-gauge rounded t_free (before W refit):", eval_exact(u_q, W_free, o0), flush=True)
obj_wq = Objective(G_gpu, (aw_q * chem.step).reshape(9, 127, 75), W_free, te, free=np.zeros_like(t2), penalty=0.0, reg=1e-7)
_, W_wq, it5, _ = obj_wq.fit(100)
print(f"[5] 7-bit signed-gauge rounded t_free (after W refit, {it5} steps):", eval_exact(u_q, W_wq, o0), flush=True)
