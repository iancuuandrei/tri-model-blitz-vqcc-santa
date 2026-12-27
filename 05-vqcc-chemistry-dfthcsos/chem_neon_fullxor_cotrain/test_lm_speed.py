import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "3"

import sys, time
from pathlib import Path
import numpy as np

STRIKE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_fullxor_cotrain")
sys.path.insert(0, str(STRIKE))
import cotrain_femoco_sota as cs

ctx = cs.load_femoco_ctx()
ckpt = STRIKE / "run_8_127_54" / "cont_ckpt.npz"
z = np.load(ckpt, allow_pickle=False)
V0, W0 = z["V"], z["W"]
e0 = cs.exact_error2(V0, W0, ctx["M"])
print(f"[TEST-LM] Loaded {ckpt}: err2={1e3*e0:.3f} mHa (it={int(z['it']) if 'it' in z else -1})", flush=True)

tree = ctx["sample_tree"]
th = cs.encode_any(V0.reshape(-1, cs.N), tree)
lm = cs.GaussNewtonStageLM(ctx["M"], tree, W0.shape, cg_max=150, cgtol=5e-2)
t0 = time.time()
for k in range(1, 16):
    th, W0, e = lm.refit(th, W0, np.zeros_like(th, bool), steps=1, seconds=120.0, stop_mha2=0.0)
    print(f"  [LM step {k:2d}] exact_err2={1e3*e:.3f} mHa | lam={lm.lam:.2e} ({time.time()-t0:.1f}s)", flush=True)
