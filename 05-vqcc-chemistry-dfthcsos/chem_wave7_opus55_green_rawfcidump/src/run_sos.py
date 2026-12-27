# Copyright 2026 chem_wave7_opus55_green_rawfcidump authors
# SPDX-License-Identifier: Apache-2.0
"""Stage 1c driver: tight offsets for a continuous basin, then SOS-aware joint refinement."""
import os, sys, json
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "2")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
torch.set_num_threads(2)
from common import load_reference
from core import Core
from sos import copies, fit_offsets, gap_terms
from sostrain import sos_refine
from cont import e2_exact_np


def main(work, basin, out, seed=20261226):
    torch.manual_seed(seed)
    log = lambda s: print(s, flush=True)
    ref = load_reference(os.path.join(work, "reference.npz"))
    d = np.load(basin)
    V = d["V"].astype(np.float64); w = d["W"].astype(np.float64)
    V /= np.linalg.norm(V, axis=2, keepdims=True)
    R, B, C = w.shape
    core = Core(ref, np.array([(0, k) for k in range(1, 76)]), R=R, B=B, C=C)
    X = copies(V, w); t = np.einsum("rcpp->rc", X)
    if "z" in d.files:
        z0 = d["z"]
        log("[sos] continuing from saved over-centring factors")
    else:
        W0 = fit_offsets(ref["h"], X, t, float(ref["const"]), log=log)
        Eg, pos, neg, _, _ = gap_terms(ref["h"], X, W0, float(ref["const"]))
        log(f"[sos] tight offsets: E_gap {Eg:.6f} pos {pos:.4f}")
        z0 = np.sqrt(np.maximum(-W0 / t - 1.0, 1e-8))
    stages = json.loads(os.environ["STAGES"]) if "STAGES" in os.environ else [[0.1, 3e-6], [1.0, 3e-6], [10.0, 3e-6], [100.0, 3e-6]]
    if os.environ.get("ADAM"):
        from sostrain import sos_adam
        u2, w2, Wo, z = sos_adam(core, ref, V, w, z0, steps=int(os.environ.get("STEPS", 4000)),
                                 lr=float(os.environ.get("LR", 2e-3)), mu_p=float(os.environ.get("MUP", 1e-4)),
                                 tau=float(os.environ.get("TAU", 2e-3)), log=log)
    else:
        u2, w2, Wo, z = sos_refine(core, ref, V, w, stages=stages, iters=int(os.environ.get("ITERS", 1500)), log=log, z0=z0, tau=float(os.environ.get("TAU", 0.0)))
    e = e2_exact_np(core, u2, w2)
    X2 = copies(u2, w2)
    Eg, pos, neg, _, _ = gap_terms(ref["h"], X2, Wo, float(ref["const"]))
    np.savez(out, V=u2, W=w2, Wid=Wo, z=z, err2=e, E_gap=Eg, pos=pos)
    log(f"[sos] saved {out}: e2 {1e3*e:.4f} mHa E_gap {Eg:.6f} pos {pos:.4f} lambda_eff~{np.sqrt(Eg*(-float(ref['const'])+2*pos)):.5f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
