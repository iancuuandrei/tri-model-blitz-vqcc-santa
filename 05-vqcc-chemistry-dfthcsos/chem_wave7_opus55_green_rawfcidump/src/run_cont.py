# Copyright 2026 chem_wave7_opus55_green_rawfcidump authors
# SPDX-License-Identifier: Apache-2.0
"""Stage 1a: continuous (9,127,45) positive-cone fit from the raw FCIDUMP (seeded)."""
import os, sys, json, time
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "2")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
torch.set_num_threads(2)
from common import load_reference, sha256_file
from core import Core
from cont import train_continuous, e2_exact_np

def main(work, seed=20261226, tag="cont"):
    t0 = time.time()
    ref = load_reference(os.path.join(work, "reference.npz"))
    core = Core(ref, np.array([(0, k) for k in range(1, 76)]))
    log = lambda s: print(s, flush=True)
    sched = json.loads(os.environ["SCHED"]) if "SCHED" in os.environ else None
    u, w = train_continuous(core, ref, seed=seed, schedule=sched, log=log, ckpt=os.path.join(work, f"{tag}_ckpt.npz"))
    e = e2_exact_np(core, u, w)
    out = os.path.join(work, f"{tag}.npz")
    np.savez(out, V=u, W=w, err2=e)
    log(f"[done] {out} e2 {1e3*e:.4f} mHa sha {sha256_file(out)} ({time.time()-t0:.0f}s)")

if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 20261226, sys.argv[3] if len(sys.argv) > 3 else "cont")
