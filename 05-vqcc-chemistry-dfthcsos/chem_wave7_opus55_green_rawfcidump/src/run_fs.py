# Copyright 2026 chem_wave7_opus55_green_rawfcidump authors
# SPDX-License-Identifier: Apache-2.0
"""Stage 1a (continuous, cold from the raw FCIDUMP) using the vendored Apache-2.0 positive-cone
trainer in vendor_fs/ (see vendor_fs/NOTICE).  Every stage is skipped if its output exists, so an
interrupted run resumes at stage granularity.  Outputs go to the working directory given."""
import os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "2")
if "DFTHCSOS" not in os.environ:
    for parent in HERE.parents:
        cand = parent / "data" / "official" / "verifiers" / "dfthcsos"
        if (cand / "verify.py").is_file():
            os.environ["DFTHCSOS"] = str(cand)
            break
sys.path.insert(0, str(HERE / "vendor_fs"))


def main(work, final_c=45, polish_steps=16000, c_steps=16000):
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    import raw
    if not Path("reference.npz").exists():
        raw.raw()
    import numpy as np
    import torch as t
    import fresh
    M = np.load("reference.npz")["v"]
    if not Path("fresh127.npz").exists():
        fresh.seed_run()
    t.manual_seed(6841)
    t.use_deterministic_algorithms(True)
    if not Path("polished.npz").exists():
        u, w = fresh.loadvw("fresh127")
        fresh.cone_step(M, u, w, polish_steps, "polished")
    if not Path("polished2.npz").exists():
        u, w = fresh.loadvw("polished")
        fresh.cone_step(M, u, w, polish_steps, "polished2")
    tag = f"c{final_c}"
    if final_c != 48 and not Path(tag + ".npz").exists():
        u, w = fresh.loadvw("polished2")
        fresh.cone_step(M, u, w, c_steps, tag, 127, final_c)
    print("DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 45)
