import os, sys, time
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
for _p in (ARCH/"council58", ARCH/"council58/engine", ARCH/"council58/engine/vendor", ARCH/"neon58_short", ARCH/"o35_curve", HERE):
    if str(_p) not in sys.path: sys.path.insert(0, str(_p))
from verify_3m_real_winners import verify_exact_3m

ref = np.load(ARCH / "council58/base.npy", mmap_mode="r")
for ftag, fcost in [("f5_aall_d2dm1", 749.75), ("f5_a17_d2dm1", 748.75), ("f5_j61_d2dm1", 747.75), ("f5_s1ms_d2dm1", 747.75)]:
    db = np.load(HERE / f"p_{ftag}.npy", mmap_mode="r")
    for L in (6, 7):
        for ub in (-2, -1, +2):
            verify_exact_3m(f"{ftag}_L{L}_ub{ub:+d}", db, ftag, fcost, L, "4q_2and", ub, ref)
