# SPDX-License-Identifier: Apache-2.0
"""Hand a table locked by progressive.py or relock.py to the training script: writes <run>/state.npz.

Usage: to_state.py <locked table name in work/> <run folder> [words|lock]
  words (default)  the script goes straight to the finish
  lock             the script counts the table as its first pass and runs passes 2 .. --passes from it
"""
import guard

import shutil
import sys
from pathlib import Path

import numpy as np

z, run = np.load(guard.WORK / f"{sys.argv[1]}.npz"), Path(sys.argv[2])
run.mkdir(parents=True, exist_ok=True)
brot = int(z["brot"])
words = np.asarray(z["words"])
stage = sys.argv[3] if len(sys.argv) > 3 else "words"
assert stage in ("words", "lock")
np.savez(run / "state.npz", stage=stage, turn=0, theta=words * 2 * np.pi / 2**brot, w=np.asarray(z["w"], np.float32), frozen=np.ones(words.shape, bool),
         edges=z["edges"], damp=1e-7, brot=brot, e2=float(z["e2"]))
shutil.copy(guard.WORK / "hamiltonian.npz", run / "hamiltonian.npz")
print("state written:", run / "state.npz", "stage", stage, "shape", z["w"].shape, "e2 mHa", 1e3 * float(z["e2"]))
