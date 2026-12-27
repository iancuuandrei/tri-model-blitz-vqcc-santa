# SPDX-License-Identifier: Apache-2.0
"""Turn fit-<shape>.npz (cold continuous rows and weights) into cont-f<shape>.npz on its searched tree."""
import femoco as f
import guard

import sys

import numpy as np

for name in sys.argv[1:]:
    z = np.load(guard.WORK / f"fit-{name}.npz")
    e = np.load(guard.WORK / f"tree-sat-{name}.npy")
    np.savez(guard.WORK / f"cont-f{name}.npz", theta=f.angles_of(z["u"], e), w=z["w"], edges=e, e2=z["e2"])
    np.save(guard.WORK / f"s-f{name}.npy", z["s"])
    print(name, "e2", float(z["e2"]))
