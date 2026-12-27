#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""List the inputs whose states collide at PROBE after the k3 fold (fold_probe.py arguments)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get('QHDL_SCRIPTS', '/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts'))
import qhdl_bitsim as B
import depend as D
from fold_probe import fold_ops
path, fold, P, K, probe = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
ops, header, xq, nq = B.load(path)
new = ops[:fold] + fold_ops(P, K) + ops[fold:]
sim = B.BitSim(new, num_qubits=nq, x_qubits=xq, outcome='zero')
sim.run(probe + 3)
vals = np.array([B.unpack_bits(sim.q[w], sim.n) for w in range(nq)])
live = [w for w in range(nq) if vals[w].any() and w != K]
key = D.key_of(vals, live)
order = np.argsort(key, kind='stable')
ks = key[order]
dup = np.where(ks[1:] == ks[:-1])[0]
x = np.arange(1, B.MAX_X + 1)
print('colliding pairs (x values):')
for i in dup[:40]:
    print(int(x[order[i]]), int(x[order[i + 1]]))
print('total colliding adjacent pairs', len(dup))
