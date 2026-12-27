#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""k3-fold: support of k3 at PROBE among the live wires, on all legal x except an excluded set (the inputs whose
fold information is destroyed). Prints greedy-minimal supports (several orders) and the k3=1 pattern count.
  python fold_support.py CIRCUIT.kmx FOLD P K PROBE [--exclude 1,2,4,...] [--orders N]"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get('QHDL_SCRIPTS', '/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts'))
import qhdl_bitsim as B
import depend as D
from fold_probe import fold_ops
path, fold, P, K, probe = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
excl = [int(s) for s in sys.argv[sys.argv.index('--exclude') + 1].split(',')] if '--exclude' in sys.argv else []
orders = int(sys.argv[sys.argv.index('--orders') + 1]) if '--orders' in sys.argv else 3
ops, header, xq, nq = B.load(path)
new = ops[:fold] + fold_ops(P, K) + ops[fold:]
sim = B.BitSim(new, num_qubits=nq, x_qubits=xq, outcome='zero')
sim.run(probe + 3)
vals = np.array([B.unpack_bits(sim.q[w], sim.n) for w in range(nq)])
x = np.arange(1, B.MAX_X + 1)
keep = np.ones(len(x), bool)
for e in excl:
    keep[e - 1] = False
vals = vals[:, keep]
k3 = (x[keep] < 64)
live = [w for w in range(nq) if vals[w].any() and w != K]
vals2 = np.vstack([vals, k3[None, :]])
ok, nbad = D.determined(vals2, nq, live)
print(f'probe {probe}: live {len(live)}, k3 determined (excluding {len(excl)} inputs): {ok} ({nbad})', flush=True)
if ok:
    t0 = time.time()
    best = D.shrink(vals2, nq, live, orders=orders)
    keys = D.key_of(vals2, best)
    print(f'support {len(best)}: {" ".join("q%d" % s for s in best)}; patterns {len(np.unique(keys))}, '
          f'k3=1 patterns {len(np.unique(keys[k3]))} ({time.time() - t0:.0f} s)')
