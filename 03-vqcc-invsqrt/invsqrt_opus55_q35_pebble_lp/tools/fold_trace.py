#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Trace two inputs through the folded circuit: first op after which their full qubit states coincide."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get('QHDL_SCRIPTS', '/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts'))
import qhdl_bitsim as B
from fold_probe import fold_ops
path, fold, P, K, stop, xa, xb = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])
ops, header, xq, nq = B.load(path)
new = ops[:fold] + fold_ops(P, K) + ops[fold:]
sim = B.BitSim(new, rows=[xa, xb], num_qubits=nq, x_qubits=xq, outcome='zero')
prev_diff = None
for i in range(stop + 3):
    sim.run(i + 1)
    st = [(int(sim.q[w][0]) & 1, (int(sim.q[w][0]) >> 1) & 1) for w in range(nq)]
    diff = [w for w, (a, b) in enumerate(st) if a != b]
    if diff != prev_diff:
        oi = i - 3 if i >= fold + 3 else (i if i < fold else None)
        print(f'after new op {i} (orig {oi}): {new[i].text:28s} differing wires {diff}')
        prev_diff = diff
        if not diff:
            break
